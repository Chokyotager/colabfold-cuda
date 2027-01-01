// plm/esmc_i8r.cuh - Opt-in approximate RHad64 INT8 (IMMA.16832) direct-from-resident-codes GEMM path
// for ESM-C (sm_80/sm_86, and optional on other Ampere+ cards where TOWER_FP8 is off).
//
// Build-time opt-in (default OFF -> zero new device code, zero env dependence):
//   -DLF_ESMC_I8R_BUILD=1
//
// Two independently switchable runtime env flags when built with LF_ESMC_I8R_BUILD=1 (both default OFF):
//   LF_ESMC_I8R=1                   Enable RHad64 + per-row symmetric INT8 IMMA.16832 + fused fc1->SwiGLU->RHad64->I8
//                                   (eliminates expandColumnsInt8V16K; approximate).
//   LF_ESMC_I8R_COMPACT=<mask.bin>  With LF_ESMC_I8R=1, load a frozen uint8[layers, ffn] static dead-channel mask
//                                   (1=dead) and physically compact L00..L26 fc1/fc2 to align64(alive) dense GEMMs.
// Test-only control (when built with LF_ESMC_I8R_BUILD=1):
//   LF_ESMC_I8R_DECLINE_FC2=<layer> Force the upfront FFN decision to decline FC2 on <layer> (or -1 for all layers)
//                                   so fallback control tests can verify the ordinary fc1->swiglu->fc2 path runs intact.
//
// Formal CuBeans .bean specs: CuBeans/pfkernels/esmc_fc1_swiglu_compact.bean & esmc_fc2_imma_res.bean.
// Note: 4-bit (IMMA.16864) is intentionally excluded and kept separate.
#pragma once
#ifndef LF_ESMC_I8R_BUILD
#define LF_ESMC_I8R_BUILD 0
#endif

#if LF_ESMC_I8R_BUILD
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

namespace esmc_i8r {

// Deterministic 64-element sign table for RHad64 (fixed seed -> 0-byte repeat determinism).
__device__ __forceinline__ float rhadSign(int i) {
  unsigned long long z = 0x9e3779b97f4a7c15ULL + (unsigned long long)(i + 1) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31);
  return (z & 1ULL) ? 1.f : -1.f;
}

// Zero-SMEM warp-register FWHT64: 1 warp = 64 elements, lane l holds x[l] and x[l+32].
__device__ __forceinline__ void fwht64Warp(float& v0, float& v1, int lane) {
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, v0, off);
    float o1 = __shfl_xor_sync(0xffffffffu, v1, off);
    v0 = (lane & off) ? (o0 - v0) : (v0 + o0);
    v1 = (lane & off) ? (o1 - v1) : (v1 + o1);
  }
  float t0 = v0 + v1, t1 = v0 - v1;
  v0 = t0 * 0.125f;
  v1 = t1 * 0.125f;
}

// Fast per-row RHad64 + symmetric INT8 activation quantizer (uses half shared mem -> high occupancy).
// Pads rows [R, Rp) with exact zeros so cublasGemmEx INT8 TN gets multiple-of-8 M cleanly.
__global__ void rotQuantActRowK(const __half* __restrict__ X, signed char* __restrict__ Q,
                                float* __restrict__ SX, int R, int Rp, int K)
#if LF_OWN(0)
{
  const int row = blockIdx.x;
  if (row >= Rp) return;
  if (row >= R) {
    int4* q4 = reinterpret_cast<int4*>(Q + (size_t)row * K);
    const int k16 = K >> 4;
    for (int i = threadIdx.x; i < k16; i += blockDim.x) q4[i] = make_int4(0, 0, 0, 0);
    if (threadIdx.x == 0) SX[row] = 0.f;
    return;
  }
  extern __shared__ __half sm_i8r[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int nb = K >> 6;
  const float s0 = rhadSign(lane), s1 = rhadSign(lane + 32);
  const __half* xr = X + (size_t)row * K;
  float mx = 0.f;
  for (int b = wid; b < nb; b += nw) {
    const int base = b * 64;
    float v0 = __half2float(xr[base + lane]) * s0;
    float v1 = __half2float(xr[base + lane + 32]) * s1;
    fwht64Warp(v0, v1, lane);
    sm_i8r[base + lane] = __float2half(v0);
    sm_i8r[base + lane + 32] = __float2half(v1);
    mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float wmx[8];
  if (lane == 0) wmx[wid] = mx;
  __syncthreads();
  float gmx = (lane < nw) ? wmx[lane] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
  gmx = __shfl_sync(0xffffffffu, gmx, 0);
  const float sc = (gmx > 0.f && isfinite(gmx)) ? (gmx * (1.f / 127.f)) : 1.f;
  const float isc = (gmx > 0.f && isfinite(gmx)) ? (127.f / gmx) : 0.f;
  if (threadIdx.x == 0) SX[row] = sc;
  char4* qr = reinterpret_cast<char4*>(Q + (size_t)row * K);
  const int k4 = K >> 2;
  for (int i = threadIdx.x; i < k4; i += blockDim.x) {
    const int k0 = i * 4;
    qr[i] = make_char4(
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i8r[k0 + 0]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i8r[k0 + 1]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i8r[k0 + 2]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i8r[k0 + 3]) * isc))));
  }
}
#else
;
#endif

// Fused fc1 epilogue + SwiGLU + RHad64 + symmetric INT8 row quantizer (eliminates h_2ffn write/read & swigluK).
// Updates SX[row] in place using a single restrict-qualified pointer: every thread reads sx1 before __syncthreads(),
// and thread 0 writes the new scale after __syncthreads().
__global__ void fusedFc1SwigluRotQuantK(const int* __restrict__ C1, const float* __restrict__ SW1,
                                        signed char* __restrict__ Q2, float* __restrict__ SX,
                                        int R, int Rp, int F_eff)
#if LF_OWN(0)
{
  const int row = blockIdx.x;
  if (row >= Rp) return;
  if (row >= R) {
    int4* q4 = reinterpret_cast<int4*>(Q2 + (size_t)row * F_eff);
    const int f16 = F_eff >> 4;
    for (int i = threadIdx.x; i < f16; i += blockDim.x) q4[i] = make_int4(0, 0, 0, 0);
    if (threadIdx.x == 0) SX[row] = 0.f;
    return;
  }
  extern __shared__ __half sm_i8r[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int nb = F_eff >> 6;
  const float sx1 = SX[row];
  const float s0 = rhadSign(lane), s1 = rhadSign(lane + 32);
  const int* cr = C1 + (size_t)row * (2 * F_eff);
  float mx = 0.f;
  for (int b = wid; b < nb; b += nw) {
    const int f0 = b * 64 + lane, f1 = f0 + 32;
    const float a0 = (float)cr[f0] * sx1 * SW1[f0];
    const float b0 = (float)cr[F_eff + f0] * sx1 * SW1[F_eff + f0];
    const float a1 = (float)cr[f1] * sx1 * SW1[f1];
    const float b1 = (float)cr[F_eff + f1] * sx1 * SW1[F_eff + f1];
    const float g0 = (a0 / (1.f + __expf(-fmaxf(-80.f, fminf(80.f, a0))))) * b0;
    const float g1 = (a1 / (1.f + __expf(-fmaxf(-80.f, fminf(80.f, a1))))) * b1;
    float v0 = g0 * s0, v1 = g1 * s1;
    fwht64Warp(v0, v1, lane);
    sm_i8r[f0] = __float2half(v0);
    sm_i8r[f1] = __float2half(v1);
    mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float wmx[8];
  if (lane == 0) wmx[wid] = mx;
  __syncthreads();
  float gmx = (lane < nw) ? wmx[lane] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
  gmx = __shfl_sync(0xffffffffu, gmx, 0);
  const float sc = (gmx > 0.f && isfinite(gmx)) ? (gmx * (1.f / 127.f)) : 1.f;
  const float isc = (gmx > 0.f && isfinite(gmx)) ? (127.f / gmx) : 0.f;
  if (threadIdx.x == 0) SX[row] = sc;
  char4* qr = reinterpret_cast<char4*>(Q2 + (size_t)row * F_eff);
  const int f4 = F_eff >> 2;
  for (int i = threadIdx.x; i < f4; i += blockDim.x) {
    const int k0 = i * 4;
    qr[i] = make_char4(
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i8r[k0 + 0]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i8r[k0 + 1]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i8r[k0 + 2]) * isc))),
      (signed char)max(-127, min(127, (int)rintf(__half2float(sm_i8r[k0 + 3]) * isc))));
  }
}
#else
;
#endif

// One-time load-time weight packer: resident [K, N] int8 -> [N_eff, K_eff] int8 (RHad64 rotated) + [N_eff] scale.
// Supports optional L0..26 gather indices for dense SwiGLU channel compaction (n_half_fc1 > 0 for fc1).
__global__ void rotQuantWNkGatherK(const signed char* __restrict__ q, const float* __restrict__ sc, int grp,
                                   signed char* __restrict__ w_nk, float* __restrict__ sw,
                                   int K_orig, int N_orig, int K_eff, int N_eff,
                                   const int* __restrict__ k_idx, const int* __restrict__ n_idx, int n_half_fc1)
#if LF_OWN(0)
{
  const int n_e = blockIdx.x;
  if (n_e >= N_eff) return;
  int n_o = n_e;
  if (n_idx) {
    n_o = (n_half_fc1 > 0)
        ? ((n_e < n_half_fc1) ? n_idx[n_e] : ((N_orig >> 1) + n_idx[n_e - n_half_fc1]))
        : n_idx[n_e];
  }
  extern __shared__ float sm_i8r_f[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int nb = K_eff >> 6;
  const float s0 = rhadSign(lane), s1 = rhadSign(lane + 32);
  for (int b = wid; b < nb; b += nw) {
    const int ke0 = b * 64 + lane, ke1 = ke0 + 32;
    const int ko0 = k_idx ? k_idx[ke0] : ke0;
    const int ko1 = k_idx ? k_idx[ke1] : ke1;
    float v0 = (float)q[(size_t)ko0 * N_orig + n_o] * sc[(size_t)(ko0 / grp) * N_orig + n_o] * s0;
    float v1 = (float)q[(size_t)ko1 * N_orig + n_o] * sc[(size_t)(ko1 / grp) * N_orig + n_o] * s1;
    fwht64Warp(v0, v1, lane);
    sm_i8r_f[ke0] = v0;
    sm_i8r_f[ke1] = v1;
  }
  __syncthreads();
  float mx = 0.f;
  for (int i = threadIdx.x; i < K_eff; i += blockDim.x) mx = fmaxf(mx, fabsf(sm_i8r_f[i]));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float wmx[8];
  if (lane == 0) wmx[wid] = mx;
  __syncthreads();
  float gmx = (lane < nw) ? wmx[lane] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) gmx = fmaxf(gmx, __shfl_xor_sync(0xffffffffu, gmx, o));
  gmx = __shfl_sync(0xffffffffu, gmx, 0);
  const float wsc = (gmx > 0.f && isfinite(gmx)) ? (gmx * (1.f / 127.f)) : 1.f;
  const float isc = (gmx > 0.f && isfinite(gmx)) ? (127.f / gmx) : 0.f;
  if (threadIdx.x == 0) sw[n_e] = wsc;
  char4* dst = reinterpret_cast<char4*>(w_nk + (size_t)n_e * K_eff);
  const int k4 = K_eff >> 2;
  for (int i = threadIdx.x; i < k4; i += blockDim.x) {
    const int k0 = i * 4;
    dst[i] = make_char4(
      (signed char)max(-127, min(127, (int)rintf(sm_i8r_f[k0 + 0] * isc))),
      (signed char)max(-127, min(127, (int)rintf(sm_i8r_f[k0 + 1] * isc))),
      (signed char)max(-127, min(127, (int)rintf(sm_i8r_f[k0 + 2] * isc))),
      (signed char)max(-127, min(127, (int)rintf(sm_i8r_f[k0 + 3] * isc))));
  }
}
#else
;
#endif

// Vectorized INT32 -> FP32 epilogue with fused residual add: Y = alpha * (C * sx[r] * sw[n]) + beta * Y.
__global__ void i8rEpiV4K(const int* __restrict__ C, const float* __restrict__ SX,
                          const float* __restrict__ SW, float* __restrict__ Y,
                          int R, int N, float alpha, float beta)
#if LF_OWN(0)
{
  const int n4 = N >> 2;
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)R * n4) return;
  const int r = (int)(idx / n4), c4 = (int)(idx - (size_t)r * n4);
  const float sa = SX[r] * alpha;
  const int4 cv = reinterpret_cast<const int4*>(C)[idx];
  const float4 swv = reinterpret_cast<const float4*>(SW)[c4];
  float4 out = make_float4((float)cv.x * sa * swv.x, (float)cv.y * sa * swv.y,
                           (float)cv.z * sa * swv.z, (float)cv.w * sa * swv.w);
  if (beta != 0.f) {
    const float4 p = reinterpret_cast<const float4*>(Y)[idx];
    out.x = fmaf(beta, p.x, out.x); out.y = fmaf(beta, p.y, out.y);
    out.z = fmaf(beta, p.z, out.z); out.w = fmaf(beta, p.w, out.w);
  }
  reinterpret_cast<float4*>(Y)[idx] = out;
}
#else
;
#endif

struct WKey {
  int dev = -1;
  const signed char* codes = nullptr;
  const float* scales = nullptr;
  int K = 0, N = 0, grp = 0, layer = -1, kind = 0;  // kind: 0=linear, 1=fc1, 2=fc2
  bool operator==(const WKey& o) const {
    return dev == o.dev && codes == o.codes && scales == o.scales &&
           K == o.K && N == o.N && grp == o.grp && layer == o.layer && kind == o.kind;
  }
};

struct WKeyHash {
  size_t operator()(const WKey& k) const {
    size_t h = (size_t)k.dev * 1315423911u;
    h ^= (size_t)(uintptr_t)k.codes + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= (size_t)(uintptr_t)k.scales + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= (size_t)k.K * 2654435761u ^ ((size_t)k.N * 2246822519u) ^ ((size_t)k.grp * 3266489917u);
    h ^= (size_t)(k.layer + 17) * 668265263u ^ ((size_t)k.kind * 374761393u);
    return h;
  }
};

struct WEntry {
  int dev = -1;
  signed char* w_nk = nullptr;
  float* sw = nullptr;
  int K_eff = 0, N_eff = 0;
};

struct LayerComp {
  int dev = -1;
  int F_kept = 0;
  int* idx_dev = nullptr;
};

struct State {
  bool inited = false;
  bool enabled = false;
  bool compact = false;
  bool declineFc2Set = false;
  int declineFc2Layer = -2;  // -2=off, -1=all layers, >=0=specific layer
  int boundDev = -1;
  int compactLayers = 0;
  int compactFfn = 0;
  std::vector<LayerComp> lcomp;
  std::unordered_map<WKey, WEntry, WKeyHash> wcache;
  int curLayer = -1;
  int maxK = 0;
  int maxN = 0;
  bool logged = false;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline int curDevice() {
  int d = 0;
  return (cudaGetDevice(&d) == cudaSuccess) ? d : -1;
}

// Release all cached packed weights and compact indices on their owning device.
inline void reset() {
  State& st = state();
  const int prevDev = curDevice();
  for (auto& kv : st.wcache) {
    if (kv.second.dev >= 0 && kv.second.dev != prevDev) cudaSetDevice(kv.second.dev);
    if (kv.second.w_nk) cudaFree(kv.second.w_nk);
    if (kv.second.sw) cudaFree(kv.second.sw);
  }
  st.wcache.clear();
  for (auto& lc : st.lcomp) {
    if (lc.idx_dev) {
      if (lc.dev >= 0 && lc.dev != prevDev) cudaSetDevice(lc.dev);
      cudaFree(lc.idx_dev);
      lc.idx_dev = nullptr;
    }
    lc.F_kept = 0;
    lc.dev = -1;
  }
  st.lcomp.clear();
  if (prevDev >= 0) cudaSetDevice(prevDev);
  st.inited = false;
  st.enabled = false;
  st.compact = false;
  st.declineFc2Set = false;
  st.declineFc2Layer = -2;
  st.boundDev = -1;
  st.compactLayers = 0;
  st.compactFfn = 0;
  st.curLayer = -1;
  st.maxK = 0;
  st.maxN = 0;
  st.logged = false;
}

inline void ensureInit(int layers, int ffn) {
  State& st = state();
  const int dev = curDevice();
  // If device or model geometry changed without an intervening reset(), drop stale cache safely.
  if (st.inited && (st.boundDev != dev || (st.compact && (st.compactLayers != layers || st.compactFfn != ffn)))) {
    reset();
  }
  if (st.inited) return;
  st.inited = true;
  st.boundDev = dev;
  static LF_TLS bool hookInstalled = false;
  if (!hookInstalled) {
    hookInstalled = true;
    FORGET_HOOKS.push_back([] { esmc_i8r::reset(); });
  }
  const char* ev = getenv("LF_ESMC_I8R");
  if (!ev || !ev[0] || ev[0] == '0') return;
  if (ccOf() < 80) {
    fprintf(stderr, "LF_ESMC_I8R: requires sm_80+ (found sm_%d), staying on stock path\n", ccOf());
    return;
  }
  st.enabled = true;
  if (const char* dv = getenv("LF_ESMC_I8R_DECLINE_FC2"); dv && dv[0]) {
    st.declineFc2Set = true;
    st.declineFc2Layer = atoi(dv);
    fprintf(stderr, "LF_ESMC_I8R_DECLINE_FC2: forcing FC2 decline on layer %d\n", st.declineFc2Layer);
  }
  if (const char* mp = getenv("LF_ESMC_I8R_COMPACT"); mp && mp[0]) {
    FILE* f = fopen(mp, "rb");
    if (!f) { fprintf(stderr, "LF_ESMC_I8R_COMPACT: cannot open %s\n", mp); lfExit(1); }
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    const long expected = (long)layers * ffn;
    if (sz != expected) {
      fclose(f);
      fprintf(stderr, "LF_ESMC_I8R_COMPACT: %s is %ld bytes, expected %ld (%d x %d)\n",
              mp, sz, expected, layers, ffn);
      lfExit(1);
    }
    std::vector<uint8_t> mask((size_t)sz);
    if (fread(mask.data(), 1, (size_t)sz, f) != (size_t)sz) {
      fclose(f);
      fprintf(stderr, "LF_ESMC_I8R_COMPACT: short read on %s\n", mp);
      lfExit(1);
    }
    fclose(f);
    st.lcomp.resize(layers);
    st.compactLayers = layers;
    st.compactFfn = ffn;
    long keptTot = 0, fullTot = 0;
    int prunedLayers = 0;
    for (int l = 0; l < layers; ++l) {
      std::vector<int> alive;
      alive.reserve(ffn);
      for (int c = 0; c < ffn; ++c) if (mask[(size_t)l * ffn + c] == 0) alive.push_back(c);
      const int k64 = ((int)alive.size() + 63) / 64 * 64;
      if (k64 > 0 && k64 < ffn) {
        for (int c = 0; c < ffn && (int)alive.size() < k64; ++c)
          if (mask[(size_t)l * ffn + c] != 0) alive.push_back(c);
        st.lcomp[l].dev = dev;
        st.lcomp[l].F_kept = k64;
        CK(cudaMalloc(&st.lcomp[l].idx_dev, (size_t)k64 * sizeof(int)));
        CK(cudaMemcpy(st.lcomp[l].idx_dev, alive.data(), (size_t)k64 * sizeof(int), cudaMemcpyHostToDevice));
        keptTot += k64;
        fullTot += ffn;
        ++prunedLayers;
      }
    }
    st.compact = prunedLayers > 0;
    fprintf(stderr, "LF_ESMC_I8R_COMPACT: loaded %s (%d layers compacted, %ld/%ld = %.1f%% kept)\n",
            mp, prunedLayers, keptTot, fullTot, fullTot ? 100.0 * (double)keptTot / (double)fullTot : 100.0);
  }
}

inline bool active(int layers, int ffn) {
  ensureInit(layers, ffn);
  return state().enabled;
}

inline WKey makeKey(const signed char* q, const float* sc, int g, int K, int N, int layer, int kind) {
  WKey k;
  k.dev = curDevice();
  k.codes = q;
  k.scales = sc;
  k.K = K;
  k.N = N;
  k.grp = g;
  k.layer = (kind == 0) ? -1 : layer;
  k.kind = kind;
  return k;
}

inline void effectiveDims(int K, int N, int layer, int kind, int& K_eff, int& N_eff,
                          const int*& kIdx, const int*& nIdx, int& nHalf) {
  State& st = state();
  K_eff = K; N_eff = N; kIdx = nullptr; nIdx = nullptr; nHalf = 0;
  if (st.compact && layer >= 0 && layer < (int)st.lcomp.size() && st.lcomp[layer].F_kept > 0) {
    const int fk = st.lcomp[layer].F_kept;
    if (kind == 1 && N == 2 * st.compactFfn) { N_eff = 2 * fk; nIdx = st.lcomp[layer].idx_dev; nHalf = fk; }
    else if (kind == 2 && K == st.compactFfn) { K_eff = fk; kIdx = st.lcomp[layer].idx_dev; }
  }
}

inline size_t scratchNeedBytes(const char* name, size_t n, size_t elemSize) {
  const std::string raw = SCRATCH_NS ? (std::string(SCRATCH_NS) + name) : std::string(name);
  const std::string key = SCRATCH_NS ? raw : heldAs(raw);
  auto it = SCRATCH.find(key);
  if (it != SCRATCH.end() && it->second.second >= n * elemSize) return 0;
  return std::max<size_t>(n, 1) * elemSize;
}

inline bool checkRoom(size_t needBytes) {
  if (needBytes == 0) return true;
  size_t freeB = 0, totalB = 0;
  if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) return false;
  const size_t totalNeed = needBytes + (1ULL << 30);  // 1 GB safety headroom
  if (freeB < totalNeed) {
    State& st = state();
    if (!st.logged) {
      st.logged = true;
      fprintf(stderr, "LF_ESMC_I8R: insufficient free VRAM (%zu MB < %zu MB), falling back to stock FP16\n",
              freeB >> 20, totalNeed >> 20);
    }
    return false;
  }
  return true;
}

inline const WEntry& ensureWeight(const WKey& key, const int* kIdx, const int* nIdx, int nHalf,
                                  int K_eff, int N_eff, cudaStream_t stream) {
  State& st = state();
  auto it = st.wcache.find(key);
  if (it != st.wcache.end()) return it->second;
  WEntry e;
  e.dev = key.dev;
  e.K_eff = K_eff;
  e.N_eff = N_eff;
  CK(cudaMalloc(&e.w_nk, (size_t)e.N_eff * e.K_eff));
  CK(cudaMalloc(&e.sw, (size_t)e.N_eff * sizeof(float)));
  const size_t sm = (size_t)e.K_eff * sizeof(float);
  if (sm > 49152) CK(cudaFuncSetAttribute(rotQuantWNkGatherK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  rotQuantWNkGatherK<<<e.N_eff, 256, sm, stream>>>(key.codes, key.scales, key.grp, e.w_nk, e.sw,
                                                   key.K, key.N, e.K_eff, e.N_eff, kIdx, nIdx, nHalf);
  if (!st.logged) {
    st.logged = true;
    fprintf(stderr, "LF_ESMC_I8R: active (approximate RHad64 INT8 IMMA.16832, compact=%d)\n", (int)st.compact);
  }
  return st.wcache.emplace(key, e).first->second;
}

inline bool canRunLinear(const signed char* q, const float* sc, int g, int R, int K, int N, size_t* needOut = nullptr) {
  State& st = state();
  if (!st.enabled || R <= 0 || R > 65535 || (K & 63) != 0 || (N & 3) != 0) return false;
  const WKey key = makeKey(q, sc, g, K, N, -1, 0);
  size_t need = 0;
  if (st.wcache.find(key) == st.wcache.end()) need += (size_t)K * N + (size_t)N * sizeof(float);
  if (needOut) *needOut = need;
  return true;
}

// Single upfront check & execution for non-FFN projections (qkv, out).
// Allocates scratch non-fatally and includes scratch bytes in the VRAM headroom check.
inline bool runLinear(cublasHandle_t H, cudaStream_t stream, const __half* xh,
                      const signed char* q, const float* sc, int g,
                      float* Y, int R, int K, int N, float beta, float alpha,
                      signed char* qi8Scratch, float* sxScratch, int* ci32Scratch, size_t scratchBytes = 0) {
  State& st = state();
  size_t wNeed = 0;
  if (!canRunLinear(q, sc, g, R, K, N, &wNeed)) return false;
  if (!qi8Scratch || !sxScratch || !ci32Scratch) return false;
  if (!checkRoom(wNeed + scratchBytes)) return false;
  const WKey key = makeKey(q, sc, g, K, N, -1, 0);
  const WEntry& we = ensureWeight(key, nullptr, nullptr, 0, K, N, stream);
  const int Rp = ((R + 7) / 8) * 8;
  const int one = 1, zero = 0;
  const size_t smAct = (size_t)we.K_eff * sizeof(__half);
  rotQuantActRowK<<<Rp, 256, smAct, stream>>>(xh, qi8Scratch, sxScratch, R, Rp, we.K_eff);
  CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, we.N_eff, Rp, we.K_eff, &one,
                  we.w_nk, CUDA_R_8I, we.K_eff, qi8Scratch, CUDA_R_8I, we.K_eff, &zero,
                  ci32Scratch, CUDA_R_32I, we.N_eff, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  const size_t tot4 = (size_t)R * (size_t)(we.N_eff >> 2);
  i8rEpiV4K<<<(unsigned)((tot4 + 255) / 256), 256, 0, stream>>>(ci32Scratch, sxScratch, we.sw, Y, R, we.N_eff, alpha, beta);
  return true;
}

// Upfront admission check for BOTH fc1 and fc2 before allocating any scratch or running fc1.
inline bool canRunFfn(const signed char* q1, const float* sc1, int g1,
                      const signed char* q2, const float* sc2, int g2,
                      int R, int C, int F, int layer, size_t scratchBytes,
                      WKey* k1Out = nullptr, WKey* k2Out = nullptr,
                      int* K1eOut = nullptr, int* N1eOut = nullptr, const int** kIdx1Out = nullptr, const int** nIdx1Out = nullptr, int* nh1Out = nullptr,
                      int* K2eOut = nullptr, int* N2eOut = nullptr, const int** kIdx2Out = nullptr, const int** nIdx2Out = nullptr, int* nh2Out = nullptr) {
  State& st = state();
  if (!st.enabled || R <= 0 || R > 65535 || C <= 0 || F <= 0) return false;
  if ((C & 63) != 0 || (F & 63) != 0 || (C & 3) != 0) return false;
  if (st.declineFc2Set && (st.declineFc2Layer == -1 || st.declineFc2Layer == layer)) return false;
  const WKey k1 = makeKey(q1, sc1, g1, C, 2 * F, layer, 1);
  const WKey k2 = makeKey(q2, sc2, g2, F, C, layer, 2);
  int K1e, N1e, nh1, K2e, N2e, nh2;
  const int *kIdx1, *nIdx1, *kIdx2, *nIdx2;
  effectiveDims(C, 2 * F, layer, 1, K1e, N1e, kIdx1, nIdx1, nh1);
  effectiveDims(F, C, layer, 2, K2e, N2e, kIdx2, nIdx2, nh2);
  if ((N1e & 1) != 0 || (N1e >> 1) != K2e || (K2e & 63) != 0 || (K1e & 63) != 0 || (N2e & 3) != 0) return false;
  size_t need = scratchBytes;
  if (st.wcache.find(k1) == st.wcache.end()) need += (size_t)N1e * K1e + (size_t)N1e * sizeof(float);
  if (st.wcache.find(k2) == st.wcache.end()) need += (size_t)N2e * K2e + (size_t)N2e * sizeof(float);
  if (!checkRoom(need)) return false;
  if (k1Out) *k1Out = k1;
  if (k2Out) *k2Out = k2;
  if (K1eOut) *K1eOut = K1e;
  if (N1eOut) *N1eOut = N1e;
  if (kIdx1Out) *kIdx1Out = kIdx1;
  if (nIdx1Out) *nIdx1Out = nIdx1;
  if (nh1Out) *nh1Out = nh1;
  if (K2eOut) *K2eOut = K2e;
  if (N2eOut) *N2eOut = N2e;
  if (kIdx2Out) *kIdx2Out = kIdx2;
  if (nIdx2Out) *nIdx2Out = nIdx2;
  if (nh2Out) *nh2Out = nh2;
  return true;
}

// Single upfront decision for BOTH fc1 and fc2: resolves both weights, shapes, alignment, and combined
// VRAM headroom (including scratch) before running fc1 or skipping swigluK. If declined, writes nothing
// and returns false so the caller runs the ordinary fc1 -> swigluK -> fc2 pair from the start.
inline bool tryRunFfn(cublasHandle_t H, cudaStream_t stream, const __half* xnh,
                      const signed char* q1, const float* sc1, int g1,
                      const signed char* q2, const float* sc2, int g2,
                      float* xOut, int R, int C, int F, float alpha2, float beta2, int layer,
                      signed char* qi8Scratch, float* sxScratch, int* ci32Scratch, size_t scratchBytes = 0) {
  if (!qi8Scratch || !sxScratch || !ci32Scratch) return false;
  WKey k1, k2;
  int K1e, N1e, nh1, K2e, N2e, nh2;
  const int *kIdx1, *nIdx1, *kIdx2, *nIdx2;
  if (!canRunFfn(q1, sc1, g1, q2, sc2, g2, R, C, F, layer, scratchBytes,
                 &k1, &k2, &K1e, &N1e, &kIdx1, &nIdx1, &nh1, &K2e, &N2e, &kIdx2, &nIdx2, &nh2)) {
    return false;
  }
  const WEntry& w1 = ensureWeight(k1, kIdx1, nIdx1, nh1, K1e, N1e, stream);
  const WEntry& w2 = ensureWeight(k2, kIdx2, nIdx2, nh2, K2e, N2e, stream);
  const int fEff = w1.N_eff >> 1;
  const int Rp = ((R + 7) / 8) * 8;
  const int one = 1, zero = 0;

  const size_t smAct = (size_t)w1.K_eff * sizeof(__half);
  rotQuantActRowK<<<Rp, 256, smAct, stream>>>(xnh, qi8Scratch, sxScratch, R, Rp, w1.K_eff);
  CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, w1.N_eff, Rp, w1.K_eff, &one,
                  w1.w_nk, CUDA_R_8I, w1.K_eff, qi8Scratch, CUDA_R_8I, w1.K_eff, &zero,
                  ci32Scratch, CUDA_R_32I, w1.N_eff, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  const size_t smF = (size_t)fEff * sizeof(__half);
  fusedFc1SwigluRotQuantK<<<Rp, 256, smF, stream>>>(ci32Scratch, w1.sw, qi8Scratch, sxScratch, R, Rp, fEff);
  CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, w2.N_eff, Rp, fEff, &one,
                  w2.w_nk, CUDA_R_8I, fEff, qi8Scratch, CUDA_R_8I, fEff, &zero,
                  ci32Scratch, CUDA_R_32I, w2.N_eff, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  const size_t tot4 = (size_t)R * (size_t)(w2.N_eff >> 2);
  i8rEpiV4K<<<(unsigned)((tot4 + 255) / 256), 256, 0, stream>>>(ci32Scratch, sxScratch, w2.sw, xOut, R, w2.N_eff, alpha2, beta2);
  return true;
}

}  // namespace esmc_i8r
#endif  // LF_ESMC_I8R_BUILD
