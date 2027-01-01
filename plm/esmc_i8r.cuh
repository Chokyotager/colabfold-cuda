// plm/esmc_i8r.cuh - Opt-in approximate RHad64 INT8 (IMMA.16832) direct-from-resident-codes GEMM path
// for ESM-C (sm_80/sm_86, and optional on other Ampere+ cards where TOWER_FP8 is off).
//
// Two independently switchable runtime env flags (both default OFF; zero behavior change when unset):
//   LF_ESMC_I8R=1                   Enable RHad64 + per-row symmetric INT8 IMMA.16832 + fused fc1->SwiGLU->RHad64->I8
//                                   (eliminates expandColumnsInt8V16K; approximate).
//   LF_ESMC_I8R_COMPACT=<mask.bin>  With LF_ESMC_I8R=1, load a frozen uint8[layers, ffn] static dead-channel mask
//                                   (1=dead) and physically compact L00..L26 fc1/fc2 to align64(alive) dense GEMMs.
//
// Formal CuBeans .bean specs: CuBeans/pfkernels/esmc_fc1_swiglu_compact.bean & esmc_fc2_imma_res.bean.
// Note: 4-bit (IMMA.16864) is intentionally excluded and kept separate.
#pragma once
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
  // SplitMix64 hash of index 0..63 with fixed seed 0x9e3779b97f4a7c15ULL (no global memory load!)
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
__global__ void fusedFc1SwigluRotQuantK(const int* __restrict__ C1, const float* __restrict__ SX1,
                                        const float* __restrict__ SW1, signed char* __restrict__ Q2,
                                        float* __restrict__ SX2, int R, int Rp, int F_eff)
#if LF_OWN(0)
{
  const int row = blockIdx.x;
  if (row >= Rp) return;
  if (row >= R) {
    int4* q4 = reinterpret_cast<int4*>(Q2 + (size_t)row * F_eff);
    const int f16 = F_eff >> 4;
    for (int i = threadIdx.x; i < f16; i += blockDim.x) q4[i] = make_int4(0, 0, 0, 0);
    if (threadIdx.x == 0) SX2[row] = 0.f;
    return;
  }
  extern __shared__ __half sm_i8r[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int nb = F_eff >> 6;
  const float sx1 = SX1[row];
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
  if (threadIdx.x == 0) SX2[row] = sc;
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

struct WEntry {
  signed char* w_nk = nullptr;
  float* sw = nullptr;
  int K_eff = 0, N_eff = 0;
};

struct LayerComp {
  int F_kept = 0;
  int* idx_dev = nullptr;
};

struct State {
  bool inited = false;
  bool enabled = false;
  bool compact = false;
  int compactLayers = 0;
  int compactFfn = 0;
  std::vector<LayerComp> lcomp;
  std::unordered_map<const signed char*, WEntry> wcache;
  int fusedLayer = -1;
  int fusedFeff = 0;
  int curLayer = -1;
  int maxK = 0;
  int maxN = 0;
  bool logged = false;
};

inline State& state() {
  static State s;
  return s;
}

inline void ensureInit(int layers, int ffn) {
  State& st = state();
  if (st.inited) return;
  st.inited = true;
  const char* ev = getenv("LF_ESMC_I8R");
  if (!ev || !ev[0] || ev[0] == '0') return;
  // Works on sm_80/sm_86 (and any sm_80+ where TOWER_FP8 is off).
  if (ccOf() < 80) {
    fprintf(stderr, "LF_ESMC_I8R: requires sm_80+ (found sm_%d), staying on stock path\n", ccOf());
    return;
  }
  st.enabled = true;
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

inline bool canRunGemm(int K, int N, const signed char* q) {
  State& st = state();
  if (!st.enabled || (K & 63) != 0 || (N & 3) != 0) return false;
  if (st.wcache.find(q) != st.wcache.end()) return true;
  // Require enough free VRAM for the weight copy + safety headroom (1 GB).
  size_t freeB = 0, totalB = 0;
  if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess) return false;
  const size_t need = (size_t)K * N + (size_t)N * 4 + (1ULL << 30);
  if (freeB < need) {
    if (!st.logged) {
      st.logged = true;
      fprintf(stderr, "LF_ESMC_I8R: insufficient free VRAM (%zu MB < %zu MB), falling back to stock FP16\n",
              freeB >> 20, need >> 20);
    }
    st.enabled = false;
    return false;
  }
  return true;
}

inline const WEntry& getWeight(const signed char* q, const float* sc, int g,
                               int K, int N, int layer, bool isFc1, bool isFc2, cudaStream_t stream) {
  State& st = state();
  auto it = st.wcache.find(q);
  if (it != st.wcache.end()) return it->second;
  WEntry e;
  e.K_eff = K; e.N_eff = N;
  const int* kIdx = nullptr;
  const int* nIdx = nullptr;
  int nHalf = 0;
  if (st.compact && layer >= 0 && layer < (int)st.lcomp.size() && st.lcomp[layer].F_kept > 0) {
    const int fk = st.lcomp[layer].F_kept;
    if (isFc1 && N == 2 * st.compactFfn) { e.N_eff = 2 * fk; nIdx = st.lcomp[layer].idx_dev; nHalf = fk; }
    else if (isFc2 && K == st.compactFfn) { e.K_eff = fk; kIdx = st.lcomp[layer].idx_dev; }
  }
  CK(cudaMalloc(&e.w_nk, (size_t)e.N_eff * e.K_eff));
  CK(cudaMalloc(&e.sw, (size_t)e.N_eff * sizeof(float)));
  const size_t sm = (size_t)e.K_eff * sizeof(float);
  if (sm > 49152) CK(cudaFuncSetAttribute(rotQuantWNkGatherK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
  rotQuantWNkGatherK<<<e.N_eff, 256, sm, stream>>>(q, sc, g, e.w_nk, e.sw, K, N, e.K_eff, e.N_eff, kIdx, nIdx, nHalf);
  if (!st.logged) {
    st.logged = true;
    fprintf(stderr, "LF_ESMC_I8R: active (approximate RHad64 INT8 IMMA.16832, compact=%d)\n", (int)st.compact);
  }
  return st.wcache.emplace(q, e).first->second;
}

inline bool runGemm(cublasHandle_t H, cudaStream_t stream, const __half* xh,
                    const signed char* q, const float* sc, int g,
                    float* Y, int R, int K, int N, float beta, float alpha,
                    int layer, const std::string& wname,
                    signed char* qi8Scratch, float* sxScratch, int* ci32Scratch) {
  if (!canRunGemm(K, N, q)) return false;
  const bool isFc1 = wname.find("fc1") != std::string::npos;
  const bool isFc2 = wname.find("fc2") != std::string::npos;
  const WEntry& we = getWeight(q, sc, g, K, N, layer, isFc1, isFc2, stream);
  const int Rp = ((R + 7) / 8) * 8;
  const int one = 1, zero = 0;
  State& st = state();

  if (isFc2 && st.fusedLayer == layer) {
    const int fEff = st.fusedFeff;
    st.fusedLayer = -1;
    CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, we.N_eff, Rp, fEff, &one,
                    we.w_nk, CUDA_R_8I, fEff, qi8Scratch, CUDA_R_8I, fEff, &zero,
                    ci32Scratch, CUDA_R_32I, we.N_eff, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    const size_t tot4 = (size_t)R * (size_t)(we.N_eff >> 2);
    i8rEpiV4K<<<(unsigned)((tot4 + 255) / 256), 256, 0, stream>>>(ci32Scratch, sxScratch, we.sw, Y, R, we.N_eff, alpha, beta);
    return true;
  }

  const size_t smAct = (size_t)we.K_eff * sizeof(__half);
  rotQuantActRowK<<<Rp, 256, smAct, stream>>>(xh, qi8Scratch, sxScratch, R, Rp, we.K_eff);
  CB(cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, we.N_eff, Rp, we.K_eff, &one,
                  we.w_nk, CUDA_R_8I, we.K_eff, qi8Scratch, CUDA_R_8I, we.K_eff, &zero,
                  ci32Scratch, CUDA_R_32I, we.N_eff, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  if (isFc1) {
    const int fEff = we.N_eff >> 1;
    const size_t smF = (size_t)fEff * sizeof(__half);
    fusedFc1SwigluRotQuantK<<<Rp, 256, smF, stream>>>(ci32Scratch, sxScratch, we.sw, qi8Scratch, sxScratch, R, Rp, fEff);
    st.fusedLayer = layer;
    st.fusedFeff = fEff;
    return true;
  }
  const size_t tot4 = (size_t)R * (size_t)(we.N_eff >> 2);
  i8rEpiV4K<<<(unsigned)((tot4 + 255) / 256), 256, 0, stream>>>(ci32Scratch, sxScratch, we.sw, Y, R, we.N_eff, alpha, beta);
  return true;
}

inline bool fusedReadyFor(int layer) {
  return state().enabled && state().fusedLayer == layer;
}

}  // namespace esmc_i8r
