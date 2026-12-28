// opm_subspace.cuh - CuBeans-Evolved Zero-Atomic Murmur3-Fold Sketched Subspace OPM Compression.
//
// Opt-in ONLY behind LF_OPM_SUBSPACE=0 (compiled out by default) and --approx (lfmath::allowApprox()).
// Compresses MSA contraction depth S -> R (default R=256) via:
//   1. Streaming zero-atomic Murmur3-sign folding of L[S, M] & R[S, M] into Scomb[S, 2*D] (O(S*M)),
//      Frobenius-normalized deterministically (zero atomicAdd -> 0-byte repeat determinism).
//   2. Factored subspace power iteration Y = Scomb @ (Scomb^T @ Q) (O(S*D*R), NO SxS Gram matrix!)
//      orthonormalized via 2-pass Shifted CholeskyQR2 (pure cuBLAS + single-CTA Cholesky+inverse:
//      ZERO cusolver, ZERO CPU sync, 100% CUDA-Graph capture safe, works on sm_75..sm_90!).
//   3. Project Lr = Q^T @ L [R, M] and Rr = Q^T @ R [R, M] (f16 Tensor Cores), feeding directly into
//      the existing OPM contraction GEMM with K=R instead of K=S (4x fewer FLOPs at S=1024; 16-64x
//      on deep MSAs S=4096..16384!).
//
// Formal Bean specification: af3/src/bean/opm_subspace_cholqr2.bean (beanc 0.5.3 verified).
#pragma once

#ifndef LF_OPM_SUBSPACE
#define LF_OPM_SUBSPACE 0
#endif
#ifndef LF_OPM_SUBSPACE_R
#define LF_OPM_SUBSPACE_R 256
#endif
#ifndef LF_OPM_SUBSPACE_D
#define LF_OPM_SUBSPACE_D 2048
#endif
#ifndef LF_OPM_SUBSPACE_PI
#define LF_OPM_SUBSPACE_PI 2
#endif
#ifndef LF_OPM_SUBSPACE_MIN_S
#define LF_OPM_SUBSPACE_MIN_S 512
#endif
#ifndef LF_OPM_SUBSPACE_MIN_N
#define LF_OPM_SUBSPACE_MIN_N 512
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace opm_subspace {

inline constexpr const char* workKey = "opmsubspace.work";
inline constexpr int SUB_R  = LF_OPM_SUBSPACE_R;
inline constexpr int SUB_D  = LF_OPM_SUBSPACE_D;
inline constexpr int SUB_PI = LF_OPM_SUBSPACE_PI;

static_assert(SUB_R >= 32 && SUB_R <= 512 && (SUB_R % 32) == 0,
              "LF_OPM_SUBSPACE_R must be a multiple of 32 in [32, 512]");
static_assert(SUB_D >= 256 && (SUB_D % 256) == 0,
              "LF_OPM_SUBSPACE_D must be a multiple of 256 >= 256");

#if LF_OPM_SUBSPACE || defined(LF_OPM_SUBSPACE_STANDALONE)

__device__ __forceinline__ float murmur_sign(uint32_t j, uint32_t seed) {
  uint32_t h = (j + seed) * 2654435761u;
  h = (h ^ (h >> 16)) * 2246822519u;
  h ^= (h >> 13);
  return (h & 1u) ? 1.0f : -1.0f;
}

// Kernel 1: Zero-atomic 100%-coalesced Murmur3-sign folding of L[S, M] (blockIdx.y=0)
// and R[S, M] (blockIdx.y=1) into Scomb[S, 2*D], plus per-row sum-of-squares for deterministic norm.
// Flags pvOvf=1 if any genuinely nonzero source row cancels to zero during folding (KITE Case 2),
// while leaving genuinely empty/zero rows clean.
__global__ void __launch_bounds__(256)
fold_murmur_lr_k(
    const half* __restrict__ L,
    const half* __restrict__ R,
    float* __restrict__ Scomb,     // [S, 2*D]
    float* __restrict__ rowNorm2,  // [2, S]
    int S, int M, int D, unsigned* pvOvf) {
  const int s = (int)blockIdx.x;
  const int which = (int)blockIdx.y;  // 0 = L, 1 = R
  const int tid = (int)threadIdx.x;
  const half* src = (which == 0 ? L : R) + (size_t)s * M;
  float* dst = Scomb + (size_t)s * (2 * D) + which * D;
  const uint32_t seed = (which == 0) ? 1u : 1000003u;

  float local_ss = 0.0f;
  float local_src_ss = 0.0f;
  bool badSrc = false;
  for (int b = tid; b < D; b += 256) {
    float acc = 0.0f;
    for (int j = b; j < M; j += D) {
      const float x = __half2float(src[j]);
      badSrc |= !isfinite(x);
      local_src_ss = fmaf(x, x, local_src_ss);
      acc += murmur_sign((uint32_t)j, seed) * x;
    }
    dst[b] = acc;
    local_ss = fmaf(acc, acc, local_ss);
  }

  // Deterministic CTA reduction (zero atomics!)
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_ss     += __shfl_xor_sync(0xffffffffu, local_ss, off);
    local_src_ss += __shfl_xor_sync(0xffffffffu, local_src_ss, off);
  }
  __shared__ float sm[8];
  __shared__ float smSrc[8];
  if ((tid & 31) == 0) {
    sm[tid >> 5] = local_ss;
    smSrc[tid >> 5] = local_src_ss;
  }
  const bool anyBadSrc = (__syncthreads_or(badSrc) != 0);
  if (tid < 8) {
    float v = sm[tid], vs = smSrc[tid];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v  += __shfl_xor_sync(0xffu, v, off);
      vs += __shfl_xor_sync(0xffu, vs, off);
    }
    if (tid == 0) {
      rowNorm2[(size_t)which * S + s] = anyBadSrc ? NAN : v;
      // Nonzero source row vanished under sign folding (or nonfinite source) -> flag exact retry!
      if ((anyBadSrc || (vs > 0.0f && !(v > 0.0f))) && pvOvf) atomicExch(pvOvf, 1u);
    }
  }
}

// Kernel 2a: Single-CTA O(S) deterministic reduction of rowNorm2[2, S] -> scales[3] = {invL, invR, anyNz}.
// Avoids O(S^2) redundant reads on deep MSAs (WARP & KITE review).
__global__ void __launch_bounds__(256)
reduce_norm_scales_k(
    const float* __restrict__ rowNorm2,  // [2, S]
    float* __restrict__ scales,          // [3]: invL, invR, anyNz (1.0f if nonzero else 0.0f)
    int S, unsigned* pvOvf) {
  const int tid = (int)threadIdx.x;
  float sumL = 0.0f, sumR = 0.0f;
  for (int i = tid; i < S; i += 256) {
    sumL += rowNorm2[i];
    sumR += rowNorm2[S + i];
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sumL += __shfl_xor_sync(0xffffffffu, sumL, off);
    sumR += __shfl_xor_sync(0xffffffffu, sumR, off);
  }
  __shared__ float smL[8], smR[8];
  if ((tid & 31) == 0) {
    smL[tid >> 5] = sumL;
    smR[tid >> 5] = sumR;
  }
  __syncthreads();
  if (tid < 8) {
    float vl = smL[tid], vr = smR[tid];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      vl += __shfl_xor_sync(0xffu, vl, off);
      vr += __shfl_xor_sync(0xffu, vr, off);
    }
    if (tid == 0) {
      const bool bad = !isfinite(vl) || !isfinite(vr);
      if (bad && pvOvf) atomicExch(pvOvf, 1u);
      scales[0] = bad ? NAN : ((vl > 1e-30f) ? rsqrtf(vl) : 0.0f);
      scales[1] = bad ? NAN : ((vr > 1e-30f) ? rsqrtf(vr) : 0.0f);
      scales[2] = (bad || vl > 1e-30f || vr > 1e-30f) ? 1.0f : 0.0f;
    }
  }
}

// Kernel 2b: Apply global Frobenius normalization to Scomb[S, 2*D] and fold into Q0[S, R].
// Flags pvOvf=1 if any nonzero Scomb row cancels to zero in the 2nd fold (KITE Case 1).
__global__ void __launch_bounds__(256)
norm_and_init_q_k(
    float* __restrict__ Scomb,          // [S, 2*D]
    const float* __restrict__ rowNorm2, // [2, S]
    const float* __restrict__ scales,   // [3]: invL, invR, anyNz
    float* __restrict__ Q0,             // [S, R]
    int S, int D, int R, unsigned* pvOvf) {
  const int s = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const float invL = scales[0];
  const float invR = scales[1];

  float* rowS = Scomb + (size_t)s * (2 * D);
  for (int b = tid; b < D; b += 256) {
    rowS[b]     *= invL;
    rowS[D + b] *= invR;
  }
  __syncthreads();

  // Fold normalized Scomb[s, 0..2D-1] -> Q0[s, 0..R-1] deterministically & track row energy
  float* rowQ = Q0 + (size_t)s * R;
  const int twoD = 2 * D;
  float q_ss = 0.0f;
  for (int c = tid; c < R; c += 256) {
    float acc = 0.0f;
    for (int j = c; j < twoD; j += R) {
      acc += murmur_sign((uint32_t)j, 777u) * rowS[j];
    }
    rowQ[c] = acc;
    q_ss = fmaf(acc, acc, q_ss);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) q_ss += __shfl_xor_sync(0xffffffffu, q_ss, off);
  __shared__ float smQ[8];
  if ((tid & 31) == 0) smQ[tid >> 5] = q_ss;
  __syncthreads();
  if (tid < 8) {
    float v = smQ[tid];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffu, v, off);
    if (tid == 0) {
      const bool sRowNz = (rowNorm2[s] > 0.0f && invL != 0.0f) || (rowNorm2[S + s] > 0.0f && invR != 0.0f);
      if (sRowNz && !(v > 0.0f) && pvOvf) atomicExch(pvOvf, 1u);
    }
  }
}

// Kernel 3: Single-CTA (1024t = 32 warps, warp-per-row, 0 integer divs, SMEM-cached pivot col/row)
// Shifted Cholesky + Triangular Inverse of G[R, R] -> Linv[R, R] (lower triangular).
// Zero cusolver, 4 KB SMEM, unconditionally SPD-safe, 0 B spills!
__global__ void __launch_bounds__(1024)
chol_inv_r_k(
    float* __restrict__ G,     // [R, R] row-major, overwritten with L (lower triangular)
    float* __restrict__ Linv,  // [R, R] row-major output, lower triangular L^{-1}
    const float* __restrict__ scales,  // [3]: invL, invR, anyNz
    int R, float shift, unsigned* pvOvf) {
  const int tid  = (int)threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  __shared__ float smDiag[32];
  __shared__ float smCol[4][512];  // 4-column panel cache (8 KB)
  __shared__ float smRow[4][512];  // 4-row panel cache for triangular inverse (8 KB)
  __shared__ float sInvD;
  __shared__ int sZeroOut;

  // 1. Compute mean diagonal trace & check finite/zero
  float trLoc = 0.0f;
  bool badLoc = false;
  for (int i = tid; i < R; i += 1024) {
    const float d = G[(size_t)i * R + i];
    badLoc |= !isfinite(d);
    trLoc += d;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) trLoc += __shfl_xor_sync(0xffffffffu, trLoc, off);
  if (lane == 0) smDiag[wid] = trLoc;
  const bool anyBad = (__syncthreads_or(badLoc) != 0);

  if (wid == 0) {
    float v = smDiag[lane];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) {
      const float tr = v / (float)R;
      if (anyBad || !isfinite(tr)) {
        if (pvOvf) atomicExch(pvOvf, 1u);
        smDiag[0] = NAN;
        sZeroOut = 2;
      } else if (!(tr > 1e-24f)) {
        if (scales && scales[2] > 0.5f && pvOvf) atomicExch(pvOvf, 1u);
        smDiag[0] = 0.0f;
        sZeroOut = 1;
      } else {
        smDiag[0] = shift * tr;
        sZeroOut = 0;
      }
    }
  }
  __syncthreads();

  const int zMode = sZeroOut;
  if (zMode != 0) {
    const float fill = (zMode == 2) ? NAN : 0.0f;
    const int tot = R * R;
    for (int idx = tid; idx < tot; idx += 1024) Linv[idx] = fill;
    return;
  }

  // 2. Add shift*tr*I to diagonal and initialize Linv = I (warp-per-row, 0 integer divs!)
  const float reg = smDiag[0];
  for (int i = wid; i < R; i += 32) {
    float* rowL = Linv + (size_t)i * R;
    for (int j = lane; j < R; j += 32) {
      rowL[j] = (i == j) ? 1.0f : 0.0f;
    }
    if (lane == 0) G[(size_t)i * R + i] += reg;
  }
  __syncthreads();

  // 3. 4-column blocked right-looking Cholesky G -> L (4x fewer L2 round-trips & barriers!)
  for (int k0 = 0; k0 < R; k0 += 4) {
    const int kb = min(4, R - k0);
    // Factor narrow panel k0..k0+kb-1
    for (int p = 0; p < kb; ++p) {
      const int k = k0 + p;
      if (tid == 0) {
        const float gkk = G[(size_t)k * R + k];
        const float d = sqrtf(fmaxf(gkk, 1e-30f));
        G[(size_t)k * R + k] = d;
        sInvD = 1.0f / d;
      }
      __syncthreads();
      const float invD = sInvD;
      for (int i = k + 1 + tid; i < R; i += 1024) {
        const float v = G[(size_t)i * R + k] * invD;
        G[(size_t)i * R + k] = v;
        smCol[p][i] = v;
      }
      __syncthreads();
      // Update remaining columns inside this narrow 4-col panel only (j in k+1..k0+kb-1)
      for (int q = p + 1; q < kb; ++q) {
        const int j = k0 + q;
        const float ljk = smCol[p][j];
        for (int i = j + tid; i < R; i += 1024) {
          G[(size_t)i * R + j] -= smCol[p][i] * ljk;
        }
      }
      __syncthreads();
    }
    // Rank-4 trailing update on i >= j >= k0 + kb (1 L2 read/write per 4 columns!)
    const int kNext = k0 + kb;
    if (kb == 4 && kNext < R) {
      for (int i = kNext + wid; i < R; i += 32) {
        const float c0 = smCol[0][i], c1 = smCol[1][i], c2 = smCol[2][i], c3 = smCol[3][i];
        float* rowG = G + (size_t)i * R;
        for (int j = kNext + lane; j <= i; j += 32) {
          float g = rowG[j];
          g = fmaf(-c0, smCol[0][j], g);
          g = fmaf(-c1, smCol[1][j], g);
          g = fmaf(-c2, smCol[2][j], g);
          g = fmaf(-c3, smCol[3][j], g);
          rowG[j] = g;
        }
      }
      __syncthreads();
    }
  }

  // 4. 4-row blocked lower-triangular forward elimination: Linv = L^{-1} (4x fewer L2 round-trips!)
  for (int k0 = 0; k0 < R; k0 += 4) {
    const int kb = min(4, R - k0);
    for (int p = 0; p < kb; ++p) {
      const int k = k0 + p;
      const float invD = 1.0f / G[(size_t)k * R + k];
      float* rowK = Linv + (size_t)k * R;
      for (int j = tid; j <= k; j += 1024) {
        const float v = rowK[j] * invD;
        rowK[j] = v;
        smRow[p][j] = v;
      }
      for (int i = k + 1 + tid; i < R; i += 1024) {
        smCol[p][i] = G[(size_t)i * R + k];
      }
      __syncthreads();
      // Update remaining rows inside this 4-row panel only
      for (int q = p + 1; q < kb; ++q) {
        const int i = k0 + q;
        const float lik = smCol[p][i];
        float* rowI = Linv + (size_t)i * R;
        for (int j = tid; j <= k; j += 1024) {
          rowI[j] -= lik * smRow[p][j];
        }
      }
      __syncthreads();
    }
    const int kNext = k0 + kb;
    if (kb == 4 && kNext < R) {
      for (int i = kNext + wid; i < R; i += 32) {
        const float l0 = smCol[0][i], l1 = smCol[1][i], l2 = smCol[2][i], l3 = smCol[3][i];
        float* rowI = Linv + (size_t)i * R;
        for (int j = lane; j < kNext; j += 32) {
          float v = rowI[j];
          if (j <= k0)     v = fmaf(-l0, smRow[0][j], v);
          if (j <= k0 + 1) v = fmaf(-l1, smRow[1][j], v);
          if (j <= k0 + 2) v = fmaf(-l2, smRow[2][j], v);
          v = fmaf(-l3, smRow[3][j], v);
          rowI[j] = v;
        }
      }
      __syncthreads();
    }
  }
}

// Kernel 4: Convert float Q[S, R] -> half Qh[S, R] (checking finiteness -> pvOvf)
__global__ void __launch_bounds__(256)
f32_to_f16_k(const float* __restrict__ src, half* __restrict__ dst, int n, unsigned* pvOvf) {
  const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
  bool bad = false;
  if (idx < n) {
    const float v = src[idx];
    bad = !isfinite(v);
    dst[idx] = __float2half(v);
  }
  if (__any_sync(0xffffffffu, bad) && ((int)threadIdx.x & 31) == 0 && pvOvf) atomicExch(pvOvf, 1u);
}

struct WorkspaceViews {
  half*  Lr;        // [R, M]
  half*  Rr;        // [R, M]
  float* Scomb;     // [S, 2*D]
  float* rowNorm2;  // [2, S]
  float* scales;    // [3]: invL, invR, anyNz
  float* Q;         // [S, R]
  float* Y;         // [S, R]
  float* Z;         // [2*D, R]
  float* G;         // [R, R]
  float* Linv;      // [R, R]
  half*  Qh;        // [S, R]
  size_t totalBytes;
};

inline constexpr size_t align256(size_t b) { return (b + 255u) & ~size_t(255u); }

inline WorkspaceViews layoutViews(char* base, int S, int M, int R = SUB_R, int D = SUB_D) {
  WorkspaceViews v{};
  size_t cur = 0;
  auto alloc = [&](size_t bytes) -> char* {
    char* p = base ? (base + cur) : nullptr;
    cur = align256(cur + bytes);
    return p;
  };
  v.Lr       = reinterpret_cast<half*>(alloc((size_t)R * M * sizeof(half)));
  v.Rr       = reinterpret_cast<half*>(alloc((size_t)R * M * sizeof(half)));
  v.Scomb    = reinterpret_cast<float*>(alloc((size_t)S * (2 * D) * sizeof(float)));
  v.rowNorm2 = reinterpret_cast<float*>(alloc((size_t)2 * S * sizeof(float)));
  v.scales   = reinterpret_cast<float*>(alloc(4 * sizeof(float)));
  v.Q        = reinterpret_cast<float*>(alloc((size_t)S * R * sizeof(float)));
  v.Y        = reinterpret_cast<float*>(alloc((size_t)S * R * sizeof(float)));
  v.Z        = reinterpret_cast<float*>(alloc((size_t)(2 * D) * R * sizeof(float)));
  v.G        = reinterpret_cast<float*>(alloc((size_t)R * R * sizeof(float)));
  v.Linv     = reinterpret_cast<float*>(alloc((size_t)R * R * sizeof(float)));
  v.Qh       = reinterpret_cast<half*>(alloc((size_t)S * R * sizeof(half)));
  v.totalBytes = cur;
  return v;
}

inline cublasStatus_t runSubspaceCore(
    cublasHandle_t handle, cudaStream_t stream,
    const half* L, const half* Rmat, int S, int M,
    WorkspaceViews& v, unsigned* pvOvf,
    int R = SUB_R, int D = SUB_D, int pi = SUB_PI) {
  const float one = 1.0f, zero = 0.0f;
  // 1. Streaming zero-atomic Murmur3 fold of L & R -> Scomb[S, 2*D] + rowNorm2[2, S]
  fold_murmur_lr_k<<<dim3((unsigned)S, 2u), 256, 0, stream>>>(L, Rmat, v.Scomb, v.rowNorm2, S, M, D, pvOvf);
  // 2a. Single-CTA O(S) deterministic reduction -> scales[3] = {invL, invR, anyNz}
  reduce_norm_scales_k<<<1, 256, 0, stream>>>(v.rowNorm2, v.scales, S, pvOvf);
  // 2b. Apply global norm + fold Scomb -> Q0[S, R] (checks 2nd-fold cancellation -> pvOvf)
  norm_and_init_q_k<<<(unsigned)S, 256, 0, stream>>>(v.Scomb, v.rowNorm2, v.scales, v.Q, S, D, R, pvOvf);

  // Helper: Shifted CholeskyQR (nPass=1 for intermediate power steps, nPass=2 for final orthonormal Q!)
  // Returns the pointer holding the orthonormalized matrix (either Qbuf or Ybuf).
  auto cholQR = [&](float* Qbuf, float* Ybuf, int nPass, float*& outPtr) -> cublasStatus_t {
    const float shifts[2] = {1e-3f, 1e-6f};
    float* cur = Qbuf;
    float* nxt = Ybuf;
    for (int pass = 0; pass < nPass; ++pass) {
      cublasStatus_t st = cublasGemmEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_T, R, R, S, &one,
          cur, CUDA_R_32F, R, cur, CUDA_R_32F, R, &zero,
          v.G, CUDA_R_32F, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      chol_inv_r_k<<<1, 1024, 0, stream>>>(v.G, v.Linv, v.scales, R, shifts[pass], pvOvf);
      st = cublasGemmEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, R, S, R, &one,
          v.Linv, CUDA_R_32F, R, cur, CUDA_R_32F, R, &zero,
          nxt, CUDA_R_32F, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      if (st != CUBLAS_STATUS_SUCCESS) return st;
      float* tmp = cur; cur = nxt; nxt = tmp;
    }
    outPtr = cur;
    return CUBLAS_STATUS_SUCCESS;
  };

  float* qCur = v.Q;
  float* qTmp = v.Y;
  // Initial orthonormalization: 1-pass if pi > 0, else 2-pass
  cublasStatus_t st = cholQR(qCur, qTmp, (pi > 0) ? 1 : 2, qCur);
  if (st != CUBLAS_STATUS_SUCCESS) return st;
  qTmp = (qCur == v.Q) ? v.Y : v.Q;

  // 3. Factored subspace power iterations: Z = Scomb^T @ Q, Y = Scomb @ Z, Q = cholQR(Y)
  for (int it = 0; it < pi; ++it) {
    st = cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, R, 2 * D, S, &one,
        qCur, CUDA_R_32F, R, v.Scomb, CUDA_R_32F, 2 * D, &zero,
        v.Z, CUDA_R_32F, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    st = cublasGemmEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, R, S, 2 * D, &one,
        v.Z, CUDA_R_32F, R, v.Scomb, CUDA_R_32F, 2 * D, &zero,
        qTmp, CUDA_R_32F, R, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    const int nPass = (it + 1 == pi) ? 2 : 1;
    st = cholQR(qTmp, qCur, nPass, qCur);
    if (st != CUBLAS_STATUS_SUCCESS) return st;
    qTmp = (qCur == v.Q) ? v.Y : v.Q;
  }

  // 4. Cast Q[S, R] -> Qh[S, R] (f16) and project Lr = Qh^T @ L, Rr = Qh^T @ R
  const int nQ = S * R;
  f32_to_f16_k<<<(unsigned)((nQ + 255) / 256), 256, 0, stream>>>(qCur, v.Qh, nQ, pvOvf);

  // Lr = Qh^T @ L -> col-major Lr^T = L^T @ Qh = opN(L^T, M x S) * opT(Qh^T, R x S)
  st = cublasGemmEx(
      handle, CUBLAS_OP_N, CUBLAS_OP_T, M, R, S, &one,
      L, CUDA_R_16F, M, v.Qh, CUDA_R_16F, R, &zero,
      v.Lr, CUDA_R_16F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (st != CUBLAS_STATUS_SUCCESS) return st;
  st = cublasGemmEx(
      handle, CUBLAS_OP_N, CUBLAS_OP_T, M, R, S, &one,
      Rmat, CUDA_R_16F, M, v.Qh, CUDA_R_16F, R, &zero,
      v.Rr, CUDA_R_16F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  return st;
}

#endif  // LF_OPM_SUBSPACE || LF_OPM_SUBSPACE_STANDALONE

#ifndef LF_OPM_SUBSPACE_STANDALONE

struct Plan {
  bool active = false;
  const half* Lr = nullptr;
  const half* Rr = nullptr;
  int R = 0;
};

inline Plan compress(const half* L, const half* Rmat, int n, int O, int S, int qlo, int qhi, bool isSharded) {
  Plan p{};
#if LF_OPM_SUBSPACE
  constexpr int minS = (LF_OPM_SUBSPACE_MIN_S > 2 * SUB_R) ? LF_OPM_SUBSPACE_MIN_S : (2 * SUB_R);
  if (isSharded || qlo != 0 || qhi != n || O != 32 || S < minS || n < LF_OPM_SUBSPACE_MIN_N) return p;
  if (SCRATCH_NS || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || !lfmath::allowApprox()) return p;
  if (!L || !Rmat) return p;
  const int M = n * O;
  const WorkspaceViews sz = layoutViews(nullptr, S, M, SUB_R, SUB_D);
  const size_t bytes = sz.totalBytes;
  if (capturingNow()) {
    auto held = SCRATCH.find(workKey);
    if (!fl90::PV_HACC_USED || held == SCRATCH.end() || !held->second.first || held->second.second < bytes) return p;
  }
  if (!leverForScratch(workKey, {{workKey, bytes}})) return p;
  char* work = scratch<char>(workKey, bytes, false);
  if (!work) {
    LEVERS[workKey].taken = false;
    SCRATCH_ASKED.erase(workKey);
    return p;
  }
  unsigned* ovf = fl90::pvOvfDev();
  fl90::PV_HACC_USED = true;
  WorkspaceViews v = layoutViews(work, S, M, SUB_R, SUB_D);
  CB(runSubspaceCore(H, STREAM, L, Rmat, S, M, v, ovf, SUB_R, SUB_D, SUB_PI));
  p.active = true;
  p.Lr = v.Lr;
  p.Rr = v.Rr;
  p.R = SUB_R;
  return p;
#else
  (void)L; (void)Rmat; (void)n; (void)O; (void)S; (void)qlo; (void)qhi; (void)isSharded;
  return p;
#endif
}

#endif  // LF_OPM_SUBSPACE_STANDALONE

}  // namespace opm_subspace
