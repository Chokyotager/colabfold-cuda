// opm_spectral_tu.cu - Standalone TU for CuBeans-evolved Cross-Covariance Spectral Subspace
// Compression of Outer Product Mean (LF_OPM_SPECTRAL).
//
// Gated strictly behind LF_OPM_SPECTRAL (default 0: compiles to empty TU, 0 SASS kernels).
// Formal Bean v0.5.3 spec: af3/src/bean/opm_spectral.bean
//
// Kernels (0 B static SMEM, 0 B spills across sm_75..sm_120a, 0 atomics in reductions,
// live bitwise NaN/Inf detection into pvOvf, 100% CUDA-Graph safe):
//   1. packGramAndInitK : vectorized uint4 cross-covariance rotation (theta = 15 deg,
//                         U1 = ca*L + sb*R, U2 = sb*L + ca*R -> U1*U1^T + U2*U2^T =
//                         L*L^T + R*R^T + 0.5*(L*R^T + R*L^T)) + strided-column Y0 init + pvOvf.
//   2. gramRowStatsK    : deterministic row-mean and diagonal extraction (dynamic SMEM).
//   3. gramStatsReduceK : deterministic 1-CTA grand-mean and trace reduction + pvOvf.
//   4. gramCenterScaleK : mean-preserving centering (I - u u^T) G (I - u u^T) and trace scaling.
//   5. centerColsK      : deterministic per-column mean removal for subspace iterates.
//   6. cholRegDiagK     : deterministic diagonal mean & SPD regularization (eps * mean_diag).
//   7. cholDiagBlock32K : 1-warp 32x32 dynamic-SMEM diagonal-block Cholesky + pvOvf.
//   8. assembleQ16K     : assembles orthonormal FP16 basis Q[S, r] (col 0 = 1/sqrt(S)) + pvOvf.

#include "opm_spectral.h"

#if LF_OPM_SPECTRAL

#include <atomic>
#include <cmath>
#include <cstdint>

namespace opm_spectral {
namespace {

constexpr float kCos15 = 0.9659258262890683f;  // cos(15 deg): ca^2 + sb^2 = 1.0
constexpr float kSin15 = 0.2588190451025207f;  // sin(15 deg): 2*ca*sb   = 0.5
constexpr float kCholEps = 1.0e-3f;
constexpr int kQIter = 2;
constexpr int kCholBlk = 32;

inline size_t align256(size_t n) {
  return (n + 255u) & ~size_t(255u);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
__device__ __forceinline__ uint32_t h2_nonfin(uint32_t u) {
  return (uint32_t)(((u & 0x7c00u) == 0x7c00u) | ((u & 0x7c000000u) == 0x7c000000u));
}

__device__ __forceinline__ uint32_t f32_nonfin(float x) {
  return ((__float_as_uint(x) & 0x7f800000u) == 0x7f800000u) ? 1u : 0u;
}
#endif

// Vectorized uint4 (8-half) packing of stride-4 tokens from L[S, n*32] and R[S, n*32] into
// U[S, 2*Ms] (Ms = nt*32, O=32 => 4 uint4s per token) with exact 15-deg cross-covariance rotation,
// plus strided-column Y0[S, kSub] initialization and live bitwise pvOvf scan.
__global__ void __launch_bounds__(256)
packGramAndInitK(const half* __restrict__ L, const half* __restrict__ R,
                 half* __restrict__ U, float* __restrict__ Y0,
                 int S, int n, int st, int nt, int kSub,
                 unsigned* __restrict__ pvOvf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const int Ms = nt * 32;
  const int U_cols = 2 * Ms;
  const int M = n * 32;
  const int Ms8 = Ms >> 3;         // nt * 4 uint4s per row
  const int M8 = M >> 3;           // n * 4 uint4s per row
  const int U8 = U_cols >> 3;      // 2 * Ms8 uint4s per row
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total8 = (size_t)S * (size_t)Ms8;
  uint32_t bad = 0u;

  if (tid < total8) {
    const int s = (int)(tid / (size_t)Ms8);
    const int j8 = (int)(tid - (size_t)s * (size_t)Ms8);
    const int tok = (j8 >> 2) * st;
    const int ch8 = j8 & 3;
    const size_t src8 = (size_t)s * (size_t)M8 + (size_t)tok * 4u + (size_t)ch8;
    const uint4 lv4 = reinterpret_cast<const uint4*>(L)[src8];
    const uint4 rv4 = reinterpret_cast<const uint4*>(R)[src8];
    bad |= h2_nonfin(lv4.x) | h2_nonfin(lv4.y) | h2_nonfin(lv4.z) | h2_nonfin(lv4.w) |
           h2_nonfin(rv4.x) | h2_nonfin(rv4.y) | h2_nonfin(rv4.z) | h2_nonfin(rv4.w);

    auto rotPair = [](uint32_t lu, uint32_t ru, uint32_t& u1o, uint32_t& u2o, uint32_t& b) {
      const float2 fl = __half22float2(*reinterpret_cast<const __half2*>(&lu));
      const float2 fr = __half22float2(*reinterpret_cast<const __half2*>(&ru));
      const float a0 = __fmaf_rn(kCos15, fl.x, kSin15 * fr.x);
      const float a1 = __fmaf_rn(kCos15, fl.y, kSin15 * fr.y);
      const float c0 = __fmaf_rn(kSin15, fl.x, kCos15 * fr.x);
      const float c1 = __fmaf_rn(kSin15, fl.y, kCos15 * fr.y);
      const __half2 h1 = __floats2half2_rn(a0, a1);
      const __half2 h2 = __floats2half2_rn(c0, c1);
      u1o = *reinterpret_cast<const uint32_t*>(&h1);
      u2o = *reinterpret_cast<const uint32_t*>(&h2);
      b |= h2_nonfin(u1o) | h2_nonfin(u2o);
    };

    uint4 out1, out2;
    rotPair(lv4.x, rv4.x, out1.x, out2.x, bad);
    rotPair(lv4.y, rv4.y, out1.y, out2.y, bad);
    rotPair(lv4.z, rv4.z, out1.z, out2.z, bad);
    rotPair(lv4.w, rv4.w, out1.w, out2.w, bad);

    uint4* dstRow = reinterpret_cast<uint4*>(U) + (size_t)s * (size_t)U8;
    dstRow[j8] = out1;
    dstRow[Ms8 + j8] = out2;
  }

  const size_t yTotal = (size_t)S * (size_t)kSub;
  if (tid < yTotal) {
    const int s = (int)(tid % (size_t)S);
    const int col = (int)(tid / (size_t)S);
    const int halfK = kSub >> 1;
    const bool isR = (col >= halfK);
    const int cidx = isR ? (col - halfK) : col;
    const int cden = isR ? max(1, kSub - halfK) : max(1, halfK);
    const int mCol = (int)(((long long)cidx * (long long)M) / (long long)cden);
    const size_t src = (size_t)s * (size_t)M + (size_t)mCol;
    const float lv = __half2float(L[src]);
    const float rv = __half2float(R[src]);
    const float yv = isR ? __fmaf_rn(kSin15, lv, kCos15 * rv) : __fmaf_rn(kCos15, lv, kSin15 * rv);
    bad |= f32_nonfin(yv);
    Y0[(size_t)col * (size_t)S + (size_t)s] = yv;
  }

  if (pvOvf && __any_sync(0xffffffffu, bad != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(pvOvf, 1u);
  }
#else
  (void)L; (void)R; (void)U; (void)Y0; (void)S; (void)n; (void)st; (void)nt; (void)kSub; (void)pvOvf;
#endif
}

// 100% deterministic row means + diagonal extraction (0 atomics, dynamic SMEM = 256*4 B).
__global__ void __launch_bounds__(256)
gramRowStatsK(const float* __restrict__ G, float* __restrict__ rowMean, float* __restrict__ diagBuf, int S) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  extern __shared__ float sh[];
  const int r = (int)blockIdx.x;
  if (r >= S) return;
  float sum = 0.f;
  for (int c = (int)threadIdx.x; c < S; c += (int)blockDim.x) {
    sum += G[(size_t)c * (size_t)S + (size_t)r];
  }
  sh[threadIdx.x] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if ((int)threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    rowMean[r] = sh[0] / (float)S;
    diagBuf[r] = G[(size_t)r * (size_t)S + (size_t)r];
  }
#else
  (void)G; (void)rowMean; (void)diagBuf; (void)S;
#endif
}

// 100% deterministic 1-CTA grand-mean and trace reduction (dynamic SMEM = 512*4 B) + pvOvf.
__global__ void __launch_bounds__(256)
gramStatsReduceK(const float* __restrict__ rowMean, const float* __restrict__ diagBuf,
                 float* __restrict__ stats, int S, unsigned* __restrict__ pvOvf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  extern __shared__ float sh[];
  float* shM = sh;
  float* shT = sh + 256;
  float sm = 0.f, st = 0.f;
  for (int i = (int)threadIdx.x; i < S; i += (int)blockDim.x) {
    sm += rowMean[i];
    st += diagBuf[i];
  }
  shM[threadIdx.x] = sm;
  shT[threadIdx.x] = st;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if ((int)threadIdx.x < off) {
      shM[threadIdx.x] += shM[threadIdx.x + off];
      shT[threadIdx.x] += shT[threadIdx.x + off];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float gMean = shM[0] / (float)S;
    const float trace = shT[0];
    if (pvOvf && (f32_nonfin(gMean) || f32_nonfin(trace))) {
      atomicOr(pvOvf, 1u);
    }
    stats[0] = gMean;
    stats[1] = fmaxf(trace, 1.0e-6f);
  }
#else
  (void)rowMean; (void)diagBuf; (void)stats; (void)S; (void)pvOvf;
#endif
}

// Mean-preserving centering G <- (S / trace) * (I - u u^T) G (I - u u^T).
__global__ void __launch_bounds__(256)
gramCenterScaleK(float* __restrict__ G, const float* __restrict__ rowMean,
                 const float* __restrict__ stats, int S) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)S * (size_t)S;
  if (idx >= total) return;
  const int r = (int)(idx % (size_t)S);
  const int c = (int)(idx / (size_t)S);
  const float v = G[idx] - rowMean[r] - rowMean[c] + stats[0];
  G[idx] = v * ((float)S / stats[1]);
#else
  (void)G; (void)rowMean; (void)stats; (void)S;
#endif
}

// Deterministic per-column mean removal for Y[S, k] (dynamic SMEM = 256*4 B).
__global__ void __launch_bounds__(256)
centerColsK(float* __restrict__ Y, int S, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  extern __shared__ float sh[];
  const int col = (int)blockIdx.x;
  if (col >= k) return;
  float* yc = Y + (size_t)col * (size_t)S;
  float sum = 0.f;
  for (int s = (int)threadIdx.x; s < S; s += (int)blockDim.x) sum += yc[s];
  sh[threadIdx.x] = sum;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if ((int)threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
    __syncthreads();
  }
  const float mu = sh[0] / (float)S;
  for (int s = (int)threadIdx.x; s < S; s += (int)blockDim.x) yc[s] -= mu;
#else
  (void)Y; (void)S; (void)k;
#endif
}

// Deterministic diagonal mean & SPD regularization of B[k, k] (dynamic SMEM = 256*4 B) + pvOvf.
__global__ void __launch_bounds__(256)
cholRegDiagK(float* __restrict__ B, float* __restrict__ diagMeanOut, int k, float eps,
             unsigned* __restrict__ pvOvf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  extern __shared__ float sh[];
  float s = 0.f;
  uint32_t bad = 0u;
  for (int i = (int)threadIdx.x; i < k; i += (int)blockDim.x) {
    const float d = B[(size_t)i * (size_t)k + (size_t)i];
    bad |= f32_nonfin(d);
    s += fabsf(d);
  }
  sh[threadIdx.x] = s;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if ((int)threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
    __syncthreads();
  }
  const float dmean = fmaxf(sh[0] / (float)k, 1.0e-9f);
  if (threadIdx.x == 0) {
    diagMeanOut[0] = dmean;
    if (pvOvf && f32_nonfin(sh[0])) atomicOr(pvOvf, 1u);
  }
  if (pvOvf && __any_sync(0xffffffffu, bad != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(pvOvf, 1u);
  }
  const float reg = eps * dmean;
  for (int i = (int)threadIdx.x; i < k; i += (int)blockDim.x) {
    B[(size_t)i * (size_t)k + (size_t)i] += reg;
  }
#else
  (void)B; (void)diagMeanOut; (void)k; (void)eps; (void)pvOvf;
#endif
}

// 1-warp 32x32 diagonal-block Cholesky in dynamic SMEM (32 * 33 * 4 B = 4,224 B, 0 B static SMEM) + pvOvf.
__global__ void __launch_bounds__(32)
cholDiagBlock32K(float* __restrict__ B, const float* __restrict__ diagMean, int ld, int j0, int nb,
                 unsigned* __restrict__ pvOvf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  extern __shared__ float smem[];  // [32][33] row-major with +1 stride padding
  const int tid = (int)threadIdx.x;
  uint32_t bad = 0u;
  for (int c = 0; c < nb; ++c) {
    if (tid < nb) {
      const float v = B[(size_t)(j0 + c) * (size_t)ld + (size_t)(j0 + tid)];
      bad |= f32_nonfin(v);
      smem[tid * 33 + c] = v;
    }
  }
  __syncwarp();
  const float minPiv = 1.0e-5f * diagMean[0];
  for (int j = 0; j < nb; ++j) {
    if (tid == 0) {
      const float d = smem[j * 33 + j];
      bad |= f32_nonfin(d);
      smem[j * 33 + j] = sqrtf(fmaxf(d, minPiv));
    }
    __syncwarp();
    const float invP = 1.f / smem[j * 33 + j];
    if (tid > j && tid < nb) {
      smem[tid * 33 + j] *= invP;
    }
    __syncwarp();
    if (tid > j && tid < nb) {
      const float lij = smem[tid * 33 + j];
      for (int c = j + 1; c <= tid; ++c) {
        smem[tid * 33 + c] -= lij * smem[c * 33 + j];
      }
    }
    __syncwarp();
  }
  for (int c = 0; c < nb; ++c) {
    if (tid >= c && tid < nb) {
      B[(size_t)(j0 + c) * (size_t)ld + (size_t)(j0 + tid)] = smem[tid * 33 + c];
    }
  }
  if (pvOvf && __any_sync(0xffffffffu, bad != 0u) && tid == 0) {
    atomicOr(pvOvf, 1u);
  }
#else
  (void)B; (void)diagMean; (void)ld; (void)j0; (void)nb; (void)pvOvf;
#endif
}

// Assemble orthonormal FP16 basis Q16[S, r] (col 0 = 1/sqrt(S), cols 1..r-1 = Y) + live bitwise pvOvf.
__global__ void __launch_bounds__(256)
assembleQ16K(const float* __restrict__ Y, half* __restrict__ Q16, int S, int r,
             unsigned* __restrict__ pvOvf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)S * (size_t)r;
  uint32_t bad = 0u;
  if (idx < total) {
    const int s = (int)(idx % (size_t)S);
    const int col = (int)(idx / (size_t)S);
    const float v = (col == 0) ? rsqrtf((float)S) : Y[(size_t)(col - 1) * (size_t)S + (size_t)s];
    const half hv = __float2half_rn(v);
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(&hv);
    bad = (uint32_t)((bits & 0x7c00u) == 0x7c00u) | f32_nonfin(v);
    Q16[idx] = hv;
  }
  if (pvOvf && __any_sync(0xffffffffu, bad != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(pvOvf, 1u);
  }
#else
  (void)Y; (void)Q16; (void)S; (void)r; (void)pvOvf;
#endif
}

// Coalesced uint4 live bitwise NaN/Inf scan over projected Lc[r, n*32] and Rc[r, n*32]
// (catches both non-finite values in any unstrided token of L/R and any FP16 overflow in Q^T L / Q^T R).
__global__ void __launch_bounds__(256)
scanLrNonFinK(const uint4* __restrict__ Lc8, const uint4* __restrict__ Rc8,
              size_t total8, unsigned* __restrict__ pvOvf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t bad = 0u;
  if (tid < total8) {
    const uint4 a = Lc8[tid];
    const uint4 b = Rc8[tid];
    bad = h2_nonfin(a.x) | h2_nonfin(a.y) | h2_nonfin(a.z) | h2_nonfin(a.w) |
          h2_nonfin(b.x) | h2_nonfin(b.y) | h2_nonfin(b.z) | h2_nonfin(b.w);
  }
  if (pvOvf && __any_sync(0xffffffffu, bad != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(pvOvf, 1u);
  }
#else
  (void)Lc8; (void)Rc8; (void)total8; (void)pvOvf;
#endif
}

static cudaError_t blockedCholLower(cublasHandle_t H, cudaStream_t stream,
                                    float* B, float* diagMean, int k, unsigned* pvOvf) {
  cholRegDiagK<<<1, 256, 256 * sizeof(float), stream>>>(B, diagMean, k, kCholEps, pvOvf);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  const float one = 1.f, negOne = -1.f;
  // Use exact IEEE FP32 (NOT TF32) inside Cholesky Schur-complement updates so high-rank
  // ill-conditioned Gram blocks (k up to 640) never lose positive definiteness.
  for (int j0 = 0; j0 < k; j0 += kCholBlk) {
    const int nb = (j0 + kCholBlk <= k) ? kCholBlk : (k - j0);
    cholDiagBlock32K<<<1, 32, 32 * 33 * sizeof(float), stream>>>(B, diagMean, k, j0, nb, pvOvf);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const int rem = k - (j0 + nb);
    if (rem > 0) {
      float* B11 = B + (size_t)j0 * (size_t)k + (size_t)j0;
      float* B21 = B + (size_t)j0 * (size_t)k + (size_t)(j0 + nb);
      float* B22 = B + (size_t)(j0 + nb) * (size_t)k + (size_t)(j0 + nb);
      if (cublasStrsm(H, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                      rem, nb, &one, B11, k, B21, k) != CUBLAS_STATUS_SUCCESS) {
        return cudaErrorUnknown;
      }
      if (cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_T, rem, rem, nb, &negOne,
                       B21, CUDA_R_32F, k, B21, CUDA_R_32F, k,
                       &one, B22, CUDA_R_32F, k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        return cudaErrorUnknown;
      }
    }
  }
  return cudaSuccess;
}

static cudaError_t cholQrGpu(cublasHandle_t H, cudaStream_t stream,
                             float* Y, float* B, float* diagMean, int S, int k, unsigned* pvOvf) {
  const float one = 1.f, zero = 0.f;
  // Exact FP32 Y^T @ Y preserves SPD conditioning for blocked Cholesky up to k = 640.
  if (cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, k, k, S, &one,
                   Y, CUDA_R_32F, S, Y, CUDA_R_32F, S,
                   &zero, B, CUDA_R_32F, k, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
    return cudaErrorUnknown;
  }
  cudaError_t err = blockedCholLower(H, stream, B, diagMean, k, pvOvf);
  if (err != cudaSuccess) return err;
  if (cublasStrsm(H, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT,
                  S, k, &one, B, k, Y, S) != CUBLAS_STATUS_SUCCESS) {
    return cudaErrorUnknown;
  }
  return cudaSuccess;
}

// Per-device readiness cache: 0 = unchecked, 1 = ready, -1 = not ready.
// Preserves unrelated pending CUDA errors via cudaPeekAtLastError().
static std::atomic<int> gReadyPerDev[64]{};

static bool checkReadyForDevice(int dev) {
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  const int cc = maj * 10 + min;
  if (cc < 75) return false;

  auto okKernel = [cc](const void* fn) -> bool {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (a.numRegs <= 4) return false;
    if (a.binaryVersion < cc && a.ptxVersion < cc && a.ptxVersion < 75) return false;
    return true;
  };
  return okKernel((const void*)packGramAndInitK) &&
         okKernel((const void*)gramRowStatsK) &&
         okKernel((const void*)gramStatsReduceK) &&
         okKernel((const void*)gramCenterScaleK) &&
         okKernel((const void*)centerColsK) &&
         okKernel((const void*)cholRegDiagK) &&
         okKernel((const void*)cholDiagBlock32K) &&
         okKernel((const void*)assembleQ16K) &&
         okKernel((const void*)scanLrNonFinK);
}

}  // namespace

int targetRank(int S, int n, int O, int msaBlk) {
  if (O != 32 || S < kMinS || S > kMaxS || n < kMinN) return 0;
  if (msaBlk < 0 || msaBlk >= 4) return 0;
#if LF_OPM_SPECTRAL >= 2
  // Fast Pareto profile: S=1024 -> [32, 64, 256, 512]
  static constexpr int kNum32[4] = { 1, 2, 8, 16 };
  int r = ((S * kNum32[msaBlk]) / 32);
#else
  // High-fidelity Pareto profile: S=1024 -> [64, 128, 320, 576]
  static constexpr int kNum16[4] = { 1, 2, 5, 9 };
  int r = ((S * kNum16[msaBlk]) / 16);
#endif
  r = ((r + 31) / 32) * 32;
  if (r < 32) r = 32;
  if (r > 640) r = 640;
  if (r > S - 64) return 0;
  return r;
}

bool ready() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return false;
  if (dev < 64) {
    const int cached = gReadyPerDev[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
  }
  const bool ok = checkReadyForDevice(dev);
  if (dev < 64) {
    gReadyPerDev[dev].store(ok ? 1 : -1, std::memory_order_release);
  }
  return ok;
}

size_t workBytes(int S, int n, int r) {
  const int nt = (n + kStride - 1) / kStride;
  const int Ms = nt * 32;
  const int kSub = r - 1;
  size_t off = 0;
  off += align256((size_t)S * (size_t)(2 * Ms) * sizeof(half));   // U
  off += align256((size_t)S * (size_t)S * sizeof(float));          // G
  off += align256((size_t)S * sizeof(float));                      // rowMean
  off += align256((size_t)S * sizeof(float));                      // diagBuf
  off += align256(4u * sizeof(float));                             // stats[2] + diagMean[1]
  off += align256((size_t)S * (size_t)kSub * sizeof(float));       // Y0
  off += align256((size_t)S * (size_t)kSub * sizeof(float));       // Y1
  off += align256((size_t)kSub * (size_t)kSub * sizeof(float));    // B
  off += align256((size_t)S * (size_t)r * sizeof(half));           // Q16
  return off;
}

cudaError_t compress(cublasHandle_t H, cudaStream_t stream, int ccMajor,
                     const half* L, const half* R,
                     int S, int n, int r, float scaleLR,
                     uint8_t* workBuf, half* Lc, half* Rc,
                     unsigned* pvOvf) {
  if (!L || !R || !workBuf || !Lc || !Rc || S < kMinS || S > kMaxS || n < kMinN || r < 32 || r >= S) {
    return cudaErrorInvalidValue;
  }
  const int nt = (n + kStride - 1) / kStride;
  const int Ms = nt * 32;
  const int U_cols = 2 * Ms;
  const int M = n * 32;
  const int kSub = r - 1;

  size_t off = 0;
  auto take = [&](size_t bytes) -> void* {
    void* p = workBuf + off;
    off += align256(bytes);
    return p;
  };
  half*  U       = (half*)take((size_t)S * (size_t)U_cols * sizeof(half));
  float* G       = (float*)take((size_t)S * (size_t)S * sizeof(float));
  float* rowMean = (float*)take((size_t)S * sizeof(float));
  float* diagBuf = (float*)take((size_t)S * sizeof(float));
  float* stats   = (float*)take(4u * sizeof(float));
  float* diagMean = stats + 2;
  float* Y0      = (float*)take((size_t)S * (size_t)kSub * sizeof(float));
  float* Y1      = (float*)take((size_t)S * (size_t)kSub * sizeof(float));
  float* B       = (float*)take((size_t)kSub * (size_t)kSub * sizeof(float));
  half*  Q16     = (half*)take((size_t)S * (size_t)r * sizeof(half));

  // 1. Pack U[S, 2*Ms] (15-deg cross-covariance rotation) + strided-column init Y0[S, kSub]
  const size_t total8 = (size_t)S * (size_t)(Ms >> 3);
  const size_t yTotal = (size_t)S * (size_t)kSub;
  const size_t packWork = (total8 > yTotal) ? total8 : yTotal;
  packGramAndInitK<<<(unsigned)((packWork + 255u) / 256u), 256, 0, stream>>>(
      L, R, U, Y0, S, n, kStride, nt, kSub, pvOvf);
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  // 2. Single symmetric PSD GEMM: G = U1*U1^T + U2*U2^T = L*L^T + R*R^T + 0.5*(L*R^T + R*L^T)
  const float one = 1.f, zero = 0.f;
  if (cublasGemmEx(H, CUBLAS_OP_T, CUBLAS_OP_N, S, S, U_cols, &one,
                   U, CUDA_R_16F, U_cols, U, CUDA_R_16F, U_cols,
                   &zero, G, CUDA_R_32F, S,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
    return cudaErrorUnknown;
  }

  // 3. Deterministic mean-preserving centering & trace normalization of G
  gramRowStatsK<<<S, 256, 256 * sizeof(float), stream>>>(G, rowMean, diagBuf, S);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  gramStatsReduceK<<<1, 256, 512 * sizeof(float), stream>>>(rowMean, diagBuf, stats, S, pvOvf);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  const size_t gElems = (size_t)S * (size_t)S;
  gramCenterScaleK<<<(unsigned)((gElems + 255u) / 256u), 256, 0, stream>>>(G, rowMean, stats, S);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  // 4. q=2 subspace power iterations + blocked 32x32 Cholesky-QR orthonormalization
  const cublasComputeType_t c32 = (ccMajor >= 8) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  const cublasGemmAlgo_t algo32 = (ccMajor >= 8) ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
  float* curY = Y0;
  float* nxtY = Y1;
  centerColsK<<<kSub, 256, 256 * sizeof(float), stream>>>(curY, S, kSub);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  for (int qi = 0; qi < kQIter; ++qi) {
    if (cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, S, kSub, S, &one,
                     G, CUDA_R_32F, S, curY, CUDA_R_32F, S,
                     &zero, nxtY, CUDA_R_32F, S, c32, algo32) != CUBLAS_STATUS_SUCCESS) {
      return cudaErrorUnknown;
    }
    float* tmp = curY; curY = nxtY; nxtY = tmp;
    centerColsK<<<kSub, 256, 256 * sizeof(float), stream>>>(curY, S, kSub);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    err = cholQrGpu(H, stream, curY, B, diagMean, S, kSub, pvOvf);
    if (err != cudaSuccess) return err;

    centerColsK<<<kSub, 256, 256 * sizeof(float), stream>>>(curY, S, kSub);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }

  // 5. Assemble orthonormal FP16 basis Q16[S, r] (col 0 = 1/sqrt(S))
  const size_t qElems = (size_t)S * (size_t)r;
  assembleQ16K<<<(unsigned)((qElems + 255u) / 256u), 256, 0, stream>>>(curY, Q16, S, r, pvOvf);
  err = cudaGetLastError();
  if (err != cudaSuccess) return err;

  // 6. Project Lc = scaleLR * (Q^T L), Rc = scaleLR * (Q^T R) ([r, M] row-major == [M, r] col-major)
  if (cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, M, r, S, &scaleLR,
                   L, CUDA_R_16F, M, Q16, CUDA_R_16F, S,
                   &zero, Lc, CUDA_R_16F, M,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
    return cudaErrorUnknown;
  }
  if (cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, M, r, S, &scaleLR,
                   R, CUDA_R_16F, M, Q16, CUDA_R_16F, S,
                   &zero, Rc, CUDA_R_16F, M,
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
    return cudaErrorUnknown;
  }

  // 7. Live bitwise NaN/Inf scan over all projected (Lc, Rc) outputs into pvOvf
  if (pvOvf) {
    const size_t lr8 = ((size_t)r * (size_t)M) >> 3;
    scanLrNonFinK<<<(unsigned)((lr8 + 255u) / 256u), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(Lc), reinterpret_cast<const uint4*>(Rc), lr8, pvOvf);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

}  // namespace opm_spectral

#endif  // LF_OPM_SPECTRAL
