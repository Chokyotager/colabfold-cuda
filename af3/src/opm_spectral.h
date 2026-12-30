// opm_spectral.h - Opt-in CuBeans-evolved Cross-Covariance Spectral Subspace Compression
// for Outer Product Mean (LF_OPM_SPECTRAL, sm_75..sm_120a).
//
// Default OFF (-DLF_OPM_SPECTRAL=0): compiles to empty inline stubs with 0 SASS kernels.
// Enable with --define=LF_OPM_SPECTRAL=1 (balanced [64,128,320,576] @ S=1024) or =2 (fast [32,64,256,512]).
// Runtime gated by --approx + haccAllowed() + !PV_HACC_OFF && !PV_HACC_HOLD + live bitwise pvOvf.
// Formal Bean v0.5.3 spec: af3/src/bean/opm_spectral.bean
// Standalone TU:           af3/src/opm_spectral_tu.cu
#pragma once

#include <cstddef>
#include <cstdint>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_OPM_SPECTRAL
#define LF_OPM_SPECTRAL 0
#endif

namespace opm_spectral {

// Conservative supported MSA depth & length bounds:
//   - S in [512, 2048]: keeps G[S, S] <= 16 MiB and avoids compressing shallow MSAs.
//   - n >= 256: ensures OPM contraction GEMM dominates basis + projection overhead.
//   - O == 32: standard AF3/OpenBind-0/Boltz-2/Protenix-2 outer channels.
constexpr int kMinS = 512;
constexpr int kMaxS = 2048;
constexpr int kMinN = 256;
constexpr int kStride = 4;

// Exact power-of-2 Cauchy-Schwarz pre-scale exponent for Q^T L and Q^T R:
// Since ||Q[:, k]||_2 == 1, |(Q^T L)[k, m]| <= sqrt(S) * max_s |L[s, m]|.
// Scaling both Lc and Rc by 2^-shLR with shLR = ceil(0.5 * log2(S)) guarantees
// |Lc[k, m]| <= max_s |L[s, m]| (impossible to overflow FP16 for any finite input),
// and the contraction GEMM absorbs 2^(2*shLR) exactly in FP32 accumulation.
inline int projShift(int S) {
  int sh = 0;
  int p = 1;
  while (p < S) { p <<= 2; ++sh; }
  return sh;
}

#if LF_OPM_SPECTRAL

// CuBeans PT-EMC evolved per-block target rank r_b (multiple of 32).
// Returns 0 if this block/shape should take the exact stock full-S path.
int targetRank(int S, int n, int O, int msaBlk);

// Verify all device kernels compiled cleanly for the active CUDA device (per-device cached,
// preserves any unrelated pending CUDA error via cudaPeekAtLastError).
bool ready();

// Scratch workspace bytes required by compress() (all 256-byte aligned sub-buffers).
size_t workBytes(int S, int n, int r);

// Build cross-covariance spectral basis Q[S, r] (100% CUDA-Graph safe, zero atomics, zero host sync)
// and project Lc = scaleLR * (Q^T L), Rc = scaleLR * (Q^T R) ([r, n*32] row-major half) with
// live bitwise NaN/Inf scan into pvOvf. Returns any CUDA/cuBLAS error as cudaError_t.
cudaError_t compress(cublasHandle_t H, cudaStream_t stream, int ccMajor,
                     const half* L, const half* R,
                     int S, int n, int r, float scaleLR,
                     uint8_t* workBuf, half* Lc, half* Rc,
                     unsigned* pvOvf);

#else

inline int targetRank(int, int, int, int) { return 0; }
inline bool ready() { return false; }
inline size_t workBytes(int, int, int) { return 0; }
inline cudaError_t compress(cublasHandle_t, cudaStream_t, int, const half*, const half*,
                            int, int, int, float, uint8_t*, half*, half*, unsigned*) {
  return cudaSuccess;
}

#endif

}  // namespace opm_spectral
