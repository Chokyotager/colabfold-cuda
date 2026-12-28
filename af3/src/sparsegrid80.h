// sparsegrid80.h - Evolved O(N^2 K) block-sparse triangle ("grid") attention for Ampere/Ada (sm_80+).
//
// Opt-in ONLY under --approx (lfmath::allowApprox()); default --approx=0 is completely untouched.
// Separate translation unit (sparsegrid80_tu.cu) so af3.cu's SASS is untouched when compiled out.
// No runtime env knobs or dlopen: controlled strictly by compile-time --define switches.
//
// Algorithm (open-ended evolved selector + zero-copy Direct-QKVg Bean v0.5.3 Tensor Core kernel):
//   For each (row-group g of RB=8 rows, head h in 0..3, query block qb of QB=32 tokens), score every
//   key block kb of BK=8 tokens with:
//     score(kb) = (dot(Q_mean, K_norm_wmean) + 0.45 * r_q * r_k) * scale
//               + 1.0 * b_lse(B) + 3.0 * b_prob_mass(B; T=1.25) + 0.35 * relu(b_mean(B))
//   Select top K_KEEP/BK key blocks (ascending order), pack contiguous PairBias_sel[G, H, N, K_KEEP],
//   and run the zero-spill Bean v0.5.3 Tensor Core kernel (af3/src/bean/pf_tri_dqkvg_cbias_rb8_bk8.bean)
//   directly on gridIn128's [rows, N, 16, 32] QKVg buffer -> [rows, N, 4, 32] gated output.
//
// Early blocks (.blocks.0. .. .blocks.<SKIP_BLOCKS-1>.) remain dense on every pass and recycle
// (stateless check on module prefix; no cross-recycle skipping).
//
// Compile-time switches (pass via build.sh --define=NAME=VALUE):
//   LF_SPARSE_GRID80             : 1 (active under --approx, on the cards and models below) or 0 (compiled out)
//   LF_SPARSE_GRID80_FAST_SELECTOR : 0 restores the original pooling and key selection kernels
//   LF_SPARSE_GRID80_K           : kept keys per query block, multiple of 8 (default 128)
//   LF_SPARSE_GRID80_MIN_N       : minimum sequence length N to activate (default 600)
//   LF_SPARSE_GRID80_MIN_A100    : the same on an A100 (default 1100)
//   LF_SPARSE_GRID80_SM80        : 1 opts in sm_80 (A100/A30) under --approx for FoldBench-scored models only (OpenBind-0, Boltz-2; default 0)
//   LF_SPARSE_GRID80_MIN_SM80    : minimum sequence length N when LF_SPARSE_GRID80_SM80=1 (default 600)
//   LF_SPARSE_GRID80_SKIP_BLOCKS : leading blocks kept dense per pass/recycle (default 2)
//   LF_SPARSE_GRID80_OTHER       : 1 also takes A100, RTX 40 (16-bit when !f8) and every model of four heads of 32 (default 0: not scored)
//   LF_SPARSE_GRID80_ALL_SM80    : 0 (default: RTX 30, sm_86, alone),
//                                  1 (also allow Hopper/Blackwell >= sm_80 when !f8 && !GATE_OUT.in)
//   LF_SPARSE_GRID80_ANISO       : 0 (default: upstream bias-gather path),
//                                  1 (CuBeans-evolved Anisotropic Per-Channel (mean + 1.5*std) Envelope:
//                                     single-pass Q/K pooling with FP16-packed 64-dim envelope, drops isotropic
//                                     radii + b_pm softmax + 228 MB grid.sp.pbsel bias gather, direct-bias exp2f
//                                     TC attention with exact k < N partial-tail masking; 0 B spills, sm_80 & sm_86)
//   LF_SPARSE_GRID80_ANISO_STRIDE: row-sampling stride inside each RB=8 group (1 default: all 8 rows in 1 pass,
//                                  zero skipped single-token ligands/metals; 2 or 4 also valid)
//   LF_SPARSE_GRID80_WIDE_SM80   : 1 enables zero-PairBias_sel pure-16-bit Tensor Core sparse grid attention on
//                                  sm_80 (A100/A30) under --approx for H in [4..16], D=32 (both FP16 and BF16
//                                  pair/output, incl. OpenDDE structural.refine); default 1, for the models
//                                  that kept FoldBench alone (af3.cu: OpenBind-0, Boltz-2).
//   LF_SPARSE_GRID80_WIDE_MIN_N  : minimum N for LF_SPARSE_GRID80_WIDE_SM80 (default 600)
//   LF_SPARSE_GRID80_WIDE_K      : kept keys for wide kernel when N <= 1536, multiple of 64 in [64, 256] (default 128)
//   LF_SPARSE_GRID80_WIDE_K_LONG : kept keys for wide kernel when N > 1536 (e.g. 2x structural.refine),
//                                  multiple of 64 in [64, 256] (default 192)
//   LF_SPARSE_GRID80_WIDE_HYB_EXP: HFMA2 minimax exp2 offload in wide kernel: 0=off, 1=25%, 2=50% (default 2)
//   LF_SPARSE_GRID80_WIDE_SM86   : 1 also permits sm_86 testing of wide kernel (default 0)
//   LF_SPARSE_GRID80_LM8         : 0 (default: upstream sparsegrid80),
//                                  1 (CuBeans-evolved QB=16, RB=8, K=64 + M=8 Coarse Landmark-Background attention:
//                                     fused 1-pass Q/K/V/LM8 pooler, zero PairBias_sel gather, 1 extra BK=8 TC landmark
//                                     tile weighted by exact log2(unsel_cnt[m]), SKIP_BLOCKS=0 by default; 0 B spills)
//   LF_SPARSE_GRID80_QB16_RB     : row-group size for QB16/LM8 path in {1, 2, 4, 8} (default 8)
//   LF_SPARSE_GRID80_QB16_K      : kept keys for QB16/LM8 path, multiple of 8 in [32, 256] (default 64)
#pragma once
#ifndef LF_SPARSE_GRID80
#define LF_SPARSE_GRID80 1
#endif
#ifndef LF_SPARSE_GRID80_ANISO
#define LF_SPARSE_GRID80_ANISO 0
#endif
#ifndef LF_SPARSE_GRID80_LM8
#define LF_SPARSE_GRID80_LM8 0
#endif
#ifndef LF_SPARSE_GRID80_QB16
#define LF_SPARSE_GRID80_QB16 LF_SPARSE_GRID80_LM8
#endif
#ifndef LF_SPARSE_GRID80_QB16_RB
#if LF_SPARSE_GRID80_LM8
#define LF_SPARSE_GRID80_QB16_RB 8
#else
#define LF_SPARSE_GRID80_QB16_RB 4
#endif
#endif
#ifndef LF_SPARSE_GRID80_QB16_K
#define LF_SPARSE_GRID80_QB16_K 64
#endif
#ifndef LF_SPARSE_GRID80_ANISO_STRIDE
#define LF_SPARSE_GRID80_ANISO_STRIDE 1
#endif
#ifndef LF_SPARSE_GRID80_OTHER
#define LF_SPARSE_GRID80_OTHER 0
#endif
#ifndef LF_SPARSE_GRID80_SM80
#define LF_SPARSE_GRID80_SM80 0
#endif
#ifndef LF_SPARSE_GRID80_K
#define LF_SPARSE_GRID80_K 128
#endif
#ifndef LF_SPARSE_GRID80_MIN_N
#define LF_SPARSE_GRID80_MIN_N 600
#endif
// (an A100's dense kernel holds longer: with the sparse one OpenBind-0's trunk +14, +5, -1, -11% at 600, 800, 1,000, 1,400
// tokens, Boltz-2's +10, +5, 0, -9%)
#ifndef LF_SPARSE_GRID80_MIN_A100
#define LF_SPARSE_GRID80_MIN_A100 1100
#endif
#ifndef LF_SPARSE_GRID80_MIN_SM80
#define LF_SPARSE_GRID80_MIN_SM80 600
#endif
#ifndef LF_SPARSE_GRID80_SKIP_BLOCKS
#if LF_SPARSE_GRID80_LM8
#define LF_SPARSE_GRID80_SKIP_BLOCKS 0
#else
#define LF_SPARSE_GRID80_SKIP_BLOCKS 2
#endif
#endif
#ifndef LF_SPARSE_GRID80_ALL_SM80
#define LF_SPARSE_GRID80_ALL_SM80 0
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SM80
#define LF_SPARSE_GRID80_WIDE_SM80 1
#endif
#ifndef LF_SPARSE_GRID80_WIDE_MIN_N
#define LF_SPARSE_GRID80_WIDE_MIN_N 600
#endif
#ifndef LF_SPARSE_GRID80_WIDE_K
#define LF_SPARSE_GRID80_WIDE_K 128
#endif
#ifndef LF_SPARSE_GRID80_WIDE_K_LONG
#define LF_SPARSE_GRID80_WIDE_K_LONG 192
#endif
#ifndef LF_SPARSE_GRID80_WIDE_HYB_EXP
#define LF_SPARSE_GRID80_WIDE_HYB_EXP 2
#endif
#ifndef LF_SPARSE_GRID80_WIDE_SM86
#define LF_SPARSE_GRID80_WIDE_SM86 0
#endif

#if LF_SPARSE_GRID80
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sparsegrid80 {
#if LF_SPARSE_GRID80_QB16
constexpr int QB = 16;
constexpr int BK = 8;
constexpr int RB = LF_SPARSE_GRID80_QB16_RB;
constexpr int HEADS = 4;
constexpr int D_HEAD = 32;
constexpr int MAX_NK_BLK = 512;  // supports up to N = 4096 tokens
constexpr int K_KEEP = LF_SPARSE_GRID80_QB16_K;
constexpr int NK_KEEP = K_KEEP / BK;
constexpr size_t SMEM_BYTES = 8192;
#else
constexpr int QB = 32;
constexpr int BK = 8;
constexpr int RB = 8;
constexpr int HEADS = 4;
constexpr int D_HEAD = 32;
constexpr int MAX_NK_BLK = 512;  // supports up to N = 4096 tokens
constexpr int K_KEEP = LF_SPARSE_GRID80_K;
constexpr int NK_KEEP = K_KEEP / BK;
constexpr size_t SMEM_BYTES = 8192;
#endif
// WIDE always uses 32 queries and shares one list across eight rows.
constexpr int WIDE_QB = 32, WIDE_RB = 8;
constexpr int WIDE_K_KEEP = LF_SPARSE_GRID80_WIDE_K;
constexpr int WIDE_NK_KEEP = WIDE_K_KEEP / BK;
constexpr int WIDE_K_LONG = LF_SPARSE_GRID80_WIDE_K_LONG;
constexpr int WIDE_NK_LONG = WIDE_K_LONG / BK;
constexpr int WIDE_LONG_MIN_N = 1537;
constexpr size_t WIDE_SMEM_BYTES = 40960;  // 2 x (16 KB K/V + 4 KB Bias) -> 4 CTAs/SM on 164 KB sm_80

static_assert(K_KEEP >= BK && (K_KEEP % BK) == 0 && NK_KEEP <= 128,
              "LF_SPARSE_GRID80_K must be a multiple of 8 in [8, 1024]");
static_assert(WIDE_K_KEEP >= 64 && WIDE_K_KEEP <= 256 && (WIDE_K_KEEP % 64) == 0,
              "LF_SPARSE_GRID80_WIDE_K must be 64, 128, 192, or 256");
static_assert(WIDE_K_LONG >= 64 && WIDE_K_LONG <= 256 && (WIDE_K_LONG % 64) == 0,
              "LF_SPARSE_GRID80_WIDE_K_LONG must be 64, 128, 192, or 256");

inline constexpr int wideKKeep(int n) { return (n >= WIDE_LONG_MIN_N) ? WIDE_K_LONG : WIDE_K_KEEP; }
inline constexpr int wideNkKeep(int n) { return wideKKeep(n) / BK; }

inline constexpr size_t align16(size_t bytes) { return (bytes + 15u) & ~size_t(15u); }

// True iff pre names one of the first LF_SPARSE_GRID80_SKIP_BLOCKS blocks of its stack ("trunk.pairformerBlocks.<k>.", "trunk.msaBlocks.<k>.",
// the confidence head's ".blocks.<k>."). It looked for ".blocks." alone, so no trunk block was ever kept dense (CODEX's finding).
// Stateless so every pass and recycle runs the exact same dense/sparse block schedule.
inline bool isEarlyBlock(const char* pre) {
  if constexpr (LF_SPARSE_GRID80_SKIP_BLOCKS <= 0) return false;
  if (!pre) return false;
  const char* p = std::strstr(pre, "locks.");
  if (!p) return false;
  p += 6;
  if (*p < '0' || *p > '9') return false;
  int idx = 0;
  while (*p >= '0' && *p <= '9') {
    idx = idx * 10 + (*p - '0');
    ++p;
  }
  return *p == '.' && idx < LF_SPARSE_GRID80_SKIP_BLOCKS;
}

// Set when the model loads, outside any capture (af3.cu): the model is one whose accuracy was scored with it (FoldBench, 150 targets, seeds
// 42-45, sm_86: OpenBind-0 and Boltz-2), --approx is on and the kernel is in the program. Asked at the first launch instead, a first ask inside
// a capture answered "no" and that pass ran dense.
inline bool ON = false;
inline bool WIDE_ON = false;

inline int minTokens(int cc) {
  if (cc == 80) return LF_SPARSE_GRID80_SM80 ? LF_SPARSE_GRID80_MIN_SM80 : LF_SPARSE_GRID80_MIN_A100;
  return LF_SPARSE_GRID80_MIN_N;
}

inline bool eligible(int cc, int n, int heads, int d, size_t rows, const char* pre) {
  const bool archOk = LF_SPARSE_GRID80_ALL_SM80 ? (cc >= 80)
                    : (cc == 86 || (LF_SPARSE_GRID80_SM80 && cc == 80) || (LF_SPARSE_GRID80_OTHER && cc >= 80 && cc < 90));
  if (!ON || !archOk || heads != HEADS || d != D_HEAD || rows == 0) return false;
  if (n < minTokens(cc) || n <= K_KEEP + 64) return false;
  const int nkBlk = (n + BK - 1) / BK;
  if (nkBlk > MAX_NK_BLK || NK_KEEP >= nkBlk) return false;
  if (isEarlyBlock(pre)) return false;
  return true;
}

inline bool eligibleWide(int cc, int n, int heads, int d, size_t rows, const char* pre) {
#if LF_SPARSE_GRID80_WIDE_SM80
  const bool archOk = LF_SPARSE_GRID80_WIDE_SM86 ? (cc == 80 || cc == 86) : (cc == 80);
  if (!WIDE_ON || !archOk || heads < 4 || heads > 16 || d != D_HEAD || rows == 0) return false;
  const int kKeep = wideKKeep(n);
  const int nkKeep = wideNkKeep(n);
  if (n < LF_SPARSE_GRID80_WIDE_MIN_N || n <= kKeep + 64) return false;
  const int nkBlk = (n + BK - 1) / BK;
  if (nkBlk > MAX_NK_BLK || nkKeep >= nkBlk) return false;
  if (isEarlyBlock(pre)) return false;
  return true;
#else
  (void)cc; (void)n; (void)heads; (void)d; (void)rows; (void)pre;
  return false;
#endif
}

struct MetaLayout {
  size_t offQblk, offQrad, offKblk, offKrad;
  size_t offBlse, offBmean, offBpm, offBidx;
#if LF_SPARSE_GRID80_LM8
  size_t offKlm, offVlm, offBlm;
#endif
  size_t totalBytes;
};

inline MetaLayout layout(int n, size_t rows) {
  const size_t G = (rows + RB - 1) / RB;
  const size_t nqBlk = (size_t)(n + QB - 1) / QB;
  const size_t nkBlk = (size_t)(n + BK - 1) / BK;
  MetaLayout m{};
  size_t cur = 0;
#if LF_SPARSE_GRID80_QB16
  // Evolved QB=16, BK=8 direct-bias path: FP16 32-dim Q/K means + float max-radii + b_lse only (0 PairBias_sel!).
  m.offQblk  = cur; cur = align16(cur + G * HEADS * nqBlk * D_HEAD * sizeof(half));
  m.offQrad  = cur; cur = align16(cur + G * HEADS * nqBlk * sizeof(float));
  m.offKblk  = cur; cur = align16(cur + G * HEADS * nkBlk * D_HEAD * sizeof(half));
  m.offKrad  = cur; cur = align16(cur + G * HEADS * nkBlk * sizeof(float));
  m.offBlse  = cur; cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur;
  m.offBpm   = cur;
  m.offBidx  = cur; cur = align16(cur + G * HEADS * nqBlk * NK_KEEP * sizeof(int32_t));
#if LF_SPARSE_GRID80_LM8
  // M=8 coarse super-block landmarks (1 extra BK=8 TC tile): K_lm/V_lm [rows, H, 8, D] f16 + B_lm [H, N, 8] f32.
  m.offKlm   = cur; cur = align16(cur + rows * HEADS * 8 * D_HEAD * sizeof(half));
  m.offVlm   = cur; cur = align16(cur + rows * HEADS * 8 * D_HEAD * sizeof(half));
  m.offBlm   = cur; cur = align16(cur + (size_t)HEADS * (size_t)n * 8 * sizeof(float));
#endif
#elif LF_SPARSE_GRID80_ANISO
  // FP16-packed 64-dim [mean[32], std[32]] = 128 B/blk (same footprint as 32 floats; drops q_rad, k_rad, b_pm!)
  m.offQblk  = cur; cur = align16(cur + G * HEADS * nqBlk * (2 * D_HEAD) * sizeof(half));
  m.offQrad  = cur;
  m.offKblk  = cur; cur = align16(cur + G * HEADS * nkBlk * (2 * D_HEAD) * sizeof(half));
  m.offKrad  = cur;
  m.offBlse  = cur; cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur; cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBpm   = cur;
  m.offBidx  = cur; cur = align16(cur + G * HEADS * nqBlk * NK_KEEP * sizeof(int32_t));
#else
  m.offQblk = cur;  cur = align16(cur + G * HEADS * nqBlk * D_HEAD * sizeof(float));
  m.offQrad = cur;  cur = align16(cur + G * HEADS * nqBlk * sizeof(float));
  m.offKblk = cur;  cur = align16(cur + G * HEADS * nkBlk * D_HEAD * sizeof(float));
  m.offKrad = cur;  cur = align16(cur + G * HEADS * nkBlk * sizeof(float));
  m.offBlse = cur;  cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur; cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBpm = cur;   cur = align16(cur + (size_t)HEADS * nqBlk * nkBlk * sizeof(float));
  m.offBidx = cur;  cur = align16(cur + G * HEADS * nqBlk * NK_KEEP * sizeof(int32_t));
#endif
  m.totalBytes = cur;
  return m;
}

inline size_t metaBytes(int n, size_t rows) { return layout(n, rows).totalBytes; }

inline MetaLayout layoutWideFor(int n, size_t rows, int heads, int nkKeep) {
  const size_t G = (rows + WIDE_RB - 1) / WIDE_RB;
  const size_t H = (size_t)heads;
  const size_t nqBlk = (size_t)(n + WIDE_QB - 1) / WIDE_QB;
  const size_t nkBlk = (size_t)(n + BK - 1) / BK;
  MetaLayout m{};
  size_t cur = 0;
  m.offQblk = cur;  cur = align16(cur + G * H * nqBlk * D_HEAD * sizeof(float));
  m.offQrad = cur;  cur = align16(cur + G * H * nqBlk * sizeof(float));
  m.offKblk = cur;  cur = align16(cur + G * H * nkBlk * D_HEAD * sizeof(float));
  m.offKrad = cur;  cur = align16(cur + G * H * nkBlk * sizeof(float));
  m.offBlse = cur;  cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBmean = cur; cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBpm = cur;   cur = align16(cur + H * nqBlk * nkBlk * sizeof(float));
  m.offBidx = cur;  cur = align16(cur + G * H * nqBlk * (size_t)nkKeep * sizeof(int32_t));
  m.totalBytes = cur;
  return m;
}

inline MetaLayout layoutWide(int n, size_t rows, int heads) { return layoutWideFor(n, rows, heads, wideNkKeep(n)); }
inline size_t metaBytesWide(int n, size_t rows, int heads) { return layoutWide(n, rows, heads).totalBytes; }

inline size_t biasSelElements(int n, size_t rows) {
#if LF_SPARSE_GRID80_ANISO || LF_SPARSE_GRID80_QB16
  (void)n; (void)rows;
  return 0;
#else
  const size_t G = (rows + RB - 1) / RB;
  return G * HEADS * (size_t)n * (size_t)K_KEEP;
#endif
}
// what the two buffers take, for the room the caller plans with: fixedBytes once a chunk (the bias tables, and the last group
// of eight rows when it is not full), bytesPerRow for each of its rows (WARP: spread over 256 rows, the tables were 2.7 MB
// short for a chunk of 32 at 4,096 tokens)
inline size_t groupBytes(int n) { return metaBytes(n, RB) - metaBytes(n, 0) + biasSelElements(n, RB) * sizeof(half); }
inline size_t bytesPerRow(int n) { return (groupBytes(n) + RB - 1) / RB; }
inline size_t fixedBytes(int n) { return metaBytes(n, 0) + groupBytes(n); }

// Wide zero-PairBias_sel form: only metaBytesWide is allocated (no PairBias_sel buffer).
inline size_t groupBytesWide(int n, int heads) { return metaBytesWide(n, WIDE_RB, heads) - metaBytesWide(n, 0, heads); }
inline size_t bytesPerRowWide(int n, int heads) { return (groupBytesWide(n, heads) + WIDE_RB - 1) / WIDE_RB; }
inline size_t fixedBytesWide(int n, int heads) { return metaBytesWide(n, 0, heads) + groupBytesWide(n, heads); }

// True iff the compiled binary contains sm_80+ device code for the Bean kernel. Call outside capture.
bool ready();
// True iff the compiled binary contains sm_80 wide sparseFlash80K device code and SMEM attributes are set. Call outside capture.
bool wideReady();

// Launch evolved selector + zero-copy Direct-QKVg Bean v0.5.3 sparse attention kernel.
void launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, size_t rows, float scale, void* metaBuf, half* biasSelBuf, unsigned* pvOvf, cudaStream_t stream);

// Launch zero-PairBias_sel fused selector + pure-16-bit Tensor Core sparse attention kernel.
// Supports H in [4..16], D=32, both half and __nv_bfloat16 output, row or direct-transposed col output.
bool launchWideF16(const half* qkvg, const half* bias, int stride, half* out,
                   int n, int heads, size_t rows, float scale, bool trOut,
                   void* metaBuf, unsigned* pvOvf, cudaStream_t stream);
bool launchWideBf16(const half* qkvg, const half* bias, int stride, __nv_bfloat16* out,
                    int n, int heads, size_t rows, float scale, bool trOut,
                    void* metaBuf, unsigned* pvOvf, cudaStream_t stream);

template <class OT>
inline bool launchWide(const half* qkvg, const half* bias, int stride, OT* out,
                       int n, int heads, size_t rows, float scale, bool trOut,
                       void* metaBuf, unsigned* pvOvf, cudaStream_t stream) {
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or __nv_bfloat16");
  if constexpr (std::is_same_v<OT, half>)
    return launchWideF16(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
  else
    return launchWideBf16(qkvg, bias, stride, out, n, heads, rows, scale, trOut, metaBuf, pvOvf, stream);
}
}  // namespace sparsegrid80
#endif
