// fg2r86_tu.cu - Ampere sm_86 (100 KB SMEM) 4-CTA/SM zero-spill pure-16-bit D=32 grid attention.
// Guarded strictly by #if LF_FG2R_SM86 (empty TU when 0) and device body guarded by __CUDA_ARCH__ == 860
// so multi-arch builds (sm_75, 80, 86, 89, 90a, 100a, 120a) compile cleanly with 0 spills on every arch.
#include "fg2r86.h"
#if LF_FG2R_SM86
#include <algorithm>
#include <atomic>
#include <type_traits>

#ifndef LF_SPEC_RISE16
#define LF_SPEC_RISE16 4.f
#endif
#ifndef LF_FG2R_MGFLM
#define LF_FG2R_MGFLM 0
#endif
#ifndef LF_FG2R_MGFLM_K
#define LF_FG2R_MGFLM_K 16
#endif
#if LF_FG2R_MGFLM && (LF_FG2R_MGFLM_K < 4 || LF_FG2R_MGFLM_K > 32)
#error "LF_FG2R_MGFLM_K must be in [4, 32]"
#endif

namespace fg2r86 {
static_assert(SMEM == 24576, "2-stage SMEM is exact 24 KB");
static_assert((size_t)RR * BQ * 32 * 2 <= STAGE, "Q and Gate exact fit in idle stage");
static_assert((size_t)WARPS * RR * (16 * MT) * 40 * 2 <= STAGE, "linear 32x40 epilogue fits in idle stage");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860
#define FG2R86_DEV 1
#define FG2R86_MINB 4
#else
#define FG2R86_DEV 0
#define FG2R86_MINB 1
#endif

#if FG2R86_DEV
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 asH2(uint32_t u) {
  __half2 h;
  asm("mov.b32 %0, %1;" : "=r"(*(uint32_t*)&h) : "r"(u));
  return h;
}
__device__ __forceinline__ uint32_t asU32(__half2 h) {
  uint32_t u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*(const uint32_t*)&h));
  return u;
}
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigmH(float x) { return __frcp_rn(1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ void cp16u(uint32_t d, const void* s, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4tu(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int fa2Kv32(int row, int col) {
  return row * 32 + (((col >> 3) ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ uint32_t b32Off(int row, int c8) {
  return (uint32_t)((row << 6) | ((c8 ^ ((row >> 1) & 3)) << 4));
}
#endif

// =========================================================================
// D = 32 Pure-16-bit sm_86 Kernel: WARPS=2, RR=2, MT=2, BQ=64, BK=32, A16=true
//   24 KB SMEM (2 x 12 KB), 128 threads, 4 CTAs/SM = 16 warps/SM on 100 KB sm_86,
//   <= 128 regs, 0 B stack/spills, 1 barrier.
// =========================================================================
template <class OT, bool HAS_QBIAS>
__global__ void __launch_bounds__(128, FG2R86_MINB)
flashGrid2RSm86K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                 OT* __restrict__ out, int n, int heads, float scale, const float* __restrict__ qBias,
                 size_t rowsTotal, size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                 int sw, unsigned* __restrict__ ovf) {
#if FG2R86_DEV
  constexpr int D = 32, LDK = 32;
  constexpr int KV_PER = 2, KV_ROW_STEP = 16;
  constexpr int B_PER = 2, B_ROW_STEP = 32;
  extern __shared__ __align__(16) unsigned char smem[];

  const int tid = (int)threadIdx.x;
  const int rg = tid >> 6, tr = tid & 63;
  const int warp = tr >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rowsTotal + RR - 1) / RR;
  size_t b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, phb = perHead * nq;
    const size_t r = L % phb, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * (size_t)sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / phb) * perHead + group * (size_t)sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((size_t)blockIdx.y % (size_t)heads) * perHead + (size_t)blockIdx.y / (size_t)heads;
    qt = blockIdx.x;
  }
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + (size_t)rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;
  const int Wd = heads * D;
  const half* base = qkvg + rl * rowStride + h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  const int kvRow0 = tr >> 2, kvCol0 = (tr & 3) * 8;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t kvSm0 = smBase + (uint32_t)((rg * 2 * BK * LDK + fa2Kv32(kvRow0, kvCol0)) * 2);
  const int bQi0 = tid >> 2, bC8_0 = tid & 3;
  const uint32_t bSm0 = smBase + (uint32_t)(RR * 2 * BK * LDK * 2) + b32Off(bQi0, bC8_0);
  const half* kvPtr0 = base + (size_t)kvRow0 * posStride + Wd + kvCol0;
  const half* bPtr0 = biasHead + (size_t)(q0 + bQi0 < n ? q0 + bQi0 : 0) * biasStride + bC8_0 * 8;
  const size_t kvStep = (size_t)BK * posStride, kvStepK = (size_t)KV_ROW_STEP * posStride;
  const size_t bStepK = (size_t)B_ROW_STEP * biasStride;

  auto issueFast = [&](int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const half* src = kvPtr0 + (size_t)k * kvStepK;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * KV_ROW_STEP * 32 * 2);
      cp16u(dst, src, true);
      cp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, true);
    }
    kvPtr0 += kvStep;
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = (q0 + bQi0 + k * B_ROW_STEP) < n;
      cp16u(bSm0 + stOff + (uint32_t)(k * B_ROW_STEP * 64), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    bPtr0 += BK;
    cpCommit();
  };
  auto issueLast = [&](int j0, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      const bool ok = j0 + kvRow0 + k * KV_ROW_STEP < n;
      const half* src = ok ? (kvPtr0 + (size_t)k * kvStepK) : base;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * KV_ROW_STEP * 32 * 2);
      cp16u(dst, src, ok);
      cp16u(dst + (uint32_t)(BK * LDK * 2), src + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      const bool ok = ((q0 + bQi0 + k * B_ROW_STEP) < n) && (j0 + bC8_0 * 8 < n);
      cp16u(bSm0 + stOff + (uint32_t)(k * B_ROW_STEP * 64), ok ? (bPtr0 + (size_t)k * bStepK) : biasHead, ok);
    }
    cpCommit();
  };
  auto issueGate = [&](int st) {
    const uint32_t gBase = smBase + (st ? (uint32_t)STAGE : 0u) + (uint32_t)(rg * BQ * D * 2);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * KV_ROW_STEP, i = q0 + qr;
      const bool ok = i < n;
      cp16u(gBase + (uint32_t)((qr * D + kvCol0) * 2),
            ok ? (base + (size_t)i * posStride + 3 * Wd + kvCol0) : base, ok);
    }
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  if (n >= BK) issueFast(0);
  else issueLast(0, 0);

  const bool warpLive = q0 + warp * 32 < n;
  uint32_t qa[MT][2][4];
  if constexpr (!HAS_QBIAS) {
    half* Qs = (half*)(smem + STAGE) + rg * BQ * D;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * KV_ROW_STEP, i = q0 + qr;
      const uint4 v = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0)
                              : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(Qs + fa2Kv32(qr, kvCol0)) = v;
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 32 + mt * 16 + (lane & 15);
      ldsm4u(qa[mt][0], (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv32(qr, (lane >> 4) * 8)));
      ldsm4u(qa[mt][1], (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv32(qr, 16 + (lane >> 4) * 8)));
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int e = 0; e < 4; ++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
    }
  } else {
    auto q2 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
      return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 32 + mt * 16 + g;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int e = ks * 16 + tig * 2;
        qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i0 + 8, e);
        qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i0 + 8, e + 8);
      }
    }
  }

  uint32_t o[MT][4][2] = {};
  float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT];
  uint32_t hm0[MT], hm1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    mxh[mt] = asH2(0xFBFFFBFFu);
    hm0[mt] = hm1[mt] = 0xFBFFFBFFu;
  }
  const __half2 h4 = __float2half2_rn(LF_SPEC_RISE16), h8 = __float2half2_rn(8.f);

  auto computeTile = [&](int st, bool isFirst, bool isLast, int j0) {
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase + (uint32_t)(rg * 2 * BK * LDK * 2);
    const uint32_t V = K + (uint32_t)(BK * LDK * 2);
    const uint32_t B = stBase + (uint32_t)(RR * 2 * BK * LDK * 2);
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) {
        uint32_t r4[4];
        ldsm4u(r4, B + b32Off(brow, nt + (lane >> 4)));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
        sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
    }
    uint32_t kb[2][4];
    ldsm4u(kb[0], K + (uint32_t)(fa2Kv32(lane & 7, (lane >> 3) * 8) * 2));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 4) ldsm4u(kb[cur ^ 1], K + (uint32_t)(fa2Kv32((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }
    // Mask tail keys j >= n to exact -Inf AFTER QK^T so masked keys stay -Inf even if Q holds Inf.
    if (isLast) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int jg = j0 + nt * 8 + tig * 2;
          if (jg >= n) {
            sh[mt][nt][0] = 0xFC00FC00u;
            sh[mt][nt][1] = 0xFC00FC00u;
          } else if (jg + 1 >= n) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
    }
    uint32_t vb[2][4];
    ldsm4tu(vb[0], V + (uint32_t)(fa2Kv32(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));

    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) {
        x0 = __hmax2_nan(x0, asH2(sh[mt][nt][0]));
        x1 = __hmax2_nan(x1, asH2(sh[mt][nt][1]));
      }
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)),
                                 asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgtu2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (isFirst || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt];
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1))));
        m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = isFirst ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
        if (!isFirst) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u));
          const __half2 hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0));
            o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1));
          }
          const float2 cf = __half22float2(asH2(sc2));
          lsum0[mt] *= cf.x;
          lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm;
        const uint32_t nmu = asU32(nm);
        hm0[mt] = __byte_perm(nmu, nmu, 0x1010u);
        hm1[mt] = __byte_perm(nmu, nmu, 0x3232u);
      }
    }

    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // Center score by hm first, then subtract 8.0h: avoids FP16 rounding/overflow loss in half(hm + 8)
        // at large finite biases (e.g. +16384 or +65504).
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][0]),     asH2(hm0[mt])), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t][1]),     asH2(hm1[mt])), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][0]), asH2(hm0[mt])), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2 * t + 1][1]), asH2(hm1[mt])), h8)));
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4)
          ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv32(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8) * 2));
        else if (t + 1 < 2)
          ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv32((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
          mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        lshTile[mt][0] = asU32(__hadd2(asH2(lshTile[mt][0]), __hadd2(asH2(pa[mt][0]), asH2(pa[mt][2]))));
        lshTile[mt][1] = asU32(__hadd2(asH2(lshTile[mt][1]), __hadd2(asH2(pa[mt][1]), asH2(pa[mt][3]))));
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float2 f0 = __half22float2(asH2(lshTile[mt][0]));
      const float2 f1 = __half22float2(asH2(lshTile[mt][1]));
      lsum0[mt] += f0.x + f0.y;
      lsum2[mt] += f1.x + f1.y;
    }
  };

  for (int tile = 0; tile < tiles - 1; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 2 < tiles || (tiles * BK == n)) issueFast(st ^ 1);
    else issueLast((tile + 1) * BK, st ^ 1);
    if (warpLive) computeTile(st, tile == 0, false, 0);
  }
  {
    const int last = tiles - 1, st = last & 1;
    cpWait<0>();
    __syncthreads();
    issueGate(st ^ 1);
    if (warpLive) computeTile(st, last == 0, (tiles * BK > n), last * BK);
  }

  cpWait<0>();
  __syncthreads();
  if (!warpLive || !live) return;
  const half* G = (const half*)(smem + (size_t)(tiles & 1) * STAGE) + (size_t)rg * BQ * D;
  half* Ys = (half*)(smem + (size_t)((tiles - 1) & 1) * STAGE) + (size_t)(tid >> 5) * 32 * 40;
  bool bad = false;      // (a 16-bit sum past its range stays Inf or NaN to here: the fold then runs again with 32-bit sums - CODEX)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float s0 = lsum0[mt], s1 = lsum2[mt];
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    if (q0 + warp * 32 + mt * 16 + g < n) bad |= !isfinite(s0) || !(s0 > 0.f);
    if (q0 + warp * 32 + mt * 16 + g + 8 < n) bad |= !isfinite(s1) || !(s1 > 0.f);
    const int r0 = warp * 32 + mt * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(G + r0 * D + e));
      const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(G + r1 * D + e));
      const float y00 = f0.x * inv0 * sigmH(a.x), y01 = f0.y * inv0 * sigmH(a.y);
      const float y10 = f1.x * inv1 * sigmH(b2.x), y11 = f1.y * inv1 * sigmH(b2.y);
      // (what is stored must be finite in 16 bits: 65,520 rounds up to Inf; a NaN fails the comparison too)
      if (q0 + r0 < n) bad |= !(fabsf(y00) < 65520.f) || !(fabsf(y01) < 65520.f);
      if (q0 + r1 < n) bad |= !(fabsf(y10) < 65520.f) || !(fabsf(y11) < 65520.f);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8, i = q0 + warp * 32 + r;
    if (i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) =
          *reinterpret_cast<const uint4*>(Ys + r * 40 + c);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw; (void)ovf;
#endif
}

static constexpr int MAX_DEVS = 32;
static std::atomic<int> s_state[MAX_DEVS] = {
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
};

static bool probeAndConfigure(int dev) {
  int maj = 0, min = 0, perSm = 0, maxOpt = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      maj * 10 + min != 86 ||
      cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
      (size_t)perSm < (size_t)4 * (SMEM + 1024) || (size_t)maxOpt < SMEM) {
    (void)cudaGetLastError();
    return false;
  }
  cudaFuncAttributes a0{}, a1{}, a2{}, a3{};
  const bool ok =
      cudaFuncGetAttributes(&a0, flashGrid2RSm86K<half, false>) == cudaSuccess && a0.binaryVersion == 86 && a0.ptxVersion >= 86 && a0.numRegs > 4 &&
      cudaFuncGetAttributes(&a1, flashGrid2RSm86K<half, true>) == cudaSuccess && a1.binaryVersion == 86 && a1.ptxVersion >= 86 && a1.numRegs > 4 &&
      cudaFuncGetAttributes(&a2, flashGrid2RSm86K<__nv_bfloat16, false>) == cudaSuccess && a2.binaryVersion == 86 && a2.ptxVersion >= 86 && a2.numRegs > 4 &&
      cudaFuncGetAttributes(&a3, flashGrid2RSm86K<__nv_bfloat16, true>) == cudaSuccess && a3.binaryVersion == 86 && a3.ptxVersion >= 86 && a3.numRegs > 4;
  if (!ok) {
    (void)cudaGetLastError();
    return false;
  }
  const bool setOk =
      cudaFuncSetAttribute(flashGrid2RSm86K<half, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<half, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<__nv_bfloat16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess &&
      cudaFuncSetAttribute(flashGrid2RSm86K<__nv_bfloat16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) == cudaSuccess;
  if (!setOk) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready(bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  const int cur = s_state[dev].load(std::memory_order_acquire);
  if (cur >= 0) return cur != 0;
  if (capturing) return false;
  const int res = probeAndConfigure(dev) ? 1 : 0;
  s_state[dev].store(res, std::memory_order_release);
  return res != 0;
}

void warm() { (void)ready(false); }

#if LF_FG2R_MGFLM
// =========================================================================
// CuBeans Bitter-Lesson-Evolved MGF-LM Attention (sm_86, default OFF)
//   score(qb, b) = 1.10*S_mu + 0.70*B_max + 2.32*S_std + 0.64*S_abs + 0.91*B_mu
//   Exact FP16 HMMA on TOPK BK=32 tiles + 1-tile HMMA V_mu landmark tail on dead tiles.
//   Zero token merging, zero host sync, CUDA-Graph safe, 0 B spills.
// =========================================================================
static unsigned char* s_mgfWs[MAX_DEVS] = {};
static size_t s_mgfCap[MAX_DEVS] = {};

static inline size_t mgfAlign256(size_t x) { return (x + 255u) & ~size_t(255u); }

__global__ void __launch_bounds__(128, 8)
prepKVQFastK(const half* __restrict__ qkvg, half* __restrict__ kMu, half* __restrict__ kVar,
             half* __restrict__ kAmax, half* __restrict__ vMu, half* __restrict__ qMean64,
             int n, int heads, int nb, int nqb, size_t rowStride, size_t posStride) {
#if FG2R86_DEV
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rh = (int)blockIdx.y, rl = rh / heads, h = rh % heads, Wd = heads * 32;
  const half* qPtr = qkvg + (size_t)rl * rowStride + h * 32 + lane;
  const half* kPtr = qPtr + Wd, *vPtr = kPtr + Wd;
  for (int b = warp; b < nb; b += 4) {
    const int j0 = b * 32, j1 = min(n, j0 + 32), cnt = j1 - j0;
    float ks = 0.f, k2 = 0.f, ka = 0.f, vs = 0.f;
    for (int j = j0; j < j1; ++j) {
      const float kv = __half2float(kPtr[(size_t)j * posStride]);
      const float vv = __half2float(vPtr[(size_t)j * posStride]);
      ks += kv; k2 += kv * kv; ka = fmaxf(ka, fabsf(kv)); vs += vv;
    }
    const float inv = 1.f / (float)cnt, mu = ks * inv;
    const size_t off = ((size_t)rh * nb + b) * 32 + lane;
    kMu[off] = __float2half(mu); kVar[off] = __float2half(fmaxf(1e-8f, k2 * inv - mu * mu));
    kAmax[off] = __float2half(ka); vMu[off] = __float2half(vs * inv);
  }
  for (int qb = warp; qb < nqb; qb += 4) {
    const int q0 = qb * 64, q1 = min(n, q0 + 64);
    float qs = 0.f;
    for (int i = q0; i < q1; ++i) qs += __half2float(qPtr[(size_t)i * posStride]);
    qMean64[((size_t)rh * nqb + qb) * 32 + lane] = __float2half(qs / (float)(q1 - q0));
  }
#else
  (void)qkvg; (void)kMu; (void)kVar; (void)kAmax; (void)vMu; (void)qMean64;
  (void)n; (void)heads; (void)nb; (void)nqb; (void)rowStride; (void)posStride;
#endif
}

__global__ void __launch_bounds__(128)
prepBStats64K(const half* __restrict__ bias, int biasStride,
              half* __restrict__ bMax64, half* __restrict__ bMu64, half* __restrict__ bMuRow,
              int n, int heads, int nb, int nqb) {
#if FG2R86_DEV
  const int b = (int)threadIdx.x, qb = (int)blockIdx.x, h = (int)blockIdx.y;
  if (b >= nb) return;
  const int q0 = qb * 64, q1 = min(n, q0 + 64), qcnt = q1 - q0;
  const int j0 = b * 32, j1 = min(n, j0 + 32), jcnt = j1 - j0;
  const float jInv = 1.f / (float)jcnt;
  float mx = -1e20f, smAll = 0.f;
  for (int i = q0; i < q1; ++i) {
    const half* bp = bias + ((size_t)h * n + i) * biasStride + j0;
    float rsm = 0.f;
    for (int k = 0; k < jcnt; ++k) { const float v = __half2float(bp[k]); mx = fmaxf(mx, v); rsm += v; }
    const float rmu = rsm * jInv;
    bMuRow[((size_t)h * n + i) * nb + b] = __float2half(rmu);
    smAll += rmu;
  }
  const size_t off = ((size_t)h * nqb + qb) * nb + b;
  bMax64[off] = __float2half(mx); bMu64[off] = __float2half(smAll / (float)qcnt);
#else
  (void)bias; (void)biasStride; (void)bMax64; (void)bMu64; (void)bMuRow;
  (void)n; (void)heads; (void)nb; (void)nqb;
#endif
}

template <int TOPK>
__global__ void __launch_bounds__(64, 8)
selectTopK64HmmaCTA(const half* __restrict__ qMean64, const half* __restrict__ kMu, const half* __restrict__ kVar,
                    const half* __restrict__ kAmax, const half* __restrict__ bMax64, const half* __restrict__ bMu64,
                    uint8_t* __restrict__ topKOut, uint64_t* __restrict__ maskOut,
                    int n, int heads, int nb, int nqb, float scale) {
#if FG2R86_DEV
  __shared__ __align__(16) half smKm[64 * 32], smKv[64 * 32], smKa[64 * 32];
  __shared__ __align__(16) half smQ0[2 * 16 * 32], smQ2[2 * 16 * 32], smQa[2 * 16 * 32];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int rh = (int)blockIdx.y, h = rh % heads;
  const half* kmP = kMu + ((size_t)rh * nb) * 32;
  const half* kvP = kVar + ((size_t)rh * nb) * 32;
  const half* kaP = kAmax + ((size_t)rh * nb) * 32;
  const half* qmP = qMean64 + ((size_t)rh * nqb) * 32;
  const float scL = scale * LOG2E;
  for (int idx = tid; idx < nb * 4; idx += 64) {
    const int b = idx >> 2, c8 = (idx & 3) * 8;
    const int dstOff = fa2Kv32(b, c8);
    *reinterpret_cast<uint4*>(smKm + dstOff) = *reinterpret_cast<const uint4*>(kmP + b * 32 + c8);
    *reinterpret_cast<uint4*>(smKv + dstOff) = *reinterpret_cast<const uint4*>(kvP + b * 32 + c8);
    *reinterpret_cast<uint4*>(smKa + dstOff) = *reinterpret_cast<const uint4*>(kaP + b * 32 + c8);
  }
  const int qbBase = warp * 16;
  const int nW = min(16, max(0, nqb - qbBase));
  for (int idx = lane; idx < 16 * 4; idx += 32) {
    const int r = idx >> 2, c8 = (idx & 3) * 8;
    const int dstOff = warp * 512 + fa2Kv32(r, c8);
    if (r < nW) {
      const uint4 raw = *reinterpret_cast<const uint4*>(qmP + (qbBase + r) * 32 + c8);
      const half2* h2 = reinterpret_cast<const half2*>(&raw);
      half2 o0[4], o2[4], oa[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        const float a = f.x * scL, b = f.y * scL;
        o0[i] = __floats2half2_rn(a, b);
        o2[i] = __floats2half2_rn(a * a, b * b);
        oa[i] = __floats2half2_rn(fabsf(a), fabsf(b));
      }
      *reinterpret_cast<uint4*>(smQ0 + dstOff) = *reinterpret_cast<uint4*>(o0);
      *reinterpret_cast<uint4*>(smQ2 + dstOff) = *reinterpret_cast<uint4*>(o2);
      *reinterpret_cast<uint4*>(smQa + dstOff) = *reinterpret_cast<uint4*>(oa);
    } else {
      *reinterpret_cast<uint4*>(smQ0 + dstOff) = make_uint4(0,0,0,0);
      *reinterpret_cast<uint4*>(smQ2 + dstOff) = make_uint4(0,0,0,0);
      *reinterpret_cast<uint4*>(smQa + dstOff) = make_uint4(0,0,0,0);
    }
  }
  __syncthreads();
  if (nW <= 0) return;

  uint32_t q0a[2][4], q2a[2][4], qaa[2][4];
  const int qr = warp * 512, rld = lane & 15, c0 = (lane >> 4) * 8;
  ldsm4u(q0a[0], (uint32_t)__cvta_generic_to_shared(smQ0 + qr + fa2Kv32(rld, c0)));
  ldsm4u(q0a[1], (uint32_t)__cvta_generic_to_shared(smQ0 + qr + fa2Kv32(rld, 16 + c0)));
  ldsm4u(q2a[0], (uint32_t)__cvta_generic_to_shared(smQ2 + qr + fa2Kv32(rld, c0)));
  ldsm4u(q2a[1], (uint32_t)__cvta_generic_to_shared(smQ2 + qr + fa2Kv32(rld, 16 + c0)));
  ldsm4u(qaa[0], (uint32_t)__cvta_generic_to_shared(smQa + qr + fa2Kv32(rld, c0)));
  ldsm4u(qaa[1], (uint32_t)__cvta_generic_to_shared(smQa + qr + fa2Kv32(rld, 16 + c0)));

  const int nNt = (nb + 7) >> 3;
  float scR0[16], scR1[16];
  const half* bmP = bMax64 + (size_t)h * nqb * nb;
  const half* buP = bMu64  + (size_t)h * nqb * nb;
  for (int nt = 0; nt < 8; ++nt) {
    if (nt < nNt) {
      uint32_t bM[4], bV[4], bA[4];
      const int kr = nt * 8 + (lane & 7), kc = (lane >> 3) * 8;
      ldsm4u(bM, (uint32_t)__cvta_generic_to_shared(smKm + fa2Kv32(kr, kc)));
      ldsm4u(bV, (uint32_t)__cvta_generic_to_shared(smKv + fa2Kv32(kr, kc)));
      ldsm4u(bA, (uint32_t)__cvta_generic_to_shared(smKa + fa2Kv32(kr, kc)));
      uint32_t smu[2] = {}, sva[2] = {}, sab[2] = {};
      mma16816h(smu, q0a[0], bM[0], bM[1]); mma16816h(smu, q0a[1], bM[2], bM[3]);
      mma16816h(sva, q2a[0], bV[0], bV[1]); mma16816h(sva, q2a[1], bV[2], bV[3]);
      mma16816h(sab, qaa[0], bA[0], bA[1]); mma16816h(sab, qaa[1], bA[2], bA[3]);
      const float2 m0 = __half22float2(asH2(smu[0])), m1 = __half22float2(asH2(smu[1]));
      const float2 v0 = __half22float2(asH2(sva[0])), v1 = __half22float2(asH2(sva[1]));
      const float2 a0 = __half22float2(asH2(sab[0])), a1 = __half22float2(asH2(sab[1]));
      const int cA = nt * 8 + tig * 2, cB = cA + 1;
      const int r0 = qbBase + g, r1 = qbBase + g + 8;
      auto eval = [&](int r, int b, float m, float v, float a) -> float {
        if (r >= nqb || b >= nb) return -1e30f;
        return 1.10f * m + 0.70f * __half2float(bmP[r * nb + b]) + 2.32f * sqrtf(fmaxf(0.f, v)) + 0.64f * a + 0.91f * __half2float(buP[r * nb + b]);
      };
      scR0[nt * 2]     = eval(r0, cA, m0.x, v0.x, a0.x);
      scR0[nt * 2 + 1] = eval(r0, cB, m0.y, v0.y, a0.y);
      scR1[nt * 2]     = eval(r1, cA, m1.x, v1.x, a1.x);
      scR1[nt * 2 + 1] = eval(r1, cB, m1.y, v1.y, a1.y);
    } else {
      scR0[nt * 2] = scR0[nt * 2 + 1] = -1e30f;
      scR1[nt * 2] = scR1[nt * 2 + 1] = -1e30f;
    }
  }
  auto doTopK = [&](int r, const float (&sc)[16]) {
    if (r >= nqb) return;
    uint8_t* dst = topKOut + ((size_t)rh * nqb + r) * TOPK;
    uint64_t mask = 0ull;
    uint16_t dead = 0u;
#pragma unroll
    for (int t = 0; t < TOPK; ++t) {
      float mv = -1e30f; int mi = 0;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (!(dead & (1u << k)) && sc[k] > mv) { mv = sc[k]; mi = ((k >> 1) << 3) + tig * 2 + (k & 1); }
      }
#pragma unroll
      for (int o = 2; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(~0u, mv, o);
        const int oi = __shfl_xor_sync(~0u, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
      }
      if (tig == 0) { dst[t] = (uint8_t)mi; mask |= (1ull << mi); }
      const int kn = mi >> 3, kp = mi & 7;
      if ((kp >> 1) == tig) dead |= (uint16_t)(1u << (kn * 2 + (kp & 1)));
    }
    if (tig == 0) maskOut[(size_t)rh * nqb + r] = mask;
  };
  doTopK(qbBase + g, scR0);
  doTopK(qbBase + g + 8, scR1);
  (void)n;
#else
  (void)qMean64; (void)kMu; (void)kVar; (void)kAmax; (void)bMax64; (void)bMu64;
  (void)topKOut; (void)maskOut; (void)n; (void)heads; (void)nb; (void)nqb; (void)scale;
#endif
}

template <int TOPK>
__global__ void __launch_bounds__(64, 6)
fgMgflmV4_RR1K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
               const uint8_t* __restrict__ topKIn, const uint64_t* __restrict__ maskIn,
               const half* __restrict__ kMu, const half* __restrict__ vMu, const half* __restrict__ bMuRow,
               half* __restrict__ out, int n, int heads, float scale, size_t rowsTotal, size_t rowStride, size_t posStride,
               size_t outRowStride, size_t outPosStride, unsigned* __restrict__ ovf) {
#if FG2R86_DEV
  constexpr int MT = 2, BK = 32, BQ = 64, D = 32, LDK = 32;
  constexpr size_t KV_BYTES = (size_t)2 * BK * LDK * 2, B_BYTES = (size_t)BQ * BK * 2, STAGE = KV_BYTES + B_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int h = (int)(blockIdx.y / rowsTotal);
  const size_t rl = (size_t)(blockIdx.y % rowsTotal);
  const int qt = (int)blockIdx.x, q0 = qt * BQ, Wd = heads * D;
  const int nb = (n + BK - 1) / BK, nqb = (n + BQ - 1) / BQ;
  const size_t rh = rl * heads + h;
  const half* base = qkvg + rl * rowStride + h * D;
  const half* biasHead = bias + (size_t)h * n * biasStride;
  const uint8_t* tkPtr = topKIn + (rh * nqb + qt) * TOPK;
  const int kvRow0 = tid >> 2, kvCol0 = (tid & 3) * 8;
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t kvSm0 = smBase + (uint32_t)(fa2Kv32(kvRow0, kvCol0) * 2);
  const int bQi0 = tid >> 2, bC8_0 = tid & 3;
  const uint32_t bSm0 = smBase + (uint32_t)KV_BYTES + b32Off(bQi0, bC8_0);
  auto issueTile = [&](int tile, int st) {
    const uint32_t stOff = st ? (uint32_t)STAGE : 0u;
    const int j0 = tile * BK;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const bool ok = (j0 + kvRow0 + k * 16) < n;
      const half* src = ok ? (base + (size_t)(j0 + kvRow0 + k * 16) * posStride + Wd + kvCol0) : base;
      const uint32_t dst = kvSm0 + stOff + (uint32_t)(k * 16 * 32 * 2);
      cp16u(dst, src, ok); cp16u(dst + 2048u, src + Wd, ok);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int ri = q0 + bQi0 + k * 16;
      const bool ok = (ri < n) && (j0 + bC8_0 * 8 < n);
      const half* src = ok ? (biasHead + (size_t)ri * biasStride + j0 + bC8_0 * 8) : biasHead;
      cp16u(bSm0 + stOff + (uint32_t)(k * 16 * 64), src, ok);
    }
    cpCommit();
  };
  issueTile((int)tkPtr[0], 0);
  const bool warpLive = q0 + warp * 32 < n;
  uint32_t qa[MT][2][4];
  {
    half* Qs = (half*)(smem + STAGE);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int qr = kvRow0 + k * 16, i = q0 + qr;
      *reinterpret_cast<uint4*>(Qs + fa2Kv32(qr, kvCol0)) = (i < n) ? *reinterpret_cast<const uint4*>(base + (size_t)i * posStride + kvCol0) : make_uint4(0,0,0,0);
    }
    __syncthreads();
    const __half2 hsc = __float2half2_rn(scale * LOG2E);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 32 + mt * 16 + (lane & 15);
      ldsm4u(qa[mt][0], (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv32(qr, (lane >> 4) * 8)));
      ldsm4u(qa[mt][1], (uint32_t)__cvta_generic_to_shared(Qs + fa2Kv32(qr, 16 + (lane >> 4) * 8)));
      for (int ks=0;ks<2;++ks) for (int e=0;e<4;++e) qa[mt][ks][e] = asU32(__hmul2(asH2(qa[mt][ks][e]), hsc));
    }
  }
  uint32_t o[MT][4][2] = {}; float lsum0[MT] = {}, lsum2[MT] = {};
  __half2 mxh[MT]; uint32_t hm0[MT], hm1[MT];
  for (int mt = 0; mt < MT; ++mt) { mxh[mt] = asH2(0xFBFFFBFFu); hm0[mt] = hm1[mt] = 0xFBFFFBFFu; }
  const __half2 h4 = __float2half2_rn(4.f), h8 = __float2half2_rn(8.f);
  for (int ti = 0; ti < TOPK; ++ti) {
    const int st = ti & 1; cpWait<0>(); __syncthreads();
    if (ti + 1 < TOPK) issueTile((int)tkPtr[ti + 1], st ^ 1);
    if (!warpLive) continue;
    const int tile = (int)tkPtr[ti];
    const uint32_t stBase = smBase + (st ? (uint32_t)STAGE : 0u);
    const uint32_t K = stBase, V = stBase + 2048u, B = stBase + (uint32_t)KV_BYTES;
    uint32_t sh[MT][4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int brow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 4; nt += 2) { uint32_t r4[4]; ldsm4u(r4, B + b32Off(brow, nt + (lane >> 4))); sh[mt][nt][0]=r4[0]; sh[mt][nt][1]=r4[1]; sh[mt][nt+1][0]=r4[2]; sh[mt][nt+1][1]=r4[3]; }
    }
    uint32_t kb[2][4]; ldsm4u(kb[0], K + (uint32_t)(fa2Kv32(lane & 7, (lane >> 3) * 8) * 2));
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 4) ldsm4u(kb[cur ^ 1], K + (uint32_t)(fa2Kv32((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8) * 2));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]); mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]); }
    }
    if ((tile + 1) * BK > n) {
      const int j0 = tile * BK;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) for (int nt = 0; nt < 4; ++nt) {
        const int jg = j0 + nt * 8 + tig * 2;
        if (jg >= n) { sh[mt][nt][0] = 0xFC00FC00u; sh[mt][nt][1] = 0xFC00FC00u; }
        else if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
      }
    }
    uint32_t vb[2][4]; ldsm4tu(vb[0], V + (uint32_t)(fa2Kv32(((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
    uint32_t bm[MT], overBits = 0u;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 4; ++nt) { x0 = __hmax2_nan(x0, asH2(sh[mt][nt][0])); x1 = __hmax2_nan(x1, asH2(sh[mt][nt][1])); }
      bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)), asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
      overBits |= asU32(__hgtu2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
    }
    if (ti == 0 || __any_sync(~0u, overBits != 0u)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t m = bm[mt]; m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1)))); m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
        const __half2 nm = (ti == 0) ? asH2(m) : __hmax2_nan(mxh[mt], asH2(m));
        if (ti != 0) {
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u)), hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1)); }
          const float2 cf = __half22float2(asH2(sc2)); lsum0[mt] *= cf.x; lsum2[mt] *= cf.y;
        }
        mxh[mt] = nm; const uint32_t nmu = asU32(nm); hm0[mt] = __byte_perm(nmu, nmu, 0x1010u); hm1[mt] = __byte_perm(nmu, nmu, 0x3232u);
      }
    }
    uint32_t lshTile[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2*t][0]), asH2(hm0[mt])), h8)));
        pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2*t][1]), asH2(hm1[mt])), h8)));
        pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2*t+1][0]), asH2(hm0[mt])), h8)));
        pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2*t+1][1]), asH2(hm1[mt])), h8)));
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4) ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv32(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + 2 + (lane >> 4)) * 8) * 2));
        else if (t + 1 < 2) ldsm4tu(vb[cur ^ 1], V + (uint32_t)(fa2Kv32((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (lane >> 4) * 8) * 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]); mma16816h(o[mt][et+1], pa[mt], vb[cur][2], vb[cur][3]); }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        lshTile[mt][0] = asU32(__hadd2(asH2(lshTile[mt][0]), __hadd2(asH2(pa[mt][0]), asH2(pa[mt][2]))));
        lshTile[mt][1] = asU32(__hadd2(asH2(lshTile[mt][1]), __hadd2(asH2(pa[mt][1]), asH2(pa[mt][3]))));
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { const float2 f0 = __half22float2(asH2(lshTile[mt][0])), f1 = __half22float2(asH2(lshTile[mt][1])); lsum0[mt] += f0.x + f0.y; lsum2[mt] += f1.x + f1.y; }
  }
  // 1-tile HMMA V_mu landmark tail using per-query bMuRow[i, b]
  // NOTE: both warps MUST execute the load and both __syncthreads() even when !warpLive
  // (e.g., n % 64 in [1..32], such as 1sx3 n=1050 where qt=16 has warp 0 live, warp 1 dead!).
  {
    const uint64_t kept = maskIn[rh * nqb + qt];
    const uint64_t valid = (nb >= 64) ? ~0ull : ((1ull << nb) - 1ull);
    const uint64_t deadMask = valid & (~kept);
    __syncthreads();
    half* dKmS = (half*)(smem + STAGE);
    half* dVmS = dKmS + 1024;
    uint8_t* dIdx = (uint8_t*)(smem + STAGE + 4096);
    half* dLogC = (half*)(smem + STAGE + 4128);
    const half* kmP = kMu + (rh * nb) * 32, *vmP = vMu + (rh * nb) * 32, *brP = bMuRow + (size_t)h * n * nb;
    const int nDead = __popcll(deadMask), slot = tid >> 1, halfIdx = tid & 1;
    if (slot < min(nDead, 32)) {
      uint64_t dm = deadMask; int b = -1;
      for (int s = 0; s <= slot; ++s) { b = __ffsll(dm) - 1; dm &= dm - 1; }
      *reinterpret_cast<uint4*>(dKmS + fa2Kv32(slot, halfIdx * 16))     = *reinterpret_cast<const uint4*>(kmP + b * 32 + halfIdx * 16);
      *reinterpret_cast<uint4*>(dKmS + fa2Kv32(slot, halfIdx * 16 + 8)) = *reinterpret_cast<const uint4*>(kmP + b * 32 + halfIdx * 16 + 8);
      *reinterpret_cast<uint4*>(dVmS + fa2Kv32(slot, halfIdx * 16))     = *reinterpret_cast<const uint4*>(vmP + b * 32 + halfIdx * 16);
      *reinterpret_cast<uint4*>(dVmS + fa2Kv32(slot, halfIdx * 16 + 8)) = *reinterpret_cast<const uint4*>(vmP + b * 32 + halfIdx * 16 + 8);
      if (halfIdx == 0) { dIdx[slot] = (uint8_t)b; dLogC[slot] = __float2half(log2f((float)min(BK, n - b * BK))); }
    } else {
      *reinterpret_cast<uint4*>(dKmS + fa2Kv32(slot, halfIdx * 16)) = make_uint4(0,0,0,0);
      *reinterpret_cast<uint4*>(dKmS + fa2Kv32(slot, halfIdx * 16 + 8)) = make_uint4(0,0,0,0);
      *reinterpret_cast<uint4*>(dVmS + fa2Kv32(slot, halfIdx * 16)) = make_uint4(0,0,0,0);
      *reinterpret_cast<uint4*>(dVmS + fa2Kv32(slot, halfIdx * 16 + 8)) = make_uint4(0,0,0,0);
      if (halfIdx == 0) { dIdx[slot] = 0; dLogC[slot] = asH2(0xFC00FC00u).x; }
    }
    __syncthreads();
    if (warpLive) {
      const uint32_t dK = (uint32_t)__cvta_generic_to_shared(dKmS), dV = (uint32_t)__cvta_generic_to_shared(dVmS);
      uint32_t sh[MT][4][2] = {}; uint32_t kb[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        ldsm4u(kb, dK + (uint32_t)(fa2Kv32(nt * 8 + (lane & 7), (lane >> 3) * 8) * 2));
        const int s0 = nt * 8 + tig * 2, s1 = s0 + 1;
        const float lc0 = __half2float(dLogC[s0]), lc1 = __half2float(dLogC[s1]);
        const int b0 = dIdx[s0], b1 = dIdx[s1];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[0], kb[1]); mma16816h(sh[mt][nt], qa[mt][1], kb[2], kb[3]);
          const int r0 = q0 + warp * 32 + mt * 16 + g, r1 = r0 + 8;
          const float bu00 = (r0 < n && s0 < nDead) ? (__half2float(brP[(size_t)r0 * nb + b0]) + lc0) : -65504.f;
          const float bu01 = (r0 < n && s1 < nDead) ? (__half2float(brP[(size_t)r0 * nb + b1]) + lc1) : -65504.f;
          const float bu10 = (r1 < n && s0 < nDead) ? (__half2float(brP[(size_t)r1 * nb + b0]) + lc0) : -65504.f;
          const float bu11 = (r1 < n && s1 < nDead) ? (__half2float(brP[(size_t)r1 * nb + b1]) + lc1) : -65504.f;
          sh[mt][nt][0] = asU32(__hadd2(asH2(sh[mt][nt][0]), __floats2half2_rn(bu00, bu01)));
          sh[mt][nt][1] = asU32(__hadd2(asH2(sh[mt][nt][1]), __floats2half2_rn(bu10, bu11)));
        }
      }
      uint32_t bm[MT], overBits = 0u;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < 4; ++nt) { x0 = __hmax2_nan(x0, asH2(sh[mt][nt][0])); x1 = __hmax2_nan(x1, asH2(sh[mt][nt][1])); }
        bm[mt] = asU32(__hmax2_nan(asH2(__byte_perm(asU32(x0), asU32(x1), 0x5410u)), asH2(__byte_perm(asU32(x0), asU32(x1), 0x7632u))));
        overBits |= asU32(__hgtu2(__hsub2(asH2(bm[mt]), mxh[mt]), h4));
      }
      if (__any_sync(~0u, overBits != 0u)) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t m = bm[mt]; m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 1)))); m = asU32(__hmax2_nan(asH2(m), asH2(__shfl_xor_sync(~0u, m, 2))));
          const __half2 nm = __hmax2_nan(mxh[mt], asH2(m));
          const uint32_t sc2 = ex2h2(asU32(__hsub2(mxh[mt], nm)));
          const __half2 hc0 = asH2(__byte_perm(sc2, sc2, 0x1010u)), hc1 = asH2(__byte_perm(sc2, sc2, 0x3232u));
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), hc0)); o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), hc1)); }
          const float2 cf = __half22float2(asH2(sc2)); lsum0[mt] *= cf.x; lsum2[mt] *= cf.y;
          mxh[mt] = nm; const uint32_t nmu = asU32(nm); hm0[mt] = __byte_perm(nmu, nmu, 0x1010u); hm1[mt] = __byte_perm(nmu, nmu, 0x3232u);
        }
      }
      uint32_t lshTile[MT][2] = {};
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2*t][0]), asH2(hm0[mt])), h8)));
          pa[mt][1] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2*t][1]), asH2(hm1[mt])), h8)));
          pa[mt][2] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2*t+1][0]), asH2(hm0[mt])), h8)));
          pa[mt][3] = ex2h2(asU32(__hsub2(__hsub2(asH2(sh[mt][2*t+1][1]), asH2(hm1[mt])), h8)));
        }
        uint32_t vb[4];
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          ldsm4tu(vb, dV + (uint32_t)(fa2Kv32(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), (et + (lane >> 4)) * 8) * 2));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) { mma16816h(o[mt][et], pa[mt], vb[0], vb[1]); mma16816h(o[mt][et+1], pa[mt], vb[2], vb[3]); }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          lshTile[mt][0] = asU32(__hadd2(asH2(lshTile[mt][0]), __hadd2(asH2(pa[mt][0]), asH2(pa[mt][2]))));
          lshTile[mt][1] = asU32(__hadd2(asH2(lshTile[mt][1]), __hadd2(asH2(pa[mt][1]), asH2(pa[mt][3]))));
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { const float2 f0 = __half22float2(asH2(lshTile[mt][0])), f1 = __half22float2(asH2(lshTile[mt][1])); lsum0[mt] += f0.x + f0.y; lsum2[mt] += f1.x + f1.y; }
    }
    __syncthreads();
  }
  if (!warpLive) return;
  // Exact epilogue with sigmH(G) gate multiply and NaN/Inf/range ovf check!
  half* Ys = (half*)(smem) + (size_t)warp * 32 * 40;
  const half* gBase = base + 3 * Wd;
  bool bad = false;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    float s0 = lsum0[mt], s1 = lsum2[mt];
    s0 += __shfl_xor_sync(~0u, s0, 1); s0 += __shfl_xor_sync(~0u, s0, 2);
    s1 += __shfl_xor_sync(~0u, s1, 1); s1 += __shfl_xor_sync(~0u, s1, 2);
    const float inv0 = 1.f / s0, inv1 = 1.f / s1;
    const int r0 = warp * 32 + mt * 16 + g, r1 = r0 + 8;
    if (q0 + r0 < n) bad |= !isfinite(s0) || !(s0 > 0.f);
    if (q0 + r1 < n) bad |= !isfinite(s1) || !(s1 > 0.f);
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      float g00 = 0.f, g01 = 0.f, g10 = 0.f, g11 = 0.f;
      if (q0 + r0 < n) { const float2 gf = __half22float2(*reinterpret_cast<const half2*>(gBase + (size_t)(q0 + r0) * posStride + e)); g00 = gf.x; g01 = gf.y; }
      if (q0 + r1 < n) { const float2 gf = __half22float2(*reinterpret_cast<const half2*>(gBase + (size_t)(q0 + r1) * posStride + e)); g10 = gf.x; g11 = gf.y; }
      const float y00 = f0.x * inv0 * sigmH(g00), y01 = f0.y * inv0 * sigmH(g01);
      const float y10 = f1.x * inv1 * sigmH(g10), y11 = f1.y * inv1 * sigmH(g11);
      if (q0 + r0 < n) bad |= !(fabsf(y00) < 65520.f) || !(fabsf(y01) < 65520.f);
      if (q0 + r1 < n) bad |= !(fabsf(y10) < 65520.f) || !(fabsf(y11) < 65520.f);
      *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * 40 + e)     = __floats2half2_rn(y00, y01);
      *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * 40 + e) = __floats2half2_rn(y10, y11);
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncwarp();
  half* ob = out + rl * outRowStride + h * D;
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8, i = q0 + warp * 32 + r;
    if (i < n) *reinterpret_cast<uint4*>(ob + (size_t)i * outPosStride + c) = *reinterpret_cast<const uint4*>(Ys + r * 40 + c);
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)topKIn; (void)maskIn; (void)kMu; (void)vMu; (void)bMuRow;
  (void)out; (void)n; (void)heads; (void)scale; (void)rowsTotal; (void)rowStride; (void)posStride;
  (void)outRowStride; (void)outPosStride; (void)ovf;
#endif
}

static bool tryLaunchMgflm(const half* qkvg, const half* bias, int biasStride, half* out,
                           int n, int heads, float scale, size_t rows,
                           size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                           unsigned* ovf, cudaStream_t stream) {
  constexpr int TOPK = LF_FG2R_MGFLM_K;
  const int nb = (n + 31) / 32, nqb = (n + 63) / 64;
  // Breakeven guard (nb >= 2 * TOPK) avoids prep/select overhead when too few tiles are skipped
  // (e.g., K=16 on 2e7z nb=24 is +4.0% slower, while 1sx3 nb=33 is -5.6% and 5lc8 nb=42 is -12.8%).
  if (heads != 4 || n < 512 || nb < 2 * TOPK || nb > 64 || nqb > 32 || (nb - TOPK) > 32 || rows > 65535u / 4u)
    return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) return false;
  const size_t nK = mgfAlign256((size_t)rows * (size_t)heads * (size_t)nb * 32u * sizeof(half));
  const size_t nQ = mgfAlign256((size_t)rows * (size_t)heads * (size_t)nqb * 32u * sizeof(half));
  const size_t nB = mgfAlign256((size_t)heads * (size_t)nqb * (size_t)nb * sizeof(half));
  const size_t nBr = mgfAlign256((size_t)heads * (size_t)n * (size_t)nb * sizeof(half));
  const size_t nTk = mgfAlign256((size_t)rows * (size_t)heads * (size_t)nqb * (size_t)TOPK);
  const size_t nMk = mgfAlign256((size_t)rows * (size_t)heads * (size_t)nqb * sizeof(uint64_t));
  const size_t need = 4u * nK + nQ + 2u * nB + nBr + nTk + nMk;
  if (!s_mgfWs[dev] || s_mgfCap[dev] < need) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;
    if (s_mgfWs[dev]) { (void)cudaFree(s_mgfWs[dev]); s_mgfWs[dev] = nullptr; s_mgfCap[dev] = 0; }
    if (cudaMalloc(&s_mgfWs[dev], need) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    s_mgfCap[dev] = need;
  }
  unsigned char* ws = s_mgfWs[dev];
  size_t off = 0;
  half* dKm = reinterpret_cast<half*>(ws + off); off += nK;
  half* dKv = reinterpret_cast<half*>(ws + off); off += nK;
  half* dKa = reinterpret_cast<half*>(ws + off); off += nK;
  half* dVm = reinterpret_cast<half*>(ws + off); off += nK;
  half* dQm = reinterpret_cast<half*>(ws + off); off += nQ;
  half* dBm = reinterpret_cast<half*>(ws + off); off += nB;
  half* dBu = reinterpret_cast<half*>(ws + off); off += nB;
  half* dBr = reinterpret_cast<half*>(ws + off); off += nBr;
  uint8_t* dTk = reinterpret_cast<uint8_t*>(ws + off); off += nTk;
  uint64_t* dMk = reinterpret_cast<uint64_t*>(ws + off);
  const unsigned rhTot = (unsigned)(rows * (size_t)heads);
  prepKVQFastK<<<dim3(1, rhTot), 128, 0, stream>>>(qkvg, dKm, dKv, dKa, dVm, dQm, n, heads, nb, nqb, rowStride, posStride);
  prepBStats64K<<<dim3((unsigned)nqb, (unsigned)heads), 128, 0, stream>>>(bias, biasStride, dBm, dBu, dBr, n, heads, nb, nqb);
  selectTopK64HmmaCTA<TOPK><<<dim3(1, rhTot), 64, 0, stream>>>(dQm, dKm, dKv, dKa, dBm, dBu, dTk, dMk, n, heads, nb, nqb, scale);
  fgMgflmV4_RR1K<TOPK><<<dim3((unsigned)nqb, rhTot), 64, 16384, stream>>>(
      qkvg, bias, biasStride, dTk, dMk, dKm, dVm, dBr, out, n, heads, scale, rows, rowStride, posStride, outRowStride, outPosStride, ovf);
  return true;
}
#endif

template <class OT>
static void launchImpl(const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, unsigned* ovf, cudaStream_t stream) {
#if LF_FG2R_MGFLM
  if constexpr (std::is_same_v<OT, half>) {
    if (!qBias && sw == 0 && tryLaunchMgflm(qkvg, bias, biasStride, out, n, heads, scale, rows,
                                            rowStride, posStride, outRowStride, outPosStride, ovf, stream))
      return;
  }
#endif
  const size_t per = (size_t)(65535 / heads) * RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((r + RR - 1) / RR * heads));
    if (qBias) {
      flashGrid2RSm86K<OT, true><<<grid, 128, SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, qBias, r,
          rowStride, posStride, outRowStride, outPosStride, sw, ovf);
    } else {
      flashGrid2RSm86K<OT, false><<<grid, 128, SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride, n, heads, scale, nullptr, r,
          rowStride, posStride, outRowStride, outPosStride, sw, ovf);
    }
  }
}

void launchHalf(const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* ovf, cudaStream_t stream) {
  launchImpl<half>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                   rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream);
}

void launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* ovf, cudaStream_t stream) {
  launchImpl<__nv_bfloat16>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                            rowStride, posStride, outRowStride, outPosStride, sw, ovf, stream);
}
}  // namespace fg2r86
#endif
