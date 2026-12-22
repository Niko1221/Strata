// src/prefill/moe_pp890.cuh - PP890-MOE (gfx1150 / Radeon 890M, STRATA_PP890_MOE=1): the routed experts of the prompt as ONE fused
// grouped GEMM per product, with no FP16 weight pass through memory.  The IQ3_S blocks of an expert are decoded in registers
// (grid + sign tables in LDS) into FP16 tiles in LDS and multiplied with gfx11 WMMA (v_wmma_f32_16x16x16_f16, wave32, FP32 accumulate)
// against the FP16 activations; gate/up carry the SwiGLU in their epilogue (H as FP16), down writes the rows the combine reads.
//
// Included by moe_fused_iq.cu (inside strata::prefill::fused, HIP gfx11 builds with STRATA_HIP_GFX1150 only) and by the standalone
// microbenchmark tests/hip/pp890/pp890_moe_bench.cpp: both provide, before the include, the names Batch, NativeGeom, Tables (the
// moe_fused.hpp / moe_fused_iq.hpp layouts), kMaxBatch, kTileRows, kMoeEmbd, kMoeFF and the macro PP890_IQ3S_GRID (a device
// `const uint32_t*` to ggml's iq3s_grid[512]).
//
// Work item = (a pair of 64-row tiles of one expert = up to 128 routed rows, a block of 128 weight rows); a persistent grid walks them,
// the weight-row blocks of a token tile adjacent so that the activation rows stay in L2.  K is walked in stages of 64: each of the 256
// threads decodes 32 weights of one row of the stage into the weight tile, copies 32 activation halves into the token tile, then the
// 8 waves (4 along the weight rows x 2 along the tokens: 32 x 64 each) run 4 x (2 x 4) WMMAs.
#pragma once

#if defined(STRATA_NAT_W11)   // the engine's arch list for the gfx11 matrix-core kernels (moe_fused_iq.cu)
#define PP890_W11 STRATA_NAT_W11
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define PP890_W11 1
#else
#define PP890_W11 0
#endif

#ifndef PP890_BSTAGE_BARRIERS
#define PP890_BSTAGE_BARRIERS 2
#endif

namespace pp890 {

typedef _Float16 h16x16 __attribute__((ext_vector_type(16)));
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f8 __attribute__((ext_vector_type(8)));

constexpr int THREADS = 256;
constexpr int BM = 128;             // weight rows of a block
constexpr int TP = 2 * kTileRows;   // routed rows (tokens) of a block: 128
constexpr int LD = 72;              // halves per LDS row: 64 + 8 pad
constexpr int IQ3S_BYTES = 110;
constexpr int GU_ROWS = 2 * kMoeFF, D_ROWS = kMoeEmbd;

// Workgroup barrier that waits for LDS only (lgkmcnt 0), as the engine's nw_barrier (moe_fused_iq.cu: libstrix's barrier, MIT, with the WGP-mode LLVM
// s_waitcnt issue): __syncthreads() would also wait for every outstanding global load, which serializes the next stage's weight / activation prefetch.
__device__ __forceinline__ void bar() {
#if PP890_W11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }

__device__ __forceinline__ f8 wmma(h16x16 a, h16x16 b, f8 c) {
#if PP890_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}
__device__ __forceinline__ h16x16 ld_frag(const _Float16* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 a = q[0], b = q[1];
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(h16x16, t);
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const h2 v = {(_Float16) a, (_Float16) b};
    return __builtin_bit_cast(uint32_t, v);
}

// One IQ3_S sub-block (32 values: the 64-value stage's half `uj`) of the 256-value block at `bp` -> 16 FP16 pairs.
//   w0, w1: qs[8 ib .. 8 ib + 8)   w2: signs[4 ib .. 4 ib + 4)   w3: d | qh[ib] << 16 | scale nibble << 24
__device__ __forceinline__ void decode_iq3s(const uint8_t* bp, int ib, const uint2* __restrict__ sgrid, const uint2* __restrict__ ssign,
                                            uint32_t (&hw)[16]) {
    const uint32_t w0 = ld32(bp + 2 + 8 * ib), w1 = ld32(bp + 6 + 8 * ib), w2 = ld32(bp + 74 + 4 * ib);
    const uint32_t d16 = ld16(bp), qh = bp[66 + ib];
    const uint32_t sc4 = (bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
    const float s = (float) __builtin_bit_cast(_Float16, (unsigned short) d16) * (float) (1 + 2 * sc4);
    const h2 sc = {(_Float16) s, (_Float16) s};
    const h2 z2 = {(_Float16) 0.0f, (_Float16) 0.0f};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t wq = (l >> 1) ? w1 : w0;
        const int sh = 16 * (l & 1);
        const uint32_t i0 = ((wq >> sh) & 255u) | ((qh << (8 - 2 * l)) & 256u);
        const uint32_t i1 = ((wq >> (sh + 8)) & 255u) | ((qh << (7 - 2 * l)) & 256u);
        const uint32_t sg = (w2 >> (8 * l)) & 255u;
        const uint2 a = sgrid[i0], b = sgrid[i1];
        const uint2 sa = ssign[sg & 15u], sb = ssign[sg >> 4];
        hw[4 * l + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, a.x ^ sa.x) * sc + z2);
        hw[4 * l + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, a.y ^ sa.y) * sc + z2);
        hw[4 * l + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, b.x ^ sb.x) * sc + z2);
        hw[4 * l + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, b.y ^ sb.y) * sc + z2);
    }
}

// GU = true: gate/up (K = n_embd) with the SwiGLU in the epilogue, FP16 H rows -> `out`.   GU = false: down (K = n_ff) from the H rows
// in `act`, FP32 (D16 = false) or FP16 (D16 = true) rows -> `dm`.
template <bool GU, bool D16 = false>
__global__ void __launch_bounds__(THREADS) iq3s_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                                                        const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
#if PP890_W11
    constexpr int KD = GU ? kMoeEmbd : kMoeFF;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? GU_ROWS : D_ROWS) / BM;
    __shared__ __align__(32) _Float16 smem[(BM + TP) * LD];
    _Float16(*wt)[LD] = reinterpret_cast<_Float16(*)[LD]>(smem);
    _Float16(*bt)[LD] = reinterpret_cast<_Float16(*)[LD]>(smem + BM * LD);
    __shared__ __align__(16) uint2 sgrid[512];
    __shared__ __align__(16) uint2 ssign[16];
    __shared__ int srow[TP];
    __shared__ int spp[kMaxBatch + 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    {
        const uint32_t* gs = (const uint32_t*) PP890_IQ3S_GRID;
        for (int i = tid; i < 512; i += THREADS) {
            const uint32_t g = gs[i];
            const h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
            const h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
            sgrid[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
        }
        if (tid < 16) ssign[tid] = make_uint2((tid & 1) * 0x8000u | ((tid >> 1) & 1) * 0x80000000u, ((tid >> 2) & 1) * 0x8000u | ((tid >> 3) & 1) * 0x80000000u);
    }
    const int ne = b.e1 - b.e0;
    if (tid < ne) spp[tid + 1] = (tb.ts[b.e0 + tid + 1] - tb.ts[b.e0 + tid] + 1) >> 1;
    bar();
    if (tid == 0) {
        spp[0] = 0;
        for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
    }
    bar();
    const int ur = tid >> 1, uj = tid & 1;
    const int nwork = spp[ne] * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + 2 * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * BM;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (BM / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* { return wrow + (s >> 2) * IQ3S_BYTES; };
        auto sub = [&](int s) { return 2 * (s & 3) + uj; };
        auto put = [&](int s) {
            uint32_t hw[16];
            decode_iq3s(unit(s), sub(s), sgrid, ssign, hw);
            uint4* d = reinterpret_cast<uint4*>(&wt[ur][32 * uj]);
#pragma unroll
            for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
        };
        bar();
        if (tid < TP) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        bar();
        const uint4* bsrc = reinterpret_cast<const uint4*>(act + (size_t) srow[ur] * KD + 32 * uj);
        uint4 b0 = bsrc[0], b1 = bsrc[1], b2 = bsrc[2], b3 = bsrc[3];
        uint4* bdst = reinterpret_cast<uint4*>(&bt[ur][32 * uj]);
        put(0);
        bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
        if (NS > 1) { b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11]; }
        const bool on = 64 * wn < nrows;
        f8 acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            bar();
            if (on) {
                const int ncol = min(4, (nrows - 64 * wn + 15) >> 4);
                if (ncol == 4) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const h16x16 B0 = ld_frag(&bt[64 * wn + l16][16 * q]), B1 = ld_frag(&bt[64 * wn + 16 + l16][16 * q]);
                        const h16x16 B2 = ld_frag(&bt[64 * wn + 32 + l16][16 * q]), B3 = ld_frag(&bt[64 * wn + 48 + l16][16 * q]);
                        const h16x16 A0 = ld_frag(&wt[32 * wm + l16][16 * q]), A1 = ld_frag(&wt[32 * wm + 16 + l16][16 * q]);
                        acc[0][0] = wmma(A0, B0, acc[0][0]);
                        acc[0][1] = wmma(A0, B1, acc[0][1]);
                        acc[0][2] = wmma(A0, B2, acc[0][2]);
                        acc[0][3] = wmma(A0, B3, acc[0][3]);
                        acc[1][0] = wmma(A1, B0, acc[1][0]);
                        acc[1][1] = wmma(A1, B1, acc[1][1]);
                        acc[1][2] = wmma(A1, B2, acc[1][2]);
                        acc[1][3] = wmma(A1, B3, acc[1][3]);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const h16x16 A0 = ld_frag(&wt[32 * wm + l16][16 * q]), A1 = ld_frag(&wt[32 * wm + 16 + l16][16 * q]);
#pragma unroll
                        for (int nt = 0; nt < 3; ++nt) {
                            if (nt < ncol) {
                                const h16x16 Bn = ld_frag(&bt[64 * wn + 16 * nt + l16][16 * q]);
                                acc[0][nt] = wmma(A0, Bn, acc[0][nt]);
                                acc[1][nt] = wmma(A1, Bn, acc[1][nt]);
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                bar();
                put(s + 1);
                bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
                if (s + 2 < NS) { b0 = bsrc[8 * (s + 2)]; b1 = bsrc[8 * (s + 2) + 1]; b2 = bsrc[8 * (s + 2) + 2]; b3 = bsrc[8 * (s + 2) + 3]; }
            }
        }
        if constexpr (GU) {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float hv[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(acc[mt][nt][i]), __float_as_int(acc[mt][nt][i]),
                                                                                       0x76543210u, 0xfedcba98u, false, false));
                            const float gt = acc[mt][nt][i];
                            hv[i] = gt / (1.0f + __expf(-gt)) * up;
                        }
                        const int r = 64 * wn + 16 * nt + l16;
                        if (hi == 0 && r < nrows) {
                            uint32_t hw[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) hw[j] = pack_h2(fminf(fmaxf(hv[2 * j], -65504.0f), 65504.0f), fminf(fmaxf(hv[2 * j + 1], -65504.0f), 65504.0f));
                            *reinterpret_cast<uint4*>(out + (size_t) (row0 + r) * kMoeFF + fb * 64 + 16 * wm + 8 * mt) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
                        }
                    }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            if constexpr (D16) {
                                _Float16* d16p = reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                                for (int i = 0; i < 8; ++i) d16p[2 * i] = (_Float16) fminf(fmaxf(acc[mt][nt][i], -65504.0f), 65504.0f);
                            } else {
                                float* d = dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                                for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
                            }
                        }
                    }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}

#include "moe_pp890_gen.inc"

}  // namespace pp890
