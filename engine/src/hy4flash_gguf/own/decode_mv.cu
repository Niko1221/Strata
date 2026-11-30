// Strata's own decode matvec family for Q4_K / Q6_K / Q8_0 weights against rule E activation images.
// Clean-room (FORMAT-SPEC.md, act_format.hpp and public maths only). One templated kernel serves every variant: the
// variants differ only in how an "item" (one weight matrix applied to up to NC activation columns) is addressed.
//
// A warp computes R output rows (and, for a gate/up pair, the same R rows of the second matrix) of every column of its
// item: S = R (or 2R) independent "streams" of weights share each activation load.  Reduction contract (see
// own_decode.hpp): each lane keeps one fp32 partial per (stream, column), fed in a fixed order by the lane's fixed share
// of the row's blocks:
//   Q8_0: warp iteration it covers blocks 8*it .. 8*it+7; lane = 4*(block % 8) + part, part = 8 of the 32 int8.
//   Q4_K: one 256-superblock a warp iteration; lane = 8*g + m reads qs word 8g+m (g: 64-element group, m: 4 bytes) and so
//         owns elements 4m..4m+3 of sub-blocks 2g and 2g+1; lane m == 0 also applies the minimum terms of both.
//   Q6_K: two superblocks a warp iteration (half-warp each); lane = 16*h + 8*n + u reads 4 consecutive quants of the
//         four 32-runs p = 0..3 of 128-half n (16 elements), one exact int32 dot a run, scaled by its sub-block scale.
// then the 32 partials are added by xor-butterfly 16, 8, 4, 2, 1.  R, pairing, window, grouped and multi-column
// launches therefore give each output the same bits.
//
// Activation images must be 8-byte aligned (blocks are 40 bytes, so every block then is too).
#include "strata/hy4flash_gguf/own_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

#include "own/act_quant.cuh"

namespace strata::hy4_flash::own {
namespace {

#ifndef DEC_ABLATE
#define DEC_ABLATE 0   // profiling ablations of the Q8_0 row loop (tools/hy4_flash/decode_ablate.cu): 1 no activation loads, 2 no weight loads
#endif
constexpr int kWarpsPerBlock = 4;
constexpr int kBlockThreads = 32 * kWarpsPerBlock;
constexpr int kMaxGridY = 65535;
std::atomic<int> g_rows_override{0};

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int r = c;
    r += ((a << 24) >> 24) * ((b << 24) >> 24);
    r += ((a << 16) >> 24) * ((b << 16) >> 24);
    r += ((a << 8) >> 24) * ((b << 8) >> 24);
    r += (a >> 24) * (b >> 24);
    return r;
#endif
}

__device__ __forceinline__ unsigned ld_u16(const char* p) { return __ldg(reinterpret_cast<const unsigned short*>(p)); }
__device__ __forceinline__ unsigned ld_u32(const char* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }
/// A 4-byte value at a 2-byte aligned address.
__device__ __forceinline__ unsigned ld_u32_h(const char* p) { return ld_u16(p) | (ld_u16(p + 2) << 16); }
__device__ __forceinline__ float ld_f32(const char* p) { return __ldg(reinterpret_cast<const float*>(p)); }
__device__ __forceinline__ int ld_i32(const char* p) { return __ldg(reinterpret_cast<const int*>(p)); }
__device__ __forceinline__ float2 ld_f32x2(const char* p) { return __ldg(reinterpret_cast<const float2*>(p)); }
__device__ __forceinline__ int4 ld_i32x4(const char* p) { return __ldg(reinterpret_cast<const int4*>(p)); }
__device__ __forceinline__ float4 ld_f32x4(const char* p) { return __ldg(reinterpret_cast<const float4*>(p)); }
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half(static_cast<unsigned short>(bits))); }


template <int T>
struct WType;
template <>
struct WType<kTypeQ8_0> {
    static constexpr int kBlockElems = 32, kBlockBytes = 34;
};
template <>
struct WType<kTypeQ4_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 144;
};
template <>
struct WType<kTypeQ6_K> {
    static constexpr int kBlockElems = 256, kBlockBytes = 210;
};

// ---------------------------------------------------------------------------------------------------------------
// Row functions: add the lane's share of S weight rows' products into acc[s][j] for each of the nc active columns.
// wr[s]: row s; xb: first column's image, cs: byte distance between columns.
// ---------------------------------------------------------------------------------------------------------------

// Activation image accessors (own_decode.hpp): column base xc (16-byte aligned), K values, dsz bytes between d and s.
//   q of block b: xc + 32 b;  d of block b: float at xc + K + 4 b;  s of block b: float at xc + K + dsz + 4 b.

template <int NC, int S>
__device__ __forceinline__ void row_q8_0(const char* const (&wr)[S], int nb, const char* xb, size_t cs, int K, int nc,
                                         int lane, float (&acc)[S][NC]) {
    // lane = 2 * (block % 16) + part: 16 of the 32 quants of one block
    const int part = lane & 1;
    const int bl = lane >> 1;
#pragma unroll 2
    for (int b0 = 0; b0 < nb; b0 += 16) {
        const int b = b0 + bl;
        if (b < nb) {
            float dw[S];
            unsigned v[S][4];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* wp = wr[s] + 34 * b;
                dw[s] = (DEC_ABLATE == 2) ? 0.5f : h2f(ld_u16(wp));
                // the 16 quants start at wp + 2 + 16 part, 2-byte aligned: four aligned words from the word below, the
                // tail as a 16-bit load (never a byte past the block), and a funnel shift when the start is odd-halfword
                const char* a = wp + 2 + 16 * part;
                const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
                const char* base = reinterpret_cast<const char*>(ua & ~static_cast<std::uintptr_t>(3));
                const unsigned sh = static_cast<unsigned>(ua & 2u) * 8u;
                const unsigned w0 = (DEC_ABLATE == 2) ? (unsigned) b : ld_u32(base), w1 = (DEC_ABLATE == 2) ? (unsigned) (b * 3) : ld_u32(base + 4), w2 = (DEC_ABLATE == 2) ? (unsigned) (b + s) : ld_u32(base + 8), w3 = (DEC_ABLATE == 2) ? (unsigned) (b ^ s) : ld_u32(base + 12);
                const unsigned t = (DEC_ABLATE == 2) ? 7u : ld_u16(a + 14);
                v[s][0] = __funnelshift_r(w0, w1, sh);
                v[s][1] = __funnelshift_r(w1, w2, sh);
                v[s][2] = __funnelshift_r(w2, w3, sh);
                v[s][3] = __funnelshift_r(w3, t, sh);
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + j * cs;
                    const float da = (DEC_ABLATE == 1) ? 1.0f + 0.01f * (float) (b + j) : ld_f32(xc + K + 4 * b);
                    const int4 a = (DEC_ABLATE == 1) ? make_int4(b + j, b * j, b ^ j, b - j) : ld_i32x4(xc + 32 * (size_t) b + 16 * part);
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        int sum = dp4a_s8(static_cast<int>(v[s][0]), a.x, 0);
                        sum = dp4a_s8(static_cast<int>(v[s][1]), a.y, sum);
                        sum = dp4a_s8(static_cast<int>(v[s][2]), a.z, sum);
                        sum = dp4a_s8(static_cast<int>(v[s][3]), a.w, sum);
                        acc[s][j] = __fmaf_rn(static_cast<float>(sum), __fmul_rn(dw[s], da), acc[s][j]);
                    }
                }
            }
        }
    }
}

template <int NC, int S>
__device__ __forceinline__ void row_q4_k(const char* const (&wr)[S], int nsb, const char* xb, size_t cs, int K, size_t dsz,
                                         int nc, int lane, float (&acc)[S][NC]) {
    const int g = lane >> 3;
    const int m = lane & 7;
    const unsigned sh = (g & 1) * 16;
    const bool hi = g >= 2;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        unsigned dd[S], w0[S], w1[S], w2[S], qs[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const char* p = wr[s] + 144 * sb;
            dd[s] = ld_u32(p);
            w0[s] = ld_u32(p + 4);
            w1[s] = ld_u32(p + 8);
            w2[s] = ld_u32(p + 12);
            qs[s] = ld_u32(p + 16 + 32 * g + 4 * m);
        }
        float dsc0[S], dsc1[S], mm0[S], mm1[S];
        int lo4[S], hi4[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const unsigned a0 = w0[s] >> sh, a1 = w1[s] >> sh, a2 = w2[s] >> sh;
            const float d = h2f(dd[s] & 0xffffu), dmin = h2f(dd[s] >> 16);
            // the two 6-bit scales and minimums of sub-blocks 2g, 2g+1, one per byte (FORMAT-SPEC section 3)
            const unsigned scp = hi ? ((a2 & 0x0f0fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3f3fu);
            const unsigned mnp = hi ? (((a2 >> 4) & 0x0f0fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3f3fu);
            dsc0[s] = __fmul_rn(d, static_cast<float>(scp & 0xffu));
            dsc1[s] = __fmul_rn(d, static_cast<float>((scp >> 8) & 0xffu));
            mm0[s] = m == 0 ? __fmul_rn(dmin, static_cast<float>(mnp & 0xffu)) : 0.0f;
            mm1[s] = m == 0 ? __fmul_rn(dmin, static_cast<float>((mnp >> 8) & 0xffu)) : 0.0f;
            lo4[s] = static_cast<int>(qs[s] & 0x0f0f0f0fu);
            hi4[s] = static_cast<int>((qs[s] >> 4) & 0x0f0f0f0fu);
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const char* xc = xb + j * cs;
                const size_t blk = 8 * (size_t) sb + 2 * g;   // the lane's two sub-blocks are blocks blk, blk + 1
                const float2 ds0 = ld_f32x2(xc + K + 4 * blk);
                const float2 ss0 = ld_f32x2(xc + K + dsz + 4 * blk);
                const int q0 = ld_i32(xc + 32 * blk + 4 * m), q1 = ld_i32(xc + 32 * blk + 32 + 4 * m);
#pragma unroll
                for (int s = 0; s < S; ++s) {
                    const int i0 = dp4a_s8(lo4[s], q0, 0);
                    const int i1 = dp4a_s8(hi4[s], q1, 0);
                    float a = acc[s][j];
                    a = __fmaf_rn(static_cast<float>(i0), __fmul_rn(dsc0[s], ds0.x), a);
                    a = __fmaf_rn(-mm0[s], ss0.x, a);
                    a = __fmaf_rn(static_cast<float>(i1), __fmul_rn(dsc1[s], ds0.y), a);
                    a = __fmaf_rn(-mm1[s], ss0.y, a);
                    acc[s][j] = a;
                }
            }
        }
    }
}

/// (x - 32) in every byte of x, x bytes in 0..63.
__device__ __forceinline__ int bias32_bytes(unsigned x) {
    const unsigned mk = (~x) & 0x20202020u;
    return static_cast<int>((x & 0x1f1f1f1fu) | (mk * 7u));
}

template <int NC, int S>
__device__ __forceinline__ void row_q6_k(const char* const (&wr)[S], int nsb, const char* xb, size_t cs, int K, int nc,
                                         int lane, float (&acc)[S][NC]) {
    const int h = lane >> 4;
    const int u = lane & 15;
    const int n = u >> 3;
    const int up = u & 7;
    const int sub = up >> 2;  // which 16-run of the 32 this lane's four quants lie in
#pragma unroll 2
    for (int it = 0; 2 * it < nsb; ++it) {
        const int sb = 2 * it + h;
        if (sb < nsb) {
            int qv[S][4], sc[S][4];
            float d[S];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const char* p = wr[s] + 210 * sb;
                const unsigned qla = ld_u32_h(p + 64 * n + 4 * up);
                const unsigned qlb = ld_u32_h(p + 64 * n + 32 + 4 * up);
                const unsigned qh = ld_u32_h(p + 128 + 32 * n + 4 * up);
                d[s] = h2f(ld_u16(p + 208));
                qv[s][0] = bias32_bytes((qla & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4));
                qv[s][1] = bias32_bytes((qlb & 0x0f0f0f0fu) | (((qh >> 2) & 0x03030303u) << 4));
                qv[s][2] = bias32_bytes(((qla >> 4) & 0x0f0f0f0fu) | (((qh >> 4) & 0x03030303u) << 4));
                qv[s][3] = bias32_bytes(((qlb >> 4) & 0x0f0f0f0fu) | (((qh >> 6) & 0x03030303u) << 4));
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    sc[s][r] = static_cast<int>(static_cast<signed char>(__ldg(reinterpret_cast<const unsigned char*>(p + 192 + 8 * n + 2 * r + sub))));
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* xc = xb + j * cs;
                    const size_t blk = 8 * (size_t) sb + 4 * n;   // the lane's four runs are blocks blk .. blk + 3
                    const float4 da = ld_f32x4(xc + K + 4 * blk);
                    int aq[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) aq[r] = ld_i32(xc + 32 * (blk + r) + 4 * up);
                    const float dav[4] = {da.x, da.y, da.z, da.w};
#pragma unroll
                    for (int s = 0; s < S; ++s) {
                        float a = acc[s][j];
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int isum = dp4a_s8(qv[s][r], aq[r], 0);
                            a = __fmaf_rn(static_cast<float>(sc[s][r] * isum), __fmul_rn(d[s], dav[r]), a);
                        }
                        acc[s][j] = a;
                    }
                }
            }
        }
    }
}

template <int T, int NC, int S>
__device__ __forceinline__ void row_dot(const char* const (&wr)[S], int n_in, size_t dsz, const char* xb, size_t cs, int nc,
                                        int lane, float (&acc)[S][NC]) {
    if constexpr (T == kTypeQ8_0) row_q8_0<NC, S>(wr, n_in / 32, xb, cs, n_in, nc, lane, acc);
    else if constexpr (T == kTypeQ4_K) row_q4_k<NC, S>(wr, n_in / 256, xb, cs, n_in, dsz, nc, lane, acc);
    else row_q6_k<NC, S>(wr, n_in / 256, xb, cs, n_in, nc, lane, acc);
}

__device__ __forceinline__ float butterfly1(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

struct DArgs {
    const char* w0;
    size_t ws0;
    const char* w1;  // pair: the second matrix
    size_t ws1;
    const int32_t* idx;  // group -> matrix; null = identity; negative = skip
    const char* x;
    size_t xs;     // bytes between groups (mode 0) or entries (mode 1)
    size_t rowb;   // bytes of one activation column
    size_t dsz;    // bytes between the d and s arrays of a column
    float* y0;
    float* y1;
    int n_in, n_out, ncols, items, n_group;
};

/// MODE 0: item = (group, chunk of NC columns of that group). MODE 1 (window): item = entry; the entry leads a run of
/// up to NC consecutive entries with the same matrix index, which share the weight loads.
/// R rows a warp; PAIR adds the same rows of the second matrix.
template <int T, int NC, bool PAIR, int MODE, int R>
__global__ void __launch_bounds__(kBlockThreads) mv_kernel(const DArgs a) {
    constexpr int S = PAIR ? 2 * R : R;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5)) * R;
    if (row0 >= a.n_out) return;
    constexpr size_t kBlk = WType<T>::kBlockBytes;
    const size_t wrow_bytes = (size_t) (a.n_in / WType<T>::kBlockElems) * kBlk;
    const int nchunk = (a.ncols + NC - 1) / NC;
    for (int item = blockIdx.y; item < a.items; item += gridDim.y) {
        int g, nc;
        const char* xb;
        size_t cs;
        size_t yoff;
        if (MODE == 0) {
            g = item / nchunk;
            const int c0 = (item - g * nchunk) * NC;
            nc = min(NC, a.ncols - c0);
            xb = a.x + (size_t) g * a.xs + (size_t) c0 * a.rowb;
            cs = a.rowb;
            yoff = ((size_t) g * a.ncols + c0) * (size_t) a.n_out;
        } else {
            g = item;
            const int id = a.idx[g];
            if (id < 0) continue;
            int pos = 0;
            while (g - 1 - pos >= 0 && a.idx[g - 1 - pos] == id) ++pos;
            if (pos % NC != 0) continue;
            nc = 1;
            while (nc < NC && g + nc < a.n_group && a.idx[g + nc] == id) ++nc;
            xb = a.x + (size_t) g * a.xs;
            cs = a.xs;
            yoff = (size_t) g * (size_t) a.n_out;
        }
        const int mi = a.idx != nullptr ? a.idx[g] : g;
        if (mi < 0) continue;
        const char* wr[S];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t rr = (size_t) min(row0 + r, a.n_out - 1) * wrow_bytes;   // a row past the end repeats the last
            wr[r] = a.w0 + (size_t) mi * a.ws0 + rr;
            if constexpr (PAIR) wr[R + r] = a.w1 + (size_t) mi * a.ws1 + rr;
        }
        float acc[S][NC];
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = 0.0f;
        row_dot<T, NC, S>(wr, a.n_in, a.dsz, xb, cs, nc, lane, acc);
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int j = 0; j < NC; ++j) acc[s][j] = butterfly1(acc[s][j]);
        if (lane == 0) {
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const int row = row0 + (s % R);
                float* y = (PAIR && s >= R) ? a.y1 : a.y0;
                if (row < a.n_out) {
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        if (j < nc) y[yoff + (size_t) j * a.n_out + row] = acc[s][j];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------------------------

template <int T, int NC, bool PAIR, int MODE, int R>
void launch(const DArgs& a, int grid_y_cap, cudaStream_t s) {
    const int cap = std::min(grid_y_cap, kMaxGridY);
    const int rows_per_block = kWarpsPerBlock * R;
    const dim3 grid((unsigned) ((a.n_out + rows_per_block - 1) / rows_per_block), (unsigned) std::max(1, std::min(a.items, cap)), 1);
    mv_kernel<T, NC, PAIR, MODE, R><<<grid, kBlockThreads, 0, s>>>(a);
}

/// R rows a warp amortise the activation loads (the L1 wavefronts that bound the multi-column kernels) over R rows of
/// weights. R never changes a bit of the result (every row has its own accumulators and the same order), so it is
/// picked from the launch size: up to RMAX, fewer when the launch would not fill the GPU with warps.
template <int T, int NC, bool PAIR, int MODE, int RMAX>
void launch_r(const DArgs& a, int cap, cudaStream_t s) {
    int r = RMAX;
    const int forced = g_rows_override.load(std::memory_order_relaxed);
    if (forced > 0) r = forced < RMAX ? forced : RMAX;
    else while (r > 1 && (long long) ((a.n_out + r - 1) / r) * a.items < 6144) r >>= 1;
    if constexpr (RMAX >= 4) {
        if (r >= 4) return launch<T, NC, PAIR, MODE, 4>(a, cap, s);
    }
    if constexpr (RMAX >= 2) {
        if (r >= 2) return launch<T, NC, PAIR, MODE, 2>(a, cap, s);
    }
    launch<T, NC, PAIR, MODE, 1>(a, cap, s);
}

template <int T, bool PAIR, int MODE>
void launch_nc(int nc_max, const DArgs& a, int cap, cudaStream_t s) {
    // Q8_0 weights cost five load requests a block, so more rows a warp than 2 stops paying there; a pair carries two
    // matrices already and takes half the rows.
    constexpr int kWide = (T == kTypeQ8_0) ? 2 : 4;
    if (MODE == 1) return launch_r<T, 4, PAIR, MODE, 2>(a, cap, s);   // runs of up to 4 entries share a weight load
    if (nc_max <= 1) launch_r<T, 1, PAIR, MODE, PAIR ? 2 : kWide>(a, cap, s);
    else if (nc_max <= 2) launch_r<T, 2, PAIR, MODE, PAIR ? 2 : kWide>(a, cap, s);
    else if (nc_max <= 4) launch_r<T, 4, PAIR, MODE, PAIR ? 2 : kWide>(a, cap, s);
    else if (nc_max <= 8) launch_r<T, 8, PAIR, MODE, PAIR ? 1 : 2>(a, cap, s);
    else launch_r<T, 16, PAIR, MODE, 1>(a, cap, s);
}

template <bool PAIR, int MODE>
bool launch_type(int type, int nc_max, const DArgs& a, int cap, cudaStream_t s) {
    switch (type) {
        case kTypeQ8_0: launch_nc<kTypeQ8_0, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ4_K: launch_nc<kTypeQ4_K, PAIR, MODE>(nc_max, a, cap, s); return true;
        case kTypeQ6_K: launch_nc<kTypeQ6_K, PAIR, MODE>(nc_max, a, cap, s); return true;
        default: return false;
    }
}

int block_elems(int type) { return type == kTypeQ8_0 ? 32 : 256; }
int block_bytes(int type) { return type == kTypeQ8_0 ? 34 : type == kTypeQ4_K ? 144 : 210; }

void check_shape(const char* who, int type, int n_in, int n_out, int ncols, const void* s) {
    if (s == nullptr) throw std::invalid_argument(std::string(who) + ": a stream is required");
    if (n_in <= 0 || n_out <= 0 || ncols < 1 || n_in % block_elems(type) != 0)
        throw std::invalid_argument(std::string(who) + ": bad shape (n_in " + std::to_string(n_in) + " n_out " +
                                    std::to_string(n_out) + " ncols " + std::to_string(ncols) + ") for type " +
                                    std::to_string(type));
}

int nc_for(int nc_max) { return nc_max <= 1 ? 1 : nc_max <= 2 ? 2 : nc_max <= 4 ? 4 : nc_max <= 8 ? 8 : 16; }

/// One matrix per group (stride ws), `ncols` columns, optionally paired, mode 0.
bool run_grouped(const char* who, int type, const void* w1, size_t ws1, const void* w2, size_t ws2, const void* x,
                 size_t xs, float* y1, float* y2, int n_in, int n_out, int n_group, int ncols, void* stream,
                 const int32_t* idx, int grid_cap, bool throw_unsupported) {
    if (!mmvq_supported(type)) {
        if (throw_unsupported) throw std::invalid_argument(std::string(who) + ": unsupported weight type " + std::to_string(type));
        return false;
    }
    check_shape(who, type, n_in, n_out, ncols, stream);
    if (n_group < 1) return true;
    const int nc_max = std::min(ncols, 16);
    const int nc = nc_for(nc_max);
    const int nchunk = (ncols + nc - 1) / nc;
    DArgs a{};
    a.w0 = static_cast<const char*>(w1);
    a.ws0 = ws1;
    a.w1 = static_cast<const char*>(w2);
    a.ws1 = ws2;
    a.idx = idx;
    a.x = static_cast<const char*>(x);
    a.xs = xs;
    a.rowb = act_row_size(n_in);
    a.dsz = row_dsz(n_in);
    a.y0 = y1;
    a.y1 = y2;
    a.n_in = n_in;
    a.n_out = n_out;
    a.ncols = ncols;
    a.n_group = n_group;
    a.items = n_group * nchunk;
    const auto s = static_cast<cudaStream_t>(stream);
    return w2 != nullptr ? launch_type<true, 0>(type, nc_max, a, grid_cap, s) : launch_type<false, 0>(type, nc_max, a, grid_cap, s);
}

bool run_window(const char* who, int type, const void* w1, size_t ws1, const void* w2, size_t ws2, const void* x,
                size_t xs, float* y1, float* y2, int n_in, int n_out, int n_group, void* stream, const int32_t* idx) {
    if (!mmvq_supported(type)) return false;
    check_shape(who, type, n_in, n_out, 1, stream);
    if (idx == nullptr) throw std::invalid_argument(std::string(who) + ": the window needs its index array");
    if (n_group < 1) return true;
    DArgs a{};
    a.w0 = static_cast<const char*>(w1);
    a.ws0 = ws1;
    a.w1 = static_cast<const char*>(w2);
    a.ws1 = ws2;
    a.idx = idx;
    a.x = static_cast<const char*>(x);
    a.xs = xs;
    a.rowb = act_row_size(n_in);
    a.dsz = row_dsz(n_in);
    a.y0 = y1;
    a.y1 = y2;
    a.n_in = n_in;
    a.n_out = n_out;
    a.ncols = 1;
    a.n_group = n_group;
    a.items = n_group;
    const auto s = static_cast<cudaStream_t>(stream);
    return w2 != nullptr ? launch_type<true, 1>(type, 8, a, kMaxGridY, s) : launch_type<false, 1>(type, 8, a, kMaxGridY, s);
}

}  // namespace

void mmvq_set_rows_per_warp(int r) { g_rows_override.store(r, std::memory_order_relaxed); }

bool mmvq_supported(int type) noexcept { return type == kTypeQ8_0 || type == kTypeQ4_K || type == kTypeQ6_K; }

std::size_t mmvq_weight_bytes(int type, int n_in, int n_out) {
    switch (type) {
        case kTypeF32: return (std::size_t) n_in * n_out * 4;
        case kTypeF16:
        case kTypeBF16: return (std::size_t) n_in * n_out * 2;
        case kTypeQ8_0:
        case kTypeQ4_K:
        case kTypeQ6_K:
            if (n_in % block_elems(type) != 0) throw std::invalid_argument("mmvq_weight_bytes: n_in is not a whole number of blocks");
            return (std::size_t) (n_in / block_elems(type)) * block_bytes(type) * (std::size_t) n_out;
        default: throw std::invalid_argument("mmvq_weight_bytes: unsupported weight type " + std::to_string(type));
    }
}

void mmvq(int type, const void* weights, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    run_grouped("mmvq", type, weights, 0, nullptr, 0, x, 0, y, nullptr, n_in, n_out, 1, ncols, stream, nullptr,
                kMaxGridY, true);
}

bool mmvq_pair(int type, const void* w1, const void* w2, const void* x, float* y1, float* y2, int n_in, int n_out,
               int ncols, void* stream) {
    return run_grouped("mmvq_pair", type, w1, 0, w2, 0, x, 0, y1, y2, n_in, n_out, 1, ncols, stream, nullptr,
                       kMaxGridY, false);
}

bool mmvq_grouped_supported(int type, int ncols) { return mmvq_supported(type) && ncols == 1; }

void mmvq_grouped_context(int type, const void* weights, std::size_t w_stride_bytes, const void* x,
                          std::size_t x_stride_bytes, float* y, int n_in, int n_out, int n_group, void* stream,
                          const int32_t* w_index, int) {
    run_grouped("mmvq_grouped", type, weights, w_stride_bytes, nullptr, 0, x, x_stride_bytes, y, nullptr, n_in, n_out,
                n_group, 1, stream, w_index, kMaxGridY, true);
}

void mmvq_grouped(int type, const void* weights, std::size_t w_stride_bytes, const void* x, std::size_t x_stride_bytes,
                  float* y, int n_in, int n_out, int n_group, void* stream, const int32_t* w_index) {
    mmvq_grouped_context(type, weights, w_stride_bytes, x, x_stride_bytes, y, n_in, n_out, n_group, stream, w_index, 1);
}

bool mmvq_grouped_pair(int type, const void* w1, std::size_t w1_stride_bytes, const void* w2,
                       std::size_t w2_stride_bytes, const void* x, std::size_t x_stride_bytes, float* y1, float* y2,
                       int n_in, int n_out, int n_group, void* stream, const int32_t* w_index, int) {
    return run_grouped("mmvq_grouped_pair", type, w1, w1_stride_bytes, w2, w2_stride_bytes, x, x_stride_bytes, y1, y2,
                       n_in, n_out, n_group, 1, stream, w_index, kMaxGridY, false);
}

bool mmvq_grouped_multi(int type, const void* weights, std::size_t w_stride_bytes, const void* x,
                        std::size_t x_stride_bytes, float* y, int n_in, int n_out, int n_group, int ncols, void* stream,
                        const int32_t* w_index) {
    if (ncols < 1 || ncols > 16) return false;
    return run_grouped("mmvq_grouped_multi", type, weights, w_stride_bytes, nullptr, 0, x, x_stride_bytes, y, nullptr,
                       n_in, n_out, n_group, ncols, stream, w_index, kMaxGridY, false);
}

bool mmvq_grouped_compact_pair(int type, const void* gate, std::size_t gs, const void* up, std::size_t us,
                               const void* x, std::size_t xs, float* yg, float* yu, int ni, int no, int ng,
                               void* stream, const int32_t* ids, int) {
    return mmvq_grouped_pair(type, gate, gs, up, us, x, xs, yg, yu, ni, no, ng, stream, ids, 1);
}

void mmvq_grouped_compact_miss(int type, const void* weights, std::size_t ws, const void* x, std::size_t xs, float* y,
                               int ni, int no, int ng, void* stream, const int32_t* ids, int) {
    mmvq_grouped_context(type, weights, ws, x, xs, y, ni, no, ng, stream, ids, 1);
}

bool mmvq_window(int type, const void* weights, std::size_t w_stride, const void* x, std::size_t x_stride, float* y,
                 int n_in, int n_out, int n_group, void* stream, const int32_t* sorted_ids, const void* weights2,
                 std::size_t w_stride2, float* y2) {
    if ((weights2 == nullptr) != (y2 == nullptr)) return false;
    return run_window("mmvq_window", type, weights, w_stride, weights2, w_stride2, x, x_stride, y, y2, n_in, n_out,
                      n_group, stream, sorted_ids);
}

bool mmvq_window_pair(int type, const void* gate, std::size_t gate_stride, const void* up, std::size_t up_stride,
                      const void* x, std::size_t x_stride, float* ygate, float* yup, int ni, int no, int entries,
                      const int32_t* indices, int, void* stream) {
    return run_window("mmvq_window_pair", type, gate, gate_stride, up, up_stride, x, x_stride, ygate, yup, ni, no,
                      entries, stream, indices);
}

bool mmvq_window_striped_pair(int type, const void* gate, std::size_t gs, const void* up, std::size_t us,
                              const void* x, std::size_t xs, float* yg, float* yu, int ni, int no, int entries,
                              void* stream, const int32_t* ids, int stripes) {
    return run_grouped("mmvq_window_striped_pair", type, gate, gs, up, us, x, xs, yg, yu, ni, no, entries, 1, stream, ids,
                       std::max(1, stripes), false);
}

bool mmvq_window_striped(int type, const void* w, std::size_t ws, const void* x, std::size_t xs, float* y, int ni,
                         int no, int entries, void* stream, const int32_t* ids, int stripes) {
    return run_grouped("mmvq_window_striped", type, w, ws, nullptr, 0, x, xs, y, nullptr, ni, no, entries, 1, stream, ids,
                       std::max(1, stripes), false);
}

}  // namespace strata::hy4_flash::own
