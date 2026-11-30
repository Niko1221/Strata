// Strata's own decode matvec family for Q4_K / Q6_K / Q8_0 weights against rule-D activation images.
// Clean-room (FORMAT-SPEC.md, act_format.hpp and public maths only). One templated kernel serves every variant: the
// variants differ only in how an "item" (one weight matrix applied to up to NC activation columns) is addressed.
//
// A warp computes one output row of every column of its item.  Reduction contract (see own_decode.hpp): each lane keeps
// one fp32 partial per column, fed in a fixed order by the lane's fixed share of the row's blocks:
//   Q8_0: warp iteration it covers blocks 8*it .. 8*it+7; lane = 4*(block % 8) + part, part = 8 of the 32 int8.
//   Q4_K: one 256-superblock a warp iteration; lane = 8*g + m reads qs word 8g+m (g: 64-element group, m: 4 bytes) and so
//         owns elements 4m..4m+3 of sub-blocks 2g and 2g+1; lane m == 0 also applies the minimum terms of both.
//   Q6_K: two superblocks a warp iteration (half-warp each); lane = 16*h + 8*n + u reads 4 consecutive quants of the
//         four 32-runs p = 0..3 of 128-half n (16 elements), one exact int32 dot a run, scaled by its sub-block scale.
// then the 32 partials are added by xor-butterfly 16, 8, 4, 2, 1.  Window / pair / grouped / multi-column launches
// therefore give each output the same bits.
#include "strata/hy4flash_gguf/own_decode.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include "own/act_quant.cuh"

namespace strata::hy4_flash::own {
namespace {

constexpr int kRowsPerBlock = 4;  // warps a block
constexpr int kBlockThreads = 32 * kRowsPerBlock;
constexpr int kMaxGridY = 65535;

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

__device__ __forceinline__ unsigned ld_u16(const char* p) {
    return __ldg(reinterpret_cast<const unsigned short*>(p));
}
__device__ __forceinline__ unsigned ld_u32(const char* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }
/// A 4-byte value at a 2-byte aligned address.
__device__ __forceinline__ unsigned ld_u32_h(const char* p) { return ld_u16(p) | (ld_u16(p + 2) << 16); }
__device__ __forceinline__ float ld_f32(const char* p) { return __ldg(reinterpret_cast<const float*>(p)); }
__device__ __forceinline__ int ld_i32(const char* p) { return __ldg(reinterpret_cast<const int*>(p)); }
__device__ __forceinline__ float h2f(unsigned bits) { return __half2float(__ushort_as_half(static_cast<unsigned short>(bits))); }

constexpr int kActBlockB = 40;
constexpr int kActQ = 8;  // offset of q in an ActBlock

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
// Row functions: add the lane's share of one weight row's products into acc[j] for each of the nc active columns.
// xb: first column's image, cs: byte distance between columns.
// ---------------------------------------------------------------------------------------------------------------

template <int NC>
__device__ __forceinline__ void row_q8_0(const char* wrow, int nb, const char* xb, size_t cs, int nc, int lane,
                                         float (&acc)[NC]) {
    const int part = lane & 3;
    const int bl = lane >> 2;
#pragma unroll 4
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int b = b0 + bl;
        if (b < nb) {
            const char* wp = wrow + 34 * b;
            const float dw = h2f(ld_u16(wp));
            const char* q = wp + 2 + 8 * part;
            const int w0 = static_cast<int>(ld_u32_h(q));
            const int w1 = static_cast<int>(ld_u32_h(q + 4));
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    const char* ab = xb + j * cs + (size_t) kActBlockB * b;
                    const float da = ld_f32(ab);
                    const int a0 = ld_i32(ab + kActQ + 8 * part);
                    const int a1 = ld_i32(ab + kActQ + 8 * part + 4);
                    const int s = dp4a_s8(w1, a1, dp4a_s8(w0, a0, 0));
                    acc[j] = __fmaf_rn(static_cast<float>(s), __fmul_rn(dw, da), acc[j]);
                }
            }
        }
    }
}

template <int NC>
__device__ __forceinline__ void row_q4_k(const char* wrow, int nsb, const char* xb, size_t cs, int nc, int lane,
                                         float (&acc)[NC]) {
    const int g = lane >> 3;
    const int m = lane & 7;
    const unsigned sh = (g & 1) * 16;
    const bool hi = g >= 2;
#pragma unroll 3
    for (int sb = 0; sb < nsb; ++sb) {
        const char* p = wrow + 144 * sb;
        const unsigned dd = ld_u32(p);
        const unsigned w0 = ld_u32(p + 4) >> sh, w1 = ld_u32(p + 8) >> sh, w2 = ld_u32(p + 12) >> sh;
        const unsigned qs = ld_u32(p + 16 + 32 * g + 4 * m);
        const float d = h2f(dd & 0xffffu), dmin = h2f(dd >> 16);
        // the two 6-bit scales and minimums of sub-blocks 2g, 2g+1, one per byte (FORMAT-SPEC section 3)
        const unsigned scp = hi ? ((w2 & 0x0f0fu) | (((w0 >> 6) & 0x0303u) << 4)) : (w0 & 0x3f3fu);
        const unsigned mnp = hi ? (((w2 >> 4) & 0x0f0fu) | (((w1 >> 6) & 0x0303u) << 4)) : (w1 & 0x3f3fu);
        const float dsc0 = __fmul_rn(d, static_cast<float>(scp & 0xffu));
        const float dsc1 = __fmul_rn(d, static_cast<float>((scp >> 8) & 0xffu));
        const float mm0 = m == 0 ? __fmul_rn(dmin, static_cast<float>(mnp & 0xffu)) : 0.0f;
        const float mm1 = m == 0 ? __fmul_rn(dmin, static_cast<float>((mnp >> 8) & 0xffu)) : 0.0f;
        const int lo4 = static_cast<int>(qs & 0x0f0f0f0fu);
        const int hi4 = static_cast<int>((qs >> 4) & 0x0f0f0f0fu);
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const char* a0b = xb + j * cs + (size_t) kActBlockB * (8 * sb + 2 * g);
                const char* a1b = a0b + kActBlockB;
                const float da0 = ld_f32(a0b), sa0 = ld_f32(a0b + 4);
                const float da1 = ld_f32(a1b), sa1 = ld_f32(a1b + 4);
                const int i0 = dp4a_s8(lo4, ld_i32(a0b + kActQ + 4 * m), 0);
                const int i1 = dp4a_s8(hi4, ld_i32(a1b + kActQ + 4 * m), 0);
                float a = acc[j];
                a = __fmaf_rn(static_cast<float>(i0), __fmul_rn(dsc0, da0), a);
                a = __fmaf_rn(-mm0, sa0, a);
                a = __fmaf_rn(static_cast<float>(i1), __fmul_rn(dsc1, da1), a);
                a = __fmaf_rn(-mm1, sa1, a);
                acc[j] = a;
            }
        }
    }
}

/// (x - 32) in every byte of x, x bytes in 0..63.
__device__ __forceinline__ int bias32_bytes(unsigned x) {
    const unsigned mk = (~x) & 0x20202020u;
    return static_cast<int>((x & 0x1f1f1f1fu) | (mk * 7u));
}

template <int NC>
__device__ __forceinline__ void row_q6_k(const char* wrow, int nsb, const char* xb, size_t cs, int nc, int lane,
                                         float (&acc)[NC]) {
    const int h = lane >> 4;
    const int u = lane & 15;
    const int n = u >> 3;
    const int up = u & 7;
    const int sub = up >> 2;  // which 16-run of the 32 this lane's four quants lie in
#pragma unroll 2
    for (int it = 0; 2 * it < nsb; ++it) {
        const int sb = 2 * it + h;
        if (sb < nsb) {
            const char* p = wrow + 210 * sb;
            const unsigned qla = ld_u32_h(p + 64 * n + 4 * up);
            const unsigned qlb = ld_u32_h(p + 64 * n + 32 + 4 * up);
            const unsigned qh = ld_u32_h(p + 128 + 32 * n + 4 * up);
            const float d = h2f(ld_u16(p + 208));
            int qv[4];
            qv[0] = bias32_bytes((qla & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4));
            qv[1] = bias32_bytes((qlb & 0x0f0f0f0fu) | (((qh >> 2) & 0x03030303u) << 4));
            qv[2] = bias32_bytes(((qla >> 4) & 0x0f0f0f0fu) | (((qh >> 4) & 0x03030303u) << 4));
            qv[3] = bias32_bytes(((qlb >> 4) & 0x0f0f0f0fu) | (((qh >> 6) & 0x03030303u) << 4));
            int sc[4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
                sc[r] = static_cast<int>(static_cast<signed char>(__ldg(reinterpret_cast<const unsigned char*>(p + 192 + 8 * n + 2 * r + sub))));
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                if (j < nc) {
                    float a = acc[j];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const char* ab = xb + j * cs + (size_t) kActBlockB * (8 * sb + 4 * n + r);
                        const float da = ld_f32(ab);
                        const int isum = dp4a_s8(qv[r], ld_i32(ab + kActQ + 4 * up), 0);
                        a = __fmaf_rn(static_cast<float>(sc[r] * isum), __fmul_rn(d, da), a);
                    }
                    acc[j] = a;
                }
            }
        }
    }
}

template <int T, int NC>
__device__ __forceinline__ void row_dot(const char* wrow, int n_in, const char* xb, size_t cs, int nc, int lane,
                                        float (&acc)[NC]) {
    if constexpr (T == kTypeQ8_0) row_q8_0<NC>(wrow, n_in / 32, xb, cs, nc, lane, acc);
    else if constexpr (T == kTypeQ4_K) row_q4_k<NC>(wrow, n_in / 256, xb, cs, nc, lane, acc);
    else row_q6_k<NC>(wrow, n_in / 256, xb, cs, nc, lane, acc);
}

template <int NC>
__device__ __forceinline__ void butterfly(float (&acc)[NC]) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float v = acc[j];
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
        acc[j] = v;
    }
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
    float* y0;
    float* y1;
    int n_in, n_out, ncols, items, n_group;
};

/// MODE 0: item = (group, chunk of NC columns of that group). MODE 1 (window): item = entry; the entry leads a run of
/// up to NC consecutive entries with the same matrix index, which share the weight loads.
template <int T, int NC, bool PAIR, int MODE>
__global__ void __launch_bounds__(kBlockThreads) mv_kernel(const DArgs a) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kRowsPerBlock + (threadIdx.x >> 5);
    if (row >= a.n_out) return;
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
        float acc[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
        row_dot<T, NC>(a.w0 + (size_t) mi * a.ws0 + (size_t) row * wrow_bytes, a.n_in, xb, cs, nc, lane, acc);
        butterfly<NC>(acc);
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (j < nc) a.y0[yoff + (size_t) j * a.n_out + row] = acc[j];
        }
        if constexpr (PAIR) {
            float acc2[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) acc2[j] = 0.0f;
            row_dot<T, NC>(a.w1 + (size_t) mi * a.ws1 + (size_t) row * wrow_bytes, a.n_in, xb, cs, nc, lane, acc2);
            butterfly<NC>(acc2);
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    if (j < nc) a.y1[yoff + (size_t) j * a.n_out + row] = acc2[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------------------------

template <int T, int NC, bool PAIR, int MODE>
void launch(const DArgs& a, int grid_y_cap, cudaStream_t s) {
    const int cap = std::min(grid_y_cap, kMaxGridY);
    const dim3 grid((unsigned) ((a.n_out + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) std::max(1, std::min(a.items, cap)), 1);
    mv_kernel<T, NC, PAIR, MODE><<<grid, kBlockThreads, 0, s>>>(a);
}

template <int T, bool PAIR, int MODE>
void launch_nc(int nc_max, const DArgs& a, int cap, cudaStream_t s) {
    if (MODE == 1) return launch<T, 8, PAIR, MODE>(a, cap, s);
    if (nc_max <= 1) launch<T, 1, PAIR, MODE>(a, cap, s);
    else if (nc_max <= 2) launch<T, 2, PAIR, MODE>(a, cap, s);
    else if (nc_max <= 4) launch<T, 4, PAIR, MODE>(a, cap, s);
    else launch<T, 8, PAIR, MODE>(a, cap, s);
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
    const int nc_max = std::min(ncols, 8);
    const int nchunk = (ncols + (nc_max <= 1 ? 1 : nc_max <= 2 ? 2 : nc_max <= 4 ? 4 : 8) - 1) /
                       (nc_max <= 1 ? 1 : nc_max <= 2 ? 2 : nc_max <= 4 ? 4 : 8);
    DArgs a{};
    a.w0 = static_cast<const char*>(w1);
    a.ws0 = ws1;
    a.w1 = static_cast<const char*>(w2);
    a.ws1 = ws2;
    a.idx = idx;
    a.x = static_cast<const char*>(x);
    a.xs = xs;
    a.rowb = act_row_bytes(n_in);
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
    a.rowb = act_row_bytes(n_in);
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
    if (ncols < 1 || ncols > 8) return false;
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
