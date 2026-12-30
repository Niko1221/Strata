// Cleanroom R=4 multi-row BF16x2 GEMV (nt=1..8 single weight read!) + 2-tier shortlist DFly LM head helper.
//
// Design:
//   - R=4 output rows per warp x 4 warps/CTA = 16 rows/CTA.
//   - 128-bit coalesced weight loads (`uint4` = 4x bf16x2 pairs = 8 BF16 weights per lane).
//   - Fast zero-shift upper-half BF16x2 -> FP32 unpack (`u << 16`, `u & 0xFFFF0000u`) with exact FP32 `__fmaf_rn`
//     accumulation in exact `c = lane; c*8 < n_in; c += 32` order + XOR butterfly (16,8,4,2,1) -> 0-ULP bit-exact
//     with `decode_misc.cu`'s `bf16_k` across ALL `ncols` (1..8)!
//   - For `NC == 1`: zero `__syncthreads()`, 4x memory-level parallelism on weights, L1-resident `x`.
//   - For `NC == 2..8`: exact per-`NC` specialization (`2, 3, 4, 5, 6, 7, 8`) staging 256-elem FP32 activation tiles
//     into `__shared__ float s_x[NC][256]` (2..8 KiB SMEM) so all 4 warps share activation loads and `output.weight`
//     (708 MiB) is read STRICTLY ONCE instead of 2x..4x!
#include "own/bf16_gemv_r4.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdint>

namespace strata::hy4_flash::own {
namespace {

constexpr int kR4Warps = 4;
constexpr int kR4Threads = 32 * kR4Warps;

std::atomic<std::uint64_t> g_r4_calls{0};
std::atomic<std::uint64_t> g_r4_wide_calls{0};
std::atomic<std::uint64_t> g_indexed_calls{0};
std::atomic<std::uint64_t> g_top2_calls{0};

inline bool r4_aligned16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float r4_butterfly(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

/// Unpack 4x bf16x2 pairs stored in `uint4 t` and FMA with 8 activation floats `(xa, xb)` in exact element order 0..7.
__device__ __forceinline__ float r4_fma8_bf16x2(float a, uint4 t, float4 xa, float4 xb) {
    a = __fmaf_rn(xa.x, __uint_as_float(t.x << 16), a);
    a = __fmaf_rn(xa.y, __uint_as_float(t.x & 0xFFFF0000u), a);
    a = __fmaf_rn(xa.z, __uint_as_float(t.y << 16), a);
    a = __fmaf_rn(xa.w, __uint_as_float(t.y & 0xFFFF0000u), a);
    a = __fmaf_rn(xb.x, __uint_as_float(t.z << 16), a);
    a = __fmaf_rn(xb.y, __uint_as_float(t.z & 0xFFFF0000u), a);
    a = __fmaf_rn(xb.z, __uint_as_float(t.w << 16), a);
    a = __fmaf_rn(xb.w, __uint_as_float(t.w & 0xFFFF0000u), a);
    return a;
}

__device__ __forceinline__ uint4 r4_load_w8_tail(const unsigned short* wr, long long k0, long long n_in) {
    unsigned short h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h[i] = (k0 + i < n_in) ? __ldg(wr + k0 + i) : static_cast<unsigned short>(0);
    }
    uint4 t;
    t.x = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
    t.y = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
    t.z = static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 16);
    t.w = static_cast<uint32_t>(h[6]) | (static_cast<uint32_t>(h[7]) << 16);
    return t;
}

// ---------------------------------------------------------------------------------------------------------------
// NC == 1 specialized R=4 BF16x2 kernel: ZERO __syncthreads(), 4x LDG.128 ILP, L1-resident x.
// ---------------------------------------------------------------------------------------------------------------
template <int R, bool VEC, bool XV, bool INDEXED>
__global__ void __launch_bounds__(kR4Threads, 4) bf16_r4_1col_k(
    const float* __restrict__ x,
    const unsigned short* __restrict__ w,
    std::size_t w_stride_bytes,
    const std::int32_t* __restrict__ row_ids,
    float* __restrict__ y,
    long long n_in, long long n_out, int ncols_total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const long long row0 = (static_cast<long long>(blockIdx.x) * kR4Warps + warp) * R;
    if (row0 >= n_out) return;

    const int g = static_cast<int>(blockIdx.y);
    const unsigned short* wg = reinterpret_cast<const unsigned short*>(
        reinterpret_cast<const char*>(w) + static_cast<std::size_t>(g) * w_stride_bytes);
    const float* xg = x + static_cast<long long>(g) * ncols_total * n_in;
    float* yg = y + static_cast<long long>(g) * ncols_total * n_out;

    const unsigned short* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const long long rr = (row0 + r < n_out) ? (row0 + r) : (n_out - 1);
        const long long src_r = INDEXED ? static_cast<long long>(__ldg(row_ids + rr)) : rr;
        wr[r] = wg + src_r * n_in;
    }

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (long long c = lane; c * 8 < n_in; c += 32) {
        const long long k0 = c * 8;
        float4 xa, xb;
        if constexpr (VEC && XV) {
            const float4* xp = reinterpret_cast<const float4*>(xg + k0);
            xa = __ldg(xp);
            xb = __ldg(xp + 1);
        } else if constexpr (VEC) {
            xa = make_float4(__ldg(xg + k0 + 0), __ldg(xg + k0 + 1), __ldg(xg + k0 + 2), __ldg(xg + k0 + 3));
            xb = make_float4(__ldg(xg + k0 + 4), __ldg(xg + k0 + 5), __ldg(xg + k0 + 6), __ldg(xg + k0 + 7));
        } else {
            xa = make_float4(k0 + 0 < n_in ? __ldg(xg + k0 + 0) : 0.f,
                             k0 + 1 < n_in ? __ldg(xg + k0 + 1) : 0.f,
                             k0 + 2 < n_in ? __ldg(xg + k0 + 2) : 0.f,
                             k0 + 3 < n_in ? __ldg(xg + k0 + 3) : 0.f);
            xb = make_float4(k0 + 4 < n_in ? __ldg(xg + k0 + 4) : 0.f,
                             k0 + 5 < n_in ? __ldg(xg + k0 + 5) : 0.f,
                             k0 + 6 < n_in ? __ldg(xg + k0 + 6) : 0.f,
                             k0 + 7 < n_in ? __ldg(xg + k0 + 7) : 0.f);
        }
        uint4 wt[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (VEC) wt[r] = __ldg(reinterpret_cast<const uint4*>(wr[r]) + c);
            else wt[r] = r4_load_w8_tail(wr[r], k0, n_in);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = r4_fma8_bf16x2(acc[r], wt[r], xa, xb);
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = r4_butterfly(acc[r]);
        if (lane == 0 && row0 + r < n_out) yg[row0 + r] = v;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// NC == 2..8 specialized R=4 BF16x2 kernel:
//   Cooperative SMEM broadcast of 256-elem FP32 activation tiles (`s_x[NC][256]`) across all 4 warps.
//   Reads the entire weight matrix STRICTLY ONCE for every `NC in 2..8`!
// ---------------------------------------------------------------------------------------------------------------
template <int NC, int R, bool VEC, bool XV, bool INDEXED>
__global__ void __launch_bounds__(kR4Threads, 2) bf16_r4_mcol_k(
    const float* __restrict__ x,
    const unsigned short* __restrict__ w,
    std::size_t w_stride_bytes,
    const std::int32_t* __restrict__ row_ids,
    float* __restrict__ y,
    long long n_in, long long n_out, int ncols_total) {
    __shared__ alignas(16) float s_x[NC][256];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long row0 = (static_cast<long long>(blockIdx.x) * kR4Warps + warp) * R;
    const bool warp_active = (row0 < n_out);

    const int g = static_cast<int>(blockIdx.y);
    const unsigned short* wg = reinterpret_cast<const unsigned short*>(
        reinterpret_cast<const char*>(w) + static_cast<std::size_t>(g) * w_stride_bytes);
    const float* xg = x + static_cast<long long>(g) * ncols_total * n_in;
    float* yg = y + static_cast<long long>(g) * ncols_total * n_out;

    const unsigned short* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const long long rr = (row0 + r < n_out) ? (row0 + r) : (n_out - 1);
        const long long src_r = INDEXED ? static_cast<long long>(__ldg(row_ids + rr)) : rr;
        wr[r] = wg + src_r * n_in;
    }

    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    for (long long k0 = 0; k0 < n_in; k0 += 256) {
        // Cooperatively load NC x 256 floats (NC * 64 float4s) into SMEM.
#pragma unroll
        for (int idx = tid; idx < NC * 64; idx += kR4Threads) {
            const int col = idx >> 6;
            const int f4i = idx & 63;
            const long long ki = k0 + static_cast<long long>(f4i) * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (ki + 4 <= n_in) {
                if constexpr (XV) {
                    v = __ldg(reinterpret_cast<const float4*>(xg + static_cast<long long>(col) * n_in + ki));
                } else {
                    const float* xp = xg + static_cast<long long>(col) * n_in + ki;
                    v = make_float4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
                }
            } else {
                const float* xp = xg + static_cast<long long>(col) * n_in;
                if (ki + 0 < n_in) v.x = __ldg(xp + ki + 0);
                if (ki + 1 < n_in) v.y = __ldg(xp + ki + 1);
                if (ki + 2 < n_in) v.z = __ldg(xp + ki + 2);
                if (ki + 3 < n_in) v.w = __ldg(xp + ki + 3);
            }
            *reinterpret_cast<float4*>(&s_x[col][f4i * 4]) = v;
        }
        __syncthreads();

        const long long kw = k0 + static_cast<long long>(lane) * 8;
        if (warp_active && kw < n_in) {
            const long long c = kw >> 3;
            uint4 wt[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (VEC) wt[r] = __ldg(reinterpret_cast<const uint4*>(wr[r]) + c);
                else wt[r] = r4_load_w8_tail(wr[r], kw, n_in);
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float4 xa = *reinterpret_cast<const float4*>(&s_x[j][lane * 8]);
                const float4 xb = *reinterpret_cast<const float4*>(&s_x[j][lane * 8 + 4]);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    acc[r][j] = r4_fma8_bf16x2(acc[r][j], wt[r], xa, xb);
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const long long row = row0 + r;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float v = r4_butterfly(acc[r][j]);
            if (lane == 0 && row < n_out) {
                yg[static_cast<long long>(j) * n_out + row] = v;
            }
        }
    }
}

template <int NC, bool INDEXED>
void launch_bf16_r4_nc(const float* x, const unsigned short* w, std::size_t w_stride_bytes,
                       const std::int32_t* row_ids, float* y,
                       long long n_in, long long n_out, int n_group, int ncols_total, cudaStream_t s) {
    constexpr int R = 4;
    const long long rows_per_blk = static_cast<long long>(kR4Warps) * R;
    const dim3 grid(static_cast<unsigned>((n_out + rows_per_blk - 1) / rows_per_blk),
                    static_cast<unsigned>(n_group), 1);
    const bool w_vec = (n_in % 8 == 0) && r4_aligned16(w) && (w_stride_bytes % 16 == 0);
    const bool x_vec = r4_aligned16(x) && ((n_in * 4ll) % 16 == 0);

    if constexpr (NC == 1) {
        if (w_vec && x_vec)
            bf16_r4_1col_k<R, true, true, INDEXED><<<grid, kR4Threads, 0, s>>>(x, w, w_stride_bytes, row_ids, y, n_in, n_out, ncols_total);
        else if (w_vec)
            bf16_r4_1col_k<R, true, false, INDEXED><<<grid, kR4Threads, 0, s>>>(x, w, w_stride_bytes, row_ids, y, n_in, n_out, ncols_total);
        else
            bf16_r4_1col_k<R, false, false, INDEXED><<<grid, kR4Threads, 0, s>>>(x, w, w_stride_bytes, row_ids, y, n_in, n_out, ncols_total);
    } else {
        if (w_vec && x_vec)
            bf16_r4_mcol_k<NC, R, true, true, INDEXED><<<grid, kR4Threads, 0, s>>>(x, w, w_stride_bytes, row_ids, y, n_in, n_out, ncols_total);
        else if (w_vec)
            bf16_r4_mcol_k<NC, R, true, false, INDEXED><<<grid, kR4Threads, 0, s>>>(x, w, w_stride_bytes, row_ids, y, n_in, n_out, ncols_total);
        else
            bf16_r4_mcol_k<NC, R, false, false, INDEXED><<<grid, kR4Threads, 0, s>>>(x, w, w_stride_bytes, row_ids, y, n_in, n_out, ncols_total);
    }
}

template <bool INDEXED>
bool dispatch_bf16_r4(const float* x, const std::uint16_t* w, std::size_t w_stride_bytes,
                      const std::int32_t* row_ids, float* y,
                      std::int64_t n_in, std::int64_t n_out, int n_group, int ncols, void* stream) {
    if (x == nullptr || w == nullptr || y == nullptr || stream == nullptr ||
        n_in < 2 || (n_in & 1) != 0 || n_out < 1 || n_group < 1 || ncols < 1) {
        return false;
    }
    if constexpr (INDEXED) {
        if (row_ids == nullptr) return false;
        g_indexed_calls.fetch_add(1, std::memory_order_relaxed);
    }
    g_r4_calls.fetch_add(1, std::memory_order_relaxed);
    if (ncols >= 2) g_r4_wide_calls.fetch_add(1, std::memory_order_relaxed);

    const auto s = static_cast<cudaStream_t>(stream);
    const auto* wv = reinterpret_cast<const unsigned short*>(w);
    for (int c0 = 0; c0 < ncols;) {
        const int take = std::min(8, ncols - c0);
        const float* xc = x + static_cast<std::int64_t>(c0) * n_in;
        float* yc = y + static_cast<std::int64_t>(c0) * n_out;
        switch (take) {
            case 1: launch_bf16_r4_nc<1, INDEXED>(xc, wv, w_stride_bytes, row_ids, yc, n_in, n_out, n_group, ncols, s); break;
            case 2: launch_bf16_r4_nc<2, INDEXED>(xc, wv, w_stride_bytes, row_ids, yc, n_in, n_out, n_group, ncols, s); break;
            case 3: launch_bf16_r4_nc<3, INDEXED>(xc, wv, w_stride_bytes, row_ids, yc, n_in, n_out, n_group, ncols, s); break;
            case 4: launch_bf16_r4_nc<4, INDEXED>(xc, wv, w_stride_bytes, row_ids, yc, n_in, n_out, n_group, ncols, s); break;
            case 5: launch_bf16_r4_nc<5, INDEXED>(xc, wv, w_stride_bytes, row_ids, yc, n_in, n_out, n_group, ncols, s); break;
            case 6: launch_bf16_r4_nc<6, INDEXED>(xc, wv, w_stride_bytes, row_ids, yc, n_in, n_out, n_group, ncols, s); break;
            case 7: launch_bf16_r4_nc<7, INDEXED>(xc, wv, w_stride_bytes, row_ids, yc, n_in, n_out, n_group, ncols, s); break;
            default: launch_bf16_r4_nc<8, INDEXED>(xc, wv, w_stride_bytes, row_ids, yc, n_in, n_out, n_group, ncols, s); break;
        }
        c0 += take;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// 2-Tier Shortlist Row Packer & Fused Top-2 Confidence Kernel
// ---------------------------------------------------------------------------------------------------------------
__global__ void bf16_pack_rows_k(const std::uint16_t* __restrict__ w_full,
                                 const std::int32_t* __restrict__ row_ids,
                                 std::uint16_t* __restrict__ w_packed,
                                 long long n_in, long long n_short, bool vec16) {
    const long long r = static_cast<long long>(blockIdx.x);
    if (r >= n_short) return;
    const long long src_r = static_cast<long long>(row_ids[r]);
    const std::uint16_t* src = w_full + src_r * n_in;
    std::uint16_t* dst = w_packed + r * n_in;
    if (vec16) {
        const long long n8 = n_in >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (long long i = threadIdx.x; i < n8; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (long long i = threadIdx.x; i < n_in; i += blockDim.x) dst[i] = src[i];
    }
}

struct Top2Acc {
    float v1, v2;
    int i1, i2;
};

__device__ __forceinline__ void top2_push(Top2Acc& a, float val, int idx) {
    if (val > a.v1 || (val == a.v1 && idx < a.i1)) {
        a.v2 = a.v1;
        a.i2 = a.i1;
        a.v1 = val;
        a.i1 = idx;
    } else if (idx != a.i1 && (val > a.v2 || (val == a.v2 && idx < a.i2))) {
        a.v2 = val;
        a.i2 = idx;
    }
}

__device__ __forceinline__ Top2Acc top2_merge(Top2Acc a, const Top2Acc& b) {
    if (b.i1 >= 0) top2_push(a, b.v1, b.i1);
    if (b.i2 >= 0) top2_push(a, b.v2, b.i2);
    return a;
}

__global__ void __launch_bounds__(512) bf16_shortlist_top2_k(
    const float* __restrict__ logits,
    const std::int32_t* __restrict__ row_ids,
    long long n_rows, float margin_thresh,
    ShortlistTop2* __restrict__ out,
    std::int32_t* __restrict__ d_needs_fallback) {
    const int col = static_cast<int>(blockIdx.x);
    const float* row = logits + static_cast<long long>(col) * n_rows;

    Top2Acc cur{-FLT_MAX, -FLT_MAX, -1, -1};
    const bool vec4 = ((reinterpret_cast<std::uintptr_t>(row) & 15u) == 0u) && ((n_rows & 3) == 0);
    if (vec4) {
        const long long n4 = n_rows >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(row);
        for (long long i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = __ldg(r4 + i);
            const int base = static_cast<int>(i << 2);
            top2_push(cur, v.x, base + 0);
            top2_push(cur, v.y, base + 1);
            top2_push(cur, v.z, base + 2);
            top2_push(cur, v.w, base + 3);
        }
    } else {
        for (long long i = threadIdx.x; i < n_rows; i += blockDim.x) {
            top2_push(cur, __ldg(row + i), static_cast<int>(i));
        }
    }

    // Warp reduction
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        Top2Acc oth;
        oth.v1 = __shfl_xor_sync(0xffffffffu, cur.v1, off);
        oth.i1 = __shfl_xor_sync(0xffffffffu, cur.i1, off);
        oth.v2 = __shfl_xor_sync(0xffffffffu, cur.v2, off);
        oth.i2 = __shfl_xor_sync(0xffffffffu, cur.i2, off);
        cur = top2_merge(cur, oth);
    }

    __shared__ Top2Acc s_warp[16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = cur;
    __syncthreads();

    if (warp == 0) {
        Top2Acc fin = (lane < 16) ? s_warp[lane] : Top2Acc{-FLT_MAX, -FLT_MAX, -1, -1};
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            Top2Acc oth;
            oth.v1 = __shfl_xor_sync(0xffffffffu, fin.v1, off);
            oth.i1 = __shfl_xor_sync(0xffffffffu, fin.i1, off);
            oth.v2 = __shfl_xor_sync(0xffffffffu, fin.v2, off);
            oth.i2 = __shfl_xor_sync(0xffffffffu, fin.i2, off);
            fin = top2_merge(fin, oth);
        }
        if (lane == 0) {
            ShortlistTop2 res{};
            res.top1_id = (fin.i1 >= 0) ? (row_ids != nullptr ? row_ids[fin.i1] : fin.i1) : -1;
            res.top2_id = (fin.i2 >= 0) ? (row_ids != nullptr ? row_ids[fin.i2] : fin.i2) : -1;
            res.top1_val = fin.v1;
            res.top2_val = fin.v2;
            out[col] = res;
            if (d_needs_fallback != nullptr) {
                const float margin = (fin.i2 >= 0) ? (fin.v1 - fin.v2) : FLT_MAX;
                if (margin < margin_thresh) atomicOr(d_needs_fallback, 1);
            }
        }
    }
}

}  // namespace

bool bf16_gemv_r4(const float* x, const std::uint16_t* w, float* y,
                  std::int64_t n_in, std::int64_t n_out, int ncols, void* stream) {
    return dispatch_bf16_r4<false>(x, w, 0, nullptr, y, n_in, n_out, 1, ncols, stream);
}

bool bf16_gemv_r4_grouped(const float* x, const void* w, std::size_t w_stride_bytes, float* y,
                          std::int64_t n_in, std::int64_t n_out, int n_group, int ncols, void* stream) {
    return dispatch_bf16_r4<false>(x, static_cast<const std::uint16_t*>(w), w_stride_bytes, nullptr,
                                   y, n_in, n_out, n_group, ncols, stream);
}

bool bf16_gemv_r4_indexed(const float* x, const std::uint16_t* w_full, const std::int32_t* row_ids,
                          float* y_short, std::int64_t n_in, std::int64_t n_short, int ncols, void* stream) {
    return dispatch_bf16_r4<true>(x, w_full, 0, row_ids, y_short, n_in, n_short, 1, ncols, stream);
}

bool bf16_shortlist_pack(const std::uint16_t* w_full, const std::int32_t* row_ids,
                         std::uint16_t* w_packed, std::int64_t n_in, std::int64_t n_short, void* stream) {
    if (w_full == nullptr || row_ids == nullptr || w_packed == nullptr || stream == nullptr ||
        n_in <= 0 || n_short <= 0) {
        return false;
    }
    const bool vec16 = (n_in % 8 == 0) && r4_aligned16(w_full) && r4_aligned16(w_packed);
    bf16_pack_rows_k<<<static_cast<unsigned>(n_short), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        w_full, row_ids, w_packed, n_in, n_short, vec16);
    return true;
}

bool bf16_shortlist_top2(const float* logits, const std::int32_t* row_ids,
                         std::int64_t n_rows, int ncols, float margin_thresh,
                         ShortlistTop2* d_out, std::int32_t* d_needs_fallback, void* stream) {
    if (logits == nullptr || d_out == nullptr || stream == nullptr || n_rows <= 0 || ncols <= 0) {
        return false;
    }
    const auto s = static_cast<cudaStream_t>(stream);
    g_top2_calls.fetch_add(1, std::memory_order_relaxed);
    if (d_needs_fallback != nullptr) {
        if (cudaMemsetAsync(d_needs_fallback, 0, sizeof(std::int32_t), s) != cudaSuccess) return false;
    }
    bf16_shortlist_top2_k<<<static_cast<unsigned>(ncols), 512, 0, s>>>(
        logits, row_ids, n_rows, margin_thresh, d_out, d_needs_fallback);
    return true;
}

bool Bf16TwoTierHead::run_tier0(const float* x, int ncols, float* logits_short,
                                ShortlistTop2* d_top2, std::int32_t* d_needs_fallback, void* stream) {
    if (d_short_ids == nullptr || n_short <= 0 || n_in <= 0) return false;
    bool ok = false;
    if (w_packed != nullptr) {
        ok = bf16_gemv_r4(x, w_packed, logits_short, n_in, n_short, ncols, stream);
    } else if (w_full != nullptr) {
        ok = bf16_gemv_r4_indexed(x, w_full, d_short_ids, logits_short, n_in, n_short, ncols, stream);
    }
    if (!ok) return false;
    if (!bf16_shortlist_top2(logits_short, d_short_ids, n_short, ncols, margin_thresh,
                             d_top2, d_needs_fallback, stream)) {
        return false;
    }
    ++tier0_calls;
    return true;
}

bool Bf16TwoTierHead::run_tier1_full(const float* x, int ncols, float* logits_full,
                                     ShortlistTop2* d_top2, void* stream) {
    if (w_full == nullptr || vocab <= 0 || n_in <= 0) return false;
    if (!bf16_gemv_r4(x, w_full, logits_full, n_in, vocab, ncols, stream)) return false;
    if (d_top2 != nullptr) {
        if (!bf16_shortlist_top2(logits_full, nullptr, vocab, ncols, 0.0f, d_top2, nullptr, stream)) return false;
    }
    ++tier1_fallbacks;
    return true;
}

Bf16GemvR4Stats bf16_gemv_r4_stats() noexcept {
    Bf16GemvR4Stats st{};
    st.r4_calls = g_r4_calls.load(std::memory_order_relaxed);
    st.r4_wide_calls = g_r4_wide_calls.load(std::memory_order_relaxed);
    st.indexed_calls = g_indexed_calls.load(std::memory_order_relaxed);
    st.shortlist_top2_calls = g_top2_calls.load(std::memory_order_relaxed);
    return st;
}

void bf16_gemv_r4_stats_reset() noexcept {
    g_r4_calls.store(0, std::memory_order_relaxed);
    g_r4_wide_calls.store(0, std::memory_order_relaxed);
    g_indexed_calls.store(0, std::memory_order_relaxed);
    g_top2_calls.store(0, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
