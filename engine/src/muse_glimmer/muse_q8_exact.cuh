#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace strata::muse_glimmer::q8_exact {
enum class Mode { wide, single, direct, biased };

inline std::size_t down4_floats(int tokens, int n_out) {
    return tokens > 0 && tokens <= 128 && n_out > 0 ? std::size_t(tokens) * 4 * n_out : 0;
}

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
namespace detail {
constexpr unsigned all = 0xffffffffu;

// Two Q8_0 rows per lane group, two adjacent token columns. Masking B
// selects exactly one eight-element stripe from a 16-element fragment.
// The other eight inputs are zeros. The integer dot fits in 18 bits.
template<bool Bias>
__device__ __forceinline__ float4 dot(unsigned a, unsigned b, unsigned x) {
    int4 z;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int c = Bias ? 0x4b400000 : 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(z.x), "=r"(z.y), "=r"(z.z), "=r"(z.w)
        : "r"(a), "r"(b), "r"(x), "r"(c));
#else
    // For older PTX that might be JIT-compiled on a supported device.
    const int lane = int(threadIdx.x), sub = lane & 3;
    int ac[4] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const unsigned u = __shfl_sync(all, a, (lane & ~3) + k);
        const unsigned v = __shfl_sync(all, b, (lane & ~3) + k);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned w = __shfl_sync(all, x, (2 * sub + j) * 4 + k);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ac[j] += int(int8_t(u >> (8 * i))) * int(int8_t(w >> (8 * i)));
                ac[j+2] += int(int8_t(v >> (8 * i))) * int(int8_t(w >> (8 * i)));
            }
        }
    }
    constexpr int c = Bias ? 0x4b400000 : 0;
    z = make_int4(ac[0] + c, ac[1] + c, ac[2] + c, ac[3] + c);
#endif
    if constexpr (Bias) {
        return make_float4(__fsub_rn(__int_as_float(z.x), 12582912.f),
                           __fsub_rn(__int_as_float(z.y), 12582912.f),
                           __fsub_rn(__int_as_float(z.z), 12582912.f),
                           __fsub_rn(__int_as_float(z.w), 12582912.f));
    } else {
        return make_float4(float(z.x), float(z.y), float(z.z), float(z.w));
    }
}

// Q8_0 blocks are 34 bytes. A matrix may start on a two-byte boundary.
// No access crosses a block boundary or needs a four-byte aligned weight.
__device__ __forceinline__ unsigned word(const uint16_t* q) {
    return unsigned(q[0]) | (unsigned(q[1]) << 16);
}
__device__ __forceinline__ float fp16(unsigned x) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(x)));
}

// Layouts: weights [experts][n_out][nb][17 u16],
// inputs [tokens][experts][nb][9 u32], output [tokens][experts][n_out].
// grid.z is 1 for ordinary projection, 4 for the fixed-order down path.
template<int Tiles, bool Direct, bool Bias>
__global__ void __launch_bounds__(256) mm8(const uint16_t* __restrict__ weights,
                                           const unsigned* __restrict__ rows,
                                           float* __restrict__ out, int nb, int n_out) {
    static_assert(Tiles == 1 || Tiles == 2);
    const int warp = int(threadIdx.y), lane = int(threadIdx.x);
    const int group = lane >> 2, sub = lane & 3;
    const int row0 = int(blockIdx.y) * 16;
    const int token0 = int(blockIdx.x) * Tiles * 8;
    const int experts = int(gridDim.z), e = int(blockIdx.z);
    const size_t w_stride = size_t(nb) * 17;
    const size_t x_stride = size_t(nb) * 9 * experts;
    const int arow = row0 + group;
    const int brow = arow + 8;
    // Ragged last row tiles keep all lanes participating in the MMA.
    const auto* wa = weights + (size_t(e) * n_out + (arow < n_out ? arow : row0)) * w_stride;
    const auto* wb = weights + (size_t(e) * n_out + (brow < n_out ? brow : row0)) * w_stride;
    const auto* x = rows + size_t(token0) * x_stride + size_t(e) * nb * 9;
    float acc[Tiles][2][4][2] = {};
    // In iq_mmvq(8), lane 4*warp+s visits stripe s in b=warp+8*j.
    // No round-up to a 256-value multiple, including nb=156 for K=4992.
#pragma unroll 1
    for (int b = warp; b < nb; b += 8) {
        const auto* a = wa + size_t(b) * 17;
        const auto* v = wb + size_t(b) * 17;
        const float d0 = fp16(a[0]), d1 = fp16(v[0]);
        const unsigned aa[2] = {word(a + 1 + 2 * sub), word(a + 9 + 2 * sub)};
        const unsigned bb[2] = {word(v + 1 + 2 * sub), word(v + 9 + 2 * sub)};
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const auto* base = x + size_t(t * 8) * x_stride + size_t(b) * 9;
            const auto* q = base + group * x_stride;
            float dx0, dx1;
            if constexpr (Direct) {
                dx0 = fp16(base[(2 * sub) * x_stride]);
                dx1 = fp16(base[(2 * sub + 1) * x_stride]);
            } else {
                const unsigned dx = q[0];
                dx0 = fp16(__shfl_sync(all, dx, sub * 8));
                dx1 = fp16(__shfl_sync(all, dx, sub * 8 + 4));
            }
            const float4 scale = make_float4(d0 * dx0, d0 * dx1, d1 * dx0, d1 * dx1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned xv = q[1 + sub + 4 * j];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int s = 2 * j + h;
                    const float4 z = dot<Bias>(aa[j], bb[j], (sub >> 1) == h ? xv : 0u);
                    acc[t][0][s][0] += scale.x * z.x;
                    acc[t][0][s][1] += scale.y * z.y;
                    acc[t][1][s][0] += scale.z * z.z;
                    acc[t][1][s][1] += scale.w * z.w;
                }
            }
        }
    }

    // Bank permutation within each output stripe. One reader warp per
    // token, four lanes per row. Reduction order exactly 16,8,4,2,1.
    __shared__ float scratch[Tiles][2][8][256];
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int i = sub * 32 + (lane ^ s);
                scratch[t][r][warp][i]       = acc[t][r][s][0];
                scratch[t][r][warp][i + 128] = acc[t][r][s][1];
            }
        }
    }
    __syncthreads();
    const int idx = warp * 32 + lane;
    const int token = token0 + 2 * (warp & 3) + (warp >> 2);
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto& p = scratch[t][r];
            const float a = (p[0][idx] + p[4][idx]) + (p[2][idx] + p[6][idx]);
            const float b = (p[1][idx] + p[5][idx]) + (p[3][idx] + p[7][idx]);
            float sum = a + b;
            sum += __shfl_xor_sync(all, sum, 2);
            sum += __shfl_xor_sync(all, sum, 1);
            const int row = row0 + 8 * r + group;
            if ((lane & 3) == (warp & 3) && row < n_out)
                out[(size_t(token + 8 * t) * experts + e) * n_out + row] = sum;
        }
    }
}

static __global__ void combine4(const float* __restrict__ values, float* __restrict__ y, int n_out) {
    const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= n_out) return;
    const int t = int(blockIdx.y);
    double total = 0.;
#pragma unroll
    for (int e = 0; e < 4; ++e)
        total += 0.25 * double(values[(size_t(t) * 4 + e) * n_out + row]);
    y[size_t(t) * n_out + row] = float(total);
}

inline bool launch(const void* weights, const void* rows, float* out, int n_in, int n_out, int sm,
                   cudaStream_t stream, int tokens, int experts, Mode mode) {
    if (!weights || !rows || !out || (sm != 86 && sm != 120) ||
        n_in <= 0 || n_in % 32 || n_out <= 0 || n_out > 65535 * 16 ||
        tokens < 8 || tokens > 128 || tokens % 8 || ((uintptr_t)weights & 1) ||
        ((uintptr_t)rows & 3) || ((uintptr_t)out & 3)) return false;
    const auto* w = static_cast<const uint16_t*>(weights);
    const auto* x = static_cast<const unsigned*>(rows);
    const int tiles = mode == Mode::single || tokens % 16 ? 1 : 2;
    const dim3 grid(tokens / (8 * tiles), (n_out + 15) / 16, experts);
    const dim3 block(32, 8);
    if (tiles == 1)
        mm8<1, false, false><<<grid, block, 0, stream>>>(w, x, out, n_in / 32, n_out);
    else if (mode == Mode::direct)
        mm8<2, true, false><<<grid, block, 0, stream>>>(w, x, out, n_in / 32, n_out);
    else if (mode == Mode::biased)
        mm8<2, false, true><<<grid, block, 0, stream>>>(w, x, out, n_in / 32, n_out);
    else
        mm8<2, false, false><<<grid, block, 0, stream>>>(w, x, out, n_in / 32, n_out);
    return true;
}
} // namespace detail

inline bool project(const void* weights, const void* rows, float* y, int n_in, int n_out, int sm,
                    cudaStream_t stream, int tokens, Mode mode = Mode::wide) {
    return detail::launch(weights, rows, y, n_in, n_out, sm, stream, tokens, 1, mode);
}

// Fixed four-expert path only. Use the existing rank-aware kernel when
// the caller must retain a specified Julietta dispatch order.
inline bool down4(const void* weights, const void* rows, float* y, int n_in, int n_out, int sm,
                  cudaStream_t stream, int tokens, float* workspace, size_t workspace_floats,
                  Mode mode = Mode::wide) {
    if (!y || ((uintptr_t)y & 3) || !workspace || y == workspace ||
        workspace_floats < down4_floats(tokens, n_out)) return false;
    if (!detail::launch(weights, rows, workspace, n_in, n_out, sm, stream, tokens, 4, mode)) return false;
    detail::combine4<<<dim3((n_out + 255) / 256, tokens), 256, 0, stream>>>(workspace, y, n_out);
    return true;
}
#else
inline bool project(const void*, const void*, float*, int, int, int, void*, int, Mode = Mode::wide) {
    return false;
}
inline bool down4(const void*, const void*, float*, int, int, int, void*, int, float*, std::size_t,
                  Mode = Mode::wide) {
    return false;
}
#endif
} // namespace strata::muse_glimmer::q8_exact
