#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::muse_glimmer::q4_batch {

// 8 Q4_K output rows x 8 Q8_1 tokens. Low and high nibbles must be
// scaled separately. The two halves of MMA's A tile have disjoint K
// ranges, so every integer dot covers exactly the reference's 8 bytes.
// With one warp for each (block parity, pair of 32-value groups), the
// 32 independent FP32 sums have the same order as the single-row MMVQ.
#if defined(__CUDACC__) && !defined(__HIPCC__)
namespace detail {
__device__ __forceinline__ int4 dot8x2(unsigned word, unsigned act, int sub) {
    int4 result{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned lo = sub < 2 ? word & 0x0f0f0f0fu : 0u;
    const unsigned hi = sub >= 2 ? (word >> 4) & 0x0f0f0f0fu : 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(result.x), "=r"(result.y), "=r"(result.z), "=r"(result.w)
        : "r"(lo), "r"(hi), "r"(act), "r"(0));
#else
    // A build carrying only older PTX can be JIT-compiled for a newer
    // device. Do not silently turn its dots into zero in that case.
    const int lane = (int) threadIdx.x;
    int dot[4] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const unsigned w = (__shfl_sync(0xffffffffu, word, (lane & ~3) + (k & 1)) >> (k < 2 ? 0 : 4)) & 0x0f0f0f0fu;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const unsigned a = __shfl_sync(0xffffffffu, act, (2 * sub + c) * 4 + k);
            const int j = (k & 2) + c;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dot[j] += int((w >> (8*i)) & 15u) * int((int8_t) (a >> (8*i)));
        }
    }
    result = make_int4(dot[0], dot[1], dot[2], dot[3]);
#endif
    return result;
}

__device__ __forceinline__ int2 scales(const uint8_t* block, int pair, int i) {
    const uint8_t* t = block + 4;
    const int g = 2 * pair + i;
    if (g < 4) return make_int2(t[g] & 63, t[4 + g] & 63);
    return make_int2((t[g + 4] & 15) | ((t[g - 4] >> 6) << 4),
                     (t[g + 4] >> 4) | ((t[g] >> 6) << 4));
}

__device__ __forceinline__ float dequant(int a, int b, int sum_a, int sum_b, int2 u, int2 v,
                                         float low, float high, float2 dm) {
    float data = 0, mins = 0;
    data += low * (a * u.x);
    mins += low * (sum_a * u.y);
    data += high * (b * v.x);
    mins += high * (sum_b * v.y);
    return dm.x * data - dm.y * mins;
}

// The source pointer may only be 4-byte aligned (Q8_1 is 36 bytes).
__device__ __forceinline__ uint4 four(const unsigned* p) {
    return make_uint4(p[0], p[1], p[2], p[3]);
}

template<bool Paired, bool Wide = false>
__global__ void __launch_bounds__(256) mm8(const uint8_t* __restrict__ w, const unsigned* __restrict__ x,
                                           float* __restrict__ out, int nb, int n_out,
                                           const uint8_t* second, float* out2) {
    if constexpr (Paired) {
        if (Wide ? blockIdx.z : blockIdx.y) {
            w = second;
            out = out2;
        }
    }
    // Adjacent CTAs use the same eight weight rows for independent groups
    // of eight tokens. Keep all original integer dots and FP32 reductions.
    // A Q8_1 token occupies nb * 8 blocks of nine 32-bit words each.
    if constexpr (Wide) {
        const size_t token = size_t(blockIdx.x) * 8;
        x += token * nb * 8 * 9;
        out += token * n_out;
    }
    const int row_start = (Wide ? blockIdx.y : blockIdx.x) * 8;
    constexpr unsigned full = 0xffffffffu;
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int pair = warp & 3, parity = warp >> 2;
    const int group = lane >> 2, sub = lane & 3;
    const int row = row_start + group;
    const int col = sub * 2;
    float acc[4][2] = {};
    for (int b = parity; b < nb; b += 2) {
        const uint8_t* block = w + ((size_t) row * nb + b) * 144;
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(block));
        const int2 u = scales(block, pair, 0), v = scales(block, pair, 1);
        const auto bytes = *reinterpret_cast<const uint4*>(block + 16 + pair * 32 + (sub & 1) * 16);
        const unsigned* q = x + ((group * nb + b) * 8 + pair * 2 + sub / 2) * 9;
        const auto act = four(q + 1 + (sub & 1) * 4);
        const unsigned packed_d = (q[0] & 65535u);
        const unsigned d = __shfl_sync(full, packed_d, col * 4) |
                           (__shfl_sync(full, packed_d, col * 4 + 2) << 16);
        const unsigned e = __shfl_sync(full, packed_d, col * 4 + 4) |
                           (__shfl_sync(full, packed_d, col * 4 + 6) << 16);
        const float2 d0 = make_float2(__half2float(__ushort_as_half(d)), __half2float(__ushort_as_half(d >> 16)));
        const float2 d1 = make_float2(__half2float(__ushort_as_half(e)), __half2float(__ushort_as_half(e >> 16)));
        const unsigned av[4] = {act.x, act.y, act.z, act.w};
        const unsigned ww[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int4 z = dot8x2(ww[s], av[s], sub);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
            const int t = __dp4a(0x01010101, (int) av[s], 0);
#else
            const int t = int(int8_t(av[s])) + int(int8_t(av[s] >> 8)) +
                          int(int8_t(av[s] >> 16)) + int(int8_t(av[s] >> 24));
#endif
            const int sum = t + __shfl_xor_sync(full, t, 1);
            const int p0 = __shfl_sync(full, sum, col * 4), p1 = __shfl_sync(full, sum, col * 4 + 2);
            const int p2 = __shfl_sync(full, sum, col * 4 + 4), p3 = __shfl_sync(full, sum, col * 4 + 6);
            acc[s][0] += dequant(z.x, z.z, p0, p1, u, v, d0.x, d0.y, dm);
            acc[s][1] += dequant(z.y, z.w, p2, p3, u, v, d1.x, d1.y, dm);
        }
    }
    __shared__ float sum[8][4][64];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        sum[warp][s][col * 8 + group] = acc[s][0];
        sum[warp][s][col * 8 + group + 8] = acc[s][1];
    }
    __syncthreads();
    const int i = 32 * (warp & 1) + lane, s = warp >> 1;
    // XOR offsets 16,8,4 combine parity and group pairs. The final
    // offsets 2,1 combine the four stripes for each output.
    const float a = (sum[0][s][i] + sum[4][s][i]) + (sum[2][s][i] + sum[6][s][i]);
    const float b = (sum[1][s][i] + sum[5][s][i]) + (sum[3][s][i] + sum[7][s][i]);
    sum[0][s][i] = a + b;
    __syncthreads();
    if (!s)
        out[(i / 8) * n_out + row_start + i % 8] =
            (sum[0][0][i] + sum[0][2][i]) + (sum[0][1][i] + sum[0][3][i]);
}
} // namespace detail
#endif

inline bool tensor8(const void* weights, const void* rows, float* y, int n_in, int n_out, int sm,
                    cudaStream_t stream, const void* second = nullptr, float* out2 = nullptr,
                    int tiles = 1) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if ((sm != 86 && sm != 120) || (n_in % 256) || (n_out % 8) || n_in <= 0 || n_out <= 0 ||
        ((uintptr_t) weights & 15) || ((uintptr_t) rows & 3)) return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const unsigned*>(rows);
    if (tiles < 1 || tiles > 16 || (tiles > 1 && n_out / 8 > 65535)) return false;
    if (second) {
        if (!out2 || ((uintptr_t) second & 15)) return false;
        if (tiles > 1)
            detail::mm8<true, true><<<dim3(tiles, n_out / 8, 2), dim3(32, 8), 0, stream>>>(
                w, x, y, n_in / 256, n_out, static_cast<const uint8_t*>(second), out2);
        else
            detail::mm8<true><<<dim3(n_out / 8, 2), dim3(32, 8), 0, stream>>>(
                w, x, y, n_in / 256, n_out, static_cast<const uint8_t*>(second), out2);
    } else if (tiles > 1) {
        detail::mm8<false, true><<<dim3(tiles, n_out / 8), dim3(32, 8), 0, stream>>>(
            w, x, y, n_in / 256, n_out, nullptr, nullptr);
    } else {
        detail::mm8<false><<<n_out / 8, dim3(32, 8), 0, stream>>>(
            w, x, y, n_in / 256, n_out, nullptr, nullptr);
    }
    return true;
#else
    return false;
#endif
}
} // namespace strata::muse_glimmer::q4_batch
