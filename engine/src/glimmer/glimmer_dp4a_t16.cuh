// SPDX-License-Identifier: MIT
// Cleanroom Q4_K by Q8_1 matrix product for CUDA devices with integer DP4A (sm_61+).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::glimmer::dp4a_sm61 {

// One group of eight lanes covers K=256. Each lane consumes one complete
// 32-element sub-block, including its minimum correction exactly once.
// For narrow projections, all four groups in a warp share one weight row
// and divide tokens cyclically. Otherwise they compute four separate rows.
template <int Tokens, bool Narrow>
__global__ void __launch_bounds__(128, 8) k_dp4a_t16_q4k(
    const uint4* __restrict__ weights, const int* __restrict__ x,
    float* __restrict__ y, int chunks, int N, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    constexpr int groups = Narrow ? 4 : 1;
    constexpr int rows = 16 / groups;
    constexpr int cols = Tokens / groups;
    constexpr int words = 8 * 9;  // Eight Q8_1 blocks, each ds followed by eight signed byte packs.
    constexpr unsigned mask = 0xffffffffu;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int sb = lane & 7;
    const int first = Narrow ? 0 : (lane & 24);
    const int token = Narrow ? (lane >> 3) : 0;
    const int row = static_cast<int>(blockIdx.x) * rows + tid / (8 * groups);
    const bool valid = row < N;
    const uint4* w = weights + static_cast<size_t>(valid ? row : 0) * chunks * 9;

    // One producer per Q8_1 block. Keep the eight sub-blocks adjacent
    // so each group of eight lanes reads a contiguous 128-byte segment.
    __shared__ int4 tile[2][2][Tokens][8];
    __shared__ unsigned meta[2][Tokens][8];
    float sums[cols] = {};
#pragma unroll 1
    for (int k = 0; k < chunks; ++k) {
        // Load exactly nine vectors per valid row. Adjacent lanes own the
        // two halves of a 32-byte group containing both nibble planes.
        uint4 header = {};
        uint4 packed = {};
        if (valid && lane == first) header = __ldg(w);
        if (valid && (!Narrow || lane < 8)) packed = __ldg(w + 1 + sb);
        w += 9;

        const int slot = k & 1;
        if (tid < Tokens * 8) {
            const int t = tid / 8;
            const size_t base = (static_cast<size_t>(t) * chunks + k) * words + sb * 9;
            int v[8];
            int qsum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                v[i] = t < T ? __ldg(x + base + 1 + i) : 0;
                qsum = __dp4a(0x01010101, v[i], qsum);
            }
            tile[0][slot][t][sb] = make_int4(v[0], v[1], v[2], v[3]);
            tile[1][slot][t][sb] = make_int4(v[4], v[5], v[6], v[7]);
            // The exact signed sum fits in 16 bits. Q8_1's stored half sum
            // has already rounded, so pair the integer with the original scale.
            const unsigned ds = t < T ? __ldg(x + base) : 0;
            meta[slot][t][sb] = (ds & 0xffffu) | (static_cast<unsigned>(qsum) << 16);
        }

        const unsigned dm = __shfl_sync(mask, header.x, first);
        const int shift = 8 * (sb & 3);
        const unsigned a = __shfl_sync(mask, header.y, first) >> shift;
        const unsigned b = __shfl_sync(mask, header.z, first) >> shift;
        const unsigned c = __shfl_sync(mask, header.w, first) >> shift;
        const unsigned sc = sb < 4 ? a & 63u : (c & 15u) | ((a & 192u) >> 2);
        const unsigned mn = sb < 4 ? b & 63u : ((c >> 4) & 15u) | ((b & 192u) >> 2);
        const float scale = __half2float(__ushort_as_half(dm & 0xffffu)) * sc;
        const float bias = -__half2float(__ushort_as_half(dm >> 16)) * mn;

        const int src = first + (sb & 6);
        const int plane = 4 * (sb & 1);
        const unsigned data[4] = {packed.x, packed.y, packed.z, packed.w};
        int q[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = (__shfl_sync(mask, data[i], src) >> plane) & 0x0f0f0f0fu;
            q[i + 4] = (__shfl_sync(mask, data[i], src + 1) >> plane) & 0x0f0f0f0fu;
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < cols; ++j) {
            const int t = token + j * groups;
            const int4 lo = tile[0][slot][t][sb];
            const int4 hi = tile[1][slot][t][sb];
            const unsigned ds = meta[slot][t][sb];
            const float d8 = __half2float(__ushort_as_half(ds & 0xffffu));
            const int dot_sum = static_cast<int>(ds) >> 16;
            int dot = __dp4a(q[0], lo.x, 0);
            dot = __dp4a(q[1], lo.y, dot);
            dot = __dp4a(q[2], lo.z, dot);
            dot = __dp4a(q[3], lo.w, dot);
            dot = __dp4a(q[4], hi.x, dot);
            dot = __dp4a(q[5], hi.y, dot);
            dot = __dp4a(q[6], hi.z, dot);
            dot = __dp4a(q[7], hi.w, dot);
            const float s8 = d8 * static_cast<float>(dot_sum);
            sums[j] = fmaf(scale * d8, static_cast<float>(dot), fmaf(bias, s8, sums[j]));
        }
    }

#pragma unroll
    for (int j = 0; j < cols; ++j) {
        float sum = sums[j];
#pragma unroll
        for (int delta = 4; delta; delta >>= 1) sum += __shfl_down_sync(mask, sum, delta, 8);
        const int t = token + j * groups;
        if (sb == 0 && valid && t < T) y[static_cast<size_t>(t) * N + row] = sum;
    }
#else
    (void)weights;
    (void)x;
    (void)y;
    (void)chunks;
    (void)N;
    (void)T;
#endif
}

template <int Tokens>
inline void launch_tile(const uint4* weights, const int* x, float* y,
                        int K, int N, int T, cudaStream_t stream) {
    const unsigned n = static_cast<unsigned>(N);
    if (N <= 512) {
        k_dp4a_t16_q4k<Tokens, true><<<(n + 3) / 4, 128, 0, stream>>>(weights, x, y, K / 256, N, T);
    } else {
        k_dp4a_t16_q4k<Tokens, false><<<(n + 15) / 16, 128, 0, stream>>>(weights, x, y, K / 256, N, T);
    }
}

// The caller selects this path on sm_61 or newer. A Q4_K row stride is
// always a multiple of 16, so only the base needs an alignment check.
inline bool launch_dp4a_t16_q4k(const void* weights, const void* x_q8_1, float* y,
                                int K, int N, int T, cudaStream_t stream) {
    if ((K & 255) != 0 || K <= 0 || N <= 0 || T < 1 || T > 16 || !weights || !x_q8_1 || !y)
        return false;
    if ((reinterpret_cast<std::uintptr_t>(weights) & 15u) ||
        (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3u)) return false;
    const auto* w = static_cast<const uint4*>(weights);
    const auto* x = static_cast<const int*>(x_q8_1);
    if (T <= 4) launch_tile<4>(w, x, y, K, N, T, stream);
    else if (T <= 8) launch_tile<8>(w, x, y, K, N, T, stream);
    else launch_tile<16>(w, x, y, K, N, T, stream);
    return true;
}

}  // namespace strata::glimmer::dp4a_sm61
