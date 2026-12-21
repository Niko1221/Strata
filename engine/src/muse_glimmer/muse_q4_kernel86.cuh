#pragma once
#include "muse_q4_rows85.cuh"

namespace strata::muse_glimmer::q4_batch {
#if defined(__CUDACC__) && !defined(__HIPCC__)
namespace detail86 {

// One dot is the sum of eight products of s8 activations and Q4 nibbles.
// Its product with the six-bit scale is in [-967680, 960120]. The min
// correction has a still smaller range. Around 1.5 * 2^23 every adjacent
// FP32 bit pattern is one integer apart, so the subtraction recovers the
// signed product, including +0, exactly. Keep it separate from the FMA.
template<bool Bias>
__device__ __forceinline__ float product(int a, int scale) {
    if constexpr (Bias)
        return __fsub_rn(__int_as_float(a * scale + 0x4b400000), 12582912.0f);
    else
        return float(a * scale);
}

// Same operand order, multiplication and reductions as detail::dequant.
// Mixed mode keeps int-to-float for the dots and biases only corrections.
template<bool Mixed>
__device__ __forceinline__ float dequant(int a, int b, int sum_a, int sum_b, int2 u, int2 v,
                                         float low, float high, float2 dm) {
    float data = 0, mins = 0;
    data += low * product<!Mixed>(a, u.x);
    mins += low * product<true>(sum_a, u.y);
    data += high * product<!Mixed>(b, v.x);
    mins += high * product<true>(sum_b, v.y);
    return dm.x * data - dm.y * mins;
}

// 16 output rows, 8 or 16 tokens. Two row tiles reuse one set of
// correction MMAs. With two token tiles, the Q4 header and bytes also
// serve both token tiles. Each accumulator retains its original b order.
template<bool Direct, bool Mixed, int Tiles>
__global__ void __launch_bounds__(256) mm86(const uint8_t* __restrict__ weights,
                                             const unsigned* __restrict__ rows,
                                             float* __restrict__ out, int nb, int n_out,
                                             const uint8_t* second, float* out2) {
    static_assert(Tiles == 1 || Tiles == 2);
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int pair = warp & 3, parity = warp >> 2;
    const int group = lane >> 2, sub = lane & 3;
    const int row0 = int(blockIdx.y) * 16;
    const int token0 = int(blockIdx.x) * Tiles * 8;
    const size_t stride = size_t(nb) * 72;
    const auto* w = reinterpret_cast<const uint4*>(blockIdx.z ? second : weights);
    auto* y = (blockIdx.z ? out2 : out) + size_t(token0) * n_out + row0;
    w += size_t(row0 + group) * nb * 9;
    const auto* x = rows + size_t(token0 + group) * stride;
    const auto* x_col = rows + size_t(token0 + 2 * sub) * stride;
    float acc[Tiles][2][4][2] = {};
#pragma unroll 1
    for (int b = parity; b < nb; b += 2) {
        const size_t step = size_t(b) * 9;
        uint4 bytes[2];
        float2 dm[2];
        int2 u[2], v[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint4* block = w + step + r * stride;
            const uint4 h = block[0];
            bytes[r] = block[1 + pair * 2 + (sub & 1)];
            dm[r] = detail85::halves(h.x);
            detail85::unpack(h, pair, u[r], v[r]);
        }
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const size_t off = step * 8 + pair * 18 + tile * 8 * stride;
            const auto* q = x + off;
            const auto act = detail::four(q + (sub >> 1) * 9 + 1 + (sub & 1) * 4);
            const unsigned av[4] = {act.x, act.y, act.z, act.w};
            float2 d0, d1;
            detail85::load_d<Direct>(q, x_col + off, stride, sub, d0, d1);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int4 p = detail::dot8x2(0x11111111u, av[s], sub);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint4 a = bytes[r];
                    const unsigned ww[4] = {a.x, a.y, a.z, a.w};
                    const int4 z = detail::dot8x2(ww[s], av[s], sub);
                    acc[tile][r][s][0] += dequant<Mixed>(z.x, z.z, p.x, p.z, u[r], v[r], d0.x, d0.y, dm[r]);
                    acc[tile][r][s][1] += dequant<Mixed>(z.y, z.w, p.y, p.w, u[r], v[r], d1.x, d1.y, dm[r]);
                }
            }
        }
    }
    __shared__ float scratch[Tiles][2][8][256];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int i = sub * 32 + (lane ^ s);
                scratch[tile][r][warp][i]       = acc[tile][r][s][0];
                scratch[tile][r][warp][i + 128] = acc[tile][r][s][1];
            }
        }
    }
    __syncthreads();
    const int i = warp * 32 + lane;
    const int token = (warp & 3) * 2 + (warp >> 2);
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const auto& sum = scratch[tile][r];
            const float a = (sum[0][i] + sum[4][i]) + (sum[2][i] + sum[6][i]);
            const float b = (sum[1][i] + sum[5][i]) + (sum[3][i] + sum[7][i]);
            float value = a + b;
            value += __shfl_xor_sync(0xffffffffu, value, 2);
            value += __shfl_xor_sync(0xffffffffu, value, 1);
            if ((lane & 3) == (warp & 3))
                y[size_t(token + 8 * tile) * n_out + 8 * r + group] = value;
        }
    }
}
} // namespace detail86
#endif

template<bool Direct, bool Mixed, int Tiles = 1>
inline bool tensor8_86(const void* weights, const void* rows, float* y, int n_in, int n_out,
                       int sm, cudaStream_t stream, const void* second = nullptr,
                       float* out2 = nullptr, int tiles = 1) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    static_assert(Tiles == 1 || Tiles == 2);
    if (!weights || !rows || !y || (second && !out2) ||
        (sm != 86 && sm != 120) || n_in <= 0 || n_in % 256 || n_out <= 0 || n_out % 8 ||
        ((uintptr_t)weights & 15) || ((uintptr_t)rows & 3) || ((uintptr_t)second & 15) ||
        tiles < 1 || tiles > 16 || (tiles > 1 && n_out / 8 > 65535)) return false;
    if (n_out % 16 || n_out / 16 > 65535 || tiles % Tiles)
        return tensor8_rows85<Direct>(weights, rows, y, n_in, n_out, sm, stream, second, out2, tiles);
    const dim3 grid(tiles / Tiles, n_out / 16, second ? 2 : 1);
    detail86::mm86<Direct, Mixed, Tiles><<<grid, dim3(32, 8), 0, stream>>>(
        static_cast<const uint8_t*>(weights), static_cast<const unsigned*>(rows),
        y, n_in / 256, n_out, static_cast<const uint8_t*>(second), out2);
    return true;
#else
    return false;
#endif
}
} // namespace strata::muse_glimmer::q4_batch
