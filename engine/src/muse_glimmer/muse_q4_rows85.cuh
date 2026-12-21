#pragma once
#include "muse_q4_kernel85.cuh"

// Optional second experiment, independent of the 8-row kernels.
namespace strata::muse_glimmer::q4_batch {
#if defined(__CUDACC__) && !defined(__HIPCC__)
namespace detail85 {

// One CTA covers 16 rows x 8 tokens. The two halves of the row tile
// share d, the four activation words, and the four correction MMAs.
// Every output sees exactly one of the two independent weight streams.
template<bool Direct>
__global__ void __launch_bounds__(256) mm85_rows(const uint8_t* __restrict__ weights,
                                                  const unsigned* __restrict__ rows,
                                                  float* __restrict__ out, int nb, int n_out,
                                                  const uint8_t* second, float* out2) {
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int pair = warp & 3, parity = warp >> 2;
    const int group = lane >> 2, sub = lane & 3;
    const int row0 = int(blockIdx.y) * 16;
    const int token0 = int(blockIdx.x) * 8;
    const size_t stride = size_t(nb) * 72;
    const auto* w = reinterpret_cast<const uint4*>(blockIdx.z ? second : weights);
    auto* y = (blockIdx.z ? out2 : out) + size_t(token0) * n_out + row0;
    w += size_t(row0 + group) * nb * 9;
    const auto* x = rows + size_t(token0 + group) * stride;
    const auto* x_col = rows + size_t(token0 + 2 * sub) * stride;
    float acc[2][4][2] = {};
#pragma unroll 1
    for (int b = parity; b < nb; b += 2) {
        const size_t step = size_t(b) * 9;
        const size_t off = step * 8 + pair * 18;
        const auto* q = x + off;
        const auto act = detail::four(q + (sub >> 1) * 9 + 1 + (sub & 1) * 4);
        const unsigned av[4] = {act.x, act.y, act.z, act.w};
        float2 d0, d1;
        load_d<Direct>(q, x_col + off, stride, sub, d0, d1);
        uint4 bytes[2];
        float2 dm[2];
        int2 u[2], v[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            // Eight Q4_K rows are 8*nb*9 uint4 words apart.
            const uint4* block = w + step + r * stride;
            const uint4 h = block[0];
            bytes[r] = block[1 + pair * 2 + (sub & 1)];
            dm[r] = halves(h.x);
            unpack(h, pair, u[r], v[r]);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int4 p = detail::dot8x2(0x11111111u, av[s], sub);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint4 a = bytes[r];
                const unsigned words[4] = {a.x, a.y, a.z, a.w};
                const int4 z = detail::dot8x2(words[s], av[s], sub);
                acc[r][s][0] += detail::dequant(z.x, z.z, p.x, p.z, u[r], v[r], d0.x, d0.y, dm[r]);
                acc[r][s][1] += detail::dequant(z.y, z.w, p.y, p.w, u[r], v[r], d1.x, d1.y, dm[r]);
            }
        }
    }
    __shared__ float scratch[2][8][256];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = sub * 32 + (lane ^ s);
            scratch[r][warp][i]       = acc[r][s][0];
            scratch[r][warp][i + 128] = acc[r][s][1];
        }
    }
    __syncthreads();
    const int i = warp * 32 + lane;
    const int token = (warp & 3) * 2 + (warp >> 2);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const auto& sum = scratch[r];
        const float a = (sum[0][i] + sum[4][i]) + (sum[2][i] + sum[6][i]);
        const float b = (sum[1][i] + sum[5][i]) + (sum[3][i] + sum[7][i]);
        float vout = a + b;
        vout += __shfl_xor_sync(all, vout, 2);
        vout += __shfl_xor_sync(all, vout, 1);
        if ((lane & 3) == (warp & 3))
            y[size_t(token) * n_out + r * 8 + group] = vout;
    }
}
} // namespace detail85
#endif

template<bool Direct = false>
inline bool tensor8_rows85(const void* weights, const void* rows, float* y, int n_in, int n_out,
                           int sm, cudaStream_t stream, const void* second = nullptr,
                           float* out2 = nullptr, int tiles = 1) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (!weights || !rows || !y || (second && !out2) ||
        (sm != 86 && sm != 120) || n_in <= 0 || n_in % 256 || n_out <= 0 || n_out % 8 ||
        ((uintptr_t)weights & 15) || ((uintptr_t)rows & 3) || ((uintptr_t)second & 15) ||
        tiles < 1 || tiles > 16 || (tiles > 1 && n_out / 8 > 65535)) return false;
    if (n_out % 16 || n_out / 16 > 65535)
        return tensor8(weights, rows, y, n_in, n_out, sm, stream, second, out2, tiles);
    const dim3 grid(tiles, n_out / 16, second ? 2 : 1);
    detail85::mm85_rows<Direct><<<grid, dim3(32, 8), 0, stream>>>(
        static_cast<const uint8_t*>(weights), static_cast<const unsigned*>(rows),
        y, n_in / 256, n_out, static_cast<const uint8_t*>(second), out2);
    return true;
#else
    return false;
#endif
}
} // namespace strata::muse_glimmer::q4_batch
