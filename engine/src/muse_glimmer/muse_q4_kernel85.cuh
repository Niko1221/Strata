#pragma once

// Keep the reference helper and its FP32 expressions in the same translation unit.
#include "muse_q4_batch.cuh"

namespace strata::muse_glimmer::q4_batch {

enum class Kernel85 { mma, direct, reuse2 };

#if defined(__CUDACC__) && !defined(__HIPCC__)
namespace detail85 {

constexpr unsigned all = 0xffffffffu;

// One aligned Q4_K header load instead of separate byte loads. y and z
// store groups 0..3 + two upper bits for groups 4..7. w holds the low
// nibbles of the latter scale and min fields. Decode two groups at once.
__device__ __forceinline__ void unpack(uint4 h, int pair, int2& u, int2& v) {
    const int shift = (pair & 1) * 16;
    unsigned scales = h.y >> shift;
    unsigned mins = h.z >> shift;
    if (pair & 2) {
        const unsigned nibbles = h.w >> shift;
        scales = (nibbles & 0x0f0fu) | ((scales >> 2) & 0x3030u);
        mins = ((nibbles >> 4) & 0x0f0fu) | ((mins >> 2) & 0x3030u);
    }
    u = make_int2(scales & 63, mins & 63);
    v = make_int2((scales >> 8) & 63, (mins >> 8) & 63);
}

__device__ __forceinline__ float2 halves(unsigned word) {
    return make_float2(__half2float(__ushort_as_half(static_cast<unsigned short>(word))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(word >> 16))));
}

// The low half of every Q8_1 header is d. Its high half is d * sum of
// the full group, which cannot substitute for any of the four partial sums.
template<bool Direct>
__device__ __forceinline__ void load_d(const unsigned* q, const unsigned* q_col,
                                        size_t stride, int sub, float2& d0, float2& d1) {
    if constexpr (Direct) {
        d0 = halves(__byte_perm(q_col[0], q_col[9], 0x5410));
        d1 = halves(__byte_perm(q_col[stride], q_col[stride + 9], 0x5410));
    } else {
        // Each group of four lanes has two headers. Pack both halves
        // before broadcasting them to the eight output rows.
        const unsigned ds = __byte_perm(q[0], q[9], 0x5410);
        d0 = halves(__shfl_sync(all, ds, sub * 8));
        d1 = halves(__shfl_sync(all, ds, sub * 8 + 4));
    }
}

// The matrix of all-one nibbles uses the reference's disjoint K halves:
// p.x,p.y sum the low eight activations of columns 2*sub and 2*sub+1,
// p.z,p.w do the same for the high eight. No use of the rounded Q8_1
// total. One more integer MMA replaces DP4A + five shuffles per stripe.
template<Kernel85 Mode>
__global__ void __launch_bounds__(256) mm85(const uint8_t* __restrict__ weights,
                                             const unsigned* __restrict__ rows,
                                             float* __restrict__ out, int nb, int n_out,
                                             const uint8_t* second, float* out2) {
    constexpr int tiles = Mode == Kernel85::reuse2 ? 2 : 1;
    constexpr bool direct = Mode == Kernel85::direct;
    const int warp = threadIdx.y, lane = threadIdx.x;
    const int pair = warp & 3, parity = warp >> 2;
    const int group = lane >> 2, sub = lane & 3;
    const int row0 = int(blockIdx.y) * 8;
    const int token0 = int(blockIdx.x) * tiles * 8;
    const size_t stride = size_t(nb) * 72;
    const auto* w = reinterpret_cast<const uint4*>(blockIdx.z ? second : weights);
    auto* y = (blockIdx.z ? out2 : out) + size_t(token0) * n_out + row0;
    w += size_t(row0 + group) * nb * 9;
    const auto* x = rows + size_t(token0 + group) * stride;
    const auto* x_col = rows + size_t(token0 + 2 * sub) * stride;
    float acc[tiles][4][2] = {};
    // nb may be odd. Warp parity and the original b order are unchanged.
#pragma unroll 1
    for (int b = parity; b < nb; b += 2) {
        const size_t step = size_t(b) * 9;
        const uint4 header = w[step];
        const uint4 bytes = w[step + 1 + pair * 2 + (sub & 1)];
        const unsigned ww[4] = {bytes.x, bytes.y, bytes.z, bytes.w};
        const float2 dm = halves(header.x);
        int2 u, v;
        unpack(header, pair, u, v);
#pragma unroll
        for (int tile = 0; tile < tiles; ++tile) {
            const size_t off = step * 8 + pair * 18 + tile * 8 * stride;
            const auto* q = x + off;
            const auto act = detail::four(q + (sub >> 1) * 9 + 1 + (sub & 1) * 4);
            const unsigned av[4] = {act.x, act.y, act.z, act.w};
            float2 d0, d1;
            load_d<direct>(q, x_col + off, stride, sub, d0, d1);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int4 z = detail::dot8x2(ww[s], av[s], sub);
                const int4 p = detail::dot8x2(0x11111111u, av[s], sub);
                acc[tile][s][0] += detail::dequant(z.x, z.z, p.x, p.z, u, v, d0.x, d0.y, dm);
                acc[tile][s][1] += detail::dequant(z.y, z.w, p.y, p.w, u, v, d1.x, d1.y, dm);
            }
        }
    }

    // For fixed s and c, bank = lane XOR s, a permutation of 0..31.
    // A reader warp owns one token and reads all four stripes of eight
    // rows, with stripe number (lane & 3) XOR (warp & 3).
    __shared__ float scratch[tiles][8][256];
#pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = sub * 32 + (lane ^ s);
            scratch[tile][warp][i]       = acc[tile][s][0];
            scratch[tile][warp][i + 128] = acc[tile][s][1];
        }
    }
    __syncthreads();
    const int i = warp * 32 + lane;
    const int token = (warp & 3) * 2 + (warp >> 2);
#pragma unroll
    for (int tile = 0; tile < tiles; ++tile) {
        const auto& sum = scratch[tile];
        const float a = (sum[0][i] + sum[4][i]) + (sum[2][i] + sum[6][i]);
        const float b = (sum[1][i] + sum[5][i]) + (sum[3][i] + sum[7][i]);
        float r = a + b;
        r += __shfl_xor_sync(all, r, 2);
        r += __shfl_xor_sync(all, r, 1);
        // Only stripe 0 is written: exactly (s0 + s2) + (s1 + s3).
        if ((lane & 3) == (warp & 3))
            y[size_t(tile * 8 + token) * n_out + group] = r;
    }
}
} // namespace detail85
#endif

// Drop-in call signature. Complete tiles only. For one tile above the
// CUDA grid.y limit and a lone tile of reuse2, defer to the existing code.
template<Kernel85 Mode = Kernel85::mma>
inline bool tensor8_85(const void* weights, const void* rows, float* y, int n_in, int n_out, int sm,
                       cudaStream_t stream, const void* second = nullptr, float* out2 = nullptr,
                       int tiles = 1) {
#if defined(__CUDACC__) && !defined(__HIPCC__)
    if (!weights || !rows || !y || (second && !out2) ||
        (sm != 86 && sm != 120) || n_in <= 0 || n_in % 256 || n_out <= 0 || n_out % 8 ||
        ((uintptr_t)weights & 15) || ((uintptr_t)rows & 3) || ((uintptr_t)second & 15) ||
        tiles < 1 || tiles > 16 || (tiles > 1 && n_out / 8 > 65535)) return false;
    constexpr int per_cta = Mode == Kernel85::reuse2 ? 2 : 1;
    if (n_out / 8 > 65535 || tiles < per_cta)
        return tensor8(weights, rows, y, n_in, n_out, sm, stream, second, out2, tiles);
    const auto* x = static_cast<const unsigned*>(rows);
    const int groups = tiles / per_cta;
    if (const int tail = tiles % per_cta) {
        const size_t n = size_t(groups) * per_cta * 8;
        if (!tensor8(weights, x + n * (n_in / 32) * 9, y + n * n_out, n_in, n_out, sm,
                     stream, second, second ? out2 + n * n_out : nullptr, tail)) return false;
    }
    const dim3 grid(groups, n_out / 8, second ? 2 : 1);
    detail85::mm85<Mode><<<grid, dim3(32, 8), 0, stream>>>(
        static_cast<const uint8_t*>(weights), x, y, n_in / 256, n_out,
        static_cast<const uint8_t*>(second), out2);
    return true;
#else
    return false;
#endif
}
} // namespace strata::muse_glimmer::q4_batch
