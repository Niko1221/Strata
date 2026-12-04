// src/q4lite/q4_gemv.cu - single-token GEMV over the packed S8_K matrices (Ling's repack_s8 layout: int8 codes [rows][K], fp32 group scales eff [rows][K / 64]).
//
// Ling's gemv_s8p1 gives one warp a whole row and unrolls the superblock loop by 2, so a 2 MB hyper-connection matrix (256 rows x 8192) runs as 64 blocks whose
// warps each walk 32 superblocks with two loads in flight: 12 us instead of the 3 us its bytes need.  Here WPR warps share a row (split along the superblocks,
// partial sums combined in a fixed order through shared memory) and the loop is unrolled far enough to keep all loads of a warp in flight.  The result differs from
// gemv_s8p1 only by the float summation order (rounding level, deterministic).
#include "q4_gemv.hpp"

#include <cstdint>

namespace strata::q4lite::gpu {

namespace {

template <int WPR, int UNR>
__global__ void __launch_bounds__(128) k_s8_split(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out) {
    constexpr int RPB = 4 / WPR;                       // rows per block (4 warps per block)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q + static_cast<size_t>(row) * K;
        const float* er = ep + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float eff = er[sb * 4 + g];
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const float4* xp = reinterpret_cast<const float4*>(x + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            const uint32_t ww[2] = {w.x, w.y};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc += eff * s;
        }
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (WPR == 1) {
        if (lane == 0 && row < rows) out[row] = acc;
    } else {
        __shared__ float part_sum[4];
        if (lane == 0) part_sum[warp] = acc;
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
            float r = part_sum[warp];
#pragma unroll
            for (int p = 1; p < WPR; ++p) r += part_sum[warp + p];   // fixed order
            out[row] = r;
        }
    }
}

}  // namespace

void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s8_split<4, 8><<<rows, 128, 0, s>>>(q, ep, rows, K, x, out);
    else if (nsb >= 4) k_s8_split<2, 8><<<(rows + 1) / 2, 128, 0, s>>>(q, ep, rows, K, x, out);
    else k_s8_split<1, 4><<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out);
}

}  // namespace strata::q4lite::gpu
