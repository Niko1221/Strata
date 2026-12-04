// src/q4lite/q4_gemv.cu - GEMV over the packed S8_K matrices (Ling's repack_s8 layout: int8 codes [rows][K], fp32 group scales eff [rows][K / 64]) for 1..4 tokens.
//
// Ling's gemv_s8p1 gives one warp a whole row and unrolls the superblock loop by 2, so a 2 MB hyper-connection matrix (256 rows x 8192) runs as 64 blocks whose
// warps each walk 32 superblocks with two loads in flight: 12 us instead of the 3 us its bytes need.  Here WPR warps share a row (split along the superblocks,
// partial sums combined in a fixed order through shared memory) and the loop is unrolled far enough to keep all loads of a warp in flight; NT tokens share the weight
// reads (speculative verify windows).  The result differs from gemv_s8p1 only by the float summation order (rounding level, deterministic).
#include "q4_gemv.hpp"

#include <cstdint>

namespace strata::q4lite::gpu {

namespace {

template <int WPR, int UNR, int NT, bool G = false>
__global__ void __launch_bounds__(128) k_s8_split(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride, int nv = NT) {   // G: only the first nv of the NT token slots are real (the arithmetic of a token does not depend on NT)
    constexpr int RPB = 4 / WPR;                       // rows per block (4 warps per block)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = q + static_cast<size_t>(row) * K;
        const float* er = ep + static_cast<size_t>(row) * (K >> 6);
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            const float eff = er[sb * 4 + g];
            const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
            const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (G && t >= nv) continue;
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[t] += eff * s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    if (WPR == 1) {
        if (lane == 0 && row < rows)
#pragma unroll
            for (int t = 0; t < NT; ++t) { if (!G || t < nv) out[static_cast<size_t>(t) * out_stride + row] = acc[t]; }
    } else {
        __shared__ float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        __syncthreads();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (G && t >= nv) continue;
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

template <int NT>
void launch(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s8_split<4, 8, NT><<<rows, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride);
    else if (nsb >= 4) k_s8_split<2, 8, NT><<<(rows + 1) / 2, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride);
    else k_s8_split<1, 4, NT><<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride);
}

// the wide variants (a batched decode step of 5..64 rows): NT token slots per launch, the first nv real
template <int NT>
void launch_g(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, int out_stride, int nv, cudaStream_t s) {
    const int nsb = K >> 8;
    if (nsb >= 16) k_s8_split<4, 8, NT, true><<<rows, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    else if (nsb >= 4) k_s8_split<2, 8, NT, true><<<(rows + 1) / 2, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
    else k_s8_split<1, 4, NT, true><<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out, out_stride, nv);
}

}  // namespace

void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch<1>(q, ep, rows, K, x, out, out_stride, s); break;
        case 2: launch<2>(q, ep, rows, K, x, out, out_stride, s); break;
        case 3: launch<3>(q, ep, rows, K, x, out, out_stride, s); break;
        case 4: launch<4>(q, ep, rows, K, x, out, out_stride, s); break;
        default:   // 5 and more rows: the same per-token arithmetic as N = 1, in launches of 8 / 16 / 32 token slots (the weights are read once per launch)
            for (int off = 0; off < N;) {
                const int left = N - off, nv = left > 32 ? 32 : left;
                if (nv > 16) launch_g<32>(q, ep, rows, K, x + static_cast<size_t>(off) * K, out + static_cast<size_t>(off) * out_stride, out_stride, nv, s);
                else if (nv > 8) launch_g<16>(q, ep, rows, K, x + static_cast<size_t>(off) * K, out + static_cast<size_t>(off) * out_stride, out_stride, nv, s);
                else launch_g<8>(q, ep, rows, K, x + static_cast<size_t>(off) * K, out + static_cast<size_t>(off) * out_stride, out_stride, nv, s);
                off += nv;
            }
            break;
    }
}

}  // namespace strata::q4lite::gpu
