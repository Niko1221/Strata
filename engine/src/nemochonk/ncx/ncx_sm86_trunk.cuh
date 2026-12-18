// ncx_sm86_trunk.cuh - single-token trunk GEMV with dp4a for the Ampere class (nc-sm86 lane). Included by ncx_kernels.cu after k_gemv_q8f.
//
// The float GEMV (k_gemv_q8f) converts every int8 weight to float (quarter-rate I2F on Ampere) and starts its weight loads only
// after the block has prepared x in shared memory. This version
//   * issues all weight loads of the row first, then prepares x (bf16 -> [relu^2] -> FWHT128 -> 16-bit quantisation into two int8
//     planes, per 128 block), so the load latency hides the prologue;
//   * dots with dp4a (8 dp4a per 16 weights, plane hi * 256 + plane lo) and pays one int->float convert per 16 weights.
// The 16-bit activation keeps the result within ~1e-4 relative of the float kernel.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace sm86q {

template <int KT, bool ACT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_q8dp(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int N,
                                                   int fwht, float clamp_scale, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512;
    __shared__ __align__(16) int8_t xh[K];
    __shared__ __align__(16) int8_t xl[K];
    __shared__ float xsc[K / 128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    uint4 qq[NC];
    float e[NC];
    if (row < N) {
        const int8_t* qr = q + (size_t)row * K;
        const float* sr = sc + (size_t)row * (K >> 6);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            qq[c] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr + base));
            e[c] = sr[base >> 6];
        }
    }
    for (int ch = warp; ch < K / 128; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        quant128<true>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(xh + ch * 128 + lane * 4) = wh;
        *reinterpret_cast<uint32_t*>(xl + ch * 128 + lane * 4) = wl;
        if (lane == 0) xsc[ch] = s;
    }
    __syncthreads();
    if (row >= N) return;
    float acc = 0.f;
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        const uint4 h4 = *reinterpret_cast<const uint4*>(xh + base);
        const uint4 l4 = *reinterpret_cast<const uint4*>(xl + base);
        int sh = __dp4a((int)qq[c].x, (int)h4.x, 0), sl = __dp4a((int)qq[c].x, (int)l4.x, 0);
        sh = __dp4a((int)qq[c].y, (int)h4.y, sh); sl = __dp4a((int)qq[c].y, (int)l4.y, sl);
        sh = __dp4a((int)qq[c].z, (int)h4.z, sh); sl = __dp4a((int)qq[c].z, (int)l4.z, sl);
        sh = __dp4a((int)qq[c].w, (int)h4.w, sh); sl = __dp4a((int)qq[c].w, (int)l4.w, sl);
        acc = fmaf(e[c] * xsc[base >> 7], (float)(sh * 256 + sl), acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = cvt_out<OutT>(acc);
}

}  // namespace sm86q
