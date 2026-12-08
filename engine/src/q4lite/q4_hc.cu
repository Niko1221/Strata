// src/q4lite/q4_hc.cu - the fused hyper-connection read (Qwen4MoeTextGatedResidual) for 1..4 tokens: 4 launches instead of 9 per sub-layer.
//
//   hc_norm_rot      h -> hn (group RMS, 1 + w) and rot = FWHT-128(hn)                                   (was hc_norm + fwht128)
//   s8_split2        down(rot) and inject(rot): two packed S8_K matrices over the same input, one launch  (was 2 GEMVs)
//   hc_up_mix        t -> silu(t / hc) -> FWHT-128 -> up GEMV -> sigmoid -> mean over the branches of (m * hn) -> x
//                                                                                                        (was hc_down_act + fwht128 + GEMV + hc_mix)
// All arithmetic is float32 with the same operations as the separate kernels; only the summation order of the GEMV differs from Ling's (as gemv_s8_split).
#include "q4_hc.hpp"
#include "q4_bw.hpp"
#include "q4_gemv.hpp"

#include "ling32_dev.cuh"
#include "ling32_kernels.hpp"

#include <cstdint>
#include <cstring>
#include <cstdlib>
#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#endif

namespace strata::q4lite::gpu {

namespace dk = strata::ling32::gpu::dev;

namespace {

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

// grid (hc, N), block 256: one group of D = 2048 values per block (D must be 2048: 8 warps x 2 slices x 128)
__global__ void __launch_bounds__(256) k_hc_norm_rot(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ float sh[32];
    __shared__ float tile[2048];
    const size_t base = (static_cast<size_t>(blockIdx.y) * hc + blockIdx.x) * D;
    const size_t wb = static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = h[base + d]; ss += v * v; }
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];   // fixed order
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = h[base + d] * r * (1.0f + w[wb + d]);
        hn[base + d] = v;
        tile[d] = v;
    }
    __syncthreads();
    for (int sl = warp; sl < D / 128; sl += (blockDim.x >> 5)) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) rot[base + sl * 128 + lane * 4 + i] = v[i];
    }
}

// grid (hc, N), block 256: fused hc_inject (h += y * 2*sigmoid(raw_inj/hc)) + k_hc_norm_rot (h -> hn, rot = FWHT-128(hn))
__global__ void __launch_bounds__(256) k_hc_inject_norm_rot(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ raw_inj, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ float sh[32];
    __shared__ float tile[2048];
    const size_t t = static_cast<size_t>(blockIdx.y);
    const int c = blockIdx.x;
    const size_t base = (t * hc + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    const float wgt = 2.0f / (1.0f + expf(-raw_inj[t * hc + c] / static_cast<float>(hc)));
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = h[base + d] + y[t * D + d] * wgt;
        h[base + d] = v;
        tile[d] = v;
        ss += v * v;
    }
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];   // fixed order
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = tile[d] * r * (1.0f + w[wb + d]);
        hn[base + d] = v;
        tile[d] = v;
    }
    __syncthreads();
    for (int sl = warp; sl < D / 128; sl += (blockDim.x >> 5)) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) rot[base + sl * 128 + lane * 4 + i] = v[i];
    }
}

// one row per block of 4 warps over a packed S8_K matrix with nsb = K / 256 superblocks split over the 4 warps; block b < rows_a reads matrix A, else matrix B; NT tokens share the weight reads
template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
                                                   const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int8_t* qr = (isb ? qb : qa) + static_cast<size_t>(row) * K;
    const float* er = (isb ? epb : epa) + static_cast<size_t>(row) * (K >> 6);
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 8
    for (int sb = warp; sb < nsb; sb += 4) {
        const float eff = er[sb * 4 + g];
        const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
        const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
    }
}

// grid (D / 2, N), block 256 (8 warps = 2 output positions d x 4 branches c).  t [N][rank = 256] (the down GEMV output).  up: packed S8_K [hc * D rows, K = rank = 256].
__global__ void __launch_bounds__(256) k_hc_up_mix(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D, float inv_hc,
                                                   float* __restrict__ x_all) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = epu[static_cast<size_t>(row) * 4 + g];
    const uint2 w = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
    const uint32_t ww[2] = {w.x, w.y};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
    float acc = eff * s;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hn[static_cast<size_t>(c) * D + d];
    __syncthreads();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[dd] = sum / static_cast<float>(hc);
    }
}

#if defined(STRATA_USE_HIP)
// HIP: the same arithmetic as k_hc_up_mix (bit-identical), DPB output positions per block instead of 2: the silu + FWHT of the 256 down outputs is done once per block (it was repeated by every
// 2-position block, 1024 times) and the DPB / 2 row loads of a warp are issued together.  grid (D / DPB, N), block 256.
template <int DPB>
__global__ void __launch_bounds__(256) k_hc_up_mix_m(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                     float inv_hc, float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 w[IT];
    float eff[IT], hv[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {   // the weight rows do not depend on trot: issue their loads before the FWHT
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = epu[static_cast<size_t>(row) * 4 + g];
        w[it] = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
        hv[it] = hn[static_cast<size_t>(c) * D + d];
    }
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const uint32_t ww[2] = {w[it].x, w[it].y};
        const float4 ta = *reinterpret_cast<const float4*>(&trot[idx0]);
        const float4 tb = *reinterpret_cast<const float4*>(&trot[idx0 + 4]);
        const float ts[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * ts[j];
        float acc = eff[it] * s;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hv[it];
    }
    __syncthreads();
    if (threadIdx.x < DPB) {
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[blockIdx.x * DPB + threadIdx.x] = sum / static_cast<float>(hc);
    }
}

// HIP: batched NT = 2..4 version of k_hc_up_mix_m<DPB>.  All 2*NT warps run the NT FWHT-128s in parallel (all 8 warps busy for NT=4) and each weight row is read and unpacked ONCE for all NT tokens.
template <int DPB, int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_mn(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                      float inv_hc, float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[NT][256];
    __shared__ float part[NT][DPB * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 w[IT];
    float eff[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {   // issue weight loads before the FWHT
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = epu[static_cast<size_t>(row) * 4 + g];
        w[it] = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
    }
    if (warp < 2 * NT) {   // all 2*NT warps compute silu(t / hc) + FWHT-128 in parallel (for NT=4: all 8 warps active)
        const int tk = warp >> 1, half = warp & 1;
        const float* t = t_all + static_cast<size_t>(tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[half * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[tk][half * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const uint32_t ww[2] = {w[it].x, w[it].y};
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu));
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            const float4 ta = *reinterpret_cast<const float4*>(&trot[tk][idx0]);
            const float4 tb = *reinterpret_cast<const float4*>(&trot[tk][idx0 + 4]);
            const float ts[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += wf[j] * ts[j];
            float acc = eff[it] * s;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) part[tk][(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hn_all[static_cast<size_t>(tk) * hc * D + static_cast<size_t>(c) * D + d];
        }
    }
    __syncthreads();
    if (threadIdx.x < DPB * NT) {
        const int tk = threadIdx.x / DPB, dp = threadIdx.x - tk * DPB;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][dp * 4 + cc];   // fixed order over the branches (hc == 4)
        x_all[static_cast<size_t>(tk) * D + blockIdx.x * DPB + dp] = sum / static_cast<float>(hc);
    }
}
#endif

// STRATA_Q4_D_HC (default on, =0 off), one token: norm + rotation + down + inject in ONE kernel (4 warps = the 4 branches).  Every block recomputes the group RMS and the FWHT-128 rotation of the whole 8192-vector in shared
// memory with the very operations of the three-kernel path (the summation order of the 256-thread block of k_hc_norm_rot is emulated; the products h * r * (1 + w) are explicit __fmul_rn / __fadd_rn: the
// compiler would contract them into an FMA and change the last bit, see phaseA-tests/qwen4/decode/hctest.cu), after it has issued every global load up front (weight row, the warp's group of h and of w).
// It writes t (down), raw (inject) and the four group rstd values (rstd_out, read by k_hc_up_mix_r: hn = h * rstd * (1 + w) is formed there, bit-identical to hn).
__global__ void __launch_bounds__(128) k_hc_nd(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, const float* __restrict__ h,
                                                const float* __restrict__ w, float eps, float* __restrict__ out_a, float* __restrict__ out_b, float* __restrict__ rstd_out) {
    constexpr int D = 2048, K = 8192;
    __shared__ __align__(16) float rot[K];
    __shared__ float part[4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int8_t* qr = (isb ? qb : qa) + static_cast<size_t>(row) * K;
    const float* er = (isb ? epb : epa) + static_cast<size_t>(row) * (K >> 6);
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 wv[8];
    float ev[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        ev[i] = er[sb * 4 + g];
        wv[i] = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
    }
    dk::pdl_trigger();   // STRATA_Q4_D_PDL: k_hc_up_mix_r (launched with the programmatic attribute) may start once every block of this grid is here; it waits for our completion before it reads t / rstd
    const float4* hg4 = reinterpret_cast<const float4*>(h + static_cast<size_t>(warp) * D);
    const float4* wg4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(warp) * D);
    float4 hv[16], nw[16];
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) { hv[sl] = hg4[sl * 32 + lane]; nw[sl] = wg4[sl * 32 + lane]; }
    float* mine = rot + warp * D;
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) *reinterpret_cast<float4*>(mine + sl * 128 + lane * 4) = hv[sl];
    __syncwarp();
    float tot = 0.0f;
#pragma unroll
    for (int vw = 0; vw < 8; ++vw) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float v = mine[vw * 32 + lane + 256 * i]; ss += v * v; }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        tot += __shfl_sync(0xFFFFFFFFu, ss, 0);
    }
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (blockIdx.x == 0 && lane == 0) rstd_out[warp] = r;
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) {
        float v[4] = {__fmul_rn(__fmul_rn(hv[sl].x, r), __fadd_rn(1.0f, nw[sl].x)), __fmul_rn(__fmul_rn(hv[sl].y, r), __fadd_rn(1.0f, nw[sl].y)), __fmul_rn(__fmul_rn(hv[sl].z, r), __fadd_rn(1.0f, nw[sl].z)), __fmul_rn(__fmul_rn(hv[sl].w, r), __fadd_rn(1.0f, nw[sl].w))};   // explicit: no contraction
        dk::fwht128_warp(v, lane);
        *reinterpret_cast<float4*>(mine + sl * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        const uint32_t ww[2] = {wv[i].x, wv[i].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * rot[sb * 256 + idx0 + j];
        acc += ev[i] * s;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((part[0] + part[1]) + part[2]) + part[3];
}

// k_hc_up_mix reading hn as h * rstd * (1 + w) (the same float operations that formed hn), for k_hc_nd
__global__ void __launch_bounds__(256) k_hc_up_mix_r(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ h, const float* __restrict__ w,
                                                     const float* __restrict__ rstd, int hc, int D, float inv_hc, float* __restrict__ x_all) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const float* t = t_all;
    float* x = x_all;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = epu[static_cast<size_t>(row) * 4 + g];   // the weight loads first
    const uint2 wq = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    (void)bw::pdl_wait_fenced(wq.x ^ wq.y ^ __float_as_uint(eff));
#else
    dk::pdl_wait();   // t and rstd come from k_hc_nd (the weight loads above do not depend on it)
#endif
    float hnv = 0.0f;
    if (lane == 0) hnv = __fmul_rn(__fmul_rn(h[static_cast<size_t>(c) * D + d], rstd[c]), __fadd_rn(1.0f, w[static_cast<size_t>(c) * D + d]));
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
    const uint32_t ww[2] = {wq.x, wq.y};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
    float acc = eff * s;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hnv;
    __syncthreads();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[dd] = sum / static_cast<float>(hc);
    }
}

// ---- STRATA_Q4_D_S8F=1, one token, cards without packed copies: the same kernels as k_s8_split2 / k_hc_up_mix over the FILE form of the S8_K matrices (262-byte superblocks; see k_s8f_split in q4_gemv.cu)
__device__ __forceinline__ void ld_s8f(const uint8_t* sbp, int g, int idx0, uint32_t ww[2], float& eff) {
    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
    eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    if (a & 2) {
        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        ww[0] = __funnelshift_r(w0, w1, 16);
        ww[1] = __funnelshift_r(w1, w2, 16);
    } else {
        ww[0] = wp[0];
        ww[1] = wp[1];
    }
}

__global__ void __launch_bounds__(128) k_s8_split2f(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int K, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc = 0.0f;
#pragma unroll 8
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
        const float4* xp = reinterpret_cast<const float4*>(x + sb * 256 + idx0);
        const float4 xa = xp[0], xb = xp[1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
        acc += eff * s;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    __shared__ float part[4];
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((part[0] + part[1]) + part[2]) + part[3];
}

__global__ void __launch_bounds__(256) k_hc_up_mix_f(const float* __restrict__ t, const uint8_t* __restrict__ wu, const float* __restrict__ hn, int hc, int D, float inv_hc, float* __restrict__ x) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t ww[2];
    float eff;
    ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, ww, eff);
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
    float acc = eff * s;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hn[static_cast<size_t>(c) * D + d];
    __syncthreads();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];
        x[dd] = sum / static_cast<float>(hc);
    }
}

// STRATA_RDNA23: N = 1..16 wire-format split2 (w_down + w_inj reading weights once across N tokens, RB rows per block)
template <int NT, int RB>
__global__ void __launch_bounds__(128) k_s8_split2f_nt(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K, const float* __restrict__ x,
                                                        float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blocks_a = (rows_a + RB - 1) / RB;
    const bool isb = static_cast<int>(blockIdx.x) >= blocks_a;
    const int row0 = (isb ? static_cast<int>(blockIdx.x) - blocks_a : static_cast<int>(blockIdx.x)) * RB;
    const int rows_lim = isb ? rows_b : rows_a;
    const uint8_t* wbase = isb ? wb : wa;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[RB][2];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int rr = min(row0 + r, rows_lim - 1);
            const uint8_t* sbp = wbase + (static_cast<size_t>(rr) * nsb + sb) * 262;
            ld_s8f(sbp, g, idx0, ww[r], eff[r]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[r][j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[r][t] += eff[r] * s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    __shared__ float part[4][RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part[warp][r][t] = acc[r][t];
    __syncthreads();
    for (int i = threadIdx.x; i < RB * NT; i += blockDim.x) {
        const int r = i / NT, t = i % NT;
        if (row0 + r < rows_lim) (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row0 + r] = ((part[0][r][t] + part[1][r][t]) + part[2][r][t]) + part[3][r][t];
    }
}

template <int NT>
void run_split2f_rdna23(const uint8_t* w_down, int rank, const uint8_t* w_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    constexpr int RB = NT >= 9 ? 4 : (NT >= 5 ? 2 : 1);
    const int blocks = (rank + RB - 1) / RB + (w_inj ? (hc + RB - 1) / RB : 0);
    // Note: rank=256 and hc=4 are multiples of RB (1, 2, 4), so blockIdx.x * RB aligns cleanly on the w_down / w_inj boundary.
    k_s8_split2f_nt<NT, RB><<<blocks, 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, hc, K, rot, t, raw);
}

// STRATA_RDNA23: 4 positions per block wire-format up_mix for N = 1..16 tokens (weights loaded once for all N tokens).
template <int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_f_m4_n(const float* __restrict__ t_all, const uint8_t* __restrict__ wu, const float* __restrict__ hn_all, int hc, int D, float inv_hc,
                                                          float* __restrict__ x_all) {
    constexpr int DPB = 4, IT = DPB / 2;
    __shared__ float trot[NT][256];
    __shared__ float part[NT][DPB * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t ww[IT][2];
    float eff[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, ww[it], eff[it]);
    }
    for (int task = warp; task < 2 * NT; task += 8) {
        const int tk = task >> 1, half_idx = task & 1;
        const float* t = t_all + static_cast<size_t>(tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[half_idx * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[tk][half_idx * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[it][j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[tk][idx0 + j];
            float acc = eff[it] * s;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                const int d = blockIdx.x * DPB + it * 2 + pj;
                part[tk][(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hn_all[static_cast<size_t>(tk) * hc * D + static_cast<size_t>(c) * D + d];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < DPB * NT) {
        const int tk = threadIdx.x >> 2, dloc = threadIdx.x & 3;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][dloc * 4 + cc];
        x_all[static_cast<size_t>(tk) * D + blockIdx.x * DPB + dloc] = sum / static_cast<float>(hc);
    }
}

// ---- STRATA_HALO_Q4 (Strix Halo: no packed copies, hc_read_fused_fn_halo): N = 1..16 tokens over the FILE form.  One row per block of 4 warps (k_s8_split2's layout for every NT): per (row, token)
// the superblocks split over the 4 warps by parity, the same lane sequence, eff * s accumulated in the same order, the same butterfly and the ((p0 + p1) + p2) + p3 combine as k_s8_split2 and
// k_s8_split2_nt (whose per-(row, token) arithmetic is that of k_s8_split2), with the group scale of ld_s8f (= repack_s8's expression): bit-identical to the packed read.
template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2f_halo_n(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K, const float* __restrict__ x, float* __restrict__ out_a,
                                                      float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    __syncthreads();
    for (int t = threadIdx.x; t < NT; t += blockDim.x)
        (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
}

// the up / mix half of hc_read_fused_fn_halo: k_hc_up_mix_m's layout (DPB output positions per block, grid (D / DPB, N)) over the file form of the up matrix (rank = 256: one superblock per row);
// per position the arithmetic of k_hc_up_mix / k_hc_up_mix_m / k_hc_up_mix_f
template <int DPB>
__global__ void __launch_bounds__(256) k_hc_up_mix_mf(const float* __restrict__ t_all, const uint8_t* __restrict__ wu, const float* __restrict__ hn_all, int hc, int D, float inv_hc,
                                                      float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t w[IT][2];
    float eff[IT], hv[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {   // the weight rows do not depend on trot: issue their loads before the FWHT
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, w[it], eff[it]);
        hv[it] = hn[static_cast<size_t>(c) * D + d];
    }
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[warp * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((w[it][j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
        float acc = eff[it] * s;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hv[it];
    }
    __syncthreads();
    if (threadIdx.x < DPB) {
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[blockIdx.x * DPB + threadIdx.x] = sum / static_cast<float>(hc);
    }
}

template <int NT>
void run_split2f_halo_n(const uint8_t* w_down, int rank, const uint8_t* w_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    k_s8_split2f_halo_n<NT><<<rank + (w_inj ? hc : 0), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, hc, K, rot, t, raw);
}

// Tiled variant for N = 17..64 (C32/C64 batched decode under STRATA_HALO_Q4): blockIdx.y covers 16-token tiles in one launch.
__global__ void __launch_bounds__(128) k_s8_split2f_tile16(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K, int N, const float* __restrict__ x,
                                                           float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * 16;
    const int nt = (N - t0) < 16 ? (N - t0) : 16;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t >= nt) break;
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (t >= nt) break;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    }
    __shared__ float part[4][16];
#pragma unroll
    for (int t = 0; t < 16; ++t)
        if (lane == 0 && t < nt) part[warp][t] = acc[t];
    __syncthreads();
    for (int t = threadIdx.x; t < nt; t += blockDim.x)
        (isb ? out_b + static_cast<size_t>(t0 + t) * rows_b : out_a + static_cast<size_t>(t0 + t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
}

// Wide windows (NT 5..16): RB rows per block share every activation load (rot[t] is read once per superblock and token for RB rows).  The arithmetic of each (row, token) is the one of k_s8_split2:
// the superblocks split over the 4 warps by parity, the same sequence per lane, the same butterfly and the same ((p0 + p1) + p2) + p3 combine.  rows_a and rows_b are multiples of RB.
template <int NT, int RB>
__global__ void __launch_bounds__(128) k_s8_split2_nt(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
                                                      const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * RB;
    const bool isb = r0 >= rows_a;
    const int row0 = isb ? r0 - rows_a : r0;
    const int8_t* q = isb ? qb : qa;
    const float* ep = isb ? epb : epa;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int sb = warp; sb < nsb; sb += 4) {
        uint2 w[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            eff[r] = ep[static_cast<size_t>(row0 + r) * (K >> 6) + sb * 4 + g];
            w[r] = *reinterpret_cast<const uint2*>(q + static_cast<size_t>(row0 + r) * K + sb * 256 + idx0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const uint32_t ww[2] = {w[r].x, w[r].y};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[r][t] += eff[r] * s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
    __shared__ float part[4][RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part[warp][r][t] = acc[r][t];
    __syncthreads();
    for (int i = threadIdx.x; i < RB * NT; i += blockDim.x) {
        const int r = i / NT, t = i % NT;
        (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row0 + r] = ((part[0][r][t] + part[1][r][t]) + part[2][r][t]) + part[3][r][t];
    }
}

template <int NT>
void run_split2(const int8_t* q_down, const float* e_down, int rank, const int8_t* q_inj, const float* e_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    if constexpr (NT > 4) {   // wide windows: RB rows per block share the activation loads
        constexpr int RB = NT >= 9 ? 4 : 2;
        k_s8_split2_nt<NT, RB><<<(rank + (q_inj ? hc : 0)) / RB, 128, 0, s>>>(q_down, e_down, rank, q_inj ? q_inj : q_down, q_inj ? e_inj : e_down, hc, K, rot, t, raw);
        return;
    }
    if constexpr (NT <= 4) {
    if (q_inj) k_s8_split2<NT><<<rank + hc, 128, 0, s>>>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw);
    else k_s8_split2<NT><<<rank, 128, 0, s>>>(q_down, e_down, rank, q_down, e_down, hc, K, rot, t, raw);
    }
}

// the same for NT = 2..4 tokens in one block: the up weights of a position are read once for all NT tokens (grid D / 2, no token axis); every token's arithmetic is the one of k_hc_up_mix
template <int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_n(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                     float inv_hc, float* __restrict__ x_all) {
    __shared__ float trot[NT][256];
    __shared__ float part[NT][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half, per token
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            const float* t = t_all + static_cast<size_t>(tk) * 256;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
            dk::fwht128_warp(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) trot[tk][warp * 128 + lane * 4 + i] = v[i];
        }
    }
    __syncthreads();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = epu[static_cast<size_t>(row) * 4 + g];
    const uint2 w = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
    const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[tk][idx0 + j];
        float acc = eff * s;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) part[tk][warp] = sigmoidf_(acc) * hn_all[static_cast<size_t>(tk) * hc * D + static_cast<size_t>(c) * D + d];
    }
    __syncthreads();
    if (threadIdx.x < 2 * NT) {
        const int tk = threadIdx.x >> 1, dd = blockIdx.x * 2 + (threadIdx.x & 1);
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][(threadIdx.x & 1) * 4 + cc];   // fixed order over the branches (hc == 4)
        x_all[static_cast<size_t>(tk) * D + dd] = sum / static_cast<float>(hc);
    }
}

#if defined(STRATA_USE_HIP)
// Packed-S8_K Q8_1 + v_dot4 HC decode kernels (opt-in via STRATA_Q4_HC_Q8=1):
//   1. k_hc_inject_norm_rot_q8: optional fused hc_inject + norm + FWHT-128 + Q8Blk into rot scratch (zero extra VRAM)
//   2. k_s8_split2_q8<NT>: down + inject GEMV via __dp4a (4x less L1/L2 activation traffic, 4x fewer VALU ops)
//   3. k_hc_up_mix_mn_q8<DPB, NT>: silu + FWHT-128 + Q8 in LDS -> up GEMV via __dp4a + sigmoid * hn -> x
template <bool DO_INJ>
__global__ void __launch_bounds__(256) k_hc_inject_norm_rot_q8(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ raw_inj, const float* __restrict__ w, int hc, int D, float eps,
                                                               float* __restrict__ hn, strata::ling32::gpu::Q8Blk* __restrict__ rot_q8) {
    __shared__ float sh[32];
    __shared__ float tile[2048];
    const size_t t = static_cast<size_t>(blockIdx.y);
    const int c = blockIdx.x;
    const size_t base = (t * hc + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    const float wgt = DO_INJ ? (2.0f / (1.0f + expf(-raw_inj[t * hc + c] / static_cast<float>(hc)))) : 0.0f;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = DO_INJ ? (h[base + d] + y[t * D + d] * wgt) : h[base + d];
        if constexpr (DO_INJ) h[base + d] = v;
        tile[d] = v;
        ss += v * v;
    }
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = tile[d] * r * (1.0f + w[wb + d]);
        hn[base + d] = v;
        tile[d] = v;
    }
    __syncthreads();
    const int hw = lane >> 4, hl = lane & 15;
    for (int sl = warp; sl < D / 128; sl += (blockDim.x >> 5)) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float d = am / 127.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        strata::ling32::gpu::Q8Blk& ob = rot_q8[(base + static_cast<size_t>(sl) * 128) / 64 + hw];
        const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                              (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        *reinterpret_cast<uint32_t*>(ob.qs + hl * 4) = pack;
        if (hl == 0) { ob.d = d; ob.s = 0.0f; }
    }
}

template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2_q8(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
                                                      const strata::ling32::gpu::Q8Blk* __restrict__ xq, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int8_t* qr = (isb ? qb : qa) + static_cast<size_t>(row) * K;
    const float* er = (isb ? epb : epa) + static_cast<size_t>(row) * (K >> 6);
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        const float eff = er[sb * 4 + g];
        const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
            const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
            const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
            int isum = __dp4a(static_cast<int>(w.x), x0, 0);
            isum = __dp4a(static_cast<int>(w.y), x1, isum);
            acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
    }
}

template <int DPB, int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_mn_q8(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                         float inv_hc, float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ int8_t trot_q[NT][256];
    __shared__ float trot_d[NT][4];
    __shared__ float part[NT][DPB * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 w[IT];
    float eff[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = epu[static_cast<size_t>(row) * 4 + g];
        w[it] = *reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0);
    }
    if (warp < 2 * NT) {
        const int tk = warp >> 1, half = warp & 1;
        const float* t = t_all + static_cast<size_t>(tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[half * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
        const int hw = lane >> 4, hl = lane & 15;
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float d = am / 127.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                              (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        *reinterpret_cast<uint32_t*>(&trot_q[tk][half * 128 + lane * 4]) = pack;
        if (hl == 0) trot_d[tk][half * 2 + hw] = d;
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            const int x0 = *reinterpret_cast<const int*>(&trot_q[tk][idx0]);
            const int x1 = *reinterpret_cast<const int*>(&trot_q[tk][idx0 + 4]);
            int isum = __dp4a(static_cast<int>(w[it].x), x0, 0);
            isum = __dp4a(static_cast<int>(w[it].y), x1, isum);
            float acc = (eff[it] * trot_d[tk][g]) * static_cast<float>(isum);
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) part[tk][(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hn_all[static_cast<size_t>(tk) * hc * D + static_cast<size_t>(c) * D + d];
        }
    }
    __syncthreads();
    if (threadIdx.x < DPB * NT) {
        const int tk = threadIdx.x / DPB, dp = threadIdx.x - tk * DPB;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][dp * 4 + cc];
        x_all[static_cast<size_t>(tk) * D + blockIdx.x * DPB + dp] = sum / static_cast<float>(hc);
    }
}
#endif

}  // namespace

bool hc_fused_ok(int hc, int D, int rank, int K, int N) { return hc == 4 && D == 2048 && rank == 256 && K == hc * D && N >= 1 && N <= 16; }   // 5..8 rows run as NT = 8, 9..16 as NT = 16 (rows beyond N are scratch: the buffers hold max_tokens >= 16 rows)

void hc_norm_rot(const float* h, const float* w, int N, int hc, int D, float eps, float* hn, float* rot, cudaStream_t s) {
    k_hc_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, w, hc, D, eps, hn, rot);
}

void hc_inject_norm_rot(float* h, const float* y, const float* raw_inj, const float* w, int N, int hc, int D, float eps, float* hn, float* rot, cudaStream_t s) {
    k_hc_inject_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, y, raw_inj, w, hc, D, eps, hn, rot);
}

void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s, const float* prev_y, const float* prev_raw) {
#if !defined(STRATA_USE_HIP)
    // default on, except on a card below sm_75: on a V100 the one-kernel form is 4.7 % slower than the three launches (Compact plain decode 88.9 against 93.1 tok/s, same ids);
    // STRATA_Q4_D_HC=1 forces it on there, =0 off everywhere
    static const bool nd = [] {
        const char* e = std::getenv("STRATA_Q4_D_HC");
        if (e && e[0] == '0') return false;
        if (e && e[0] == '1') return true;
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess)
            return major * 10 + minor >= 75;
        (void) cudaGetLastError();
        return true;
    }();
    if (nd && !prev_y && N == 1 && hc == 4 && D == 2048 && rank == 256) {   // two launches instead of three (hn holds the four group rstd values)
        k_hc_nd<<<rank + (q_inj ? hc : 0), 128, 0, s>>>(q_down, e_down, rank, q_inj ? q_inj : q_down, q_inj ? e_inj : e_down, h, norm_w, eps, t, raw, hn);
        strata::ling32::gpu::launch_pdl(k_hc_up_mix_r, dim3(D / 2), dim3(256), 0, s, t, q_up, e_up, h, norm_w, hn, hc, D, 1.0f / static_cast<float>(hc), x);   // programmatic launch when STRATA_Q4_D_PDL is on (sm_90+), a plain launch otherwise
        return;
    }
#endif
#if defined(STRATA_USE_HIP)
    static const bool hc_q8 = [] {
        const char* e = std::getenv("STRATA_Q4_HC_Q8");
        return e && e[0] == '1';
    }();
    if (hc_q8 && N >= 1 && N <= 4 && D % 8 == 0) {
        auto* rq8 = reinterpret_cast<strata::ling32::gpu::Q8Blk*>(rot);
        if (prev_y && prev_raw) k_hc_inject_norm_rot_q8<true><<<dim3(hc, N), 256, 0, s>>>(const_cast<float*>(h), prev_y, prev_raw, norm_w, hc, D, eps, hn, rq8);
        else k_hc_inject_norm_rot_q8<false><<<dim3(hc, N), 256, 0, s>>>(const_cast<float*>(h), nullptr, nullptr, norm_w, hc, D, eps, hn, rq8);
        const int K = hc * D;
        const int nb = rank + (q_inj ? hc : 0);
        const int8_t* qb = q_inj ? q_inj : q_down;
        const float* eb = q_inj ? e_inj : e_down;
        switch (N) {
        case 1: k_s8_split2_q8<1><<<nb, 128, 0, s>>>(q_down, e_down, rank, qb, eb, hc, K, rq8, t, raw); break;
        case 2: k_s8_split2_q8<2><<<nb, 128, 0, s>>>(q_down, e_down, rank, qb, eb, hc, K, rq8, t, raw); break;
        case 3: k_s8_split2_q8<3><<<nb, 128, 0, s>>>(q_down, e_down, rank, qb, eb, hc, K, rq8, t, raw); break;
        case 4: k_s8_split2_q8<4><<<nb, 128, 0, s>>>(q_down, e_down, rank, qb, eb, hc, K, rq8, t, raw); break;
        default: break;
        }
        const float inv_hc = 1.0f / static_cast<float>(hc);
        switch (N) {
        case 1: k_hc_up_mix_mn_q8<8, 1><<<D / 8, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
        case 2: k_hc_up_mix_mn_q8<8, 2><<<D / 8, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
        case 3: k_hc_up_mix_mn_q8<8, 3><<<D / 8, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
        case 4: k_hc_up_mix_mn_q8<8, 4><<<D / 8, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
        default: break;
        }
    }
#endif
    if (prev_y && prev_raw) k_hc_inject_norm_rot<<<dim3(hc, N), 256, 0, s>>>(const_cast<float*>(h), prev_y, prev_raw, norm_w, hc, D, eps, hn, rot);
    else k_hc_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    switch (N) {
        case 1: run_split2<1>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 2: run_split2<2>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 3: run_split2<3>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 4: run_split2<4>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 5: run_split2<5>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 6: run_split2<6>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 7: run_split2<7>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 8: run_split2<8>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 9: run_split2<9>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 10: run_split2<10>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 11: run_split2<11>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 12: run_split2<12>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 13: run_split2<13>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 14: run_split2<14>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 15: run_split2<15>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 16: run_split2<16>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        default: run_split2<16>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
#if defined(STRATA_USE_HIP)
    if (D % 8 == 0 && N >= 2 && N <= 4) {
        switch (N) {
        case 2: k_hc_up_mix_mn<8, 2><<<D / 8, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
        case 3: k_hc_up_mix_mn<8, 3><<<D / 8, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
        case 4: k_hc_up_mix_mn<8, 4><<<D / 8, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
        default: break;
        }
    }
    if (D % 4 == 0 && N == 1) {
        k_hc_up_mix_m<4><<<dim3(D / 4, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);
        return;
    }
#endif
    switch (N) {   // CUDA: a window of 2..4 tokens in one block (the up weights are read once for all tokens)
        case 1: k_hc_up_mix<<<dim3(D / 2, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 2: k_hc_up_mix_n<2><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 3: k_hc_up_mix_n<3><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 4: k_hc_up_mix_n<4><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 5: k_hc_up_mix_n<5><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 6: k_hc_up_mix_n<6><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 7: k_hc_up_mix_n<7><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 8: k_hc_up_mix_n<8><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 9: k_hc_up_mix_n<9><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 10: k_hc_up_mix_n<10><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 11: k_hc_up_mix_n<11><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 12: k_hc_up_mix_n<12><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 13: k_hc_up_mix_n<13><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 14: k_hc_up_mix_n<14><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 15: k_hc_up_mix_n<15><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 16: k_hc_up_mix_n<16><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        default: k_hc_up_mix_n<16><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
    }
}

void hc_read_fused_f(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, float* hn, float* rot, float* t, float* raw,
                     float* x, cudaStream_t s) {
    k_hc_norm_rot<<<dim3(hc, 1), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    k_s8_split2f<<<rank + (w_inj ? hc : 0), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, K, rot, t, raw);
    k_hc_up_mix_f<<<D / 2, 256, 0, s>>>(t, w_up, hn, hc, D, 1.0f / static_cast<float>(hc), x);
}
bool hc_fused_ok_halo(int hc, int D, int rank, int K, int N) { return hc == 4 && D == 2048 && rank == 256 && K == hc * D && N >= 1 && N <= 64; }

namespace {

__device__ __forceinline__ int hc_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

__device__ __forceinline__ float div255_hc(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

// ---- STRATA_HALO_Q4 Stage 3 (EXACT & FAST, 0.0-ULP bit-identical to k_hc_up_mix_mf<4>):
// Reads w_up ONCE per (d, c) and reuses across NT tokens in the tile (eliminates (N - 1) * 173.8 MB redundant w_up traffic per verify window / batch).
template <int DPB, int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_mfn(const float* __restrict__ t_all, const uint8_t* __restrict__ wu, const float* __restrict__ hn_all, int hc, int D, int N, float inv_hc,
                                                       float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[NT][256];
    __shared__ float part[NT][DPB * 4];
    const int t0 = static_cast<int>(blockIdx.y) * NT;
    const int nt = (N - t0) < NT ? (N - t0) : NT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t w[IT][2];
    float eff[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, w[it], eff[it]);
    }
    for (int h = warp; h < 2 * nt; h += 8) {
        const int tk = h >> 1, half = h & 1;
        const float* t = t_all + static_cast<size_t>(t0 + tk) * 256;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = siluf_(t[half * 128 + lane * 4 + i] * inv_hc);
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[tk][half * 128 + lane * 4 + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        if (NT > 8 && tk >= nt) break;
        const float* hn = hn_all + static_cast<size_t>(t0 + tk) * hc * D;
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            const int d = blockIdx.x * DPB + it * 2 + pj;
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((w[it][j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[tk][idx0 + j];
            float acc = eff[it] * s;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) part[tk][(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hn[static_cast<size_t>(c) * D + d];
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nt * DPB; i += blockDim.x) {
        const int tk = i / DPB, dloc = i % DPB;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][dloc * 4 + cc];
        x_all[static_cast<size_t>(t0 + tk) * D + blockIdx.x * DPB + dloc] = sum / static_cast<float>(hc);
    }
}

void launch_hc_up_mfn(const float* t, const uint8_t* w_up, const float* hn, int hc, int D, int N, float inv_hc, float* x, cudaStream_t s) {
    switch (N) {
        case 1: k_hc_up_mix_mf<4><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 2: k_hc_up_mix_mfn<4, 2><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 3: k_hc_up_mix_mfn<4, 3><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 4: k_hc_up_mix_mfn<4, 4><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 5: k_hc_up_mix_mfn<4, 5><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 6: k_hc_up_mix_mfn<4, 6><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 7: k_hc_up_mix_mfn<4, 7><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        case 8: k_hc_up_mix_mfn<4, 8><<<dim3(D / 4, 1), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
        default: k_hc_up_mix_mfn<4, 16><<<dim3(D / 4, (N + 15) / 16), 256, 0, s>>>(t, w_up, hn, hc, D, N, inv_hc, x); break;
    }
}

// ---- STRATA_HALO_Q4 Stage 3 (FAST only): Q8_1 fused HC read (fuses Q8Blk quantization into k_hc_norm_rot -> v_dot4 down/inject)
__global__ void __launch_bounds__(256) k_hc_norm_rot_q8(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn,
                                                        strata::ling32::gpu::Q8Blk* __restrict__ rot_q8) {
    __shared__ float sh[32];
    __shared__ float tile[2048];
    const size_t base = (static_cast<size_t>(blockIdx.y) * hc + blockIdx.x) * D;
    const size_t wb = static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = h[base + d]; ss += v * v; }
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = h[base + d] * r * (1.0f + w[wb + d]);
        hn[base + d] = v;
        tile[d] = v;
    }
    __syncthreads();
    const int hw = lane >> 4, hl = lane & 15;
    for (int sl = warp; sl < D / 128; sl += (blockDim.x >> 5)) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float d = am / 127.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        int qsum = q0 + q1 + q2 + q3;
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) qsum += __shfl_xor_sync(0xFFFFFFFFu, qsum, off);
        strata::ling32::gpu::Q8Blk& ob = rot_q8[(base + static_cast<size_t>(sl) * 128) / 64 + hw];
        const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                              (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        *reinterpret_cast<uint32_t*>(ob.qs + hl * 4) = pack;
        if (hl == 0) { ob.d = d; ob.s = d * static_cast<float>(qsum); }
    }
}

template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2f_q8_n(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K,
                                                         const strata::ling32::gpu::Q8Blk* __restrict__ xq, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
            const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
            const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
            int isum = hc_dp4a(static_cast<int>(ww[0]), x0, 0);
            isum = hc_dp4a(static_cast<int>(ww[1]), x1, isum);
            acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) if (lane == 0) part[warp][t] = acc[t];
    __syncthreads();
    for (int t = threadIdx.x; t < NT; t += blockDim.x)
        (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
}

__global__ void __launch_bounds__(128) k_s8_split2f_q8_tile16(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K, int N,
                                                              const strata::ling32::gpu::Q8Blk* __restrict__ xq, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int t0 = static_cast<int>(blockIdx.y) * 16;
    const int nt = (N - t0) < 16 ? (N - t0) : 16;
    const int nsb = K >> 8, ngr = K >> 6, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t >= nt) break;
            const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t0 + t) * ngr + sb * 4 + g];
            const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
            const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
            int isum = hc_dp4a(static_cast<int>(ww[0]), x0, 0);
            isum = hc_dp4a(static_cast<int>(ww[1]), x1, isum);
            acc[t] = fmaf(eff * xb.d, static_cast<float>(isum), acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (t >= nt) break;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    }
    __shared__ float part[4][16];
#pragma unroll
    for (int t = 0; t < 16; ++t) if (lane == 0 && t < nt) part[warp][t] = acc[t];
    __syncthreads();
    for (int t = threadIdx.x; t < nt; t += blockDim.x)
        (isb ? out_b + static_cast<size_t>(t0 + t) * rows_b : out_a + static_cast<size_t>(t0 + t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
}

template <int NT>
void run_split2f_q8_n(const uint8_t* w_down, int rank, const uint8_t* w_inj, int hc, int K, const strata::ling32::gpu::Q8Blk* xq, float* t, float* raw, cudaStream_t s) {
    k_s8_split2f_q8_n<NT><<<rank + (w_inj ? hc : 0), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, hc, K, xq, t, raw);
}

// ---- STRATA_HALO_Q4 Stage 3 (FAST only, HIP gfx11/gfx12): Fused prefill HC read (N >= 128)
// Cuts DRAM traffic per sub-layer from ~1,405 MB (I.hn + I.rot + tc8_split + I.u + hc_mix + inject) down to ~391 MB (~3.6x less, 0 extra VRAM).
#if defined(STRATA_USE_HIP)
#if defined(__GFX12__)
typedef int hc_iu8frag_t __attribute__((ext_vector_type(2)));
constexpr int kHcDirNV = 2;
#else
typedef int hc_iu8frag_t __attribute__((ext_vector_type(4)));
constexpr int kHcDirNV = 4;
#endif
typedef int hc_iacc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hc_iu8frag_t hc_dir_frag(const uint4* v, int j) {
    hc_iu8frag_t f;
#if defined(__GFX12__)
    const uint4 w = v[j >> 1];
    const uint2 p = (j & 1) ? make_uint2(w.z, w.w) : make_uint2(w.x, w.y);
    __builtin_memcpy(&f, &p, 8);
#else
    __builtin_memcpy(&f, &v[j], 16);
#endif
    return f;
}

__device__ __forceinline__ hc_iacc_t hc_wmma_iu8(const hc_iu8frag_t& a, const hc_iu8frag_t& b, const hc_iacc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

// Pass 1: optional fused prev hc_inject + h [N, 8192] -> rstd [N, 4] + 1-slice int8 rot_i8 [N, 8192] + rot_xs [N, 128] + inject partial [N, 4, 4]
// Single coalesced float4 read of I.h (kept in registers across RMS norm), zero I.hn / FP32 I.rot write.
__global__ void __launch_bounds__(256) k_hc_norm_rot_i8_inj_pf(float* __restrict__ h, const float* __restrict__ w, const uint8_t* __restrict__ w_inj,
                                                               const int8_t* __restrict__ inj_qp, const float* __restrict__ inj_ep,
                                                               const float* __restrict__ prev_y, const float* __restrict__ prev_raw,
                                                               int hc, int D, float eps,
                                                               int8_t* __restrict__ rot_i8, float* __restrict__ rot_xs, float* __restrict__ rstd_out, float* __restrict__ inj_part) {
    __shared__ float sh[32];
    __shared__ float tile[2048];
    const int c = blockIdx.x, tok = blockIdx.y;
    const size_t base = (static_cast<size_t>(tok) * hc + c) * D;
    const size_t wb = static_cast<size_t>(c) * D;
    const int d0 = threadIdx.x * 4;
    const int d1 = d0 + 1024;
    float4 h0 = *reinterpret_cast<const float4*>(h + base + d0);
    float4 h1 = *reinterpret_cast<const float4*>(h + base + d1);
    if (prev_y) {
        const float wgt = 2.0f / (1.0f + expf(-prev_raw[static_cast<size_t>(tok) * hc + c] / static_cast<float>(hc)));
        const float4 y0 = *reinterpret_cast<const float4*>(prev_y + static_cast<size_t>(tok) * D + d0);
        const float4 y1 = *reinterpret_cast<const float4*>(prev_y + static_cast<size_t>(tok) * D + d1);
        h0.x += y0.x * wgt; h0.y += y0.y * wgt; h0.z += y0.z * wgt; h0.w += y0.w * wgt;
        h1.x += y1.x * wgt; h1.y += y1.y * wgt; h1.z += y1.z * wgt; h1.w += y1.w * wgt;
        *reinterpret_cast<float4*>(h + base + d0) = h0;
        *reinterpret_cast<float4*>(h + base + d1) = h1;
    }
    float ss = h0.x * h0.x + h0.y * h0.y + h0.z * h0.z + h0.w * h0.w +
               h1.x * h1.x + h1.y * h1.y + h1.z * h1.z + h1.w * h1.w;
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (threadIdx.x == 0) rstd_out[static_cast<size_t>(tok) * hc + c] = r;
    const float4 w0 = *reinterpret_cast<const float4*>(w + wb + d0);
    const float4 w1 = *reinterpret_cast<const float4*>(w + wb + d1);
    *reinterpret_cast<float4*>(tile + d0) = make_float4(h0.x * r * (1.0f + w0.x), h0.y * r * (1.0f + w0.y), h0.z * r * (1.0f + w0.z), h0.w * r * (1.0f + w0.w));
    *reinterpret_cast<float4*>(tile + d1) = make_float4(h1.x * r * (1.0f + w1.x), h1.y * r * (1.0f + w1.y), h1.z * r * (1.0f + w1.z), h1.w * r * (1.0f + w1.w));
    __syncthreads();
    const int hw = lane >> 4, hl = lane & 15;
    for (int sl = warp; sl < D / 128; sl += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
        if (w_inj) {
#pragma unroll
            for (int i = 0; i < 4; ++i) tile[sl * 128 + lane * 4 + i] = v[i];
        }
        float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
        const float sc = am / 127.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                              (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
        *reinterpret_cast<uint32_t*>(rot_i8 + base + static_cast<size_t>(sl) * 128 + lane * 4) = pack;
        if (hl == 0) rot_xs[(base + static_cast<size_t>(sl) * 128) / 64 + hw] = sc;
    }
    if (w_inj) {
        __syncthreads();
        const int sb = c * 8 + warp;
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        float xs[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xs[j] = tile[warp * 256 + idx0 + j];
        __shared__ float ipart[8][4];
#pragma unroll
        for (int row = 0; row < 4; ++row) {
            uint32_t ww[2];
            float eff;
            if (inj_qp && inj_ep) {
                const uint2 u = *reinterpret_cast<const uint2*>(inj_qp + static_cast<size_t>(row) * 8192 + sb * 256 + idx0);
                ww[0] = u.x; ww[1] = u.y;
                eff = inj_ep[static_cast<size_t>(row) * 128 + sb * 4 + g];
            } else {
                ld_s8f(w_inj + (static_cast<size_t>(row) * 32 + sb) * 262, g, idx0, ww, eff);
            }
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            float acc = eff * s;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) ipart[warp][row] = acc;
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            float sum = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) sum += ipart[b][threadIdx.x];
            inj_part[(static_cast<size_t>(tok) * 4 + c) * 4 + threadIdx.x] = sum;
        }
    }
}

__global__ void __launch_bounds__(256) k_hc_inj_sum_pf(const float* __restrict__ inj_part, int N, float* __restrict__ raw) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * 4) return;
    const int tok = idx >> 2, r = idx & 3;
    const float* p = inj_part + static_cast<size_t>(tok) * 16 + r;
    raw[idx] = ((p[0] + p[4]) + p[8]) + p[12];
}

// Decode S8_K file-form [rows, K] -> planar int8 q [rows, K] + fp32 eff [rows, K/64]
__global__ void __launch_bounds__(256) k_hc_dec_s8f_q(const uint8_t* __restrict__ W, int rows, int nsb, int8_t* __restrict__ q, float* __restrict__ ep) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (gid >= static_cast<size_t>(rows) * nsb * 32) return;
    const int lane = static_cast<int>(gid & 31);
    const size_t blk = gid >> 5;
    const int sb = static_cast<int>(blk % nsb);
    const size_t row = blk / nsb;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* sbp = W + (row * nsb + sb) * 262;
    uint32_t ww[2];
    float eff;
    ld_s8f(sbp, g, idx0, ww, eff);
    *reinterpret_cast<uint2*>(q + (row * nsb + sb) * 256 + idx0) = make_uint2(ww[0], ww[1]);
    if ((lane & 7) == 0) ep[(row * nsb + sb) * 4 + g] = eff;
}

// Pass 2: Register-direct 1-slice INT8 WMMA for hc_down [256, 8192] x [N, 8192]^T -> t [N, 256] (split-K z = gridDim.z)
template <int NQ>
__global__ void __launch_bounds__(128) k_hc_down_wmma_pf(const int8_t* __restrict__ qp, const float* __restrict__ ep, int rows, int K, int N, const int8_t* __restrict__ x1,
                                                         const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride) {
#if defined(__GFX11__) || defined(__GFX12__)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * 32;
    if (row0 >= rows) return;
    const int tok0 = blockIdx.y * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int ngr = K >> 6, nsb = K >> 8, per = nsb / static_cast<int>(gridDim.z);
    const int g0 = static_cast<int>(blockIdx.z) * per * 4, g1 = g0 + per * 4;
    const int l16 = lane & 15;
#if defined(__GFX12__)
    const int boff = (lane >> 4) * 32;
#else
    const int boff = 0;
    const int r0_base = lane >> 4;
#endif
    const int8_t* ap[2];
    const float* ep_r[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int r = row0 + 16 * t + l16;
        const int rc = r < rows ? r : rows - 1;
        ap[t] = qp + static_cast<size_t>(rc) * K + boff;
        ep_r[t] = ep + static_cast<size_t>(rc) * ngr;
    }
    float tot[2][NQ][8];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[t][q][i] = 0.0f;
#pragma unroll 1
    for (int g = g0; g < g1; ++g) {
        uint4 va[2][kHcDirNV];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int v = 0; v < kHcDirNV; ++v) va[t][v] = *reinterpret_cast<const uint4*>(ap[t] + g * 64 + v * 16);
        const float eown[2] = {ep_r[0][g], ep_r[1][g]};
        float eff[2][8];
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#if defined(__GFX11__)
                eff[t][i] = __shfl(eown[t], 2 * i + r0_base);
#else
                eff[t][i] = __shfl(eown[t], dk::wmma_row_of(i, lane));
#endif
            }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (q < ntv) {
                int tk = tok0 + 16 * q + l16;
                tk = tk < N ? tk : N - 1;
                const int8_t* p = x1 + static_cast<size_t>(tk) * K + boff + g * 64;
                const float is_q = xs[static_cast<size_t>(tk) * ngr + g];
                uint4 vb[kHcDirNV];
#pragma unroll
                for (int v = 0; v < kHcDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(p + v * 16);
                hc_iacc_t cg0 = {0, 0, 0, 0, 0, 0, 0, 0};
                hc_iacc_t cg1 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const hc_iu8frag_t b = hc_dir_frag(vb, j);
                    cg0 = hc_wmma_iu8(hc_dir_frag(va[0], j), b, cg0);
                    cg1 = hc_wmma_iu8(hc_dir_frag(va[1], j), b, cg1);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tot[0][q][i] += (eff[0][i] * is_q) * static_cast<float>(cg0[i]);
                    tot[1][q][i] += (eff[1][i] * is_q) * static_cast<float>(cg1[i]);
                }
            }
        }
    }
    out += static_cast<size_t>(blockIdx.z) * zstride;
    __shared__ float sout[4][16][33];
    const int out_r = row0 + lane;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        if (q < ntv) {
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(__GFX11__)
                    sout[warp][l16][16 * t + (2 * i + r0_base)] = tot[t][q][i];
#else
                    sout[warp][l16][16 * t + dk::wmma_row_of(i, lane)] = tot[t][q][i];
#endif
                }
            __builtin_amdgcn_wave_barrier();
            if (out_r < rows) {
                const int t_end = min(16, N - (tok0 + 16 * q));
                for (int ti = 0; ti < t_end; ++ti) {
                    out[static_cast<size_t>(tok0 + 16 * q + ti) * out_stride + out_r] = sout[warp][ti][lane];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#endif
}

__global__ void __launch_bounds__(256) k_hc_sum_z_pf(const float* __restrict__ part, int nz, size_t zstride, int N, int rows, float* __restrict__ out) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    float s = 0.0f;
    for (int z = 0; z < nz; ++z) s += part[static_cast<size_t>(z) * zstride + i];
    out[i] = s;
}

// Pass 3: Fused silu(t / hc) + fwht128 + 1-slice int8 quant -> trot_i8 [N, 256] + trot_xs [N, 4]
__global__ void __launch_bounds__(64) k_hc_down_act_rot_i8_pf(const float* __restrict__ t, float inv_hc, int8_t* __restrict__ trot_i8, float* __restrict__ trot_xs) {
    const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* tp = t + static_cast<size_t>(tok) * 256 + warp * 128;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = siluf_(tp[lane * 4 + i] * inv_hc);
    dk::fwht128_warp(v, lane);
    const int hw = lane >> 4, hl = lane & 15;
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, off));
    const float sc = am / 127.0f;
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
    const uint32_t pack = (static_cast<uint32_t>(q0 & 0xFF)) | (static_cast<uint32_t>(q1 & 0xFF) << 8) |
                          (static_cast<uint32_t>(q2 & 0xFF) << 16) | (static_cast<uint32_t>(q3 & 0xFF) << 24);
    *reinterpret_cast<uint32_t*>(trot_i8 + static_cast<size_t>(tok) * 256 + warp * 128 + lane * 4) = pack;
    if (hl == 0) trot_xs[static_cast<size_t>(tok) * 4 + warp * 2 + hw] = sc;
}

// Pass 4: Fused hc_up (1-slice INT8 WMMA) + sigmoid + h * rstd * (1 + norm_w) + mean over hc=4 -> x [N, D]
// Zero I.u [N, 8192] materialization, zero I.hn read, 100% coalesced 64-byte float4 loads of I.h and stores of I.x via 4.3 KiB LDS transpose tile.
template <int NQ>
__global__ void __launch_bounds__(128) k_hc_up_mix_wmma_pf(const int8_t* __restrict__ qp, const float* __restrict__ ep, const int8_t* __restrict__ trot_i8,
                                                           const float* __restrict__ trot_xs, const float* __restrict__ h, const float* __restrict__ norm_w,
                                                           const float* __restrict__ rstd, int D, int N, float* __restrict__ x_out) {
#if defined(__GFX11__) || defined(__GFX12__)
    __shared__ float u_sh[4][16][17];   // 4.35 KiB bank-conflict-free transpose tile (per warp: 16 tokens x 16 d positions)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d0 = (blockIdx.x * 4 + warp) * 16;
    if (d0 >= D) return;
    const int tok0 = blockIdx.y * (NQ * 16);
    const int ntv = min(NQ, (N - tok0 + 15) >> 4);
    const int l16 = lane & 15;
    const int tk_loc = lane >> 1, d_half = (lane & 1) * 8;
#if defined(__GFX12__)
    const int boff = (lane >> 4) * 32;
#else
    const int boff = 0;
#endif
    const int8_t* bp[NQ];
    const float* xsr[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        int tk = tok0 + 16 * q + l16;
        tk = tk < N ? tk : N - 1;
        bp[q] = trot_i8 + static_cast<size_t>(tk) * 256 + boff;
        xsr[q] = trot_xs + static_cast<size_t>(tk) * 4;
    }
    float x_reg[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int j = 0; j < 8; ++j) x_reg[q][j] = 0.0f;

    for (int c = 0; c < 4; ++c) {
        const int r_a = c * D + d0 + l16;
        const int8_t* ap = qp + static_cast<size_t>(r_a) * 256 + boff;
        const float* ep_r = ep + static_cast<size_t>(r_a) * 4;
        float utot[NQ][8];
#pragma unroll
        for (int q = 0; q < NQ; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) utot[q][i] = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 va[kHcDirNV];
#pragma unroll
            for (int v = 0; v < kHcDirNV; ++v) va[v] = *reinterpret_cast<const uint4*>(ap + g * 64 + v * 16);
            const float eown = ep_r[g];
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = __shfl(eown, dk::wmma_row_of(i, lane));
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q < ntv) {
                    const float is = xsr[q][g];
                    uint4 vb[kHcDirNV];
                    const int8_t* p = bp[q] + g * 64;
#pragma unroll
                    for (int v = 0; v < kHcDirNV; ++v) vb[v] = *reinterpret_cast<const uint4*>(p + v * 16);
                    hc_iacc_t cg = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int j = 0; j < 4; ++j) cg = hc_wmma_iu8(hc_dir_frag(va, j), hc_dir_frag(vb, j), cg);
#pragma unroll
                    for (int i = 0; i < 8; ++i) utot[q][i] += (eff[i] * is) * static_cast<float>(cg[i]);
                }
            }
        }
        const float4* nwp = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(c) * D + d0 + d_half);
        const float4 nw0 = nwp[0], nw1 = nwp[1];
        const float nw[8] = {1.0f + nw0.x, 1.0f + nw0.y, 1.0f + nw0.z, 1.0f + nw0.w, 1.0f + nw1.x, 1.0f + nw1.y, 1.0f + nw1.z, 1.0f + nw1.w};
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (q < ntv) {
#pragma unroll
                for (int i = 0; i < 8; ++i) u_sh[warp][l16][dk::wmma_row_of(i, lane)] = utot[q][i];
            }
            __builtin_amdgcn_wave_barrier();
            const int tk = tok0 + 16 * q + tk_loc;
            if (q < ntv && tk < N) {
                const float rs = rstd[static_cast<size_t>(tk) * 4 + c];
                const float4* hp = reinterpret_cast<const float4*>(h + (static_cast<size_t>(tk) * 4 + c) * D + d0 + d_half);
                const float4 h0 = hp[0], h1 = hp[1];
                const float hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float uv = u_sh[warp][tk_loc][d_half + j];
                    x_reg[q][j] += sigmoidf_(uv) * (hv[j] * rs * nw[j]);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = tok0 + 16 * q + tk_loc;
        if (q < ntv && tk < N) {
            float4* xp = reinterpret_cast<float4*>(x_out + static_cast<size_t>(tk) * D + d0 + d_half);
            xp[0] = make_float4(x_reg[q][0] * 0.25f, x_reg[q][1] * 0.25f, x_reg[q][2] * 0.25f, x_reg[q][3] * 0.25f);
            xp[1] = make_float4(x_reg[q][4] * 0.25f, x_reg[q][5] * 0.25f, x_reg[q][6] * 0.25f, x_reg[q][7] * 0.25f);
        }
    }
#endif
}
#endif  // STRATA_USE_HIP

// ---- STRATA_HALO_Q4 Stage 3 (FAST only): Barrier-free WPR=1 (K <= 2048) Q8_1 + v_dot4 dense S8_K GEMVs & fused SwiGLU
strata::ling32::gpu::Q8Blk* g_halo_q8_buf = nullptr;
int g_halo_q8_cap = 0;

template <int WPR, int NT, int RB>
__global__ void __launch_bounds__(128) k_s8f_q8_halo(const uint8_t* __restrict__ W, int rows, int K, const strata::ling32::gpu::Q8Blk* __restrict__ xq, int nv,
                                                     float* __restrict__ out, int out_stride) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp % WPR;
    const int row0 = (blockIdx.x * RPB + row_in_block) * RB;
    const int nsb = K >> 8, ngr = K >> 6;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    if (row0 < rows) {
#pragma unroll 4
        for (int sb = part; sb < nsb; sb += WPR) {
            uint32_t ww[RB][2];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                const uint8_t* sbp = W + (static_cast<size_t>(rr) * nsb + sb) * 262;
                const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
                eff[r] = Dh * div255_hc(sbp[2 + g]);
                const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
                if (a & 2) {
                    const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
                    ww[r][0] = __funnelshift_r(w0, w1, 16);
                    ww[r][1] = __funnelshift_r(w1, w2, 16);
                } else {
                    ww[r][0] = wp[0];
                    ww[r][1] = wp[1];
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (NT > 4 && t >= nv) break;
                const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
                const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
                const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
#pragma unroll
                for (int r = 0; r < RB; ++r) {
                    int isum = hc_dp4a(static_cast<int>(ww[r][0]), x0, 0);
                    isum = hc_dp4a(static_cast<int>(ww[r][1]), x1, isum);
                    acc[r][t] = fmaf(eff[r] * xb.d, static_cast<float>(isum), acc[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (NT > 4 && t >= nv) break;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) acc[r][t] += __shfl_xor_sync(0xFFFFFFFFu, acc[r][t], off);
        }
    if constexpr (WPR == 1) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t)
                        if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row0 + r] = acc[r][t];
        }
    } else {
        __shared__ float part_sum[4][RB][NT];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (lane == 0 && (NT <= 4 || t < nv)) part_sum[warp][r][t] = acc[r][t];
        __syncthreads();
        if (lane == 0 && part == 0 && row0 < rows) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (NT > 4 && t >= nv) break;
                        float v = part_sum[warp][r][t];
#pragma unroll
                        for (int p = 1; p < WPR; ++p) v += part_sum[warp + p][r][t];
                        out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
                    }
        }
    }
}

template <int NT>
void launch_s8f_q8(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* xq, int nv, float* out, int out_stride, cudaStream_t s) {
    const int nsb = K >> 8;
    constexpr int RB = (NT == 1) ? 1 : 2;
    if (nsb >= 32) {
        k_s8f_q8_halo<4, NT, RB><<<(rows + RB - 1) / RB, 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    } else if (nsb >= 16) {
        k_s8f_q8_halo<2, NT, RB><<<(rows + 2 * RB - 1) / (2 * RB), 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    } else {
        // K <= 2048 (nsb <= 8): WPR = 1 -> ZERO __syncthreads(), ZERO LDS!
        k_s8f_q8_halo<1, NT, RB><<<(rows + 4 * RB - 1) / (4 * RB), 128, 0, s>>>(W, rows, K, xq, nv, out, out_stride);
    }
}

template <int NT>
__global__ void __launch_bounds__(128) k_gemv2_swiglu_s8_q8(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, int rows, int K,
                                                            const strata::ling32::gpu::Q8Blk* __restrict__ xq, int nv, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const int nsb = K >> 8, ngr = K >> 6;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, l8 = (lane & 7) * 8;
    const uint8_t* wg_r = Wg + static_cast<size_t>(row) * nsb * 262;
    const uint8_t* wu_r = Wu + static_cast<size_t>(row) * nsb * 262;
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t wwg[2], wwu[2];
        float effg, effu;
        ld_s8f(wg_r + static_cast<size_t>(sb) * 262, g, idx0, wwg, effg);
        ld_s8f(wu_r + static_cast<size_t>(sb) * 262, g, idx0, wwu, effu);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (NT > 4 && t >= nv) break;
            const strata::ling32::gpu::Q8Blk& xb = xq[static_cast<size_t>(t) * ngr + sb * 4 + g];
            const int x0 = *reinterpret_cast<const int*>(xb.qs + l8);
            const int x1 = *reinterpret_cast<const int*>(xb.qs + l8 + 4);
            int ig = hc_dp4a(static_cast<int>(wwg[0]), x0, 0);
            ig = hc_dp4a(static_cast<int>(wwg[1]), x1, ig);
            int iu = hc_dp4a(static_cast<int>(wwu[0]), x0, 0);
            iu = hc_dp4a(static_cast<int>(wwu[1]), x1, iu);
            ag[t] = fmaf(effg * xb.d, static_cast<float>(ig), ag[t]);
            au[t] = fmaf(effu * xb.d, static_cast<float>(iu), au[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (NT > 4 && t >= nv) break;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            ag[t] += __shfl_xor_sync(0xFFFFFFFFu, ag[t], off);
            au[t] += __shfl_xor_sync(0xFFFFFFFFu, au[t], off);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (NT <= 4 || t < nv) out[static_cast<size_t>(t) * out_stride + row] = siluf_(ag[t]) * au[t];
    }
}

}  // namespace

void hc_read_fused_fn_halo(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                      float* t, float* raw, float* x, cudaStream_t s) {
    using Fn = void (*)(const uint8_t*, int, const uint8_t*, int, int, const float*, float*, float*, cudaStream_t);
    static constexpr Fn kSplit[9] = {nullptr,          run_split2f_halo_n<1>, run_split2f_halo_n<2>, run_split2f_halo_n<3>, run_split2f_halo_n<4>,
                                     run_split2f_halo_n<5>, run_split2f_halo_n<6>, run_split2f_halo_n<7>, run_split2f_halo_n<8>};
    if (N < 1) return;
    if (N > 64) N = 64;
    k_hc_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    if (N <= 8) kSplit[N](w_down, rank, w_inj, hc, hc * D, rot, t, raw, s);
    else k_s8_split2f_tile16<<<dim3(rank + (w_inj ? hc : 0), (N + 15) / 16), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, hc, hc * D, N, rot, t, raw);
    launch_hc_up_mfn(t, w_up, hn, hc, D, N, 1.0f / static_cast<float>(hc), x, s);
}

void hc_read_fused_fn_q8(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                         float* t, float* raw, float* x, cudaStream_t s) {
    using FnQ8 = void (*)(const uint8_t*, int, const uint8_t*, int, int, const strata::ling32::gpu::Q8Blk*, float*, float*, cudaStream_t);
    static constexpr FnQ8 kSplitQ8[9] = {nullptr,             run_split2f_q8_n<1>, run_split2f_q8_n<2>, run_split2f_q8_n<3>, run_split2f_q8_n<4>,
                                         run_split2f_q8_n<5>, run_split2f_q8_n<6>, run_split2f_q8_n<7>, run_split2f_q8_n<8>};
    if (N < 1) return;
    if (N > 64) N = 64;
    auto* xq = reinterpret_cast<strata::ling32::gpu::Q8Blk*>(rot);
    k_hc_norm_rot_q8<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, xq);
    if (N <= 8) kSplitQ8[N](w_down, rank, w_inj, hc, hc * D, xq, t, raw, s);
    else k_s8_split2f_q8_tile16<<<dim3(rank + (w_inj ? hc : 0), (N + 15) / 16), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, hc, hc * D, N, xq, t, raw);
    launch_hc_up_mfn(t, w_up, hn, hc, D, N, 1.0f / static_cast<float>(hc), x, s);
}

bool hc_read_prefill_halo(float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* rot_scratch,
                          float* u_scratch, float* t, float* trot_scratch, float* raw, float* x, cudaStream_t s,
                          const int8_t* down_qp, const float* down_ep,
                          const int8_t* up_qp, const float* up_ep,
                          const int8_t* inj_qp, const float* inj_ep,
                          const float* prev_y, const float* prev_raw) {
#if defined(STRATA_USE_HIP)
    if (hc != 4 || D != 2048 || rank != 256 || N < 128 || !w_down || !w_up || !rot_scratch || !u_scratch || !trot_scratch) return false;
    auto al256 = [](size_t v) { return (v + 255) & ~size_t(255); };
    uint8_t* rb = reinterpret_cast<uint8_t*>(rot_scratch);
    const size_t n = static_cast<size_t>(N);
    int8_t* rot_i8 = reinterpret_cast<int8_t*>(rb);
    size_t roff = al256(n * 8192);
    float* rot_xs = reinterpret_cast<float*>(rb + roff);
    roff += al256(n * 128 * sizeof(float));
    float* rstd = reinterpret_cast<float*>(rb + roff);
    roff += al256(n * 4 * sizeof(float));
    float* inj_part = reinterpret_cast<float*>(rb + roff);

    uint8_t* ub = reinterpret_cast<uint8_t*>(u_scratch);
    int8_t* wq = reinterpret_cast<int8_t*>(ub);
    float* we = reinterpret_cast<float*>(ub + 2097152);          // 256 * 8192 = 8192 * 256 = 2 MiB
    float* split_part = reinterpret_cast<float*>(ub + 2228224);  // + 128 KiB scales

    uint8_t* tb = reinterpret_cast<uint8_t*>(trot_scratch);
    int8_t* trot_i8 = reinterpret_cast<int8_t*>(tb);
    float* trot_xs = reinterpret_cast<float*>(tb + al256(n * 256));

    // Pass 1: optional prev hc_inject + h -> rstd + rot_i8 + rot_xs + inject (single float4 read of I.h, zero I.hn / FP32 I.rot write)
    k_hc_norm_rot_i8_inj_pf<<<dim3(4, N), 256, 0, s>>>(h, norm_w, w_inj, inj_qp, inj_ep, prev_y, prev_raw, hc, D, eps, rot_i8, rot_xs, rstd, w_inj ? inj_part : nullptr);
    if (w_inj) k_hc_inj_sum_pf<<<(N * 4 + 255) / 256, 256, 0, s>>>(inj_part, N, raw);

    // Pass 2: hc_down [256, 8192] 1-slice INT8 WMMA directly from rot_i8 (reuses packed qp/ep when available)
    const int8_t* dn_q = down_qp;
    const float* dn_e = down_ep;
    if (!dn_q || !dn_e) {
        const int nsb_dn = 8192 >> 8;
        k_hc_dec_s8f_q<<<static_cast<unsigned>((static_cast<size_t>(rank) * nsb_dn * 32 + 255) / 256), 256, 0, s>>>(w_down, rank, nsb_dn, wq, we);
        dn_q = wq; dn_e = we;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    static int hc_mp[64] = {};
    if (dev >= 0 && dev < 64 && hc_mp[dev] == 0) {
        cudaDeviceProp dp{};
        hc_mp[dev] = (cudaGetDeviceProperties(&dp, dev) == cudaSuccess && dp.multiProcessorCount > 0) ? dp.multiProcessorCount : 64;
    }
    const int mps = (dev >= 0 && dev < 64) ? hc_mp[dev] : 64;
    const int gy = (N + 63) / 64;
    const int nz = (gy * 2 < std::min(128, std::max(32, mps * 2))) ? 2 : 1;
    if (nz > 1) {
        const size_t zstride = n * static_cast<size_t>(rank);
        k_hc_down_wmma_pf<4><<<dim3(2, gy, nz), 128, 0, s>>>(dn_q, dn_e, rank, 8192, N, rot_i8, rot_xs, split_part, rank, zstride);
        k_hc_sum_z_pf<<<static_cast<unsigned>((zstride + 255) / 256), 256, 0, s>>>(split_part, nz, zstride, N, rank, t);
    } else {
        k_hc_down_wmma_pf<4><<<dim3(2, gy, 1), 128, 0, s>>>(dn_q, dn_e, rank, 8192, N, rot_i8, rot_xs, t, rank, 0);
    }

    // Pass 3: silu(t / 4) + fwht128 + 1-slice int8 quant -> trot_i8 [N, 256]
    k_hc_down_act_rot_i8_pf<<<N, 64, 0, s>>>(t, 0.25f, trot_i8, trot_xs);

    // Pass 4: hc_up [8192, 256] 1-slice INT8 WMMA fused with sigmoid * h * rstd * (1 + norm_w) + branch mean -> x [N, 2048]
    const int8_t* up_q = up_qp;
    const float* up_e = up_ep;
    if (!up_q || !up_e) {
        k_hc_dec_s8f_q<<<static_cast<unsigned>((static_cast<size_t>(hc * D) * 32 + 255) / 256), 256, 0, s>>>(w_up, hc * D, 1, wq, we);
        up_q = wq; up_e = we;
    }
    k_hc_up_mix_wmma_pf<4><<<dim3(D / 64, gy), 128, 0, s>>>(up_q, up_e, trot_i8, trot_xs, h, norm_w, rstd, D, N, x);
    return true;
#else
    (void)h; (void)norm_w; (void)w_down; (void)w_up; (void)w_inj; (void)hc; (void)D; (void)rank; (void)eps; (void)N;
    (void)rot_scratch; (void)u_scratch; (void)t; (void)trot_scratch; (void)raw; (void)x; (void)s;
    (void)down_qp; (void)down_ep; (void)up_qp; (void)up_ep; (void)inj_qp; (void)inj_ep; (void)prev_y; (void)prev_raw;
    return false;
#endif
}

void halo_dense_q8_init(int max_n, int max_k) {
    const int need = max_n * (max_k >> 6);
    if (g_halo_q8_buf && g_halo_q8_cap >= need) return;
    halo_dense_q8_free();
    if (need <= 0) return;
    if (cudaMalloc(reinterpret_cast<void**>(&g_halo_q8_buf), static_cast<size_t>(need) * sizeof(strata::ling32::gpu::Q8Blk)) == cudaSuccess) {
        g_halo_q8_cap = need;
    } else {
        g_halo_q8_buf = nullptr;
        g_halo_q8_cap = 0;
        (void)cudaGetLastError();
    }
}

void halo_dense_q8_free() {
    if (g_halo_q8_buf) {
        cudaFree(g_halo_q8_buf);
        g_halo_q8_buf = nullptr;
    }
    g_halo_q8_cap = 0;
}

bool halo_dense_q8_ready() { return g_halo_q8_buf != nullptr && g_halo_q8_cap > 0; }
strata::ling32::gpu::Q8Blk* halo_dense_q8_buf() { return g_halo_q8_buf; }

void gemv_s8f_q8_pre_halo(const uint8_t* W, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    switch (N) {
        case 1: launch_s8f_q8<1>(W, rows, K, q8x, 1, out, out_stride, s); break;
        case 2: launch_s8f_q8<2>(W, rows, K, q8x, 2, out, out_stride, s); break;
        case 3: launch_s8f_q8<3>(W, rows, K, q8x, 3, out, out_stride, s); break;
        case 4: launch_s8f_q8<4>(W, rows, K, q8x, 4, out, out_stride, s); break;
        default:
            if (N <= 8) launch_s8f_q8<8>(W, rows, K, q8x, N, out, out_stride, s);
            else launch_s8f_q8<16>(W, rows, K, q8x, N, out, out_stride, s);
            break;
    }
}

void gemv_s8f_q8_halo(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (!g_halo_q8_buf || N < 1 || N > 16 || N * (K >> 6) > g_halo_q8_cap) {
        gemv_s8f(W, rows, K, x, N, out, out_stride, s);
        return;
    }
    strata::ling32::gpu::quant_q8(x, g_halo_q8_buf, N, K, false, s);
    gemv_s8f_q8_pre_halo(W, rows, K, g_halo_q8_buf, N, out, out_stride, s);
}

void gemv2_swiglu_s8_q8_halo(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const strata::ling32::gpu::Q8Blk* q8x, int N, float* out, int out_stride, cudaStream_t s) {
    const unsigned grid = static_cast<unsigned>((rows + 3) / 4);
    switch (N) {
        case 1: k_gemv2_swiglu_s8_q8<1><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 1, out, out_stride); break;
        case 2: k_gemv2_swiglu_s8_q8<2><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 2, out, out_stride); break;
        case 3: k_gemv2_swiglu_s8_q8<3><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 3, out, out_stride); break;
        case 4: k_gemv2_swiglu_s8_q8<4><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, 4, out, out_stride); break;
        default:
            if (N <= 8) k_gemv2_swiglu_s8_q8<8><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, N, out, out_stride);
            else if (N <= 12) k_gemv2_swiglu_s8_q8<12><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, N, out, out_stride);
            else k_gemv2_swiglu_s8_q8<16><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, q8x, N, out, out_stride);
            break;
    }
}


namespace {

template <int NT>
__global__ void __launch_bounds__(128) k_s8_split2f_n(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int rows_b, int K,
                                                      const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
    }
}

template <int NT>
__global__ void __launch_bounds__(256) k_hc_up_mix_fn(const float* __restrict__ t_all, const uint8_t* __restrict__ wu, const float* __restrict__ hn_all, int hc, int D,
                                                      float inv_hc, float* __restrict__ x_all) {
    __shared__ float trot[NT][256];
    __shared__ float part[NT][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            const float* t = t_all + static_cast<size_t>(tk) * 256;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = siluf_(t[warp * 128 + lane * 4 + i] * inv_hc);
            dk::fwht128_warp(v, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) trot[tk][warp * 128 + lane * 4 + i] = v[i];
        }
    }
    __syncthreads();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t ww[2];
    float eff;
    ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, ww, eff);
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[tk][idx0 + j];
        float acc = eff * s;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) part[tk][warp] = sigmoidf_(acc) * hn_all[static_cast<size_t>(tk) * hc * D + static_cast<size_t>(c) * D + d];
    }
    __syncthreads();
    if (threadIdx.x < 2 * NT) {
        const int tk = threadIdx.x >> 1, dd = blockIdx.x * 2 + (threadIdx.x & 1);
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][(threadIdx.x & 1) * 4 + cc];
        x_all[static_cast<size_t>(tk) * D + dd] = sum / static_cast<float>(hc);
    }
}

template <int NT>
void run_hc_fn(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, float* hn, float* rot, float* t, float* raw,
               float* x, cudaStream_t s) {
    k_hc_norm_rot<<<dim3(hc, NT), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    k_s8_split2f_n<NT><<<rank + (w_inj ? hc : 0), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, hc, K, rot, t, raw);
    k_hc_up_mix_fn<NT><<<D / 2, 256, 0, s>>>(t, w_up, hn, hc, D, 1.0f / static_cast<float>(hc), x);
}

}  // namespace

void hc_read_fused_fn(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot, float* t,
                      float* raw, float* x, cudaStream_t s) {
    if (N <= 1) { hc_read_fused_f(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); return; }
    switch (N) {
        case 2: run_hc_fn<2>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 3: run_hc_fn<3>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 4: run_hc_fn<4>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 5: run_hc_fn<5>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 6: run_hc_fn<6>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 7: run_hc_fn<7>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 8: run_hc_fn<8>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 9: run_hc_fn<9>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 10: run_hc_fn<10>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 11: run_hc_fn<11>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 12: run_hc_fn<12>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 13: run_hc_fn<13>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 14: run_hc_fn<14>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        case 15: run_hc_fn<15>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
        default: run_hc_fn<16>(h, norm_w, w_down, w_up, w_inj, hc, D, rank, eps, hn, rot, t, raw, x, s); break;
    }
}

namespace {

// Bit-exact fused hc_down_act + fwht128 for rank == 256 (grid = N, block = 64 = 2 warps x 128).
template <bool OUT_F16>
__global__ void __launch_bounds__(64)
k_bw_hc_down_act_rot(const float* __restrict__ t_all, int N, float inv_hc, float* __restrict__ trot_f32, void* __restrict__ trot_f16) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float* t = t_all + static_cast<size_t>(tok) * 256 + warp * 128;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = siluf_(t[lane * 4 + i] * inv_hc);
    dk::fwht128_warp(v, lane);
    if constexpr (!OUT_F16) {
        float* dst = trot_f32 + static_cast<size_t>(tok) * 256 + warp * 128;
        *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    } else {
#if !defined(STRATA_USE_HIP)
        __half2* dst = reinterpret_cast<__half2*>(trot_f16) + static_cast<size_t>(tok) * 128 + warp * 64 + lane * 2;
        dst[0] = __floats2half2_rn(v[0], v[1]);
        dst[1] = __floats2half2_rn(v[2], v[3]);
#else
        (void)trot_f16;
#endif
    }
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ int hc_swiz8(int row, int col8) {
    return (col8 ^ (row & 7)) * 8;
}

__device__ __forceinline__ void hc_ldsm_x4(uint32_t (&r)[4], const void* smem) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))));
#else
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

__device__ __forceinline__ void hc_mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// Stage 7 FAST prefill: 1 CTA per token (grid = N, block = 256, 32 KiB SMEM -> 3 CTAs/SM on sm_120).
// Reads h[tok][0..8191] ONCE, writes rstd[tok][0..3], writes rot_f16[tok][0..8191] (__half),
// and computes raw[tok][0..3] = inject[4 x 8192] @ rot[tok] directly from SMEM (0 extra rot reads!).
template <bool HAS_INJ, bool PACKED_INJ>
__global__ void __launch_bounds__(256)
k_bw_hc_norm_rot_inj_f16(const float* __restrict__ h, const float* __restrict__ norm_w,
                         const int8_t* __restrict__ q_inj, const float* __restrict__ e_inj,
                         const uint8_t* __restrict__ w_inj,
                         float eps, int N,
                         float* __restrict__ rstd_out, __half* __restrict__ rot_f16_out, float* __restrict__ raw_out) {
    constexpr int D = 2048;
    constexpr int HD = 8192;
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N) return;

    __shared__ __align__(16) float s_rot[HD];
    __shared__ float s_ss[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = warp >> 1;      // branch 0..3 (2 warps = 64 threads per branch)
    const int subw = warp & 1;
    const int ltid = subw * 32 + lane;  // 0..63 within branch

    const float4* h4 = reinterpret_cast<const float4*>(h + (static_cast<size_t>(tok) * 4 + c) * D);
    const float4* w4 = reinterpret_cast<const float4*>(norm_w + static_cast<size_t>(c) * D);
    float4 hv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 v = h4[i * 64 + ltid];
        hv[i] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    if (lane == 0) s_ss[warp] = ss;
    __syncthreads();

    const float tot = s_ss[c * 2] + s_ss[c * 2 + 1];
    const float r = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);
    if (ltid == 0) rstd_out[static_cast<size_t>(tok) * 4 + c] = r;

    float4* s4 = reinterpret_cast<float4*>(s_rot + c * D);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 nw = __ldg(w4 + i * 64 + ltid);
        s4[i * 64 + ltid] = make_float4(hv[i].x * r * (1.0f + nw.x), hv[i].y * r * (1.0f + nw.y),
                                        hv[i].z * r * (1.0f + nw.z), hv[i].w * r * (1.0f + nw.w));
    }
    __syncthreads();

    // Rotate 64 slices of 128 across 8 warps (8 slices per warp), write back to s_rot AND rot_f16_out
    __half2* out_h2 = reinterpret_cast<__half2*>(rot_f16_out + static_cast<size_t>(tok) * HD);
    for (int sl = warp; sl < 64; sl += 8) {
        const float4 v4 = *reinterpret_cast<const float4*>(s_rot + sl * 128 + lane * 4);
        float v[4] = {v4.x, v4.y, v4.z, v4.w};
        dk::fwht128_warp(v, lane);
        if constexpr (HAS_INJ) {
            *reinterpret_cast<float4*>(s_rot + sl * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
        }
        out_h2[sl * 64 + lane * 2 + 0] = __floats2half2_rn(v[0], v[1]);
        out_h2[sl * 64 + lane * 2 + 1] = __floats2half2_rn(v[2], v[3]);
    }

    if constexpr (HAS_INJ) {
        __syncthreads();
        // 4 inject rows across 8 warps = 2 warps per inject row (c = row 0..3, subw = 0..1)
        const int g = lane >> 3;
        const int idx0 = g * 64 + (lane & 7) * 8;
        float acc = 0.0f;
        if constexpr (PACKED_INJ) {
            const int8_t* qr = q_inj + static_cast<size_t>(c) * HD;
            const float* er = e_inj + static_cast<size_t>(c) * (HD >> 6);
#pragma unroll 4
            for (int sb = subw; sb < 32; sb += 2) {
                const float eff = __ldg(er + sb * 4 + g);
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
                const uint32_t ww[2] = {w.x, w.y};
                const float4 xa = *reinterpret_cast<const float4*>(s_rot + sb * 256 + idx0);
                const float4 xb = *reinterpret_cast<const float4*>(s_rot + sb * 256 + idx0 + 4);
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc += eff * s;
            }
        } else {
            const uint8_t* wr = w_inj + static_cast<size_t>(c) * 32 * 262;
#pragma unroll 4
            for (int sb = subw; sb < 32; sb += 2) {
                uint32_t ww[2];
                float eff;
                ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
                const float4 xa = *reinterpret_cast<const float4*>(s_rot + sb * 256 + idx0);
                const float4 xb = *reinterpret_cast<const float4*>(s_rot + sb * 256 + idx0 + 4);
                const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc += eff * s;
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) s_ss[warp] = acc;
        __syncthreads();
        if (ltid == 0) raw_out[static_cast<size_t>(tok) * 4 + c] = s_ss[c * 2] + s_ss[c * 2 + 1];
    }
}

// Stage 7 FAST prefill: sm_120 FP16 Tensor-Core fused up[8192 x 256] @ trot_f16[N x 256] + sigmoid * h * rstd * (1+norm_w) -> mean(c=0..3) -> x[N][2048].
// Zero u[N][8192] & zero hn[N][8192] HBM traffic! 48.0 KiB XOR-swizzled SMEM -> 2 CTAs/SM, 0 bank conflicts.
// Grid: (D / 32 = 64, ceil(N / 64)), Block: 128 (4 warps; warp w owns 16 tokens x 32 d-cols).
template <bool PACKED_UP>
__global__ void __launch_bounds__(128)
k_bw_hc_up_mix_tc_f16(const __half* __restrict__ trot_f16,
                      const int8_t* __restrict__ q_up, const float* __restrict__ e_up,
                      const uint8_t* __restrict__ w_up,
                      const float* __restrict__ h, const float* __restrict__ norm_w,
                      const float* __restrict__ rstd, int N, float* __restrict__ x_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    return;
#else
    constexpr int D = 2048;
    __shared__ __align__(16) __half s_trot[64][256];   // 32,768 B
    __shared__ __align__(16) __half s_up[32][256];     // 16,384 B -> total 49,152 B = exact 48 KiB (2 CTAs/SM!)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = static_cast<int>(blockIdx.x) * 32;
    const int tok0 = static_cast<int>(blockIdx.y) * 64;

    // 1. Load 64 tokens x 256 halfs of trot_f16 into XOR-swizzled s_trot (128 threads x 16 x uint4)
#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int ch = it * 128 + tid;
        const int r = ch >> 5;
        const int col8 = ch & 31;
        const uint4 v = (tok0 + r < N) ? *reinterpret_cast<const uint4*>(trot_f16 + static_cast<size_t>(tok0 + r) * 256 + col8 * 8) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_trot[r][hc_swiz8(r, col8)]) = v;
    }

    float xacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) xacc[nt][0] = xacc[nt][1] = xacc[nt][2] = xacc[nt][3] = 0.0f;

    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int tA = tok0 + warp * 16 + gq;
    const int tB = tA + 8;
    const int r_a = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_koff = lane >> 4;
    const int b_koff = (lane >> 3) & 1;

    for (int c = 0; c < 4; ++c) {
        // 2. Dequant 32 rows of up (branch c, d0..d0+31, K=256 = 1 S8_K superblock) into XOR-swizzled s_up (128 threads x 8 x uint4)
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int ch = it * 128 + tid;
            const int r = ch >> 5;       // 0..31
            const int col8 = ch & 31;    // 0..31
            const int g = col8 >> 3;     // 0..3
            const int idx0 = col8 * 8;
            const int src_row = c * D + d0 + r;
            uint32_t ww[2];
            float eff;
            if constexpr (PACKED_UP) {
                eff = __ldg(e_up + static_cast<size_t>(src_row) * 4 + g);
                const uint2 w = __ldg(reinterpret_cast<const uint2*>(q_up + static_cast<size_t>(src_row) * 256 + idx0));
                ww[0] = w.x; ww[1] = w.y;
            } else {
                ld_s8f(w_up + static_cast<size_t>(src_row) * 262, g, idx0, ww, eff);
            }
            const __half2 h0 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(ww[0] & 0xFFu)) * eff,
                                                 static_cast<float>(static_cast<int8_t>((ww[0] >> 8) & 0xFFu)) * eff);
            const __half2 h1 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((ww[0] >> 16) & 0xFFu)) * eff,
                                                 static_cast<float>(static_cast<int8_t>((ww[0] >> 24) & 0xFFu)) * eff);
            const __half2 h2 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>(ww[1] & 0xFFu)) * eff,
                                                 static_cast<float>(static_cast<int8_t>((ww[1] >> 8) & 0xFFu)) * eff);
            const __half2 h3 = __floats2half2_rn(static_cast<float>(static_cast<int8_t>((ww[1] >> 16) & 0xFFu)) * eff,
                                                 static_cast<float>(static_cast<int8_t>((ww[1] >> 24) & 0xFFu)) * eff);
            *reinterpret_cast<uint4*>(&s_up[r][hc_swiz8(r, col8)]) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        }
        __syncthreads();

        // 3. 16 k-steps of m16n8k16 FP16 Tensor Core MMA -> u[4][4] (16 tokens x 32 cols per warp!)
        float u[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) u[nt][0] = u[nt][1] = u[nt][2] = u[nt][3] = 0.0f;

#pragma unroll
        for (int k8 = 0; k8 < 32; k8 += 2) {
            uint32_t a[4], b0[4], b1[4];
            hc_ldsm_x4(a, &s_trot[r_a][hc_swiz8(r_a, k8 + a_koff)]);
            const int rb0 = (lane & 7) + (lane >> 4) * 8;
            const int rb1 = 16 + rb0;
            hc_ldsm_x4(b0, &s_up[rb0][hc_swiz8(rb0, k8 + b_koff)]);
            hc_ldsm_x4(b1, &s_up[rb1][hc_swiz8(rb1, k8 + b_koff)]);
            hc_mma_f16(u[0], a, b0[0], b0[1]);
            hc_mma_f16(u[1], a, b0[2], b0[3]);
            hc_mma_f16(u[2], a, b1[0], b1[1]);
            hc_mma_f16(u[3], a, b1[2], b1[3]);
        }

        // 4. Fused in-register epilogue: xacc += sigmoid(u) * h * rstd * (1 + norm_w)
        const float rA = (tA < N) ? __ldg(rstd + static_cast<size_t>(tA) * 4 + c) : 0.0f;
        const float rB = (tB < N) ? __ldg(rstd + static_cast<size_t>(tB) * 4 + c) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int dA = d0 + nt * 8 + 2 * tq;
            const float2 nw2 = __ldg(reinterpret_cast<const float2*>(norm_w + static_cast<size_t>(c) * D + dA));
            if (tA < N) {
                const float2 h2 = __ldg(reinterpret_cast<const float2*>(h + (static_cast<size_t>(tA) * 4 + c) * D + dA));
                xacc[nt][0] = fmaf(sigmoidf_(u[nt][0]), h2.x * rA * (1.0f + nw2.x), xacc[nt][0]);
                xacc[nt][1] = fmaf(sigmoidf_(u[nt][1]), h2.y * rA * (1.0f + nw2.y), xacc[nt][1]);
            }
            if (tB < N) {
                const float2 h2 = __ldg(reinterpret_cast<const float2*>(h + (static_cast<size_t>(tB) * 4 + c) * D + dA));
                xacc[nt][2] = fmaf(sigmoidf_(u[nt][2]), h2.x * rB * (1.0f + nw2.x), xacc[nt][2]);
                xacc[nt][3] = fmaf(sigmoidf_(u[nt][3]), h2.y * rB * (1.0f + nw2.y), xacc[nt][3]);
            }
        }
        if (c < 3) __syncthreads();
    }

    // 5. Write x_out[t, d] = xacc * 0.25f (coalesced float2!)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dA = d0 + nt * 8 + 2 * tq;
        if (tA < N) {
            *reinterpret_cast<float2*>(x_out + static_cast<size_t>(tA) * D + dA) = make_float2(xacc[nt][0] * 0.25f, xacc[nt][1] * 0.25f);
        }
        if (tB < N) {
            *reinterpret_cast<float2*>(x_out + static_cast<size_t>(tB) * D + dA) = make_float2(xacc[nt][2] * 0.25f, xacc[nt][3] * 0.25f);
        }
    }
#endif
}
#endif

}  // namespace

void hc_norm_rot_prefill(const float* h, const float* norm_w, int hc, int D, float eps, int N, float* hn, float* rot, cudaStream_t s) {
    if (N <= 0) return;
    k_hc_norm_rot<<<dim3(static_cast<unsigned>(hc), static_cast<unsigned>(N)), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
}

void hc_down_act_rot_prefill(const float* t, int N, int rank, int hc, float* trot_f32, void* trot_f16, cudaStream_t s) {
    if (N <= 0 || rank != 256) return;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (trot_f16) {
        k_bw_hc_down_act_rot<true><<<static_cast<unsigned>(N), 64, 0, s>>>(t, N, inv_hc, nullptr, trot_f16);
    } else {
        k_bw_hc_down_act_rot<false><<<static_cast<unsigned>(N), 64, 0, s>>>(t, N, inv_hc, trot_f32, nullptr);
    }
}

void hc_prefill_norm_rot_inj_f16(const float* h, const float* norm_w, const int8_t* q_inj, const float* e_inj, const uint8_t* w_inj,
                                 int hc, int D, float eps, int N, float* rstd_out, void* rot_f16_out, float* raw_out, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)h; (void)norm_w; (void)q_inj; (void)e_inj; (void)w_inj; (void)hc; (void)D; (void)eps; (void)N; (void)rstd_out; (void)rot_f16_out; (void)raw_out; (void)s;
#else
    if (N <= 0 || hc != 4 || D != 2048) return;
    __half* rot_h = reinterpret_cast<__half*>(rot_f16_out);
    if (q_inj && e_inj) {
        k_bw_hc_norm_rot_inj_f16<true, true><<<static_cast<unsigned>(N), 256, 0, s>>>(h, norm_w, q_inj, e_inj, w_inj, eps, N, rstd_out, rot_h, raw_out);
    } else if (w_inj) {
        k_bw_hc_norm_rot_inj_f16<true, false><<<static_cast<unsigned>(N), 256, 0, s>>>(h, norm_w, nullptr, nullptr, w_inj, eps, N, rstd_out, rot_h, raw_out);
    } else {
        k_bw_hc_norm_rot_inj_f16<false, false><<<static_cast<unsigned>(N), 256, 0, s>>>(h, norm_w, nullptr, nullptr, nullptr, eps, N, rstd_out, rot_h, raw_out);
    }
#endif
}

void hc_prefill_up_mix_tc_f16(const void* trot_f16, const int8_t* q_up, const float* e_up, const uint8_t* w_up,
                              const float* h, const float* norm_w, const float* rstd, int hc, int D, int N, float* x_out, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void)trot_f16; (void)q_up; (void)e_up; (void)w_up; (void)h; (void)norm_w; (void)rstd; (void)hc; (void)D; (void)N; (void)x_out; (void)s;
#else
    if (N <= 0 || hc != 4 || D != 2048) return;
    const dim3 grid(static_cast<unsigned>(D / 32), static_cast<unsigned>((N + 63) / 64));
    const __half* th = reinterpret_cast<const __half*>(trot_f16);
    if (q_up && e_up) {
        k_bw_hc_up_mix_tc_f16<true><<<grid, 128, 0, s>>>(th, q_up, e_up, w_up, h, norm_w, rstd, N, x_out);
    } else {
        k_bw_hc_up_mix_tc_f16<false><<<grid, 128, 0, s>>>(th, nullptr, nullptr, w_up, h, norm_w, rstd, N, x_out);
    }
#endif
}

void hc_read_fused_f_rdna23(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, int N, float* hn, float* rot,
                            float* t, float* raw, float* x, cudaStream_t s) {
    k_hc_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    switch (N) {
        case 1: run_split2f_rdna23<1>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 2: run_split2f_rdna23<2>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 3: run_split2f_rdna23<3>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 4: run_split2f_rdna23<4>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 5: run_split2f_rdna23<5>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 6: run_split2f_rdna23<6>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 7: run_split2f_rdna23<7>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 8: run_split2f_rdna23<8>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 9: run_split2f_rdna23<9>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 10: run_split2f_rdna23<10>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 11: run_split2f_rdna23<11>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 12: run_split2f_rdna23<12>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 13: run_split2f_rdna23<13>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 14: run_split2f_rdna23<14>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 15: run_split2f_rdna23<15>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        case 16: run_split2f_rdna23<16>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
        default: run_split2f_rdna23<16>(w_down, rank, w_inj, hc, K, rot, t, raw, s); break;
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    switch (N) {
        case 1: k_hc_up_mix_f_m4_n<1><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 2: k_hc_up_mix_f_m4_n<2><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 3: k_hc_up_mix_f_m4_n<3><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 4: k_hc_up_mix_f_m4_n<4><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 5: k_hc_up_mix_f_m4_n<5><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 6: k_hc_up_mix_f_m4_n<6><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 7: k_hc_up_mix_f_m4_n<7><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 8: k_hc_up_mix_f_m4_n<8><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 9: k_hc_up_mix_f_m4_n<9><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 10: k_hc_up_mix_f_m4_n<10><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 11: k_hc_up_mix_f_m4_n<11><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 12: k_hc_up_mix_f_m4_n<12><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 13: k_hc_up_mix_f_m4_n<13><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 14: k_hc_up_mix_f_m4_n<14><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 15: k_hc_up_mix_f_m4_n<15><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        case 16: k_hc_up_mix_f_m4_n<16><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
        default: k_hc_up_mix_f_m4_n<16><<<D / 4, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x); break;
    }
}

}  // namespace strata::q4lite::gpu
