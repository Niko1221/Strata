// src/q4lite/q4_hc.cu - the fused hyper-connection read (Qwen4MoeTextGatedResidual) for 1..4 tokens: 4 launches instead of 9 per sub-layer.
//
//   hc_norm_rot      h -> hn (group RMS, 1 + w) and rot = FWHT-128(hn)                                   (was hc_norm + fwht128)
//   s8_split2        down(rot) and inject(rot): two packed S8_K matrices over the same input, one launch  (was 2 GEMVs)
//   hc_up_mix        t -> silu(t / hc) -> FWHT-128 -> up GEMV -> sigmoid -> mean over the branches of (m * hn) -> x
//                                                                                                        (was hc_down_act + fwht128 + GEMV + hc_mix)
// All arithmetic is float32 with the same operations as the separate kernels; only the summation order of the GEMV differs from Ling's (as gemv_s8_split).
#include "q4_hc.hpp"

#include "ling32_dev.cuh"

#include <cstdint>
#include <cstdlib>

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

// (q4dev: also built for CUDA, used there for N = 1) the same arithmetic as k_hc_up_mix (bit-identical), DPB output positions per block instead of 2: the silu + FWHT of the 256 down outputs is done once per block (it was repeated by every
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
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[idx0 + j];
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
void run_split2(const int8_t* q_down, const float* e_down, int rank, const int8_t* q_inj, const float* e_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    if (q_inj) k_s8_split2<NT><<<rank + hc, 128, 0, s>>>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw);
    else k_s8_split2<NT><<<rank, 128, 0, s>>>(q_down, e_down, rank, q_down, e_down, hc, K, rot, t, raw);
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

}  // namespace

bool hc_fused_ok(int hc, int D, int rank, int K, int N) { return hc == 4 && D == 2048 && rank == 256 && K == hc * D && N >= 1 && N <= 4; }

void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s) {
    k_hc_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    switch (N) {
        case 1: run_split2<1>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 2: run_split2<2>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 3: run_split2<3>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        default: run_split2<4>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
#if defined(STRATA_USE_HIP)
    if (D % 4 == 0) {
        k_hc_up_mix_m<4><<<dim3(D / 4, N), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);   // 4 positions per block: 6.4 us per call against 23.6 us for the 2-position kernel (R9700; 8 positions: 17 us, 16: 7.5 us)
        return;
    }
#endif
    static const int dpb = std::getenv("STRATA_Q4_HC_DPB") ? std::atoi(std::getenv("STRATA_Q4_HC_DPB")) : 8;   // q4dev: decode (N = 1) positions per block, 2 = the old kernel
    if (N == 1 && dpb > 2 && D % dpb == 0) {
        switch (dpb) {
            case 4: k_hc_up_mix_m<4><<<dim3(D / 4, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
            case 8: k_hc_up_mix_m<8><<<dim3(D / 8, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
            case 16: k_hc_up_mix_m<16><<<dim3(D / 16, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
            case 32: k_hc_up_mix_m<32><<<dim3(D / 32, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); return;
            default: break;
        }
    }
    switch (N) {   // CUDA: a window of 2..4 tokens in one block (the up weights are read once for all tokens)
        case 1: k_hc_up_mix<<<dim3(D / 2, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 2: k_hc_up_mix_n<2><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 3: k_hc_up_mix_n<3><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        default: k_hc_up_mix_n<4><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
    }
}

}  // namespace strata::q4lite::gpu
