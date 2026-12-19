// ncx_sm86_trunk.cuh - trunk GEMV for 1..8 rows with dp4a for the Ampere class (nc-sm86 lane). Included by ncx_kernels.cu after k_gemv_q8f.
//
// The float GEMVs (k_gemv_q8f for one row, xprep + k_gemv_q8 for a verify window of 2..8 rows) convert every int8 weight to float
// (quarter-rate I2F on Ampere) and one row costs one FMA per weight per row, so a 4-row verify window is ALU bound (3090: g_in 6.5 ms per
// window against 2.5 ms for one row). This kernel
//   * issues all weight loads of the row first, then prepares the activation rows (bf16 -> [relu^2] -> FWHT128 -> 16-bit quantisation
//     into two int8 planes per 128 block) in shared memory, so the load latency hides the prologue;
//   * dots every weight word with dp4a against each row's two planes (8 dp4a per 16 weights per row, hi * 256 + lo), one int->float
//     convert per 16 weights per row;
//   * is the same code for every row count (MT is only the number of rows a block carries), so a row gives the same bits in a plain
//     step and in a verify window (nc-fastmtp's row-invariance), and ~1e-4 relative to the float kernel.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace sm86q {

template <int KT, int MT, bool ACT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_q8dm(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int M,
                                                   int N, int fwht, float clamp_scale, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512, NCH = K / 128;
    extern __shared__ __align__(16) uint8_t dm_smem[];
    int8_t* xh = reinterpret_cast<int8_t*>(dm_smem);                      // [MT][K]
    int8_t* xl = xh + MT * K;                                             // [MT][K]
    float* xsc = reinterpret_cast<float*>(xl + MT * K);                   // [MT][K/128]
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
            qq[c] = __ldcs(reinterpret_cast<const uint4*>(qr + base));
            e[c] = sr[base >> 6];
        }
    }
    ncpdl::trigger();
    ncpdl::wait();  // PDL: the weight words above are requested before the previous kernel has finished; x below is its output
    for (int it = warp; it < MT * NCH; it += 8) {
        const int m = it / NCH, ch = it % NCH;
        if (m >= M) continue;
        float v[4];
        const __nv_bfloat16* xr = x + (size_t)m * K + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        float s;
        uint32_t wh, wl;
        quant128<true>(v, s, wh, wl);
        *reinterpret_cast<uint32_t*>(xh + m * K + ch * 128 + lane * 4) = wh;
        *reinterpret_cast<uint32_t*>(xl + m * K + ch * 128 + lane * 4) = wl;
        if (lane == 0) xsc[m * NCH + ch] = s;
    }
    __syncthreads();
    if (row >= N) return;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = *reinterpret_cast<const uint4*>(xh + m * K + base);
                const uint4 l4 = *reinterpret_cast<const uint4*>(xl + m * K + base);
                int sh = __dp4a((int)qq[c].x, (int)h4.x, 0), sl = __dp4a((int)qq[c].x, (int)l4.x, 0);
                sh = __dp4a((int)qq[c].y, (int)h4.y, sh); sl = __dp4a((int)qq[c].y, (int)l4.y, sl);
                sh = __dp4a((int)qq[c].z, (int)h4.z, sh); sl = __dp4a((int)qq[c].z, (int)l4.z, sl);
                sh = __dp4a((int)qq[c].w, (int)h4.w, sh); sl = __dp4a((int)qq[c].w, (int)l4.w, sl);
                acc[m] = fmaf(e[c] * xsc[m * NCH + (base >> 7)], (float)(sh * 256 + sl), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) y[(size_t)m * N + row] = cvt_out<OutT>(a);
    }
}

// ---- sp-moe 12-19: windows of 2..8 rows. The fused kernel above makes EVERY block of the GEMV re-quantise all M activation rows (FWHT128 + 16-bit planes: M * K per block,
// N / 8 blocks), so an extra window row cost ~0.45 ms per token more than with the float GEMV (PRO 6000 tprof: T=4 window 8.6 vs 7.3 ms). Here one tiny kernel quantises
// each (row, 128-chunk) ONCE into global scratch and the GEMV reads the planes from L2. Same quantiser, same integer dots, same fmaf order per row: bit-identical to the
// fused kernel for every row count (so plain step == window row still holds). One scratch per registered stream (the routed branch and the mixer run on two streams).
__device__ int8_t g_dm_xh[2][8 * 6144];
__device__ int8_t g_dm_xl[2][8 * 6144];
__device__ float g_dm_xs[2][8 * 48];
static cudaStream_t g_dm_stream[2] = {nullptr, nullptr};
static int8_t* g_dm_hp[2] = {nullptr, nullptr};
static int8_t* g_dm_lp[2] = {nullptr, nullptr};
static float* g_dm_sp[2] = {nullptr, nullptr};
static int g_dm_prep_on = std::getenv("NCX_DM_PREP") ? std::atoi(std::getenv("NCX_DM_PREP")) : 1;
static int dm_slot(cudaStream_t st) {
    if (!g_dm_prep_on) return -1;
    for (int i = 0; i < 2; ++i) if (g_dm_stream[i] == st && g_dm_hp[i]) return i;
    return -1;
}
static void dm_register_stream(int slot, cudaStream_t st) {
    if (slot < 0 || slot > 1 || !st) return;
    if (cudaGetSymbolAddress((void**)&g_dm_hp[slot], g_dm_xh) != cudaSuccess) { g_dm_hp[slot] = nullptr; return; }
    g_dm_hp[slot] += (size_t)slot * 8 * 6144;
    if (cudaGetSymbolAddress((void**)&g_dm_lp[slot], g_dm_xl) != cudaSuccess) { g_dm_hp[slot] = nullptr; return; }
    g_dm_lp[slot] += (size_t)slot * 8 * 6144;
    if (cudaGetSymbolAddress((void**)&g_dm_sp[slot], g_dm_xs) != cudaSuccess) { g_dm_hp[slot] = nullptr; return; }
    g_dm_sp[slot] += (size_t)slot * 8 * 48;
    g_dm_stream[slot] = st;
}

template <int KT, bool ACT>
__global__ void __launch_bounds__(128) k_dm_prep(const __nv_bfloat16* __restrict__ x, int M, int fwht, float clamp_scale, int8_t* __restrict__ xh, int8_t* __restrict__ xl,
                                                 float* __restrict__ xsc) {
    constexpr int NCH = KT / 128;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    ncpdl::trigger();
    ncpdl::wait();  // x is the previous kernel's output; the scratch below may still be read by the previous GEMV
    const int it = blockIdx.x * 4 + warp;
    if (it >= M * NCH) return;
    const int m = it / NCH, ch = it % NCH;
    float v[4];
    const __nv_bfloat16* xr = x + (size_t)m * KT + ch * 128 + lane * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f = __bfloat162float(xr[i]);
        v[i] = ACT ? act_relu2(f, clamp_scale) : f;
    }
    if (fwht) warp_fwht128(v, lane);
    float s;
    uint32_t wh, wl;
    quant128<true>(v, s, wh, wl);
    *reinterpret_cast<uint32_t*>(xh + m * KT + ch * 128 + lane * 4) = wh;
    *reinterpret_cast<uint32_t*>(xl + m * KT + ch * 128 + lane * 4) = wl;
    if (lane == 0) xsc[m * NCH + ch] = s;
}

template <int KT, int MT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_q8dm2(const int8_t* __restrict__ q, const float* __restrict__ sc, const int8_t* __restrict__ xh, const int8_t* __restrict__ xl,
                                                    const float* __restrict__ xsc, int M, int N, OutT* __restrict__ y) {
    constexpr int K = KT, NC = K / 512, NCH = K / 128;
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
            qq[c] = __ldcs(reinterpret_cast<const uint4*>(qr + base));
            e[c] = sr[base >> 6];
        }
    }
    ncpdl::trigger();
    ncpdl::wait();  // the planes are written by k_dm_prep, directly before this kernel
    if (row >= N) return;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int base = c * 512 + lane * 16;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 h4 = __ldg(reinterpret_cast<const uint4*>(xh + m * K + base));
                const uint4 l4 = __ldg(reinterpret_cast<const uint4*>(xl + m * K + base));
                int sh = __dp4a((int)qq[c].x, (int)h4.x, 0), sl = __dp4a((int)qq[c].x, (int)l4.x, 0);
                sh = __dp4a((int)qq[c].y, (int)h4.y, sh); sl = __dp4a((int)qq[c].y, (int)l4.y, sl);
                sh = __dp4a((int)qq[c].z, (int)h4.z, sh); sl = __dp4a((int)qq[c].z, (int)l4.z, sl);
                sh = __dp4a((int)qq[c].w, (int)h4.w, sh); sl = __dp4a((int)qq[c].w, (int)l4.w, sl);
                acc[m] = fmaf(e[c] * xsc[m * NCH + (base >> 7)], (float)(sh * 256 + sl), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) y[(size_t)m * N + row] = cvt_out<OutT>(a);
    }
}

template <int KT, bool ACT, typename OutT>
static bool launch_dm_prep(int slot, const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, bool fwht, float cs, OutT* y, cudaStream_t st) {
    constexpr int NCH = KT / 128;
    ncpdl::launch(k_dm_prep<KT, ACT>, dim3((M * NCH + 3) / 4), dim3(128), 0, st, x, M, fwht ? 1 : 0, cs, g_dm_hp[slot], g_dm_lp[slot], g_dm_sp[slot]);
    const dim3 grid((N + 7) / 8);
    if (M <= 2) ncpdl::launch(k_gemv_q8dm2<KT, 2, OutT>, grid, dim3(256), 0, st, q, sc, g_dm_hp[slot], g_dm_lp[slot], g_dm_sp[slot], M, N, y);
    else if (M <= 4) ncpdl::launch(k_gemv_q8dm2<KT, 4, OutT>, grid, dim3(256), 0, st, q, sc, g_dm_hp[slot], g_dm_lp[slot], g_dm_sp[slot], M, N, y);
    else ncpdl::launch(k_gemv_q8dm2<KT, 8, OutT>, grid, dim3(256), 0, st, q, sc, g_dm_hp[slot], g_dm_lp[slot], g_dm_sp[slot], M, N, y);
    return true;
}

template <int KT, int MT, bool ACT, typename OutT>
static void launch_dm_inst(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, bool fwht, float cs, OutT* y, cudaStream_t st) {
    const size_t bytes = (size_t)MT * KT * 2 + (size_t)MT * (KT / 128) * 4;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(k_gemv_q8dm<KT, MT, ACT, OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
        attr_set = true;
    }
    ncpdl::launch(k_gemv_q8dm<KT, MT, ACT, OutT>, dim3((N + 7) / 8), dim3(256), bytes, st, q, sc, x, M, N, fwht ? 1 : 0, cs, y);
}
template <int KT, bool ACT, typename OutT>
static void launch_dm_k(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, bool fwht, float cs, OutT* y, cudaStream_t st) {
    // rows are processed in groups of at most 4 (K = 6144: 2) so the planes of a group fit the 99 KiB of shared memory
    if (M >= 2 && M <= 8) {
        const int slot = dm_slot(st);
        if (slot >= 0) { launch_dm_prep<KT, ACT, OutT>(slot, q, sc, x, M, N, fwht, cs, y, st); return; }
    }
    const int gmax = KT >= 6144 ? 2 : 4;
    for (int m0 = 0; m0 < M; m0 += gmax) {
        const int mm = M - m0 < gmax ? M - m0 : gmax;
        const __nv_bfloat16* xg = x + (size_t)m0 * KT;
        OutT* yg = y + (size_t)m0 * N;
        if (mm == 1) launch_dm_inst<KT, 1, ACT, OutT>(q, sc, xg, mm, N, fwht, cs, yg, st);
        else if (mm == 2) launch_dm_inst<KT, 2, ACT, OutT>(q, sc, xg, mm, N, fwht, cs, yg, st);
        else launch_dm_inst<KT, 4, ACT, OutT>(q, sc, xg, mm, N, fwht, cs, yg, st);
    }
}
template <bool ACT, typename OutT>
static void launch_dm(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    switch (K) {
        case 1536: launch_dm_k<1536, ACT, OutT>(q, sc, x, M, N, fwht, cs, y, st); break;
        case 3072: launch_dm_k<3072, ACT, OutT>(q, sc, x, M, N, fwht, cs, y, st); break;
        case 4096: launch_dm_k<4096, ACT, OutT>(q, sc, x, M, N, fwht, cs, y, st); break;
        case 6144: launch_dm_k<6144, ACT, OutT>(q, sc, x, M, N, fwht, cs, y, st); break;
        default: break;
    }
}

}  // namespace sm86q
