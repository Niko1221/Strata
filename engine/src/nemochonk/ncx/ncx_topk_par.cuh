// ncx_topk_par.cuh - Cleanroom multi-block ordered parallel exact radix Top-K for long-context DSA decode/verify (CUDA & HIP Wave32).
// Exact ascending index order with lowest-index tie-breaking, bit-identical to k_topk_det_fast.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

namespace ncx {
namespace dsapp {

constexpr int TKP_CHUNK = 4096;
constexpr int TKP_MAX_CHUNKS = 256;
constexpr int TKP_ROW_WORDS = 2048 + 8 + 2 * TKP_MAX_CHUNKS;

template <int PASS>
__global__ void __launch_bounds__(256) k_tkp_hist(
    const float* __restrict__ scores, int stride, int pos_start, uint32_t* __restrict__ scratch) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int kv_len = pos_start + t + 1;
    const int end = min((c + 1) * TKP_CHUNK, kv_len);
    const float* s_row = scores + (size_t)t * stride;
    uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    __shared__ uint32_t s_hist[2048];
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    const uint32_t pre = PASS == 0 ? 0u : row[2048];
    for (int j = c * TKP_CHUNK + tid; j < end; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if constexpr (PASS == 0) atomicAdd(&s_hist[k >> 21], 1u);
        else if constexpr (PASS == 1) { if ((k >> 21) == (pre >> 21)) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u); }
        else { if ((k >> 10) == (pre >> 10)) atomicAdd(&s_hist[k & 0x3FFu], 1u); }
    }
    __syncthreads();
    for (int b = tid; b < 2048; b += 256) {
        const uint32_t cnt = s_hist[b];
        if (cnt) atomicAdd(&row[b], cnt);
    }
}

template <int PASS>
__global__ void __launch_bounds__(256) k_tkp_find(uint32_t* __restrict__ scratch, int topk) {
    const int tid = threadIdx.x;
    uint32_t* row = scratch + (size_t)blockIdx.x * TKP_ROW_WORDS;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_bin, s_rem, s_cnt;
    for (int b = tid; b < 2048; b += 256) { s_hist[b] = row[b]; row[b] = 0u; }
    __syncthreads();
    find_bin_desc<PASS == 2 ? 1024 : 2048>(s_hist, s_grp, tid, PASS == 0 ? (uint32_t)topk : row[2049], s_bin, s_rem, s_cnt);
    if (tid == 0) {
        row[2048] = PASS == 0 ? (s_bin << 21) : (row[2048] | (PASS == 1 ? (s_bin << 10) : s_bin));
        row[2049] = s_rem;
    }
}

__global__ void __launch_bounds__(256) k_tkp_count(
    const float* __restrict__ scores, int stride, int pos_start, uint32_t* __restrict__ scratch) {
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int end = min((c + 1) * TKP_CHUNK, pos_start + t + 1);
    const float* s_row = scores + (size_t)t * stride;
    uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    const uint32_t thresh = row[2048];
    __shared__ uint32_t s_gt, s_eq;
    if (tid == 0) { s_gt = 0u; s_eq = 0u; }
    __syncthreads();
    uint32_t gt = 0u, eq = 0u;
    for (int j = c * TKP_CHUNK + tid; j < end; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        gt += (uint32_t)(k > thresh);
        eq += (uint32_t)(k == thresh);
    }
    if (gt) atomicAdd(&s_gt, gt);
    if (eq) atomicAdd(&s_eq, eq);
    __syncthreads();
    if (tid == 0) { row[2056 + c] = s_gt; row[2056 + TKP_MAX_CHUNKS + c] = s_eq; }
}

__global__ void __launch_bounds__(256) k_tkp_scan(uint32_t* __restrict__ scratch, int chunks) {
    const int tid = threadIdx.x;
    uint32_t* row = scratch + (size_t)blockIdx.x * TKP_ROW_WORDS;
    __shared__ uint32_t s_gt[TKP_MAX_CHUNKS], s_eq[TKP_MAX_CHUNKS];
    if (tid < chunks) { s_gt[tid] = row[2056 + tid]; s_eq[tid] = row[2056 + TKP_MAX_CHUNKS + tid]; }
    __syncthreads();
    if (tid == 0) {
        const uint32_t need = row[2049];
        uint32_t out = 0u, ties = 0u;
        for (int c = 0; c < chunks; ++c) {
            const uint32_t g = s_gt[c], q = s_eq[c];
            s_gt[c] = out;
            s_eq[c] = ties;
            out += g + (ties < need ? min(q, need - ties) : 0u);
            ties += q;
        }
    }
    __syncthreads();
    if (tid < chunks) { row[2056 + tid] = s_gt[tid]; row[2056 + TKP_MAX_CHUNKS + tid] = s_eq[tid]; }
}

__global__ void __launch_bounds__(256) k_tkp_emit(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk,
    const uint32_t* __restrict__ scratch) {
    constexpr int EPT = TKP_CHUNK / 256;
    const int c = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kv_len = pos_start + t + 1;
    const float* s_row = scores + (size_t)t * stride;
    const uint32_t* row = scratch + (size_t)t * TKP_ROW_WORDS;
    int32_t* dst = topk_out + (size_t)t * topk;
    const uint32_t thresh = row[2048], need = row[2049];
    const uint32_t out0 = row[2056 + c], ties0 = row[2056 + TKP_MAX_CHUNKS + c];
    __shared__ uint32_t s_w[8], s_o[8];
    const int j0 = c * TKP_CHUNK + tid * EPT;
    uint32_t sel = 0u, eq = 0u;
    for (int m = 0; m < EPT; ++m) {
        if (j0 + m >= kv_len) break;
        const uint32_t k = ord_u32(__ldg(s_row + j0 + m));
        if (k > thresh) sel |= 1u << m;
        else if (k == thresh) eq |= 1u << m;
    }
    const uint32_t n_eq = (uint32_t)__popc(eq), eq_inc = warp_inc_scan(n_eq, lane);
    if (lane == 31) s_w[warp] = eq_inc;
    __syncthreads();
    uint32_t e = ties0 + eq_inc - n_eq;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) e += s_w[w];
    for (uint32_t q = eq; q && e < need; q &= q - 1u, ++e) sel |= q & (0u - q);
    const uint32_t n_sel = (uint32_t)__popc(sel), sel_inc = warp_inc_scan(n_sel, lane);
    if (lane == 31) s_o[warp] = sel_inc;
    __syncthreads();
    uint32_t o = out0 + sel_inc - n_sel;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (w < warp) o += s_o[w];
    for (; sel && o < (uint32_t)topk; sel &= sel - 1u, ++o) dst[o] = j0 + (__ffs((int)sel) - 1);
}

static bool launch_topk_par(
    const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk,
    uint32_t* scratch, size_t scratch_words, cudaStream_t st) {
    static const bool tkp_on = !std::getenv("NCX_TOPK_PAR") || std::atoi(std::getenv("NCX_TOPK_PAR")) != 0;
    if (!tkp_on) return false;
    const int chunks = (pos_start + T + TKP_CHUNK - 1) / TKP_CHUNK;
    if (T <= 0 || T > 32 || topk <= 0 || pos_start < 4 * TKP_CHUNK || pos_start < topk || chunks > TKP_MAX_CHUNKS ||
        !scratch || scratch_words < (size_t)T * TKP_ROW_WORDS) return false;
    const dim3 grid(chunks, T);
    cudaMemsetAsync(scratch, 0, (size_t)T * TKP_ROW_WORDS * sizeof(uint32_t), st);
    k_tkp_hist<0><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<0><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_hist<1><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<1><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_hist<2><<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_find<2><<<T, 256, 0, st>>>(scratch, topk);
    k_tkp_count<<<grid, 256, 0, st>>>(scores, stride, pos_start, scratch);
    k_tkp_scan<<<T, 256, 0, st>>>(scratch, chunks);
    k_tkp_emit<<<grid, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk, scratch);
    return true;
}

}  // namespace dsapp
}  // namespace ncx
