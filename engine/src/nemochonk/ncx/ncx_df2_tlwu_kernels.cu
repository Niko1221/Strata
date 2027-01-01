// ncx_df2_tlwu_kernels.cu - top-32 candidate kernels for tlwu's 16-row DFlash2 block.
#include "ncx_df2_tlwu_kernels.hpp"

#include "src/kernels/cuda/s26_tsum.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>

namespace ncx::df2::tlwu {
namespace {

constexpr int kChunkMax = 4096;

__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}

template <int O>
__device__ __forceinline__ float xmov_f32(float v) { return strata::kernels::s26ts::xmov<O>(v); }
template <int O>
__device__ __forceinline__ int xmov_i32(int v) { return __float_as_int(xmov_f32<O>(__int_as_float(v))); }
__device__ __forceinline__ float wave_sum(float v) { return strata::kernels::s26ts::tplain<16>(v); }

template <int O>
__device__ __forceinline__ void topk_step(float& bv, int& bi) {
    const float ov = xmov_f32<O>(bv);
    const int oi = xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void topk_step3(float& bv, int& bi, int& bp) {
    const float ov = xmov_f32<O>(bv);
    const int oi = xmov_i32<O>(bi);
    const int op = xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
}

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }

__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t)(i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float)((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

__global__ void topk_part32_kernel(const float* __restrict__ logits, int n,
                                   float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ float vals[kChunkMax];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int win;
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kTopBlocks - 1) / kTopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    float my_v = -INFINITY;
    int my_i = 0x7fffffff;
    for (int i = tid; i < cs; i += 256) {
        const float lv = (c0 + i < c1) ? logits[(size_t)row * n + c0 + i] : -INFINITY;
        vals[i] = lv;
        if (better(lv, i, my_v, my_i)) { my_v = lv; my_i = i; }
    }
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        if (k > 0 && win >= 0 && (win & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            for (int i = tid; i < cs; i += 256)
                if (better(vals[i], i, my_v, my_i)) { my_v = vals[i]; my_i = i; }
        }
        float bv = my_v;
        int bi = my_i;
        topk_step<16>(bv, bi);
        topk_step<8>(bv, bi);
        topk_step<4>(bv, bi);
        topk_step<2>(bv, bi);
        topk_step<1>(bv, bi);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; }
            const size_t o = ((size_t)row * kTopBlocks + blk) * kTopK + k;
            cval[o] = v;
            cidx[o] = v == -INFINITY ? -1 : c0 + ix;
            win = (v != -INFINITY) ? ix : -1;
            if (v != -INFINITY) vals[ix] = -INFINITY;
        }
        __syncthreads();
    }
}

__global__ void topk_merge32_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx,
                                    float* __restrict__ val, int32_t* __restrict__ tok) {
    constexpr int NC = kTopBlocks * kTopK;
    __shared__ float sv[NC];
    __shared__ int si[NC];
    __shared__ float wv[8];
    __shared__ int wi[8], wp[8];
    __shared__ int win_p;
    const int row = blockIdx.x, tid = threadIdx.x;
    float my_v = -INFINITY;
    int my_i = 0x7fffffff, my_p = -1;
    for (int i = tid; i < NC; i += 256) {
        const float lv = cval[(size_t)row * NC + i];
        const int li = cidx[(size_t)row * NC + i];
        sv[i] = lv;
        si[i] = li;
        if (li >= 0 && better(lv, li, my_v, my_i)) { my_v = lv; my_i = li; my_p = i; }
    }
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        if (k > 0 && win_p >= 0 && (win_p & 255) == tid) {
            my_v = -INFINITY;
            my_i = 0x7fffffff;
            my_p = -1;
            for (int i = tid; i < NC; i += 256)
                if (si[i] >= 0 && better(sv[i], si[i], my_v, my_i)) { my_v = sv[i]; my_i = si[i]; my_p = i; }
        }
        float bv = my_v;
        int bi = my_i, bp = my_p;
        topk_step3<16>(bv, bi, bp);
        topk_step3<8>(bv, bi, bp);
        topk_step3<4>(bv, bi, bp);
        topk_step3<2>(bv, bi, bp);
        topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        __syncthreads();
        if (tid == 0) {
            float v = wv[0];
            int ix = wi[0], p = wp[0];
            for (int w = 1; w < 8; ++w)
                if (better(wv[w], wi[w], v, ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
            win_p = p;
            if (p >= 0) si[p] = -1;
            val[(size_t)row * kTopK + k] = v;
            tok[(size_t)row * kTopK + k] = p >= 0 ? ix : 0;
        }
        __syncthreads();
    }
}

template <bool Q4>
__global__ void select_pair32_kernel(const float* __restrict__ hp, const float* __restrict__ unary,
                                     const int32_t* __restrict__ tok, const uint16_t* __restrict__ pred_cb,
                                     const uint16_t* __restrict__ succ_cb, int rank,
                                     const int32_t* __restrict__ anchor_tok, float* __restrict__ pair_sc) {
    __shared__ float vp[256];
    const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int i = (b == 0) ? 0 : (1 + (b - 1) / kTopK);
    const int prev = (b == 0) ? *anchor_tok : tok[(size_t)(i - 1) * kTopK + ((b - 1) % kTopK)];
    if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t)prev * (rank / 32 * 18), tid) * hp[(size_t)i * rank + tid];
    else vp[tid] = bf16f(pred_cb[(size_t)prev * rank + tid]) * hp[(size_t)i * rank + tid];
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int j = w * 4 + c;
        const int t = tok[(size_t)i * kTopK + j];
        float acc = 0.0f;
        if (Q4) {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t)t * (rank / 32 * 18);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t)t * rank + lane * 8);
            const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
            }
        }
        acc = wave_sum(acc);
        if (lane == 0) pair_sc[(size_t)b * kTopK + j] = unary[(size_t)i * kTopK + j] + acc;
    }
}

__global__ void select_walk32_kernel(const float* __restrict__ pair_sc, const int32_t* __restrict__ tok,
                                     int rows, int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    if (threadIdx.x != 0) return;
    int b = 0;
    for (int i = 0; i < rows; ++i) {
        const float* sc = pair_sc + (size_t)b * kTopK;
        int bj = 0;
        float bv = sc[0];
        for (int j = 1; j < kTopK; ++j)
            if (sc[j] > bv) { bv = sc[j]; bj = j; }
        float z = 0.0f;
        for (int j = 0; j < kTopK; ++j) z += __expf(sc[j] - bv);
        out_tok[i] = tok[(size_t)i * kTopK + bj];
        out_prob[i] = 1.0f / z;
        b = 1 + i * kTopK + bj;
    }
}

}  // namespace

void launch_topk32(const float* logits, int vocab, uint32_t* scratch, float* val, int32_t* tok,
                   int rows, cudaStream_t stream) {
    if ((vocab + kTopBlocks - 1) / kTopBlocks > kChunkMax) return;
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t)rows * kTopBlocks * kTopK);
    topk_part32_kernel<<<dim3(rows, kTopBlocks), 256, 0, stream>>>(logits, vocab, cval, cidx);
    topk_merge32_kernel<<<dim3(rows), 256, 0, stream>>>(cval, cidx, val, tok);
}

void launch_select32(const float* hp, const float* unary, const int32_t* tok,
                     const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                     const int32_t* anchor_tok, int32_t* out_tok, float* out_prob,
                     float* pair_scratch, bool q4, cudaStream_t stream) {
    const int nblocks = 1 + (rows - 1) * kTopK;
    if (q4) select_pair32_kernel<true><<<nblocks, 256, 0, stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
    else select_pair32_kernel<false><<<nblocks, 256, 0, stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
    select_walk32_kernel<<<1, 32, 0, stream>>>(pair_scratch, tok, rows, out_tok, out_prob);
}

}  // namespace ncx::df2::tlwu
