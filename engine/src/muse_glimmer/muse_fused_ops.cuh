#pragma once
// Fused elementwise + quantization helpers for Muse-Glimmer CUDA forward.
// Opt-in via STRATA_MUSE_FUSED_OPS=1. Preserves exact per-element rounding
// and reduction order of the separate k_rms_norm / k_swiglu / quantize_q8_1_rows kernels.

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)

#include "muse_pdl.cuh"
#include "muse_qk.cuh"
#include "muse_q4_kernel85.cuh"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::muse_glimmer {
namespace {

struct alignas(4) MuseBlockQ8_1 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(MuseBlockQ8_1) == 36);

__device__ __forceinline__ float muse_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float muse_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ void muse_q8_1_store(float xi, MuseBlockQ8_1* __restrict__ y, long long i) {
    const float amax = muse_warp_max(fabsf(xi));
    const float sum = muse_warp_sum(xi);
    const float d = kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = kernels::q8_1_quant(xi, d, amax);
    const long long ib = i >> 5;
    const int iqs = int(i & 31);
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = kernels::q8_1_ds(d, sum);
}

// Fuses:
//   1) x[row] += rms_norm(aout[row], pa, post_eps)
//   2) h[row]  = rms_norm(x[row], fn, ffn_eps)
// Register-caches aout/x (for n <= 8192) to halve global memory reads while
// preserving the exact block_sum reduction tree and __fmul_rn rounding.
__global__ void __launch_bounds__(256) k_post_norm_add_rms_norm(const float* __restrict__ aout,
                                                                const float* __restrict__ pa,
                                                                float* __restrict__ x,
                                                                const float* __restrict__ fn,
                                                                float* __restrict__ h,
                                                                int n, float post_eps, float ffn_eps) {
    extern __shared__ float sh[];
    const int tid = int(threadIdx.x);
    const size_t off = size_t(blockIdx.x) * n;
    const float* ar = aout + off;
    float* xr = x + off;
    float* hr = h + off;

    if (n <= 8192 && blockDim.x == 256) {
        constexpr int kHeld = 32;
        const int count = (n - tid + 255) >> 8;
        float pav[kHeld], fnv[kHeld];
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            const int idx = tid + (j << 8);
            pav[j] = (j < count && pa) ? pa[idx] : 1.0f;
            fnv[j] = (j < count && fn) ? fn[idx] : 1.0f;
        }
        muse_pdl_wait();
        float av[kHeld], xv[kHeld];
        float s1 = 0.0f;
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            if (j < count) {
                const int idx = tid + (j << 8);
                const float a = ar[idx];
                av[j] = a;
                xv[j] = xr[idx];
                s1 += a * a;
            }
        }
        s1 = block_sum(s1, sh);
        const float r1 = rsqrtf(s1 / float(n) + post_eps);
        float s2 = 0.0f;
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            if (j < count) {
                const float v = __fmul_rn(av[j] * r1, pav[j]);
                const float xn = xv[j] + v;
                xv[j] = xn;
                xr[tid + (j << 8)] = xn;
                s2 += xn * xn;
            }
        }
        s2 = block_sum(s2, sh);
        const float r2 = rsqrtf(s2 / float(n) + ffn_eps);
        muse_pdl_trigger();
#pragma unroll
        for (int j = 0; j < kHeld; ++j) {
            if (j < count) hr[tid + (j << 8)] = __fmul_rn(xv[j] * r2, fnv[j]);
        }
        return;
    }

    muse_pdl_wait();
    float s1 = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) s1 += ar[i] * ar[i];
    s1 = block_sum(s1, sh);
    const float r1 = rsqrtf(s1 / float(n) + post_eps);

    float s2 = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = __fmul_rn(ar[i] * r1, pa ? pa[i] : 1.0f);
        const float xn = xr[i] + v;
        xr[i] = xn;
        s2 += xn * xn;
    }
    s2 = block_sum(s2, sh);
    const float r2 = rsqrtf(s2 / float(n) + ffn_eps);
    muse_pdl_trigger();

    for (int i = tid; i < n; i += blockDim.x)
        hr[i] = __fmul_rn(xr[i] * r2, fn ? fn[i] : 1.0f);
}

// Fuses k_paired_swiglu + quantize_q8_1_rows: reads gate/up from paired buffer
// [row][2][width], computes silu(g) * u in registers with standalone rounding,
// and writes Q8_1 blocks directly to y without touching an FP32 intermediate.
__global__ void k_paired_swiglu_q8_1(const float* __restrict__ gu,
                                     MuseBlockQ8_1* __restrict__ y,
                                     int width, int rows) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long) rows * width;
    if (i >= total) return;
    const int r = int(i / width);
    const int c = int(i - (long long) r * width);
    const float g = gu[(size_t(2 * r) * width) + c];
    const float u = gu[(size_t(2 * r + 1) * width) + c];
    // Standalone rounding prevents contraction into warp_sum's first add.
    const float xi = __fmul_rn(g / (1.0f + expf(-g)), u);
    muse_q8_1_store(xi, y, i);
}

// Fuses k_swiglu + quantize_q8_1_rows for Dense FFN (separate gate and up buffers).
__global__ void k_swiglu_q8_1(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              MuseBlockQ8_1* __restrict__ y,
                              long long total) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = gate[i];
    const float xi = __fmul_rn(g / (1.0f + expf(-g)), up[i]);
    muse_q8_1_store(xi, y, i);
}

// Scales dst by scale (when add == nullptr) or accumulates dst += scale * add (for opt-in Top-K sparse MoE).
__global__ void k_moe_scale_acc(float* __restrict__ dst, const float* __restrict__ add,
                                float scale, long long total) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (add) dst[i] = fmaf(scale, add[i], dst[i]);
    else dst[i] *= scale;
}

// Device-weight variant of k_moe_scale_acc: reads w_dev[slot] on GPU without host sync.
__global__ void k_moe_scale_acc_dev(float* __restrict__ dst, const float* __restrict__ add,
                                    const float* __restrict__ w_dev, int slot, long long total) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float scale = w_dev[slot];
    if (add) dst[i] = fmaf(scale, add[i], dst[i]);
    else dst[i] *= scale;
}

// Clean-room zero-sync Q4_K x Q8_1 decode GEMV (rows == 1) with GPU-side expert indexing.
// Eliminates per-layer cudaStreamSynchronize in Top-K sparse MoE, supports paired Gate+Up
// (blockIdx.z = 0/1) and fused Down weight-scaling/accumulation (w_scale_dev != nullptr).
__global__ void __launch_bounds__(128) k_q4k_q8_1_moe_indexed_gemv(
    const uint8_t* __restrict__ weights,
    const unsigned* __restrict__ x_q8,
    float* __restrict__ out,
    int nb, int n_out,
    const uint8_t* __restrict__ second,
    float* __restrict__ out2,
    const int* __restrict__ expert_idx_dev,
    int expert_slot,
    size_t expert_stride_bytes,
    const float* __restrict__ w_scale_dev = nullptr,
    bool accumulate = false) {
    const int lane = int(threadIdx.x);
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= n_out) return;

    const size_t e_off = expert_idx_dev ? size_t(expert_idx_dev[expert_slot]) * expert_stride_bytes : 0;
    const uint8_t* w_base = (blockIdx.z ? second : weights) + e_off;
    float* y_base = blockIdx.z ? out2 : out;

    const uint4* w_row = reinterpret_cast<const uint4*>(w_base) + size_t(row) * size_t(nb) * 9;
    const int pair = lane & 3;
    const int b0 = lane >> 2;

    muse_pdl_wait();

    float acc = 0.0f;
#pragma unroll 1
    for (int b = b0; b < nb; b += 8) {
        const uint4* blk = w_row + size_t(b) * 9;
        const uint4 h = blk[0];
        const float2 dm = q4_batch::detail85::halves(h.x);
        int2 u, v;
        q4_batch::detail85::unpack(h, pair, u, v);

        const uint4 q0 = blk[1 + pair * 2];
        const uint4 q1 = blk[2 + pair * 2];
        const unsigned ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

        const unsigned* q_lo = x_q8 + size_t(b) * 72 + size_t(pair) * 18;
        const unsigned* q_hi = q_lo + 9;
        const float2 ds_lo = q4_batch::detail85::halves(q_lo[0]);
        const float2 ds_hi = q4_batch::detail85::halves(q_hi[0]);

        int dot_lo = 0;
        int dot_hi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned wv = ws[j];
            dot_lo = __dp4a(int(wv & 0x0f0f0f0fu), int(q_lo[1 + j]), dot_lo);
            dot_hi = __dp4a(int((wv >> 4) & 0x0f0f0f0fu), int(q_hi[1 + j]), dot_hi);
        }

        const float d_lo = dm.x * float(u.x), m_lo = dm.y * float(u.y);
        const float d_hi = dm.x * float(v.x), m_hi = dm.y * float(v.y);
        acc = fmaf(d_lo * ds_lo.x, float(dot_lo), fmaf(-m_lo, ds_lo.y, acc));
        acc = fmaf(d_hi * ds_hi.x, float(dot_hi), fmaf(-m_hi, ds_hi.y, acc));
    }

    acc = muse_warp_sum(acc);
    muse_pdl_trigger();
    if (lane == 0) {
        if (w_scale_dev) {
            const float sc = w_scale_dev[expert_slot];
            if (accumulate) y_base[row] = fmaf(sc, acc, y_base[row]);
            else y_base[row] = sc * acc;
        } else {
            y_base[row] = acc;
        }
    }
}

// Single-launch fused Top-K Gate+Up decode GEMV (rows == 1):
// grid.z = 2 * top_k -> bit 0 selects Gate(0)/Up(1), (blockIdx.z >> 1) selects expert slot.
// Reads x_q8 once through L2 across all 2*top_k projections in a single grid launch.
__global__ void __launch_bounds__(128) k_q4k_q8_1_moe_gu_fused(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const unsigned* __restrict__ x_q8,
    float* __restrict__ out_gate,
    float* __restrict__ out_up,
    int nb, int n_out,
    const int* __restrict__ expert_idx_dev,
    size_t expert_stride_bytes) {
    const int lane = int(threadIdx.x);
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= n_out) return;

    const int slot = int(blockIdx.z >> 1);
    const int is_up = int(blockIdx.z & 1);
    const size_t e_off = size_t(expert_idx_dev[slot]) * expert_stride_bytes;
    const uint8_t* w_base = (is_up ? up_w : gate_w) + e_off;
    float* y_base = (is_up ? out_up : out_gate) + size_t(slot) * size_t(n_out);

    const uint4* w_row = reinterpret_cast<const uint4*>(w_base) + size_t(row) * size_t(nb) * 9;
    const int pair = lane & 3;
    const int b0 = lane >> 2;

    muse_pdl_wait();

    float acc = 0.0f;
#pragma unroll 1
    for (int b = b0; b < nb; b += 8) {
        const uint4* blk = w_row + size_t(b) * 9;
        const uint4 h = __ldg(blk);
        const float2 dm = q4_batch::detail85::halves(h.x);
        int2 u, v;
        q4_batch::detail85::unpack(h, pair, u, v);

        const uint4 q0 = __ldg(blk + 1 + pair * 2);
        const uint4 q1 = __ldg(blk + 2 + pair * 2);
        const unsigned ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

        const unsigned* q_lo = x_q8 + size_t(b) * 72 + size_t(pair) * 18;
        const unsigned* q_hi = q_lo + 9;
        const float2 ds_lo = q4_batch::detail85::halves(__ldg(q_lo));
        const float2 ds_hi = q4_batch::detail85::halves(__ldg(q_hi));

        int dot_lo = 0;
        int dot_hi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned wv = ws[j];
            dot_lo = __dp4a(int(wv & 0x0f0f0f0fu), int(__ldg(q_lo + 1 + j)), dot_lo);
            dot_hi = __dp4a(int((wv >> 4) & 0x0f0f0f0fu), int(__ldg(q_hi + 1 + j)), dot_hi);
        }

        const float d_lo = dm.x * float(u.x), m_lo = dm.y * float(u.y);
        const float d_hi = dm.x * float(v.x), m_hi = dm.y * float(v.y);
        acc = fmaf(d_lo * ds_lo.x, float(dot_lo), fmaf(-m_lo, ds_lo.y, acc));
        acc = fmaf(d_hi * ds_hi.x, float(dot_hi), fmaf(-m_hi, ds_hi.y, acc));
    }

    acc = muse_warp_sum(acc);
    muse_pdl_trigger();
    if (lane == 0) y_base[row] = acc;
}

// Single-launch zero-intermediate fused Top-K Gate + Up + SwiGLU + Q8_1 decode GEMV (rows == 1):
// Each block (4 warps = 128 threads) computes one 32-row Q8_1 output block for one active expert slot
// (grid = (FF / 32, 1, top_k)). Each warp loops over 8 rows, reading x_q8 ONCE per block for both Gate
// and Up weights, computes SwiGLU in registers, and warp 0 quantizes the 32 values directly to Q8_1
// in xq_all without ever writing moe_fg_ or moe_up_ to VRAM.
__global__ void __launch_bounds__(128) k_q4k_q8_1_moe_gu_swiglu_q8_fused(
    const uint8_t* __restrict__ gate_w,
    const uint8_t* __restrict__ up_w,
    const unsigned* __restrict__ x_q8,
    MuseBlockQ8_1* __restrict__ out_q8_all,
    int nb, int n_out,
    const int* __restrict__ expert_idx_dev,
    size_t expert_stride_bytes) {
    const int lane = int(threadIdx.x);
    const int warp = int(threadIdx.y);
    const int slot = int(blockIdx.z);
    const int q8_blk = int(blockIdx.x);
    const int row_base = q8_blk * 32;
    if (row_base >= n_out) return;

    const size_t e_off = size_t(expert_idx_dev[slot]) * expert_stride_bytes;
    const uint4* g_base = reinterpret_cast<const uint4*>(gate_w + e_off);
    const uint4* u_base = reinterpret_cast<const uint4*>(up_w + e_off);
    const int pair = lane & 3;
    const int b0 = lane >> 2;
    const size_t row_stride_u4 = size_t(nb) * 9;

    __shared__ float sm_xi[32];

    muse_pdl_wait();

#pragma unroll 1
    for (int r_local = warp; r_local < 32; r_local += 4) {
        const int row = row_base + r_local;
        const uint4* g_row = g_base + size_t(row) * row_stride_u4;
        const uint4* u_row = u_base + size_t(row) * row_stride_u4;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
#pragma unroll 1
        for (int b = b0; b < nb; b += 8) {
            const unsigned* q_lo_p = x_q8 + size_t(b) * 72 + size_t(pair) * 18;
            const unsigned* q_hi_p = q_lo_p + 9;
            const float2 ds_lo = q4_batch::detail85::halves(__ldg(q_lo_p));
            const float2 ds_hi = q4_batch::detail85::halves(__ldg(q_hi_p));
            int ql[8], qh[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ql[j] = int(__ldg(q_lo_p + 1 + j));
                qh[j] = int(__ldg(q_hi_p + 1 + j));
            }

            // Gate projection
            {
                const uint4* blk = g_row + size_t(b) * 9;
                const uint4 h = __ldg(blk);
                const float2 dm = q4_batch::detail85::halves(h.x);
                int2 u, v;
                q4_batch::detail85::unpack(h, pair, u, v);
                const uint4 q0 = __ldg(blk + 1 + pair * 2);
                const uint4 q1 = __ldg(blk + 2 + pair * 2);
                const unsigned ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                int dot_lo = 0, dot_hi = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned wv = ws[j];
                    dot_lo = __dp4a(int(wv & 0x0f0f0f0fu), ql[j], dot_lo);
                    dot_hi = __dp4a(int((wv >> 4) & 0x0f0f0f0fu), qh[j], dot_hi);
                }
                const float d_lo = dm.x * float(u.x), m_lo = dm.y * float(u.y);
                const float d_hi = dm.x * float(v.x), m_hi = dm.y * float(v.y);
                acc_g = fmaf(d_lo * ds_lo.x, float(dot_lo), fmaf(-m_lo, ds_lo.y, acc_g));
                acc_g = fmaf(d_hi * ds_hi.x, float(dot_hi), fmaf(-m_hi, ds_hi.y, acc_g));
            }

            // Up projection (reuses ql/qh/ds_lo/ds_hi in registers)
            {
                const uint4* blk = u_row + size_t(b) * 9;
                const uint4 h = __ldg(blk);
                const float2 dm = q4_batch::detail85::halves(h.x);
                int2 u, v;
                q4_batch::detail85::unpack(h, pair, u, v);
                const uint4 q0 = __ldg(blk + 1 + pair * 2);
                const uint4 q1 = __ldg(blk + 2 + pair * 2);
                const unsigned ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                int dot_lo = 0, dot_hi = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned wv = ws[j];
                    dot_lo = __dp4a(int(wv & 0x0f0f0f0fu), ql[j], dot_lo);
                    dot_hi = __dp4a(int((wv >> 4) & 0x0f0f0f0fu), qh[j], dot_hi);
                }
                const float d_lo = dm.x * float(u.x), m_lo = dm.y * float(u.y);
                const float d_hi = dm.x * float(v.x), m_hi = dm.y * float(v.y);
                acc_u = fmaf(d_lo * ds_lo.x, float(dot_lo), fmaf(-m_lo, ds_lo.y, acc_u));
                acc_u = fmaf(d_hi * ds_hi.x, float(dot_hi), fmaf(-m_hi, ds_hi.y, acc_u));
            }
        }

        acc_g = muse_warp_sum(acc_g);
        acc_u = muse_warp_sum(acc_u);
        if (lane == 0) {
            sm_xi[r_local] = __fmul_rn(acc_g / (1.0f + expf(-acc_g)), acc_u);
        }
    }

    __syncthreads();
    muse_pdl_trigger();
    if (warp == 0) {
        const long long dst_i = (long long) slot * (long long) n_out + (long long) row_base + lane;
        muse_q8_1_store(sm_xi[lane], out_q8_all, dst_i);
    }
}

// Single-launch fused Top-K Down + weighted-sum decode GEMV (rows == 1):
// Loops over all top_k active experts inside one kernel, accumulating w_scale_dev[slot] * acc_slot
// in registers and writing out[row] ONCE (zero global read-modify-write, 1 launch per layer).
__global__ void __launch_bounds__(128) k_q4k_q8_1_moe_down_fused(
    const uint8_t* __restrict__ down_w,
    const unsigned* __restrict__ x_q8_all,
    float* __restrict__ out,
    int nb, int n_out, int top_k,
    const int* __restrict__ expert_idx_dev,
    const float* __restrict__ w_scale_dev,
    size_t expert_stride_bytes) {
    const int lane = int(threadIdx.x);
    const int row = int(blockIdx.x) * 4 + int(threadIdx.y);
    if (row >= n_out) return;

    const int pair = lane & 3;
    const int b0 = lane >> 2;
    const size_t x_slot_stride = size_t(nb) * 72;

    muse_pdl_wait();

    float total = 0.0f;
#pragma unroll 1
    for (int slot = 0; slot < top_k; ++slot) {
        const size_t e_off = size_t(expert_idx_dev[slot]) * expert_stride_bytes;
        const uint4* w_row = reinterpret_cast<const uint4*>(down_w + e_off) + size_t(row) * size_t(nb) * 9;
        const unsigned* x_q8 = x_q8_all + size_t(slot) * x_slot_stride;
        const float sc = w_scale_dev[slot];

        float acc = 0.0f;
#pragma unroll 1
        for (int b = b0; b < nb; b += 8) {
            const uint4* blk = w_row + size_t(b) * 9;
            const uint4 h = __ldg(blk);
            const float2 dm = q4_batch::detail85::halves(h.x);
            int2 u, v;
            q4_batch::detail85::unpack(h, pair, u, v);

            const uint4 q0 = __ldg(blk + 1 + pair * 2);
            const uint4 q1 = __ldg(blk + 2 + pair * 2);
            const unsigned ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

            const unsigned* q_lo = x_q8 + size_t(b) * 72 + size_t(pair) * 18;
            const unsigned* q_hi = q_lo + 9;
            const float2 ds_lo = q4_batch::detail85::halves(__ldg(q_lo));
            const float2 ds_hi = q4_batch::detail85::halves(__ldg(q_hi));

            int dot_lo = 0;
            int dot_hi = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned wv = ws[j];
                dot_lo = __dp4a(int(wv & 0x0f0f0f0fu), int(__ldg(q_lo + 1 + j)), dot_lo);
                dot_hi = __dp4a(int((wv >> 4) & 0x0f0f0f0fu), int(__ldg(q_hi + 1 + j)), dot_hi);
            }

            const float d_lo = dm.x * float(u.x), m_lo = dm.y * float(u.y);
            const float d_hi = dm.x * float(v.x), m_hi = dm.y * float(v.y);
            acc = fmaf(d_lo * ds_lo.x, float(dot_lo), fmaf(-m_lo, ds_lo.y, acc));
            acc = fmaf(d_hi * ds_hi.x, float(dot_hi), fmaf(-m_hi, ds_hi.y, acc));
        }
        acc = muse_warp_sum(acc);
        total = fmaf(sc, acc, total);
    }

    muse_pdl_trigger();
    if (lane == 0) out[row] = total;
}

// 4-warp (128-thread) dynamic Top-K router kernel for Julietta 52-layer MGSR0001 sidecars.
// Computes 4 expert logits against h (or batch-mean h when rows > 1), applies the Julietta
// (255/256)*I + (1/1024)*1 mix, selects top_k experts descending, and writes normalized
// softmax weights (sum == 1.0) into mapped device/host pointers out_idx[4] and out_w[4].
__global__ void __launch_bounds__(128) k_jt_route_52(const float* __restrict__ h,
                                                     const float* __restrict__ router,
                                                     int rows, int n, int top_k,
                                                     int* __restrict__ out_idx,
                                                     float* __restrict__ out_w,
                                                     bool apply_mix = true) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;  // 0..3 -> expert index
    const int lane = tid & 31;
    const float* rw = router + size_t(warp) * size_t(n);
    float acc = 0.0f;
    if (rows == 1) {
        for (int i = lane; i < n; i += 32) acc = fmaf(h[i], rw[i], acc);
    } else {
        const float inv_r = 1.0f / float(rows);
        for (int i = lane; i < n; i += 32) {
            float hm = 0.0f;
            for (int r = 0; r < rows; ++r) hm += h[size_t(r) * size_t(n) + i];
            acc = fmaf(hm * inv_r, rw[i], acc);
        }
    }
    const float score = muse_warp_sum(acc);
    __shared__ float sm_s[4];
    if (lane == 0) sm_s[warp] = score;
    __syncthreads();
    if (tid == 0) {
        const float mean4 = 0.25f * (sm_s[0] + sm_s[1] + sm_s[2] + sm_s[3]);
        float s[4];
        int idx[4] = {0, 1, 2, 3};
        for (int e = 0; e < 4; ++e)
            s[e] = apply_mix ? ((255.0f / 256.0f) * sm_s[e] + (1.0f / 256.0f) * mean4) : sm_s[e];
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                if (s[j] > s[i]) {
                    float ts = s[i]; s[i] = s[j]; s[j] = ts;
                    int ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
                }
            }
        }
        const int k = (top_k >= 1 && top_k <= 4) ? top_k : 2;
        float mx = s[0], sum_e = 0.0f;
        float w[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < k; ++i) {
            w[i] = expf(s[i] - mx);
            sum_e += w[i];
        }
        const float inv_sum = 1.0f / sum_e;
        for (int i = 0; i < 4; ++i) {
            out_idx[i] = idx[i];
            out_w[i] = (i < k) ? (w[i] * inv_sum) : 0.0f;
        }
    }
}

}  // namespace
}  // namespace strata::muse_glimmer

#endif  // defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
