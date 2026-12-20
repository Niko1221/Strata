#pragma once
// engine/src/glimmer/glimmer_kernels.cuh - CUDA kernels for Muse-Glimmer 1.5 GGUF + DFlash-2

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::glimmer::kernels {

__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ y, int n_embd, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * n_embd;
    float* yr = y + static_cast<size_t>(row) * n_embd;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float warp_sum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float tot = (lane < nw) ? warp_sum[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float inv = warp_sum[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * w[i];
    }
}

__global__ void k_residual_rmsnorm(float* __restrict__ res, const float* __restrict__ branch,
                                   const float* __restrict__ post_w, const float* __restrict__ next_w,
                                   float* __restrict__ out_norm, int n_embd, float eps) {
    const int row = blockIdx.x;
    float* rr = res + static_cast<size_t>(row) * n_embd;
    const float* br = branch + static_cast<size_t>(row) * n_embd;
    float* yr = out_norm + static_cast<size_t>(row) * n_embd;

    __shared__ float warp_sum[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

    // 1. RMSNorm(branch) * post_w + res -> res
    float bsum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float v = br[i];
        bsum += v * v;
    }
    for (int d = 16; d > 0; d >>= 1) bsum += __shfl_xor_sync(0xffffffffu, bsum, d);
    if (lane == 0) warp_sum[warp] = bsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? warp_sum[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float binv = warp_sum[0];

    float rsum = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float updated = rr[i] + br[i] * binv * post_w[i];
        rr[i] = updated;
        rsum += updated * updated;
    }
    for (int d = 16; d > 0; d >>= 1) rsum += __shfl_xor_sync(0xffffffffu, rsum, d);
    if (lane == 0) warp_sum[warp] = rsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < nw) ? warp_sum[lane] : 0.0f;
        for (int d = 16; d > 0; d >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, d);
        if (lane == 0) warp_sum[0] = rsqrtf(tot / static_cast<float>(n_embd) + eps);
    }
    __syncthreads();
    const float rinv = warp_sum[0];

    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        yr[i] = rr[i] * rinv * next_w[i];
    }
}

__global__ void k_set_int(int* dst, int val) { *dst = val; }

// Per-head RMSNorm on Q and K + interleaved (NORM) RoPE on sliding layers, plus append K/V to FP16 cache.
// Grid: (n_head + n_kv, T), Block: 64 threads (each thread handles 2 elements: pair (2*tid, 2*tid+1) for head_dim=128)
__global__ void k_qk_norm_rope_kv(float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
                                  const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                                  __half* __restrict__ cache_k, __half* __restrict__ cache_v,
                                  const int* __restrict__ d_pos, int max_seq, int n_head, int n_kv, int head_dim,
                                  float eps, float rope_base, bool use_rope, int sw_win,
                                  bool interleaved_rope = true) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x; // 0..63 for head_dim=128
    const bool is_q = (q != nullptr && h < n_head);
    const int kv_h = (q != nullptr) ? (h - n_head) : h;
    const int half_d = head_dim >> 1;
    const int i0 = interleaved_rope ? (2 * tid) : tid;
    const int i1 = interleaved_rope ? (2 * tid + 1) : (tid + half_d);

    float x0, x1;
    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        x0 = qr[i0];
        x1 = qr[i1];
    } else {
        const float* kr = k + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        x0 = kr[i0];
        x1 = kr[i1];
    }

    float sq = x0 * x0 + x1 * x1;
    __shared__ float warp_sq[2];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d);
    if (lane == 0) warp_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) warp_sq[0] = rsqrtf((warp_sq[0] + warp_sq[1]) / static_cast<float>(head_dim) + eps);
    __syncthreads();
    const float inv = warp_sq[0];

    const float* nw = is_q ? q_norm : k_norm;
    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        const float pos = static_cast<float>(pos0 + row);
        const float freq = 1.0f / powf(rope_base, static_cast<float>(2 * tid) / static_cast<float>(head_dim));
        const float angle = pos * freq;
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float rx0 = x0 * cs - x1 * sn;
        const float rx1 = x0 * sn + x1 * cs;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
        qr[i0] = x0;
        qr[i1] = x1;
    } else {
        const int abs_pos = pos0 + row;
        const int slot = (sw_win > 0) ? (abs_pos % sw_win) : abs_pos;
        const size_t dst_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
        cache_k[dst_off + i0] = __float2half_rn(x0);
        cache_k[dst_off + i1] = __float2half_rn(x1);
        const float* vr = v + (static_cast<size_t>(row) * n_kv + kv_h) * head_dim;
        cache_v[dst_off + i0] = __float2half_rn(vr[i0]);
        cache_v[dst_off + i1] = __float2half_rn(vr[i1]);
    }
}

// Causal (or non-causal) GQA attention: 1 warp (32 threads) per (head, row), 4 dims per thread (head_dim=128)
// Grid: (n_head, T), Block: 32
__global__ void k_gqa_attention(const float* __restrict__ q,
                                const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
                                float* __restrict__ out,
                                const int* __restrict__ d_pos, int n_head, int n_kv, int head_dim,
                                int sw_win, bool causal, float scale) {
    const int pos0 = *d_pos;
    const int h = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int kv_h = h / (n_head / n_kv);

    const float* qr = q + (static_cast<size_t>(row) * n_head + h) * head_dim;
    const float q0 = qr[lane];
    const float q1 = qr[lane + 32];
    const float q2 = qr[lane + 64];
    const float q3 = qr[lane + 96];

    const int q_pos = pos0 + row;
    const int k_end = causal ? (q_pos + 1) : pos0; // for non-causal draft, pos0 holds total ctx+block len
    const int k_beg = (sw_win > 0 && k_end > sw_win) ? (k_end - sw_win) : 0;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = k_beg; t < k_end; ++t) {
        const int slot = (sw_win > 0) ? (t % sw_win) : t;
        const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim;
        const float k0 = __half2float(cache_k[kv_off + lane]);
        const float k1 = __half2float(cache_k[kv_off + lane + 32]);
        const float k2 = __half2float(cache_k[kv_off + lane + 64]);
        const float k3 = __half2float(cache_k[kv_off + lane + 96]);

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
        const float s = dot * scale;

        const float m_new = fmaxf(m_max, s);
        const float alpha = expf(m_max - m_new);
        const float p = expf(s - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        const float v0 = __half2float(cache_v[kv_off + lane]);
        const float v1 = __half2float(cache_v[kv_off + lane + 32]);
        const float v2 = __half2float(cache_v[kv_off + lane + 64]);
        const float v3 = __half2float(cache_v[kv_off + lane + 96]);

        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        o2 = o2 * alpha + p * v2;
        o3 = o3 * alpha + p * v3;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* orow = out + (static_cast<size_t>(row) * n_head + h) * head_dim;
    orow[lane]      = o0 * inv_l;
    orow[lane + 32] = o1 * inv_l;
    orow[lane + 64] = o2 * inv_l;
    orow[lane + 96] = o3 * inv_l;
}

// GQA-tiled causal FlashAttention prefill for head_dim=128, n_head=32, n_kv=2 (group=16).
// Grid: ((T + 3) / 4, 2 * n_kv), Block: 256 (8 warps).
// Stages 32 KV tokens into shared memory once and reuses across 4 rows x 8 heads = 32 Q vectors.
__global__ void __launch_bounds__(256) k_gqa_flash_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, float scale) {
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_half = static_cast<int>(blockIdx.y);
    const int kv_h = kv_half >> 1;
    const int h_half = (kv_half & 1) * 8;
    const int group = n_head / n_kv; // 16
    const int h_base = kv_h * group + h_half;

    const int row = row_base + (warp >> 1);
    const int h_sub = (warp & 1) * 4;
    const bool row_ok = (row < T);

    float q0[4], q1[4], q2[4], q3[4];
    float o0[4] = {0.f, 0.f, 0.f, 0.f};
    float o1[4] = {0.f, 0.f, 0.f, 0.f};
    float o2[4] = {0.f, 0.f, 0.f, 0.f};
    float o3[4] = {0.f, 0.f, 0.f, 0.f};
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.f, 0.f, 0.f, 0.f};

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* qr = q + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            q0[j] = qr[lane];
            q1[j] = qr[lane + 32];
            q2[j] = qr[lane + 64];
            q3[j] = qr[lane + 96];
        }
    }

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][128];
    __shared__ __half s_v[32][128];

    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 32; idx += 256) {
            const int lt = idx >> 5;
            const int lc = idx & 31;
            const int t_abs = kt0 + lt;
            const int slot = (sw_win > 0) ? (t_abs % sw_win) : t_abs;
            const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 4;
            *reinterpret_cast<uint2*>(&s_k[lt][lc * 4]) = *reinterpret_cast<const uint2*>(cache_k + kv_off);
            *reinterpret_cast<uint2*>(&s_v[lt][lc * 4]) = *reinterpret_cast<const uint2*>(cache_v + kv_off);
        }
        __syncthreads();

        if (row_ok) {
            for (int lt = 0; lt < kt_len; ++lt) {
                const int t_abs = kt0 + lt;
                if (t_abs < my_k_beg || t_abs >= my_k_end) continue;
                const float k0 = __half2float(s_k[lt][lane]);
                const float k1 = __half2float(s_k[lt][lane + 32]);
                const float k2 = __half2float(s_k[lt][lane + 64]);
                const float k3 = __half2float(s_k[lt][lane + 96]);
                const float v0 = __half2float(s_v[lt][lane]);
                const float v1 = __half2float(s_v[lt][lane + 32]);
                const float v2 = __half2float(s_v[lt][lane + 64]);
                const float v3 = __half2float(s_v[lt][lane + 96]);

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float dot = q0[j] * k0 + q1[j] * k1 + q2[j] * k2 + q3[j] * k3;
                    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
                    const float s = dot * scale;
                    const float m_new = fmaxf(m_max[j], s);
                    const float alpha = expf(m_max[j] - m_new);
                    const float p = expf(s - m_new);
                    l_sum[j] = l_sum[j] * alpha + p;
                    m_max[j] = m_new;
                    o0[j] = o0[j] * alpha + p * v0;
                    o1[j] = o1[j] * alpha + p * v1;
                    o2[j] = o2[j] * alpha + p * v2;
                    o3[j] = o3[j] * alpha + p * v3;
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float inv_l = (l_sum[j] > 0.0f) ? (1.0f / l_sum[j]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * n_head + (h_base + h_sub + j)) * head_dim;
            out_r[lane]      = o0[j] * inv_l;
            out_r[lane + 32] = o1[j] * inv_l;
            out_r[lane + 64] = o2[j] * inv_l;
            out_r[lane + 96] = o3[j] * inv_l;
        }
    }
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3]));
#else
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#endif
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

__device__ __forceinline__ uint32_t pack_h2_raw(__half a, __half b) {
    __half2 h2 = __halves2half2(a, b);
    uint32_t u;
    memcpy(&u, &h2, sizeof(u));
    return u;
}

// Tensor Core (mma.m16n8k16) GQA-16:1 FlashAttention-2 prefill for head_dim=128, n_head=32, n_kv=2.
// Each warp handles 1 query token across all 16 query heads (M=16) simultaneously, keeping Q and P in registers.
// Grid: ((T + 3) / 4, n_kv), Block: 128 (4 warps).
__global__ void __launch_bounds__(128) k_gqa_flash_tc_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ cache_k, const __half* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, float scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int pos0 = *d_pos;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int tig = lane & 3;  // 0..3

    const int row_base = static_cast<int>(blockIdx.x) * 4;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * 16;
    const int row = row_base + warp;
    const bool row_ok = (row < T);

    // Load Q[16 heads, 128 dims] into packed half2 registers: 8 K-chunks of 16, 4 regs/chunk
    uint32_t qa[8][4] = {};
    if (row_ok) {
        const float* q0_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        const float* q1_ptr = q + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            const int d0 = kc * 16 + tig * 2;
            const int d1 = d0 + 8;
            qa[kc][0] = pack_h2(q0_ptr[d0], q0_ptr[d0 + 1]);
            qa[kc][1] = pack_h2(q1_ptr[d0], q1_ptr[d0 + 1]);
            qa[kc][2] = pack_h2(q0_ptr[d1], q0_ptr[d1 + 1]);
            qa[kc][3] = pack_h2(q1_ptr[d1], q1_ptr[d1 + 1]);
        }
    }

    float o_acc[16][4];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f; // m0 for head g, m1 for head g+8
    float l0 = 0.0f, l1 = 0.0f;

    const int q_pos = pos0 + row;
    const int my_k_end = q_pos + 1;
    const int my_k_beg = (sw_win > 0 && my_k_end > sw_win) ? (my_k_end - sw_win) : 0;

    const int tile_k_end = pos0 + min(T - 1, row_base + 3) + 1;
    const int min_q_pos = pos0 + row_base + 1;
    const int tile_k_beg = (sw_win > 0 && min_q_pos > sw_win) ? (min_q_pos - sw_win) : 0;

    __shared__ __half s_k[32][136];
    __shared__ __half s_v[32][136];

    for (int kt0 = tile_k_beg; kt0 < tile_k_end; kt0 += 32) {
        const int kt_len = min(32, tile_k_end - kt0);
        for (int idx = tid; idx < kt_len * 16; idx += 128) {
            const int lt = idx >> 4;   // 0..31
            const int lc = idx & 15;   // 0..15 -> 8 halfs each = 128
            const int t_abs = kt0 + lt;
            const int slot = (sw_win > 0) ? (t_abs % sw_win) : t_abs;
            const size_t kv_off = (static_cast<size_t>(slot) * n_kv + kv_h) * head_dim + lc * 8;
            *reinterpret_cast<uint4*>(&s_k[lt][lc * 8]) = *reinterpret_cast<const uint4*>(cache_k + kv_off);
            *reinterpret_cast<uint4*>(&s_v[lt][lc * 8]) = *reinterpret_cast<const uint4*>(cache_v + kv_off);
        }
        __syncthreads();

        if (row_ok) {
            // Compute S = Q * K^T for up to 32 KV tokens (4 N-tiles of 8)
            float s_tile[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
                const int kt_tok = nt * 8 + g;
                const bool kt_valid = (kt_tok < kt_len);
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    const int d0 = kc * 16 + tig * 2;
                    const int d1 = d0 + 8;
                    const uint32_t b0 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d0]) : 0u;
                    const uint32_t b1 = kt_valid ? *reinterpret_cast<const uint32_t*>(&s_k[kt_tok][d1]) : 0u;
                    mma_f16_m16n8k16(s_tile[nt], qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3], b0, b1);
                }
            }

            // Apply scale + causal/sliding mask and find row-wise max across all 32 tokens
            float tile_m0 = -1e30f, tile_m1 = -1e30f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int t0_abs = kt0 + nt * 8 + tig * 2;
                const int t1_abs = t0_abs + 1;
                const bool ok0 = (nt * 8 + tig * 2 < kt_len) && (t0_abs >= my_k_beg) && (t0_abs < my_k_end);
                const bool ok1 = (nt * 8 + tig * 2 + 1 < kt_len) && (t1_abs >= my_k_beg) && (t1_abs < my_k_end);
                s_tile[nt][0] = ok0 ? (s_tile[nt][0] * scale) : -1e30f;
                s_tile[nt][1] = ok1 ? (s_tile[nt][1] * scale) : -1e30f;
                s_tile[nt][2] = ok0 ? (s_tile[nt][2] * scale) : -1e30f;
                s_tile[nt][3] = ok1 ? (s_tile[nt][3] * scale) : -1e30f;
                tile_m0 = fmaxf(tile_m0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
            }
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xffffffffu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xffffffffu, tile_m1, 2));

            const float m0_new = fmaxf(m0, tile_m0);
            const float m1_new = fmaxf(m1, tile_m1);
            const float alpha0 = (m0_new > -1e20f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e20f) ? expf(m1 - m1_new) : 0.0f;

            float tile_l0 = 0.0f, tile_l1 = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = (s_tile[nt][0] > -1e20f) ? expf(s_tile[nt][0] - m0_new) : 0.0f;
                s_tile[nt][1] = (s_tile[nt][1] > -1e20f) ? expf(s_tile[nt][1] - m0_new) : 0.0f;
                s_tile[nt][2] = (s_tile[nt][2] > -1e20f) ? expf(s_tile[nt][2] - m1_new) : 0.0f;
                s_tile[nt][3] = (s_tile[nt][3] > -1e20f) ? expf(s_tile[nt][3] - m1_new) : 0.0f;
                tile_l0 += s_tile[nt][0] + s_tile[nt][1];
                tile_l1 += s_tile[nt][2] + s_tile[nt][3];
            }
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 1);
            tile_l0 += __shfl_xor_sync(0xffffffffu, tile_l0, 2);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 1);
            tile_l1 += __shfl_xor_sync(0xffffffffu, tile_l1, 2);

            l0 = l0 * alpha0 + tile_l0;
            l1 = l1 * alpha1 + tile_l1;
            m0 = m0_new;
            m1 = m1_new;

            // Rescale O accumulators
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
            }

            // Compute O += P * V for 2 K-chunks of 16 KV tokens (kt=0..15, kt=16..31)
#pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                const int k_base = kc * 16;
                if (k_base >= kt_len) break;
                const uint32_t pa0 = pack_h2(s_tile[kc * 2 + 0][0], s_tile[kc * 2 + 0][1]);
                const uint32_t pa1 = pack_h2(s_tile[kc * 2 + 0][2], s_tile[kc * 2 + 0][3]);
                const uint32_t pa2 = pack_h2(s_tile[kc * 2 + 1][0], s_tile[kc * 2 + 1][1]);
                const uint32_t pa3 = pack_h2(s_tile[kc * 2 + 1][2], s_tile[kc * 2 + 1][3]);
                const int kv0 = k_base + tig * 2;
                const int kv1 = kv0 + 8;
                const bool ok_kv0 = (kv0 + 1 < kt_len);
                const bool ok_kv0_single = (kv0 < kt_len);
                const bool ok_kv1 = (kv1 + 1 < kt_len);
                const bool ok_kv1_single = (kv1 < kt_len);
                const __half zero_h = __float2half(0.0f);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    const int d_col = dt * 8 + g;
                    const uint32_t b0 = ok_kv0 ? pack_h2_raw(s_v[kv0][d_col], s_v[kv0 + 1][d_col])
                                               : (ok_kv0_single ? pack_h2_raw(s_v[kv0][d_col], zero_h) : 0u);
                    const uint32_t b1 = ok_kv1 ? pack_h2_raw(s_v[kv1][d_col], s_v[kv1 + 1][d_col])
                                               : (ok_kv1_single ? pack_h2_raw(s_v[kv1][d_col], zero_h) : 0u);
                    mma_f16_m16n8k16(o_acc[dt], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (row_ok) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        float* out0 = out + (static_cast<size_t>(row) * n_head + (h_base + g)) * head_dim;
        float* out1 = out + (static_cast<size_t>(row) * n_head + (h_base + g + 8)) * head_dim;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d_col = dt * 8 + tig * 2;
            out0[d_col]     = o_acc[dt][0] * inv0;
            out0[d_col + 1] = o_acc[dt][1] * inv0;
            out1[d_col]     = o_acc[dt][2] * inv1;
            out1[d_col + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)head_dim; (void)sw_win; (void)scale;
#endif
}

__global__ void k_attn_gate(float* __restrict__ attn_out, const float* __restrict__ gate, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        attn_out[i] *= 1.0f / (1.0f + expf(-g));
    }
}

__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                         float* __restrict__ out, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void k_softcap_scale(float* __restrict__ logits, int total, float scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
    }
}

// Greedy argmax over vocab for T rows. Grid: (T), Block: 256
__global__ void k_argmax(const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = lr[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, d);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, d);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float fv = s_val[0];
        int fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        out_ids[row] = fi;
    }
}

__global__ void k_dflash_conv(const float* __restrict__ x, const float* __restrict__ delta,
                              const float* __restrict__ base, float* __restrict__ y,
                              int rows, int H, int side) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * H) return;
    const int b = i / H;
    const int c = i % H;
    const float* d = delta + static_cast<size_t>(b) * 1664 + side * 832 + (c >> 4);
    const float* bk = base + side * 2 * H + c;
    const float a = (bk[0] + d[0]) * x[i];
    const float p = (b == 0) ? 0.0f : ((bk[H] + d[416]) * x[i - H]);
    y[i] = a + p;
}

__global__ void k_add(float* __restrict__ x, const float* __restrict__ y, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += y[i];
}

struct DraftCand {
    float score;
    int32_t id;
};

// Top-16 per row over vocab for 15 draft rows (rows 1..15 of logits[15, vocab]).
// Grid: (15), Block: 256
__global__ void k_topk16(const float* __restrict__ logits, DraftCand* __restrict__ out, int vocab) {
    const int row = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    __shared__ DraftCand cand[16];
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    // Iteratively mask out the previously selected top-k using a simple 16-pass warp/block argmax
    // (vocab=202048 -> ~12 us for 15 rows).
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f;
        int bi = 0;
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            bool taken = false;
            for (int p = 0; p < k; ++p) {
                if (cand[p].id == i) { taken = true; break; }
            }
            if (!taken) {
                const float v = lr[i];
                if (v > bv) { bv = v; bi = i; }
            }
        }
        for (int d = 16; d > 0; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, d);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, d);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[warp] = bv; s_idx[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float fv = s_val[0];
            int fi = s_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) { fv = s_val[w]; fi = s_idx[w]; }
            }
            cand[k] = {fv, fi};
            out[row * 16 + k] = {fv, fi};
        }
        __syncthreads();
    }
}

// Bilinear selector scoring: Grid: (32, 15), Block: 256 (8 warps per block, 256 pairs per row)
__global__ void k_dflash_pairs(const __nv_bfloat16* __restrict__ pred_cb,
                               const __nv_bfloat16* __restrict__ succ_cb,
                               const DraftCand* __restrict__ cand,
                               const float* __restrict__ gate,
                               float* __restrict__ scores,
                               int anchor_id, int rank) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int pred_id = row ? cand[(row - 1) * 16 + (j >> 4)].id : anchor_id;
    const DraftCand succ = cand[row * 16 + (j & 15)];

    float v = 0.0f;
    for (int k = lane; k < rank; k += 32) {
        const float a = __bfloat162float(pred_cb[static_cast<size_t>(pred_id) * rank + k]) * gate[row * rank + k];
        v += a * __bfloat162float(succ_cb[static_cast<size_t>(succ.id) * rank + k]);
    }
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (lane == 0) scores[row * 256 + j] = succ.score + v;
}

__global__ void k_dflash_choose(const DraftCand* __restrict__ cand, const float* __restrict__ scores,
                                int32_t* __restrict__ out_ids, int anchor_id) {
    int last = 0;
    out_ids[0] = anchor_id;
    for (int r = 0; r < 15; ++r) {
        int best = 0;
        const float* a = scores + 256 * r + 16 * last;
        const DraftCand* c = cand + 16 * r;
        for (int i = 1; i < 16; ++i) {
            if (a[i] > a[best] || (a[i] == a[best] && c[i].id < c[best].id)) best = i;
        }
        out_ids[r + 1] = c[best].id;
        last = best;
    }
}

} // namespace strata::glimmer::kernels
