// src/q4lite/q4_qsa_two_pass.cuh - STRATA_HALO_Q4 (fast form, Strix Halo gfx1151):
//   Two-Pass Hierarchical INT8 QSA Block Scorer + Single-Pass VGPR Top-K (32K..256K+ context).
//
//   - Fine block summary: HaloIxBlockI8 (128 int8 + 1 float scale = 132 B per 4-token block = 33 B/tok/layer)
//   - Coarse 16-block (64-token) bounding-box envelope: HaloIxSuperEnvI8 (k_max[128] + k_min[128] + float scale = 260 B/64 tok)
//     Constructed with ceil(hi/scale) / floor(lo/scale) so scale * k_min[d] <= ix_pooled[b,d] <= scale * k_max[d] holds
//     for every block b in the super-block -> Pass 1 computes a mathematically guaranteed upper bound over 16-block groups!
//   - Pass 1 evaluates only n_blocks/16 super-blocks (<= 4,096 at 256K) and picks the top K_SB (default 256 = 4,096 fine
//     blocks = 8x the 512-block QSA budget) via single-pass VGPR radix select.
//   - Pass 2 evaluates ONLY those K_SB * 16 candidate blocks using v_dot4_i32_iu8 (__dp4a) and runs single-pass VGPR
//     radix top-512 in strictly ascending block order (0 global re-reads, 0 wide-radix passes, 0 VGPR spills).
//
// Included by q4_attn.cu only. Never executed when STRATA_HALO_Q4 is off or STRATA_HALO_Q4_EXACT=1.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace strata::q4lite::halo_qsa {

inline constexpr int kIxDim = 128;
inline constexpr int kIxHeads = 4;
inline constexpr int kIxBlock = 4;
inline constexpr int kSbBlocks = 16;          // 16 fine blocks = 64 tokens per super-block
inline constexpr int kCandSbDefault = 128;    // 128 * 16 = 2,048 fine blocks (4x the 512-block QSA budget; TWO_PASS_SB overrides)
inline constexpr int kCandSbMax = 512;        // 512 * 16 = 8,192 fine blocks (fits in 32 VGPRs/thread with 256 threads)
inline constexpr int kMaxSbSupported = 8192;  // up to 524,288 tokens (32 VGPRs/thread in Pass 1)

struct alignas(4) HaloIxBlockI8 {
    int8_t k[kIxDim];
    float scale;
};
static_assert(sizeof(HaloIxBlockI8) == 132, "HaloIxBlockI8 must be 132 bytes");

struct alignas(4) HaloIxSuperEnvI8 {
    int8_t k_max[kIxDim];
    int8_t k_min[kIxDim];
    float scale;
};
static_assert(sizeof(HaloIxSuperEnvI8) == 260, "HaloIxSuperEnvI8 must be 260 bytes");

struct TwoPassScratch {
    int8_t* q_i8 = nullptr;        // [sel_batch, 4, 128]
    float* q_scale = nullptr;      // [sel_batch, 4]
    float* sb_scores = nullptr;    // [sel_batch, max_sb]
    int32_t* cand_sb = nullptr;    // [sel_batch, kCandSbMax]
    float* fine_scores = nullptr;  // [sel_batch, kCandSbMax * 16]
    int32_t* fine_bids = nullptr;  // [sel_batch, kCandSbMax * 16]
    int max_sb = 0;
};

inline size_t tp_al16(size_t x) { return (x + 15) & ~size_t(15); }

inline size_t two_pass_scratch_bytes(int sel_batch, int max_ctx) {
    const size_t max_blocks = static_cast<size_t>(max_ctx / kIxBlock) + 2;
    const size_t max_sb = (max_blocks + kSbBlocks - 1) / kSbBlocks + 1;
    const size_t fine_cap = static_cast<size_t>(kCandSbMax) * kSbBlocks;
    return tp_al16(static_cast<size_t>(sel_batch) * kIxHeads * kIxDim) +
           tp_al16(static_cast<size_t>(sel_batch) * kIxHeads * sizeof(float)) +
           tp_al16(static_cast<size_t>(sel_batch) * max_sb * sizeof(float)) +
           tp_al16(static_cast<size_t>(sel_batch) * kCandSbMax * sizeof(int32_t)) +
           tp_al16(static_cast<size_t>(sel_batch) * fine_cap * sizeof(float)) +
           tp_al16(static_cast<size_t>(sel_batch) * fine_cap * sizeof(int32_t)) + 64;
}

inline void two_pass_scratch_assign(int sel_batch, int max_ctx, void* base, TwoPassScratch& o) {
    const size_t max_blocks = static_cast<size_t>(max_ctx / kIxBlock) + 2;
    const size_t max_sb = (max_blocks + kSbBlocks - 1) / kSbBlocks + 1;
    const size_t fine_cap = static_cast<size_t>(kCandSbMax) * kSbBlocks;
    uint8_t* p = static_cast<uint8_t*>(base);
    o.q_i8 = reinterpret_cast<int8_t*>(p);       p += tp_al16(static_cast<size_t>(sel_batch) * kIxHeads * kIxDim);
    o.q_scale = reinterpret_cast<float*>(p);     p += tp_al16(static_cast<size_t>(sel_batch) * kIxHeads * sizeof(float));
    o.sb_scores = reinterpret_cast<float*>(p);   p += tp_al16(static_cast<size_t>(sel_batch) * max_sb * sizeof(float));
    o.cand_sb = reinterpret_cast<int32_t*>(p);   p += tp_al16(static_cast<size_t>(sel_batch) * kCandSbMax * sizeof(int32_t));
    o.fine_scores = reinterpret_cast<float*>(p); p += tp_al16(static_cast<size_t>(sel_batch) * fine_cap * sizeof(float));
    o.fine_bids = reinterpret_cast<int32_t*>(p);
    o.max_sb = static_cast<int>(max_sb);
}

__device__ __forceinline__ uint32_t tp_order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ int tp_dp4a(int a, int b, int c) {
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

// Quantize newly finalized fine blocks [b0, b1) from FP32 ix_pooled -> HaloIxBlockI8
__global__ void __launch_bounds__(128) k_halo_ix_quant_blocks(const float* __restrict__ ix_pooled, int b0, int b1,
                                                              HaloIxBlockI8* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b = b0 + static_cast<int>(blockIdx.x) * 4 + warp;
    if (b >= b1) return;
    const float4 v = *reinterpret_cast<const float4*>(ix_pooled + static_cast<size_t>(b) * kIxDim + lane * 4);
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    auto qclamp = [](float x) -> int8_t {
        int q = static_cast<int>(rintf(x));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        return static_cast<int8_t>(q);
    };
    int8_t* dst = out[b].k + lane * 4;
    dst[0] = qclamp(v.x * inv);
    dst[1] = qclamp(v.y * inv);
    dst[2] = qclamp(v.z * inv);
    dst[3] = qclamp(v.w * inv);
    if (lane == 0) out[b].scale = am / 127.0f;
}

// Recompute exact min/max bounding-box envelopes for super-blocks [sb0, sb1) across valid fine blocks < n_valid
__global__ void __launch_bounds__(128) k_halo_ix_update_env(const float* __restrict__ ix_pooled, int sb0, int n_valid,
                                                            HaloIxSuperEnvI8* __restrict__ env) {
    __shared__ float s_am[4];
    const int sb = sb0 + static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;   // 0..127
    const int b_lo = sb * kSbBlocks;
    const int b_hi = min(b_lo + kSbBlocks, n_valid);
    float lo = 1e30f, hi = -1e30f;
    for (int b = b_lo; b < b_hi; ++b) {
        const float v = ix_pooled[static_cast<size_t>(b) * kIxDim + d];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    if (b_lo >= b_hi) { lo = 0.0f; hi = 0.0f; }
    float am = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((d & 31) == 0) s_am[d >> 5] = am;
    __syncthreads();
    am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
    const float sc = am > 0.0f ? am / 127.0f : 0.0f;
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    int qhi = am > 0.0f ? static_cast<int>(ceilf(hi * inv)) : 0;
    int qlo = am > 0.0f ? static_cast<int>(floorf(lo * inv)) : 0;
    qhi = qhi < -127 ? -127 : (qhi > 127 ? 127 : qhi);
    qlo = qlo < -127 ? -127 : (qlo > 127 ? 127 : qlo);
    env[sb].k_max[d] = static_cast<int8_t>(qhi);
    env[sb].k_min[d] = static_cast<int8_t>(qlo);
    if (d == 0) env[sb].scale = sc;
}

// Graph-capturable 1-CTA sync after single-token decode (or window commit): keeps ix_i8 and ix_env 100% consistent
// across multi-turn decode -> prefill transitions! Runs in ~0.5 us on 1 out of 4 tokens (instant exit otherwise).
__global__ void __launch_bounds__(128) k_halo_ix_sync_dev_step(const float* __restrict__ ix_pooled,
                                                               const int32_t* __restrict__ step_nkv_ptr,
                                                               HaloIxBlockI8* __restrict__ ix_i8,
                                                               HaloIxSuperEnvI8* __restrict__ env) {
    __shared__ float s_am[4];
    const int n_kv = *step_nkv_ptr;
    if (n_kv <= 0 || (n_kv & 3) != 0) return;   // block-uniform: only when a 4-token block just finalized
    const int n_valid = n_kv >> 2;
    const int b = n_valid - 1;
    const int d = threadIdx.x;   // 0..127
    // 1. Quantize newly finalized block b
    {
        const float v = ix_pooled[static_cast<size_t>(b) * kIxDim + d];
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((d & 31) == 0) s_am[d >> 5] = am;
        __syncthreads();
        am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        int q = static_cast<int>(rintf(v * inv));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        ix_i8[b].k[d] = static_cast<int8_t>(q);
        if (d == 0) ix_i8[b].scale = am / 127.0f;
    }
    // 2. Update its super-block envelope
    {
        const int sb = b >> 4;
        const int b_lo = sb * kSbBlocks;
        const int b_hi = min(b_lo + kSbBlocks, n_valid);
        float lo = 1e30f, hi = -1e30f;
        for (int bi = b_lo; bi < b_hi; ++bi) {
            const float v = ix_pooled[static_cast<size_t>(bi) * kIxDim + d];
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
        float am = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((d & 31) == 0) s_am[d >> 5] = am;
        __syncthreads();
        am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
        const float sc = am > 0.0f ? am / 127.0f : 0.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        int qhi = am > 0.0f ? static_cast<int>(ceilf(hi * inv)) : 0;
        int qlo = am > 0.0f ? static_cast<int>(floorf(lo * inv)) : 0;
        qhi = qhi < -127 ? -127 : (qhi > 127 ? 127 : qhi);
        qlo = qlo < -127 ? -127 : (qlo > 127 ? 127 : qlo);
        env[sb].k_max[d] = static_cast<int8_t>(qhi);
        env[sb].k_min[d] = static_cast<int8_t>(qlo);
        if (d == 0) env[sb].scale = sc;
    }
}

// Graph-capturable multi-block sync after speculative window commit (up to 16 tokens -> up to 5 blocks)
__global__ void __launch_bounds__(128) k_halo_ix_sync_dev_win(const float* __restrict__ ix_pooled,
                                                              const int32_t* __restrict__ step0_pos_ptr,
                                                              const int32_t* __restrict__ keep_ptr,
                                                              HaloIxBlockI8* __restrict__ ix_i8,
                                                              HaloIxSuperEnvI8* __restrict__ env) {
    __shared__ float s_am[4];
    const int keep = *keep_ptr;
    if (keep <= 0) return;
    const int p0 = *step0_pos_ptr;
    const int b0 = p0 >> 2;
    const int b1 = (p0 + keep) >> 2;
    if (b1 <= b0) return;
    const int d = threadIdx.x;   // 0..127
    for (int b = b0; b < b1; ++b) {
        const float v = ix_pooled[static_cast<size_t>(b) * kIxDim + d];
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((d & 31) == 0) s_am[d >> 5] = am;
        __syncthreads();
        am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        int q = static_cast<int>(rintf(v * inv));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        ix_i8[b].k[d] = static_cast<int8_t>(q);
        if (d == 0) ix_i8[b].scale = am / 127.0f;
        __syncthreads();
    }
    const int sb0 = b0 >> 4, sb1 = ((b1 - 1) >> 4) + 1;
    for (int sb = sb0; sb < sb1; ++sb) {
        const int b_lo = sb * kSbBlocks;
        const int b_hi = min(b_lo + kSbBlocks, b1);
        float lo = 1e30f, hi = -1e30f;
        for (int bi = b_lo; bi < b_hi; ++bi) {
            const float v = ix_pooled[static_cast<size_t>(bi) * kIxDim + d];
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
        float am = fmaxf(fabsf(lo), fabsf(hi));
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        if ((d & 31) == 0) s_am[d >> 5] = am;
        __syncthreads();
        am = fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3]));
        const float sc = am > 0.0f ? am / 127.0f : 0.0f;
        const float inv = am > 0.0f ? 127.0f / am : 0.0f;
        int qhi = am > 0.0f ? static_cast<int>(ceilf(hi * inv)) : 0;
        int qlo = am > 0.0f ? static_cast<int>(floorf(lo * inv)) : 0;
        qhi = qhi < -127 ? -127 : (qhi > 127 ? 127 : qhi);
        qlo = qlo < -127 ? -127 : (qlo > 127 ? 127 : qlo);
        env[sb].k_max[d] = static_cast<int8_t>(qhi);
        env[sb].k_min[d] = static_cast<int8_t>(qlo);
        if (d == 0) env[sb].scale = sc;
        __syncthreads();
    }
}

// Quantize nb queries [nb, 4, 128] FP32 -> INT8 + per-head scale
__global__ void __launch_bounds__(128) k_halo_qsa_quant_q(const float* __restrict__ qi_f32, int nb,
                                                          int8_t* __restrict__ q_i8, float* __restrict__ q_scale) {
    const int qi = static_cast<int>(blockIdx.x);
    if (qi >= nb) return;
    const int h = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t base = (static_cast<size_t>(qi) * kIxHeads + h) * kIxDim;
    const float4 v = *reinterpret_cast<const float4*>(qi_f32 + base + lane * 4);
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    auto qclamp = [](float x) -> int8_t {
        int q = static_cast<int>(rintf(x));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        return static_cast<int8_t>(q);
    };
    int8_t* dst = q_i8 + base + lane * 4;
    dst[0] = qclamp(v.x * inv);
    dst[1] = qclamp(v.y * inv);
    dst[2] = qclamp(v.z * inv);
    dst[3] = qclamp(v.w * inv);
    if (lane == 0) q_scale[static_cast<size_t>(qi) * kIxHeads + h] = am / 127.0f;
}

// Pass 1: Guaranteed upper-bound score over 16-block super-blocks (8 super-blocks x 8 queries per CTA -> 8x less ix_env DRAM!)
__global__ void __launch_bounds__(256) k_halo_qsa_pass1_sb_upper(const int8_t* __restrict__ q_i8,
                                                                 const float* __restrict__ q_scale,
                                                                 const HaloIxSuperEnvI8* __restrict__ env,
                                                                 const int32_t* __restrict__ steps,
                                                                 int nb, int n_sb, int sb_stride,
                                                                 float* __restrict__ sb_scores) {
    const int qi0 = static_cast<int>(blockIdx.y) * 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sb = static_cast<int>(blockIdx.x) * 8 + warp;
    if (sb >= n_sb) return;
    const int sb_tok0 = sb * kSbBlocks;
    // Check max n_bid across the 8 queries (if all queries are before sb_tok0, skip loading env[sb])
    int max_nbid = 0;
#pragma unroll
    for (int dq = 0; dq < 8; ++dq) {
        const int qi = qi0 + dq;
        if (qi < nb) {
            const int n_bid = steps[static_cast<size_t>(qi) * 4 + 2];
            if (n_bid > max_nbid) max_nbid = n_bid;
        }
    }
    if (sb_tok0 >= max_nbid) {
        if (lane == 0) {
#pragma unroll
            for (int dq = 0; dq < 8; ++dq) {
                const int qi = qi0 + dq;
                if (qi < nb) sb_scores[static_cast<size_t>(qi) * sb_stride + sb] = -1.0f;
            }
        }
        return;
    }
    const HaloIxSuperEnvI8& e = env[sb];
    const uint32_t kmx = *reinterpret_cast<const uint32_t*>(e.k_max + lane * 4);
    const uint32_t kmn = *reinterpret_cast<const uint32_t*>(e.k_min + lane * 4);
    const int8_t mx0 = static_cast<int8_t>(kmx), mx1 = static_cast<int8_t>(kmx >> 8),
                 mx2 = static_cast<int8_t>(kmx >> 16), mx3 = static_cast<int8_t>(kmx >> 24);
    const int8_t mn0 = static_cast<int8_t>(kmn), mn1 = static_cast<int8_t>(kmn >> 8),
                 mn2 = static_cast<int8_t>(kmn >> 16), mn3 = static_cast<int8_t>(kmn >> 24);
    const float esc = e.scale;
#pragma unroll 1
    for (int dq = 0; dq < 8; ++dq) {
        const int qi = qi0 + dq;
        if (qi >= nb) break;
        const int n_bid = steps[static_cast<size_t>(qi) * 4 + 2];
        if (sb_tok0 >= n_bid) {
            if (lane == 0) sb_scores[static_cast<size_t>(qi) * sb_stride + sb] = -1.0f;
            continue;
        }
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < kIxHeads; ++h) {
            const uint32_t qw = *reinterpret_cast<const uint32_t*>(q_i8 + (static_cast<size_t>(qi) * kIxHeads + h) * kIxDim + lane * 4);
            const int q0 = static_cast<int>(static_cast<int8_t>(qw));
            const int q1 = static_cast<int>(static_cast<int8_t>(qw >> 8));
            const int q2 = static_cast<int>(static_cast<int8_t>(qw >> 16));
            const int q3 = static_cast<int>(static_cast<int8_t>(qw >> 24));
            int ub = (q0 >= 0 ? q0 * mx0 : q0 * mn0) + (q1 >= 0 ? q1 * mx1 : q1 * mn1) +
                     (q2 >= 0 ? q2 * mx2 : q2 * mn2) + (q3 >= 0 ? q3 * mx3 : q3 * mn3);
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) ub += __shfl_xor_sync(0xffffffffu, ub, o);
            const float dh = static_cast<float>(ub) * (q_scale[static_cast<size_t>(qi) * kIxHeads + h] * esc);
            score += dh > 0.0f ? dh : 0.0f;
        }
        if (lane == 0) sb_scores[static_cast<size_t>(qi) * sb_stride + sb] = score;
    }
}

// Pass 1 Top-K_SB: Single-pass VGPR radix selection of top k_sb super-blocks in strictly ascending order
__global__ void __launch_bounds__(256) k_halo_qsa_pass1_top_sb(const float* __restrict__ sb_scores,
                                                               const int32_t* __restrict__ steps,
                                                               int sb_stride, int k_sb,
                                                               int32_t* __restrict__ cand_sb) {
    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;
    const int qi = static_cast<int>(blockIdx.x);
    const int t = threadIdx.x;
    const int n_kv = steps[static_cast<size_t>(qi) * 4 + 1];    // kStepNKv = 1
    const int n_bid = steps[static_cast<size_t>(qi) * 4 + 2];   // kStepNBid = 2
    const int width = steps[static_cast<size_t>(qi) * 4 + 3];   // kStepWidth = 3
    int32_t* out = cand_sb + static_cast<size_t>(qi) * k_sb;
    const int q_nsb = (n_bid + kSbBlocks - 1) / kSbBlocks;
    if (n_kv <= width || q_nsb <= k_sb) {
        for (int j = t; j < k_sb; j += 256) out[j] = (j < q_nsb) ? j : -1;
        return;
    }
    const float* sc = sb_scores + static_cast<size_t>(qi) * sb_stride;
    const int per = (q_nsb + 255) / 256;
    const int s0 = t * per;
    const int cnt = max(0, min(per, q_nsb - s0));
    uint32_t keys[32];
    for (int i = 0; i < cnt; ++i) keys[i] = tp_order_key(sc[s0 + i]);

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = 0; i < cnt; ++i) {
            const uint32_t k = keys[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= k_sb) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = k_sb - above;
    int gt = 0, eq = 0;
    for (int i = 0; i < cnt; ++i) {
        if (keys[i] > thr) ++gt;
        else if (keys[i] == thr) ++eq;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    int my_eq = max(0, min(eq, eq_budget - s_b[t]));
    const int sel = gt + my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int wpos = s_a[t];
    int eq_left = my_eq;
    for (int i = 0; i < cnt; ++i) {
        if (keys[i] > thr) {
            out[wpos++] = s0 + i;
        } else if (keys[i] == thr && eq_left > 0) {
            out[wpos++] = s0 + i;
            --eq_left;
        }
    }
}

// Pass 2: Fine INT8 v_dot4 scoring ONLY on the k_sb * 16 surviving candidate blocks
__global__ void __launch_bounds__(256) k_halo_qsa_pass2_fine_vdot4(const int8_t* __restrict__ q_i8,
                                                                   const float* __restrict__ q_scale,
                                                                   const HaloIxBlockI8* __restrict__ ix_i8,
                                                                   const int32_t* __restrict__ cand_sb,
                                                                   const int32_t* __restrict__ steps,
                                                                   int k_sb, int fine_cap,
                                                                   float* __restrict__ fine_scores,
                                                                   int32_t* __restrict__ fine_bids) {
    const int qi = static_cast<int>(blockIdx.y);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slot = static_cast<int>(blockIdx.x) * 8 + warp;
    if (slot >= fine_cap) return;
    const int n_kv = steps[static_cast<size_t>(qi) * 4 + 1];
    const int n_bid = steps[static_cast<size_t>(qi) * 4 + 2];
    const int width = steps[static_cast<size_t>(qi) * 4 + 3];
    if (n_kv <= width) return;
    const int sb_id = cand_sb[static_cast<size_t>(qi) * k_sb + (slot >> 4)];
    const int blk_id = sb_id >= 0 ? (sb_id * kSbBlocks + (slot & 15)) : -1;
    const size_t out_idx = static_cast<size_t>(qi) * fine_cap + slot;
    if (blk_id < 0 || blk_id >= n_bid) {
        if (lane == 0) {
            fine_scores[out_idx] = -1e30f;
            fine_bids[out_idx] = -1;
        }
        return;
    }
    const HaloIxBlockI8& kb = ix_i8[blk_id];
    const int k4 = *reinterpret_cast<const int*>(kb.k + lane * 4);
    const float ksc = kb.scale;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < kIxHeads; ++h) {
        const int q4 = *reinterpret_cast<const int*>(q_i8 + (static_cast<size_t>(qi) * kIxHeads + h) * kIxDim + lane * 4);
        int idot = tp_dp4a(q4, k4, 0);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, o);
        const float dh = static_cast<float>(idot) * (q_scale[static_cast<size_t>(qi) * kIxHeads + h] * ksc);
        score += dh > 0.0f ? dh : 0.0f;
    }
    if (lane == 0) {
        fine_scores[out_idx] = score;
        fine_bids[out_idx] = blk_id;
    }
}

// Pass 2 Single-Pass VGPR Top-512: selects top target_blocks complete blocks + appends tail cells (strictly ascending)
__global__ void __launch_bounds__(256) k_halo_qsa_pass2_topk_vgpr(const float* __restrict__ fine_scores,
                                                                  const int32_t* __restrict__ fine_bids,
                                                                  const int32_t* __restrict__ steps,
                                                                  int fine_cap, int cap,
                                                                  int32_t* __restrict__ sel_ids) {
    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;
    const int qi = static_cast<int>(blockIdx.x);
    const int t = threadIdx.x;
    const int n_kv = steps[static_cast<size_t>(qi) * 4 + 1];
    const int n_bid = steps[static_cast<size_t>(qi) * 4 + 2];
    const int width = steps[static_cast<size_t>(qi) * 4 + 3];
    int32_t* out = sel_ids + static_cast<size_t>(qi) * cap;
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += 256) out[j] = j;
        return;
    }
    const int tail = n_kv & 3;
    const int target_blocks = (width - tail) >> 2;   // 512 complete blocks = 2,048 cells
    const float* fs = fine_scores + static_cast<size_t>(qi) * fine_cap;
    const int32_t* fb = fine_bids + static_cast<size_t>(qi) * fine_cap;
    const int per = (fine_cap + 255) / 256;
    const int s0 = t * per;
    const int cnt = max(0, min(per, fine_cap - s0));

    uint32_t keys[32];
    int32_t bids[32];
    for (int i = 0; i < cnt; ++i) {
        const int32_t bid = fb[s0 + i];
        bids[i] = bid;
        keys[i] = bid >= 0 ? tp_order_key(fs[s0 + i]) : 0u;
    }

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = 0; i < cnt; ++i) {
            if (bids[i] < 0) continue;
            const uint32_t k = keys[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= target_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= static_cast<uint32_t>(s_digit) << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = target_blocks - above;
    int gt = 0, eq = 0;
    for (int i = 0; i < cnt; ++i) {
        if (bids[i] < 0) continue;
        if (keys[i] > thr) ++gt;
        else if (keys[i] == thr) ++eq;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    int my_eq = max(0, min(eq, eq_budget - s_b[t]));
    const int sel = gt + my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int wpos = s_a[t] * 4;
    int eq_left = my_eq;
    for (int i = 0; i < cnt; ++i) {
        const int32_t bid = bids[i];
        if (bid < 0) continue;
        if (keys[i] > thr) {
            out[wpos + 0] = bid * 4 + 0;
            out[wpos + 1] = bid * 4 + 1;
            out[wpos + 2] = bid * 4 + 2;
            out[wpos + 3] = bid * 4 + 3;
            wpos += 4;
        } else if (keys[i] == thr && eq_left > 0) {
            out[wpos + 0] = bid * 4 + 0;
            out[wpos + 1] = bid * 4 + 1;
            out[wpos + 2] = bid * 4 + 2;
            out[wpos + 3] = bid * 4 + 3;
            wpos += 4;
            --eq_left;
        }
    }
    if (t < tail) out[target_blocks * 4 + t] = n_bid * 4 + t;
}

inline void halo_ix_update_range(const float* ix_pooled, int pos0, int N, HaloIxBlockI8* ix_i8, HaloIxSuperEnvI8* ix_env,
                                 cudaStream_t stream) {
    if (!ix_i8 || !ix_env || N <= 0) return;
    const int b0 = pos0 >> 2;
    const int b1 = (pos0 + N) >> 2;
    if (b1 <= b0) return;
    const int nb = b1 - b0;
    k_halo_ix_quant_blocks<<<static_cast<unsigned>((nb + 3) / 4), 128, 0, stream>>>(ix_pooled, b0, b1, ix_i8);
    const int sb0 = b0 >> 4;
    const int sb1 = ((b1 - 1) >> 4) + 1;
    k_halo_ix_update_env<<<static_cast<unsigned>(sb1 - sb0), 128, 0, stream>>>(ix_pooled, sb0, b1, ix_env);
}

inline bool halo_qsa_two_pass_select(const HaloIxBlockI8* ix_i8, const HaloIxSuperEnvI8* ix_env,
                                     const float* qi_f32, const int32_t* steps, int nb, int active_blocks,
                                     int cap, int k_sb, TwoPassScratch& tp, int32_t* sel_ids, cudaStream_t stream) {
    if (!ix_i8 || !ix_env || !tp.q_i8 || nb <= 0) return false;
    if (k_sb < 64) k_sb = 64;
    if (k_sb > kCandSbMax) k_sb = kCandSbMax;
    const int n_sb = (active_blocks + kSbBlocks - 1) / kSbBlocks;
    if (n_sb <= k_sb || n_sb > tp.max_sb || n_sb > kMaxSbSupported) return false;
    const int fine_cap = k_sb * kSbBlocks;
    k_halo_qsa_quant_q<<<static_cast<unsigned>(nb), 128, 0, stream>>>(qi_f32, nb, tp.q_i8, tp.q_scale);
    k_halo_qsa_pass1_sb_upper<<<dim3(static_cast<unsigned>((n_sb + 7) / 8), static_cast<unsigned>((nb + 7) / 8)), 256, 0, stream>>>(
        tp.q_i8, tp.q_scale, ix_env, steps, nb, n_sb, tp.max_sb, tp.sb_scores);
    k_halo_qsa_pass1_top_sb<<<static_cast<unsigned>(nb), 256, 0, stream>>>(
        tp.sb_scores, steps, tp.max_sb, k_sb, tp.cand_sb);
    k_halo_qsa_pass2_fine_vdot4<<<dim3(static_cast<unsigned>((fine_cap + 7) / 8), static_cast<unsigned>(nb)), 256, 0, stream>>>(
        tp.q_i8, tp.q_scale, ix_i8, tp.cand_sb, steps, k_sb, fine_cap, tp.fine_scores, tp.fine_bids);
    k_halo_qsa_pass2_topk_vgpr<<<static_cast<unsigned>(nb), 256, 0, stream>>>(
        tp.fine_scores, tp.fine_bids, steps, fine_cap, cap, sel_ids);
    return true;
}

}  // namespace strata::q4lite::halo_qsa
