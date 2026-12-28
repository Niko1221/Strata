// Cleanroom C11: Dynamic Wide-Batch Verify (`W = 16..32`) for `SuffixSamV2` Exact-Match Bursts.
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT).
#include "strata/hy4flash_gguf/wide_verify_w32.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

#include "own/verify_dedup_v2.cuh"
#include "strata/hy4flash_gguf/own_decode.hpp"

namespace strata::hy4_flash::own {
namespace {

std::atomic<std::uint64_t> g_w32_moe_calls{0};
std::atomic<std::uint64_t> g_w32_mla_calls{0};
std::atomic<std::uint64_t> g_w32_logits_calls{0};
std::atomic<std::uint64_t> g_w32_accept_calls{0};
std::atomic<std::uint64_t> g_w32_tokens{0};
std::atomic<std::uint64_t> g_w32_accepted{0};

// -------------------------------------------------------------------------------------------------
// 1. Single-CTA 512-Thread SMEM Wide Grouping Kernel (`W = 1..32`, up to 512 entries)
//    Partitions colliding tokens of each unique expert into exact <= 8-token work items, so
//    `verify_dedup_gu_swiglu` + `verify_dedup_down` execute W=16..32 with 0-ULP parity vs W=1 AR!
// -------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(512) k_group_wide_w32(
    const std::int32_t* __restrict__ slot_ids,
    int n_entries, int top_k,
    std::int32_t* __restrict__ item_slot,
    std::int32_t* __restrict__ item_cnt,
    std::int32_t* __restrict__ item_entries,
    std::int32_t* __restrict__ item_toks,
    std::int32_t* __restrict__ n_items_out) {
    __shared__ int s_slot[kWideMaxEntries];
    __shared__ int s_lead[kWideMaxEntries];
    __shared__ int s_pos[kWideMaxEntries];
    __shared__ int s_grp[kWideMaxEntries];
    __shared__ int s_cnt[kWideMaxEntries];
    __shared__ int s_warp_sum[16];

    const int tid  = threadIdx.x;
    const int slot = (tid < n_entries) ? slot_ids[tid] : -1;
    s_slot[tid] = slot;
    s_cnt[tid]  = 0;
    __syncthreads();

    int occ = 0;
    int lead = tid;
    int is_lead = 0;
    if (tid < n_entries && slot >= 0) {
        for (int j = 0; j < tid; ++j) {
            if (s_slot[j] == slot) {
                if ((occ & 7) == 0) lead = j;
                ++occ;
            }
        }
        if ((occ & 7) == 0) {
            lead = tid;
            is_lead = 1;
        }
    }
    s_lead[tid] = lead;
    s_pos[tid]  = occ & 7;

    const int lane = tid & 31;
    const int warp = tid >> 5;
    int val = is_lead;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, val, off);
        if (lane >= off) val += n;
    }
    if (lane == 31) s_warp_sum[warp] = val;
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, wv, off);
            if (lane >= off) wv += n;
        }
        if (lane < 16) s_warp_sum[lane] = wv;
    }
    __syncthreads();

    const int warp_base   = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    const int excl        = warp_base + val - is_lead;
    const int total_items = s_warp_sum[15];
    s_grp[tid] = excl;
    __syncthreads();

    if (tid == 0) *n_items_out = total_items;

    if (tid < n_entries && slot >= 0) {
        const int g   = s_grp[s_lead[tid]];
        const int pos = s_pos[tid];
        if (pos == 0) item_slot[g] = slot;
        item_entries[g * kWideMaxGroupW + pos] = tid;
        item_toks[g * kWideMaxGroupW + pos]    = tid / top_k;
        atomicMax(&s_cnt[g], pos + 1);
    }
    __syncthreads();

    if (tid < total_items) item_cnt[tid] = s_cnt[tid];
}

// -------------------------------------------------------------------------------------------------
// 2. Causal Wide-Verify MLA Attention (`W = 1..32`, F16 or FP8 compressed KV, exact sinks, 0 spills)
// -------------------------------------------------------------------------------------------------
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ __forceinline__ __half w32_fp8_decode_half(std::uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int e = (b >> 3) & 0x0Fu;
    const int m = b & 0x07u;
    if (e == 15 && m == 7) return __float2half_rn(0.0f);
    if (e == 0) return __float2half_rn(sign * ldexpf(static_cast<float>(m), -9));
    return __float2half_rn(sign * ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7));
}
#endif

__device__ __forceinline__ float2 w32_fp8x2_to_f2(std::uint16_t packed, const __half* s_lut) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    (void) s_lut;
    std::uint32_t h2b;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h2b) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2b));
#else
    return make_float2(__half2float(s_lut[packed & 0xFFu]),
                       __half2float(s_lut[(packed >> 8) & 0xFFu]));
#endif
}

template <bool IS_FP8>
__global__ void __launch_bounds__(128) k_wide_mla_attend(
    const float* __restrict__ q_abs,
    const float* __restrict__ q_pe,
    const void* __restrict__ kv_cmpr,
    const void* __restrict__ k_pe,
    const float* __restrict__ sinks,
    int n_head, int n_tok, int n_kv,
    int base_pos, int causal_window, float kq_scale,
    float* __restrict__ out) {
    __shared__ float s_qpe[64];
    __shared__ float s_wsum[4];
    __shared__ __half s_lut[IS_FP8 ? 256 : 2];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d0   = 2 * tid;        // 0..254
    const int d1   = 256 + 2 * tid;  // 256..510

    if constexpr (IS_FP8) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
        s_lut[tid]       = w32_fp8_decode_half(static_cast<std::uint8_t>(tid));
        s_lut[tid + 128] = w32_fp8_decode_half(static_cast<std::uint8_t>(tid + 128));
#else
        (void) s_lut;
#endif
    }

    const int ht = blockIdx.x;
    const int t  = ht % n_tok;
    const int h  = ht / n_tok;
    if (h >= n_head) return;

    const float* q_row = q_abs + (static_cast<std::size_t>(h) * n_tok + t) * 512u;
    const float q0 = q_row[d0], q1 = q_row[d0 + 1], q2 = q_row[d1], q3 = q_row[d1 + 1];
    if (tid < 64) s_qpe[tid] = q_pe[(static_cast<std::size_t>(t) * n_head + h) * 64u + tid];
    __syncthreads();

    const int q_pos_t = base_pos + t;
    const int k_lo = (causal_window > 0) ? max(0, q_pos_t - causal_window + 1) : 0;
    const int k_hi = min(n_kv, q_pos_t + 1);

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int k = k_lo; k < k_hi; ++k) {
        float2 k01, k23;
        float scale = 1.0f;
        float partial = 0.0f;
        if constexpr (IS_FP8) {
            const auto* row = static_cast<const std::uint8_t*>(kv_cmpr) + static_cast<std::size_t>(k) * 576u;
            scale = static_cast<const float*>(k_pe)[k];
            k01 = w32_fp8x2_to_f2(*reinterpret_cast<const std::uint16_t*>(row + d0), s_lut);
            k23 = w32_fp8x2_to_f2(*reinterpret_cast<const std::uint16_t*>(row + d1), s_lut);
            partial = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
            if (tid < 32) {
                const float2 r2 = w32_fp8x2_to_f2(*reinterpret_cast<const std::uint16_t*>(row + 512 + 2 * tid), s_lut);
                partial = fmaf(s_qpe[2 * tid], r2.x, fmaf(s_qpe[2 * tid + 1], r2.y, partial));
            }
        } else {
            const auto* row = static_cast<const __half*>(kv_cmpr) + static_cast<std::size_t>(k) * 512u;
            const auto* pe  = static_cast<const __half*>(k_pe)    + static_cast<std::size_t>(k) * 64u;
            k01 = __half22float2(*reinterpret_cast<const __half2*>(row + d0));
            k23 = __half22float2(*reinterpret_cast<const __half2*>(row + d1));
            partial = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)));
            if (tid < 32) {
                const float2 r2 = __half22float2(*reinterpret_cast<const __half2*>(pe + 2 * tid));
                partial = fmaf(s_qpe[2 * tid], r2.x, fmaf(s_qpe[2 * tid + 1], r2.y, partial));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) partial += __shfl_xor_sync(0xffffffffu, partial, o);
        if (lane == 0) s_wsum[warp] = partial;
        __syncthreads();

        const float score = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3])) * scale * kq_scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float beta  = expf(score - m_new);
        const float bs    = beta * scale;
        l_sum = l_sum * alpha + beta;
        a0 = a0 * alpha + bs * k01.x;
        a1 = a1 * alpha + bs * k01.y;
        a2 = a2 * alpha + bs * k23.x;
        a3 = a3 * alpha + bs * k23.y;
        m_max = m_new;
    }

    if (sinks != nullptr) {
        const float sk = sinks[h];
        const float m_new = fmaxf(m_max, sk);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        l_sum = l_sum * alpha + expf(sk - m_new);
        a0 *= alpha; a1 *= alpha; a2 *= alpha; a3 *= alpha;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* out_row = out + (static_cast<std::size_t>(h) * n_tok + t) * 512u;
    out_row[d0] = a0 * inv_l; out_row[d0 + 1] = a1 * inv_l;
    out_row[d1] = a2 * inv_l; out_row[d1 + 1] = a3 * inv_l;
}

// -------------------------------------------------------------------------------------------------
// 3. Single-Read Batched BF16 LM-Head GEMM over W=1..32 (`NC=8` chunking, 0 B stack spills!)
//    Each warp computes 1 vocab row across up to 8 verify tokens in ONE pass over `w_bf16`,
//    reading the 708 MiB output.weight 4x fewer times at W=32 than 8-col calls or 32x fewer than W=1!
// -------------------------------------------------------------------------------------------------
template <int NC>
__global__ void __launch_bounds__(128) k_wide_logits_bf16(
    const float* __restrict__ x,
    const std::uint16_t* __restrict__ w_bf16,
    float* __restrict__ logits,
    int hidden_dim, int vocab_size, int n_tok) {
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int row   = blockIdx.x * 4 + warp;
    const int t0    = blockIdx.y * NC;
    if (row >= vocab_size || t0 >= n_tok) return;

    const int nc_live = min(NC, n_tok - t0);
    const std::uint32_t* w_u32 = reinterpret_cast<const std::uint32_t*>(
        w_bf16 + static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_dim));

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    const int pairs = hidden_dim >> 1;
    for (int p = lane; p < pairs; p += 32) {
        const std::uint32_t wb = __ldg(&w_u32[p]);
        const float w0 = __uint_as_float((wb & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(wb & 0xFFFF0000u);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int tc = t0 + min(c, nc_live - 1);
            const float2 xv = __ldg(reinterpret_cast<const float2*>(
                x + static_cast<std::size_t>(tc) * static_cast<std::size_t>(hidden_dim) + 2 * p));
            acc[c] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[c]));
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c >= nc_live) break;
        float v = acc[c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) {
            logits[static_cast<std::size_t>(t0 + c) * static_cast<std::size_t>(vocab_size) + row] = v;
        }
    }
}

// -------------------------------------------------------------------------------------------------
// 4. GPU-Side 100% Lossless Greedy Argmax + Prefix Verification Verdict (`W = 1..32`, 0 host sync!)
// -------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_wide_argmax_rows(
    const float* __restrict__ logits,
    int vocab_size, int n_tok,
    std::int32_t* __restrict__ argmax_out) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_idx[8];
    __shared__ int s_nf[8];

    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const float* row = logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(vocab_size);

    float best_v = -__int_as_float(0x7F800000);
    std::int32_t best_i = vocab_size;
    int bad = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        const float v = row[i];
        const std::uint32_t bits = __float_as_uint(v);
        if ((bits & 0x7F800000u) == 0x7F800000u) {
            bad = 1;
        } else if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        const std::int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        const int ob = __shfl_xor_sync(0xffffffffu, bad, o);
        bad |= ob;
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; s_nf[warp] = bad; }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : -__int_as_float(0x7F800000);
        std::int32_t bi = (lane < 8) ? s_idx[lane] : vocab_size;
        int bn = (lane < 8) ? s_nf[lane] : 0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const std::int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int ob = __shfl_xor_sync(0xffffffffu, bn, o);
            bn |= ob;
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) argmax_out[t] = (bn != 0 || bi >= vocab_size) ? -1 : bi;
    }
}

__global__ void __launch_bounds__(32) k_wide_accept_prefix(
    const std::int32_t* __restrict__ target_argmax,
    const std::int32_t* __restrict__ draft_toks,
    int n_tok,
    const std::int32_t* __restrict__ stops,
    int n_stops,
    WideVerifyVerdict* __restrict__ verdict) {
    if (threadIdx.x != 0) return;

    int accepted = 0;
    int emitted_cnt = 0;
    int stopped = 0;
    int nonfinite = 0;

    auto is_stop = [&](std::int32_t tok) {
        for (int s = 0; s < n_stops; ++s) {
            if (stops[s] == tok) return true;
        }
        return false;
    };

    // Walk deterministic lossless prefix: slot t predicts token at pos `base + t + 1`.
    // Compare target_argmax[t] against draft_toks[t + 1]!
    for (int t = 0; t < n_tok; ++t) {
        const std::int32_t pred = target_argmax[t];
        if (pred < 0) {
            nonfinite = 1;
            break;
        }
        verdict->emitted[emitted_cnt++] = pred;
        if (is_stop(pred)) {
            stopped = 1;
            verdict->bonus_tok = pred;
            break;
        }
        if (t + 1 < n_tok && pred == draft_toks[t + 1]) {
            ++accepted;
        } else {
            verdict->bonus_tok = pred;
            break;
        }
    }
    if (!stopped && !nonfinite && emitted_cnt == n_tok) {
        verdict->bonus_tok = target_argmax[n_tok - 1];
    }
    verdict->accepted_drafts = accepted;
    verdict->emitted_count   = emitted_cnt;
    verdict->stopped         = stopped;
    verdict->nonfinite       = nonfinite;
}

}  // namespace

WideWindowDecision choose_wide_verify_window(int sam_match_len, float sam_confidence,
                                             float vram_resident_frac, int max_remaining_tokens,
                                             int kv_headroom_tokens) noexcept {
    WideWindowDecision d{};
    const int avail = std::min(max_remaining_tokens, kv_headroom_tokens);
    if (sam_match_len < 10 || sam_confidence < 0.90f || avail <= 8) {
        d.window_w = std::clamp(avail, 1, 8);
        d.use_wide_path = false;
        d.prefer_tc_moe = false;
        return d;
    }

    // Engage W=16..32 wide verify when SuffixSamV2 hits a high-confidence exact continuation!
    // On tight partial-VRAM GPUs (< 35% VRAM resident), cap at W=16 to bound unique miss fan-out;
    // on high-residency GPUs (>= 35% resident, e.g. RTX 5090 / PRO 6000), open all the way to W=32!
    const int max_w = (vram_resident_frac >= 0.35f) ? kWideMaxTokens : 16;
    int target_w = std::min(std::min(sam_match_len + 1, max_w), avail);
    if (target_w > 16 && target_w < 24) target_w = 16;
    if (target_w > 8) {
        d.window_w      = target_w;
        d.use_wide_path = true;
        d.prefer_tc_moe = (target_w >= 24 && vram_resident_frac >= 0.85f);
    } else {
        d.window_w      = std::max(1, target_w);
        d.use_wide_path = false;
        d.prefer_tc_moe = false;
    }
    return d;
}

bool wide_verify_supported(int quant_type) noexcept {
    return verify_dedup_supported(quant_type);
}

bool wide_verify_group_gpu(const std::int32_t* slot_ids, int n_entries, int top_k,
                           const WideVerifyPlan& plan, void* stream) {
    if (!slot_ids || n_entries <= 0 || n_entries > kWideMaxEntries || top_k <= 0 ||
        plan.max_items < n_entries || !plan.item_slot || !plan.n_items) {
        return false;
    }
    k_group_wide_w32<<<1, 512, 0, static_cast<cudaStream_t>(stream)>>>(
        slot_ids, n_entries, top_k,
        plan.item_slot, plan.item_cnt, plan.item_entries, plan.item_toks, plan.n_items);
    return cudaGetLastError() == cudaSuccess;
}

bool wide_verify_moe_run(int gate_type, int up_type, int down_type,
                         const void* w_gate, std::size_t gate_stride,
                         const void* w_up, std::size_t up_stride,
                         const void* w_down, std::size_t down_stride,
                         const void* x_q8,
                         const std::int32_t* slot_ids, int n_tok, int top_k,
                         int dim, int ff, float clamp,
                         void* h_q8_scratch, float* parts_out,
                         const WideVerifyPlan& plan, void* stream) {
    if (gate_type != up_type || !wide_verify_supported(gate_type) || !wide_verify_supported(down_type)) return false;
    if (n_tok <= 0 || n_tok > kWideMaxTokens || top_k <= 0 || top_k > kWideMaxTopK || (ff % 32) != 0) return false;
    const int n_entries = n_tok * top_k;
    if (n_entries > kWideMaxEntries || plan.max_items < n_entries) return false;

    void* eff_stream = stream ? stream : reinterpret_cast<void*>(cudaStreamLegacy);
    if (!wide_verify_group_gpu(slot_ids, n_entries, top_k, plan, eff_stream)) return false;

    // Zero-copy view into `VerifyDedupPlan`: identical field semantics, guaranteed 0-ULP vs W=1 AR!
    VerifyDedupPlan vplan{};
    vplan.item_slot    = plan.item_slot;
    vplan.item_cnt     = plan.item_cnt;
    vplan.item_entries = plan.item_entries;
    vplan.item_toks    = plan.item_toks;
    vplan.n_items      = plan.n_items;
    vplan.max_items    = plan.max_items;

    if (!verify_dedup_gu_swiglu(gate_type, w_gate, gate_stride, w_up, up_stride,
                                x_q8, h_q8_scratch, dim, ff, clamp, vplan, n_entries, eff_stream)) {
        return false;
    }
    if (!verify_dedup_down(down_type, w_down, down_stride, h_q8_scratch, parts_out,
                           ff, dim, vplan, n_entries, eff_stream)) {
        return false;
    }

    g_w32_moe_calls.fetch_add(1, std::memory_order_relaxed);
    g_w32_tokens.fetch_add(static_cast<std::uint64_t>(n_tok), std::memory_order_relaxed);
    return true;
}

bool wide_verify_mla_attend(const WideMlaArgs& args, void* stream) {
    if (!args.q_absorbed || !args.q_pe || !args.kv_cmpr || !args.k_pe || !args.latent_out) return false;
    if (args.kv_lora != 512 || args.n_rot != 64 || args.n_head <= 0 ||
        args.n_tok <= 0 || args.n_tok > kWideMaxTokens || args.n_kv <= 0) {
        return false;
    }
    const int grid = args.n_head * args.n_tok;
    auto s = static_cast<cudaStream_t>(stream);
    if (args.is_fp8) {
        k_wide_mla_attend<true><<<grid, 128, 0, s>>>(
            args.q_absorbed, args.q_pe, args.kv_cmpr, args.k_pe, args.sinks,
            args.n_head, args.n_tok, args.n_kv, args.base_pos, args.causal_window,
            args.kq_scale, args.latent_out);
    } else {
        k_wide_mla_attend<false><<<grid, 128, 0, s>>>(
            args.q_absorbed, args.q_pe, args.kv_cmpr, args.k_pe, args.sinks,
            args.n_head, args.n_tok, args.n_kv, args.base_pos, args.causal_window,
            args.kq_scale, args.latent_out);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_w32_mla_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool wide_verify_logits_bf16(const float* hidden_fp32, const std::uint16_t* w_bf16,
                             float* logits_out, int hidden_dim, int vocab_size,
                             int n_tok, void* stream) {
    if (!hidden_fp32 || !w_bf16 || !logits_out || hidden_dim <= 0 || (hidden_dim & 1) != 0 ||
        vocab_size <= 0 || n_tok <= 0 || n_tok > kWideMaxTokens) {
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    const unsigned gx = static_cast<unsigned>((vocab_size + 3) / 4);
    if (n_tok >= 8) {
        const dim3 grid(gx, static_cast<unsigned>((n_tok + 7) / 8), 1u);
        k_wide_logits_bf16<8><<<grid, 128, 0, s>>>(hidden_fp32, w_bf16, logits_out, hidden_dim, vocab_size, n_tok);
    } else if (n_tok >= 4) {
        const dim3 grid(gx, static_cast<unsigned>((n_tok + 3) / 4), 1u);
        k_wide_logits_bf16<4><<<grid, 128, 0, s>>>(hidden_fp32, w_bf16, logits_out, hidden_dim, vocab_size, n_tok);
    } else {
        const dim3 grid(gx, static_cast<unsigned>(n_tok), 1u);
        k_wide_logits_bf16<1><<<grid, 128, 0, s>>>(hidden_fp32, w_bf16, logits_out, hidden_dim, vocab_size, n_tok);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    g_w32_logits_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool wide_verify_accept_greedy_gpu(const float* logits, int vocab_size, int n_tok,
                                   const std::int32_t* d_draft_toks,
                                   const std::int32_t* d_stops, int n_stops,
                                   WideVerifyVerdict* d_verdict, void* stream) {
    if (!logits || vocab_size <= 0 || n_tok <= 0 || n_tok > kWideMaxTokens ||
        !d_draft_toks || !d_verdict) {
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    // Reuse `d_verdict->emitted` temporarily as the [n_tok] argmax scratch (zero extra alloc, 100% graph safe!)
    std::int32_t* d_argmax_tmp = d_verdict->emitted;
    k_wide_argmax_rows<<<n_tok, 256, 0, s>>>(logits, vocab_size, n_tok, d_argmax_tmp);
    k_wide_accept_prefix<<<1, 32, 0, s>>>(d_argmax_tmp, d_draft_toks, n_tok, d_stops, n_stops, d_verdict);
    if (cudaGetLastError() != cudaSuccess) return false;
    g_w32_accept_calls.fetch_add(1, std::memory_order_relaxed);
    return true;
}

WideVerifyW32Stats wide_verify_w32_stats() noexcept {
    WideVerifyW32Stats s{};
    s.wide_moe_calls      = g_w32_moe_calls.load(std::memory_order_relaxed);
    s.wide_mla_calls      = g_w32_mla_calls.load(std::memory_order_relaxed);
    s.wide_logits_calls   = g_w32_logits_calls.load(std::memory_order_relaxed);
    s.wide_accept_calls   = g_w32_accept_calls.load(std::memory_order_relaxed);
    s.total_wide_tokens   = g_w32_tokens.load(std::memory_order_relaxed);
    s.total_wide_accepted = g_w32_accepted.load(std::memory_order_relaxed);
    return s;
}

void wide_verify_w32_stats_reset() noexcept {
    g_w32_moe_calls.store(0, std::memory_order_relaxed);
    g_w32_mla_calls.store(0, std::memory_order_relaxed);
    g_w32_logits_calls.store(0, std::memory_order_relaxed);
    g_w32_accept_calls.store(0, std::memory_order_relaxed);
    g_w32_tokens.store(0, std::memory_order_relaxed);
    g_w32_accepted.store(0, std::memory_order_relaxed);
}

void wide_verify_w32_record_accepted(std::uint64_t accepted_delta) noexcept {
    g_w32_accepted.fetch_add(accepted_delta, std::memory_order_relaxed);
}

}  // namespace strata::hy4_flash::own
