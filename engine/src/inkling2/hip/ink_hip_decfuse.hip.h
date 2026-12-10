// engine/src/inkling2/hip/ink_hip_decfuse.hip.h
// STRATA_INK_DEC_FUSE (ink-fuse, default 0 = the shipped path byte for byte): exact launch-reduction fusions of the one-token (B <= 12) decode of
// strata-inkling on gfx11 (generic path: r9700_ == nullptr).  Host switch logic + mappings: ink_hip_port1.h (unit test engine/tests/core/ink_hip_port1_test.cpp).
//
// EXACTNESS RULE.  Every fused kernel keeps, per output element, the operations of the kernels it replaces in the same order and with the same dtype
// conversions: the same lane -> element assignment, the same fmaf nesting, the same wave32_sum + shared-memory reduction tree, no change of fp-contract
// scope (the ShortConv step keeps `#pragma clang fp contract(off)`).  Fusing across a kernel boundary only changes WHERE a value lives (a register or
// the L2-resident scratch instead of a global buffer), never its bits.  Per kernel:
//
//  k_bf16_gemv1_qkvrg_mi       (bit 1)  = k_bf16_gemv1_qkvrg (qrg rows + sink rows) + k_bf16_gemv1_lds (k, v rows: its `+ 0.0f` bias add is kept, so a -0
//                                       result is rounded to +0 exactly as before) + k_f32_gemv_hiocc (the two ShortConv weight projections, one block per
//                                       row, the same strided float4 loop, wave32_sum and left-to-right sum of the 8 wave partials).  A block reads ONE
//                                       activation (Q, K or V input), chosen from its first row (segment boundaries are multiples of 8).
//  k2_sconv_qrkv_kvstore_relpos_fused (bit 2) = k2_shortconv4_kv_pair + k2_qrkv_kvstore_relpos_fused.  The K/V head block computes y of its 128 channels
//                                       (the pair kernel's per-channel expression, fp contract off) in a register instead of loading k_cv/v_cv; k_cv/v_cv and the
//                                       history are still written (same values, same positions).  Q and R blocks are untouched.
//  k3_flash_splitkv_fused      (bit 4)  = k3_flash_splitkv_part + k3_flash_splitkv_reduce.  The part code is verbatim; the block that takes the last ticket of
//                                       a (head, row) runs the reduce code verbatim (reads all KSPLITS partials in split order 0..3 from global memory, its own
//                                       included, so the merge order is the one of the unfused pair).
//  k4_router_topk_fused<MIX>   (bit 8/16) = k_f32_gemv_hiocc (N = 128 rows: one block per row) + k4_moe_router_topk_f16 (+ k1_attn_res_mix_norm_fused for MIX).
//                                       MIX: every block recomputes the AttnRes mix + RMSNorm with the verbatim code of k1_attn_res_mix_norm_fused, keeps the result
//                                       in registers in the thread layout the gemv reads (i = tid + 256 * it, the order of k_f32_gemv_hiocc's loop), block (0, m)
//                                       writes mlpin and the f16 copy.  The last block of a row (ticket 128) does the top-8 with the verbatim selection code.
//
// Memory protocol of the last-block kernels: writer: store, __threadfence() (seq_cst, agent scope), atomicAdd on the ticket; the last arriver
// (ticket == n - 1) resets the counter to 0 (all n arrivals are counted, so no later block touches it), executes __threadfence() (acquire: invalidates the
// non-coherent vector cache) and then reads the other blocks' stores.  No block ever waits for another (no spin), so there is no co-residency
// requirement and graph capture / replay is safe: every counter is 0 again when the kernel ends.
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include "ink_hip_ops.hip.h"

namespace strata::inkling2::hip {

// ---------------------------------------------------------------------------------------------------------------------------------------------
// bit 1: multi-input QKV gemv.  Grid: port1::qkv_gemv_blocks(q_dim, r_dim, kv_dim, n_sink) + 2 * n_dyn blocks, Block: 256.
//   blocks [0, nb): 8 rows each of [q | r | gate | k | v | sink]; the first 2q+r rows read Xq (sink rows too), the k rows Xk, the v rows Xv.
//   blocks [nb, nb + 2 n_dyn): row (b - nb) of the K / V dynamic ShortConv weight projection (f32, [n_dyn, K]); n_dyn = 0 when none.
// ---------------------------------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256) k_bf16_gemv1_qkvrg_mi(
    const uint16_t* __restrict__ W,       // [2q + r + 2kv, K] BF16, rows q | r | gate | k | v
    const float* __restrict__ Xq,
    const float* __restrict__ Xk,
    const float* __restrict__ Xv,
    float* __restrict__ Q,
    float* __restrict__ R,
    float* __restrict__ G,
    float* __restrict__ K_out,
    float* __restrict__ V_out,
    const float* __restrict__ W_sink,     // [n_sink, K] FP32
    float* __restrict__ Sinks_out,
    const float* __restrict__ Wdk,        // nullptr or [n_dyn, K] FP32
    const float* __restrict__ Wdv,
    float* __restrict__ Kdyn,             // [n_dyn]
    float* __restrict__ Vdyn,
    int q_dim, int r_dim, int kv_dim, int n_sink, int n_dyn, int K) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nb = port1::qkv_gemv_blocks(q_dim, r_dim, kv_dim, n_sink);

    __shared__ alignas(16) float sX[4096];
    __shared__ float s_w[8];

    if (static_cast<int>(blockIdx.x) >= nb) {
        // ---- k_f32_gemv_hiocc<<<(N, 1), 256>>> (M = 1, no bias), one block per row ----
        const int d = static_cast<int>(blockIdx.x) - nb;
        const bool is_v = (d >= n_dyn);
        const int row = is_v ? (d - n_dyn) : d;
        const float* wr = (is_v ? Wdv : Wdk) + static_cast<size_t>(row) * K;
        const float* xr = is_v ? Xv : Xk;
        float acc = 0.0f;
        const int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(wr);
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = tid; i < k4; i += 256) {
            const float4 wv = w4[i];
            const float4 xv = x4[i];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = wave32_sum(acc);
        if (lane == 0) s_w[wave] = acc;
        __syncthreads();
        if (tid == 0) {
            const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
            (is_v ? Vdyn : Kdyn)[row] = tot;
        }
        return;
    }

    const int row = blockIdx.x * 8 + wave;
    const int sel = port1::qkv_block_input(static_cast<int>(blockIdx.x), q_dim, r_dim, kv_dim);
    const float* X = (sel == 1) ? Xk : ((sel == 2) ? Xv : Xq);

    // ---- k_bf16_gemv1_qkvrg / k_bf16_gemv1_lds body ----
    const int k4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(X);
    float4* sx4 = reinterpret_cast<float4*>(sX);
    for (int i = tid; i < k4; i += 256) sx4[i] = x4[i];
    __syncthreads();

    const int tot_n = 2 * q_dim + r_dim + 2 * kv_dim;
    if (row >= tot_n + n_sink) return;
    if (row >= tot_n) {
        const int sr = row - tot_n;
        const float4* w4 = reinterpret_cast<const float4*>(W_sink + static_cast<size_t>(sr) * K);
        float acc = 0.0f;
        for (int i = lane; i < k4; i += 32) {
            const float4 wv = w4[i];
            const float4 xv = sx4[i];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        const float sum = wave32_sum(acc);
        if (lane == 0) Sinks_out[sr] = sum;
        return;
    }

    const uint16_t* wr = W + static_cast<size_t>(row) * K;
    float acc0 = 0.0f, acc1 = 0.0f;
    int k = lane * 8;
    for (; k + 256 < K; k += 512) {
        const uint4 wa = *reinterpret_cast<const uint4*>(wr + k);
        const uint4 wb = *reinterpret_cast<const uint4*>(wr + k + 256);
        const float4 xa0 = *reinterpret_cast<const float4*>(sX + k);
        const float4 xa1 = *reinterpret_cast<const float4*>(sX + k + 4);
        const float4 xb0 = *reinterpret_cast<const float4*>(sX + k + 256);
        const float4 xb1 = *reinterpret_cast<const float4*>(sX + k + 260);
        acc0 = fmaf(bf16_to_f32(wa.x & 0xFFFFu), xa0.x, fmaf(bf16_to_f32(wa.x >> 16), xa0.y,
               fmaf(bf16_to_f32(wa.y & 0xFFFFu), xa0.z, fmaf(bf16_to_f32(wa.y >> 16), xa0.w, acc0))));
        acc0 = fmaf(bf16_to_f32(wa.z & 0xFFFFu), xa1.x, fmaf(bf16_to_f32(wa.z >> 16), xa1.y,
               fmaf(bf16_to_f32(wa.w & 0xFFFFu), xa1.z, fmaf(bf16_to_f32(wa.w >> 16), xa1.w, acc0))));
        acc1 = fmaf(bf16_to_f32(wb.x & 0xFFFFu), xb0.x, fmaf(bf16_to_f32(wb.x >> 16), xb0.y,
               fmaf(bf16_to_f32(wb.y & 0xFFFFu), xb0.z, fmaf(bf16_to_f32(wb.y >> 16), xb0.w, acc1))));
        acc1 = fmaf(bf16_to_f32(wb.z & 0xFFFFu), xb1.x, fmaf(bf16_to_f32(wb.z >> 16), xb1.y,
               fmaf(bf16_to_f32(wb.w & 0xFFFFu), xb1.z, fmaf(bf16_to_f32(wb.w >> 16), xb1.w, acc1))));
    }
    if (k < K) {
        const uint4 wa = *reinterpret_cast<const uint4*>(wr + k);
        const float4 xa0 = *reinterpret_cast<const float4*>(sX + k);
        const float4 xa1 = *reinterpret_cast<const float4*>(sX + k + 4);
        acc0 = fmaf(bf16_to_f32(wa.x & 0xFFFFu), xa0.x, fmaf(bf16_to_f32(wa.x >> 16), xa0.y,
               fmaf(bf16_to_f32(wa.y & 0xFFFFu), xa0.z, fmaf(bf16_to_f32(wa.y >> 16), xa0.w, acc0))));
        acc0 = fmaf(bf16_to_f32(wa.z & 0xFFFFu), xa1.x, fmaf(bf16_to_f32(wa.z >> 16), xa1.y,
               fmaf(bf16_to_f32(wa.w & 0xFFFFu), xa1.z, fmaf(bf16_to_f32(wa.w >> 16), xa1.w, acc0))));
    }
    float sum = wave32_sum(acc0 + acc1);
    if (lane == 0) {
        const port1::QkvRow loc = port1::qkv_row_map(row, q_dim, r_dim, kv_dim);
        switch (loc.seg) {
            case port1::kSegQ: Q[loc.idx] = sum; break;
            case port1::kSegR: R[loc.idx] = sum; break;
            case port1::kSegG: G[loc.idx] = sum; break;
            // k_bf16_gemv1_lds adds `bias ? bias[row] : 0.0f` (bias == nullptr): the add of +0.0f is part of the unfused result of k / v rows (-0 -> +0)
            case port1::kSegK: K_out[loc.idx] = sum + 0.0f; break;
            default:           V_out[loc.idx] = sum + 0.0f; break;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// bit 2: the per-channel ShortConv4 step of k2_shortconv4_kv_pair (K or V, one channel c of one row m), called by the K / V head blocks below.
// ---------------------------------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float sconv4_kv_step(
    const float* __restrict__ cur, const float* __restrict__ static_w, const float* __restrict__ dyn_taps,
    uint16_t* __restrict__ hist_pool, float* __restrict__ out,
    int slot, int m, int c, int C, int n_heads) {
    // same scope rule as k2_shortconv4_kv_pair: no FMA contraction (the fused and the separate forms round alike)
#pragma clang fp contract(off)
    uint16_t* h_slot = hist_pool + static_cast<size_t>(slot) * 3 * C;
    const float h0 = bf16_to_f32(h_slot[0 * C + c]);
    const float h1 = bf16_to_f32(h_slot[1 * C + c]);
    const float h2 = bf16_to_f32(h_slot[2 * C + c]);
    const float x0 = cur[static_cast<size_t>(m) * C + c];

    const float4 sw = *reinterpret_cast<const float4*>(static_w + static_cast<size_t>(c) * 4);
    float y = x0 + sw.x * h0 + sw.y * h1 + sw.z * h2 + sw.w * x0;
    if (dyn_taps != nullptr) {
        const int head = c / (C / n_heads);
        const float4 dt = *reinterpret_cast<const float4*>(dyn_taps + (static_cast<size_t>(m) * n_heads + head) * 4);
        y += dt.x * x0 + dt.y * h2 + dt.z * h1 + dt.w * h0;
        y *= (1.0f / 3.0f);
    } else {
        y *= 0.44721359549995793f;
    }
    out[static_cast<size_t>(m) * C + c] = y;
    h_slot[0 * C + c] = h_slot[1 * C + c];
    h_slot[1 * C + c] = h_slot[2 * C + c];
    h_slot[2 * C + c] = f32_to_bf16(x0);
    return y;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// bit 2: ShortConv K/V + Q/R/K/V norm + paged KV store + rel-pos bias.  Grid: (2 n_head + 2 n_kv, M), Block: 128 (as k2_qrkv_kvstore_relpos_fused).
// Verbatim copy of k2_qrkv_kvstore_relpos_fused except the two marked K / V head lines.
// ---------------------------------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k2_sconv_qrkv_kvstore_relpos_fused(
    float* __restrict__ Q,
    const float* __restrict__ q_sc, int q_sc_stride,
    const float* __restrict__ R,
    const float* __restrict__ r_sc, int r_sc_stride,
    const float* __restrict__ rel_proj,       // [d_rel, rel_extent]
    float* __restrict__ rel_bias,             // [M, n_head, rel_extent]
    const float* __restrict__ k_cur, const float* __restrict__ k_sw, const float* __restrict__ k_dyn,   // ShortConv K: raw projection [M, C], taps [C, 4], dynamic taps or nullptr
    uint16_t* __restrict__ k_hist, float* __restrict__ k_out,                                          //   history pool [max_slots, 3, C] BF16 (this visit), conv output [M, C]
    const float* __restrict__ v_cur, const float* __restrict__ v_sw, const float* __restrict__ v_dyn,   // ShortConv V
    uint16_t* __restrict__ v_hist, float* __restrict__ v_out,
    const int32_t* __restrict__ slot_ids,     // [M]
    const int32_t* __restrict__ pos,          // [M]
    const int32_t* __restrict__ page_table,   // [max_slots, max_pages_per_slot]
    int max_pages_per_slot,
    half_t* __restrict__ k_pool,
    half_t* __restrict__ v_pool,
    bool apply_tau,
    float qk_clip, float rel_clip, float rms_eps,
    int M, int n_head, int n_kv, int head_dim, int d_rel, int swa_ring, int rel_extent) {
    const int bx = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_wave[4];
    __shared__ float s_fac;
    __shared__ float s_r[32];

    if (bx < n_head) {
        // Q head L2 clip + scale + optional tau
        float* xv = Q + (static_cast<size_t>(m) * n_head + bx) * head_dim;
        const float* sc = q_sc + static_cast<size_t>(bx) * q_sc_stride;
        float v = (tid < head_dim) ? (xv[tid] * sc[tid]) : 0.0f;
        float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            float fac = fminf(1.0f, qk_clip / (sqrtf(s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) + 1e-6f));
            if (apply_tau) {
                const float r = static_cast<float>(pos[m] + 1) / static_cast<float>(kLogScaleFloor);
                fac *= (1.0f + kLogScaleAlpha * logf(fmaxf(1.0f, r)));
            }
            s_fac = fac;
        }
        __syncthreads();
        if (tid < head_dim) xv[tid] = v * s_fac;
    } else if (bx < 2 * n_head) {
        // R head L2 clip + scale + optional tau -> register-fused RelPos bias projection across ALL 128 threads!
        const int h = bx - n_head;
        if (tid < 32) {
            const float* xv = R + (static_cast<size_t>(m) * n_head + h) * d_rel;
            const float* sc = r_sc + static_cast<size_t>(h) * r_sc_stride;
            float v = (tid < d_rel) ? (xv[tid] * sc[tid]) : 0.0f;
            float tot = wave32_sum(v * v);
            float fac = fminf(1.0f, rel_clip / (sqrtf(tot) + 1e-6f));
            if (apply_tau) {
                const float r = static_cast<float>(pos[m] + 1) / static_cast<float>(kLogScaleFloor);
                fac *= (1.0f + kLogScaleAlpha * logf(fmaxf(1.0f, r)));
            }
            if (tid < d_rel) s_r[tid] = v * fac;
        }
        __syncthreads();
        const int lim = min(pos[m] + 1, rel_extent);
        const int dr = min(d_rel, 16);
        float rloc[16];
#pragma unroll
        for (int rc = 0; rc < 16; ++rc) rloc[rc] = (rc < dr) ? s_r[rc] : 0.0f;
        float* dst = rel_bias + (static_cast<size_t>(m) * n_head + h) * rel_extent;
        const int lim4 = lim >> 2;
        for (int d4 = tid; d4 < lim4; d4 += 128) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
            for (int rc = 0; rc < 16; ++rc) {
                if (rc < dr) {
                    const float rv = rloc[rc];
                    const float4 pv = *reinterpret_cast<const float4*>(rel_proj + static_cast<size_t>(rc) * rel_extent + d4 * 4);
                    a0 = fmaf(rv, pv.x, a0); a1 = fmaf(rv, pv.y, a1);
                    a2 = fmaf(rv, pv.z, a2); a3 = fmaf(rv, pv.w, a3);
                }
            }
            *reinterpret_cast<float4*>(dst + d4 * 4) = make_float4(a0, a1, a2, a3);
        }
        const int d_rem = (lim4 << 2) + tid;
        if (d_rem < lim) {
            float acc = 0.0f;
            for (int rc = 0; rc < dr; ++rc) acc = fmaf(rloc[rc], rel_proj[static_cast<size_t>(rc) * rel_extent + d_rem], acc);
            dst[d_rem] = acc;
        }
    } else if (bx < 2 * n_head + n_kv) {
        // K head L2 clip -> direct FP16 write to Paged KV Pool (ZERO k_cv DRAM write/read!)
        const int h = bx - 2 * n_head;
        // ink-fuse: the ShortConv of this head's channels (c = h * head_dim + tid) replaces the load of k_cv; same arithmetic, k_out still written
        float v = 0.0f;
        if (tid < head_dim) v = sconv4_kv_step(k_cur, k_sw, k_dyn, k_hist, k_out, slot_ids[m], m, h * head_dim + tid, n_kv * head_dim, n_kv);
        float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            s_fac = fminf(1.0f, qk_clip / (sqrtf(s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) + 1e-6f));
        }
        __syncthreads();
        if (tid < head_dim) {
            const int slot = slot_ids[m];
            const int p = (swa_ring > 0) ? (pos[m] % swa_ring) : pos[m];
            const int phys = page_table[slot * max_pages_per_slot + (p >> 6)];
            const size_t dst = (static_cast<size_t>(phys) * 64 + (p & 63)) * (n_kv * head_dim) + h * head_dim + tid;
            k_pool[dst] = static_cast<half_t>(v * s_fac);
        }
    } else {
        // V head RMSNorm -> direct FP16 write to Paged KV Pool (ZERO v_cv DRAM write/read!)
        const int h = bx - 2 * n_head - n_kv;
        if (h >= n_kv) return;
        float v = 0.0f;
        if (tid < head_dim) v = sconv4_kv_step(v_cur, v_sw, v_dyn, v_hist, v_out, slot_ids[m], m, h * head_dim + tid, n_kv * head_dim, n_kv);
        float ss = wave32_sum(v * v);
        if (lane == 0) s_wave[wave] = ss;
        __syncthreads();
        if (tid == 0) {
            s_fac = rsqrtf((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) / static_cast<float>(head_dim) + rms_eps);
        }
        __syncthreads();
        if (tid < head_dim) {
            const int slot = slot_ids[m];
            const int p = (swa_ring > 0) ? (pos[m] % swa_ring) : pos[m];
            const int phys = page_table[slot * max_pages_per_slot + (p >> 6)];
            const size_t dst = (static_cast<size_t>(phys) * 64 + (p & 63)) * (n_kv * head_dim) + h * head_dim + tid;
            v_pool[dst] = static_cast<half_t>(v * s_fac);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// bit 4: split-KV decode attention, part + reduce.  Grid: (n_head, M, KSPLITS), Block: 256 (as k3_flash_splitkv_part).
// ---------------------------------------------------------------------------------------------------------------------------------------------
template <bool FP8_KV, int KSPLITS = 4>
__global__ void __launch_bounds__(256) k3_flash_splitkv_fused(
    const float* __restrict__ Q,
    const float* __restrict__ rel_bias,
    const float* __restrict__ sink_logit,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ pos,
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    float* __restrict__ partials,           // [M, n_q_heads, KSPLITS, 130]
    int M, int n_q_heads, int n_kv_heads, int swa_window, int swa_ring, int max_rel,
    const float* __restrict__ gate_attn,    // [M, n_q_heads, 128] or nullptr (the reduce of k3_flash_splitkv_reduce)
    float* __restrict__ O_out,              // [M, n_q_heads, 128]
    int* __restrict__ tickets) {            // zeroed device counters (port1::fuse_attn_ticket)
    const int wave = threadIdx.x >> 5;      // 0..7
    const int lane = threadIdx.x & 31;
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    const int sp = blockIdx.z;              // 0..KSPLITS-1
    if (qh >= n_q_heads || m >= M || sp >= KSPLITS) return;

    const int d0 = lane * 4;
    const int kvh = qh / (n_q_heads / n_kv_heads);
    const int slot = slot_ids[m];
    const int cur_pos = pos[m];
    const int k_start = (swa_window > 0 && cur_pos >= swa_window) ? (cur_pos - swa_window + 1) : 0;
    const int total_kv = cur_pos - k_start + 1;
    const int chunk = (total_kv + KSPLITS - 1) / KSPLITS;
    const int sp_beg = k_start + sp * chunk;
    const int sp_end = min(cur_pos + 1, sp_beg + chunk);

    const float scale = rsqrtf(128.0f);
    const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(m) * n_q_heads + qh) * 128 + d0);
    const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

    float max_l = (sp == 0 && wave == 0 && sink_logit) ? sink_logit[static_cast<size_t>(m) * n_q_heads + qh] : -1e30f;
    float sum_exp = (sp == 0 && wave == 0 && sink_logit) ? 1.0f : 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d0;
    const float* rb_row = rel_bias ? (rel_bias + (static_cast<size_t>(m) * n_q_heads + qh) * max_rel) : nullptr;
    const int32_t* pt_row = page_table + slot * max_pages_per_slot;

    for (int kp = sp_beg + wave; kp < sp_end; kp += 8) {
        const int ring_p = (swa_window > 0) ? (kp % swa_ring) : kp;
        const int phys = pt_row[ring_p >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64 + (ring_p & 63);
        const size_t base = tok_base * elems + kv_off;

        float k0, k1, k2, k3, v0, v1, v2, v3;
        if constexpr (FP8_KV) {
            const float ks = k_scales ? k_scales[tok_base] : 1.0f;
            const float vs = v_scales ? v_scales[tok_base] : 1.0f;
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(k_pool) + base);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v_pool) + base);
            e4m3fn_x4_to_f32(kw, ks, k0, k1, k2, k3);
            e4m3fn_x4_to_f32(vw, vs, v0, v1, v2, v3);
        } else {
            const uint2 kw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(k_pool) + base);
            const uint2 vw = *reinterpret_cast<const uint2*>(static_cast<const half_t*>(v_pool) + base);
            h2_unpack(kw.x, k0, k1); h2_unpack(kw.y, k2, k3);
            h2_unpack(vw.x, v0, v1); h2_unpack(vw.y, v2, v3);
        }

        float sc = wave32_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
        const int dist = cur_pos - kp;
        if (rb_row && dist < max_rel) sc += rb_row[dist];

        const float new_max = fmaxf(max_l, sc);
        const float alpha = __expf(max_l - new_max);
        const float beta = __expf(sc - new_max);
        o0 = fmaf(o0, alpha, beta * v0);
        o1 = fmaf(o1, alpha, beta * v1);
        o2 = fmaf(o2, alpha, beta * v2);
        o3 = fmaf(o3, alpha, beta * v3);
        sum_exp = fmaf(sum_exp, alpha, beta);
        max_l = new_max;
    }

    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ alignas(16) float4 s_o[8][32];
    if (lane == 0) { s_max[wave] = max_l; s_sum[wave] = sum_exp; }
    s_o[wave][lane] = make_float4(o0, o1, o2, o3);
    __syncthreads();

    if (wave == 0) {
        float gmax = -1e30f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_max[w]);
        float tot_s = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.0f) {
                const float wt = __expf(s_max[w] - gmax);
                tot_s += wt * s_sum[w];
                const float4 p = s_o[w][lane];
                r0 = fmaf(wt, p.x, r0); r1 = fmaf(wt, p.y, r1);
                r2 = fmaf(wt, p.z, r2); r3 = fmaf(wt, p.w, r3);
            }
        }
        float* dst = partials + ((static_cast<size_t>(m) * n_q_heads + qh) * KSPLITS + sp) * 130;
        *reinterpret_cast<float4*>(dst + d0) = make_float4(r0, r1, r2, r3);
        if (lane == 0) { dst[128] = gmax; dst[129] = tot_s; }

        // ink-fuse: the last of the KSPLITS blocks of this (head, row) merges the partials, in the order and with the arithmetic of
        // k3_flash_splitkv_reduce (copied below).  Release fence by the storing wave, ticket, acquire fence by the last arriver.
        __threadfence();
        int last = 0;
        if (lane == 0) {
            const int tk = port1::fuse_attn_ticket(m, qh, n_q_heads);
            const int t = atomicAdd(tickets + tk, 1);
            last = port1::fuse_is_last(t, KSPLITS) ? 1 : 0;
            if (last) tickets[tk] = 0;      // every arrival is counted: the counter is zero again for the next launch (graph replay safe)
        }
        last = __shfl(last, 0, 32);
        if (last) {
            __threadfence();
            // ---- k3_flash_splitkv_reduce<KSPLITS>, body verbatim (lane == threadIdx.x & 31 == lane here: wave 0) ----
            const float* base = partials + (static_cast<size_t>(m) * n_q_heads + qh) * KSPLITS * 130;
            float gmax_r = -1e30f;
#pragma unroll
            for (int s = 0; s < KSPLITS; ++s) gmax_r = fmaxf(gmax_r, base[s * 130 + 128]);
            float tot_r = 0.0f;
            float q0r = 0.0f, q1r = 0.0f, q2r = 0.0f, q3r = 0.0f;
#pragma unroll
            for (int s = 0; s < KSPLITS; ++s) {
                const float ls = base[s * 130 + 129];
                if (ls > 0.0f) {
                    const float wt = __expf(base[s * 130 + 128] - gmax_r);
                    tot_r += wt * ls;
                    const float4 p = *reinterpret_cast<const float4*>(base + s * 130 + d0);
                    q0r = fmaf(wt, p.x, q0r); q1r = fmaf(wt, p.y, q1r);
                    q2r = fmaf(wt, p.z, q2r); q3r = fmaf(wt, p.w, q3r);
                }
            }
            const float inv_s = 1.0f / fmaxf(tot_r, 1e-30f);
            q0r *= inv_s; q1r *= inv_s; q2r *= inv_s; q3r *= inv_s;
            if (gate_attn != nullptr) {
                const float4 gv = *reinterpret_cast<const float4*>(gate_attn + (static_cast<size_t>(m) * n_q_heads + qh) * 128 + d0);
                q0r *= 1.0f / (1.0f + __expf(-gv.x));
                q1r *= 1.0f / (1.0f + __expf(-gv.y));
                q2r *= 1.0f / (1.0f + __expf(-gv.z));
                q3r *= 1.0f / (1.0f + __expf(-gv.w));
            }
            *reinterpret_cast<float4*>(O_out + (static_cast<size_t>(m) * n_q_heads + qh) * 128 + d0) = make_float4(q0r, q1r, q2r, q3r);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// bit 16 helper: k1_attn_res_mix_norm_fused for ONE row m, verbatim, but the normalised result stays in registers (reg[it] is the float4 the unfused
// kernel stores at i = tid + 256 * it).  Needs 8 + 8 + 16 + 16 + 1 floats of shared memory from the caller.
// ---------------------------------------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ void k1_mix_norm_regs(
    const BlockPtrs12& bp, int n_blocks, const float* cur, const float* query, const float* norm_w,
    int m, int D, float rms_eps, float4 (&reg)[4],
    float* s_ss, float* s_dot, float* s_scores, float* s_inv_rms, float* s_out_inv) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_states = n_blocks + 1;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(D));
    const int d4 = D >> 2;
    const float4* qv4 = reinterpret_cast<const float4*>(query);

    for (int s = 0; s < n_states; ++s) {
        const float4* sv4 = reinterpret_cast<const float4*>(
            (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                           : (cur + static_cast<size_t>(m) * D));
        float ss = 0.0f, dot = 0.0f;
        for (int i = tid; i < d4; i += 256) {
            const float4 x = sv4[i];
            const float4 q4 = qv4[i];
            ss  = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, ss))));
            dot = fmaf(x.x, q4.x, fmaf(x.y, q4.y, fmaf(x.z, q4.z, fmaf(x.w, q4.w, dot))));
        }
        ss = wave32_sum(ss);
        dot = wave32_sum(dot);
        if (lane == 0) { s_ss[wave] = ss; s_dot[wave] = dot; }
        __syncthreads();
        if (tid == 0) {
            float tss = 0.0f, tdot = 0.0f;
            for (int w = 0; w < 8; ++w) { tss += s_ss[w]; tdot += s_dot[w]; }
            const float ir = rsqrtf(tss / static_cast<float>(D) + kRmsEps);
            s_inv_rms[s] = ir;
            s_scores[s] = tdot * ir * inv_sqrt_d;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e30f;
        for (int s = 0; s < n_states; ++s) mx = fmaxf(mx, s_scores[s]);
        float sum = 0.0f;
        for (int s = 0; s < n_states; ++s) {
            s_scores[s] = __expf(s_scores[s] - mx);
            sum += s_scores[s];
        }
        const float inv = 1.0f / fmaxf(sum, 1e-30f);
        for (int s = 0; s < n_states; ++s) s_scores[s] = (s_scores[s] * inv) * s_inv_rms[s];
    }
    __syncthreads();

    float oss = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        reg[it] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int i = tid + it * 256;
        if (i < d4) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int s = 0; s < n_states; ++s) {
                const float4* sv4 = reinterpret_cast<const float4*>(
                    (s < n_blocks) ? (bp.p[s] + static_cast<size_t>(m) * D)
                                   : (cur + static_cast<size_t>(m) * D));
                const float4 x = sv4[i];
                const float w = s_scores[s];
                a0 = fmaf(w, x.x, a0); a1 = fmaf(w, x.y, a1);
                a2 = fmaf(w, x.z, a2); a3 = fmaf(w, x.w, a3);
            }
            reg[it] = make_float4(a0, a1, a2, a3);
            oss = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, oss))));
        }
    }
    oss = wave32_sum(oss);
    if (lane == 0) s_ss[wave] = oss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_ss[w];
        *s_out_inv = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float oinv = *s_out_inv;
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = tid + it * 256;
        if (i < d4) {
            const float4 v = reg[it];
            const float4 ww = nw4[i];
            reg[it] = make_float4(v.x * oinv * ww.x, v.y * oinv * ww.y, v.z * oinv * ww.z, v.w * oinv * ww.w);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// bits 8 / 16: router gemv (128 rows, f32) + top-8 + f16 copy of the MLP input.  Grid: (128, M), Block: 256.  Only for D <= 4096, D % 4 == 0,
// n_experts == 128, K_top <= 8 and no tail skip (HipTailArgs.on == false).
//   MIX == false: mlpin is final before the launch (read only here); block (0, m) writes mlpf16.
//   MIX == true : mlpin is produced here: every block recomputes it (k1_mix_norm_regs), block (0, m) stores mlpin and mlpf16.
// ---------------------------------------------------------------------------------------------------------------------------------------------
template <bool MIX>
__global__ void __launch_bounds__(256) k4_router_topk_fused(
    BlockPtrs12 bp, int n_blocks,
    const float* __restrict__ cur,        // MIX: [M, D]
    const float* __restrict__ query,      // MIX: mlp_queries[ip] [D]
    const float* __restrict__ norm_w,     // MIX: mlp_norm.weight [D]
    float rms_eps,
    float* __restrict__ mlpin,            // [M, D]
    const float* __restrict__ gate_w,     // [128, D] FP32
    float* __restrict__ rlog,             // [M, 128] router logits (written, as the unfused gemv does)
    const float* __restrict__ bias,       // nullptr or [128]
    half_t* __restrict__ mlpf16,          // [M, D]
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int* __restrict__ tickets,
    int M, int D, int K_top, float route_scale, int n_head) {
    const int row = blockIdx.x;           // router row (expert)
    const int m = blockIdx.y;
    if (row >= 128 || m >= M) return;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d4 = D >> 2;

    __shared__ float s_w[8];
    __shared__ float s_prob[128];
    __shared__ float s_wmax[4];
    __shared__ int32_t s_wid[4];
    __shared__ int32_t s_chosen[8];
    __shared__ int s_last;
    __shared__ float s_ss[8], s_dot[8], s_scores[16], s_inv_rms[16], s_out_inv;

    // ---- router row: k_f32_gemv_hiocc (M = 1 row of X per blockIdx.y, no bias) ----
    const float4* w4 = reinterpret_cast<const float4*>(gate_w + static_cast<size_t>(row) * D);
    float acc = 0.0f;
    float4 reg[4];
    if constexpr (MIX) {
        k1_mix_norm_regs(bp, n_blocks, cur, query, norm_w, m, D, rms_eps, reg, s_ss, s_dot, s_scores, s_inv_rms, &s_out_inv);
        // k_f32_gemv_hiocc: for (i = tid; i < k4; i += 256): the thread's i are tid, tid + 256, ... = reg[0], reg[1], ... in this order
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int i = tid + it * 256;
            if (i < d4) {
                const float4 wv = w4[i];
                const float4 xv = reg[it];
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
            }
        }
    } else {
        (void)reg;
        const float4* x4 = reinterpret_cast<const float4*>(mlpin + static_cast<size_t>(m) * D);
        for (int i = tid; i < d4; i += 256) {
            const float4 wv = w4[i];
            const float4 xv = x4[i];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0) s_w[wave] = acc;
    __syncthreads();

    // ---- block (0, m): the MLP input (MIX) and its f16 copy, as k1_attn_res_mix_norm_fused / k4_moe_router_topk_f16 write them ----
    if (row == 0) {
        uint2* dst2 = reinterpret_cast<uint2*>(mlpf16 + static_cast<size_t>(m) * D);
        if constexpr (MIX) {
            float4* dst4 = reinterpret_cast<float4*>(mlpin + static_cast<size_t>(m) * D);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int i = tid + it * 256;
                if (i < d4) {
                    const float4 v = reg[it];
                    dst4[i] = v;
                    dst2[i] = make_uint2(h2_pack(v.x, v.y), h2_pack(v.z, v.w));
                }
            }
        } else {
            const float4* src4 = reinterpret_cast<const float4*>(mlpin + static_cast<size_t>(m) * D);
            for (int i = tid; i < d4; i += 256) {
                const float4 v = src4[i];
                dst2[i] = make_uint2(h2_pack(v.x, v.y), h2_pack(v.z, v.w));
            }
        }
    }

    if (tid == 0) {
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
        rlog[static_cast<size_t>(m) * 128 + row] = tot;
        __threadfence();
        const int tk = port1::fuse_router_ticket(m, n_head);
        const int t = atomicAdd(tickets + tk, 1);
        const int last = port1::fuse_is_last(t, 128) ? 1 : 0;
        if (last) tickets[tk] = 0;
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // ---- the last block of the row: k4_moe_router_topk_f16 (selection part, verbatim; 128 logical threads e = tid & 127, the upper half repeats the
    // lower half's values and only the lower half writes shared / global memory) ----
    const int e = tid & 127;
    const int ewave = e >> 5;
    const bool act = (tid < 128);
    const float lg = rlog[static_cast<size_t>(m) * 128 + e];
    float p = 1.0f / (1.0f + __expf(-lg));
    if (!(p == p)) p = 0.0f;
    if (act) s_prob[e] = p;
    float my_sc = p + (bias ? bias[e] : 0.0f);
    if (!(my_sc == my_sc)) my_sc = -1e29f;
    __syncthreads();

    for (int k = 0; k < K_top; ++k) {
        float bv = my_sc;
        int32_t bi = e;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0 && act) { s_wmax[ewave] = bv; s_wid[ewave] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wmax[0]; int32_t gi = s_wid[0];
            for (int w = 1; w < 4; ++w) {
                if (s_wmax[w] > gv || (s_wmax[w] == gv && s_wid[w] < gi)) { gv = s_wmax[w]; gi = s_wid[w]; }
            }
            s_chosen[k] = gi;
        }
        __syncthreads();
        if (e == s_chosen[k]) my_sc = -1e30f;
    }
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_top; ++k) wsum += s_prob[s_chosen[k]];
        for (int k = 0; k < K_top; ++k) {
            const int best_e = s_chosen[k];
            topk_ids[m * K_top + k] = best_e;
            topk_weights[m * K_top + k] = s_prob[best_e];
        }
        const float inv_w = route_scale / (wsum + 1e-20f);
        for (int k = 0; k < K_top; ++k) topk_weights[m * K_top + k] *= inv_w;
    }
}

}  // namespace strata::inkling2::hip

// ink-r2 (bit 32 MoE tail, route trace kernels)
#include "ink_hip_r2.hip.h"
