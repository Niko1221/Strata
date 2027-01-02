// engine/src/inkling2/hip/ink_hip_decfuse.hip.h
// STRATA_INK_DEC_FUSE (default 0: the default path, byte for byte): fewer kernel launches in a decode step of strata-inkling (bit 1: a step of one token; bit 2: every token of the step in another conversation)
// on gfx11 (r9700_ == nullptr).  The switch and the row maps: ink_hip_decfuse_rules.h (tests/core/ink_hip_decfuse_test.cpp).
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
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include "ink_hip_decfuse_rules.h"
#include "ink_hip_ops.hip.h"

namespace strata::inkling2::hip {

// ---------------------------------------------------------------------------------------------------------------------------------------------
// bit 1: multi-input QKV gemv.  Grid: decfuse::qkv_gemv_blocks(q_dim, r_dim, kv_dim, n_sink) + 2 * n_dyn blocks, Block: 256.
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
    const int nb = decfuse::qkv_gemv_blocks(q_dim, r_dim, kv_dim, n_sink);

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
    const int sel = decfuse::qkv_block_input(static_cast<int>(blockIdx.x), q_dim, r_dim, kv_dim);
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
        const decfuse::QkvRow loc = decfuse::qkv_row_map(row, q_dim, r_dim, kv_dim);
        switch (loc.seg) {
            case decfuse::kSegQ: Q[loc.idx] = sum; break;
            case decfuse::kSegR: R[loc.idx] = sum; break;
            case decfuse::kSegG: G[loc.idx] = sum; break;
            // k_bf16_gemv1_lds adds `bias ? bias[row] : 0.0f` (bias == nullptr): the add of +0.0f is part of the unfused result of k / v rows (-0 -> +0)
            case decfuse::kSegK: K_out[loc.idx] = sum + 0.0f; break;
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
            if (phys < 0) return;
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
            if (phys < 0) return;
            const size_t dst = (static_cast<size_t>(phys) * 64 + (p & 63)) * (n_kv * head_dim) + h * head_dim + tid;
            v_pool[dst] = static_cast<half_t>(v * s_fac);
        }
    }
}

}  // namespace strata::inkling2::hip
