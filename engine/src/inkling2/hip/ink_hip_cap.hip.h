// engine/src/inkling2/hip/ink_hip_cap.hip.h
// Device kernels of the ink-cap switches (all default off; the host rules and the geometry are in ink_hip_cap.h, unit-tested on the host):
//   k4_verify_ecap            STRATA_INK_VERIFY_ECAP=<n>   (LOSSY)  verify-window expert cap, applied to the router's top-k of a tree-verify window
//   k3_gqa_shared_part/_reduce STRATA_INK_GQA_SHARED=1      (not bit-exact: reduction order)  shared-K/V split-KV attention of the global visits
// No kernel here is launched unless its switch is on.
#pragma once

#include "ink_hip_cap.h"
#include "ink_hip_ops.hip.h"
#include "ink_hip_tree.hip.h"

namespace strata::inkling2::hip {

// ---- k4_verify_ecap ----------------------------------------------------------------------------------------------------------------------------------
// Grid 1, block 32 (lane 0 works; M <= 16 rows x k = 8 entries, 128 steps).  The rule of cap::verify_ecap_drop: row 0 keeps its entries; each later row keeps
// the experts already read and adds at most `cap` new ones in routing order; every other entry gets weight 0 and row 0's rank-0 expert id (an expert that is
// read anyway, so no extra expert in the grouped path and no out-of-range id in the direct path).  No renormalisation.  Ids outside 0..127 are left alone.
__global__ void __launch_bounds__(32) k4_verify_ecap(
    int32_t* __restrict__ topk_ids,   // [B, k]
    float* __restrict__ topk_w,       // [B, k]
    int B, int k, int cap) {
    if (threadIdx.x != 0 || B < 2 || cap < 0) return;
    __shared__ unsigned char rd[cap::kExperts];   // lane 0 only; LDS instead of a private array (a run-time indexed private array goes to scratch)
    for (int e = 0; e < cap::kExperts; ++e) rd[e] = 0;
    const int32_t keep = topk_ids[0];
    for (int j = 0; j < k; ++j) {
        const int32_t e = topk_ids[j];
        if (e >= 0 && e < cap::kExperts) rd[e] = 1;
    }
    for (int t = 1; t < B; ++t) {
        int added = 0;
        for (int j = 0; j < k; ++j) {
            const int i = t * k + j;
            const int32_t e = topk_ids[i];
            if (e < 0 || e >= cap::kExperts || rd[e]) continue;
            if (added < cap) { rd[e] = 1; ++added; }
            else { topk_ids[i] = keep; topk_w[i] = 0.0f; }
        }
    }
}

// ---- k3_gqa_shared_part / _reduce --------------------------------------------------------------------------------------------------------------------
// Split-KV (flash decoding) attention of a GLOBAL visit in which one block reads each K/V token ONCE for the 3 query heads of its GQA group and for up to R rows:
//   decode (tmeta == nullptr):  M = 1 row, keys [0, pos], read from the paged pool (the current key is stored before the attention, as for every decode kernel).
//   tree verify (tmeta != null): rows 0..M-1 of one slot share the committed prefix [0, base_pos); the ancestors inside the window (bitmask) come from the
//                                FP16 tree scratch in one extra block (split index n_cfg), like k3_flash_swa_gqa_tree.
// The shipped kernels run one block per (q head, row [, split]): the K/V of a kv head are fetched 3 x (decode) or 3 x M times (verify) and only the cache
// dedupes them.  Here the per-key arithmetic of one (row, head) query is the one of k3_flash_splitkv_part_dyn (same dot order, same online softmax, same
// 8-wave merge); only the split boundaries (cap::gqa_split_range: whole 64-token pages, ceil(len / chunk) splits capped at n_cfg) differ from the shipped
// 4 splits, so the result is NOT bit-exact to the shipped kernel and is deterministic run to run (fixed merge order).
// KV_MODE 0 = FP16 pool, 1 = FP8-layout pool (e4m3, decoded by e4m3fn_x4_to_f32).
// Grid (n_kv_heads, ceil(M / R), n_cfg + (tmeta ? 1 : 0)), block 256.  Partials [M, n_q_heads, n_cfg + 1, 130] (128 values, running max, running sum).
// Requires n_q_heads == 3 * n_kv_heads, head_dim 128 (the host checks).
template <int KV_MODE, int R>
__global__ void __launch_bounds__(256) k3_gqa_shared_part(
    const float* __restrict__ Q,            // [M, n_q_heads, 128]
    const float* __restrict__ rel_bias,     // nullptr or [M, n_q_heads, max_rel]
    const float* __restrict__ sink_logit,   // nullptr or [M, n_q_heads]
    const int32_t* __restrict__ slot_ids,   // decode: [1]
    const TreeMetaDev* __restrict__ tmeta,  // verify: tree metadata, decode: nullptr
    const int32_t* __restrict__ pos,        // [M]
    const int32_t* __restrict__ page_table,
    int max_pages_per_slot,
    const void* __restrict__ k_pool,
    const void* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const half_t* __restrict__ tree_k,      // [kTreeMaxM, n_kv_heads * 128] (verify only)
    const half_t* __restrict__ tree_v,
    float* __restrict__ partials,
    int M, int n_q_heads, int n_kv_heads, int max_rel, int n_cfg, int chunk) {
    constexpr int G = 3;                    // query heads per kv head
    constexpr int RG = R * G;
    const int wave = threadIdx.x >> 5;      // 0..7
    const int lane = threadIdx.x & 31;
    const int kvh = blockIdx.x;
    const int row0 = blockIdx.y * R;
    const int sp = blockIdx.z;
    if (kvh >= n_kv_heads || row0 >= M) return;

    const int slot = (tmeta != nullptr) ? tmeta->slot : slot_ids[0];
    const int len = (tmeta != nullptr) ? tmeta->base_pos : (pos[0] + 1);
    const int n_eff = cap::gqa_n_eff(len, n_cfg, chunk);
    const bool tree_blk = (tmeta != nullptr && sp == n_cfg);
    if (!tree_blk && sp >= n_eff) return;
    const int n_parts = n_cfg + 1;

    const int d0 = lane * 4;
    const int elems = n_kv_heads * 128;
    const int kv_off = kvh * 128 + d0;
    const float scale = rsqrtf(128.0f);

    float q[RG][4];
    float max_l[RG], sum_e[RG], o[RG][4];
    const float* rb[RG];
    int cpos[RG];
    bool act[RG];
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int r = i / G, g = i % G;
        const int row = row0 + r;
        const int qh = kvh * G + g;
        act[i] = row < M;
        const int rr = act[i] ? row : 0;
        const float4 qv = *reinterpret_cast<const float4*>(Q + (static_cast<size_t>(rr) * n_q_heads + qh) * 128 + d0);
        q[i][0] = qv.x * scale; q[i][1] = qv.y * scale; q[i][2] = qv.z * scale; q[i][3] = qv.w * scale;
        cpos[i] = pos[rr];
        rb[i] = rel_bias ? (rel_bias + (static_cast<size_t>(rr) * n_q_heads + qh) * max_rel) : nullptr;
        const bool sink0 = (sp == 0 && wave == 0 && sink_logit != nullptr);
        max_l[i] = sink0 ? sink_logit[static_cast<size_t>(rr) * n_q_heads + qh] : -1e30f;
        sum_e[i] = sink0 ? 1.0f : 0.0f;
        o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    }

    if (!tree_blk) {
        const cap::KeyRange kr = cap::gqa_split_range(len, n_eff, sp);
        const int32_t* pt_row = page_table + static_cast<size_t>(slot) * max_pages_per_slot;
        for (int kp = kr.beg + wave; kp < kr.end; kp += 8) {
            const int phys = pt_row[kp >> 6];
            const size_t tok_base = static_cast<size_t>(phys) * 64 + (kp & 63);
            const size_t base = tok_base * elems + kv_off;
            float k0, k1, k2, k3, v0, v1, v2, v3;
            if constexpr (KV_MODE == 1) {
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
#pragma unroll
            for (int i = 0; i < RG; ++i) {
                if (!act[i]) continue;
                float sc = wave32_sum(fmaf(q[i][0], k0, fmaf(q[i][1], k1, fmaf(q[i][2], k2, q[i][3] * k3))));
                const int dist = cpos[i] - kp;
                if (rb[i] && dist < max_rel) sc += rb[i][dist];
                const float new_max = fmaxf(max_l[i], sc);
                const float alpha = __expf(max_l[i] - new_max);
                const float beta = __expf(sc - new_max);
                o[i][0] = fmaf(o[i][0], alpha, beta * v0);
                o[i][1] = fmaf(o[i][1], alpha, beta * v1);
                o[i][2] = fmaf(o[i][2], alpha, beta * v2);
                o[i][3] = fmaf(o[i][3], alpha, beta * v3);
                sum_e[i] = fmaf(sum_e[i], alpha, beta);
                max_l[i] = new_max;
            }
        }

        // 8-wave merge, one query at a time through a small LDS tile (every thread runs every iteration: M and R are block-uniform)
        __shared__ float s_max[8];
        __shared__ float s_sum[8];
        __shared__ alignas(16) float4 s_o[8][32];
#pragma unroll
        for (int i = 0; i < RG; ++i) {
            if (lane == 0) { s_max[wave] = max_l[i]; s_sum[wave] = sum_e[i]; }
            s_o[wave][lane] = make_float4(o[i][0], o[i][1], o[i][2], o[i][3]);
            __syncthreads();
            if (wave == 0 && act[i]) {
                float gmax = -1e30f;
#pragma unroll
                for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_max[w]);
                float tot_s = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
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
                const int row = row0 + i / G, qh = kvh * G + i % G;
                float* dst = partials + ((static_cast<size_t>(row) * n_q_heads + qh) * n_parts + sp) * 130;
                *reinterpret_cast<float4*>(dst + d0) = make_float4(r0, r1, r2, r3);
                if (lane == 0) { dst[128] = gmax; dst[129] = tot_s; }
            }
            __syncthreads();
        }
        return;
    }

    // tree block: the ancestors inside the window (FP16 scratch), one query per wave step, no LDS merge
    for (int i = wave; i < RG; i += 8) {
        if (!act[i]) continue;
        const int row = row0 + i / G, qh = kvh * G + i % G;
        const uint32_t tmask = tmeta->mask[row];
        float ml = -1e30f, se = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        // pick this query's registers (i is wave-uniform, the arrays are indexed at run time only through this switch-free copy)
#pragma unroll
        for (int j = 0; j < RG; ++j) {
            if (j == i) { q0 = q[j][0]; q1 = q[j][1]; q2 = q[j][2]; q3 = q[j][3]; }
        }
        const float* rbr = rel_bias ? (rel_bias + (static_cast<size_t>(row) * n_q_heads + qh) * max_rel) : nullptr;
        const int cur = pos[row];
        for (int j = 0; j < M; ++j) {
            if (((tmask >> j) & 1u) == 0u) continue;
            const size_t tbase = static_cast<size_t>(j) * elems + kv_off;
            const uint2 kw = *reinterpret_cast<const uint2*>(tree_k + tbase);
            const uint2 vw = *reinterpret_cast<const uint2*>(tree_v + tbase);
            float k0, k1, k2, k3, v0, v1, v2, v3;
            h2_unpack(kw.x, k0, k1); h2_unpack(kw.y, k2, k3);
            h2_unpack(vw.x, v0, v1); h2_unpack(vw.y, v2, v3);
            float sc = wave32_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
            const int dist = cur - pos[j];
            if (rbr && dist >= 0 && dist < max_rel) sc += rbr[dist];
            const float new_max = fmaxf(ml, sc);
            const float alpha = __expf(ml - new_max);
            const float beta = __expf(sc - new_max);
            a0 = fmaf(a0, alpha, beta * v0); a1 = fmaf(a1, alpha, beta * v1);
            a2 = fmaf(a2, alpha, beta * v2); a3 = fmaf(a3, alpha, beta * v3);
            se = fmaf(se, alpha, beta);
            ml = new_max;
        }
        float* dst = partials + ((static_cast<size_t>(row) * n_q_heads + qh) * n_parts + n_cfg) * 130;
        *reinterpret_cast<float4*>(dst + d0) = make_float4(a0, a1, a2, a3);
        if (lane == 0) { dst[128] = ml; dst[129] = se; }
    }
}

// Stage 2: merges the row's n_eff prefix partials in split order 0..n_eff-1, then the tree partial (index n_cfg) when tmeta != nullptr (fixed order,
// deterministic run to run), and applies sigmoid(gate_attn).  Grid (n_q_heads, M), block 32.
__global__ void __launch_bounds__(32) k3_gqa_shared_reduce(
    const float* __restrict__ partials,     // [M, n_q_heads, n_cfg + 1, 130]
    const float* __restrict__ gate_attn,    // nullptr or [M, n_q_heads, 128]
    float* __restrict__ O_out,              // [M, n_q_heads, 128]
    const int32_t* __restrict__ pos,
    const TreeMetaDev* __restrict__ tmeta,
    int M, int n_q_heads, int n_cfg, int chunk) {
    const int lane = threadIdx.x & 31;
    const int qh = blockIdx.x;
    const int m = blockIdx.y;
    if (qh >= n_q_heads || m >= M) return;
    const int d0 = lane * 4;
    const int len = (tmeta != nullptr) ? tmeta->base_pos : (pos[0] + 1);
    const int n_eff = cap::gqa_n_eff(len, n_cfg, chunk);
    const int n_parts = n_cfg + 1;
    const float* base = partials + (static_cast<size_t>(m) * n_q_heads + qh) * n_parts * 130;
    const int total = n_eff + (tmeta != nullptr ? 1 : 0);

    float gmax = -1e30f;
    for (int s = 0; s < total; ++s) {
        const int pidx = (s < n_eff) ? s : n_cfg;
        gmax = fmaxf(gmax, base[pidx * 130 + 128]);
    }
    float tot_s = 0.0f, r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int s = 0; s < total; ++s) {
        const int pidx = (s < n_eff) ? s : n_cfg;
        const float ls = base[pidx * 130 + 129];
        if (ls > 0.0f) {
            const float wt = __expf(base[pidx * 130 + 128] - gmax);
            tot_s += wt * ls;
            const float4 p = *reinterpret_cast<const float4*>(base + pidx * 130 + d0);
            r0 = fmaf(wt, p.x, r0); r1 = fmaf(wt, p.y, r1);
            r2 = fmaf(wt, p.z, r2); r3 = fmaf(wt, p.w, r3);
        }
    }
    const float inv_s = 1.0f / fmaxf(tot_s, 1e-30f);
    r0 *= inv_s; r1 *= inv_s; r2 *= inv_s; r3 *= inv_s;
    if (gate_attn != nullptr) {
        const float4 gv = *reinterpret_cast<const float4*>(gate_attn + (static_cast<size_t>(m) * n_q_heads + qh) * 128 + d0);
        r0 *= 1.0f / (1.0f + __expf(-gv.x));
        r1 *= 1.0f / (1.0f + __expf(-gv.y));
        r2 *= 1.0f / (1.0f + __expf(-gv.z));
        r3 *= 1.0f / (1.0f + __expf(-gv.w));
    }
    *reinterpret_cast<float4*>(O_out + (static_cast<size_t>(m) * n_q_heads + qh) * 128 + d0) = make_float4(r0, r1, r2, r3);
}

}  // namespace strata::inkling2::hip
