// engine/metal/src/hy4flash_gguf/msl/hy4_gpu_route_v2.metal
// Cleanroom 100% GPU-Side MoE Routing, Prefill Ragged-Tile Planning (mm_clear/mm_hist/mm_scan6/mm_place/mm_gather/mm_combine),
// and Deduplicated W=1..8 Verify MoE Grouping for Hy4.1-Flash Metal.
//
// Eliminates ALL 41-82 host router MTLSharedEvent cuts, ALL 42 synchronous prefill command buffers, and
// CPU MoeSlots::fill() red-black tree / flat sorting stalls on resident UMA Macs!
//
// Exact Hy4.1 router semantics preserved bit-for-bit:
//   probs[e]  = 1 / (1 + exp(-logits[e]))
//   biased[e] = probs[e] + bias[e]
//   sel       = top-K (16) of biased[e], ties strictly to SMALLER expert id
//   w[r]      = probs[sel[r]] / max(sum_r probs[sel[r]], floor) * w_scale   (sum in selection order r = 0..K-1)

// ====================================================================================================================
// 1. Prefill Ragged-Tile GPU Planner (mm_clear -> mm_hist -> mm_scan6 -> mm_place -> mm_gather_f16 -> mm_combine)
// ====================================================================================================================
struct Hy4V2MmPlanArgs {
    uint n_ent;       // T * topk (e.g. 4096 * 16 = 65536)
    uint topk;        // 16
    uint n_expert;    // 512 (<= 1024)
    uint ms;          // group size in 16-row subtiles (4 for M3/M4 mm_gu6_m3, 8 for M5 mm_gu7)
    uint n_blocks;    // ceil(n_ent / 1024)
    uint gu_gx;       // ceil(n_ff / TN_gu)
    uint dn_gx;       // ceil(n_latent / TN_dn)
    uint n_latent;    // 1536 (used by gather / combine)
    uint n_tok;       // T
};

// Clear srt_tok[0..max_rows-1] to -1 (padding sentinel).  grid (ceil(max_rows / 256)), threads 256.
kernel void hy4_v2_mm_clear(device int* srt_tok [[buffer(0)]], constant uint& n [[buffer(1)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid < n) srt_tok[gid] = -1;
}

// Per 1024-entry block expert histogram: bcnt[block * n_expert + e].
// grid (n_blocks), threads 1024.
kernel void hy4_v2_mm_hist(device const int* ids [[buffer(0)]], device uint* bcnt [[buffer(1)]],
                           constant Hy4V2MmPlanArgs& a [[buffer(2)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint h[1024];
    for (uint e = tid; e < a.n_expert; e += 1024u)
        atomic_store_explicit(&h[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i = tg.x * 1024u + uint(tid);
    if (i < a.n_ent) {
        const int ex = ids[i];
        if (ex >= 0 && uint(ex) < a.n_expert)
            atomic_fetch_add_explicit(&h[uint(ex)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < a.n_expert; e += 1024u)
        bcnt[tg.x * a.n_expert + e] = atomic_load_explicit(&h[e], memory_order_relaxed);
}

// Ragged-tile prefix scan & indirect dispatch grid builder: 1 threadgroup of `n_expert` threads (512 <= 1024).
// Writes:
//   boff[block * n_expert + e]  = expert e's entries before `block`
//   eoff[e]                     = expert e's first padded row (multiple of 16)
//   tiles[i]                    = int2(expert | (nsub << 16), row0)   where nsub in 1..ms
//   meta[0]   = all_tiles,      meta[1]   = all_rows
//   meta[2..4]= (gu_gx, all_tiles, 1)  indirect grid for hy4_v2_mm_gu7 / mm_gu6_m3 / mm_gu6_tg
//   meta[5..7]= (dn_gx, all_tiles, 1)  indirect grid for hy4_v2_mm_down7 / mm_down6_m3
//   meta[8..10]=(all_rows, 1, 1)       indirect grid for hy4_v2_mm_gather_f16
kernel void hy4_v2_mm_scan6(device const uint* bcnt [[buffer(0)]], device uint* boff [[buffer(1)]],
                            device uint* eoff [[buffer(2)]], device int2* tiles [[buffer(3)]],
                            device uint* meta [[buffer(4)]], constant Hy4V2MmPlanArgs& a [[buffer(5)]],
                            ushort tid [[thread_index_in_threadgroup]], ushort nth [[threads_per_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_rows[32], s_tiles[32];
    for (uint i = tid; i < 32u; i += uint(nth)) { s_rows[i] = 0u; s_tiles[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e = uint(tid);
    const uint ms = a.ms;
    uint tot = 0u;
    if (e < a.n_expert) {
        for (uint b = 0u; b < a.n_blocks; ++b) {
            boff[b * a.n_expert + e] = tot;
            tot += bcnt[b * a.n_expert + e];
        }
    }
    const uint nsub = (tot + 15u) / 16u;
    const uint rows = nsub * 16u;
    const uint nt   = (nsub + ms - 1u) / ms;
    const uint pr = simd_prefix_exclusive_sum(rows);
    const uint pt = simd_prefix_exclusive_sum(nt);
    const ushort last_lane = ushort(min(31u, uint(nth) - 1u - uint(sg) * 32u));
    if (lane == last_lane) { s_rows[sg] = pr + rows; s_tiles[sg] = pt + nt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint orow = 0u, otile = 0u, all_rows = 0u, all_tiles = 0u;
    for (int i = 0; i < 32; ++i) {
        if (i < int(sg)) { orow += s_rows[i]; otile += s_tiles[i]; }
        all_rows  += s_rows[i];
        all_tiles += s_tiles[i];
    }
    if (e < a.n_expert) {
        const uint r0 = orow + pr, t0 = otile + pt;
        eoff[e] = r0;
        for (uint k = 0u; k < nt; ++k) {
            const uint n = min(ms, nsub - k * ms);
            tiles[t0 + k] = int2(int(e | (n << 16)), int(r0 + k * ms * 16u));
        }
    }
    if (tid == 0) {
        meta[0]  = all_tiles;
        meta[1]  = all_rows;
        meta[2]  = a.gu_gx;
        meta[3]  = all_tiles;
        meta[4]  = 1u;
        meta[5]  = a.dn_gx;
        meta[6]  = all_tiles;
        meta[7]  = 1u;
        meta[8]  = all_rows;
        meta[9]  = 1u;
        meta[10] = 1u;
    }
}

// Deterministic entry placement into padded expert rows: grid (n_blocks), threads 1024.
kernel void hy4_v2_mm_place(device const int* ids [[buffer(0)]], device const float* w [[buffer(1)]],
                            device const uint* boff [[buffer(2)]], device const uint* eoff [[buffer(3)]],
                            device int* srt_tok [[buffer(4)]], device float* srt_w [[buffer(5)]],
                            device int* pos [[buffer(6)]], constant Hy4V2MmPlanArgs& a [[buffer(7)]],
                            uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup int s_id[1024];
    const uint i = tg.x * 1024u + uint(tid);
    const int e = i < a.n_ent ? ids[i] : -1;
    s_id[tid] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= a.n_ent || e < 0 || uint(e) >= a.n_expert) {
        if (i < a.n_ent) pos[i] = -1;
        return;
    }
    uint rank = 0u;
    uint j = 0u;
    for (; j + 4u <= uint(tid); j += 4u) {
        rank += uint(s_id[j] == e) + uint(s_id[j + 1u] == e) +
                uint(s_id[j + 2u] == e) + uint(s_id[j + 3u] == e);
    }
    for (; j < uint(tid); ++j) rank += uint(s_id[j] == e);
    const uint row = eoff[uint(e)] + boff[tg.x * a.n_expert + uint(e)] + rank;
    srt_tok[row] = int(i / a.topk);
    srt_w[row]   = w[i];
    pos[i]       = int(row);
}

// Gather FP32 latent activations x[tok] -> contiguous FP16 XS[row] (0.0h for padding rows srt_tok[row] < 0).
// Dispatched via indirect grid meta[8..10] = (all_rows, 1, 1), threads 256.
kernel void hy4_v2_mm_gather_f16(device const float* x [[buffer(0)]], device const int* srt_tok [[buffer(1)]],
                                 device half* XS [[buffer(2)]], constant Hy4V2MmPlanArgs& a [[buffer(3)]],
                                 uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint row = tg.x;
    const int tok = srt_tok[row];
    device half4* dst = (device half4*)(XS + ulong(row) * a.n_latent);
    const uint n4 = a.n_latent >> 2;
    if (tok < 0) {
        for (uint i = tid; i < n4; i += 256u) dst[i] = half4(0.0h);
        return;
    }
    device const float4* src = (device const float4*)(x + ulong(uint(tok)) * a.n_latent);
    for (uint i = tid; i < n4; i += 256u) {
        const float4 v = src[i];
        dst[i] = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
    }
}

// Slot-ordered weighted combine: y[t][d] = sum_{k=0..topk-1} srt_w[pos[t*topk + k]] * YE[pos[t*topk + k]][d].
// Strict ascending k order preserves deterministic accumulation matching Hy4.1 semantics.
// grid (ceil(n_latent / 256), n_tok), threads 256.
kernel void hy4_v2_mm_combine(device const float* YE [[buffer(0)]], device const int* pos [[buffer(1)]],
                              device const float* srt_w [[buffer(2)]], device float* y [[buffer(3)]],
                              constant Hy4V2MmPlanArgs& a [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint d = tg.x * 256u + uint(tid);
    const uint t = tg.y;
    if (d >= a.n_latent || t >= a.n_tok) return;
    device const int* pr = pos + ulong(t) * a.topk;
    float s = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
        const int r = pr[k];
        if (r < 0) continue;
        const uint row = uint(r);
        s += YE[ulong(row) * a.n_latent + d] * srt_w[row];
    }
    y[ulong(t) * a.n_latent + d] = s;
}

// ====================================================================================================================
// 2. Decode & DFly2.1 Verify (W = 1..8) GPU-Side Fused Router + Deduplicated MoE Grouping
//    Replaces 41-82 host MTLSharedEvent cuts + CPU MoeSlots::fill() on 100% resident UMA!
// ====================================================================================================================
// Fixed compact plan layout for W <= 8, topk <= 16 (max_ent = 128):
//   plan[0]              : n_groups (distinct experts active across the window)
//   plan[4..6]           : indirect grid (gu_gx, n_groups, 1)
//   plan[8..10]          : indirect grid (dn_gx, n_groups, 1)
//   plan[12..14]         : indirect grid (gu_gx, n_cold, 1)   (optional cold cnt<=4)
//   plan[16..18]         : indirect grid (gu_gx, n_hot,  1)   (optional hot  cnt>=5)
//   plan[20..20+128)     : gexp[g]     (ascending expert id)
//   plan[148..148+129)   : gstart[g]   (start entry of group g; gstart[n_groups] = n_ent)
//   plan[280..280+128)   : etok[c]     (token index 0..n_tok-1)
//   plan[408..408+128)   : ew[c]       (routing weight float bits)
//   plan[536..536+128)   : tokent[i]   (entry index of selection i = t * topk + slot)
//   plan[664..664+128)   : cold_g[]
//   plan[792..792+128)   : hot_g[]
// Total ints = 920 (3,680 bytes per layer — 150 KiB for all 41 layers!).
#define HY4_V2_VP_NG      0
#define HY4_V2_VP_IGU     4
#define HY4_V2_VP_IDN     8
#define HY4_V2_VP_ICOLD   12
#define HY4_V2_VP_IHOT    16
#define HY4_V2_VP_GEXP    20
#define HY4_V2_VP_GSTART  148
#define HY4_V2_VP_ETOK    280
#define HY4_V2_VP_EW      408
#define HY4_V2_VP_TOKENT  536
#define HY4_V2_VP_COLD_G  664
#define HY4_V2_VP_HOT_G   792
#define HY4_V2_VP_INTS    920

struct Hy4V2VerifyRouteArgs {
    uint n_expert;     // 512 (<= 1024)
    uint topk;         // 16  (<= 16 for W<=8 -> max 128 entries)
    uint n_tok;        // 1..8
    uint l_stride;     // floats between token logit rows
    uint id_stride;    // ints between token id rows
    uint w_stride;     // floats between token weight rows
    uint gu_gx;        // gate/up row threadgroups
    uint dn_gx;        // down row threadgroups
    float w_scale;     // 3.998
    float floor_val;   // 2^-14 = 6.103515625e-5
};

// Helper: exact Hy4.1 sigmoid + bias top-K selection for one token in one simdgroup (32 lanes).
// Bit-exact with hy4_flash_router.metal!
static inline void hy4_v2_route_one_tok_sg(device const float* lr, device const float* bias,
                                           device int* ids_out, device float* w_out,
                                           threadgroup int* s_ids, threadgroup float* s_w,
                                           uint n_expert, uint topk, float w_scale, float floor_val,
                                           ushort lane) {
    // 512 / 32 = 16 elements per lane (supports up to 1024 experts -> 32 per lane)
    float tb[32], tp[32];
    const uint n_iter = (n_expert + 31u) >> 5;
    for (uint i = 0u; i < n_iter; ++i) {
        const uint e = i * 32u + uint(lane);
        if (e < n_expert) {
            const float p = 1.0f / (1.0f + precise::exp(-lr[e]));
            tp[i] = p;
            tb[i] = p + bias[e];
        } else {
            tp[i] = 0.0f;
            tb[i] = -INFINITY;
        }
    }
    int sel_i[16];
    float sel_p[16];
    for (uint r = 0u; r < topk; ++r) {
        float best = -INFINITY;
        int bi = 0x7FFFFFFF;
        for (uint i = 0u; i < n_iter; ++i) {
            const uint e = i * 32u + uint(lane);
            if (e < n_expert && tb[i] > best) {
                best = tb[i];
                bi = int(e);
            }
        }
        for (ushort o = 16; o > 0; o >>= 1) {
            const float ob = simd_shuffle_xor(best, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        // Broadcast winning unbiased prob from owning lane (guard against all-NaN logits -> bi = 0x7FFFFFFF)
        float wp = 0.0f;
        if (bi >= 0 && uint(bi) < n_expert) {
            const uint win_lane = uint(bi) & 31u;
            const uint win_i = uint(bi) >> 5;
            wp = (uint(lane) == win_lane) ? tp[win_i] : 0.0f;
            wp = simd_broadcast(wp, ushort(win_lane));
            if (uint(lane) == win_lane) tb[win_i] = -INFINITY;
        }
        if (lane == 0) {
            sel_i[r] = bi;
            sel_p[r] = wp;
        }
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (uint r = 0u; r < topk; ++r) sum += sel_p[r];   // exact selection-order sum
        sum = max(sum, floor_val);
        for (uint r = 0u; r < topk; ++r) {
            const float wv = sel_p[r] / sum * w_scale;      // exact 2-step order
            ids_out[r] = sel_i[r];
            w_out[r] = wv;
            s_ids[r] = sel_i[r];
            s_w[r] = wv;
        }
    }
}

// Shared deterministic deduplication & grouping body (one thread per expert, nth = n_expert <= 1024).
static inline void hy4_v2_verify_plan_body(threadgroup const int* s_ids, threadgroup const float* s_w,
                                           device int* plan, constant Hy4V2VerifyRouteArgs& a,
                                           ushort tid, ushort nth, ushort sg, ushort lane,
                                           threadgroup int* s_grp, threadgroup int* s_ent) {
    const int ne = int(a.n_tok * a.topk);
    const int e = int(tid);
    int cnt = 0;
    if (e < int(a.n_expert)) {
        for (int i = 0; i < ne; ++i) cnt += (s_ids[i] == e) ? 1 : 0;
    }
    const int has = cnt > 0 ? 1 : 0;
    const int pg = simd_prefix_exclusive_sum(has);
    const int pe = simd_prefix_exclusive_sum(cnt);
    const ushort last_lane = ushort(min(31u, uint(nth) - 1u - uint(sg) * 32u));
    if (lane == last_lane) { s_grp[sg] = pg + has; s_ent[sg] = pe + cnt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int og = 0, oe = 0;
        const int nsg = (int(nth) + 31) / 32;
        for (int i = 0; i < nsg; ++i) {
            const int g = s_grp[i], n = s_ent[i];
            s_grp[i] = og;
            s_ent[i] = oe;
            og += g;
            oe += n;
        }
        plan[HY4_V2_VP_NG]          = og;
        plan[HY4_V2_VP_IGU]         = int(a.gu_gx);
        plan[HY4_V2_VP_IGU + 1]     = og;
        plan[HY4_V2_VP_IGU + 2]     = 1;
        plan[HY4_V2_VP_IDN]         = int(a.dn_gx);
        plan[HY4_V2_VP_IDN + 1]     = og;
        plan[HY4_V2_VP_IDN + 2]     = 1;
        plan[HY4_V2_VP_GSTART + og] = oe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int my_gi = has ? (s_grp[sg] + pg) : -1;
    if (has) {
        const int gi = my_gi;
        const int off = s_ent[sg] + pe;
        plan[HY4_V2_VP_GEXP + gi]   = e;
        plan[HY4_V2_VP_GSTART + gi] = off;
        int j = 0;
        for (int i = 0; i < ne; ++i) {
            if (s_ids[i] == e) {
                plan[HY4_V2_VP_ETOK + off + j] = i / int(a.topk);
                plan[HY4_V2_VP_EW + off + j]   = as_type<int>(s_w[i]);
                plan[HY4_V2_VP_TOKENT + i]     = off + j;
                ++j;
            }
        }
    }
    // Cold (1..4 tokens) vs Hot (5..8 tokens) group classification for optional split dispatch
    const int is_cold = (cnt > 0 && cnt <= 4) ? 1 : 0;
    const int is_hot  = (cnt >= 5) ? 1 : 0;
    const int pc = simd_prefix_exclusive_sum(is_cold);
    const int ph = simd_prefix_exclusive_sum(is_hot);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == last_lane) { s_grp[sg] = pc + is_cold; s_ent[sg] = ph + is_hot; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int oc = 0, oh = 0;
        const int nsg = (int(nth) + 31) / 32;
        for (int i = 0; i < nsg; ++i) {
            const int cn = s_grp[i], hn = s_ent[i];
            s_grp[i] = oc; s_ent[i] = oh;
            oc += cn; oh += hn;
        }
        plan[HY4_V2_VP_ICOLD]     = int(a.gu_gx);
        plan[HY4_V2_VP_ICOLD + 1] = oc;
        plan[HY4_V2_VP_ICOLD + 2] = 1;
        plan[HY4_V2_VP_IHOT]      = int(a.gu_gx);
        plan[HY4_V2_VP_IHOT + 1]  = oh;
        plan[HY4_V2_VP_IHOT + 2]  = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_cold) plan[HY4_V2_VP_COLD_G + s_grp[sg] + pc] = my_gi;
    if (is_hot)  plan[HY4_V2_VP_HOT_G  + s_ent[sg] + ph] = my_gi;
}

// Single-dispatch fused router + deduplicated W=1..8 verify planner!
// grid (1), threads n_expert (512).  Eliminates BOTH separate router AND host cut/MoeSlots::fill()!
kernel void hy4_v2_verify_route_plan(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                                     device int* ids [[buffer(2)]], device float* w [[buffer(3)]],
                                     device int* plan [[buffer(4)]], constant Hy4V2VerifyRouteArgs& a [[buffer(5)]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort nth [[threads_per_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup int s_ids[128];
    threadgroup float s_w[128];
    threadgroup int s_grp[32], s_ent[32];
    const uint nsg = max(1u, (uint(nth) + 31u) >> 5);
    for (uint t = uint(sg); t < a.n_tok; t += nsg) {
        hy4_v2_route_one_tok_sg(logits + ulong(t) * a.l_stride, bias,
                                ids + ulong(t) * a.id_stride, w + ulong(t) * a.w_stride,
                                s_ids + t * a.topk, s_w + t * a.topk,
                                a.n_expert, a.topk, a.w_scale, a.floor_val, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hy4_v2_verify_plan_body(s_ids, s_w, plan, a, tid, nth, sg, lane, s_grp, s_ent);
}

// Standalone GPU verify planner when ids/w were already computed (e.g. for exact parity checks vs CPU MoeSlots).
// grid (1), threads n_expert (512).
kernel void hy4_v2_verify_plan(device const int* ids [[buffer(0)]], device const float* w [[buffer(1)]],
                               device int* plan [[buffer(2)]], constant Hy4V2VerifyRouteArgs& a [[buffer(3)]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort nth [[threads_per_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup int s_ids[128];
    threadgroup float s_w[128];
    threadgroup int s_grp[32], s_ent[32];
    const uint ne = a.n_tok * a.topk;
    for (uint i = tid; i < ne; i += uint(nth)) {
        const uint t = i / a.topk, k = i - t * a.topk;
        s_ids[i] = ids[ulong(t) * a.id_stride + k];
        s_w[i]   = w[ulong(t) * a.w_stride + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hy4_v2_verify_plan_body(s_ids, s_w, plan, a, tid, nth, sg, lane, s_grp, s_ent);
}
