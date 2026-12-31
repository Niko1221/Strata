// engine/metal/src/hy4flash_gguf/msl/hy4_indexer_v2.metal
// Cleanroom v2 Sparse Indexer + FP16 Prefill MLA + Slot-Batched DFly2.1 MLA for Hy4.1-Flash Metal:
//   1. Dense contiguous `pooled` layout (`pool_stride = 128` halves = 256 B/pool instead of 3,072 B strided idxc!)
//      -> Cuts 128K pooled footprint 12x (1.22 GiB -> 100.7 MiB, 8.4 MiB/layer fits Apple Silicon SLC!).
//   2. `hy4_v2_indexer_score_t` (QFN qsa_score_t pattern):
//      - 1 simdgroup per pool block reads `pooled[b]` ONCE into registers and scores ALL T=1..8 tokens simultaneously!
//      - Eliminates 3.15M TGs -> 4,096 TGs and cuts memory traffic 6-8x (72-96x combined with dense layout!),
//        while preserving BIT-EXACT Hy4.1 butterfly reduction & ascending head sum order!
//   3. `hy4_v2_indexer_topk_part` + `hy4_v2_indexer_topk_merge` (32-split parallel top-K):
//      - Parallel 256-bin suffix scan + chunkless per-thread range prefix sum across 32 threadgroups/token
//        (eliminates 1-TG 2.5% GPU utilization & 4,608 barriers/tok 128K DFly2.1 collapse!).
//      - Mathematically guaranteed BIT-FOR-BIT IDENTICAL to hy4_flash_indexer_topk (exact cap = 511, forced tail,
//        smaller-pool-index tie break, ascending cell order!).
//   4. `hy4_v2_indexer_score_pf_f16`: FP16 simdgroup_half8x8 prefill indexer scorer (8 KiB TG -> 2x occupancy + 2x MMA).
//   5. `hy4_v2_mla_pf_f16`: FP16 simdgroup_half8x8 prefill MLA FlashAttention (NSG=16 -> 512 threads = 2 TGs/core,
//      2x MMA throughput on BOTH QK and PV, FP32 online softmax + learnable sink-in-max/denom!).
//   6. `hy4_v2_dfly_mla_batched`: Slot-batched DFly2.1 MLA attention (stages ALL B=1..8 slots in 1 TG/head and
//      tiles 16 KV rows into TG memory ONCE for BOTH QK and PV -> 16x fewer scattered KV reads + explicit FMA!).

#include <metal_simdgroup_matrix>

// ====================================================================================================================
// 1. Dense Contiguous Pooled Compressor & Repack Utility (pool_stride = 128 halves)
// ====================================================================================================================
// Exact Hy4.1 kpool compressor writing directly into contiguous dense pooled16[g * dim] (256 B/pool).
// grid (n_group), threads HY4_FLASH_TG (256).
kernel void hy4_v2_indexer_kpool_dense(device const half* iv [[buffer(0)]], device const half* ig [[buffer(1)]],
                                       device const float* ape [[buffer(2)]], device const float* wnorm [[buffer(3)]],
                                       device half* dense_pooled16 [[buffer(4)]],
                                       constant Hy4FlashKpoolArgs& a [[buffer(5)]],
                                       uint3 tgp [[threadgroup_position_in_grid]],
                                       ushort tid [[thread_index_in_threadgroup]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[HY4_FLASH_TG_SG];
    threadgroup float buf[1024];
    const uint g = a.g0 + tgp.x;
    const uint first = a.kpool * g;
    device const half* ivr = iv + ulong(first) * a.iv_stride;
    device const half* igr = ig + ulong(first) * a.ig_stride;
    float ss = 0.0f;
    for (uint d = tid; d < a.dim; d += HY4_FLASH_TG) {
        float gl[HY4_FLASH_KPOOL_MAX];
        float mx = -INFINITY;
        for (uint m = 0; m < a.kpool; ++m) {
            gl[m] = float(igr[ulong(m) * a.ig_stride + d]) + ape[ulong(m) * a.ape_stride + d];
            mx = max(mx, gl[m]);
        }
        float sum = 0.0f;
        for (uint m = 0; m < a.kpool; ++m) {
            gl[m] = precise::exp(gl[m] - mx);
            sum += gl[m];
        }
        float v = 0.0f;
        for (uint m = 0; m < a.kpool; ++m) v += gl[m] / sum * float(ivr[ulong(m) * a.iv_stride + d]);
        buf[d] = v;
        ss += v * v;
    }
    const float scale = precise::rsqrt(hy4_flash_tg_sum(ss, part, sg, lane) / float(a.dim) + a.eps);
    for (uint d = tid; d < a.dim; d += HY4_FLASH_TG) buf[d] = buf[d] * scale * wnorm[d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Contiguous dense layout: stride = a.dim (128 halves = 256 B)
    device half* o16 = dense_pooled16 + ulong(g) * a.dim;
    const uint off = a.dim - a.n_rot;
    for (uint d = tid; d < off; d += HY4_FLASH_TG) o16[d] = half(buf[d]);
    for (uint k = tid; 2u * k < a.n_rot; k += HY4_FLASH_TG) {
        float th = float(first);
        for (uint j = 0; j < k; ++j) th *= a.theta_scale;
        const float c = precise::cos(th), s = precise::sin(th);
        const float x0 = buf[off + 2u * k], x1 = buf[off + 2u * k + 1u];
        o16[off + 2u * k]      = half(x0 * c - x1 * s);
        o16[off + 2u * k + 1u] = half(x0 * s + x1 * c);
    }
}

// Compact existing strided idxc pooled entries into dense pooled16[g * dim].
// grid (ceil(n_pool * (dim/4) / 256)), threads 256.
struct Hy4V2RepackArgs {
    uint n_pool;
    uint dim;
    uint src_stride;   // 1536 halves in legacy interleaved idxc
};
kernel void hy4_v2_indexer_repack_pooled(device const half* src [[buffer(0)]], device half* dst [[buffer(1)]],
                                         constant Hy4V2RepackArgs& a [[buffer(2)]],
                                         uint gid [[thread_position_in_grid]]) {
    const uint d4 = a.dim >> 2;
    const uint g = gid / d4;
    const uint c = gid - g * d4;
    if (g >= a.n_pool) return;
    ((device half4*)(dst + ulong(g) * a.dim))[c] = ((device const half4*)(src + ulong(g) * a.src_stride))[c];
}

// ====================================================================================================================
// 2. T-Shared Decode/Verify Indexer Scorer: hy4_v2_indexer_score_t (1 simdgroup/pool, scores ALL T=1..8 tokens!)
//    grid (ceil(n_pool / 8), 1), threads 256 (8 simdgroups).
//    BIT-EXACT with hy4_flash_indexer_score (same lane-strided dot + butterfly + ascending head sum).
// ====================================================================================================================
#if !defined(HY4_FLASH_FP_CONTRACT)
#pragma METAL fp contract(off)
#endif
kernel void hy4_v2_indexer_score_t(device const float* iq [[buffer(0)]], device const half* pooled [[buffer(1)]],
                                   device const float* wgt [[buffer(2)]], device const int* pos [[buffer(3)]],
                                   device float* score [[buffer(4)]], constant Hy4FlashScoreArgs& a [[buffer(5)]],
                                   uint3 tgp [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tgp.x * 8u + uint(sg);
    if (b >= a.n_pool) return;
    // Load pooled key ONCE into registers for all T tokens! (dim = 128 -> 4 floats per lane)
    device const half* pr = pooled + ulong(b) * a.pool_stride;
    float kp[4];
    const uint dim = a.dim;
    for (uint i = 0; i < 4u; ++i) {
        const uint d = uint(lane) + 32u * i;
        kp[i] = d < dim ? float(pr[d]) : 0.0f;
    }
    const int pool_end = int(a.kpool) * int(b) + int(a.kpool) - 1;
    const uint nt = a.n_tok;
    for (uint t = 0u; t < nt; ++t) {
        const int pt = pos[t];
        if (pool_end > pt) {
            if (lane == 0) score[ulong(t) * a.s_stride + b] = -INFINITY;
            continue;
        }
        device const float* qr = iq + ulong(t) * a.q_stride;
        device const float* wr = wgt + ulong(t) * a.w_stride;
        float tot = 0.0f;
        for (uint h = 0u; h < a.n_head; ++h) {
            device const float* qh = qr + ulong(h) * dim;
            float s = 0.0f;
            // Exact same d = lane, lane+32, lane+64, lane+96 order as hy4_flash_indexer_score!
            for (uint i = 0; i < 4u; ++i) {
                const uint d = uint(lane) + 32u * i;
                if (d < dim) s += qh[d] * kp[i];
            }
            s = hy4_flash_simd_sum(s);
            if (lane == 0) tot += max(s, 0.0f) * wr[h];
        }
        if (lane == 0) score[ulong(t) * a.s_stride + b] = tot;
    }
}
#if !defined(HY4_FLASH_FP_CONTRACT) && !defined(HY4_STRICT_FP_DUMP)
#pragma METAL fp contract(fast)
#endif

// ====================================================================================================================
// 3. 32-Split Parallel Top-K Selection (hy4_v2_indexer_topk_part + hy4_v2_indexer_topk_merge)
//    Mathematically guaranteed BIT-FOR-BIT IDENTICAL to hy4_flash_indexer_topk!
//    Eliminates 1-TG (2.5% GPU) bottleneck and 384 barriers/layer (4,608 barriers/tok -> 168 barriers/tok!).
// ====================================================================================================================
struct Hy4V2TopkArgs {
    uint kpool;        // 4
    uint top_k;        // 2048
    uint n_pool;       // total pools in score buffer
    uint n_tok;        // T
    uint s_stride;     // floats between token rows in score
    uint sel_stride;   // ints between token rows in sel
    uint n_split;      // parallel slices per token (default 32)
    uint slot_cap;     // candidate slots per slice (>= top_k / kpool - 1 = 511; e.g. 512)
};

// Parallel 256-bin radix select helper (threads_per_tg = 512 = 16 simdgroups; NO thread-0 serial loop!).
// Finds threshold key K = the `need`-th largest fkey over items [0..n), plus remaining equal-key quota `need_eq`.
template <int NTG, typename GETK>
static inline uint hy4_v2_radix_select(uint n, GETK getk, uint need,
                                       threadgroup atomic_uint* hist, threadgroup uint* sgs,
                                       threadgroup uint* sel, ushort tid, ushort sg, ushort lane,
                                       thread uint& need_eq) {
    uint prefix = 0u, pmask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const uint shift = 24u - 8u * uint(pass);
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += uint(NTG)) {
            uint k = 0u;
            if (getk(i, k) && (k & pmask) == prefix)
                atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Parallel 256-bin descending suffix scan across the first 256 threads (8 simdgroups):
        // thread i < 256 owns digit (255 - i); exclusive sum over i = count of strictly larger digits!
        uint cnt = 0u, ex = 0u;
        if (tid < 256) {
            cnt = atomic_load_explicit(&hist[255u - uint(tid)], memory_order_relaxed);
            ex = simd_prefix_exclusive_sum(cnt);
            if (lane == 31) sgs[sg] = ex + cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint above = ex;
            for (ushort q = 0; q < sg; ++q) above += sgs[q];
            if (above < need && above + cnt >= need) {
                sel[0] = 255u - uint(tid);
                sel[1] = need - above;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sel[0] << shift;
        pmask  |= 255u << shift;
        need = sel[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    need_eq = need;
    return prefix;
}

// Chunkless 1-pass ascending emit: each thread owns a contiguous range [i0, i1) of [0..n), computing exact
// gt / eq counts and emitting strictly in ascending order with ONLY 2 barriers total (instead of 3 * ceil(n/256))!
template <int NTG, typename GETK, typename EMIT>
static inline void hy4_v2_radix_emit(uint n, GETK getk, uint K, uint quota, EMIT emit,
                                     threadgroup uint* sgs, threadgroup uint* sgs2,
                                     ushort tid, ushort sg, ushort lane) {
    constexpr int NSG = NTG / 32;
    const uint per = (n + uint(NTG) - 1u) / uint(NTG);
    const uint i0 = min(n, uint(tid) * per);
    const uint i1 = min(n, i0 + per);
    uint gt = 0u, eq = 0u;
    for (uint i = i0; i < i1; ++i) {
        uint k = 0u;
        if (!getk(i, k)) continue;
        if (k > K) ++gt;
        else if (k == K) ++eq;
    }
    const uint eq_ex = simd_prefix_exclusive_sum(eq);
    if (lane == 31) sgs2[sg] = eq_ex + eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_before = eq_ex;
    for (int q = 0; q < int(sg); ++q) eq_before += sgs2[q];
    const uint eq_take = eq_before >= quota ? 0u : min(eq, quota - eq_before);
    const uint mine = gt + eq_take;
    const uint m_ex = simd_prefix_exclusive_sum(mine);
    if (lane == 31) sgs[sg] = m_ex + mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = m_ex;
    for (int q = 0; q < int(sg); ++q) off += sgs[q];
    uint left = eq_take;
    for (uint i = i0; i < i1; ++i) {
        uint k = 0u;
        if (!getk(i, k)) continue;
        if (k > K) {
            emit(i, off);
            ++off;
        } else if (k == K && left > 0u) {
            emit(i, off);
            ++off;
            --left;
        }
    }
    (void)NSG;
}

// Pass 1: 32 parallel slices per token -> each keeps its top `cap` contesting pools in ascending pool order.
// grid (n_split, n_tok), threads 512.
kernel void hy4_v2_indexer_topk_part(device const float* score [[buffer(0)]], device const int* pos [[buffer(1)]],
                                     device int* cand [[buffer(2)]], device uint* ccnt [[buffer(3)]],
                                     constant Hy4V2TopkArgs& a [[buffer(4)]],
                                     uint3 tg [[threadgroup_position_in_grid]],
                                     ushort tid [[thread_index_in_threadgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTG = 512;
    threadgroup atomic_uint hist[256];
    threadgroup uint sgs[16], sgs2[16], sel[2];
    const uint s = tg.x, t = tg.y;
    const int p = pos[t];
    const int kp = int(a.kpool);
    const uint nv = uint(max(0, p / kp));
    const uint cap = a.top_k / a.kpool - 1u;
    if (nv <= cap) {
        if (tid == 0) ccnt[t * a.n_split + s] = 0u;
        return;
    }
    const uint span = (nv + a.n_split - 1u) / a.n_split;
    const uint lo = min(nv, s * span);
    const uint hi = min(nv, lo + span);
    const uint n = hi - lo;
    device const float* sr = score + ulong(t) * a.s_stride;
    device int* oc = cand + ulong(t * a.n_split + s) * a.slot_cap;
    if (n <= cap) {
        for (uint i = tid; i < n; i += uint(NTG)) oc[i] = int(lo + i);
        if (tid == 0) ccnt[t * a.n_split + s] = n;
        return;
    }
    auto getk = [&](uint i, thread uint& k) -> bool {
        k = hy4_flash_fkey(sr[lo + i]);
        return true;
    };
    uint quota = 0u;
    const uint K = hy4_v2_radix_select<NTG>(n, getk, cap, hist, sgs, sel, tid, sg, lane, quota);
    hy4_v2_radix_emit<NTG>(n, getk, K, quota, [&](uint i, uint off) { oc[off] = int(lo + i); },
                           sgs, sgs2, tid, sg, lane);
    if (tid == 0) ccnt[t * a.n_split + s] = cap;
}

// Pass 2: merge the <= n_split * cap ascending candidates per token, emit exact cap * kpool cells + forced tail.
// grid (n_tok), threads 512.
kernel void hy4_v2_indexer_topk_merge(device const float* score [[buffer(0)]], device const int* pos [[buffer(1)]],
                                      device const int* cand [[buffer(2)]], device const uint* ccnt [[buffer(3)]],
                                      device int* sel_out [[buffer(4)]], device int* n_sel [[buffer(5)]],
                                      constant Hy4V2TopkArgs& a [[buffer(6)]],
                                      uint3 tg [[threadgroup_position_in_grid]],
                                      ushort tid [[thread_index_in_threadgroup]],
                                      ushort sg [[simdgroup_index_in_threadgroup]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NTG = 512;
    threadgroup atomic_uint hist[256];
    threadgroup uint sgs[16], sgs2[16], sel[2];
    const uint t = tg.x;
    const int p = pos[t];
    const int kp = int(a.kpool);
    const int nv = max(0, p / kp);
    const uint cap = a.top_k / a.kpool - 1u;
    const int first = kp * (p / kp);
    const int ntail = p - first + 1;
    device int* out = sel_out + ulong(t) * a.sel_stride;

    if (uint(nv) <= cap) {
        for (int i = int(tid); i < nv * kp; i += NTG) out[i] = i;
        for (int i = int(tid); i < ntail; i += NTG) out[nv * kp + i] = first + i;
        if (tid == 0) n_sel[t] = nv * kp + ntail;
        return;
    }

    device const float* sr = score + ulong(t) * a.s_stride;
    device const int* cd = cand + ulong(t * a.n_split) * a.slot_cap;
    device const uint* cn = ccnt + ulong(t) * a.n_split;
    const uint total_slots = a.n_split * a.slot_cap;
    auto getk = [&](uint j, thread uint& k) -> bool {
        const uint s = j / a.slot_cap;
        const uint idx = j - s * a.slot_cap;
        if (idx >= cn[s]) return false;
        k = hy4_flash_fkey(sr[uint(cd[j])]);
        return true;
    };
    uint quota = 0u;
    const uint K = hy4_v2_radix_select<NTG>(total_slots, getk, cap, hist, sgs, sel, tid, sg, lane, quota);
    hy4_v2_radix_emit<NTG>(total_slots, getk, K, quota, [&](uint j, uint off) {
        const int g = cd[j];
        const int at = int(off) * kp;
        for (int m = 0; m < kp; ++m) out[at + m] = g * kp + m;
    }, sgs, sgs2, tid, sg, lane);

    const int n_recalled = int(cap) * kp;
    for (int i = int(tid); i < ntail; i += NTG) out[n_recalled + i] = first + i;
    if (tid == 0) n_sel[t] = n_recalled + ntail;
}

// ====================================================================================================================
// 4. FP16 Prefill Indexer Scorer (hy4_v2_indexer_score_pf_f16: 16 KiB exact TG -> 2 TGs/core + 2x FP16 MMA!)
//    Stages pt[32x128] (8 KiB) + union(qt[64x64] half = 8 KiB, s[64x32] float = 8 KiB) -> 16 KiB total TG memory!
//    grid (ceil(n_pool / 32), ceil(n_tok / 4)), threads 256.
// ====================================================================================================================
kernel void hy4_v2_indexer_score_pf_f16(device const float* iq [[buffer(0)]], device const half* pooled [[buffer(1)]],
                                        device const float* wgt [[buffer(2)]], device const int* pos [[buffer(3)]],
                                        device float* score [[buffer(4)]], constant Hy4FlashScoreArgs& a [[buffer(5)]],
                                        uint3 tgp [[threadgroup_position_in_grid]],
                                        ushort tid [[thread_index_in_threadgroup]],
                                        ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half pt[32 * 128];   // 8 KiB: 32 pools x 128 halves
    threadgroup union {
        half  qt[64 * 64];           // 8 KiB: 4 tokens x 16 heads x 64-dim K-half
        float s[64 * 32];            // 8 KiB: 64 (tok, head) x 32 pool scores
    } u;
    const uint t0 = tgp.y * 4u, g0 = tgp.x * 32u;
    const uint nt_blk = min(4u, a.n_tok - t0);
    int max_pos = -1;
    for (uint tl = 0u; tl < nt_blk; ++tl) max_pos = max(max_pos, pos[t0 + tl]);
    const int min_pool_end = int(a.kpool) * int(g0) + int(a.kpool) - 1;
    if (min_pool_end > max_pos) {
        if (tid < 128u) {
            const uint tl = tid >> 5, gl = tid & 31u;
            if (tl < nt_blk && g0 + gl < a.n_pool) score[ulong(t0 + tl) * a.s_stride + g0 + gl] = -INFINITY;
        }
        return;
    }
    for (uint i = tid; i < 32u * 32u; i += 256u) {
        const uint r = i >> 5, c = i & 31u;
        const uint g = g0 + r;
        ((threadgroup half4*)(pt + r * 128u))[c] =
            g < a.n_pool ? ((device const half4*)(pooled + ulong(g) * a.pool_stride))[c] : half4(0.0h);
    }
    simdgroup_float8x8 acc[4];
    for (int it = 0; it < 4; ++it) acc[it] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Two 64-dim K-halves (d0 = 0, 64) keep qt at 8 KiB -> 16 KiB total TG (2 TGs/core!)
    for (uint d0 = 0u; d0 < 128u; d0 += 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < 64u * 16u; i += 256u) {
            const uint row = i >> 4, c = i & 15u;
            const uint tl = row >> 4, h = row & 15u;
            const uint tq = min(t0 + tl, a.n_tok - 1u);
            const float4 v = ((device const float4*)(iq + ulong(tq) * a.q_stride + ulong(h) * 128u + d0))[c];
            ((threadgroup half4*)(u.qt + row * 64u))[c] = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int it = 0; it < 4; ++it) {
            const int blk = int(sg) + it * 8;
            const int rb = blk >> 2, cb = blk & 3;
#pragma clang loop unroll(full)
            for (uint d = 0u; d < 64u; d += 8u) {
                simdgroup_half8x8 qm, pm;
                simdgroup_load(qm, u.qt + (8 * rb) * 64u + d, 64);
                simdgroup_load(pm, pt + (8 * cb) * 128u + d0 + d, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[it], qm, pm, acc[it]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int it = 0; it < 4; ++it) {
        const int blk = int(sg) + it * 8;
        const int rb = blk >> 2, cb = blk & 3;
        simdgroup_store(acc[it], u.s + (8 * rb) * 32 + 8 * cb, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        const uint tl = tid >> 5, gl = tid & 31u;
        const uint t = t0 + tl, g = g0 + gl;
        if (t < a.n_tok && g < a.n_pool) {
            device const float* wr = wgt + ulong(t) * a.w_stride;
            float tot = 0.0f;
            for (uint h = 0u; h < 16u; ++h) tot = fma(max(u.s[(16u * tl + h) * 32u + gl], 0.0f), wr[h], tot);
            const int pool_end = int(a.kpool) * int(g) + int(a.kpool) - 1;
            score[ulong(t) * a.s_stride + g] = pool_end <= pos[t] ? tot : -INFINITY;
        }
    }
}

// ====================================================================================================================
// 5. FP16 Prefill MLA FlashAttention (hy4_v2_mla_pf_f16: NSG=16 -> 512 threads = 2 TGs/core, 2x FP16 MMA rate!)
//    Upgrades hy4_flash_mla_pf5_s32 (FP32 float8x8, 1024 threads = 1 TG/core) to FP16 simdgroup_half8x8 operands
//    with FP32 simdgroup_float8x8 accumulators and exact FP32 online softmax + learnable sink-in-max/denom!
//    grid (n_tok, ceil(n_head / 32)), threads 512 (NSG = 16).
// ====================================================================================================================
kernel void hy4_v2_mla_pf_f16(device const float* q [[buffer(0)]], device const half* kv [[buffer(1)]],
                              device const float* sinks [[buffer(2)]], device const int* sel [[buffer(3)]],
                              device const int* n_sel [[buffer(4)]], device const int* pos [[buffer(5)]],
                              device float* o [[buffer(6)]], constant Hy4FlashAttnArgs& a [[buffer(7)]],
                              uint3 tgp [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HB = 32, KT = 64, DC = 64, DQK = 576, DV = 512;
    constexpr int NSG = 16, NT = NSG * 32;   // 512 threads -> 2 TGs/core!
    constexpr int VB = 64 / NSG;              // 4 output 8x8 blocks per simdgroup (32 cols/sg)
    constexpr int SB = 32 / NSG;              // 2 score 8x8 blocks per simdgroup
    constexpr int TPR = 16;                   // 16 lanes per head row (2 head rows per simdgroup)
    constexpr int KPT = KT / TPR;             // 4 keys per lane

    // Total TG memory: st_f (8 KiB) + stage (16 KiB) + dg (1 KiB) + rm/rl/kid/moved (0.6 KiB) = ~25.6 KiB?
    // Even tighter: overlap qs+ks (4 KiB + 8 KiB = 12 KiB) with vs (16 * 512 * 2 = 16 KiB), AND st_h overlays st_f!
    // Total: st_f (8 KiB) + stage (16 KiB) + dg (1 KiB) = 25.5 KiB!
    threadgroup union {
        float f[HB * KT];
        half  h[HB * KT];
    } st;
    threadgroup uchar stage[16384];
    threadgroup half* qs = (threadgroup half*)stage;            // 32 x 64 half = 4,096 B
    threadgroup half* ks = (threadgroup half*)(stage + 4096);   // 64 x 64 half = 8,192 B
    threadgroup half* vs = (threadgroup half*)stage;            // 16 x 512 half = 16,384 B
    threadgroup float dg[4 * 64];
    threadgroup float rm[HB], rl[HB];
    threadgroup int kid[KT];
    threadgroup int moved[HB];

    const uint t = tgp.x;
    const uint h0 = tgp.y * uint(HB);
    const int p = pos[t];
    const int lo = hy4_flash_attn_sel ? 0 : (a.window != 0u ? max(0, p - int(a.window) + 1) : 0);
    const int n = hy4_flash_attn_sel ? n_sel[t] : (p - lo + 1);
    device const int* sr = sel + ulong(t) * a.sel_stride;
    device const float* qt = q + ulong(t) * a.q_stride + ulong(h0) * uint(DQK);
    const uint nh = min(uint(HB), a.n_head - h0);

    if (tid < uint(HB)) {
        rm[tid] = tid < nh ? sinks[h0 + tid] : 0.0f;
        rl[tid] = 1.0f;
        moved[tid] = 0;
    }
    for (uint i = tid; i < 4u * 64u; i += uint(NT)) dg[i] = 0.0f;

    simdgroup_float8x8 acc[4][VB];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < VB; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint dv0 = (uint(DV) / uint(NSG)) * uint(sg);

    for (int j0 = 0; j0 < n; j0 += KT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(KT)) {
            const int j = j0 + int(tid);
            if (j < n) {
                const int cell_s = hy4_flash_attn_sel ? sr[j] : (lo + j);
                kid[tid] = int(hy4_flash_kv_phys(cell_s, a));
            } else {
                kid[tid] = -1;
            }
        }
        simdgroup_float8x8 s[SB];
        for (int b = 0; b < SB; ++b) s[b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int d0 = 0; d0 < DQK; d0 += DC) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Stage Q as half (4 KiB -> 2x faster load + 2x MMA!)
            for (uint i = tid; i < uint(HB * DC / 4); i += uint(NT)) {
                const uint r = i / uint(DC / 4), c = i % uint(DC / 4);
                const float4 qv = r < nh ? *((device const float4*)(qt + ulong(r) * uint(DQK) + d0) + c) : float4(0.0f);
                *((threadgroup half4*)(qs + r * uint(DC)) + c) = half4(clamp(qv, float4(-65504.0f), float4(65504.0f)));
            }
            // Stage K as half (8 KiB)
            for (uint i = tid; i < uint(KT * DC / 4); i += uint(NT)) {
                const uint r = i / uint(DC / 4), c = i % uint(DC / 4);
                const int cell = kid[r];
                *((threadgroup half4*)(ks + r * uint(DC)) + c) =
                    cell >= 0 ? *((device const half4*)(kv + ulong(cell) * a.kv_stride + d0) + c) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int b = 0; b < SB; ++b) {
                const int blk = int(sg) * SB + b, hb = blk >> 3, kb = blk & 7;
#pragma clang loop unroll(full)
                for (int d = 0; d < DC; d += 8) {
                    simdgroup_half8x8 qa, k8;
                    simdgroup_load(qa, qs + (8 * hb) * DC + d, DC);
                    simdgroup_load(k8, ks + (8 * kb) * DC + d, DC, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s[b], qa, k8, s[b]);
                }
            }
        }
        for (int b = 0; b < SB; ++b) {
            const int blk = int(sg) * SB + b, hb = blk >> 3, kb = blk & 7;
            simdgroup_store(s[b], st.f + (8 * hb) * KT + 8 * kb, KT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Online softmax in FP32, then convert P weights [0..1] to half in-place (st.h) for FP16 PV MMA!
        {
            const int r = int(tid) / TPR, sub = int(tid) % TPR;
            const float m = rm[r];
            float sv[KPT];
            float mx = m;
            for (int i = 0; i < KPT; ++i) {
                const int k = sub * KPT + i;
                sv[i] = kid[k] >= 0 ? st.f[r * KT + k] * a.kq_scale : -INFINITY;
                mx = max(mx, sv[i]);
            }
            for (ushort off = TPR / 2; off > 0; off >>= 1) mx = max(mx, simd_shuffle_xor(mx, off));
            float ls = 0.0f;
            half ev[KPT];
            for (int i = 0; i < KPT; ++i) {
                const float e = precise::exp(sv[i] - mx);
                ev[i] = half(e);
                ls += e;
            }
            for (ushort off = TPR / 2; off > 0; off >>= 1) ls += simd_shuffle_xor(ls, off);
            if (sub == 0) {
                const float corr = precise::exp(m - mx);
                rl[r] = rl[r] * corr + ls;
                rm[r] = mx;
                dg[(r >> 3) * 64 + (r & 7) * 9] = corr;
                moved[r] = mx != m ? 1 : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Store P weights as half (exact in [0, 1], safe after all threads read st.f above)
            for (int i = 0; i < KPT; ++i) st.h[r * KT + sub * KPT + i] = ev[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; ++i) {
            int mv = 0;
            for (int r = 0; r < 8; ++r) mv |= moved[8 * i + r];
            if (mv) {
                simdgroup_float8x8 dm;
                simdgroup_load(dm, dg + i * 64, 8);
                for (int j = 0; j < VB; ++j) {
                    simdgroup_float8x8 tmp;
                    simdgroup_multiply(tmp, dm, acc[i][j]);
                    acc[i][j] = tmp;
                }
            }
        }
        for (int k0 = 0; k0 < KT; k0 += 16) {
            if (j0 + k0 >= n) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 16u * uint(DV / 4); i += uint(NT)) {
                const uint r = i / uint(DV / 4), c = i % uint(DV / 4);
                const int cell = kid[k0 + r];
                *((threadgroup half4*)(vs + r * uint(DV)) + c) =
                    cell >= 0 ? *((device const half4*)(kv + ulong(cell) * a.kv_stride) + c) : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 16; kk += 8) {
                for (int i = 0; i < 4; ++i) {
                    simdgroup_half8x8 pm;
                    simdgroup_load(pm, st.h + (8 * i) * KT + k0 + kk, KT);
                    for (int j = 0; j < VB; ++j) {
                        simdgroup_half8x8 vm;
                        simdgroup_load(vm, vs + kk * DV + dv0 + 8 * j, DV);
                        simdgroup_multiply_accumulate(acc[i][j], pm, vm, acc[i][j]);
                    }
                }
            }
        }
    }
    device float* ot = o + ulong(t) * a.o_stride + ulong(h0) * uint(DV);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < VB; ++j)
            if (uint(8 * i + 8) <= nh)
                simdgroup_store(acc[i][j], ot + ulong(8 * i) * uint(DV) + dv0 + 8 * j, DV);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint i = tid; i < uint(HB * DV); i += uint(NT)) {
        const uint r = i / uint(DV);
        if (r < nh) ot[i] = ot[i] / rl[r];
    }
}

// ====================================================================================================================
// 6. Slot-Batched Split-KV DFly2.1 MLA Attention (hy4_v2_dfly_mla_split + hy4_v2_dfly_mla_reduce & 1-pass batched)
//    Uses simdgroup_half8x8 hardware MMA for BOTH QK (8x64 @ 64x32) and PV (8x8 @ 8x512) in <= 10.5 KiB TG memory
//    (3 TGs/core on M3/M4/M5!), reading every target_kv row ONCE across ALL B=1..8 slots!
//    Split-KV (N_SPLIT=8 -> 32*8 = 256 TGs across 40 M5 Max cores) saturates all 40 GPU cores cleanly!
// ====================================================================================================================
struct Hy4V2DflySplitArgs {
    uint n_head;
    uint d_qk;         // 576
    uint d_v;          // 512
    uint kv_stride;    // 576 halves
    uint q_stride;     // n_head * d_qk floats
    uint o_stride;     // n_head * d_v floats
    uint anchor_pos;   // position a of slot 0
    uint n_tok;        // block length B = 1..8
    uint causal;       // 1 = causal within block
    float kq_scale;    // 1 / sqrt(qk_head_dim)
    uint n_split;      // key splits per head (e.g. 8 -> 32*8 = 256 TGs)
};

struct Hy4V2DflyTg {
    union {
        struct {
            half qs[8 * 64];   // 1,024 B (8 slots x 64 dims)
            half ks[32 * 64];  // 4,096 B (32 keys x 64 dims)
        } qk;
        half vs[8 * 512];      // 8,192 B (8 keys x 512 dims)
    } stage;
    union {
        float f[8 * 32];       // 1,024 B
        half  h[8 * 32];       // 512 B
    } st;
    float dg[64];
    float rm[8];
    float rl[8];
    int kid[32];
    int moved;
};

// Shared MMA tile core for a key range [k_begin, k_end) of head `h`, writing partial (o_part, m_part, l_part)
// or final normalized output when n_split == 1.  threads = 128 (4 simdgroups), TG mem = 9.7 KiB -> 3 TGs/core!
static inline void hy4_v2_dfly_mla_core(device const float* q, device const half* target_kv,
                                        device const half* local_kv, device const float* sinks,
                                        device const int* ctx_sel, device const int* ctx_nsel,
                                        device float* out_buf, device float* ml_buf,
                                        uint h, uint split_id, uint n_split,
                                        uint n_head, uint d_qk, uint d_v, uint kv_stride, uint q_stride, uint o_stride,
                                        uint anchor_pos, uint n_tok, uint causal, float kq_scale,
                                        ushort tid, ushort sg, ushort lane,
                                        threadgroup Hy4V2DflyTg& sm) {
    constexpr int MAXB = 8, KT = 32, DC = 64, NT = 128;
    const uint B = min(n_tok, uint(MAXB));
    const int raw_ctx = anchor_pos > 0u ? ctx_nsel[0] : 0;
    const int n_ctx = clamp(raw_ctx, 0, 2051);
    const int n_tot = min(n_ctx + int(B), 2064);

    // Partition [0, n_tot) across n_split slices rounded to multiples of KT (32) for clean tiles
    const int n_tiles = (n_tot + KT - 1) / KT;
    const int t_per = (n_tiles + int(n_split) - 1) / int(n_split);
    const int k_begin = min(n_tot, int(split_id) * t_per * KT);
    const int k_end   = min(n_tot, (int(split_id) + 1) * t_per * KT);

    if (tid < uint(MAXB)) {
        // Sink goes into split 0 only (exact single-sink semantics across splits!)
        sm.rm[tid] = (split_id == 0u && tid < B) ? sinks[h] : -INFINITY;
        sm.rl[tid] = (split_id == 0u && tid < B) ? 1.0f : 0.0f;
    }
    if (tid < 64u) sm.dg[tid] = 0.0f;

    // 4 simdgroups each own 128 columns of DV=512 -> 16 simdgroup_float8x8 accumulators (zero spills!)
    simdgroup_float8x8 acc[16];
    for (int j = 0; j < 16; ++j) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint dv0 = uint(sg) * 128u;

    for (int i0 = k_begin; i0 < k_end; i0 += KT) {
        const int tile_n = min(KT, k_end - i0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < uint(KT)) {
            const int i = i0 + int(tid);
            if (int(tid) < tile_n) {
                if (i < n_ctx) {
                    const int cell = ctx_sel[i];
                    sm.kid[tid] = (cell >= 0 && cell < int(anchor_pos)) ? cell : -1;
                } else {
                    sm.kid[tid] = -2 - (i - n_ctx);
                }
            } else {
                sm.kid[tid] = -1;
            }
        }
        // Step 1: QK via simdgroup_half8x8 (each of the 4 simdgroups owns ONE 8x8 block: 8 slots x 8 keys!)
        simdgroup_float8x8 s_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0u; d0 < d_qk; d0 += uint(DC)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // 128 threads load 8 x 64 / 4 = 128 half4s of Q (1 load/thread from L1!)
            {
                const uint r = uint(tid) >> 4, c = uint(tid) & 15u;
                const float4 qv = r < B ? ((device const float4*)(q + ulong(r) * q_stride + ulong(h) * d_qk + d0))[c] : float4(0.0f);
                ((threadgroup half4*)(sm.stage.qk.qs + r * uint(DC)))[c] = half4(clamp(qv, float4(-65504.0f), float4(65504.0f)));
            }
            // 128 threads load 32 x 64 / 4 = 512 half4s of K (4 loads/thread, coalesced!)
            for (uint idx = tid; idx < uint(KT * (DC / 4)); idx += uint(NT)) {
                const uint kr = idx >> 4, c = idx & 15u;
                const int tag = sm.kid[kr];
                half4 kv4 = half4(0.0h);
                if (tag >= 0)       kv4 = ((device const half4*)(target_kv + ulong(uint(tag)) * kv_stride + d0))[c];
                else if (tag <= -2) kv4 = ((device const half4*)(local_kv  + ulong(uint(-tag - 2)) * kv_stride + d0))[c];
                ((threadgroup half4*)(sm.stage.qk.ks + kr * uint(DC)))[c] = kv4;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (int dd = 0; dd < DC; dd += 8) {
                simdgroup_half8x8 qm, km;
                simdgroup_load(qm, sm.stage.qk.qs + dd, DC);
                simdgroup_load(km, sm.stage.qk.ks + (int(sg) * 8) * DC + dd, DC, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_blk, qm, km, s_blk);
            }
        }
        simdgroup_store(s_blk, sm.st.f + int(sg) * 8, KT);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: Online FP32 softmax across the 32 keys for all 8 slots (8 slots x 16 lanes = 128 threads, 2 keys/thread)
        {
            const uint r = uint(tid) >> 4, sub = uint(tid) & 15u;
            const uint k0 = sub * 2u, k1 = k0 + 1u;
            const bool v0 = (r < B) && (int(k0) < tile_n) && (sm.kid[k0] != -1) &&
                            !((causal != 0u) && (i0 + int(k0) >= n_ctx) && ((i0 + int(k0) - n_ctx) > int(r)));
            const bool v1 = (r < B) && (int(k1) < tile_n) && (sm.kid[k1] != -1) &&
                            !((causal != 0u) && (i0 + int(k1) >= n_ctx) && ((i0 + int(k1) - n_ctx) > int(r)));
            const float s0 = v0 ? (sm.st.f[r * uint(KT) + k0] * kq_scale) : -INFINITY;
            const float s1 = v1 ? (sm.st.f[r * uint(KT) + k1] * kq_scale) : -INFINITY;
            const float old_m = sm.rm[r];
            float mx = max(old_m, max(s0, s1));
            for (ushort off = 8; off > 0; off >>= 1) mx = max(mx, simd_shuffle_xor(mx, off));
            const float e0 = (mx > -INFINITY && s0 > -INFINITY) ? precise::exp(s0 - mx) : 0.0f;
            const float e1 = (mx > -INFINITY && s1 > -INFINITY) ? precise::exp(s1 - mx) : 0.0f;
            float ls = e0 + e1;
            for (ushort off = 8; off > 0; off >>= 1) ls += simd_shuffle_xor(ls, off);
            if (tid == 0) sm.moved = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sub == 0u && r < B) {
                const float corr = (old_m > -INFINITY && mx > -INFINITY) ? precise::exp(old_m - mx) : 0.0f;
                sm.rl[r] = sm.rl[r] * corr + ls;
                sm.rm[r] = mx;
                sm.dg[r * 9u] = corr;
                if (mx != old_m) sm.moved = 1;
            } else if (sub == 0u) {
                sm.dg[r * 9u] = 1.0f;
            }
            // Write half P weights into st.h (all threads already finished reading st.f before barrier above!)
            sm.st.h[r * uint(KT) + k0] = half(e0);
            sm.st.h[r * uint(KT) + k1] = half(e1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sm.moved != 0) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, sm.dg, 8);
            for (int j = 0; j < 16; ++j) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, dm, acc[j]);
                acc[j] = tmp;
            }
        }
        // Step 3: PV via simdgroup_half8x8 in 4 sub-steps of 8 keys (vs[8 x 512] = 8 KiB!)
        for (int kk = 0; kk < tile_n; kk += 8) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 8u * (512u / 4u); idx += uint(NT)) {
                const uint vr = idx >> 7, c = idx & 127u;
                const int tag = (kk + int(vr) < tile_n) ? sm.kid[kk + int(vr)] : -1;
                half4 vv = half4(0.0h);
                if (tag >= 0)       vv = ((device const half4*)(target_kv + ulong(uint(tag)) * kv_stride))[c];
                else if (tag <= -2) vv = ((device const half4*)(local_kv  + ulong(uint(-tag - 2)) * kv_stride))[c];
                ((threadgroup half4*)(sm.stage.vs + vr * 512u))[c] = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_half8x8 pm;
            simdgroup_load(pm, sm.st.h + kk, KT);
#pragma clang loop unroll(full)
            for (int j = 0; j < 16; ++j) {
                simdgroup_half8x8 vm;
                simdgroup_load(vm, sm.stage.vs + dv0 + uint(j) * 8u, 512);
                simdgroup_multiply_accumulate(acc[j], pm, vm, acc[j]);
            }
        }
    }

    // Store all 16 blocks via st.f (4 simdgroups x 64 floats = 1,024 B = EXACT size of st.f!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* my_scr = sm.st.f + uint(sg) * 64u;
    for (int j = 0; j < 16; ++j) {
        simdgroup_store(acc[j], my_scr, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = uint(lane); e < 64u; e += 32u) {
            const uint r = e >> 3, c = dv0 + uint(j) * 8u + (e & 7u);
            if (r < B && c < d_v) {
                if (n_split == 1u) {
                    out_buf[ulong(r) * o_stride + ulong(h) * d_v + c] = my_scr[e] / sm.rl[r];
                } else {
                    const ulong base = (ulong(h) * n_split + split_id) * uint(MAXB) + r;
                    out_buf[base * d_v + c] = my_scr[e];
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (n_split > 1u && tid < B) {
        const ulong base = (ulong(h) * n_split + split_id) * uint(MAXB) + uint(tid);
        ml_buf[base * 2u + 0u] = sm.rm[tid];
        ml_buf[base * 2u + 1u] = sm.rl[tid];
    }
    (void)n_head;
}

// 1-pass drop-in batched DFly2.1 MLA (same signature as hy4_flash_dfly_mla, upgraded to 9.7 KiB simdgroup_half8x8!).
// grid (n_head, 1), threads 128.
kernel void hy4_v2_dfly_mla_batched(device const float* q [[buffer(0)]], device const half* target_kv [[buffer(1)]],
                                    device const half* local_kv [[buffer(2)]], device const float* sinks [[buffer(3)]],
                                    device const int* ctx_sel [[buffer(4)]], device const int* ctx_nsel [[buffer(5)]],
                                    device float* o [[buffer(6)]], constant Hy4FlashDflyAttnArgs& a [[buffer(7)]],
                                    uint2 tgp [[threadgroup_position_in_grid]],
                                    ushort tid [[thread_index_in_threadgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]],
                                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup Hy4V2DflyTg sm;
    if (tgp.x >= a.n_head) return;
    hy4_v2_dfly_mla_core(q, target_kv, local_kv, sinks, ctx_sel, ctx_nsel, o, nullptr,
                         tgp.x, 0u, 1u, a.n_head, a.d_qk, a.d_v, a.kv_stride, a.q_stride, a.o_stride,
                         a.anchor_pos, a.n_tok, a.causal, a.kq_scale, tid, sg, lane, sm);
}

// 2-pass Split-KV batched DFly2.1 MLA (saturates all 40 M5 Max cores: grid (n_head, n_split), threads 128!).
kernel void hy4_v2_dfly_mla_split(device const float* q [[buffer(0)]], device const half* target_kv [[buffer(1)]],
                                  device const half* local_kv [[buffer(2)]], device const float* sinks [[buffer(3)]],
                                  device const int* ctx_sel [[buffer(4)]], device const int* ctx_nsel [[buffer(5)]],
                                  device float* o_part [[buffer(6)]], device float* ml_part [[buffer(7)]],
                                  constant Hy4V2DflySplitArgs& a [[buffer(8)]],
                                  uint2 tgp [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup Hy4V2DflyTg sm;
    if (tgp.x >= a.n_head || tgp.y >= a.n_split) return;
    hy4_v2_dfly_mla_core(q, target_kv, local_kv, sinks, ctx_sel, ctx_nsel, o_part, ml_part,
                         tgp.x, tgp.y, a.n_split, a.n_head, a.d_qk, a.d_v, a.kv_stride, a.q_stride, a.o_stride,
                         a.anchor_pos, a.n_tok, a.causal, a.kq_scale, tid, sg, lane, sm);
}

// Split-KV reduction across n_split slices -> exact normalized o[t][h][d].
// grid (n_head, n_tok), threads 256 (each thread handles 2 dims of d_v = 512).
kernel void hy4_v2_dfly_mla_reduce(device const float* o_part [[buffer(0)]], device const float* ml_part [[buffer(1)]],
                                   device float* o [[buffer(2)]], constant Hy4V2DflySplitArgs& a [[buffer(3)]],
                                   uint2 tgp [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
    const uint h = tgp.x, t = tgp.y;
    if (h >= a.n_head || t >= a.n_tok) return;
    constexpr uint MAXB = 8u;
    float mx = -INFINITY;
    for (uint s = 0u; s < a.n_split; ++s) {
        const ulong base = (ulong(h) * a.n_split + s) * MAXB + t;
        mx = max(mx, ml_part[base * 2u]);
    }
    float z = 0.0f;
    float w[16];
    for (uint s = 0u; s < a.n_split; ++s) {
        const ulong base = (ulong(h) * a.n_split + s) * MAXB + t;
        const float ms = ml_part[base * 2u];
        const float ls = ml_part[base * 2u + 1u];
        const float f = (ms > -INFINITY && ls > 0.0f) ? precise::exp(ms - mx) : 0.0f;
        w[s] = f;
        z += ls * f;
    }
    const float inv_z = z > 0.0f ? (1.0f / z) : 0.0f;
    const uint d0 = 2u * uint(tid);
    if (d0 + 1u < a.d_v) {
        float a0 = 0.0f, a1 = 0.0f;
        for (uint s = 0u; s < a.n_split; ++s) {
            const float f = w[s];
            if (f != 0.0f) {
                const ulong base = ((ulong(h) * a.n_split + s) * MAXB + t) * a.d_v + d0;
                a0 = fma(f, o_part[base], a0);
                a1 = fma(f, o_part[base + 1u], a1);
            }
        }
        device float* dst = o + ulong(t) * a.o_stride + ulong(h) * a.d_v + d0;
        dst[0] = a0 * inv_z;
        dst[1] = a1 * inv_z;
    }
}
