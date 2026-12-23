// metal/kernels/moe.metal - routed experts of one layer for a verify window of 1..8 tokens, grouped by expert:
//
//   moe_plan    one threadgroup: the window's top-k ids -> groups (distinct experts, by id) with their entries
//               (token, weight), each (token, k)'s entry index, and the indirect grid sizes of the next two kernels.
//               Deterministic (no atomics).
//   moe_gu      per group, a block of FFN rows: gate and up rows read once, applied to every entry of the group
//               (the shared input x is read from cache), h = silu(gate) * up per entry.
//   moe_down    per group, a block of output rows: ye[entry] = weight * (down . h[entry]).
//   moe_combine y[token] = sum over k of ye[entry(token, k)], in k order.
//
// The plan is one int buffer (see P_* below).  Expert addressing: MoeArgs (a pack blob or the GGUF tensors):
// [gate rows | up rows | down rows] in GGUF blocks (tools/iq_pack.py's experts.bin layout).

#define P_NG 0
#define P_IGU 4
#define P_IDN 8
#ifdef STRATA_KQP_METAL_ON
#define P_MAXE 640
#else
#define P_MAXE 128
#endif
#define P_GEXP 16
#define P_GSTART (P_GEXP + P_MAXE)
#define P_ETOK (P_GSTART + P_MAXE + 4)
#define P_EW (P_ETOK + P_MAXE)
#define P_TOKENT (P_EW + P_MAXE)
#ifdef STRATA_KQP_METAL_ON
#define P_ICOLD_GU (P_TOKENT + P_MAXE)
#define P_IHOT_GU (P_ICOLD_GU + 4)
#define P_ICOLD_DN (P_IHOT_GU + 4)
#define P_IHOT_DN (P_ICOLD_DN + 4)
#define P_COLD_G (P_IHOT_DN + 4)
#define P_HOT_G (P_COLD_G + P_MAXE)
#define P_INTS (P_HOT_G + P_MAXE)
#else
#define P_INTS (P_TOKENT + P_MAXE)
#endif

// experts per token (Flash-Next 10); the host prelude (engine/geo.h) defines GEO_TOPK for another shape
#ifndef ROUTE_K
#ifdef GEO_TOPK
#define ROUTE_K GEO_TOPK
#else
#define ROUTE_K 10
#endif
#endif

// Expert e's matrices: gate at W + gate_off + e * gu_stride, up at W + up_off + e * gu_stride, down at
// W + down_off + e * d_stride (a pack's blobs: gate_off 0, strides = the blob; a GGUF: the three tensors).
struct MoeArgs {
    ulong gate_off;
    ulong up_off;
    ulong down_off;
    ulong gu_stride;
    ulong d_stride;
    uint gu_row;     // bytes per gate/up row
    uint d_row;      // bytes per down row
    uint n_embd;
    uint n_ff;
    uint n_tok;
    uint topk;
    uint n_expert;
    uint gx_gu;      // threadgroups along the rows for moe_gu (n_ff / rows per threadgroup)
    uint gx_dn;      // ... for moe_down (n_embd / rows per threadgroup)
    uint pad;
};

// The SSD-streaming arena (metal/src/engine/stream.cpp): with function constant 20 set, expert e of the layer lies in
// an arena slot, smap[e] = (chunk << 26) | its 16 KiB page in that chunk; buffer 7 (W1) holds the GPU address of each of
// up to 64 chunks, W, W2 and W3 are not read on this path (gate_off / up_off / down_off are then offsets inside the
// slot).  The same block is in moe_mm.metal.
#ifndef STRATA_ARENA_METAL
#define STRATA_ARENA_METAL
constant bool kArenaFc [[function_constant(20)]];
constant bool kArena = is_function_constant_defined(kArenaFc) && kArenaFc;
static inline device const uchar* arena_slot(uint v, device const uchar* W, device const uchar* W1, device const uchar* W2,
                                             device const uchar* W3) {
    device const ulong* tab = (device const ulong*) W1;
    return (device const uchar*) tab[v >> 26] + (ulong)(v & 0x03FFFFFFu) * 16384ul;
}
#endif

static inline void plan_body(device const int* ids, device const float* w, device int* plan, constant MoeArgs& a,
                             ushort tid, ushort nth, ushort sg, ushort lane, threadgroup int* s_grp,
                             threadgroup int* s_ent
#ifdef STRATA_KQP_METAL_ON
                             , threadgroup short* s_ids
#endif
                             ) {
    const int ne = int(a.n_tok * a.topk);
    // one thread per expert id (nth == n_expert, at most 1024)
    const int e = tid;
    int cnt = 0;
#ifdef STRATA_KQP_METAL_ON
    for (int i = tid; i < ne; i += nth) s_ids[i] = short(ids[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < int(a.n_expert))
        for (int i = 0; i < ne; ++i) cnt += (int(s_ids[i]) == e);
#else
    if (e < int(a.n_expert))
        for (int i = 0; i < ne; ++i) cnt += ids[i] == e;
#endif
    const int has = cnt > 0;
    const int pg = simd_prefix_exclusive_sum(has), pe = simd_prefix_exclusive_sum(cnt);
    if (lane == 31) { s_grp[sg] = pg + has; s_ent[sg] = pe + cnt; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int og = 0, oe = 0;
        const int nsg = (nth + 31) / 32;
        for (int i = 0; i < nsg; ++i) {
            const int g = s_grp[i], n = s_ent[i];
            s_grp[i] = og;
            s_ent[i] = oe;
            og += g;
            oe += n;
        }
        plan[P_NG] = og;
        plan[P_IGU] = int(a.gx_gu); plan[P_IGU + 1] = og; plan[P_IGU + 2] = 1;
        plan[P_IDN] = int(a.gx_dn); plan[P_IDN + 1] = og; plan[P_IDN + 2] = 1;
        plan[P_GSTART + og] = oe;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int my_gi = has ? (s_grp[sg] + pg) : -1;
    if (has) {
        const int gi = my_gi, off = s_ent[sg] + pe;
        plan[P_GEXP + gi] = e;
        plan[P_GSTART + gi] = off;
        int j = 0;
        for (int i = 0; i < ne; ++i) {
#ifdef STRATA_KQP_METAL_ON
            if (int(s_ids[i]) == e) {
#else
            if (ids[i] == e) {
#endif
                plan[P_ETOK + off + j] = i / int(a.topk);
                plan[P_EW + off + j] = as_type<int>(w[i]);
                plan[P_TOKENT + i] = off + j;
                ++j;
            }
        }
    }
#ifdef STRATA_KQP_METAL_ON
    // Split active expert groups into cold (cnt <= 4: zero-spill stock GEMV) and hot (cnt >= 5: single-pass SG GEMM)
    {
        const int is_cold = (cnt > 0 && cnt <= 4) ? 1 : 0;
        const int is_hot  = (cnt >= 5) ? 1 : 0;
        const int pc = simd_prefix_exclusive_sum(is_cold);
        const int ph = simd_prefix_exclusive_sum(is_hot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 31) { s_grp[sg] = pc + is_cold; s_ent[sg] = ph + is_hot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int oc = 0, oh = 0;
            const int nsg = (nth + 31) / 32;
            for (int i = 0; i < nsg; ++i) {
                const int c_n = s_grp[i], h_n = s_ent[i];
                s_grp[i] = oc; s_ent[i] = oh;
                oc += c_n; oh += h_n;
            }
            plan[P_ICOLD_GU] = int(a.gx_gu);        plan[P_ICOLD_GU + 1] = oc; plan[P_ICOLD_GU + 2] = 1;
            plan[P_IHOT_GU]  = int(a.n_ff / 8u);    plan[P_IHOT_GU + 1]  = oh; plan[P_IHOT_GU + 2]  = 1;
            plan[P_ICOLD_DN] = int(a.gx_dn);        plan[P_ICOLD_DN + 1] = oc; plan[P_ICOLD_DN + 2] = 1;
            plan[P_IHOT_DN]  = int(a.n_embd / 32u); plan[P_IHOT_DN + 1]  = oh; plan[P_IHOT_DN + 2]  = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_cold) plan[P_COLD_G + s_grp[sg] + pc] = my_gi;
        if (is_hot)  plan[P_HOT_G  + s_ent[sg] + ph] = my_gi;
    }
#endif
}

kernel void moe_plan(device const int* ids [[buffer(0)]], device const float* w [[buffer(1)]],
                     device int* plan [[buffer(2)]], constant MoeArgs& a [[buffer(3)]],
                     ushort tid [[thread_position_in_threadgroup]], ushort nth [[threads_per_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup int s_grp[32], s_ent[32];
#ifdef STRATA_KQP_METAL_ON
    threadgroup short s_ids[P_MAXE];
    plan_body(ids, w, plan, a, tid, nth, sg, lane, s_grp, s_ent, s_ids);
#else
    plan_body(ids, w, plan, a, tid, nth, sg, lane, s_grp, s_ent);
#endif
}

// The router's tail for the window, then the plan, in one threadgroup of n_expert (512) threads: simdgroup t routes
// token t exactly as native_router.cu (pinned llama.cpp topk-moe): softmax over the 512 logits, top 10 by
// probability (equal values: the lower expert index), weights = p / max(sum of the selected, 2^-14), the sum taken
// by winning lane in selection order and reduced with the same xor tree.
// One token's routing by one simdgroup: softmax over NL * 32 logits (512: NL 16; the 256-expert Coder: NL 8), top 10, weights.
// `l` the token's logits, `ids` / `w` its 10 outputs.  NL = 16 is the original code token for token.
template <int NL>
static inline void route_tok(device const float* l, device int* ids, device float* w, ushort lane) {
    float v[NL];
    for (int i = 0; i < NL; ++i) v[i] = l[lane + 32 * i];
    float mx = -INFINITY;
    for (int i = 0; i < NL; ++i) mx = max(mx, v[i]);
    for (ushort m = 16; m > 0; m >>= 1) mx = max(mx, simd_shuffle_xor(mx, m));
    float sum = 0.0f;
    for (int i = 0; i < NL; ++i) {
        v[i] = exp(v[i] - mx);
        sum += v[i];
    }
    for (ushort m = 16; m > 0; m >>= 1) sum += simd_shuffle_xor(sum, m);
    const float rcp = 1.0f / sum;
    for (int i = 0; i < NL; ++i) {
        v[i] *= rcp;
        if (isnan(v[i])) v[i] = -FLT_MAX;
    }
    float selected = 0.0f, ssum = 0.0f;
    for (int rank = 0; rank < ROUTE_K; ++rank) {
        float best = v[0];
        int ex = lane;
        for (int i = 1; i < NL; ++i)
            if (v[i] > best) { best = v[i]; ex = lane + 32 * i; }
        for (ushort m = 16; m > 0; m >>= 1) {
            const float ob = simd_shuffle_xor(best, m);
            const int oe = simd_shuffle_xor(ex, m);
            if (ob > best || (ob == best && oe < ex)) { best = ob; ex = oe; }
        }
        if ((ex & 31) == lane) {
            v[ex / 32] = -INFINITY;
            ids[rank] = ex;
            ssum += best;
        }
        if (rank == lane) selected = best;
    }
    for (ushort m = 16; m > 0; m >>= 1) ssum += simd_shuffle_xor(ssum, m);
    ssum = max(ssum, 6.103515625e-5f);
    const float inv = 1.0f / ssum;
    if (lane < ROUTE_K) w[lane] = selected * inv;
}

constant bool kSplitClearFc [[function_constant(24)]];
constant bool kSplitClear = is_function_constant_defined(kSplitClearFc) && kSplitClearFc;

kernel void moe_route(device const float* logits [[buffer(0)]], device int* ids [[buffer(1)]],
                      device float* w [[buffer(2)]], device int* plan [[buffer(3)]], constant MoeArgs& a [[buffer(4)]],
                      device int* plan_miss [[buffer(5), function_constant(kSplitClear)]],
                      ushort tid [[thread_position_in_threadgroup]], ushort nth [[threads_per_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup int s_grp[32], s_ent[32];
#ifdef STRATA_KQP_METAL_ON
    threadgroup short s_ids[P_MAXE];
    const uint nsg_r = uint(nth) >> 5;
    for (uint t = sg; t < a.n_tok; t += nsg_r) {
        if (a.n_expert == 256) route_tok<8>(logits + t * 512, ids + t * ROUTE_K, w + t * ROUTE_K, lane);
        else route_tok<16>(logits + t * 512, ids + t * ROUTE_K, w + t * ROUTE_K, lane);
    }
    threadgroup_barrier(mem_flags::mem_device);
    plan_body(ids, w, plan, a, tid, nth, sg, lane, s_grp, s_ent, s_ids);
#else
    if (sg < a.n_tok) {
        if (a.n_expert == 256) route_tok<8>(logits + sg * 512, ids + sg * ROUTE_K, w + sg * ROUTE_K, lane);
        else route_tok<16>(logits + sg * 512, ids + sg * ROUTE_K, w + sg * ROUTE_K, lane);
    }
    threadgroup_barrier(mem_flags::mem_device);
    plan_body(ids, w, plan, a, tid, nth, sg, lane, s_grp, s_ent);
#endif
    if (kSplitClear && tid == 0) {
        plan_miss[P_NG] = 0;
        plan_miss[P_IGU] = int(a.gx_gu); plan_miss[P_IGU + 1] = 0; plan_miss[P_IGU + 2] = 1;
        plan_miss[P_IDN] = int(a.gx_dn); plan_miss[P_IDN + 1] = 0; plan_miss[P_IDN + 2] = 1;
    }
}

// ---- gate + up + SwiGLU -------------------------------------------------------------------------------------------
// One pass over a group's rows for all its NE entries (1..8: an expert appears once per token); NE is uniform per
// threadgroup, so the kernel switches once into a body specialised for it.
static inline float moe_iq4xs_scale(device const uchar* row, int u) {
    device const uchar* b = row + (u >> 3) * 136;
    const int ui = u & 7;
    const uint sh = *(device const ushort*)(b + 2);
    const int ls = int((b[4 + (ui >> 1)] >> (4 * (ui & 1))) & 15) | int(((sh >> (2 * ui)) & 3) << 4);
    return rdh(b) * float(ls - 32);
}

// Fused IQ4_XS pair dot for the one-entry, one-row tile: weights are looked up and consumed immediately, so gate/up
// do not keep two 32-float decoded vectors live. The four accumulator chains and their FMA order match unit_combine.
static inline void moe_iq4xs_pair_dot(device const uchar* g, device const uchar* urow, int u,
                                     device const float* xrow, threadgroup const uint* tab,
                                     thread float& gout, thread float& uout) {
    const int ui = u & 7;
    device const uchar* gb = g + (u >> 3) * 136;
    device const uchar* ub = urow + (u >> 3) * 136;
    device const ushort* gp = (device const ushort*)(gb + 8 + 16 * ui);
    device const ushort* up = (device const ushort*)(ub + 8 + 16 * ui);
    const float gs = moe_iq4xs_scale(g, u), us = moe_iq4xs_scale(urow, u);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const ushort gv = gp[j], uv = up[j];
        const half2 ga = as_type<half2>(tab[gv & 255]), gc = as_type<half2>(tab[gv >> 8]);
        const half2 ua = as_type<half2>(tab[uv & 255]), uc = as_type<half2>(tab[uv >> 8]);
        const float2 xl = *((device const float2*)(xrow + 32 * u + 2 * j));
        const float2 xh = *((device const float2*)(xrow + 32 * u + 16 + 2 * j));
        g0 = fma(float(ga.x), xl.x, g0); g1 = fma(float(gc.x), xl.y, g1);
        g2 = fma(float(ga.y), xh.x, g2); g3 = fma(float(gc.y), xh.y, g3);
        u0 = fma(float(ua.x), xl.x, u0); u1 = fma(float(uc.x), xl.y, u1);
        u2 = fma(float(ua.y), xh.x, u2); u3 = fma(float(uc.y), xh.y, u3);
    }
    gout = gs * (g0 + g1) + gs * (g2 + g3);
    uout = us * (u0 + u1) + us * (u2 + u3);
}

static inline float moe_iq4xs_dot(device const uchar* row, int u, device const float* xrow,
                                  threadgroup const uint* tab) {
    device const uchar* b = row + (u >> 3) * 136;
    const int ui = u & 7;
    device const ushort* p = (device const ushort*)(b + 8 + 16 * ui);
    const float scale = moe_iq4xs_scale(row, u);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const ushort v = p[j];
        const half2 a = as_type<half2>(tab[v & 255]), c = as_type<half2>(tab[v >> 8]);
        const float2 xl = *((device const float2*)(xrow + 32 * u + 2 * j));
        const float2 xh = *((device const float2*)(xrow + 32 * u + 16 + 2 * j));
        s0 = fma(float(a.x), xl.x, s0); s1 = fma(float(c.x), xl.y, s1);
        s2 = fma(float(a.y), xh.x, s2); s3 = fma(float(c.y), xh.y, s3);
    }
    return scale * (s0 + s1) + scale * (s2 + s3);
}

// Streaming zero-spill IQ4_XS pair dot for NE = 1..4 entries (reads x ONCE per entry, never holds q[32] live).
template <int NE>
static inline void moe_iq4xs_pair_dot_ne(device const uchar* g, device const uchar* urow, int u,
                                         device const float* x, device const int* etok, int n_embd,
                                         threadgroup const uint* tab,
                                         thread float* ag_t, thread float* au_t) {
    const int ui = u & 7;
    device const uchar* gb = g + (u >> 3) * 136;
    device const uchar* ub = urow + (u >> 3) * 136;
    device const ushort* gp = (device const ushort*)(gb + 8 + 16 * ui);
    device const ushort* up = (device const ushort*)(ub + 8 + 16 * ui);
    const float gs = moe_iq4xs_scale(g, u), us = moe_iq4xs_scale(urow, u);
    float g0[NE], g1[NE], g2[NE], g3[NE];
    float u0[NE], u1[NE], u2[NE], u3[NE];
    for (int t = 0; t < NE; ++t) {
        g0[t] = g1[t] = g2[t] = g3[t] = 0.0f;
        u0[t] = u1[t] = u2[t] = u3[t] = 0.0f;
    }
    for (int j = 0; j < 8; ++j) {
        const ushort gv = gp[j], uv = up[j];
        const half2 ga = as_type<half2>(tab[gv & 255]), gc = as_type<half2>(tab[gv >> 8]);
        const half2 ua = as_type<half2>(tab[uv & 255]), uc = as_type<half2>(tab[uv >> 8]);
        const float gq0 = float(ga.x), gq1 = float(gc.x), gq2 = float(ga.y), gq3 = float(gc.y);
        const float uq0 = float(ua.x), uq1 = float(uc.x), uq2 = float(ua.y), uq3 = float(uc.y);
        for (int t = 0; t < NE; ++t) {
            device const float* xrow = x + etok[t] * n_embd + 32 * u;
            const float2 xl = *((device const float2*)(xrow + 2 * j));
            const float2 xh = *((device const float2*)(xrow + 16 + 2 * j));
            g0[t] = fma(gq0, xl.x, g0[t]); g1[t] = fma(gq1, xl.y, g1[t]);
            g2[t] = fma(gq2, xh.x, g2[t]); g3[t] = fma(gq3, xh.y, g3[t]);
            u0[t] = fma(uq0, xl.x, u0[t]); u1[t] = fma(uq1, xl.y, u1[t]);
            u2[t] = fma(uq2, xh.x, u2[t]); u3[t] = fma(uq3, xh.y, u3[t]);
        }
    }
    for (int t = 0; t < NE; ++t) {
        ag_t[t] += gs * (g0[t] + g1[t]) + gs * (g2[t] + g3[t]);
        au_t[t] += us * (u0[t] + u1[t]) + us * (u2[t] + u3[t]);
    }
}

template <int NE>
static inline void moe_iq4xs_dot_ne(device const uchar* row, int u, device const float* h, int c, int n_ff,
                                    threadgroup const uint* tab, thread float* ac_t) {
    device const uchar* b = row + (u >> 3) * 136;
    const int ui = u & 7;
    device const ushort* p = (device const ushort*)(b + 8 + 16 * ui);
    const float scale = moe_iq4xs_scale(row, u);
    float s0[NE], s1[NE], s2[NE], s3[NE];
    for (int t = 0; t < NE; ++t) s0[t] = s1[t] = s2[t] = s3[t] = 0.0f;
    for (int j = 0; j < 8; ++j) {
        const ushort v = p[j];
        const half2 a = as_type<half2>(tab[v & 255]), cc = as_type<half2>(tab[v >> 8]);
        const float q0 = float(a.x), q1 = float(cc.x), q2 = float(a.y), q3 = float(cc.y);
        for (int t = 0; t < NE; ++t) {
            device const float* xrow = h + (c + t) * n_ff + 32 * u;
            const float2 xl = *((device const float2*)(xrow + 2 * j));
            const float2 xh = *((device const float2*)(xrow + 16 + 2 * j));
            s0[t] = fma(q0, xl.x, s0[t]); s1[t] = fma(q1, xl.y, s1[t]);
            s2[t] = fma(q2, xh.x, s2[t]); s3[t] = fma(q3, xh.y, s3[t]);
        }
    }
    for (int t = 0; t < NE; ++t)
        ac_t[t] += scale * (s0[t] + s1[t]) + scale * (s2[t] + s3[t]);
}

template <int F, int LPR, int NR, int NE>
static inline void gu_body(device const uchar* g0, device const uchar* u0, device const float* x,
                           device const float* xs16, device float* h, device const int* etok, int c, int row0, int li,
                           constant MoeArgs& a, threadgroup const uint* tab) {
    constexpr int UNIT = fmt<F>::UNIT;
    float ag[NR][NE], au[NR][NE];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) ag[r][t] = au[r][t] = 0.0f;
    const int U = int(a.n_embd) / UNIT;
    if (F == T_IQ4_XS && NE == 1 && NR == 1) {
        for (int u = li; u < U; u += LPR) {
            const int tok = etok[0];
            float gv, uv;
            moe_iq4xs_pair_dot(g0, u0, u, x + tok * int(a.n_embd), tab, gv, uv);
            ag[0][0] += gv;
            au[0][0] += uv;
        }
    } else if (F == T_IQ4_XS && NR == 1) {
        for (int u = li; u < U; u += LPR) {
            moe_iq4xs_pair_dot_ne<NE>(g0, u0, u, x, etok, int(a.n_embd), tab, ag[0], au[0]);
        }
    } else if (F == T_IQ4_XS && NE == 1) {
        // The common case is one token entry for this expert. Decode gate, consume it, then reuse the same q/sc
        // registers for up while keeping that entry's activation slice live. This removes one 32-float weight row
        // from the paired schedule without adding activation loads or changing either dot's unit order.
        float q[NR][UNIT];
        float4 sc[NR];
        for (int u = li; u < U; u += LPR) {
            const int tok = etok[0];
            float xs[UNIT], xsum[2];
            X<F>::load(x + tok * int(a.n_embd), xs16 + tok * int(a.n_embd / 16), u, xs, xsum);
            for (int r = 0; r < NR; ++r) {
                Dec<F>::run(g0 + r * a.gu_row, u, q[r], sc[r], tab);
                ag[r][0] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
                Dec<F>::run(u0 + r * a.gu_row, u, q[r], sc[r], tab);
                au[r][0] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
            }
        }
    } else {
        for (int u = li; u < U; u += LPR) {
            // Gate then up sequentially so qg and qu never occupy registers at the same time (avoids register spill at NE >= 2)
            {
                float qg[NR][UNIT];
                float4 cg[NR];
                for (int r = 0; r < NR; ++r) Dec<F>::run(g0 + r * a.gu_row, u, qg[r], cg[r], tab);
                for (int t = 0; t < NE; ++t) {
                    const int tok = etok[t];
                    float xs[UNIT], xsum[2];
                    X<F>::load(x + tok * int(a.n_embd), xs16 + tok * int(a.n_embd / 16), u, xs, xsum);
                    for (int r = 0; r < NR; ++r) ag[r][t] += unit_combine<UNIT>(qg[r], cg[r], xs, xsum);
                }
            }
            {
                float qu[NR][UNIT];
                float4 cu[NR];
                for (int r = 0; r < NR; ++r) Dec<F>::run(u0 + r * a.gu_row, u, qu[r], cu[r], tab);
                for (int t = 0; t < NE; ++t) {
                    const int tok = etok[t];
                    float xs[UNIT], xsum[2];
                    X<F>::load(x + tok * int(a.n_embd), xs16 + tok * int(a.n_embd / 16), u, xs, xsum);
                    for (int r = 0; r < NR; ++r) au[r][t] += unit_combine<UNIT>(qu[r], cu[r], xs, xsum);
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) {
            const float gv = lane_sum<LPR>(ag[r][t]), uv = lane_sum<LPR>(au[r][t]);
            if (li == 0) h[(c + t) * int(a.n_ff) + row0 + r] = gv / (1.0f + exp(-gv)) * uv;
        }
}

// bench probe (function constant 22): 1 = no table load (wrong values for the i-quants)
constant int MOE_PROBE [[function_constant(22)]];
constant int moe_probe = is_function_constant_defined(MOE_PROBE) ? MOE_PROBE : 0;

template <int F, int LPR, int NR, int SG>
kernel void moe_gu(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* h [[buffer(2)]], device const int* plan [[buffer(3)]],
                   constant MoeArgs& a [[buffer(4)]], device const float* xs16 [[buffer(5)]],
                   device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                   device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    if (moe_probe != 1) {
        load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const int li = lane % LPR;
    const int row0 = ((int(tg.x) * SG + sg) * RG + lane / LPR) * NR;
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const int* etok = plan + P_ETOK + c;
    device const uchar* E = kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.gu_stride;
    device const uchar* g0 = E + a.gate_off + (ulong)row0 * a.gu_row;
    device const uchar* u0 = E + a.up_off + (ulong)row0 * a.gu_row;
    switch (ne) {
        case 1: gu_body<F, LPR, NR, 1>(g0, u0, x, xs16, h, etok, c, row0, li, a, tab); break;
        case 2: gu_body<F, LPR, NR, 2>(g0, u0, x, xs16, h, etok, c, row0, li, a, tab); break;
        case 3: gu_body<F, LPR, NR, 3>(g0, u0, x, xs16, h, etok, c, row0, li, a, tab); break;
        case 4: gu_body<F, LPR, NR, 4>(g0, u0, x, xs16, h, etok, c, row0, li, a, tab); break;
        default:
            for (int k = 0; k < ne; k += 4) {
                const int m = min(4, ne - k);
                if (m == 4) gu_body<F, LPR, NR, 4>(g0, u0, x, xs16, h, etok + k, c + k, row0, li, a, tab);
                else if (m == 3) gu_body<F, LPR, NR, 3>(g0, u0, x, xs16, h, etok + k, c + k, row0, li, a, tab);
                else if (m == 2) gu_body<F, LPR, NR, 2>(g0, u0, x, xs16, h, etok + k, c + k, row0, li, a, tab);
                else gu_body<F, LPR, NR, 1>(g0, u0, x, xs16, h, etok + k, c + k, row0, li, a, tab);
            }
    }
}

// ---- down ---------------------------------------------------------------------------------------------------------
template <int F, int LPR, int NR, int NE>
static inline void dn_body(device const uchar* d0, device const float* h, device const float* hs16, device float* ye,
                           device const int* plan, int c, int row0, int li, constant MoeArgs& a,
                           threadgroup const uint* tab) {
    constexpr int UNIT = fmt<F>::UNIT;
    float ac[NR][NE];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) ac[r][t] = 0.0f;
    const int U = int(a.n_ff) / UNIT;
    if (F == T_IQ4_XS && NE == 1 && NR == 1) {
        device const float* xrow = h + c * int(a.n_ff);
        for (int u = li; u < U; u += LPR) ac[0][0] += moe_iq4xs_dot(d0, u, xrow, tab);
    } else if (F == T_IQ4_XS) {
        for (int u = li; u < U; u += LPR) {
            for (int r = 0; r < NR; ++r)
                moe_iq4xs_dot_ne<NE>(d0 + r * a.d_row, u, h, c, int(a.n_ff), tab, ac[r]);
        }
    } else {
        for (int u = li; u < U; u += LPR) {
            float q[NR][UNIT];
            float4 sc[NR];
            for (int r = 0; r < NR; ++r) Dec<F>::run(d0 + r * a.d_row, u, q[r], sc[r], tab);
            for (int t = 0; t < NE; ++t) {
                float xs[UNIT], xsum[2];
                X<F>::load(h + (c + t) * int(a.n_ff), hs16 + (c + t) * int(a.n_ff / 16), u, xs, xsum);
                for (int r = 0; r < NR; ++r) ac[r][t] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) {
            const float v = lane_sum<LPR>(ac[r][t]);
            if (li == 0) ye[(c + t) * int(a.n_embd) + row0 + r] = as_type<float>(plan[P_EW + c + t]) * v;
        }
}

template <int F, int LPR, int NR, int SG>
kernel void moe_down(device const uchar* W [[buffer(0)]], device const float* h [[buffer(1)]],
                     device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                     constant MoeArgs& a [[buffer(4)]], device const float* hs16 [[buffer(5)]],
                     device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                     device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    if (fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const int li = lane % LPR;
    const int row0 = ((int(tg.x) * SG + sg) * RG + lane / LPR) * NR;
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const uchar* d0 = (kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.d_stride) + a.down_off + (ulong)row0 * a.d_row;
    switch (ne) {
        case 1: dn_body<F, LPR, NR, 1>(d0, h, hs16, ye, plan, c, row0, li, a, tab); break;
        case 2: dn_body<F, LPR, NR, 2>(d0, h, hs16, ye, plan, c, row0, li, a, tab); break;
        case 3: dn_body<F, LPR, NR, 3>(d0, h, hs16, ye, plan, c, row0, li, a, tab); break;
        case 4: dn_body<F, LPR, NR, 4>(d0, h, hs16, ye, plan, c, row0, li, a, tab); break;
        default:
            for (int k = 0; k < ne; k += 4) {
                const int m = min(4, ne - k);
                if (m == 4) dn_body<F, LPR, NR, 4>(d0, h, hs16, ye, plan, c + k, row0, li, a, tab);
                else if (m == 3) dn_body<F, LPR, NR, 3>(d0, h, hs16, ye, plan, c + k, row0, li, a, tab);
                else if (m == 2) dn_body<F, LPR, NR, 2>(d0, h, hs16, ye, plan, c + k, row0, li, a, tab);
                else dn_body<F, LPR, NR, 1>(d0, h, hs16, ye, plan, c + k, row0, li, a, tab);
            }
    }
}

// ---- down experts in the K-quants (Q3_K / Q4_K / Q5_K / Q6_K) - the 256-wide block types a UD file carries at expert
// widths that divide by 256 (512, 1024: Qwen3.6's UD-Q4_K_XL has Q5_K / Q6_K downs).  Their decoders read the codes in place
// (the mask trick of units.metal), so the activations must be pre-scaled and need per-16 sums: for the gate/up that is the
// host's xprep planes; the down's h is the raw f32 rows moe_gu wrote, so XD<F> forms the same slices from the raw row here
// (the scaling of xprep: x * 2^-(8 (i % 4)) for Q4_K / Q5_K, x * 2^-(8 (i % 2)) for Q6_K / Q3_K, both exact; the sums of 16
// raw values).  New kernels moe_down_<type>_<L>_<R>_<S> under the names the host already builds; nothing existing changes.
static inline void xd16(device const float* p, thread float* xs, thread float& sum, int kind) {
    float s = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const float v = p[j];
        s += v;
        xs[j] = kind == 4 ? v * (j & 3 ? (j & 3) == 1 ? 0.00390625f : (j & 3) == 2 ? 1.52587890625e-05f : 5.9604644775390625e-08f : 1.0f)
                          : ((j & 1) ? v * 0.00390625f : v);
    }
    sum = s;
}
template <int F> struct XD;
template <> struct XD<T_Q4_K> {
    static inline void load(device const float* h, int u, thread float* xs, thread float* xsum) {
        const int p0 = 256 * (u >> 3) + 64 * ((u >> 1) & 3) + 16 * (u & 1);
        xd16(h + p0, xs, xsum[0], 4);
        xd16(h + p0 + 32, xs + 16, xsum[1], 4);
    }
};
template <> struct XD<T_Q5_K> {
    static inline void load(device const float* h, int u, thread float* xs, thread float* xsum) { XD<T_Q4_K>::load(h, u, xs, xsum); }
};
template <> struct XD<T_Q6_K> {
    static inline void load(device const float* h, int u, thread float* xs, thread float* xsum) {
        const int p0 = 256 * (u >> 3) + 128 * ((u >> 2) & 1) + 32 * (u & 1) + 16 * ((u >> 1) & 1);
        xd16(h + p0, xs, xsum[0], 2);
        xd16(h + p0 + 64, xs + 16, xsum[1], 2);
    }
};
template <> struct XD<T_Q3_K> {
    static inline void load(device const float* h, int u, thread float* xs, thread float* xsum) {
        xd16(h + 32 * u, xs, xsum[0], 2);
        xd16(h + 32 * u + 16, xs + 16, xsum[1], 2);
    }
};
template <> struct XD<T_Q2_K> {
    static inline void load(device const float* h, int u, thread float* xs, thread float* xsum) { XD<T_Q3_K>::load(h, u, xs, xsum); }
};

template <int F, int LPR, int NR, int NE>
static inline void dn_body_k(device const uchar* d0, device const float* h, device float* ye, device const int* plan, int c,
                             int row0, int li, constant MoeArgs& a, threadgroup const uint* tab) {
    constexpr int UNIT = fmt<F>::UNIT;
    float ac[NR][NE];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) ac[r][t] = 0.0f;
    const int U = int(a.n_ff) / UNIT;
    for (int u = li; u < U; u += LPR) {
        float q[NR][UNIT];
        float4 sc[NR];
        for (int r = 0; r < NR; ++r) Dec<F>::run(d0 + r * a.d_row, u, q[r], sc[r], tab);
        for (int t = 0; t < NE; ++t) {
            float xs[UNIT], xsum[2];
            XD<F>::load(h + (c + t) * int(a.n_ff), u, xs, xsum);
            for (int r = 0; r < NR; ++r) ac[r][t] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) {
            const float v = lane_sum<LPR>(ac[r][t]);
            if (li == 0) ye[(c + t) * int(a.n_embd) + row0 + r] = as_type<float>(plan[P_EW + c + t]) * v;
        }
}

// same arguments and plan walk as moe_down (buffer 5, the prepared sums, is unused: the sums are formed from h)
template <int F, int LPR, int NR, int SG>
kernel void moe_down_k(device const uchar* W [[buffer(0)]], device const float* h [[buffer(1)]],
                       device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                       constant MoeArgs& a [[buffer(4)]], device const float* hs16 [[buffer(5)]],
                       device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                       device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    if (fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const int li = lane % LPR;
    const int row0 = ((int(tg.x) * SG + sg) * RG + lane / LPR) * NR;
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const uchar* d0 = (kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.d_stride) + a.down_off + (ulong)row0 * a.d_row;
    switch (ne) {
        case 1: dn_body_k<F, LPR, NR, 1>(d0, h, ye, plan, c, row0, li, a, tab); break;
        case 2: dn_body_k<F, LPR, NR, 2>(d0, h, ye, plan, c, row0, li, a, tab); break;
        case 3: dn_body_k<F, LPR, NR, 3>(d0, h, ye, plan, c, row0, li, a, tab); break;
        case 4: dn_body_k<F, LPR, NR, 4>(d0, h, ye, plan, c, row0, li, a, tab); break;
        default:
            for (int k = 0; k < ne; k += 4) {
                const int m = min(4, ne - k);
                if (m == 4) dn_body_k<F, LPR, NR, 4>(d0, h, ye, plan, c + k, row0, li, a, tab);
                else if (m == 3) dn_body_k<F, LPR, NR, 3>(d0, h, ye, plan, c + k, row0, li, a, tab);
                else if (m == 2) dn_body_k<F, LPR, NR, 2>(d0, h, ye, plan, c + k, row0, li, a, tab);
                else dn_body_k<F, LPR, NR, 1>(d0, h, ye, plan, c + k, row0, li, a, tab);
            }
    }
}

kernel void moe_combine(device const float* ye [[buffer(0)]], device float* y [[buffer(1)]],
                        device const int* plan [[buffer(2)]], constant MoeArgs& a [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd, k = gid % a.n_embd;
    if (t >= a.n_tok) return;
    float s = 0.0f;
    for (uint j = 0; j < a.topk; ++j) s += ye[plan[P_TOKENT + t * a.topk + j] * int(a.n_embd) + k];
    y[gid] = s;
}

// ---- instantiations: moe_gu_<type>_<LPR>_<NR>_<SG>, moe_down_<type>_<LPR>_<NR>_<SG> -------------------------------
#define GU(F, L, R, S) template [[host_name("moe_gu_" #F "_" #L "_" #R "_" #S)]] kernel decltype(moe_gu<F, L, R, S>) moe_gu<F, L, R, S>;
#define DN(F, L, R, S) template [[host_name("moe_down_" #F "_" #L "_" #R "_" #S)]] kernel decltype(moe_down<F, L, R, S>) moe_down<F, L, R, S>;
#define GU_SET(F) GU(F, 32, 1, 4) GU(F, 32, 2, 4) GU(F, 32, 4, 4) GU(F, 32, 2, 2) GU(F, 32, 2, 8) GU(F, 32, 1, 8) \
                  GU(F, 16, 1, 4) GU(F, 16, 2, 4) GU(F, 8, 1, 4) GU(F, 8, 2, 4) GU(F, 8, 1, 2)
#define DN_SET(F) DN(F, 8, 1, 4) DN(F, 8, 2, 4) DN(F, 8, 4, 4) DN(F, 8, 1, 8) DN(F, 8, 2, 8) DN(F, 4, 1, 4) DN(F, 4, 2, 4) \
                  DN(F, 4, 4, 4) DN(F, 16, 1, 4) DN(F, 16, 2, 4) DN(F, 32, 1, 4) DN(F, 2, 2, 4)
GU_SET(T_Q2_0)
GU_SET(T_IQ3_XXS)
GU_SET(T_IQ2_XXS)
GU_SET(T_IQ2_XS)
GU_SET(T_IQ2_S)
GU_SET(T_IQ3_S)
GU_SET(T_IQ4_XS)   // the IQ3_S pack's gate/up in one layer
GU_SET(T_IQ1_M)    // IQ1_M's expert gate/up in the GSQ packs (ported from the 0.1.45 line)
GU_SET(T_Q2_K) GU_SET(T_Q3_K) GU_SET(T_Q4_K) GU_SET(T_Q5_K) GU_SET(T_Q6_K) GU_SET(T_Q8_0) GU_SET(T_NVFP4)   // the Unsloth UD-Q2/3/4/5/6_K_XL, Q8_0, and NVFP4 packs
DN_SET(T_Q5_1) DN_SET(T_Q8_0)
DN_SET(T_Q5_0)   // the UD-IQ2_XS / Q2_K_XL / Q3_K_XL / IQ4_XS packs' down experts (generic Dec: d * (code - 16))
DN_SET(T_Q2_0)
DN_SET(T_Q2_0R)
DN_SET(T_IQ4_NL)
DN_SET(T_NVFP4)
DN_SET(T_IQ3_XXS)
// the GSQ-RCO Qwen4 packs' IQ2 down experts (ISTA-DASLab; 6 of 40 layers): the generic Dec / raw-h X like IQ3_XXS's (UNIT 16, QK 256)
DN_SET(T_IQ2_XXS) DN_SET(T_IQ2_XS) DN_SET(T_IQ2_S)
// UD files at expert widths divisible by 256: IQ4_XS / IQ3_S downs read raw h like the gate/up's raw-kind formats (the generic
// X / Dec); the K-quants take moe_down_k (XD above).  Same host names, moe_down_<type>_<L>_<R>_<S>.
#ifdef STRATA_KQ_DOWN   // the host defines it when a layer's down is one of these types (window.cpp kq_down_prelude): today's sets compile exactly what they did
DN_SET(T_IQ4_XS) DN_SET(T_IQ3_S)
#define DNK(F, L, R, S) template [[host_name("moe_down_" #F "_" #L "_" #R "_" #S)]] kernel decltype(moe_down_k<F, L, R, S>) moe_down_k<F, L, R, S>;
#define DNK_SET(F) DNK(F, 8, 1, 4) DNK(F, 8, 2, 4) DNK(F, 8, 4, 4) DNK(F, 8, 1, 8) DNK(F, 8, 2, 8) DNK(F, 4, 1, 4) DNK(F, 4, 2, 4)                    DNK(F, 4, 4, 4) DNK(F, 16, 1, 4) DNK(F, 16, 2, 4) DNK(F, 32, 1, 4) DNK(F, 2, 2, 4)
DNK_SET(T_Q2_K) DNK_SET(T_Q3_K) DNK_SET(T_Q4_K) DNK_SET(T_Q5_K) DNK_SET(T_Q6_K)
#endif   // STRATA_KQ_DOWN
// Gyro (agentionai's trellis experts): TQK6 / TQ2_T gate/up, TQK7 / TQ2_T down (the CUDA engine's STRATA_GU_FMTS / D_FMTS)
GU_SET(T_TQK6) GU_SET(T_TQ2T)
DN_SET(T_TQK7) DN_SET(T_TQ2T)

#ifdef STRATA_METAL_F16   // window.cpp compiles it in only under STRATA_METAL_F16=1
// ---- the fp16 path (STRATA_METAL_F16): x from the window's half plane, h also as half for the down
// Raw-activation Dec16M/X16M for Q3_K & Q2_K routed experts: eliminates 2^-8 subnormal underflow on odd indices,
// avoids cancellation on Q3_K via direct (code - 4) weights (zero xsum needed!), and reads raw half plane 0.
template <int F> struct Dec16M {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint* tab) {
        Dec16<F>::run(row, u, q, sc, tab);
    }
};
template <int F> struct X16M {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        X16<F>::load(xp, s16, u, xs, xsum);
    }
};
template <> struct Dec16M<T_Q3_K> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 110;
        const int n = (u >> 2) & 1, j = u & 3;
        device const packed_ushort4* qv = (device const packed_ushort4*)(b + 32 + 32 * n);
        device const packed_ushort4* hv = (device const packed_ushort4*)b;
        const uint sh = uint(2 * j), hs = uint(4 * n + j);
        for (int v = 0; v < 2; ++v) {
            const ushort4 a4 = ushort4(qv[v]), h4 = ushort4(hv[v]);
            const ushort4 c4 = ushort4(qv[v + 2]), k4 = ushort4(hv[v + 2]);
            const ushort aw[4] = {a4.x, a4.y, a4.z, a4.w}, ah[4] = {h4.x, h4.y, h4.z, h4.w};
            const ushort cw[4] = {c4.x, c4.y, c4.z, c4.w}, ch[4] = {k4.x, k4.y, k4.z, k4.w};
            for (int m = 0; m < 4; ++m) {
                const ushort u0 = ((aw[m] >> sh) & 0x0303u) | (((ah[m] >> hs) & 0x0101u) << 2);
                q[8 * v + 2 * m]     = half(int(u0 & 0xFFu) - 4);
                q[8 * v + 2 * m + 1] = half(int(u0 >> 8) - 4);
                const ushort u1 = ((cw[m] >> sh) & 0x0303u) | (((ch[m] >> hs) & 0x0101u) << 2);
                q[16 + 8 * v + 2 * m]     = half(int(u1 & 0xFFu) - 4);
                q[16 + 8 * v + 2 * m + 1] = half(int(u1 >> 8) - 4);
            }
        }
        device const uchar* s = b + 96;
        const int i1 = 8 * n + 2 * j, i2 = i1 + 1;
        const int l1 = (i1 < 8 ? s[i1] & 0xF : s[i1 - 8] >> 4) | (((s[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
        const int l2 = (i2 < 8 ? s[i2] & 0xF : s[i2 - 8] >> 4) | (((s[8 + (i2 & 3)] >> (2 * (i2 >> 2))) & 3) << 4);
        const float d = rdh(b + 108);
        sc = float4(d * float(l1 - 32), d * float(l2 - 32), 0.0f, 0.0f);
    }
};
template <> struct X16M<T_Q3_K> {
    static inline void load(device const half* xp, device const float*, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 32 * u, xs);
        load16h(xp + 32 * u + 16, xs + 16);
        xsum[0] = xsum[1] = 0.0f;
    }
};
template <> struct Dec16M<T_Q2_K> {
    static inline void run(device const uchar* row, int u, thread half* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 84;
        const int n = (u >> 2) & 1, j = u & 3;
        device const packed_ushort4* qv = (device const packed_ushort4*)(b + 16 + 32 * n);
        const uchar s1 = b[8 * n + 2 * j], s2 = b[8 * n + 2 * j + 1];
        const float d = rdh(b + 80), dm = rdh(b + 82);
        const uint sh = uint(2 * j);
        for (int v = 0; v < 2; ++v) {
            const ushort4 a4 = ushort4(qv[v]), c4 = ushort4(qv[v + 2]);
            const ushort aw[4] = {a4.x, a4.y, a4.z, a4.w}, cw[4] = {c4.x, c4.y, c4.z, c4.w};
            for (int m = 0; m < 4; ++m) {
                const ushort u0 = (aw[m] >> sh) & 0x0303u;
                q[8 * v + 2 * m]     = half(u0 & 0xFFu);
                q[8 * v + 2 * m + 1] = half(u0 >> 8);
                const ushort u1 = (cw[m] >> sh) & 0x0303u;
                q[16 + 8 * v + 2 * m]     = half(u1 & 0xFFu);
                q[16 + 8 * v + 2 * m + 1] = half(u1 >> 8);
            }
        }
        sc = float4(d * float(s1 & 0xF), d * float(s2 & 0xF), dm * float(s1 >> 4), dm * float(s2 >> 4));
    }
};
template <> struct X16M<T_Q2_K> {
    static inline void load(device const half* xp, device const float* s16, int u, thread half* xs, thread float* xsum) {
        load16h(xp + 32 * u, xs);
        load16h(xp + 32 * u + 16, xs + 16);
        xsum[0] = s16[2 * u];
        xsum[1] = s16[2 * u + 1];
    }
};

static inline void load16h_sum(device const half* p, thread half* xs, thread float& sum) {
    device const half4* v = (device const half4*)p;
    float4 sf = float4(0.0f);
    for (int k = 0; k < 4; ++k) {
        const half4 a = v[k];
        sf += float4(a);
        xs[4 * k] = a.x; xs[4 * k + 1] = a.y; xs[4 * k + 2] = a.z; xs[4 * k + 3] = a.w;
    }
    sum = (sf.x + sf.y) + (sf.z + sf.w);
}

template <int F, int LPR, int NR, int NE>
static inline void gu_body16(device const uchar* g0, device const uchar* u0, device const half* x,
                             device const float* xs16, device float* h, device half* h16, device const int* etok, int c,
                             int row0, int li, constant MoeArgs& a, threadgroup const uint* tab) {
    constexpr int UNIT = fmt<F>::UNIT;
    float ag[NR][NE], au[NR][NE];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) ag[r][t] = au[r][t] = 0.0f;
    const int U = int(a.n_embd) / UNIT;
    if (NE == 1) {
        half q[NR][UNIT];
        float4 sc[NR];
        for (int u = li; u < U; u += LPR) {
            const int tok = etok[0];
            half xs[UNIT];
            float xsum[2];
            X16M<F>::load(x + tok * int(a.n_embd), xs16 + tok * int(a.n_embd / 16), u, xs, xsum);
            for (int r = 0; r < NR; ++r) {
                Dec16M<F>::run(g0 + r * a.gu_row, u, q[r], sc[r], tab);
                ag[r][0] += unit_combine16<UNIT>(q[r], sc[r], xs, xsum);
                Dec16M<F>::run(u0 + r * a.gu_row, u, q[r], sc[r], tab);
                au[r][0] += unit_combine16<UNIT>(q[r], sc[r], xs, xsum);
            }
        }
    } else {
        for (int u = li; u < U; u += LPR) {
            half qg[NR][UNIT], qu[NR][UNIT];
            float4 cg[NR], cu[NR];
            for (int r = 0; r < NR; ++r) {
                Dec16M<F>::run(g0 + r * a.gu_row, u, qg[r], cg[r], tab);
                Dec16M<F>::run(u0 + r * a.gu_row, u, qu[r], cu[r], tab);
            }
            for (int t = 0; t < NE; ++t) {
                const int tok = etok[t];
                half xs[UNIT];
                float xsum[2];
                X16M<F>::load(x + tok * int(a.n_embd), xs16 + tok * int(a.n_embd / 16), u, xs, xsum);
                for (int r = 0; r < NR; ++r) {
                    ag[r][t] += unit_combine16<UNIT>(qg[r], cg[r], xs, xsum);
                    au[r][t] += unit_combine16<UNIT>(qu[r], cu[r], xs, xsum);
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) {
            const float gv = lane_sum<LPR>(ag[r][t]), uv = lane_sum<LPR>(au[r][t]);
            const float hv = gv / (1.0f + exp(-gv)) * uv;
            if (li == 0) {
                h[(c + t) * int(a.n_ff) + row0 + r] = hv;
                h16[(c + t) * int(a.n_ff) + row0 + r] = half(clamp(hv, -65504.0f, 65504.0f));
            }
        }
}

template <int F, int LPR, int NR, int SG>
kernel void moe_gu16(device const uchar* W [[buffer(0)]], device const half* x [[buffer(1)]],
                     device float* h [[buffer(2)]], device const int* plan [[buffer(3)]],
                     constant MoeArgs& a [[buffer(4)]], device const float* xs16 [[buffer(5)]],
                     device half* h16 [[buffer(6)]], device const uint* smap [[buffer(7)]],
                     device const uchar* W1 [[buffer(8)]], device const uchar* W2 [[buffer(9)]],
                     device const uchar* W3 [[buffer(10)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    if (fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const int li = lane % LPR;
    const int row0 = ((int(tg.x) * SG + sg) * RG + lane / LPR) * NR;
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const int* etok = plan + P_ETOK + c;
    device const uchar* E = kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.gu_stride;
    device const uchar* g0 = E + a.gate_off + (ulong)row0 * a.gu_row;
    device const uchar* u0 = E + a.up_off + (ulong)row0 * a.gu_row;
    switch (ne) {
        case 1: gu_body16<F, LPR, NR, 1>(g0, u0, x, xs16, h, h16, etok, c, row0, li, a, tab); break;
        case 2: gu_body16<F, LPR, NR, 2>(g0, u0, x, xs16, h, h16, etok, c, row0, li, a, tab); break;
        case 3: gu_body16<F, LPR, NR, 3>(g0, u0, x, xs16, h, h16, etok, c, row0, li, a, tab); break;
        case 4: gu_body16<F, LPR, NR, 4>(g0, u0, x, xs16, h, h16, etok, c, row0, li, a, tab); break;
        default:
            for (int k = 0; k < ne; k += 4) {
                const int m = min(4, ne - k);
                if (m == 4) gu_body16<F, LPR, NR, 4>(g0, u0, x, xs16, h, h16, etok + k, c + k, row0, li, a, tab);
                else if (m == 3) gu_body16<F, LPR, NR, 3>(g0, u0, x, xs16, h, h16, etok + k, c + k, row0, li, a, tab);
                else if (m == 2) gu_body16<F, LPR, NR, 2>(g0, u0, x, xs16, h, h16, etok + k, c + k, row0, li, a, tab);
                else gu_body16<F, LPR, NR, 1>(g0, u0, x, xs16, h, h16, etok + k, c + k, row0, li, a, tab);
            }
    }
}

template <int F, int LPR, int NR, int NE>
static inline void dn_body16(device const uchar* d0, device const half* h16, device float* ye, device const int* plan,
                             int c, int row0, int li, constant MoeArgs& a, threadgroup const uint* tab) {
    constexpr int UNIT = fmt<F>::UNIT;
    float ac[NR][NE];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) ac[r][t] = 0.0f;
    const int U = int(a.n_ff) / UNIT;
    for (int u = li; u < U; u += LPR) {
        half q[NR][UNIT];
        float4 sc[NR];
        for (int r = 0; r < NR; ++r) Dec16M<F>::run(d0 + r * a.d_row, u, q[r], sc[r], tab);
        for (int t = 0; t < NE; ++t) {
            half xs[UNIT];
            float xsum[2];
            if (F == T_Q2_K) {
                load16h_sum(h16 + (c + t) * int(a.n_ff) + 32 * u, xs, xsum[0]);
                load16h_sum(h16 + (c + t) * int(a.n_ff) + 32 * u + 16, xs + 16, xsum[1]);
            } else {
                X16M<F>::load(h16 + (c + t) * int(a.n_ff), nullptr, u, xs, xsum);
            }
            for (int r = 0; r < NR; ++r) ac[r][t] += unit_combine16<UNIT>(q[r], sc[r], xs, xsum);
        }
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) {
            const float v = lane_sum<LPR>(ac[r][t]);
            if (li == 0) ye[(c + t) * int(a.n_embd) + row0 + r] = as_type<float>(plan[P_EW + c + t]) * v;
        }
}

template <int F, int LPR, int NR, int SG>
kernel void moe_down16(device const uchar* W [[buffer(0)]], device const half* h16 [[buffer(1)]],
                       device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                       constant MoeArgs& a [[buffer(4)]], device const uint* smap [[buffer(5)]],
                       device const uchar* W1 [[buffer(6)]], device const uchar* W2 [[buffer(7)]],
                       device const uchar* W3 [[buffer(8)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int RG = 32 / LPR;
    threadgroup uint tab[fmt<F>::TAB];
    if (fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const int li = lane % LPR;
    const int row0 = ((int(tg.x) * SG + sg) * RG + lane / LPR) * NR;
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const uchar* d0 = (kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.d_stride) + a.down_off + (ulong)row0 * a.d_row;
    switch (ne) {
        case 1: dn_body16<F, LPR, NR, 1>(d0, h16, ye, plan, c, row0, li, a, tab); break;
        case 2: dn_body16<F, LPR, NR, 2>(d0, h16, ye, plan, c, row0, li, a, tab); break;
        case 3: dn_body16<F, LPR, NR, 3>(d0, h16, ye, plan, c, row0, li, a, tab); break;
        case 4: dn_body16<F, LPR, NR, 4>(d0, h16, ye, plan, c, row0, li, a, tab); break;
        default:
            for (int k = 0; k < ne; k += 4) {
                const int m = min(4, ne - k);
                if (m == 4) dn_body16<F, LPR, NR, 4>(d0, h16, ye, plan, c + k, row0, li, a, tab);
                else if (m == 3) dn_body16<F, LPR, NR, 3>(d0, h16, ye, plan, c + k, row0, li, a, tab);
                else if (m == 2) dn_body16<F, LPR, NR, 2>(d0, h16, ye, plan, c + k, row0, li, a, tab);
                else dn_body16<F, LPR, NR, 1>(d0, h16, ye, plan, c + k, row0, li, a, tab);
            }
    }
}
// ---- direct-half Q6_K MoE decode (STRATA_METAL_F16): vectorized packed_ushort4 loads, signed [-32,31] half2 weights,
// raw half activations (no 2^-8 scaling, no xsum, no XD pre-pass), streaming half-units to keep registers low
// Streaming half-unit Q6_K gate+up dot: loads x ONCE per half-unit (16 elements = 8 half2) and applies both gate & up
// without materializing 32 weights in registers (halves weight registers & halves x loads vs separate gate/up loops).
static inline void q6k_gu_unit_h2(device const uchar* g_row, device const uchar* u_row, int u,
                                  device const half* x, device const int* etok, int n_embd, int ne,
                                  thread float* ag_t, thread float* au_t) {
    const int blk_off = (u >> 3) * 210;
    const int n = (u >> 2) & 1, m = (u >> 1) & 1, p = u & 1;
    const int ql_off = 64 * n + 32 * p + 16 * m;
    const int qh_off = 128 + 32 * n + 16 * m;
    const int sc_i1 = 8 * n + m + 2 * p, sc_i2 = sc_i1 + 4;
    const uint sh0 = uint(2 * p), sh1 = uint(2 * p + 4);
    const int p0 = 256 * (u >> 3) + 128 * n + 32 * p + 16 * m;

    device const uchar* bg = g_row + blk_off;
    device const uchar* bu = u_row + blk_off;
    const float dg = rdh(bg + 208), du = rdh(bu + 208);
    const float dg1 = dg * float(((device const char*)(bg + 192))[sc_i1]);
    const float dg2 = dg * float(((device const char*)(bg + 192))[sc_i2]);
    const float du1 = du * float(((device const char*)(bu + 192))[sc_i1]);
    const float du2 = du * float(((device const char*)(bu + 192))[sc_i2]);

    device const packed_ushort4* gl = (device const packed_ushort4*)(bg + ql_off);
    device const packed_ushort4* gh = (device const packed_ushort4*)(bg + qh_off);
    device const packed_ushort4* ul = (device const packed_ushort4*)(bu + ql_off);
    device const packed_ushort4* uh = (device const packed_ushort4*)(bu + qh_off);

    half2 sg0[4], sg1[4], su0[4], su1[4];
    for (int t = 0; t < ne; ++t) { sg0[t] = sg1[t] = su0[t] = su1[t] = half2(0.0h); }

    for (int v = 0; v < 2; ++v) {
        const ushort4 glv = ushort4(gl[v]), ghv = ushort4(gh[v]);
        const ushort4 ulv = ushort4(ul[v]), uhv = ushort4(uh[v]);
        half2 qg0[4], qg1[4], qu0[4], qu1[4];
        for (int k = 0; k < 4; ++k) {
            const ushort a0 = (glv[k] & 0x0F0Fu) | (((ghv[k] >> sh0) & 0x0303u) << 4);
            const ushort a1 = ((glv[k] >> 4) & 0x0F0Fu) | (((ghv[k] >> sh1) & 0x0303u) << 4);
            qg0[k] = half2(short(a0 & 0xFFu) - 32, short(a0 >> 8) - 32);
            qg1[k] = half2(short(a1 & 0xFFu) - 32, short(a1 >> 8) - 32);
            const ushort b0 = (ulv[k] & 0x0F0Fu) | (((uhv[k] >> sh0) & 0x0303u) << 4);
            const ushort b1 = ((ulv[k] >> 4) & 0x0F0Fu) | (((uhv[k] >> sh1) & 0x0303u) << 4);
            qu0[k] = half2(short(b0 & 0xFFu) - 32, short(b0 >> 8) - 32);
            qu1[k] = half2(short(b1 & 0xFFu) - 32, short(b1 >> 8) - 32);
        }
        for (int t = 0; t < ne; ++t) {
            device const half4* xp0 = (device const half4*)(x + etok[t] * n_embd + p0 + v * 8);
            device const half4* xp1 = (device const half4*)(x + etok[t] * n_embd + p0 + 64 + v * 8);
            const half4 x0a = xp0[0], x0b = xp0[1], x1a = xp1[0], x1b = xp1[1];
            sg0[t] = fma(qg0[0], x0a.xy, sg0[t]); sg0[t] = fma(qg0[1], x0a.zw, sg0[t]);
            sg0[t] = fma(qg0[2], x0b.xy, sg0[t]); sg0[t] = fma(qg0[3], x0b.zw, sg0[t]);
            sg1[t] = fma(qg1[0], x1a.xy, sg1[t]); sg1[t] = fma(qg1[1], x1a.zw, sg1[t]);
            sg1[t] = fma(qg1[2], x1b.xy, sg1[t]); sg1[t] = fma(qg1[3], x1b.zw, sg1[t]);
            su0[t] = fma(qu0[0], x0a.xy, su0[t]); su0[t] = fma(qu0[1], x0a.zw, su0[t]);
            su0[t] = fma(qu0[2], x0b.xy, su0[t]); su0[t] = fma(qu0[3], x0b.zw, su0[t]);
            su1[t] = fma(qu1[0], x1a.xy, su1[t]); su1[t] = fma(qu1[1], x1a.zw, su1[t]);
            su1[t] = fma(qu1[2], x1b.xy, su1[t]); su1[t] = fma(qu1[3], x1b.zw, su1[t]);
        }
    }
    for (int t = 0; t < ne; ++t) {
        ag_t[t] += dg1 * float(sg0[t].x + sg0[t].y) + dg2 * float(sg1[t].x + sg1[t].y);
        au_t[t] += du1 * float(su0[t].x + su0[t].y) + du2 * float(su1[t].x + su1[t].y);
    }
}

template <int LPR, int NR, int NE>
static inline void gu_body16_q6k(device const uchar* g0, device const uchar* u0, device const half* x,
                                 device float* h, device half* h16, device const int* etok, int c,
                                 int row0, int li, constant MoeArgs& a) {
    float ag[NR][NE], au[NR][NE];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) ag[r][t] = au[r][t] = 0.0f;
    const int U = int(a.n_embd) / 32;
    for (int u = li; u < U; u += LPR) {
        for (int r = 0; r < NR; ++r)
            q6k_gu_unit_h2(g0 + r * a.gu_row, u0 + r * a.gu_row, u, x, etok, int(a.n_embd), NE, ag[r], au[r]);
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) {
            const float gv = lane_sum<LPR>(ag[r][t]), uv = lane_sum<LPR>(au[r][t]);
            const float hv = gv / (1.0f + exp(-gv)) * uv;
            if (li == 0) {
                h[(c + t) * int(a.n_ff) + row0 + r] = hv;
                h16[(c + t) * int(a.n_ff) + row0 + r] = half(clamp(hv, -65504.0f, 65504.0f));
            }
        }
}

template <int LPR, int NR, int SG>
kernel void moe_gu16_q6k(device const uchar* W [[buffer(0)]], device const half* x [[buffer(1)]],
                         device float* h [[buffer(2)]], device const int* plan [[buffer(3)]],
                         constant MoeArgs& a [[buffer(4)]], device const float* xs16 [[buffer(5)]],
                         device half* h16 [[buffer(6)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RG = 32 / LPR;
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const int li = lane % LPR;
    const int row0 = ((int(tg.x) * SG + sg) * RG + lane / LPR) * NR;
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const int* etok = plan + P_ETOK + c;
    device const uchar* E = W + ex * a.gu_stride;
    device const uchar* g0 = E + a.gate_off + (ulong)row0 * a.gu_row;
    device const uchar* u0 = E + a.up_off + (ulong)row0 * a.gu_row;
    for (int k = 0; k < ne; k += 4) {
        const int m = min(4, ne - k);
        if (m == 4) gu_body16_q6k<LPR, NR, 4>(g0, u0, x, h, h16, etok + k, c + k, row0, li, a);
        else if (m == 3) gu_body16_q6k<LPR, NR, 3>(g0, u0, x, h, h16, etok + k, c + k, row0, li, a);
        else if (m == 2) gu_body16_q6k<LPR, NR, 2>(g0, u0, x, h, h16, etok + k, c + k, row0, li, a);
        else gu_body16_q6k<LPR, NR, 1>(g0, u0, x, h, h16, etok + k, c + k, row0, li, a);
    }
}

// Streaming half-unit Q6_K down dot: decodes 8 half2 weights at a time (halves weight regs vs full-unit decode)
static inline void q6k_dn_unit_h2(device const uchar* d_row, int u,
                                  device const half* h16, int c, int n_ff, int ne,
                                  thread float* ac_t) {
    const int blk_off = (u >> 3) * 210;
    const int n = (u >> 2) & 1, m = (u >> 1) & 1, p = u & 1;
    const int ql_off = 64 * n + 32 * p + 16 * m;
    const int qh_off = 128 + 32 * n + 16 * m;
    const int sc_i1 = 8 * n + m + 2 * p, sc_i2 = sc_i1 + 4;
    const uint sh0 = uint(2 * p), sh1 = uint(2 * p + 4);
    const int p0 = 256 * (u >> 3) + 128 * n + 32 * p + 16 * m;

    device const uchar* b = d_row + blk_off;
    const float d = rdh(b + 208);
    const float d1 = d * float(((device const char*)(b + 192))[sc_i1]);
    const float d2 = d * float(((device const char*)(b + 192))[sc_i2]);
    device const packed_ushort4* ql = (device const packed_ushort4*)(b + ql_off);
    device const packed_ushort4* qh = (device const packed_ushort4*)(b + qh_off);

    half2 s0[4], s1[4];
    for (int t = 0; t < ne; ++t) { s0[t] = s1[t] = half2(0.0h); }

    for (int v = 0; v < 2; ++v) {
        const ushort4 lv = ushort4(ql[v]), hv = ushort4(qh[v]);
        half2 q0[4], q1[4];
        for (int k = 0; k < 4; ++k) {
            const ushort a0 = (lv[k] & 0x0F0Fu) | (((hv[k] >> sh0) & 0x0303u) << 4);
            const ushort a1 = ((lv[k] >> 4) & 0x0F0Fu) | (((hv[k] >> sh1) & 0x0303u) << 4);
            q0[k] = half2(short(a0 & 0xFFu) - 32, short(a0 >> 8) - 32);
            q1[k] = half2(short(a1 & 0xFFu) - 32, short(a1 >> 8) - 32);
        }
        for (int t = 0; t < ne; ++t) {
            device const half4* xp0 = (device const half4*)(h16 + (c + t) * n_ff + p0 + v * 8);
            device const half4* xp1 = (device const half4*)(h16 + (c + t) * n_ff + p0 + 64 + v * 8);
            const half4 x0a = xp0[0], x0b = xp0[1], x1a = xp1[0], x1b = xp1[1];
            s0[t] = fma(q0[0], x0a.xy, s0[t]); s0[t] = fma(q0[1], x0a.zw, s0[t]);
            s0[t] = fma(q0[2], x0b.xy, s0[t]); s0[t] = fma(q0[3], x0b.zw, s0[t]);
            s1[t] = fma(q1[0], x1a.xy, s1[t]); s1[t] = fma(q1[1], x1a.zw, s1[t]);
            s1[t] = fma(q1[2], x1b.xy, s1[t]); s1[t] = fma(q1[3], x1b.zw, s1[t]);
        }
    }
    for (int t = 0; t < ne; ++t)
        ac_t[t] += d1 * float(s0[t].x + s0[t].y) + d2 * float(s1[t].x + s1[t].y);
}

template <int LPR, int NR, int NE>
static inline void dn_body16_q6k(device const uchar* d0, device const half* h16, device float* ye, device const int* plan,
                                 int c, int row0, int li, constant MoeArgs& a) {
    float ac[NR][NE];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) ac[r][t] = 0.0f;
    const int U = int(a.n_ff) / 32;
    for (int u = li; u < U; u += LPR) {
        for (int r = 0; r < NR; ++r)
            q6k_dn_unit_h2(d0 + r * a.d_row, u, h16, c, int(a.n_ff), NE, ac[r]);
    }
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NE; ++t) {
            const float v = lane_sum<LPR>(ac[r][t]);
            if (li == 0) ye[(c + t) * int(a.n_embd) + row0 + r] = as_type<float>(plan[P_EW + c + t]) * v;
        }
}

template <int LPR, int NR, int SG>
kernel void moe_down16_q6k(device const uchar* W [[buffer(0)]], device const half* h16 [[buffer(1)]],
                           device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                           constant MoeArgs& a [[buffer(4)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RG = 32 / LPR;
    const int g = int(tg.y);
    if (g >= plan[P_NG]) return;
    const int li = lane % LPR;
    const int row0 = ((int(tg.x) * SG + sg) * RG + lane / LPR) * NR;
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const uchar* d0 = W + a.down_off + ex * a.d_stride + (ulong)row0 * a.d_row;
    for (int k = 0; k < ne; k += 4) {
        const int m = min(4, ne - k);
        if (m == 4) dn_body16_q6k<LPR, NR, 4>(d0, h16, ye, plan, c + k, row0, li, a);
        else if (m == 3) dn_body16_q6k<LPR, NR, 3>(d0, h16, ye, plan, c + k, row0, li, a);
        else if (m == 2) dn_body16_q6k<LPR, NR, 2>(d0, h16, ye, plan, c + k, row0, li, a);
        else dn_body16_q6k<LPR, NR, 1>(d0, h16, ye, plan, c + k, row0, li, a);
    }
}

#define GU16_(F, L, R, S) template [[host_name("moe_gu16_" #F "_" #L "_" #R "_" #S)]] kernel decltype(moe_gu16<F, L, R, S>) moe_gu16<F, L, R, S>;
#define DN16_(F, L, R, S) template [[host_name("moe_down16_" #F "_" #L "_" #R "_" #S)]] kernel decltype(moe_down16<F, L, R, S>) moe_down16<F, L, R, S>;
#define GU16Q6_(L, R, S) template [[host_name("moe_gu16_14_" #L "_" #R "_" #S)]] kernel decltype(moe_gu16_q6k<L, R, S>) moe_gu16_q6k<L, R, S>;
#define DN16Q6_(L, R, S) template [[host_name("moe_down16_14_" #L "_" #R "_" #S)]] kernel decltype(moe_down16_q6k<L, R, S>) moe_down16_q6k<L, R, S>;
#define GU16(F, L, R, S) GU16_(F, L, R, S)   // F expanded to its number before the name is made
#define DN16(F, L, R, S) DN16_(F, L, R, S)
GU16(T_Q2_0, 32, 1, 4) GU16(T_Q2_0, 32, 2, 4) GU16(T_Q2_0, 32, 4, 4) GU16(T_Q2_0, 32, 2, 2) GU16(T_Q2_0, 32, 2, 8)
GU16(T_Q2_0, 32, 1, 8) GU16(T_Q2_0, 16, 1, 4) GU16(T_Q2_0, 16, 2, 4) GU16(T_Q2_0, 8, 1, 4) GU16(T_Q2_0, 8, 2, 4) GU16(T_Q2_0, 8, 1, 2)
GU16(T_Q3_K, 32, 1, 4) GU16(T_Q3_K, 32, 2, 4) GU16(T_Q3_K, 16, 1, 4) GU16(T_Q3_K, 16, 2, 4)
GU16(T_Q2_K, 32, 1, 4) GU16(T_Q2_K, 32, 2, 4) GU16(T_Q2_K, 16, 1, 4) GU16(T_Q2_K, 16, 2, 4)
DN16(T_Q2_0R, 8, 1, 4) DN16(T_Q2_0R, 8, 2, 4) DN16(T_Q2_0R, 8, 4, 4) DN16(T_Q2_0R, 4, 1, 4) DN16(T_Q2_0R, 4, 2, 4)
DN16(T_Q2_0R, 4, 4, 4) DN16(T_Q2_0R, 8, 1, 8) DN16(T_Q2_0R, 8, 2, 8) DN16(T_Q2_0R, 16, 1, 4) DN16(T_Q2_0R, 16, 2, 4)
DN16(T_Q2_0R, 32, 1, 4) DN16(T_Q2_0R, 2, 2, 4)
DN16(T_Q3_K, 4, 1, 4) DN16(T_Q3_K, 4, 2, 4) DN16(T_Q3_K, 8, 1, 4) DN16(T_Q3_K, 8, 2, 4)
DN16(T_Q2_K, 4, 1, 4) DN16(T_Q2_K, 4, 2, 4) DN16(T_Q2_K, 8, 1, 4) DN16(T_Q2_K, 8, 2, 4)
GU16Q6_(32, 1, 4) GU16Q6_(16, 1, 4) GU16Q6_(8, 1, 4) GU16Q6_(8, 1, 2) GU16Q6_(8, 2, 4) GU16Q6_(16, 2, 4) GU16Q6_(4, 1, 4) GU16Q6_(4, 2, 4)
DN16Q6_(8, 1, 4) DN16Q6_(8, 2, 4) DN16Q6_(4, 1, 4) DN16Q6_(4, 2, 4) DN16Q6_(4, 1, 2) DN16Q6_(2, 1, 4) DN16Q6_(2, 2, 4) DN16Q6_(16, 1, 4)
#endif   // STRATA_METAL_F16
// Gyro-Coder-L: the pair-trellis experts (TQP5 / TQP6 / TQP7), any of the three in a gate/up or down position
GU_SET(T_TQP5) GU_SET(T_TQP6) GU_SET(T_TQP7)
DN_SET(T_TQP5) DN_SET(T_TQP6) DN_SET(T_TQP7)

#ifdef STRATA_KQP_METAL_ON
// ---- STRATA_KQP_METAL=1: bit-exact (0-ULP) K-quant down activation prep (zero extra register pressure) ------------
// moe_hprep: prepares raw SwiGLU activations h[n_ent][n_ff] into pre-scaled hp[n_ent][n_ff] and sequential 16-element
// sums hs16[n_ent][n_ff/16] matching xd16() bit-for-bit, once per entry instead of 1024x redundantly in moe_down_k.
// kind = 4 for Q4_K/Q5_K (XK_P4 scaling), kind = 2 for Q2_K/Q3_K/Q6_K (XK_P2 scaling).
kernel void moe_hprep(device const float* h [[buffer(0)]], device float* hp [[buffer(1)]],
                      device float* hs16 [[buffer(2)]], constant uint& n_ff [[buffer(3)]],
                      constant uint& n_ent [[buffer(4)]], constant uint& kind [[buffer(5)]],
                      uint gid [[thread_position_in_grid]]) {
    const uint per = n_ff >> 4;
    if (gid >= per * n_ent) return;
    const uint e = gid / per, i = gid % per;
    device const float* p = h + e * n_ff + (i << 4);
    device float* dst = hp + e * n_ff + (i << 4);
    float s = 0.0f;
    for (int j = 0; j < 16; ++j) {
        const float v = p[j];
        s += v;
        dst[j] = kind == 4
                     ? v * (j & 3 ? (j & 3) == 1 ? 0.00390625f : (j & 3) == 2 ? 1.52587890625e-05f : 5.9604644775390625e-08f : 1.0f)
                     : ((j & 1) ? v * 0.00390625f : v);
    }
    hs16[e * per + i] = s;
}

// Prepared K-quant down: uses stock moe_down (NE=1..4, zero register spill!) reading pre-prepared (hp, hs16) via X<F>::load.
#define DNP(F, L, R, S) template [[host_name("moe_down_p_" #F "_" #L "_" #R "_" #S)]] kernel decltype(moe_down<F, L, R, S>) moe_down<F, L, R, S>;
#define DNP_SET(F) DNP(F, 8, 1, 4) DNP(F, 8, 2, 4) DNP(F, 8, 4, 4) DNP(F, 4, 1, 4) DNP(F, 4, 2, 4) DNP(F, 4, 4, 4)
DNP_SET(T_Q2_K) DNP_SET(T_Q3_K) DNP_SET(T_Q4_K) DNP_SET(T_Q5_K) DNP_SET(T_Q6_K)

// ---- STRATA_KQP_METAL=1: Cold/Hot split MoE (zero-spill stock cold <=4, single-pass 0-ULP SG hot >=5) --------------
template <int F>
kernel void moe_gu_cold(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* h [[buffer(2)]], device const int* plan [[buffer(3)]],
                        constant MoeArgs& a [[buffer(4)]], device const float* xs16 [[buffer(5)]],
                        device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                        device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[fmt<F>::TAB];
    if (moe_probe != 1) {
        load_tab<F>(tab, tid, 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = plan[P_COLD_G + int(tg.y)];
    const int row0 = int(tg.x) * 4 + int(sg);
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const int* etok = plan + P_ETOK + c;
    device const uchar* E = kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.gu_stride;
    device const uchar* g0 = E + a.gate_off + ulong(row0) * a.gu_row;
    device const uchar* u0 = E + a.up_off + ulong(row0) * a.gu_row;
    switch (ne) {
        case 1: gu_body<F, 32, 1, 1>(g0, u0, x, xs16, h, etok, c, row0, int(lane), a, tab); break;
        case 2: gu_body<F, 32, 1, 2>(g0, u0, x, xs16, h, etok, c, row0, int(lane), a, tab); break;
        case 3: gu_body<F, 32, 1, 3>(g0, u0, x, xs16, h, etok, c, row0, int(lane), a, tab); break;
        default: gu_body<F, 32, 1, 4>(g0, u0, x, xs16, h, etok, c, row0, int(lane), a, tab); break;
    }
}

template <int F>
kernel void moe_down_cold(device const uchar* W [[buffer(0)]], device const float* h [[buffer(1)]],
                          device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                          constant MoeArgs& a [[buffer(4)]], device const float* hs16 [[buffer(5)]],
                          device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                          device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int g = plan[P_COLD_G + int(tg.y)];
    const int li = int(lane & 3u);
    const int row0 = ((int(tg.x) * 4 + int(sg)) * 8 + int(lane >> 2)) * 2;
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const uchar* d0 = (kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.d_stride) + a.down_off + ulong(row0) * a.d_row;
    switch (ne) {
        case 1: dn_body<F, 4, 2, 1>(d0, h, hs16, ye, plan, c, row0, li, a, tab); break;
        case 2: dn_body<F, 4, 2, 2>(d0, h, hs16, ye, plan, c, row0, li, a, tab); break;
        case 3: dn_body<F, 4, 2, 3>(d0, h, hs16, ye, plan, c, row0, li, a, tab); break;
        default: dn_body<F, 4, 2, 4>(d0, h, hs16, ye, plan, c, row0, li, a, tab); break;
    }
}

template <int F>
kernel void moe_gu_sg(device const uchar* W [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* h [[buffer(2)]], device const int* plan [[buffer(3)]],
                      constant MoeArgs& a [[buffer(4)]], device const float* xs16 [[buffer(5)]],
                      device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                      device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT;
    constexpr int NTH = 128;
    constexpr int BSTRIDE = 16;
    threadgroup uint tab[fmt<F>::TAB];
    if (moe_probe != 1) {
        load_tab<F>(tab, tid, NTH);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int g = plan[P_HOT_G + int(tg.y)];
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const int* etok = plan + P_ETOK + c;
    device const uchar* E = kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.gu_stride;
    const int row0_tg = int(tg.x) * 8;

    threadgroup float xb[4][4][8 * BSTRIDE];
    threadgroup float xsum_tg[4][2][BSTRIDE];
    threadgroup float wag[4][4][64];
    threadgroup float wau[4][4][64];
    threadgroup float4 scg[4][8];
    threadgroup float4 scu[4][8];
    threadgroup float red_g[4][8][16];
    threadgroup float red_u[4][8][16];

    const uint qid = lane >> 2;
    const uint fm = (qid & 4) + ((lane >> 1) & 3);
    const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
    const uint U = a.n_embd / uint(UNIT);
    const uint s16n = a.n_embd / 16u;

    for (int e0 = 0; e0 < ne; e0 += 16) {
        const int nt = min(16, ne - e0);
        const int ntb = (nt + 7) / 8;

        for (uint i = lane; i < 4u * 8u * BSTRIDE; i += 32u) xb[sg][i / (8u * BSTRIDE)][i % (8u * BSTRIDE)] = 0.0f;
        for (uint i = lane; i < 2u * BSTRIDE; i += 32u) xsum_tg[sg][i / BSTRIDE][i % BSTRIDE] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float stk_g[3][4], stk_u[3][4];
        float sub_g[4] = {0, 0, 0, 0}, sub_u[4] = {0, 0, 0, 0};

        // Zero-inner-barrier SG=4 K-split over exact simd_sum (xor_up 1,2,4,8,16) 8-leaf subtrees
        for (int lk = 0; lk < 8; ++lk) {
            const uint li = uint(sg) * 8u + uint(lk);
            float leaf_g[4] = {0, 0, 0, 0}, leaf_u[4] = {0, 0, 0, 0};

            for (uint u = li; u < U; u += 32u) {
                if (lane < 8u) {
                    float q[UNIT];
                    float4 sc;
                    Dec<F>::run(E + a.gate_off + ulong(row0_tg + int(lane)) * a.gu_row, int(u), q, sc, tab);
                    scg[sg][lane] = sc;
                    for (int j = 0; j < 8; ++j) {
                        wag[sg][0][lane * 8 + j] = q[2 * j];
                        wag[sg][1][lane * 8 + j] = q[2 * j + 1];
                        wag[sg][2][lane * 8 + j] = q[16 + 2 * j];
                        wag[sg][3][lane * 8 + j] = q[17 + 2 * j];
                    }
                } else if (lane < 16u) {
                    const uint wr = lane - 8u;
                    float q[UNIT];
                    float4 sc;
                    Dec<F>::run(E + a.up_off + ulong(row0_tg + int(wr)) * a.gu_row, int(u), q, sc, tab);
                    scu[sg][wr] = sc;
                    for (int j = 0; j < 8; ++j) {
                        wau[sg][0][wr * 8 + j] = q[2 * j];
                        wau[sg][1][wr * 8 + j] = q[2 * j + 1];
                        wau[sg][2][wr * 8 + j] = q[16 + 2 * j];
                        wau[sg][3][wr * 8 + j] = q[17 + 2 * j];
                    }
                } else if (int(lane) < 16 + nt) {
                    const uint xt = lane - 16u;
                    const int tok = etok[e0 + int(xt)];
                    float xs[UNIT], xsum[2];
                    X<F>::load(x + ulong(tok) * a.n_embd, xs16 + ulong(tok) * s16n, int(u), xs, xsum);
                    xsum_tg[sg][0][xt] = xsum[0];
                    xsum_tg[sg][1][xt] = xsum[1];
                    for (int j = 0; j < 8; ++j) {
                        xb[sg][0][j * BSTRIDE + xt] = xs[2 * j];
                        xb[sg][1][j * BSTRIDE + xt] = xs[2 * j + 1];
                        xb[sg][2][j * BSTRIDE + xt] = xs[16 + 2 * j];
                        xb[sg][3][j * BSTRIDE + xt] = xs[17 + 2 * j];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 ag0, ag1, ag2, ag3, au0, au1, au2, au3;
                simdgroup_load(ag0, &wag[sg][0][0], 8); simdgroup_load(ag1, &wag[sg][1][0], 8);
                simdgroup_load(ag2, &wag[sg][2][0], 8); simdgroup_load(ag3, &wag[sg][3][0], 8);
                simdgroup_load(au0, &wau[sg][0][0], 8); simdgroup_load(au1, &wau[sg][1][0], 8);
                simdgroup_load(au2, &wau[sg][2][0], 8); simdgroup_load(au3, &wau[sg][3][0], 8);
                const float4 sg_sc = scg[sg][fm];
                const float4 su_sc = scu[sg][fm];

                for (int tb = 0; tb < ntb; ++tb) {
                    const uint t0 = uint(tb) * 8u;
                    simdgroup_float8x8 b0, b1, b2, b3, c0, c1, c2, c3;
                    simdgroup_load(b0, &xb[sg][0][t0], BSTRIDE); simdgroup_load(b1, &xb[sg][1][t0], BSTRIDE);
                    simdgroup_load(b2, &xb[sg][2][t0], BSTRIDE); simdgroup_load(b3, &xb[sg][3][t0], BSTRIDE);
                    const float2 xs0 = float2(xsum_tg[sg][0][t0 + fn], xsum_tg[sg][0][t0 + fn + 1]);
                    const float2 xs1 = float2(xsum_tg[sg][1][t0 + fn], xsum_tg[sg][1][t0 + fn + 1]);

                    simdgroup_multiply(c0, ag0, b0); simdgroup_multiply(c1, ag1, b1);
                    simdgroup_multiply(c2, ag2, b2); simdgroup_multiply(c3, ag3, b3);
                    const float2 dg = sg_sc.x * (*(thread const float2*)&c0 + *(thread const float2*)&c1) +
                                      sg_sc.y * (*(thread const float2*)&c2 + *(thread const float2*)&c3) -
                                      (sg_sc.z * xs0 + sg_sc.w * xs1);
                    leaf_g[2 * tb + 0] += dg.x;
                    leaf_g[2 * tb + 1] += dg.y;

                    simdgroup_multiply(c0, au0, b0); simdgroup_multiply(c1, au1, b1);
                    simdgroup_multiply(c2, au2, b2); simdgroup_multiply(c3, au3, b3);
                    const float2 du = su_sc.x * (*(thread const float2*)&c0 + *(thread const float2*)&c1) +
                                      su_sc.y * (*(thread const float2*)&c2 + *(thread const float2*)&c3) -
                                      (su_sc.z * xs0 + su_sc.w * xs1);
                    leaf_u[2 * tb + 0] += du.x;
                    leaf_u[2 * tb + 1] += du.y;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            int lvl = 0, m = lk;
            while (m & 1) {
                for (int e = 0; e < 4; ++e) {
                    leaf_g[e] = stk_g[lvl][e] + leaf_g[e];
                    leaf_u[e] = stk_u[lvl][e] + leaf_u[e];
                }
                m >>= 1;
                ++lvl;
            }
            if (lvl < 3) {
                for (int e = 0; e < 4; ++e) { stk_g[lvl][e] = leaf_g[e]; stk_u[lvl][e] = leaf_u[e]; }
            } else {
                for (int e = 0; e < 4; ++e) { sub_g[e] = leaf_g[e]; sub_u[e] = leaf_u[e]; }
            }
        }

        for (int tb = 0; tb < ntb; ++tb) {
            const uint tt = uint(tb) * 8u + fn;
            red_g[sg][fm][tt]      = sub_g[2 * tb + 0];
            red_g[sg][fm][tt + 1u] = sub_g[2 * tb + 1];
            red_u[sg][fm][tt]      = sub_u[2 * tb + 0];
            red_u[sg][fm][tt + 1u] = sub_u[2 * tb + 1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rr = tid >> 4;
        const uint tt = tid & 15;
        if (int(tt) < nt) {
            const float gv = (red_g[0][rr][tt] + red_g[1][rr][tt]) + (red_g[2][rr][tt] + red_g[3][rr][tt]);
            const float uv = (red_u[0][rr][tt] + red_u[1][rr][tt]) + (red_u[2][rr][tt] + red_u[3][rr][tt]);
            h[(c + e0 + int(tt)) * int(a.n_ff) + row0_tg + int(rr)] = gv / (1.0f + exp(-gv)) * uv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <int F>
kernel void moe_down_sg(device const uchar* W [[buffer(0)]], device const float* h [[buffer(1)]],
                        device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                        constant MoeArgs& a [[buffer(4)]], device const float* hs16 [[buffer(5)]],
                        device const uint* smap [[buffer(6)]], device const uchar* W1 [[buffer(7)]],
                        device const uchar* W2 [[buffer(8)]], device const uchar* W3 [[buffer(9)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT;
    constexpr int NTH = 128;
    constexpr int BSTRIDE = 32;
    threadgroup uint tab[fmt<F>::TAB];
    load_tab<F>(tab, tid, NTH);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int g = plan[P_HOT_G + int(tg.y)];
    const ulong ex = (ulong)plan[P_GEXP + g];
    const int c = plan[P_GSTART + g], ne = plan[P_GSTART + g + 1] - c;
    device const uchar* E = (kArena ? arena_slot(smap[ex], W, W1, W2, W3) : W + ex * a.d_stride) + a.down_off;
    const int row0_tg = int(tg.x) * 32;

    threadgroup float xb[4][8 * BSTRIDE];
    threadgroup float xsum_tg[2][BSTRIDE];
    threadgroup float wa[4][4][64];
    threadgroup float4 wsc[4][8];

    const uint rg = sg;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) + ((lane >> 1) & 3);
    const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
    const uint U = a.n_ff / uint(UNIT);
    const uint s16n = a.n_ff / 16u;
    const uchar rev2[4] = {0, 2, 1, 3};

    for (int e0 = 0; e0 < ne; e0 += 32) {
        const int nt = min(32, ne - e0);
        const int ntb = (nt + 7) / 8;
        for (uint i = tid; i < 4u * 8u * BSTRIDE; i += NTH) xb[i / (8u * BSTRIDE)][i % (8u * BSTRIDE)] = 0.0f;
        for (uint i = tid; i < 2u * BSTRIDE; i += NTH) xsum_tg[i / BSTRIDE][i % BSTRIDE] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v[8];
        float stk[2][8];

        for (int k = 0; k < 4; ++k) {
            const uint li = rev2[k];
            float leaf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint u = li; u < U; u += 4u) {
                if (tid < 32u) {
                    float q[UNIT];
                    float4 sc;
                    Dec<F>::run(E + ulong(row0_tg + int(tid)) * a.d_row, int(u), q, sc, tab);
                    const uint wrg = tid >> 3, wlr = tid & 7;
                    wsc[wrg][wlr] = sc;
                    for (int j = 0; j < 8; ++j) {
                        wa[wrg][0][wlr * 8 + j] = q[2 * j];
                        wa[wrg][1][wlr * 8 + j] = q[2 * j + 1];
                        wa[wrg][2][wlr * 8 + j] = q[16 + 2 * j];
                        wa[wrg][3][wlr * 8 + j] = q[17 + 2 * j];
                    }
                } else if (int(tid) < 32 + nt) {
                    const uint xt = tid - 32u;
                    const int ent = c + e0 + int(xt);
                    float xs[UNIT], xsum[2];
                    X<F>::load(h + ulong(ent) * a.n_ff, hs16 + ulong(ent) * s16n, int(u), xs, xsum);
                    xsum_tg[0][xt] = xsum[0];
                    xsum_tg[1][xt] = xsum[1];
                    for (int j = 0; j < 8; ++j) {
                        xb[0][j * BSTRIDE + xt] = xs[2 * j];
                        xb[1][j * BSTRIDE + xt] = xs[2 * j + 1];
                        xb[2][j * BSTRIDE + xt] = xs[16 + 2 * j];
                        xb[3][j * BSTRIDE + xt] = xs[17 + 2 * j];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 a0, a1, a2, a3;
                simdgroup_load(a0, &wa[rg][0][0], 8); simdgroup_load(a1, &wa[rg][1][0], 8);
                simdgroup_load(a2, &wa[rg][2][0], 8); simdgroup_load(a3, &wa[rg][3][0], 8);
                const float4 sc = wsc[rg][fm];
                for (int tb = 0; tb < ntb; ++tb) {
                    const uint t0 = uint(tb) * 8u;
                    simdgroup_float8x8 b0, b1, b2, b3, c0, c1, c2, c3;
                    simdgroup_load(b0, &xb[0][t0], BSTRIDE); simdgroup_load(b1, &xb[1][t0], BSTRIDE);
                    simdgroup_load(b2, &xb[2][t0], BSTRIDE); simdgroup_load(b3, &xb[3][t0], BSTRIDE);
                    simdgroup_multiply(c0, a0, b0); simdgroup_multiply(c1, a1, b1);
                    simdgroup_multiply(c2, a2, b2); simdgroup_multiply(c3, a3, b3);
                    const float2 e0v = *(thread const float2*)&c0;
                    const float2 o0v = *(thread const float2*)&c1;
                    const float2 e1v = *(thread const float2*)&c2;
                    const float2 o1v = *(thread const float2*)&c3;
                    const float2 xs0 = float2(xsum_tg[0][t0 + fn], xsum_tg[0][t0 + fn + 1]);
                    const float2 xs1 = float2(xsum_tg[1][t0 + fn], xsum_tg[1][t0 + fn + 1]);
                    const float2 dot = sc.x * (e0v + o0v) + sc.y * (e1v + o1v) - (sc.z * xs0 + sc.w * xs1);
                    leaf[2 * tb + 0] += dot.x;
                    leaf[2 * tb + 1] += dot.y;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            int lvl = 0, m = k;
            while (m & 1) {
                for (int e = 0; e < 8; ++e) leaf[e] = stk[lvl][e] + leaf[e];
                m >>= 1;
                ++lvl;
            }
            if (lvl < 2) {
                for (int e = 0; e < 8; ++e) stk[lvl][e] = leaf[e];
            } else {
                for (int e = 0; e < 8; ++e) out_v[e] = leaf[e];
            }
        }

        const int r = row0_tg + int(rg) * 8 + int(fm);
        for (int tb = 0; tb < ntb; ++tb) {
            const uint t0 = uint(tb) * 8u + fn;
            for (uint p = 0; p < 2u; ++p) {
                const int t = int(t0 + p);
                if (t < nt) {
                    const int ent = c + e0 + t;
                    ye[ent * int(a.n_embd) + r] = as_type<float>(plan[P_EW + ent]) * out_v[2 * tb + p];
                }
            }
        }
    }
}

#define GUC_(F) template [[host_name("moe_gu_cold_" #F)]] kernel decltype(moe_gu_cold<F>) moe_gu_cold<F>;
#define DNC_(F) template [[host_name("moe_down_cold_" #F)]] kernel decltype(moe_down_cold<F>) moe_down_cold<F>;
#define GUSG_(F) template [[host_name("moe_gu_sg_" #F)]] kernel decltype(moe_gu_sg<F>) moe_gu_sg<F>;
#define DNSG_(F) template [[host_name("moe_down_sg_" #F)]] kernel decltype(moe_down_sg<F>) moe_down_sg<F>;
#define GUC(F) GUC_(F)
#define DNC(F) DNC_(F)
#define GUSG(F) GUSG_(F)
#define DNSG(F) DNSG_(F)
GUC(T_IQ4_XS) GUC(T_Q4_K) GUC(T_Q3_K) GUC(T_Q2_K) GUC(T_Q5_K) GUC(T_Q6_K) GUC(T_Q8_0)
DNC(T_IQ4_XS) DNC(T_Q4_K) DNC(T_Q3_K) DNC(T_Q2_K) DNC(T_Q5_K) DNC(T_Q6_K) DNC(T_Q8_0)
GUSG(T_IQ4_XS) GUSG(T_Q4_K) GUSG(T_Q3_K) GUSG(T_Q2_K) GUSG(T_Q5_K) GUSG(T_Q6_K) GUSG(T_Q8_0)
DNSG(T_IQ4_XS) DNSG(T_Q4_K) DNSG(T_Q3_K) DNSG(T_Q2_K) DNSG(T_Q5_K) DNSG(T_Q6_K) DNSG(T_Q8_0)
#endif   // STRATA_KQP_METAL_ON
