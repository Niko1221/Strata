// engine/metal/src/hy4flash_gguf/msl/hy4_flash_gemv.metal - y[t][r] = W[r] . x[t] for a window of 1..8 tokens (the dense
// projections, the LM head, the per-head attention matrices), for the formats of hy4_flash_quant.metal.
//
// Shape of a threadgroup: SG simdgroups; KS of them split the row's units (KS = 1: no split), the other SG/KS cover
// different rows.  In a simdgroup, LPR lanes share a row and 32/LPR rows run side by side; each lane holds NR rows.
// The weights of a unit are decoded once and applied to every token.  Partial sums of a K split are added in a
// fixed order (deterministic).  The same structure as the shared gemv.metal, which this engine no longer compiles.

struct GemvArgs {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint row_bytes;
    uint x_stride;   // floats between tokens' x rows
    uint y_stride;   // floats between tokens' y rows
};

constant int NTOK [[function_constant(0)]];   // tokens of the window (1..8): the token loops are specialised
// a bench probe (function constant 9): 1 = tokens past the first reuse token 0's x (no load; wrong values),
// 2 = tokens past the first skip the combine (wrong values), 3 = rows outer, tokens inner
constant int GEMV_PROBE [[function_constant(9)]];
constant int gemv_probe = is_function_constant_defined(GEMV_PROBE) ? GEMV_PROBE : 0;
// Per-head weights in ONE dispatch (hy4-flash's attn_k_b / attn_v_b; function constants 10 / 11 / 12): grid.y is the head,
// and head h reads W + h * GEMV_HW bytes and x (and s16) + h * GEMV_HX floats, and writes y + h * GEMV_HY floats.
// Thread group (x, h) then runs exactly the instructions of thread group x of a separate dispatch whose buffers were
// bound at those offsets - the same row0, the same clamp to n_out, the same unit sequence, lane_sum tree and K-split
// merge - so the output is bitwise that of the per-head dispatches; only the scheduling changes.  Undefined (every
// other pipeline): no offset is applied and the kernel is the one it was.  RAW-x formats only: s16 is offset like x,
// which is right only because those formats never read it (the host enforces this).
constant uint GEMV_HW [[function_constant(10)]];
constant uint GEMV_HX [[function_constant(11)]];
constant uint GEMV_HY [[function_constant(12)]];
constant bool gemv_heads = is_function_constant_defined(GEMV_HW) && is_function_constant_defined(GEMV_HX) &&
                           is_function_constant_defined(GEMV_HY);

template <int F, int LPR, int NR, int SG, int KS>
kernel void gemv(device const uchar* W [[buffer(0)]], device const float* xp [[buffer(1)]],
                 device const float* s16 [[buffer(2)]], device float* y [[buffer(3)]], constant GemvArgs& a [[buffer(4)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                 ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int UNIT = fmt<F>::UNIT, RS = SG / KS, RG = 32 / LPR;
    if (gemv_heads) {
        W += ulong(tg.y) * GEMV_HW;
        xp += ulong(tg.y) * GEMV_HX;
        s16 += ulong(tg.y) * GEMV_HX;
        y += ulong(tg.y) * GEMV_HY;
    }
    threadgroup uint tab[fmt<F>::TAB];
    threadgroup float red[KS > 1 ? KS * RS * RG * NR * 8 : 1];
    if (fmt<F>::TAB > 1) {
        load_tab<F>(tab, tid, SG * 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int ks = sg / RS, rs = sg % RS;
    const int li = lane % LPR;
    const int lrow0 = (rs * RG + lane / LPR) * NR;
    const int row0 = int(tg.x) * RS * RG * NR + lrow0;
    const int U = int(a.n_in) / UNIT;
    const int u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    float acc[NR][8];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) acc[r][t] = 0.0f;
    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = W + (ulong)min(row0 + r, int(a.n_out) - 1) * a.row_bytes;
    const int s16n = int(a.n_in) / 16;
    if (gemv_probe == 3) {
        // rows outer, tokens inner: one row's decoded unit in registers at a time (x re-read per row from L1)
        for (int u = u0 + li; u < u1; u += LPR)
            for (int r = 0; r < NR; ++r) {
                float q[UNIT];
                float4 sc;
                Dec<F>::run(rp[r], u, q, sc, tab);
                for (int t = 0; t < NTOK; ++t) {
                    float xs[UNIT], xsum[2];
                    X<F>::load(xp + t * int(a.x_stride), s16 + t * s16n, u, xs, xsum);
                    acc[r][t] += unit_combine<UNIT>(q, sc, xs, xsum);
                }
            }
    } else
    for (int u = u0 + li; u < u1; u += LPR) {
        float q[NR][UNIT];
        float4 sc[NR];
        for (int r = 0; r < NR; ++r) Dec<F>::run(rp[r], u, q[r], sc[r], tab);
        float xs[UNIT], xsum[2];
        for (int t = 0; t < NTOK; ++t) {
            if (gemv_probe != 1 || t == 0) X<F>::load(xp + t * int(a.x_stride), s16 + t * s16n, u, xs, xsum);
            if (gemv_probe != 2 || t == 0)
                for (int r = 0; r < NR; ++r) acc[r][t] += unit_combine<UNIT>(q[r], sc[r], xs, xsum);
        }
    }
    constexpr int RPT = RS * RG * NR;
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) {
            const float v = lane_sum<LPR>(acc[r][t]);
            if (KS == 1) {
                if (li == 0 && row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
            } else if (li == 0) {
                red[(ks * RPT + lrow0 + r) * 8 + t] = v;
            }
        }
    if (KS > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0 && li == 0)
            for (int r = 0; r < NR; ++r)
                for (int t = 0; t < NTOK; ++t) {
                    float v = 0.0f;
                    for (int k = 0; k < KS; ++k) v += red[(k * RPT + lrow0 + r) * 8 + t];
                    if (row0 + r < int(a.n_out)) y[t * int(a.y_stride) + row0 + r] = v;
                }
    }
}

#define GV(F, L, R, S, K) template [[host_name("gemv_" #F "_" #L "_" #R "_" #S "_" #K)]] kernel decltype(gemv<F, L, R, S, K>) gemv<F, L, R, S, K>;
#define GV_SET(F) GV(F, 32, 1, 4, 1) GV(F, 32, 2, 4, 1) GV(F, 16, 1, 4, 1) GV(F, 16, 2, 4, 1) GV(F, 8, 1, 4, 1) \
                  GV(F, 8, 2, 4, 1) GV(F, 4, 2, 4, 1) GV(F, 4, 1, 4, 1) GV(F, 32, 1, 4, 4) GV(F, 32, 2, 4, 2) \
                  GV(F, 32, 1, 8, 8) GV(F, 16, 1, 8, 4) GV(F, 32, 1, 8, 2) GV(F, 32, 2, 8, 2) GV(F, 8, 1, 8, 1) \
                  GV(F, 1, 1, 4, 1) GV(F, 1, 2, 4, 1) GV(F, 2, 1, 4, 1) GV(F, 2, 2, 4, 1) GV(F, 1, 1, 2, 1) GV(F, 4, 4, 4, 1)
// The formats the engine runs through the dense GEMV: Q8_0 (attention projections, token_embd), F32 and BF16 (hc_fn, the
// output head); the K-quants and IQ2_XXS are here for the format tests (tests/hy4_quant_gpu_test.cpp), which run every format
// through this kernel on the golden vectors.
GV_SET(T_F32) GV_SET(T_F16) GV_SET(T_BF16) GV_SET(T_Q8_0)
GV_SET(T_Q1_0) GV_SET(T_Q2_K) GV_SET(T_Q3_K) GV_SET(T_Q4_K) GV_SET(T_Q5_K) GV_SET(T_Q6_K)
GV_SET(T_IQ2_XXS) GV_SET(T_IQ2_XS) GV_SET(T_IQ2_S) GV_SET(T_IQ3_XXS) GV_SET(T_IQ3_S) GV_SET(T_IQ4_NL) GV_SET(T_IQ4_XS)
