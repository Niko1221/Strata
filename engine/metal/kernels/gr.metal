// metal/kernels/gr.metal - the hyper-connection (gated residual) read for a window of tokens, with the previous
// sublayer's write folded in.  The math is fused_gr.hpp's (native contract: FP32 activations, BF16 weights):
//
//   gr_norm  R'[c] = R[c] + bo * 2 sigmoid(inj_prev[c] / hc)       (when apply; written back in place)
//            xn[c] = R'[c] * w_norm[c] * rsqrt(mean(R'[c]^2) + eps)
//   gr_down  lo[k] = silu((w_down[k] . xn) / hc)   k < hc_lr;   inject[c] = w_inject[c] . xn
//   gr_up    mixed[d] = mean_c xn[c][d] * sigmoid(w_up[c n + d] . lo), written as prepared activations (xprep's
//            planes and per-16 sums) for the GEMVs that read it
//
// Shapes: n_embd 2560, hc 4, hc_lr 320.  Per token t: R[t] (hc * n), bo[t] (n), inj_prev[t] (hc), xn[t] (hc * n),
// lo[t] (hc_lr), inject[t] (hc), XP planes of n_tok rows.

constant int GR_NTOK [[function_constant(1)]];
// GEO_NJ: n_embd / 256, the elements per thread of one stream's row in gr_norm2 (Flash-Next 10); GEO_GRU_NU: the units of one up row a lane of
// the prefetching gr_up holds, ceil(hc_lr / 32 / 4) (Flash-Next 3).  The host prelude (engine/geo.h) defines them for another shape.
#ifdef GEO_NJ
#define GR_NJ GEO_NJ
#else
#define GR_NJ 10
#endif
#ifdef GEO_GRU_NU
#define GR_NU GEO_GRU_NU
#else
#define GR_NU 3
#endif

struct GrArgs {
    uint n_embd;
    uint hc;
    uint hc_lr;
    uint n_tok;
    uint apply;
    float eps;
};

// one threadgroup per (stream c, token t), 256 threads
kernel void gr_norm(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                    device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                    device float* xn [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    float ss = 0.0f;
    for (uint d = tid; d < n; d += 256) {
        float v = r[d];
        if (a.apply) {
            v = fma(bo[t * n + d], g, v);
            r[d] = v;
        }
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    device float* o = xn + (t * a.hc + c) * n;
    device const float* w = w_norm + c * n;
    for (uint d = tid; d < n; d += 256) o[d] = r[d] * w[d] * rs;
}

// gr_norm with its loads batched: the same arithmetic, in the same order, as gr_norm (n_embd 2560: ten elements a thread).  gr_norm's
// loop stores R in place between the loads of the next elements, which the compiler cannot move past each other, so its ten
// iterations were ten dependent memory latencies (plus ten more in the second loop); here R, bo and w_norm are all loaded
// first, then summed, reduced and stored.
kernel void gr_norm2(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                     device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                     device float* xn [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NJ = GR_NJ;
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    device const float* b = bo + t * n;
    device const float* w = w_norm + c * n;
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    if (n == 2048u) {
        device float4* r4 = (device float4*)r;
        device const float4* b4 = (device const float4*)b;
        device const float4* w4 = (device const float4*)w;
        device float4* o4 = (device float4*)(xn + (t * a.hc + c) * n);
        float4 v0 = r4[tid], v1 = r4[tid + 256u];
        const float4 w0 = w4[tid], w1 = w4[tid + 256u];
        if (a.apply) {
            v0 = fma(b4[tid], float4(g), v0);
            v1 = fma(b4[tid + 256u], float4(g), v1);
            r4[tid] = v0;
            r4[tid + 256u] = v1;
        }
        const float4 s4 = fma(v1, v1, v0 * v0);
        float ss = simd_sum((s4.x + s4.y) + (s4.z + s4.w));
        if (lane == 0) part[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[i];
        const float rs = rsqrt(tot * (1.0f / 2048.0f) + a.eps);
        o4[tid] = v0 * w0 * rs;
        o4[tid + 256u] = v1 * w1 * rs;
        return;
    }
    float rv[NJ], wv[NJ], bv[NJ];
    for (int j = 0; j < NJ; ++j) rv[j] = r[tid + 256 * j];
    if (a.apply)
        for (int j = 0; j < NJ; ++j) bv[j] = b[tid + 256 * j];
    for (int j = 0; j < NJ; ++j) wv[j] = w[tid + 256 * j];
    float ss = 0.0f;
    for (int j = 0; j < NJ; ++j) {
        float v = rv[j];
        if (a.apply) {
            v = fma(bv[j], g, v);
            rv[j] = v;
        }
        ss = fma(v, v, ss);
    }
    if (a.apply)
        for (int j = 0; j < NJ; ++j) r[tid + 256 * j] = rv[j];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    device float* o = xn + (t * a.hc + c) * n;
    for (int j = 0; j < NJ; ++j) o[tid + 256 * j] = rv[j] * wv[j] * rs;
}

// rows: 0 .. hc_lr - 1 = w_down, hc_lr .. hc_lr + hc - 1 = w_inject (both bf16 rows of hc * n_embd).
// SG simdgroups split the row's units KS ways; LPR = 32 (a simdgroup per row); RS = SG / KS rows per threadgroup.
// one row's K-split partial over xn (units of format F)
template <int F>
static inline void grd_acc(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                           thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + lane; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// the same sums with the loads of two units in flight (units u and u + 32 decoded before either is combined): the lane order and the
// per-token addition order are grd_acc's (A then B), so every bit is the same; only the memory latencies overlap.  A lane has 1-2 units here.
template <int F>
static inline void grd_acc_p(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                             thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    int u = u0 + lane;
    for (; u + 32 < u1; u += 64) {
        float qa[UNIT], qb[UNIT];
        float4 sa, sb;
        Dec<F>::run(w, u, qa, sa, notab);
        Dec<F>::run(w, u + 32, qb, sb, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xa[UNIT], xb[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xa + k);
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * (u + 32) + k, xb + k);
            acc[t] += unit_combine<UNIT>(qa, sa, xa, xsum);
            acc[t] += unit_combine<UNIT>(qb, sb, xb, xsum);
        }
    }
    for (; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// FI: the inject rows' format (the Unsloth files: Q8_0 down, F32 inject); FI = F is the original kernel
template <int SG, int KS, int F, int FI, int PF = 0>
kernel void gr_down_f(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                    device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                    device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    threadgroup float red[KS * RS * 8];
    threadgroup uint notab[1];
    const int ks = sg / RS, rs = sg % RS;
    const int row = int(tg.x) * RS + rs;
    const int nrows = int(a.hc_lr + a.hc);
    const int rr = min(row, nrows - 1);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / fmt<F>::QK * fmt<F>::BB), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (PF) {
        if (rr < int(a.hc_lr)) grd_acc_p<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
        else grd_acc_p<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    } else {
        if (rr < int(a.hc_lr)) grd_acc<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
        else grd_acc<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = simd_sum(acc[t]);
        if (lane == 0) red[(ks * RS + rs) * 8 + t] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && lane < GR_NTOK && row < nrows) {
        const int t = lane;
        float v = 0.0f;
        for (int k = 0; k < KS; ++k) v += red[(k * RS + rs) * 8 + t];
        if (row < int(a.hc_lr)) {
            const float z = v / float(a.hc);
            lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
        } else {
            inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
        }
    }
}

// A threadgroup owns 16 consecutive d for all hc = 4 streams: 8 simdgroups, simdgroup s -> stream s / 2 and
// d0 + 8 (s % 2) .. + 8; LPR = 4 lanes per row (320 = 20 units of 16, 5 per lane).
// XP: [4 kinds][n_tok][n] then S16 [n_tok][n / 16] (units.metal's xprep layout).
template <int F, int PF = 0>
kernel void gr_up_f(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                  device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                  constant GrArgs& a [[buffer(4)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    threadgroup uint notab[1];
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    const int d = int(tg.x) * 16 + dl;
    constexpr int UNIT = fmt<F>::UNIT;
    device const uchar* w = w_up + ulong(c * n + d) * (a.hc_lr / fmt<F>::QK * fmt<F>::BB);
    const int U = int(a.hc_lr) / UNIT;
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (PF) {
        // up to three units (U = 10 over 4 lanes) decoded before the first is combined; the per-token order is u = li, li + 4, li + 8
        constexpr int NU = GR_NU;
        float q[NU][UNIT];
        float4 sc[NU];
        for (int j = 0; j < NU; ++j)
            if (li + 4 * j < U) Dec<F>::run(w, li + 4 * j, q[j], sc[j], notab);
        for (int t = 0; t < GR_NTOK; ++t)
            for (int j = 0; j < NU; ++j)
                if (li + 4 * j < U) {
                    float xs[UNIT], xsum[2] = {0.0f, 0.0f};
                    for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * (li + 4 * j) + k, xs + k);
                    acc[t] += unit_combine<UNIT>(q[j], sc[j], xs, xsum);
                }
    } else
    for (int u = li; u < U; u += 4) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = lane_sum<4>(acc[t]);
        if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 16 threads per token: thread j -> d0 + j
    const int t = tid / 16, j = tid & 15;
    if (t < GR_NTOK) {
        const int dd = int(tg.x) * 16 + j;
        const int hc = int(a.hc);
        float m = 0.0f;
        for (int cc = 0; cc < hc; ++cc) m = fma(xn[(t * hc + cc) * n + dd], gate[t][cc][j], m);
        m = m / float(hc);
        const uint plane = a.n_tok * uint(n);
        device float* raw = xp + t * n + dd;
        const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                              0.00006103515625f};
        const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
        raw[0] = m;
        raw[plane] = m * q2s[j & 7];
        raw[2 * plane] = m * p4s[j & 3];
        raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        if (xh16) put_x16(xp, plane, t * n + dd, j, m);
        msum[t][j] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < GR_NTOK && j == 0) {
        // the per-16 sum in xprep's order (even and odd partial sums, then added)
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
        xp[4 * a.n_tok * uint(n) + t * (n / 16) + tg.x] = s0 + s1;
    }
}

#define GRD(S, K) template [[host_name("gr_down_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_BF16, T_BF16>) gr_down_f<S, K, T_BF16, T_BF16>; \
    template [[host_name("gr_down_bf16f_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_BF16, T_F32>) gr_down_f<S, K, T_BF16, T_F32>; \
    template [[host_name("gr_down_q8_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_Q8_0, T_Q8_0>) gr_down_f<S, K, T_Q8_0, T_Q8_0>; \
    template [[host_name("gr_down_q8f_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_Q8_0, T_F32>) gr_down_f<S, K, T_Q8_0, T_F32>;
GRD(8, 8) GRD(8, 4) GRD(4, 4) GRD(4, 2) GRD(16, 16) GRD(16, 8)
template [[host_name("gr_up")]] kernel decltype(gr_up_f<T_BF16>) gr_up_f<T_BF16>;
template [[host_name("gr_up_q8")]] kernel decltype(gr_up_f<T_Q8_0>) gr_up_f<T_Q8_0>;
// the prefetching variants (the engine's default; STRATA_METAL_HCLD=0 keeps the originals above)
template [[host_name("gr_downp_q8_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q8_0, T_Q8_0, 1>) gr_down_f<8, 8, T_Q8_0, T_Q8_0, 1>;
template [[host_name("gr_downp_q8f_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q8_0, T_F32, 1>) gr_down_f<8, 8, T_Q8_0, T_F32, 1>;
template [[host_name("gr_downp_bf16f_8_8")]] kernel decltype(gr_down_f<8, 8, T_BF16, T_F32, 1>) gr_down_f<8, 8, T_BF16, T_F32, 1>;
template [[host_name("gr_upp_q8")]] kernel decltype(gr_up_f<T_Q8_0, 1>) gr_up_f<T_Q8_0, 1>;
#ifdef STRATA_KQP_METAL_ON
// Wide-window (>8 tokens) HC read kernels for STRATA_KQP_METAL=1 parallel batching (ntok = 9..16).
// Process tokens in chunks of 8 using the exact same [8] accumulators and threadgroup memory as stock gr_down_f / gr_up_f
// (zero register spill, zero extra threadgroup memory, bitwise identical per token).
template <int F>
static inline void grd_acc_w(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                             int nt, thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + lane; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < nt; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

template <int SG, int KS, int F, int FI>
kernel void gr_downw_f(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                       device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                       device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    threadgroup float red[KS * RS * 16];
    threadgroup uint notab[1];
    const int ks = sg / RS, rs = sg % RS;
    const int row = int(tg.x) * RS + rs;
    const int nrows = int(a.hc_lr + a.hc);
    const int rr = min(row, nrows - 1);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / fmt<F>::QK * fmt<F>::BB), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    for (int t0 = 0; t0 < GR_NTOK; t0 += 16) {
        const int nt = min(16, GR_NTOK - t0);
        float acc[16];
        for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
        device const float* x0 = xn + ulong(t0) * nin;
        if (rr < int(a.hc_lr)) grd_acc_w<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, x0, nt, acc, notab);
        else grd_acc_w<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, x0, nt, acc, notab);
        for (int t = 0; t < nt; ++t) {
            const float v = simd_sum(acc[t]);
            if (lane == 0) red[(ks * RS + rs) * 16 + t] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0 && lane < nt && row < nrows) {
            const int t = lane;
            float v = 0.0f;
            for (int k = 0; k < KS; ++k) v += red[(k * RS + rs) * 16 + t];
            if (row < int(a.hc_lr)) {
                const float z = v / float(a.hc);
                lo[(t0 + t) * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
            } else {
                inject[(t0 + t) * int(a.hc) + row - int(a.hc_lr)] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <int F>
kernel void gr_upw_f(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                     device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                     constant GrArgs& a [[buffer(4)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate[16][4][16];
    threadgroup float msum[16][16];
    threadgroup uint notab[1];
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    const int d = int(tg.x) * 16 + dl;
    constexpr int UNIT = fmt<F>::UNIT;
    device const uchar* w = w_up + ulong(c * n + d) * (a.hc_lr / fmt<F>::QK * fmt<F>::BB);
    const int U = int(a.hc_lr) / UNIT;
    for (int t0 = 0; t0 < GR_NTOK; t0 += 16) {
        const int nt = min(16, GR_NTOK - t0);
        float acc[16];
        for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
        for (int u = li; u < U; u += 4) {
            float q[UNIT];
            float4 sc;
            Dec<F>::run(w, u, q, sc, notab);
            for (int t = 0; t < nt; ++t) {
                float xs[UNIT], xsum[2] = {0.0f, 0.0f};
                for (int k = 0; k < UNIT; k += 16) load16(lo + (t0 + t) * int(a.hc_lr) + UNIT * u + k, xs + k);
                acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
            }
        }
        for (int t = 0; t < nt; ++t) {
            const float v = lane_sum<4>(acc[t]);
            if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int t = tid / 16, j = tid & 15;
        if (t < nt) {
            const int ta = t0 + t;
            const int dd = int(tg.x) * 16 + j;
            const int hc = int(a.hc);
            float m = 0.0f;
            for (int cc = 0; cc < hc; ++cc) m = fma(xn[(ta * hc + cc) * n + dd], gate[t][cc][j], m);
            m = m / float(hc);
            const uint plane = a.n_tok * uint(n);
            device float* raw = xp + ta * n + dd;
            const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                                  0.00006103515625f};
            const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
            raw[0] = m;
            raw[plane] = m * q2s[j & 7];
            raw[2 * plane] = m * p4s[j & 3];
            raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
            if (xh16) put_x16(xp, plane, ta * n + dd, j, m);
            msum[t][j] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < nt && j == 0) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
            xp[4 * a.n_tok * uint(n) + (t0 + t) * (n / 16) + tg.x] = s0 + s1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template [[host_name("gr_downw_8_8")]] kernel decltype(gr_downw_f<8, 8, T_BF16, T_BF16>) gr_downw_f<8, 8, T_BF16, T_BF16>;
template [[host_name("gr_downw_bf16f_8_8")]] kernel decltype(gr_downw_f<8, 8, T_BF16, T_F32>) gr_downw_f<8, 8, T_BF16, T_F32>;
template [[host_name("gr_downw_q8_8_8")]] kernel decltype(gr_downw_f<8, 8, T_Q8_0, T_Q8_0>) gr_downw_f<8, 8, T_Q8_0, T_Q8_0>;
template [[host_name("gr_downw_q8f_8_8")]] kernel decltype(gr_downw_f<8, 8, T_Q8_0, T_F32>) gr_downw_f<8, 8, T_Q8_0, T_F32>;
template [[host_name("gr_upw")]] kernel decltype(gr_upw_f<T_BF16>) gr_upw_f<T_BF16>;
template [[host_name("gr_upw_q8")]] kernel decltype(gr_upw_f<T_Q8_0>) gr_upw_f<T_Q8_0>;

// ---- STRATA_KQP_METAL=1: 0.000000-ULP simdgroup_float8x8 HC down & up kernels (T=8..64) ----------------------------
// gr_down_sg_q8: BM=8 rows/TG, grid.y=(GR_NTOK+15)/16 token-quarters (164 TGs on 40 cores!), SG=4 simdgroups splitting
// KS=8 independently (ZERO threadgroup_barriers in the K-loop, only simdgroup_barrier!).
// Matches gr_down_q8_8_8 bit-for-bit (0-ULP).
kernel void gr_down_sg_q8(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                          device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                          device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int BSTRIDE = 16;
    const uint nrows = a.hc_lr + a.hc;
    const uint nin = a.hc * a.n_embd;
    const uint rb = (nin / 32u) * 34u;
    const uint U = nin / 32u;
    const uint row_base = tg.x * 8u;
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(GR_NTOK)) return;
    const uint nt_q = min(16u, uint(GR_NTOK) - t_base);
    const int ntb = int((nt_q + 7u) / 8u);

    threadgroup float xb[4][4][8 * BSTRIDE];
    threadgroup float wa[4][4][64];
    threadgroup float wsc[4][8];
    threadgroup float ks_red[8][8][16];

    // Each simdgroup initializes its own xb slice once (for nt_q < 16 padding)
    for (uint i = lane; i < 4u * 8u * BSTRIDE; i += 32u) {
        xb[sg][i / (8u * BSTRIDE)][i % (8u * BSTRIDE)] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint qid = lane >> 2;
    const uint fm = (qid & 4) + ((lane >> 1) & 3);
    const uint fn = (qid & 2) * 2 + (lane & 1) * 2;

    float stk[5][4];

    for (uint sub_k = 0; sub_k < 2u; ++sub_k) {
        const uint ks = uint(sg) * 2u + sub_k;
        const uint u0 = ks * U / 8u;
        const uint u1 = (ks + 1u) * U / 8u;
        float ks_v[4] = {0, 0, 0, 0};

        for (int k = 0; k < 32; ++k) {
            float leaf[4] = {0, 0, 0, 0};
            for (uint u = u0 + uint(k); u < u1; u += 32u) {
                // All 32 lanes of this simdgroup load X: 16 tokens x 2 halves (16 floats/lane)
                {
                    const uint xt = lane >> 1;      // 0..15
                    const uint hi = lane & 1;       // 0 (0..15) or 1 (16..31)
                    if (xt < nt_q) {
                        device const float4* xp4 = (device const float4*)(xn + ulong(t_base + xt) * nin + u * 32u + hi * 16u);
                        const uint se = hi * 2, so = hi * 2 + 1;
                        const float4 v0 = xp4[0], v1 = xp4[1], v2 = xp4[2], v3 = xp4[3];
                        xb[sg][se][0 * BSTRIDE + xt] = v0.x; xb[sg][so][0 * BSTRIDE + xt] = v0.y;
                        xb[sg][se][1 * BSTRIDE + xt] = v0.z; xb[sg][so][1 * BSTRIDE + xt] = v0.w;
                        xb[sg][se][2 * BSTRIDE + xt] = v1.x; xb[sg][so][2 * BSTRIDE + xt] = v1.y;
                        xb[sg][se][3 * BSTRIDE + xt] = v1.z; xb[sg][so][3 * BSTRIDE + xt] = v1.w;
                        xb[sg][se][4 * BSTRIDE + xt] = v2.x; xb[sg][so][4 * BSTRIDE + xt] = v2.y;
                        xb[sg][se][5 * BSTRIDE + xt] = v2.z; xb[sg][so][5 * BSTRIDE + xt] = v2.w;
                        xb[sg][se][6 * BSTRIDE + xt] = v3.x; xb[sg][so][6 * BSTRIDE + xt] = v3.y;
                        xb[sg][se][7 * BSTRIDE + xt] = v3.z; xb[sg][so][7 * BSTRIDE + xt] = v3.w;
                    }
                }
                // All 32 lanes of this simdgroup decode 8 rows x 4 chunks (8 bytes/lane)
                {
                    const uint wr = lane >> 2;      // 0..7
                    const uint wc = lane & 3;       // 0..3 -> 8 bytes
                    const uint grow = min(row_base + wr, nrows - 1u);
                    device const uchar* rptr = (grow < a.hc_lr) ? (w_down + ulong(grow) * rb)
                                                                : (w_inject + ulong(grow - a.hc_lr) * rb);
                    device const uchar* b = rptr + u * 34u;
                    if (wc == 0) wsc[sg][wr] = rdh(b);
                    device const char* qs = (device const char*)(b + 2 + wc * 8);
                    const uint whi = wc >> 1, wlo = (wc & 1) * 4;
                    const uint wse = whi * 2, wso = whi * 2 + 1;
                    wa[sg][wse][wr * 8 + wlo + 0] = float(qs[0]); wa[sg][wso][wr * 8 + wlo + 0] = float(qs[1]);
                    wa[sg][wse][wr * 8 + wlo + 1] = float(qs[2]); wa[sg][wso][wr * 8 + wlo + 1] = float(qs[3]);
                    wa[sg][wse][wr * 8 + wlo + 2] = float(qs[4]); wa[sg][wso][wr * 8 + wlo + 2] = float(qs[5]);
                    wa[sg][wse][wr * 8 + wlo + 3] = float(qs[6]); wa[sg][wso][wr * 8 + wlo + 3] = float(qs[7]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 a0, a1, a2, a3;
                simdgroup_load(a0, &wa[sg][0][0], 8);
                simdgroup_load(a1, &wa[sg][1][0], 8);
                simdgroup_load(a2, &wa[sg][2][0], 8);
                simdgroup_load(a3, &wa[sg][3][0], 8);
                const float d = wsc[sg][fm];

                for (int tb = 0; tb < ntb; ++tb) {
                    const uint t0 = uint(tb) * 8u;
                    simdgroup_float8x8 b0, b1, b2, b3, c0, c1, c2, c3;
                    simdgroup_load(b0, &xb[sg][0][t0], BSTRIDE);
                    simdgroup_load(b1, &xb[sg][1][t0], BSTRIDE);
                    simdgroup_load(b2, &xb[sg][2][t0], BSTRIDE);
                    simdgroup_load(b3, &xb[sg][3][t0], BSTRIDE);
                    simdgroup_multiply(c0, a0, b0);
                    simdgroup_multiply(c1, a1, b1);
                    simdgroup_multiply(c2, a2, b2);
                    simdgroup_multiply(c3, a3, b3);
                    const float2 e0 = *(thread const float2*)&c0;
                    const float2 o0 = *(thread const float2*)&c1;
                    const float2 e1 = *(thread const float2*)&c2;
                    const float2 o1 = *(thread const float2*)&c3;
                    const float2 dot = d * (e0 + o0) + d * (e1 + o1);
                    leaf[2 * tb + 0] += dot.x;
                    leaf[2 * tb + 1] += dot.y;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            int lvl = 0, m = k;
            while (m & 1) {
                for (int e = 0; e < 4; ++e) leaf[e] = stk[lvl][e] + leaf[e];
                m >>= 1;
                ++lvl;
            }
            if (lvl < 5) {
                for (int e = 0; e < 4; ++e) stk[lvl][e] = leaf[e];
            } else {
                for (int e = 0; e < 4; ++e) ks_v[e] = leaf[e];
            }
        }
        for (int tb = 0; tb < ntb; ++tb) {
            const uint tt = uint(tb) * 8u + fn;
            ks_red[ks][fm][tt]      = ks_v[2 * tb + 0];
            ks_red[ks][fm][tt + 1u] = ks_v[2 * tb + 1];
        }
    }

    // ONE single threadgroup barrier in the entire kernel!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rr = tid >> 4;    // 0..7
    const uint tt = tid & 15;    // 0..15
    const uint r = row_base + rr;
    if (r < nrows && tt < nt_q) {
        float v = 0.0f;
        for (int k = 0; k < 8; ++k) v += ks_red[k][rr][tt];
        const uint t = t_base + tt;
        if (r < a.hc_lr) {
            const float z = v / float(a.hc);
            lo[t * a.hc_lr + r] = z / (1.0f + exp(-z));
        } else {
            inject[t * a.hc + (r - a.hc_lr)] = v;
        }
    }
}

// gr_up_sg_q8: SG=8 (64 rows = 4 streams x 16 d), processes 32 tokens per pass using simdgroup_float8x8 (0-ULP vs gr_up_q8).
kernel void gr_up_sg_q8(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                        device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                        constant GrArgs& a [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int NTH = 256;
    constexpr int BSTRIDE = 32;
    const uint n = a.n_embd;
    const uint rb = (a.hc_lr / 32u) * 34u;
    const uint U = a.hc_lr / 32u;

    threadgroup float xb[4][8 * BSTRIDE];
    threadgroup float wa[8][4][64];
    threadgroup float wsc[8][8];
    threadgroup float gate[32][4][16];
    threadgroup float msum[16][16];

    const uint qid = lane >> 2;
    const uint fm = (qid & 4) + ((lane >> 1) & 3);
    const uint fn = (qid & 2) * 2 + (lane & 1) * 2;
    const uint rg = sg;
    const uint c_rg = rg >> 1;
    const uint dl_rg = (rg & 1) * 8u + fm;

    const uchar rev2[4] = {0, 2, 1, 3};

    for (int t0 = 0; t0 < GR_NTOK; t0 += 32) {
        const int nt = min(32, GR_NTOK - t0);
        const int ntb = (nt + 7) / 8;
        for (uint i = tid; i < 4u * 8u * BSTRIDE; i += NTH) xb[i / (8u * BSTRIDE)][i % (8u * BSTRIDE)] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float out_v[8];
        float stk[2][8];
        for (int k = 0; k < 4; ++k) {
            const uint li = rev2[k];
            float leaf[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (uint u = li; u < U; u += 4u) {
                for (uint it = tid; it < uint(nt) * 4u; it += NTH) {
                    const uint xt = it >> 2;
                    const uint xsub = it & 3;
                    device const float* xptr = lo + ulong(t0 + int(xt)) * a.hc_lr + u * 32u + xsub * 8u;
                    const uint hi = xsub >> 1, lo4 = (xsub & 1) * 4;
                    const uint se = hi * 2, so = hi * 2 + 1;
                    const float4 v0 = ((device const float4*)xptr)[0];
                    const float4 v1 = ((device const float4*)xptr)[1];
                    xb[se][(lo4 + 0) * BSTRIDE + xt] = v0.x; xb[so][(lo4 + 0) * BSTRIDE + xt] = v0.y;
                    xb[se][(lo4 + 1) * BSTRIDE + xt] = v0.z; xb[so][(lo4 + 1) * BSTRIDE + xt] = v0.w;
                    xb[se][(lo4 + 2) * BSTRIDE + xt] = v1.x; xb[so][(lo4 + 2) * BSTRIDE + xt] = v1.y;
                    xb[se][(lo4 + 3) * BSTRIDE + xt] = v1.z; xb[so][(lo4 + 3) * BSTRIDE + xt] = v1.w;
                }
                // Decode 64 rows across 256 threads (4 threads/row -> 8 bytes/thread)
                {
                    const uint wr = tid >> 2;        // 0..63
                    const uint wc = tid & 3;         // 0..3 -> 8 bytes
                    const uint wc_c = wr >> 4;       // stream 0..3
                    const uint wc_dl = wr & 15;      // 0..15
                    const uint d = tg.x * 16u + wc_dl;
                    device const uchar* b = w_up + ulong(wc_c * n + d) * rb + u * 34u;
                    const uint wrg = wr >> 3, wlr = wr & 7;
                    if (wc == 0) wsc[wrg][wlr] = rdh(b);
                    device const char* qs = (device const char*)(b + 2 + wc * 8);
                    const uint whi = wc >> 1, wlo = (wc & 1) * 4;
                    const uint wse = whi * 2, wso = whi * 2 + 1;
                    wa[wrg][wse][wlr * 8 + wlo + 0] = float(qs[0]); wa[wrg][wso][wlr * 8 + wlo + 0] = float(qs[1]);
                    wa[wrg][wse][wlr * 8 + wlo + 1] = float(qs[2]); wa[wrg][wso][wlr * 8 + wlo + 1] = float(qs[3]);
                    wa[wrg][wse][wlr * 8 + wlo + 2] = float(qs[4]); wa[wrg][wso][wlr * 8 + wlo + 2] = float(qs[5]);
                    wa[wrg][wse][wlr * 8 + wlo + 3] = float(qs[6]); wa[wrg][wso][wlr * 8 + wlo + 3] = float(qs[7]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 a0, a1, a2, a3;
                simdgroup_load(a0, &wa[rg][0][0], 8);
                simdgroup_load(a1, &wa[rg][1][0], 8);
                simdgroup_load(a2, &wa[rg][2][0], 8);
                simdgroup_load(a3, &wa[rg][3][0], 8);
                const float d = wsc[rg][fm];

                for (int tb = 0; tb < ntb; ++tb) {
                    const uint tb0 = uint(tb) * 8u;
                    simdgroup_float8x8 b0, b1, b2, b3, c0, c1, c2, c3;
                    simdgroup_load(b0, &xb[0][tb0], BSTRIDE);
                    simdgroup_load(b1, &xb[1][tb0], BSTRIDE);
                    simdgroup_load(b2, &xb[2][tb0], BSTRIDE);
                    simdgroup_load(b3, &xb[3][tb0], BSTRIDE);
                    simdgroup_multiply(c0, a0, b0);
                    simdgroup_multiply(c1, a1, b1);
                    simdgroup_multiply(c2, a2, b2);
                    simdgroup_multiply(c3, a3, b3);
                    const float2 e0 = *(thread const float2*)&c0;
                    const float2 o0 = *(thread const float2*)&c1;
                    const float2 e1 = *(thread const float2*)&c2;
                    const float2 o1 = *(thread const float2*)&c3;
                    const float2 dot = d * (e0 + o0) + d * (e1 + o1);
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

        for (int tb = 0; tb < ntb; ++tb) {
            const uint tt0 = uint(tb) * 8u + fn;
            if (int(tt0) < nt)      gate[tt0][c_rg][dl_rg]      = 1.0f / (1.0f + exp(-out_v[2 * tb + 0]));
            if (int(tt0 + 1u) < nt) gate[tt0 + 1u][c_rg][dl_rg] = 1.0f / (1.0f + exp(-out_v[2 * tb + 1]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int j = tid & 15;
        const int tl = tid / 16;   // 0..15
        for (int sub = 0; sub < nt; sub += 16) {
            const int t = sub + tl;
            if (t < nt) {
                const int ta = t0 + t;
                const int dd = int(tg.x) * 16 + j;
                const int hc = int(a.hc);
                float m = 0.0f;
                for (int cc = 0; cc < hc; ++cc) m = fma(xn[(ta * hc + cc) * int(n) + dd], gate[t][cc][j], m);
                m = m / float(hc);
                const uint plane = a.n_tok * n;
                device float* raw = xp + ta * int(n) + dd;
                const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                                      0.00006103515625f};
                const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
                raw[0] = m;
                raw[plane] = m * q2s[j & 7];
                raw[2 * plane] = m * p4s[j & 3];
                raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
                if (xh16) put_x16(xp, plane, ta * int(n) + dd, j, m);
                msum[tl][j] = m;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < nt && j == 0) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int kk = 0; kk < 16; kk += 2) { s0 += msum[tl][kk]; s1 += msum[tl][kk + 1]; }
                xp[4 * a.n_tok * n + (t0 + t) * (n / 16u) + tg.x] = s0 + s1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---- Zero-barrier in-place FP32 simdgroup_float8x8 HC down & up kernels (T = 1..64) -------------------------------
// gr_down_mma_q8: SG=8 simdgroups split U = nin/32 KS=8 ways over 1 tile of 8 rows with ZERO inner barriers and
// ZERO staging arrays! grid.x = ceil((hc_lr + hc) / 8), grid.y = ceil(GR_NTOK / 16), tg = 256.
template <int FI>
kernel void gr_down_mma_q8(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                           device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                           device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(GR_NTOK)) return;
    const uint nt_q = min(16u, uint(GR_NTOK) - t_base);
    const bool two_tb = (GR_NTOK > 8) && (nt_q > 8u);
    const uint nrows = a.hc_lr + a.hc;
    const uint nin = a.hc * a.n_embd;
    const uint nb = nin >> 5;
    const uint rb = nb * 34u;
    const uint rbi = (FI == T_F32) ? (nin * 4u) : rb;
    const uint row_base = tg.x * 8u;

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint grow = min(row_base + fm, nrows - 1u);
    const bool is_inj = grow >= a.hc_lr;
    const bool is_f32 = is_inj && (FI == T_F32);
    device const uchar* wrow = is_inj ? (w_inject + ulong(grow - a.hc_lr) * rbi) : (w_down + ulong(grow) * rb);

    const uint b0 = nb * uint(sg) / 8u;
    const uint b1 = nb * (uint(sg) + 1u) / 8u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const float* xp0 = xn + ulong(t_base) * nin;
    device const float* xp1 = xn + ulong(t_base + 8u) * nin;

    for (uint b = b0; b < b1; ++b) {
        simdgroup_float8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xp0 + b * 32u + 0u,  nin, ulong2(0, 0), true);
        simdgroup_load(B1, xp0 + b * 32u + 8u,  nin, ulong2(0, 0), true);
        simdgroup_load(B2, xp0 + b * 32u + 16u, nin, ulong2(0, 0), true);
        simdgroup_load(B3, xp0 + b * 32u + 24u, nin, ulong2(0, 0), true);
        simdgroup_float8x8 B4, B5, B6, B7;
        if (two_tb) {
            simdgroup_load(B4, xp1 + b * 32u + 0u,  nin, ulong2(0, 0), true);
            simdgroup_load(B5, xp1 + b * 32u + 8u,  nin, ulong2(0, 0), true);
            simdgroup_load(B6, xp1 + b * 32u + 16u, nin, ulong2(0, 0), true);
            simdgroup_load(B7, xp1 + b * 32u + 24u, nin, ulong2(0, 0), true);
        }
        simdgroup_float8x8 A0, A1, A2, A3;
        float d;
        if (is_f32) {
            device const float* fp = (device const float*)(wrow) + b * 32u;
            A0.thread_elements()[0] = fp[0u  + fn]; A0.thread_elements()[1] = fp[1u  + fn];
            A1.thread_elements()[0] = fp[8u  + fn]; A1.thread_elements()[1] = fp[9u  + fn];
            A2.thread_elements()[0] = fp[16u + fn]; A2.thread_elements()[1] = fp[17u + fn];
            A3.thread_elements()[0] = fp[24u + fn]; A3.thread_elements()[1] = fp[25u + fn];
            d = 1.0f;
        } else {
            device const uchar* blk = wrow + b * 34u;
            d = rdh(blk);
            const ushort u0 = *(device const ushort*)(blk + 2u  + fn);
            const ushort u1 = *(device const ushort*)(blk + 10u + fn);
            const ushort u2 = *(device const ushort*)(blk + 18u + fn);
            const ushort u3 = *(device const ushort*)(blk + 26u + fn);
            A0.thread_elements()[0] = float(as_type<char>(uchar(u0 & 0xFFu)));
            A0.thread_elements()[1] = float(as_type<char>(uchar(u0 >> 8)));
            A1.thread_elements()[0] = float(as_type<char>(uchar(u1 & 0xFFu)));
            A1.thread_elements()[1] = float(as_type<char>(uchar(u1 >> 8)));
            A2.thread_elements()[0] = float(as_type<char>(uchar(u2 & 0xFFu)));
            A2.thread_elements()[1] = float(as_type<char>(uchar(u2 >> 8)));
            A3.thread_elements()[0] = float(as_type<char>(uchar(u3 & 0xFFu)));
            A3.thread_elements()[1] = float(as_type<char>(uchar(u3 >> 8)));
        }
        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(C, A0, B0, C);
        simdgroup_multiply_accumulate(C, A1, B1, C);
        simdgroup_multiply_accumulate(C, A2, B2, C);
        simdgroup_multiply_accumulate(C, A3, B3, C);
        a0 = fma(d, C.thread_elements()[0], a0);
        a1 = fma(d, C.thread_elements()[1], a1);
        if (two_tb) {
            simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(C1, A0, B4, C1);
            simdgroup_multiply_accumulate(C1, A1, B5, C1);
            simdgroup_multiply_accumulate(C1, A2, B6, C1);
            simdgroup_multiply_accumulate(C1, A3, B7, C1);
            a2 = fma(d, C1.thread_elements()[0], a2);
            a3 = fma(d, C1.thread_elements()[1], a3);
        }
    }

    threadgroup float ks_red[8][8][16];
    ks_red[sg][fm][fn]      = a0;
    ks_red[sg][fm][fn + 1u] = a1;
    if (two_tb) {
        ks_red[sg][fm][8u + fn]      = a2;
        ks_red[sg][fm][8u + fn + 1u] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        const uint rr = tid >> 4;
        const uint tt = tid & 15u;
        const uint r = row_base + rr;
        if (r < nrows && tt < nt_q) {
            float v = 0.0f;
            for (int k = 0; k < 8; ++k) v += ks_red[k][rr][tt];
            const uint t = t_base + tt;
            if (r < a.hc_lr) {
                const float z = v / float(a.hc);
                lo[t * a.hc_lr + r] = z / (1.0f + exp(-z));
            } else {
                inject[t * a.hc + (r - a.hc_lr)] = v;
            }
        }
    }
}
template [[host_name("gr_down_mma_q8")]]  kernel decltype(gr_down_mma_q8<T_Q8_0>) gr_down_mma_q8<T_Q8_0>;
template [[host_name("gr_down_mma_q8f")]] kernel decltype(gr_down_mma_q8<T_F32>)  gr_down_mma_q8<T_F32>;

// gr_up_mma_q8: SG=8 (256 threads), each SG owns 1 of the 8 tiles (4 streams x 2 halves of 8 d).
// ZERO inner barriers in the K-loop, ZERO staging arrays, 100% FP32, T = 1..64!
kernel void gr_up_mma_q8(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                         device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                         constant GrArgs& a [[buffer(4)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint n = a.n_embd;
    const uint nb = a.hc_lr >> 5;
    const uint rb = nb * 34u;
    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint c_sg = uint(sg) >> 1;
    const uint dl_sg = (uint(sg) & 1u) * 8u + fm;
    const uint d_grow = tg.x * 16u + dl_sg;
    device const uchar* wrow = w_up + ulong(c_sg * n + d_grow) * rb;

    threadgroup float gate[16][4][16];
    threadgroup float msum[16][16];

    for (int t0 = 0; t0 < GR_NTOK; t0 += 16) {
        const uint nt = uint(min(16, GR_NTOK - t0));
        const bool two_tb = nt > 8u;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const float* lp0 = lo + ulong(t0) * a.hc_lr;
        device const float* lp1 = lo + ulong(t0 + 8) * a.hc_lr;
        for (uint b = 0; b < nb; ++b) {
            simdgroup_float8x8 B0, B1, B2, B3;
            simdgroup_load(B0, lp0 + b * 32u + 0u,  a.hc_lr, ulong2(0, 0), true);
            simdgroup_load(B1, lp0 + b * 32u + 8u,  a.hc_lr, ulong2(0, 0), true);
            simdgroup_load(B2, lp0 + b * 32u + 16u, a.hc_lr, ulong2(0, 0), true);
            simdgroup_load(B3, lp0 + b * 32u + 24u, a.hc_lr, ulong2(0, 0), true);
            device const uchar* blk = wrow + b * 34u;
            const float d = rdh(blk);
            const ushort u0 = *(device const ushort*)(blk + 2u  + fn);
            const ushort u1 = *(device const ushort*)(blk + 10u + fn);
            const ushort u2 = *(device const ushort*)(blk + 18u + fn);
            const ushort u3 = *(device const ushort*)(blk + 26u + fn);
            simdgroup_float8x8 A0, A1, A2, A3;
            A0.thread_elements()[0] = float(as_type<char>(uchar(u0 & 0xFFu)));
            A0.thread_elements()[1] = float(as_type<char>(uchar(u0 >> 8)));
            A1.thread_elements()[0] = float(as_type<char>(uchar(u1 & 0xFFu)));
            A1.thread_elements()[1] = float(as_type<char>(uchar(u1 >> 8)));
            A2.thread_elements()[0] = float(as_type<char>(uchar(u2 & 0xFFu)));
            A2.thread_elements()[1] = float(as_type<char>(uchar(u2 >> 8)));
            A3.thread_elements()[0] = float(as_type<char>(uchar(u3 & 0xFFu)));
            A3.thread_elements()[1] = float(as_type<char>(uchar(u3 >> 8)));
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(C, A0, B0, C);
            simdgroup_multiply_accumulate(C, A1, B1, C);
            simdgroup_multiply_accumulate(C, A2, B2, C);
            simdgroup_multiply_accumulate(C, A3, B3, C);
            a0 = fma(d, C.thread_elements()[0], a0);
            a1 = fma(d, C.thread_elements()[1], a1);
            if (two_tb) {
                simdgroup_float8x8 B4, B5, B6, B7;
                simdgroup_load(B4, lp1 + b * 32u + 0u,  a.hc_lr, ulong2(0, 0), true);
                simdgroup_load(B5, lp1 + b * 32u + 8u,  a.hc_lr, ulong2(0, 0), true);
                simdgroup_load(B6, lp1 + b * 32u + 16u, a.hc_lr, ulong2(0, 0), true);
                simdgroup_load(B7, lp1 + b * 32u + 24u, a.hc_lr, ulong2(0, 0), true);
                simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C1, A0, B4, C1);
                simdgroup_multiply_accumulate(C1, A1, B5, C1);
                simdgroup_multiply_accumulate(C1, A2, B6, C1);
                simdgroup_multiply_accumulate(C1, A3, B7, C1);
                a2 = fma(d, C1.thread_elements()[0], a2);
                a3 = fma(d, C1.thread_elements()[1], a3);
            }
        }
        if (fn < nt)      gate[fn][c_sg][dl_sg]      = 1.0f / (1.0f + exp(-a0));
        if (fn + 1u < nt) gate[fn + 1u][c_sg][dl_sg] = 1.0f / (1.0f + exp(-a1));
        if (two_tb) {
            if (8u + fn < nt)      gate[8u + fn][c_sg][dl_sg]      = 1.0f / (1.0f + exp(-a2));
            if (8u + fn + 1u < nt) gate[8u + fn + 1u][c_sg][dl_sg] = 1.0f / (1.0f + exp(-a3));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tl = uint(tid) >> 4;
        const uint j = uint(tid) & 15u;
        if (tl < nt) {
            const uint ta = uint(t0) + tl;
            const uint dd = tg.x * 16u + j;
            const uint hc = a.hc;
            float m = 0.0f;
            for (uint cc = 0; cc < hc; ++cc) m = fma(xn[(ta * hc + cc) * n + dd], gate[tl][cc][j], m);
            m = m / float(hc);
            const uint plane = a.n_tok * n;
            device float* raw = xp + ta * n + dd;
            const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                                  0.00006103515625f};
            const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
            raw[0] = m;
            raw[plane] = m * q2s[j & 7u];
            raw[2u * plane] = m * p4s[j & 3u];
            raw[3u * plane] = (j & 1u) ? m * 0.00390625f : m;
            if (xh16) put_x16(xp, plane, ta * n + dd, j, m);
            msum[tl][j] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tl < nt && j == 0u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int kk = 0; kk < 16; kk += 2) { s0 += msum[tl][kk]; s1 += msum[tl][kk + 1]; }
            xp[4u * a.n_tok * n + (uint(t0) + tl) * (n >> 4) + tg.x] = s0 + s1;
        }
        if (t0 + 16 < GR_NTOK) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- Fragment-order uint2 + half zero-barrier FP32 HC down & up kernels (peak UMA BW for T = 1..64) ----------------
kernel void gr_down_fq8(device const uint2* qw [[buffer(0)]], device const half* sc [[buffer(1)]],
                        device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                        device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint t_base = tg.y * 16u;
    if (t_base >= uint(GR_NTOK)) return;
    const uint nt_q = min(16u, uint(GR_NTOK) - t_base);
    const bool two_tb = (GR_NTOK > 8) && (nt_q > 8u);
    const uint nrows = a.hc_lr + a.hc;
    const uint nin = a.hc * a.n_embd;
    const uint nb = nin >> 5;
    const uint rt = tg.x;
    const uint row_base = rt * 8u;

    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;

    const uint b0 = nb * uint(sg) / 8u;
    const uint b1 = nb * (uint(sg) + 1u) / 8u;

    device const uint2* wp = qw + (ulong(rt) * nb) * 32u + lane;
    device const half*  sp = sc + (ulong(rt) * nb) * 8u + fm;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    device const float* xp0 = xn + ulong(t_base) * nin;
    device const float* xp1 = xn + ulong(t_base + 8u) * nin;

    uint2 wcur = (b0 < b1) ? wp[b0 * 32u] : uint2(0u, 0u);
    half  dcur = (b0 < b1) ? sp[b0 * 8u]  : half(0.0h);
    for (uint b = b0; b < b1; ++b) {
        const bool more = b + 1u < b1;
        const uint2 wn = more ? wp[(b + 1u) * 32u] : uint2(0u, 0u);
        const half  dn = more ? sp[(b + 1u) * 8u]  : half(0.0h);
        simdgroup_float8x8 B0, B1, B2, B3;
        simdgroup_load(B0, xp0 + b * 32u + 0u,  nin, ulong2(0, 0), true);
        simdgroup_load(B1, xp0 + b * 32u + 8u,  nin, ulong2(0, 0), true);
        simdgroup_load(B2, xp0 + b * 32u + 16u, nin, ulong2(0, 0), true);
        simdgroup_load(B3, xp0 + b * 32u + 24u, nin, ulong2(0, 0), true);
        simdgroup_float8x8 B4, B5, B6, B7;
        if (two_tb) {
            simdgroup_load(B4, xp1 + b * 32u + 0u,  nin, ulong2(0, 0), true);
            simdgroup_load(B5, xp1 + b * 32u + 8u,  nin, ulong2(0, 0), true);
            simdgroup_load(B6, xp1 + b * 32u + 16u, nin, ulong2(0, 0), true);
            simdgroup_load(B7, xp1 + b * 32u + 24u, nin, ulong2(0, 0), true);
        }
        const char4 c0 = as_type<char4>(wcur.x);
        const char4 c1 = as_type<char4>(wcur.y);
        simdgroup_float8x8 A0, A1, A2, A3;
        A0.thread_elements()[0] = float(c0.x); A0.thread_elements()[1] = float(c0.y);
        A1.thread_elements()[0] = float(c0.z); A1.thread_elements()[1] = float(c0.w);
        A2.thread_elements()[0] = float(c1.x); A2.thread_elements()[1] = float(c1.y);
        A3.thread_elements()[0] = float(c1.z); A3.thread_elements()[1] = float(c1.w);
        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(C, A0, B0, C);
        simdgroup_multiply_accumulate(C, A1, B1, C);
        simdgroup_multiply_accumulate(C, A2, B2, C);
        simdgroup_multiply_accumulate(C, A3, B3, C);
        const float d = float(dcur);
        a0 = fma(d, C.thread_elements()[0], a0);
        a1 = fma(d, C.thread_elements()[1], a1);
        if (two_tb) {
            simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(C1, A0, B4, C1);
            simdgroup_multiply_accumulate(C1, A1, B5, C1);
            simdgroup_multiply_accumulate(C1, A2, B6, C1);
            simdgroup_multiply_accumulate(C1, A3, B7, C1);
            a2 = fma(d, C1.thread_elements()[0], a2);
            a3 = fma(d, C1.thread_elements()[1], a3);
        }
        if (more) { wcur = wn; dcur = dn; }
    }

    threadgroup float ks_red[8][8][16];
    ks_red[sg][fm][fn]      = a0;
    ks_red[sg][fm][fn + 1u] = a1;
    if (two_tb) {
        ks_red[sg][fm][8u + fn]      = a2;
        ks_red[sg][fm][8u + fn + 1u] = a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        const uint rr = tid >> 4;
        const uint tt = tid & 15u;
        const uint r = row_base + rr;
        if (r < nrows && tt < nt_q) {
            float v = 0.0f;
            for (int k = 0; k < 8; ++k) v += ks_red[k][rr][tt];
            const uint t = t_base + tt;
            if (r < a.hc_lr) {
                const float z = v / float(a.hc);
                lo[t * a.hc_lr + r] = z / (1.0f + exp(-z));
            } else {
                inject[t * a.hc + (r - a.hc_lr)] = v;
            }
        }
    }
}

kernel void gr_up_fq8(device const uint2* qw [[buffer(0)]], device const half* sc [[buffer(1)]],
                      device const float* lo [[buffer(2)]], device const float* xn [[buffer(3)]],
                      device float* xp [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint n = a.n_embd;
    const uint nb = a.hc_lr >> 5;
    const uint qid = uint(lane) >> 2;
    const uint fm = (qid & 4u) + ((uint(lane) >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
    const uint c_sg = uint(sg) >> 1;
    const uint dl_sg = (uint(sg) & 1u) * 8u + fm;
    const uint rt = (c_sg * n + tg.x * 16u + (uint(sg) & 1u) * 8u) >> 3;
    device const uint2* wp = qw + (ulong(rt) * nb) * 32u + lane;
    device const half*  sp = sc + (ulong(rt) * nb) * 8u + fm;

    threadgroup float gate[16][4][16];
    threadgroup float msum[16][16];

    for (int t0 = 0; t0 < GR_NTOK; t0 += 16) {
        const uint nt = uint(min(16, GR_NTOK - t0));
        const bool two_tb = (GR_NTOK > 8) && (nt > 8u);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const float* lp0 = lo + ulong(t0) * a.hc_lr;
        device const float* lp1 = lo + ulong(t0 + 8) * a.hc_lr;
        uint2 wcur = wp[0];
        half  dcur = sp[0];
        for (uint b = 0; b < nb; ++b) {
            const bool more = b + 1u < nb;
            const uint2 wn = more ? wp[(b + 1u) * 32u] : uint2(0u, 0u);
            const half  dn = more ? sp[(b + 1u) * 8u]  : half(0.0h);
            simdgroup_float8x8 B0, B1, B2, B3;
            simdgroup_load(B0, lp0 + b * 32u + 0u,  a.hc_lr, ulong2(0, 0), true);
            simdgroup_load(B1, lp0 + b * 32u + 8u,  a.hc_lr, ulong2(0, 0), true);
            simdgroup_load(B2, lp0 + b * 32u + 16u, a.hc_lr, ulong2(0, 0), true);
            simdgroup_load(B3, lp0 + b * 32u + 24u, a.hc_lr, ulong2(0, 0), true);
            const char4 c0 = as_type<char4>(wcur.x);
            const char4 c1 = as_type<char4>(wcur.y);
            simdgroup_float8x8 A0, A1, A2, A3;
            A0.thread_elements()[0] = float(c0.x); A0.thread_elements()[1] = float(c0.y);
            A1.thread_elements()[0] = float(c0.z); A1.thread_elements()[1] = float(c0.w);
            A2.thread_elements()[0] = float(c1.x); A2.thread_elements()[1] = float(c1.y);
            A3.thread_elements()[0] = float(c1.z); A3.thread_elements()[1] = float(c1.w);
            simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_multiply_accumulate(C, A0, B0, C);
            simdgroup_multiply_accumulate(C, A1, B1, C);
            simdgroup_multiply_accumulate(C, A2, B2, C);
            simdgroup_multiply_accumulate(C, A3, B3, C);
            const float d = float(dcur);
            a0 = fma(d, C.thread_elements()[0], a0);
            a1 = fma(d, C.thread_elements()[1], a1);
            if (two_tb) {
                simdgroup_float8x8 B4, B5, B6, B7;
                simdgroup_load(B4, lp1 + b * 32u + 0u,  a.hc_lr, ulong2(0, 0), true);
                simdgroup_load(B5, lp1 + b * 32u + 8u,  a.hc_lr, ulong2(0, 0), true);
                simdgroup_load(B6, lp1 + b * 32u + 16u, a.hc_lr, ulong2(0, 0), true);
                simdgroup_load(B7, lp1 + b * 32u + 24u, a.hc_lr, ulong2(0, 0), true);
                simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C1, A0, B4, C1);
                simdgroup_multiply_accumulate(C1, A1, B5, C1);
                simdgroup_multiply_accumulate(C1, A2, B6, C1);
                simdgroup_multiply_accumulate(C1, A3, B7, C1);
                a2 = fma(d, C1.thread_elements()[0], a2);
                a3 = fma(d, C1.thread_elements()[1], a3);
            }
            if (more) { wcur = wn; dcur = dn; }
        }
        if (fn < nt)      gate[fn][c_sg][dl_sg]      = 1.0f / (1.0f + exp(-a0));
        if (fn + 1u < nt) gate[fn + 1u][c_sg][dl_sg] = 1.0f / (1.0f + exp(-a1));
        if (two_tb) {
            if (8u + fn < nt)      gate[8u + fn][c_sg][dl_sg]      = 1.0f / (1.0f + exp(-a2));
            if (8u + fn + 1u < nt) gate[8u + fn + 1u][c_sg][dl_sg] = 1.0f / (1.0f + exp(-a3));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tl = uint(tid) >> 4;
        const uint j = uint(tid) & 15u;
        if (tl < nt) {
            const uint ta = uint(t0) + tl;
            const uint dd = tg.x * 16u + j;
            const uint hc = a.hc;
            float m = 0.0f;
            for (uint cc = 0; cc < hc; ++cc) m = fma(xn[(ta * hc + cc) * n + dd], gate[tl][cc][j], m);
            m = m / float(hc);
            const uint plane = a.n_tok * n;
            device float* raw = xp + ta * n + dd;
            const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                                  0.00006103515625f};
            const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
            raw[0] = m;
            raw[plane] = m * q2s[j & 7u];
            raw[2u * plane] = m * p4s[j & 3u];
            raw[3u * plane] = (j & 1u) ? m * 0.00390625f : m;
            if (xh16) put_x16(xp, plane, ta * n + dd, j, m);
            msum[tl][j] = m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tl < nt && j == 0u) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int kk = 0; kk < 16; kk += 2) { s0 += msum[tl][kk]; s1 += msum[tl][kk + 1]; }
            xp[4u * a.n_tok * n + (uint(t0) + tl) * (n >> 4) + tg.x] = s0 + s1;
        }
        if (t0 + 16 < GR_NTOK) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif
#ifdef STRATA_METAL_F16
// ---- Fast FP16 vectorized Q8_0 HC kernels (STRATA_METAL_F16): 4x packed_ushort4 loads, half2 FMA,
// lower KS for better work per thread (no barrier when KS == 1), staged half lo_tg in gr_up16_q8,
// and raw-only Act writes when xh16_raw_only (fc 26) is set.
static inline void q8_dec_h4(device const uchar* row, int u, thread half4* q, thread float& d) {
    device const uchar* b = row + u * 34;
    device const packed_ushort4* p = (device const packed_ushort4*)(b + 2);
    const ushort4 w0 = ushort4(p[0]), w1 = ushort4(p[1]), w2 = ushort4(p[2]), w3 = ushort4(p[3]);
    q[0] = half4(as_type<char4>(w0.xy)); q[1] = half4(as_type<char4>(w0.zw));
    q[2] = half4(as_type<char4>(w1.xy)); q[3] = half4(as_type<char4>(w1.zw));
    q[4] = half4(as_type<char4>(w2.xy)); q[5] = half4(as_type<char4>(w2.zw));
    q[6] = half4(as_type<char4>(w3.xy)); q[7] = half4(as_type<char4>(w3.zw));
    d = rdh(b);
}

template <int SG, int KS, int FI>
kernel void gr_down16_q8(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                         device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                         device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    threadgroup float red[KS > 1 ? KS * RS * 8 : 1];
    const int ks = sg / RS, rs = sg % RS;
    const int row = int(tg.x) * RS + rs;
    const int nrows = int(a.hc_lr + a.hc);
    const int rr = min(row, nrows - 1);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / 32 * 34), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (rr < int(a.hc_lr) || FI == T_Q8_0) {
        device const uchar* w = rr < int(a.hc_lr) ? w_down + ulong(rr) * rb : w_inject + ulong(rr - int(a.hc_lr)) * rb;
        const int U = nin / 32, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
        for (int u = u0 + lane; u < u1; u += 32) {
            half4 q[8];
            float d;
            q8_dec_h4(w, u, q, d);
            for (int t = 0; t < GR_NTOK; ++t) {
                device const float4* xp = (device const float4*)(xn + t * nin + 32 * u);
                half4 s0 = q[0] * half4(xp[0]);
                half4 s1 = q[1] * half4(xp[1]);
                s0 = fma(q[2], half4(xp[2]), s0); s1 = fma(q[3], half4(xp[3]), s1);
                s0 = fma(q[4], half4(xp[4]), s0); s1 = fma(q[5], half4(xp[5]), s1);
                s0 = fma(q[6], half4(xp[6]), s0); s1 = fma(q[7], half4(xp[7]), s1);
                const half4 s = s0 + s1;
                acc[t] += d * float((s.x + s.y) + (s.z + s.w));
            }
        }
    } else {
        threadgroup uint notab[1];
        grd_acc<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    }
    if (KS == 1) {
        for (int t = 0; t < GR_NTOK; ++t) {
            const float v = simd_sum(acc[t]);
            if (lane == 0 && row < nrows) {
                if (row < int(a.hc_lr)) {
                    const float z = v / float(a.hc);
                    lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
                } else {
                    inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
                }
            }
        }
    } else {
        for (int t = 0; t < GR_NTOK; ++t) {
            const float v = simd_sum(acc[t]);
            if (lane == 0) red[(ks * RS + rs) * 8 + t] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks == 0 && lane < GR_NTOK && row < nrows) {
            const int t = lane;
            float v = 0.0f;
            for (int k = 0; k < KS; ++k) v += red[(k * RS + rs) * 8 + t];
            if (row < int(a.hc_lr)) {
                const float z = v / float(a.hc);
                lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
            } else {
                inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
            }
        }
    }
}

kernel void gr_up16_q8(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                       device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                       constant GrArgs& a [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half lo_tg[8][320];
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    const int n = int(a.n_embd), lr = int(a.hc_lr);
    for (int e = tid; e < GR_NTOK * lr; e += 256) {
        const int t = e / lr, k = e - t * lr;
        lo_tg[t][k] = half(lo[e]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    const int d = int(tg.x) * 16 + dl;
    device const uchar* w = w_up + ulong(c * n + d) * (a.hc_lr / 32 * 34);
    const int U = lr / 32;
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int u = li; u < U; u += 4) {
        half4 q[8];
        float sc;
        q8_dec_h4(w, u, q, sc);
        for (int t = 0; t < GR_NTOK; ++t) {
            threadgroup const half4* lp = (threadgroup const half4*)(lo_tg[t] + 32 * u);
            half4 s0 = q[0] * lp[0];
            half4 s1 = q[1] * lp[1];
            s0 = fma(q[2], lp[2], s0); s1 = fma(q[3], lp[3], s1);
            s0 = fma(q[4], lp[4], s0); s1 = fma(q[5], lp[5], s1);
            s0 = fma(q[6], lp[6], s0); s1 = fma(q[7], lp[7], s1);
            const half4 s = s0 + s1;
            acc[t] += sc * float((s.x + s.y) + (s.z + s.w));
        }
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = lane_sum<4>(acc[t]);
        if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int t = tid / 16, j = tid & 15;
    if (t < GR_NTOK) {
        const int dd = int(tg.x) * 16 + j;
        const int hc = int(a.hc);
        float m = 0.0f;
        for (int cc = 0; cc < hc; ++cc) m = fma(xn[(t * hc + cc) * n + dd], gate[t][cc][j], m);
        m = m / float(hc);
        const uint plane = a.n_tok * uint(n);
        device float* raw = xp + t * n + dd;
        raw[0] = m;
        if (!xh16_raw_only) {
            const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                                  0.00006103515625f};
            const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
            raw[plane] = m * q2s[j & 7];
            raw[2 * plane] = m * p4s[j & 3];
            raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        }
        if (xh16) put_x16(xp, plane, t * n + dd, j, m);
        if (!xh16_raw_only) msum[t][j] = m;
    }
    if (!xh16_raw_only) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < GR_NTOK && j == 0) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
            xp[4 * a.n_tok * uint(n) + t * (n / 16) + tg.x] = s0 + s1;
        }
    }
}

#define GRD16(S, K) template [[host_name("gr_down16_q8_" #S "_" #K)]] kernel decltype(gr_down16_q8<S, K, T_Q8_0>) gr_down16_q8<S, K, T_Q8_0>; \
    template [[host_name("gr_down16_q8f_" #S "_" #K)]] kernel decltype(gr_down16_q8<S, K, T_F32>) gr_down16_q8<S, K, T_F32>;
GRD16(4, 1) GRD16(4, 2) GRD16(4, 4) GRD16(8, 2) GRD16(8, 4) GRD16(8, 8)
#endif

struct CvecArgs {
    uint n_embd;
    uint hc;
    uint layer;
    uint mode;    // 0 = project (h -= s * (h . v) * v), 1 = add (h += v)
    uint write;   // 1 = apply pending bo * 2 * sigmoid(inj / hc) before steering
};

// Control vector (experimental-speed-projection / llama.cpp cvec) on the residual stream after layer l's FFN write.
// Grid: (hc, n_tok), threadgroup: 256. When on[0] == 0 and write == 1, performs only the pending residual write
// with the exact same arithmetic as gr_norm (bit-identical to stock without a vector).
kernel void cvec_apply(device float* R [[buffer(0)]],
                       device const float* bo [[buffer(1)]],
                       device const float* inj [[buffer(2)]],
                       device const float* dir [[buffer(3)]],
                       device const float* s_l [[buffer(4)]],
                       device const int* on [[buffer(5)]],
                       constant CvecArgs& a [[buffer(6)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    const float s = s_l[a.layer];
    const bool steer = (on[0] != 0) && (s != 0.0f);
    if (!steer && !a.write) return;
    device float* r = R + (t * a.hc + c) * n;
    device const float* v = dir + a.layer * n;
    const float g = a.write ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    device const float* b = bo + t * n;
    if (n == 2048u) {
        device float4* r4 = (device float4*)r;
        device const float4* b4 = (device const float4*)b;
        device const float4* v4 = (device const float4*)v;
        float4 x0 = r4[tid], x1 = r4[tid + 256u];
        if (a.write) {
            x0 = fma(b4[tid], float4(g), x0);
            x1 = fma(b4[tid + 256u], float4(g), x1);
        }
        if (steer) {
            const float4 d0 = v4[tid], d1 = v4[tid + 256u];
            if (a.mode == 0u) {
                threadgroup float part[8];
                const float4 p4 = fma(x1, d1, x0 * d0);
                float dot = simd_sum((p4.x + p4.y) + (p4.z + p4.w));
                if (lane == 0) part[sg] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = 0.0f;
                for (int i = 0; i < 8; ++i) tot += part[i];
                const float sc = -tot * s;
                x0 = fma(float4(sc), d0, x0);
                x1 = fma(float4(sc), d1, x1);
            } else {
                x0 = fma(float4(s), d0, x0);
                x1 = fma(float4(s), d1, x1);
            }
        }
        r4[tid] = x0;
        r4[tid + 256u] = x1;
        return;
    }
    float x[GR_NJ];
    float dot = 0.0f;
    for (int j = 0; j < GR_NJ; ++j) {
        const uint d = tid + 256u * uint(j);
        if (d < n) {
            float xv = r[d];
            if (a.write) xv = fma(b[d], g, xv);
            x[j] = xv;
            if (steer && a.mode == 0u) dot = fma(xv, v[d], dot);
        }
    }
    if (steer && a.mode == 0u) {
        threadgroup float part[8];
        dot = simd_sum(dot);
        if (lane == 0) part[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += part[i];
        dot = tot * s;
    }
    for (int j = 0; j < GR_NJ; ++j) {
        const uint d = tid + 256u * uint(j);
        if (d < n) {
            float xv = x[j];
            if (steer) xv = (a.mode == 0u) ? fma(-dot, v[d], xv) : fma(s, v[d], xv);
            r[d] = xv;
        }
    }
}
