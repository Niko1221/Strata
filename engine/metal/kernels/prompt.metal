// metal/kernels/prompt.metal - the elementwise steps of a prompt chunk around the GEMMs (after quant/units.metal):
//
//   route_topk     per token: softmax over the 512 logits, top 10 (ties: the lower expert), weights renormalised
//                  over the selected with a 2^-14 floor - moe_route's rule; one simdgroup a token
//   gr_epi_down    after the HC down GEMM (V = xn . [w_down; w_inject], T x (hc_lr + hc)): lo_h = half(silu(v / hc)),
//                  inject = v
//   gr_epi_up      after the HC up GEMM (G = lo . w_up, T x hc*n): mixed = mean_c xn[c] * sigmoid(G[c]) -> float and
//                  half (the next GEMMs' operand)
//   swiglu_h       h = half(silu(g) * u)
//   moe_out        bo = y_routed + sigmoid(sg) * y_shared

// one token by one simdgroup over NL * 32 logits (512 experts: NL 16; the 256-expert Coder: NL 8) - moe.metal's route_tok
// experts per token (Flash-Next 10); the host prelude (engine/geo.h) defines GEO_TOPK for another shape
#ifndef ROUTE_K
#ifdef GEO_TOPK
#define ROUTE_K GEO_TOPK
#else
#define ROUTE_K 10
#endif
#endif

template <int NL>
static inline void route_tok_p(device const float* l, device int* ids, device float* w, ushort lane) {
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
    if (lane < ROUTE_K) w[lane] = selected * (1.0f / ssum);
}

kernel void route_topk(device const float* logits [[buffer(0)]], device int* ids [[buffer(1)]],
                       device float* w [[buffer(2)]], constant uint& n_tok [[buffer(3)]], constant uint& n_exp [[buffer(4)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x * 8 + sg;
    if (t >= n_tok) return;
    device const float* l = logits + ulong(t) * n_exp;
    if (n_exp == 256) route_tok_p<8>(l, ids + t * ROUTE_K, w + t * ROUTE_K, lane);
    else route_tok_p<16>(l, ids + t * ROUTE_K, w + t * ROUTE_K, lane);
}

struct EpiArgs {
    uint n_tok;
    uint n_embd;   // 2560
    uint hc;       // 4
    uint hc_lr;    // 320
};

// grid (T * (hc_lr + hc) / 256)
kernel void gr_epi_down(device const float* V [[buffer(0)]], device half* lo_h [[buffer(1)]],
                        device float* inject [[buffer(2)]], constant EpiArgs& a [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint nr = a.hc_lr + a.hc, t = gid / nr, r = gid % nr;
    if (t >= a.n_tok) return;
    const float v = V[gid];
    if (r < a.hc_lr) {
        const float z = v / float(a.hc);
        lo_h[t * a.hc_lr + r] = half(z / (1.0f + exp(-z)));
    } else {
        inject[t * a.hc + r - a.hc_lr] = v;
    }
}

// grid (T * n_embd / 256)
kernel void gr_epi_up(device const float* G [[buffer(0)]], device const float* xn [[buffer(1)]],
                      device float* mixed [[buffer(2)]], device half* mixed_h [[buffer(3)]],
                      constant EpiArgs& a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint n = a.n_embd, t = gid / n, d = gid % n;
    if (t >= a.n_tok) return;
    float m = 0.0f;
    for (uint c = 0; c < a.hc; ++c) {
        const float g = G[ulong(t) * a.hc * n + c * n + d];
        m = fma(xn[ulong(t) * a.hc * n + c * n + d], 1.0f / (1.0f + exp(-g)), m);
    }
    m = m / float(a.hc);
    mixed[gid] = m;
    mixed_h[gid] = half(m);
}

kernel void swiglu_h(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device half* h [[buffer(2)]],
                     constant uint& n [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint n4 = n >> 2;
    if (gid < n4) {
        const float4 gv = ((device const float4*)g)[gid];
        const float4 uv = ((device const float4*)u)[gid];
        ((device half4*)h)[gid] = half4((gv / (1.0f + exp(-gv))) * uv);
        return;
    }
    const uint tail = (n4 << 2) + (gid - n4);
    if (tail < n) {
        const float gv = g[tail];
        h[tail] = half(gv / (1.0f + exp(-gv)) * u[tail]);
    }
}

// Direct BF16 N=1 shared-expert gate dot product: sgv[t] = dot(mixh[t], bf16(W)), grid (ceil(T/4), 1, 1), 128 threads (4 sg).
// Replaces dq_f16_30 + under-utilized gemm_f16_64_32_4 M1024 N1 K2048.
kernel void sh_gate_bf16(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                         device float* out [[buffer(2)]], constant uint2& a [[buffer(3)]],
                         uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = tg.x * 4u + uint(sg);
    if (t >= a.x) return;
    const uint K = a.y;
    device const half4* ap = (device const half4*)(A + ulong(t) * K);
    device const uint2* wp = (device const uint2*)W;
    float4 acc = float4(0.0f);
    for (uint k4 = lane; k4 < (K >> 2); k4 += 32u) {
        const float4 xv = float4(ap[k4]);
        const uint2 w2 = wp[k4];
        const float4 wv = float4(as_type<float>(w2.x << 16), as_type<float>(w2.x & 0xFFFF0000u),
                                 as_type<float>(w2.y << 16), as_type<float>(w2.y & 0xFFFF0000u));
        acc = fma(xv, wv, acc);
    }
    const float s = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    if (lane == 0) out[t] = s;
}

// grid (T * n_embd / 256); sg: T values
kernel void moe_out(device const float* yr [[buffer(0)]], device const float* ys [[buffer(1)]],
                    device const float* sg [[buffer(2)]], device float* bo [[buffer(3)]], constant uint2& a [[buffer(4)]],
                    uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.y;
    if (t >= a.x) return;
    bo[gid] = fma(1.0f / (1.0f + exp(-sg[t])), ys[gid], yr[gid]);
}

// ---- the HC read with fewer passes (after dense_mm.metal: GemmArgs, MetalPerformancePrimitives) ---------------------
// gr_norm_h: gr_norm with batched register loads (like gr_norm2) and xn written as fp16 only.
// one threadgroup per (stream c, token t), 256 threads; args as gr_norm's (GrArgs, gr.metal)
kernel void gr_norm_h(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                      device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                      device half* xnh [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NJ = GR_NJ;
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    device const float* b = bo + t * n;
    device const float* w = w_norm + c * n;
    device half* o = xnh + (t * a.hc + c) * n;
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    if (n == 2048u) {
        device float4* r4 = (device float4*)r;
        device const float4* b4 = (device const float4*)b;
        device const float4* w4 = (device const float4*)w;
        device half4* o4 = (device half4*)o;
        float4 v0 = r4[tid], v1 = r4[tid + 256u];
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
        o4[tid] = half4(v0 * w4[tid] * rs);
        o4[tid + 256u] = half4(v1 * w4[tid + 256u] * rs);
        return;
    }
    if (n == uint(NJ * 256)) {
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
        for (int j = 0; j < NJ; ++j) o[tid + 256 * j] = half(rv[j] * wv[j] * rs);
        return;
    }
    float ss = 0.0f;
    for (uint d = tid; d < n; d += 256) {
        float v = r[d];
        if (a.apply) {
            v = fma(b[d], g, v);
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
    for (uint d = tid; d < n; d += 256) o[d] = half(r[d] * w[d] * rs);
}

// gemm_hc_up: G = lo . w_up^T with w_up's rows interleaved by dq_f16 (perm = hc: row d * hc + c), so a TN-column
// tile holds TN / hc outputs d with all their streams; the epilogue mixed[t][d] = mean_c xn[t][c][d] *
// sigmoid(G[t][d * hc + c]) -> fp32 and fp16.  G is never written.  grid (hc * n / TN, ceil(T / TM)), 32 * SG threads.
template <int TM, int TN, int SG>
kernel void gemm_hc_up(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device const half* xnh [[buffer(2)]],
                       device float* mixed [[buffer(3)]], device half* mixh [[buffer(4)]], constant GemmArgs& g [[buffer(5)]],
                       constant EpiArgs& e [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]]) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    threadgroup float ot[TM * TN];
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(g.K, g.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(g.K, g.N));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot, dextents<int32_t, 2>(TN, TM));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(0, int(tg.x) * TN);
    op.run(mA, mB, tO);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float* otp = ot;
#else
    constexpr int TK = 16, SA = TK + 4;
    constexpr int NB = TN / 32, NT = (TM / 32) * NB;
    constexpr int STAGE = (TM + TN) * SA;
    constexpr bool USE_DB16 = (STAGE * 2 * 2) <= TM * TN * 4 && NT == SG;
    threadgroup union {
        float ot[TM * TN];
        half sm[USE_DB16 ? STAGE * 2 : 1];
    } u;
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    const int mv = min(TM, max(0, g.M - m0_blk)), nv = min(TN, max(0, g.N - n0_blk));
    const ushort sg = ushort(tid >> 5), lane = ushort(tid & 31);
    if (USE_DB16 && mv == TM && nv == TN && (g.K & 15) == 0 && g.K > 0) {
        device const half* ap = A + ulong(m0_blk) * g.K;
        device const half* bp = B + ulong(n0_blk) * g.K;
        const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;
        simdgroup_float8x8 acc[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        constexpr int NTH = SG * 32;
        constexpr int A_VEC = (TM * TK) / 4, B_VEC = (TN * TK) / 4;
        // Preload k0 = 0 into stage 0 (10 KiB total inside u.ot's 16 KiB union -> zero extra TG mem)
        for (int idx = tid; idx < A_VEC; idx += NTH) {
            const int r = idx >> 2, c4 = (idx & 3) << 2;
            *(threadgroup half4*)(u.sm + r * SA + c4) = *(device const half4*)(ap + ulong(r) * g.K + c4);
        }
        for (int idx = tid; idx < B_VEC; idx += NTH) {
            const int r = idx >> 2, c4 = (idx & 3) << 2;
            *(threadgroup half4*)(u.sm + TM * SA + r * SA + c4) = *(device const half4*)(bp + ulong(r) * g.K + c4);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int st = 0;
        for (int k0 = 0; k0 < g.K; k0 += TK) {
            const int nk = k0 + TK, nst = st ^ 1;
            if (nk < g.K) {
                threadgroup half* As_n = u.sm + nst * STAGE;
                threadgroup half* Bs_n = As_n + TM * SA;
                for (int idx = tid; idx < A_VEC; idx += NTH) {
                    const int r = idx >> 2, c4 = (idx & 3) << 2;
                    *(threadgroup half4*)(As_n + r * SA + c4) = *(device const half4*)(ap + ulong(r) * g.K + nk + c4);
                }
                for (int idx = tid; idx < B_VEC; idx += NTH) {
                    const int r = idx >> 2, c4 = (idx & 3) << 2;
                    *(threadgroup half4*)(Bs_n + r * SA + c4) = *(device const half4*)(bp + ulong(r) * g.K + nk + c4);
                }
            }
            threadgroup const half* As = u.sm + st * STAGE;
            threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
            for (int kk = 0; kk < TK; kk += 8) {
                simdgroup_half8x8 ma[4], mb[4];
                for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
                for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            if (nk < g.K) threadgroup_barrier(mem_flags::mem_threadgroup);
            st = nst;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], u.ot + (m0 + 8 * i) * TN + n0 + 8 * j, TN);
    } else {
        m3_gemm_tile<TM, TN, SG>(A + ulong(m0_blk) * g.K, B + ulong(n0_blk) * g.K, nullptr, u.ot, g.K, g.K, TN, mv, nv, sg, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float* otp = u.ot;
#endif
    const int hc = int(e.hc), n = int(e.n_embd), DPT = TN / hc;
    const int t0 = int(tg.y) * TM, d0 = int(tg.x) * DPT;
    for (int idx = tid; idx < TM * DPT; idx += SG * 32) {
        const int m = idx / DPT, dd = idx - m * DPT, t = t0 + m;
        if (t >= int(e.n_tok)) continue;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c)
            s = fma(float(xnh[ulong(t) * hc * n + c * n + d0 + dd]), 1.0f / (1.0f + exp(-otp[m * TN + dd * hc + c])), s);
        s = s / float(hc);
        mixed[ulong(t) * n + d0 + dd] = s;
        mixh[ulong(t) * n + d0 + dd] = half(s);
    }
}
template [[host_name("gemm_hc_up_64_64_4")]] kernel decltype(gemm_hc_up<64, 64, 4>) gemm_hc_up<64, 64, 4>;
template [[host_name("gemm_hc_up_64_32_4")]] kernel decltype(gemm_hc_up<64, 32, 4>) gemm_hc_up<64, 32, 4>;
template [[host_name("gemm_hc_up_32_64_4")]] kernel decltype(gemm_hc_up<32, 64, 4>) gemm_hc_up<32, 64, 4>;

// Fused Q8_0 HC-up GEMM + epilogue (eliminates dq_f16_8 on hc_up + 336 MB DRAM write/read round-trip per 1024-row chunk).
// Reads unpermuted Q8_0 W[hc * n_embd][LR] directly using interleaved row src_r = (col % hc) * n_embd + (col / hc),
// double-buffered at TK=32 inside the exact 16 KiB u.ot union (zero extra threadgroup memory, 2 TGs/core on M4).
kernel void qmm_hc_up_q8_64_64_4(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                                 device const half* xnh [[buffer(2)]], device float* mixed [[buffer(3)]],
                                 device half* mixh [[buffer(4)]], constant QmmArgs& g [[buffer(5)]],
                                 constant EpiArgs& e [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TM = 64, TN = 64, TK = 32, SA = 32, STAGE = (TM + TN) * SA;
    threadgroup union {
        float ot[TM * TN];
        half sm[STAGE * 2];
    } u;
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    const ushort sg = ushort(tid >> 5);
    const int r = int(tid) >> 1, p = int(tid) & 1, c16 = p << 4;
    const int m0 = (int(sg) / 2) * 32, n0 = (int(sg) % 2) * 32;
    const int hc = int(e.hc), n = int(e.n_embd);
    const int col = n0_blk + r;
    const int src_r = (col % hc) * n + (col / hc);
    device const half* a_row = A + ulong(m0_blk + r) * g.K + c16;
    device const uchar* w_row = W + ulong(src_r) * g.row_bytes;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Preload k0 = 0 into stage 0
    {
        device const ulong2* asrc = (device const ulong2*)a_row;
        threadgroup ulong2* adst = (threadgroup ulong2*)(u.sm + r * SA + c16);
        adst[0] = asrc[0];
        adst[1] = asrc[1];
        qmm_unpack_q8_16(w_row, p, u.sm + TM * SA + r * SA + c16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int st = 0;
    for (int k0 = 0; k0 < g.K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < g.K) {
            threadgroup half* As_n = u.sm + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            device const ulong2* asrc = (device const ulong2*)(a_row + nk);
            threadgroup ulong2* adst = (threadgroup ulong2*)(As_n + r * SA + c16);
            adst[0] = asrc[0];
            adst[1] = asrc[1];
            qmm_unpack_q8_16(w_row + ulong(nk >> 5) * 34u, p, Bs_n + r * SA + c16);
        }
        threadgroup const half* As = u.sm + st * STAGE;
        threadgroup const half* Bs = As + TM * SA;
#pragma clang loop unroll(full)
        for (int kk = 0; kk < TK; kk += 8) {
            simdgroup_half8x8 ma[4], mb[4];
            for (int i = 0; i < 4; ++i) simdgroup_load(ma[i], As + (m0 + 8 * i) * SA + kk, SA);
            for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], Bs + (n0 + 8 * j) * SA + kk, SA, ulong2(0, 0), true);
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
        }
        if (nk < g.K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], u.ot + (m0 + 8 * i) * TN + n0 + 8 * j, TN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int DPT = TN / hc;
    const int t0 = m0_blk, d0 = int(tg.x) * DPT;
    for (int idx = tid; idx < TM * DPT; idx += 128) {
        const int m = idx / DPT, dd = idx - m * DPT, t = t0 + m;
        float s = 0.0f;
        for (int c = 0; c < hc; ++c)
            s = fma(float(xnh[ulong(t) * hc * n + c * n + d0 + dd]), 1.0f / (1.0f + exp(-u.ot[m * TN + dd * hc + c])), s);
        s = s / float(hc);
        mixed[ulong(t) * n + d0 + dd] = s;
        mixh[ulong(t) * n + d0 + dd] = half(s);
    }
}
