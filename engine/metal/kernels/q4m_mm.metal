// q4m_mm.metal - the routed experts of a Qwen4-35B-A3B .strata file for a PROMPT chunk on the matrix units (Metal 4 MetalPerformancePrimitives
// matmul2d, on the M5 its neural accelerators).  Compiled after sk_codes.metal and q4m_moe.metal in one library (it uses SxDesc, sk_sb_bytes,
// sk_eff, E8P_TAB and q4m_fwht128_simd).
//
// The plan is moe_mm.metal's (mm_hist / mm_scan6 / mm_place / mm_gather, reused as they are): the chunk's token x topk entries sorted by expert, an expert's
// run padded to 16-row subtiles, a tile = a group of up to MS subtiles of ONE expert.  What differs is the weight operand: a block of S_K superblocks
// (codes 1..8, per-expert codes from the file's directory) is decoded straight into the matmul2d right-input cooperative tensor as fp16 (q * eff, the
// operand rounding every quant path of the prompt chain has), so the arithmetic is the .strata convention of q4m_moe.metal:
//   x_h = FWHT128(x)   (q4m_fwht128, the caller, then mm_gather turns the rows into fp16)
//   q4m_mm_gu   GU[row][f] = silu(gate_f . x_h) * (up_f . x_h) / S_xd[f]          (fp32)
//   q4m_mm_act  HS[row]    = FWHT128(GU[row]) per 128-block, fp16                  (one threadgroup per padded row)
//   q4m_mm_dn   YE[row][d] = down_d . HS[row]                                      (fp32; the caller's mm_combine weighs and sums)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct QmArgs { int layer_base; int n_embd; int n_ff; int hl; };   // hl: 0, or the padded row count: the fp16 residual of XS / HS (x - half(x)) sits hl rows after it, and each matmul runs on both halves

static inline half qm_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

// threadgroup table: [0, 512) the E8P magnitudes (8 bytes an entry, as two uints), [512, 768) the five trits of a byte as 2-bit fields (digit 0 lowest)
constant int QM_TAB = 768;
static inline void qm_load_tab(threadgroup uint* tab, uint tid, uint nthr) {
    for (uint i = tid; i < 512; i += nthr)
        tab[i] = uint(E8P_TAB[4 * i]) | (uint(E8P_TAB[4 * i + 1]) << 8) | (uint(E8P_TAB[4 * i + 2]) << 16) | (uint(E8P_TAB[4 * i + 3]) << 24);
    for (uint v = tid; v < 256; v += nthr) {
        uint x = 0, t = v;
        for (int d = 0; d < 5; ++d) { x |= (t % 3u) << (2 * d); t /= 3u; }
        tab[512 + v] = v < 243 ? x : 0x155u;
    }
}

// weights j .. j+3 (j % 4 == 0) of a superblock payload (the code's centre removed), as in sk_load8
template <int CODE>
static inline float4 qm_q4(device const uchar* pl, int j, threadgroup const uint* tab) {
    if (CODE == 8) {
        device const ushort* p = (device const ushort*)(pl + j);
        const char2 c0 = as_type<char2>(p[0]), c1 = as_type<char2>(p[1]);
        return float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y));
    }
    if (CODE == 7) {
        const uint pr = *(device const ushort*)(pl + 2 * (j >> 3));
        const uint idx = pr & 255u, sg = (pr >> 8) >> (j & 4);
        const float4 m = float4(as_type<uchar4>(tab[2 * idx + ((j >> 2) & 1)]));
        return float4((sg & 1u) ? -m.x : m.x, (sg & 2u) ? -m.y : m.y, (sg & 4u) ? -m.z : m.z, (sg & 8u) ? -m.w : m.w);
    }
    if (CODE == 1) {
        const int b0 = j / 5, r0 = j - b0 * 5;
        const uint x = (tab[512 + pl[b0]] | (tab[512 + pl[b0 + 1]] << 10)) >> (2 * r0);
        return float4(float(x & 3u), float((x >> 2) & 3u), float((x >> 4) & 3u), float((x >> 6) & 3u)) - 1.0f;
    }
    if (CODE == 2 || CODE == 3) {
        const uint c = pl[j >> 2];
        float4 q = float4(float(c & 3u), float((c >> 2) & 3u), float((c >> 4) & 3u), float((c >> 6) & 3u));
        if (CODE == 3) {
            const uint hb = uint(pl[64 + (j >> 3)]) >> (j & 4);
            q += float4(float((hb & 1u) << 2), float((hb & 2u) << 1), float(hb & 4u), float((hb & 8u) >> 1));
        }
        return q - (CODE == 2 ? 1.5f : 3.5f);
    }
    const uint u = *(device const ushort*)(pl + (j >> 1));
    float4 q = float4(float(u & 15u), float((u >> 4) & 15u), float((u >> 8) & 15u), float((u >> 12) & 15u));
    if (CODE == 5) {
        const uint hb = uint(pl[128 + (j >> 3)]) >> (j & 4);
        q += float4(float((hb & 1u) << 4), float((hb & 2u) << 3), float((hb & 4u) << 2), float((hb & 8u) << 1));
    } else if (CODE == 6) {
        const uint h = pl[128 + (j >> 2)];
        q += float4(float((h & 3u) << 4), float(((h >> 2) & 3u) << 4), float(((h >> 4) & 3u) << 4), float(((h >> 6) & 3u) << 4));
    }
    return q - (CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : 31.5f);
}

// the lane's two runs of a row: k .. k+3 and k+16 .. k+19 (one 32-group: the same 64-group, the same eff)
template <int CODE>
static inline void qm_w8(device const uchar* row, int k, threadgroup const uint* tab, thread half4& a, thread half4& b) {
    device const uchar* blk = row + (k >> 8) * sk_sb_bytes(CODE);
    const int j = k & 255;
    const float eff = sk_eff(blk, j >> 6);
    device const uchar* pl = blk + 6;
    a = half4(qm_q4<CODE>(pl, j, tab) * eff);
    b = half4(qm_q4<CODE>(pl, j + 16, tab) * eff);
}

template <int CODE, int MS, int TN, int TK, int SG>
static inline void qm_gu_body(device const uchar* body, device const half* XS, device float* GU, int nsub, int row0, int n0, int n_embd, int n_ff, int hl,
                              threadgroup const uint* tab, threadgroup float* ot, ushort lane) {
    constexpr int TM = 16;
    const int rowb = (n_embd >> 8) * sk_sb_bytes(CODE);
    device const uchar* g0 = body + 2 * n_ff + (ulong)n0 * rowb;          // gate rows (after the S_xd header), up rows n_ff further
    device const uchar* u0 = g0 + (ulong)n_ff * rowb;
    device const half* sxd = (device const half*)body;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)XS, dextents<int32_t, 2>(n_embd, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tXl((device half*)XS + (ulong)hl * n_embd, dextents<int32_t, 2>(n_embd, 1 << 30));   // hl > 0: the fp16 residual of the rows, hl rows further
    auto rg = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto ru = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA = tX.template slice<TK, TM>(0, row0);
#define QM_DST op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rg)>, float>()
    auto accg0 = QM_DST; auto accu0 = QM_DST;
    auto accg1 = QM_DST; auto accu1 = QM_DST;
    auto accg2 = QM_DST; auto accu2 = QM_DST;
    auto accg3 = QM_DST; auto accu3 = QM_DST;
#undef QM_DST
    for (uint16_t i = 0; i < accg0.get_capacity(); ++i)
        if (accg0.is_valid_element(i)) {
            accg0[i] = 0.0f; accu0[i] = 0.0f;
            if (MS > 1) { accg1[i] = 0.0f; accu1[i] = 0.0f; }
            if (MS > 2) { accg2[i] = 0.0f; accu2[i] = 0.0f; }
            if (MS > 3) { accg3[i] = 0.0f; accu3[i] = 0.0f; }
        }
    for (int k0 = 0; k0 < n_embd; k0 += TK) {
        const uint16_t half_cap = rg.get_capacity() / 2;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < half_cap; i += 4) {
            const auto ix = rg.get_multidimensional_index(i);
            const int k = k0 + ix[0], n = ix[1];
            half4 wg, wu, wg2, wu2;
            qm_w8<CODE>(g0 + (ulong)n * rowb, k, tab, wg, wg2);
            qm_w8<CODE>(u0 + (ulong)n * rowb, k, tab, wu, wu2);
            rg[i] = wg.x; rg[i + 1] = wg.y; rg[i + 2] = wg.z; rg[i + 3] = wg.w;
            ru[i] = wu.x; ru[i + 1] = wu.y; ru[i + 2] = wu.z; ru[i + 3] = wu.w;
            const uint16_t j = i + half_cap;
            rg[j] = wg2.x; rg[j + 1] = wg2.y; rg[j + 2] = wg2.z; rg[j + 3] = wg2.w;
            ru[j] = wu2.x; ru[j + 1] = wu2.y; ru[j + 2] = wu2.z; ru[j + 3] = wu2.w;
        }
#define QM_RUN2(OFF, AG, AU) { tA = tX.template slice<TK, TM>(k0, row0 + OFF); op.run(tA, rg, AG); op.run(tA, ru, AU); \
        if (hl) { tA = tXl.template slice<TK, TM>(k0, row0 + OFF); op.run(tA, rg, AG); op.run(tA, ru, AU); } }
        QM_RUN2(0, accg0, accu0)
        if (MS > 1 && nsub > 1) QM_RUN2(16, accg1, accu1)
        if (MS > 2 && nsub > 2) QM_RUN2(32, accg2, accu2)
        if (MS > 3 && nsub > 3) QM_RUN2(48, accg3, accu3)
#undef QM_RUN2
    }
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tO(ot, dextents<int32_t, 2>(TN, TM));
#define QM_OUT(S, AG, AU) \
    if (MS > S && nsub > S) { \
        for (uint16_t i = 0; i < AG.get_capacity(); ++i) \
            if (AG.is_valid_element(i)) { const float g = AG[i]; AG[i] = g / (1.0f + exp(-g)) * AU[i]; } \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        AG.store(tO); \
        simdgroup_barrier(mem_flags::mem_threadgroup); \
        for (int it = lane; it < TM * TN; it += 32) { \
            const int m = it / TN, f = it - m * TN; \
            GU[(ulong)(row0 + S * 16 + m) * n_ff + n0 + f] = ot[it] / float(sxd[n0 + f]); \
        } \
    }
    QM_OUT(0, accg0, accu0)
    QM_OUT(1, accg1, accu1)
    QM_OUT(2, accg2, accu2)
    QM_OUT(3, accg3, accu3)
#undef QM_OUT
}

template <int MS, int TN, int TK, int SG>
kernel void q4m_mm_gu(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const half* XS [[buffer(2)]],
                      device float* GU [[buffer(3)]], device const int2* tiles [[buffer(4)]], constant QmArgs& a [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float ot[SG][16 * TN];
    threadgroup uint tab[QM_TAB];
    qm_load_tab(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y, n0 = (int(tg.x) * SG + sg) * TN;
    const SxDesc d = desc[a.layer_base + e];
    device const uchar* body = sec4 + d.off;
    switch (d.gu_code) {
        case 1: qm_gu_body<1, MS, TN, TK, SG>(body, XS, GU, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab, ot[sg], lane); break;
        case 2: qm_gu_body<2, MS, TN, TK, SG>(body, XS, GU, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab, ot[sg], lane); break;
        case 3: qm_gu_body<3, MS, TN, TK, SG>(body, XS, GU, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab, ot[sg], lane); break;
        case 4: qm_gu_body<4, MS, TN, TK, SG>(body, XS, GU, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab, ot[sg], lane); break;
        case 5: qm_gu_body<5, MS, TN, TK, SG>(body, XS, GU, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab, ot[sg], lane); break;
        case 6: qm_gu_body<6, MS, TN, TK, SG>(body, XS, GU, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab, ot[sg], lane); break;
        case 7: qm_gu_body<7, MS, TN, TK, SG>(body, XS, GU, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab, ot[sg], lane); break;
        default: qm_gu_body<8, MS, TN, TK, SG>(body, XS, GU, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab, ot[sg], lane); break;
    }
}

// HS[row] = FWHT128 of each 128-block of GU[row] (fp16); one threadgroup per padded row (the caller's indirect grid), n_ff / 128 simdgroups
kernel void q4m_mm_act(device const float* GU [[buffer(0)]], device half* HS [[buffer(1)]], constant QmArgs& a [[buffer(2)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31, b = tid >> 5;
    const ulong at = (ulong)row * a.n_ff + b * 128 + lane * 4;
    const float4 f = *(device const float4*)(GU + at);
    float v[4] = {f.x, f.y, f.z, f.w};
    q4m_fwht128_simd(v, lane);
    const half4 h = half4(qm_hsat(v[0]), qm_hsat(v[1]), qm_hsat(v[2]), qm_hsat(v[3]));
    *(device half4*)(HS + at) = h;
    if (a.hl) *(device half4*)(HS + (ulong)a.hl * a.n_ff + at) = half4(qm_hsat(v[0] - float(h.x)), qm_hsat(v[1] - float(h.y)), qm_hsat(v[2] - float(h.z)), qm_hsat(v[3] - float(h.w)));
}

// XS[row] = half(x[srt_tok[row]]) (0 on padding rows) and, with a.hl, the fp16 residual x - half(x) hl rows further.  grid (rows), 256 threads
kernel void q4m_mm_gather(device const float* x [[buffer(0)]], device const int* srt_tok [[buffer(1)]], device half* XS [[buffer(2)]],
                          constant QmArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int t = srt_tok[tg.x];
    const uint n = uint(a.n_embd);
    device half* o = XS + ulong(tg.x) * n;
    for (uint k = tid; k < n; k += 256) {
        const float v = t >= 0 ? x[ulong(t) * n + k] : 0.0f;
        const half h = qm_hsat(v);
        o[k] = h;
        if (a.hl) o[(ulong)a.hl * n + k] = qm_hsat(v - float(h));
    }
}

template <int CODE, int MS, int TN, int TK, int SG>
static inline void qm_dn_body(device const uchar* w0, device const half* HS, device float* YE, int nsub, int row0, int n0, int n_embd, int n_ff, int hl,
                              threadgroup const uint* tab) {
    constexpr int TM = 16;
    const int rowb = (n_ff >> 8) * sk_sb_bytes(CODE);
    w0 += (ulong)n0 * rowb;
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH((device half*)HS, dextents<int32_t, 2>(n_ff, 1 << 30));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tHl((device half*)HS + (ulong)hl * n_ff, dextents<int32_t, 2>(n_ff, 1 << 30));
    auto rw = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tA = tH.template slice<TK, TM>(0, row0);
#define QM_DST op.template get_destination_cooperative_tensor<__tensor_ops_detail::__remove_addrspace_t<decltype(tA)>, __tensor_ops_detail::__remove_addrspace_t<decltype(rw)>, float>()
    auto acc0 = QM_DST; auto acc1 = QM_DST; auto acc2 = QM_DST; auto acc3 = QM_DST;
#undef QM_DST
    for (uint16_t i = 0; i < acc0.get_capacity(); ++i)
        if (acc0.is_valid_element(i)) {
            acc0[i] = 0.0f;
            if (MS > 1) acc1[i] = 0.0f;
            if (MS > 2) acc2[i] = 0.0f;
            if (MS > 3) acc3[i] = 0.0f;
        }
    for (int k0 = 0; k0 < n_ff; k0 += TK) {
        const uint16_t half_cap = rw.get_capacity() / 2;
#pragma clang loop unroll(full)
        for (uint16_t i = 0; i < half_cap; i += 4) {
            const auto ix = rw.get_multidimensional_index(i);
            half4 w, w2;
            qm_w8<CODE>(w0 + (ulong)ix[1] * rowb, k0 + ix[0], tab, w, w2);
            rw[i] = w.x; rw[i + 1] = w.y; rw[i + 2] = w.z; rw[i + 3] = w.w;
            const uint16_t j = i + half_cap;
            rw[j] = w2.x; rw[j + 1] = w2.y; rw[j + 2] = w2.z; rw[j + 3] = w2.w;
        }
#define QM_RUN1(OFF, AC) { tA = tH.template slice<TK, TM>(k0, row0 + OFF); op.run(tA, rw, AC); \
        if (hl) { tA = tHl.template slice<TK, TM>(k0, row0 + OFF); op.run(tA, rw, AC); } }
        QM_RUN1(0, acc0)
        if (MS > 1 && nsub > 1) QM_RUN1(16, acc1)
        if (MS > 2 && nsub > 2) QM_RUN1(32, acc2)
        if (MS > 3 && nsub > 3) QM_RUN1(48, acc3)
#undef QM_RUN1
    }
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(YE, dextents<int32_t, 2>(n_embd, 1 << 30));
    acc0.store(tY.slice(n0, row0));
    if (MS > 1 && nsub > 1) acc1.store(tY.slice(n0, row0 + 16));
    if (MS > 2 && nsub > 2) acc2.store(tY.slice(n0, row0 + 32));
    if (MS > 3 && nsub > 3) acc3.store(tY.slice(n0, row0 + 48));
}

template <int MS, int TN, int TK, int SG>
kernel void q4m_mm_dn(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const half* HS [[buffer(2)]],
                      device float* YE [[buffer(3)]], device const int2* tiles [[buffer(4)]], constant QmArgs& a [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tab[QM_TAB];
    qm_load_tab(tab, tid, SG * 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y, n0 = (int(tg.x) * SG + sg) * TN;
    const SxDesc d = desc[a.layer_base + e];
    device const uchar* w0 = sec4 + d.off + (ulong)d.dn_off;
    switch (d.dn_code) {
        case 1: qm_dn_body<1, MS, TN, TK, SG>(w0, HS, YE, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab); break;
        case 2: qm_dn_body<2, MS, TN, TK, SG>(w0, HS, YE, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab); break;
        case 3: qm_dn_body<3, MS, TN, TK, SG>(w0, HS, YE, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab); break;
        case 4: qm_dn_body<4, MS, TN, TK, SG>(w0, HS, YE, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab); break;
        case 5: qm_dn_body<5, MS, TN, TK, SG>(w0, HS, YE, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab); break;
        case 6: qm_dn_body<6, MS, TN, TK, SG>(w0, HS, YE, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab); break;
        case 7: qm_dn_body<7, MS, TN, TK, SG>(w0, HS, YE, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab); break;
        default: qm_dn_body<8, MS, TN, TK, SG>(w0, HS, YE, nsub, row0, n0, a.n_embd, a.n_ff, a.hl, tab); break;
    }
}

#define QMGU_(M, N, K, S) template [[host_name("q4m_mm_gu_" #M "_" #N "_" #K "_" #S)]] kernel decltype(q4m_mm_gu<M, N, K, S>) q4m_mm_gu<M, N, K, S>;
#define QMDN_(M, N, K, S) template [[host_name("q4m_mm_dn_" #M "_" #N "_" #K "_" #S)]] kernel decltype(q4m_mm_dn<M, N, K, S>) q4m_mm_dn<M, N, K, S>;
#define QMGU(M, N, K, S) QMGU_(M, N, K, S)
#define QMDN(M, N, K, S) QMDN_(M, N, K, S)
QMGU(4, 16, 32, 4) QMGU(2, 16, 32, 4) QMGU(4, 32, 32, 4) QMGU(2, 32, 32, 4)
QMDN(4, 32, 32, 4) QMDN(2, 64, 32, 2) QMDN(4, 32, 32, 2) QMDN(2, 32, 32, 4)
