// q4m_moe.metal - the routed experts of a Qwen4-35B-A3B .strata file (per-expert S_K codes 1..8, FWHT-128 convention of Ling's expert body) for the
// decode window.  Compiled after sk_codes.metal in the same library (it uses sk_row_dot / sk_sb_bytes).
//
//   expert body (Section 4 of the file, at ExpertDesc.off): fp16 S_xd[n_ff] | W_gu [2 n_ff, n_embd] in gu_code (gate rows, then up rows) | W_dn [n_embd, n_ff] at dn_off in dn_code
//   x_h = FWHT128(x);  gu = W_gu x_h;  a = silu(gate) * up / S_xd;  a_h = FWHT128(a);  y = W_dn a_h
// One pair p = token * topk + slot per row of the grids; ids come from moe_route (the window's router), weights are applied by q4m_combine.

struct SxDesc { device const uchar* ptr; int gu_code; int dn_code; int dn_off; int body_bytes; };
struct SxArgs { int layer_base; int topk; int n_embd; int n_ff; int n_tok; int sxd; };   // sxd: 1 = the expert body starts with fp16 S_xd[n_ff] (the trunk tiers), 0 = it does not (MTP.strata: W_gu at 0, no scaling)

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

inline int sk_sb_rt(int code) { return code == 1 ? 58 : (code == 2 || code == 7) ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }

inline float sk_dot_code(int code, device const uchar* rowp, int nsb, device const float* x, uint lane) {
    float acc[1] = {0.0f};
    switch (code) {
        case 1: sk_row_dot<1, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 2: sk_row_dot<2, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 3: sk_row_dot<3, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 4: sk_row_dot<4, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 5: sk_row_dot<5, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 6: sk_row_dot<6, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 7: sk_row_dot<7, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        default: sk_row_dot<8, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
    }
    return acc[0];
}

// FWHT-128 of a 128-block held 4 values per lane of a simdgroup (lane l: elements 4l..4l+3), normalised by 1/sqrt(128): Ling's fwht128_simd
inline void q4m_fwht128_simd(thread float* v, uint lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
    for (uint mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = simd_shuffle_xor(v[i], ushort(mask));
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

// y[row] = FWHT128(x[row]) per 128-block, rows of `n` floats; grid (n / 128 / 4, rows), 128 threads
kernel void q4m_fwht128(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant int& n [[buffer(2)]],
                        uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int blk = int(gid.x) * 4 + int(tid >> 5);
    if (blk * 128 >= n) return;
    const uint lane = tid & 31;
    const ulong at = (ulong)gid.y * n + (ulong)blk * 128 + lane * 4;
    const float4 f = *(device const float4*)(x + at);
    float v[4] = {f.x, f.y, f.z, f.w};
    q4m_fwht128_simd(v, lane);
    *(device float4*)(y + at) = float4(v[0], v[1], v[2], v[3]);
}

// Dense weights stored in the .strata's own rotated domain (W' = W H128 on K: qwen4exp.dense_rot): y = W x = W' FWHT128(x).
// q4m_act_rot: FWHT-128 of every 128-block of the raw plane of a prepared activation IN PLACE, then the other planes and the per-16 sums re-derived from it
// exactly as units.metal's xprep writes them (XP = [4 kinds][n_tok][n], then S16 [n_tok][n / 16]; n_tok = the plane stride MAXT).  grid (n / 128 / 4, rows), 128 threads
// the planes of a prepared activation for the 4 values a lane holds after the FWHT (xprep's arithmetic)
inline void q4m_put_planes(device float* xp, thread const float* v, uint t, uint blk, uint lane, uint n, uint n_tok) {
    const uint plane = n_tok * n;
    const uint at = t * n + blk * 128 + lane * 4;
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint j = (lane * 4 + uint(i)) & 15;
        xp[at + i] = v[i];
        xp[plane + at + i] = v[i] * q2s[j & 7];
        xp[2 * plane + at + i] = v[i] * p4s[j & 3];
        xp[3 * plane + at + i] = (j & 1) ? v[i] * 0.00390625f : v[i];
        s += v[i];
    }
    s += simd_shuffle_xor(s, ushort(1));
    s += simd_shuffle_xor(s, ushort(2));
    if ((lane & 3) == 0) xp[4 * plane + t * (n / 16) + ((blk * 128 + lane * 4) >> 4)] = s;
}

kernel void q4m_act_rot(device float* xp [[buffer(0)]], constant uint& n [[buffer(1)]], constant uint& n_tok [[buffer(2)]],
                        uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint blk = gid.x * 4 + (tid >> 5);
    if (blk * 128 >= n) return;
    const uint lane = tid & 31, t = gid.y;
    const float4 f = *(device const float4*)(xp + t * n + blk * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    q4m_fwht128_simd(v, lane);
    q4m_put_planes(xp, v, t, blk, lane, n, n_tok);
}

// swiglu_prep (glue.metal: h = silu(g) * u of the shared expert) and q4m_act_rot in one: the prepared activation of the shared expert's down GEMM in the rotated domain.
// grid (n / 128 / 4, rows), 128 threads
kernel void q4m_swiglu_rot(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* xp [[buffer(2)]], constant uint& n [[buffer(3)]],
                           constant uint& n_tok [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint blk = gid.x * 4 + (tid >> 5);
    if (blk * 128 >= n) return;
    const uint lane = tid & 31, t = gid.y;
    const uint at = t * n + blk * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gv = g[at + i];
        v[i] = gv / (1.0f + exp(-gv)) * u[at + i];
    }
    q4m_fwht128_simd(v, lane);
    q4m_put_planes(xp, v, t, blk, lane, n, n_tok);
}

static inline half q4m_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

// Wh[row] = FWHT128(Wh[row]) per 128-block, in place, fp16 rows of `n` (the prompt chain's de-rotation of the dense weights dq_f16 has dequantized: W = W' H128);
// grid (n / 128 / 4, rows), 128 threads
kernel void q4m_unrot_f16(device half* Wh [[buffer(0)]], constant uint& n [[buffer(1)]], uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint blk = gid.x * 4 + (tid >> 5);
    if (blk * 128 >= n) return;
    const uint lane = tid & 31;
    const ulong at = (ulong)gid.y * n + (ulong)blk * 128 + lane * 4;
    const half4 h = *(device const half4*)(Wh + at);
    float v[4] = {float(h.x), float(h.y), float(h.z), float(h.w)};
    q4m_fwht128_simd(v, lane);
    *(device half4*)(Wh + at) = half4(q4m_hsat(v[0]), q4m_hsat(v[1]), q4m_hsat(v[2]), q4m_hsat(v[3]));
}

// gu[p][r] = W_gu(row r) . xr[token]; grid (2 n_ff / 4, P), 128 threads (a simdgroup per row)
kernel void q4m_moe_gu(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* ids [[buffer(2)]],
                       device const float* xr [[buffer(3)]], device float* gu [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int rows = 2 * a.n_ff;
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const int p = int(gid.y), token = p / a.topk;
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + ids[p]];
    const int nsb = a.n_embd >> 8;
    device const uchar* rowp = d.ptr + (a.sxd ? (ulong)(2 * a.n_ff) : (ulong)0) + (ulong)row * nsb * sk_sb_rt(d.gu_code);
    float acc = sk_dot_code(d.gu_code, rowp, nsb, xr + (ulong)token * a.n_embd, lane);
    acc = simd_sum(acc);
    if (lane == 0) gu[(ulong)p * rows + row] = acc;
}

// act[p] = FWHT128(silu(gate) * up / S_xd); grid P, n_ff / 128 simdgroups
kernel void q4m_moe_act(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* ids [[buffer(2)]],
                        device const float* gu [[buffer(3)]], device float* act [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                        uint p [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31, b = tid >> 5;
    device const half* sxd = (device const half*)(desc[a.layer_base + ids[p]].ptr);
    device const float* g = gu + (ulong)p * 2 * a.n_ff;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = int(b) * 128 + int(lane) * 4 + i;
        const float gv = g[e];
        v[i] = (gv / (1.0f + exp(-gv))) * g[a.n_ff + e] / (a.sxd ? float(sxd[e]) : 1.0f);
    }
    q4m_fwht128_simd(v, lane);
    *(device float4*)(act + (ulong)p * a.n_ff + b * 128 + lane * 4) = float4(v[0], v[1], v[2], v[3]);
}

// ye[p][r] = W_dn(row r) . act[p]; grid (n_embd / 4, P), 128 threads
kernel void q4m_moe_dn(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* ids [[buffer(2)]],
                       device const float* act [[buffer(3)]], device float* ye [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= a.n_embd) return;
    const int p = int(gid.y);
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + ids[p]];
    const int nsb = a.n_ff >> 8;
    device const uchar* rowp = d.ptr + (ulong)d.dn_off + (ulong)row * nsb * sk_sb_rt(d.dn_code);
    float acc = sk_dot_code(d.dn_code, rowp, nsb, act + (ulong)p * a.n_ff, lane);
    acc = simd_sum(acc);
    if (lane == 0) ye[(ulong)p * a.n_embd + row] = acc;
}

// bo[t][d] = sum_k w[t][k] * ye[t * topk + k][d] + sigmoid(sg[t]) * ysh[t][d];  one thread per element
kernel void q4m_combine(device const float* ye [[buffer(0)]], device const float* w [[buffer(1)]], device const float* ysh [[buffer(2)]],
                        device const float* sg [[buffer(3)]], device float* bo [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd, d = gid % a.n_embd;
    if (int(t) >= a.n_tok) return;
    float s = 0.0f;
    for (int k = 0; k < a.topk; ++k) s += w[t * a.topk + k] * ye[((ulong)t * a.topk + k) * a.n_embd + d];
    const float gs = 1.0f / (1.0f + exp(-sg[t]));
    bo[gid] = fma(gs, ysh[gid], s);
}

// y[t][d] = sum_k w[t][k] * ye[t * topk + k][d] (the routed experts' weighted sum of a prompt chunk; the shared expert is added by the caller); one thread per element
kernel void q4m_wsum(device const float* ye [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]], constant SxArgs& a [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd, d = gid % a.n_embd;
    if (int(t) >= a.n_tok) return;
    float s = 0.0f;
    for (int k = 0; k < a.topk; ++k) s += w[t * a.topk + k] * ye[((ulong)t * a.topk + k) * a.n_embd + d];
    y[gid] = s;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Pairs grouped by expert (prompt chunks, and decode windows of several tokens): the weights of an expert are decoded once per superblock and
// dotted with up to 8 of the expert's pairs at a time.
//   sxg buffer (ints): [0, 256) counts, [256, 513) offsets (exclusive scan, 257 entries), [520, 776) cursors, [776, ...) order (pair indices by expert)
constant int SXG_CNT = 0, SXG_OFF = 256, SXG_CUR = 520, SXG_ORD = 776;

kernel void q4m_g_clear(device int* g [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < 776) g[i] = 0;
}
// ids[p] are experts of this layer (0 .. 255); one thread per pair
kernel void q4m_g_hist(device const int* ids [[buffer(0)]], device atomic_int* g [[buffer(1)]], constant SxArgs& a [[buffer(2)]], uint p [[thread_position_in_grid]]) {
    if (int(p) >= a.n_tok * a.topk) return;
    atomic_fetch_add_explicit(&g[SXG_CNT + ids[p]], 1, memory_order_relaxed);
}
// exclusive scan of the 256 counts by one 256-thread group
kernel void q4m_g_scan(device int* g [[buffer(0)]], uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int part[8];
    const int c = g[SXG_CNT + tid];
    const int inc = simd_prefix_inclusive_sum(c);
    if (lane == 31) part[sg] = inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int base = 0;
    for (int i = 0; i < int(sg); ++i) base += part[i];
    g[SXG_OFF + tid] = base + inc - c;
    if (tid == 255) g[SXG_OFF + 256] = base + inc;
}
kernel void q4m_g_scatter(device const int* ids [[buffer(0)]], device atomic_int* g [[buffer(1)]], constant SxArgs& a [[buffer(2)]], uint p [[thread_position_in_grid]]) {
    if (int(p) >= a.n_tok * a.topk) return;
    const int e = ids[p];
    const int pos = atomic_fetch_add_explicit(&g[SXG_CUR + e], 1, memory_order_relaxed);
    const int base = atomic_load_explicit(&g[SXG_OFF + e], memory_order_relaxed);
    atomic_store_explicit(&g[SXG_ORD + base + pos], int(p), memory_order_relaxed);
}

// 8 pairs of one expert against one weight row: acc[i] += row . x_i, x_i = x + xi[i] * K
template <int CODE, int NT = 8>
inline void sk_row_dot_g(device const uchar* rowp, int nsb, device const float* x, int K, thread const int* xi, uint lane, thread float* acc) {
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    constexpr int SBB = sk_sb_bytes(CODE);
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* blk = rowp + sb * SBB;
        const float eff = sk_eff(blk, g);
        float q[8];
        sk_load8<CODE>(blk + 6, idx0, q);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            device const float4* xp = (device const float4*)(x + (ulong)xi[t] * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            float s = q[0] * xa.x;
            s += q[1] * xa.y; s += q[2] * xa.z; s += q[3] * xa.w;
            s += q[4] * xb.x; s += q[5] * xb.y; s += q[6] * xb.z; s += q[7] * xb.w;
            acc[t] += eff * s;
        }
    }
}
template <int NT = 8>
inline void sk_dot_g_code(int code, device const uchar* rowp, int nsb, device const float* x, int K, thread const int* xi, uint lane, thread float* acc) {
    switch (code) {
        case 1: sk_row_dot_g<1, NT>(rowp, nsb, x, K, xi, lane, acc); break;
        case 2: sk_row_dot_g<2, NT>(rowp, nsb, x, K, xi, lane, acc); break;
        case 3: sk_row_dot_g<3, NT>(rowp, nsb, x, K, xi, lane, acc); break;
        case 4: sk_row_dot_g<4, NT>(rowp, nsb, x, K, xi, lane, acc); break;
        case 5: sk_row_dot_g<5, NT>(rowp, nsb, x, K, xi, lane, acc); break;
        case 6: sk_row_dot_g<6, NT>(rowp, nsb, x, K, xi, lane, acc); break;
        case 7: sk_row_dot_g<7, NT>(rowp, nsb, x, K, xi, lane, acc); break;
        default: sk_row_dot_g<8, NT>(rowp, nsb, x, K, xi, lane, acc); break;
    }
}

// Short decode windows have few scheduled expert pairs. Pair consecutive
// occurrences of an expert, preserving the original output row indices.
// -1: singleton; -2: second member (written by its first member).
kernel void q4m_pair_plan(device const int* ids [[buffer(0)]], device int* mate [[buffer(1)]],
                          constant SxArgs& a [[buffer(2)]], uint p [[thread_position_in_grid]]) {
    const int n = a.n_tok * a.topk;
    if (int(p) >= n) return;
    const int e = ids[p];
    int earlier = 0;
    for (uint i = 0; i < p; ++i) earlier += ids[i] == e;
    if (earlier & 1) { mate[p] = -2; return; }
    int next = -1;
    for (int i = int(p) + 1; i < n; ++i) {
        if (ids[i] == e) { next = i; break; }
    }
    mate[p] = next;
}

// Decode each weight row only once for two activations; singleton experts use
// the original one-activation dot product. Both output rows keep their order.
template <bool GU>
kernel void q4m_moe_pair(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                         device const int* ids [[buffer(2)]], device const float* x [[buffer(3)]],
                         device float* out [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                         device const int* mate [[buffer(6)]], uint2 gid [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    const int p = int(gid.y), other = mate[p];
    if (other == -2) return;
    const int rows = GU ? 2 * a.n_ff : a.n_embd;
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + ids[p]];
    const int K = GU ? a.n_embd : a.n_ff, nsb = K >> 8;
    const int code = GU ? d.gu_code : d.dn_code;
    const ulong offset = GU ? (a.sxd ? ulong(2 * a.n_ff) : 0ul) : ulong(d.dn_off);
    device const uchar* rowp = d.ptr + offset + ulong(row) * nsb * sk_sb_rt(code);
    const int first = GU ? p / a.topk : p;
    if (other < 0) {
        const float v = simd_sum(sk_dot_code(code, rowp, nsb, x + ulong(first) * K, lane));
        if (lane == 0) out[ulong(p) * rows + row] = v;
        return;
    }
    const int xi[2] = {first, GU ? other / a.topk : other};
    float acc[2] = {0.0f, 0.0f};
    sk_dot_g_code<2>(code, rowp, nsb, x, K, xi, lane, acc);
    const float v0 = simd_sum(acc[0]), v1 = simd_sum(acc[1]);
    if (lane == 0) {
        out[ulong(p) * rows + row] = v0;
        out[ulong(other) * rows + row] = v1;
    }
}
template [[host_name("q4m_moe_gu_pair")]] kernel void q4m_moe_pair<true>(device const uchar*, device const SxDesc*, device const int*, device const float*, device float*, constant SxArgs&, device const int*, uint2, uint);
template [[host_name("q4m_moe_dn_pair")]] kernel void q4m_moe_pair<false>(device const uchar*, device const SxDesc*, device const int*, device const float*, device float*, constant SxArgs&, device const int*, uint2, uint);

// gu[p][r] for the pairs of expert gid.y; grid (2 n_ff / 4, 256), 128 threads.  Experts without pairs return at once.
kernel void q4m_moe_gu_t(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* g [[buffer(2)]],
                         device const float* xr [[buffer(3)]], device float* gu [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int e = int(gid.y);
    const int n = g[SXG_OFF + e + 1] - g[SXG_OFF + e];
    if (n == 0) return;
    const int rows = 2 * a.n_ff;
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + e];
    const int nsb = a.n_embd >> 8;
    device const uchar* rowp = d.ptr + (a.sxd ? (ulong)(2 * a.n_ff) : (ulong)0) + (ulong)row * nsb * sk_sb_rt(d.gu_code);
    for (int j0 = 0; j0 < n; j0 += 8) {
        int pr[8], xi[8];
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pr[i] = j0 + i < n ? g[SXG_ORD + g[SXG_OFF + e] + j0 + i] : -1;
            xi[i] = pr[i] >= 0 ? pr[i] / a.topk : 0;
            acc[i] = 0.0f;
        }
        sk_dot_g_code(d.gu_code, rowp, nsb, xr, a.n_embd, xi, lane, acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = simd_sum(acc[i]);
            if (lane == 0 && pr[i] >= 0) gu[(ulong)pr[i] * rows + row] = v;
        }
    }
}

// ye[p][r] for the pairs of expert gid.y; grid (n_embd / 4, 256), 128 threads
kernel void q4m_moe_dn_t(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* g [[buffer(2)]],
                         device const float* act [[buffer(3)]], device float* ye [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int e = int(gid.y);
    const int n = g[SXG_OFF + e + 1] - g[SXG_OFF + e];
    if (n == 0) return;
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= a.n_embd) return;
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + e];
    const int nsb = a.n_ff >> 8;
    device const uchar* rowp = d.ptr + (ulong)d.dn_off + (ulong)row * nsb * sk_sb_rt(d.dn_code);
    for (int j0 = 0; j0 < n; j0 += 8) {
        int pr[8];
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pr[i] = j0 + i < n ? g[SXG_ORD + g[SXG_OFF + e] + j0 + i] : -1;
            acc[i] = 0.0f;
        }
        int xi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xi[i] = pr[i] >= 0 ? pr[i] : 0;
        sk_dot_g_code(d.dn_code, rowp, nsb, act, a.n_ff, xi, lane, acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = simd_sum(acc[i]);
            if (lane == 0 && pr[i] >= 0) ye[(ulong)pr[i] * a.n_embd + row] = v;
        }
    }
}

// ---- Apple M1-M4 simdgroup_half8x8 prompt-chunk kernels (Metal 2.3+, standard <metal_simdgroup_matrix>, macOS 13+) ----
// Tile plan (mm_scan): TM = 16 padded token rows per tile, TN = 32 output cols per threadgroup (4 simdgroups x 8 cols), TK = 32 K-step.
struct QmSgArgs { int layer_base; int n_embd; int n_ff; int hl; };

static inline half q4m_sg_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

kernel void q4m_sg_gather(device const float* x [[buffer(0)]], device const int* srt_tok [[buffer(1)]], device half* XS [[buffer(2)]],
                          constant QmSgArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const int t = srt_tok[tg.x];
    const uint n = uint(a.n_embd);
    device half* o = XS + ulong(tg.x) * n;
    for (uint k = tid; k < n; k += 256) {
        const float v = t >= 0 ? x[ulong(t) * n + k] : 0.0f;
        const half h = q4m_sg_hsat(v);
        o[k] = h;
        if (a.hl) o[(ulong)a.hl * n + k] = q4m_sg_hsat(v - float(h));
    }
}

kernel void q4m_sg_act(device const float* GU [[buffer(0)]], device half* HS [[buffer(1)]], constant QmSgArgs& a [[buffer(2)]],
                       uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31, b = tid >> 5;
    const ulong at = (ulong)row * a.n_ff + b * 128 + lane * 4;
    const float4 f = *(device const float4*)(GU + at);
    float v[4] = {f.x, f.y, f.z, f.w};
    q4m_fwht128_simd(v, lane);
    const half4 h = half4(q4m_sg_hsat(v[0]), q4m_sg_hsat(v[1]), q4m_sg_hsat(v[2]), q4m_sg_hsat(v[3]));
    *(device half4*)(HS + at) = h;
    if (a.hl) *(device half4*)(HS + (ulong)a.hl * a.n_ff + at) = half4(q4m_sg_hsat(v[0] - float(h.x)), q4m_sg_hsat(v[1] - float(h.y)), q4m_sg_hsat(v[2] - float(h.z)), q4m_sg_hsat(v[3] - float(h.w)));
}

template <int CODE>
static inline void q4m_sg_gu_body(device const uchar* body, device const half* XS, device float* GU, int row0, int n0, int n_embd, int n_ff, int hl,
                                  threadgroup const uint* tab, threadgroup half (&Wg)[32][36], threadgroup half (&Wu)[32][36],
                                  threadgroup float (&ot)[4][128], ushort sg, ushort lane, ushort tid) {
    const int rowb = (n_embd >> 8) * sk_sb_bytes(CODE);
    device const uchar* gbase = body + 2 * n_ff + (ulong)n0 * rowb;
    device const uchar* ubase = gbase + (ulong)n_ff * rowb;
    device const half* sxd = (device const half*)body;

    simdgroup_float8x8 cg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < n_embd; k0 += 32) {
        // 128 threads decode 32 cols x 32 K = 256 chunks of 4 weights (2 chunks per thread)
        for (int it = int(tid); it < 256; it += 128) {
            const int n = it >> 3, kc = (it & 7) * 4;
            const int k = k0 + kc;
            device const uchar* bg = (gbase + (ulong)n * rowb) + (k >> 8) * sk_sb_bytes(CODE);
            device const uchar* bu = (ubase + (ulong)n * rowb) + (k >> 8) * sk_sb_bytes(CODE);
            const int j = k & 255;
            const float4 fg = qm_q4<CODE>(bg + 6, j, tab) * sk_eff(bg, j >> 6);
            const float4 fu = qm_q4<CODE>(bu + 6, j, tab) * sk_eff(bu, j >> 6);
            // Store transposed [k_local][n_local] so B[k, n] is row-major for simdgroup_load
            Wg[kc + 0][n] = q4m_sg_hsat(fg.x); Wg[kc + 1][n] = q4m_sg_hsat(fg.y); Wg[kc + 2][n] = q4m_sg_hsat(fg.z); Wg[kc + 3][n] = q4m_sg_hsat(fg.w);
            Wu[kc + 0][n] = q4m_sg_hsat(fu.x); Wu[kc + 1][n] = q4m_sg_hsat(fu.y); Wu[kc + 2][n] = q4m_sg_hsat(fu.z); Wu[kc + 3][n] = q4m_sg_hsat(fu.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int scol = int(sg) * 8;
#pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, bg, bu;
            simdgroup_load(a0, XS + (ulong)(row0 + 0) * n_embd + k0 + ks, ulong(n_embd));
            simdgroup_load(a1, XS + (ulong)(row0 + 8) * n_embd + k0 + ks, ulong(n_embd));
            simdgroup_load(bg, &Wg[ks][scol], 36ul);
            simdgroup_load(bu, &Wu[ks][scol], 36ul);
            simdgroup_multiply_accumulate(cg0, a0, bg, cg0);
            simdgroup_multiply_accumulate(cg1, a1, bg, cg1);
            simdgroup_multiply_accumulate(cu0, a0, bu, cu0);
            simdgroup_multiply_accumulate(cu1, a1, bu, cu1);
            if (hl) {
                simdgroup_half8x8 al0, al1;
                simdgroup_load(al0, XS + (ulong)(hl + row0 + 0) * n_embd + k0 + ks, ulong(n_embd));
                simdgroup_load(al1, XS + (ulong)(hl + row0 + 8) * n_embd + k0 + ks, ulong(n_embd));
                simdgroup_multiply_accumulate(cg0, al0, bg, cg0);
                simdgroup_multiply_accumulate(cg1, al1, bg, cg1);
                simdgroup_multiply_accumulate(cu0, al0, bu, cu0);
                simdgroup_multiply_accumulate(cu1, al1, bu, cu1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(cg0, &ot[sg][0], 8ul);
    simdgroup_store(cg1, &ot[sg][64], 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float g0 = ot[sg][lane], g1 = ot[sg][32 + lane], g2 = ot[sg][64 + lane], g3 = ot[sg][96 + lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(cu0, &ot[sg][0], 8ul);
    simdgroup_store(cu1, &ot[sg][64], 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float gv[4] = {g0, g1, g2, g3};
    for (int p = 0; p < 4; ++p) {
        const int idx = p * 32 + int(lane);
        const int m = idx >> 3, f = n0 + int(sg) * 8 + (idx & 7);
        const float g = gv[p], u = ot[sg][idx];
        GU[(ulong)(row0 + m) * n_ff + f] = (g / (1.0f + exp(-g)) * u) / float(sxd[f]);
    }
}

kernel void q4m_sg_gu(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const half* XS [[buffer(2)]],
                      device float* GU [[buffer(3)]], device const int2* tiles [[buffer(4)]], constant QmSgArgs& a [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wg[32][36];
    threadgroup half Wu[32][36];
    threadgroup float ot[4][128];
    threadgroup uint tab[QM_TAB];
    qm_load_tab(tab, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int2 tl = tiles[tg.y];
    const int e = tl.x, row0 = tl.y, n0 = int(tg.x) * 32;
    const SxDesc d = desc[a.layer_base + e];
    device const uchar* body = d.ptr;
    switch (d.gu_code) {
        case 1: q4m_sg_gu_body<1>(body, XS, GU, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wg, Wu, ot, sg, lane, tid); break;
        case 2: q4m_sg_gu_body<2>(body, XS, GU, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wg, Wu, ot, sg, lane, tid); break;
        case 3: q4m_sg_gu_body<3>(body, XS, GU, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wg, Wu, ot, sg, lane, tid); break;
        case 4: q4m_sg_gu_body<4>(body, XS, GU, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wg, Wu, ot, sg, lane, tid); break;
        case 5: q4m_sg_gu_body<5>(body, XS, GU, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wg, Wu, ot, sg, lane, tid); break;
        case 6: q4m_sg_gu_body<6>(body, XS, GU, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wg, Wu, ot, sg, lane, tid); break;
        case 7: q4m_sg_gu_body<7>(body, XS, GU, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wg, Wu, ot, sg, lane, tid); break;
        default: q4m_sg_gu_body<8>(body, XS, GU, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wg, Wu, ot, sg, lane, tid); break;
    }
}

template <int CODE>
static inline void q4m_sg_dn_run(device const uchar* wbase, device const half* HS, device float* YE, int row0, int n0, int n_embd, int n_ff, int hl,
                                 threadgroup const uint* tab, threadgroup half (&Wd)[32][36], ushort sg, ushort tid) {
    const int rowb = (n_ff >> 8) * sk_sb_bytes(CODE);
    device const uchar* dbase = wbase + (ulong)n0 * rowb;
    simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int k0 = 0; k0 < n_ff; k0 += 32) {
        for (int it = int(tid); it < 256; it += 128) {
            const int n = it >> 3, kc = (it & 7) * 4;
            const int k = k0 + kc;
            device const uchar* bd = (dbase + (ulong)n * rowb) + (k >> 8) * sk_sb_bytes(CODE);
            const int j = k & 255;
            const float4 fd = qm_q4<CODE>(bd + 6, j, tab) * sk_eff(bd, j >> 6);
            Wd[kc + 0][n] = q4m_sg_hsat(fd.x); Wd[kc + 1][n] = q4m_sg_hsat(fd.y); Wd[kc + 2][n] = q4m_sg_hsat(fd.z); Wd[kc + 3][n] = q4m_sg_hsat(fd.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int scol = int(sg) * 8;
#pragma unroll
        for (int ks = 0; ks < 32; ks += 8) {
            simdgroup_half8x8 a0, a1, bd;
            simdgroup_load(a0, HS + (ulong)(row0 + 0) * n_ff + k0 + ks, ulong(n_ff));
            simdgroup_load(a1, HS + (ulong)(row0 + 8) * n_ff + k0 + ks, ulong(n_ff));
            simdgroup_load(bd, &Wd[ks][scol], 36ul);
            simdgroup_multiply_accumulate(c0, a0, bd, c0);
            simdgroup_multiply_accumulate(c1, a1, bd, c1);
            if (hl) {
                simdgroup_half8x8 al0, al1;
                simdgroup_load(al0, HS + (ulong)(hl + row0 + 0) * n_ff + k0 + ks, ulong(n_ff));
                simdgroup_load(al1, HS + (ulong)(hl + row0 + 8) * n_ff + k0 + ks, ulong(n_ff));
                simdgroup_multiply_accumulate(c0, al0, bd, c0);
                simdgroup_multiply_accumulate(c1, al1, bd, c1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c0, YE + (ulong)(row0 + 0) * n_embd + n0 + int(sg) * 8, ulong(n_embd));
    simdgroup_store(c1, YE + (ulong)(row0 + 8) * n_embd + n0 + int(sg) * 8, ulong(n_embd));
}

kernel void q4m_sg_dn(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const half* HS [[buffer(2)]],
                      device float* YE [[buffer(3)]], device const int2* tiles [[buffer(4)]], constant QmSgArgs& a [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wd[32][36];
    threadgroup uint tab[QM_TAB];
    qm_load_tab(tab, tid, 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int2 tl = tiles[tg.y];
    const int e = tl.x, row0 = tl.y, n0 = int(tg.x) * 32;
    const SxDesc d = desc[a.layer_base + e];
    device const uchar* wbase = d.ptr + (ulong)d.dn_off;
    switch (d.dn_code) {
        case 1: q4m_sg_dn_run<1>(wbase, HS, YE, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wd, sg, tid); break;
        case 2: q4m_sg_dn_run<2>(wbase, HS, YE, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wd, sg, tid); break;
        case 3: q4m_sg_dn_run<3>(wbase, HS, YE, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wd, sg, tid); break;
        case 4: q4m_sg_dn_run<4>(wbase, HS, YE, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wd, sg, tid); break;
        case 5: q4m_sg_dn_run<5>(wbase, HS, YE, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wd, sg, tid); break;
        case 6: q4m_sg_dn_run<6>(wbase, HS, YE, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wd, sg, tid); break;
        case 7: q4m_sg_dn_run<7>(wbase, HS, YE, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wd, sg, tid); break;
        default: q4m_sg_dn_run<8>(wbase, HS, YE, row0, n0, a.n_embd, a.n_ff, a.hl, tab, Wd, sg, tid); break;
    }
}

// Expert tap (STRATA_EXPERT_TAP, off by default): copies one layer's routed ids (moe_route's output, rewritten by every layer) into that
// layer's slice of a log buffer, so the host can see which experts each layer of the window used.  Reads ids only; writes nothing the
// window computes with.
kernel void q4m_xtap_ids(device const int* src [[buffer(0)]], device int* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < n) dst[gid] = src[gid];
}
