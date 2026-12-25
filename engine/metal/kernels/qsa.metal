// metal/kernels/qsa.metal - QSA (sparse full attention) decode for a window of tokens, between the projections.
// Contract of include/strata/kernels/qsa.hpp / qsa_select.hpp / qsa_decode_attn.hpp / kv_q8.hpp (the engine's
// native path), in a Metal layout (no paging: unified memory):
//
//   qsa_prep    per token t (cell pos0 + t): q heads rms_norm * q_norm, NEOX RoPE on 64 dims -> qcur;
//               k rms_norm * k_norm, RoPE -> int8 KV append (fp16 scale per 64 = fp16(amax/127), rint, clamp);
//               v -> int8 append; indexer q rms_norm * iq_norm, RoPE -> qidx.  The indexer KEYS (last
//               threadgroup, all window tokens in order): raw tail [cell % 4]; on a block completion
//               pooled[b] = rope(rms_norm(mean of the block's 4 raw keys) * ik_norm, pos of the block's first cell);
//               cell 0 also sets dead = rms_norm(raw) * ik_norm (the tail block's key).
//   qsa_score   per token, block b <= n_bid: sum over the 4 indexer heads of relu(qidx . key_b); key_b = pooled[b],
//               the tail block n_bid scores `dead` and gets +1e9 when it has cells.
//   qsa_topk    per token: width = min(n_kv, 2051) cells; n_kv <= 2051: all; else the width cells of largest
//               score (a cell inherits its block's), ties to the lowest cell, emitted ascending (radix select).
//   qsa_attn    split-K: (chunk of CH cells, kv head, token): 12 query heads; s = q.k / 16, chunk max m, sum l,
//               acc = p . v  -> partials
//   qsa_merge   per (head, token): log-sum-exp merge, * sigmoid(gate), written as prepared activations (xprep
//               planes) for attn_output.
//
// RoPE: cos/sin from a host table [pos][32] (double precision, as build_rope_table).

// QH, QKV: query heads and kv heads of the model (Flash-Next 24 / 2); the host prelude (geo.h) defines GEO_QH / GEO_QKV for another shape
#ifdef GEO_QH
#define QH GEO_QH
#else
#define QH 24
#endif
#ifdef GEO_QKV
#define QKV GEO_QKV
#else
#define QKV 2
#endif
#define QD 256
#define QROT 64
#define IH 4
#define ID 128
// the threadgroup of qsa_prep that does the indexer keys: after the q, k, v and indexer-q groups (Flash-Next 24 + 4 + 4)
#if defined(GEO_QH) || defined(GEO_QKV)
#define QSA_KEYS_ROW (QH + 2 * QKV + IH)
#else
#define QSA_KEYS_ROW 32
#endif
// QBUDGET: the selection budget in cells, indexer top_k + 3 (Flash-Next 2048 + 3); GEO_BUD from the host prelude for another top_k
#ifdef GEO_BUD
#define QBUDGET GEO_BUD
#else
#define QBUDGET 2051
#endif
#define QCH 64

#ifndef STRATA_XH16_DECL
#define STRATA_XH16_DECL
// STRATA_METAL_F16 (function constant 25): the window's x also as half planes, after the float planes and S16:
// [3][plane] halves - raw (IQ4_XS), x * 4^-(i % 4) (Q2_0), x * 2^-8 at odd i (the K-quants); idx = t * n + d, jj = d % 16
constant bool XH16 [[function_constant(25)]];
constant bool xh16 = is_function_constant_defined(XH16) && XH16;
static inline void put_x16(device float* xp, uint plane, uint idx, uint jj, float v) {
    device half* xh = (device half*)(xp + 4 * plane + plane / 16);
    const float q2b[4] = {1.0f, 0.25f, 0.0625f, 0.015625f};
    xh[idx] = half(v);
    xh[plane + idx] = half(v * q2b[jj & 3]);
    xh[2 * plane + idx] = half((jj & 1) ? v * 0.00390625f : v);
}
#endif

constant int QSA_NTOK [[function_constant(3)]];
// QSA_MROPE (function constant 24): interleaved M-RoPE (the vision path; strata/kernels/mrope.hpp, ggml IMROPE,
// sections 11/11/10): buffer 20 of qsa_prep is a table int32 [cells][3] (t, h, w), and rotary pair i (0..31) of the row
// at (pos_base + cell) rotates by the cos/sin table's row tab[(pos_base + cell) * 3 + i % 3] instead of its own -
// the pooled indexer keys too (position pos_base + 4 b of a block).  Off: exactly the plain RoPE.
constant bool QSA_MROPE [[function_constant(24)]];
constant bool qsa_mrope = is_function_constant_defined(QSA_MROPE) && QSA_MROPE;
constant bool QSA_NVFP4 [[function_constant(29)]];
constant bool qsa_nvfp4 = is_function_constant_defined(QSA_NVFP4) && QSA_NVFP4;
constant bool QSA_ROWS_C [[function_constant(30)]];
constant bool qsa_rows = is_function_constant_defined(QSA_ROWS_C) && QSA_ROWS_C;
constant uint QSA_RING_MASK [[function_constant(31)]];
constant uint qsa_ring_mask = is_function_constant_defined(QSA_RING_MASK) ? QSA_RING_MASK : 0u;

// Native NVFP4-G16 KV helpers (Qwen4-35B-A3B QAT format):
// 144 bytes/head for QD=256: [0..127] packed E2M1 nibbles (low=2*i, high=2*i+1), [128..143] 16 UE4M3FN scales.
#define QNV4_ROW 144u

constant float kNvfp4E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float nvfp4_e2m1_to_f32(uint nib) {
    return kNvfp4E2M1[nib & 15u];
}

static inline uint nvfp4_f32_to_e2m1(float x) {
    const uint sign = x < 0.0f ? 8u : 0u;
    const float a = fabs(x);
    uint mag;
    if (a <= 0.25f)      mag = 0u;
    else if (a < 0.75f)  mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f)  mag = 3u;
    else if (a <= 2.50f) mag = 4u;
    else if (a < 3.50f)  mag = 5u;
    else if (a <= 5.00f) mag = 6u;
    else                 mag = 7u;
    return sign | mag;
}

static inline float nvfp4_ue4m3_to_f32(uint c) {
    if (c == 0u || c >= 0x7Fu) return 0.0f;
    if (c < 8u) return float(c) * (1.0f / 512.0f);
    return as_type<float>((((c >> 3) + 120u) << 23) | ((c & 7u) << 20));
}

static inline uint nvfp4_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    if (x < 0.015625f) {
        const float v = x * 512.0f;
        int n = int(v);
        const float f = v - float(n);
        if (f > 0.5f || (f == 0.5f && (n & 1) != 0)) ++n;
        return uint(n);
    }
    const uint bits = as_type<uint>(x);
    const uint lsb = (bits >> 20) & 1u;
    const uint rounded = bits + (0x7FFFFu + lsb);
    const uint exp = ((rounded >> 23) & 0xFFu) - 120u;
    const uint mant = (rounded >> 20) & 7u;
    const uint code = (exp << 3) | mant;
    return code > 0x7Eu ? 0x7Eu : code;
}
// QSA_ROWS (function constant 30): the rows of the window are DIFFERENT sequences (batch slots), one token each, each at its own
// cell and in its own slot of the caches.  A buffer rinfo (uint) carries the strides between the slots' caches, in elements:
// [0] kq / vq (chars), [1] ksc / vsc (halves), [2] tail, [3] dead, [4] pooled (floats), [5] GDN state (floats), [6] conv history
// (floats, per slot and parity), [7] PLE history (floats); then row t at [8 + 4 t] = {slot, cell, history parity, M-RoPE}: with
// QSA_MROPE too, buffer 20 holds every slot's table and row t reads its own at offset M-RoPE (ints).  Off: exactly the
// plain kernels.

struct QsaArgs {
    uint pos0;        // the window's first cell (relative to the sequence)
    uint pos_base;    // absolute position of cell 0 (RoPE)
    uint max_cells;
    uint n_tok;
    float eps;
};

// cache layout per layer
//   kq/vq [cell][kv head][256] int8, ks/vs [cell][kv head][4] half
//   tail [4][128] f32 (slot = cell % 4), dead [128], pooled [max_cells / 4 + 1][128]

static inline float tg_sum256(float v, threadgroup float* part, ushort sg, ushort lane, ushort nsg) {
    v = simd_sum(v);
    if (lane == 0) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (int i = 0; i < nsg; ++i) t += part[i];
    // norm_rope stores its row and barriers immediately after this helper, which also protects
    // these partials from being reused by the next reduction.
    return t;
}

// one row (width w <= 256 = threads) : out = rope((rs * x) * g)  (RoPE on the first 64 dims, NEOX pairs i, i+32)
static inline float norm_rope(float x, float xhi_unused, device const float* g, threadgroup float* row,
                              threadgroup float* part, ushort tid, ushort sg, ushort lane, int w, float eps,
                              device const float2* cs, uint absp, bool rope, device const int* mtab) {
    const float ss = tg_sum256(tid < w ? x * x : 0.0f, part, sg, lane, 8);
    const float rs = rsqrt(ss / float(w) + eps);
    const float y = tid < w ? (rs * x) * g[tid] : 0.0f;
    row[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = y;
    if (rope && tid < QROT) {
        const int p = tid & 31;
        const uint pp = qsa_mrope ? uint(mtab[absp * 3 + uint(p % 3)]) : absp;
        const float2 c = cs[pp * 32 + p];
        const float a = row[p], b = row[p + 32];
        o = tid < 32 ? a * c.x - b * c.y : a * c.y + b * c.x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    (void)xhi_unused;
    return o;
}

// grid (QH + 2 QKV + IH + 1, n_tok): rows 0..QH-1 q heads, then the k heads, the v heads, the indexer q heads (Flash-Next: 24 / 2 / 2 / 4);
// threadgroup QH + 2 QKV + IH (32; y = 0) is the indexer-key threadgroup.  256 threads.
kernel void qsa_prep(device const float* qfull [[buffer(0)]], device const float* kcur [[buffer(1)]],
                     device const float* vcur [[buffer(2)]], device const float* iqraw [[buffer(3)]],
                     device const float* ikraw [[buffer(4)]], device const float* qn [[buffer(5)]],
                     device const float* kn [[buffer(6)]], device const float* iqn [[buffer(7)]],
                     device const float* ikn [[buffer(8)]], device const float2* cs [[buffer(9)]],
                     device float* qcur [[buffer(10)]], device float* qidx [[buffer(11)]],
                     device char* kq [[buffer(12)]], device char* vq [[buffer(13)]], device half* ksc [[buffer(14)]],
                     device half* vsc [[buffer(15)]], device float* tail [[buffer(16)]], device float* dead [[buffer(17)]],
                     device half* pooled [[buffer(18)]], constant QsaArgs& a [[buffer(19)]],
                     device const int* mtab [[buffer(20)]],
                     device const uint* rinfo [[buffer(21), function_constant(qsa_rows)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup float row[256];
    threadgroup float amax[8];
    const int r = int(tg.x);
    if (r == QSA_KEYS_ROW) {
        // the indexer keys, every window token in order (only threadgroup (32, 0) works)
        if (tg.y != 0) return;
        if (qsa_rows && a.max_cells <= 1024u) return;   // sliding-ring MTP layer has no indexer
        for (int t = 0; t < int(a.n_tok); ++t) {
            uint cell = a.pos0 + uint(t);
            device float* tail_t = tail; device float* dead_t = dead; device half* pooled_t = pooled;
            device const int* mt = mtab;
            if (qsa_rows) {
                const ulong sl = rinfo[8 + 4 * t];
                cell = rinfo[8 + 4 * t + 1];
                tail_t = tail + sl * rinfo[2]; dead_t = dead + sl * rinfo[3]; pooled_t = pooled + sl * rinfo[4];
                mt = mtab + rinfo[8 + 4 * t + 3];
            }
            const float x = tid < ID ? ikraw[t * ID + tid] : 0.0f;
            if (tid < ID) tail_t[(cell & 31u) * ID + tid] = x;
            threadgroup_barrier(mem_flags::mem_device);
            if (cell == 0) {
                const float o = norm_rope(x, 0.0f, ikn, row, part, tid, sg, lane, ID, a.eps, cs, 0, false, mt);
                if (tid < ID) dead_t[tid] = o;
            }
            if ((cell & 3) == 3) {
                const uint b0 = cell & 28u;
                float m = 0.0f;
                if (tid < ID) m = (((tail_t[(b0 + 0) * ID + tid] + tail_t[(b0 + 1) * ID + tid]) + tail_t[(b0 + 2) * ID + tid]) + tail_t[(b0 + 3) * ID + tid]) * 0.25f;
                const uint b = cell >> 2;
                const float o = norm_rope(m, 0.0f, ikn, row, part, tid, sg, lane, ID, a.eps, cs, a.pos_base + 4 * b, true, mt);
                if (tid < ID) pooled_t[b * ID + tid] = half(o);
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        return;
    }
    const int t = int(tg.y);
    const uint cell = qsa_rows ? rinfo[8 + 4 * t + 1] : a.pos0 + uint(t), absp = a.pos_base + cell;
    device char* kqr = kq; device char* vqr = vq; device half* kscr = ksc; device half* vscr = vsc;
    device const int* mt = mtab;
    if (qsa_rows) {
        const ulong sl = rinfo[8 + 4 * t];
        kqr = kq + sl * rinfo[0]; vqr = vq + sl * rinfo[0]; kscr = ksc + sl * rinfo[1]; vscr = vsc + sl * rinfo[1];
        mt = mtab + rinfo[8 + 4 * t + 3];
    }
    if (r < QH) {
        const float x = qfull[(t * QH + r) * 2 * QD + tid];
        const float o = norm_rope(x, 0.0f, qn, row, part, tid, sg, lane, QD, a.eps, cs, absp, true, mt);
        qcur[(t * QH + r) * QD + tid] = o;
    } else if (r < QH + 2 * QKV) {
        const bool isv = r >= QH + QKV;
        const int h = r - QH - (isv ? QKV : 0);
        float x = (isv ? vcur : kcur)[(t * QKV + h) * QD + tid];
        if (!isv) x = norm_rope(x, 0.0f, kn, row, part, tid, sg, lane, QD, a.eps, cs, absp, true, mt);
        const uint wcell = qsa_ring_mask ? (cell & qsa_ring_mask)
                         : ((qsa_rows && a.max_cells > 0u && a.max_cells <= 1024u) ? (cell % a.max_cells) : cell);
        const uint rowi = wcell * QKV + uint(h);
        if (qsa_nvfp4) {
            // 16-element sub-block max within each 32-lane simdgroup (no TG barrier needed)
            float am = fabs(x);
            am = max(am, simd_shuffle_xor(am, 8));
            am = max(am, simd_shuffle_xor(am, 4));
            am = max(am, simd_shuffle_xor(am, 2));
            am = max(am, simd_shuffle_xor(am, 1));
            const uint sc = nvfp4_f32_to_ue4m3(am * (1.0f / 6.0f));
            const float sf = nvfp4_ue4m3_to_f32(sc);
            const uint q = nvfp4_f32_to_e2m1(sf > 0.0f ? (x / sf) : 0.0f);
            const uint q_hi = simd_shuffle_xor(q, 1);
            device uchar* dst = (device uchar*)(isv ? vqr : kqr) + ulong(rowi) * QNV4_ROW;
            if ((tid & 1) == 0) dst[tid >> 1] = uchar(q | (q_hi << 4));
            if ((tid & 15) == 0) dst[(QD / 2) + (tid >> 4)] = uchar(sc);
        } else {
            // int8 with an fp16 scale per 64 values: groups = simdgroup pairs (64 threads)
            float m = simd_max(fabs(x));
            if (lane == 0) amax[sg] = m;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int g = tid >> 6;
            m = max(amax[2 * g], amax[2 * g + 1]);
            const half sh = half(m / 127.0f);
            const float sf = float(sh);
            int q = 0;
            if (sf > 0.0f) q = clamp(int(rint(x / sf)), -127, 127);
            (isv ? vqr : kqr)[ulong(rowi) * QD + tid] = char(q);
            if ((tid & 63) == 0) (isv ? vscr : kscr)[ulong(rowi) * 4 + g] = sh;
        }
    } else {
        const int h = r - QH - 2 * QKV;
        const float x = tid < ID ? iqraw[(t * IH + h) * ID + tid] : 0.0f;
        const float o = norm_rope(x, 0.0f, iqn, row, part, tid, sg, lane, ID, a.eps, cs, absp, true, mt);
        if (tid < ID) qidx[(t * IH + h) * ID + tid] = o;
    }
}

// scores [n_tok][max_blocks]; grid (ceil(max_blocks / 8), n_tok), 256 threads: a simdgroup per block.
kernel void qsa_score(device const float* qidx [[buffer(0)]], device const half* pooled [[buffer(1)]],
                      device const float* dead [[buffer(2)]], device float* scores [[buffer(3)]],
                      constant QsaArgs& a [[buffer(4)]],
                      device const uint* rinfo [[buffer(5), function_constant(qsa_rows)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    const int t = int(tg.y);
    const uint n_kv = (qsa_rows ? rinfo[8 + 4 * t + 1] : a.pos0 + uint(t)) + 1, n_bid = n_kv >> 2;
    const uint b = tg.x * 8 + sg;
    if (b > n_bid) return;
    device const half* pooled_s = pooled; device const float* dead_s = dead;
    if (qsa_rows) { const ulong sl = rinfo[8 + 4 * t]; pooled_s = pooled + sl * rinfo[4]; dead_s = dead + sl * rinfo[3]; }
    float k[4];
    if (b == n_bid) {
        for (int i = 0; i < 4; ++i) k[i] = dead_s[lane + 32 * i];
    } else {
        device const half* key = pooled_s + b * ID;
        for (int i = 0; i < 4; ++i) k[i] = float(key[lane + 32 * i]);
    }
    float s = 0.0f;
    for (int h = 0; h < IH; ++h) {
        float d = 0.0f;
        for (int i = 0; i < 4; ++i) d = fma(qidx[(t * IH + h) * ID + lane + 32 * i], k[i], d);
        d = simd_sum(d);
        s += max(d, 0.0f);
    }
    if (b == n_bid && (n_kv & 3) != 0) s += 1e9f;
    if (lane == 0) scores[uint(t) * (a.max_cells / 4 + 2) + b] = s;
}

// qsa_score for a window's rows at once: a simdgroup per block reads the block's key ONCE and scores it for
// every row of the window (qsa_score read the whole pooled table once a row).  Each (row, block) score is qsa_score's own
// arithmetic in the same order, so the scores are bitwise the same.  grid (ceil(max blocks / 8), 1), 256 threads.  Not for
// the batch rows (rinfo: a slot's own pooled table per row): those keep qsa_score.
kernel void qsa_score_t(device const float* qidx [[buffer(0)]], device const half* pooled [[buffer(1)]],
                        device const float* dead [[buffer(2)]], device float* scores [[buffer(3)]],
                        constant QsaArgs& a [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    const uint b = tg.x * 8 + sg;
    const uint nt = a.n_tok, last_bid = (a.pos0 + nt) >> 2;   // the last row's n_bid: no row scores a block past it
    if (b > last_bid) return;
    float kp[4] = {0.0f, 0.0f, 0.0f, 0.0f}, kd[4];
    if (b < last_bid)   // some row reads block b from the pooled table
        for (int i = 0; i < 4; ++i) kp[i] = float(pooled[b * ID + lane + 32 * i]);
    if (b >= ((a.pos0 + 1) >> 2))   // some row's tail block (the dead key): only the last few blocks
        for (int i = 0; i < 4; ++i) kd[i] = dead[lane + 32 * i];
    const uint stride = a.max_cells / 4 + 2;
    for (uint t = 0; t < nt; ++t) {
        const uint n_kv = a.pos0 + t + 1, n_bid = n_kv >> 2;
        if (b > n_bid) continue;
        const bool tail = b == n_bid;
        float s = 0.0f;
        for (int h = 0; h < IH; ++h) {
            float d = 0.0f;
            for (int i = 0; i < 4; ++i) d = fma(qidx[(t * IH + h) * ID + lane + 32 * i], tail ? kd[i] : kp[i], d);
            d = simd_sum(d);
            s += max(d, 0.0f);
        }
        if (tail && (n_kv & 3) != 0) s += 1e9f;
        if (lane == 0) scores[t * stride + b] = s;
    }
}

// ids [n_tok][QBUDGET], ascending.  One threadgroup of 1024 threads per token.  Order key of a float: larger score =
// larger key; a radix select (4 passes of 8 bits) over the blocks with weights = their cell counts finds the
// threshold key T and how many cells with key == T to take (the lowest cells first).
static inline uint okey(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
kernel void qsa_topk(device const float* scores [[buffer(0)]], device int* ids [[buffer(1)]],
                     constant QsaArgs& a [[buffer(2)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sel[4];
    threadgroup uint pref[32];
    const int t = int(tg.x);
    const uint n_kv = a.pos0 + uint(t) + 1, n_bid = n_kv >> 2, nb = n_bid + 1;
    device int* out = ids + t * QBUDGET;
    device const float* sc = scores + uint(t) * (a.max_cells / 4 + 2);
    if (n_kv <= QBUDGET) {
        for (uint c = tid; c < n_kv; c += 1024) out[c] = int(c);
        return;
    }
    // radix select of the `need`-th largest cell key
    uint prefix = 0, pmask = 0, need = QBUDGET;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tid; b < nb; b += 1024) {
            const uint k = okey(sc[b]);
            if ((k & pmask) == prefix) {
                const uint w = b < n_bid ? 4u : (n_kv & 3u);
                if (w) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], w, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint acc = 0, d = 0;
            for (int v = 255; v >= 0; --v) {
                const uint h = atomic_load_explicit(&hist[v], memory_order_relaxed);
                if (acc + h >= need) { d = uint(v); break; }
                acc += h;
            }
            sel[0] = d;
            sel[1] = need - acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sel[0] << shift;
        pmask |= 255u << shift;
        need = sel[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // T = prefix; take every cell with key > T and the first `need` cells (lowest index) with key == T, ascending.
    // Pass over blocks in order of index with a prefix scan of each block's selected cell count.
    const uint T = prefix;
    uint base = 0, eq_taken = 0;
    for (uint b0 = 0; b0 < nb; b0 += 1024) {
        const uint b = b0 + tid;
        uint w = 0, weq = 0;
        if (b < nb) {
            const uint k = okey(sc[b]);
            const uint cells = b < n_bid ? 4u : (n_kv & 3u);
            if (k > T) w = cells;
            else if (k == T) weq = cells;
        }
        // equal-key cells: the lowest first, `need` of them in total
        const uint eq_before = simd_prefix_exclusive_sum(weq);
        if (lane == 31) pref[sg] = eq_before + weq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_sg = 0;
        for (int i = 0; i < int(sg); ++i) eq_sg += pref[i];
        uint eq_tot = 0;
        for (int i = 0; i < 32; ++i) eq_tot += pref[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint eq0 = eq_taken + eq_sg + eq_before;
        uint take_eq = 0;
        if (weq && eq0 < need) take_eq = min(weq, need - eq0);
        const uint mine = w + take_eq;
        const uint before = simd_prefix_exclusive_sum(mine);
        if (lane == 31) pref[sg] = before + mine;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint off = base;
        for (int i = 0; i < int(sg); ++i) off += pref[i];
        uint tot = 0;
        for (int i = 0; i < 32; ++i) tot += pref[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        off += before;
        for (uint c = 0; c < mine; ++c) out[off + c] = int(4 * b + c);
        base += tot;
        eq_taken += eq_tot;
    }
}

// partials: [n_tok][chunks][QH][QD + 2] (acc, then m, l).  grid (chunks, QKV, n_tok), 256 threads.
kernel void qsa_attn(device const float* qcur [[buffer(0)]], device const char* kq [[buffer(1)]],
                     device const char* vq [[buffer(2)]], device const half* ksc [[buffer(3)]],
                     device const half* vsc [[buffer(4)]], device const int* ids [[buffer(5)]],
                     device float* part [[buffer(6)]], constant QsaArgs& a [[buffer(7)]],
                     device const uint* rinfo [[buffer(8), function_constant(qsa_rows)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int HPG = QH / QKV;   // query heads per kv head
    static_assert(QH % QKV == 0 && QH / QKV <= 16, "heads per kv head: at most 16 (tile rows / simdgroup lanes)");
    // qs swizzled as [HPG][8][32] so lane reads qs[h][slot][lane] with zero bank conflicts; ks/vs staged once per chunk
    threadgroup float qs[HPG][8][32];
    threadgroup float s[HPG][QCH];
    threadgroup int cid[QCH];
    threadgroup float ks[QCH][4];
    threadgroup float vs[QCH][4];
    const int chunk = int(tg.x), g = int(tg.y), t = int(tg.z);
    const uint n_kv = (qsa_rows ? rinfo[8 + 4 * t + 1] : a.pos0 + uint(t)) + 1, width = min(n_kv, uint(QBUDGET));
    if (qsa_rows) { const ulong sl = rinfo[8 + 4 * t]; kq += sl * rinfo[0]; vq += sl * rinfo[0]; ksc += sl * rinfo[1]; vsc += sl * rinfo[1]; }
    const int c0 = chunk * QCH;
    const int nchunks = (QBUDGET + QCH - 1) / QCH;
    device float* pp = part + ((uint(t) * nchunks + chunk) * QH) * (QD + 2);
    if (uint(c0) >= width) {
        // an empty chunk: m = -inf, l = 0 (the merge skips it)
        for (int h = 0; h < HPG; ++h)
            if (tid == 0) { pp[(g * HPG + h) * (QD + 2) + QD] = -INFINITY; pp[(g * HPG + h) * (QD + 2) + QD + 1] = 0.0f; }
        return;
    }
    const int nc = min(QCH, int(width) - c0);
    // Map tid -> (slot, qlane) where lane l owns dims 4*l..4*l+3 (slots 0..3) and 128+4*l..128+4*l+3 (slots 4..7)
    const int q_slot = ((tid >> 7) << 2) | (tid & 3);
    const int q_lane = (tid & 127) >> 2;
    for (int h = 0; h < HPG; ++h) qs[h][q_slot][q_lane] = qcur[(t * QH + g * HPG + h) * QD + tid];
    if (qsa_nvfp4) {
        if (tid < QCH) cid[tid] = tid < nc ? ids[t * QBUDGET + c0 + tid] : 0;
    } else {
        for (int i = tid; i < QCH * 4; i += 256) {
            const int c = i >> 2, sb = i & 3;
            const int id = c < nc ? ids[t * QBUDGET + c0 + c] : 0;
            if (sb == 0) cid[c] = id;
            const uint rowi = uint(id) * QKV + uint(g);
            ks[c][sb] = float(ksc[ulong(rowi) * 4 + sb]);
            vs[c][sb] = float(vsc[ulong(rowi) * 4 + sb]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // scores: simdgroup sg takes cells sg, sg + 8, ...; each lane covers dims 4*lane..4*lane+3 and 128+4*lane..128+4*lane+3
    const int ksb0 = lane >> 4, ksb1 = 2 + (lane >> 4);
    for (int c = sg; c < nc; c += 8) {
        const uint rowi = uint(cid[c]) * QKV + uint(g);
        float4 k0, k1;
        if (qsa_nvfp4) {
            device const uchar* rowp = (device const uchar*)kq + ulong(rowi) * QNV4_ROW;
            const uchar2 b0 = *(device const uchar2*)(rowp + lane * 2);
            const uchar2 b1 = *(device const uchar2*)(rowp + 64 + lane * 2);
            const float scl0 = nvfp4_ue4m3_to_f32(rowp[(QD / 2) + (lane >> 2)]);
            const float scl1 = nvfp4_ue4m3_to_f32(rowp[(QD / 2) + 8 + (lane >> 2)]);
            k0 = float4(nvfp4_e2m1_to_f32(b0.x & 15u), nvfp4_e2m1_to_f32(b0.x >> 4),
                        nvfp4_e2m1_to_f32(b0.y & 15u), nvfp4_e2m1_to_f32(b0.y >> 4)) * scl0;
            k1 = float4(nvfp4_e2m1_to_f32(b1.x & 15u), nvfp4_e2m1_to_f32(b1.x >> 4),
                        nvfp4_e2m1_to_f32(b1.y & 15u), nvfp4_e2m1_to_f32(b1.y >> 4)) * scl1;
        } else {
            device const char* kr = kq + ulong(rowi) * QD;
            k0 = float4(*(device const char4*)(kr + lane * 4)) * ks[c][ksb0];
            k1 = float4(*(device const char4*)(kr + 128 + lane * 4)) * ks[c][ksb1];
        }
        for (int h = 0; h < HPG; ++h) {
            float d = fma(qs[h][0][lane], k0.x, 0.0f);
            d = fma(qs[h][1][lane], k0.y, d);
            d = fma(qs[h][2][lane], k0.z, d);
            d = fma(qs[h][3][lane], k0.w, d);
            d = fma(qs[h][4][lane], k1.x, d);
            d = fma(qs[h][5][lane], k1.y, d);
            d = fma(qs[h][6][lane], k1.z, d);
            d = fma(qs[h][7][lane], k1.w, d);
            d = simd_sum(d);
            if (lane == 0) s[h][c] = d * 0.0625f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // per head: max, exp, sum (simdgroup h % 8 handles heads h, h + 8)
    threadgroup float mh[HPG], lh[HPG];
    for (int h = sg; h < HPG; h += 8) {
        float m = -INFINITY;
        for (int c = lane; c < nc; c += 32) m = max(m, s[h][c]);
        m = simd_max(m);
        float l = 0.0f;
        for (int c = lane; c < nc; c += 32) {
            const float p = exp(s[h][c] - m);
            s[h][c] = p;
            l += p;
        }
        l = simd_sum(l);
        if (lane == 0) { mh[h] = m; lh[h] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // acc[h][j] = sum_c p[h][c] v[c][j]: thread = dim j; unrolled x4 to overlap vq loads & use staged vs
    const int vsb = tid >> 6;
    float acc[HPG];
    for (int h = 0; h < HPG; ++h) acc[h] = 0.0f;
    int c = 0;
    if (qsa_nvfp4) {
        const uint bidx = tid >> 1, sidx = (QD / 2) + (tid >> 4), hi = tid & 1;
        for (; c + 3 < nc; c += 4) {
            device const uchar* p0 = (device const uchar*)vq + ulong(uint(cid[c])     * QKV + uint(g)) * QNV4_ROW;
            device const uchar* p1 = (device const uchar*)vq + ulong(uint(cid[c + 1]) * QKV + uint(g)) * QNV4_ROW;
            device const uchar* p2 = (device const uchar*)vq + ulong(uint(cid[c + 2]) * QKV + uint(g)) * QNV4_ROW;
            device const uchar* p3 = (device const uchar*)vq + ulong(uint(cid[c + 3]) * QKV + uint(g)) * QNV4_ROW;
            const float v0 = nvfp4_e2m1_to_f32(hi ? (p0[bidx] >> 4) : (p0[bidx] & 15u)) * nvfp4_ue4m3_to_f32(p0[sidx]);
            const float v1 = nvfp4_e2m1_to_f32(hi ? (p1[bidx] >> 4) : (p1[bidx] & 15u)) * nvfp4_ue4m3_to_f32(p1[sidx]);
            const float v2 = nvfp4_e2m1_to_f32(hi ? (p2[bidx] >> 4) : (p2[bidx] & 15u)) * nvfp4_ue4m3_to_f32(p2[sidx]);
            const float v3 = nvfp4_e2m1_to_f32(hi ? (p3[bidx] >> 4) : (p3[bidx] & 15u)) * nvfp4_ue4m3_to_f32(p3[sidx]);
            for (int h = 0; h < HPG; ++h) {
                const float4 sv = *(threadgroup const float4*)(&s[h][c]);
                acc[h] = fma(sv.x, v0, acc[h]);
                acc[h] = fma(sv.y, v1, acc[h]);
                acc[h] = fma(sv.z, v2, acc[h]);
                acc[h] = fma(sv.w, v3, acc[h]);
            }
        }
        for (; c < nc; ++c) {
            device const uchar* rp = (device const uchar*)vq + ulong(uint(cid[c]) * QKV + uint(g)) * QNV4_ROW;
            const float v = nvfp4_e2m1_to_f32(hi ? (rp[bidx] >> 4) : (rp[bidx] & 15u)) * nvfp4_ue4m3_to_f32(rp[sidx]);
            for (int h = 0; h < HPG; ++h) acc[h] = fma(s[h][c], v, acc[h]);
        }
    } else {
        for (; c + 3 < nc; c += 4) {
            const uint r0 = uint(cid[c]) * QKV + uint(g);
            const uint r1 = uint(cid[c + 1]) * QKV + uint(g);
            const uint r2 = uint(cid[c + 2]) * QKV + uint(g);
            const uint r3 = uint(cid[c + 3]) * QKV + uint(g);
            const float v0 = float(vq[ulong(r0) * QD + tid]) * vs[c][vsb];
            const float v1 = float(vq[ulong(r1) * QD + tid]) * vs[c + 1][vsb];
            const float v2 = float(vq[ulong(r2) * QD + tid]) * vs[c + 2][vsb];
            const float v3 = float(vq[ulong(r3) * QD + tid]) * vs[c + 3][vsb];
            for (int h = 0; h < HPG; ++h) {
                const float4 sv = *(threadgroup const float4*)(&s[h][c]);
                acc[h] = fma(sv.x, v0, acc[h]);
                acc[h] = fma(sv.y, v1, acc[h]);
                acc[h] = fma(sv.z, v2, acc[h]);
                acc[h] = fma(sv.w, v3, acc[h]);
            }
        }
        for (; c < nc; ++c) {
            const uint rowi = uint(cid[c]) * QKV + uint(g);
            const float v = float(vq[ulong(rowi) * QD + tid]) * vs[c][vsb];
            for (int h = 0; h < HPG; ++h) acc[h] = fma(s[h][c], v, acc[h]);
        }
    }
    for (int h = 0; h < HPG; ++h) {
        device float* o = pp + (g * HPG + h) * (QD + 2);
        o[tid] = acc[h];
        if (tid == 0) { o[QD] = mh[h]; o[QD + 1] = lh[h]; }
    }
}

// grid (QH, n_tok), 256 threads: out = merge * sigmoid(gate), as prepared activations of n = QH * QD per token
kernel void qsa_merge(device const float* part [[buffer(0)]], device const float* qfull [[buffer(1)]],
                      device float* xp [[buffer(2)]], constant QsaArgs& a [[buffer(3)]],
                      device const uint* rinfo [[buffer(4), function_constant(qsa_rows)]],
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int MAXCHUNKS = (QBUDGET + QCH - 1) / QCH;
    threadgroup float2 ebuf[8][MAXCHUNKS];
    threadgroup float msum[256];
    const int h = int(tg.x), t = int(tg.y);
    const int nchunks = (QBUDGET + QCH - 1) / QCH;
    const uint n_kv = (qsa_rows ? rinfo[8 + 4 * t + 1] : a.pos0 + uint(t)) + 1, width = min(n_kv, uint(QBUDGET));
    const int nc = int((width + QCH - 1) / QCH);
    device const float* pp = part + (uint(t) * nchunks * QH + uint(h)) * (QD + 2);
    // One lane per chunk computes exp(chunk_max - M); the subgroup shares those exact values
    // between the serial denominator and the per-dimension output accumulation.
    float M = -INFINITY;
    for (int k = int(lane); k < nc; k += 32) M = max(M, pp[k * QH * (QD + 2) + QD]);
    M = simd_max(M);
    for (int k = int(lane); k < nc; k += 32) {
        device const float* q = pp + k * QH * (QD + 2);
        ebuf[sg][k] = float2(exp(q[QD] - M), q[QD + 1]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float L = 0.0f;
    if (lane == 0)
        for (int k = 0; k < nc; ++k) L = fma(ebuf[sg][k].y, ebuf[sg][k].x, L);
    L = simd_shuffle(L, 0);
    float o = 0.0f;
    for (int k = 0; k < nc; ++k) {
        device const float* q = pp + k * QH * (QD + 2);
        o = fma(q[tid], ebuf[sg][k].x, o);
    }
    // An empty row leaves M at -INFINITY (the sentinel qsa_attn writes for a chunk with no cells), so every e and L
    // are NaN; a bare divide then writes a canonical qNaN into xp and from there into the residual stream.  Nothing
    // to attend to means zero, which is what the rest of the path assumes.  (L > 0 is false for NaN as well.)
    o = (L > 0.0f) ? o / L : 0.0f;
    const float gate = qfull[(t * QH + h) * 2 * QD + QD + tid];
    const float y = o * (1.0f / (1.0f + exp(-gate)));
    // prepared planes (xprep layout) of the n = QH * QD vector
    const uint n = QH * QD, plane = a.n_tok * n, d = uint(h) * QD + tid;
    const int j = tid & 15;
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    device float* raw = xp + uint(t) * n + d;
    raw[0] = y;
    raw[plane] = y * q2s[j & 7];
    raw[2 * plane] = y * p4s[j & 3];
    raw[3 * plane] = (j & 1) ? y * 0.00390625f : y;
    if (xh16) put_x16(xp, plane, uint(t) * n + d, j, y);
    msum[tid] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j == 0) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < 16; k += 2) { s0 += msum[tid + k]; s1 += msum[tid + k + 1]; }
        xp[4 * plane + uint(t) * (n / 16) + d / 16] = s0 + s1;
    }
}
