// engine/metal/src/hy4flash_gguf/msl/hy4_flash_units.metal - the dot of one unit with the window's tokens, for the formats of this
// engine (F32, BF16, Q8_0, Q3_K, Q4_K, Q6_K, IQ2_XXS).  After hy4_flash_quant.metal.
//
// The structure is the shared units.metal's (its decode-once-apply-to-every-token design, kept so the numerics of the
// hy4-flash kernels do not move); the format facts below are written from FORMAT-SPEC.md.
//
// X<F>::load(xrow, u, xs, xsum) prepares unit u's x slice of one token (xrow = the token's row start), once per unit
// and shared by every weight row the lane reads: the UNIT x values in the order the decoder produces weights, and
// up to two partial sums (for the formats with an offset or a min).  Where the codes are read with the mask trick
// (an AND keeps a field in place, so the code arrives multiplied by 2^k), the x values are pre-scaled by 2^-k here:
// exact in float.

// the threadgroup-memory form (x staged once per threadgroup; the same values)
static inline void load16(threadgroup const float* p, thread float* xs) {
    threadgroup const float4* v = (threadgroup const float4*)p;
    for (int j = 0; j < 4; ++j) {
        const float4 a = v[j];
        xs[4 * j] = a.x;
        xs[4 * j + 1] = a.y;
        xs[4 * j + 2] = a.z;
        xs[4 * j + 3] = a.w;
    }
}
static inline void load16(device const float* p, thread float* xs) {
    device const float4* v = (device const float4*)p;
    for (int j = 0; j < 4; ++j) {
        const float4 a = v[j];
        xs[4 * j] = a.x;
        xs[4 * j + 1] = a.y;
        xs[4 * j + 2] = a.z;
        xs[4 * j + 3] = a.w;
    }
}

// ---- prepared x (xprep): XP holds, per token row of n floats, four planes
//   0  raw      x                     (the formats without the mask trick: F32, BF16, Q8_0, IQ2_XXS)
//   1  (unused) x * 4^-(i % 8)        (kept so the plane layout of the host's xprep_floats does not change)
//   2  P4       x * 2^-(8 (i % 4))    (Q4_K: byte fields in place in a 32-bit word)
//   3  P2       x * 2^-(8 (i % 2))    (Q6_K, Q3_K: byte fields in place in a 16-bit word)
// and S16 = the sum of every 16 consecutive raw x (the formats with an offset or a min).

// X<F>::load(xp, s16, u, xs, xsum): unit u's prepared x (xp = the token's row of the format's plane, s16 = its sums)
template <int F> struct X {
    template <typename P> static inline void load(P xp, P, int u, thread float* xs, thread float* xsum) {
        constexpr int UNIT = fmt<F>::UNIT;
        for (int k = 0; k < UNIT; k += 16) load16(xp + u * UNIT + k, xs + k);
        xsum[0] = xsum[1] = 0.0f;
    }
};
// Q4_K: unit (block b, chunk c, half m) = u, run0 at 256b + 64c + 16m, run1 = run0 + 32
template <> struct X<T_Q4_K> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        const int p0 = 256 * (u >> 3) + 64 * ((u >> 1) & 3) + 16 * (u & 1);
        load16(xp + p0, xs);
        load16(xp + p0 + 32, xs + 16);
        xsum[0] = s16[p0 >> 4];
        xsum[1] = s16[(p0 >> 4) + 2];
    }
};
// Q6_K: unit (block b, half n, m, p): run0 at 256b + 128n + 32p + 16m, run1 = run0 + 64
template <> struct X<T_Q6_K> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        const int p0 = 256 * (u >> 3) + 128 * ((u >> 2) & 1) + 32 * (u & 1) + 16 * ((u >> 1) & 1);
        load16(xp + p0, xs);
        load16(xp + p0 + 64, xs + 16);
        xsum[0] = s16[p0 >> 4];
        xsum[1] = s16[(p0 >> 4) + 4];
    }
};
// Q3_K: 32 contiguous, sums per 16
template <> struct X<T_Q3_K> {
    template <typename P> static inline void load(P xp, P s16, int u, thread float* xs, thread float* xsum) {
        load16(xp + 32 * u, xs);
        load16(xp + 32 * u + 16, xs + 16);
        xsum[0] = s16[2 * u];
        xsum[1] = s16[2 * u + 1];
    }
};

// xprep: one thread per 16 consecutive values of one token row; XP = [4 planes][n_tok][n] then S16 [n_tok][n / 16]
kernel void xprep(device const float* x [[buffer(0)]], device float* xp [[buffer(1)]], constant uint& n [[buffer(2)]],
                  constant uint& n_tok [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const uint per = n / 16;
    if (gid >= per * n_tok) return;
    const uint t = gid / per, i = gid % per;
    device const float* src = x + t * n + 16 * i;
    const uint plane = n_tok * n;
    device float* raw = xp + t * n + 16 * i;
    float v[16];
    load16(src, v);
    float s0 = 0, s1 = 0;
    for (int j = 0; j < 16; j += 2) { s0 += v[j]; s1 += v[j + 1]; }
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    for (int j = 0; j < 16; ++j) {
        raw[j] = v[j];
        raw[plane + j] = v[j] * q2s[j & 7];
        raw[2 * plane + j] = v[j] * p4s[j & 3];
        raw[3 * plane + j] = (j & 1) ? v[j] * 0.00390625f : v[j];
    }
    xp[4 * plane + t * per + i] = s0 + s1;
}

// xprep_strided: same as xprep but reads token rows at arbitrary float stride `x_stride` (for DenseGemvF32 on Q3_K/Q4_K/Q6_K).
kernel void xprep_strided(device const float* x [[buffer(0)]], device float* xp [[buffer(1)]],
                          constant uint& n [[buffer(2)]], constant uint& n_tok [[buffer(3)]],
                          constant uint& x_stride [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const uint per = n / 16;
    if (gid >= per * n_tok) return;
    const uint t = gid / per, i = gid % per;
    device const float* src = x + (ulong)t * x_stride + 16 * i;
    const uint plane = n_tok * n;
    device float* raw = xp + t * n + 16 * i;
    float v[16];
    for (int j = 0; j < 16; ++j) v[j] = src[j];
    float s0 = 0, s1 = 0;
    for (int j = 0; j < 16; j += 2) { s0 += v[j]; s1 += v[j + 1]; }
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    for (int j = 0; j < 16; ++j) {
        raw[j] = v[j];
        raw[plane + j] = v[j] * q2s[j & 7];
        raw[2 * plane + j] = v[j] * p4s[j & 3];
        raw[3 * plane + j] = (j & 1) ? v[j] * 0.00390625f : v[j];
    }
    xp[4 * plane + t * per + i] = s0 + s1;
}

// ---- decoders: Dec<F>::run(row, u, q, sc) decodes unit u of a row into q[UNIT] and sc = (d1, d2, m1, m2), so that
// for any token: dot = d1 * sum_{j < UNIT/2} q[j] xs[j] + d2 * sum_{j >= UNIT/2} q[j] xs[j] - (m1 xsum0 + m2 xsum1)
// with xs, xsum from X<F>::load.  A unit's weights are decoded once per row and applied to every token.
// The generic one is for the formats with a deq<F> (Q8_0, IQ2_XXS): one scale for the whole unit.
template <int F> struct Dec {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint* tab) {
        constexpr int UNIT = fmt<F>::UNIT, UPB = fmt<F>::QK / UNIT;
        const float s = deq<F>(row + (u / UPB) * fmt<F>::BB, u % UPB, q, tab);
        sc = float4(s, s, 0.0f, 0.0f);
    }
};

// Q4_K (sec. 3): the 12 scale bytes pack eight 6-bit scales and eight 6-bit minimums.  j < 4: low 6 bits of scales[j] and
// scales[j + 4]; j >= 4: the low (high) nibble of scales[j + 4] plus 16 x the top 2 bits of scales[j - 4] (scales[j]).
static inline void q4k_scale_min(int j, device const uchar* s, thread float& sc, thread float& mn) {
    if (j < 4) {
        sc = float(s[j] & 63);
        mn = float(s[j + 4] & 63);
    } else {
        sc = float((s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4));
        mn = float((s[j + 4] >> 4) | ((s[j] >> 6) << 4));
    }
}
// four / two bytes of a word, each still in its byte position (the mask trick: the code arrives times 2^(8 k))
static inline void bytes4(uint w, thread float* q) {
    q[0] = float(w & 0xFFu);
    q[1] = float(w & 0xFF00u);
    q[2] = float(w & 0xFF0000u);
    q[3] = float(w & 0xFF000000u);
}
static inline void bytes2(ushort w, thread float* q) {
    q[0] = float(w & 0xFF);
    q[1] = float(w & 0xFF00);
}

// Q4_K: unit u = (block u >> 3, 64-chunk c = (u >> 1) & 3, half m = u & 1) holds the 16 values of sub-block 2c at 16m..16m+15
// (low nibbles) and of sub-block 2c + 1 (high nibbles); value = d sc q - dmin m
template <> struct Dec<T_Q4_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 144;
        const int c = (u >> 1) & 3, m = u & 1;
        const float d = rdh(b), dm = rdh(b + 2);
        float s1, m1, s2, m2;
        q4k_scale_min(2 * c, b + 4, s1, m1);
        q4k_scale_min(2 * c + 1, b + 4, s2, m2);
        device const uint* qp = (device const uint*)(b + 16 + 32 * c + 16 * m);
        for (int w = 0; w < 4; ++w) {
            const uint v = qp[w];
            bytes4(v & 0x0F0F0F0Fu, q + 4 * w);
            bytes4((v >> 4) & 0x0F0F0F0Fu, q + 16 + 4 * w);
        }
        sc = float4(d * s1, d * s2, dm * m1, dm * m2);
    }
};

// Q6_K (sec. 4): q = low4 + 16 high2 - 32, value = d scales[s] q; the "- 32" is the m term (32 d1 xsum)
template <> struct Dec<T_Q6_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 210;
        const int n = (u >> 2) & 1, m = (u >> 1) & 1, p = u & 1;
        device const ushort* ql = (device const ushort*)(b + 64 * n + 32 * p + 16 * m);
        device const ushort* qh = (device const ushort*)(b + 128 + 32 * n + 16 * m);
        device const char* scs = (device const char*)(b + 192);
        const float d = rdh(b + 208);
        for (int w = 0; w < 8; ++w) {
            const ushort l = ql[w], h = qh[w];
            bytes2((l & 0x0F0F) | (((h >> (2 * p)) & 0x0303) << 4), q + 2 * w);
            bytes2(((l >> 4) & 0x0F0F) | (((h >> (2 * p + 4)) & 0x0303) << 4), q + 16 + 2 * w);
        }
        const float d1 = d * float(scs[8 * n + m + 2 * p]), d2 = d * float(scs[8 * n + m + 2 * p + 4]);
        sc = float4(d1, d2, 32.0f * d1, 32.0f * d2);
    }
};

// Q3_K (sec. 9): q = lo (high bit set) or lo - 4, value = d (u_t - 32) q; the "- 4" is the m term (4 d1 xsum)
template <> struct Dec<T_Q3_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 110;
        const int n = (u >> 2) & 1, j = u & 3;
        // qs and hmask as packed (2-byte aligned) vectors: blocks are 110 bytes, so odd blocks are only 2-aligned
        device const packed_ushort4* qv = (device const packed_ushort4*)(b + 32 + 32 * n);
        device const packed_ushort4* hv = (device const packed_ushort4*)b;
        ushort qq[16], hm[16];
        for (int v = 0; v < 4; ++v) {
            const ushort4 a4 = ushort4(qv[v]), h4 = ushort4(hv[v]);
            qq[4 * v] = a4.x; qq[4 * v + 1] = a4.y; qq[4 * v + 2] = a4.z; qq[4 * v + 3] = a4.w;
            hm[4 * v] = h4.x; hm[4 * v + 1] = h4.y; hm[4 * v + 2] = h4.z; hm[4 * v + 3] = h4.w;
        }
        device const uchar* s = b + 96;
        const int i1 = 8 * n + 2 * j, i2 = i1 + 1;   // the two 16-value sub-blocks of the unit
        const int l1 = (i1 < 8 ? s[i1] & 0xF : s[i1 - 8] >> 4) | (((s[8 + (i1 & 3)] >> (2 * (i1 >> 2))) & 3) << 4);
        const int l2 = (i2 < 8 ? s[i2] & 0xF : s[i2 - 8] >> 4) | (((s[8 + (i2 & 3)] >> (2 * (i2 >> 2))) & 3) << 4);
        const float d = rdh(b + 108);
        const int hs = 4 * n + j;
        for (int w = 0; w < 8; ++w) {
            bytes2(((qq[w] >> (2 * j)) & 0x0303) | (((hm[w] >> hs) & 0x0101) << 2), q + 2 * w);
            bytes2(((qq[w + 8] >> (2 * j)) & 0x0303) | (((hm[w + 8] >> hs) & 0x0101) << 2), q + 16 + 2 * w);
        }
        const float d1 = d * float(l1 - 32), d2 = d * float(l2 - 32);
        sc = float4(d1, d2, 4.0f * d1, 4.0f * d2);
    }
};

template <> struct Dec<T_F32> {   // 16 floats a unit
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const float4* p = (device const float4*)(row + 64 * u);
        for (int k = 0; k < 4; ++k) {
            const float4 v = p[k];
            q[4 * k] = v.x; q[4 * k + 1] = v.y; q[4 * k + 2] = v.z; q[4 * k + 3] = v.w;
        }
        sc = float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
};

template <> struct Dec<T_F16> {   // 16 binary16 a unit
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const half* p = (device const half*)(row + 32 * u);
        for (int k = 0; k < 16; ++k) q[k] = float(p[k]);
        sc = float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
};

// Q2_K (type 10): raw x, exact float32 weight decode per 32-element unit u (two 16-element sub-blocks)
template <> struct Dec<T_Q2_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 84;
        const int ib = u & 7;
        const float d = rdh(b + 80), dm = rdh(b + 82);
        const uchar s0 = b[2 * ib], s1 = b[2 * ib + 1];
        const float d0 = d * float(s0 & 15u), m0 = dm * float(s0 >> 4);
        const float d1 = d * float(s1 & 15u), m1 = dm * float(s1 >> 4);
        device const uchar* qs = b + 16 + 32 * (ib >> 2);
        const uint sh = 2u * uint(ib & 3);
        for (int l = 0; l < 16; ++l) {
            q[l] = d0 * float((qs[l] >> sh) & 3u) - m0;
            q[16 + l] = d1 * float((qs[16 + l] >> sh) & 3u) - m1;
        }
        sc = float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
};

// Q5_K (type 13): raw x, exact float32 weight decode per 32-element sub-block j = u & 7
template <> struct Dec<T_Q5_K> {
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uchar* b = row + (u >> 3) * 176;
        const int j = u & 7;
        float sv, mv;
        q4k_scale_min(j, b + 4, sv, mv);
        const float dl = rdh(b) * sv, ml = rdh(b + 2) * mv;
        device const uchar* qh = b + 16;
        device const uchar* qs = b + 48 + 32 * (j >> 1);
        const uint qsh = (j & 1) ? 4u : 0u;
        for (int l = 0; l < 32; ++l) {
            const uint lo = (qs[l] >> qsh) & 15u;
            const uint hi = ((qh[l] >> j) & 1u) << 4;
            q[l] = dl * float(lo | hi) - ml;
        }
        sc = float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
};

template <> struct Dec<T_BF16> {   // 16 bf16 a unit: the float whose bit pattern is the word << 16
    static inline void run(device const uchar* row, int u, thread float* q, thread float4& sc, threadgroup const uint*) {
        device const uint4* p = (device const uint4*)(row + 32 * u);
        const uint4 a = p[0], c = p[1];
        const uint v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        for (int k = 0; k < 8; ++k) {
            q[2 * k] = as_type<float>(v[k] << 16);
            q[2 * k + 1] = as_type<float>(v[k] & 0xFFFF0000u);
        }
        sc = float4(1.0f, 1.0f, 0.0f, 0.0f);
    }
};

// acc += unit dot of decoded q / sc with one token's prepared slice
template <int UNIT>
static inline float unit_combine(thread const float* q, float4 sc, thread const float* xs, thread const float* xsum) {
    constexpr int H = UNIT / 2;
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int j = 0; j < H; j += 2) {
        s0 = fma(q[j], xs[j], s0);
        s1 = fma(q[j + 1], xs[j + 1], s1);
        s2 = fma(q[H + j], xs[H + j], s2);
        s3 = fma(q[H + j + 1], xs[H + j + 1], s3);
    }
    return sc.x * (s0 + s1) + sc.y * (s2 + s3) - (sc.z * xsum[0] + sc.w * xsum[1]);
}
