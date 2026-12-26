// engine/metal/src/hy4flash_gguf/msl/hy4_flash_quant.metal - the block formats of the hy4-flash library: the type ids, the block
// geometry, the lane reduction and the decoders that are not written out in hy4_flash_units.metal.
//
// Written only from phaseA-tests/hy4gguf/FORMAT-SPEC.md (Q8_0 sec. 2, Q4_K sec. 3, Q6_K sec. 4, BF16 / F32 sec. 5, Q3_K sec. 9,
// IQ2_XXS sec. 10).  It takes the place of the shared quant.metal for this engine: the library is compiled with
// NO_GGML_COMMON (hy4_flash_prelude()) and nobody's header is prepended.  The IQ2_XXS value grid is the spec's data table,
// generated into hy4_flash_iq2xxs_grid.metal by tools/gen_hy4_iq2xxs_tables.py; the sign table is computed (sec. 10).
//
// Types (the GGUF ids; a macro each, the instantiation lists stringify them): F32 0, Q8_0 8, Q3_K 11, Q4_K 12, Q6_K 14,
// IQ2_XXS 16, BF16 30.
//
//   fmt<F>::QK    values in a block            fmt<F>::BB    bytes in a block
//   fmt<F>::UNIT  values one Dec<F>::run call decodes (the GEMV's step along a row)
//   fmt<F>::TAB   words of threadgroup memory the format's table needs (load_tab fills it); 1 when it has none
//   deq<F>(block, u, q, tab)   the formats without a hand-written Dec (Q8_0, IQ2_XXS): unit u of the block into q[UNIT],
//                              the unit's scale as the return value:  value = scale * q[j]
#define T_F32 0
#define T_F16 1
#define T_Q8_0 8
#define T_Q2_K 10
#define T_Q3_K 11
#define T_Q4_K 12
#define T_Q5_K 13
#define T_Q6_K 14
#define T_IQ2_XXS 16
#define T_IQ2_XS 17
#define T_IQ3_XXS 18
#define T_IQ4_NL 20
#define T_IQ3_S 21
#define T_IQ2_S 22
#define T_IQ4_XS 23
#define T_BF16 30
#define T_Q1_0 41

// A half at an even byte address of a weight block (every block of these formats starts on an even address).
static inline float rdh(device const uchar* p) { return float(*(device const half*)p); }

// Sum of one value per lane over LPR consecutive lanes (LPR = 1, 2, 4, 8, 16, 32), valid in every lane.  The butterfly is
// written out for every LPR, 32 included: the order is fixed on every device (simd_sum's is not specified).
template <int LPR>
static inline float lane_sum(float v) {
    for (ushort o = LPR / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, o);
    return v;
}

template <int F> struct fmt;
template <> struct fmt<T_F32> { enum { QK = 16, BB = 64, UNIT = 16, TAB = 1 }; };
template <> struct fmt<T_F16> { enum { QK = 16, BB = 32, UNIT = 16, TAB = 1 }; };
template <> struct fmt<T_BF16> { enum { QK = 16, BB = 32, UNIT = 16, TAB = 1 }; };
template <> struct fmt<T_Q8_0> { enum { QK = 32, BB = 34, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q1_0> { enum { QK = 128, BB = 18, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q2_K> { enum { QK = 256, BB = 84, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q4_K> { enum { QK = 256, BB = 144, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q5_K> { enum { QK = 256, BB = 176, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q6_K> { enum { QK = 256, BB = 210, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q3_K> { enum { QK = 256, BB = 110, UNIT = 32, TAB = 1 }; };
// IQ2_XXS: 16 values a unit (two runs of 8); the grid is 256 rows x 8 byte values = 512 words
template <> struct fmt<T_IQ2_XXS> { enum { QK = 256, BB = 66, UNIT = 16, TAB = 512 }; };
// IQ3_XXS: 16 values a unit (two runs of 8); the grid is 256 rows x 4 byte values = 256 words
template <> struct fmt<T_IQ3_XXS> { enum { QK = 256, BB = 98, UNIT = 16, TAB = 256 }; };
// IQ2_XS, IQ2_S, IQ3_S, IQ4_NL, IQ4_XS read their constant lookup tables directly from constant cache (0 TG bytes)
template <> struct fmt<T_IQ2_XS> { enum { QK = 256, BB = 74, UNIT = 16, TAB = 1 }; };
template <> struct fmt<T_IQ2_S> { enum { QK = 256, BB = 82, UNIT = 16, TAB = 1 }; };
template <> struct fmt<T_IQ3_S> { enum { QK = 256, BB = 110, UNIT = 16, TAB = 1 }; };
template <> struct fmt<T_IQ4_NL> { enum { QK = 32, BB = 18, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_IQ4_XS> { enum { QK = 256, BB = 136, UNIT = 32, TAB = 1 }; };

// (HY4_IQ2XXS_GRID / HY4_IQ3XXS_GRID: listed before this file in hy4_flash_kernel_files())

// Fills the format's threadgroup table; every thread of the group calls it (tid = the thread's index, n = the group's thread
// count); the caller's barrier afterwards makes it visible.
template <int F>
inline void load_tab(threadgroup uint* tab, ushort tid, int n) {
    (void)tab; (void)tid; (void)n;
}
template <>
inline void load_tab<T_IQ2_XXS>(threadgroup uint* tab, ushort tid, int n) {
    for (int i = int(tid); i < 512; i += n) tab[i] = HY4_IQ2XXS_GRID[i];
}
template <>
inline void load_tab<T_IQ3_XXS>(threadgroup uint* tab, ushort tid, int n) {
    for (int i = int(tid); i < 256; i += n) tab[i] = HY4_IQ3XXS_GRID[i];
}

template <int F>
float deq(device const uchar* b, int u, thread float* q, threadgroup const uint* tab);

// Q8_0: 32 values a block, y = d qs[i]; one unit is the block (u = 0)
template <>
inline float deq<T_Q8_0>(device const uchar* b, int u, thread float* q, threadgroup const uint*) {
    device const ushort* p = (device const ushort*)(b + 2);
    for (int j = 0; j < 16; ++j) {
        const ushort v = p[j];
        q[2 * j] = float(as_type<char>(uchar(v & 255)));
        q[2 * j + 1] = float(as_type<char>(uchar(v >> 8)));
    }
    return rdh(b);
}

// IQ2_XXS (sec. 10): unit u (0..15) = group g = u / 2, runs l = 2 (u & 1) and 2 (u & 1) + 1 of that group.  A group is two
// words w0 (four grid indices, a byte each) and w1 (four 7-bit sign indices and a 4-bit scale n in the top bits); the unit's
// scale is db = d (0.5 + n) 0.25, its values G[a_l][j] * (+-1) with the sign of position j = bit j of S[v_l], S[v] = v with
// bit 7 set when v has an odd number of bits (so every S[v] has an even popcount).
template <>
inline float deq<T_IQ2_XXS>(device const uchar* b, int u, thread float* q, threadgroup const uint* tab) {
    device const ushort* gp = (device const ushort*)(b + 2 + 8 * (u >> 1));
    const uint w0 = uint(gp[0]) | (uint(gp[1]) << 16);
    const uint w1 = uint(gp[2]) | (uint(gp[3]) << 16);
    for (int r = 0; r < 2; ++r) {
        const int l = 2 * (u & 1) + r;
        const uint a = (w0 >> (8 * l)) & 255u;
        const uint v = (w1 >> (7 * l)) & 127u;
        const uint s = v | ((popcount(v) & 1u) << 7);
        const uint g0 = tab[2 * a], g1 = tab[2 * a + 1];
        for (int j = 0; j < 4; ++j) {
            const float m0 = float((g0 >> (8 * j)) & 255u), m1 = float((g1 >> (8 * j)) & 255u);
            q[8 * r + j] = ((s >> j) & 1u) ? -m0 : m0;
            q[8 * r + 4 + j] = ((s >> (4 + j)) & 1u) ? -m1 : m1;
        }
    }
    return rdh(b) * (0.5f + float(w1 >> 28)) * 0.25f;
}

// IQ3_XXS: 98 B per 256 weights: d(f16) + qs[64] + scales_and_signs[8 x u32].
// Unit u (0..15) = group g = u >> 1, runs l = 2*(u & 1) + {0, 1}; each run uses two 8-bit grid indices (4 magnitudes
// each) and an 8-bit even-parity sign byte unpacked from aux32.  BB = 98 is 2-byte aligned, so aux32 is read as ushort2.
template <>
inline float deq<T_IQ3_XXS>(device const uchar* b, int u, thread float* q, threadgroup const uint* tab) {
    const int g = u >> 1;
    device const ushort* sp = (device const ushort*)(b + 66 + 4 * g);
    const uint aux32 = uint(sp[0]) | (uint(sp[1]) << 16);
    device const uchar* qs = b + 2 + 8 * g;
    for (int r = 0; r < 2; ++r) {
        const int l = 2 * (u & 1) + r;
        const uint v = (aux32 >> (7 * l)) & 127u;
        const uint s = v | ((popcount(v) & 1u) << 7);
        const uint g0 = tab[qs[2 * l]];
        const uint g1 = tab[qs[2 * l + 1]];
        for (int j = 0; j < 4; ++j) {
            const float m0 = float((g0 >> (8 * j)) & 255u);
            const float m1 = float((g1 >> (8 * j)) & 255u);
            q[8 * r + j] = ((s >> j) & 1u) ? -m0 : m0;
            q[8 * r + 4 + j] = ((s >> (4 + j)) & 1u) ? -m1 : m1;
        }
    }
    return rdh(b) * (0.5f + float(aux32 >> 28)) * 0.5f;
}

// Q1_0 (type 41): 18 B per 128 weights: fp16 d + 16 B +/-1 sign bits. Unit u (0..3) covers 32 weights (4 B = ushort2).
template <>
inline float deq<T_Q1_0>(device const uchar* b, int u, thread float* q, threadgroup const uint*) {
    device const ushort* sp = (device const ushort*)(b + 2 + 4 * u);
    const uint m = uint(sp[0]) | (uint(sp[1]) << 16);
    for (int j = 0; j < 32; ++j) q[j] = ((m >> j) & 1u) ? 1.0f : -1.0f;
    return rdh(b);
}

// IQ2_XS (type 17): 74 B per 256 weights: fp16 d + u16 qs[32] + u8 scales[8].
// Unit u (0..15) = group g = u >> 1, half h = u & 1 (runs 2h, 2h+1 share one 4-bit scale nibble).
template <>
inline float deq<T_IQ2_XS>(device const uchar* b, int u, thread float* q, threadgroup const uint*) {
    const int g = u >> 1;
    const int h = u & 1;
    device const ushort* qs = (device const ushort*)(b + 2 + 8 * g);
    for (int r = 0; r < 2; ++r) {
        const uint q16 = uint(qs[2 * h + r]);
        const uint a = q16 & 511u;
        const uint v = q16 >> 9;
        const uint s = v | ((popcount(v) & 1u) << 7);
        const uint g0 = HY4_IQ2XS_GRID[2 * a], g1 = HY4_IQ2XS_GRID[2 * a + 1];
        for (int j = 0; j < 4; ++j) {
            const float m0 = float((g0 >> (8 * j)) & 255u), m1 = float((g1 >> (8 * j)) & 255u);
            q[8 * r + j] = ((s >> j) & 1u) ? -m0 : m0;
            q[8 * r + 4 + j] = ((s >> (4 + j)) & 1u) ? -m1 : m1;
        }
    }
    const uchar scb = b[66 + g];
    const uint sc = h ? (scb >> 4) : (scb & 15u);
    return rdh(b) * (0.5f + float(sc)) * 0.25f;
}

// IQ2_S (type 22): 82 B per 256 weights: fp16 d + qs[32] + signs[32] + qh[8] + scales[8].
template <>
inline float deq<T_IQ2_S>(device const uchar* b, int u, thread float* q, threadgroup const uint*) {
    const int g = u >> 1;
    const int h = u & 1;
    device const uchar* qs = b + 2 + 4 * g;
    device const uchar* sgn = b + 34 + 4 * g;
    const uint qhb = uint(b[66 + g]);
    for (int r = 0; r < 2; ++r) {
        const int l = 2 * h + r;
        const uint a = uint(qs[l]) | ((qhb << (8 - 2 * l)) & 0x300u);
        const uint s = uint(sgn[l]);
        const uint g0 = HY4_IQ2S_GRID[2 * a], g1 = HY4_IQ2S_GRID[2 * a + 1];
        for (int j = 0; j < 4; ++j) {
            const float m0 = float((g0 >> (8 * j)) & 255u), m1 = float((g1 >> (8 * j)) & 255u);
            q[8 * r + j] = ((s >> j) & 1u) ? -m0 : m0;
            q[8 * r + 4 + j] = ((s >> (4 + j)) & 1u) ? -m1 : m1;
        }
    }
    const uchar scb = b[74 + g];
    const uint sc = h ? (scb >> 4) : (scb & 15u);
    return rdh(b) * (0.5f + float(sc)) * 0.25f;
}

// IQ3_S (type 21): 110 B per 256 weights: fp16 d + qs[64] + qh[8] + signs[32] + scales[4].
template <>
inline float deq<T_IQ3_S>(device const uchar* b, int u, thread float* q, threadgroup const uint*) {
    const int g = u >> 1;
    const int h = u & 1;
    device const uchar* qs = b + 2 + 8 * g;
    const uint qhb = uint(b[66 + g]);
    device const uchar* sgn = b + 74 + 4 * g;
    for (int r = 0; r < 2; ++r) {
        const int l = 2 * h + r;
        const uint a0 = uint(qs[2 * l]) | ((qhb << (8 - 2 * l)) & 0x100u);
        const uint a1 = uint(qs[2 * l + 1]) | ((qhb << (7 - 2 * l)) & 0x100u);
        const uint s = uint(sgn[l]);
        const uint g0 = HY4_IQ3S_GRID[a0], g1 = HY4_IQ3S_GRID[a1];
        for (int j = 0; j < 4; ++j) {
            const float m0 = float((g0 >> (8 * j)) & 255u), m1 = float((g1 >> (8 * j)) & 255u);
            q[8 * r + j] = ((s >> j) & 1u) ? -m0 : m0;
            q[8 * r + 4 + j] = ((s >> (4 + j)) & 1u) ? -m1 : m1;
        }
    }
    const uchar scb = b[106 + (g >> 1)];
    const uint sc = (g & 1) ? (scb >> 4) : (scb & 15u);
    return rdh(b) * (1.0f + 2.0f * float(sc));
}

// IQ4_NL (type 20): 18 B per 32 weights: fp16 d + qs[16].
template <>
inline float deq<T_IQ4_NL>(device const uchar* b, int u, thread float* q, threadgroup const uint*) {
    (void)u;
    device const uchar* qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        const uchar v = qs[j];
        q[j] = float(HY4_IQ4NL_VALUES[v & 15u]);
        q[16 + j] = float(HY4_IQ4NL_VALUES[v >> 4]);
    }
    return rdh(b);
}

// IQ4_XS (type 23): 136 B per 256 weights: fp16 d + u16 scales_h + scales_l[4] + qs[128].
template <>
inline float deq<T_IQ4_XS>(device const uchar* b, int u, thread float* q, threadgroup const uint*) {
    const ushort sh = *(device const ushort*)(b + 2);
    const uchar sl = b[4 + (u >> 1)];
    const int ls = int((sl >> (4 * (u & 1))) & 15u) | int(((sh >> (2 * u)) & 3u) << 4);
    device const uchar* qs = b + 8 + 16 * u;
    for (int j = 0; j < 16; ++j) {
        const uchar v = qs[j];
        q[j] = float(HY4_IQ4NL_VALUES[v & 15u]);
        q[16 + j] = float(HY4_IQ4NL_VALUES[v >> 4]);
    }
    return rdh(b) * float(ls - 32);
}

// ---- Unified 16-element exact FP32 row dequantizer (shared by hy4_flash_mm.metal and hy4_flash_moe_mm.metal) --------
static inline void hy4_k_scale_min(int j, device const uchar* q, thread uint& d, thread uint& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <int F> struct Hy4Deq16;

template <> struct Hy4Deq16<T_F32> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const float4* p = (device const float4*)(row + 4 * k0);
        for (int j = 0; j < 4; ++j) {
            const float4 v = p[j];
            w[4 * j] = v.x; w[4 * j + 1] = v.y; w[4 * j + 2] = v.z; w[4 * j + 3] = v.w;
        }
    }
};

template <> struct Hy4Deq16<T_F16> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const half* p = (device const half*)(row + 2 * k0);
        for (int j = 0; j < 16; ++j) w[j] = float(p[j]);
    }
};

template <> struct Hy4Deq16<T_BF16> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uint4* p = (device const uint4*)(row + 2 * k0);
        const uint4 a = p[0], c = p[1];
        const uint v[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        for (int j = 0; j < 8; ++j) {
            w[2 * j] = as_type<float>(v[j] << 16);
            w[2 * j + 1] = as_type<float>(v[j] & 0xFFFF0000u);
        }
    }
};

template <> struct Hy4Deq16<T_Q8_0> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 5) * 34;
        const float d = rdh(b);
        device const ushort* p = (device const ushort*)(b + 2) + 8 * ((k0 >> 4) & 1);
        for (int j = 0; j < 8; ++j) {
            const ushort v = p[j];
            w[2 * j] = float(as_type<char>(uchar(v & 255))) * d;
            w[2 * j + 1] = float(as_type<char>(uchar(v >> 8))) * d;
        }
    }
};

template <> struct Hy4Deq16<T_Q1_0> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 7) * 18;
        const float d = rdh(b);
        const ushort m16 = *(device const ushort*)(b + 2 + ((k0 & 127) >> 3));
        for (int j = 0; j < 16; ++j) w[j] = ((m16 >> j) & 1u) ? d : -d;
    }
};

template <> struct Hy4Deq16<T_Q2_K> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 84;
        const int e0 = k0 & 255, n = e0 >> 7, s = (e0 >> 5) & 3, h = (e0 >> 4) & 1;
        const int sb = 8 * n + 2 * s + h;
        const float dl = rdh(b + 80) * float(b[sb] & 15u);
        const float ml = rdh(b + 82) * float(b[sb] >> 4);
        device const uchar* qs = b + 16 + 32 * n + 16 * h;
        const uint sh = 2u * uint(s);
        for (int j = 0; j < 16; ++j) w[j] = dl * float((qs[j] >> sh) & 3u) - ml;
    }
};

template <> struct Hy4Deq16<T_Q3_K> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 110;
        const int e0 = k0 & 255, h = e0 >> 7, s = (e0 >> 5) & 3, l0 = e0 & 31, t = e0 >> 4, hs = e0 >> 5;
        device const uchar* sc = b + 96;
        const uint low4 = t < 8 ? (sc[t] & 15u) : (sc[t - 8] >> 4);
        const uint hi2 = (sc[8 + (t & 3)] >> (2 * (t >> 2))) & 3u;
        const float d1 = rdh(b + 108) * float(int(low4 + 16u * hi2) - 32);
        device const uchar* qs = b + 32 + 32 * h + l0;
        device const uchar* hm = b + l0;
        for (int j = 0; j < 16; ++j) {
            const uint lo = (qs[j] >> (2 * s)) & 3u;
            const uint hb = (hm[j] >> hs) & 1u;
            w[j] = d1 * float(hb ? int(lo) : int(lo) - 4);
        }
    }
};

template <> struct Hy4Deq16<T_Q4_K> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 144;
        const int k = k0 & 255, c = k >> 6, hi = (k >> 5) & 1, l0 = k & 31;
        uint s, m;
        hy4_k_scale_min(2 * c + hi, b + 4, s, m);
        const float d1 = rdh(b) * float(s), m1 = rdh(b + 2) * float(m);
        device const uchar* q = b + 16 + 32 * c + l0;
        for (int j = 0; j < 16; ++j) w[j] = d1 * float(hi ? (q[j] >> 4) : (q[j] & 15u)) - m1;
    }
};

template <> struct Hy4Deq16<T_Q5_K> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 176;
        const int k = k0 & 255, c = k >> 6, hi = (k >> 5) & 1, l0 = k & 31;
        const int jsb = 2 * c + hi;
        uint s, m;
        hy4_k_scale_min(jsb, b + 4, s, m);
        const float d1 = rdh(b) * float(s), m1 = rdh(b + 2) * float(m);
        device const uchar* qh = b + 16 + l0;
        device const uchar* q = b + 48 + 32 * c + l0;
        for (int j = 0; j < 16; ++j) {
            const uint lo = hi ? (q[j] >> 4) : (q[j] & 15u);
            const uint hb = ((qh[j] >> jsb) & 1u) << 4;
            w[j] = d1 * float(lo | hb) - m1;
        }
    }
};

template <> struct Hy4Deq16<T_Q6_K> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 210;
        const int k = k0 & 255, n = k >> 7, p = (k >> 5) & 3, l0 = k & 31;
        const int sc_idx = 8 * n + 2 * p + (l0 >> 4);
        const float d1 = rdh(b + 208) * float(int(as_type<char>(b[192 + sc_idx])));
        device const uchar* ql = b + 64 * n + 32 * (p & 1) + l0;
        device const uchar* qh = b + 128 + 32 * n + l0;
        for (int j = 0; j < 16; ++j) {
            const uint low4 = p < 2 ? (ql[j] & 15u) : (ql[j] >> 4);
            const uint hi2 = (qh[j] >> (2 * p)) & 3u;
            w[j] = d1 * float(int(low4 + 16u * hi2) - 32);
        }
    }
};

template <> struct Hy4Deq16<T_IQ2_XXS> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 66;
        const int u = (k0 & 255) >> 4;
        device const ushort* gp = (device const ushort*)(b + 2 + 8 * (u >> 1));
        const uint w0 = uint(gp[0]) | (uint(gp[1]) << 16);
        const uint w1 = uint(gp[2]) | (uint(gp[3]) << 16);
        const float db = rdh(b) * (0.5f + float(w1 >> 28)) * 0.25f;
        for (int r = 0; r < 2; ++r) {
            const int l = 2 * (u & 1) + r;
            const uint a = (w0 >> (8 * l)) & 255u;
            const uint v = (w1 >> (7 * l)) & 127u;
            const uint s = v | ((popcount(v) & 1u) << 7);
            const uint g0 = HY4_IQ2XXS_GRID[2 * a], g1 = HY4_IQ2XXS_GRID[2 * a + 1];
            for (int j = 0; j < 4; ++j) {
                const float m0 = db * float((g0 >> (8 * j)) & 255u), m1 = db * float((g1 >> (8 * j)) & 255u);
                w[8 * r + j] = ((s >> j) & 1u) ? -m0 : m0;
                w[8 * r + 4 + j] = ((s >> (4 + j)) & 1u) ? -m1 : m1;
            }
        }
    }
};

template <> struct Hy4Deq16<T_IQ2_XS> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 74;
        const float db = deq<T_IQ2_XS>(b, (k0 & 255) >> 4, w, nullptr);
        for (int j = 0; j < 16; ++j) w[j] *= db;
    }
};

template <> struct Hy4Deq16<T_IQ2_S> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 82;
        const float db = deq<T_IQ2_S>(b, (k0 & 255) >> 4, w, nullptr);
        for (int j = 0; j < 16; ++j) w[j] *= db;
    }
};

template <> struct Hy4Deq16<T_IQ3_XXS> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 98;
        const int u = (k0 & 255) >> 4;
        const int g = u >> 1;
        device const ushort* sp = (device const ushort*)(b + 66 + 4 * g);
        const uint aux32 = uint(sp[0]) | (uint(sp[1]) << 16);
        const float db = rdh(b) * (0.5f + float(aux32 >> 28)) * 0.5f;
        device const uchar* qs = b + 2 + 8 * g;
        for (int r = 0; r < 2; ++r) {
            const int l = 2 * (u & 1) + r;
            const uint v = (aux32 >> (7 * l)) & 127u;
            const uint s = v | ((popcount(v) & 1u) << 7);
            const uint g0 = HY4_IQ3XXS_GRID[qs[2 * l]];
            const uint g1 = HY4_IQ3XXS_GRID[qs[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                const float m0 = db * float((g0 >> (8 * j)) & 255u), m1 = db * float((g1 >> (8 * j)) & 255u);
                w[8 * r + j] = ((s >> j) & 1u) ? -m0 : m0;
                w[8 * r + 4 + j] = ((s >> (4 + j)) & 1u) ? -m1 : m1;
            }
        }
    }
};

template <> struct Hy4Deq16<T_IQ3_S> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 110;
        const float db = deq<T_IQ3_S>(b, (k0 & 255) >> 4, w, nullptr);
        for (int j = 0; j < 16; ++j) w[j] *= db;
    }
};

template <> struct Hy4Deq16<T_IQ4_NL> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 5) * 18;
        const float d = rdh(b);
        const int hi = (k0 >> 4) & 1;
        device const uchar* qs = b + 2;
        for (int j = 0; j < 16; ++j)
            w[j] = d * float(HY4_IQ4NL_VALUES[hi ? (qs[j] >> 4) : (qs[j] & 15u)]);
    }
};

template <> struct Hy4Deq16<T_IQ4_XS> {
    static inline void run(device const uchar* row, int k0, thread float* w) {
        device const uchar* b = row + (k0 >> 8) * 136;
        const int ib = (k0 & 255) >> 5;
        const int hi = (k0 >> 4) & 1;
        const ushort sh = *(device const ushort*)(b + 2);
        const uchar sl = b[4 + (ib >> 1)];
        const int ls = int((sl >> (4 * (ib & 1))) & 15u) | int(((sh >> (2 * ib)) & 3u) << 4);
        const float dl = rdh(b) * float(ls - 32);
        device const uchar* qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j)
            w[j] = dl * float(HY4_IQ4NL_VALUES[hi ? (qs[j] >> 4) : (qs[j] & 15u)]);
    }
};
