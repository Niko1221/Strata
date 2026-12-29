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
#define T_Q8_0 8
#define T_Q3_K 11
#define T_Q4_K 12
#define T_Q6_K 14
#define T_IQ2_XXS 16
#define T_IQ3_XXS 18
#define T_BF16 30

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
template <> struct fmt<T_BF16> { enum { QK = 16, BB = 32, UNIT = 16, TAB = 1 }; };
template <> struct fmt<T_Q8_0> { enum { QK = 32, BB = 34, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q4_K> { enum { QK = 256, BB = 144, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q6_K> { enum { QK = 256, BB = 210, UNIT = 32, TAB = 1 }; };
template <> struct fmt<T_Q3_K> { enum { QK = 256, BB = 110, UNIT = 32, TAB = 1 }; };
// IQ2_XXS: 16 values a unit (two runs of 8); the grid is 256 rows x 8 byte values = 512 words
template <> struct fmt<T_IQ2_XXS> { enum { QK = 256, BB = 66, UNIT = 16, TAB = 512 }; };
// IQ3_XXS: 16 values a unit (two runs of 8); the grid is 256 rows x 4 byte values = 256 words
template <> struct fmt<T_IQ3_XXS> { enum { QK = 256, BB = 98, UNIT = 16, TAB = 256 }; };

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
