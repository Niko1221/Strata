// engine/metal/src/hy4flash_gguf/msl/hy4_mpp_v2.metal
// Cleanroom Apple Silicon Metal v2 GEMM & Decode Kernels for Hy4.1-Flash:
//   1. Metal 4 MPP (Apple M5+ with runtime coop_k4() guard via HY4_V2_ENABLE_MPP):
//      - FP16 dense trunk GEMM: hy4_v2_gemm_f16 (64x128 / 128x64 / 64x64) + hy4_v2_dq_f16 + hy4_v2_act_f16
//      - 1-pass fused quantized MPP dense GEMM: hy4_v2_qmm_mpp (double-buffered ws[2], zero Wh DRAM round-trip)
//      - Double-buffered ragged-tile MoE MPP: hy4_v2_mm_gu7 / hy4_v2_mm_down7 (direct device tX + ws[2], 1 barrier/K)
//      - Mixed gate!=up per-projection traits: fused hy4_v2_mm_gu7<FG,FU> + universal split hy4_v2_mm_gate7 + up_glu7
//   2. Pure Metal 3 simdgroup_matrix M1-M4 Fallback Shaders (unconditional, ZERO MPP dependency):
//      - Double-buffered quantized dense GEMM: hy4_v2_qmm_f16 (10 KiB TK=16 -> 3 TGs/core, 1 barrier/K) + Q8_0 TK=32
//      - Double-buffered FP16 dense GEMM: hy4_v2_gemm_m3_f16 (64x64, ragged M/N edge safe)
//      - Ragged-tile MoE M3/M4: hy4_v2_mm_gu6_m3 / hy4_v2_mm_down6_m3 (TK=64, mixed gate!=up + split)
//      - Low-TG-mem 3 TGs/core MoE: hy4_v2_mm_gu6_tg / hy4_v2_mm_down6_tg (8 KiB sequential weight tile)
//      - M4 Apple9 register-spill-free decode down kernel: hy4_v2_moe_down_m4 (NR=1, NE=1..8)
//   3. FP16 Decode Kernels (M1-M5, Golden-36 gated):
//      - hy4_v2_gemv16 (NTOK=1..8, per-head strides, M1/M2 HY4_V2_DECODE_ONCE support)
//      - hy4_v2_gemv16_pair (fused shared Gate+Up+SwiGLU)
//      - hy4_v2_moe_gu16 / hy4_v2_moe_down16 (single-pass deduplicated NE=1..8 for W=2..8 DFly2.1 verify)
//
// Assumes hy4_flash_iq2xxs_grid.metal, hy4_flash_iq3xxs_grid.metal, hy4_flash_iq_grids.metal,
// hy4_flash_quant.metal, hy4_flash_units.metal, hy4_flash_common.metal, and hy4_flash_gemv.metal precede this file.

#include <metal_simdgroup_matrix>

// Function constants dedicated to v2 kernels (70..79 range, disjoint from hy4_flash 0..60).
constant bool HY4_V2_DECODE_ONCE_FC [[function_constant(70)]];
constant bool hy4_v2_decode_once = is_function_constant_defined(HY4_V2_DECODE_ONCE_FC) && HY4_V2_DECODE_ONCE_FC;

constant bool HY4_V2_ARENA_FC [[function_constant(71)]];
constant bool hy4_v2_arena_on = is_function_constant_defined(HY4_V2_ARENA_FC) && HY4_V2_ARENA_FC;

// Saturating fp32 -> fp16 conversion so extreme activations never turn into +/-inf and poison down-proj (inf * 0 = NaN).
static inline half hy4_v2_hsat(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }

static inline float hy4_v2_clamped_swiglu(float g, float u, float limit) {
    const float g2 = min(g, limit);
    const float u2 = clamp(u, -limit, limit);
    return (g2 / (1.0f + precise::exp(-g2))) * u2;
}

// Sign-apply helper for 4 unsigned 8-bit magnitudes packed in a uint word, scaled by `sc` into half4.
static inline half4 hy4_v2_w4_signed(uint gword, uint sbits, float sc) {
    const float4 m = float4(as_type<uchar4>(gword));
    const float4 sg = select(float4(sc), float4(-sc), (uint4(sbits) & uint4(1u, 2u, 4u, 8u)) != uint4(0u));
    return half4(m * sg);
}

static inline uint hy4_v2_rd32_u2(device const uchar* p) {
    device const ushort* q = (device const ushort*)p;
    return uint(q[0]) | (uint(q[1]) << 16);
}

// ====================================================================================================================
// 1. Cleanroom Vectorized 8-Element Paired Dequantizers: Hy4W8<F>::run(row, k, a, b)
//    Decodes 4 weights at k..k+3 into `a` and 4 weights at (k+16)..(k+19) into `b` (k % 32 < 16, k % 4 == 0).
//    Exact arithmetic match to Hy4Deq16<F> / FORMAT-SPEC.md, reading IQ grids directly from constant cache (0 TG bytes).
// ====================================================================================================================
template <int F> struct Hy4W8 {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        float w0[16], w1[16];
        const int kbase = k & ~15;
        const int off = k & 15;
        Hy4Deq16<F>::run(row, kbase, w0);
        Hy4Deq16<F>::run(row, kbase + 16, w1);
        a = half4(w0[off], w0[off + 1], w0[off + 2], w0[off + 3]);
        b = half4(w1[off], w1[off + 1], w1[off + 2], w1[off + 3]);
    }
};

template <> struct Hy4W8<T_F32> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        a = half4(*(device const float4*)(row + ulong(k) * 4ul));
        b = half4(*(device const float4*)(row + ulong(k + 16) * 4ul));
    }
};

template <> struct Hy4W8<T_F16> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        a = *(device const half4*)(row + ulong(k) * 2ul);
        b = *(device const half4*)(row + ulong(k + 16) * 2ul);
    }
};

template <> struct Hy4W8<T_BF16> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        const uint2 u0 = *(device const uint2*)(row + ulong(k) * 2ul);
        const uint2 u1 = *(device const uint2*)(row + ulong(k + 16) * 2ul);
        a = half4(as_type<float>(u0.x << 16), as_type<float>(u0.x & 0xFFFF0000u),
                  as_type<float>(u0.y << 16), as_type<float>(u0.y & 0xFFFF0000u));
        b = half4(as_type<float>(u1.x << 16), as_type<float>(u1.x & 0xFFFF0000u),
                  as_type<float>(u1.y << 16), as_type<float>(u1.y & 0xFFFF0000u));
    }
};

template <> struct Hy4W8<T_Q8_0> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 5) * 34ul;
        const float d = rdh(bl);
        const int o = k & 15;
        device const char* q = (device const char*)(bl + 2 + o);
        a = half4(float4(float(q[0]), float(q[1]), float(q[2]), float(q[3])) * d);
        b = half4(float4(float(q[16]), float(q[17]), float(q[18]), float(q[19])) * d);
    }
};

template <> struct Hy4W8<T_IQ2_XXS> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 66ul;
        const int g = (k & 255) >> 5;
        const int l0 = (k & 31) >> 3;       // 0 or 1
        const int l1 = l0 + 2;              // 2 or 3
        const int hh = (k & 7) >> 2;        // 0 or 1
        const uint w0 = hy4_v2_rd32_u2(bl + 2 + 8 * g);
        const uint w1 = hy4_v2_rd32_u2(bl + 6 + 8 * g);
        const float db = rdh(bl) * (0.5f + float(w1 >> 28)) * 0.25f;
        const uint i0 = (w0 >> (8 * l0)) & 255u;
        const uint i1 = (w0 >> (8 * l1)) & 255u;
        const uint v0 = (w1 >> (7 * l0)) & 127u;
        const uint v1 = (w1 >> (7 * l1)) & 127u;
        const uint s0 = v0 | ((popcount(v0) & 1u) << 7);
        const uint s1 = v1 | ((popcount(v1) & 1u) << 7);
        a = hy4_v2_w4_signed(HY4_IQ2XXS_GRID[2 * i0 + hh], hh ? (s0 >> 4) : s0, db);
        b = hy4_v2_w4_signed(HY4_IQ2XXS_GRID[2 * i1 + hh], hh ? (s1 >> 4) : s1, db);
    }
};

template <> struct Hy4W8<T_IQ2_XS> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 74ul;
        const int g = (k & 255) >> 5;
        const int l0 = (k & 31) >> 3;
        const int l1 = l0 + 2;
        const int hh = (k & 7) >> 2;
        device const ushort* qs = (device const ushort*)(bl + 2 + 8 * g);
        const uint q0 = uint(qs[l0]), q1 = uint(qs[l1]);
        const uint scb = uint(bl[66 + g]);
        const float d = rdh(bl);
        const float sc0 = d * (0.5f + float(scb & 15u)) * 0.25f;
        const float sc1 = d * (0.5f + float(scb >> 4)) * 0.25f;
        const uint v0 = q0 >> 9, v1 = q1 >> 9;
        const uint s0 = v0 | ((popcount(v0) & 1u) << 7);
        const uint s1 = v1 | ((popcount(v1) & 1u) << 7);
        a = hy4_v2_w4_signed(HY4_IQ2XS_GRID[2 * (q0 & 511u) + hh], hh ? (s0 >> 4) : s0, sc0);
        b = hy4_v2_w4_signed(HY4_IQ2XS_GRID[2 * (q1 & 511u) + hh], hh ? (s1 >> 4) : s1, sc1);
    }
};

template <> struct Hy4W8<T_IQ2_S> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 82ul;
        const int g = (k & 255) >> 5;
        const int l0 = (k & 31) >> 3;
        const int l1 = l0 + 2;
        const int hh = (k & 7) >> 2;
        const uint qhb = uint(bl[66 + g]);
        const uint scb = uint(bl[74 + g]);
        const float d = rdh(bl);
        const float sc0 = d * (0.5f + float(scb & 15u)) * 0.25f;
        const float sc1 = d * (0.5f + float(scb >> 4)) * 0.25f;
        const uint i0 = uint(bl[2 + 4 * g + l0]) | ((qhb << (8 - 2 * l0)) & 0x300u);
        const uint i1 = uint(bl[2 + 4 * g + l1]) | ((qhb << (8 - 2 * l1)) & 0x300u);
        const uint s0 = uint(bl[34 + 4 * g + l0]);
        const uint s1 = uint(bl[34 + 4 * g + l1]);
        a = hy4_v2_w4_signed(HY4_IQ2S_GRID[2 * i0 + hh], hh ? (s0 >> 4) : s0, sc0);
        b = hy4_v2_w4_signed(HY4_IQ2S_GRID[2 * i1 + hh], hh ? (s1 >> 4) : s1, sc1);
    }
};

template <> struct Hy4W8<T_IQ3_XXS> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 98ul;
        const int g = (k & 255) >> 5;
        const int l0 = (k & 31) >> 3;
        const int l1 = l0 + 2;
        const int hh = (k & 7) >> 2;
        const uint aux = hy4_v2_rd32_u2(bl + 66 + 4 * g);
        const float sc = rdh(bl) * (0.5f + float(aux >> 28)) * 0.5f;
        device const uchar* qs = bl + 2 + 8 * g + hh;
        const uint v0 = (aux >> (7 * l0)) & 127u;
        const uint v1 = (aux >> (7 * l1)) & 127u;
        const uint s0 = v0 | ((popcount(v0) & 1u) << 7);
        const uint s1 = v1 | ((popcount(v1) & 1u) << 7);
        a = hy4_v2_w4_signed(HY4_IQ3XXS_GRID[qs[2 * l0]], hh ? (s0 >> 4) : s0, sc);
        b = hy4_v2_w4_signed(HY4_IQ3XXS_GRID[qs[2 * l1]], hh ? (s1 >> 4) : s1, sc);
    }
};

template <> struct Hy4W8<T_IQ3_S> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 110ul;
        const int g = (k & 255) >> 5;
        const int l0 = (k & 31) >> 3;
        const int l1 = l0 + 2;
        const int hh = (k & 7) >> 2;
        const uint qhb = uint(bl[66 + g]);
        const uint scb = uint(bl[106 + (g >> 1)]);
        const float sc = rdh(bl) * (1.0f + 2.0f * float((g & 1) ? (scb >> 4) : (scb & 15u)));
        const uint i0 = hh ? (uint(bl[2 + 8 * g + 2 * l0 + 1]) | ((qhb << (7 - 2 * l0)) & 0x100u))
                           : (uint(bl[2 + 8 * g + 2 * l0])     | ((qhb << (8 - 2 * l0)) & 0x100u));
        const uint i1 = hh ? (uint(bl[2 + 8 * g + 2 * l1 + 1]) | ((qhb << (7 - 2 * l1)) & 0x100u))
                           : (uint(bl[2 + 8 * g + 2 * l1])     | ((qhb << (8 - 2 * l1)) & 0x100u));
        const uint s0 = uint(bl[74 + 4 * g + l0]);
        const uint s1 = uint(bl[74 + 4 * g + l1]);
        a = hy4_v2_w4_signed(HY4_IQ3S_GRID[i0], hh ? (s0 >> 4) : s0, sc);
        b = hy4_v2_w4_signed(HY4_IQ3S_GRID[i1], hh ? (s1 >> 4) : s1, sc);
    }
};

template <> struct Hy4W8<T_Q2_K> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 84ul;
        const int e0 = k & 255, n = e0 >> 7, s = (e0 >> 5) & 3, l = e0 & 15;
        const uchar s0 = bl[8 * n + 2 * s], s1 = bl[8 * n + 2 * s + 1];
        const float d = rdh(bl + 80), dm = rdh(bl + 82);
        const float dl0 = d * float(s0 & 15u), ml0 = dm * float(s0 >> 4);
        const float dl1 = d * float(s1 & 15u), ml1 = dm * float(s1 >> 4);
        device const uint* q = (device const uint*)(bl + 16 + 32 * n + l);
        const uint sh = 2u * uint(s);
        const float4 qa = float4(as_type<uchar4>((q[0] >> sh) & 0x03030303u));
        const float4 qb = float4(as_type<uchar4>((q[4] >> sh) & 0x03030303u));
        a = half4(fma(qa, float4(dl0), float4(-ml0)));
        b = half4(fma(qb, float4(dl1), float4(-ml1)));
    }
};

template <> struct Hy4W8<T_Q3_K> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 110ul;
        const int e0 = k & 255, h = e0 >> 7, s = (e0 >> 5) & 3, l = e0 & 15, hs = e0 >> 5;
        device const uchar* sc = bl + 96;
        const int t0 = 8 * h + 2 * s, t1 = t0 + 1;
        const uint l0 = (t0 < 8 ? (sc[t0] & 15u) : (sc[t0 - 8] >> 4)) |
                        (((sc[8 + (t0 & 3)] >> (2 * (t0 >> 2))) & 3u) << 4);
        const uint l1 = (t1 < 8 ? (sc[t1] & 15u) : (sc[t1 - 8] >> 4)) |
                        (((sc[8 + (t1 & 3)] >> (2 * (t1 >> 2))) & 3u) << 4);
        const float d = rdh(bl + 108);
        const float dl0 = d * float(int(l0) - 32), dl1 = d * float(int(l1) - 32);
        const uint qa = hy4_v2_rd32_u2(bl + 32 + 32 * h + l);
        const uint qb = hy4_v2_rd32_u2(bl + 32 + 32 * h + l + 16);
        const uint ha = hy4_v2_rd32_u2(bl + l);
        const uint hb = hy4_v2_rd32_u2(bl + l + 16);
        const uint sh = 2u * uint(s);
        const uchar4 q0 = as_type<uchar4>((qa >> sh) & 0x03030303u);
        const uchar4 q1 = as_type<uchar4>((qb >> sh) & 0x03030303u);
        const uchar4 h0 = as_type<uchar4>((ha >> uint(hs)) & 0x01010101u);
        const uchar4 h1 = as_type<uchar4>((hb >> uint(hs)) & 0x01010101u);
        a = half4((float4(q0) - select(float4(4.0f), float4(0.0f), h0 != uchar4(0))) * dl0);
        b = half4((float4(q1) - select(float4(4.0f), float4(0.0f), h1 != uchar4(0))) * dl1);
    }
};

template <> struct Hy4W8<T_Q4_K> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 144ul;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 15;
        uint s, m;
        hy4_k_scale_min(2 * c + hi, bl + 4, s, m);
        const float d1 = rdh(bl) * float(s), m1 = rdh(bl + 2) * float(m);
        device const uint* q = (device const uint*)(bl + 16 + 32 * c + l);
        const uint va = hi ? (q[0] >> 4) : q[0];
        const uint vb = hi ? (q[4] >> 4) : q[4];
        const float4 qa = float4(as_type<uchar4>(va & 0x0F0F0F0Fu));
        const float4 qb = float4(as_type<uchar4>(vb & 0x0F0F0F0Fu));
        a = half4(fma(qa, float4(d1), float4(-m1)));
        b = half4(fma(qb, float4(d1), float4(-m1)));
    }
};

template <> struct Hy4W8<T_Q5_K> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 176ul;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 15;
        const int jsb = 2 * c + hi;
        uint s, m;
        hy4_k_scale_min(jsb, bl + 4, s, m);
        const float d1 = rdh(bl) * float(s), m1 = rdh(bl + 2) * float(m);
        device const uint* qh = (device const uint*)(bl + 16 + l);
        device const uint* ql = (device const uint*)(bl + 48 + 32 * c + l);
        const uint va = hi ? (ql[0] >> 4) : ql[0];
        const uint vb = hi ? (ql[4] >> 4) : ql[4];
        const float4 qa = float4(as_type<uchar4>(va & 0x0F0F0F0Fu));
        const float4 qb = float4(as_type<uchar4>(vb & 0x0F0F0F0Fu));
        const float4 ha = float4(as_type<uchar4>((qh[0] >> uint(jsb)) & 0x01010101u)) * 16.0f;
        const float4 hb = float4(as_type<uchar4>((qh[4] >> uint(jsb)) & 0x01010101u)) * 16.0f;
        a = half4(fma(qa + ha, float4(d1), float4(-m1)));
        b = half4(fma(qb + hb, float4(d1), float4(-m1)));
    }
};

template <> struct Hy4W8<T_Q6_K> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 210ul;
        const int j = k & 255, n = j >> 7, jj = j & 127, p = jj >> 5, l = jj & 15;
        const float d = rdh(bl + 208);
        device const char* sc = (device const char*)(bl + 192 + 8 * n);
        const float dsa = d * float(sc[2 * p]), dsb = d * float(sc[2 * p + 1]);
        const uint la = hy4_v2_rd32_u2(bl + 64 * n + 32 * (p & 1) + l);
        const uint lb = hy4_v2_rd32_u2(bl + 64 * n + 32 * (p & 1) + l + 16);
        const uint ha = hy4_v2_rd32_u2(bl + 128 + 32 * n + l);
        const uint hb = hy4_v2_rd32_u2(bl + 128 + 32 * n + l + 16);
        const uint sl = (p >= 2) ? 4u : 0u;
        const uint sh = 2u * uint(p);
        const float4 qa = float4(uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu)) |
                                 (uint4(as_type<uchar4>((ha >> sh) & 0x03030303u)) << 4)) - 32.0f;
        const float4 qb = float4(uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu)) |
                                 (uint4(as_type<uchar4>((hb >> sh) & 0x03030303u)) << 4)) - 32.0f;
        a = half4(qa * dsa);
        b = half4(qb * dsb);
    }
};

template <> struct Hy4W8<T_IQ4_NL> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 5) * 18ul;
        const float d = rdh(bl);
        device const uchar* qs = bl + 2 + (k & 15);
        float4 qa, qb;
        for (int c = 0; c < 4; ++c) {
            const uchar v = qs[c];
            qa[c] = float(HY4_IQ4NL_VALUES[v & 15u]);
            qb[c] = float(HY4_IQ4NL_VALUES[v >> 4]);
        }
        a = half4(qa * d);
        b = half4(qb * d);
    }
};

template <> struct Hy4W8<T_IQ4_XS> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 8) * 136ul;
        const int ib = (k & 255) >> 5;
        const ushort sh = *(device const ushort*)(bl + 2);
        const uchar sl = bl[4 + (ib >> 1)];
        const int ls = int((sl >> (4 * (ib & 1))) & 15u) | int(((sh >> (2 * ib)) & 3u) << 4);
        const float dl = rdh(bl) * float(ls - 32);
        device const uchar* qs = bl + 8 + 16 * ib + (k & 15);
        float4 qa, qb;
        for (int c = 0; c < 4; ++c) {
            const uchar v = qs[c];
            qa[c] = float(HY4_IQ4NL_VALUES[v & 15u]);
            qb[c] = float(HY4_IQ4NL_VALUES[v >> 4]);
        }
        a = half4(qa * dl);
        b = half4(qb * dl);
    }
};

template <> struct Hy4W8<T_Q1_0> {
    static inline void run(device const uchar* row, int k, thread half4& a, thread half4& b) {
        device const uchar* bl = row + ulong(k >> 7) * 18ul;
        const float d = rdh(bl);
        const int bit0 = k & 127;
        const uint m = hy4_v2_rd32_u2(bl + 2 + ((bit0 >> 5) * 4));
        const uint sh = uint(bit0 & 15);
        float4 qa, qb;
        for (int c = 0; c < 4; ++c) {
            qa[c] = ((m >> (sh + uint(c))) & 1u) ? d : -d;
            qb[c] = ((m >> (sh + 16u + uint(c))) & 1u) ? d : -d;
        }
        a = half4(qa);
        b = half4(qb);
    }
};

// Stage a TN x TK (TK multiple of 32) weight block into threadgroup half[TN * LD] using Hy4W8<F>.
template <int F, int TN, int TK, int LD, int NTH>
static inline void hy4_v2_stage_w32(device const uchar* w0, uint row_bytes, int n_limit, int k0,
                                    threadgroup half* dst, ushort tid) {
    constexpr int G32 = TK / 32;
    constexpr int UNITS = TN * G32 * 4;   // 4 pairs of 4-element runs = 32 weights per row per 32-group
    for (int id = int(tid); id < UNITS; id += NTH) {
        const int r = id / (G32 * 4);
        const int rem = id - r * (G32 * 4);
        const int g32 = rem >> 2;
        const int kq = (rem & 3) * 4;
        const int rr = min(r, n_limit - 1);
        half4 wa, wb;
        Hy4W8<F>::run(w0 + ulong(rr) * row_bytes, k0 + g32 * 32 + kq, wa, wb);
        threadgroup half* o = dst + r * LD + g32 * 32 + kq;
        *(threadgroup half4*)(o) = wa;
        *(threadgroup half4*)(o + 16) = wb;
    }
}

// ====================================================================================================================
// 2. Shared Activation Conversion & Quantized-to-FP16 Dequant Helper (for 2-pass MPP Dense GEMM)
// ====================================================================================================================
struct Hy4V2DqArgs {
    uint n_in;
    uint n_out;
    uint row_bytes;
    uint out_stride;   // halves between output rows (typically n_in)
};

kernel void hy4_v2_act_f16(device const float* x [[buffer(0)]], device half* xh [[buffer(1)]],
                           constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint n4 = n >> 2;
    if (gid < n4) {
        const float4 v = ((device const float4*)x)[gid];
        ((device half4*)xh)[gid] = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
        return;
    }
    const uint tail = (n4 << 2) + (gid - n4);
    if (tail < n) xh[tail] = hy4_v2_hsat(x[tail]);
}

// grid (ceil((n_in / 32) * 4 / 64), n_out), threads 64.  Each thread decodes 8 values via Hy4W8<F>.
template <int F>
kernel void hy4_v2_dq_f16(device const uchar* W [[buffer(0)]], device half* Wh [[buffer(1)]],
                          constant Hy4V2DqArgs& a [[buffer(2)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    const uint r = tg.y;
    if (r >= a.n_out) return;
    const uint id = tg.x * 64u + uint(tid);
    const uint g32 = id >> 2;
    const uint kq = (id & 3u) * 4u;
    const uint k = g32 * 32u + kq;
    if (k + 19u >= a.n_in) return;
    half4 wa, wb;
    Hy4W8<F>::run(W + ulong(r) * a.row_bytes, int(k), wa, wb);
    device half* o = Wh + ulong(r) * a.out_stride + k;
    *(device half4*)(o) = wa;
    *(device half4*)(o + 16) = wb;
}

#define HY4_V2_DQ_(F) template [[host_name("hy4_v2_dq_f16_" #F)]] kernel decltype(hy4_v2_dq_f16<F>) hy4_v2_dq_f16<F>;
#define HY4_V2_DQ(F) HY4_V2_DQ_(F)
HY4_V2_DQ(T_F32) HY4_V2_DQ(T_F16) HY4_V2_DQ(T_BF16) HY4_V2_DQ(T_Q8_0)
HY4_V2_DQ(T_Q2_K) HY4_V2_DQ(T_Q3_K) HY4_V2_DQ(T_Q4_K) HY4_V2_DQ(T_Q5_K) HY4_V2_DQ(T_Q6_K)
HY4_V2_DQ(T_IQ2_XXS) HY4_V2_DQ(T_IQ2_XS) HY4_V2_DQ(T_IQ2_S) HY4_V2_DQ(T_IQ3_XXS) HY4_V2_DQ(T_IQ3_S)
HY4_V2_DQ(T_IQ4_NL) HY4_V2_DQ(T_IQ4_XS) HY4_V2_DQ(T_Q1_0)

// ====================================================================================================================
// 3. Common Argument Structs for Dense & MoE v2 Kernels
// ====================================================================================================================
struct Hy4V2GemmArgs {
    int M;
    int N;
    int K;
    int ldc;
};

struct Hy4V2QmmArgs {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint row_bytes;
    uint x_stride;   // halves between token rows of A
    uint y_stride;   // floats between token rows of Y
};

// Supports separate gate/up strides & row_bytes so mixed gate!=up layers AND zero-copy mmap tensors work natively.
struct Hy4V2MoeMmArgs {
    ulong gate_off;
    ulong up_off;
    ulong down_off;
    ulong gate_stride;   // bytes between experts in gate buffer
    ulong up_stride;     // bytes between experts in up buffer
    ulong down_stride;   // bytes between experts in down buffer
    uint gate_row;       // bytes per gate row
    uint up_row;         // bytes per up row
    uint down_row;       // bytes per down row
    uint n_latent;       // 1536
    uint n_ff;           // 1536
    uint n_tile;         // max tiles (ignored if indirect grid is exact)
    float limit;         // swiglu clamp limit (10.0f)
    uint max_rows;       // padded rows allocated in XS / HS / YE
};

// ====================================================================================================================
// 4. METAL 4 MPP KERNELS (Apple M5+ ONLY — strictly guarded by HY4_V2_ENABLE_MPP & __METAL_VERSION__ >= 400)
// ====================================================================================================================
#if defined(HY4_V2_ENABLE_MPP) && defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// ---- 4a. Metal 4 MPP FP16 Dense Trunk GEMM (replaces Metal 3 hy4_flash_mmh — 40% of prefill FLOPs!) ---------------
// grid (ceil(N / TN), ceil(M / TM), heads), threads SG * 32.
template <int TM, int TN, int SG>
kernel void hy4_v2_gemm_f16(device half* A [[buffer(0)]], device half* B [[buffer(1)]], device float* Y [[buffer(2)]],
                            constant Hy4V2GemmArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]]) {
    using namespace mpp::tensor_ops;
    if (gemv_heads) {
        A += ulong(tg.z) * GEMV_HX;
        B += ulong(tg.z) * (GEMV_HW >> 1);
        Y += ulong(tg.z) * GEMV_HY;
    }
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.ldc, a.M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(0, int(tg.x) * TN);
    auto mY = tY.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mY);
}

template [[host_name("hy4_v2_gemm_f16_64_128_4")]] kernel decltype(hy4_v2_gemm_f16<64, 128, 4>) hy4_v2_gemm_f16<64, 128, 4>;
template [[host_name("hy4_v2_gemm_f16_128_64_4")]] kernel decltype(hy4_v2_gemm_f16<128, 64, 4>) hy4_v2_gemm_f16<128, 64, 4>;
template [[host_name("hy4_v2_gemm_f16_64_64_4")]]  kernel decltype(hy4_v2_gemm_f16<64, 64, 4>)  hy4_v2_gemm_f16<64, 64, 4>;

// ---- 4b. 1-Pass Fused Quantized Metal 4 MPP Dense GEMM (direct tA + double-buffered ws[2], 1 barrier/K) -----------
// Eliminates the Wh DRAM write+read round-trip for BF16/Q8_0/quantized dense trunk projections!
// grid (ceil(n_out / TN), ceil(n_tok / (MS * 16)), heads), threads MS * 32.
template <int F, int MS, int TN>
kernel void hy4_v2_qmm_mpp(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                           device float* Y [[buffer(2)]], constant Hy4V2QmmArgs& a [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TM = 16, TK = 32, NT = MS * 32;
    if (gemv_heads) {
        W += ulong(tg.z) * GEMV_HW;
        A += ulong(tg.z) * GEMV_HX;
        Y += ulong(tg.z) * GEMV_HY;
    }
    threadgroup half ws[2][TN * TK];
    const int n0 = int(tg.x) * TN;
    const int m0 = int(tg.y) * (MS * TM);
    const int my_m = m0 + int(sg) * TM;
    const int N = int(a.n_out), M = int(a.n_tok), K = int(a.n_in);
    const int n_rem = max(1, N - n0);
    const bool active = my_m < M;
    device const uchar* w0 = W + ulong(min(n0, N - 1)) * a.row_bytes;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_all((device half*)A,
                                                                    dextents<int32_t, 2>(int(a.x_stride), M));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW0(ws[0], dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW1(ws[1], dextents<int32_t, 2>(TK, TN));
    auto tA0 = tA_all.template slice<TK, TM>(0, min(my_m, max(0, M - 1)));
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tA0)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW0)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    int step = 0;
    for (int k0 = 0; k0 < K; k0 += TK, ++step) {
        const int buf = step & 1;
        hy4_v2_stage_w32<F, TN, TK, TK, NT>(w0, a.row_bytes, n_rem, k0, ws[buf], tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            auto tA = tA_all.template slice<TK, TM>(k0, my_m);
            if (buf == 0) op.run(tA, tW0, acc);
            else          op.run(tA, tW1, acc);
        }
    }
    if (active) {
        if (my_m + TM <= M && n0 + TN <= N) {
            tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(int(a.y_stride), M));
            acc.store(tY.slice(n0, my_m));
        } else {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int col = n0 + int(ix[0]), row = my_m + int(ix[1]);
                    if (row < M && col < N) Y[ulong(row) * a.y_stride + col] = acc[i];
                }
        }
    }
}

#define HY4_V2_QMM_MPP_(F, M, N) template [[host_name("hy4_v2_qmm_mpp_" #F "_" #M "_" #N)]] \
    kernel decltype(hy4_v2_qmm_mpp<F, M, N>) hy4_v2_qmm_mpp<F, M, N>;
#define HY4_V2_QMM_MPP(F) HY4_V2_QMM_MPP_(F, 4, 64) HY4_V2_QMM_MPP_(F, 4, 128) HY4_V2_QMM_MPP_(F, 8, 64)
HY4_V2_QMM_MPP(T_F32) HY4_V2_QMM_MPP(T_F16) HY4_V2_QMM_MPP(T_BF16) HY4_V2_QMM_MPP(T_Q8_0)
HY4_V2_QMM_MPP(T_Q2_K) HY4_V2_QMM_MPP(T_Q3_K) HY4_V2_QMM_MPP(T_Q4_K) HY4_V2_QMM_MPP(T_Q5_K) HY4_V2_QMM_MPP(T_Q6_K)
HY4_V2_QMM_MPP(T_IQ2_XXS) HY4_V2_QMM_MPP(T_IQ2_XS) HY4_V2_QMM_MPP(T_IQ2_S)
HY4_V2_QMM_MPP(T_IQ3_XXS) HY4_V2_QMM_MPP(T_IQ3_S) HY4_V2_QMM_MPP(T_IQ4_NL) HY4_V2_QMM_MPP(T_IQ4_XS)
HY4_V2_QMM_MPP(T_Q1_0)

// ---- 4c. Double-Buffered Ragged-Tile MoE MPP: hy4_v2_mm_gu7<FG, FU, MS, TN> (supports mixed gate != up!) ---------
// Direct device tX (zero xs TG copy!), double-buffered ws[2][2][TN * 32] (1 barrier/K!), MS simdgroups own 16-row
// subtiles of one expert (1 gate + 1 up accumulator per sg -> zero register spill!).
// grid (ceil(n_ff / TN), all_tiles) via indirect meta[2..4], threads MS * 32.
// tiles[tg.y] = int2(expert | (nsub << 16), row0) built on GPU by hy4_v2_mm_scan6!
template <int FG, int FU, int MS, int TN>
kernel void hy4_v2_mm_gu7(device const uchar* Wg [[buffer(0)]], device const uchar* Wu [[buffer(1)]],
                          device const half* XS [[buffer(2)]], device half* HS [[buffer(3)]],
                          device const int2* tiles [[buffer(4)]], constant Hy4V2MoeMmArgs& a [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TM = 16, TK = 32, NT = MS * 32;
    static_assert(2 * 2 * TN * TK * 2 <= 32768, "hy4_v2_mm_gu7 ws[2][2] exceeds 32 KiB");
    threadgroup half ws[2][2][TN * TK];
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y;
    const int n0 = int(tg.x) * TN;
    const int n_rem = max(1, int(a.n_ff) - n0);
    const bool mine = int(sg) < nsub;
    device const uchar* g0 = Wg + a.gate_off + ulong(e) * a.gate_stride + ulong(min(n0, int(a.n_ff) - 1)) * a.gate_row;
    device const uchar* u0 = Wu + a.up_off   + ulong(e) * a.up_stride   + ulong(min(n0, int(a.n_ff) - 1)) * a.up_row;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)XS, dextents<int32_t, 2>(a.n_latent, 1 << 30));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tG0(ws[0][0], dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tU0(ws[0][1], dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tG1(ws[1][0], dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tU1(ws[1][1], dextents<int32_t, 2>(TK, TN));
    auto tA = tX.template slice<TK, TM>(0, row0 + 16 * int(sg));
    auto accg = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tG0)>, float>();
    auto accu = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tU0)>, float>();
    for (uint16_t i = 0; i < accg.get_capacity(); ++i)
        if (accg.is_valid_element(i)) { accg[i] = 0.0f; accu[i] = 0.0f; }

    constexpr int UNITS = TN * 4;   // TN rows * 4 pairs of 4 weights = TN * 32 weights per projection
    int step = 0;
    for (int k0 = 0; k0 < int(a.n_latent); k0 += TK, ++step) {
        const int buf = step & 1;
#pragma clang loop unroll(full)
        for (int u0i = 0; u0i < 2 * UNITS; u0i += NT) {
            const int id = u0i + int(tid);
            if ((2 * UNITS) % NT == 0 || id < 2 * UNITS) {
                const int m = id >= UNITS ? 1 : 0;
                const int r = m ? (id - UNITS) : id;
                const int n = min(r >> 2, n_rem - 1);
                const int kq = (r & 3) * 4;
                half4 wa, wb;
                if (m == 0) Hy4W8<FG>::run(g0 + ulong(n) * a.gate_row, k0 + kq, wa, wb);
                else        Hy4W8<FU>::run(u0 + ulong(n) * a.up_row,   k0 + kq, wa, wb);
                threadgroup half* o = ws[buf][m] + (r >> 2) * TK + kq;
                *(threadgroup half4*)(o) = wa;
                *(threadgroup half4*)(o + 16) = wb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mine) {
            tA = tX.template slice<TK, TM>(k0, row0 + 16 * int(sg));
            if (buf == 0) { op.run(tA, tG0, accg); op.run(tA, tU0, accu); }
            else          { op.run(tA, tG1, accg); op.run(tA, tU1, accu); }
        }
    }
    if (mine) {
        for (uint16_t i = 0; i < accg.get_capacity(); ++i)
            if (accg.is_valid_element(i)) {
                const auto ix = accg.get_multidimensional_index(i);
                const int col = n0 + int(ix[0]);
                const int row = row0 + 16 * int(sg) + int(ix[1]);
                if (col < int(a.n_ff))
                    HS[ulong(row) * a.n_ff + col] = hy4_v2_hsat(hy4_v2_clamped_swiglu(accg[i], accu[i], a.limit));
            }
    }
}

// Universal split gate / up+clamped-SwiGLU MPP kernels so ANY arbitrary (FG != FU) pair runs at full MPP speed!
// hy4_v2_mm_gate7 writes raw FP32 gate into G_tmp[row][n_ff]; hy4_v2_mm_up_glu7 reads G_tmp and writes HS[row][n_ff].
template <int F, int MS, int TN, bool UP_GLU>
kernel void hy4_v2_mm_gu7_half(device const uchar* W [[buffer(0)]], device const half* XS [[buffer(1)]],
                               device float* G_tmp [[buffer(2)]], device half* HS [[buffer(3)]],
                               device const int2* tiles [[buffer(4)]], constant Hy4V2MoeMmArgs& a [[buffer(5)]],
                               uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TM = 16, TK = 32, NT = MS * 32;
    threadgroup half ws[2][TN * TK];
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y;
    const int n0 = int(tg.x) * TN;
    const int n_rem = max(1, int(a.n_ff) - n0);
    const bool mine = int(sg) < nsub;
    const ulong off = UP_GLU ? a.up_off : a.gate_off;
    const ulong stride = UP_GLU ? a.up_stride : a.gate_stride;
    const uint rbytes = UP_GLU ? a.up_row : a.gate_row;
    device const uchar* w0 = W + off + ulong(e) * stride + ulong(min(n0, int(a.n_ff) - 1)) * rbytes;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tX((device half*)XS, dextents<int32_t, 2>(a.n_latent, 1 << 30));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW0(ws[0], dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW1(ws[1], dextents<int32_t, 2>(TK, TN));
    auto tA = tX.template slice<TK, TM>(0, row0 + 16 * int(sg));
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW0)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    int step = 0;
    for (int k0 = 0; k0 < int(a.n_latent); k0 += TK, ++step) {
        const int buf = step & 1;
        hy4_v2_stage_w32<F, TN, TK, TK, NT>(w0, rbytes, n_rem, k0, ws[buf], tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mine) {
            tA = tX.template slice<TK, TM>(k0, row0 + 16 * int(sg));
            if (buf == 0) op.run(tA, tW0, acc);
            else          op.run(tA, tW1, acc);
        }
    }
    if (mine) {
        if (!UP_GLU && n0 + TN <= int(a.n_ff)) {
            tensor<device float, dextents<int32_t, 2>, tensor_inline> tG(G_tmp, dextents<int32_t, 2>(a.n_ff, 1 << 30));
            acc.store(tG.slice(n0, row0 + 16 * int(sg)));
        } else {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int col = n0 + int(ix[0]);
                    const int row = row0 + 16 * int(sg) + int(ix[1]);
                    if (col < int(a.n_ff)) {
                        const ulong idx = ulong(row) * a.n_ff + col;
                        if (UP_GLU) HS[idx] = hy4_v2_hsat(hy4_v2_clamped_swiglu(G_tmp[idx], acc[i], a.limit));
                        else        G_tmp[idx] = acc[i];
                    }
                }
        }
    }
}

// ---- 4d. Double-Buffered Ragged-Tile MoE Down MPP: hy4_v2_mm_down7<F, MS, TN> -------------------------------------
// grid (ceil(n_latent / TN), all_tiles) via indirect meta[5..7], threads MS * 32.
template <int F, int MS, int TN>
kernel void hy4_v2_mm_down7(device const uchar* Wd [[buffer(0)]], device const half* HS [[buffer(1)]],
                            device float* YE [[buffer(2)]], device const int2* tiles [[buffer(3)]],
                            constant Hy4V2MoeMmArgs& a [[buffer(4)]],
                            uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int TM = 16, TK = 32, NT = MS * 32;
    static_assert(2 * TN * TK * 2 <= 32768, "hy4_v2_mm_down7 ws[2] exceeds 32 KiB");
    threadgroup half ws[2][TN * TK];
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y;
    const int n0 = int(tg.x) * TN;
    const int n_rem = max(1, int(a.n_latent) - n0);
    const bool mine = int(sg) < nsub;
    device const uchar* w0 = Wd + a.down_off + ulong(e) * a.down_stride + ulong(min(n0, int(a.n_latent) - 1)) * a.down_row;

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tH((device half*)HS, dextents<int32_t, 2>(a.n_ff, 1 << 30));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW0(ws[0], dextents<int32_t, 2>(TK, TN));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tW1(ws[1], dextents<int32_t, 2>(TK, TN));
    auto tA = tH.template slice<TK, TM>(0, row0 + 16 * int(sg));
    auto acc = op.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(tW0)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;

    int step = 0;
    for (int k0 = 0; k0 < int(a.n_ff); k0 += TK, ++step) {
        const int buf = step & 1;
        hy4_v2_stage_w32<F, TN, TK, TK, NT>(w0, a.down_row, n_rem, k0, ws[buf], tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mine) {
            tA = tH.template slice<TK, TM>(k0, row0 + 16 * int(sg));
            if (buf == 0) op.run(tA, tW0, acc);
            else          op.run(tA, tW1, acc);
        }
    }
    if (mine) {
        if (n0 + TN <= int(a.n_latent)) {
            tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(YE, dextents<int32_t, 2>(a.n_latent, 1 << 30));
            acc.store(tY.slice(n0, row0 + 16 * int(sg)));
        } else {
            for (uint16_t i = 0; i < acc.get_capacity(); ++i)
                if (acc.is_valid_element(i)) {
                    const auto ix = acc.get_multidimensional_index(i);
                    const int col = n0 + int(ix[0]);
                    const int row = row0 + 16 * int(sg) + int(ix[1]);
                    if (col < int(a.n_latent)) YE[ulong(row) * a.n_latent + col] = acc[i];
                }
        }
    }
}

#define HY4_V2_GU7_(FG, FU, M, N) template [[host_name("hy4_v2_mm_gu7_" #FG "_" #FU "_" #M "_" #N)]] \
    kernel decltype(hy4_v2_mm_gu7<FG, FU, M, N>) hy4_v2_mm_gu7<FG, FU, M, N>;
#define HY4_V2_GATE7_(F, M, N) template [[host_name("hy4_v2_mm_gate7_" #F "_" #M "_" #N)]] \
    kernel decltype(hy4_v2_mm_gu7_half<F, M, N, false>) hy4_v2_mm_gu7_half<F, M, N, false>;
#define HY4_V2_UP7_(F, M, N) template [[host_name("hy4_v2_mm_up_glu7_" #F "_" #M "_" #N)]] \
    kernel decltype(hy4_v2_mm_gu7_half<F, M, N, true>) hy4_v2_mm_gu7_half<F, M, N, true>;
#define HY4_V2_DN7_(F, M, N) template [[host_name("hy4_v2_mm_down7_" #F "_" #M "_" #N)]] \
    kernel decltype(hy4_v2_mm_down7<F, M, N>) hy4_v2_mm_down7<F, M, N>;

#define HY4_V2_GU7_SAME(F) HY4_V2_GU7_(F, F, 4, 32) HY4_V2_GU7_(F, F, 8, 32) HY4_V2_GU7_(F, F, 8, 64) \
                           HY4_V2_GATE7_(F, 8, 64) HY4_V2_UP7_(F, 8, 64) HY4_V2_GATE7_(F, 4, 64) HY4_V2_UP7_(F, 4, 64)
#define HY4_V2_DN7_SET(F)  HY4_V2_DN7_(F, 4, 64) HY4_V2_DN7_(F, 8, 64) HY4_V2_DN7_(F, 8, 128)

// All 4 primary GSQ-RCO quants + full Hy4.1 quant matrix
HY4_V2_GU7_SAME(T_IQ2_XXS) HY4_V2_DN7_SET(T_IQ2_XXS)
HY4_V2_GU7_SAME(T_IQ2_S)   HY4_V2_DN7_SET(T_IQ2_S)
HY4_V2_GU7_SAME(T_Q2_K)    HY4_V2_DN7_SET(T_Q2_K)
HY4_V2_GU7_SAME(T_Q3_K)    HY4_V2_DN7_SET(T_Q3_K)
HY4_V2_GU7_SAME(T_Q4_K)    HY4_V2_DN7_SET(T_Q4_K)
HY4_V2_GU7_SAME(T_Q5_K)    HY4_V2_DN7_SET(T_Q5_K)
HY4_V2_GU7_SAME(T_Q6_K)    HY4_V2_DN7_SET(T_Q6_K)
HY4_V2_GU7_SAME(T_Q8_0)    HY4_V2_DN7_SET(T_Q8_0)
HY4_V2_GU7_SAME(T_IQ2_XS)  HY4_V2_DN7_SET(T_IQ2_XS)
HY4_V2_GU7_SAME(T_IQ3_XXS) HY4_V2_DN7_SET(T_IQ3_XXS)
HY4_V2_GU7_SAME(T_IQ3_S)   HY4_V2_DN7_SET(T_IQ3_S)
HY4_V2_GU7_SAME(T_IQ4_NL)  HY4_V2_DN7_SET(T_IQ4_NL)
HY4_V2_GU7_SAME(T_IQ4_XS)  HY4_V2_DN7_SET(T_IQ4_XS)
HY4_V2_GU7_SAME(T_Q1_0)    HY4_V2_DN7_SET(T_Q1_0)
HY4_V2_GU7_SAME(T_BF16)    HY4_V2_DN7_SET(T_BF16)

// Direct fused mixed gate!=up MPP specializations for common GSQ-RCO pairs (any other pair uses gate7 + up_glu7!)
#define HY4_V2_GU7_MIX(FG, FU) HY4_V2_GU7_(FG, FU, 4, 32) HY4_V2_GU7_(FG, FU, 8, 64)
HY4_V2_GU7_MIX(T_IQ2_XXS, T_IQ2_S)   HY4_V2_GU7_MIX(T_IQ2_S, T_IQ2_XXS)
HY4_V2_GU7_MIX(T_Q2_K, T_Q3_K)       HY4_V2_GU7_MIX(T_Q3_K, T_Q2_K)
HY4_V2_GU7_MIX(T_Q3_K, T_Q4_K)       HY4_V2_GU7_MIX(T_Q4_K, T_Q3_K)
HY4_V2_GU7_MIX(T_IQ2_XXS, T_Q2_K)    HY4_V2_GU7_MIX(T_Q2_K, T_IQ2_XXS)
HY4_V2_GU7_MIX(T_IQ2_S, T_Q2_K)      HY4_V2_GU7_MIX(T_Q2_K, T_IQ2_S)
HY4_V2_GU7_MIX(T_IQ2_S, T_Q3_K)      HY4_V2_GU7_MIX(T_Q3_K, T_IQ2_S)
HY4_V2_GU7_MIX(T_Q2_K, T_Q4_K)       HY4_V2_GU7_MIX(T_Q4_K, T_Q2_K)
#endif   // HY4_V2_ENABLE_MPP && __METAL_VERSION__ >= 400

// ====================================================================================================================
// 5. PURE METAL 3 M1-M4 FALLBACK SHADERS (Compiled UNCONDITIONALLY — zero MPP dependency!)
// ====================================================================================================================

// ---- 5a. Double-buffered 10 KiB TK=16 quantized dense GEMM (qmm_f16: 1 barrier/K-step, 3 TGs/core on Apple9) ------
template <int F, int TN, int SA, int NTH>
static inline void hy4_v2_load_b16(device const uchar* W, uint row_bytes, int n0, int N, int k0,
                                   threadgroup half* Bs, int tid) {
    for (int r = tid; r < TN; r += NTH) {
        const int rr = min(n0 + r, N - 1);
        float w[16];
        Hy4Deq16<F>::run(W + ulong(rr) * row_bytes, k0, w);
        threadgroup half* dst = Bs + r * SA;
        *(threadgroup half4*)(dst + 0)  = half4(w[0], w[1], w[2], w[3]);
        *(threadgroup half4*)(dst + 4)  = half4(w[4], w[5], w[6], w[7]);
        *(threadgroup half4*)(dst + 8)  = half4(w[8], w[9], w[10], w[11]);
        *(threadgroup half4*)(dst + 12) = half4(w[12], w[13], w[14], w[15]);
    }
}

// Fast vectorized 2-threads-per-row Q8_0/BF16 specializations for qmm_f16 (matches QFN dense_mm.metal)
template <int TN, int SA, int NTH>
static inline void hy4_v2_load_b16_fast_q8(device const uchar* W, uint row_bytes, int n0, int N, int k0,
                                           threadgroup half* Bs, int tid) {
    const int h = (k0 >> 4) & 1;
    for (int t = tid; t < TN * 2; t += NTH) {
        const int r = t >> 1, p = t & 1;
        device const uchar* row = W + ulong(min(n0 + r, N - 1)) * row_bytes;
        device const uchar* b = row + ulong(k0 >> 5) * 34ul;
        const half dh = as_type<half>(*(device const ushort*)b);
        const ushort4 w = ushort4(*(device const packed_ushort4*)(b + 2 + h * 16 + p * 8));
        threadgroup half* dst = Bs + r * SA + p * 8;
        *(threadgroup half4*)(dst + 0) = half4(as_type<char4>(w.xy)) * dh;
        *(threadgroup half4*)(dst + 4) = half4(as_type<char4>(w.zw)) * dh;
    }
}

template <int TN, int SA, int NTH>
static inline void hy4_v2_load_b16_fast_bf16(device const uchar* W, uint row_bytes, int n0, int N, int k0,
                                             threadgroup half* Bs, int tid) {
    for (int t = tid; t < TN * 2; t += NTH) {
        const int r = t >> 1, p = t & 1;
        device const uchar* row = W + ulong(min(n0 + r, N - 1)) * row_bytes;
        const uint4 a0 = *(device const uint4*)(row + ulong(k0) * 2ul + ulong(p) * 16ul);
        threadgroup half* dst = Bs + r * SA + p * 8;
        *(threadgroup half4*)(dst + 0) = half4(
            half(as_type<float>(a0.x << 16)), half(as_type<float>(a0.x & 0xFFFF0000u)),
            half(as_type<float>(a0.y << 16)), half(as_type<float>(a0.y & 0xFFFF0000u)));
        *(threadgroup half4*)(dst + 4) = half4(
            half(as_type<float>(a0.z << 16)), half(as_type<float>(a0.z & 0xFFFF0000u)),
            half(as_type<float>(a0.w << 16)), half(as_type<float>(a0.w & 0xFFFF0000u)));
    }
}

template <int F, int TM, int TN, int SG>
kernel void hy4_v2_qmm_f16(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                           device float* Y [[buffer(2)]], constant Hy4V2QmmArgs& a [[buffer(3)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NB = TN / 32, TK = 16, SA = TK + 4, NTH = SG * 32;
    constexpr int STAGE = (TM + TN) * SA;
    constexpr int A_VEC = (TM * TK) / 4;
    static_assert(STAGE * 2 * 2 <= 16384, "hy4_v2_qmm_f16 TG mem check");
    if (gemv_heads) {
        W += ulong(tg.z) * GEMV_HW;
        A += ulong(tg.z) * GEMV_HX;
        Y += ulong(tg.z) * GEMV_HY;
    }
    threadgroup union {
        half sm[STAGE * 2];
        float out_scr[SG * 64];   // 1 KiB -> fits inside 10 KiB STAGE*2 (keeps 3 TGs/core!)
    } u;
    const int tid = int(sg) * 32 + int(lane);
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    const int M = int(a.n_tok), N = int(a.n_out), K = int(a.n_in);
    const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Preload k0 = 0 into stage 0
    for (int idx = tid; idx < A_VEC; idx += NTH) {
        const int r = idx >> 2, c4 = (idx & 3) << 2;
        const int mr = min(m0_blk + r, M - 1);
        *(threadgroup half4*)(u.sm + r * SA + c4) = *(device const half4*)(A + ulong(mr) * a.x_stride + c4);
    }
    if (F == T_Q8_0)      hy4_v2_load_b16_fast_q8<TN, SA, NTH>(W, a.row_bytes, n0_blk, N, 0, u.sm + TM * SA, tid);
    else if (F == T_BF16) hy4_v2_load_b16_fast_bf16<TN, SA, NTH>(W, a.row_bytes, n0_blk, N, 0, u.sm + TM * SA, tid);
    else                  hy4_v2_load_b16<F, TN, SA, NTH>(W, a.row_bytes, n0_blk, N, 0, u.sm + TM * SA, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int st = 0;
    for (int k0 = 0; k0 < K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < K) {
            threadgroup half* As_n = u.sm + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            for (int idx = tid; idx < A_VEC; idx += NTH) {
                const int r = idx >> 2, c4 = (idx & 3) << 2;
                const int mr = min(m0_blk + r, M - 1);
                *(threadgroup half4*)(As_n + r * SA + c4) = *(device const half4*)(A + ulong(mr) * a.x_stride + nk + c4);
            }
            if (F == T_Q8_0)      hy4_v2_load_b16_fast_q8<TN, SA, NTH>(W, a.row_bytes, n0_blk, N, nk, Bs_n, tid);
            else if (F == T_BF16) hy4_v2_load_b16_fast_bf16<TN, SA, NTH>(W, a.row_bytes, n0_blk, N, nk, Bs_n, tid);
            else                  hy4_v2_load_b16<F, TN, SA, NTH>(W, a.row_bytes, n0_blk, N, nk, Bs_n, tid);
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
        if (nk < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }

    if (m0_blk + TM <= M && n0_blk + TN <= N) {
        device float* Cp = Y + ulong(m0_blk) * a.y_stride + n0_blk;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], Cp + ulong(m0 + 8 * i) * a.y_stride + n0 + 8 * j, a.y_stride);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* my_scr = u.out_scr + int(sg) * 64;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], my_scr, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(lane); e < 64; e += 32) {
                const int r = m0 + 8 * i + (e >> 3);
                const int c = n0 + 8 * j + (e & 7);
                if (m0_blk + r < M && n0_blk + c < N) Y[ulong(m0_blk + r) * a.y_stride + n0_blk + c] = my_scr[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
}

// 16 KiB exact double-buffered TK=32 Q8_0 dense prefill tile (SA=32, ulong2 A loads -> 2 TGs/core on M4).
kernel void hy4_v2_qmm_f16_q8_k32(device const half* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                                  device float* Y [[buffer(2)]], constant Hy4V2QmmArgs& a [[buffer(3)]],
                                  uint3 tg [[threadgroup_position_in_grid]],
                                  ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64, TN = 64, TK = 32, SA = 32, NB = 2, STAGE = (TM + TN) * SA;
    threadgroup union {
        half sm[STAGE * 2];
        float out_scr[4 * 64];
    } u;
    const int tid = int(sg) * 32 + int(lane);
    const int r = tid >> 1, p = tid & 1, c16 = p << 4;
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    const int M = int(a.n_tok), N = int(a.n_out), K = int(a.n_in);
    const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;
    device const uchar* w_row = W + ulong(min(n0_blk + r, N - 1)) * a.row_bytes;
    device const half* a_row = A + ulong(min(m0_blk + r, M - 1)) * a.x_stride + c16;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    auto unpack16 = [](device const uchar* bp, int half_idx, threadgroup half* dst) {
        const half dh = as_type<half>(*(device const ushort*)bp);
        device const packed_ushort4* uv = (device const packed_ushort4*)(bp + 2 + half_idx * 16);
        const ushort4 w0 = ushort4(uv[0]), w1 = ushort4(uv[1]);
        *(threadgroup half4*)(dst + 0)  = half4(as_type<char4>(w0.xy)) * dh;
        *(threadgroup half4*)(dst + 4)  = half4(as_type<char4>(w0.zw)) * dh;
        *(threadgroup half4*)(dst + 8)  = half4(as_type<char4>(w1.xy)) * dh;
        *(threadgroup half4*)(dst + 12) = half4(as_type<char4>(w1.zw)) * dh;
    };

    {
        device const ulong2* asrc = (device const ulong2*)a_row;
        threadgroup ulong2* adst = (threadgroup ulong2*)(u.sm + r * SA + c16);
        adst[0] = asrc[0];
        adst[1] = asrc[1];
        unpack16(w_row, p, u.sm + TM * SA + r * SA + c16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int st = 0;
    for (int k0 = 0; k0 < K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < K) {
            threadgroup half* As_n = u.sm + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            device const ulong2* asrc = (device const ulong2*)(a_row + nk);
            threadgroup ulong2* adst = (threadgroup ulong2*)(As_n + r * SA + c16);
            adst[0] = asrc[0];
            adst[1] = asrc[1];
            unpack16(w_row + ulong(nk >> 5) * 34ul, p, Bs_n + r * SA + c16);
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
        if (nk < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }
    if (m0_blk + TM <= M && n0_blk + TN <= N) {
        device float* Cp = Y + ulong(m0_blk) * a.y_stride + n0_blk;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], Cp + ulong(m0 + 8 * i) * a.y_stride + n0 + 8 * j, a.y_stride);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* my_scr = u.out_scr + int(sg) * 64;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], my_scr, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(lane); e < 64; e += 32) {
                const int rr = m0 + 8 * i + (e >> 3);
                const int cc = n0 + 8 * j + (e & 7);
                if (m0_blk + rr < M && n0_blk + cc < N) Y[ulong(m0_blk + rr) * a.y_stride + n0_blk + cc] = my_scr[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
}

#define HY4_V2_QMM_(F) template [[host_name("hy4_v2_qmm_f16_" #F "_64_64_4")]] \
    kernel decltype(hy4_v2_qmm_f16<F, 64, 64, 4>) hy4_v2_qmm_f16<F, 64, 64, 4>;
#define HY4_V2_QMM(F) HY4_V2_QMM_(F)
HY4_V2_QMM(T_F32) HY4_V2_QMM(T_F16) HY4_V2_QMM(T_BF16) HY4_V2_QMM(T_Q8_0)
HY4_V2_QMM(T_Q2_K) HY4_V2_QMM(T_Q3_K) HY4_V2_QMM(T_Q4_K) HY4_V2_QMM(T_Q5_K) HY4_V2_QMM(T_Q6_K)
HY4_V2_QMM(T_IQ2_XXS) HY4_V2_QMM(T_IQ2_XS) HY4_V2_QMM(T_IQ2_S)
HY4_V2_QMM(T_IQ3_XXS) HY4_V2_QMM(T_IQ3_S) HY4_V2_QMM(T_IQ4_NL) HY4_V2_QMM(T_IQ4_XS)
HY4_V2_QMM(T_Q1_0)

// Pure Metal 3 double-buffered FP16 dense GEMM fallback (64x64, TK=16 -> 10 KiB TG, 3 TGs/core, ragged edge safe).
kernel void hy4_v2_gemm_m3_f16_64_64_4(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]],
                                       device float* Y [[buffer(2)]], constant Hy4V2GemmArgs& a [[buffer(3)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       ushort sg [[simdgroup_index_in_threadgroup]],
                                       ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int TM = 64, TN = 64, TK = 16, SA = TK + 4, NB = 2, NTH = 128;
    constexpr int STAGE = (TM + TN) * SA;
    constexpr int VEC = (TM * TK) / 4;
    if (gemv_heads) {
        A += ulong(tg.z) * GEMV_HX;
        B += ulong(tg.z) * (GEMV_HW >> 1);
        Y += ulong(tg.z) * GEMV_HY;
    }
    threadgroup union {
        half sm[STAGE * 2];
        float out_scr[4 * 64];
    } u;
    const int tid = int(sg) * 32 + int(lane);
    const int m0_blk = int(tg.y) * TM, n0_blk = int(tg.x) * TN;
    const int M = a.M, N = a.N, K = a.K, ldc = a.ldc;
    const int m0 = (int(sg) / NB) * 32, n0 = (int(sg) % NB) * 32;

    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int idx = tid; idx < VEC; idx += NTH) {
        const int r = idx >> 2, c4 = (idx & 3) << 2;
        *(threadgroup half4*)(u.sm + r * SA + c4) =
            *(device const half4*)(A + ulong(min(m0_blk + r, M - 1)) * K + c4);
        *(threadgroup half4*)(u.sm + TM * SA + r * SA + c4) =
            *(device const half4*)(B + ulong(min(n0_blk + r, N - 1)) * K + c4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int st = 0;
    for (int k0 = 0; k0 < K; k0 += TK) {
        const int nk = k0 + TK, nst = st ^ 1;
        if (nk < K) {
            threadgroup half* As_n = u.sm + nst * STAGE;
            threadgroup half* Bs_n = As_n + TM * SA;
            for (int idx = tid; idx < VEC; idx += NTH) {
                const int r = idx >> 2, c4 = (idx & 3) << 2;
                *(threadgroup half4*)(As_n + r * SA + c4) =
                    *(device const half4*)(A + ulong(min(m0_blk + r, M - 1)) * K + nk + c4);
                *(threadgroup half4*)(Bs_n + r * SA + c4) =
                    *(device const half4*)(B + ulong(min(n0_blk + r, N - 1)) * K + nk + c4);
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
        if (nk < K) threadgroup_barrier(mem_flags::mem_threadgroup);
        st = nst;
    }
    if (m0_blk + TM <= M && n0_blk + TN <= N) {
        device float* Cp = Y + ulong(m0_blk) * ldc + n0_blk;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], Cp + ulong(m0 + 8 * i) * ldc + n0 + 8 * j, ldc);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* my_scr = u.out_scr + int(sg) * 64;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], my_scr, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(lane); e < 64; e += 32) {
                const int r = m0 + 8 * i + (e >> 3);
                const int c = n0 + 8 * j + (e & 7);
                if (m0_blk + r < M && n0_blk + c < N) Y[ulong(m0_blk + r) * ldc + n0_blk + c] = my_scr[e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
}

// ---- 5b. Pure Metal 3 Ragged-Tile MoE: hy4_v2_mm_gu6_m3<FG, FU> & hy4_v2_mm_down6_m3 (TK=64, MS=SG=4) -------------
template <int FG, int FU, int MS, int TN, int TK, int SG>
kernel void hy4_v2_mm_gu6_m3(device const uchar* Wg [[buffer(0)]], device const uchar* Wu [[buffer(1)]],
                             device const half* XS [[buffer(2)]], device half* HS [[buffer(3)]],
                             device const int2* tiles [[buffer(4)]], constant Hy4V2MoeMmArgs& a [[buffer(5)]],
                             uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(MS == SG, "hy4_v2_mm_gu6_m3 maps one simdgroup per 16-row subtile");
    constexpr int NTH = SG * 32, HALF_TH = NTH / 2, MB = 2, NQ = TN / 8;
    static_assert(2 * (2 * TN * TK) + 4 * (2 * SG * 64) <= 32768, "hy4_v2_mm_gu6_m3 TG mem exceeds 32 KiB");
    threadgroup half wg[TN * TK], wu[TN * TK];
    threadgroup float og[SG][64], ou[SG][64];
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y, f0 = int(tg.x) * TN;
    const int n_rem = max(1, int(a.n_ff) - f0);
    device const uchar* g0 = Wg + a.gate_off + ulong(e) * a.gate_stride + ulong(min(f0, int(a.n_ff) - 1)) * a.gate_row;
    device const uchar* u0 = Wu + a.up_off   + ulong(e) * a.up_stride   + ulong(min(f0, int(a.n_ff) - 1)) * a.up_row;
    const bool active = int(sg) < nsub;
    const int my_row0 = row0 + int(sg) * 16;

    simdgroup_float8x8 accg[MB][NQ], accu[MB][NQ];
    if (active) {
        for (int m = 0; m < MB; ++m)
            for (int q = 0; q < NQ; ++q) {
                accg[m][q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accu[m][q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
    }
    for (int k0 = 0; k0 < int(a.n_latent); k0 += TK) {
        if (tid < HALF_TH)
            hy4_v2_stage_w32<FG, TN, TK, TK, HALF_TH>(g0, a.gate_row, n_rem, k0, wg, tid);
        else
            hy4_v2_stage_w32<FU, TN, TK, TK, HALF_TH>(u0, a.up_row, n_rem, k0, wu, ushort(tid - HALF_TH));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (int k = 0; k < TK; k += 8) {
                simdgroup_half8x8 ma[MB];
                for (int m = 0; m < MB; ++m)
                    simdgroup_load(ma[m], XS + ulong(my_row0 + m * 8) * a.n_latent + k0 + k, a.n_latent);
                for (int q = 0; q < NQ; ++q) {
                    simdgroup_half8x8 mg, mu;
                    simdgroup_load(mg, wg + (q * 8) * TK + k, TK, ulong2(0, 0), true);
                    simdgroup_load(mu, wu + (q * 8) * TK + k, TK, ulong2(0, 0), true);
                    for (int m = 0; m < MB; ++m) {
                        simdgroup_multiply_accumulate(accg[m][q], ma[m], mg, accg[m][q]);
                        simdgroup_multiply_accumulate(accu[m][q], ma[m], mu, accu[m][q]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (int q = 0; q < NQ; ++q) {
            const int f = f0 + q * 8;
            for (int m = 0; m < MB; ++m) {
                simdgroup_store(accg[m][q], og[sg], 8);
                simdgroup_store(accu[m][q], ou[sg], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int it = lane; it < 64; it += 32) {
                    const int r = it >> 3, c = it & 7;
                    if (f + c < int(a.n_ff))
                        HS[ulong(my_row0 + m * 8 + r) * a.n_ff + f + c] =
                            hy4_v2_hsat(hy4_v2_clamped_swiglu(og[sg][it], ou[sg][it], a.limit));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// Low-TG-mem M3/M4 MoE variant (mm_gu6_tg): reuses ONE 8 KiB weight tile for gate then up -> 3 TGs/core on Apple9!
template <int FG, int FU, int MS, int TN, int TK, int SG>
kernel void hy4_v2_mm_gu6_tg(device const uchar* Wg [[buffer(0)]], device const uchar* Wu [[buffer(1)]],
                             device const half* XS [[buffer(2)]], device half* HS [[buffer(3)]],
                             device const int2* tiles [[buffer(4)]], constant Hy4V2MoeMmArgs& a [[buffer(5)]],
                             uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(MS == SG, "hy4_v2_mm_gu6_tg maps one simdgroup per 16-row subtile");
    constexpr int NTH = SG * 32, MB = 2, NQ = TN / 8;
    threadgroup union {
        half wt[TN * TK];      // 4 KiB (TN=32, TK=64) or 8 KiB (TN=32, TK=128) -> 3 TGs/core on M3/M4!
        float scr[SG * 2][64];
    } u;
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y, f0 = int(tg.x) * TN;
    const int n_rem = max(1, int(a.n_ff) - f0);
    device const uchar* g0 = Wg + a.gate_off + ulong(e) * a.gate_stride + ulong(min(f0, int(a.n_ff) - 1)) * a.gate_row;
    device const uchar* u0 = Wu + a.up_off   + ulong(e) * a.up_stride   + ulong(min(f0, int(a.n_ff) - 1)) * a.up_row;
    const bool active = int(sg) < nsub;
    const int my_row0 = row0 + int(sg) * 16;

    simdgroup_float8x8 accg[MB][NQ], accu[MB][NQ];
    if (active) {
        for (int m = 0; m < MB; ++m)
            for (int q = 0; q < NQ; ++q) {
                accg[m][q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                accu[m][q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
    }
    for (int k0 = 0; k0 < int(a.n_latent); k0 += TK) {
        // Phase 1: gate
        hy4_v2_stage_w32<FG, TN, TK, TK, NTH>(g0, a.gate_row, n_rem, k0, u.wt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (int k = 0; k < TK; k += 8) {
                simdgroup_half8x8 ma[MB];
                for (int m = 0; m < MB; ++m)
                    simdgroup_load(ma[m], XS + ulong(my_row0 + m * 8) * a.n_latent + k0 + k, a.n_latent);
                for (int q = 0; q < NQ; ++q) {
                    simdgroup_half8x8 mg;
                    simdgroup_load(mg, u.wt + (q * 8) * TK + k, TK, ulong2(0, 0), true);
                    for (int m = 0; m < MB; ++m) simdgroup_multiply_accumulate(accg[m][q], ma[m], mg, accg[m][q]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 2: up (reusing the exact same TG memory!)
        hy4_v2_stage_w32<FU, TN, TK, TK, NTH>(u0, a.up_row, n_rem, k0, u.wt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (int k = 0; k < TK; k += 8) {
                simdgroup_half8x8 ma[MB];
                for (int m = 0; m < MB; ++m)
                    simdgroup_load(ma[m], XS + ulong(my_row0 + m * 8) * a.n_latent + k0 + k, a.n_latent);
                for (int q = 0; q < NQ; ++q) {
                    simdgroup_half8x8 mu;
                    simdgroup_load(mu, u.wt + (q * 8) * TK + k, TK, ulong2(0, 0), true);
                    for (int m = 0; m < MB; ++m) simdgroup_multiply_accumulate(accu[m][q], ma[m], mu, accu[m][q]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (int q = 0; q < NQ; ++q) {
            const int f = f0 + q * 8;
            for (int m = 0; m < MB; ++m) {
                simdgroup_store(accg[m][q], u.scr[sg * 2], 8);
                simdgroup_store(accu[m][q], u.scr[sg * 2 + 1], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int it = lane; it < 64; it += 32) {
                    const int r = it >> 3, c = it & 7;
                    if (f + c < int(a.n_ff))
                        HS[ulong(my_row0 + m * 8 + r) * a.n_ff + f + c] =
                            hy4_v2_hsat(hy4_v2_clamped_swiglu(u.scr[sg * 2][it], u.scr[sg * 2 + 1][it], a.limit));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template <int F, int MS, int TN, int TK, int SG>
kernel void hy4_v2_mm_down6_m3(device const uchar* Wd [[buffer(0)]], device const half* HS [[buffer(1)]],
                               device float* YE [[buffer(2)]], device const int2* tiles [[buffer(3)]],
                               constant Hy4V2MoeMmArgs& a [[buffer(4)]],
                               uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    static_assert(MS == SG, "hy4_v2_mm_down6_m3 maps one simdgroup per 16-row subtile");
    constexpr int NTH = SG * 32, MB = 2, NQ = TN / 8;
    static_assert(2 * TN * TK <= 32768, "hy4_v2_mm_down6_m3 TG mem exceeds 32 KiB");
    threadgroup half wd[TN * TK];
    const int2 tl = tiles[tg.y];
    const int e = tl.x & 0xFFFF, nsub = tl.x >> 16, row0 = tl.y, d0 = int(tg.x) * TN;
    const int n_rem = max(1, int(a.n_latent) - d0);
    device const uchar* w0 = Wd + a.down_off + ulong(e) * a.down_stride + ulong(min(d0, int(a.n_latent) - 1)) * a.down_row;
    const bool active = int(sg) < nsub;
    const int my_row0 = row0 + int(sg) * 16;

    simdgroup_float8x8 acc[MB][NQ];
    if (active) {
        for (int m = 0; m < MB; ++m)
            for (int q = 0; q < NQ; ++q) acc[m][q] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int k0 = 0; k0 < int(a.n_ff); k0 += TK) {
        hy4_v2_stage_w32<F, TN, TK, TK, NTH>(w0, a.down_row, n_rem, k0, wd, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (int k = 0; k < TK; k += 8) {
                simdgroup_half8x8 ma[MB];
                for (int m = 0; m < MB; ++m)
                    simdgroup_load(ma[m], HS + ulong(my_row0 + m * 8) * a.n_ff + k0 + k, a.n_ff);
                for (int q = 0; q < NQ; ++q) {
                    simdgroup_half8x8 mw;
                    simdgroup_load(mw, wd + (q * 8) * TK + k, TK, ulong2(0, 0), true);
                    for (int m = 0; m < MB; ++m) simdgroup_multiply_accumulate(acc[m][q], ma[m], mw, acc[m][q]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (int q = 0; q < NQ; ++q)
            if (d0 + q * 8 + 8 <= int(a.n_latent))
                for (int m = 0; m < MB; ++m)
                    simdgroup_store(acc[m][q], YE + ulong(my_row0 + m * 8) * a.n_latent + d0 + q * 8, a.n_latent);
    }
    (void)lane;
}

#define HY4_V2_M3_GU_(FG, FU) \
    template [[host_name("hy4_v2_mm_gu6_m3_" #FG "_" #FU "_4_32_64_4")]] \
        kernel decltype(hy4_v2_mm_gu6_m3<FG, FU, 4, 32, 64, 4>) hy4_v2_mm_gu6_m3<FG, FU, 4, 32, 64, 4>; \
    template [[host_name("hy4_v2_mm_gu6_tg_" #FG "_" #FU "_4_32_128_4")]] \
        kernel decltype(hy4_v2_mm_gu6_tg<FG, FU, 4, 32, 128, 4>) hy4_v2_mm_gu6_tg<FG, FU, 4, 32, 128, 4>;
#define HY4_V2_M3_DN_(F) \
    template [[host_name("hy4_v2_mm_down6_m3_" #F "_4_64_64_4")]] \
        kernel decltype(hy4_v2_mm_down6_m3<F, 4, 64, 64, 4>) hy4_v2_mm_down6_m3<F, 4, 64, 64, 4>;
#define HY4_V2_M3_GU(FG, FU) HY4_V2_M3_GU_(FG, FU)
#define HY4_V2_M3_DN(F)      HY4_V2_M3_DN_(F)

HY4_V2_M3_GU(T_IQ2_XXS, T_IQ2_XXS) HY4_V2_M3_DN(T_IQ2_XXS)
HY4_V2_M3_GU(T_IQ2_XS,  T_IQ2_XS)  HY4_V2_M3_DN(T_IQ2_XS)
HY4_V2_M3_GU(T_IQ2_S,   T_IQ2_S)   HY4_V2_M3_DN(T_IQ2_S)
HY4_V2_M3_GU(T_IQ3_XXS, T_IQ3_XXS) HY4_V2_M3_DN(T_IQ3_XXS)
HY4_V2_M3_GU(T_IQ3_S,   T_IQ3_S)   HY4_V2_M3_DN(T_IQ3_S)
HY4_V2_M3_GU(T_IQ4_NL,  T_IQ4_NL)  HY4_V2_M3_DN(T_IQ4_NL)
HY4_V2_M3_GU(T_IQ4_XS,  T_IQ4_XS)  HY4_V2_M3_DN(T_IQ4_XS)
HY4_V2_M3_GU(T_Q1_0,    T_Q1_0)    HY4_V2_M3_DN(T_Q1_0)
HY4_V2_M3_GU(T_Q2_K,    T_Q2_K)    HY4_V2_M3_DN(T_Q2_K)
HY4_V2_M3_GU(T_Q3_K,    T_Q3_K)    HY4_V2_M3_DN(T_Q3_K)
HY4_V2_M3_GU(T_Q4_K,    T_Q4_K)    HY4_V2_M3_DN(T_Q4_K)
HY4_V2_M3_GU(T_Q5_K,    T_Q5_K)    HY4_V2_M3_DN(T_Q5_K)
HY4_V2_M3_GU(T_Q6_K,    T_Q6_K)    HY4_V2_M3_DN(T_Q6_K)
HY4_V2_M3_GU(T_Q8_0,    T_Q8_0)    HY4_V2_M3_DN(T_Q8_0)
HY4_V2_M3_GU(T_BF16,    T_BF16)    HY4_V2_M3_DN(T_BF16)
HY4_V2_M3_GU(T_IQ2_XXS, T_IQ2_S)   HY4_V2_M3_GU(T_IQ2_S, T_IQ2_XXS)
HY4_V2_M3_GU(T_Q2_K,    T_Q3_K)    HY4_V2_M3_GU(T_Q3_K,  T_Q2_K)
HY4_V2_M3_GU(T_Q3_K,    T_Q4_K)    HY4_V2_M3_GU(T_Q4_K,  T_Q3_K)
HY4_V2_M3_GU(T_IQ2_XXS, T_Q2_K)    HY4_V2_M3_GU(T_Q2_K,  T_IQ2_XXS)
HY4_V2_M3_GU(T_IQ2_S,   T_Q2_K)    HY4_V2_M3_GU(T_Q2_K,  T_IQ2_S)
HY4_V2_M3_GU(T_IQ2_S,   T_Q3_K)    HY4_V2_M3_GU(T_Q3_K,  T_IQ2_S)
HY4_V2_M3_GU(T_Q2_K,    T_Q4_K)    HY4_V2_M3_GU(T_Q4_K,  T_Q2_K)

// ====================================================================================================================
// 6. FP16 DECODE KERNELS (gemv16 + gemv16_pair + NE=1..8 dedup verify MoE + M4 spill-free down)
//    Operates on half activations xh (2x FP16 SIMD ALU throughput on M1-M4 & lower register pressure on M5),
//    accumulating partial products in half/float with explicit FMA and writing FP32 output.
// ====================================================================================================================
struct Hy4V2Gemv16Args {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint row_bytes;
    uint x_stride;   // halves between tokens
    uint y_stride;   // floats between tokens
};

// Accumulate 32-element block dot of row against `ntok` half activation vectors using Hy4W8<F> (4 pairs of 8 weights).
template <int F, int NTOK_C>
static inline void hy4_v2_dot32_f16(device const uchar* row, int k0, device const half* xh, uint x_stride,
                                    thread float* acc) {
    // Decode 32 weights into 8 half4s once, apply across all NTOK_C tokens!
    half4 w[8];
#pragma clang loop unroll(full)
    for (int p = 0; p < 4; ++p) {
        Hy4W8<F>::run(row, k0 + p * 4, w[p], w[p + 4]);
    }
    for (int t = 0; t < NTOK_C; ++t) {
        device const half4* xp = (device const half4*)(xh + ulong(t) * x_stride + k0);
        half4 s0 = half4(0.0h), s1 = half4(0.0h);
        s0 = fma(w[0], xp[0], s0); s1 = fma(w[1], xp[1], s1);
        s0 = fma(w[2], xp[2], s0); s1 = fma(w[3], xp[3], s1);
        s0 = fma(w[4], xp[4], s0); s1 = fma(w[5], xp[5], s1);
        s0 = fma(w[6], xp[6], s0); s1 = fma(w[7], xp[7], s1);
        const half4 st = s0 + s1;
        acc[t] += (float(st.x) + float(st.y)) + (float(st.z) + float(st.w));
    }
}

// Fast zero-register-pressure streaming Q8_0 / BF16 specializations for gemv16
template <int NTOK_C>
static inline void hy4_v2_dot32_q8_f16(device const uchar* row, int k0, device const half* xh, uint x_stride,
                                       thread float* acc) {
    device const uchar* b = row + ulong(k0 >> 5) * 34ul;
    const float d = rdh(b);
    device const ushort* p = (device const ushort*)(b + 2);
    half4 s0[NTOK_C], s1[NTOK_C];
    for (int t = 0; t < NTOK_C; ++t) { s0[t] = half4(0.0h); s1[t] = half4(0.0h); }
    for (int j = 0; j < 4; ++j) {
        const ushort2 u0 = ushort2(p[2 * j], p[2 * j + 1]);
        const ushort2 u1 = ushort2(p[8 + 2 * j], p[8 + 2 * j + 1]);
        const half4 q0 = half4(as_type<char4>(u0));
        const half4 q1 = half4(as_type<char4>(u1));
        for (int t = 0; t < NTOK_C; ++t) {
            device const half4* xp = (device const half4*)(xh + ulong(t) * x_stride + k0);
            s0[t] = fma(q0, xp[j], s0[t]);
            s1[t] = fma(q1, xp[4 + j], s1[t]);
        }
    }
    for (int t = 0; t < NTOK_C; ++t) {
        const half4 st = s0[t] + s1[t];
        acc[t] = fma(d, (float(st.x) + float(st.y)) + (float(st.z) + float(st.w)), acc[t]);
    }
}

template <int F, int LPR, int NR, int SG, int KS>
kernel void hy4_v2_gemv16(device const uchar* W [[buffer(0)]], device const half* xh [[buffer(1)]],
                          device float* y [[buffer(2)]], constant Hy4V2Gemv16Args& a [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS, RG = 32 / LPR, RPT = RS * RG * NR;
    if (gemv_heads) {
        W  += ulong(tg.y) * GEMV_HW;
        xh += ulong(tg.y) * GEMV_HX;
        y  += ulong(tg.y) * GEMV_HY;
    }
    threadgroup float red[KS > 1 ? KS * RPT * 8 : 1];
    const int ks = int(sg) / RS, rs = int(sg) % RS;
    const int li = int(lane) % LPR;
    const int lrow0 = (rs * RG + int(lane) / LPR) * NR;
    const int row0 = int(tg.x) * RPT + lrow0;
    const int nb32 = int(a.n_in) >> 5;
    const int b0 = ks * nb32 / KS, b1 = (ks + 1) * nb32 / KS;

    float acc[NR][8];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) acc[r][t] = 0.0f;

    device const uchar* rp[NR];
    for (int r = 0; r < NR; ++r) rp[r] = W + ulong(min(row0 + r, int(a.n_out) - 1)) * a.row_bytes;

    for (int bi = b0 + li; bi < b1; bi += LPR) {
        const int k0 = bi << 5;
        for (int r = 0; r < NR; ++r) {
            if (F == T_Q8_0 && !hy4_v2_decode_once) {
                if (NTOK == 1)      hy4_v2_dot32_q8_f16<1>(rp[r], k0, xh, a.x_stride, acc[r]);
                else if (NTOK == 2) hy4_v2_dot32_q8_f16<2>(rp[r], k0, xh, a.x_stride, acc[r]);
                else if (NTOK == 3) hy4_v2_dot32_q8_f16<3>(rp[r], k0, xh, a.x_stride, acc[r]);
                else if (NTOK == 4) hy4_v2_dot32_q8_f16<4>(rp[r], k0, xh, a.x_stride, acc[r]);
                else if (NTOK == 5) hy4_v2_dot32_q8_f16<5>(rp[r], k0, xh, a.x_stride, acc[r]);
                else if (NTOK == 6) hy4_v2_dot32_q8_f16<6>(rp[r], k0, xh, a.x_stride, acc[r]);
                else if (NTOK == 7) hy4_v2_dot32_q8_f16<7>(rp[r], k0, xh, a.x_stride, acc[r]);
                else                hy4_v2_dot32_q8_f16<8>(rp[r], k0, xh, a.x_stride, acc[r]);
            } else {
                half4 w[8];
#pragma clang loop unroll(full)
                for (int p = 0; p < 4; ++p) Hy4W8<F>::run(rp[r], k0 + p * 4, w[p], w[p + 4]);
                for (int t = 0; t < NTOK; ++t) {
                    device const half4* xp = (device const half4*)(xh + ulong(t) * a.x_stride + k0);
                    half4 s0 = fma(w[0], xp[0], fma(w[2], xp[2], fma(w[4], xp[4], w[6] * xp[6])));
                    half4 s1 = fma(w[1], xp[1], fma(w[3], xp[3], fma(w[5], xp[5], w[7] * xp[7])));
                    const half4 st = s0 + s1;
                    acc[r][t] += (float(st.x) + float(st.y)) + (float(st.z) + float(st.w));
                }
            }
        }
    }

    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < NTOK; ++t) {
            const float v = hy4_flash_lane_sum<LPR>(acc[r][t], false);
            if (KS == 1) {
                if (li == 0 && row0 + r < int(a.n_out)) y[ulong(t) * a.y_stride + row0 + r] = v;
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
                    if (row0 + r < int(a.n_out)) y[ulong(t) * a.y_stride + row0 + r] = v;
                }
    }
}

#define HY4_V2_GV16_(F, L, R, S, K) template [[host_name("hy4_v2_gemv16_" #F "_" #L "_" #R "_" #S "_" #K)]] \
    kernel decltype(hy4_v2_gemv16<F, L, R, S, K>) hy4_v2_gemv16<F, L, R, S, K>;
#define HY4_V2_GV16_SET(F) \
    HY4_V2_GV16_(F, 32, 1, 4, 1) HY4_V2_GV16_(F, 32, 2, 4, 1) HY4_V2_GV16_(F, 32, 1, 8, 2) HY4_V2_GV16_(F, 32, 2, 8, 2) \
    HY4_V2_GV16_(F, 16, 1, 4, 1) HY4_V2_GV16_(F, 16, 2, 4, 1) HY4_V2_GV16_(F, 8, 1, 4, 1) HY4_V2_GV16_(F, 8, 2, 4, 1)

HY4_V2_GV16_SET(T_F32) HY4_V2_GV16_SET(T_BF16) HY4_V2_GV16_SET(T_Q8_0) HY4_V2_GV16_SET(T_F16)
HY4_V2_GV16_SET(T_IQ2_XXS) HY4_V2_GV16_SET(T_IQ2_XS) HY4_V2_GV16_SET(T_IQ2_S)
HY4_V2_GV16_SET(T_IQ3_XXS) HY4_V2_GV16_SET(T_IQ3_S) HY4_V2_GV16_SET(T_IQ4_NL) HY4_V2_GV16_SET(T_IQ4_XS)
HY4_V2_GV16_SET(T_Q2_K) HY4_V2_GV16_SET(T_Q3_K) HY4_V2_GV16_SET(T_Q4_K) HY4_V2_GV16_SET(T_Q5_K) HY4_V2_GV16_SET(T_Q6_K)
HY4_V2_GV16_SET(T_Q1_0)

// ---- 6b. Fused Shared Gate+Up+SwiGLU FP16 GEMV (reads xh ONCE for both gate & up!) --------------------------------
struct Hy4V2PairArgs {
    uint n_in;
    uint n_out;
    uint n_tok;
    uint gate_row;
    uint up_row;
    uint x_stride;
    uint y_stride;
    float limit;
};

template <int FG, int FU, int LPR, int SG>
kernel void hy4_v2_gemv16_pair(device const uchar* Wg [[buffer(0)]], device const uchar* Wu [[buffer(1)]],
                               device const half* xh [[buffer(2)]], device float* h [[buffer(3)]],
                               constant Hy4V2PairArgs& a [[buffer(4)]],
                               uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RG = 32 / LPR;
    const int li = int(lane) % LPR;
    const int row = (int(tg.x) * SG + int(sg)) * RG + int(lane) / LPR;
    const int rr = min(row, int(a.n_out) - 1);
    device const uchar* rg = Wg + ulong(rr) * a.gate_row;
    device const uchar* ru = Wu + ulong(rr) * a.up_row;
    float ag[8], au[8];
    for (int t = 0; t < NTOK; ++t) ag[t] = au[t] = 0.0f;
    const int nb32 = int(a.n_in) >> 5;
    for (int bi = li; bi < nb32; bi += LPR) {
        const int k0 = bi << 5;
        half4 wg[8], wu[8];
#pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            Hy4W8<FG>::run(rg, k0 + p * 4, wg[p], wg[p + 4]);
            Hy4W8<FU>::run(ru, k0 + p * 4, wu[p], wu[p + 4]);
        }
        for (int t = 0; t < NTOK; ++t) {
            device const half4* xp = (device const half4*)(xh + ulong(t) * a.x_stride + k0);
            half4 sg0 = fma(wg[0], xp[0], fma(wg[2], xp[2], fma(wg[4], xp[4], wg[6] * xp[6])));
            half4 sg1 = fma(wg[1], xp[1], fma(wg[3], xp[3], fma(wg[5], xp[5], wg[7] * xp[7])));
            half4 su0 = fma(wu[0], xp[0], fma(wu[2], xp[2], fma(wu[4], xp[4], wu[6] * xp[6])));
            half4 su1 = fma(wu[1], xp[1], fma(wu[3], xp[3], fma(wu[5], xp[5], wu[7] * xp[7])));
            const half4 sgt = sg0 + sg1, sut = su0 + su1;
            ag[t] += (float(sgt.x) + float(sgt.y)) + (float(sgt.z) + float(sgt.w));
            au[t] += (float(sut.x) + float(sut.y)) + (float(sut.z) + float(sut.w));
        }
    }
    for (int t = 0; t < NTOK; ++t) {
        const float gv = hy4_flash_lane_sum<LPR>(ag[t], false);
        const float uv = hy4_flash_lane_sum<LPR>(au[t], false);
        if (li == 0 && row < int(a.n_out))
            h[ulong(t) * a.y_stride + row] = hy4_v2_clamped_swiglu(gv, uv, a.limit);
    }
}

template [[host_name("hy4_v2_gemv16_pair_8_8")]]   kernel decltype(hy4_v2_gemv16_pair<T_Q8_0, T_Q8_0, 16, 4>) hy4_v2_gemv16_pair<T_Q8_0, T_Q8_0, 16, 4>;
template [[host_name("hy4_v2_gemv16_pair_30_30")]] kernel decltype(hy4_v2_gemv16_pair<T_BF16, T_BF16, 16, 4>) hy4_v2_gemv16_pair<T_BF16, T_BF16, 16, 4>;
template [[host_name("hy4_v2_gemv16_pair_12_12")]] kernel decltype(hy4_v2_gemv16_pair<T_Q4_K, T_Q4_K, 16, 4>) hy4_v2_gemv16_pair<T_Q4_K, T_Q4_K, 16, 4>;
template [[host_name("hy4_v2_gemv16_pair_14_14")]] kernel decltype(hy4_v2_gemv16_pair<T_Q6_K, T_Q6_K, 16, 4>) hy4_v2_gemv16_pair<T_Q6_K, T_Q6_K, 16, 4>;
template [[host_name("hy4_v2_gemv16_pair_20_20")]] kernel decltype(hy4_v2_gemv16_pair<T_IQ4_NL, T_IQ4_NL, 16, 4>) hy4_v2_gemv16_pair<T_IQ4_NL, T_IQ4_NL, 16, 4>;

// ---- 6c. Deduplicated W=1..8 Verify MoE FP16 Kernels (Single-Pass NE=1..8, Mixed gate!=up, M4 NR=1 Spill-Free!) ----
// Reads every colliding expert across W=1..8 DFly2.1 verify tokens ONCE (no NE=4 split -> 2x fewer weight reads
// when 5..8 verify tokens collide on a hot expert!) and keeps M4 down-tile at NR=1 to eliminate register spills!
struct Hy4V2VerifyMoeArgs {
    ulong gate_off;
    ulong up_off;
    ulong down_off;
    ulong gate_stride;
    ulong up_stride;
    ulong down_stride;
    uint gate_row;
    uint up_row;
    uint down_row;
    uint n_latent;
    uint n_ff;
    uint n_tok;
    uint topk;
    uint off_ng;
    uint off_gexp;
    uint off_gstart;
    uint off_etok;
    uint off_ew;
    uint off_tokent;
    float limit;
};

template <int FG, int FU, int LPR, int SG>
kernel void hy4_v2_moe_gu16(device const uchar* Wg [[buffer(0)]], device const uchar* Wu [[buffer(1)]],
                            device const half* xh [[buffer(2)]], device half* hh [[buffer(3)]],
                            device const int* plan [[buffer(4)]], constant Hy4V2VerifyMoeArgs& a [[buffer(5)]],
                            uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RG = 32 / LPR;
    const int ng = plan[a.off_ng];
    const int g = int(tg.y);
    if (g >= ng) return;
    const int c = plan[a.off_gstart + g];
    const int ne = plan[a.off_gstart + g + 1] - c;
    if (ne <= 0) return;

    const int li = int(lane) % LPR;
    const int row = (int(tg.x) * SG + int(sg)) * RG + int(lane) / LPR;
    const int rr = min(row, int(a.n_ff) - 1);
    const ulong ex = ulong(plan[a.off_gexp + g]);
    device const uchar* gr = Wg + a.gate_off + ex * a.gate_stride + ulong(rr) * a.gate_row;
    device const uchar* ur = Wu + a.up_off   + ex * a.up_stride   + ulong(rr) * a.up_row;
    device const int* etok = plan + a.off_etok + c;
    const int nb32 = int(a.n_latent) >> 5;

    // Single pass up to 8 colliding tokens per expert (kMaxWindow = 8)!
    for (int kbase = 0; kbase < ne; kbase += 8) {
        const int m = min(8, ne - kbase);
        int toks[8];
        for (int t = 0; t < m; ++t) toks[t] = etok[kbase + t];
        float ag[8], au[8];
        for (int t = 0; t < m; ++t) ag[t] = au[t] = 0.0f;

        for (int bi = li; bi < nb32; bi += LPR) {
            const int k0 = bi << 5;
            half4 wg[8], wu[8];
#pragma clang loop unroll(full)
            for (int p = 0; p < 4; ++p) {
                Hy4W8<FG>::run(gr, k0 + p * 4, wg[p], wg[p + 4]);
                Hy4W8<FU>::run(ur, k0 + p * 4, wu[p], wu[p + 4]);
            }
            for (int t = 0; t < m; ++t) {
                device const half4* xp = (device const half4*)(xh + ulong(toks[t]) * a.n_latent + k0);
                half4 sg0 = fma(wg[0], xp[0], fma(wg[2], xp[2], fma(wg[4], xp[4], wg[6] * xp[6])));
                half4 sg1 = fma(wg[1], xp[1], fma(wg[3], xp[3], fma(wg[5], xp[5], wg[7] * xp[7])));
                half4 su0 = fma(wu[0], xp[0], fma(wu[2], xp[2], fma(wu[4], xp[4], wu[6] * xp[6])));
                half4 su1 = fma(wu[1], xp[1], fma(wu[3], xp[3], fma(wu[5], xp[5], wu[7] * xp[7])));
                const half4 sgt = sg0 + sg1, sut = su0 + su1;
                ag[t] += (float(sgt.x) + float(sgt.y)) + (float(sgt.z) + float(sgt.w));
                au[t] += (float(sut.x) + float(sut.y)) + (float(sut.z) + float(sut.w));
            }
        }
        for (int t = 0; t < m; ++t) {
            const float gv = hy4_flash_lane_sum<LPR>(ag[t], false);
            const float uv = hy4_flash_lane_sum<LPR>(au[t], false);
            if (li == 0 && row < int(a.n_ff))
                hh[ulong(c + kbase + t) * a.n_ff + row] = hy4_v2_hsat(hy4_v2_clamped_swiglu(gv, uv, a.limit));
        }
    }
}

// M4-spill-free (NR = 1!) deduplicated NE = 1..8 FP16 MoE down projection (applies routing weight ew).
template <int F, int LPR, int SG>
kernel void hy4_v2_moe_down16_m4(device const uchar* Wd [[buffer(0)]], device const half* hh [[buffer(1)]],
                                 device float* ye [[buffer(2)]], device const int* plan [[buffer(3)]],
                                 constant Hy4V2VerifyMoeArgs& a [[buffer(4)]],
                                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RG = 32 / LPR;
    const int ng = plan[a.off_ng];
    const int g = int(tg.y);
    if (g >= ng) return;
    const int c = plan[a.off_gstart + g];
    const int ne = plan[a.off_gstart + g + 1] - c;
    if (ne <= 0) return;

    const int li = int(lane) % LPR;
    const int row = (int(tg.x) * SG + int(sg)) * RG + int(lane) / LPR;
    const int rr = min(row, int(a.n_latent) - 1);
    const ulong ex = ulong(plan[a.off_gexp + g]);
    device const uchar* dr = Wd + a.down_off + ex * a.down_stride + ulong(rr) * a.down_row;
    const int nb32 = int(a.n_ff) >> 5;

    for (int kbase = 0; kbase < ne; kbase += 8) {
        const int m = min(8, ne - kbase);
        float ac[8];
        for (int t = 0; t < m; ++t) ac[t] = 0.0f;

        for (int bi = li; bi < nb32; bi += LPR) {
            const int k0 = bi << 5;
            half4 wd[8];
#pragma clang loop unroll(full)
            for (int p = 0; p < 4; ++p) Hy4W8<F>::run(dr, k0 + p * 4, wd[p], wd[p + 4]);
            for (int t = 0; t < m; ++t) {
                device const half4* hp = (device const half4*)(hh + ulong(c + kbase + t) * a.n_ff + k0);
                half4 s0 = fma(wd[0], hp[0], fma(wd[2], hp[2], fma(wd[4], hp[4], wd[6] * hp[6])));
                half4 s1 = fma(wd[1], hp[1], fma(wd[3], hp[3], fma(wd[5], hp[5], wd[7] * hp[7])));
                const half4 st = s0 + s1;
                ac[t] += (float(st.x) + float(st.y)) + (float(st.z) + float(st.w));
            }
        }
        for (int t = 0; t < m; ++t) {
            const float v = hy4_flash_lane_sum<LPR>(ac[t], false);
            if (li == 0 && row < int(a.n_latent))
                ye[ulong(c + kbase + t) * a.n_latent + row] = v * as_type<float>(plan[a.off_ew + c + kbase + t]);
        }
    }
}

#define HY4_V2_MOE16_GU_(FG, FU) template [[host_name("hy4_v2_moe_gu16_" #FG "_" #FU "_8_4")]] \
    kernel decltype(hy4_v2_moe_gu16<FG, FU, 8, 4>) hy4_v2_moe_gu16<FG, FU, 8, 4>;
#define HY4_V2_MOE16_DN_(F) \
    template [[host_name("hy4_v2_moe_down16_m4_" #F "_8_4")]] \
        kernel decltype(hy4_v2_moe_down16_m4<F, 8, 4>) hy4_v2_moe_down16_m4<F, 8, 4>; \
    template [[host_name("hy4_v2_moe_down16_m4_" #F "_4_4")]] \
        kernel decltype(hy4_v2_moe_down16_m4<F, 4, 4>) hy4_v2_moe_down16_m4<F, 4, 4>;
#define HY4_V2_MOE16_GU(FG, FU) HY4_V2_MOE16_GU_(FG, FU)
#define HY4_V2_MOE16_DN(F)      HY4_V2_MOE16_DN_(F)

HY4_V2_MOE16_GU(T_IQ2_XXS, T_IQ2_XXS) HY4_V2_MOE16_DN(T_IQ2_XXS)
HY4_V2_MOE16_GU(T_IQ2_XS,  T_IQ2_XS)  HY4_V2_MOE16_DN(T_IQ2_XS)
HY4_V2_MOE16_GU(T_IQ2_S,   T_IQ2_S)   HY4_V2_MOE16_DN(T_IQ2_S)
HY4_V2_MOE16_GU(T_IQ3_XXS, T_IQ3_XXS) HY4_V2_MOE16_DN(T_IQ3_XXS)
HY4_V2_MOE16_GU(T_IQ3_S,   T_IQ3_S)   HY4_V2_MOE16_DN(T_IQ3_S)
HY4_V2_MOE16_GU(T_IQ4_NL,  T_IQ4_NL)  HY4_V2_MOE16_DN(T_IQ4_NL)
HY4_V2_MOE16_GU(T_IQ4_XS,  T_IQ4_XS)  HY4_V2_MOE16_DN(T_IQ4_XS)
HY4_V2_MOE16_GU(T_Q1_0,    T_Q1_0)    HY4_V2_MOE16_DN(T_Q1_0)
HY4_V2_MOE16_GU(T_Q2_K,    T_Q2_K)    HY4_V2_MOE16_DN(T_Q2_K)
HY4_V2_MOE16_GU(T_Q3_K,    T_Q3_K)    HY4_V2_MOE16_DN(T_Q3_K)
HY4_V2_MOE16_GU(T_Q4_K,    T_Q4_K)    HY4_V2_MOE16_DN(T_Q4_K)
HY4_V2_MOE16_GU(T_Q5_K,    T_Q5_K)    HY4_V2_MOE16_DN(T_Q5_K)
HY4_V2_MOE16_GU(T_Q6_K,    T_Q6_K)    HY4_V2_MOE16_DN(T_Q6_K)
HY4_V2_MOE16_GU(T_Q8_0,    T_Q8_0)    HY4_V2_MOE16_DN(T_Q8_0)
HY4_V2_MOE16_GU(T_BF16,    T_BF16)    HY4_V2_MOE16_DN(T_BF16)
HY4_V2_MOE16_GU(T_IQ2_XXS, T_IQ2_S)   HY4_V2_MOE16_GU(T_IQ2_S, T_IQ2_XXS)
HY4_V2_MOE16_GU(T_Q2_K,    T_Q3_K)    HY4_V2_MOE16_GU(T_Q3_K,  T_Q2_K)
HY4_V2_MOE16_GU(T_Q3_K,    T_Q4_K)    HY4_V2_MOE16_GU(T_Q4_K,  T_Q3_K)
HY4_V2_MOE16_GU(T_IQ2_XXS, T_Q2_K)    HY4_V2_MOE16_GU(T_Q2_K,  T_IQ2_XXS)
HY4_V2_MOE16_GU(T_IQ2_S,   T_Q2_K)    HY4_V2_MOE16_GU(T_Q2_K,  T_IQ2_S)
HY4_V2_MOE16_GU(T_IQ2_S,   T_Q3_K)    HY4_V2_MOE16_GU(T_Q3_K,  T_IQ2_S)
HY4_V2_MOE16_GU(T_Q2_K,    T_Q4_K)    HY4_V2_MOE16_GU(T_Q4_K,  T_Q2_K)
