// ink_moe_common.glsl - second prelude for the mixed-codec MoE kernels.
// Concatenated AFTER ink_common.glsl, BEFORE the kernel body.
// Declares the sec4 dl-wrap pieces as an array of buffer blocks so
// InkExpertDev::chunk_idx selects the flat piece index dynamically (Metal's
// ink_sec4_ptr). Each bound element covers ONE piece, so piece count - not
// buffer count - is what the array must hold (<=64, checked at load).
// Divergent per-invocation index: requires nonuniformEXT + descriptorIndexing.
layout(set=0, binding=0) readonly buffer Sec4B { uint8_t d[]; } sec4[64];
#define S4C(c) sec4[nonuniformEXT(c)]
// buffer(2): x_in for gu_situ, topk_w for moe_dn - same float SSBO slot.
// Kernels refer to it via #define (x_in / topk_w) set in each .comp.
layout(set=0, binding=2) readonly buffer B2 { float xb2[]; };
#define x_in xb2
#define topk_w xb2
// buffer(8): h_act (written by gu_situ, read by moe_dn).
layout(set=0, binding=8) buffer B8 { float h_act[]; };
// vec4 views of x_in and h_act: one 16-byte load per 4 activations.
layout(set=0, binding=2) readonly buffer B2v { vec4 x4[]; };
layout(set=0, binding=8) readonly buffer B8v { vec4 h4[]; };

// Aliased u32 view of the sec4 chunk buffers (same binding 0, arrayed like Sec4B):
// byte-granular loads stall NVIDIA; every codec accessor below goes through
// word-granular s4_* loads with shift-extract. Bit-exact vs byte reads.
layout(set=0, binding=0) readonly buffer Sec4W { uint w[]; } sec4_32[64];
#define S4W(c) sec4_32[nonuniformEXT(c)].w
uint s4_u8(int c, uint a)  { return (S4W(c)[a >> 2] >> ((a & 3u) << 3)) & 255u; }
uint s4_u16(int c, uint a) {
    const uint q = a >> 2, s = (a & 3u) << 3;
    const uint lo = S4W(c)[q];
    return ((s <= 16u) ? (lo >> s) : ((lo >> s) | (S4W(c)[q + 1u] << (32u - s)))) & 0xffffu;
}
uint s4_u32(int c, uint a) {
    const uint q = a >> 2, s = (a & 3u) << 3;
    const uint lo = S4W(c)[q];
    return s == 0u ? lo : (lo >> s) | (S4W(c)[q + 1u] << (32u - s));
}
float s4_hf(int c, uint a) { return unpackHalf2x16(s4_u16(c, a)).x; }

#define LDU32(b, i) (uint(b[i]) | (uint(b[i + 1]) << 8) | (uint(b[i + 2]) << 16) | (uint(b[i + 3]) << 24))
#define SEC4U32(c, i) s4_u32((c), uint(i))
#define SEC4F32(c, i) uintBitsToFloat(SEC4U32(c, i))
#define SEC4HF(c, i) s4_hf((c), uint(i))

// InkExpertDev fields at byte 16*e of the u8 expert buffer:
//   body_off u64@0 (lo32 suffices, buffers < 4GB), dn_off u32@8,
//   gu_code u8@12, dn_code u8@13, chunk_idx u16@14
#define ED_BODY(b, e) (LDU32(b, uint(e) * 16))
#define ED_DNOFF(b, e) (LDU32(b, uint(e) * 16 + 8))
#define ED_GU(b, e) (uint(b[uint(e) * 16 + 12]))
#define ED_DN(b, e) (uint(b[uint(e) * 16 + 13]))
#define ED_CHUNK(b, e) (uint(b[uint(e) * 16 + 14]) | (uint(b[uint(e) * 16 + 15]) << 8))

float moe_sum16(float v) {
    v += subgroupShuffleXor(v, 1);
    v += subgroupShuffleXor(v, 2);
    v += subgroupShuffleXor(v, 4);
    v += subgroupShuffleXor(v, 8);
    return v;
}

// ---- codec helpers: (c = chunk index, base = absolute byte offset in chunk) ----
#define S4B(c, i) s4_u8((c), uint(i))

// u32-word variant of SK_W8 on the aliased sec4 view. Same decode, wide loads.
void sk_w8_w32(int c, uint pl, uint j, int F, out vec4 w0, out vec4 w1) {
    if (F == 2) {
        const uint p = s4_u16(c, pl + (j >> 2));
        w0 = kS2Lut(p & 255u); w1 = kS2Lut(p >> 8);
    } else if (F == 3) {
        const uint p = s4_u16(c, pl + (j >> 2));
        const uint h = s4_u8(c, pl + 64u + (j >> 3));
        w0 = kS2Lut(p & 255u) + kS3Hi(h & 15u);
        w1 = kS2Lut(p >> 8) + kS3Hi(h >> 4);
    } else if (F == 4) {
        const uint p = s4_u32(c, pl + (j >> 1));
        w0 = vec4(kS4Lut(p & 255u), kS4Lut((p >> 8) & 255u));
        w1 = vec4(kS4Lut((p >> 16) & 255u), kS4Lut(p >> 24));
    } else if (F == 5) {
        const uint p = s4_u32(c, pl + (j >> 1));
        const uint h = s4_u8(c, pl + 128u + (j >> 3));
        w0 = vec4(kS4Lut(p & 255u), kS4Lut((p >> 8) & 255u)) + kS5Hi(h & 15u);
        w1 = vec4(kS4Lut((p >> 16) & 255u), kS4Lut(p >> 24)) + kS5Hi(h >> 4);
    } else if (F == 6) {
        const uint p = s4_u32(c, pl + (j >> 1));
        const uint hp = s4_u16(c, pl + 128u + (j >> 2));
        w0 = fma(kS2Lut(hp & 255u), vec4(16.0),
                 vec4(kS4Lut(p & 255u), kS4Lut((p >> 8) & 255u)));
        w1 = fma(kS2Lut((hp >> 8) & 255u), vec4(16.0),
                 vec4(kS4Lut((p >> 16) & 255u), kS4Lut(p >> 24)));
    } else {
        const uint p0 = s4_u32(c, pl + j);
        const uint p1 = s4_u32(c, pl + j + 4u);
        w0 = vec4(float(int8_t(p0 & 255u)), float(int8_t((p0 >> 8) & 255u)),
                  float(int8_t((p0 >> 16) & 255u)), float(int8_t(p0 >> 24)));
        w1 = vec4(float(int8_t(p1 & 255u)), float(int8_t((p1 >> 8) & 255u)),
                  float(int8_t((p1 >> 16) & 255u)), float(int8_t(p1 >> 24)));
    }
}


// SF4 nibble decode. The kE2M1 table is a dynamically indexed local array: the NVIDIA driver keeps it in
// per-thread memory (bit arithmetic is 9% faster in both MoE kernels on an RTX 5060 Ti), the M1 Max runs it
// faster than the arithmetic (decode 10.8% slower with it) and RADV is neutral. The backend defines
// INK_E2M1_BITS on NVIDIA only. Both give the same float for all 16 nibbles.
#ifdef INK_E2M1_BITS
float moe_e2m1(uint i) {
    const uint m = i & 7u;
    const float mag = m < 2u ? float(m) * 0.5 : uintBitsToFloat((((m >> 1) + 126u) << 23) | ((m & 1u) << 22));
    return uintBitsToFloat(floatBitsToUint(mag) | ((i & 8u) << 28));
}
#else
#define moe_e2m1(i) kE2M1(i)
#endif

vec4 sf4_e2m1x4(uint packed8) {
    return vec4(moe_e2m1(packed8 & 15u), moe_e2m1((packed8 >> 4) & 15u),
                moe_e2m1((packed8 >> 8) & 15u), moe_e2m1((packed8 >> 12) & 15u));
}
vec4 sf4_e2m1x4_hi(uint packed8) {
    return vec4(moe_e2m1((packed8 >> 16) & 15u), moe_e2m1((packed8 >> 20) & 15u),
                moe_e2m1((packed8 >> 24) & 15u), moe_e2m1(packed8 >> 28));
}

// Tokens per pass over an expert's weight rows: each pass loads and decodes a row's weights once for all
// MOE_TB tokens. Per-token sums keep their order, so the result does not depend on MOE_TB. A larger block
// costs registers in every dispatch, so the backend builds a MOE_TB 8 copy (lib_moe_pf) for prefill
// chunks only; decode keeps 4 (M1 Max: 8 gives prefill +7% but decode -5%, 16 loses on both).
#ifndef MOE_TB
#define MOE_TB 4
#endif

// sf4_w13_chunk_s<32>: gate/up rows rg=2r, ru=2r+1; 144 iters, 16 weights each
void sf4_w13(int c, uint body, int r, uint tk[MOE_TB], int mm, int lane,
             inout float ag[MOE_TB], inout float au[MOE_TB]) {
    const float outer = SEC4F32(c, body) / SEC4F32(c, body + 4);
    const uint p_base = body + 16;
    const uint s_base = p_base + 2654208;
    const uint pg = p_base + uint(2 * r) * 1152;
    const uint pu = p_base + uint(2 * r + 1) * 1152;
    const uint sg_b = s_base + uint(2 * r) * 144;
    const uint su_b = s_base + uint(2 * r + 1) * 144;
    for (int b = lane; b < 144; b += 32) {
        const float scg = ops_fp8_e4m3_to_f32(uint(S4B(c, sg_b + uint(b)))) * outer;
        const float scu = ops_fp8_e4m3_to_f32(uint(S4B(c, su_b + uint(b)))) * outer;
        const uvec2 bg = uvec2(SEC4U32(c, pg + uint(b) * 8), SEC4U32(c, pg + uint(b) * 8 + 4));
        const uvec2 bu = uvec2(SEC4U32(c, pu + uint(b) * 8), SEC4U32(c, pu + uint(b) * 8 + 4));
        const vec4 wg0 = sf4_e2m1x4(bg.x), wg1 = sf4_e2m1x4_hi(bg.x);
        const vec4 wg2 = sf4_e2m1x4(bg.y), wg3 = sf4_e2m1x4_hi(bg.y);
        const vec4 wu0 = sf4_e2m1x4(bu.x), wu1 = sf4_e2m1x4_hi(bu.x);
        const vec4 wu2 = sf4_e2m1x4(bu.y), wu3 = sf4_e2m1x4_hi(bu.y);
        const uint col = uint(b) * 16;
        for (int i = 0; i < MOE_TB; ++i) {
            if (i >= mm) break;
            const uint xb = tk[i] * 2304 + col;
            const vec4 x0 = x4[(xb >> 2)];
            const vec4 x1 = x4[(xb >> 2) + 1u];
            const vec4 x2 = x4[(xb >> 2) + 2u];
            const vec4 x3 = x4[(xb >> 2) + 3u];
            const float dg = dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3);
            const float du = dot(wu0, x0) + dot(wu1, x1) + dot(wu2, x2) + dot(wu3, x3);
            ag[i] = fma(scg, dg, ag[i]);
            au[i] = fma(scu, du, au[i]);
        }
    }
}

// mx8_w13_chunk: fp8 e4m3 weights + ue8m0 scales; 288 units of 8
void mx8_w13(int c, uint body, int r, uint tk[MOE_TB], int mm, int lane,
             inout float ag[MOE_TB], inout float au[MOE_TB]) {
    const uint w_base = body;
    const uint s_base = body + 5308416;
    const uint wg = w_base + uint(2 * r) * 2304;
    const uint wu = w_base + uint(2 * r + 1) * 2304;
    const uint sg_b = s_base + uint(2 * r) * 72;
    const uint su_b = s_base + uint(2 * r + 1) * 72;
    for (int u = lane; u < 288; u += 32) {
        const uint b = uint(u) >> 2;
        const float scg = ue8m0_to_f32(uint(S4B(c, sg_b + b)));
        const float scu = ue8m0_to_f32(uint(S4B(c, su_b + b)));
        const uvec2 gw = uvec2(SEC4U32(c, wg + uint(u) * 8), SEC4U32(c, wg + uint(u) * 8 + 4));
        const uvec2 uw = uvec2(SEC4U32(c, wu + uint(u) * 8), SEC4U32(c, wu + uint(u) * 8 + 4));
        const vec4 g0 = vec4(e4m3_to_f32(gw.x & 255u), e4m3_to_f32((gw.x >> 8) & 255u),
                             e4m3_to_f32((gw.x >> 16) & 255u), e4m3_to_f32(gw.x >> 24));
        const vec4 g1 = vec4(e4m3_to_f32(gw.y & 255u), e4m3_to_f32((gw.y >> 8) & 255u),
                             e4m3_to_f32((gw.y >> 16) & 255u), e4m3_to_f32(gw.y >> 24));
        const vec4 u0 = vec4(e4m3_to_f32(uw.x & 255u), e4m3_to_f32((uw.x >> 8) & 255u),
                             e4m3_to_f32((uw.x >> 16) & 255u), e4m3_to_f32(uw.x >> 24));
        const vec4 u1 = vec4(e4m3_to_f32(uw.y & 255u), e4m3_to_f32((uw.y >> 8) & 255u),
                             e4m3_to_f32((uw.y >> 16) & 255u), e4m3_to_f32(uw.y >> 24));
        const uint col = uint(u) * 8;
        for (int i = 0; i < MOE_TB; ++i) {
            if (i >= mm) break;
            const uint xb = tk[i] * 2304 + col;
            const vec4 x0 = x4[(xb >> 2)];
            const vec4 x1 = x4[(xb >> 2) + 1u];
            const float dg = dot(g0, x0) + dot(g1, x1);
            const float du = dot(u0, x0) + dot(u1, x1);
            ag[i] = fma(scg, dg, ag[i]);
            au[i] = fma(scu, du, au[i]);
        }
    }
}

// sk_w13_chunk<F>: F is the gu_code (2..8). gu rows at body+2304, rowb = 9*SB
void sk_w13(int c, uint body, int r, int F, uint tk[MOE_TB], int mm, int lane,
            inout float ag[MOE_TB], inout float au[MOE_TB]) {
    const uint SB = uint(sk_sb_bytes(F));
    const uint rowb = 9u * SB;
    const uint gu = body + 2304;
    const uint rg = gu + uint(2 * r) * rowb;
    const uint ru = gu + uint(2 * r + 1) * rowb;
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3;
        const uint j = uint((g << 6) + ((u & 7) << 3));
        const uint bg = rg + uint(sbi) * SB;
        const uint bu = ru + uint(sbi) * SB;
        const float effg = SEC4HF(c, bg) * (float(S4B(c, bg + 2 + uint(g))) * (1.0 / 255.0));
        const float effu = SEC4HF(c, bu) * (float(S4B(c, bu + 2 + uint(g))) * (1.0 / 255.0));
        vec4 wg0, wg1, wu0, wu1;
        sk_w8_w32(c, bg + 6, j, F, wg0, wg1);
        sk_w8_w32(c, bu + 6, j, F, wu0, wu1);
        const uint col = uint(sbi) * 256 + j;
        for (int i = 0; i < MOE_TB; ++i) {
            if (i >= mm) break;
            const uint xb = tk[i] * 2304 + col;
            const vec4 x0 = x4[(xb >> 2)];
            const vec4 x1 = x4[(xb >> 2) + 1u];
            const float dg = dot(wg0, x0) + dot(wg1, x1);
            const float du = dot(wu0, x0) + dot(wu1, x1);
            ag[i] = fma(effg, dg, ag[i]);
            au[i] = fma(effu, du, au[i]);
        }
    }
}


// ---- down-projection helpers (h_act is a float SSBO, separate global) ----

void sf4_w2(int c, uint body, uint dn_off, int rp, uint pid[MOE_TB], int mm, int lane,
            inout float a0[MOE_TB], inout float a1[MOE_TB]) {
    const float outer = SEC4F32(c, body + 8) / SEC4F32(c, body + 12);
    const uint p_base = body + dn_off;
    const uint s_base = p_base + 1327104;
    const uint p0b = p_base + uint(2 * rp) * 576;
    const uint p1b = p_base + uint(2 * rp + 1) * 576;
    const uint s0b = s_base + uint(2 * rp) * 72;
    const uint s1b = s_base + uint(2 * rp + 1) * 72;
    for (int b = lane; b < 72; b += 32) {
        const float sc0 = ops_fp8_e4m3_to_f32(uint(S4B(c, s0b + uint(b)))) * outer;
        const float sc1 = ops_fp8_e4m3_to_f32(uint(S4B(c, s1b + uint(b)))) * outer;
        const uvec2 b0 = uvec2(SEC4U32(c, p0b + uint(b) * 8), SEC4U32(c, p0b + uint(b) * 8 + 4));
        const uvec2 b1 = uvec2(SEC4U32(c, p1b + uint(b) * 8), SEC4U32(c, p1b + uint(b) * 8 + 4));
        const vec4 w00 = sf4_e2m1x4(b0.x), w01 = sf4_e2m1x4_hi(b0.x);
        const vec4 w02 = sf4_e2m1x4(b0.y), w03 = sf4_e2m1x4_hi(b0.y);
        const vec4 w10 = sf4_e2m1x4(b1.x), w11 = sf4_e2m1x4_hi(b1.x);
        const vec4 w12 = sf4_e2m1x4(b1.y), w13 = sf4_e2m1x4_hi(b1.y);
        const uint col = uint(b) * 16;
        for (int i = 0; i < MOE_TB; ++i) {
            if (i >= mm) break;
            const uint xb = pid[i] * 1152 + col;
            const vec4 x0 = h4[(xb >> 2)];
            const vec4 x1 = h4[(xb >> 2) + 1u];
            const vec4 x2 = h4[(xb >> 2) + 2u];
            const vec4 x3 = h4[(xb >> 2) + 3u];
            const float d0 = dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3);
            const float d1 = dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3);
            a0[i] = fma(sc0, d0, a0[i]);
            a1[i] = fma(sc1, d1, a1[i]);
        }
    }
}

void mx8_w2(int c, uint body, uint dn_off, int rp, uint pid[MOE_TB], int mm, int lane,
            inout float a0[MOE_TB], inout float a1[MOE_TB]) {
    const uint w_base = body + dn_off;
    const uint s_base = w_base + 2654208;
    const uint w0b = w_base + uint(2 * rp) * 1152;
    const uint w1b = w_base + uint(2 * rp + 1) * 1152;
    const uint s0b = s_base + uint(2 * rp) * 36;
    const uint s1b = s_base + uint(2 * rp + 1) * 36;
    for (int u = lane; u < 144; u += 32) {
        const uint b = uint(u) >> 2;
        const float sc0 = ue8m0_to_f32(uint(S4B(c, s0b + b)));
        const float sc1 = ue8m0_to_f32(uint(S4B(c, s1b + b)));
        const uvec2 uw = uvec2(SEC4U32(c, w0b + uint(u) * 8), SEC4U32(c, w0b + uint(u) * 8 + 4));
        const uvec2 vw = uvec2(SEC4U32(c, w1b + uint(u) * 8), SEC4U32(c, w1b + uint(u) * 8 + 4));
        const vec4 u0 = vec4(e4m3_to_f32(uw.x & 255u), e4m3_to_f32((uw.x >> 8) & 255u),
                             e4m3_to_f32((uw.x >> 16) & 255u), e4m3_to_f32(uw.x >> 24));
        const vec4 u1 = vec4(e4m3_to_f32(uw.y & 255u), e4m3_to_f32((uw.y >> 8) & 255u),
                             e4m3_to_f32((uw.y >> 16) & 255u), e4m3_to_f32(uw.y >> 24));
        const vec4 v0 = vec4(e4m3_to_f32(vw.x & 255u), e4m3_to_f32((vw.x >> 8) & 255u),
                             e4m3_to_f32((vw.x >> 16) & 255u), e4m3_to_f32(vw.x >> 24));
        const vec4 v1 = vec4(e4m3_to_f32(vw.y & 255u), e4m3_to_f32((vw.y >> 8) & 255u),
                             e4m3_to_f32((vw.y >> 16) & 255u), e4m3_to_f32(vw.y >> 24));
        const uint col = uint(u) * 8;
        for (int i = 0; i < MOE_TB; ++i) {
            if (i >= mm) break;
            const uint xb = pid[i] * 1152 + col;
            const vec4 x0 = h4[(xb >> 2)];
            const vec4 x1 = h4[(xb >> 2) + 1u];
            const float d0 = dot(u0, x0) + dot(u1, x1);
            const float d1 = dot(v0, x0) + dot(v1, x1);
            a0[i] = fma(sc0, d0, a0[i]);
            a1[i] = fma(sc1, d1, a1[i]);
        }
    }
}

void sk_w2(int c, uint body, uint dn_off, int rp, int F, uint pid[MOE_TB], int mm, int lane,
           inout float a0[MOE_TB], inout float a1[MOE_TB]) {
    const uint SB = uint(sk_sb_bytes(F));
    const uint pr = body + dn_off + uint(rp) * 9u * SB;
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3;
        const uint j = uint((g << 6) + ((u & 7) << 3));
        const uint blk = pr + uint(sbi) * SB;
        const float eff = SEC4HF(c, blk) * (float(S4B(c, blk + 2 + uint(g))) * (1.0 / 255.0));
        vec4 w0, w1;
        sk_w8_w32(c, blk + 6, j, F, w0, w1);
        const bool is_r1 = (unit >= 144);
        const uint col = uint(is_r1 ? (unit - 144) : unit) << 3;
        for (int i = 0; i < MOE_TB; ++i) {
            if (i >= mm) break;
            const uint xb = pid[i] * 1152 + col;
            const vec4 x0 = h4[(xb >> 2)];
            const vec4 x1 = h4[(xb >> 2) + 1u];
            const float val = eff * (dot(w0, x0) + dot(w1, x1));
            if (is_r1) a1[i] += val;
            else a0[i] += val;
        }
    }
}

// GGUF_RAW (fmt 20) experts are not used by the engine's Inkling-2-Mini assets
// (SQ-15/SQ-10 ship SF4/MX8/S_K only); port deferred - emits zeros if reached.
void gguf_w13(int c, uint body, int r, uint tk[MOE_TB], int mm, int lane,
              inout float ag[MOE_TB], inout float au[MOE_TB]) {}
void gguf_w2(int c, uint body, uint dn_off, int rp, uint pid[MOE_TB], int mm, int lane,
             inout float a0[MOE_TB], inout float a1[MOE_TB]) {}
