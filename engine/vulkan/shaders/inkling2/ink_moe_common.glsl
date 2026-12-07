// ink_moe_common.glsl - second prelude for the mixed-codec MoE kernels.
// Concatenated AFTER ink_common.glsl, BEFORE the kernel body.
// Declares the 4 sec4 chunk buffers as an array of buffer blocks so
// InkExpertDev::chunk_idx selects dynamically (Metal's ink_sec4_ptr).
// Divergent per-invocation index: requires nonuniformEXT + descriptorIndexing.
layout(set=0, binding=0) readonly buffer Sec4B { uint8_t d[]; } sec4[4];
#define S4C(c) sec4[nonuniformEXT(c)]
// buffer(2): x_in for gu_situ, topk_w for moe_dn - same float SSBO slot.
// Kernels refer to it via #define (x_in / topk_w) set in each .comp.
layout(set=0, binding=2) readonly buffer B2 { float xb2[]; };
#define x_in xb2
#define topk_w xb2
// buffer(8): h_act (written by gu_situ, read by moe_dn).
layout(set=0, binding=8) buffer B8 { float h_act[]; };

#define LDU32(b, i) (uint(b[i]) | (uint(b[i + 1]) << 8) | (uint(b[i + 2]) << 16) | (uint(b[i + 3]) << 24))
#define SEC4U32(c, i) LDU32(S4C(c).d, i)
#define SEC4F32(c, i) uintBitsToFloat(SEC4U32(c, i))
#define SEC4HF(c, i) unpackHalf2x16(uint(S4C(c).d[i]) | (uint(S4C(c).d[i + 1]) << 8)).x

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
#define S4B(c, i) S4C(c).d[i]

vec4 sf4_e2m1x4(uint packed8) {
    return vec4(kE2M1(packed8 & 15u), kE2M1((packed8 >> 4) & 15u),
                kE2M1((packed8 >> 8) & 15u), kE2M1((packed8 >> 12) & 15u));
}
vec4 sf4_e2m1x4_hi(uint packed8) {
    return vec4(kE2M1((packed8 >> 16) & 15u), kE2M1((packed8 >> 20) & 15u),
                kE2M1((packed8 >> 24) & 15u), kE2M1(packed8 >> 28));
}

// sf4_w13_chunk_s<32>: gate/up rows rg=2r, ru=2r+1; 144 iters, 16 weights each
void sf4_w13(int c, uint body, int r, uint tk0, uint tk1, uint tk2, uint tk3,
             int mm, int lane, inout float ag0, inout float ag1, inout float ag2, inout float ag3,
             inout float au0, inout float au1, inout float au2, inout float au3) {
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
        float d;
        for (int i = 0; i < mm; ++i) {
            const uint tk = (i == 0) ? tk0 : (i == 1) ? tk1 : (i == 2) ? tk2 : tk3;
            const uint xb = tk * 2304 + col;
            const vec4 x0 = vec4(x_in[xb], x_in[xb+1], x_in[xb+2], x_in[xb+3]);
            const vec4 x1 = vec4(x_in[xb+4], x_in[xb+5], x_in[xb+6], x_in[xb+7]);
            const vec4 x2 = vec4(x_in[xb+8], x_in[xb+9], x_in[xb+10], x_in[xb+11]);
            const vec4 x3 = vec4(x_in[xb+12], x_in[xb+13], x_in[xb+14], x_in[xb+15]);
            const float dg = dot(wg0, x0) + dot(wg1, x1) + dot(wg2, x2) + dot(wg3, x3);
            const float du = dot(wu0, x0) + dot(wu1, x1) + dot(wu2, x2) + dot(wu3, x3);
            if (i == 0) { ag0 = fma(scg, dg, ag0); au0 = fma(scu, du, au0); }
            else if (i == 1) { ag1 = fma(scg, dg, ag1); au1 = fma(scu, du, au1); }
            else if (i == 2) { ag2 = fma(scg, dg, ag2); au2 = fma(scu, du, au2); }
            else { ag3 = fma(scg, dg, ag3); au3 = fma(scu, du, au3); }
        }
    }
}

// mx8_w13_chunk: fp8 e4m3 weights + ue8m0 scales; 288 units of 8
void mx8_w13(int c, uint body, int r, uint tk0, uint tk1, uint tk2, uint tk3,
             int mm, int lane, inout float ag0, inout float ag1, inout float ag2, inout float ag3,
             inout float au0, inout float au1, inout float au2, inout float au3) {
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
        for (int i = 0; i < mm; ++i) {
            const uint tk = (i == 0) ? tk0 : (i == 1) ? tk1 : (i == 2) ? tk2 : tk3;
            const uint xb = tk * 2304 + col;
            const vec4 x0 = vec4(x_in[xb], x_in[xb+1], x_in[xb+2], x_in[xb+3]);
            const vec4 x1 = vec4(x_in[xb+4], x_in[xb+5], x_in[xb+6], x_in[xb+7]);
            const float dg = dot(g0, x0) + dot(g1, x1);
            const float du = dot(u0, x0) + dot(u1, x1);
            if (i == 0) { ag0 = fma(scg, dg, ag0); au0 = fma(scu, du, au0); }
            else if (i == 1) { ag1 = fma(scg, dg, ag1); au1 = fma(scu, du, au1); }
            else if (i == 2) { ag2 = fma(scg, dg, ag2); au2 = fma(scu, du, au2); }
            else { ag3 = fma(scg, dg, ag3); au3 = fma(scu, du, au3); }
        }
    }
}

// sk_w13_chunk<F>: F is the gu_code (2..8). gu rows at body+2304, rowb = 9*SB
void sk_w13(int c, uint body, int r, int F, uint tk0, uint tk1, uint tk2, uint tk3,
            int mm, int lane, inout float ag0, inout float ag1, inout float ag2, inout float ag3,
            inout float au0, inout float au1, inout float au2, inout float au3) {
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
        SK_W8(S4C(c).d, bg + 6, j, F, wg0, wg1)
        SK_W8(S4C(c).d, bu + 6, j, F, wu0, wu1)
        const uint col = uint(sbi) * 256 + j;
        for (int i = 0; i < mm; ++i) {
            const uint tk = (i == 0) ? tk0 : (i == 1) ? tk1 : (i == 2) ? tk2 : tk3;
            const uint xb = tk * 2304 + col;
            const vec4 x0 = vec4(x_in[xb], x_in[xb+1], x_in[xb+2], x_in[xb+3]);
            const vec4 x1 = vec4(x_in[xb+4], x_in[xb+5], x_in[xb+6], x_in[xb+7]);
            const float dg = dot(wg0, x0) + dot(wg1, x1);
            const float du = dot(wu0, x0) + dot(wu1, x1);
            if (i == 0) { ag0 = fma(effg, dg, ag0); au0 = fma(effu, du, au0); }
            else if (i == 1) { ag1 = fma(effg, dg, ag1); au1 = fma(effu, du, au1); }
            else if (i == 2) { ag2 = fma(effg, dg, ag2); au2 = fma(effu, du, au2); }
            else { ag3 = fma(effg, dg, ag3); au3 = fma(effu, du, au3); }
        }
    }
}

// ---- down-projection helpers (h_act is a float SSBO, separate global) ----

void sf4_w2(int c, uint body, uint dn_off, int rp, uint p0_, uint p1_, uint p2_, uint p3_,
            int mm, int lane, inout float a00, inout float a01, inout float a02, inout float a03,
            inout float a10, inout float a11, inout float a12, inout float a13) {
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
        for (int i = 0; i < mm; ++i) {
            const uint pid = (i == 0) ? p0_ : (i == 1) ? p1_ : (i == 2) ? p2_ : p3_;
            const uint xb = pid * 1152 + col;
            const vec4 x0 = vec4(h_act[xb], h_act[xb+1], h_act[xb+2], h_act[xb+3]);
            const vec4 x1 = vec4(h_act[xb+4], h_act[xb+5], h_act[xb+6], h_act[xb+7]);
            const vec4 x2 = vec4(h_act[xb+8], h_act[xb+9], h_act[xb+10], h_act[xb+11]);
            const vec4 x3 = vec4(h_act[xb+12], h_act[xb+13], h_act[xb+14], h_act[xb+15]);
            const float d0 = dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3);
            const float d1 = dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3);
            if (i == 0) { a00 = fma(sc0, d0, a00); a10 = fma(sc1, d1, a10); }
            else if (i == 1) { a01 = fma(sc0, d0, a01); a11 = fma(sc1, d1, a11); }
            else if (i == 2) { a02 = fma(sc0, d0, a02); a12 = fma(sc1, d1, a12); }
            else { a03 = fma(sc0, d0, a03); a13 = fma(sc1, d1, a13); }
        }
    }
}

void mx8_w2(int c, uint body, uint dn_off, int rp, uint p0_, uint p1_, uint p2_, uint p3_,
            int mm, int lane, inout float a00, inout float a01, inout float a02, inout float a03,
            inout float a10, inout float a11, inout float a12, inout float a13) {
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
        for (int i = 0; i < mm; ++i) {
            const uint pid = (i == 0) ? p0_ : (i == 1) ? p1_ : (i == 2) ? p2_ : p3_;
            const uint xb = pid * 1152 + col;
            const vec4 x0 = vec4(h_act[xb], h_act[xb+1], h_act[xb+2], h_act[xb+3]);
            const vec4 x1 = vec4(h_act[xb+4], h_act[xb+5], h_act[xb+6], h_act[xb+7]);
            const float d0 = dot(u0, x0) + dot(u1, x1);
            const float d1 = dot(v0, x0) + dot(v1, x1);
            if (i == 0) { a00 = fma(sc0, d0, a00); a10 = fma(sc1, d1, a10); }
            else if (i == 1) { a01 = fma(sc0, d0, a01); a11 = fma(sc1, d1, a11); }
            else if (i == 2) { a02 = fma(sc0, d0, a02); a12 = fma(sc1, d1, a12); }
            else { a03 = fma(sc0, d0, a03); a13 = fma(sc1, d1, a13); }
        }
    }
}

void sk_w2(int c, uint body, uint dn_off, int rp, int F, uint p0_, uint p1_, uint p2_, uint p3_,
           int mm, int lane, inout float a00, inout float a01, inout float a02, inout float a03,
           inout float a10, inout float a11, inout float a12, inout float a13) {
    const uint SB = uint(sk_sb_bytes(F));
    const uint pr = body + dn_off + uint(rp) * 9u * SB;
    for (int unit = lane; unit < 288; unit += 32) {
        const int sbi = unit >> 5, u = unit & 31, g = u >> 3;
        const uint j = uint((g << 6) + ((u & 7) << 3));
        const uint blk = pr + uint(sbi) * SB;
        const float eff = SEC4HF(c, blk) * (float(S4B(c, blk + 2 + uint(g))) * (1.0 / 255.0));
        vec4 w0, w1;
        SK_W8(S4C(c).d, blk + 6, j, F, w0, w1)
        const bool is_r1 = (unit >= 144);
        const uint col = uint(is_r1 ? (unit - 144) : unit) << 3;
        for (int i = 0; i < mm; ++i) {
            const uint pid = (i == 0) ? p0_ : (i == 1) ? p1_ : (i == 2) ? p2_ : p3_;
            const uint xb = pid * 1152 + col;
            const vec4 x0 = vec4(h_act[xb], h_act[xb+1], h_act[xb+2], h_act[xb+3]);
            const vec4 x1 = vec4(h_act[xb+4], h_act[xb+5], h_act[xb+6], h_act[xb+7]);
            const float val = eff * (dot(w0, x0) + dot(w1, x1));
            if (is_r1) {
                if (i == 0) a10 += val; else if (i == 1) a11 += val; else if (i == 2) a12 += val; else a13 += val;
            } else {
                if (i == 0) a00 += val; else if (i == 1) a01 += val; else if (i == 2) a02 += val; else a03 += val;
            }
        }
    }
}

// GGUF_RAW (fmt 20) experts are not used by the engine's Inkling-2-Mini assets
// (SQ-15/SQ-10 ship SF4/MX8/S_K only); port deferred - emits zeros if reached.
void gguf_w13(int c, uint body, int r, uint tk0, uint tk1, uint tk2, uint tk3,
              int mm, int lane, inout float ag0, inout float ag1, inout float ag2, inout float ag3,
              inout float au0, inout float au1, inout float au2, inout float au3) {}
void gguf_w2(int c, uint body, uint dn_off, int rp, uint p0_, uint p1_, uint p2_, uint p3_,
             int mm, int lane, inout float a00, inout float a01, inout float a02, inout float a03,
             inout float a10, inout float a11, inout float a12, inout float a13) {}
