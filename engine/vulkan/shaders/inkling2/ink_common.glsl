#version 460
// engine/vulkan/shaders/inkling2/ink_common.glsl - shared prelude for the
// Inkling-2-Mini Vulkan kernels. Passed to vk::Context::compile() as the
// `prelude` argument (the Metal files' ggml-common.h equivalent): every
// .comp in this dir expects it prepended. Ports of ink_metal_ops.metal +
// ink_metal_codecs.metal helpers.
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle_relative : require
#extension GL_EXT_nonuniform_qualifier : require

#define INK_D 2304
#define INK_NH 24
#define INK_NKV 8
#define INK_HD 128
#define INK_DREL 16
#define INK_RMS_EPS 1e-6

// ---- subgroup idioms (Metal simd* -> GL_KHR_shader_subgroup_*) ----
// 32-lane group ops: correct under BOTH wave32 and wave64 codegen (RADV/GFX12
// defaults compute shaders to wave64). xor masks <=16 never cross an aligned
// 32-lane block, so each software subgroup reduces independently.
#define simd_sum(v) sg32_sum(v)
#define simd_shuffle_xor(v, m) subgroupShuffleXor(v, uint(m))
#define simd_prefix_exclusive_sum(v) sg32_excl(v)
float sg32_sum(float v) {
    v += subgroupShuffleXor(v, 1u); v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 4u); v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 16u); return v;
}
uint sg32_sum(uint v) {
    v += subgroupShuffleXor(v, 1u); v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 4u); v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 16u); return v;
}
float sg32_maxf(float v) {
    v = max(v, subgroupShuffleXor(v, 1u)); v = max(v, subgroupShuffleXor(v, 2u));
    v = max(v, subgroupShuffleXor(v, 4u)); v = max(v, subgroupShuffleXor(v, 8u));
    v = max(v, subgroupShuffleXor(v, 16u)); return v;
}
uint sg32_minu(uint v) {
    v = min(v, subgroupShuffleXor(v, 1u)); v = min(v, subgroupShuffleXor(v, 2u));
    v = min(v, subgroupShuffleXor(v, 4u)); v = min(v, subgroupShuffleXor(v, 8u));
    v = min(v, subgroupShuffleXor(v, 16u)); return v;
}
// bounded Hillis-Steele exclusive scan over the 32-aligned lane block
int sg32_excl(int v) {
    const uint l = gl_LocalInvocationIndex & 31u;
    int s = v;
    for (uint off = 1u; off < 32u; off <<= 1) {
        int t = subgroupShuffleUp(s, off);
        if (l >= off) s += t;
    }
    return s - v;
}

// threadgroup-wide sum over nthr threads (nthr <= 256, subgroup size 32).
// Same algorithm as ops_tg_sum: subgroup reduce, per-sg shared slot, serial merge.
shared float tg_sh_sum[8];  // scratch for ops_tg_sum (GLSL shared = file scope only)
float ops_tg_sum(float v, uint tid, uint nthr) {
    v = simd_sum(v);
    barrier();
    if ((tid & 31u) == 0u) tg_sh_sum[tid >> 5] = v;
    barrier();
    float r = 0.0;
    const uint nw = (nthr + 31u) >> 5;
    for (uint i = 0; i < nw; ++i) r += tg_sh_sum[i];
    return r;
}

float bf16_to_f32(uint b) { return uintBitsToFloat(b << 16); }
float ops_bf16_to_f32(uint b) { return uintBitsToFloat(b << 16); }
float16_t f32_to_f16(float v) { return float16_t(v); }

// Exact IEEE-style FP8 E4M3FN encode/decode (bias=7, max=448.0, 0x7F->0)
uint8_t ops_f32_to_fp8_e4m3(float x) {
    const uint u = floatBitsToUint(x);
    const uint sign = (u >> 24) & 0x80u;
    const float ax = abs(x);
    if (!(ax > 0.0)) return uint8_t(sign);
    if (ax >= 448.0) return uint8_t(sign | 0x7Eu);
    if (ax < 0.015625) {
        const uint m = min(7u, uint(roundEven(ax * 512.0)));
        return uint8_t(sign | m);
    }
    const uint ua = floatBitsToUint(ax);
    int exp_i = int((ua >> 23) & 0xFFu) - 120;
    uint frac = ua & 0x7FFFFFu;
    uint man = frac >> 20;
    uint rem = frac & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1u) != 0u)) {
        ++man;
        if (man >= 8u) { man = 0u; ++exp_i; }
    }
    if (exp_i >= 15 && man >= 7u) return uint8_t(sign | 0x7Eu);
    if (exp_i <= 0) return uint8_t(sign);
    return uint8_t(sign | (uint(exp_i) << 3) | man);
}

float ops_fp8_e4m3_to_f32(uint c) {
    const uint mag = c & 0x7Fu;
    if (mag == 0x7Fu) return 0.0;
    const uint e = mag >> 3;
    const uint man = mag & 7u;
    const float v = (e == 0u) ? (float(man) * (1.0 / 512.0))
                              : uintBitsToFloat(((e + 120u) << 23) | (man << 20));
    return (c & 0x80u) != 0u ? -v : v;
}

// kE2M1 decode table (E2M1 values), index by nibble
float kE2M1(uint i) {
    const float t[8] = float[8](0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
    return (i & 8u) != 0u ? -t[i & 7u] : t[i & 7u];
}

float e4m3_to_f32(uint c) { return ops_fp8_e4m3_to_f32(c); }

float ue8m0_to_f32(uint e) {
    if (e == 0u) return 5.877471754111438e-39;
    if (e == 255u) return 0.0;
    return uintBitsToFloat(e << 23);
}

// Exact SITU(g, u, beta=4.0, lb=25.0)
float situ_act(float g, float u) {
    const float sig = 1.0 / (1.0 + exp(-g));
    const float g_act = 4.0 * tanh(clamp(g * 0.25, -15.0, 15.0)) * sig;
    const float u_act = 25.0 * tanh(clamp(u * 0.04, -15.0, 15.0));
    return g_act * u_act;
}

// ---- S_K super-block decoders; LUTs folded to arithmetic (exact in f32) ----
int sk_sb_bytes(int F) {
    return F == 2 ? 70 : F == 3 ? 102 : F == 4 ? 134 : F == 5 ? 166 : F == 6 ? 198 : F == 8 ? 262 : 0;
}

// kS2Lut[256] half4: byte b -> 4 values in {-1.5,-0.5,0.5,1.5}, 2 bits each
vec4 kS2Lut(uint b) {
    return vec4(float((b >> 0) & 3u) - 1.5, float((b >> 2) & 3u) - 1.5,
                float((b >> 4) & 3u) - 1.5, float((b >> 6) & 3u) - 1.5);
}
// kS3Hi[16] half4: nibble h -> +-2.0 per bit
vec4 kS3Hi(uint h) {
    return vec4(((h >> 0) & 1u) != 0u ? 2.0 : -2.0, ((h >> 1) & 1u) != 0u ? 2.0 : -2.0,
                ((h >> 2) & 1u) != 0u ? 2.0 : -2.0, ((h >> 3) & 1u) != 0u ? 2.0 : -2.0);
}
// kS4Lut[256] half2: byte b -> 2 values in -7.5..7.5 step 1, 4 bits each
vec2 kS4Lut(uint b) { return vec2(float(b & 15u) - 7.5, float(b >> 4) - 7.5); }
// kS5Hi[16] half4: nibble h -> +-8.0 per bit
vec4 kS5Hi(uint h) {
    return vec4(((h >> 0) & 1u) != 0u ? 8.0 : -8.0, ((h >> 1) & 1u) != 0u ? 8.0 : -8.0,
                ((h >> 2) & 1u) != 0u ? 8.0 : -8.0, ((h >> 3) & 1u) != 0u ? 8.0 : -8.0);
}

// ld16: little-endian ushort at byte address a of a uint8 buffer
#define LD16(buf, a) (uint(buf[a]) | (uint(buf[a + 1]) << 8))

// sk_w8<F>: decode 8 S_K weights at packed offset j of block `pl`
// (pl = base uint8 index of the 6+ data area). F in {2,3,4,5,6,8}.
#define SK_W8(buf, pl, j, F, w0, w1)                                              \
    {                                                                            \
        if (F == 2) {                                                            \
            uint _p = (pl) + uint(j >> 2);                                       \
            w0 = kS2Lut(uint(buf[_p]));                                          \
            w1 = kS2Lut(uint(buf[_p + 1]));                                      \
        } else if (F == 3) {                                                     \
            uint _p = (pl) + uint(j >> 2);                                       \
            uint _h = uint(buf[(pl) + 64u + uint(j >> 3)]);                      \
            w0 = kS2Lut(uint(buf[_p])) + kS3Hi(_h & 15u);                          \
            w1 = kS2Lut(uint(buf[_p + 1])) + kS3Hi(_h >> 4);                       \
        } else if (F == 4) {                                                     \
            uint _p = (pl) + uint(j >> 1);                                       \
            w0 = vec4(kS4Lut(uint(buf[_p])), kS4Lut(uint(buf[_p + 1])));           \
            w1 = vec4(kS4Lut(uint(buf[_p + 2])), kS4Lut(uint(buf[_p + 3])));       \
        } else if (F == 5) {                                                     \
            uint _p = (pl) + uint(j >> 1);                                       \
            uint _h = uint(buf[(pl) + 128u + uint(j >> 3)]);                       \
            w0 = vec4(kS4Lut(uint(buf[_p])), kS4Lut(uint(buf[_p + 1]))) +          \
                 kS5Hi(_h & 15u);                                                \
            w1 = vec4(kS4Lut(uint(buf[_p + 2])), kS4Lut(uint(buf[_p + 3]))) +      \
                 kS5Hi(_h >> 4);                                                 \
        } else if (F == 6) {                                                     \
            uint _p = (pl) + uint(j >> 1);                                       \
            uint _hp = (pl) + 128u + uint(j >> 2);                               \
            w0 = fma(kS2Lut(uint(buf[_hp])), vec4(16.0),                           \
                     vec4(kS4Lut(uint(buf[_p])), kS4Lut(uint(buf[_p + 1]))));      \
            w1 = fma(kS2Lut(uint(buf[_hp + 1])), vec4(16.0),                       \
                     vec4(kS4Lut(uint(buf[_p + 2])), kS4Lut(uint(buf[_p + 3]))));  \
        } else {                                                                 \
            uint _p = (pl) + uint(j);                                            \
            w0 = vec4(float(int8_t(buf[_p])), float(int8_t(buf[_p + 1])),        \
                      float(int8_t(buf[_p + 2])), float(int8_t(buf[_p + 3])));   \
            w1 = vec4(float(int8_t(buf[_p + 4])), float(int8_t(buf[_p + 5])),    \
                      float(int8_t(buf[_p + 6])), float(int8_t(buf[_p + 7])));   \
        }                                                                        \
    }

// half at byte offset of a uint8 buffer -> float
#define LD_HF(buf, a) unpackHalf2x16(uint(buf[a]) | (uint(buf[a + 1]) << 8)).x

// GPU-side expert descriptor (16 bytes), matches InkExpertDev layout
struct InkExpertDev {
    uint64_t body_off;   // byte offset inside sec4 piece buffer [chunk_idx]
    uint dn_off;
    uint8_t gu_code;
    uint8_t dn_code;
    uint16_t chunk_idx;
};

// NOTE: Metal's ink_sec4_ptr selects one of 4 chunk SSBOs by chunk_idx. GLSL
// cannot select across buffer-block objects, so the moe kernels branch per
// chunk_idx on code paths using the chunk buffer at the same byte offsets -
// see ink_moe_gu_situ.comp for the applied pattern.

float log_pos_tau(int pos) {
    const float r = float(pos + 1) * (1.0 / 8192.0);
    return 1.0 + 0.1 * log(max(1.0, r));
}

struct InkAttnArgs {
    int M;
    int is_swa;
    int swa_win;
    int rel_extent;
    int kv_stride;
    int kv_fp8;
    float scale;
    int pad;
};
