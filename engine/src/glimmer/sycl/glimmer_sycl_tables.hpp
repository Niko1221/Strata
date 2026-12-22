#pragma once
// engine/src/glimmer/sycl/glimmer_sycl_tables.hpp
// Shared SYCL device POD types, math helpers, and block geometries for Muse-Glimmer 1.5.

#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstring>

namespace strata::glimmer::sycl_kernels {

// SYCL-internal lossless VRAM-headroom Fast-IQ SOA-16 synthetic qtype IDs (0 quality loss, 0 SLM grid).
inline constexpr int kFastQtIq2Xxs = 50; // from IQ2_XXS (16): 102 B/sb (+36 B/sb), 3-bit, 1 scale/32
inline constexpr int kFastQtIq2S16 = 51; // from IQ2_XS (17) & IQ2_S (22): 106 B/sb (+32/+24 B/sb), 3-bit, 2 scales/32
inline constexpr int kFastQtIq3Xxs = 52; // from IQ3_XXS (18): 134 B/sb (+36 B/sb), 4-bit, 1 scale/32
inline constexpr int kFastQtIq3S   = 53; // from IQ3_S (21):   134 B/sb (+24 B/sb), 4-bit, 1 scale/32
inline constexpr int kFastQtIq1S   = 54; // from IQ1_S (19):    70 B/sb (+20 B/sb), 2-bit, 1 scale+min/32
inline constexpr int kFastQtIq1M   = 55; // from IQ1_M (29):   104 B/sb (+48 B/sb), 3-bit exact (hm+ql), 2 scales/32

inline constexpr bool is_fast_iq_qtype(int qtype) noexcept {
    return qtype >= kFastQtIq2Xxs && qtype <= kFastQtIq1M;
}

enum class KvCacheFmt : int {
    Fp16  = 0,
    Q8_0  = 1,
    Q5_0  = 2,
    Q4_0  = 3,
    Q4_1  = 4,
    NvFp4 = 5,
};

struct alignas(4) Q81BlockRaw {
    uint16_t d_bits;
    uint16_t s_bits;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockRaw) == 36, "Q81BlockRaw must be 36 bytes");

// Pre-packed 16-token x 32-element activation tile for Xe2 ESIMD XMX DPAS (zero branch, 256B block_load).
struct alignas(64) Q81Tile16 {
    int32_t qs[16 * 8]; // 512 B: [0..63] = tokens 0..7, [64..127] = tokens 8..15 (zero-padded)
    float   d[16];      //  64 B: fp32 block scale per token
    float   s[16];      //  64 B: fp32 sum(x) per token
    float   s0[16];     //  64 B: fp32 d * sum(q[0..15]) per token (Q2_K fast min)
    float   s1[16];     //  64 B: fp32 d * sum(q[16..31]) per token (Q2_K fast min)
};
static_assert(sizeof(Q81Tile16) == 768, "Q81Tile16 must be 768 bytes");

// Pre-interleaved split-16 activation tile for kSplit16 formats (Q3_K, Q6_K, IQ2_XS, IQ2_S, IQ1_M).
// Eliminates all 32 inner-loop register shuffles & saves 4 GRFs -> enables grf_size<128> occupancy!
struct alignas(64) Q81Tile16Split {
    int32_t qs[4 * 64]; // 1024 B: 4 DPAS A-matrices (4 tokens/call x 16 tokens), zero-padded halves
};
static_assert(sizeof(Q81Tile16Split) == 1024, "Q81Tile16Split must be 1024 bytes");

struct DraftCand {
    float score;
    int32_t id;
};
static_assert(sizeof(DraftCand) == 8, "DraftCand must be 8 bytes");

inline float fp16_bits_to_f32_dev(uint16_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

inline uint16_t f32_to_fp16_bits_dev(float f) {
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(f));
}

inline float bf16_bits_to_f32_dev(uint16_t b) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

inline uint16_t f32_to_bf16_bits_dev(float f) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(f);
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rb = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rb) >> 16);
}

inline uint16_t rd_u16_le_dev(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline float f16_to_f32(uint16_t h) { return fp16_bits_to_f32_dev(h); }
inline float bf16_to_f32(uint16_t b) { return bf16_bits_to_f32_dev(b); }
inline uint16_t rd_u16_le(const uint8_t* p) { return rd_u16_le_dev(p); }

inline uint32_t rd_u32_le_dev(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline float e8m0_to_f32_half_dev(uint8_t e) {
    const uint32_t bits = (e < 2u) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1u) << 23);
    return sycl::bit_cast<float>(bits);
}

inline float ue4m3_to_f32_half_dev(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int exp = static_cast<int>((x >> 3) & 0x0Fu);
    const int man = static_cast<int>(x & 0x07u);
    if (exp == 0) {
        return static_cast<float>(man) * (1.0f / 1024.0f);
    }
    // 0.5 * (1 + man/8) * 2^(exp - 7) = (1 + man/8) * 2^(exp - 8)
    const uint32_t fbits = (static_cast<uint32_t>(exp - 8 + 127) << 23) |
                           (static_cast<uint32_t>(man) << 20);
    return sycl::bit_cast<float>(fbits);
}

inline int dp4a_s8(int a, int b, int c) {
    const int a0 = static_cast<int8_t>(a & 0xFF);
    const int a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int b0 = static_cast<int8_t>(b & 0xFF);
    const int b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}

// KV cache row strides (matching CUDA glimmer_kernels.cuh byte-for-byte!)
inline int kv8_stride(int n_kv, int head_dim) {
    const int nv = n_kv * head_dim;
    const int raw = nv + (nv >> 5) * 2;
    return (raw + 15) & ~15;
}

inline int kvq_stride(int n_kv, int head_dim, bool is_q5) {
    const int nb = (n_kv * head_dim) >> 5;
    return nb * (is_q5 ? 22 : 18);
}

inline int kv_q4_1_stride(int n_kv, int head_dim) {
    const int nb = (n_kv * head_dim) >> 5;
    return nb * 20;
}

inline int kv_nvfp4_stride(int n_kv, int head_dim) {
    const int nb = (n_kv * head_dim) >> 6;
    return nb * 36;
}

inline size_t kv_row_bytes(KvCacheFmt fmt, int n_kv, int head_dim) {
    switch (fmt) {
        case KvCacheFmt::Q8_0:  return static_cast<size_t>(kv8_stride(n_kv, head_dim));
        case KvCacheFmt::Q5_0:  return static_cast<size_t>(kvq_stride(n_kv, head_dim, true));
        case KvCacheFmt::Q4_0:  return static_cast<size_t>(kvq_stride(n_kv, head_dim, false));
        case KvCacheFmt::Q4_1:  return static_cast<size_t>(kv_q4_1_stride(n_kv, head_dim));
        case KvCacheFmt::NvFp4: return static_cast<size_t>(kv_nvfp4_stride(n_kv, head_dim));
        case KvCacheFmt::Fp16:
        default:                return static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim) * 2u;
    }
}

inline int sw_pow2_mask(int ring_cap) {
    if (ring_cap <= 0) return -1;
    return ((ring_cap & (ring_cap - 1)) == 0) ? (ring_cap - 1) : 0;
}

inline int sw_slot_fast(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return (abs_pos >= 0)
        ? static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap))
        : ((abs_pos % ring_cap) + ring_cap) % ring_cap;
}

inline float glimmer_logit_epilogue(float raw, float scale, float softcap) {
    float v = raw * scale;
    if (softcap > 0.0f) v = softcap * sycl::tanh(v / softcap);
    return v;
}

} // namespace strata::glimmer::sycl_kernels
