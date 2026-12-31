#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::qwen4_bmg {
inline constexpr size_t hc_up_rows = 8192;
inline constexpr size_t hc_up_columns = 256;
inline constexpr size_t hc_up_elements = hc_up_rows * hc_up_columns;
#ifdef STRATA_Q4_LITE
// A column panel uses 12 bytes of codes and a three-byte scale per 16 values.
inline constexpr size_t hc_up_column_bytes = hc_up_elements / 16 * 15;
#endif
inline constexpr size_t hc_up_lanes = 16;
inline constexpr size_t hc_exponent_group = 64;
inline constexpr size_t hc_down_exponent_group = 32;
inline constexpr size_t hc_streams = 4;
inline constexpr size_t hc_inject_elements = hc_streams * hc_up_rows;

inline constexpr size_t hc_packed_bytes(size_t elements, size_t group = hc_exponent_group) {
    return elements + elements / 2 + elements / group;
}
inline constexpr size_t hc_up_packed_bytes = hc_packed_bytes(hc_up_elements);
inline constexpr size_t hc_down_packed_bytes = hc_packed_bytes(hc_up_elements, hc_down_exponent_group);
inline constexpr size_t hc_down_inject_packed_bytes =
    hc_down_packed_bytes + hc_packed_bytes(hc_inject_elements, hc_down_exponent_group);
inline constexpr size_t hc_q8_bytes(size_t elements) { return elements + elements / 16; }
inline constexpr size_t hc_down_inject_q8_bytes = hc_q8_bytes(hc_up_elements) + hc_q8_bytes(hc_inject_elements);

// Store sign/fraction bytes, paired exponent deltas, then one exponent base per 64 values.
// The up layout stripes sign/fraction words across a subgroup and uses
// delta 15 for signed zero.
// The striped down layout stores the low BF16 byte and a nibble holding the
// sign and high-exponent delta. Delta 7 encodes signed zero in this layout.
template<bool Striped>
inline bool pack_hc_weight(const uint16_t* bf16, size_t elements, uint8_t* packed) {
    constexpr size_t Group = Striped ? hc_down_exponent_group : hc_exponent_group;
    constexpr unsigned Zero = Striped ? 7 : 15;
    if constexpr (!Striped) {
        if (elements % (8 * hc_up_lanes) != 0) return false;
    }
    auto* deltas = packed + elements;
    auto* bases = deltas + elements / 2;
    for (size_t block = 0; block < elements; block += Group) {
        unsigned low = 255, high = 0;
        for (size_t i = block; i < block + Group; ++i) {
            const unsigned exponent = (bf16[i] >> 7) & 255u;
            if (exponent == 255 || (exponent == 0 && (bf16[i] & 127u))) return false;
            if (exponent != 0) {
                const unsigned upper = Striped ? exponent / 2 : exponent;
                low = std::min(low, upper);
                high = std::max(high, upper);
            }
        }
        if (low != 255 && high - low >= Zero) return false;
        bases[block / Group] = low == 255 ? 0 : low;
        for (size_t i = block; i < block + Group; ++i) {
            const unsigned value = bf16[i], exponent = (value >> 7) & 255u;
            unsigned code = exponent ? (Striped ? exponent / 2 : exponent) - low : Zero;
            unsigned low_byte = (value & 127u) | ((value >> 8) & 128u);
            size_t sign_byte, delta_byte = i / 2;
            if constexpr (Striped) {
                // A SIMD16 subgroup handles four 128-value slices. In each
                // load, put the four lanes of each slice next to each other.
                // Each stripe contains one word for every lane.
                code |= (value >> 12) & 8u;
                low_byte = value & 255u;
                const size_t chunk = i / 8, within_tile = chunk % 64;
                const size_t stripe = chunk - within_tile + (within_tile % 16 / 4) * 16;
                const size_t lane = (within_tile / 16) * 4 + within_tile % 4;
                sign_byte = stripe * 8 + (i % 8 / 4) * 64 + lane * 4 + i % 4;
                delta_byte = stripe * 4 + lane * 4 + i % 8 / 2;
            } else {
                const size_t chunk = i / 8, lane = chunk % hc_up_lanes;
                sign_byte = (chunk - lane) * 8 + (i % 8 / 4) * (4 * hc_up_lanes) + lane * 4 + i % 4;
            }
            packed[sign_byte] = low_byte;
            if (i % 2) deltas[delta_byte] |= code << 4;
            else deltas[delta_byte] = code;
        }
    }
    return true;
}
#ifdef STRATA_Q4_LITE
// A Q4_K up matrix (one 144-byte block a row of 256) kept in 4 bits, 192 bytes a row, arranged for a SIMD16
// subgroup: 32 words of codes (lane l: values 8l.. and 8(l + 16)..), then one word a lane with the 6-bit scale and
// minimum of its two groups of 32 and one byte of the row's two FP16 factors.  False when a value does not rebuild the
// BF16 the other reads use.
inline constexpr size_t hc_up_q4k_row_bytes = 192;
inline constexpr size_t hc_up_q4k_bytes = hc_up_rows * hc_up_q4k_row_bytes;
inline float hc_half(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) { const float v = float(m) * 5.9604644775390625e-08f; return sign ? -v : v; }
    const uint32_t bits = sign | ((e + 112u) << 23) | (m << 13);
    float v; std::memcpy(&v, &bits, 4); return v;
}
inline uint16_t hc_bf16(float v) {
    uint32_t b; std::memcpy(&b, &v, 4); return uint16_t((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
inline bool pack_hc_up_q4k(const uint8_t* q4k, const uint16_t* bf16, uint8_t* packed) {
    for (size_t r = 0; r < hc_up_rows; ++r) {
        const uint8_t* b = q4k + r * 144;
        uint32_t factors; std::memcpy(&factors, b, 4);
        const uint8_t* s = b + 4;
        const float d = hc_half(uint16_t(factors)), m = hc_half(uint16_t(factors >> 16));
        uint32_t ls[8], lm[8];
        for (int k = 0; k < 4; ++k) {
            ls[k] = s[k] & 63u; lm[k] = s[k + 4] & 63u;
            ls[k + 4] = (s[k + 8] & 15u) | ((s[k] >> 6) << 4); lm[k + 4] = (s[k + 8] >> 4) | ((s[k + 4] >> 6) << 4);
        }
        uint32_t words[48] = {};
        for (int c = 0; c < 256; ++c) {
            const int k = c / 32;
            const uint32_t q = (b[16 + 32 * (k / 2) + c % 32] >> (4 * (k & 1))) & 15u;
            const volatile float scale = d * float(ls[k]), low = m * float(lm[k]), scaled = float(q) * scale;   // no contraction
            if (hc_bf16(scaled - low) != bf16[r * 256 + c]) return false;
            words[c / 8] |= q << (4 * (c % 8));   // words 0..15 the first half's lanes, 16..31 the second's
        }
        for (int lane = 0; lane < 16; ++lane) {
            const int k = lane / 4;
            words[32 + lane] = ls[k] | (lm[k] << 6) | (ls[k + 4] << 12) | (lm[k + 4] << 18) |
                               (((factors >> (8 * (lane % 4))) & 255u) << 24);
        }
        std::memcpy(packed + r * hc_up_q4k_row_bytes, words, sizeof words);
    }
    return true;
}
#endif
inline bool pack_hc_up(const uint16_t* bf16, uint8_t* packed) {
    return pack_hc_weight<false>(bf16, hc_up_elements, packed);
}
} // namespace strata::qwen4_bmg

namespace strata::kernels {
struct FusedGrArgs;
#ifdef STRATA_Q4_LITE
struct Qwen4GdnQ5Input;
// Device planes kept live between a complete resident expert projection
// and the next layer's pending residual write.
struct Qwen4RoutedTerms {
    const int* counts = nullptr;
    const float* partials = nullptr;
    const float* weights = nullptr;
    const float* gates = nullptr;
};
// A caller can lend the verifier's existing projection scratch for this
// read only. A fallback leaves the ordinary conversion responsible for it.
struct HcGdnOutput {
    Qwen4GdnQ5Input* buffer = nullptr;
    bool prepared = false;
};
// The two Q6 encodings store identical coefficients and scales.
enum class HcUpLayout { Default, Q6Rows, Q6Columns, Q4KRows };
// next_weights, when supplied by the resident B70 verifier, starts an
// aligned region of at least 512 KiB in the following projection.
#endif
bool fused_gr_read_multi_packed(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                unsigned long long* stamp_buf, int stamp_i0, const uint8_t* packed_up,
#ifdef STRATA_Q4_LITE
                                const uint8_t* packed_down = nullptr, HcUpLayout layout = HcUpLayout::Default,
                                bool q8_down = false, HcGdnOutput* gdn = nullptr, const uint8_t* next_weights = nullptr,
                                const Qwen4RoutedTerms* routed = nullptr);
#else
                                const uint8_t* packed_down = nullptr, bool q6_up = false, bool q8_down = false);
#endif
} // namespace strata::kernels
