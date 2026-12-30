#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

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
inline bool pack_hc_up(const uint16_t* bf16, uint8_t* packed) {
    return pack_hc_weight<false>(bf16, hc_up_elements, packed);
}
} // namespace strata::qwen4_bmg

namespace strata::kernels {
struct FusedGrArgs;
#ifdef STRATA_Q4_LITE
struct Qwen4GdnQ5Input;
#ifdef STRATA_Q4_LITE
// Device planes kept live between a complete resident expert projection
// and the next layer's pending residual write.
struct Qwen4RoutedTerms {
    const int* counts = nullptr;
    const float* partials = nullptr;
    const float* weights = nullptr;
    const float* gates = nullptr;
};
#endif
// A caller can lend the verifier's existing projection scratch for this
// read only. A fallback leaves the ordinary conversion responsible for it.
struct HcGdnOutput {
    Qwen4GdnQ5Input* buffer = nullptr;
    bool prepared = false;
};
// The two Q6 encodings store identical coefficients and scales.
enum class HcUpLayout { Default, Q6Rows, Q6Columns };
// next_weights, when supplied by the resident B70 verifier, starts an
// aligned region of at least 512 KiB in the following projection.
#endif
bool fused_gr_read_multi_packed(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                unsigned long long* stamp_buf, int stamp_i0, const uint8_t* packed_up,
#ifdef STRATA_Q4_LITE
                                const uint8_t* packed_down = nullptr, HcUpLayout layout = HcUpLayout::Default,
#ifdef STRATA_Q4_LITE
                                bool q8_down = false, HcGdnOutput* gdn = nullptr, const uint8_t* next_weights = nullptr,
                                const Qwen4RoutedTerms* routed = nullptr);
#else
                                bool q8_down = false, HcGdnOutput* gdn = nullptr, const uint8_t* next_weights = nullptr);
#endif
#else
                                const uint8_t* packed_down = nullptr, bool q6_up = false, bool q8_down = false);
#endif
} // namespace strata::kernels
