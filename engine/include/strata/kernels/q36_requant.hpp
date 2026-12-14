// include/strata/kernels/q36_requant.hpp - STRATA_Q36_REQUANT_DOWN=1 (, ILG2021 3f2818332f: the fork's q36 fast-requant script;
// off by default): the routed DOWN experts of the Qwen3.6 engine (strata-q36) that no fast prompt kernel covers are rewritten ONCE at load so that the
// layer has a fast route (fused / int8 / MMQ) and one layer no longer sends every prompt chunk to the grouped kernels (q36_prompt_path_ok).
//   IQ4_XS (type 23) -> IQ4_NL (type 20): the 4-bit indices into the same codebook are copied as they are (the 32-value group layout of both types is the
//     same: 16 bytes, low nibble = value j, high nibble = value j + 16); the sub-block scale d * (ls - 32) becomes the block's fp16 d.  Lossy only by
//     the fp16 rounding of that product (relative error <= 2^-11 per block scale).
//   Q4_K (type 12) -> Q5_K (type 13): d, dmin and the 12 scale bytes are copied, qs are copied, the 5th-bit plane qh is all zero: every value is
//     the same, EXACT; the row grows from 144 to 176 bytes per 256 values.
// Header-only, no GPU: tests/prefill/q36_requant_test.cpp compares against the dequantizers of artifact/dequant.hpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "strata/quant/fp16.hpp"

namespace strata::kernels {

inline constexpr int kReqIq4Xs = 23, kReqIq4Nl = 20, kReqQ4K = 12, kReqQ5K = 13;

/// STRATA_Q36_REQUANT_DOWN: "1" = on; unset, empty or anything else = off.
inline bool q36_requant_parse(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

/// The type a down tensor of `type` is rewritten to; 0 = left as it is.
inline int q36_requant_target(int type) {
    return type == kReqIq4Xs ? kReqIq4Nl : type == kReqQ4K ? kReqQ5K : 0;
}

/// Bytes of one row of `k` values in `type` (only the four types above); 0 for k not a multiple of the block (32 for IQ4_NL, 256 for the others).
inline size_t q36_requant_row_bytes(int type, int64_t k) {
    switch (type) {
        case kReqIq4Xs: return k > 0 && k % 256 == 0 ? (size_t) (k / 256) * 136 : 0;
        case kReqIq4Nl: return k > 0 && k % 32 == 0 ? (size_t) (k / 32) * 18 : 0;
        case kReqQ4K: return k > 0 && k % 256 == 0 ? (size_t) (k / 256) * 144 : 0;
        case kReqQ5K: return k > 0 && k % 256 == 0 ? (size_t) (k / 256) * 176 : 0;
        default: return 0;
    }
}

/// One IQ4_XS super-block (136 bytes: fp16 d, uint16 scales_h, scales_l[4], qs[128]) -> eight IQ4_NL blocks (8 x 18 bytes).
inline void requant_iq4_xs_block(const uint8_t* src, uint8_t* dst) {
    uint16_t dh = 0, sh = 0;
    std::memcpy(&dh, src, 2);
    std::memcpy(&sh, src + 2, 2);
    const float d = quant::fp16_to_fp32(dh);
    const uint8_t* sl = src + 4;
    const uint8_t* qs = src + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
        const uint16_t h = quant::fp32_to_fp16(d * (float) (ls - 32));
        std::memcpy(dst, &h, 2);
        std::memcpy(dst + 2, qs, 16);
        dst += 18;
        qs += 16;
    }
}

/// One Q4_K super-block (144 bytes: fp16 d, fp16 dmin, scales[12], qs[128]) -> one Q5_K super-block (176 bytes: ..., qh[32] = 0, qs[128]).
inline void requant_q4k_block(const uint8_t* src, uint8_t* dst) {
    std::memcpy(dst, src, 16);            // d, dmin, scales[12]
    std::memset(dst + 16, 0, 32);         // qh
    std::memcpy(dst + 48, src + 16, 128); // qs
}

/// `rows` rows of `k` values from `src_type` to its target type.  false: a type or a k the rewrite does not take (nothing written).
inline bool q36_requant_rows(int src_type, const uint8_t* src, uint8_t* dst, int64_t rows, int64_t k) {
    const int dt = q36_requant_target(src_type);
    const size_t sr = q36_requant_row_bytes(src_type, k), dr = q36_requant_row_bytes(dt, k);
    if (dt == 0 || sr == 0 || dr == 0 || k % 256 != 0) return false;
    const int64_t blocks = k / 256;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* s = src + (size_t) r * sr;
        uint8_t* d = dst + (size_t) r * dr;
        for (int64_t b = 0; b < blocks; ++b) {
            if (src_type == kReqIq4Xs) requant_iq4_xs_block(s + (size_t) b * 136, d + (size_t) b * 144);
            else requant_q4k_block(s + (size_t) b * 144, d + (size_t) b * 176);
        }
    }
    return true;
}

}  // namespace strata::kernels
