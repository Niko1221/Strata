// ncx_cpu_expert_iq.hpp - Cleanroom Q8_K activation block + compile-time lookup tables for x86 SIMD IQ* CPU experts.
// Zero runtime static constructors (safe to include in AVX2 / AVX-512 TUs without risking illegal instructions before main()).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once

#include "ncx_iq_codec.cuh"

#include <cstdint>
#include <cstring>

namespace ncx::cpux {

struct alignas(64) Q8KBlk {
    float d;                  // amax / 127.0f (0.0f if block is all-zero)
    uint8_t nz64;             // bit j (0..3) set iff 64-elem chunk j has any nonzero q
    uint8_t nz32;             // bit b (0..7) set iff 32-elem chunk b has any nonzero q
    uint8_t pad[2];
    int16_t bsums8[32];       // sum of each 8-elem slice of qs[256]
    alignas(64) int8_t qs[256];
};

// Compile-time even-parity sign tables (7-bit index -> 8-bit even-parity mask & 8x {0x01, 0xFF} bytes for vpsignb)
struct EvenSignsIq {
    uint8_t  mask[128];
    uint64_t vec[128];
    constexpr EvenSignsIq() : mask{}, vec{} {
        for (int i = 0; i < 128; ++i) {
            int par = 0;
            for (int k = 0; k < 7; ++k) par ^= (i >> k) & 1;
            const uint8_t s = static_cast<uint8_t>(i | (par << 7));
            mask[i] = s;
            uint64_t r = 0;
            for (int k = 0; k < 8; ++k) r |= static_cast<uint64_t>(((s >> k) & 1) ? 0xFFu : 0x01u) << (8 * k);
            vec[i] = r;
        }
    }
};
static constexpr EvenSignsIq kEvenSignsIq{};

// Compile-time high-bit spread for IQ3_S (8 x 1-bit) and IQ2_S (4 x 2-bit)
struct HiSpreadIq {
    uint64_t iq3s[256];
    uint64_t iq2s[256];
    constexpr HiSpreadIq() : iq3s{}, iq2s{} {
        for (int h = 0; h < 256; ++h) {
            uint64_t r3 = 0, r2 = 0;
            for (int k = 0; k < 8; ++k) r3 |= static_cast<uint64_t>((h >> k) & 1) << (8 * k);
            for (int k = 0; k < 4; ++k) r2 |= static_cast<uint64_t>((h >> (2 * k)) & 3) << (8 * k);
            iq3s[h] = r3;
            iq2s[h] = r2;
        }
    }
};
static constexpr HiSpreadIq kHiSpreadIq{};

// Compile-time int16 scale vectors for AVX2 (16 lanes = 32 weights)
struct ScaleVecsIq {
    int16_t s32[16][16];
    int16_t s16[256][16];
    constexpr ScaleVecsIq() : s32{}, s16{} {
        for (int s = 0; s < 16; ++s)
            for (int l = 0; l < 16; ++l) s32[s][l] = static_cast<int16_t>(2 * s + 1);
        for (int b = 0; b < 256; ++b)
            for (int l = 0; l < 8; ++l) {
                s16[b][l]     = static_cast<int16_t>(2 * (b & 15) + 1);
                s16[b][l + 8] = static_cast<int16_t>(2 * (b >> 4) + 1);
            }
    }
};
static constexpr ScaleVecsIq kScaleVecsIq{};

inline uint16_t iq_u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t iq_u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t iq_u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

#if defined(NCX_CPUX_HAVE_X86)
void quantize_q8k_avx2_pub(const float* x, int nsb, Q8KBlk* out);
void rows_dot_iq_q_avx2(int code, const uint8_t* base, int K, int r0, int nrows, const Q8KBlk* qx, float* out);
void rows_dot_iq_qm_avx2(int code, const uint8_t* base, int K, int r0, int nrows, const Q8KBlk* const* qx, int M, float* const* outs);
#endif

}  // namespace ncx::cpux
