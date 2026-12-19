// engine/src/nemochonk/nc_gguf.hpp - Clean-room multi-shard GGUF v2/v3 reader & K-quant geometry/dequant helpers.
// Strictly zero llama.cpp / zero external library dependencies. Thread-safe POSIX pread() / portable fallback.
#pragma once

#include "nc_iq_tables.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

// Windows loader I/O stats (see read_raw): accumulates positional-read time/bytes/calls
// so a model load can report exactly how much of its wall time was spent reading GGUFs.
struct NcGgufReadStats { uint64_t us; uint64_t bytes; uint64_t calls; };
inline std::atomic<uint64_t> nc_gguf_read_us{0};
inline std::atomic<uint64_t> nc_gguf_read_bytes{0};
inline std::atomic<uint64_t> nc_gguf_read_calls{0};
inline NcGgufReadStats nc_gguf_read_stats() {
    return NcGgufReadStats{ nc_gguf_read_us.load(), nc_gguf_read_bytes.load(), nc_gguf_read_calls.load() };
}

// Unified quantization type across BOTH Safetensors (BF16/FP8/MXFP4_OCP/S*_K) and GGUF (F32/F16/Q*_K/Q8_0/MXFP4_BLK).
enum class NcQuantType : uint8_t {
    BF16      = 0,
    FP8_B32   = 1,
    F32       = 2,
    F16       = 3,
    Q8_0      = 4,   // 32 elems, 34 B
    Q3_K      = 5,   // 256 elems, 110 B
    Q4_K      = 6,   // 256 elems, 144 B
    Q5_K      = 7,   // 256 elems, 176 B
    Q6_K      = 8,   // 256 elems, 210 B
    MXFP4_OCP = 9,   // Safetensors split OCP MXFP4: packed[K/2] (interleaved lo/hi) + e8m0[K/32]
    MXFP4_BLK = 10,  // GGUF type 39: 32 elems, 17 B (1B UE8M0 + 16B split lo=0..15 / hi=16..31)
    S4_K      = 11,  // Strata S4_K (256 elems, 134 B, fwht64)
    S3_K      = 12,  // Strata S3_K (256 elems, 102 B, fwht64)
    S2_K      = 13,  // Strata S2_K (256 elems, 70 B, fwht64)
    IQ2_XXS   = 14,  // 256 elems, 66 B
    IQ2_XS    = 15,  // 256 elems, 74 B
    IQ3_XXS   = 16,  // 256 elems, 98 B
    Q2_K      = 17,  // 256 elems, 84 B
    IQ1_S     = 18,  // 256 elems, 50 B
    IQ4_NL    = 19,  // 32 elems, 18 B
    IQ3_S     = 20,  // 256 elems, 110 B
    IQ2_S     = 21,  // 256 elems, 82 B
    IQ4_XS    = 22,  // 256 elems, 136 B
    IQ1_M     = 23,  // 256 elems, 56 B
    Q4_0      = 24,  // 32 elems, 18 B
    Q4_1      = 25,  // 32 elems, 20 B
    Q5_0      = 26,  // 32 elems, 22 B
    Q5_1      = 27,  // 32 elems, 24 B
    S8_K      = 28,  // Strata S8_K (256 elems, 262 B, fwht128)
    S6_K      = 29,  // Strata S6_K (256 elems, 198 B, fwht128)
    S2_E8P    = 30,  // Strata S2_E8P (256 elems, 70 B, E8P codebook + fwht128)
    UNKNOWN   = 255
};

inline bool nc_qtype_from_gguf(uint32_t gid, NcQuantType& out) noexcept {
    switch (gid) {
        case 0:  out = NcQuantType::F32;       return true;
        case 1:  out = NcQuantType::F16;       return true;
        case 2:  out = NcQuantType::Q4_0;      return true;
        case 3:  out = NcQuantType::Q4_1;      return true;
        case 6:  out = NcQuantType::Q5_0;      return true;
        case 7:  out = NcQuantType::Q5_1;      return true;
        case 8:  out = NcQuantType::Q8_0;      return true;
        case 10: out = NcQuantType::Q2_K;      return true;
        case 11: out = NcQuantType::Q3_K;      return true;
        case 12: out = NcQuantType::Q4_K;      return true;
        case 13: out = NcQuantType::Q5_K;      return true;
        case 14: out = NcQuantType::Q6_K;      return true;
        case 16: out = NcQuantType::IQ2_XXS;   return true;
        case 17: out = NcQuantType::IQ2_XS;    return true;
        case 18: out = NcQuantType::IQ3_XXS;   return true;
        case 19: out = NcQuantType::IQ1_S;     return true;
        case 20: out = NcQuantType::IQ4_NL;    return true;
        case 21: out = NcQuantType::IQ3_S;     return true;
        case 22: out = NcQuantType::IQ2_S;     return true;
        case 23: out = NcQuantType::IQ4_XS;    return true;
        case 29: out = NcQuantType::IQ1_M;     return true;
        case 30: out = NcQuantType::BF16;      return true;
        case 39: out = NcQuantType::MXFP4_BLK; return true;
        default: out = NcQuantType::UNKNOWN;   return false;
    }
}

inline const char* nc_qtype_name(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::BF16:      return "BF16";
        case NcQuantType::FP8_B32:   return "FP8_B32";
        case NcQuantType::F32:       return "F32";
        case NcQuantType::F16:       return "F16";
        case NcQuantType::Q4_0:      return "Q4_0";
        case NcQuantType::Q4_1:      return "Q4_1";
        case NcQuantType::Q5_0:      return "Q5_0";
        case NcQuantType::Q5_1:      return "Q5_1";
        case NcQuantType::Q8_0:      return "Q8_0";
        case NcQuantType::Q2_K:      return "Q2_K";
        case NcQuantType::Q3_K:      return "Q3_K";
        case NcQuantType::Q4_K:      return "Q4_K";
        case NcQuantType::Q5_K:      return "Q5_K";
        case NcQuantType::Q6_K:      return "Q6_K";
        case NcQuantType::MXFP4_OCP: return "MXFP4";
        case NcQuantType::MXFP4_BLK: return "MXFP4_BLK";
        case NcQuantType::S4_K:      return "S4_K";
        case NcQuantType::S3_K:      return "S3_K";
        case NcQuantType::S2_K:      return "S2_K";
        case NcQuantType::S8_K:      return "S8_K";
        case NcQuantType::S6_K:      return "S6_K";
        case NcQuantType::S2_E8P:    return "S2_E8P";
        case NcQuantType::IQ2_XXS:   return "IQ2_XXS";
        case NcQuantType::IQ2_XS:    return "IQ2_XS";
        case NcQuantType::IQ3_XXS:   return "IQ3_XXS";
        case NcQuantType::IQ1_S:     return "IQ1_S";
        case NcQuantType::IQ1_M:     return "IQ1_M";
        case NcQuantType::IQ4_NL:    return "IQ4_NL";
        case NcQuantType::IQ3_S:     return "IQ3_S";
        case NcQuantType::IQ2_S:     return "IQ2_S";
        case NcQuantType::IQ4_XS:    return "IQ4_XS";
        default:                     return "UNKNOWN";
    }
}

inline int nc_qtype_block_elems(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::F32:
        case NcQuantType::F16:
        case NcQuantType::BF16:      return 1;
        case NcQuantType::FP8_B32:
        case NcQuantType::Q4_0:
        case NcQuantType::Q4_1:
        case NcQuantType::Q5_0:
        case NcQuantType::Q5_1:
        case NcQuantType::Q8_0:
        case NcQuantType::IQ4_NL:
        case NcQuantType::MXFP4_OCP:
        case NcQuantType::MXFP4_BLK: return 32;
        case NcQuantType::Q2_K:
        case NcQuantType::Q3_K:
        case NcQuantType::Q4_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q6_K:
        case NcQuantType::S4_K:
        case NcQuantType::S3_K:
        case NcQuantType::S2_K:
        case NcQuantType::S8_K:
        case NcQuantType::S6_K:
        case NcQuantType::S2_E8P:
        case NcQuantType::IQ2_XXS:
        case NcQuantType::IQ2_XS:
        case NcQuantType::IQ3_XXS:
        case NcQuantType::IQ1_S:
        case NcQuantType::IQ1_M:
        case NcQuantType::IQ3_S:
        case NcQuantType::IQ2_S:
        case NcQuantType::IQ4_XS:    return 256;
        default:                     return 0;
    }
}

inline size_t nc_qtype_block_bytes(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::F32:       return 4;
        case NcQuantType::F16:
        case NcQuantType::BF16:      return 2;
        case NcQuantType::FP8_B32:   return 33;   // 32B FP8 + 1B UE8M0
        case NcQuantType::Q4_0:      return 18;
        case NcQuantType::Q4_1:      return 20;
        case NcQuantType::Q5_0:      return 22;
        case NcQuantType::Q5_1:      return 24;
        case NcQuantType::Q8_0:      return 34;
        case NcQuantType::Q2_K:      return 84;
        case NcQuantType::Q3_K:      return 110;
        case NcQuantType::Q4_K:      return 144;
        case NcQuantType::Q5_K:      return 176;
        case NcQuantType::Q6_K:      return 210;
        case NcQuantType::MXFP4_OCP: return 17;   // 16B packed + 1B UE8M0
        case NcQuantType::MXFP4_BLK: return 17;   // 1B UE8M0 + 16B split lo/hi
        case NcQuantType::S4_K:      return 134;
        case NcQuantType::S3_K:      return 102;
        case NcQuantType::S2_K:      return 70;
        case NcQuantType::S8_K:      return 262;
        case NcQuantType::S6_K:      return 198;
        case NcQuantType::S2_E8P:    return 70;
        case NcQuantType::IQ2_XXS:   return 66;
        case NcQuantType::IQ2_XS:    return 74;
        case NcQuantType::IQ3_XXS:   return 98;
        case NcQuantType::IQ1_S:     return 50;
        case NcQuantType::IQ1_M:     return 56;
        case NcQuantType::IQ4_NL:    return 18;
        case NcQuantType::IQ3_S:     return 110;
        case NcQuantType::IQ2_S:     return 82;
        case NcQuantType::IQ4_XS:    return 136;
        default:                     return 0;
    }
}

inline size_t nc_qtype_row_bytes(NcQuantType qt, int64_t K) noexcept {
    const int be = nc_qtype_block_elems(qt);
    const size_t bb = nc_qtype_block_bytes(qt);
    if (K <= 0 || be <= 0 || bb == 0 || (K % be) != 0) return 0;
    const uint64_t nblk = (uint64_t)(K / be);
    if (nblk > (uint64_t)(SIZE_MAX / bb)) return 0;
    return (size_t)nblk * bb;
}

inline bool nc_qtype_is_kquant(NcQuantType qt) noexcept {
    return qt == NcQuantType::Q4_0 || qt == NcQuantType::Q4_1 ||
           qt == NcQuantType::Q5_0 || qt == NcQuantType::Q5_1 ||
           qt == NcQuantType::Q8_0 || qt == NcQuantType::Q2_K ||
           qt == NcQuantType::Q3_K || qt == NcQuantType::Q4_K ||
           qt == NcQuantType::Q5_K || qt == NcQuantType::Q6_K ||
           qt == NcQuantType::IQ2_XXS || qt == NcQuantType::IQ2_XS ||
           qt == NcQuantType::IQ3_XXS || qt == NcQuantType::IQ1_S ||
           qt == NcQuantType::IQ1_M   || qt == NcQuantType::IQ4_NL ||
           qt == NcQuantType::IQ3_S   || qt == NcQuantType::IQ2_S ||
           qt == NcQuantType::IQ4_XS;
}

// Types the GGUF k-quant routed-expert path runs (CPU and GPU). GGUF MXFP4 blocks join it so a layer may mix
// MXFP4 with a k-quant or IQ type, as the GSQ-RCO quants do (MXFP4 up projection, IQ2/IQ3 down projection).
inline bool nc_qtype_is_kquant_expert(NcQuantType qt) noexcept {
    return nc_qtype_is_kquant(qt) || qt == NcQuantType::MXFP4_BLK;
}

// Half the E8M0 scale of a GGUF MXFP4 block: the scale for the doubled int8 code points (kvalues_mxfp4x2).
inline float e8m0_half_to_f32(uint8_t e) noexcept {
    if (e < 2) return e ? 0x1p-127f : 0.0f;  // 2^(e-128); e = 0 reads as zero, as in dequant_mxfp4_blk
    uint32_t u = (uint32_t)(e - 1) << 23;
    float f; std::memcpy(&f, &u, 4); return f;
}

inline bool nc_qtype_is_sk(NcQuantType qt) noexcept {
    return qt == NcQuantType::S4_K || qt == NcQuantType::S3_K || qt == NcQuantType::S2_K;
}

// ---- Scalar IEEE FP16 / BF16 / UE8M0 / K-quant reference dequant helpers (CPU embedding lookup + small weights + tests) ----
namespace nc_dq {

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t rd_u32(const uint8_t* p) noexcept {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            // subnormal
            uint32_t mm = m;
            int shift = -14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --shift; }
            mm &= 0x03FFu;
            u = s | ((uint32_t)(shift + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f; std::memcpy(&f, &u, 4); return f;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t u = (uint32_t)e << 23;
    float f; std::memcpy(&f, &u, 4); return f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (uint8_t)((q[j + 4] & 15u) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline void dequant_q8_0_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    for (int i = 0; i < 32; ++i) out[i] = (float)(int8_t)b[2 + i] * d;
}

inline void dequant_q4_k_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    const float dmin = fp16_to_f32(rd_u16(b + 2));
    const uint8_t* sc = b + 4;
    const uint8_t* qs = b + 16;
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * g,     sc, sc0, m0);
        get_scale_min_k4(2 * g + 1, sc, sc1, m1);
        const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
        const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
        for (int l = 0; l < 32; ++l) {
            const uint8_t v = qs[32 * g + l];
            out[64 * g + l]      = d0 * (float)(v & 15u) - n0;
            out[64 * g + 32 + l] = d1 * (float)(v >> 4)  - n1;
        }
    }
}

inline void dequant_q5_k_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    const float dmin = fp16_to_f32(rd_u16(b + 2));
    const uint8_t* sc = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48;
    for (int g = 0; g < 4; ++g) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * g,     sc, sc0, m0);
        get_scale_min_k4(2 * g + 1, sc, sc1, m1);
        const float d0 = d * (float)sc0, n0 = dmin * (float)m0;
        const float d1 = d * (float)sc1, n1 = dmin * (float)m1;
        for (int l = 0; l < 32; ++l) {
            const uint8_t v = qs[32 * g + l];
            const int q0 = (int)(v & 15u) | (int)(((qh[l] >> (2 * g)) & 1u) << 4);
            const int q1 = (int)(v >> 4)  | (int)(((qh[l] >> (2 * g + 1)) & 1u) << 4);
            out[64 * g + l]      = d0 * (float)q0 - n0;
            out[64 * g + 32 + l] = d1 * (float)q1 - n1;
        }
    }
}

inline void dequant_q6_k_block(const uint8_t* b, float* out) noexcept {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = fp16_to_f32(rd_u16(b + 208));
    for (int n = 0; n < 2; ++n) {
        const uint8_t* qln = ql + 64 * n;
        const uint8_t* qhn = qh + 32 * n;
        const int8_t*  scn = sc + 8 * n;
        float* y = out + 128 * n;
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q1 = (int)((qln[l] & 0x0Fu)      | (((qhn[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int)((qln[l + 32] & 0x0Fu) | (((qhn[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int)((qln[l] >> 4)         | (((qhn[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int)((qln[l + 32] >> 4)    | (((qhn[l] >> 6) & 3u) << 4)) - 32;
            y[l +  0] = d * (float)scn[is + 0] * (float)q1;
            y[l + 32] = d * (float)scn[is + 2] * (float)q2;
            y[l + 64] = d * (float)scn[is + 4] * (float)q3;
            y[l + 96] = d * (float)scn[is + 6] * (float)q4;
        }
    }
}

inline void dequant_q3_k_block(const uint8_t* b, float* out) noexcept {
    const uint8_t* hm = b;
    const uint8_t* qs = b + 32;
    const uint8_t* sc = b + 96;
    const float d = fp16_to_f32(rd_u16(b + 108));
    int u[16];
    for (int t = 0; t < 16; ++t) {
        const int lo4 = (t < 8) ? (sc[t] & 15) : (sc[t - 8] >> 4);
        const int hi2 = (sc[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
        u[t] = lo4 + 16 * hi2;
    }
    for (int h = 0; h < 2; ++h) {
        for (int s = 0; s < 4; ++s) {
            for (int l = 0; l < 32; ++l) {
                const int e = 128 * h + 32 * s + l;
                const int lo = (qs[32 * h + l] >> (2 * s)) & 3;
                const int hb = (hm[l] >> (4 * h + s)) & 1;
                const int q = hb ? lo : (lo - 4);
                out[e] = d * (float)(u[e >> 4] - 32) * (float)q;
            }
        }
    }
}

inline void dequant_mxfp4_blk(const uint8_t* b, float* out) noexcept {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    const float sc = e8m0_to_f32(b[0]);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v = b[1 + j];
        out[j]      = sc * kLut[v & 0x0Fu];
        out[j + 16] = sc * kLut[v >> 4];
    }
}

inline void dequant_iq2_xxs_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux0 = rd_u32(qs + ib32 * 8);
        const uint32_t aux1 = rd_u32(qs + ib32 * 8 + 4);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t grid_idx = (uint8_t)((aux0 >> (8 * l)) & 0xFFu);
            const uint64_t grid = iq::iq2xxs_grid[grid_idx];
            const uint8_t signs = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                const float gval = (float)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                out[ib32 * 32 + l * 8 + j] = db * gval * ((signs & iq::kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq2_xs_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* sc = p + 66;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q16 = rd_u16(qs + (ib32 * 4 + l) * 2);
            const uint64_t grid = iq::iq2xs_grid[q16 & 511u];
            const uint8_t signs = iq::ksigns_iq2xs[q16 >> 9];
            const float db = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                const float gval = (float)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                out[ib32 * 32 + l * 8 + j] = db * gval * ((signs & iq::kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq3_xxs_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* sc = p + 66;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux1 = rd_u32(sc + ib32 * 4);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g0 = iq::iq3xxs_grid[qs[ib32 * 8 + 2 * l]];
            const uint32_t g1 = iq::iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
            const uint8_t signs = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            for (int j = 0; j < 4; ++j) {
                const float v0 = (float)((uint8_t)((g0 >> (8 * j)) & 0xFFu));
                const float v1 = (float)((uint8_t)((g1 >> (8 * j)) & 0xFFu));
                out[ib32 * 32 + l * 8 + j]     = db * v0 * ((signs & iq::kmask_iq2xs[j]) ? -1.0f : 1.0f);
                out[ib32 * 32 + l * 8 + 4 + j] = db * v1 * ((signs & iq::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_q2_k_block(const uint8_t* p, float* out) noexcept {
    const uint8_t* sc = p;
    const uint8_t* qs = p + 16;
    const float d = fp16_to_f32(rd_u16(p + 80));
    const float dmin = fp16_to_f32(rd_u16(p + 82));
    int is = 0;
    for (int n = 0; n < 2; ++n) {
        const uint8_t* q = qs + 32 * n;
        for (int shift = 0; shift < 8; shift += 2) {
            for (int l = 0; l < 16; ++l) {
                const uint8_t s0 = sc[is];
                const float dl0 = d * (float)(s0 & 15u);
                const float ml0 = dmin * (float)(s0 >> 4);
                out[128 * n + 16 * shift + l] = dl0 * (float)((q[l] >> shift) & 3u) - ml0;
            }
            ++is;
            for (int l = 0; l < 16; ++l) {
                const uint8_t s1 = sc[is];
                const float dl1 = d * (float)(s1 & 15u);
                const float ml1 = dmin * (float)(s1 >> 4);
                out[128 * n + 16 * shift + 16 + l] = dl1 * (float)((q[l + 16] >> shift) & 3u) - ml1;
            }
            ++is;
        }
    }
}

inline void dequant_iq2_s_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* signs = qs + 32;
    const uint8_t* qh = p + 66;
    const uint8_t* sc = p + 74;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db0 = d * (0.5f + (float)(sc[ib32] & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t gidx = (uint32_t)qs[ib32 * 4 + l] | (((uint32_t)(qh[ib32] >> (2 * l)) & 3u) << 8);
            const uint64_t grid = iq::iq2s_grid[gidx];
            const uint8_t sb = signs[ib32 * 4 + l];
            const float db = (l < 2) ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                const float gval = (float)((uint8_t)((grid >> (8 * j)) & 0xFFu));
                out[ib32 * 32 + l * 8 + j] = db * gval * ((sb & iq::kmask_iq2xs[j]) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq3_s_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* signs = p + 74;
    const uint8_t* sc = p + 106;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint8_t sc4 = (ib32 & 1) ? (sc[ib32 >> 1] >> 4) : (sc[ib32 >> 1] & 0xFu);
        const float db = d * (1.0f + 2.0f * (float)sc4);
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (uint32_t)qs[ib32 * 8 + 2 * l]     | (((uint32_t)(qh[ib32] >> (2 * l))     & 1u) << 8);
            const uint32_t i1 = (uint32_t)qs[ib32 * 8 + 2 * l + 1] | (((uint32_t)(qh[ib32] >> (2 * l + 1)) & 1u) << 8);
            const uint32_t g0 = iq::iq3s_grid[i0];
            const uint32_t g1 = iq::iq3s_grid[i1];
            const uint8_t sb = signs[ib32 * 4 + l];
            for (int j = 0; j < 4; ++j) {
                const float v0 = (float)((uint8_t)((g0 >> (8 * j)) & 0xFFu));
                const float v1 = (float)((uint8_t)((g1 >> (8 * j)) & 0xFFu));
                out[ib32 * 32 + l * 8 + j]     = db * v0 * ((sb & iq::kmask_iq2xs[j])     ? -1.0f : 1.0f);
                out[ib32 * 32 + l * 8 + 4 + j] = db * v1 * ((sb & iq::kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void dequant_iq4_nl_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * (float)iq::kvalues_iq4nl[qs[j] & 15u];
        out[j + 16] = d * (float)iq::kvalues_iq4nl[qs[j] >> 4];
    }
}

inline void dequant_iq4_xs_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint16_t sh = rd_u16(p + 2);
    const uint8_t* sl = p + 4;
    const uint8_t* qs = p + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = qs[16 * ib + j];
            out[32 * ib + j]      = dl * (float)iq::kvalues_iq4nl[q & 15u];
            out[32 * ib + 16 + j] = dl * (float)iq::kvalues_iq4nl[q >> 4];
        }
    }
}

inline void dequant_iq1_s_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 34;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qhv = rd_u16(qh + ib * 2);
        const float dl = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
        const float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t gidx = (uint32_t)qs[4 * ib + l] | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
            const uint64_t grid = iq::iq1s_grid[gidx];
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = (int8_t)((grid >> (8 * j)) & 0xFFu);
                out[ib * 32 + l * 8 + j] = dl * ((float)gv + delta);
            }
        }
    }
}

inline void dequant_q4_0_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * (float)((int)(qs[j] & 15u) - 8);
        out[j + 16] = d * (float)((int)(qs[j] >> 4)  - 8);
    }
}

inline void dequant_q4_1_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const float m = fp16_to_f32(rd_u16(p + 2));
    const uint8_t* qs = p + 4;
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * (float)(qs[j] & 15u) + m;
        out[j + 16] = d * (float)(qs[j] >> 4)  + m;
    }
}

inline void dequant_q5_0_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint32_t qh = rd_u32(p + 2);
    const uint8_t* qs = p + 6;
    for (int j = 0; j < 16; ++j) {
        const int x0 = (int)((qs[j] & 15u) | (((qh >> j) << 4) & 0x10u)) - 16;
        const int x1 = (int)((qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10u)) - 16;
        out[j]      = d * (float)x0;
        out[j + 16] = d * (float)x1;
    }
}

inline void dequant_q5_1_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const float m = fp16_to_f32(rd_u16(p + 2));
    const uint32_t qh = rd_u32(p + 4);
    const uint8_t* qs = p + 8;
    for (int j = 0; j < 16; ++j) {
        const int x0 = (int)((qs[j] & 15u) | (((qh >> j) << 4) & 0x10u));
        const int x1 = (int)((qs[j] >> 4)  | ((qh >> (j + 12)) & 0x10u));
        out[j]      = d * (float)x0 + m;
        out[j + 16] = d * (float)x1 + m;
    }
}

inline void dequant_iq1_m_block(const uint8_t* p, float* out) noexcept {
    const uint8_t* qs = p;
    const uint8_t* qh = p + 32;
    const uint16_t sc[4] = { rd_u16(p + 48), rd_u16(p + 50), rd_u16(p + 52), rd_u16(p + 54) };
    const uint16_t scale_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                          ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    const float d = fp16_to_f32(scale_u16);
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sc_ib = (uint16_t)(sc[ib >> 1] >> (6 * (ib & 1)));
        const float dl1 = d * (float)(2 * (sc_ib & 7u) + 1);
        const float dl2 = d * (float)(2 * ((sc_ib >> 3) & 7u) + 1);
        const uint8_t qh0 = qh[2 * ib], qh1 = qh[2 * ib + 1];
        const uint32_t idx[4] = {
            (uint32_t)qs[4 * ib + 0] | (((uint32_t)qh0 << 8) & 0x700u),
            (uint32_t)qs[4 * ib + 1] | (((uint32_t)qh0 << 4) & 0x700u),
            (uint32_t)qs[4 * ib + 2] | (((uint32_t)qh1 << 8) & 0x700u),
            (uint32_t)qs[4 * ib + 3] | (((uint32_t)qh1 << 4) & 0x700u)
        };
        const float delta[4] = {
            (qh0 & 0x08u) ? -0.125f : 0.125f,
            (qh0 & 0x80u) ? -0.125f : 0.125f,
            (qh1 & 0x08u) ? -0.125f : 0.125f,
            (qh1 & 0x80u) ? -0.125f : 0.125f
        };
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq::iq1s_grid[idx[l]];
            const float dl = (l < 2) ? dl1 : dl2;
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = (int8_t)((grid >> (8 * j)) & 0xFFu);
                out[ib * 32 + l * 8 + j] = dl * ((float)gv + delta[l]);
            }
        }
    }
}

inline bool dequant_row_f32(NcQuantType qt, const uint8_t* src, float* dst, int64_t K) noexcept {
    switch (qt) {
        case NcQuantType::F32:
            std::memcpy(dst, src, (size_t)K * 4);
            return true;
        case NcQuantType::F16:
            for (int64_t i = 0; i < K; ++i) dst[i] = fp16_to_f32(rd_u16(src + 2 * i));
            return true;
        case NcQuantType::BF16:
            for (int64_t i = 0; i < K; ++i) dst[i] = bf16_to_f32(rd_u16(src + 2 * i));
            return true;
        case NcQuantType::Q8_0:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q8_0_block(src + b * 34, dst + b * 32);
            return true;
        case NcQuantType::Q4_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q4_k_block(src + b * 144, dst + b * 256);
            return true;
        case NcQuantType::Q5_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q5_k_block(src + b * 176, dst + b * 256);
            return true;
        case NcQuantType::Q6_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q6_k_block(src + b * 210, dst + b * 256);
            return true;
        case NcQuantType::Q3_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q3_k_block(src + b * 110, dst + b * 256);
            return true;
        case NcQuantType::IQ2_XXS:
            for (int64_t b = 0; b < K / 256; ++b) dequant_iq2_xxs_block(src + b * 66, dst + b * 256);
            return true;
        case NcQuantType::IQ2_XS:
            for (int64_t b = 0; b < K / 256; ++b) dequant_iq2_xs_block(src + b * 74, dst + b * 256);
            return true;
        case NcQuantType::IQ3_XXS:
            for (int64_t b = 0; b < K / 256; ++b) dequant_iq3_xxs_block(src + b * 98, dst + b * 256);
            return true;
        case NcQuantType::Q2_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q2_k_block(src + b * 84, dst + b * 256);
            return true;
        case NcQuantType::IQ2_S:
            for (int64_t b = 0; b < K / 256; ++b) dequant_iq2_s_block(src + b * 82, dst + b * 256);
            return true;
        case NcQuantType::IQ3_S:
            for (int64_t b = 0; b < K / 256; ++b) dequant_iq3_s_block(src + b * 110, dst + b * 256);
            return true;
        case NcQuantType::IQ4_NL:
            for (int64_t b = 0; b < K / 32; ++b) dequant_iq4_nl_block(src + b * 18, dst + b * 32);
            return true;
        case NcQuantType::IQ4_XS:
            for (int64_t b = 0; b < K / 256; ++b) dequant_iq4_xs_block(src + b * 136, dst + b * 256);
            return true;
        case NcQuantType::IQ1_S:
            for (int64_t b = 0; b < K / 256; ++b) dequant_iq1_s_block(src + b * 50, dst + b * 256);
            return true;
        case NcQuantType::IQ1_M:
            for (int64_t b = 0; b < K / 256; ++b) dequant_iq1_m_block(src + b * 56, dst + b * 256);
            return true;
        case NcQuantType::Q4_0:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q4_0_block(src + b * 18, dst + b * 32);
            return true;
        case NcQuantType::Q4_1:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q4_1_block(src + b * 20, dst + b * 32);
            return true;
        case NcQuantType::Q5_0:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q5_0_block(src + b * 22, dst + b * 32);
            return true;
        case NcQuantType::Q5_1:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q5_1_block(src + b * 24, dst + b * 32);
            return true;
        case NcQuantType::MXFP4_BLK:
            for (int64_t b = 0; b < K / 32; ++b) dequant_mxfp4_blk(src + b * 17, dst + b * 32);
            return true;
        default:
            return false;
    }
}

// Convert GGUF type-39 MXFP4 blocks (17B: e + split lo[0..15]/hi[16..31]) to OCP MXFP4 (packed interleaved + separate UE8M0)
inline void convert_mxfp4_blk_to_ocp(const uint8_t* src, uint8_t* dst_packed, uint8_t* dst_scale,
                                     int64_t rows, int64_t K) noexcept {
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* srow = src + r * nb * 17;
        uint8_t* prow = dst_packed + r * (K / 2);
        uint8_t* erow = dst_scale + r * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srow + b * 17;
            erow[b] = blk[0];
            uint8_t nib[32];
            for (int j = 0; j < 16; ++j) {
                nib[j]      = blk[1 + j] & 0x0Fu;
                nib[j + 16] = blk[1 + j] >> 4;
            }
            uint8_t* pb = prow + b * 16;
            for (int j = 0; j < 16; ++j) {
                pb[j] = (uint8_t)((nib[2 * j] & 0x0Fu) | ((nib[2 * j + 1] & 0x0Fu) << 4));
            }
        }
    }
}

}  // namespace nc_dq

// ---- Clean-room Multi-Shard GGUF v2/v3 Reader ----
struct GgufMetaVal {
    uint32_t type = 0;      // 0..12
    uint32_t elem_type = 0; // when type == 9 (array)
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    std::vector<int64_t>     arr_i64;
    std::vector<double>      arr_f64;
    std::vector<std::string> arr_str;

    int64_t as_i64(int64_t def = 0) const noexcept {
        if (type == 0 || type == 2 || type == 4 || type == 10) return (int64_t)u64;
        if (type == 1 || type == 3 || type == 5 || type == 11) return i64;
        if (type == 6 || type == 12) return (int64_t)f64;
        if (type == 7) return b ? 1 : 0;
        return def;
    }
    double as_f64(double def = 0.0) const noexcept {
        if (type == 6 || type == 12) return f64;
        if (type == 0 || type == 2 || type == 4 || type == 10) return (double)u64;
        if (type == 1 || type == 3 || type == 5 || type == 11) return (double)i64;
        return def;
    }
    bool as_bool(bool def = false) const noexcept {
        if (type == 7) return b;
        return as_i64(def ? 1 : 0) != 0;
    }
};

struct GgufTensorInfo {
    int shard_idx = 0;
    uint32_t gguf_type = 0;
    NcQuantType qtype = NcQuantType::UNKNOWN;
    std::vector<int64_t> dims; // GGUF order: dims[0] is fastest (K for 2D/3D weights), dims[1]=N, dims[2]=E
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
};

class NcGgufDir {
public:
    NcGgufDir() = default;
    ~NcGgufDir() { close(); }

    NcGgufDir(const NcGgufDir&) = delete;
    NcGgufDir& operator=(const NcGgufDir&) = delete;

    void close() {
#ifndef _WIN32
        for (int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
#endif
        fds_.clear();
        shard_paths_.clear();
        shard_sizes_.clear();
        meta_.clear();
        tensors_.clear();
    }

    static bool is_gguf_path(const std::string& path) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) {
            if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) return true;
        }
        if (fs::is_directory(path, ec)) {
            if (fs::exists(fs::path(path) / "params.json", ec)) return false;
            for (const auto& entry : fs::directory_iterator(path, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                auto fn = entry.path().filename().string();
                if (fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0) return true;
            }
        }
        return false;
    }

    bool open(const std::string& path, std::string& err) {
        close();
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string seed_file;

        if (fs::is_directory(path, ec)) {
            std::vector<std::string> found;
            for (const auto& entry : fs::directory_iterator(path, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                auto p = entry.path().string();
                if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".gguf") == 0) {
                    found.push_back(p);
                }
            }
            std::sort(found.begin(), found.end());
            if (found.empty()) {
                err = "no .gguf files found in directory: " + path;
                return false;
            }
            seed_file = found[0];
        } else if (fs::is_regular_file(path, ec)) {
            seed_file = path;
        } else {
            err = "GGUF path does not exist: " + path;
            return false;
        }

        // Resolve multi-shard pattern `-NNNNN-of-MMMMM.gguf` (any shard -> shard 1..M in order)
        std::vector<std::string> shards;
        {
            const std::string tag = "-of-";
            size_t at = seed_file.rfind(tag);
            bool is_split = false;
            int n_shards = 1;
            if (at != std::string::npos && at >= 6 && seed_file[at - 6] == '-' &&
                seed_file.size() == at + 4 + 5 + 5 &&
                seed_file.compare(at + 9, 5, ".gguf") == 0) {
                bool digits_ok = true;
                int no = 0, n = 0;
                for (size_t i = 0; i < 5; ++i) {
                    char a = seed_file[at - 5 + i], b = seed_file[at + 4 + i];
                    if (a < '0' || a > '9' || b < '0' || b > '9') { digits_ok = false; break; }
                    no = no * 10 + (a - '0');
                    n  = n  * 10 + (b - '0');
                }
                if (digits_ok && n >= 1 && n <= 1024 && no >= 1 && no <= n) {
                    is_split = true;
                    n_shards = n;
                }
            }
            if (is_split) {
                for (int i = 1; i <= n_shards; ++i) {
                    char num[32];
                    std::snprintf(num, sizeof(num), "%05d", i);
                    std::string sp = seed_file;
                    sp.replace(at - 5, 5, num);
                    if (!fs::is_regular_file(sp, ec)) {
                        err = "missing GGUF shard " + std::to_string(i) + " of " + std::to_string(n_shards) + ": " + sp;
                        return false;
                    }
                    shards.push_back(std::move(sp));
                }
            } else {
                shards.push_back(seed_file);
            }
        }

        shard_paths_ = std::move(shards);
        shard_sizes_.assign(shard_paths_.size(), 0);
        fds_.assign(shard_paths_.size(), -1);
        for (size_t si = 0; si < shard_paths_.size(); ++si) {
            if (!parse_shard((int)si, shard_paths_[si], err)) {
                close();
                return false;
            }
#ifndef _WIN32
            int fd = ::open(shard_paths_[si].c_str(), O_RDONLY);
            if (fd < 0) {
                err = "failed to open GGUF shard for pread: " + shard_paths_[si];
                close();
                return false;
            }
            fds_[si] = fd;
#endif
        }
        return true;
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
    const GgufTensorInfo* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    const GgufMetaVal* get_meta(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const { return tensors_; }
    const std::vector<std::string>& shard_paths() const { return shard_paths_; }

    // Thread-safe exact byte read from any tensor (or sub-slice at byte_off)
    bool read_slice(const std::string& name, uint64_t byte_off, void* dst, size_t nbytes, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        if (byte_off > ti.nbytes || (uint64_t)nbytes > ti.nbytes - byte_off) {
            err = "GGUF read_slice out of bounds for " + name;
            return false;
        }
        if (ti.file_offset > UINT64_MAX - byte_off) {
            err = "GGUF read_slice offset overflow for " + name;
            return false;
        }
        return read_raw(ti.shard_idx, ti.file_offset + byte_off, dst, nbytes, err);
    }

    bool read_tensor(const std::string& name, void* dst, size_t nbytes, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        if (nbytes != ti.nbytes) {
            err = "GGUF tensor byte-size mismatch for " + name + ": expected " +
                  std::to_string(nbytes) + ", got " + std::to_string(ti.nbytes);
            return false;
        }
        return read_raw(ti.shard_idx, ti.file_offset, dst, nbytes, err);
    }

    bool read_tensor_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        int64_t total = 1;
        for (int64_t d : ti.dims) {
            if (d <= 0 || total > INT64_MAX / d) { err = "GGUF tensor dims overflow for " + name; return false; }
            total *= d;
        }
        if ((uint64_t)total > (1ULL << 32) || (uint64_t)total > SIZE_MAX / sizeof(float)) {
            err = "GGUF tensor too large for f32 load: " + name;
            return false;
        }
        out.resize((size_t)total);
        if (ti.qtype == NcQuantType::F32) {
            if ((uint64_t)total * 4ULL != ti.nbytes) { err = "GGUF F32 size mismatch for " + name; return false; }
            return read_raw(ti.shard_idx, ti.file_offset, out.data(), (size_t)total * 4, err);
        }
        std::vector<uint8_t> raw((size_t)ti.nbytes);
        if (!read_raw(ti.shard_idx, ti.file_offset, raw.data(), raw.size(), err)) return false;
        int64_t K = ti.dims.empty() ? total : ti.dims[0];
        int64_t rows = (K > 0) ? (total / K) : 1;
        size_t rb = nc_qtype_row_bytes(ti.qtype, K);
        if (rb == 0) { err = "unsupported GGUF dequant type for " + name; return false; }
        for (int64_t r = 0; r < rows; ++r) {
            if (!nc_dq::dequant_row_f32(ti.qtype, raw.data() + (size_t)r * rb, out.data() + (size_t)r * K, K)) {
                err = "failed dequant_row_f32 for " + name;
                return false;
            }
        }
        return true;
    }

private:
    static constexpr uint64_t kMaxTensors    = 1ULL << 20;
    static constexpr uint64_t kMaxKv         = 1ULL << 20;
    static constexpr uint64_t kMaxArrayElems = 16ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kMaxStrBytes   = 1ULL << 26;
    static constexpr uint64_t kMaxAlignment  = 1ULL << 24;
    static constexpr uint64_t kMaxDim        = 1ULL << 40;
    static constexpr int      kMaxArrayDepth = 8;

    std::vector<std::string> shard_paths_;
    std::vector<uint64_t> shard_sizes_;
    std::vector<int> fds_;
    std::unordered_map<std::string, GgufMetaVal> meta_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;

    bool read_raw(int shard_idx, uint64_t offset, void* dst, size_t nbytes, std::string& err) const {
        if (shard_idx < 0 || shard_idx >= (int)shard_paths_.size()) {
            err = "invalid GGUF shard index";
            return false;
        }
        const uint64_t fsz = shard_sizes_[(size_t)shard_idx];
        if (offset > fsz || (uint64_t)nbytes > fsz - offset) {
            err = "GGUF read out of file bounds on shard " + shard_paths_[(size_t)shard_idx];
            return false;
        }
#ifndef _WIN32
        int fd = fds_[(size_t)shard_idx];
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            ssize_t r = ::pread(fd, p + done, nbytes - done, (off_t)(offset + done));
            if (r <= 0) {
                err = "pread failed on GGUF shard " + shard_paths_[(size_t)shard_idx];
                return false;
            }
            done += (size_t)r;
        }
        return true;
#else
        // Persistent per-thread, path-keyed FILE handles: the Windows port of the pread() path above.
        // Keyed by shard path (not `this`) and closed automatically on thread exit via RAII so
        // repeated load()/unload() never aliases a stale handle or leaks/locks Windows FILE* handles.
        struct WinTlsFileMap {
            std::unordered_map<std::string, FILE*> map;
            ~WinTlsFileMap() {
                for (auto& kv : map) {
                    if (kv.second) std::fclose(kv.second);
                }
            }
        };
        static thread_local WinTlsFileMap tls_handles;
        const std::string& shard_path = shard_paths_[(size_t)shard_idx];
        FILE*& f = tls_handles.map[shard_path];
        if (!f) {
            if (fopen_s(&f, shard_path.c_str(), "rb") != 0 || !f) {
                err = "open failed: " + shard_path;
                return false;
            }
            setvbuf(f, nullptr, _IONBF, 0);  // large reads go straight to ReadFile, no double copy
        }
        const auto t_rd = std::chrono::steady_clock::now();
        if (_fseeki64(f, (__int64)offset, SEEK_SET) != 0) {
            err = "seek failed on GGUF shard " + shard_paths_[(size_t)shard_idx];
            return false;
        }
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            size_t got = fread(p + done, 1, nbytes - done, f);
            if (got == 0) {
                err = "read failed: " + shard_paths_[(size_t)shard_idx];
                return false;
            }
            done += got;
        }
        {
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_rd).count();
            nc_gguf_read_us.fetch_add((uint64_t)us);
            nc_gguf_read_bytes.fetch_add((uint64_t)nbytes);
            nc_gguf_read_calls.fetch_add(1ull);
        }
        return true;
#endif
    }

    template <typename T>
    static bool rd_pod(std::ifstream& ifs, T& out) {
        return (bool)ifs.read(reinterpret_cast<char*>(&out), sizeof(T));
    }

    static bool rd_str(std::ifstream& ifs, std::string& out) {
        uint64_t n = 0;
        if (!rd_pod(ifs, n)) return false;
        if (n > kMaxStrBytes) return false;
        out.resize((size_t)n);
        if (n > 0 && !ifs.read(out.data(), (std::streamsize)n)) return false;
        return true;
    }

    static bool skip_or_read_scalar(std::ifstream& ifs, uint32_t vt, GgufMetaVal& v, bool keep) {
        if (keep) v.type = vt;
        switch (vt) {
            case 0: { uint8_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 1: { int8_t   x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 2: { uint16_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 3: { int16_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 4: { uint32_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 5: { int32_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 6: { float    x; if (!rd_pod(ifs, x)) return false; if (keep) v.f64 = x; return true; }
            case 7: { uint8_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.b = (x != 0); return true; }
            case 8: { std::string s; if (!rd_str(ifs, s)) return false; if (keep) v.str = std::move(s); return true; }
            case 10:{ uint64_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 11:{ int64_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 12:{ double   x; if (!rd_pod(ifs, x)) return false; if (keep) v.f64 = x; return true; }
            default: return false;
        }
    }

    static bool read_meta_val(std::ifstream& ifs, uint32_t vt, GgufMetaVal& out, bool keep_large_arrays, int depth = 0) {
        if (depth > kMaxArrayDepth) return false;
        out.type = vt;
        if (vt != 9) return skip_or_read_scalar(ifs, vt, out, true);
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!rd_pod(ifs, et) || !rd_pod(ifs, cnt)) return false;
        if (cnt > kMaxArrayElems) return false;
        out.elem_type = et;
        const bool keep = keep_large_arrays || cnt <= 4096;
        if (et == 8) {
            if (keep) out.arr_str.reserve((size_t)cnt);
            for (uint64_t i = 0; i < cnt; ++i) {
                std::string s;
                if (!rd_str(ifs, s)) return false;
                if (keep) out.arr_str.push_back(std::move(s));
            }
            return true;
        }
        if (et == 6 || et == 12) {
            if (keep) out.arr_f64.reserve((size_t)cnt);
            for (uint64_t i = 0; i < cnt; ++i) {
                GgufMetaVal elem;
                if (!skip_or_read_scalar(ifs, et, elem, keep)) return false;
                if (keep) out.arr_f64.push_back(elem.f64);
            }
            return true;
        }
        if (et == 9) {
            if (depth >= kMaxArrayDepth) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                GgufMetaVal sub;
                if (!read_meta_val(ifs, 9, sub, false, depth + 1)) return false;
            }
            return true;
        }
        if (keep) out.arr_i64.reserve((size_t)cnt);
        for (uint64_t i = 0; i < cnt; ++i) {
            GgufMetaVal elem;
            if (!skip_or_read_scalar(ifs, et, elem, keep)) return false;
            if (keep) out.arr_i64.push_back(elem.as_i64());
        }
        return true;
    }

    bool parse_shard(int shard_idx, const std::string& path, std::string& err) {
        std::error_code ec;
        const uint64_t file_size = (uint64_t)std::filesystem::file_size(path, ec);
        if (ec) { err = "cannot stat GGUF file: " + path; return false; }
        shard_sizes_[(size_t)shard_idx] = file_size;

        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { err = "cannot open GGUF file: " + path; return false; }

        char magic[4] = {};
        uint32_t version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!ifs.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "invalid GGUF magic in " + path;
            return false;
        }
        if (!rd_pod(ifs, version) || (version != 2 && version != 3)) {
            err = "unsupported GGUF version " + std::to_string(version) + " in " + path;
            return false;
        }
        if (!rd_pod(ifs, n_tensors) || !rd_pod(ifs, n_kv)) {
            err = "truncated GGUF header in " + path;
            return false;
        }
        if (n_tensors > kMaxTensors || n_kv > kMaxKv) {
            err = "GGUF header counts exceed safety caps in " + path;
            return false;
        }

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!rd_str(ifs, key) || !rd_pod(ifs, vt)) {
                err = "truncated GGUF KV entry in " + path;
                return false;
            }
            // Keep tokenizer tokens & types in full; skip huge tokenizer.ggml.merges array (532K strings) since Tekken uses vocab rank order!
            static const char* const kTokKey = "tokenizer.ggml.tokens";
            static const char* const kTypKey = "tokenizer.ggml.token_type";
            const bool keep_large = (std::strcmp(key.c_str(), kTokKey) == 0 || std::strcmp(key.c_str(), kTypKey) == 0);
            GgufMetaVal val;
            if (!read_meta_val(ifs, vt, val, keep_large, 0)) {
                err = "failed parsing GGUF KV value for key " + key + " in " + path;
                return false;
            }
            if (key == "general.alignment") {
                const int64_t a_raw = val.as_i64(32);
                if (a_raw >= 1 && (uint64_t)a_raw <= kMaxAlignment) {
                    const uint64_t a = (uint64_t)a_raw;
                    if ((a & (a - 1)) == 0) alignment = a;
                }
            }
            if (shard_idx == 0 || meta_.find(key) == meta_.end()) {
                meta_[std::move(key)] = std::move(val);
            }
        }

        struct RawDesc {
            std::string name;
            GgufTensorInfo info;
            uint64_t rel_off = 0;
        };
        std::vector<RawDesc> descs;
        descs.reserve((size_t)n_tensors);

        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawDesc d;
            uint32_t nd = 0;
            if (!rd_str(ifs, d.name) || !rd_pod(ifs, nd) || nd > 4) {
                err = "invalid GGUF tensor header in " + path;
                return false;
            }
            d.info.dims.resize(nd);
            for (uint32_t k = 0; k < nd; ++k) {
                uint64_t dim = 0;
                if (!rd_pod(ifs, dim)) { err = "truncated GGUF tensor dims in " + path; return false; }
                if (dim == 0 || dim > kMaxDim) {
                    err = "invalid GGUF tensor dim for " + d.name + " in " + path;
                    return false;
                }
                d.info.dims[k] = (int64_t)dim;
            }
            if (!rd_pod(ifs, d.info.gguf_type) || !rd_pod(ifs, d.rel_off)) {
                err = "truncated GGUF tensor footer in " + path;
                return false;
            }
            d.info.shard_idx = shard_idx;
            nc_qtype_from_gguf(d.info.gguf_type, d.info.qtype);

            int64_t K = nd >= 1 ? d.info.dims[0] : 1;
            int64_t rows = 1;
            for (uint32_t k = 1; k < nd; ++k) {
                if (rows > INT64_MAX / d.info.dims[k]) {
                    err = "GGUF tensor row count overflow for " + d.name + " in " + path;
                    return false;
                }
                rows *= d.info.dims[k];
            }
            size_t rb = nc_qtype_row_bytes(d.info.qtype, K);
            if (rb > 0 && (uint64_t)rows > UINT64_MAX / (uint64_t)rb) {
                err = "GGUF tensor byte size overflow for " + d.name + " in " + path;
                return false;
            }
            d.info.nbytes = (uint64_t)rows * (uint64_t)rb;
            descs.push_back(std::move(d));
        }

        const std::streamoff pos = ifs.tellg();
        if (pos < 0) { err = "failed reading GGUF header end offset in " + path; return false; }
        const uint64_t hdr_end = (uint64_t)pos;
        if (hdr_end > UINT64_MAX - (alignment - 1)) {
            err = "GGUF alignment overflow in " + path;
            return false;
        }
        const uint64_t data_base = ((hdr_end + alignment - 1) / alignment) * alignment;
        if (data_base > file_size) {
            err = "GGUF data_base exceeds file size in " + path;
            return false;
        }

        for (auto& d : descs) {
            if (d.rel_off > file_size - data_base) {
                err = "GGUF tensor offset out of file bounds for " + d.name + " in " + path;
                return false;
            }
            d.info.file_offset = data_base + d.rel_off;
            if (d.info.nbytes > file_size - d.info.file_offset) {
                err = "GGUF tensor payload exceeds file size for " + d.name + " in " + path;
                return false;
            }
            tensors_[std::move(d.name)] = std::move(d.info);
        }
        return true;
    }
};

}  // namespace strata::nemochonk
