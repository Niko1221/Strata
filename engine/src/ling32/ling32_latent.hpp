// src/ling32/ling32_latent.hpp - the precision of the MLA latent cache and what it costs (host side, no CUDA).
//
// One MLA layer keeps, per cached position, the latent c_lat (kv_lora = 512 values: RMSNorm(c_kv) * ln) and the rotated rope key k_pe (rope = 64 values).
//   F32: 576 floats                                  = 2304 B   (the exact default)
//   F16: 576 halves                                  = 1152 B
//   Q8 : 512 int8 + 16 fp16 block scales (32 values each, Q8_0) + 64 fp16 k_pe = 672 B   (k_pe stays fp16: the shared kernel's Q8_0 contract)
// The three planes of a Q8 layer cache live in one allocation: [ctx][512] int8, [ctx][16] fp16 scales, [ctx][64] fp16 k_pe.
#pragma once

#include "strata/memory/kv_format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace strata::ling32 {

enum class LatentFmt : int { F32 = 0, F16 = 1, Q8 = 2, F16X2 = 3 };   // F16X2: fp32-class values as two fp16 planes (hi, lo / 2^-11), same bytes as F32, AMD WMMA kernel only

inline constexpr memory::KvFormat latent_to_kv_format(LatentFmt f) noexcept {
    switch (f) {
    case LatentFmt::F32:   return memory::KvFormat::Fp32;
    case LatentFmt::F16:   return memory::KvFormat::Fp16;
    case LatentFmt::Q8:    return memory::KvFormat::Q8_0;
    case LatentFmt::F16X2: return memory::KvFormat::F16X2;
    }
    return memory::KvFormat::Fp32;
}

inline const char* latent_name(LatentFmt f) { return f == LatentFmt::F32 ? "f32" : f == LatentFmt::F16 ? "f16" : f == LatentFmt::F16X2 ? "f16x2" : "q8"; }

inline bool latent_parse(const std::string& s, LatentFmt* out) {
    const auto fmt = memory::kv_format_from_alias(s);
    if (!fmt) return false;
    switch (*fmt) {
    case memory::KvFormat::Fp32:  *out = LatentFmt::F32; return true;
    case memory::KvFormat::Fp16:  *out = LatentFmt::F16; return true;
    case memory::KvFormat::Q8_0:  *out = LatentFmt::Q8; return true;
    case memory::KvFormat::F16X2: *out = LatentFmt::F16X2; return true;
    default: return false;
    }
}

// bytes of one cached position of one MLA layer
inline size_t latent_row_bytes(LatentFmt f, int kv_lora = 512, int rope = 64) {
    switch (f) {
        case LatentFmt::F32:
        case LatentFmt::F16X2: return static_cast<size_t>(kv_lora + rope) * 4;
        case LatentFmt::F16: return static_cast<size_t>(kv_lora + rope) * 2;
        case LatentFmt::Q8: return static_cast<size_t>(kv_lora) + static_cast<size_t>(kv_lora / 32) * 2 + static_cast<size_t>(rope) * 2;
    }
    return 0;
}

// bytes of one layer's cache for max_ctx positions (each plane of the Q8 layout stays a multiple of 16 B)
inline size_t latent_layer_bytes(LatentFmt f, int max_ctx, int kv_lora = 512, int rope = 64) { return static_cast<size_t>(max_ctx) * latent_row_bytes(f, kv_lora, rope); }

// Q8 planes inside one layer allocation
struct LatentQ8Planes {
    int8_t* lat;        // [max_ctx][kv_lora]
    uint16_t* scales;   // [max_ctx][kv_lora / 32]  (fp16 bits)
    uint16_t* pe;       // [max_ctx][rope]          (fp16 bits)
};
inline LatentQ8Planes latent_q8_planes(void* base, int max_ctx, int kv_lora = 512, int rope = 64) {
    (void)rope;
    char* b = static_cast<char*>(base);
    LatentQ8Planes p;
    p.lat = reinterpret_cast<int8_t*>(b);
    p.scales = reinterpret_cast<uint16_t*>(b + static_cast<size_t>(max_ctx) * kv_lora);
    p.pe = reinterpret_cast<uint16_t*>(b + static_cast<size_t>(max_ctx) * kv_lora + static_cast<size_t>(max_ctx) * (kv_lora / 32) * 2);
    return p;
}

// Study switches (EngineOptions::emul_lat / emul_pe): an fp32 cache whose values are rounded through a smaller format before they are stored, so the
// arithmetic of every other step stays that of the exact default.  0 = exact.  lat: 1 fp16, 2 Q8_0 (block of 32, fp16 scale), 3 bf16, 4 / 5 / 6 / 7 the same block scheme with 10 / 12 / 14 / 16-bit integers, 8 / 9 / 10 Q8_0 after a Hadamard rotation of the latent (blocks of 128 / 512 / 512, 10 with scale blocks of 128) (sensitivity runs).  pe: 1 fp16, 3 bf16.
inline bool emul_parse(const std::string& spec, int* lat, int* pe) {   // "lat=q8,pe=f16"
    *lat = 0; *pe = 0;
    size_t i = 0;
    while (i < spec.size()) {
        size_t j = spec.find(',', i);
        if (j == std::string::npos) j = spec.size();
        const std::string kv = spec.substr(i, j - i);
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return false;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        int code = v == "f32" ? 0 : v == "f16" ? 1 : v == "q8" ? 2 : v == "bf16" ? 3 : v == "q10" ? 4 : v == "q12" ? 5 : v == "q14" ? 6 : v == "q16" ? 7 : v == "rot128q8" ? 8 : v == "rot512q8" ? 9 : v == "rot512q8b128" ? 10 : -1;
        if (code < 0) return false;
        if (k == "lat") *lat = code;
        else if (k == "pe") *pe = code;
        else return false;
        i = j + 1;
    }
    return true;
}

}  // namespace strata::ling32
