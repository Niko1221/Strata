// engine/src/inkling2/hip/ink_hip_q8trunk.h
// Pure host logic of the ink-q8 switches (no HIP calls, no globals): host unit test tests/core/ink_hip_q8trunk_test.cpp.
//
//   STRATA_INK_Q8_TRUNK=1     LOSSY.  The dense attention matrices (qkv+r+gate concatenation and wo of every physical layer) are also held as Q8_G32 (int8, one fp16 scale per 32 weights,
//                             1.0625 byte/weight) and every forward pass of <= 16 rows (one-token step, verify window, short prompt tail) reads them instead of the BF16 copy, with the activations quantised to Q8_G32 per row (W8A8, sdot4).
//                             It reuses the Strix Halo Q8_G32 trunk machinery (build kernel k_quant_bf16_to_q8_g32, GEMV kernels k_q8_g32_*_halo) on gfx1100..gfx1103; prefill (> 16 rows) keeps BF16.
//   STRATA_INK_Q8_UNEMBED=1   LOSSY.  A BF16 / F16 / F32 unembedding (LM head) is re-quantised at load to the engine's Q8_ROW format (one fp32 scale per row + int8, wire layout of the GGUF compact
//                             trunk: [rows] fp32 scales, then [rows, cols] int8).  A file whose unembedding is already <= 8 bit (Q8_ROW, SF4, S*_K ...) is left alone: converting would only add bytes.
//
// The quantiser rules below are the SAME rules as the device kernels (k_quant_bf16_to_q8_g32: ink_hip_strixhalo_decode.hip.h, k_hdf2_bf16_to_q8row: ink_hip_df2.hip.h), written once on the host so a
// test can bound their error; the bound is what the box KL stage measures against.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#include "ink_hip_port1.h"

namespace strata::inkling2::q8t {

namespace p1 = strata::inkling2::port1;

// ---- switches ----------------------------------------------------------------------------------------------------------------------------
inline bool trunk_requested(const char* v) noexcept { return p1::flag_on(v); }
inline bool unembed_requested(const char* v) noexcept { return p1::flag_on(v); }
// STRATA_INK_Q8_TRUNK_WO (default on): "0" keeps the output projection wo on the fused BF16 path while the QKV projection runs Q8; anything else (unset, empty, "1") builds the Q8 copy of wo too.
inline bool wo_enabled(const char* v) noexcept { return !(v != nullptr && v[0] == '0' && v[1] == '\0'); }

// STRATA_INK_Q8_TRUNK runs on the same cards as STRATA_INK_GFX11_FAST: discrete gfx1100 / gfx1101 / gfx1102 and gfx1103; never with the two-GPU split.  (gfx1151 has its own Strix Halo gate,
// gfx1201 its own R9700 Q8 trunk.)  `arch` is hipDeviceProp_t::gcnArchName.
inline bool trunk_arch_ok(const char* arch, bool integrated, bool ep2) noexcept { return p1::gfx11_fast_applies(arch, integrated, ep2, true); }

// ---- weight formats (ink_manifest.h WFmt) --------------------------------------------------------------------------------------------------
inline constexpr int kFmtQ8Row = 100, kFmtF32 = 101, kFmtBF16 = 102, kFmtF16 = 103;

// The unembedding is converted only when it is held at more than 8 bit per weight.
inline bool unembed_convertible(int fmt) noexcept { return fmt == kFmtF32 || fmt == kFmtBF16 || fmt == kFmtF16; }

// text for the startup line when the unembedding is left alone (never null)
inline const char* unembed_keep_reason(int fmt) noexcept {
    if (fmt == kFmtQ8Row) return "it is already Q8_ROW";
    if (unembed_convertible(fmt)) return "convertible";
    return "it is already held at 8 bit or less (block-quantised): Q8_ROW would add bytes";
}

// Q8_ROW wire size: [rows] fp32 scales followed by [rows, cols] int8
inline constexpr size_t q8row_bytes(size_t rows, size_t cols) noexcept { return rows * 4u + rows * cols; }
// bytes per weight of the source formats that convert
inline constexpr double src_bytes_per_weight(int fmt) noexcept { return fmt == kFmtF32 ? 4.0 : ((fmt == kFmtBF16 || fmt == kFmtF16) ? 2.0 : 0.0); }

// ---- scalar conversions (host copies of the device helpers) ---------------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}
inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);   // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {   // subnormal: normalise
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400u) == 0);
            u = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) u = sign | 0x7f800000u | (man << 13);
    else u = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}
// round-to-nearest-even float -> IEEE half bits (the device does static_cast<half_t>)
inline uint16_t f32_to_f16_rne(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u);
    if (a >= 0x477ff000u) return static_cast<uint16_t>(sign | 0x7c00u);       // rounds to inf
    if (a < 0x33000001u) return static_cast<uint16_t>(sign);                    // rounds to 0
    if (a < 0x38800000u) {                                                      // half subnormal
        const int sh = 126 - static_cast<int>(a >> 23);                         // 14..24
        const uint32_t m = (a & 0x7fffffu) | 0x800000u;
        uint32_t r = m >> (sh + 0);                                             // sh = 126 - exp  (shift by 13 + (113 - exp))
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = ((a - 0x38000000u) >> 13);
    const uint32_t rem = a & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return static_cast<uint16_t>(sign | r);
}
// the device's __float2int_rn: round to nearest, ties to even
inline int rn_i(float x) noexcept { return static_cast<int>(std::nearbyintf(x)); }
inline int clamp_i8(float x) noexcept { const int v = rn_i(x); return v < -127 ? -127 : (v > 127 ? 127 : v); }

// ---- Q8_ROW (unembedding): one fp32 scale per row ----------------------------------------------------------------------------------------
// scale = amax / 127 (1 when the row is all zero), q = clamp(rn(w * 127 / amax), -127, 127), value = q * scale.  Error per weight <= scale / 2 up to fp32 rounding of w * inv.
inline void q8row_quant_row(const float* w, int cols, int8_t* q, float* scale) noexcept {
    float am = 0.0f;
    for (int k = 0; k < cols; ++k) am = std::fmax(am, std::fabs(w[k]));
    const float s = am > 0.0f ? am / 127.0f : 1.0f;
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    *scale = s;
    for (int k = 0; k < cols; ++k) q[k] = static_cast<int8_t>(clamp_i8(w[k] * inv));
}
inline float q8row_dequant(int8_t q, float scale) noexcept { return static_cast<float>(q) * scale; }
// worst-case |w - dequant| of a row whose largest magnitude is amax
inline double q8row_err_bound(double amax) noexcept { return amax / 127.0 * 0.5 * (1.0 + 1e-6) + amax * 1e-6; }

// ---- Q8_G32 (trunk): one fp16 scale per 32 weights --------------------------------------------------------------------------------------
// scale = amax / 127 (1 when the group is all zero) stored as an fp16 (round to nearest even), q = clamp(rn(w * 127 / amax), -127, 127); the GEMV reads q * fp16(scale).
// The fp16 rounding of the scale adds at most 127 * |scale - fp16(scale)| to the error: scale * 2^-11 * 127 = amax * 2^-11 while the scale is a normal half (>= 2^-14, amax >= 0.0078),
// and at most 127 * 2^-25 = 3.8e-6 (half an fp16 subnormal step) below that.  So per weight  |w - dequant| <= amax / 254 + max(amax * 2^-11, 127 * 2^-25)  (about amax * 0.00442 for normal
// scales; the absolute error of a group with a tiny maximum is tiny too).  Groups with amax < 0.0078 have a subnormal fp16 scale: that coarser scale is a property of the shipped
// kernel (k_quant_bf16_to_q8_g32) and is measured by the KL stage, not changed here.
inline void q8g32_quant_group(const float* v32, int8_t* q, uint16_t* sc_f16) noexcept {
    float am = 0.0f;
    for (int i = 0; i < 32; ++i) am = std::fmax(am, std::fabs(v32[i]));
    const bool nz = am > 1e-12f;
    const float sc = nz ? am * (1.0f / 127.0f) : 1.0f;
    const float inv = nz ? 127.0f / am : 0.0f;
    *sc_f16 = f32_to_f16_rne(sc);
    for (int i = 0; i < 32; ++i) q[i] = static_cast<int8_t>(clamp_i8(v32[i] * inv));
}
inline double q8g32_err_bound(double amax) noexcept {
    const double fp16_part = std::fmax(amax * (1.0 / 2048.0), 127.0 * (1.0 / 33554432.0));
    return (amax / 254.0 + fp16_part) * (1.0 + 1e-5) + amax * 1e-6;
}

// ---- byte budget of the dense parts (Inkling-2-Mini config; the numbers the budget test below pins) -------------------------------------------
struct DenseCfg {
    int hidden = 2304, n_head = 24, head_dim = 128, n_kv = 8, d_rel = 16;
    int n_visits = 48;          // 6 prelude + 12 core x 3 + 6 coda layer applications
    int n_phys = 24;
    int n_core_visits = 36;
    int gate_rank = 64;
    int n_controllers = 4;      // per core visit: q, k, v inputs + mlp (UNVERIFIED how many of the 36 core visits run all four)
    int n_experts = 128;
    int vocab_padded = 201024;
};
inline constexpr double kQ8G32BytesPerWeight = 1.0 + 2.0 / 32.0;   // int8 + one fp16 scale per 32
struct DenseBytes {
    double attn_params_per_visit = 0, attn_bf16_per_visit = 0, attn_q8_per_visit = 0;
    double attn_bf16_token = 0, attn_q8_token = 0, attn_saved_token = 0;
    double ctrl_bf16_token_max = 0, router_bf16_token = 0;
    double unembed_params = 0;
};
inline DenseBytes dense_bytes(const DenseCfg& c) noexcept {
    DenseBytes b;
    const double q = static_cast<double>(c.n_head) * c.head_dim, r = static_cast<double>(c.n_head) * c.d_rel, kv = static_cast<double>(c.n_kv) * c.head_dim;
    const double qkvrg_rows = 2.0 * q + r + 2.0 * kv;
    b.attn_params_per_visit = qkvrg_rows * c.hidden + static_cast<double>(c.hidden) * q;     // [q|r|gate|k|v] x hidden  +  wo [hidden, q]
    b.attn_bf16_per_visit = b.attn_params_per_visit * 2.0;
    b.attn_q8_per_visit = b.attn_params_per_visit * kQ8G32BytesPerWeight;
    b.attn_bf16_token = b.attn_bf16_per_visit * c.n_visits;
    b.attn_q8_token = b.attn_q8_per_visit * c.n_visits;
    b.attn_saved_token = b.attn_bf16_token - b.attn_q8_token;
    const double ctrl_params = static_cast<double>(c.gate_rank) * 2.0 * c.hidden + 2.0 * c.hidden * c.gate_rank;    // down [rank, 2D] + gain [D, rank] + forget [D, rank]
    b.ctrl_bf16_token_max = ctrl_params * c.n_controllers * c.n_core_visits * 2.0;
    b.router_bf16_token = static_cast<double>(c.n_experts) * c.hidden * 2.0 * c.n_visits;
    b.unembed_params = static_cast<double>(c.vocab_padded) * c.hidden;
    return b;
}
// time model: bytes / bandwidth.  Pure arithmetic, no claim about the kernels' efficiency.
inline double ms_at(double bytes, double gb_per_s) noexcept { return bytes / (gb_per_s * 1e9) * 1e3; }

// ---- startup text ----------------------------------------------------------------------------------------------------------------------------
inline std::string trunk_line(int layers_ready, int n_phys, double q8_mib, double bf16_mib) {
    return "STRATA_INK_Q8_TRUNK=1 (LOSSY: dense attention weights Q8_G32 + activations Q8_G32, W8A8): " + std::to_string(layers_ready) + " of " + std::to_string(n_phys) +
           " layers hold a Q8 copy (" + std::to_string(static_cast<long>(q8_mib)) + " MiB next to the BF16 copy of " + std::to_string(static_cast<long>(bf16_mib)) +
           " MiB); every forward pass of <= 16 rows (one-token steps, verify windows, a short prompt tail) reads it, larger prefill batches keep BF16; not bit-exact";
}
inline std::string unembed_line(bool converted, int fmt, size_t rows, size_t cols, double before_mib, double after_mib) {
    if (!converted)
        return std::string("STRATA_INK_Q8_UNEMBED=1 (LOSSY): unembedding left unchanged (format ") + std::to_string(fmt) + ", " + std::to_string(rows) + " x " + std::to_string(cols) + "): " + unembed_keep_reason(fmt);
    return "STRATA_INK_Q8_UNEMBED=1 (LOSSY): unembedding " + std::to_string(rows) + " x " + std::to_string(cols) + " format " + std::to_string(fmt) + " -> Q8_ROW (" + std::to_string(static_cast<long>(before_mib)) +
           " MiB -> " + std::to_string(static_cast<long>(after_mib)) + " MiB); not bit-exact";
}

}  // namespace strata::inkling2::q8t
