// Strata cleanroom Q1_0 (GGUF type 41) CPU kernels: portable scalar implementation + runtime CPUID dispatch.
#include "ds4_q10_cpu.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define DS4_Q10_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define DS4_Q10_ARM64 1
#include <arm_neon.h>
#endif

namespace strata::ds4::gguf {
namespace {

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            uint32_t mm = m;
            int ee = -14;
            while ((mm & 0x400u) == 0) { mm <<= 1; --ee; }
            mm &= 0x3FFu;
            bits = s | (static_cast<uint32_t>(ee + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_b = bits & 0x7FFFFFFFu;
    if (abs_b >= 0x7F800000u) {
        const uint32_t mant = (bits & 0x007FFFFFu) ? (0x0200u | ((bits & 0x007FFFFFu) >> 13)) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | mant);
    }
    if (abs_b > 0x477FE000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_b < 0x38800000u) {
        const float scaled = std::fabs(x) * 16777216.0f;  // 2^24
        const uint32_t m = static_cast<uint32_t>(std::nearbyintf(scaled));
        return static_cast<uint16_t>(sign | (m & 0x3FFu));
    }
    const uint32_t rounded = abs_b + 0x00000FFFu + ((abs_b >> 13) & 1u);
    const uint32_t exp = ((rounded >> 23) - 112u) << 10;
    const uint32_t mant = (rounded >> 13) & 0x3FFu;
    return static_cast<uint16_t>(sign | exp | mant);
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t rd_u32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

struct CpuCaps {
    bool avx2 = false;
    bool avx512 = false;
};

CpuCaps probe_cpu_caps() noexcept {
    CpuCaps c;
#if defined(DS4_Q10_X86)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, static_cast<int>(leaf), static_cast<int>(sub));
        for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(x[i]);
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return c;
    cpuid(1, 0);
    const bool fma = ((r[2] >> 12) & 1u) != 0;
    const bool osxsave = ((r[2] >> 27) & 1u) != 0;
    const bool avx = ((r[2] >> 28) & 1u) != 0;
    const bool f16c = ((r[2] >> 29) & 1u) != 0;
    if (!fma || !osxsave || !avx || !f16c) return c;
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
#endif
    if ((xcr0 & 0x6ull) != 0x6ull) return c;
    cpuid(7, 0);
    c.avx2 = ((r[1] >> 5) & 1u) != 0;
    const bool avx512f = ((r[1] >> 16) & 1u) != 0;
    const bool avx512dq = ((r[1] >> 17) & 1u) != 0;
    const bool avx512bw = ((r[1] >> 30) & 1u) != 0;
    const bool avx512vl = ((r[1] >> 31) & 1u) != 0;
    c.avx512 = c.avx2 && ((xcr0 & 0xE6ull) == 0xE6ull) && avx512f && avx512dq && avx512bw && avx512vl;
#endif
    return c;
}

const CpuCaps& cpu_caps() noexcept {
    static const CpuCaps c = probe_cpu_caps();
    return c;
}

}  // namespace

bool q10_cpu_tier_ok(Q10CpuTier tier) noexcept {
    switch (tier) {
        case Q10CpuTier::Scalar: return true;
        case Q10CpuTier::Avx2: return cpu_caps().avx2;
        case Q10CpuTier::Avx512: return cpu_caps().avx512;
        default: return false;
    }
}

const char* q10_cpu_tier_name(Q10CpuTier tier) noexcept {
    switch (tier) {
        case Q10CpuTier::Scalar: return "scalar";
        case Q10CpuTier::Avx2: return "avx2";
        case Q10CpuTier::Avx512: return "avx512";
        default: return "?";
    }
}

Q10CpuTier q10_cpu_tier() noexcept {
    static const Q10CpuTier chosen = []() {
        if (const char* env = std::getenv("DS4_Q10_TIER")) {
            if (std::strcmp(env, "scalar") == 0) return Q10CpuTier::Scalar;
            if (std::strcmp(env, "avx2") == 0 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) return Q10CpuTier::Avx2;
            if (std::strcmp(env, "avx512") == 0 && q10_cpu_tier_ok(Q10CpuTier::Avx512)) return Q10CpuTier::Avx512;
        }
        if (q10_cpu_tier_ok(Q10CpuTier::Avx512)) return Q10CpuTier::Avx512;
        if (q10_cpu_tier_ok(Q10CpuTier::Avx2)) return Q10CpuTier::Avx2;
        return Q10CpuTier::Scalar;
    }();
    return chosen;
}

bool q10_dequant_row(const uint8_t* src, float* dst, int64_t n) noexcept {
    if (n < 0 || (n % kQ10BlockElems) != 0) return false;
    if (n == 0) return true;
    if (!src || !dst) return false;
    const int64_t nb = n / kQ10BlockElems;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kQ10BlockBytes;
        const float d = fp16_to_f32(rd_u16(blk));
        const float nd = -d;
        const uint8_t* qs = blk + 2;
        float* out = dst + b * kQ10BlockElems;
        for (int byte_i = 0; byte_i < 16; ++byte_i) {
            const uint8_t bits = qs[byte_i];
            float* o = out + byte_i * 8;
            for (int bit = 0; bit < 8; ++bit) {
                o[bit] = ((bits >> bit) & 1u) ? d : nd;
            }
        }
    }
    return true;
}

bool q10_row_to_bf16(const uint8_t* src, int64_t n, uint16_t* dst) noexcept {
    if (n < 0 || (n % kQ10BlockElems) != 0) return false;
    if (n == 0) return true;
    if (!src || !dst) return false;
    const int64_t nb = n / kQ10BlockElems;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kQ10BlockBytes;
        const float d = fp16_to_f32(rd_u16(blk));
        const uint16_t pos_bf = f32_to_bf16_rne(d);
        const uint16_t neg_bf = f32_to_bf16_rne(-d);
        const uint8_t* qs = blk + 2;
        uint16_t* out = dst + b * kQ10BlockElems;
        for (int byte_i = 0; byte_i < 16; ++byte_i) {
            const uint8_t bits = qs[byte_i];
            uint16_t* o = out + byte_i * 8;
            for (int bit = 0; bit < 8; ++bit) {
                o[bit] = ((bits >> bit) & 1u) ? pos_bf : neg_bf;
            }
        }
    }
    return true;
}

void q10_quant_act_q8_0(const float* x, int k, void* dst) noexcept {
    const int nb = k / kQ80BlockElems;
    auto* out = static_cast<uint8_t*>(dst);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * kQ80BlockElems;
        float amax = 0.0f;
        for (int j = 0; j < kQ80BlockElems; ++j) {
            const float a = std::fabs(xb[j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh = f32_to_fp16(d);
        uint8_t* blk = out + static_cast<size_t>(b) * kQ80BlockBytes;
        std::memcpy(blk, &dh, sizeof(dh));
        auto* q = reinterpret_cast<int8_t*>(blk + 2);
        for (int j = 0; j < kQ80BlockElems; ++j) {
            const int v = static_cast<int>(std::nearbyintf(xb[j] * id));
            q[j] = static_cast<int8_t>(v < -127 ? -127 : (v > 127 ? 127 : v));
        }
    }
}

float q10_dot_q8_0_scalar(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept {
    const int nb = n / kQ10BlockElems;
    float acc = 0.0f;
#if defined(DS4_Q10_ARM64)
    // Baseline ARMv8.0 NEON fast path (ZERO +i8mm flags; safe on M1..M5):
    // For each 32-element sub-block: expand 32 sign bits -> two 16-byte masks, select +qx or -qx, sum in int16/int32.
    static constexpr uint8_t kBitMask[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t vbit = vld1q_u8(kBitMask);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wblk = w_row + static_cast<size_t>(b) * kQ10BlockBytes;
        const float dw = fp16_to_f32(rd_u16(wblk));
        const uint8_t* qs = wblk + 2;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* ablk = act_q8_0 + static_cast<size_t>(b * 4 + g) * kQ80BlockBytes;
            const float dx = fp16_to_f32(rd_u16(ablk));
            const auto* qx = reinterpret_cast<const int8_t*>(ablk + 2);
            const uint8_t* sg = qs + g * 4;
            const uint8x16_t m0 = vtstq_u8(vcombine_u8(vdup_n_u8(sg[0]), vdup_n_u8(sg[1])), vbit);
            const uint8x16_t m1 = vtstq_u8(vcombine_u8(vdup_n_u8(sg[2]), vdup_n_u8(sg[3])), vbit);
            const int8x16_t x0 = vld1q_s8(qx);
            const int8x16_t x1 = vld1q_s8(qx + 16);
            // Overflow-free even for qx == -128: sum(sign * qx) = 2 * sum(qx where bit=1) - sum(all qx)
            const int32_t sum_all = static_cast<int32_t>(vaddlvq_s8(x0)) + static_cast<int32_t>(vaddlvq_s8(x1));
            const int32_t sum_pos = static_cast<int32_t>(vaddlvq_s8(vandq_s8(x0, vreinterpretq_s8_u8(m0)))) +
                                    static_cast<int32_t>(vaddlvq_s8(vandq_s8(x1, vreinterpretq_s8_u8(m1))));
            const int32_t sum = 2 * sum_pos - sum_all;
            acc += (dw * dx) * static_cast<float>(sum);
        }
    }
    return acc;
#else
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wblk = w_row + static_cast<size_t>(b) * kQ10BlockBytes;
        const float dw = fp16_to_f32(rd_u16(wblk));
        const uint8_t* qs = wblk + 2;
        for (int g = 0; g < 4; ++g) {
            const uint8_t* ablk = act_q8_0 + static_cast<size_t>(b * 4 + g) * kQ80BlockBytes;
            const float dx = fp16_to_f32(rd_u16(ablk));
            const auto* qx = reinterpret_cast<const int8_t*>(ablk + 2);
            const uint32_t m32 = rd_u32(qs + g * 4);
            int32_t sum = 0;
            for (int j = 0; j < 32; ++j) {
                sum += ((m32 >> j) & 1u) ? static_cast<int32_t>(qx[j]) : -static_cast<int32_t>(qx[j]);
            }
            acc += (dw * dx) * static_cast<float>(sum);
        }
    }
    return acc;
#endif
}

float q10_dot_f32_scalar(const uint8_t* w_row, const float* x, int n) noexcept {
    const int nb = n / kQ10BlockElems;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* wblk = w_row + static_cast<size_t>(b) * kQ10BlockBytes;
        const float dw = fp16_to_f32(rd_u16(wblk));
        const uint8_t* qs = wblk + 2;
        const float* xb = x + b * kQ10BlockElems;
        float bsum = 0.0f;
        for (int byte_i = 0; byte_i < 16; ++byte_i) {
            const uint8_t bits = qs[byte_i];
            const float* xo = xb + byte_i * 8;
            for (int bit = 0; bit < 8; ++bit) {
                bsum += ((bits >> bit) & 1u) ? xo[bit] : -xo[bit];
            }
        }
        acc += dw * bsum;
    }
    return acc;
}

float q10_dot_q8_0(const uint8_t* w_row, const uint8_t* act_q8_0, int n) noexcept {
#if defined(DS4_Q10_X86)
    switch (q10_cpu_tier()) {
        case Q10CpuTier::Avx512: return q10_dot_q8_0_avx512(w_row, act_q8_0, n);
        case Q10CpuTier::Avx2: return q10_dot_q8_0_avx2(w_row, act_q8_0, n);
        default: return q10_dot_q8_0_scalar(w_row, act_q8_0, n);
    }
#else
    return q10_dot_q8_0_scalar(w_row, act_q8_0, n);
#endif
}

size_t q10_act_lut_bytes(int n) noexcept {
    // Per 32-element sub-block: 64 bytes header (dx + padding/raw ptr) + 256 bytes LUT (4 pairs x 2 x 32 B) = 320 bytes
    // Wait: we store dx[nsb] (nsb * 4 bytes, padded to 64) + lut[nsb][256] + raw_q8_0[nsb * 34] (for tail rows).
    const size_t nsb = static_cast<size_t>(n / kQ80BlockElems);
    const size_t dx_bytes = ((nsb * sizeof(float)) + 63u) & ~size_t{63u};
    const size_t lut_bytes = nsb * 256u;
    const size_t raw_bytes = ((nsb * kQ80BlockBytes) + 63u) & ~size_t{63u};
    return 64u + dx_bytes + lut_bytes + raw_bytes;
}

void q10_prepare_act_lut(const void* act_q8_0, int n, void* lut_dst) noexcept {
#if defined(DS4_Q10_X86)
    const Q10CpuTier tier = q10_cpu_tier();
    if (tier == Q10CpuTier::Avx512 && q10_cpu_tier_ok(Q10CpuTier::Avx512)) {
        q10_prepare_act_lut_avx512(act_q8_0, n, lut_dst);
        return;
    }
    if (tier == Q10CpuTier::Avx2 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) {
        q10_prepare_act_lut_avx2(act_q8_0, n, lut_dst);
        return;
    }
#endif
    // Scalar / ARM64 NEON fallback: just copy raw Q8_0 activation
    std::memcpy(lut_dst, act_q8_0, static_cast<size_t>(n / kQ80BlockElems) * kQ80BlockBytes);
}

void q10_rows_lut(const uint8_t* w, size_t rb, int n,
                  const void* const* luts, int nt, float* const* out, int r0, int r1) noexcept {
    if (r0 >= r1 || nt <= 0) return;
#if defined(DS4_Q10_X86)
    const Q10CpuTier tier = q10_cpu_tier();
    if (tier == Q10CpuTier::Avx512 && q10_cpu_tier_ok(Q10CpuTier::Avx512)) {
        q10_rows_lut_avx512_impl(w, rb, n, luts, nt, out, r0, r1);
        return;
    }
    if (tier == Q10CpuTier::Avx2 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) {
        q10_rows_lut_avx2_impl(w, rb, n, luts, nt, out, r0, r1);
        return;
    }
#endif
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        for (int t = 0; t < nt; ++t) {
            out[t][r] = q10_dot_q8_0_scalar(row, static_cast<const uint8_t*>(luts[t]), n);
        }
    }
}

#if defined(DS4_Q10_X86)
void q10_gate_up_lut_avx2_impl(const uint8_t* gate, const uint8_t* up, size_t rb, int n,
                               const void* const* luts, int nt, float* const* ff, int r0, int r1, float limit) noexcept;
#endif

void q10_gate_up_lut(const uint8_t* gate, const uint8_t* up, size_t rb, int n,
                     const void* const* luts, int nt, float* const* ff, int r0, int r1, float limit) noexcept {
    if (r0 >= r1 || nt <= 0) return;
#if defined(DS4_Q10_X86)
    const Q10CpuTier tier = q10_cpu_tier();
    if (tier == Q10CpuTier::Avx2 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) {
        q10_gate_up_lut_avx2_impl(gate, up, rb, n, luts, nt, ff, r0, r1, limit);
        return;
    }
#endif
    constexpr int kMaxTok = 64;
    if (nt > kMaxTok) {
        for (int t0 = 0; t0 < nt; t0 += kMaxTok) {
            const int tc = (nt - t0 < kMaxTok) ? (nt - t0) : kMaxTok;
            q10_gate_up_lut(gate, up, rb, n, luts + t0, tc, ff + t0, r0, r1, limit);
        }
        return;
    }
    static thread_local std::vector<float> tmp[kMaxTok];
    float* uo[kMaxTok];
    for (int t = 0; t < nt; ++t) {
        if (tmp[t].size() < static_cast<size_t>(r1)) tmp[t].resize(static_cast<size_t>(r1));
        uo[t] = tmp[t].data();
    }
    q10_rows_lut(gate, rb, n, luts, nt, ff, r0, r1);
    q10_rows_lut(up, rb, n, luts, nt, uo, r0, r1);
    for (int t = 0; t < nt; ++t) {
        for (int r = r0; r < r1; ++r) {
            float g = ff[t][r];
            float u = uo[t][r];
            if (limit > 0.0f) {
                g = g < limit ? g : limit;
                u = u < -limit ? -limit : (u > limit ? limit : u);
            }
            ff[t][r] = g / (1.0f + std::exp(-g)) * u;
        }
    }
}

void q10_rows_tier(Q10CpuTier tier, const uint8_t* w, size_t rb, int n,
                   const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept {
    if (r0 >= r1 || nt <= 0) return;
#if defined(DS4_Q10_X86)
    if (tier == Q10CpuTier::Avx512 && q10_cpu_tier_ok(Q10CpuTier::Avx512)) {
        q10_rows_avx512_impl(w, rb, n, acts_q8_0, nt, out, r0, r1);
        return;
    }
    if (tier == Q10CpuTier::Avx2 && q10_cpu_tier_ok(Q10CpuTier::Avx2)) {
        q10_rows_avx2_impl(w, rb, n, acts_q8_0, nt, out, r0, r1);
        return;
    }
#else
    (void) tier;
#endif
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + static_cast<size_t>(r) * rb;
        for (int t = 0; t < nt; ++t) {
            out[t][r] = q10_dot_q8_0_scalar(row, static_cast<const uint8_t*>(acts_q8_0[t]), n);
        }
    }
}

void q10_rows(const uint8_t* w, size_t rb, int n,
              const void* const* acts_q8_0, int nt, float* const* out, int r0, int r1) noexcept {
    q10_rows_tier(q10_cpu_tier(), w, rb, n, acts_q8_0, nt, out, r0, r1);
}

}  // namespace strata::ds4::gguf
