#pragma once
#include "q6k_hip.hpp"

#include <cpuid.h>

namespace strata::kernels::cpu::q5k_hip {
constexpr int hidden = 2048;
constexpr int weight_bytes = 176;

inline bool enabled(const NativeFmt& f) {
    static const bool on = [] {
        unsigned eax, ebx, ecx, edx;
        const char* v = std::getenv("STRATA_Q5K_HIP_PARITY");
        return v && std::strcmp(v, "1") == 0 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
               __get_cpuid(1, &eax, &ebx, &ecx, &edx) && (ecx & bit_F16C);
    }();
    return on && f.gu_type == 13 && q6k_hip::supports_layout(f);
}

// Packed rows stay in their dense 176-byte GGUF form. The expanded activation
// is aligned and reused across rows. Each of the four HIP lanes combines two
// four-code sums, one from each 128-bit half.
struct alignas(32) Activation {
    std::array<int8_t, 32> codes;
    __m128i sums;
    float scale;
};

__attribute__((target("avx2,fma"))) inline __m128i sum_eight(__m256i pairs) {
    const auto groups = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    return _mm_add_epi32(_mm256_castsi256_si128(groups), _mm256_extracti128_si256(groups, 1));
}

__attribute__((target("avx2,fma"))) inline void expand(const void* packed, Activation* dst) {
    auto bytes = static_cast<const uint8_t*>(packed);
    for (int i = 0; i < hidden / 32; ++i) {
        q6k_hip::Compact a;
        std::memcpy(&a, bytes + i * sizeof a, sizeof a);
        dst[i].codes = a.codes;
        dst[i].scale = a.scale;
        const auto codes = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst[i].codes.data()));
        dst[i].sums = sum_eight(_mm256_maddubs_epi16(_mm256_set1_epi8(1), codes));
    }
}

inline int scale(const uint8_t* x, int i) { return i < 4 ? x[i] & 63 : (x[i + 4] & 15) | ((x[i - 4] >> 6) << 4); }

inline int minimum(const uint8_t* x, int i) { return i < 4 ? x[i + 4] & 63 : (x[i + 4] >> 4) | ((x[i] >> 6) << 4); }

// Each 128-bit half follows one projection's four HIP lanes. Activation codes
// and correction sums are common to gate and up at each step.
struct Codes {
    __m256i low, high;
    int scale_lo, scale_hi, min_lo, min_hi;
};
#define STRATA_Q5K_AVX __attribute__((target("avx2,fma,f16c")))
STRATA_Q5K_AVX inline Codes unpack(const uint8_t* w, __m256i high_bits, int j) {
    const auto lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 48 + 32 * j));
    const auto hi = _mm256_srl_epi16(high_bits, _mm_cvtsi32_si128(2 * j));
    const auto one = _mm256_set1_epi8(1);
    const auto mask = _mm256_set1_epi8(15);
    return {_mm256_or_si256(_mm256_and_si256(lo, mask), _mm256_slli_epi16(_mm256_and_si256(hi, one), 4)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), mask),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 1), one), 4)),
            scale(w + 4, 2 * j),
            scale(w + 4, 2 * j + 1),
            minimum(w + 4, 2 * j),
            minimum(w + 4, 2 * j + 1)};
}

STRATA_Q5K_AVX inline __m256i scale_pair(int gate, int up) {
    return _mm256_set_m128i(_mm_set1_epi32(up), _mm_set1_epi32(gate));
}

STRATA_Q5K_AVX inline __m256i dot_pair(__m256i gate, __m256i up, __m256i x) {
    return _mm256_set_m128i(sum_eight(_mm256_maddubs_epi16(up, x)), sum_eight(_mm256_maddubs_epi16(gate, x)));
}

struct WeightPair {
    const uint8_t *gate, *up;
    __m256i gate_high, up_high;
    __m256 scale, minimum;
};
STRATA_Q5K_AVX inline WeightPair load_pair(const uint8_t* gate, const uint8_t* up) {
    int g, u;
    std::memcpy(&g, gate, sizeof g);
    std::memcpy(&u, up, sizeof u);
    const auto halves = _mm_cvtph_ps(_mm_unpacklo_epi32(_mm_cvtsi32_si128(g), _mm_cvtsi32_si128(u)));
    return {gate,
            up,
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gate + 16)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(up + 16)),
            _mm256_set_m128(_mm_shuffle_ps(halves, halves, 170), _mm_shuffle_ps(halves, halves, 0)),
            _mm256_set_m128(_mm_shuffle_ps(halves, halves, 255), _mm_shuffle_ps(halves, halves, 85))};
}

template <int Tokens>
STRATA_Q5K_AVX inline void update_pair(const WeightPair& w, int j, int block,
                                       const std::array<std::array<Activation, hidden / 32>, Tokens>& x,
                                       __m256 (&accum)[Tokens]) {
    const auto g = unpack(w.gate, w.gate_high, j), u = unpack(w.up, w.up_high, j);
    const auto s0 = scale_pair(g.scale_lo, u.scale_lo), s1 = scale_pair(g.scale_hi, u.scale_hi);
    const auto m0 = scale_pair(g.min_lo, u.min_lo), m1 = scale_pair(g.min_hi, u.min_hi);
    for (int t = 0; t < Tokens; ++t) {
        const auto& a = x[t][block * 8 + j * 2];
        const auto& b = x[t][block * 8 + j * 2 + 1];
        const auto xa = _mm256_load_si256(reinterpret_cast<const __m256i*>(a.codes.data()));
        const auto xb = _mm256_load_si256(reinterpret_cast<const __m256i*>(b.codes.data()));
        const auto d0 = _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot_pair(g.low, u.low, xa), s0));
        const auto d1 = _mm256_cvtepi32_ps(_mm256_mullo_epi32(dot_pair(g.high, u.high, xb), s1));
        const auto v0 = _mm256_cvtepi32_ps(_mm256_mullo_epi32(_mm256_broadcastsi128_si256(a.sums), m0));
        const auto v1 = _mm256_cvtepi32_ps(_mm256_mullo_epi32(_mm256_broadcastsi128_si256(b.sums), m1));
        const auto sa = _mm256_set1_ps(a.scale), sb = _mm256_set1_ps(b.scale);
        const auto dots = _mm256_fmadd_ps(sb, d1, _mm256_mul_ps(sa, d0));
        const auto mins = _mm256_fmadd_ps(sb, v1, _mm256_mul_ps(sa, v0));
        accum[t] = _mm256_add_ps(accum[t], _mm256_fmsub_ps(w.scale, dots, _mm256_mul_ps(w.minimum, mins)));
    }
}

template <int Tokens>
STRATA_Q5K_AVX inline void dot_pair_rows(const uint8_t* gate, const uint8_t* up,
                                         const std::array<std::array<Activation, hidden / 32>, Tokens>& x,
                                         float (&g)[Tokens], float (&u)[Tokens]) {
    __m256 quarter[4][Tokens];
    if constexpr (Tokens == 1) {
        __m256 accum[4][2][1]{};
        for (int k = 0; k < hidden / 256; ++k) {
            const auto w = load_pair(gate + k * weight_bytes, up + k * weight_bytes);
            for (int j = 0; j < 4; ++j)
                update_pair<1>(w, j, k, x, accum[j][k & 1]);
        }
        for (int j = 0; j < 4; ++j)
            quarter[j][0] = _mm256_add_ps(accum[j][0][0], accum[j][1][0]);
    } else {
        for (int j = 0; j < 4; ++j) {
            __m256 accum[2][Tokens]{};
            for (int k = 0; k < hidden / 256; ++k)
                update_pair<Tokens>(load_pair(gate + k * weight_bytes, up + k * weight_bytes), j, k, x, accum[k & 1]);
            for (int t = 0; t < Tokens; ++t)
                quarter[j][t] = _mm256_add_ps(accum[0][t], accum[1][t]);
        }
    }
    for (int t = 0; t < Tokens; ++t) {
        const auto s =
            _mm256_add_ps(_mm256_add_ps(quarter[0][t], quarter[2][t]), _mm256_add_ps(quarter[1][t], quarter[3][t]));
        const auto p = _mm256_add_ps(s, _mm256_permute_ps(s, _MM_SHUFFLE(3, 2, 3, 2)));
        const auto out = _mm256_add_ps(p, _mm256_permute_ps(p, _MM_SHUFFLE(1, 1, 1, 1)));
        g[t] = _mm_cvtss_f32(_mm256_castps256_ps128(out));
        u[t] = _mm_cvtss_f32(_mm256_extractf128_ps(out, 1));
    }
}
#undef STRATA_Q5K_AVX

template <int Tokens>
void rows(const NativeFmt& f, const uint8_t* blob, const void* const* input, float* const* out, int first, int last) {
    const auto* exp_table = gfx1201_exp::table();
    std::array<std::array<Activation, hidden / 32>, Tokens> x;
    for (int t = 0; t < Tokens; ++t)
        expand(input[t], x[t].data());
    for (int r = first; r < last; ++r) {
        float gate[Tokens], up[Tokens];
        dot_pair_rows<Tokens>(blob + r * f.gu_row, blob + f.up_off + r * f.gu_row, x, gate, up);
        for (int t = 0; t < Tokens; ++t)
            out[t][r] = (gate[t] / (1.0f + gfx1201_exp::exp_neg_gate(gate[t], exp_table))) * up[t];
    }
}

inline void run_rows(const NativeFmt& f, const uint8_t* blob, const void* const* input, int nt, float* const* out,
                     int first, int last) {
    while (nt > 0) {
        // Four tokens keep the gate/up accumulators in registers. Finish a tail of
        // five in one pass instead of unpacking every weight row again for one token.
        const int group = nt == 5 ? 5 : std::min(nt, 4);
        switch (group) {
        case 5:
            rows<5>(f, blob, input, out, first, last);
            break;
        case 4:
            rows<4>(f, blob, input, out, first, last);
            break;
        case 3:
            rows<3>(f, blob, input, out, first, last);
            break;
        case 2:
            rows<2>(f, blob, input, out, first, last);
            break;
        default:
            rows<1>(f, blob, input, out, first, last);
            break;
        }
        input += group;
        out += group;
        nt -= group;
    }
}
} // namespace strata::kernels::cpu::q5k_hip
