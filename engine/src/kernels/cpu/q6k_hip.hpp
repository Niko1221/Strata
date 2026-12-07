#pragma once

#include "gfx1201_exp.hpp"

#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace strata::kernels::cpu::q6k_hip {

struct ActivationBlock {
    std::array<int8_t, 32> codes;
    float scale;
    std::array<int32_t, 8> correction;
};

// Each vector contains eight consecutive lanes from the HIP warp.
// Unsigned 6-bit codes use VPMADDUBSW; subtract 32 times each 4-byte input sum for signed Q6_K.
__attribute__((target("avx2,fma"))) inline __m256i four_term_dot(__m256i weights,
                                                                 const ActivationBlock& activation) {
    const auto codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activation.codes.data()));
    const auto pairs = _mm256_maddubs_epi16(weights, codes);
    const auto dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    const auto correction = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activation.correction.data()));
    return _mm256_sub_epi32(dot, correction);
}

__attribute__((target("avx2,fma"))) inline __m256i scales4(int lo, int hi) {
    return _mm256_setr_epi32(lo, lo, lo, lo, hi, hi, hi, hi);
}

__attribute__((target("avx2,fma"))) inline float row_dot(const uint8_t* weights, const ActivationBlock* activation,
                                                         int width) {
    constexpr int weight_block_bytes = 210;
    __m256 sum[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int block = 0; block < width / 256; ++block) {
        const uint8_t* w = weights + block * weight_block_bytes;
        const auto* scales = reinterpret_cast<const int8_t*>(w + 192);
        uint16_t half;
        std::memcpy(&half, w + 208, sizeof half);
        const auto weight_scale = _mm256_set1_ps(strata::quant::fp16_to_fp32(half));
        const auto* x = activation + block * 8;
        for (int quarter = 0; quarter < 4; ++quarter) {
            const int half_block = quarter / 2;
            const int within = quarter % 2;
            const auto& a0 = x[4 * half_block + within];
            const auto& a1 = x[4 * half_block + within + 2];
            const auto low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + quarter * 32));
            auto high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 128 + 32 * half_block));
            if (within)
                high = _mm256_srli_epi16(high, 2);
            const auto q0 = _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi8(15)),
                                            _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(3)), 4));
            const auto q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(low, 4), _mm256_set1_epi8(15)),
                                            _mm256_and_si256(high, _mm256_set1_epi8(48)));
            const int at = 8 * half_block + 2 * within;
            const auto d0 =
                _mm256_cvtepi32_ps(_mm256_mullo_epi32(four_term_dot(q0, a0), scales4(scales[at], scales[at + 1])));
            const auto d1 = _mm256_cvtepi32_ps(
                _mm256_mullo_epi32(four_term_dot(q1, a1), scales4(scales[at + 4], scales[at + 5])));
            const auto first = _mm256_mul_ps(_mm256_set1_ps(a0.scale), d0);
            const auto second = _mm256_fmadd_ps(_mm256_set1_ps(a1.scale), d1, first);
            sum[quarter] = _mm256_fmadd_ps(weight_scale, second, sum[quarter]);
        }
    }
    alignas(32) float entries[16];
    _mm256_store_ps(entries, _mm256_add_ps(sum[0], sum[2]));
    _mm256_store_ps(entries + 8, _mm256_add_ps(sum[1], sum[3]));
    for (int stride = 8; stride > 0; stride /= 2)
        for (int lane = 0; lane < stride; ++lane)
            entries[lane] += entries[lane + stride];
    return entries[0];
}

// Fit in the existing per-token native Q8_K buffers, including callers using exact fmt sizes.
struct Compact {
    std::array<int8_t, 32> codes;
    float scale;
};
static_assert(sizeof(Compact) == 36);
inline bool supports_layout(const NativeFmt& f) {
    return f.n_embd == 2048 && f.n_ff == 512 && f.d_type == 14 && (f.gu_type == 13 || f.gu_type == 14) &&
           !f.had_gu && !f.had_d && !f.tail_off;
}
inline bool enabled(const NativeFmt& f) {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q6K_HIP_PARITY");
        return v && std::strcmp(v, "1") == 0 && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return on && supports_layout(f);
}
inline void pack(const float* input, void* output, int width) {
    auto dst = static_cast<uint8_t*>(output);
    for (int i = 0; i < width; i += 32) {
        const float* group = input + i;
        float max_abs = 0.0f;
        for (int j = 0; j < 32; ++j)
            max_abs = std::max(max_abs, std::fabs(group[j]));
        const float scale = std::min(max_abs / 127.0f, 65504.0f);
        // HIP rounds codes with the full scale but stores the scale in FP16.
        Compact compact;
        compact.scale = strata::quant::fp16_to_fp32(strata::quant::fp32_to_fp16(scale));
        for (int j = 0; j < 32; ++j) {
            const float code = scale == 0.0f ? 0.0f : std::round(group[j] / scale);
            compact.codes[j] = static_cast<int8_t>(std::clamp(code, -127.0f, 127.0f));
        }
        std::memcpy(dst, &compact, sizeof compact);
        dst += sizeof compact;
    }
}
__attribute__((target("avx2,fma"))) inline void expand(const void* input, ActivationBlock* x, int width) {
    auto src = static_cast<const uint8_t*>(input);
    for (int i = 0; i < width / 32; ++i) {
        Compact compact;
        std::memcpy(&compact, src + i * sizeof compact, sizeof compact);
        x[i].codes = compact.codes;
        x[i].scale = compact.scale;
        const auto codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(compact.codes.data()));
        const auto sums =
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), codes), _mm256_set1_epi16(1));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(x[i].correction.data()), _mm256_slli_epi32(sums, 5));
    }
}
template <bool Down>
inline void rows_single(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt,
                        float* const* output, int r0, int r1) {
    const auto* exp_table = Down ? nullptr : gfx1201_exp::table();
    constexpr int width = Down ? 512 : 2048;
    std::array<ActivationBlock, width / 32> x;
    for (int t = 0; t < nt; ++t) {
        expand(act[t], x.data(), width);
        for (int i = r0; i < r1; ++i) {
            if constexpr (Down)
                output[t][i] = row_dot(blob + f.down_off + i * f.d_row, x.data(), width);
            else {
                const float gate = row_dot(blob + i * f.gu_row, x.data(), width);
                const float up = row_dot(blob + f.up_off + i * f.gu_row, x.data(), width);
                output[t][i] = (gate / (1.0f + gfx1201_exp::exp_neg_gate(gate, exp_table))) * up;
            }
        }
    }
}
template <int Tokens, int Width>
__attribute__((target("avx2,fma"))) void
dot_shared(const uint8_t* weights, const std::array<std::array<ActivationBlock, Width / 32>, Tokens>& x,
           float (&result)[Tokens]) {
    // Iterate blocks in the baseline order for every lane and token. Keeping a
    // single quarter live limits register pressure with several accumulators.
    __m256 totals[4][Tokens];
    for (int quarter = 0; quarter < 4; ++quarter) {
        __m256 sum[Tokens]{};
        const int half_block = quarter / 2;
        const int within = quarter % 2;
        const int a = 4 * half_block + within;
        const int at = 8 * half_block + 2 * within;
        for (int block = 0; block < Width / 256; ++block) {
            const uint8_t* w = weights + block * 210;
            const auto* scales = reinterpret_cast<const int8_t*>(w + 192);
            uint16_t half;
            std::memcpy(&half, w + 208, sizeof half);
            const auto weight_scale = _mm256_set1_ps(strata::quant::fp16_to_fp32(half));
            const auto low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + quarter * 32));
            auto high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 128 + 32 * half_block));
            if (within)
                high = _mm256_srli_epi16(high, 2);
            const auto q0 = _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi8(15)),
                                            _mm256_slli_epi16(_mm256_and_si256(high, _mm256_set1_epi8(3)), 4));
            const auto q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(low, 4), _mm256_set1_epi8(15)),
                                            _mm256_and_si256(high, _mm256_set1_epi8(48)));
            const auto s0 = scales4(scales[at], scales[at + 1]);
            const auto s1 = scales4(scales[at + 4], scales[at + 5]);
            for (int t = 0; t < Tokens; ++t) {
                const auto& a0 = x[t][block * 8 + a];
                const auto& a1 = x[t][block * 8 + a + 2];
                const auto d0 = _mm256_cvtepi32_ps(_mm256_mullo_epi32(four_term_dot(q0, a0), s0));
                const auto d1 = _mm256_cvtepi32_ps(_mm256_mullo_epi32(four_term_dot(q1, a1), s1));
                const auto first = _mm256_mul_ps(_mm256_set1_ps(a0.scale), d0);
                const auto second = _mm256_fmadd_ps(_mm256_set1_ps(a1.scale), d1, first);
                sum[t] = _mm256_fmadd_ps(weight_scale, second, sum[t]);
            }
        }
        for (int t = 0; t < Tokens; ++t)
            totals[quarter][t] = sum[t];
    }
    for (int t = 0; t < Tokens; ++t) {
        alignas(32) float entries[16];
        _mm256_store_ps(entries, _mm256_add_ps(totals[0][t], totals[2][t]));
        _mm256_store_ps(entries + 8, _mm256_add_ps(totals[1][t], totals[3][t]));
        for (int stride = 8; stride > 0; stride /= 2)
            for (int lane = 0; lane < stride; ++lane)
                entries[lane] += entries[lane + stride];
        result[t] = entries[0];
    }
}

template <bool Down, int Tokens>
void rows_group(const NativeFmt& f, const uint8_t* blob, const void* const* act, float* const* output, int r0,
                int r1) {
    const auto* exp_table = Down ? nullptr : gfx1201_exp::table();
    constexpr int width = Down ? 512 : 2048;
    std::array<std::array<ActivationBlock, width / 32>, Tokens> x;
    for (int t = 0; t < Tokens; ++t)
        expand(act[t], x[t].data(), width);
    for (int i = r0; i < r1; ++i) {
        if constexpr (Down) {
            float result[Tokens];
            dot_shared<Tokens, width>(blob + f.down_off + i * f.d_row, x, result);
            for (int t = 0; t < Tokens; ++t)
                output[t][i] = result[t];
        } else {
            float gate[Tokens], up[Tokens];
            dot_shared<Tokens, width>(blob + i * f.gu_row, x, gate);
            dot_shared<Tokens, width>(blob + f.up_off + i * f.gu_row, x, up);
            for (int t = 0; t < Tokens; ++t)
                output[t][i] = (gate[t] / (1.0f + gfx1201_exp::exp_neg_gate(gate[t], exp_table))) * up[t];
        }
    }
}

template <bool Down>
void rows_shared(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* output,
                 int r0, int r1) {
    while (nt > 0) {
        // A group of two has too little reuse to offset the setup cost.
        const int group = nt >= 7 ? 4 : nt == 6 ? 3 : nt;
        switch (group) {
        case 5:
            rows_group<Down, 5>(f, blob, act, output, r0, r1);
            break;
        case 4:
            rows_group<Down, 4>(f, blob, act, output, r0, r1);
            break;
        case 3:
            rows_group<Down, 3>(f, blob, act, output, r0, r1);
            break;
        default:
            rows_single<Down>(f, blob, act, group, output, r0, r1);
            break;
        }
        act += group;
        output += group;
        nt -= group;
    }
}

} // namespace strata::kernels::cpu::q6k_hip
