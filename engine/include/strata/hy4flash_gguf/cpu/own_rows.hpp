// include/strata/hy4flash_gguf/cpu/own_rows.hpp - Strata's own CPU row kernels for the Hy4-Flash GGUF engine.
//
// Clean-room: written from the model's maths, FORMAT-SPEC.md (block layouts) and act_format.hpp (RULE E, the shared
// activation block).  No ggml / llama.cpp code, linked or derived.
//
// What a "row" is here: one weight row (K values in any of the 14 supported GGUF quant formats, read in place in its
// GGUF layout) times one RULE-E activation row (K/32 ActBlocks of 40 bytes, own/act_format.hpp).  The result is
// one float.  Integer sums are exact (int32) in every tier.  The float part is the same fixed sequence of IEEE-754
// binary32 operations in every tier, THE REDUCTION CONTRACT OF THE GPU DECODE KERNELS (own_decode.hpp, own/decode_mv.cu),
// so that a CPU row and a GPU row of the same expert are the same float, bit for bit (which experts run where depends on
// timing; before this contract the two arithmetics differed in the last bits and the model's logits moved with the split):
//   * 32 lane partials, each fed in increasing block order by fused multiply-adds (fmaf, one rounding each);
//   * the lane partials are added by the xor-butterfly 16, 8, 4, 2, 1 (lane i + lane i^s at each step).
// Lane and terms (da = the activation block's d, sa = its s, all float32; every other product is a plain float32 multiply):
//   Q8_0   lane = 2 (b mod 16) + part, part = which 16 of the block's 32 quants;
//          a = fma(float(isum_16), dw * da, a)
//   Q4_K   lane = 8 (sb mod 4) + 4 half + g, g = 64-value group of the superblock sb, half = which 16 of the group's 32 bytes; the lane owns
//          16 values of each of the group's sub-blocks 2g and 2g+1 (isum0, isum1 = exact dots of those 16 products); the half-0 lane
//          applies the minimum terms, the half-1 lane the same fmas with a zero minimum;
//          a = fma(isum0, (d sc_2g) da_2g, a);  a = fma(-(dmin m_2g), sa_2g, a);  a = fma(isum1, (d sc_2g+1) da_2g+1, a);  a = fma(-(dmin m_2g+1), sa_2g+1, a)
//   Q6_K   lane = 16 (sb mod 2) + 8 n + u, n = the 128-half, u = 0..7 owns values 4u..4u+3 of each of the four 32-runs p of that half;
//          per run p in order: a = fma(float(sc * isum_4), d * da, a), sc = the scale of the 16-run the lane's values lie in
//   256-elem PR #11407 formats (Q2_K, Q3_K, Q5_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS):
//          lane = 8 (sb mod 4) + ib, ib = 0..7 (32-value sub-block of superblock sb); Q5_K uses ActBlock::s for its min term
//   MXFP4 / NVFP4:
//          lane = b mod 32 (one 32-value MXFP4 block or one 64-value NVFP4 block per warp iteration; NVFP4 h = 0 then h = 1)
// So a token's row is bit for bit the same alone, in a window of any width, in any job order, on any worker, in every
// tier (scalar, AVX2, AVX-512 VNNI) of the same build, and as the GPU decode kernels' row.
//
// The activation quantiser is RULE E exactly; the vector tiers equal the scalar one bit for bit.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::hy4_flash::cpu::own_rows {

/// GGUF type ids of the weight formats the Hy4 experts use (full 23-format Q1..Q8 coverage).
inline constexpr int kTypeQ4_0 = 2, kTypeQ4_1 = 3, kTypeQ5_0 = 6, kTypeQ5_1 = 7, kTypeQ8_0 = 8, kTypeQ2_K = 10,
                     kTypeQ3_K = 11, kTypeQ4_K = 12, kTypeQ5_K = 13, kTypeQ6_K = 14, kTypeIQ2_XXS = 16,
                     kTypeIQ2_XS = 17, kTypeIQ3_XXS = 18, kTypeIQ1_S = 19, kTypeIQ4_NL = 20, kTypeIQ3_S = 21,
                     kTypeIQ2_S = 22, kTypeIQ4_XS = 23, kTypeIQ1_M = 29, kTypeMXFP4 = 39, kTypeNVFP4 = 40,
                     kTypeQ1_0 = 41, kTypeQ2_0 = 42;
/// Tokens (activation rows) one kernel call shares a weight row between; more are handled in chunks of this many.
inline constexpr int kMaxTokens = 8;

bool type_supported(int type);
/// Values per block / bytes per block / bytes of a row of `k` values (0 for an unsupported type).
int block_elems(int type);
std::size_t block_bytes(int type);
std::size_t row_bytes(int type, std::int64_t k);

enum class Tier { Scalar = 0, Avx2 = 1, Vnni = 2, Neon = 3 };

/// out[t][r] = (weight row r) . (activation row act[t]) for r in [r0, r1), t in [0, nt).  `w` is the first row of the
/// matrix, row r starts at w + r * row_bytes.  `k` is a multiple of `block_elems(type)` (256 for K-/IQ-quants, 64 for
/// NVFP4, 32 for Q8_0/MXFP4).  `act[t]` points at k/32 ActBlocks.  Any `nt` >= 1.
using DotRowsFn = void (*)(const std::uint8_t* w, std::size_t row_bytes, std::int64_t k, const void* const* act, int nt,
                           int r0, int r1, float* const* out);
/// Rule E: k floats (a multiple of 32) -> k/32 ActBlocks at `out`.
using QuantFn = void (*)(const float* x, std::int64_t k, void* out);

DotRowsFn iq2_xxs_rows_fn();
DotRowsFn iq2_xs_rows_fn();
DotRowsFn iq2_s_rows_fn();
DotRowsFn iq3_s_rows_fn();
DotRowsFn iq3_xxs_rows_fn();
DotRowsFn iq4_xs_rows_fn();
DotRowsFn q2_k_rows_fn();
DotRowsFn q3_k_rows_fn();
DotRowsFn q5_k_rows_fn();
DotRowsFn mxfp4_rows_fn();
DotRowsFn nvfp4_rows_fn();
DotRowsFn q1_0_rows_fn();
DotRowsFn q4_0_rows_fn();
DotRowsFn q4_1_rows_fn();
DotRowsFn q5_0_rows_fn();
DotRowsFn q5_1_rows_fn();
DotRowsFn iq1_s_rows_fn();
DotRowsFn iq1_m_rows_fn();
DotRowsFn q2_0_rows_fn();

struct Kernels {
    Tier tier;
    const char* name;
    QuantFn quant;
    DotRowsFn q4k, q6k, q8_0;
    DotRowsFn q2k = nullptr, q3k = nullptr, q5k = nullptr;
    DotRowsFn iq2_xxs = nullptr, iq2_xs = nullptr, iq2_s = nullptr, iq3_xxs = nullptr, iq3_s = nullptr, iq4_xs = nullptr;
    DotRowsFn mxfp4 = nullptr, nvfp4 = nullptr;
    DotRowsFn q1_0 = nullptr;

    /// Direct lookup of this tier's row-dot kernel for `type`, or nullptr if `type` is unsupported.
    DotRowsFn for_type_tier(int type) const noexcept {
        switch (type) {
            case kTypeQ8_0:    return q8_0;
            case kTypeQ2_K:    return q2k;
            case kTypeQ3_K:    return q3k;
            case kTypeQ4_K:    return q4k;
            case kTypeQ5_K:    return q5k;
            case kTypeQ6_K:    return q6k;
            case kTypeIQ2_XXS: return iq2_xxs;
            case kTypeIQ2_XS:  return iq2_xs;
            case kTypeIQ2_S:   return iq2_s;
            case kTypeIQ3_XXS: return iq3_xxs;
            case kTypeIQ3_S:   return iq3_s;
            case kTypeIQ4_XS:  return iq4_xs;
            case kTypeMXFP4:   return mxfp4;
            case kTypeNVFP4:   return nvfp4;
            case kTypeQ1_0:    return q1_0 ? q1_0 : q1_0_rows_fn();
            case kTypeQ4_0:    return q4_0_rows_fn();
            case kTypeQ4_1:    return q4_1_rows_fn();
            case kTypeQ5_0:    return q5_0_rows_fn();
            case kTypeQ5_1:    return q5_1_rows_fn();
            case kTypeIQ1_S:   return iq1_s_rows_fn();
            case kTypeIQ1_M:   return iq1_m_rows_fn();
            case kTypeQ2_0:    return q2_0_rows_fn();
            default:           return nullptr;
        }
    }

    /// Runtime dispatch: Q4_K, Q6_K, Q8_0, Q3_K, IQ2_XXS and IQ3_XXS always use this tier; the 8 extended formats
    /// (Q2_K, Q5_K, IQ2_XS, IQ2_S, IQ3_S, IQ4_XS, MXFP4, NVFP4) use this tier by default unless
    /// STRATA_HY4_FLASH_CPU_IQ_SIMD=0 (scalar fallback); IQ4_NL uses the scalar fallback.
    DotRowsFn for_type(int type) const noexcept;
};

/// Whether x86 SIMD kernels for extended quant formats are enabled (default ON; set `STRATA_HY4_FLASH_CPU_IQ_SIMD=0` to disable).
bool iq_simd_enabled() noexcept;

/// Whether this CPU (and OS) can run the tier and this build contains it.
bool available(Tier tier);
/// The exact tier; throws std::runtime_error when it is not available.
const Kernels& kernels(Tier tier);
/// The fastest available tier, or the one STRATA_HY4_FLASH_CPU_TIER names (scalar | avx2 | vnni) when it is available.
const Kernels& best();

/// Read-only accessors to the canonical GGUF quant codebooks defined once in own_rows.cpp.
namespace tables {
const std::uint64_t* iq2xxs_grid() noexcept;
const std::uint64_t* iq2xs_grid() noexcept;
const std::uint64_t* iq2s_grid() noexcept;
const std::uint32_t* iq3xxs_grid() noexcept;
const std::uint32_t* iq3s_grid() noexcept;
const std::uint8_t* ksigns_iq2xs() noexcept;
const std::int8_t* kvalues_iq4nl() noexcept;
const std::int8_t* kvalues_fp4() noexcept;
}  // namespace tables

/// binary16 -> binary32, exact (subnormals included).
float half_to_float(std::uint16_t h);

// Tier entry points (own_rows.cpp, own_rows_avx2.cpp, own_rows_vnni.cpp); tests may call them directly.
const Kernels& scalar_kernels();
#if defined(STRATA_OWN_ROWS_X86)   // set by cmake/hy4_flash_gguf.cmake for x86-64 builds
const Kernels& avx2_kernels();
const Kernels& vnni_kernels();
#endif
#if defined(STRATA_OWN_ROWS_ARM64)   // set by cmake/hy4_flash_gguf.cmake for aarch64 builds
const Kernels& neon_kernels();
#endif

}  // namespace strata::hy4_flash::cpu::own_rows
