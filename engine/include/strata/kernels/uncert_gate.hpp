// include/strata/kernels/uncert_gate.hpp - On-GPU 12-byte/tok uncertainty gate ABI & pure helpers.
//
// Shared between CUDA kernels (verify_kernels.cu), Verifier (verify.cpp), CLI/serve (generate.cpp),
// and CPU-only unit tests (no CUDA headers required).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

/// Top-K vocabulary logits tracked exactly per token row for H_vocab_top32 and margin_z1_z2.
inline constexpr int kUncertTopK = 32;
/// Cooperative blocks per token row in vocab_uncertainty_rows (32 * 256 = 8192 threads/row).
inline constexpr int kUncertBlocks = 32;
/// Threads per block (8 warps of 32 lanes).
inline constexpr int kUncertThreads = 256;
/// Exact per-token pinned D2H footprint: 3 x float32 = 12 bytes/tok (<= 84 bytes for dflash2 T <= 7).
inline constexpr int kUncertFloatsPerTok = 3;

struct UncertRow {
    float h_vocab_top32 = 0.0f;        ///< Renormalized Shannon entropy (nats) over exact top-32 vocab logits, [0, ln 32].
    float margin_z1_z2 = 0.0f;         ///< Exact top-1 minus top-2 logit margin z_(1) - z_(2) >= 0 (0.0 on ties).
    float mean_h_router_late = 0.0f;   ///< Mean full-router Shannon entropy (nats) across late MoE layers.
};
static_assert(sizeof(UncertRow) == kUncertFloatsPerTok * sizeof(float), "UncertRow must be exactly 12 bytes");
static_assert(sizeof(UncertRow) == 12, "On-GPU uncertainty telemetry must be exactly 12 bytes/tok");

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_UNCERT_HD __host__ __device__
#else
#define STRATA_UNCERT_HD
#endif

/// Bit-level IEEE-754 predicates (safe even under --use_fast_math).
STRATA_UNCERT_HD inline constexpr bool uncert_is_nan_bits(uint32_t u) { return (u & 0x7fffffffu) > 0x7f800000u; }
STRATA_UNCERT_HD inline constexpr bool uncert_is_pos_inf_bits(uint32_t u) { return u == 0x7f800000u; }
STRATA_UNCERT_HD inline constexpr bool uncert_is_neg_inf_bits(uint32_t u) { return u == 0xff800000u; }
STRATA_UNCERT_HD inline constexpr bool uncert_is_finite_bits(uint32_t u) { return (u & 0x7f800000u) != 0x7f800000u; }

#undef STRATA_UNCERT_HD

/// Parse late MoE layer range [lo, hi) from STRATA_UNCERT_ROUTER_LAYERS ("lo-hi", half-open).
/// Default when env is null/empty/invalid: final quarter of trunk layers [3*n_layers/4, n_layers)
/// (for Qwen4-35B-A3B's 40 layers: [30, 40), i.e., layers 30..39 = 10 late MoE layers).
inline void parse_uncert_router_layers(const char* env, int n_layers, int& lo, int& hi) {
    if (n_layers <= 0) {
        lo = 0;
        hi = 0;
        return;
    }
    const int def_lo = (3 * n_layers) / 4;
    const int def_hi = n_layers;
    lo = def_lo;
    hi = def_hi;
    if (env == nullptr || env[0] == '\0') return;
    char* dash = nullptr;
    const long a = std::strtol(env, &dash, 10);
    if (dash == env || *dash != '-') return;
    char* endp = nullptr;
    const long b = std::strtol(dash + 1, &endp, 10);
    if (endp == dash + 1 || *endp != '\0') return;
    if (a < 0 || b > (long) n_layers || a >= b) return;
    lo = (int) a;
    hi = (int) b;
}

/// Exact mapping from speculative verification window [0, T) and accepted draft count `a`
/// (number of matched drafts in [0, T-1]; `a + 1` committed rows including bonus/correction token)
/// to emitted telemetry row indices [emit_begin, emit_end).
/// Mirrors generate.cpp's emit loop:
///   - Normal decode (`merged == false`): emits rows 0..a (a accepted drafts + 1 bonus/correction token);
///     rejected draft rows (a+1..T-1) are strictly discarded.
///   - Merged prompt-tail window (`merged == true`): rows 0..T-2 are prompt tokens, row T-1 produces
///     the first generated token, so only row `a` (= T-1) is emitted.
///   - `remaining_cap`: max tokens still allowed before max_new / hold / EOS truncation.
inline void uncert_accept_slice(int T, int accepted, bool merged, int remaining_cap,
                                int& emit_begin, int& emit_end) {
    if (T <= 0 || remaining_cap <= 0) {
        emit_begin = 0;
        emit_end = 0;
        return;
    }
    int a = accepted;
    if (a < 0) a = 0;
    if (a >= T) a = T - 1;
    emit_begin = merged ? a : 0;
    int end_excl = a + 1;
    if (end_excl - emit_begin > remaining_cap) end_excl = emit_begin + remaining_cap;
    emit_end = end_excl > emit_begin ? end_excl : emit_begin;
}

/// Resolve whether the uncertainty gate is enabled from an explicit CLI override
/// (-1 = unset, 0 = forced off, 1 = forced on) and STRATA_UNCERT_GATE / STRATA_UNCERT_FILE env vars.
inline bool uncert_gate_resolve_enabled(int cli_override, const char* env_gate, const char* env_file) {
    if (cli_override >= 0) return cli_override != 0;
    if (env_gate != nullptr && env_gate[0] != '\0') return std::atoi(env_gate) != 0;
    return env_file != nullptr && env_file[0] != '\0';
}

/// True when NativeHead should allocate the optional bitplane LM-head buffer (+277.6 MiB on Q6_K).
/// Skipped when the uncertainty gate is active because Verifier disables vhead_bitplane_argmax
/// (`!uncert_on_`) so full head_logits_ remain materialized inside the captured window graph.
inline bool uncert_should_alloc_bitplane(bool bitplane_enabled, bool uncert_on) {
    return bitplane_enabled && !uncert_on;
}

}  // namespace strata::kernels

namespace strata::core {
/// Defined in core/verify.cpp (same strata_engine library as native_head.cpp).
bool verify_uncert_gate_on();
}  // namespace strata::core
