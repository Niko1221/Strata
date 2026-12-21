// src/program/dynamic_prefill_chunk.hpp - STRATA_DYNAMIC_PREFILL_CHUNK (opt-in, default off).
// Header-only rule helper: when enabled on single-GPU serve+batch without expert loan, prefill
// scratch may be upgraded from <4096 to 4096 when >=4 GiB free VRAM remains. Decode-active reads
// step back to base_chunk to protect active decode TPOT, while lm_eligible reads return 0 so
// force_chunk_ never disables run_layer_major().
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::program::dynamic_prefill_chunk {

/// Opt-in env parser (default off): returns true only when set to "1".
inline bool parse_enabled(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool enabled() noexcept {
    static const bool on = parse_enabled(std::getenv("STRATA_DYNAMIC_PREFILL_CHUNK"));
    return on;
}

/// Returns a one-shot force_chunk override (>0) only when decode is active and lm_run is not eligible.
/// Returning 0 lets Prefill::run() use the upgraded 4096 scratch and preserves run_layer_major().
inline int64_t resolve_chunk(bool dyn_on, int64_t base_chunk, int64_t init_chunk,
                             bool dec_active, bool lm_eligible, int64_t prompt_tokens) noexcept {
    if (!dyn_on || base_chunk <= 0 || init_chunk <= base_chunk || prompt_tokens <= 0) return 0;
    if (lm_eligible) return 0;
    if (dec_active) return base_chunk;
    return 0;
}

}  // namespace strata::program::dynamic_prefill_chunk
