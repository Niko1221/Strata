// include/strata/program/resident_arena_release.hpp - B12 host expert-arena release guard (header-only, CPU).
//
// Once 100% of experts are GPU-resident, B12 releases the redundant 11-20 GiB pinned host RAM arena
// and binds a lazy mapped FileExpertSource fallback (STRATA_KEEP_RESIDENT_ARENA=1 opts out).
// When the prompt path borrows expert-cache slots (`any_loan`), those borrowed experts are streamed
// from host on every prompt chunk and refilled into VRAM at the end of every prompt; dropping the
// pinned arena there routes streaming through CPU staging and serializes refill over pageable buffers.
// Keep the pinned arena whenever `any_loan` is true, mirroring #12598's non-lending guard for E7 prefill yield.
#pragma once

#include <cstdint>

namespace strata::program::resident_arena {

struct ReleaseInput {
    const char* keep_env = nullptr;   ///< STRATA_KEEP_RESIDENT_ARENA (non-empty, non-"0" keeps the arena)
    bool src_is_arena = false;        ///< srcp == &arena_src
    int64_t resident = 0;             ///< total GPU-resident expert slots across all stages
    int64_t total_experts = 0;        ///< g.n_layers * g.n_expert
    bool shared_arena = false;        ///< !o.shared_expert_arena.empty()
    bool peer_active = false;         ///< peer.valid()
    int remote_count = 0;             ///< drive.d.remote_count
    bool fs_ahead = false;            ///< Foresight lookahead active
    bool la_stats = false;            ///< lookahead stats active
    bool any_loan = false;            ///< prompt path borrows expert-cache slots
};

inline bool keep_requested(const char* env) noexcept {
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

inline bool should_release(const ReleaseInput& in) noexcept {
    if (keep_requested(in.keep_env)) return false;
    if (!in.src_is_arena) return false;
    if (in.total_experts <= 0 || in.resident != in.total_experts) return false;
    if (in.shared_arena || in.peer_active || in.remote_count != 0) return false;
    if (in.fs_ahead || in.la_stats) return false;
    if (in.any_loan) return false;
    return true;
}

}  // namespace strata::program::resident_arena
