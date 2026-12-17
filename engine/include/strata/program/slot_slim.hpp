// include/strata/program/slot_slim.hpp - opt-in slim batch slot sessions (header-only, CPU).
//
// STRATA_SLOT_SLIM=1 (opt-in; unset or 0: legacy full SessionState per slot): batch slot sessions (`bslot_ss`)
// never run single-token decode (`session_token` / `session_replay`), so they never touch their own single-token
// scratch arenas (`gdn_buffers`, `qsa_buffers`, `moe_buffers`, `block_buffers`), and their RoPE `cos_tab`/`sin_tab`
// is an identical read-only copy of the stage's main session table (`qsa_state_init` already supports `share_rope`).
//
// Skipping those scratch arenas and borrowing the main session's RoPE table is 0-ULP bit-exact and reclaims
// ~10.5 MiB/slot at 8K, ~16.5 MiB/slot at 32K, ~24.8 MiB/slot at 64K, and ~41.0 MiB/slot at 128K on q4_lite
// (~336 MiB to ~1.31 GiB at --batch 32).
#pragma once

#include <cstdint>

namespace strata::program {

/// Parse STRATA_SLOT_SLIM (strictly opt-in: only non-empty, non-"0" values enable it).
inline bool slot_slim_enabled(const char* env) {
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

/// Exact RoPE cos+sin bytes saved per batch slot when borrowing the main session's table.
inline uint64_t slot_slim_rope_bytes(int64_t max_cells, int64_t n_rot) {
    if (max_cells <= 0 || n_rot <= 0) return 0;
    return (uint64_t) max_cells * (uint64_t) (n_rot / 2) * sizeof(float) * 2;
}

/// Calibrated R9700 (32 GiB gfx1201) post-expert VRAM constants (Lever 2 + Lever 4):
/// - Lever 2 shrunk each cloned DFlash2 slot drafter from 139 MiB -> 17 MiB (budget 24 MiB/slot with safety margin).
/// - Live R9700 measurements show total post-expert-cache allocations beyond owned prefill buffers (`pf_own`) are
///   ~410-520 MiB (verifier 292 MiB + draft head 232 MiB + HIP graphs); reserving 1280 MiB beyond `pf_own + res_b`
///   keeps >750 MiB extra safety cushion while reclaiming ~3.0 GiB of stale over-reservation (was 3328 MiB + 144 MiB/slot).
inline constexpr uint64_t kR9700HeadroomBytes = 1280ULL << 20;
inline constexpr uint64_t kR9700Df2SlotBytes  = 24ULL << 20;

/// Compute the maximum resident batch slots on R9700 while preserving 100% VRAM-resident experts.
inline int r9700_batch_admission_slots(uint64_t free_bytes, uint64_t exp_bytes, uint64_t pf_own_bytes,
                                       uint64_t reserve_bytes, uint64_t slot_session_bytes,
                                       bool batch_df2_wanted, int requested_slots) {
    if (requested_slots <= 2) return requested_slots;
    const uint64_t keep_free = exp_bytes + pf_own_bytes + reserve_bytes + kR9700HeadroomBytes;
    const uint64_t per_slot = slot_session_bytes + (batch_df2_wanted ? kR9700Df2SlotBytes : 0ULL);
    if (per_slot == 0) return requested_slots;
    if (free_bytes <= keep_free) return 2;
    const uint64_t avail = free_bytes - keep_free;
    const int max_resident = (int) (avail / per_slot);
    if (max_resident < 2) return 2;
    return max_resident < requested_slots ? max_resident : requested_slots;
}

/// Auto-size R9700's SharedKvArena (in cells, 4096-cell aligned) to maximize all-VRAM KV depth
/// while guaranteeing 100% VRAM-resident experts + owned prefill (no cache loan) + slim batch slots + headroom.
inline int64_t r9700_shared_kv_auto_cells(uint64_t free_bytes, uint64_t exp_bytes, uint64_t pf_own_bytes,
                                          uint64_t reserve_bytes, uint64_t non_kv_sessions_bytes,
                                          uint64_t bytes_per_cell, int64_t max_context, int batch_slots) {
    if (bytes_per_cell == 0 || max_context <= 0 || batch_slots < 2) return max_context;
    // Extra 1536 MiB buffer beyond kR9700HeadroomBytes keeps ~2.0+ GiB free after owned 4K prefill buffers so
    // R9700 stays in no-borrow mode (~7.9K prefill) without ever crowding HIP graphs or expert cache.
    const uint64_t fixed_need = exp_bytes + pf_own_bytes + reserve_bytes + kR9700HeadroomBytes +
                                (1536ULL << 20) + non_kv_sessions_bytes;
    const int64_t ceiling = (int64_t) (batch_slots + 1) * max_context;
    if (free_bytes <= fixed_need) return max_context;
    const uint64_t kv_budget = free_bytes - fixed_need;
    int64_t cells = (int64_t) (kv_budget / bytes_per_cell);
    cells = (cells / 4096) * 4096;
    if (cells < max_context) return max_context;
    if (cells > ceiling) return ceiling;
    return cells;
}

}  // namespace strata::program
