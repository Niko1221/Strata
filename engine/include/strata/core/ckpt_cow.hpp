// include/strata/core/ckpt_cow.hpp - opt-in 0-ULP Copy-on-Write shared ConversationCheckpoint payloads.
//
// STRATA_CKPT_COW=1 (opt-in; unset, empty, "0", or anything other than exact "1" -> false, 100% byte-identical legacy):
//   In --serve --batch N with shared prefixes (--prompt-cache K), batch slot admission previously deep-copied
//   every prefix ConversationCheckpoint (~118 MiB x 5-6 checkpoints = ~650 MiB/slot) by value into each slot's
//   `sl.checks` (~20.8 GiB single-threaded CPU memcpy at B=32, costing ~1.73 s and ~20 GiB extra host RAM).
//   When enabled (non-Metal, non-SYCL), finished checkpoints are moved (0 bytes copied) into an immutable
//   `std::shared_ptr<const CheckpointSharedPayload>` after `conversation_checkpoint_join`, so all slots and
//   parked snapshots share the exact same read-only bytes in O(1) (~5 ns, 0 bytes allocated/copied).
//   Any reuse of a ConversationCheckpoint for a new write resets `shared_payload` first, preserving strict
//   immutability and 0-ULP numerical identity.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

namespace strata::core {

/// Strict opt-in parser for STRATA_CKPT_COW: only exact "1" enables; everything else -> false.
inline bool ckpt_cow_parse(const char* env) {
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

/// Process-wide STRATA_CKPT_COW toggle (strictly default OFF; disabled on Metal/SYCL).
inline bool ckpt_cow_enabled() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL) || defined(SYCL_LANGUAGE_VERSION)
    return false;
#else
    static const bool on = ckpt_cow_parse(std::getenv("STRATA_CKPT_COW"));
    return on;
#endif
}

/// Immutable ref-counted backing for ConversationCheckpoint's large byte vectors (~118 MiB each).
struct CheckpointSharedPayload {
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;

    size_t bytes() const {
        return gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity();
    }
};

template <class Checkpoint>
inline const std::vector<uint8_t>& ckpt_gdn(const Checkpoint& c) {
    return c.shared_payload ? c.shared_payload->gdn : c.gdn;
}

template <class Checkpoint>
inline const std::vector<uint8_t>& ckpt_ple(const Checkpoint& c) {
    return c.shared_payload ? c.shared_payload->ple : c.ple;
}

template <class Checkpoint>
inline const std::vector<uint8_t>& ckpt_tails(const Checkpoint& c) {
    return c.shared_payload ? c.shared_payload->tails : c.tails;
}

template <class Checkpoint>
inline const std::vector<uint8_t>& ckpt_dead(const Checkpoint& c) {
    return c.shared_payload ? c.shared_payload->dead : c.dead;
}

template <class Checkpoint>
inline const std::vector<uint8_t>& ckpt_block_pos(const Checkpoint& c) {
    return c.shared_payload ? c.shared_payload->block_pos : c.block_pos;
}

template <class Checkpoint>
inline bool ckpt_is_shared(const Checkpoint& c) {
    return c.shared_payload != nullptr;
}

/// Move a finished checkpoint's local byte vectors (0 bytes copied) into an immutable shared payload.
/// Caller MUST have joined any in-flight async D2H copy (`conversation_checkpoint_join`) beforehand.
template <class Checkpoint>
inline void ckpt_freeze_shared(Checkpoint& c) {
    if (!c.shared_payload &&
        (!c.gdn.empty() || !c.ple.empty() || !c.tails.empty() || !c.dead.empty() || !c.block_pos.empty())) {
        auto p = std::make_shared<CheckpointSharedPayload>();
        p->gdn = std::move(c.gdn);
        p->ple = std::move(c.ple);
        p->tails = std::move(c.tails);
        p->dead = std::move(c.dead);
        p->block_pos = std::move(c.block_pos);
        c.gdn.clear();
        c.ple.clear();
        c.tails.clear();
        c.dead.clear();
        c.block_pos.clear();
        c.shared_payload = std::move(p);
    }
    for (auto& part : c.stage_parts) ckpt_freeze_shared(part);
}

/// Drop any shared payload reference before overwriting a checkpoint's local vectors.
template <class Checkpoint>
inline void ckpt_reset_shared(Checkpoint& c) {
    c.shared_payload.reset();
    for (auto& part : c.stage_parts) ckpt_reset_shared(part);
}

}  // namespace strata::core
