// q4_tier_reset: serving answers repeat without giving up the adaptive tier.
//
// The adaptive tier changes the VRAM residency (and the fetch admissions change it too), so every
// request after the first runs its tokens on a different set of experts than the first one did and
// the greedy text drifts.  Taking the residency table the first request saw as a snapshot and
// putting it back before a new request starts (resume == 0) makes every request repeat the first
// one's answer at the adaptive tier's speed.
#pragma once

#include <cstddef>
#include <cstdint>
#ifdef STRATA_Q4_LITE
#include <cstdlib>
#endif
#include <vector>
#include <unordered_map>
#include <utility>

namespace strata::core {

// A successful reset must restore the RAM complement as well as the GPU
// table. A slot holds one expert. Its RAM mirror, if any, stays with the slot.
struct ResidentResetSwap {
    int32_t layer, incoming, outgoing;
    int32_t dst, from;  // from < 0 when incoming currently lives only in RAM
};

// Express the reset as same-layer swaps. A desired expert may already be in
// another slot. Track its new location as swaps resolve chains and cycles.
// Decline incomplete RAM coverage and non-permutations before moving any bytes.
template<class InRam>
inline bool resident_reset_plan(const std::vector<int32_t>& current, const std::vector<int32_t>& snap,
                                int64_t n_expert, int64_t slots, InRam in_ram, std::vector<ResidentResetSwap>& swaps) {
    swaps.clear();
    if (current.size() != snap.size() || n_expert <= 0 || slots <= 0 ||
        current.size() > INT32_MAX || uint64_t(slots) > current.size() || current.size() % size_t(n_expert)) return false;
    std::vector<int32_t> owner(size_t(slots), -1);
    for (size_t i = 0; i < current.size(); ++i) {
        const int32_t slot = current[i];
        if (slot >= slots || snap[i] >= slots) return false;
        if (slot < 0) {
            if (!in_ram(int32_t(i / n_expert), int32_t(i % n_expert))) return false;
        } else {
            if (owner[slot] >= 0) return false;
            owner[slot] = int32_t(i);
        }
    }
    auto live = current;
    std::vector<ResidentResetSwap> plan;
    for (size_t i = 0; i < snap.size(); ++i) {
        const int32_t dst = snap[i], from = live[i];
        if (dst < 0 || from == dst) continue;
        const int32_t out = owner[dst];
        if (out < 0 || size_t(out) / n_expert != i / n_expert) return false;
        plan.push_back({int32_t(i / n_expert), int32_t(i % n_expert), int32_t(out % n_expert), dst, from});
        if (from >= 0) owner[from] = out;
        owner[dst] = int32_t(i);
        live[out] = from;
        live[i] = dst;
    }
    if (live != snap) return false;
    swaps.swap(plan);
    return true;
}

// RAM completeness is about weights, not the number of registered host bytes.
inline bool resident_reset_complete(const std::vector<int32_t>& gpu, const std::vector<uint8_t>& ram) {
    if (gpu.size() != ram.size() || gpu.empty()) return false;
    for (size_t i = 0; i < gpu.size(); ++i)
        if (gpu[i] < 0 && !ram[i]) return false;
    return true;
}

// The exchange path keeps the mirror status of each GPU slot. Validate that
// the resulting RAM membership is the saved membership before any transfer.
inline bool resident_reset_matches_ram(const std::vector<ResidentResetSwap>& moves,
                                       std::vector<uint8_t> current, const std::vector<uint8_t>& snapshot,
                                       int64_t n_expert) {
    if (n_expert <= 0 || current.size() != snapshot.size()) return false;
    for (const auto& m : moves) {
        const size_t base = size_t(m.layer) * size_t(n_expert);
        std::swap(current[base + m.incoming], current[base + m.outgoing]);
    }
    return current == snapshot;
}

// Restore the exact RAM offsets for a partially covered, non-rotating copy.
// Move already-resident weights first, then read only missing target weights.
// Every move stays within a layer (identical blob size). No read is needed for
// a cyclic permutation of resident slots.
struct ResidentRamMove {
    int32_t layer, incoming, outgoing;
    bool from_ram;
};
inline constexpr uint64_t kResetNoRam = UINT64_MAX;
inline bool resident_ram_reset_plan(const std::vector<uint64_t>& current,
                                    const std::vector<uint64_t>& snapshot, int64_t n_expert,
                                    std::vector<ResidentRamMove>& moves) {
    moves.clear();
    if (n_expert <= 0 || current.empty() || current.size() != snapshot.size() ||
        current.size() > INT32_MAX || current.size() % size_t(n_expert)) return false;
    if (current == snapshot) return true;
    std::unordered_map<uint64_t, size_t> owner;
    owner.reserve(current.size());
    size_t targets = 0;
    for (size_t i = 0; i < current.size(); ++i)
        if (current[i] != kResetNoRam && !owner.emplace(current[i], i).second) return false;
    for (size_t i = 0; i < snapshot.size(); ++i) {
        if (snapshot[i] == kResetNoRam) continue;
        ++targets;
        const auto it = owner.find(snapshot[i]);
        if (it == owner.end() || it->second / n_expert != i / n_expert) return false;
    }
    if (targets != owner.size()) return false;
    auto live = current;
    std::vector<ResidentRamMove> plan;
    for (bool from_ram : {true, false}) {
        for (size_t i = 0; i < live.size(); ++i) {
            if (snapshot[i] == kResetNoRam || live[i] == snapshot[i] ||
                (live[i] != kResetNoRam) != from_ram) continue;
            const size_t out = owner.at(snapshot[i]);
            // During the second pass all resident targets have already landed.
            if (snapshot[out] == live[out]) return false;
            plan.push_back({int32_t(i / n_expert), int32_t(i % n_expert), int32_t(out % n_expert), from_ram});
            if (from_ram) owner[live[i]] = out;
            owner[snapshot[i]] = i;
            std::swap(live[i], live[out]);
        }
    }
    if (live != snapshot) return false;
    moves.swap(plan);
    return true;
}

// The caller quiesces adaptive work and validates the slots before starting.
// Use a single existing exchange buffer. Only the expert without a mirror
// needs to come back to RAM. Two GPU-only experts need one on-device copy.
template<class Source, class Download, class Upload, class DeviceCopy, class Finish>
inline bool resident_reset_swap(const ResidentResetSwap& s, Source& src,
                                Download download, Upload upload, DeviceCopy copy, Finish finish) {
    const auto* in = src.resident_blob(s.layer, s.incoming);
    const auto* out = src.resident_blob(s.layer, s.outgoing);
    if (!in && s.from < 0) return false;
    auto* tmp = src.exchange_buffer(0, s.layer);
    if ((!in || !out) && (!tmp || !download(out ? s.from : s.dst, tmp))) return false;
    if (!in && !out) {
        if (!copy(s.dst, s.from)) return false;
    } else if (!upload(s.dst, in ? in : tmp)) {
        return false;
    }
    if (s.from >= 0 && !upload(s.from, out ? out : tmp)) return false;
    // Queued transfers must finish before the exchange buffer or an input
    // RAM slot is reused. Blocking callers can supply a no-op fence.
    if (!finish()) return false;
    if (bool(in) == bool(out)) return true;
    const int32_t give = in ? s.incoming : s.outgoing;
    const int32_t take = in ? s.outgoing : s.incoming;
    return src.stage_exchange(s.layer, give, take, 0) && src.commit_exchanges() == 1;
}

struct TierResetFill {
    int32_t slot;    ///< the snapshot slot to refill
    int32_t layer;   ///< the snapshot's (layer, expert) that lived in that slot
    int32_t expert;
};

#ifdef STRATA_Q4_LITE
/// Whether a new request starts with the reset.  `reset` is STRATA_Q4_TIER_RESET: a value decides, 0 is
/// off.  Unset or empty, the reset follows `spec_fixed` (STRATA_SPEC_FIXED), the setting of someone who asks
/// for answers that repeat (the repeatable modes set it).  Everyone else keeps the shorter prompt time;
/// equal greedy requests can then differ, as they did before the reset existed.
inline bool tier_reset_wanted(const char* reset, const char* spec_fixed) {
    if (reset != nullptr && reset[0] != '\0') return std::atoi(reset) != 0;
    return spec_fixed != nullptr && spec_fixed[0] == '1';   // as spec/draft_policy.cpp reads it
}
#endif

/// The slots that must be refilled with the snapshot's expert: every (layer, expert) that was
/// resident in `snap` and is now away from its snapshot slot (evicted, swapped for another expert,
/// or its slot taken).  False when the current table already equals the snapshot: nothing to do.
/// The table itself is the snapshot's: the caller adopts `snap` after the fills.
inline bool tier_reset_plan(const std::vector<int32_t>& cur, const std::vector<int32_t>& snap,
                            int64_t n_expert, std::vector<TierResetFill>& fills) {
    fills.clear();
    if (cur.size() != snap.size() || snap.empty() || n_expert <= 0) return false;
    for (size_t i = 0; i < snap.size(); ++i) {
        if (snap[i] < 0 || cur[i] == snap[i]) continue;
        fills.push_back(TierResetFill{snap[i], (int32_t) (i / (size_t) n_expert), (int32_t) (i % (size_t) n_expert)});
    }
    return !fills.empty();
}

enum class TierResetResult { complete, rolled_back, unrecoverable };

/// A failed blocking copy may already have modified its destination. Recover every
/// attempted slot still named by the current map, including the failing slot.
/// Look up previous owners only on failure. No extra storage or copies on success.
template<class Copy>
inline TierResetResult tier_reset_refill(const std::vector<TierResetFill>& fills,
                                         const std::vector<int32_t>& current, int64_t n_expert, Copy copy) {
    for (size_t i = 0; i < fills.size(); ++i) {
        if (copy(fills[i])) continue;
        for (size_t j = 0; j <= i; ++j) {
            const int32_t slot = fills[j].slot;
            for (size_t id = 0; id < current.size(); ++id) {
                if (current[id] != slot) continue;
                const TierResetFill old{slot, (int32_t) (id / n_expert), (int32_t) (id % n_expert)};
                if (!copy(old)) return TierResetResult::unrecoverable;
                break;
            }
        }
        return TierResetResult::rolled_back;
    }
    return TierResetResult::complete;
}

}  // namespace strata::core
