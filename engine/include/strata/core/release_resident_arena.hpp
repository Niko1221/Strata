// include/strata/core/release_resident_arena.hpp - opt-in STRATA_RELEASE_RESIDENT_ARENA policy and fail-safe release sequence.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace strata::core {

inline bool parse_release_resident_arena_flag(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool release_resident_arena_enabled() noexcept {
    return parse_release_resident_arena_flag(std::getenv("STRATA_RELEASE_RESIDENT_ARENA"));
}

/// Pure guard deciding whether the anonymous host PinnedArena may be unmapped safely.
/// Requires opt-in flag, ArenaExpertSource backing, 100% of routed experts resident in GPU VRAM,
/// and zero possibility of future expert eviction/borrowing or CPU-share reads from the arena.
inline bool can_release_resident_arena(bool flag_on, bool is_arena_src,
                                       int64_t resident_experts, int64_t total_experts,
                                       bool can_evict_or_read_host) noexcept {
    return flag_on && is_arena_src && total_experts > 0 &&
           resident_experts == total_experts && !can_evict_or_read_host;
}

/// Mutable PinnedArena bookkeeping operated on by release_pinned_arena_ops().
struct ArenaReleaseState {
    void* base = nullptr;
    void* mapping_base = nullptr;
    uint64_t mapping_bytes = 0;
    uint64_t capacity = 0;
    uint64_t locked_bytes = 0;
    uint64_t registered_bytes = 0;
    uint64_t slice_bytes = 0;
    int registered_slices = 0;
    bool pinned_by_cuda = false;
    bool by_need = false;
    std::vector<std::pair<uint64_t, uint64_t>>* pin_ranges = nullptr;
    std::vector<std::pair<uint64_t, uint64_t>>* locked_ranges = nullptr;
    std::vector<uint64_t>* slice_starts = nullptr;
};

/// Fail-safe release sequence shared by PinnedArena::release_all() and host unit tests.
/// Drains device work before unregistering or freeing any CUDA-registered/pinned host range.
/// On any sync, cudaFreeHost, or pin_unregister failure, clears the last device error, removes only
/// the entries that were successfully unregistered (both via erase_reg_starts and from pin_ranges /
/// slice_starts), and returns false (freed_out = 0) without unlocking or unmapping the backing arena.
template <class Ops>
bool release_pinned_arena_ops(ArenaReleaseState& s, Ops&& ops, uint64_t& freed_out) {
    freed_out = 0;
    if (s.base == nullptr) return false;
    const uint64_t freed = s.mapping_bytes ? s.mapping_bytes : s.capacity;
    auto* bytes = static_cast<uint8_t*>(s.base);
    const bool has_pin_ranges = s.pin_ranges != nullptr && !s.pin_ranges->empty();
    const bool has_slice_starts = s.slice_starts != nullptr && !s.slice_starts->empty();
    const bool has_cuda_reg = s.pinned_by_cuda ||
                              (s.by_need && has_pin_ranges) ||
                              (!s.by_need && (s.slice_bytes ? has_slice_starts : s.registered_bytes > 0));
    if (has_cuda_reg && !ops.sync_device()) {
        ops.clear_last_error();
        return false;
    }
    auto unregister_all = [&](auto& vec, auto offset_of) {
        std::vector<void*> ok;
        ok.reserve(vec.size());
        size_t i = 0;
        bool failed = false;
        for (; i < vec.size(); ++i) {
            void* p = bytes + offset_of(vec[i]);
            if (!ops.unregister(p)) { failed = true; break; }
            ok.push_back(p);
        }
        ops.erase_reg_starts(ok);
        if (failed) {
            vec.erase(vec.begin(), vec.begin() + static_cast<std::ptrdiff_t>(i));
            ops.clear_last_error();
            return false;
        }
        return true;
    };
    if (s.pinned_by_cuda) {
        if (!ops.free_host(s.base)) {
            ops.clear_last_error();
            return false;
        }
    } else if (s.by_need) {
        if (has_pin_ranges && !unregister_all(*s.pin_ranges, [](const auto& r) { return r.first; })) return false;
        if (s.locked_ranges != nullptr)
            for (const auto& r : *s.locked_ranges) ops.unlock_resident(bytes + r.first, r.second);
        ops.clear_alias_claims();
        ops.unmap(s.mapping_base ? s.mapping_base : s.base, freed);
    } else {
        if (s.slice_bytes) {
            if (has_slice_starts && !unregister_all(*s.slice_starts, [](uint64_t off) { return off; })) return false;
        } else if (s.registered_bytes > 0) {
            if (!ops.unregister(s.base)) {
                ops.clear_last_error();
                return false;
            }
            ops.erase_reg_starts(std::vector<void*>{s.base});
        }
        if (s.locked_bytes) ops.unlock_resident(bytes + (s.slice_bytes ? s.registered_bytes : 0), s.locked_bytes);
        ops.clear_alias_claims();
        ops.unmap(s.mapping_base ? s.mapping_base : s.base, freed);
    }
    s.base = nullptr;
    s.mapping_base = nullptr;
    s.mapping_bytes = 0;
    s.capacity = 0;
    s.locked_bytes = 0;
    s.registered_bytes = 0;
    s.registered_slices = 0;
    s.slice_bytes = 0;
    if (s.pin_ranges != nullptr) s.pin_ranges->clear();
    if (s.locked_ranges != nullptr) s.locked_ranges->clear();
    if (s.slice_starts != nullptr) s.slice_starts->clear();
    freed_out = freed;
    return true;
}

}  // namespace strata::core
