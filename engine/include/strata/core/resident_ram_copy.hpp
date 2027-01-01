#pragma once
// The resident RAM copy of the experts: how STRATA_RESIDENT_PIN is read, the mode the automatic RAM copy takes when the
// expert arena does not fit, and the line printed when a RAM budget is cut to the available memory.  Header-only, no GPU.
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

/// STRATA_RESIDENT_PIN: "0" keeps the RAM copy pageable (ordinary memory, not locked); unset or any other value keeps it
/// page-locked, the default.  One reading for --resident-experts, --resident-budget-gib and the automatic RAM copy.
inline bool resident_pin_from_env(const char* value) {
    return !(value != nullptr && std::strcmp(value, "0") == 0);
}

/// The automatic RAM copy (the engine's own fallback when the expert arena does not fit RAM): the --resident-experts form
/// with a budget (the hottest experts in RAM, the rest read from the files), page-locked unless STRATA_RESIDENT_PIN=0,
/// read the same way as for the flags.  `pin_env`: the variable's value, nullptr when unset.
struct AutoRamCopyMode { bool resident_cpu_experts; bool pin; bool soft; };
inline AutoRamCopyMode auto_ram_copy_mode(const char* pin_env) {
    return AutoRamCopyMode{true, resident_pin_from_env(pin_env), true};
}

// Extra slot copies come last. The engine may have counted future Windows
// commit growth in its budget. Only spend headroom that is available now.
inline uint64_t resident_mirror_room(const char* setting, uint64_t budget, uint64_t planned,
                                     uint64_t available, uint64_t headroom) {
    if (!setting || !*setting || planned >= budget || available <= headroom) return 0;
    const char* end = setting + std::strlen(setting);
    uint64_t mib = 0;
    const auto result = std::from_chars(setting, end, mib);
    if (result.ec != std::errc{} || result.ptr != end || mib > 4096) return 0;
    const uint64_t room = available - headroom;
    if (room <= planned) return 0;
    return std::min({mib << 20, budget - planned, room - planned});
}

// A mirrored victim is readable on the CPU throughout a swap. Its PCIe alias must
// follow the ordinary staging schedule, or a lagged window can change arithmetic.
// The tier owner stages and publishes. Pool workers only read the per-expert flags.
class ResidentSlotMirrors {
public:
    ResidentSlotMirrors(size_t slots, size_t experts) : slots_(slots), deferred_(experts) {
        for (auto& flag : deferred_) flag.store(false, std::memory_order_relaxed);
        pending_.reserve(slots);
    }
    void keep(size_t slot) { slots_[slot] = 1; }
    void stage(int64_t slot, size_t expert) {
        if (slot < 0 || size_t(slot) >= slots_.size() || !slots_[size_t(slot)] || expert >= deferred_.size()) return;
        if (!deferred_[expert].exchange(true, std::memory_order_relaxed)) pending_.push_back(expert);
    }
    bool deferred(size_t expert) const {
        return expert < deferred_.size() && deferred_[expert].load(std::memory_order_relaxed);
    }
    void publish() {
        for (size_t i : pending_) deferred_[i].store(false, std::memory_order_relaxed);
        pending_.clear();
    }
private:
    std::vector<uint8_t> slots_;
    std::vector<std::atomic<bool>> deferred_;
    std::vector<size_t> pending_;
};

/// Where a RAM budget came from, for the line printed when it is cut to the available memory.
enum class ResidentBudgetFrom {
    Flag,        ///< --resident-budget-gib N
    WhatFits,    ///< the soft mode's second try (#467): sized from the available memory itself
    Automatic,   ///< the automatic RAM copy: no flag was given
};

/// The line printed when a budget is cut (`budget` > `clamped`).  `limit` is "RAM" or "commit" (Windows commit capacity),
/// `available` the memory read for it, `headroom` what stays free; 0.25 GiB more is kept as the #403 margin.
inline std::string resident_clamp_line(ResidentBudgetFrom from, uint64_t budget, const char* limit, uint64_t available,
                                       uint64_t headroom, uint64_t clamped) {
    const double gib = 1073741824.0;
    char line[512];
    switch (from) {
        case ResidentBudgetFrom::WhatFits:
            std::snprintf(line, sizeof line,
                          "FileExpertSource: room for the complement: %.2f GiB (%.2f GiB available %s "
                          "minus %.0f GiB headroom and a 0.25 GiB margin)\n",
                          (double) clamped / gib, (double) available / gib, limit, (double) headroom / gib);
            break;
        case ResidentBudgetFrom::Automatic:
            // the owner's wording (11-11).  It must not name --resident-budget-gib: on this path no such flag was given.
            std::snprintf(line, sizeof line,
                          "strata: the automatic RAM copy of %.2f GiB does not fit the available %s "
                          "(%.2f GiB minus %.0f GiB headroom and a 0.25 GiB margin); using %.2f GiB\n",
                          (double) budget / gib, limit, (double) available / gib, (double) headroom / gib,
                          (double) clamped / gib);
            break;
        case ResidentBudgetFrom::Flag:
        default:
            std::snprintf(line, sizeof line,
                          "FileExpertSource: --resident-budget-gib %.2f exceeds available %s "
                          "(%.2f GiB minus %.0f GiB headroom and a 0.25 GiB margin): %.2f GiB\n",
                          (double) budget / gib, limit, (double) available / gib, (double) headroom / gib,
                          (double) clamped / gib);
            break;
    }
    return line;
}

} // namespace strata::core
