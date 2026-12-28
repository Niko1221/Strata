#pragma once

#include "strata/hy4flash_gguf/session_3tier.hpp"
#include "strata/hy4flash_gguf/session_disk.hpp"
#include "strata/hy4flash_gguf/vision.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace strata::hy4_flash {

struct ServeState;

// Unified 3-tier conversation cache (VRAM <-> Host RAM LRU <-> NVMe SSD STHY4PK2).
// A single serving thread owns this store. Device allocations stay in place for captured CUDA graphs.
// Evictions from Host RAM spill cleanly to NVMe SSD instead of dropping; oversized chats spill directly
// to NVMe SSD; vision chats persist verified ImageSpanHash spans to SSD and restore safely.
class ConversationCache {
public:
    ConversationCache(int mib, int slots, std::string disk_dir = {},
                      std::size_t disk_max_bytes = static_cast<std::size_t>(SessionDiskStore::kDefaultMaxBytes),
                      int disk_max_files = SessionDiskStore::kDefaultMaxFiles);
    int resume(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
               const std::vector<int32_t>& prompt, bool keep_turn,
               const std::vector<ImageSpanHash>& live_images = {},
               const std::vector<ImageSpanHash>& prompt_images = {},
               int32_t live_rope_delta = 0,
               int32_t* restored_rope_delta_out = nullptr);
    bool park_live_to_disk(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
                           const std::vector<ImageSpanHash>& live_images = {},
                           int32_t live_rope_delta = 0);
    void clear();

    size_t parked_count() const { return tier_.ram_entry_count(); }
    size_t used_bytes() const { return tier_.ram_used_bytes(); }
    size_t evictions() const {
        const auto& st = tier_.stats();
        return static_cast<size_t>(st.ram_evict_to_ssd + st.ram_evict_dropped);
    }
    bool disk_enabled() const { return tier_.ssd_enabled(); }
    size_t disk_saves() const {
        const auto& st = tier_.stats();
        return static_cast<size_t>(st.ram_evict_to_ssd + st.ssd_direct_parks);
    }
    size_t disk_restores() const { return static_cast<size_t>(tier_.stats().ssd_restores); }
    const Session3TierStats& stats() const noexcept { return tier_.stats(); }
    std::string telemetry_info_line() const { return tier_.telemetry_info_line(); }

private:
    void event(const char* name, int tokens) const;
    Session3TierManager tier_;
};

} // namespace strata::hy4_flash
