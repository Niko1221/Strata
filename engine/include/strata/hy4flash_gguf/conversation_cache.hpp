#pragma once

#include "strata/hy4flash_gguf/session_disk.hpp"
#include "strata/hy4flash_gguf/vision.hpp"
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <vector>

namespace strata::hy4_flash {

struct ServeState;

// Host images of committed pool-aligned prefixes. A single serving thread owns
// this store. The device allocations remain in place for captured CUDA graphs.
// Plan 2 G3+G4: tracks exact reply token IDs (no re-tokenization drift) and image
// content-hash spans so matching vision prefixes reuse cached KV safely.
class ConversationCache {
public:
    ConversationCache(int mib, int slots, std::string disk_dir = {}, std::size_t disk_max_bytes = 8ull << 30);
    int resume(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
               const std::vector<int32_t>& prompt, bool keep_turn,
               const std::vector<ImageSpanHash>& live_images = {},
               const std::vector<ImageSpanHash>& prompt_images = {});
    bool park_live_to_disk(const ServeState& state, float* hidden, const std::vector<int32_t>& live);
    void clear();
    size_t parked_count() const { return entries_.size(); }
    size_t used_bytes() const { return used_; }
    size_t evictions() const { return evictions_; }
    bool disk_enabled() const { return disk_.enabled(); }
    size_t disk_saves() const { return disk_saves_; }
    size_t disk_restores() const { return disk_restores_; }

private:
    struct Image {
        std::vector<int32_t> ids;
        std::vector<ImageSpanHash> image_hashes;  ///< Plan 2 G4: verified image hashes covering ids
        std::unique_ptr<unsigned char[]> rows;
        std::unique_ptr<unsigned char[]> rings;
        std::vector<uint16_t> heat;  ///< Plan 3 S10: per-chat 42 KB expert heat list
        int ring_min_pos = 0; // oldest logical position intact in the captured SWA rings
        size_t bytes = 0;
    };
    void event(const char* name, int tokens) const;
    std::list<Image> entries_;
    size_t budget_, slots_, used_ = 0, evictions_ = 0;
    SessionDiskStore disk_;
    size_t disk_saves_ = 0, disk_restores_ = 0;
};

} // namespace strata::hy4_flash
