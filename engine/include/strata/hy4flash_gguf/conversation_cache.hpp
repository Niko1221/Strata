#pragma once

#include "strata/hy4flash_gguf/session_3tier.hpp"
#include "strata/hy4flash_gguf/session_disk.hpp"
#include "strata/hy4flash_gguf/vision.hpp"
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace strata::hy4_flash {

struct ServeState;

// Unified 3-tier conversation cache (VRAM <-> Host RAM LRU <-> NVMe SSD STHY4PK2).
// A single serving thread owns Tier-1 CUDA operations; a dedicated background thread handles
// debounced Tier-3 SSD turn persistence (C2) so turn-end saves never stall the next request.
// Two lightweight (~11 MB) SWA ring checkpoints (C1: prompt-end + system-prompt boundary) allow
// multi-turn chats with stripped thinking and new chats sharing a system prompt to resume
// directly without re-reading the conversation.
class ConversationCache {
public:
    ConversationCache(int mib, int slots, std::string disk_dir = {},
                      std::size_t disk_max_bytes = static_cast<std::size_t>(SessionDiskStore::kDefaultMaxBytes),
                      int disk_max_files = SessionDiskStore::kDefaultMaxFiles);
    ~ConversationCache();
    ConversationCache(const ConversationCache&) = delete;
    ConversationCache& operator=(const ConversationCache&) = delete;

    int resume(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
               const std::vector<int32_t>& prompt, bool keep_turn,
               const std::vector<ImageSpanHash>& live_images = {},
               const std::vector<ImageSpanHash>& prompt_images = {},
               int32_t live_rope_delta = 0,
               int32_t* restored_rope_delta_out = nullptr);

    /// C1: Snapshot the 30 SWA rings (~11 MB) right after prompt prefill so follow-up turns
    /// after thinking-strip rewind directly to the prompt boundary instead of re-reading from 0.
    bool checkpoint_prompt_rings(const ServeState& state, int pos, const std::vector<int32_t>& ids,
                                 const std::vector<ImageSpanHash>& images = {},
                                 int32_t rope_delta = 0);

    /// C1: Snapshot the 30 SWA rings (~11 MB) right after a long system prompt prefix so brand-new
    /// chats sharing the same system prompt resume without re-prefilling it.
    bool checkpoint_system_rings(const ServeState& state, int pos, const std::vector<int32_t>& ids,
                                 const std::vector<ImageSpanHash>& images = {},
                                 int32_t rope_delta = 0);

    /// W2-6: Pin the 30 SWA rings (~10.16 MiB) at the `<|im_end|>` turn boundary so multi-turn
    /// chats with stripped thinking or follow-up edits resume at the exact turn end with 0 re-prefill.
    bool checkpoint_turn_end_rings(const ServeState& state, int pos, const std::vector<int32_t>& ids,
                                   const std::vector<ImageSpanHash>& images = {},
                                   int32_t rope_delta = 0);

    /// True if `system_ckpt_` already holds an exact match for `ids[0..pos)`.
    bool has_system_checkpoint_for(const std::vector<int32_t>& ids, int pos) const;

    /// C2: Synchronous direct disk save (kept for tests & explicit immediate parks).
    bool park_live_to_disk(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
                           const std::vector<ImageSpanHash>& live_images = {},
                           int32_t live_rope_delta = 0);

    /// C2: Capture live KV into host RAM and schedule a debounced async background SSD save
    /// (skips short chats < min_save_tokens; cancels superseded pending saves when next turn arrives;
    /// flushed automatically on QUIT/destruction).
    bool schedule_background_disk_save(const ServeState& state, float* hidden, const std::vector<int32_t>& live,
                                       const std::vector<ImageSpanHash>& live_images = {},
                                       int32_t live_rope_delta = 0);

    /// C2: Cancel any pending (not-yet-started) debounced save when a new request arrives back-to-back.
    void cancel_pending_background_save();

    /// C2: Flush any pending background save immediately (called on QUIT & destructor).
    void flush_background_saves();

    void clear();

    size_t parked_count() const;
    size_t used_bytes() const;
    size_t evictions() const;
    bool disk_enabled() const;
    size_t disk_saves() const;
    size_t disk_restores() const;
    Session3TierStats stats() const;
    std::string telemetry_info_line() const;

private:
    struct RingCheckpoint {
        int pos = 0;
        int ring_min_pos = 0;
        int32_t rope_delta = 0;
        uint64_t model_key = 0;
        uint64_t geometry_key = 0;
        uint32_t kv_format = 0;
        std::vector<int32_t> ids;
        std::vector<ImageSpanHash> images;
        std::vector<uint8_t> rings;
        void clear() {
            pos = 0;
            ring_min_pos = 0;
            rope_delta = 0;
            ids.clear();
            images.clear();
            rings.clear();
        }
        bool valid() const noexcept { return pos > 0 && !ids.empty() && !rings.empty(); }
    };

    bool capture_ring_checkpoint(const ServeState& state, int pos, const std::vector<int32_t>& ids,
                                 const std::vector<ImageSpanHash>& images, int32_t rope_delta,
                                 RingCheckpoint& out);
    void bg_worker_loop();
    void event_locked(const char* name, int tokens) const;

    mutable std::mutex tier_mu_;
    Session3TierManager tier_;
    RingCheckpoint prompt_ckpt_;
    RingCheckpoint system_ckpt_;
    RingCheckpoint turn_end_ckpt_;

    struct BgSsdJob {
        std::shared_ptr<const SessionPayload> payload;
        uint64_t inflight_id = 0;
        bool is_evict = false;
    };

    void enqueue_bg_urgent(Session3TierManager::DeferredSpillList& evicts,
                           std::pair<uint64_t, std::shared_ptr<const SessionPayload>>* direct_spill = nullptr);

    // C2: Async debounced background SSD writer (decoupled from tier_mu_ during NVMe I/O)
    std::mutex bg_mu_;
    std::condition_variable bg_cv_;
    std::deque<BgSsdJob> bg_urgent_;
    std::optional<BgSsdJob> bg_pending_;
    std::chrono::steady_clock::time_point bg_due_{};
    bool bg_flush_now_ = false;
    bool bg_stop_ = false;
    bool bg_busy_ = false;
    int bg_debounce_ms_ = 1500;
    int bg_min_tokens_ = 1024;
    std::thread bg_thread_;
};

} // namespace strata::hy4_flash
