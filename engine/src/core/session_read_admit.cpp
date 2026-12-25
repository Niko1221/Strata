// The session-read RAM ladder (spec 2026-12-18-session-streaming-design.md §3, the plan's task 4)
// — device-free host bookkeeping, its own translation unit: the abort test's link set (the mark +
// shared_kv_pool + the CUDA stubs) stays out of the admit test's, and the ladder's only external
// dependencies are conversation_memory's telemetry/admit entry points.
#include "strata/core/session_stream.hpp"

#include "strata/core/conversation_cache.hpp"
#include "strata/core/session_save_reclaim.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace strata::core {

bool session_read_admit(uint64_t need, uint64_t floor, bool reclaim_enabled, bool streaming, bool& reclaimed,
                        std::vector<ConversationCheckpoint>& checks, ConversationCache& conversations,
                        int64_t& tail_ckpt_len, const std::function<std::optional<HostMemoryReading>()>& sample,
                        const std::function<std::optional<uint64_t>()>& reprobe, std::string& why) {
    const std::optional<HostMemoryReading> mem = sample();
    const std::optional<uint64_t> avail = mem ? std::optional<uint64_t>(mem->available) : std::nullopt;
    if (conversation_memory_admit(avail, need, floor)) return true;
    if (reclaim_enabled && !reclaimed) {
        reclaimed = true;
        // The save side's opt-in ladder, here: free the reconstructible host caches (retained K/V
        // reuse, the oldest unpinned parked conversations, the chain's own checkpoints from the
        // back - never the live device state) and probe the RAM again.  ONCE per restore: a demoted
        // v3 candidate re-asks the bounded need, and the cascade must not run twice.  The injected
        // probe serves the reclaim's internal probes AND the final re-probe (the handler binds
        // available_host_bytes for both, exactly as today).
        const std::function<std::optional<uint64_t>()> probe =
            reprobe ? reprobe : std::function<std::optional<uint64_t>()>(available_host_bytes);
        const auto freed = session_read_reclaim(checks, conversations, need, floor, probe);
        if (freed.bytes || freed.checkpoints || freed.parked) {
            // A removed tail must not mark a later checkpoint at this length as a tail.
            if (tail_ckpt_len >= 0 &&
                std::none_of(checks.begin(), checks.end(), [&](const auto& c) {
                    return int64_t(c.ids.size()) == tail_ckpt_len;
                }))
                tail_ckpt_len = -1;
            std::fprintf(stderr, "strata serve: restore reclaimed %zu checkpoints, %zu parked, "
                                 "%zu host bytes; checking RAM again\n",
                         freed.checkpoints, freed.parked, freed.bytes);
            if (conversation_memory_admit(probe(), need, floor)) return true;
        }
    }
    std::string note;
    if (!mem)
        note = "RAM telemetry unavailable";
    else
        note = std::to_string(mem->available >> 20) + " MiB available, source " + memory_source_name(mem->source);
    why = "not enough RAM to read it (" + std::to_string(need >> 20) + " MiB plus a floor of " +
          std::to_string((long long)(floor >> 20)) + " MiB needed, " + note +
          (streaming ? ", streaming staging" : "") + ")";
    return false;
}

} // namespace strata::core