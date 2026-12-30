#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/snapshot_store.hpp"

namespace strata::core {

// Native Flash-Next and q4_lite use the same in-memory representation.
// The cache sees only the index. Never copy device/host payloads for lookup.
struct ConversationStateProvider {
    using Image = SavedConversation;
    using ReadLimits = SessionReadLimits;
    using WriteOptions = SessionWriteOptions;
    static constexpr uint64_t format_id = 0;  // deployed v1/v2 session namespace

    static bool can_spill(const Image& s, size_t count, bool require_draft) {
        return count && count <= kMaxSessionStages && s.stage_images.size() == count - 1 &&
               (!require_draft || s.draft_history.width);
    }

    // Derive limits from the runtime, not the file. Keep admission and progress
    // callbacks on the root. Device selection stays in the runtime callback.
    template<class Configure>
    static bool plan_read(ReadLimits& limits, size_t count, uint64_t draft_width,
                          Configure configure) {
        if (!count || count > kMaxSessionStages) return false;
        limits.stage_limits.clear();
        if (!configure(0, limits)) return false;
        limits.draft_width = count > 1 ? draft_width : 0;
        limits.stage_limits.resize(count - 1);
        for (size_t i = 1; i < count; ++i)
            if (!configure(i, limits.stage_limits[i - 1])) return false;
        return true;
    }

    // Validate every device before the caller can overwrite the active state.
    // As in the native restore path, check secondary stages first, root last.
    template<class Validate>
    static bool validate_stages(const Image& s, size_t count, Validate validate, std::string& error) {
        if (!count || s.stage_images.size() != count - 1) {
            error = "stage count mismatch";
            return false;
        }
        for (size_t i = 1; i < count; ++i)
            if (!validate(i, s.stage_images[i - 1])) return false;
        return validate(0, s);
    }

    static SnapshotIndex index(const Image& s) {
        SnapshotIndex result;
        result.cvec = s.cvec;
#ifdef STRATA_WITH_LOOP
        result.loop_key = s.loop_key;
#endif
        result.live = {s.live.ids, s.live.imgs};
        result.checkpoints.reserve(s.checkpoints.size());
        for (const auto& c : s.checkpoints) result.checkpoints.push_back({c.ids, c.imgs});
        return result;
    }

    static bool matches(const Image& s, const SnapshotIndex& index) {
        const auto same = [](const ConversationCheckpoint& c, const SnapshotPrefix& p) {
            return c.ids == p.ids && c.imgs == p.imgs;
        };
#ifdef STRATA_WITH_LOOP
        if (s.loop_key != index.loop_key) return false;
#else
        if (index.loop_key) return false;
#endif
        return s.cvec == index.cvec && same(s.live, index.live) &&
               std::equal(s.checkpoints.begin(), s.checkpoints.end(),
                          index.checkpoints.begin(), index.checkpoints.end(), same);
    }

    static uint64_t resident_bytes(const Image& s) { return s.bytes(); }
    static uint64_t encoded_bytes(const Image& s, const WriteOptions&) { return session_file_size(s); }

    static bool write(const std::string& path, const Image& s, const SessionFileIdentity& id,
                      size_t& written, std::string& error, WriteOptions opts, SessionStatus* status) {
        opts.new_entry = true;
        return session_file_write(path, s, id, written, error, opts, status);
    }
    static bool read(const std::string& path, const SessionFileIdentity& id, Image& s,
                     size_t& read, std::string& error, const ReadLimits& limits, SessionStatus* status) {
        return session_file_read(path, id, s, read, error, limits, status);
    }
};

using ConversationSpill = SnapshotStore<ConversationStateProvider>;

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

} // namespace strata::core
