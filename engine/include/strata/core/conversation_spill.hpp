#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/snapshot_store.hpp"

#include <unordered_map>

namespace strata::core {

// Native Flash-Next and q4_lite use the same in-memory representation.
// The cache sees only the index. Never copy device/host payloads for lookup.
struct ConversationStateProvider {
    using Image = SavedConversation;
    using ReadLimits = SessionReadLimits;
    using WriteOptions = SessionWriteOptions;
    static constexpr uint64_t format_id = 0;  // deployed v1/v3 session namespace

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
        limits.max_stages = count - 1;
        for (size_t i = 1; i < count; ++i) {
            ReadLimits stage;
            if (!configure(i, stage) || !stage.layer_range || stage.geometry != limits.geometry ||
                stage.max_checkpoints != limits.max_checkpoints || stage.max_kv_layers != stage.max_kv_bytes.size())
                return false;
            auto& sl = limits.stage_limits.emplace_back();
            sl.layer_range = *stage.layer_range;
            sl.max_tokens = stage.max_tokens;
            sl.max_state_bytes = stage.max_state_bytes;
            sl.max_kv_bytes = std::move(stage.max_kv_bytes);
        }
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

    template<class Entry, class Checkpoint>
    static bool rewritten_tail_held(const Entry& e, const std::vector<int32_t>& ids,
                                    const std::vector<ConversationImageKey>& images,
                                    const std::vector<Checkpoint>& checks) {
        return conversation_rewritten_tail_held(e, ids, images, checks);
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

#if defined(STRATA_Q4_LITE)
// Preserve the native single-stage streaming, disk floor and replacement policy.
// Split images keep the store's hard reservation for their full file and index.
class ConversationSpill : public SnapshotStore<ConversationStateProvider> {
    using Base = SnapshotStore<ConversationStateProvider>;
public:
    bool holds(uint64_t serial) const { return contains_serial(serial); }
    /// what matching an image takes
    struct States {
        const std::vector<int32_t>& ids;
        const std::vector<ConversationImageKey>& imgs;
        const std::vector<ConversationCheckpoint>& checkpoints;
        bool cvec;
        uint64_t loop_key;   // (0 without STRATA_WITH_LOOP)
    };
    static States states(const SavedConversation& s) {
#ifdef STRATA_WITH_LOOP
        return {s.live.ids, s.live.imgs, s.checkpoints, s.cvec, s.loop_key};
#else
        return {s.live.ids, s.live.imgs, s.checkpoints, s.cvec, 0};
#endif
    }
    /// Whether put() would now take an image of `bytes`; evicts nothing.
    bool can_put(const States& image, uint64_t bytes, std::string& error,
                 const SessionWriteOptions& write_opts = {}, uint64_t keep = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<char> go;
        uint64_t beside = 0;
        if (bytes > UINT64_MAX - kFileTables) { error = "size overflow"; return false; }
        return plan_locked(image, bytes + kFileTables, go, error, write_opts, nullptr, keep, &beside);
    }
    /// tests: answers the tier's own question how much of its disk is free (false: that cannot be read)
    std::function<bool(uint64_t& available)> tier_disk_probe;

    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
             uint64_t* serial_out = nullptr, const SessionWriteOptions& write_opts = {},
             SessionError* kind = nullptr, uint64_t keep = 0) {
        if (kind) *kind = SessionError::none;
        if (!image.stage_images.empty() || !id.stage_arch.empty() || id.layout_family)
            return Base::put(image, id, error, serial_out, write_opts);
        return put_native(image, nullptr, id, error, serial_out, write_opts, kind, keep);
    }

    /// Q4-73 (#8357 / #12412 / #9521): stream an entry directly from VRAM / pinned KV pool (`kv`) without making
    /// a full host-RAM copy of the K/V (`meta.kv` must be empty). File bytes are identical to `put()`.
    bool put_sources(const SavedConversation& meta, const std::vector<SessionKvSource>& kv, const SessionFileIdentity& id,
                     std::string& error, uint64_t* serial_out = nullptr, const SessionWriteOptions& write_opts = {},
                     SessionError* kind = nullptr, uint64_t keep = 0) {
        if (kind) *kind = SessionError::none;
        if (!meta.kv.empty()) { error = "put_sources: the K/V comes from the sources, not from meta"; return false; }
        if (!id.stage_arch.empty() || !meta.stage_images.empty()) {
            error = "put_sources: expected a single stage";
            return false;
        }
        return put_native(meta, &kv, id, error, serial_out, write_opts, kind, keep);
    }

    /// Protect entry `serial` from eviction / supersession while a restore is making room to read it back (0 clears).
    void guard(uint64_t serial) { std::lock_guard<std::mutex> lk(mu_); guarded_ = serial; }

private:
    // One writer may hold an entry which another writer also replaces. Undo
    // only this call's marks, on success, failure and exceptions alike.
    struct Pending {
        ConversationSpill& tier;
        std::vector<uint64_t> marked{};
        ~Pending() {
            if (marked.empty()) return;
            std::lock_guard<std::mutex> lk(tier.mu_);
            for (const uint64_t serial : marked) {
                const size_t i = tier.index_locked(serial);
                if (i != SIZE_MAX) --tier.entries_[i].leaving;
            }
        }
    };
    static uint64_t charge(const Entry& e) { return e.bytes + e.index_bytes; }

    bool put_native(const SavedConversation& image, const std::vector<SessionKvSource>* kv,
                    const SessionFileIdentity& id, std::string& error, uint64_t* serial_out,
                    const SessionWriteOptions& opts, SessionError* kind, uint64_t keep) {
        const auto payload = [&] { return kv ? session_file_size(image, *kv) : session_file_size(image); };
        uint64_t estimate = image.bytes();
        if (estimate > UINT64_MAX - kFileTables) { error = "size overflow"; return false; }
        estimate += kFileTables;
        if (kv) for (const auto& layer : *kv)
            for (const size_t n : layer.sizes) {
                if (estimate > UINT64_MAX - 64 || n > UINT64_MAX - 64 - estimate) { error = "size overflow"; return false; }
                estimate += (uint64_t) n + 64;
            }
        Pending pending{*this};
        SessionWriteOptions o = opts;
        o.new_entry = true;
        auto reserve = [&](Entry& e, uint64_t& need) {
            need = std::max(need, estimate);
            std::vector<char> go;
            uint64_t beside = 0;
            if (!plan_locked(states(image), need, go, error, opts, kind, keep, &beside)) return false;
            // The native preflight can finish with a larger image than it
            // started with. Revise the reservation before dropping a victim.
            const auto actual = payload();
            if (actual != e.bytes) {
                if (actual > budget_.cap - e.index_bytes || !ConversationStateProvider::matches(image, e)) {
                    error = "snapshot changed during admission";
                    return false;
                }
                e.bytes = actual;
                if (charge(e) > need) {
                    need = charge(e);
                    if (!plan_locked(states(image), need, go, error, opts, kind, keep, &beside)) return false;
                }
            }
            if (!available_locked(e, &error)) return false;
            if (o.min_free_bytes) {
                if (o.min_free_bytes > UINT64_MAX - beside) { error = "size overflow"; return false; }
                o.min_free_bytes += beside;
            }
            pending.marked.reserve(go.size());
            for (size_t i = go.size(); i-- > 0;) {
                if (go[i] == kReplaced) {
                    ++entries_[i].leaving;
                    pending.marked.push_back(entries_[i].serial);
                } else if (go[i] == kEvicted && !drop_locked(i)) {
                    error = "could not free the conversation file";
                    return false;
                }
            }
            budget_.reserved += need;
            return true;
        };
        auto write = [&](const std::string& path, size_t& written, SessionStatus& status) {
            if (kv) return session_file_write(path, image, *kv, id, written, error, o, &status);
            return session_file_write(path, image, id, written, error, o, &status);
        };
        return put_with(image, id, error, serial_out, payload(), reserve, write, keep, kind);
    }

    size_t lru_locked(const std::vector<char>& go = {}, uint64_t keep = 0) const {
        size_t b = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const Entry& e = entries_[i];
            if (e.peer || e.readers || e.leaving || (keep != 0 && e.serial == keep) ||
                (guarded_ != 0 && e.serial == guarded_) || (!go.empty() && go[i])) continue;
            if (b == SIZE_MAX || e.used < entries_[b].used) b = i;
        }
        return b;
    }
    static constexpr uint64_t kFileTables = uint64_t(1) << 20;
    enum : char { kStays = 0, kEvicted, kReplaced };
    std::optional<uint64_t> disk_free() const {
        uint64_t n = 0;
        if (tier_disk_probe) return tier_disk_probe(n) ? std::optional<uint64_t>(n) : std::nullopt;
        std::error_code ec;
        const auto s = std::filesystem::space(ns_.dir(), ec);
        return ec ? std::nullopt : std::optional<uint64_t>(s.available);
    }
    /// Combined #11822 (disk-min preflight + keep) and #11823 (keep replaced entries until commit unless disk needs their room).
    bool plan_locked(const States& image, uint64_t need, std::vector<char>& go, std::string& error,
                     const SessionWriteOptions& write_opts = {}, SessionError* kind = nullptr,
                     uint64_t keep = 0, uint64_t* beside_out = nullptr) const {
        if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
        if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
        go.assign(entries_.size(), kStays);
        uint64_t replaced = 0, freed = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].peer) continue;
            if ((keep == 0 || entries_[i].serial != keep) &&
                (guarded_ == 0 || entries_[i].serial != guarded_) &&
                superseded_by(entries_[i], image.ids, image.imgs, image.cvec, image.loop_key, image.checkpoints)) go[i] = kReplaced;
            if (go[i] == kReplaced || entries_[i].leaving) replaced += charge(entries_[i]);
        }
        while (budget_.used - replaced - freed + budget_.reserved > budget_.cap - need) {
            const size_t victim = lru_locked(go, keep);
            if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
            go[victim] = kEvicted;
            freed += charge(entries_[victim]);
        }
        const uint64_t index = index_bytes(image);
        if (UINT64_MAX - budget_.reserved < index || UINT64_MAX - budget_.reserved - index < need) {
            error = "size overflow";
            return false;
        }
        const uint64_t beside = index + budget_.reserved;
        if (beside_out) *beside_out = beside;
        const uint64_t want = need + beside;
        if (write_opts.min_free_bytes) {
            SessionError why = SessionError::none;
            uint64_t avail = 0;
            while (!session_space_ok(ns_.file_for(next_serial_).string(), want, write_opts, error, &why, &avail, freed)) {
                size_t victim = SIZE_MAX;
                if (why == SessionError::storage) {
                    // Try evicting non-replaced LRU entries first; then convert replaced entries to evicted if disk needs them.
                    victim = lru_locked(go, keep);
                    if (victim == SIZE_MAX) {
                        for (size_t i = 0; i < go.size(); ++i) {
                            if (go[i] == kReplaced && !entries_[i].leaving) { victim = i; break; }
                        }
                    }
                }
                if (victim == SIZE_MAX) {
                    auto mib = [](uint64_t n) { return std::to_string(n >> 20) + " MiB"; };
                    if (why == SessionError::storage)
                        error = "not enough disk space (" + mib(want) + " with the writes in flight plus a reserve of " + mib(write_opts.min_free_bytes) +
                                " needed, " + mib(avail) + " free and " + mib(freed) + " in entries that could go)";
                    if (kind) *kind = why;
                    return false;
                }
                go[victim] = kEvicted;
                freed += charge(entries_[victim]);
            }
            return true;
        }
        // No min_free_bytes floor: still check whether replaced entries must go before the write so the disk can hold it.
        const std::optional<uint64_t> have = disk_free();
        uint64_t first = 0;
        for (size_t i = 0; i < go.size(); ++i) if (go[i] == kReplaced && !entries_[i].leaving) first += charge(entries_[i]);
        if (!have || *have + freed + first < want) return true;
        for (size_t i = 0; i < go.size() && *have + freed < want; ++i)
            if (go[i] == kReplaced && !entries_[i].leaving) {
                go[i] = kEvicted;
                freed += charge(entries_[i]);
            }
        return true;
    }
    static uint64_t index_bytes(const States& image) {
        auto one = [](const auto& ids, const auto& imgs) { return 16 + ids.size() * sizeof(int32_t) + imgs.size() * 16; };
        uint64_t n = 64 + one(image.ids, image.imgs);
        for (const auto& c : image.checkpoints) n += one(c.ids, c.imgs);
        return n;
    }
};
#else
using ConversationSpill = SnapshotStore<ConversationStateProvider>;
#endif

#if defined(STRATA_Q4_LITE)
/// What the idle and stop writers of a persistent tier did, by conversation state (`key`: the same tokens, pictures and
/// adapters), so one pass over the parked conversations writes each at most once.  An entry gone from the tier was pushed out
/// for room (a read leaves it there): writing it again would push out the next one, without end when the tier is smaller than
/// the parked set.  So it is not written again until the conversation changes.  `rewrite`: except the live conversation, whose
/// entry the pass itself never pushes out (put's `keep`).  The serve loop's thread only.
class SpillWriteGuard {
public:
    explicit SpillWriteGuard(std::function<bool(uint64_t serial)> on_tier) : on_tier_(std::move(on_tier)) {}
    uint64_t held(uint64_t key, bool rewrite = false) {
        const auto it = done_.find(key);
        if (it == done_.end()) return 0;
        if (on_tier_(it->second)) return it->second;
        done_.erase(it);
        if (!rewrite) skip_[key] = kForGood;
        return 0;
    }
    bool skip(uint64_t key, bool rewrite = false) {
        if (held(key, rewrite) != 0) return true;
        const auto it = skip_.find(key);
        return it != skip_.end() && (it->second == kForGood || it->second == period_);
    }
    void written(uint64_t key, uint64_t serial) { done_[key] = serial; skip_.erase(key); }
    void refused(uint64_t key, SessionError why) {
        skip_[key] = why == SessionError::storage || why == SessionError::io ? period_ : kForGood;
    }
    void next_period() { ++period_; }
    void clear() { done_.clear(); skip_.clear(); }

private:
    static constexpr uint64_t kForGood = UINT64_MAX;
    std::function<bool(uint64_t)> on_tier_;
    std::unordered_map<uint64_t, uint64_t> done_;
    std::unordered_map<uint64_t, uint64_t> skip_;
    uint64_t period_ = 0;
};
#endif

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
