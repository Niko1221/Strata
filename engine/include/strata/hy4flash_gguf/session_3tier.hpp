#pragma once
// Cleanroom backend-agnostic 3-Tier Session Cache Core (VRAM/UMA <-> Host RAM <-> NVMe SSD)
// for Hy4.1-Flash across CUDA, HIP, SYCL, and Metal (ARCH-15).
//
// Architecture:
//   - Tier 1: Live GPU / UMA KV + SWA ring + IndexPool state (owned by backend runner).
//   - Tier 2: Host RAM LRU cache bounded by `ram_budget_bytes` & `ram_max_slots`.
//   - Tier 3: NVMe SSD `SessionDiskStore` (STHY4PK2, default 32 GiB / 64 sessions, >= 4 GiB disk floor).
//
// Invariants:
//   1. True Spill-on-Eviction Cascade: evicting an LRU entry from Tier-2 RAM spills it to Tier-3 SSD
//      instead of dropping it; oversized chats (or RAM-tight chats) spill directly to Tier-3 SSD.
//   2. Copy-on-Restore + Sub-Agent Protection: restoring a Tier-2 RAM donor promotes it to MRU and
//      never deletes it; passing `protect_ram_id` prevents a short sub-agent/title prompt from evicting
//      the active main chat's parked KV state.
//   3. Tier-3 -> Tier-2 Promotion: restoring from SSD checksum-verifies via STHY4PK2/STHY4PK1 and
//      promotes the session back into Tier-2 RAM (if it fits & RAM admits) while carrying 42 KB expert
//      heat and verified vision ImageSpanHash records.
//   4. Zero-Env Telemetry: tracks exact counters for RAM/SSD parks, spills, restores, evictions, and bytes.

#include "strata/hy4flash_gguf/session_disk.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::hy4_flash {

/// Resolve a safe out-of-the-box default spill directory respecting sandbox env vars (`STRATA_HOME`,
/// `STRATA_DATA_DIR`, `LOCALAPPDATA`, `XDG_STATE_HOME`, `HOME`, or `temp_directory_path`).
inline std::string default_session_cache_dir() {
    auto non_empty_env = [](const char* k) -> std::string {
        return session_disk_detail::session_getenv(k);
    };
    if (const std::string data = non_empty_env("STRATA_DATA_DIR"); !data.empty()) {
        return (std::filesystem::path(data) / "sessions" / "hy4-flash").string();
    }
    if (const std::string shome = non_empty_env("STRATA_HOME"); !shome.empty()) {
        return (std::filesystem::path(shome) / "sessions" / "hy4-flash").string();
    }
#ifdef _WIN32
    if (const std::string local = non_empty_env("LOCALAPPDATA"); !local.empty()) {
        return (std::filesystem::path(local) / "Strata" / "sessions" / "hy4-flash").string();
    }
    if (const std::string up = non_empty_env("USERPROFILE"); !up.empty()) {
        return (std::filesystem::path(up) / "AppData" / "Local" / "Strata" / "sessions" / "hy4-flash").string();
    }
#else
    if (const std::string xdg = non_empty_env("XDG_STATE_HOME"); !xdg.empty()) {
        return (std::filesystem::path(xdg) / "strata" / "sessions" / "hy4-flash").string();
    }
    if (const std::string home = non_empty_env("HOME"); !home.empty()) {
        return (std::filesystem::path(home) / ".local" / "state" / "strata" / "sessions" / "hy4-flash").string();
    }
#endif
    std::error_code ec;
    const auto tmp = std::filesystem::temp_directory_path(ec);
    if (!ec && !tmp.empty()) return (tmp / "strata-sessions" / "hy4-flash").string();
    return {};
}

/// Complete parked session image exchanged between backend Tier-1 GPU/UMA and the 3-tier manager.
struct SessionPayload {
    uint32_t kv_format = 0;
    uint64_t model_key = 0;
    uint64_t geometry_key = 0;
    int32_t  ring_min_pos = 0;
    int32_t  rope_delta = 0;
    std::vector<int32_t> ids;
    std::vector<SessionImageSpan> image_spans;
    std::vector<uint8_t> rows;
    std::vector<uint8_t> rings;
    std::vector<uint16_t> heat;
    std::vector<uint8_t> meta;

    std::size_t memory_bytes() const noexcept {
        return ids.size() * sizeof(int32_t) +
               image_spans.size() * sizeof(SessionImageSpan) +
               rows.size() + rings.size() +
               heat.size() * sizeof(uint16_t) + meta.size();
    }

    SessionDiskRecord to_disk_record() const {
        SessionDiskRecord r;
        r.kv_format = kv_format;
        r.model_key = model_key;
        r.geometry_key = geometry_key;
        r.ring_min_pos = ring_min_pos;
        r.rope_delta = rope_delta;
        r.ids = ids;
        r.image_spans = image_spans;
        r.rows = rows;
        r.rings = rings;
        r.heat = heat;
        r.meta = meta;
        return r;
    }

    static SessionPayload from_disk_record(SessionDiskRecord&& r) {
        SessionPayload p;
        p.kv_format = r.kv_format;
        p.model_key = r.model_key;
        p.geometry_key = r.geometry_key;
        p.ring_min_pos = r.ring_min_pos;
        p.rope_delta = r.rope_delta;
        p.ids = std::move(r.ids);
        p.image_spans = std::move(r.image_spans);
        p.rows = std::move(r.rows);
        p.rings = std::move(r.rings);
        p.heat = std::move(r.heat);
        p.meta = std::move(r.meta);
        return p;
    }
};

struct Session3TierConfig {
    std::size_t ram_budget_bytes = 0;
    std::size_t ram_max_slots = 4;
    std::string ssd_dir;
    uint64_t ssd_max_bytes = SessionDiskStore::kDefaultMaxBytes;       ///< 32 GiB
    int ssd_max_files = SessionDiskStore::kDefaultMaxFiles;            ///< 64 sessions
    uint64_t ssd_min_free_bytes = SessionDiskStore::kDefaultMinFreeBytes; ///< 4 GiB disk floor
};

struct Session3TierStats {
    uint64_t ram_parks = 0;
    uint64_t ram_restores = 0;
    uint64_t ram_evict_to_ssd = 0;
    uint64_t ram_evict_dropped = 0;
    uint64_t ssd_direct_parks = 0;
    uint64_t ssd_restores = 0;
    uint64_t ssd_promote_to_ram = 0;
    uint64_t ssd_evictions = 0;
    uint64_t ssd_floor_rejects = 0;
    uint64_t ssd_bytes_used = 0;
    uint64_t ram_bytes_used = 0;
    uint64_t inflight_ram_bytes = 0;
    std::size_t ram_entries = 0;
    std::size_t ssd_entries = 0;
};

class Session3TierManager {
public:
    enum class Tier { None, Ram, Ssd };

    struct Match {
        Tier tier = Tier::None;
        int matched_tokens = 0;
        uint64_t ram_id = 0;
        std::filesystem::path ssd_path;
        uint64_t ssd_file_bytes = 0;
        int32_t ring_min_pos = 0;
        int stored_tokens = 0;
    };

    enum class ParkOutcome { Skipped, AlreadyParked, ParkedRam, SpilledDirectSsd };

    using SwaCheckFn = std::function<bool(int32_t ring_min_pos, int stored_tokens, int target_tokens)>;
    using RamAdmitFn = std::function<bool(std::size_t need_bytes)>;

    Session3TierManager() = default;
    explicit Session3TierManager(const Session3TierConfig& cfg) { configure(cfg); }

    using DeferredSpillList = std::vector<std::pair<uint64_t, std::shared_ptr<const SessionPayload>>>;

    void configure(const Session3TierConfig& cfg) {
        ram_.clear();
        inflight_ram_.clear();
        ssd_index_.clear();
        pinned_ssd_paths_.clear();
        scanned_ = false;
        scanned_model_key_ = 0;
        scanned_geom_key_ = 0;
        scanned_kv_format_ = 0;
        ram_budget_ = cfg.ram_budget_bytes;
        ram_max_slots_ = cfg.ram_max_slots;
        ram_used_ = 0;
        inflight_ram_bytes_ = 0;
        stats_ = Session3TierStats{};
        const std::string clean_dir = is_session_dir_disabled(cfg.ssd_dir) ? std::string() : cfg.ssd_dir;
        ssd_ = SessionDiskStore(clean_dir, static_cast<std::size_t>(cfg.ssd_max_bytes),
                                cfg.ssd_max_files, cfg.ssd_min_free_bytes);
        sync_counters();
    }

    bool ram_enabled() const noexcept { return ram_budget_ > 0 && ram_max_slots_ > 0; }
    bool ssd_enabled() const noexcept { return ssd_.enabled(); }
    bool enabled() const noexcept { return ram_enabled() || ssd_enabled(); }

    std::size_t ram_budget_bytes() const noexcept { return ram_budget_; }
    std::size_t ram_max_slots() const noexcept { return ram_max_slots_; }
    const SessionDiskStore& ssd_store() const noexcept { return ssd_; }
    SessionDiskStore& ssd_store_mut() noexcept { return ssd_; }

    const Session3TierStats& stats() const noexcept { return stats_; }

    /// Format mandatory zero-env startup telemetry line.
    std::string telemetry_info_line() const {
        char buf[512];
        const std::size_t ram_mib = ram_budget_ >> 20;
        const double ssd_gib = ssd_enabled() ? (static_cast<double>(ssd_.max_bytes()) / double(1ull << 30)) : 0.0;
        std::snprintf(buf, sizeof(buf),
                      "INFO session_3tier_spill=%d ram_mib=%zu ram_slots=%zu ssd_dir=%s ssd_max_gib=%.1f ssd_max_files=%d",
                      ssd_enabled() ? 1 : 0, ram_mib, ram_max_slots_,
                      ssd_enabled() ? ssd_.dir().c_str() : "off",
                      ssd_gib, ssd_enabled() ? ssd_.max_files() : 0);
        return std::string(buf);
    }

    /// Clear Tier-2 RAM entries (for example after nonfinite logits); keeps Tier-3 configuration intact.
    void clear_ram() {
        ram_.clear();
        inflight_ram_.clear();
        ram_used_ = 0;
        inflight_ram_bytes_ = 0;
        sync_counters();
    }

    /// Check if an identical `(ids, image_spans)` with equal-or-older `ring_min_pos` is already parked in Tier-2 RAM.
    /// If found, promotes it to MRU (unless it matches `skip_ram_id`, which will be promoted on restore) and returns true.
    bool touch_if_parked_in_ram(const std::vector<int32_t>& ids, std::size_t n_tokens,
                                const std::vector<SessionImageSpan>& spans, int32_t live_ring_min,
                                uint64_t skip_ram_id = 0) {
        for (auto it = ram_.begin(); it != ram_.end(); ++it) {
            const auto& p = *it->payload;
            if (p.ids.size() == n_tokens &&
                p.ring_min_pos <= live_ring_min &&
                p.image_spans == spans &&
                std::equal(p.ids.begin(), p.ids.end(), ids.begin())) {
                if (it->id != skip_ram_id) ram_.splice(ram_.end(), ram_, it);
                return true;
            }
        }
        return false;
    }

    /// Search Tier-2 RAM and Tier-3 SSD for the longest aligned, image-span-safe, SWA-reusable prefix
    /// strictly exceeding `min_prefix`. Ties favor Tier-2 RAM (zero disk I/O).
    Match find_best(uint64_t model_key, uint64_t geom_key, uint32_t kv_format,
                    const std::vector<int32_t>& prompt,
                    const std::vector<SessionImageSpan>& prompt_images,
                    int align_group, int min_prefix,
                    const SwaCheckFn& swa_check = nullptr) {
        Match best;
        best.matched_tokens = min_prefix;
        if (prompt.size() < 2) return best;

        const int group = std::max(1, align_group);
        const int last = static_cast<int>(prompt.size()) - 1;
        auto align_down = [group](int n) { return n - (n % group); };

        // 1. Scan Tier-2 Host RAM entries and clean in-flight spill copies (preferring most recent on tie).
        auto scan_ram_list = [&](const std::list<RamEntry>& list) {
            for (const auto& entry : list) {
                const auto& p = *entry.payload;
                if (p.model_key != model_key || p.geometry_key != geom_key || p.kv_format != kv_format) continue;
                const int lim = std::min(static_cast<int>(p.ids.size()), last);
                int raw = 0;
                while (raw < lim && p.ids[static_cast<std::size_t>(raw)] == prompt[static_cast<std::size_t>(raw)]) ++raw;
                const int safe = align_down(image_safe_prefix_spans(raw, p.image_spans, prompt_images));
                if (safe > best.matched_tokens &&
                    (!swa_check || swa_check(p.ring_min_pos, static_cast<int>(p.ids.size()), safe))) {
                    best.tier = Tier::Ram;
                    best.matched_tokens = safe;
                    best.ram_id = entry.id;
                    best.ssd_path.clear();
                    best.ring_min_pos = p.ring_min_pos;
                    best.stored_tokens = static_cast<int>(p.ids.size());
                }
            }
        };
        // 1. Scan stable Tier-2 Host RAM before transient in-flight spills so ties prefer resident RAM.
        scan_ram_list(ram_);
        scan_ram_list(inflight_ram_);

        // 2. Scan Tier-3 NVMe SSD index (lazy-adopts cross-restart .stpark files on first query).
        if (ssd_.enabled()) {
            ensure_ssd_scanned(model_key, geom_key, kv_format);
            for (const auto& se : ssd_index_) {
                if (se.model_key != model_key || se.geometry_key != geom_key || se.kv_format != kv_format) continue;
                const int lim = std::min(static_cast<int>(se.ids.size()), last);
                int raw = 0;
                while (raw < lim && se.ids[static_cast<std::size_t>(raw)] == prompt[static_cast<std::size_t>(raw)]) ++raw;
                const int safe = align_down(image_safe_prefix_spans(raw, se.image_spans, prompt_images));
                if (safe > best.matched_tokens &&
                    (!swa_check || swa_check(se.ring_min_pos, static_cast<int>(se.ids.size()), safe))) {
                    best.tier = Tier::Ssd;
                    best.matched_tokens = safe;
                    best.ram_id = 0;
                    best.ssd_path = se.path;
                    best.ssd_file_bytes = se.file_bytes;
                    best.ring_min_pos = se.ring_min_pos;
                    best.stored_tokens = static_cast<int>(se.ids.size());
                }
            }
        }
        return best;
    }

    /// Zero-copy Tier-2 RAM restore (also rescues clean in-flight spill copies with 0 disk I/O).
    std::shared_ptr<const SessionPayload> restore_ram_shared(uint64_t ram_id, bool count_restore = true) {
        for (auto it = ram_.begin(); it != ram_.end(); ++it) {
            if (it->id == ram_id) {
                ram_.splice(ram_.end(), ram_, it);
                if (count_restore) ++stats_.ram_restores;
                sync_counters();
                return it->payload;
            }
        }
        for (const auto& e : inflight_ram_) {
            if (e.id == ram_id) {
                if (count_restore) ++stats_.ram_restores;
                sync_counters();
                return e.payload;
            }
        }
        return nullptr;
    }

    void note_ram_restore() noexcept {
        ++stats_.ram_restores;
        sync_counters();
    }

    /// Promote a RAM entry to MRU (copy-on-restore) and return a pointer to its payload, or nullptr if gone.
    const SessionPayload* restore_ram(uint64_t ram_id) {
        auto sp = restore_ram_shared(ram_id);
        return sp ? sp.get() : nullptr;
    }

    /// Reference-counted restore pin honored by LRU eviction, C2 same-chat supersession, disk pruning,
    /// and free-space reclamation. Also refreshes index LRU tick and filesystem mtime.
    void pin_ssd_restore(const std::filesystem::path& path) {
        if (path.empty()) return;
        touch_ssd_index_path(path);
        SessionDiskStore::touch_file(path);
        for (auto& p : pinned_ssd_paths_) {
            if (p.first == path) {
                ++p.second;
                return;
            }
        }
        pinned_ssd_paths_.emplace_back(path, 1);
    }

    void unpin_ssd_restore(const std::filesystem::path& path) noexcept {
        for (auto it = pinned_ssd_paths_.begin(); it != pinned_ssd_paths_.end(); ++it) {
            if (it->first == path) {
                if (--it->second <= 0) pinned_ssd_paths_.erase(it);
                return;
            }
        }
    }

    bool is_ssd_pinned(const std::filesystem::path& path) const noexcept {
        for (const auto& p : pinned_ssd_paths_) {
            if (p.first == path && p.second > 0) return true;
        }
        return false;
    }

    std::vector<std::filesystem::path> pinned_ssd_snapshot() const {
        std::vector<std::filesystem::path> out;
        out.reserve(pinned_ssd_paths_.size());
        for (const auto& p : pinned_ssd_paths_) {
            if (p.second > 0) out.push_back(p.first);
        }
        return out;
    }

    bool ssd_over_quota() const noexcept {
        if (!ssd_.enabled()) return false;
        if (static_cast<int>(ssd_index_.size()) > ssd_.max_files()) return true;
        uint64_t total = 0;
        for (const auto& e : ssd_index_) total += e.file_bytes;
        return total > ssd_.max_bytes();
    }

    /// Reconcile SSD index and on-disk files against `max_files` / `max_bytes` honoring live restore pins.
    /// Must be called under `tier_mu_` by the sole writer (on commit or deferred after unpin).
    std::size_t reconcile_ssd_quota(const std::filesystem::path* protect_path = nullptr) {
        if (!ssd_.enabled()) return 0;
        std::size_t removed = 0;
        uint64_t cur_bytes = 0;
        for (const auto& e : ssd_index_) cur_bytes += e.file_bytes;
        while (!ssd_index_.empty() &&
               (static_cast<int>(ssd_index_.size()) > ssd_.max_files() || cur_bytes > ssd_.max_bytes())) {
            auto oldest = ssd_index_.end();
            for (auto it = ssd_index_.begin(); it != ssd_index_.end(); ++it) {
                if ((protect_path != nullptr && it->path == *protect_path) || is_ssd_pinned(it->path)) continue;
                if (oldest == ssd_index_.end() || it->lru_tick < oldest->lru_tick) oldest = it;
            }
            if (oldest == ssd_index_.end()) break;
            std::error_code ec;
            std::filesystem::remove(oldest->path, ec);
            cur_bytes -= oldest->file_bytes;
            ssd_index_.erase(oldest);
            ++stats_.ssd_evictions;
            ++removed;
        }
        const auto live_pins = pinned_ssd_snapshot();
        std::vector<std::filesystem::path> fs_evicted;
        const std::size_t fs_removed = ssd_.prune_disk(&fs_evicted, protect_path, &live_pins);
        for (const auto& ep : fs_evicted) {
            if (remove_ssd_index_path(ep)) ++stats_.ssd_evictions;
        }
        sync_counters();
        return removed + fs_removed;
    }

    /// Backwards-compatible MRU touch helper (prefer `pin_ssd_restore`/`unpin_ssd_restore` around unlocked reads).
    void pin_ssd_path_mru(const std::filesystem::path& path) {
        touch_ssd_index_path(path);
        SessionDiskStore::touch_file(path);
    }

    /// Record a failed unlocked SSD restore by dropping the bad path from the index.
    void mark_ssd_restore_failed(const std::filesystem::path& path) {
        remove_ssd_index_path(path);
        sync_counters();
    }

    /// Finalize an already-loaded SSD record: promote via zero-copy `shared_ptr` into Tier-2 RAM.
    bool complete_ssd_restore_shared(const std::filesystem::path& path, std::shared_ptr<const SessionPayload> shared,
                                     const RamAdmitFn& ram_admit = nullptr, uint64_t protect_ram_id = 0,
                                     DeferredSpillList* deferred_evicts = nullptr,
                                     bool allow_sync_fallback = true,
                                     std::size_t max_defer_jobs = (std::numeric_limits<std::size_t>::max)(),
                                     bool* need_drain_out = nullptr,
                                     bool count_restore = true) {
        if (need_drain_out) *need_drain_out = false;
        if (!shared) return false;
        if (count_restore) {
            SessionDiskStore::touch_file(path);
            touch_ssd_index_path(path);
            ++stats_.ssd_restores;
        }

        if (ram_enabled()) {
            const std::size_t need = shared->memory_bytes();
            if (!touch_if_parked_in_ram(shared->ids, shared->ids.size(), shared->image_spans, shared->ring_min_pos)) {
                const bool room = make_ram_room(need, protect_ram_id, deferred_evicts,
                                                allow_sync_fallback, max_defer_jobs, need_drain_out);
                if (need_drain_out && *need_drain_out) {
                    sync_counters();
                    return false;
                }
                if (room && (!ram_admit || ram_admit(need))) {
                    RamEntry entry{++next_ram_id_, std::move(shared), need};
                    ram_.push_back(std::move(entry));
                    ram_used_ += need;
                    ++stats_.ssd_promote_to_ram;
                }
            }
        }
        sync_counters();
        return true;
    }

    /// Finalize an already-loaded SSD record: promote via zero-copy `shared_ptr` into Tier-2 RAM.
    bool complete_ssd_restore(const std::filesystem::path& path, SessionDiskRecord&& rec,
                              std::shared_ptr<const SessionPayload>& out,
                              const RamAdmitFn& ram_admit = nullptr, uint64_t protect_ram_id = 0,
                              DeferredSpillList* deferred_evicts = nullptr) {
        auto shared = std::make_shared<SessionPayload>(SessionPayload::from_disk_record(std::move(rec)));
        out = shared;
        return complete_ssd_restore_shared(path, std::move(shared), ram_admit, protect_ram_id, deferred_evicts);
    }

    /// Zero-copy checksum-verified restore from Tier-3 SSD with shared-ownership RAM promotion.
    bool restore_ssd_shared(const std::filesystem::path& path, uint64_t model_key, uint64_t geom_key,
                            uint32_t kv_format, std::shared_ptr<const SessionPayload>& out,
                            const RamAdmitFn& ram_admit = nullptr, uint64_t protect_ram_id = 0) {
        if (!ssd_.enabled() || path.empty()) return false;
        SessionDiskRecord rec;
        if (!SessionDiskStore::load_verified(path, model_key, geom_key, kv_format, rec)) {
            mark_ssd_restore_failed(path);
            return false;
        }
        return complete_ssd_restore(path, std::move(rec), out, ram_admit, protect_ram_id, nullptr);
    }

    /// Checksum-verified restore from Tier-3 SSD, automatically promoting the session back into
    /// Tier-2 RAM (if it fits & RAM admits, spilling any evicted RAM victim back to SSD!).
    bool restore_ssd(const std::filesystem::path& path, uint64_t model_key, uint64_t geom_key,
                     uint32_t kv_format, SessionPayload& out,
                     const RamAdmitFn& ram_admit = nullptr, uint64_t protect_ram_id = 0) {
        std::shared_ptr<const SessionPayload> shared;
        if (!restore_ssd_shared(path, model_key, geom_key, kv_format, shared, ram_admit, protect_ram_id)) return false;
        if (shared.use_count() == 1) {
            out = std::move(*const_cast<SessionPayload*>(shared.get()));
        } else {
            out = *shared;
        }
        return true;
    }

    /// Shared-ownership variant of `park_defer_evicts` supporting bounded batch sizes and strict
    /// async-writer serialization (`allow_sync_fallback = false` sets `*need_drain_out = true` instead
    /// of executing a concurrent synchronous SSD save while `AsyncSessionSpillWriter` is running).
    ParkOutcome park_shared_defer_evicts(std::shared_ptr<const SessionPayload> shared, uint64_t protect_ram_id,
                                         const RamAdmitFn& ram_admit, DeferredSpillList& deferred_evicts,
                                         std::pair<uint64_t, std::shared_ptr<const SessionPayload>>& deferred_direct,
                                         bool allow_sync_fallback = true,
                                         std::size_t max_defer_jobs = (std::numeric_limits<std::size_t>::max)(),
                                         bool* need_drain_out = nullptr) {
        if (need_drain_out) *need_drain_out = false;
        deferred_direct = {0, nullptr};
        if (!shared || shared->ids.empty() || !enabled()) return ParkOutcome::Skipped;
        const std::size_t need = shared->memory_bytes();

        if (touch_if_parked_in_ram(shared->ids, shared->ids.size(), shared->image_spans,
                                   shared->ring_min_pos, protect_ram_id)) {
            return ParkOutcome::AlreadyParked;
        }

        if (ram_enabled()) {
            const bool room = make_ram_room(need, protect_ram_id, &deferred_evicts,
                                            allow_sync_fallback, max_defer_jobs, need_drain_out);
            if (need_drain_out && *need_drain_out) {
                sync_counters();
                return ParkOutcome::Skipped;
            }
            if (room && (!ram_admit || ram_admit(need))) {
                RamEntry entry{++next_ram_id_, std::move(shared), need};
                ram_.push_back(std::move(entry));
                ram_used_ += need;
                ++stats_.ram_parks;
                sync_counters();
                return ParkOutcome::ParkedRam;
            }
        }

        if (ssd_.enabled()) {
            if (deferred_evicts.size() < max_defer_jobs && can_defer_spill(need)) {
                const uint64_t inflight_id = ++next_ram_id_;
                inflight_ram_.push_back(RamEntry{inflight_id, shared, need});
                inflight_ram_bytes_ += need;
                deferred_direct = {inflight_id, std::move(shared)};
                sync_counters();
                return ParkOutcome::SpilledDirectSsd;
            }
            if (!allow_sync_fallback) {
                if (need_drain_out) *need_drain_out = true;
                sync_counters();
                return ParkOutcome::Skipped;
            }
            if (spill_payload_to_ssd(*shared)) {
                ++stats_.ssd_direct_parks;
                sync_counters();
                return ParkOutcome::SpilledDirectSsd;
            }
        }
        sync_counters();
        return ParkOutcome::Skipped;
    }

    /// Park a live GPU/UMA session into Tier-2 RAM, returning evicted victims / direct spills in
    /// `deferred_evicts` / `deferred_direct` (and retaining clean in-flight DRAM copies) instead of
    /// blocking the caller on synchronous NVMe I/O.
    ParkOutcome park_defer_evicts(SessionPayload&& payload, uint64_t protect_ram_id,
                                  const RamAdmitFn& ram_admit, DeferredSpillList& deferred_evicts,
                                  std::pair<uint64_t, std::shared_ptr<const SessionPayload>>& deferred_direct,
                                  bool allow_sync_fallback = true,
                                  std::size_t max_defer_jobs = (std::numeric_limits<std::size_t>::max)(),
                                  bool* need_drain_out = nullptr) {
        if (payload.ids.empty() || !enabled()) {
            if (need_drain_out) *need_drain_out = false;
            deferred_direct = {0, nullptr};
            return ParkOutcome::Skipped;
        }
        return park_shared_defer_evicts(std::make_shared<SessionPayload>(std::move(payload)),
                                        protect_ram_id, ram_admit, deferred_evicts, deferred_direct,
                                        allow_sync_fallback, max_defer_jobs, need_drain_out);
    }

    /// Park a live GPU/UMA session into Tier-2 RAM with true LRU -> Tier-3 SSD spill-on-eviction cascade.
    /// Oversized sessions (or RAM-disabled / RAM-admit-denied sessions) spill directly to Tier-3 SSD!
    ParkOutcome park(SessionPayload&& payload, uint64_t protect_ram_id = 0,
                     const RamAdmitFn& ram_admit = nullptr) {
        if (payload.ids.empty() || !enabled()) return ParkOutcome::Skipped;
        const std::size_t need = payload.memory_bytes();

        if (touch_if_parked_in_ram(payload.ids, payload.ids.size(), payload.image_spans,
                                   payload.ring_min_pos, protect_ram_id)) {
            return ParkOutcome::AlreadyParked;
        }

        // First try Tier-2 RAM (spilling evicted LRU victims cleanly to Tier-3 SSD!).
        if (ram_enabled() && make_ram_room(need, protect_ram_id, nullptr) && (!ram_admit || ram_admit(need))) {
            RamEntry entry{++next_ram_id_, std::make_shared<SessionPayload>(std::move(payload)), need};
            ram_.push_back(std::move(entry));
            ram_used_ += need;
            ++stats_.ram_parks;
            sync_counters();
            return ParkOutcome::ParkedRam;
        }

        // Oversized or RAM unavailable -> spill directly to Tier-3 NVMe SSD!
        if (ssd_.enabled()) {
            if (spill_payload_to_ssd(payload)) {
                ++stats_.ssd_direct_parks;
                sync_counters();
                return ParkOutcome::SpilledDirectSsd;
            }
        }
        sync_counters();
        return ParkOutcome::Skipped;
    }

    void complete_inflight_evict(uint64_t inflight_id) {
        for (auto it = inflight_ram_.begin(); it != inflight_ram_.end(); ++it) {
            if (it->id == inflight_id) {
                inflight_ram_bytes_ = (inflight_ram_bytes_ >= it->bytes) ? (inflight_ram_bytes_ - it->bytes) : 0;
                inflight_ram_.erase(it);
                sync_counters();
                return;
            }
        }
    }

    /// Always allows at least 1 in-flight spill when idle so progress never stalls even when a single
    /// payload exceeds half of `ram_budget_` (peak DRAM is therefore bounded by `ram_budget_ + 1 payload`).
    bool can_defer_spill(std::size_t extra_bytes) const noexcept {
        if (inflight_ram_.empty()) return true;
        if (ram_budget_ == 0 || extra_bytes > ram_budget_) return false;
        const std::size_t total = ram_used_ + inflight_ram_bytes_;
        return total <= ram_budget_ && extra_bytes <= ram_budget_ - total;
    }

    bool contains_ram_id(uint64_t ram_id) const noexcept {
        if (ram_id == 0) return false;
        for (const auto& e : ram_) if (e.id == ram_id) return true;
        for (const auto& e : inflight_ram_) if (e.id == ram_id) return true;
        return false;
    }

    bool contains_resident_ram_id(uint64_t ram_id) const noexcept {
        if (ram_id == 0) return false;
        for (const auto& e : ram_) if (e.id == ram_id) return true;
        return false;
    }

    std::size_t inflight_ram_count() const noexcept { return inflight_ram_.size(); }
    std::size_t inflight_ram_bytes() const noexcept { return inflight_ram_bytes_; }
    std::size_t ram_resident_bytes() const noexcept { return ram_used_; }

    /// Directly persist a session to Tier-3 SSD (e.g. turn-end snapshot or shutdown save) while keeping
    /// the in-memory Tier-3 index completely consistent.
    bool park_ssd_direct(const SessionPayload& payload) {
        if (!ssd_.enabled() || payload.ids.empty()) return false;
        const bool ok = spill_payload_to_ssd(payload);
        if (ok) ++stats_.ssd_direct_parks;
        sync_counters();
        return ok;
    }

    /// Inspect all currently indexed Tier-3 SSD paths (for diagnostics/tests).
    std::size_t ssd_entry_count() const noexcept { return ssd_index_.size(); }
    std::size_t ram_entry_count() const noexcept { return ram_.size(); }
    std::size_t ram_used_bytes() const noexcept { return ram_used_ + inflight_ram_bytes_; }

private:
    struct RamEntry {
        uint64_t id = 0;
        std::shared_ptr<const SessionPayload> payload;
        std::size_t bytes = 0;
    };

    struct SsdIndexEntry {
        std::filesystem::path path;
        uint64_t model_key = 0;
        uint64_t geometry_key = 0;
        uint32_t kv_format = 0;
        int32_t  ring_min_pos = 0;
        int32_t  rope_delta = 0;
        uint64_t file_bytes = 0;
        uint64_t lru_tick = 0;
        std::vector<int32_t> ids;
        std::vector<SessionImageSpan> image_spans;
    };

    /// Evict oldest non-protected Tier-2 RAM entries until `need` fits in `(ram_max_slots_, ram_budget_)`.
    /// Every evicted RAM victim spills cleanly to Tier-3 SSD instead of being dropped!
    bool make_ram_room(std::size_t need, uint64_t protect_ram_id, DeferredSpillList* deferred_evicts = nullptr,
                       bool allow_sync_fallback = true,
                       std::size_t max_defer_jobs = (std::numeric_limits<std::size_t>::max)(),
                       bool* need_drain_out = nullptr) {
        if (need_drain_out) *need_drain_out = false;
        if (!ram_enabled()) return false;
        std::size_t protected_bytes = 0;
        std::size_t protected_count = 0;
        if (protect_ram_id != 0) {
            for (const auto& e : ram_) {
                if (e.id == protect_ram_id) {
                    protected_bytes = e.bytes;
                    protected_count = 1;
                    break;
                }
            }
        }
        if (protected_count >= ram_max_slots_ || need > ram_budget_ - protected_bytes) return false;

        while (!ram_.empty() && (ram_.size() >= ram_max_slots_ || ram_used_ + need > ram_budget_)) {
            auto victim = ram_.end();
            for (auto it = ram_.begin(); it != ram_.end(); ++it) {
                if (it->id != protect_ram_id) {
                    victim = it;
                    break;
                }
            }
            if (victim == ram_.end()) return false;

            if (ssd_.enabled()) {
                if (deferred_evicts != nullptr && deferred_evicts->size() < max_defer_jobs &&
                    can_defer_spill(victim->bytes)) {
                    deferred_evicts->emplace_back(victim->id, victim->payload);
                    inflight_ram_.push_back(RamEntry{victim->id, victim->payload, victim->bytes});
                    inflight_ram_bytes_ += victim->bytes;
                } else if (deferred_evicts != nullptr && !allow_sync_fallback) {
                    if (need_drain_out) *need_drain_out = true;
                    return false;
                } else if (spill_payload_to_ssd(*victim->payload)) {
                    ++stats_.ram_evict_to_ssd;
                } else {
                    ++stats_.ram_evict_dropped;
                }
            } else {
                ++stats_.ram_evict_dropped;
            }
            ram_used_ -= victim->bytes;
            ram_.erase(victim);
        }
        return ram_.size() < ram_max_slots_ && ram_used_ + need <= ram_budget_;
    }

public:
    /// Phase 1 (locked): scan SSD index, snapshot active restore pins, and enforce LRU capacity before
    /// an unlocked `execute_ssd_write()`.
    bool prepare_ssd_write(const SessionPayload& payload,
                           std::vector<std::filesystem::path>* protected_out = nullptr) {
        if (protected_out) protected_out->clear();
        if (!ssd_.enabled() || payload.ids.empty()) return false;
        ensure_ssd_scanned(payload.model_key, payload.geometry_key, payload.kv_format);

        const uint64_t need_disk = SessionDiskStore::serialized_bytes(payload);
        const std::filesystem::path target_path = ssd_.path_for_record(payload);
        if (need_disk > ssd_.max_bytes()) return false;

        // Deterministic LRU eviction using monotonic `lru_tick` before writing (immune to coarse FS mtime).
        uint64_t target_existing = 0;
        for (const auto& e : ssd_index_) {
            if (e.path == target_path) { target_existing = e.file_bytes; break; }
        }
        const bool replacing = (target_existing > 0);
        uint64_t cur_bytes = 0;
        for (const auto& e : ssd_index_) cur_bytes += e.file_bytes;

        while (!ssd_index_.empty() &&
               ((!replacing && static_cast<int>(ssd_index_.size()) >= ssd_.max_files()) ||
                (cur_bytes - target_existing + need_disk > ssd_.max_bytes()))) {
            auto oldest = ssd_index_.end();
            for (auto it = ssd_index_.begin(); it != ssd_index_.end(); ++it) {
                if (it->path == target_path || is_ssd_pinned(it->path)) continue;
                if (oldest == ssd_index_.end() || it->lru_tick < oldest->lru_tick) oldest = it;
            }
            if (oldest == ssd_index_.end()) break;
            std::error_code ec;
            std::filesystem::remove(oldest->path, ec);
            cur_bytes -= oldest->file_bytes;
            ssd_index_.erase(oldest);
            ++stats_.ssd_evictions;
        }
        const auto live_pins = pinned_ssd_snapshot();
        bool floor_rej = false;
        std::vector<std::filesystem::path> floor_evicted;
        if (!ssd_.ensure_free_floor(need_disk, &floor_rej, &floor_evicted, &live_pins, /*allow_reclaim=*/true)) {
            for (const auto& ep : floor_evicted) {
                if (remove_ssd_index_path(ep)) ++stats_.ssd_evictions;
            }
            if (floor_rej) ++stats_.ssd_floor_rejects;
            sync_counters();
            return false;
        }
        for (const auto& ep : floor_evicted) {
            if (remove_ssd_index_path(ep)) ++stats_.ssd_evictions;
        }
        if (!floor_evicted.empty()) sync_counters();
        if (protected_out) *protected_out = live_pins;
        return true;
    }

    /// Phase 2 (UNLOCKED): write `SessionPayload` directly to SSD with zero copy and no directory scan.
    /// Free-floor reclamation ran under `tier_mu_` in Phase 1 and quota pruning runs under `tier_mu_`
    /// in Phase 3 (`commit_ssd_write`), so unlocked execution never deletes files against stale pins.
    bool execute_ssd_write(const SessionPayload& payload, std::string& out_path_str,
                           bool& floor_rejected, std::vector<std::filesystem::path>& fs_evicted,
                           const std::vector<std::filesystem::path>* protected_paths = nullptr) const {
        return ssd_.save_record(payload, &out_path_str, &floor_rejected, &fs_evicted,
                                /*skip_dir_supersede_scan=*/true, protected_paths,
                                /*skip_prune=*/true, /*skip_floor_reclaim=*/true);
    }

    /// Phase 3 (locked): commit SSD index metadata, supersede older same-chat prefixes, and release
    /// any clean in-flight DRAM rescue copy.
    bool commit_ssd_write(const SessionPayload& payload, bool ok, const std::string& out_path_str,
                          bool floor_rejected, const std::vector<std::filesystem::path>& fs_evicted,
                          bool count_direct_park = false, bool count_evict_to_ssd = false,
                          uint64_t complete_inflight_id = 0) {
        if (complete_inflight_id != 0) complete_inflight_evict(complete_inflight_id);
        for (const auto& ep : fs_evicted) {
            if (remove_ssd_index_path(ep)) ++stats_.ssd_evictions;
        }
        if (!ok) {
            if (floor_rejected) ++stats_.ssd_floor_rejects;
            if (count_evict_to_ssd) ++stats_.ram_evict_dropped;
            sync_counters();
            return false;
        }

        const std::filesystem::path final_path(out_path_str);
        std::error_code ec;
        const uint64_t fsz = std::filesystem::file_size(final_path, ec);
        if (ec) {
            // Published file disappeared before commit: never insert a ghost entry into ssd_index_.
            remove_ssd_index_path(final_path);
            if (count_evict_to_ssd) ++stats_.ram_evict_dropped;
            sync_counters();
            return false;
        }
        const uint64_t actual_bytes = fsz;

        // C2: Replace superseded older SSD files from the SAME chat (strict prefix of payload.ids
        // with matching image spans) unless pinned by an active restore.
        for (auto it = ssd_index_.begin(); it != ssd_index_.end();) {
            if (it->path != final_path &&
                !is_ssd_pinned(it->path) &&
                it->model_key == payload.model_key &&
                it->geometry_key == payload.geometry_key &&
                it->kv_format == payload.kv_format &&
                !it->ids.empty() && it->ids.size() < payload.ids.size() &&
                std::equal(it->ids.begin(), it->ids.end(), payload.ids.begin())) {
                const bool spans_match = it->image_spans.size() <= payload.image_spans.size() &&
                    std::equal(it->image_spans.begin(), it->image_spans.end(), payload.image_spans.begin());
                if (spans_match) {
                    std::error_code rm_ec;
                    if (std::filesystem::remove(it->path, rm_ec) && !rm_ec) ssd_.note_delta_supersede();
                    it = ssd_index_.erase(it);
                    continue;
                }
            }
            ++it;
        }

        bool updated = false;
        for (auto& e : ssd_index_) {
            if (e.path == final_path) {
                e.model_key = payload.model_key;
                e.geometry_key = payload.geometry_key;
                e.kv_format = payload.kv_format;
                e.ring_min_pos = payload.ring_min_pos;
                e.rope_delta = payload.rope_delta;
                e.file_bytes = actual_bytes;
                e.lru_tick = ++ssd_tick_;
                e.ids = payload.ids;
                e.image_spans = payload.image_spans;
                updated = true;
                break;
            }
        }
        if (!updated) {
            SsdIndexEntry ne;
            ne.path = final_path;
            ne.model_key = payload.model_key;
            ne.geometry_key = payload.geometry_key;
            ne.kv_format = payload.kv_format;
            ne.ring_min_pos = payload.ring_min_pos;
            ne.rope_delta = payload.rope_delta;
            ne.file_bytes = actual_bytes;
            ne.lru_tick = ++ssd_tick_;
            ne.ids = payload.ids;
            ne.image_spans = payload.image_spans;
            ssd_index_.push_back(std::move(ne));
        }
        if (count_direct_park) ++stats_.ssd_direct_parks;
        if (count_evict_to_ssd) ++stats_.ram_evict_to_ssd;
        try {
            reconcile_ssd_quota(&final_path);
        } catch (...) {
            sync_counters();
        }
        return true;
    }

private:
    bool spill_payload_to_ssd(const SessionPayload& payload) {
        std::vector<std::filesystem::path> protected_paths;
        if (!prepare_ssd_write(payload, &protected_paths)) return false;
        std::string out_path_str;
        bool floor_rejected = false;
        std::vector<std::filesystem::path> fs_evicted;
        const bool ok = execute_ssd_write(payload, out_path_str, floor_rejected, fs_evicted, &protected_paths);
        return commit_ssd_write(payload, ok, out_path_str, floor_rejected, fs_evicted);
    }

    void ensure_ssd_scanned(uint64_t model_key, uint64_t geom_key, uint32_t kv_format) {
        if (!ssd_.enabled()) return;
        if (scanned_ && scanned_model_key_ == model_key && scanned_geom_key_ == geom_key &&
            scanned_kv_format_ == kv_format) {
            return;
        }
        scanned_ = true;
        scanned_model_key_ = model_key;
        scanned_geom_key_ = geom_key;
        scanned_kv_format_ = kv_format;

        std::error_code ec;
        if (!std::filesystem::exists(ssd_.dir(), ec)) return;

        struct Discovered {
            std::filesystem::path path;
            std::filesystem::file_time_type mtime;
            SessionDiskMeta meta;
            std::vector<int32_t> ids;
            std::vector<SessionImageSpan> spans;
        };
        std::vector<Discovered> found;
        for (const auto& entry : std::filesystem::directory_iterator(ssd_.dir(), ec)) {
            if (ec) break;
            std::error_code e2;
            if (!entry.is_regular_file(e2) || entry.path().extension() != ".stpark") continue;
            bool already = false;
            for (const auto& ex : ssd_index_) {
                if (ex.path == entry.path()) { already = true; break; }
            }
            if (already) continue;
            SessionDiskMeta meta{};
            std::vector<int32_t> ids;
            std::vector<SessionImageSpan> spans;
            if (!SessionDiskStore::peek_metadata(entry.path(), model_key, geom_key, kv_format, meta, ids, spans))
                continue;
            const auto mt = entry.last_write_time(e2);
            found.push_back({entry.path(), mt, meta, std::move(ids), std::move(spans)});
        }
        std::sort(found.begin(), found.end(), [](const Discovered& a, const Discovered& b) {
            return a.mtime < b.mtime;
        });
        for (auto& d : found) {
            SsdIndexEntry ne;
            ne.path = std::move(d.path);
            ne.model_key = d.meta.model_key;
            ne.geometry_key = d.meta.geometry_key;
            ne.kv_format = d.meta.kv_format;
            ne.ring_min_pos = d.meta.ring_min_pos;
            ne.rope_delta = d.meta.rope_delta;
            ne.file_bytes = d.meta.file_bytes;
            ne.lru_tick = ++ssd_tick_;
            ne.ids = std::move(d.ids);
            ne.image_spans = std::move(d.spans);
            ssd_index_.push_back(std::move(ne));
        }
        sync_counters();
    }

    bool remove_ssd_index_path(const std::filesystem::path& path) {
        for (auto it = ssd_index_.begin(); it != ssd_index_.end(); ++it) {
            if (it->path == path) {
                ssd_index_.erase(it);
                return true;
            }
        }
        return false;
    }

    void touch_ssd_index_path(const std::filesystem::path& path) {
        for (auto& e : ssd_index_) {
            if (e.path == path) {
                e.lru_tick = ++ssd_tick_;
                return;
            }
        }
    }

    void sync_counters() noexcept {
        stats_.ram_bytes_used = ram_used_ + inflight_ram_bytes_;
        stats_.inflight_ram_bytes = inflight_ram_bytes_;
        stats_.ram_entries = ram_.size();
        uint64_t sb = 0;
        for (const auto& e : ssd_index_) sb += e.file_bytes;
        stats_.ssd_bytes_used = sb;
        stats_.ssd_entries = ssd_index_.size();
    }

    std::list<RamEntry> ram_;
    std::list<RamEntry> inflight_ram_;
    std::size_t ram_budget_ = 0;
    std::size_t ram_max_slots_ = 4;
    std::size_t ram_used_ = 0;
    std::size_t inflight_ram_bytes_ = 0;
    uint64_t next_ram_id_ = 0;

    SessionDiskStore ssd_;
    std::vector<SsdIndexEntry> ssd_index_;
    std::vector<std::pair<std::filesystem::path, int>> pinned_ssd_paths_;
    uint64_t ssd_tick_ = 0;
    bool scanned_ = false;
    uint64_t scanned_model_key_ = 0;
    uint64_t scanned_geom_key_ = 0;
    uint32_t scanned_kv_format_ = 0;

    Session3TierStats stats_{};
};

/// Bounded asynchronous SSD spill/save writer for `Session3TierManager`.
/// Tracks queued urgent, debounced pending, and active write payload bytes so producers throttle
/// before capturing more sessions whenever SSD writes fall behind the configured RAM budget.
class AsyncSessionSpillWriter {
public:
    static constexpr std::size_t kMaxUrgentJobs = 8;

    using CommitCallback = std::function<void(bool is_evict, int tokens)>;
    using BeforeExecuteHook = std::function<void(const SessionPayload& payload, uint64_t inflight_id)>;
    using EnqueueHook = std::function<void(std::size_t current_urgent_size)>;

    AsyncSessionSpillWriter(std::mutex& tier_mu, Session3TierManager& tier)
        : tier_mu_(tier_mu), tier_(tier) {}

    ~AsyncSessionSpillWriter() { stop(); }

    AsyncSessionSpillWriter(const AsyncSessionSpillWriter&) = delete;
    AsyncSessionSpillWriter& operator=(const AsyncSessionSpillWriter&) = delete;

    void start(std::size_t ram_budget_bytes, int debounce_ms = 1500, CommitCallback on_commit = nullptr) {
        stop();
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            ram_budget_ = ram_budget_bytes;
            debounce_ms_ = debounce_ms >= 0 ? debounce_ms : 0;
            on_commit_ = std::move(on_commit);
            stop_ = false;
            flush_now_ = false;
            reconcile_needed_ = false;
            busy_ = false;
            active_detached_ = false;
            urgent_.clear();
            pending_.reset();
            queued_urgent_bytes_ = 0;
            queued_untracked_bytes_ = 0;
            pending_debounce_bytes_ = 0;
            active_write_bytes_ = 0;
            active_untracked_bytes_ = 0;
            waiting_producers_ = 0;
        }
        thread_ = std::thread([this] { worker_loop(); });
    }

    void stop() {
        flush();
        if (thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(bg_mu_);
                stop_ = true;
                flush_now_ = true;
            }
            cv_.notify_all();
            wait_cv_.notify_all();
            thread_.join();
        }
    }

    bool running() const noexcept { return thread_.joinable(); }

    void set_before_execute_hook(BeforeExecuteHook hook) {
        std::lock_guard<std::mutex> lk(bg_mu_);
        before_exec_hook_ = std::move(hook);
    }

    void set_enqueue_hook_for_test(EnqueueHook hook) {
        std::lock_guard<std::mutex> lk(bg_mu_);
        enqueue_hook_ = std::move(hook);
    }

    /// Request deferred SSD quota reconciliation on the sole background writer (called after restore unpin).
    void request_quota_reconcile() {
        if (!thread_.joinable()) {
            std::lock_guard<std::mutex> tlk(tier_mu_);
            tier_.reconcile_ssd_quota();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            reconcile_needed_ = true;
        }
        cv_.notify_all();
    }

    /// Block the producer (without holding `tier_mu_`) while resident RAM + queued + active write payloads
    /// would exceed the configured RAM budget or urgent queue cap. Always permits at least 1 write when idle
    /// (so peak transient DRAM is bounded by `ram_budget_ + 1 payload`).
    void wait_for_write_budget(std::size_t incoming_bytes, std::size_t resident_ram_bytes = 0) {
        if (!thread_.joinable()) return;
        std::unique_lock<std::mutex> lk(bg_mu_);
        auto within_budget = [&]() -> bool {
            if (stop_) return true;
            if (urgent_.empty() && active_write_bytes_ == 0 && !pending_.has_value()) return true;
            if (urgent_.size() >= kMaxUrgentJobs) return false;
            if (ram_budget_ == 0 || incoming_bytes > ram_budget_ || resident_ram_bytes > ram_budget_) {
                return urgent_.empty() && active_write_bytes_ == 0 && !pending_.has_value();
            }
            const std::size_t live = queued_urgent_bytes_ + pending_debounce_bytes_ + active_write_bytes_;
            return live <= ram_budget_ - resident_ram_bytes &&
                   incoming_bytes <= (ram_budget_ - resident_ram_bytes) - live;
        };
        if (!within_budget()) {
            if (pending_.has_value() && !flush_now_) {
                flush_now_ = true;
                cv_.notify_all();
            }
            ++waiting_producers_;
            wait_cv_.notify_all();
            cv_.wait(lk, within_budget);
            --waiting_producers_;
        }
    }

    /// Wait until at least one producer is actively blocked inside `wait_for_write_budget()` (for deterministic tests).
    void wait_until_producer_blocked() const {
        std::unique_lock<std::mutex> lk(bg_mu_);
        wait_cv_.wait(lk, [&] { return waiting_producers_ > 0 || stop_; });
    }

    /// Remaining urgent queue slots available before reaching `kMaxUrgentJobs` (safe to query outside `tier_mu_`).
    std::size_t available_urgent_slots() const {
        std::lock_guard<std::mutex> lk(bg_mu_);
        return urgent_.size() < kMaxUrgentJobs ? (kMaxUrgentJobs - urgent_.size()) : 0;
    }

    /// Serialize an explicit synchronous direct SSD save through the single worker thread so no
    /// foreground write can ever race an in-flight unlocked `execute_ssd_write()`.
    bool write_sync_direct(std::shared_ptr<const SessionPayload> payload) {
        if (!thread_.joinable() || !payload) return false;
        auto done_flag = std::make_shared<std::atomic<int>>(0);
        const std::size_t bytes = payload->memory_bytes();
        {
            std::unique_lock<std::mutex> lk(bg_mu_);
            if (urgent_.size() >= kMaxUrgentJobs && !stop_) {
                ++waiting_producers_;
                wait_cv_.notify_all();
                cv_.wait(lk, [&] { return stop_ || urgent_.size() < kMaxUrgentJobs; });
                --waiting_producers_;
            }
            if (stop_) return false;
            urgent_.push_back(Job{std::move(payload), 0, bytes, /*is_evict=*/false, done_flag});
            queued_urgent_bytes_ += bytes;
            queued_untracked_bytes_ += bytes;
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(bg_mu_);
        cv_.wait(lk, [&] { return done_flag->load(std::memory_order_acquire) != 0 || stop_; });
        return done_flag->load(std::memory_order_acquire) == 1;
    }

    /// Detach all queued and active urgent jobs from `Session3TierManager::inflight_ram_` accounting
    /// (called before `tier_.clear_ram()`) so `untracked_write_bytes()` keeps reporting their RAM until written.
    void detach_inflight_ids() {
        if (!thread_.joinable()) return;
        std::lock_guard<std::mutex> lk(bg_mu_);
        for (auto& j : urgent_) {
            if (j.inflight_id != 0) {
                j.inflight_id = 0;
                queued_untracked_bytes_ += j.bytes;
            }
        }
        if (busy_ && !active_detached_ && active_untracked_bytes_ == 0 && active_write_bytes_ > 0) {
            active_detached_ = true;
            active_untracked_bytes_ = active_write_bytes_;
        }
    }

    void enqueue_urgent(Session3TierManager::DeferredSpillList& evicts,
                        std::pair<uint64_t, std::shared_ptr<const SessionPayload>>* direct_spill = nullptr) {
        if (evicts.empty() && (direct_spill == nullptr || !direct_spill->second)) return;
        bool any_pushed = false;
        // Declared before bg_mu_ lock so any partial batch wakes the worker even if a later push throws.
        struct NotifyGuard {
            std::condition_variable& cv;
            bool& pushed;
            ~NotifyGuard() { if (pushed) cv.notify_all(); }
        } notify_guard{cv_, any_pushed};
        std::lock_guard<std::mutex> lk(bg_mu_);
        for (auto& ev : evicts) {
            if (!ev.second) continue;
            const std::size_t bytes = ev.second->memory_bytes();
            if (enqueue_hook_) enqueue_hook_(urgent_.size());
            urgent_.push_back(Job{ev.second, ev.first, bytes, /*is_evict=*/true, nullptr});
            queued_urgent_bytes_ += bytes;
            if (ev.first == 0) queued_untracked_bytes_ += bytes;
            ev.first = 0;
            ev.second.reset();
            any_pushed = true;
        }
        if (direct_spill != nullptr && direct_spill->second) {
            const std::size_t bytes = direct_spill->second->memory_bytes();
            if (enqueue_hook_) enqueue_hook_(urgent_.size());
            urgent_.push_back(Job{direct_spill->second, direct_spill->first, bytes, /*is_evict=*/false, nullptr});
            queued_urgent_bytes_ += bytes;
            if (direct_spill->first == 0) queued_untracked_bytes_ += bytes;
            direct_spill->first = 0;
            direct_spill->second.reset();
            any_pushed = true;
        }
    }

    void schedule_debounced(std::shared_ptr<const SessionPayload> payload) {
        if (!thread_.joinable() || !payload) return;
        const std::size_t bytes = payload->memory_bytes();
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            pending_debounce_bytes_ = bytes;
            pending_ = Job{std::move(payload), 0, bytes, /*is_evict=*/false, nullptr};
            due_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(debounce_ms_);
            flush_now_ = (debounce_ms_ == 0);
        }
        cv_.notify_all();
    }

    void cancel_debounced() {
        if (!thread_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            pending_.reset();
            pending_debounce_bytes_ = 0;
            flush_now_ = false;
        }
        cv_.notify_all();
    }

    void flush() {
        if (!thread_.joinable()) return;
        std::unique_lock<std::mutex> lk(bg_mu_);
        if (pending_.has_value()) flush_now_ = true;
        if (pending_.has_value() || !urgent_.empty() || reconcile_needed_) {
            cv_.notify_all();
        }
        cv_.wait(lk, [&] { return urgent_.empty() && !pending_.has_value() && !reconcile_needed_ && !busy_; });
    }

    std::size_t pending_write_bytes() const {
        std::lock_guard<std::mutex> lk(bg_mu_);
        return queued_urgent_bytes_ + pending_debounce_bytes_ + active_write_bytes_;
    }

    /// Bytes held by jobs (`inflight_id == 0`, including debounced, sync-direct, and post-clear detached jobs)
    /// not tracked in `Session3TierManager::inflight_ram_`.
    std::size_t untracked_write_bytes() const {
        std::lock_guard<std::mutex> lk(bg_mu_);
        return pending_debounce_bytes_ + queued_untracked_bytes_ + active_untracked_bytes_;
    }

    std::size_t urgent_queue_size() const {
        std::lock_guard<std::mutex> lk(bg_mu_);
        return urgent_.size();
    }

private:
    struct Job {
        std::shared_ptr<const SessionPayload> payload;
        uint64_t inflight_id = 0;
        std::size_t bytes = 0;
        bool is_evict = false;
        std::shared_ptr<std::atomic<int>> done_flag;
    };

    void worker_loop() {
        auto pop_urgent_locked = [&]() -> std::optional<Job> {
            std::optional<Job> j = std::move(urgent_.front());
            urgent_.pop_front();
            queued_urgent_bytes_ = (queued_urgent_bytes_ >= j->bytes) ? (queued_urgent_bytes_ - j->bytes) : 0;
            if (j->inflight_id == 0) {
                queued_untracked_bytes_ = (queued_untracked_bytes_ >= j->bytes) ? (queued_untracked_bytes_ - j->bytes) : 0;
            }
            active_write_bytes_ = j->bytes;
            active_untracked_bytes_ = (j->inflight_id == 0) ? j->bytes : 0;
            active_detached_ = false;
            busy_ = true;
            return j;
        };
        for (;;) {
            std::optional<Job> job;
            bool do_reconcile = false;
            BeforeExecuteHook hook;
            CommitCallback on_commit;
            {
                std::unique_lock<std::mutex> lk(bg_mu_);
                cv_.wait(lk, [&] { return stop_ || !urgent_.empty() || pending_.has_value() || reconcile_needed_; });
                if (!urgent_.empty()) {
                    job = pop_urgent_locked();
                    hook = before_exec_hook_;
                    on_commit = on_commit_;
                } else if (reconcile_needed_) {
                    reconcile_needed_ = false;
                    do_reconcile = true;
                    busy_ = true;
                } else {
                    if (stop_ && !pending_.has_value()) return;
                    while (!stop_ && !flush_now_ && urgent_.empty() && !reconcile_needed_ && pending_.has_value()) {
                        const auto now = std::chrono::steady_clock::now();
                        if (now >= due_) break;
                        cv_.wait_until(lk, due_);
                    }
                    if (!urgent_.empty()) {
                        job = pop_urgent_locked();
                        hook = before_exec_hook_;
                        on_commit = on_commit_;
                    } else if (reconcile_needed_) {
                        reconcile_needed_ = false;
                        do_reconcile = true;
                        busy_ = true;
                    } else if (pending_.has_value()) {
                        job = std::move(pending_);
                        pending_.reset();
                        pending_debounce_bytes_ = 0;
                        flush_now_ = false;
                        active_write_bytes_ = job->bytes;
                        active_untracked_bytes_ = (job->inflight_id == 0) ? job->bytes : 0;
                        active_detached_ = false;
                        busy_ = true;
                        hook = before_exec_hook_;
                        on_commit = on_commit_;
                    } else {
                        if (stop_) return;
                        continue;
                    }
                }
            }
            if (do_reconcile) {
                try {
                    std::lock_guard<std::mutex> tlk(tier_mu_);
                    tier_.reconcile_ssd_quota();
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "hy4-flash async session quota reconcile failed: %s\n", e.what());
                }
                {
                    std::lock_guard<std::mutex> lk(bg_mu_);
                    busy_ = false;
                }
                cv_.notify_all();
                continue;
            }
            if (job.has_value() && job->payload) {
                bool committed = false;
                try {
                    if (hook) hook(*job->payload, job->inflight_id);
                    bool prepared = false;
                    std::vector<std::filesystem::path> protected_paths;
                    {
                        std::lock_guard<std::mutex> tlk(tier_mu_);
                        prepared = tier_.prepare_ssd_write(*job->payload, &protected_paths);
                    }
                    std::string out_path;
                    bool floor_rej = false;
                    std::vector<std::filesystem::path> fs_evicted;
                    const bool ok = prepared && tier_.execute_ssd_write(*job->payload, out_path, floor_rej,
                                                                        fs_evicted, &protected_paths);
                    uint64_t commit_inflight = job->inflight_id;
                    if (commit_inflight != 0) {
                        std::lock_guard<std::mutex> lk(bg_mu_);
                        if (active_detached_) commit_inflight = 0;
                    }
                    {
                        std::lock_guard<std::mutex> tlk(tier_mu_);
                        committed = tier_.commit_ssd_write(*job->payload, ok, out_path, floor_rej, fs_evicted,
                                                           !job->is_evict, job->is_evict, commit_inflight);
                        if (committed && on_commit) {
                            on_commit(job->is_evict, static_cast<int>(job->payload->ids.size()));
                        }
                    }
                } catch (const std::exception& e) {
                    uint64_t commit_inflight = job->inflight_id;
                    if (commit_inflight != 0) {
                        std::lock_guard<std::mutex> lk(bg_mu_);
                        if (active_detached_) commit_inflight = 0;
                    }
                    if (commit_inflight != 0) {
                        std::lock_guard<std::mutex> tlk(tier_mu_);
                        tier_.complete_inflight_evict(commit_inflight);
                    }
                    std::fprintf(stderr, "hy4-flash async session save failed: %s\n", e.what());
                }
                if (job->done_flag) {
                    job->done_flag->store(committed ? 1 : -1, std::memory_order_release);
                }
                job.reset();
            }
            {
                std::lock_guard<std::mutex> lk(bg_mu_);
                active_write_bytes_ = 0;
                active_untracked_bytes_ = 0;
                active_detached_ = false;
                busy_ = false;
            }
            cv_.notify_all();
        }
    }

    std::mutex& tier_mu_;
    Session3TierManager& tier_;

    mutable std::mutex bg_mu_;
    mutable std::condition_variable cv_;
    mutable std::condition_variable wait_cv_;
    std::deque<Job> urgent_;
    std::optional<Job> pending_;
    std::chrono::steady_clock::time_point due_{};
    std::size_t ram_budget_ = 0;
    std::size_t queued_urgent_bytes_ = 0;
    std::size_t queued_untracked_bytes_ = 0;
    std::size_t pending_debounce_bytes_ = 0;
    std::size_t active_write_bytes_ = 0;
    std::size_t active_untracked_bytes_ = 0;
    std::size_t waiting_producers_ = 0;
    int debounce_ms_ = 1500;
    bool flush_now_ = false;
    bool reconcile_needed_ = false;
    bool stop_ = false;
    bool busy_ = false;
    bool active_detached_ = false;
    CommitCallback on_commit_;
    BeforeExecuteHook before_exec_hook_;
    EnqueueHook enqueue_hook_;
    std::thread thread_;
};

} // namespace strata::hy4_flash
