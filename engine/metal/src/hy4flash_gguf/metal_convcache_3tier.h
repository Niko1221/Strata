// SPDX-License-Identifier: MIT
// metal_convcache_3tier.h - Stage-1 Cleanroom 3-Tier Session Offload Adapter (UMA <-> RAM <-> NVMe SSD)
// for Hy4.1-Flash Apple Silicon Metal (`strata` / `strata_hy4_flash_metal`).
//
// Upgrades Metal `serve.cpp`'s RAM-only `ckpts` LRU vector (which drops older sessions once
// `conv_cache_slots` or `conv_cache_budget` fills) to true 3-tier UMA <-> Host RAM <-> NVMe SSD
// cascading via `Session3TierManager` + `SessionDiskStore` (STHY4PK2):
//   - Serializes `Forward::PrefixState` losslessly:
//       * `rows`  = `sparse_kv` (uint16_t[]) + `idxc` (uint16_t[])
//       * `rings` = `swa_kv` (uint16_t[] 30 x 528 ring buffers)
//       * `meta`  = `used`, `last_tok`, `bad_reported`, `pools_done`, `last_log`, `last_hid`
//   - Preserves G4 image-hash prefix keys (`ids`) + verified `SessionImageSpan` records + SWA ring
//     truncation safety (`swa_truncate_safe`), copy-on-restore, and sub-agent donor protection.
#pragma once

#if __has_include("strata/hy4flash_gguf/session_3tier.hpp")
#include "strata/hy4flash_gguf/session_3tier.hpp"
#else
#include "../../../include/strata/hy4flash_gguf/session_3tier.hpp"
#endif

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::hy4_flash {

/// Packed 56-byte Metal PrefixState header inside `SessionPayload::meta`.
struct MetalPrefixMetaHeader {
    int32_t used = 0;
    int32_t last_tok = -1;
    uint32_t bad_reported = 0;
    uint32_t n_pools_done = 0;
    uint32_t n_last_log = 0;
    uint32_t n_last_hid = 0;
    uint64_t sparse_kv_count = 0;
    uint64_t idxc_count = 0;
    uint64_t dense_pooled_count = 0;
    int32_t mrope_delta = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(MetalPrefixMetaHeader) == 56, "MetalPrefixMetaHeader must stay packed (56 bytes)");

/// Unified 3-tier UMA <-> RAM <-> NVMe SSD session cache for Hy4.1-Flash Metal.
/// Templated on `ForwardT` / `PrefixStateT` so it binds directly to `strata::hy4_flash::Forward`
/// and `Forward::PrefixState` in Stage 2 while remaining 100% unit-testable on non-macOS hosts.
class MetalConvCache3Tier {
public:
    bool on = false;
    bool ssd_on = false;
    bool ram_park_on = false;
    std::string dir;
    int min_tokens = 64;

    struct Pick {
        Session3TierManager::Tier tier = Session3TierManager::Tier::None;
        int matched_tokens = 0;
        uint64_t ram_id = 0;
        std::filesystem::path ssd_path;
        bool valid() const noexcept { return tier != Session3TierManager::Tier::None && matched_tokens > 0; }
    };

    MetalConvCache3Tier() = default;
    ~MetalConvCache3Tier() { stop_bg_worker(); }
    MetalConvCache3Tier(const MetalConvCache3Tier&) = delete;
    MetalConvCache3Tier& operator=(const MetalConvCache3Tier&) = delete;

    bool init(const std::string& model_path, uint32_t swa_ring_len, int sliding_window,
              int n_layers, int hidden_dim, int kv_lora, int idx_dim,
              const std::string& ssd_dir, double ssd_gib = 32.0, int ssd_max_files = 64,
              std::size_t ram_budget_bytes = 2048ull << 20, int ram_slots = 4, int min_tok = 64,
              uint64_t ssd_min_free_bytes = SessionDiskStore::kDefaultMinFreeBytes, uint32_t idxc_cols = 2u) {
        ring_len_ = swa_ring_len;
        sliding_window_ = sliding_window;
        min_tokens = std::max(1, min_tok);
        model_key_ = session_hash_string(model_path.empty() ? std::string("hy4-metal") : model_path);
        const uint64_t gvals[] = {
            0x4D544C3354494553ULL,  // "MTL3TIES" (v2 with dense_pooled + mrope_delta)
            static_cast<uint64_t>(n_layers), static_cast<uint64_t>(hidden_dim),
            static_cast<uint64_t>(kv_lora), static_cast<uint64_t>(idx_dim),
            static_cast<uint64_t>(swa_ring_len), static_cast<uint64_t>(sliding_window),
            static_cast<uint64_t>(idxc_cols)
        };
        geom_key_ = session_fnv1a_update(session_fnv1a_init(), gvals, sizeof(gvals));
        kv_fmt_key_ = 1u;  // Metal FP16 MLA KV

        std::string resolved_dir = ssd_dir;
        if (resolved_dir.empty()) {
            resolved_dir = session_disk_detail::session_getenv("STRATA_HY4_FLASH_SESSION_DIR");
            if (resolved_dir.empty()) resolved_dir = default_session_cache_dir();
        }
        if (is_session_dir_disabled(resolved_dir) || ssd_gib <= 0.0 || ssd_max_files <= 0) {
            resolved_dir.clear();
        }
        dir = resolved_dir;

        Session3TierConfig cfg{};
        cfg.ram_budget_bytes = ram_budget_bytes;
        cfg.ram_max_slots = (ram_slots > 0) ? static_cast<std::size_t>(ram_slots) : 0;
        cfg.ssd_dir = resolved_dir;
        cfg.ssd_max_bytes = resolved_dir.empty() ? 0 : static_cast<uint64_t>(ssd_gib * double(1ull << 30));
        cfg.ssd_max_files = std::max(1, ssd_max_files);
        cfg.ssd_min_free_bytes = ssd_min_free_bytes;
        tier_.configure(cfg);

        ram_park_on = tier_.ram_enabled();
        ssd_on = tier_.ssd_enabled();
        on = tier_.enabled();
        return true;
    }

    static bool swa_truncate_safe(int state_len, int target_len, uint32_t ring_len, int sliding_window) noexcept {
        if (target_len <= 0 || target_len > state_len) return false;
        if (ring_len == 0u || state_len <= static_cast<int>(ring_len)) return true;
        const int slack = static_cast<int>(ring_len) - sliding_window;
        return (state_len - target_len) <= slack;
    }

    /// Pack a Metal `Forward::PrefixState` into a backend-agnostic `SessionPayload` (STHY4PK2-ready).
    template <class PrefixStateT>
    SessionPayload pack_state(const std::vector<int32_t>& keys, const PrefixStateT& st,
                              const std::vector<SessionImageSpan>& image_spans = {},
                              const std::vector<uint16_t>& expert_heat = {},
                              int32_t mrope_delta = 0) const {
        SessionPayload p;
        p.kv_format = kv_fmt_key_;
        p.model_key = model_key_;
        p.geometry_key = geom_key_;
        p.ring_min_pos = (ring_len_ > 0u && st.used > static_cast<int32_t>(ring_len_))
            ? (st.used - static_cast<int32_t>(ring_len_)) : 0;
        p.ids = keys;
        for (const auto& sp : image_spans) {
            if (sp.start + sp.rows <= st.used) p.image_spans.push_back(sp);
        }
        p.heat = expert_heat;

        const std::size_t sp_bytes = st.sparse_kv.size() * sizeof(uint16_t);
        const std::size_t ix_bytes = st.idxc.size() * sizeof(uint16_t);
        const std::size_t dp_bytes = st.dense_pooled.size() * sizeof(uint16_t);
        p.rows.resize(sp_bytes + ix_bytes + dp_bytes);
        if (sp_bytes > 0) std::memcpy(p.rows.data(), st.sparse_kv.data(), sp_bytes);
        if (ix_bytes > 0) std::memcpy(p.rows.data() + sp_bytes, st.idxc.data(), ix_bytes);
        if (dp_bytes > 0) std::memcpy(p.rows.data() + sp_bytes + ix_bytes, st.dense_pooled.data(), dp_bytes);

        const std::size_t sw_bytes = st.swa_kv.size() * sizeof(uint16_t);
        p.rings.resize(sw_bytes);
        if (sw_bytes > 0) std::memcpy(p.rings.data(), st.swa_kv.data(), sw_bytes);

        MetalPrefixMetaHeader mh{};
        mh.used = st.used;
        mh.last_tok = st.last_tok;
        mh.bad_reported = st.bad_reported;
        mh.n_pools_done = static_cast<uint32_t>(st.pools_done.size());
        mh.n_last_log = static_cast<uint32_t>(st.last_log.size());
        mh.n_last_hid = static_cast<uint32_t>(st.last_hid.size());
        mh.sparse_kv_count = st.sparse_kv.size();
        mh.idxc_count = st.idxc.size();
        mh.dense_pooled_count = st.dense_pooled.size();
        mh.mrope_delta = mrope_delta;

        const std::size_t pd_b = st.pools_done.size() * sizeof(int32_t);
        const std::size_t ll_b = st.last_log.size() * sizeof(float);
        const std::size_t lh_b = st.last_hid.size() * sizeof(float);
        p.meta.resize(sizeof(MetalPrefixMetaHeader) + pd_b + ll_b + lh_b);
        std::size_t off = 0;
        std::memcpy(p.meta.data() + off, &mh, sizeof(mh)); off += sizeof(mh);
        if (pd_b > 0) { std::memcpy(p.meta.data() + off, st.pools_done.data(), pd_b); off += pd_b; }
        if (ll_b > 0) { std::memcpy(p.meta.data() + off, st.last_log.data(), ll_b); off += ll_b; }
        if (lh_b > 0) { std::memcpy(p.meta.data() + off, st.last_hid.data(), lh_b); off += lh_b; }
        return p;
    }

    /// Unpack a verified `SessionPayload` back into a Metal `Forward::PrefixState` with full bounds checks.
    template <class PrefixStateT>
    static bool unpack_state(const SessionPayload& p, PrefixStateT& out, int32_t* mrope_delta_out = nullptr) {
        if (p.meta.size() < sizeof(MetalPrefixMetaHeader)) return false;
        MetalPrefixMetaHeader mh{};
        std::memcpy(&mh, p.meta.data(), sizeof(mh));
        if (mh.used <= 0) return false;

        const std::size_t pd_b = static_cast<std::size_t>(mh.n_pools_done) * sizeof(int32_t);
        const std::size_t ll_b = static_cast<std::size_t>(mh.n_last_log) * sizeof(float);
        const std::size_t lh_b = static_cast<std::size_t>(mh.n_last_hid) * sizeof(float);
        if (p.meta.size() != sizeof(MetalPrefixMetaHeader) + pd_b + ll_b + lh_b) return false;
        if ((p.rings.size() % sizeof(uint16_t)) != 0) return false;
        const std::size_t sp_b = static_cast<std::size_t>(mh.sparse_kv_count) * sizeof(uint16_t);
        const std::size_t ix_b = static_cast<std::size_t>(mh.idxc_count) * sizeof(uint16_t);
        const std::size_t dp_b = static_cast<std::size_t>(mh.dense_pooled_count) * sizeof(uint16_t);
        if (p.rows.size() != sp_b + ix_b + dp_b) return false;

        PrefixStateT st{};
        st.used = mh.used;
        st.last_tok = mh.last_tok;
        st.bad_reported = mh.bad_reported;
        st.pools_done.resize(mh.n_pools_done);
        st.last_log.resize(mh.n_last_log);
        st.last_hid.resize(mh.n_last_hid);
        std::size_t off = sizeof(MetalPrefixMetaHeader);
        if (pd_b > 0) { std::memcpy(st.pools_done.data(), p.meta.data() + off, pd_b); off += pd_b; }
        if (ll_b > 0) { std::memcpy(st.last_log.data(), p.meta.data() + off, ll_b); off += ll_b; }
        if (lh_b > 0) { std::memcpy(st.last_hid.data(), p.meta.data() + off, lh_b); off += lh_b; }

        st.sparse_kv.resize(static_cast<std::size_t>(mh.sparse_kv_count));
        st.idxc.resize(static_cast<std::size_t>(mh.idxc_count));
        st.dense_pooled.resize(static_cast<std::size_t>(mh.dense_pooled_count));
        st.swa_kv.resize(p.rings.size() / sizeof(uint16_t));
        if (sp_b > 0) std::memcpy(st.sparse_kv.data(), p.rows.data(), sp_b);
        if (ix_b > 0) std::memcpy(st.idxc.data(), p.rows.data() + sp_b, ix_b);
        if (dp_b > 0) std::memcpy(st.dense_pooled.data(), p.rows.data() + sp_b + ix_b, dp_b);
        if (!p.rings.empty()) std::memcpy(st.swa_kv.data(), p.rings.data(), p.rings.size());

        if (mrope_delta_out) *mrope_delta_out = mh.mrope_delta;
        out = std::move(st);
        return true;
    }

    /// Wait for any in-flight background session save (X3) to finish cleanly.
    void flush_async() {
        std::unique_lock<std::mutex> lk(bg_mu_);
        bg_cv_done_.wait(lk, [&] { return !bg_busy_ && !bg_has_pending_; });
    }

    /// X3: Park a live Metal `Forward` state asynchronously on a dedicated background writer thread!
    /// Takes a snapshot of `PrefixState` on the caller thread, then performs `pack_state()`, FNV-1a hashing,
    /// RAM LRU spillover, and atomic NVMe SSD `STHY4PK2` write + `fsync` completely off the decode/serve path.
    /// If another save is already queued, coalesces to the newer snapshot so rapid turns never back up!
    template <class ForwardT, class PrefixStateT = typename ForwardT::PrefixState>
    bool park_async(const ForwardT& fw, const std::vector<int32_t>& keys, uint64_t protect_id = 0,
                    const std::vector<SessionImageSpan>& image_spans = {},
                    const std::vector<uint16_t>& expert_heat = {},
                    int32_t mrope_delta = 0) {
        if (!on || static_cast<int>(keys.size()) < min_tokens) return false;
        auto st = std::make_shared<PrefixStateT>();
        if (!fw.checkpoint_save(*st, static_cast<int32_t>(keys.size()))) return false;
        ensure_bg_worker();
        auto job = [this, st = std::move(st), keys, protect_id, image_spans, expert_heat, mrope_delta]() {
            SessionPayload payload = pack_state(keys, *st, image_spans, expert_heat, mrope_delta);
            std::lock_guard<std::mutex> tlk(tier_mu_);
            tier_.park(std::move(payload), protect_id);
        };
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_pending_job_ = std::move(job);
            bg_has_pending_ = true;
            ++async_parks_enqueued_;
        }
        bg_cv_work_.notify_one();
        return true;
    }

    /// Synchronous park (kept for unit tests and immediate flush paths).
    template <class ForwardT, class PrefixStateT = typename ForwardT::PrefixState>
    bool park(const ForwardT& fw, const std::vector<int32_t>& keys, uint64_t protect_id = 0,
              const std::vector<SessionImageSpan>& image_spans = {},
              const std::vector<uint16_t>& expert_heat = {},
              int32_t mrope_delta = 0) {
        if (!on || static_cast<int>(keys.size()) < min_tokens) return false;
        flush_async();
        PrefixStateT st{};
        if (!fw.checkpoint_save(st, static_cast<int32_t>(keys.size()))) return false;
        SessionPayload payload = pack_state(keys, st, image_spans, expert_heat, mrope_delta);
        std::lock_guard<std::mutex> tlk(tier_mu_);
        const auto outcome = tier_.park(std::move(payload), protect_id);
        return outcome == Session3TierManager::ParkOutcome::ParkedRam ||
               outcome == Session3TierManager::ParkOutcome::SpilledDirectSsd ||
               outcome == Session3TierManager::ParkOutcome::AlreadyParked;
    }

    /// Find best SWA-safe, image-span-safe donor across Tier-2 RAM and Tier-3 NVMe SSD.
    Pick find_best(const std::vector<int32_t>& key_ids,
                   const std::vector<SessionImageSpan>& prompt_images = {},
                   int min_prefix = 0) {
        Pick out;
        if (!on || key_ids.size() < 2) return out;
        flush_async();
        std::lock_guard<std::mutex> tlk(tier_mu_);
        const int floor_prefix = std::max(min_prefix, min_tokens - 1);
        auto swa_check = [&](int32_t /*ring_min_pos*/, int stored_tokens, int target_tokens) -> bool {
            return swa_truncate_safe(stored_tokens, target_tokens, ring_len_, sliding_window_);
        };
        const auto m = tier_.find_best(model_key_, geom_key_, kv_fmt_key_, key_ids, prompt_images,
                                       1, floor_prefix, swa_check);
        if (m.tier != Session3TierManager::Tier::None) {
            out.tier = m.tier;
            out.matched_tokens = m.matched_tokens;
            out.ram_id = m.ram_id;
            out.ssd_path = m.ssd_path;
        }
        return out;
    }

    /// Restore a matched donor into Metal `Forward` (rolling back SWA rings if `matched_tokens < stored_len`).
    /// Also returns persisted `image_spans_out` (X11) so follow-up turns preserve vision span history across saves!
    template <class ForwardT, class PrefixStateT = typename ForwardT::PrefixState>
    bool restore(ForwardT& fw, const Pick& p, std::vector<uint16_t>* heat_out = nullptr,
                 int32_t* mrope_delta_out = nullptr,
                 std::vector<SessionImageSpan>* image_spans_out = nullptr) {
        if (!p.valid()) return false;
        flush_async();
        std::lock_guard<std::mutex> tlk(tier_mu_);
        const SessionPayload* src_ptr = nullptr;
        SessionPayload ssd_loaded;
        if (p.tier == Session3TierManager::Tier::Ram) {
            src_ptr = tier_.restore_ram(p.ram_id);
            if (!src_ptr) return false;
        } else if (p.tier == Session3TierManager::Tier::Ssd) {
            if (!tier_.restore_ssd(p.ssd_path, model_key_, geom_key_, kv_fmt_key_, ssd_loaded)) return false;
            src_ptr = &ssd_loaded;
        } else {
            return false;
        }
        PrefixStateT st{};
        if (!unpack_state(*src_ptr, st, mrope_delta_out)) return false;
        if (!fw.checkpoint_restore(st)) return false;
        if (p.matched_tokens < st.used) fw.rollback_swa(p.matched_tokens);
        if (heat_out) *heat_out = src_ptr->heat;
        if (image_spans_out) *image_spans_out = src_ptr->image_spans;
        return true;
    }

    const Session3TierStats& stats() const noexcept { return tier_.stats(); }
    std::string telemetry_info_line() {
        std::lock_guard<std::mutex> tlk(tier_mu_);
        return tier_.telemetry_info_line();
    }
    uint64_t async_parks_enqueued() const noexcept { return async_parks_enqueued_; }
    Session3TierManager& manager() noexcept { return tier_; }
    void clear_ram() {
        flush_async();
        std::lock_guard<std::mutex> tlk(tier_mu_);
        tier_.clear_ram();
    }

private:
    void ensure_bg_worker() {
        std::lock_guard<std::mutex> lk(bg_mu_);
        if (bg_started_) return;
        bg_stop_ = false;
        bg_started_ = true;
        bg_thread_ = std::thread([this] {
            for (;;) {
                std::function<void()> job;
                {
                    std::unique_lock<std::mutex> lk(bg_mu_);
                    bg_cv_work_.wait(lk, [&] { return bg_stop_ || bg_has_pending_; });
                    if (bg_stop_ && !bg_has_pending_) return;
                    job = std::move(bg_pending_job_);
                    bg_has_pending_ = false;
                    bg_busy_ = true;
                }
                if (job) job();
                {
                    std::lock_guard<std::mutex> lk(bg_mu_);
                    bg_busy_ = false;
                }
                bg_cv_done_.notify_all();
            }
        });
    }

    void stop_bg_worker() {
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            if (!bg_started_) return;
            bg_stop_ = true;
        }
        bg_cv_work_.notify_all();
        if (bg_thread_.joinable()) bg_thread_.join();
        std::lock_guard<std::mutex> lk(bg_mu_);
        bg_started_ = false;
        bg_busy_ = false;
        bg_has_pending_ = false;
    }

    Session3TierManager tier_;
    mutable std::mutex tier_mu_;
    std::mutex bg_mu_;
    std::condition_variable bg_cv_work_;
    std::condition_variable bg_cv_done_;
    std::thread bg_thread_;
    std::function<void()> bg_pending_job_;
    bool bg_started_ = false;
    bool bg_stop_ = false;
    bool bg_busy_ = false;
    bool bg_has_pending_ = false;
    uint64_t async_parks_enqueued_ = 0;
    uint32_t ring_len_ = 528;
    int sliding_window_ = 512;
    uint64_t model_key_ = 0;
    uint64_t geom_key_ = 0;
    uint32_t kv_fmt_key_ = 1;
};

}  // namespace strata::hy4_flash
