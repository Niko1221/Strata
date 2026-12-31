// SPDX-License-Identifier: MIT
// sy_convcache_3tier.h - Stage-1 Cleanroom 3-Tier Session Offload Adapter (VRAM <-> RAM <-> NVMe SSD)
// for Hy4.1-Flash Intel Arc SYCL (`strata-hy4-sycl`).
//
// Wraps `Session3TierManager` + `SessionDiskStore` (STHY4PK2) to match SYCL `hy4s::Runner`'s exact layout:
//   - 30 SWA ring KV buffers (`r.kcache[il]`, `mla_cache_bytes_fmt(r.ring, r.kv_fmt)` bytes each)
//     + optional prompt-end SWA ring checkpoint (`ck_pos` / `ck_buf` upgrading `SySwaCheckpoint`)
//   - 12 sparse MLA KV buffers (`r.kcache_host[il]` when `r.kv_resident_on` else `r.kcache[il]`,
//     syncing hot VRAM window `r.kcache_res[il]` `[0..min(start, r.kv_resident_cells))` on restore!)
//   - 12 sparse IndexPool `ivg[il]` rings (`r.iring * 256 * 2` B) and `pooled[il]` tables (`(n/4 + 1) * 128 * 2` B)
//   - Full vision `SessionImageSpan` persistence + 42 KB expert heat carry + zero-env telemetry!
#pragma once

#if __has_include("strata/hy4flash_gguf/session_3tier.hpp")
#include "strata/hy4flash_gguf/session_3tier.hpp"
#else
#include "../../../include/strata/hy4flash_gguf/session_3tier.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace hy4s {

/// Packed 24-byte SYCL-specific session metadata persisted inside `SessionPayload::meta`.
struct SyConvMeta {
    int32_t nring = 1;
    int32_t ring_pos[2] = {-1, -1};
    int32_t ring_slots = 0;
    int32_t iring = 0;
    int32_t kv_fmt = 0;
};
static_assert(sizeof(SyConvMeta) == 24, "SyConvMeta must stay packed (24 bytes)");

namespace sy_conv3tier_detail {

inline std::size_t slot_bytes_for_fmt(int kv_fmt) noexcept {
    // Matches sy_xe2_mla.hpp: KV_FP16=0 (1152 B), KV_Q8_0=1 (672 B), KV_Q4_0=2 (416 B).
    if (kv_fmt == 1) return 16u * 34u + 64u * 2u;  // 672
    if (kv_fmt == 2) return 16u * 18u + 64u * 2u;  // 416
    return 576u * 2u;                              // 1152
}

template <class CopyD2H, class CopyH2D, class WaitFn>
struct TransferOps {
    CopyD2H d2h;
    CopyH2D h2d;
    WaitFn wait;
};

}  // namespace sy_conv3tier_detail

/// Unified 3-tier session cache for Hy4.1-Flash Intel Arc SYCL.
/// Accepts explicit `(d2h, h2d, wait)` callbacks (defaulting to SYCL `hy4s::d2h`/`hy4s::h2d`/`hy4s::wait`
/// when compiled under SYCL, or `std::memcpy` in host unit-test mode).
class SyConvCache3Tier {
public:
    static constexpr std::size_t IVG_ROW_BYTES = 256u * 2u;
    static constexpr std::size_t POOL_ROW_BYTES = 128u * 2u;

    bool on = false;
    bool rewind_on = false;
    bool ssd_on = false;
    bool ram_park_on = false;
    std::string dir;
    int min_tokens = 256;
    int ck_pos = -1;

    struct Pick {
        strata::hy4_flash::Session3TierManager::Tier tier =
            strata::hy4_flash::Session3TierManager::Tier::None;
        int start = 0;
        uint64_t id = 0;
        std::filesystem::path ssd_path;
        bool valid() const noexcept { return tier != strata::hy4_flash::Session3TierManager::Tier::None && start > 0; }
    };

    SyConvCache3Tier() = default;
    SyConvCache3Tier(const SyConvCache3Tier&) = delete;
    SyConvCache3Tier& operator=(const SyConvCache3Tier&) = delete;

    template <class RunnerT>
    bool init(const RunnerT& r, const std::string& ssd_dir, double ssd_gib = 32.0,
              int ssd_max_files = 64, double ram_mib = -1.0, int ram_slots = 4,
              int min_tok = 256, const std::string& model_path = "",
              uint64_t ssd_min_free_bytes = strata::hy4_flash::SessionDiskStore::kDefaultMinFreeBytes,
              double avail_ram_gb = -1.0) {
        min_tokens = std::max(4, min_tok);
        if (!init_geometry_(r, model_path)) return false;
        ck_buf_.assign(ring_set_bytes_(), 0);
        rewind_on = !ck_buf_.empty();
        ck_pos = -1;

        std::string resolved_dir = ssd_dir;
        if (resolved_dir.empty()) {
            resolved_dir = strata::hy4_flash::session_disk_detail::session_getenv("STRATA_HY4_FLASH_SESSION_DIR");
            if (resolved_dir.empty()) resolved_dir = strata::hy4_flash::default_session_cache_dir();
        }
        if (strata::hy4_flash::is_session_dir_disabled(resolved_dir) || ssd_gib <= 0.0 || ssd_max_files <= 0) {
            resolved_dir.clear();
        }
        dir = resolved_dir;

        // Auto-size Tier-2 Host RAM budget when ram_mib < 0 (respecting >= 2.5 GiB free host RAM floor).
        double eff_ram_mib = ram_mib;
        if (eff_ram_mib < 0.0) {
            if (avail_ram_gb > 2.5) {
                const double usable_mib = (avail_ram_gb - 2.5) * 1024.0 * 0.25;
                eff_ram_mib = std::clamp(usable_mib, 512.0, 4096.0);
            } else if (avail_ram_gb >= 0.0) {
                eff_ram_mib = 0.0;  // Tight RAM: bypass RAM tier and spill directly to Tier-3 NVMe SSD!
            } else {
                eff_ram_mib = 2048.0;
            }
        }

        strata::hy4_flash::Session3TierConfig cfg{};
        cfg.ram_budget_bytes = (eff_ram_mib > 0.0) ? static_cast<std::size_t>(eff_ram_mib * 1048576.0) : 0;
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

    void set_ram_admit(strata::hy4_flash::Session3TierManager::RamAdmitFn fn) {
        ram_admit_ = std::move(fn);
    }

    int rewind_limit() const noexcept { return std::max(0, ring_ - window_ - 32); }

    template <class SpanT>
    int start_for(int lcp, int P, int T0, const std::vector<SpanT>& spans) const {
        if (P <= 0 || lcp <= 0) return -1;
        int s = std::min(lcp, P);
        if (s >= T0) s = T0 - 1;
        // Clamp across image spans so no image is split in half, and 4-token align for IndexPool.
        bool changed = true;
        while (changed && s > 0) {
            changed = false;
            for (const auto& sp : spans) {
                if (s > sp.start && s < sp.start + sp.rows) {
                    s = sp.start;
                    changed = true;
                }
            }
            const int aligned = (s / 4) * 4;
            if (aligned != s) {
                s = aligned;
                changed = true;
            }
        }
        if (s <= 0 || P - s > rewind_limit()) return -1;
        return s;
    }

    template <class RunnerT, class CopyD2H, class WaitFn>
    void save_swa_checkpoint(const RunnerT& r, int pos, CopyD2H&& copy_d2h, WaitFn&& sync_fn) {
        if (!rewind_on || ck_buf_.empty()) return;
        sync_fn();
        const std::size_t rb = ring_bytes_();
        for (std::size_t k = 0; k < swa_layers_.size(); ++k) {
            copy_d2h(ck_buf_.data() + k * rb, r.kcache[static_cast<std::size_t>(swa_layers_[k])], rb);
        }
        sync_fn();
        ck_pos = pos;
    }

    template <class RunnerT, class CopyH2D, class WaitFn>
    void restore_swa_checkpoint(RunnerT& r, CopyH2D&& copy_h2d, WaitFn&& sync_fn) const {
        if (!rewind_on || ck_buf_.empty()) return;
        sync_fn();
        const std::size_t rb = ring_bytes_();
        for (std::size_t k = 0; k < swa_layers_.size(); ++k) {
            copy_h2d(r.kcache[static_cast<std::size_t>(swa_layers_[k])], ck_buf_.data() + k * rb, rb);
        }
        sync_fn();
    }

    /// Find best 4-token-aligned, image-span-safe donor across Tier-2 RAM and Tier-3 NVMe SSD.
    Pick best(const std::vector<int32_t>& key_ids,
              const std::vector<strata::hy4_flash::SessionImageSpan>& prompt_images = {},
              int min_prefix = 0) {
        Pick out;
        if (!on || key_ids.size() < 2) return out;
        auto swa_check = [&](int32_t ring_min_pos, int stored_tokens, int target_tokens) -> bool {
            if (target_tokens <= 0 || target_tokens > stored_tokens) return false;
            return ring_min_pos <= std::max(0, target_tokens - std::max(0, window_ - 1));
        };
        const auto m = tier_.find_best(model_key_, geom_key_, static_cast<uint32_t>(kv_fmt_),
                                       key_ids, prompt_images, 4, min_prefix, swa_check);
        if (m.tier != strata::hy4_flash::Session3TierManager::Tier::None) {
            out.tier = m.tier;
            out.start = m.matched_tokens;
            out.id = m.ram_id;
            out.ssd_path = m.ssd_path;
        }
        return out;
    }

    /// Park live SYCL KV (30 SWA rings + 12 sparse MLA blocks + 12 indexer ivg rings & pooled keys + images + heat).
    template <class RunnerT, class CopyD2H, class WaitFn>
    bool park(const RunnerT& r, const std::vector<int32_t>& key_tok, int fwd,
              CopyD2H&& copy_d2h, WaitFn&& sync_fn, uint64_t protect_id = 0,
              const std::vector<strata::hy4_flash::SessionImageSpan>& live_images = {},
              const std::vector<uint16_t>& expert_heat = {}) {
        const int aligned_fwd = (fwd / 4) * 4;
        if (!on || aligned_fwd < min_tokens || static_cast<int>(key_tok.size()) < aligned_fwd) return false;
        sync_fn();

        strata::hy4_flash::SessionPayload payload;
        payload.kv_format = static_cast<uint32_t>(kv_fmt_);
        payload.model_key = model_key_;
        payload.geometry_key = geom_key_;
        payload.ring_min_pos = std::max(0, aligned_fwd - std::max(0, ring_ - 32));
        payload.ids.assign(key_tok.begin(), key_tok.begin() + aligned_fwd);
        for (const auto& sp : live_images) {
            if (sp.start + sp.rows <= aligned_fwd) payload.image_spans.push_back(sp);
        }
        payload.heat = expert_heat;

        SyConvMeta meta{};
        meta.nring = 1;
        meta.ring_pos[0] = aligned_fwd;
        meta.ring_pos[1] = -1;
        meta.ring_slots = ring_;
        meta.iring = iring_;
        meta.kv_fmt = kv_fmt_;
        const bool have_ck = (ck_pos > 0 && ck_pos < aligned_fwd && !ck_buf_.empty());
        if (have_ck) {
            meta.nring = 2;
            meta.ring_pos[1] = ck_pos;
            payload.ring_min_pos = std::min(payload.ring_min_pos, std::max(0, ck_pos - std::max(0, ring_ - 32)));
        }
        payload.meta.resize(sizeof(SyConvMeta));
        std::memcpy(payload.meta.data(), &meta, sizeof(SyConvMeta));

        // 1. Capture 30 SWA rings (+ optional prompt-end ring set) + 12 sparse indexer ivg rings into payload.rings
        const std::size_t rsb = ring_set_bytes_();
        const std::size_t ivg_b = static_cast<std::size_t>(iring_) * IVG_ROW_BYTES;
        payload.rings.resize(static_cast<std::size_t>(meta.nring) * rsb + sparse_layers_.size() * ivg_b);
        const std::size_t rb = ring_bytes_();
        for (std::size_t k = 0; k < swa_layers_.size(); ++k) {
            copy_d2h(payload.rings.data() + k * rb, r.kcache[static_cast<std::size_t>(swa_layers_[k])], rb);
        }
        if (have_ck) {
            std::memcpy(payload.rings.data() + rsb, ck_buf_.data(), rsb);
        }
        std::size_t ivg_off = static_cast<std::size_t>(meta.nring) * rsb;
        for (int il : sparse_layers_) {
            copy_d2h(payload.rings.data() + ivg_off, r.ivg[static_cast<std::size_t>(il)], ivg_b);
            ivg_off += ivg_b;
        }

        // 2. Capture 12 sparse MLA KV rows + 12 sparse IndexPool pooled tables into payload.rows
        const std::size_t kv_b = static_cast<std::size_t>(aligned_fwd) * slot_bytes_;
        const std::size_t pool_b = static_cast<std::size_t>(aligned_fwd / 4 + 1) * POOL_ROW_BYTES;
        payload.rows.resize(sparse_layers_.size() * (kv_b + pool_b));
        std::size_t row_off = 0;
        for (int il : sparse_layers_) {
            const void* kv_src = (r.kv_resident_on && !r.kcache_host.empty() && r.kcache_host[static_cast<std::size_t>(il)])
                ? static_cast<const void*>(r.kcache_host[static_cast<std::size_t>(il)])
                : static_cast<const void*>(r.kcache[static_cast<std::size_t>(il)]);
            if (r.kv_resident_on && !r.kcache_host.empty() && r.kcache_host[static_cast<std::size_t>(il)]) {
                std::memcpy(payload.rows.data() + row_off, kv_src, kv_b);
            } else {
                copy_d2h(payload.rows.data() + row_off, kv_src, kv_b);
            }
            row_off += kv_b;
            copy_d2h(payload.rows.data() + row_off, r.pooled[static_cast<std::size_t>(il)], pool_b);
            row_off += pool_b;
        }
        sync_fn();

        const auto outcome = tier_.park(std::move(payload), protect_id, ram_admit_);
        return outcome == strata::hy4_flash::Session3TierManager::ParkOutcome::ParkedRam ||
               outcome == strata::hy4_flash::Session3TierManager::ParkOutcome::SpilledDirectSsd ||
               outcome == strata::hy4_flash::Session3TierManager::ParkOutcome::AlreadyParked;
    }

    /// Restore a matched session from Tier-2 RAM or Tier-3 NVMe SSD back into SYCL Runner
    /// (updating both authoritative `kcache_host` and hot VRAM `kcache_res` when `--kv-resident` is active!).
    template <class RunnerT, class CopyH2D, class WaitFn>
    bool restore(RunnerT& r, const Pick& p, CopyH2D&& copy_h2d, WaitFn&& sync_fn,
                 std::string& err, std::vector<uint16_t>* heat_out = nullptr) {
        if (!p.valid()) {
            err = "no valid SYCL parked session pick";
            return false;
        }
        const strata::hy4_flash::SessionPayload* src_ptr = nullptr;
        strata::hy4_flash::SessionPayload ssd_loaded;
        if (p.tier == strata::hy4_flash::Session3TierManager::Tier::Ram) {
            src_ptr = tier_.restore_ram(p.id);
            if (!src_ptr) { err = "SYCL RAM parked entry no longer present"; return false; }
        } else if (p.tier == strata::hy4_flash::Session3TierManager::Tier::Ssd) {
            if (!tier_.restore_ssd(p.ssd_path, model_key_, geom_key_, static_cast<uint32_t>(kv_fmt_), ssd_loaded, ram_admit_)) {
                err = "SYCL SSD parked entry verification failed";
                return false;
            }
            src_ptr = &ssd_loaded;
        } else {
            err = "invalid restore tier";
            return false;
        }

        const auto& payload = *src_ptr;
        const int stored = static_cast<int>(payload.ids.size());
        const int s = p.start;
        if (s <= 0 || s > stored || s > r.max_ctx) {
            err = "invalid SYCL parked restore range";
            return false;
        }
        if (payload.meta.size() != sizeof(SyConvMeta)) {
            err = "invalid SYCL session metadata size";
            return false;
        }
        SyConvMeta meta{};
        std::memcpy(&meta, payload.meta.data(), sizeof(SyConvMeta));
        const std::size_t rsb = ring_set_bytes_();
        const std::size_t ivg_b = static_cast<std::size_t>(iring_) * IVG_ROW_BYTES;
        const std::size_t kv_stored_b = static_cast<std::size_t>(stored) * slot_bytes_;
        const std::size_t pool_stored_b = static_cast<std::size_t>(stored / 4 + 1) * POOL_ROW_BYTES;
        if (meta.nring < 1 || meta.nring > 2 || meta.iring != iring_ || meta.kv_fmt != kv_fmt_ ||
            payload.rings.size() != static_cast<std::size_t>(meta.nring) * rsb + sparse_layers_.size() * ivg_b ||
            payload.rows.size() != sparse_layers_.size() * (kv_stored_b + pool_stored_b)) {
            err = "SYCL parked payload byte size mismatch";
            return false;
        }

        int chosen_set = 0;
        if (meta.nring == 2 && meta.ring_pos[1] >= s && (meta.ring_pos[1] - s) <= rewind_limit()) {
            chosen_set = 1;
        }
        if (r.kv_resident_on) r.kv_select_tier(s);
        sync_fn();

        // 1. Restore 30 SWA rings + 12 indexer ivg rings
        const std::size_t rb = ring_bytes_();
        const std::size_t ring_base = static_cast<std::size_t>(chosen_set) * rsb;
        for (std::size_t k = 0; k < swa_layers_.size(); ++k) {
            copy_h2d(r.kcache[static_cast<std::size_t>(swa_layers_[k])], payload.rings.data() + ring_base + k * rb, rb);
        }
        std::size_t ivg_off = static_cast<std::size_t>(meta.nring) * rsb;
        for (int il : sparse_layers_) {
            copy_h2d(r.ivg[static_cast<std::size_t>(il)], payload.rings.data() + ivg_off, ivg_b);
            ivg_off += ivg_b;
        }

        // 2. Restore 12 sparse MLA blocks + 12 sparse IndexPool pooled keys
        const std::size_t kv_restore_b = static_cast<std::size_t>(s) * slot_bytes_;
        const std::size_t pool_restore_b = static_cast<std::size_t>(s / 4 + 1) * POOL_ROW_BYTES;
        std::size_t row_off = 0;
        for (int il : sparse_layers_) {
            const uint8_t* kv_src = payload.rows.data() + row_off;
            if (r.kv_resident_on && !r.kcache_host.empty() && r.kcache_host[static_cast<std::size_t>(il)]) {
                std::memcpy(r.kcache_host[static_cast<std::size_t>(il)], kv_src, kv_restore_b);
                const int rc = std::min(s, r.kv_resident_cells);
                if (rc > 0 && !r.kcache_res.empty() && r.kcache_res[static_cast<std::size_t>(il)]) {
                    copy_h2d(r.kcache_res[static_cast<std::size_t>(il)], kv_src,
                             static_cast<std::size_t>(rc) * slot_bytes_);
                }
            } else {
                copy_h2d(r.kcache[static_cast<std::size_t>(il)], kv_src, kv_restore_b);
            }
            copy_h2d(r.pooled[static_cast<std::size_t>(il)], payload.rows.data() + row_off + kv_stored_b,
                     pool_restore_b);
            row_off += kv_stored_b + pool_stored_b;
        }
        sync_fn();

        if (heat_out) *heat_out = payload.heat;
        ck_pos = -1;
        return true;
    }

    const strata::hy4_flash::Session3TierStats& stats() const noexcept { return tier_.stats(); }
    std::string telemetry_info_line() const { return tier_.telemetry_info_line(); }
    std::string stats_line() const {
        const auto& st = tier_.stats();
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "HY4_FLASH_SESSION_3TIER_STATS backend=sycl enabled=%d ssd_on=%d ram_on=%d "
                      "ram_parks=%llu ram_restores=%llu ram_evict_to_ssd=%llu ssd_direct_parks=%llu "
                      "ssd_restores=%llu ssd_promote_to_ram=%llu ssd_evictions=%llu ssd_floor_rejects=%llu "
                      "ram_entries=%zu ssd_entries=%zu ram_mib=%.1f ssd_mib=%.1f",
                      on ? 1 : 0, ssd_on ? 1 : 0, ram_park_on ? 1 : 0,
                      (unsigned long long)st.ram_parks, (unsigned long long)st.ram_restores,
                      (unsigned long long)st.ram_evict_to_ssd, (unsigned long long)st.ssd_direct_parks,
                      (unsigned long long)st.ssd_restores, (unsigned long long)st.ssd_promote_to_ram,
                      (unsigned long long)st.ssd_evictions, (unsigned long long)st.ssd_floor_rejects,
                      st.ram_entries, st.ssd_entries,
                      st.ram_bytes_used / 1048576.0, st.ssd_bytes_used / 1048576.0);
        return std::string(buf);
    }
    strata::hy4_flash::Session3TierManager& manager() noexcept { return tier_; }
    void clear_ram() { tier_.clear_ram(); }

private:
    template <class RunnerT>
    bool init_geometry_(const RunnerT& r, const std::string& model_path) {
        nl_ = r.c.n_layers;
        if (nl_ <= 0 || nl_ > 64) return false;
        ring_ = r.ring;
        window_ = r.c.window;
        iring_ = r.iring;
        kv_fmt_ = r.kv_fmt;
        slot_bytes_ = sy_conv3tier_detail::slot_bytes_for_fmt(kv_fmt_);
        swa_layers_.clear();
        sparse_layers_.clear();
        uint64_t swa_mask = 0;
        for (int il = 0; il < nl_; ++il) {
            if (r.c.is_swa[static_cast<std::size_t>(il)]) {
                swa_layers_.push_back(il);
                swa_mask |= (1ull << il);
            } else {
                sparse_layers_.push_back(il);
            }
        }
        model_key_ = strata::hy4_flash::session_hash_string(model_path.empty() ? std::string("hy4-sycl") : model_path);
        const uint64_t gvals[] = {
            0x5359434C33544952ULL,  // "SYCL3TIR"
            static_cast<uint64_t>(nl_), static_cast<uint64_t>(ring_),
            static_cast<uint64_t>(window_), static_cast<uint64_t>(iring_),
            swa_mask, static_cast<uint64_t>(slot_bytes_)
        };
        geom_key_ = strata::hy4_flash::session_fnv1a_update(
            strata::hy4_flash::session_fnv1a_init(), gvals, sizeof(gvals));
        return true;
    }

    std::size_t ring_bytes_() const noexcept { return static_cast<std::size_t>(ring_) * slot_bytes_; }
    std::size_t ring_set_bytes_() const noexcept { return swa_layers_.size() * ring_bytes_(); }

    strata::hy4_flash::Session3TierManager tier_;
    strata::hy4_flash::Session3TierManager::RamAdmitFn ram_admit_;
    std::vector<int> swa_layers_;
    std::vector<int> sparse_layers_;
    std::vector<uint8_t> ck_buf_;
    uint64_t model_key_ = 0;
    uint64_t geom_key_ = 0;
    int nl_ = 0;
    int ring_ = 0;
    int window_ = 512;
    int iring_ = 0;
    int kv_fmt_ = 0;
    std::size_t slot_bytes_ = 1152;
};

}  // namespace hy4s
