// SPDX-License-Identifier: MIT
// hy4_convcache_3tier.h - Stage-1 Cleanroom 3-Tier Session Offload Adapter (VRAM <-> RAM <-> NVMe SSD)
// for Hy4.1-Flash AMD HIP (`strata-hy4`).
//
// Upgrades HIP `hy4_convcache.h` from RAM-OR-SSD to true 3-Tier cascading via `Session3TierManager`
// + `SessionDiskStore` (STHY4PK2):
//   - Tier 1 (Live GPU VRAM / UMA): active chat KV + 30x512 SWA rings + 12 sparse IndexPool tables.
//   - Tier 2 (Host RAM LRU): fast zero-disk parking within `ram_budget_bytes` & `ram_slots`.
//   - Tier 3 (NVMe SSD STHY4PK2): automatic spill-on-eviction when RAM fills + oversized direct spill,
//     32 GiB / 64 sessions default with >= 4 GiB disk free floor, atomic write + FNV-1a-64 checksums,
//     full vision `SessionImageSpan` persistence, and 42 KB expert heat carry.
//   - Preserves HIP's resident prompt-end SWA ring checkpoint (`checkpoint` / `restore_checkpoint`),
//     dual ring-set parking (`ring_pos[2]`), `--kv-resident` host-authoritative sync, and copy-on-restore
//     with sub-agent donor protection (`protect_id`).
#pragma once

#if __has_include("strata/hy4flash_gguf/session_3tier.hpp")
#include "strata/hy4flash_gguf/session_3tier.hpp"
#else
#include "../../../include/strata/hy4flash_gguf/session_3tier.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#if defined(__CUDACC__) || (defined(HY4_CUDA) && HY4_CUDA)
#include <cuda_runtime.h>
#define HY4_CONV3TIER_GPU_CUDA 1
#elif defined(__HIPCC__) || defined(HY4_HAS_HIP_RUNTIME)
#include <hip/hip_runtime.h>
#define HY4_CONV3TIER_GPU_HIP 1
#endif

namespace hy4 {

/// Packed 16-byte HIP-specific metadata stored inside `SessionPayload::meta`.
struct HipConvMeta {
    int32_t nring = 1;
    int32_t ring_pos[2] = {-1, -1};
    int32_t ring_slots = 0;
};
static_assert(sizeof(HipConvMeta) == 16, "HipConvMeta must stay packed (16 bytes)");

namespace conv3tier_detail {

inline void gpu_sync() {
#if defined(HY4_CONV3TIER_GPU_CUDA)
    (void)cudaDeviceSynchronize();
#elif defined(HY4_CONV3TIER_GPU_HIP)
    (void)hipDeviceSynchronize();
#endif
}

template <class RunnerT>
inline void stream_sync(const RunnerT& r) {
#if defined(HY4_CONV3TIER_GPU_CUDA)
    (void)cudaStreamSynchronize(r.st);
#elif defined(HY4_CONV3TIER_GPU_HIP)
    (void)hipStreamSynchronize(r.st);
#else
    (void)r;
#endif
}

inline void copy_d2h(void* dst, const void* src, std::size_t bytes) {
    if (bytes == 0) return;
#if defined(HY4_CONV3TIER_GPU_CUDA)
    (void)cudaMemcpy(dst, src, bytes, cudaMemcpyDefault);
#elif defined(HY4_CONV3TIER_GPU_HIP)
    (void)hipMemcpy(dst, src, bytes, hipMemcpyDefault);
#else
    std::memcpy(dst, src, bytes);
#endif
}

inline void copy_h2d(void* dst, const void* src, std::size_t bytes) {
    if (bytes == 0) return;
#if defined(HY4_CONV3TIER_GPU_CUDA)
    (void)cudaMemcpy(dst, src, bytes, cudaMemcpyDefault);
#elif defined(HY4_CONV3TIER_GPU_HIP)
    (void)hipMemcpy(dst, src, bytes, hipMemcpyDefault);
#else
    std::memcpy(dst, src, bytes);
#endif
}

inline int popcnt64(uint64_t v) noexcept {
    int c = 0;
    while (v) { v &= v - 1; ++c; }
    return c;
}

}  // namespace conv3tier_detail

/// Unified 3-tier conversation cache for Hy4.1-Flash HIP `Runner`.
/// Templated on `RunnerT` for GPU-free host unit tests; binds directly to `hy4::Runner` in Stage 2.
class ConvCache3Tier {
public:
    static constexpr std::size_t IVG_B = static_cast<std::size_t>(256) * 2;
    static constexpr std::size_t POOL_B = static_cast<std::size_t>(128) * 2;

    bool on = false;
    bool rewind_on = false;
    bool ssd_on = false;
    bool ram_park_on = false;
    std::string dir;
    int min_tokens = 1024;
    int ck_pos = -1;
    int live_ring_min = 0;  // #12174: monotonic surviving physical SWA ring floor across consecutive rewinds
    int ck_ring_min = 0;    // #12174: surviving physical SWA ring floor captured with `ck_pos`

    struct Pick {
        strata::hy4_flash::Session3TierManager::Tier tier =
            strata::hy4_flash::Session3TierManager::Tier::None;
        int start = 0;
        int set = -1;
        uint64_t id = 0;
        std::filesystem::path ssd_path;
        bool valid() const noexcept { return tier != strata::hy4_flash::Session3TierManager::Tier::None && start > 0; }
    };

    ConvCache3Tier() = default;
    ConvCache3Tier(const ConvCache3Tier&) = delete;
    ConvCache3Tier& operator=(const ConvCache3Tier&) = delete;

    /// Initialize unified 3-tier cache (Tier-2 Host RAM LRU + Tier-3 NVMe SSD spill-on-eviction).
    /// Pass `ram_mib < 0` to auto-size Tier-2 RAM safely from `avail_ram_gb` (leaving >= 2.5 GiB OS headroom).
    /// Pass `ssd_dir = "off"` or `ssd_gib <= 0` to keep RAM tier + SWA rewind active with SSD off.
    template <class RunnerT>
    bool init(const RunnerT& r, const std::string& ssd_dir, double ssd_gib = 32.0,
              int ssd_max_files = 64, double ram_mib = -1.0, int ram_slots = 4,
              int min_tok = 1024, const std::string& model_path = "",
              uint64_t ssd_min_free_bytes = strata::hy4_flash::SessionDiskStore::kDefaultMinFreeBytes,
              double avail_ram_gb = -1.0) {
        min_tokens = std::max(1, min_tok);
        if (!init_geometry_(r, model_path)) return false;
        ckbuf_.assign(ring_set_bytes_(), 0);
        rewind_on = !ckbuf_.empty();
        ck_pos = -1;
        live_ring_min = 0;
        ck_ring_min = 0;

        double eff_ram_mib = ram_mib;
        if (eff_ram_mib < 0.0) {
            const std::string env_m = strata::hy4_flash::session_disk_detail::session_getenv("HY4_CONVCACHE_RAM_MIB");
            if (!env_m.empty()) {
                eff_ram_mib = std::max(0.0, std::atof(env_m.c_str()));
            } else if (avail_ram_gb >= 0.0) {
                if (avail_ram_gb >= 2.5) {
                    const double usable_gb = std::max(0.0, std::min(8.0, std::min(avail_ram_gb - 2.5, 0.25 * avail_ram_gb)));
                    eff_ram_mib = usable_gb * 1024.0;
                } else {
                    eff_ram_mib = 0.0;
                }
            } else {
                eff_ram_mib = 2048.0;
            }
        }
        if (eff_ram_mib < 64.0 && ram_mib < 0.0) eff_ram_mib = 0.0;

        std::string resolved_dir = ssd_dir;
        if (resolved_dir.empty()) {
            resolved_dir = strata::hy4_flash::session_disk_detail::session_getenv("STRATA_HY4_FLASH_SESSION_DIR");
            if (resolved_dir.empty()) resolved_dir = strata::hy4_flash::default_session_cache_dir();
        }
        if (strata::hy4_flash::is_session_dir_disabled(resolved_dir) || ssd_gib <= 0.0 || ssd_max_files <= 0) {
            resolved_dir.clear();
        }
        dir = resolved_dir;

        strata::hy4_flash::Session3TierConfig cfg{};
        cfg.ram_budget_bytes = (eff_ram_mib > 0.0) ? static_cast<std::size_t>(eff_ram_mib * 1048576.0) : 0;
        cfg.ram_max_slots = (ram_slots > 0 && cfg.ram_budget_bytes > 0) ? static_cast<std::size_t>(ram_slots) : 0;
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

    /// Optional live OS memory admission guard (e.g. keeping >= 2.0 GiB free host RAM before RAM parking).
    void set_ram_admit(strata::hy4_flash::Session3TierManager::RamAdmitFn fn) { ram_admit_ = std::move(fn); }

    int parked() const noexcept {
        const auto& st = tier_.stats();
        return static_cast<int>(st.ram_entries + st.ssd_entries);
    }

    int rewind_limit() const noexcept { return std::max(0, ring_ - window_ - 32); }

    void note_written(int end_pos) noexcept {
        if (ring_ > 0 && end_pos > ring_) live_ring_min = std::max(live_ring_min, end_pos - ring_);
    }

    void reset_live(int ring_min = 0) noexcept {
        live_ring_min = std::max(0, ring_min);
        ck_pos = -1;
        ck_ring_min = 0;
    }

    int start_for(int n, int P, int T0, int ring_min = 0) const noexcept {
        if (P <= 0) return -1;
        const int s = std::min(std::min(n, P), T0 - 1);
        if (s <= 0 || P - s > rewind_limit()) return -1;
        // #12174: Never rewind to a position whose SWA predecessors [max(0, s - window_), s)
        // were already overwritten in the physical ring by an earlier longer turn.
        if (ring_min > 0 && s < ring_min + window_) return -1;
        return s;
    }

    static int common(const int32_t* a, int na, const std::vector<int32_t>& b) noexcept {
        const int n = std::min(na, static_cast<int>(b.size()));
        int i = 0;
        while (i < n && a[i] == b[static_cast<std::size_t>(i)]) ++i;
        return i;
    }

    template <class RunnerT>
    void checkpoint(const RunnerT& r, int pos) {
        if (!rewind_on || ckbuf_.empty()) return;
        conv3tier_detail::stream_sync(r);
        std::size_t off = 0;
        for (int l = 0; l < nl_; ++l) {
            if (!swa_(l)) continue;
            conv3tier_detail::copy_d2h(ckbuf_.data() + off, r.kcache[static_cast<std::size_t>(l)], ring_b_());
            off += ring_b_();
        }
        ck_pos = pos;
        ck_ring_min = std::max(live_ring_min, (ring_ > 0 && pos > ring_) ? (pos - ring_) : 0);
    }

    template <class RunnerT>
    void restore_checkpoint(RunnerT& r) {
        if (!rewind_on || ckbuf_.empty()) return;
        conv3tier_detail::stream_sync(r);
        std::size_t off = 0;
        for (int l = 0; l < nl_; ++l) {
            if (!swa_(l)) continue;
            conv3tier_detail::copy_h2d(r.kcache[static_cast<std::size_t>(l)], ckbuf_.data() + off, ring_b_());
            off += ring_b_();
        }
        live_ring_min = ck_ring_min;
    }

    /// Find best matching parked session across Tier-2 RAM and Tier-3 NVMe SSD.
    Pick best(const std::vector<int32_t>& key_ids,
              const std::vector<strata::hy4_flash::SessionImageSpan>& prompt_images = {}) {
        Pick out;
        if (!on || key_ids.size() < 2) return out;
        auto swa_check = [&](int32_t ring_min_pos, int stored_tokens, int target_tokens) -> bool {
            return target_tokens > 0 && target_tokens <= stored_tokens && target_tokens >= ring_min_pos;
        };
        const auto m = tier_.find_best(model_key_, geom_key_, kv_fmt_key_, key_ids, prompt_images, 1, 0, swa_check);
        if (m.tier != strata::hy4_flash::Session3TierManager::Tier::None) {
            out.tier = m.tier;
            out.start = m.matched_tokens;
            out.set = 0;
            out.id = m.ram_id;
            out.ssd_path = m.ssd_path;
        }
        return out;
    }

    /// Park live HIP KV + 30 SWA rings (+ optional prompt-end checkpoint ring) + 12 sparse IndexPool tables.
    /// Parks into fast Tier-2 RAM first; RAM LRU victims spill cleanly to Tier-3 NVMe SSD instead of dropping!
    template <class RunnerT>
    bool park(const RunnerT& r, const std::vector<int32_t>& key_tok, int fwd, uint64_t protect_id = 0,
              const std::vector<strata::hy4_flash::SessionImageSpan>& live_images = {},
              const std::vector<uint16_t>& expert_heat = {},
              const std::filesystem::path& protect_ssd_path = {}) {
        if (!on || fwd < min_tokens || static_cast<int>(key_tok.size()) < fwd) return false;
        const auto t0 = std::chrono::steady_clock::now();
        conv3tier_detail::gpu_sync();

        strata::hy4_flash::SessionPayload payload;
        payload.kv_format = kv_fmt_key_;
        payload.model_key = model_key_;
        payload.geometry_key = geom_key_;
        const int eff_lim = rewind_limit();
        payload.ring_min_pos = (fwd <= ring_) ? 0 : std::max(0, fwd - eff_lim);
        payload.ids.assign(key_tok.begin(), key_tok.begin() + fwd);
        for (const auto& sp : live_images) {
            if (sp.start + sp.rows <= fwd) payload.image_spans.push_back(sp);
        }
        payload.heat = expert_heat;

        HipConvMeta meta{};
        meta.nring = 1;
        meta.ring_pos[0] = fwd;
        meta.ring_pos[1] = -1;
        meta.ring_slots = ring_;
        const bool have_ck = (ck_pos > 0 && ck_pos < fwd && !ckbuf_.empty());
        if (have_ck) {
            meta.nring = 2;
            meta.ring_pos[1] = ck_pos;
            if (fwd - ck_pos <= eff_lim) {
                const int ck_min = (ck_pos <= ring_) ? 0 : std::max(0, ck_pos - eff_lim);
                payload.ring_min_pos = std::min(payload.ring_min_pos, ck_min);
            }
        }
        payload.meta.resize(sizeof(HipConvMeta));
        std::memcpy(payload.meta.data(), &meta, sizeof(HipConvMeta));

        // Capture SWA ring set(s) into payload.rings
        const std::size_t rsb = ring_set_bytes_();
        payload.rings.resize(static_cast<std::size_t>(meta.nring) * rsb);
        std::size_t roff = 0;
        for (int l = 0; l < nl_; ++l) {
            if (!swa_(l)) continue;
            conv3tier_detail::copy_d2h(payload.rings.data() + roff, r.kcache[static_cast<std::size_t>(l)], ring_b_());
            roff += ring_b_();
        }
        if (have_ck) {
            std::memcpy(payload.rings.data() + rsb, ckbuf_.data(), rsb);
        }

        // Capture 12 sparse layers (KV + ivg + pooled) into payload.rows
        const std::size_t kvb = static_cast<std::size_t>(fwd) * row_b_();
        const std::size_t ivb = static_cast<std::size_t>(fwd) * IVG_B;
        const std::size_t plb = static_cast<std::size_t>(fwd / 4 + 1) * POOL_B;
        const int nsp = nl_ - nswa_;
        payload.rows.resize(static_cast<std::size_t>(nsp) * (kvb + ivb + plb));
        std::size_t off = 0;
        for (int l = 0; l < nl_; ++l) {
            if (swa_(l)) continue;
            r.sparse_kv_read_host(l, payload.rows.data() + off, kvb); off += kvb;
            r.sparse_ivg_read_host(l, payload.rows.data() + off, ivb); off += ivb;
            r.sparse_pooled_read_host(l, payload.rows.data() + off, plb); off += plb;
        }

        if (!protect_ssd_path.empty()) {
            strata::hy4_flash::SessionDiskStore::touch_file(protect_ssd_path);
        }
        const std::size_t bytes = payload.memory_bytes();
        const uint64_t prev_evict_ssd = tier_.stats().ram_evict_to_ssd;
        const auto outcome = tier_.park(std::move(payload), protect_id, ram_admit_);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const uint64_t spilled = tier_.stats().ram_evict_to_ssd - prev_evict_ssd;
        if (outcome == strata::hy4_flash::Session3TierManager::ParkOutcome::ParkedRam ||
            outcome == strata::hy4_flash::Session3TierManager::ParkOutcome::SpilledDirectSsd) {
            std::fprintf(stderr, "[convcache] parked %d tokens (%s, %.1f MiB, ram_evict_to_ssd=+%llu) in %.0f ms\n",
                         fwd,
                         outcome == strata::hy4_flash::Session3TierManager::ParkOutcome::ParkedRam ? "RAM" : "SSD-direct",
                         static_cast<double>(bytes) / 1048576.0,
                         static_cast<unsigned long long>(spilled), ms);
            return true;
        }
        return outcome == strata::hy4_flash::Session3TierManager::ParkOutcome::AlreadyParked;
    }

    /// Restore a matched session from Tier-2 RAM (copy-on-restore, MRU promoted) or Tier-3 NVMe SSD
    /// (FNV-1a-64 checksum verified + promoted back into Tier-2 RAM).
    template <class RunnerT>
    bool restore(RunnerT& r, const Pick& p, std::string& err,
                 std::vector<uint16_t>* heat_out = nullptr) {
        if (!p.valid()) {
            err = "no valid parked session pick";
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const strata::hy4_flash::SessionPayload* src_ptr = nullptr;
        strata::hy4_flash::SessionPayload ssd_loaded;
        if (p.tier == strata::hy4_flash::Session3TierManager::Tier::Ram) {
            src_ptr = tier_.restore_ram(p.id);
            if (!src_ptr) {
                err = "RAM parked entry no longer present";
                return false;
            }
        } else if (p.tier == strata::hy4_flash::Session3TierManager::Tier::Ssd) {
            if (!tier_.restore_ssd(p.ssd_path, model_key_, geom_key_, kv_fmt_key_, ssd_loaded, ram_admit_)) {
                err = "SSD parked entry verification failed";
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
        if (s <= 0 || s > stored) {
            err = "invalid parked restore range";
            return false;
        }
        if (payload.meta.size() != sizeof(HipConvMeta)) {
            err = "invalid HIP session metadata size";
            return false;
        }
        HipConvMeta meta{};
        std::memcpy(&meta, payload.meta.data(), sizeof(HipConvMeta));
        const std::size_t rsb = ring_set_bytes_();
        const int nsp = nl_ - nswa_;
        const std::size_t kvb = static_cast<std::size_t>(stored) * row_b_();
        const std::size_t ivb = static_cast<std::size_t>(stored) * IVG_B;
        const std::size_t plb = static_cast<std::size_t>(stored / 4 + 1) * POOL_B;
        if (meta.nring < 1 || meta.nring > 2 ||
            payload.rings.size() != static_cast<std::size_t>(meta.nring) * rsb ||
            payload.rows.size() != static_cast<std::size_t>(nsp) * (kvb + ivb + plb)) {
            err = "parked payload byte size mismatch";
            return false;
        }

        // Choose best ring set covering `s` (preferring checkpoint ring set 1 if closer to `s` and valid).
        auto covers = [&](int rp) -> bool {
            return rp >= s && (rp <= ring_ || (rp - s) <= rewind_limit());
        };
        int chosen_set = -1;
        if (meta.nring == 2 && covers(meta.ring_pos[1])) chosen_set = 1;
        else if (covers(meta.ring_pos[0])) chosen_set = 0;
        if (chosen_set < 0) {
            err = "SWA ring does not cover requested prefix";
            return false;
        }
        if (!r.kv_ensure(s + 16)) {
            err = "context too small for the parked sequence";
            return false;
        }
        conv3tier_detail::gpu_sync();

        std::size_t rs = static_cast<std::size_t>(chosen_set) * rsb;
        for (int l = 0; l < nl_; ++l) {
            if (!swa_(l)) continue;
            conv3tier_detail::copy_h2d(r.kcache[static_cast<std::size_t>(l)], payload.rings.data() + rs, ring_b_());
            rs += ring_b_();
        }
        std::size_t off = 0;
        for (int l = 0; l < nl_; ++l) {
            if (swa_(l)) continue;
            r.sparse_kv_write_from_host(l, payload.rows.data() + off, s);
            r.sparse_ivg_write_from_host(l, payload.rows.data() + off + kvb, s);
            r.sparse_pooled_write_from_host(l, payload.rows.data() + off + kvb + ivb, s / 4 + 1);
            off += kvb + ivb + plb;
        }
        if (heat_out) *heat_out = payload.heat;
        ck_pos = -1;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[convcache] restored %d of %d parked tokens (%s, ring set %d at %d) in %.0f ms\n",
                     s, stored,
                     p.tier == strata::hy4_flash::Session3TierManager::Tier::Ram ? "RAM" : "SSD",
                     chosen_set, meta.ring_pos[chosen_set], ms);
        return true;
    }

    const strata::hy4_flash::Session3TierStats& stats() const noexcept { return tier_.stats(); }
    std::string telemetry_info_line() const { return tier_.telemetry_info_line(); }
    std::string stats_line() const {
        const auto& st = tier_.stats();
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "HY4_FLASH_SESSION_3TIER_STATS ram_parks=%llu ram_restores=%llu "
                      "ram_evict_to_ssd=%llu ram_evict_dropped=%llu ssd_direct_parks=%llu "
                      "ssd_restores=%llu ssd_promote_to_ram=%llu ssd_evictions=%llu "
                      "ssd_floor_rejects=%llu ram_entries=%zu ram_mib=%.1f ssd_entries=%zu ssd_mib=%.1f",
                      static_cast<unsigned long long>(st.ram_parks),
                      static_cast<unsigned long long>(st.ram_restores),
                      static_cast<unsigned long long>(st.ram_evict_to_ssd),
                      static_cast<unsigned long long>(st.ram_evict_dropped),
                      static_cast<unsigned long long>(st.ssd_direct_parks),
                      static_cast<unsigned long long>(st.ssd_restores),
                      static_cast<unsigned long long>(st.ssd_promote_to_ram),
                      static_cast<unsigned long long>(st.ssd_evictions),
                      static_cast<unsigned long long>(st.ssd_floor_rejects),
                      st.ram_entries, static_cast<double>(st.ram_bytes_used) / 1048576.0,
                      st.ssd_entries, static_cast<double>(st.ssd_bytes_used) / 1048576.0);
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
        kv_q8_ = r.kv_q8;
        row_bytes_ = r.sparse_kv_row_bytes();
        kv_fmt_key_ = kv_q8_ ? 2u : 1u;
        swa_mask_ = 0;
        nswa_ = 0;
        for (int l = 0; l < nl_; ++l) {
            if (r.c.is_swa[static_cast<std::size_t>(l)]) {
                swa_mask_ |= (1ull << l);
                ++nswa_;
            }
        }
        uint64_t model_bytes = 0;
        if (!model_path.empty()) {
            std::error_code ec;
            const auto sz = std::filesystem::file_size(model_path, ec);
            if (!ec) model_bytes = static_cast<uint64_t>(sz);
        }
        model_key_ = strata::hy4_flash::session_hash_string(model_path.empty() ? std::string("hy4-hip") : model_path);
        model_key_ = strata::hy4_flash::session_fnv1a_update(model_key_, &model_bytes, sizeof(model_bytes));
        const uint64_t gvals[] = {
            0x4849503354494552ULL,  // "HIP3TIER"
            static_cast<uint64_t>(nl_), static_cast<uint64_t>(ring_),
            static_cast<uint64_t>(window_), swa_mask_, static_cast<uint64_t>(row_bytes_)
        };
        geom_key_ = strata::hy4_flash::session_fnv1a_update(
            strata::hy4_flash::session_fnv1a_init(), gvals, sizeof(gvals));
        return true;
    }

    bool swa_(int l) const noexcept { return ((swa_mask_ >> l) & 1ull) != 0; }
    std::size_t row_b_() const noexcept { return row_bytes_; }
    std::size_t ring_b_() const noexcept { return static_cast<std::size_t>(ring_) * row_bytes_; }
    std::size_t ring_set_bytes_() const noexcept { return static_cast<std::size_t>(nswa_) * ring_b_(); }

    strata::hy4_flash::Session3TierManager tier_;
    strata::hy4_flash::Session3TierManager::RamAdmitFn ram_admit_;
    std::vector<uint8_t> ckbuf_;
    uint64_t model_key_ = 0;
    uint64_t geom_key_ = 0;
    uint32_t kv_fmt_key_ = 1;
    uint64_t swa_mask_ = 0;
    int nl_ = 0;
    int ring_ = 0;
    int window_ = 512;
    int nswa_ = 0;
    bool kv_q8_ = false;
    std::size_t row_bytes_ = 576 * 2;
};

}  // namespace hy4
