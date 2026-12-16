// engine/src/inkling2/ink_elastic_sec4.hpp - Elastic VMM Expert Pool & 32-Token Heat Tracker
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Connects `strata::core::VmmRange` (CUDA & ROCm 6+ HIP 2 MiB virtual memory) to Inkling-2-Mini's Section 4 expert
// pool (`d_sec4`) so that:
//   1. `d_sec4 = vmm_.base()` never moves across the lifetime of the model (all CUDA/HIP graphs stay valid).
//   2. Experts are packed in descending `(loop_multiplicity * routing_prior) / body_bytes` order (3x-looped L6..17
//      core experts at offset 0; coldest 1x prelude/coda experts in the top 2 MiB chunks).
//   3. An expert that leaves the card is copied to the host first (the caller does that in the publish callback of reclaim_chunks), so the
//      host copy exists only for experts that have left and is exactly the bytes that were on the card, whatever their layout.
//   4. Growing Global KV (`kv_vmm_buf`) reclaims 2 MiB `VmmChunk` handles directly from the coldest tail of `d_sec4`
//      (rescuing any runtime-hot expert via in-VRAM D2D swap before unmapping) rather than spilling KV to PCIe RAM.
//   5. When long requests finish or reset, unmapped KV chunks return to `d_sec4` and refill asynchronously from host.
#pragma once

#include "strata/core/vmm.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::ink {

// ----------------------------------------------------------------------------
// 32-Token Half-Life Routing Heat Tracker (Prefill-Frozen)
// ----------------------------------------------------------------------------
class InkExpertHeatTracker {
public:
    static constexpr float kHalfLifeTokens = 32.0f;
    static constexpr float kDecayPerToken  = 0.97857206f;  // 2^(-1/32)

    void init(int n_phys, int n_experts, int core_start, int core_end,
              const std::vector<uint16_t>& vram_order,
              const float* optional_prior = nullptr) {
        n_phys_     = n_phys;
        n_experts_  = n_experts;
        core_start_ = core_start;
        core_end_   = core_end;
        const int total = n_phys * n_experts;
        prior_.assign((size_t)total, 0.5f);
        recent_.assign((size_t)total, 0.0f);

        if (optional_prior) {
            for (int k = 0; k < total; ++k) prior_[(size_t)k] = std::max(1e-4f, optional_prior[k]);
        } else if ((int)vram_order.size() == total) {
            for (int rank = 0; rank < total; ++rank) {
                const uint16_t key = vram_order[(size_t)rank];
                if (key < (uint16_t)total) {
                    const float frac = (float)rank / (float)std::max(1, total - 1);
                    prior_[key] = 1.0f - 0.65f * frac;
                }
            }
        }
    }

    float loop_weight(int il) const noexcept {
        return (il >= core_start_ && il < core_end_) ? 3.0f : 1.0f;
    }

    // `recent` is in picks per token (a looped layer's experts count once per visit, so the 3x is already in it): the cold hits per token an
    // expert would cost if it left the card. It is fed either by record_step (host: one EMA bump per routed key of a decode / verify step; a
    // prefill chunk, M >= 16, changes nothing) or by set_recent (the card's decayed counts, see k_ink_heat_add).
    void record_step(const int32_t* routed_keys, int count, int batch_m) noexcept {
        if (batch_m >= 16 || recent_.empty()) return;
        const float decay = (batch_m <= 1) ? kDecayPerToken : std::pow(kDecayPerToken, (float)std::min(batch_m, 8));
        for (float& r : recent_) r *= decay;
        const float bump = 1.0f - kDecayPerToken;
        for (int i = 0; i < count; ++i) {
            const int k = routed_keys[i];
            if (k >= 0 && (size_t)k < recent_.size()) recent_[(size_t)k] += bump;
        }
        tokens_seen_ += (float)std::max(1, batch_m);
    }
    // counts[i] = the card's decayed pick count of key i (steady state: picks per token / (1 - gamma)). The number of tokens behind it is read off the
    // total (8 picks x 48 visits per token): a few tokens of history do not outvote the prior.
    void set_recent(const float* counts, int n) noexcept {
        if (recent_.empty()) return;
        double mass = 0.0;
        for (int i = 0; i < n && (size_t)i < recent_.size(); ++i) {
            recent_[(size_t)i] = counts[i] * (1.0f - kDecayPerToken);
            mass += counts[i];
        }
        const double full = 8.0 * 48.0 / (1.0 - (double)kDecayPerToken);
        const double fill = std::min(0.999, mass / full);
        tokens_seen_ = (float)(std::log(1.0 - fill) / std::log((double)kDecayPerToken));
    }
    float tokens_seen() const noexcept { return tokens_seen_; }

    // Residency score = expected cold hits per token that keeping the expert saves. Before anything has been seen it is the prior (the pack's own
    // order: the position in vram_load_order, times the layer's visits, times a typical pick rate); with 128 tokens of history it is the measured rate.
    float score(int key) const noexcept {
        if (key < 0 || (size_t)key >= prior_.size()) return 0.0f;
        const int il = n_experts_ > 0 ? (key / n_experts_) : 0;
        const float conf = std::min(1.0f, tokens_seen_ / 128.0f);
        const float prior_rate = loop_weight(il) * 0.0625f * prior_[(size_t)key];
        return (1.0f - conf) * prior_rate + conf * recent_[(size_t)key];
    }


    float static_density_score(int key, uint32_t body_bytes) const noexcept {
        const float b = (float)std::max<uint32_t>(1u, body_bytes);
        if (key < 0 || (size_t)key >= prior_.size()) return 0.0f;
        const int il = n_experts_ > 0 ? (key / n_experts_) : 0;
        return (loop_weight(il) * prior_[(size_t)key]) / b;
    }

private:
    int n_phys_     = 24;
    int n_experts_  = 128;
    int core_start_ = 6;
    int core_end_   = 18;
    std::vector<float> prior_;
    std::vector<float> recent_;
    float tokens_seen_ = 0.0f;
};

// ----------------------------------------------------------------------------
// Elastic VMM Section-4 Expert Pool (Backend-Neutral via DeviceOps callbacks)
// ----------------------------------------------------------------------------
struct InkElasticSlot {
    int      key        = -1;     // il * n_experts + expert_id
    uint64_t body_off   = 0;      // byte offset inside sec4_vmm [0, total_bytes_)
    uint32_t body_bytes = 0;
    uint8_t  gu_code    = 0;
    uint8_t  dn_code    = 0;
    bool     resident   = false;  // true -> tier 0 in VRAM; false -> tier 2 in Host/Hybrid
};

class InkElasticSec4Pool {
public:
    InkElasticSec4Pool() = default;
    ~InkElasticSec4Pool() { release(); }
    InkElasticSec4Pool(const InkElasticSec4Pool&) = delete;
    InkElasticSec4Pool& operator=(const InkElasticSec4Pool&) = delete;

    static bool env_enabled() noexcept {
        const char* e = std::getenv("STRATA_INK_ELASTIC_EXPERTS");
        return !(e && e[0] == '0');
    }
    // One slot only. With several slots a visit's K/V is one block [slot][position] of a fixed size per slot, which cannot grow one slot at a time inside one
    // address range, so no chunk could ever go to the K/V: the experts are placed as before (one allocation, nothing elastic), and the log says so once.
    static bool slots_allowed(int slots) noexcept { return slots == 1; }

    static uint64_t env_min_expert_bytes() noexcept {
        if (const char* e = std::getenv("STRATA_INK_ELASTIC_MIN_EXP_MIB")) {
            const long mib = std::strtol(e, nullptr, 10);
            if (mib >= 256 && mib <= 32768) return static_cast<uint64_t>(mib) << 20;
        }
        return 1536ull << 20;  // 1.5 GiB default floor (~512 hot 3x-looped core experts)
    }

    bool active() const noexcept { return active_; }
    uint8_t* base() const noexcept { return vmm_.base(); }
    uint64_t granularity() const noexcept { return gran_; }
    int64_t total_chunks() const noexcept { return vmm_.chunks(); }
    int64_t mapped_chunks() const noexcept { return mapped_hi_; }
    uint64_t mapped_bytes() const noexcept { return static_cast<uint64_t>(mapped_hi_) * gran_; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }
    size_t resident_count() const noexcept { return n_resident_; }

    uint64_t reclaimable_bytes() const noexcept {
        if (!active_) return 0;
        const uint64_t cur = mapped_bytes();
        return cur > min_keep_bytes_ ? (cur - min_keep_bytes_) : 0ull;
    }

    InkExpertHeatTracker& heat() noexcept { return heat_; }
    const InkExpertHeatTracker& heat() const noexcept { return heat_; }
    const std::vector<InkElasticSlot>& slots() const noexcept { return slots_; }

    bool init_vmm(uint64_t total_sec4_bytes, uint64_t init_vram_bytes,
                  const std::vector<InkElasticSlot>& ordered_slots) {
        release_pool();
        if (!env_enabled() || !strata::core::vmm_available() || total_sec4_bytes == 0) return false;
        gran_ = strata::core::vmm_granularity();
        if (gran_ == 0) return false;
        if (!vmm_.reserve(total_sec4_bytes)) return false;

        total_bytes_    = total_sec4_bytes;
        min_keep_bytes_ = std::min(total_sec4_bytes, env_min_expert_bytes());
        slots_          = ordered_slots;
        key_to_slot_.assign(slots_.size(), -1);
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].key >= 0 && (size_t)slots_[i].key < key_to_slot_.size()) {
                key_to_slot_[(size_t)slots_[i].key] = (int)i;
            }
        }

        const uint64_t clamped_init = std::min(total_sec4_bytes, init_vram_bytes);
        const int64_t want_chunks = static_cast<int64_t>((clamped_init + gran_ - 1) / gran_);
        if (want_chunks > 0 && !vmm_.map_range(0, want_chunks, [this] { return take_donated_chunk(); })) {
            vmm_.release();
            return false;
        }
        mapped_hi_ = want_chunks;
        active_    = true;
        refresh_residency_counts();
        return true;
    }

    // release_pool() frees the chunks and the address range; release() is the same (kept for the callers that mean "all of it")
    void release_pool() {
        for (strata::core::VmmChunk h : donor_chunks_) {
            strata::core::vmm_chunk_free(h);
        }
        donor_chunks_.clear();
        vmm_.release();
        slots_.clear();
        key_to_slot_.clear();
        mapped_hi_   = 0;
        total_bytes_ = 0;
        n_resident_  = 0;
        active_      = false;
    }
    void release() { release_pool(); }

    void donate_chunk(strata::core::VmmChunk h) {
        if (h != 0) donor_chunks_.push_back(h);
    }

    strata::core::VmmChunk take_donated_chunk() {
        if (donor_chunks_.empty()) return 0;
        const strata::core::VmmChunk h = donor_chunks_.back();
        donor_chunks_.pop_back();
        return h;
    }

    size_t donated_chunk_count() const noexcept { return donor_chunks_.size(); }

    // For a pool whose contents the caller manages itself (the hybrid engine's slot pool, no expert table here): the mapped part is a prefix of
    // the range; these two move its end. The caller has moved or dropped whatever lived in the chunks it gives up (unmap_tail), and fills
    // the chunks it gains (map_tail).
    // Gives the top `take` mapped chunks (never below min_keep_bytes_) to the donor list, or back to the OS. Returns how many.
    int64_t unmap_tail(int64_t take, bool release_to_os) {
        if (!active_ || take <= 0) return 0;
        const int64_t min_chunks = static_cast<int64_t>((min_keep_bytes_ + gran_ - 1) / gran_);
        take = std::min(take, mapped_hi_ > min_chunks ? mapped_hi_ - min_chunks : 0);
        int64_t n = 0;
        for (int64_t c = mapped_hi_ - 1; n < take; --c, ++n) {
            const strata::core::VmmChunk h = vmm_.unmap(c);
            if (h != 0) {
                if (release_to_os) strata::core::vmm_chunk_free(h);
                else donor_chunks_.push_back(h);
            }
        }
        mapped_hi_ -= n;
        return n;
    }
    // Maps up to `add` chunks behind the mapped prefix: donated chunks first, new ones from the OS only when allowed. Returns how many.
    int64_t map_tail(int64_t add, bool allow_os_alloc) {
        if (!active_ || add <= 0 || mapped_hi_ >= vmm_.chunks()) return 0;
        add = std::min(add, vmm_.chunks() - mapped_hi_);
        if (!allow_os_alloc) add = std::min<int64_t>(add, static_cast<int64_t>(donor_chunks_.size()));
        int64_t n = 0;
        while (n < add && vmm_.map_range(mapped_hi_, mapped_hi_ + 1, [this] { return take_donated_chunk(); })) { ++mapped_hi_; ++n; }
        return n;
    }

    template <class SyncFn, class D2DSwapFn, class PublishFn>
    int64_t reclaim_chunks(int64_t need_chunks, bool release_to_os,
                           SyncFn&& sync_fn, D2DSwapFn&& d2d_swap_fn, PublishFn&& publish_fn) {
        if (!active_ || need_chunks <= 0) return 0;
        const int64_t min_chunks = static_cast<int64_t>((min_keep_bytes_ + gran_ - 1) / gran_);
        const int64_t avail = mapped_hi_ > min_chunks ? (mapped_hi_ - min_chunks) : 0;
        const int64_t take  = std::min(need_chunks, avail);
        if (take <= 0) return 0;

        sync_fn();

        const int64_t new_hi   = mapped_hi_ - take;
        const uint64_t cut_off = static_cast<uint64_t>(new_hi) * gran_;

        std::vector<size_t> victims;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].resident && slots_[i].body_off + slots_[i].body_bytes > cut_off) {
                victims.push_back(i);
            }
        }

        std::sort(victims.begin(), victims.end(), [&](size_t a, size_t b) {
            return heat_.score(slots_[a].key) > heat_.score(slots_[b].key);
        });

        std::vector<std::pair<int, uint64_t>> moved_keys;
        constexpr int kMaxSwapsPerReclaim = 32;
        int swaps_done = 0;

        for (size_t vi : victims) {
            if (swaps_done >= kMaxSwapsPerReclaim) break;
            const float v_score = heat_.score(slots_[vi].key);
            ptrdiff_t best_ci = -1;
            float best_c_score = v_score * 0.90f;
            for (ptrdiff_t ci = static_cast<ptrdiff_t>(slots_.size()) - 1; ci >= 0; --ci) {
                const auto& cand = slots_[(size_t)ci];
                if (!cand.resident || cand.body_off + cand.body_bytes > cut_off) continue;
                if (cand.body_bytes != slots_[vi].body_bytes ||
                    cand.gu_code != slots_[vi].gu_code ||
                    cand.dn_code != slots_[vi].dn_code) continue;
                const float cs = heat_.score(cand.key);
                if (cs < best_c_score) {
                    best_c_score = cs;
                    best_ci = ci;
                    if (best_c_score <= 0.01f) break;
                }
            }
            if (best_ci >= 0) {
                auto& hot_s  = slots_[vi];
                auto& cold_s = slots_[(size_t)best_ci];
                if (d2d_swap_fn(hot_s.body_off, cold_s.body_off, hot_s.body_bytes)) {
                    std::swap(hot_s.key, cold_s.key);
                    key_to_slot_[(size_t)hot_s.key]  = (int)vi;
                    key_to_slot_[(size_t)cold_s.key] = (int)best_ci;
                    moved_keys.emplace_back(hot_s.key, hot_s.body_off);
                    moved_keys.emplace_back(cold_s.key, cold_s.body_off);
                    ++swaps_done;
                }
            }
        }

        std::vector<int> evicted_keys;
        evicted_keys.reserve(victims.size());
        for (auto& s : slots_) {
            if (s.resident && s.body_off + s.body_bytes > cut_off) {
                s.resident = false;
                --n_resident_;
                evicted_keys.push_back(s.key);
            }
        }

        publish_fn(evicted_keys, moved_keys);
        sync_fn();

        int64_t unmapped = 0;
        for (int64_t c = mapped_hi_ - 1; c >= new_hi; --c) {
            const strata::core::VmmChunk h = vmm_.unmap(c);
            if (h != 0) {
                if (release_to_os) strata::core::vmm_chunk_free(h);
                else donor_chunks_.push_back(h);
                ++unmapped;
            }
        }
        mapped_hi_ = new_hi;
        return unmapped;
    }

    template <class H2DReloadFn, class SyncFn, class RestorePublishFn>
    int64_t regrow_chunks(int64_t add_chunks, bool allow_os_alloc,
                          H2DReloadFn&& h2d_reload_fn, SyncFn&& sync_fn, RestorePublishFn&& restore_publish_fn) {
        if (!active_ || add_chunks <= 0 || mapped_hi_ >= vmm_.chunks()) return 0;
        const int64_t max_add = vmm_.chunks() - mapped_hi_;
        int64_t target_add = std::min(add_chunks, max_add);
        if (!allow_os_alloc) {
            target_add = std::min<int64_t>(target_add, static_cast<int64_t>(donor_chunks_.size()));
        }
        if (target_add <= 0) return 0;

        const int64_t old_hi = mapped_hi_;
        int64_t cur_hi = old_hi;
        while (cur_hi < old_hi + target_add) {
            if (!vmm_.map_range(cur_hi, cur_hi + 1, [this] { return take_donated_chunk(); })) break;
            ++cur_hi;
        }
        if (cur_hi == old_hi) return 0;
        mapped_hi_ = cur_hi;

        const uint64_t new_cap_bytes = mapped_bytes();
        std::vector<std::pair<int, uint64_t>> restored;
        for (auto& s : slots_) {
            if (!s.resident && s.body_off + s.body_bytes <= new_cap_bytes) {
                if (h2d_reload_fn(s.key, s.body_off, s.body_bytes)) {
                    s.resident = true;
                    ++n_resident_;
                    restored.emplace_back(s.key, s.body_off);
                }
            }
        }
        sync_fn();
        if (!restored.empty()) {
            restore_publish_fn(restored);
            sync_fn();
        }
        return cur_hi - old_hi;
    }

private:
    void refresh_residency_counts() noexcept {
        const uint64_t cap = mapped_bytes();
        n_resident_ = 0;
        for (auto& s : slots_) {
            s.resident = (s.body_off + s.body_bytes <= cap);
            if (s.resident) ++n_resident_;
        }
    }

    strata::core::VmmRange vmm_;
    std::vector<strata::core::VmmChunk> donor_chunks_;
    std::vector<InkElasticSlot> slots_;
    std::vector<int> key_to_slot_;
    InkExpertHeatTracker heat_;
    uint64_t gran_           = 0;
    uint64_t total_bytes_    = 0;
    uint64_t min_keep_bytes_ = 1536ull << 20;
    int64_t  mapped_hi_      = 0;
    size_t   n_resident_     = 0;
    bool     active_         = false;
};

}  // namespace strata::ink
