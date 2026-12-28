#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "own/device.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#include "strata/hy4flash_gguf/serve.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace strata::hy4_flash {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int shared_prefix(const std::vector<int32_t>& ids, const std::vector<int32_t>& prompt, int limit) {
    const int end = std::min({int(ids.size()), int(prompt.size()), limit});
    return int(std::mismatch(ids.begin(), ids.begin() + end, prompt.begin()).first - ids.begin());
}

std::vector<SessionImageSpan> to_session_spans(const std::vector<ImageSpanHash>& src, int max_end = -1) {
    std::vector<SessionImageSpan> out;
    out.reserve(src.size());
    for (const auto& ih : src) {
        if (max_end >= 0 && ih.start + ih.rows > max_end) continue;
        out.push_back(SessionImageSpan{static_cast<int32_t>(ih.start), static_cast<int32_t>(ih.rows), ih.hash});
    }
    return out;
}

/// Restrict shared prefix length so that any image span overlapping [0, common)
/// matches in exact (start, rows, content_hash). Never reuse past the start of a differing image!
int image_safe_prefix(int common, const std::vector<ImageSpanHash>& a, const std::vector<ImageSpanHash>& b) {
    if (a.empty() && b.empty()) return common;
    return image_safe_prefix_spans(common, to_session_spans(a), to_session_spans(b));
}

struct Region {
    void* device;
    void* resident_mirror = nullptr; ///< non-null when --kv-resident hot VRAM window mirrors sparse rows
    size_t row_bytes = 0;
    size_t bytes_per_group = 0;
};

struct RingRegion {
    void* device;
    size_t bytes;
    bool is_pos = false;
};

int ring_capacity(const KvCache& kv) {
    int cap = 0;
    for (int b = 0; b < kv.n_blocks; ++b) {
        if (!kv.block_is_ring(b)) continue;
        const int bc = kv.capacity_of(b);
        cap = cap == 0 ? bc : std::min(cap, bc);
    }
    return cap;
}

bool swa_can_reuse(const KvCache& kv, int ring_min_pos, int stored_len, int target_len) {
    if (!kv.has_rings() || target_len <= 0) return true;
    if (target_len > stored_len) return false;
    const int need_lo = std::max(0, target_len - std::max(0, kv.swa_window - 1));
    return ring_min_pos <= need_lo;
}

void append_regions(std::vector<Region>& out, std::vector<RingRegion>& rings, KvCache& kv,
                    IndexerCache* idx, int group) {
    // A token's rows are contiguous in every format, the Q8_0 latent's scales included, so a group of
    // tokens is `group` rows. Bounded SWA ring blocks store all physical ring slots plus ring_kv_pos.
    const int format = kv_format(kv);
    const size_t lat_rb = kv_cache_lat_row_bytes(kv.kv_lora, format, kv.n_rot);
    const size_t pe_rb = kv_cache_pe_row_bytes(kv.n_rot, format);
    for (int b = 0; b < kv.n_blocks; ++b) {
        if (kv.block_is_ring(b)) {
            const size_t cap = size_t(kv.capacity_of(b));
            rings.push_back({kv.kv_cmpr[size_t(b)], cap * lat_rb, false});
            rings.push_back({kv.k_pe[size_t(b)], cap * pe_rb, false});
            rings.push_back({kv.ring_kv_pos[size_t(b)], cap * sizeof(int32_t), true});
        } else {
            void* res_lat = (kv.resident_streaming && size_t(b) < kv.res_kv_cmpr.size())
                ? kv.res_kv_cmpr[size_t(b)] : nullptr;
            void* res_pe = (kv.resident_streaming && size_t(b) < kv.res_k_pe.size())
                ? kv.res_k_pe[size_t(b)] : nullptr;
            out.push_back({kv.kv_cmpr[size_t(b)], res_lat, lat_rb, size_t(group) * lat_rb});
            out.push_back({kv.k_pe[size_t(b)], res_pe, pe_rb, size_t(group) * pe_rb});
        }
    }
    if (idx) {
        if (group != idx->kpool) throw std::logic_error("incompatible hy4-flash indexer pool size");
        for (void* p : idx->pooled) out.push_back({p, nullptr, 0, size_t(idx->key_dim) * sizeof(float)});
    }
}

void set_position(KvCache& kv, IndexerCache* idx, int position) {
    kv.len = position;
    kv.rb_base = -1;
    kv.rb_count = 0;
    if (!idx) return;
    idx->valid_pos = position;
    idx->n_pool = position / idx->kpool;
    idx->carry = 0;
    idx->verify_base = -1;
    idx->verify_tokens = 0;
    const int counters[] = {0, idx->n_pool};
    checked(cudaMemcpy(idx->counters, counters, sizeof counters, cudaMemcpyHostToDevice));
}

uint64_t compute_model_key(const ServeState& s) {
    uint64_t h = session_fnv1a_init();
    if (s.gguf) h = session_hash_string(*s.gguf, h);
    if (s.g) h = session_fnv1a_update(h, &s.g->vocab_size, sizeof(s.g->vocab_size));
    return h;
}

uint64_t compute_geometry_key(const ServeState& s) {
    uint64_t h = session_fnv1a_init();
    if (s.g) {
        const int64_t vals[] = {
            static_cast<int64_t>(s.g->layers.size()),
            s.g->hidden_dim, s.g->kv_lora_rank, s.g->rope_dim,
            s.g->idx_key_dim, s.g->idx_kpool, s.g->sliding_window,
            s.mtp ? 1 : 0, s.cache ? s.cache->n_blocks : 0
        };
        h = session_fnv1a_update(h, vals, sizeof(vals));
    }
    return h;
}

void capture_device_payload(const ServeState& s, const std::vector<Region>& regions,
                            const std::vector<RingRegion>& ring_regions,
                            const std::vector<int32_t>& live,
                            const std::vector<ImageSpanHash>& live_images,
                            int capture, int group, int live_ring_min,
                            int32_t live_rope_delta,
                            size_t group_bytes, size_t ring_bytes,
                            SessionPayload& out) {
    const size_t groups = size_t(capture / group);
    out = SessionPayload{};
    out.kv_format = static_cast<uint32_t>(kv_format(*s.cache));
    out.model_key = compute_model_key(s);
    out.geometry_key = compute_geometry_key(s);
    out.ring_min_pos = live_ring_min;
    out.ids.assign(live.begin(), live.begin() + capture);
    out.image_spans = to_session_spans(live_images, capture);
    out.rope_delta = out.image_spans.empty() ? 0 : live_rope_delta;
    if (s.fo && s.fo->dense) forward_export_heat(*s.fo->dense, out.heat);

    if (groups * group_bytes > 0) {
        out.rows.resize(groups * group_bytes);
        auto* dst = out.rows.data();
        for (const auto& region : regions) {
            const size_t n = groups * region.bytes_per_group;
            checked(cudaMemcpy(dst, region.device, n, cudaMemcpyDeviceToHost));
            dst += n;
        }
    }
    if (ring_bytes > 0) {
        out.rings.resize(ring_bytes);
        auto* dst = out.rings.data();
        for (const auto& ring : ring_regions) {
            checked(cudaMemcpy(dst, ring.device, ring.bytes, cudaMemcpyDeviceToHost));
            if (ring.is_pos) {
                auto* pos = reinterpret_cast<int32_t*>(dst);
                const size_t count = ring.bytes / sizeof(int32_t);
                for (size_t i = 0; i < count; ++i)
                    if (pos[i] >= capture) pos[i] = KvCache::kInvalidPos;
            }
            dst += ring.bytes;
        }
    }
}

bool restore_device_payload(const ServeState& s, const SessionPayload& payload,
                            const std::vector<Region>& regions,
                            const std::vector<RingRegion>& ring_regions,
                            IndexerCache* target_idx, int best, int group,
                            size_t group_bytes, size_t ring_bytes) {
    const size_t stored_groups = payload.ids.size() / size_t(group);
    const bool rows_ok = payload.rows.size() == stored_groups * group_bytes;
    const bool rings_ok = payload.rings.size() == ring_bytes;
    if (!rows_ok || !rings_ok) return false;

    // F1: Commit physical VMM backing BEFORE copying restored KV rows into elastic virtual addresses.
    if (s.cache->elastic && best > 0) {
        std::string verr;
        if (!kv_cache_ensure_mapped(*s.cache, best, verr)) {
            std::fprintf(stderr, "strata serve: elastic KV commit for %d tokens failed before restore (%s); will re-prefill\n",
                         best, verr.c_str());
            return false;
        }
    }
    if (s.mtp && s.mtp->kv_cache().elastic && best > 0) {
        std::string verr;
        if (!kv_cache_ensure_mapped(s.mtp->kv_cache(), best, verr)) {
            std::fprintf(stderr, "strata serve: MTP elastic KV commit for %d tokens failed before restore (%s); will re-prefill\n",
                         best, verr.c_str());
            return false;
        }
    }

    const int res_cells = s.cache->resident_streaming ? std::min(best, s.cache->resident_cells) : 0;
    try {
        if (!payload.rows.empty()) {
            const auto* src = payload.rows.data();
            for (const auto& region : regions) {
                const size_t restore_bytes = size_t(best / group) * region.bytes_per_group;
                if (restore_bytes > 0) {
                    checked(cudaMemcpy(region.device, src, restore_bytes, cudaMemcpyHostToDevice));
                    if (region.resident_mirror != nullptr && res_cells > 0 && region.row_bytes > 0) {
                        const size_t res_bytes = std::min(restore_bytes, size_t(res_cells) * region.row_bytes);
                        checked(cudaMemcpy(region.resident_mirror, src, res_bytes, cudaMemcpyHostToDevice));
                    }
                }
                src += stored_groups * region.bytes_per_group;
            }
        }
        if (!payload.rings.empty() && ring_bytes > 0) {
            const auto* src = payload.rings.data();
            for (const auto& ring : ring_regions) {
                checked(cudaMemcpy(ring.device, src, ring.bytes, cudaMemcpyHostToDevice));
                src += ring.bytes;
            }
            if (best < int(payload.ids.size()) && !kv_cache_swa_truncate(*s.cache, best, nullptr)) {
                std::fprintf(stderr, "strata serve: kv_cache_swa_truncate failed after restore; will re-prefill\n");
                return false;
            }
        }
        if (s.fo && s.fo->dense && !payload.heat.empty())
            forward_import_heat(*s.fo->dense, payload.heat);
        set_position(*s.cache, target_idx, best);
        if (s.mtp) {
            set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), best);
            s.mtp->forget_speculation();
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata serve: device restore copy failed (%s); resetting KV to re-prefill\n", e.what());
        (void) cudaGetLastError();
        return false;
    }
    return true;
}
} // namespace

ConversationCache::ConversationCache(int mib, int slots, std::string disk_dir,
                                     std::size_t disk_max_bytes, int disk_max_files) {
    Session3TierConfig cfg{};
    cfg.ram_budget_bytes = mib > 0 ? (static_cast<std::size_t>(mib) << 20) : 0;
    cfg.ram_max_slots = slots > 0 ? static_cast<std::size_t>(slots) : 0;
    cfg.ssd_dir = std::move(disk_dir);
    cfg.ssd_max_bytes = disk_max_bytes;
    cfg.ssd_max_files = disk_max_files;
    tier_.configure(cfg);
}

void ConversationCache::event(const char* name, int tokens) const {
    const auto& st = tier_.stats();
    std::fprintf(stderr,
                 "strata serve: conversation cache: %s %d tokens; ram_parked=%zu ram_bytes=%llu "
                 "ram_evict_ssd=%llu ssd_direct=%llu ssd_restores=%llu ssd_entries=%zu ssd_bytes=%llu\n",
                 name, tokens, st.ram_entries,
                 static_cast<unsigned long long>(st.ram_bytes_used),
                 static_cast<unsigned long long>(st.ram_evict_to_ssd),
                 static_cast<unsigned long long>(st.ssd_direct_parks),
                 static_cast<unsigned long long>(st.ssd_restores),
                 st.ssd_entries,
                 static_cast<unsigned long long>(st.ssd_bytes_used));
}

void ConversationCache::clear() {
    tier_.clear_ram();
}

int ConversationCache::resume(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                              const std::vector<int32_t>& prompt, bool keep_turn,
                              const std::vector<ImageSpanHash>& live_images,
                              const std::vector<ImageSpanHash>& prompt_images,
                              int32_t live_rope_delta,
                              int32_t* restored_rope_delta_out) {
    if (restored_rope_delta_out) *restored_rope_delta_out = 0;
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    auto aligned = [group](int n) { return n - n % group; };
    const int available = std::min(int(live.size()), s.cache->len);
    const int common = image_safe_prefix(shared_prefix(live, prompt, available), live_images, prompt_images);
    const int last = int(prompt.size()) - 1; // replay last prompt token for logits
    const bool has_rings = s.cache->has_rings();
    const int rcap = has_rings ? ring_capacity(*s.cache) : 0;
    const int live_ring_min = has_rings ? std::max(0, s.cache->len - rcap) : 0;

    int best = aligned(std::min(common, last));
    if (!swa_can_reuse(*s.cache, live_ring_min, available, best)) best = 0;

    auto finalize_live_rings = [&] {
        if (!has_rings) return;
        if (best == 0 && s.cache->len > 0) {
            if (!kv_cache_reset(*s.cache, nullptr)) throw std::runtime_error("kv_cache_reset failed");
        } else if (best > 0 && best < s.cache->len) {
            if (!kv_cache_swa_truncate(*s.cache, best, nullptr))
                throw std::runtime_error("kv_cache_swa_truncate failed");
        }
    };

    if (!tier_.enabled()) {
        finalize_live_rings();
        if (restored_rope_delta_out)
            *restored_rope_delta_out = (best > 0 && !prompt_images.empty()) ? live_rope_delta : 0;
        return best;
    }

    const uint64_t mkey = compute_model_key(s);
    const uint64_t gkey = compute_geometry_key(s);
    const uint32_t kvfmt = static_cast<uint32_t>(kv_format(*s.cache));
    const std::vector<SessionImageSpan> prompt_spans = to_session_spans(prompt_images);

    auto swa_check = [&](int32_t rmin, int stored_len, int target_len) -> bool {
        return swa_can_reuse(*s.cache, rmin, stored_len, target_len);
    };
    const Session3TierManager::Match match =
        tier_.find_best(mkey, gkey, kvfmt, prompt, prompt_spans, group, best, swa_check);
    const bool have_donor = (match.tier != Session3TierManager::Tier::None);
    if (have_donor) best = match.matched_tokens;

    int capture = aligned(available);
    if (keep_turn && !have_donor && common >= capture) capture = 0;
    if (capture > 0 && has_rings && !swa_can_reuse(*s.cache, live_ring_min, s.cache->len, capture)) capture = 0;

    // Skip re-parking when an identical prefix image (same tokens AND same image hashes) is already parked in RAM.
    const uint64_t protect_ram_id = (match.tier == Session3TierManager::Tier::Ram) ? match.ram_id : 0;
    if (capture > 0) {
        const std::vector<SessionImageSpan> live_spans = to_session_spans(live_images, capture);
        if (tier_.touch_if_parked_in_ram(live, size_t(capture), live_spans, live_ring_min, protect_ram_id)) {
            capture = 0;
        }
    }
    if (!capture && !have_donor) {
        finalize_live_rings();
        if (restored_rope_delta_out)
            *restored_rope_delta_out = (best > 0 && !prompt_images.empty()) ? live_rope_delta : 0;
        return best;
    }

    IndexerCache* target_idx = (s.fo && s.fo->dense) ? forward_indexer(*s.fo->dense) : nullptr;
    if (!target_idx && match.tier == Session3TierManager::Tier::Ssd && s.fo && s.fo->dense && s.g && s.cache) {
        target_idx = forward_ensure_indexer(*s.fo->dense, *s.g, s.cache->n_blocks, s.cache->max_tokens);
    }
    if (target_idx && capture > 0) capture = std::min(capture, aligned(target_idx->valid_pos));
    std::vector<Region> regions;
    std::vector<RingRegion> ring_regions;
    append_regions(regions, ring_regions, *s.cache, target_idx, group);
    if (s.mtp) {
        capture = std::min(capture, aligned(s.mtp->position()));
        append_regions(regions, ring_regions, s.mtp->kv_cache(), &s.mtp->indexer_cache(), group);
        // Row zero is always zero. Hidden row n conditions the draft at n.
        regions.push_back({hidden + s.g->hidden_dim, nullptr, 0, size_t(group) * s.g->hidden_dim * sizeof(float)});
    }
    size_t group_bytes = 0;
    for (const auto& region : regions) group_bytes += region.bytes_per_group;
    size_t ring_bytes = 0;
    for (const auto& ring : ring_regions) ring_bytes += ring.bytes;

    auto ram_admit = [](size_t need_bytes) -> bool {
        return strata::core::conversation_memory_admit(strata::core::available_host_bytes(), need_bytes, 0);
    };

    if (capture > 0 || have_donor) checked(strata::hy4_flash::own::device_sync());

    // Step 1: Park live GPU conversation into Tier-2 RAM (evictions spill to Tier-3 SSD; oversized spills direct to SSD).
    if (capture > 0) {
        try {
            SessionPayload captured;
            capture_device_payload(s, regions, ring_regions, live, live_images,
                                   capture, group, live_ring_min, live_rope_delta,
                                   group_bytes, ring_bytes, captured);
            const auto outcome = tier_.park(std::move(captured), protect_ram_id, ram_admit);
            if (outcome == Session3TierManager::ParkOutcome::ParkedRam) {
                event("parked-ram", capture);
            } else if (outcome == Session3TierManager::ParkOutcome::SpilledDirectSsd) {
                event("parked-ssd-direct", capture);
            } else if (outcome == Session3TierManager::ParkOutcome::Skipped) {
                event("skipped", capture);
            }
        } catch (const std::bad_alloc&) {
            event("skipped", capture);
        }
    }

    // Step 2: Restore winning donor (from Tier-2 RAM with copy-on-restore, OR from Tier-3 SSD with RAM promotion).
    if (match.tier == Session3TierManager::Tier::Ssd) {
        SessionPayload disk_donor;
        if (tier_.restore_ssd(match.ssd_path, mkey, gkey, kvfmt, disk_donor, ram_admit, protect_ram_id) &&
            restore_device_payload(s, disk_donor, regions, ring_regions, target_idx,
                                   best, group, group_bytes, ring_bytes)) {
            if (restored_rope_delta_out)
                *restored_rope_delta_out = prompt_images.empty() ? 0 : disk_donor.rope_delta;
            event("restored-ssd", best);
        } else {
            best = 0;
            set_position(*s.cache, target_idx, 0);
            if (s.mtp) {
                set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), 0);
                s.mtp->forget_speculation();
            }
            finalize_live_rings();
        }
    } else if (match.tier == Session3TierManager::Tier::Ram) {
        const SessionPayload* ram_donor = tier_.restore_ram(match.ram_id);
        if (ram_donor != nullptr &&
            restore_device_payload(s, *ram_donor, regions, ring_regions, target_idx,
                                   best, group, group_bytes, ring_bytes)) {
            if (restored_rope_delta_out)
                *restored_rope_delta_out = prompt_images.empty() ? 0 : ram_donor->rope_delta;
            event("restored-ram", best);
        } else {
            best = 0;
            set_position(*s.cache, target_idx, 0);
            if (s.mtp) {
                set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), 0);
                s.mtp->forget_speculation();
            }
            finalize_live_rings();
        }
    } else {
        if (restored_rope_delta_out)
            *restored_rope_delta_out = (best > 0 && !prompt_images.empty()) ? live_rope_delta : 0;
        finalize_live_rings();
    }
    return best;
}

bool ConversationCache::park_live_to_disk(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                                          const std::vector<ImageSpanHash>& live_images,
                                          int32_t live_rope_delta) {
    if (!tier_.ssd_enabled() || !s.cache || !s.g || live.empty()) return false;
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    auto aligned = [&](int n) { return std::max(0, (n / group) * group); };
    const int available = std::min(int(live.size()), s.cache->len);
    int capture = aligned(available);
    if (capture <= 0) return false;
    const bool has_rings = s.cache->has_rings();
    const int rcap = has_rings ? ring_capacity(*s.cache) : 0;
    const int live_ring_min = has_rings ? std::max(0, s.cache->len - rcap) : 0;
    if (has_rings && !swa_can_reuse(*s.cache, live_ring_min, s.cache->len, capture)) return false;

    IndexerCache* target_idx = (s.fo && s.fo->dense) ? forward_indexer(*s.fo->dense) : nullptr;
    if (target_idx) capture = std::min(capture, aligned(target_idx->valid_pos));
    std::vector<Region> regions;
    std::vector<RingRegion> ring_regions;
    append_regions(regions, ring_regions, *s.cache, target_idx, group);
    if (s.mtp) {
        capture = std::min(capture, aligned(s.mtp->position()));
        append_regions(regions, ring_regions, s.mtp->kv_cache(), &s.mtp->indexer_cache(), group);
        regions.push_back({hidden + s.g->hidden_dim, nullptr, 0, size_t(group) * s.g->hidden_dim * sizeof(float)});
    }
    if (capture <= 0) return false;
    size_t group_bytes = 0;
    for (const auto& region : regions) group_bytes += region.bytes_per_group;
    size_t ring_bytes = 0;
    for (const auto& ring : ring_regions) ring_bytes += ring.bytes;

    checked(strata::hy4_flash::own::device_sync());
    SessionPayload captured;
    capture_device_payload(s, regions, ring_regions, live, live_images,
                           capture, group, live_ring_min, live_rope_delta,
                           group_bytes, ring_bytes, captured);
    if (tier_.park_ssd_direct(captured)) {
        event("parked-ssd-direct", capture);
        return true;
    }
    return false;
}
} // namespace strata::hy4_flash
