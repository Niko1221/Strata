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

/// Plan 2 G4: restrict shared prefix length so that any image span overlapping [0, common)
/// matches in exact (start, rows, content_hash). Never reuse past the start of a differing image!
int image_safe_prefix(int common, const std::vector<ImageSpanHash>& a, const std::vector<ImageSpanHash>& b) {
    if (a.empty() && b.empty()) return common;
    int limit = common;
    std::size_t ia = 0, ib = 0;
    while (ia < a.size() || ib < b.size()) {
        const bool have_a = ia < a.size() && a[ia].start < limit;
        const bool have_b = ib < b.size() && b[ib].start < limit;
        if (!have_a && !have_b) break;
        if (have_a && have_b && a[ia] == b[ib]) {
            // Matching image: do not stop mid-image (either reuse the whole image or stop before it).
            if (a[ia].start + a[ia].rows > limit) {
                limit = a[ia].start;
                break;
            }
            ++ia;
            ++ib;
            continue;
        }
        const int first_diff = have_a && have_b ? std::min(a[ia].start, b[ib].start)
                               : have_a ? a[ia].start : b[ib].start;
        limit = std::min(limit, first_diff);
        break;
    }
    return std::max(0, limit);
}

struct Region {
    void* device;
    size_t bytes_per_group;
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
    const size_t lat_rb = kv_cache_lat_row_bytes(kv.kv_lora, format);
    const size_t pe_rb = kv_cache_pe_row_bytes(kv.n_rot, format);
    for (int b = 0; b < kv.n_blocks; ++b) {
        if (kv.block_is_ring(b)) {
            const size_t cap = size_t(kv.capacity_of(b));
            rings.push_back({kv.kv_cmpr[size_t(b)], cap * lat_rb, false});
            rings.push_back({kv.k_pe[size_t(b)], cap * pe_rb, false});
            rings.push_back({kv.ring_kv_pos[size_t(b)], cap * sizeof(int32_t), true});
        } else {
            out.push_back({kv.kv_cmpr[size_t(b)], size_t(group) * lat_rb});
            out.push_back({kv.k_pe[size_t(b)], size_t(group) * pe_rb});
        }
    }
    if (idx) {
        if (group != idx->kpool) throw std::logic_error("incompatible hy4-flash indexer pool size");
        for (void* p : idx->pooled) out.push_back({p, size_t(idx->key_dim) * sizeof(float)});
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
} // namespace

ConversationCache::ConversationCache(int mib, int slots, std::string disk_dir, std::size_t disk_max_bytes)
    : budget_(size_t(mib) << 20), slots_(slots), disk_(std::move(disk_dir), disk_max_bytes) {}

void ConversationCache::event(const char* name, int tokens) const {
    std::fprintf(stderr, "strata serve: conversation cache: %s %d tokens; parked=%zu bytes=%zu evictions=%zu\n",
                 name, tokens, entries_.size(), used_, evictions_);
}

void ConversationCache::clear() {
    entries_.clear();
    used_ = 0;
}

int ConversationCache::resume(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                              const std::vector<int32_t>& prompt, bool keep_turn,
                              const std::vector<ImageSpanHash>& live_images,
                              const std::vector<ImageSpanHash>& prompt_images) {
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

    if (!slots_ || !budget_) {
        if (!disk_.enabled()) {
            finalize_live_rings();
            return best;
        }
    }

    auto donor = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        const int raw = shared_prefix(it->ids, prompt, last);
        const int n = aligned(image_safe_prefix(raw, it->image_hashes, prompt_images));
        if (n > best && swa_can_reuse(*s.cache, it->ring_min_pos, int(it->ids.size()), n)) {
            best = n;
            donor = it;
        }
    }
    // Plan 2 G5: if disk session parking is enabled, check whether a verified disk-parked
    // session offers a strictly longer aligned prefix match than live RAM entries (text-only prompts).
    SessionDiskRecord disk_donor;
    bool use_disk_donor = false;
    if (disk_.enabled() && prompt_images.empty()) {
        int disk_best = 0;
        const uint64_t mkey = compute_model_key(s);
        const uint64_t gkey = compute_geometry_key(s);
        const uint32_t kvfmt = static_cast<uint32_t>(kv_format(*s.cache));
        if (disk_.find_best_and_load(mkey, gkey, kvfmt, prompt, group, best, disk_donor, disk_best) &&
            swa_can_reuse(*s.cache, disk_donor.ring_min_pos, int(disk_donor.ids.size()), disk_best)) {
            best = disk_best;
            donor = entries_.end();
            use_disk_donor = true;
        }
    }
    int capture = aligned(available);
    if (keep_turn && donor == entries_.end() && !use_disk_donor && common >= capture) capture = 0;
    if (capture > 0 && has_rings && !swa_can_reuse(*s.cache, live_ring_min, s.cache->len, capture)) capture = 0;
    // Skip re-parking when an identical prefix image (same tokens AND same image hashes) is already parked.
    if (capture > 0) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (int(it->ids.size()) == capture && it->ring_min_pos <= live_ring_min &&
                it->image_hashes == live_images &&
                std::equal(it->ids.begin(), it->ids.end(), live.begin())) {
                if (it != donor) entries_.splice(entries_.end(), entries_, it);
                capture = 0;
                break;
            }
        }
    }
    if (!capture && donor == entries_.end() && !use_disk_donor) {
        finalize_live_rings();
        return best;
    }

    IndexerCache* target_idx = (s.fo && s.fo->dense) ? forward_indexer(*s.fo->dense) : nullptr;
    if (!target_idx && use_disk_donor && s.fo && s.fo->dense && s.g && s.cache) {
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
        regions.push_back({hidden + s.g->hidden_dim, size_t(group) * s.g->hidden_dim * sizeof(float)});
    }
    size_t group_bytes = 0;
    for (const auto& region : regions) group_bytes += region.bytes_per_group;
    size_t ring_bytes = 0;
    for (const auto& ring : ring_regions) ring_bytes += ring.bytes;
    const size_t groups = capture / group;
    const size_t need = groups * group_bytes + ring_bytes + size_t(capture) * sizeof(int32_t);

    // Copy-on-restore: keep the donor parked in entries_ (promoted to MRU) so a sub-agent or
    // title request sharing a prefix never evicts the main chat's parked image.
    size_t donor_bytes = 0;
    size_t donor_slots = 0;
    if (donor != entries_.end()) {
        entries_.splice(entries_.end(), entries_, donor);
        donor_bytes = donor->bytes;
        donor_slots = 1;
    }
    bool park_ram = capture > 0 && slots_ > 0 && budget_ > 0 && donor_slots < slots_ && need <= budget_ - donor_bytes;
    const bool park_disk = capture > 0 && disk_.enabled();
    if (park_ram || park_disk || donor != entries_.end() || use_disk_donor)
        checked(strata::hy4_flash::own::device_sync());
    if (park_ram) {
        while (!entries_.empty() && entries_.begin() != donor &&
               (entries_.size() >= slots_ || used_ + need > budget_)) {
            used_ -= entries_.front().bytes;
            entries_.pop_front();
            ++evictions_;
        }
        park_ram = entries_.size() < slots_ && used_ + need <= budget_ &&
                   strata::core::conversation_memory_admit(strata::core::available_host_bytes(), need, 0);
    }
    if (park_ram || park_disk) {
        try {
            Image image;
            image.bytes = need;
            image.ring_min_pos = live_ring_min;
            image.ids.assign(live.begin(), live.begin() + capture);
            for (const auto& ih : live_images) {
                if (ih.start + ih.rows <= capture) image.image_hashes.push_back(ih);
            }
            if (s.fo && s.fo->dense) forward_export_heat(*s.fo->dense, image.heat);
            if (groups * group_bytes > 0) {
                image.rows.reset(new unsigned char[groups * group_bytes]);
                auto* dst = image.rows.get();
                for (const auto& region : regions) {
                    const size_t n = groups * region.bytes_per_group;
                    checked(cudaMemcpy(dst, region.device, n, cudaMemcpyDeviceToHost));
                    dst += n;
                }
            }
            if (ring_bytes > 0) {
                image.rings.reset(new unsigned char[ring_bytes]);
                auto* dst = image.rings.get();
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
            if (park_disk && live_images.empty()) {
                SessionDiskRecord rec;
                rec.kv_format = static_cast<uint32_t>(kv_format(*s.cache));
                rec.model_key = compute_model_key(s);
                rec.geometry_key = compute_geometry_key(s);
                rec.ring_min_pos = live_ring_min;
                rec.ids = image.ids;
                if (groups * group_bytes > 0 && image.rows)
                    rec.rows.assign(image.rows.get(), image.rows.get() + groups * group_bytes);
                if (ring_bytes > 0 && image.rings)
                    rec.rings.assign(image.rings.get(), image.rings.get() + ring_bytes);
                rec.heat = image.heat;
                if (disk_.save(rec)) {
                    ++disk_saves_;
                    event("parked-disk", capture);
                }
            }
            if (park_ram) {
                entries_.push_back(std::move(image));
                used_ += need;
                event("parked", capture);
            }
        } catch (const std::bad_alloc&) {
            event("skipped", capture);
        }
    } else if (capture) {
        event("skipped", capture);
    }

    if (use_disk_donor) {
        const size_t stored_groups = disk_donor.ids.size() / group;
        const bool rows_ok = disk_donor.rows.size() == stored_groups * group_bytes;
        const bool rings_ok = disk_donor.rings.size() == ring_bytes;
        if (rows_ok && rings_ok) {
            if (!disk_donor.rows.empty()) {
                const auto* src = disk_donor.rows.data();
                for (const auto& region : regions) {
                    checked(cudaMemcpy(region.device, src, size_t(best / group) * region.bytes_per_group,
                                       cudaMemcpyHostToDevice));
                    src += stored_groups * region.bytes_per_group;
                }
            }
            if (!disk_donor.rings.empty() && ring_bytes > 0) {
                const auto* src = disk_donor.rings.data();
                for (const auto& ring : ring_regions) {
                    checked(cudaMemcpy(ring.device, src, ring.bytes, cudaMemcpyHostToDevice));
                    src += ring.bytes;
                }
                if (best < int(disk_donor.ids.size()) && !kv_cache_swa_truncate(*s.cache, best, nullptr))
                    throw std::runtime_error("kv_cache_swa_truncate failed");
            }
            if (s.fo && s.fo->dense && !disk_donor.heat.empty())
                forward_import_heat(*s.fo->dense, disk_donor.heat);
            set_position(*s.cache, target_idx, best);
            if (s.mtp) {
                set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), best);
                s.mtp->forget_speculation();
            }
            ++disk_restores_;
            event("restored-disk", best);
        } else {
            best = 0;
            finalize_live_rings();
        }
    } else if (donor != entries_.end()) {
        const Image& image = *donor;
        const size_t stored_groups = image.ids.size() / group;
        if (image.rows) {
            const auto* src = image.rows.get();
            for (const auto& region : regions) {
                checked(cudaMemcpy(region.device, src, size_t(best / group) * region.bytes_per_group,
                                   cudaMemcpyHostToDevice));
                src += stored_groups * region.bytes_per_group;
            }
        }
        if (image.rings && ring_bytes > 0) {
            const auto* src = image.rings.get();
            for (const auto& ring : ring_regions) {
                checked(cudaMemcpy(ring.device, src, ring.bytes, cudaMemcpyHostToDevice));
                src += ring.bytes;
            }
            if (best < int(image.ids.size()) && !kv_cache_swa_truncate(*s.cache, best, nullptr))
                throw std::runtime_error("kv_cache_swa_truncate failed");
        }
        if (s.fo && s.fo->dense && !image.heat.empty())
            forward_import_heat(*s.fo->dense, image.heat);
        set_position(*s.cache, target_idx, best);
        if (s.mtp) {
            set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), best);
            s.mtp->forget_speculation();
        }
        event("restored", best);
    } else {
        finalize_live_rings();
    }
    return best;
}

bool ConversationCache::park_live_to_disk(const ServeState& s, float* hidden, const std::vector<int32_t>& live) {
    if (!disk_.enabled() || !s.cache || !s.g || live.empty()) return false;
    const int group = std::max(1, s.g->idx_kpool);
    auto aligned = [&](int n) { return std::max(0, (n / group) * group); };
    const int available = std::min(int(live.size()), s.cache->len);
    int capture = aligned(available);
    if (capture <= 0) return false;
    const bool has_rings = s.cache->has_rings();
    const int live_ring_min = has_rings ? std::max(0, s.cache->len - s.cache->swa_window) : 0;
    if (has_rings && !swa_can_reuse(*s.cache, live_ring_min, s.cache->len, capture)) return false;

    IndexerCache* target_idx = (s.fo && s.fo->dense) ? forward_indexer(*s.fo->dense) : nullptr;
    if (target_idx) capture = std::min(capture, aligned(target_idx->valid_pos));
    std::vector<Region> regions;
    std::vector<RingRegion> ring_regions;
    append_regions(regions, ring_regions, *s.cache, target_idx, group);
    if (s.mtp) {
        capture = std::min(capture, aligned(s.mtp->position()));
        append_regions(regions, ring_regions, s.mtp->kv_cache(), &s.mtp->indexer_cache(), group);
        regions.push_back({hidden + s.g->hidden_dim, size_t(group) * s.g->hidden_dim * sizeof(float)});
    }
    if (capture <= 0) return false;
    size_t group_bytes = 0;
    for (const auto& region : regions) group_bytes += region.bytes_per_group;
    size_t ring_bytes = 0;
    for (const auto& ring : ring_regions) ring_bytes += ring.bytes;
    const size_t groups = size_t(capture / group);

    checked(strata::hy4_flash::own::device_sync());
    SessionDiskRecord rec;
    rec.kv_format = static_cast<uint32_t>(kv_format(*s.cache));
    rec.model_key = compute_model_key(s);
    rec.geometry_key = compute_geometry_key(s);
    rec.ring_min_pos = live_ring_min;
    rec.ids.assign(live.begin(), live.begin() + capture);
    if (s.fo && s.fo->dense) forward_export_heat(*s.fo->dense, rec.heat);
    if (groups * group_bytes > 0) {
        rec.rows.resize(groups * group_bytes);
        auto* dst = rec.rows.data();
        for (const auto& region : regions) {
            const size_t n = groups * region.bytes_per_group;
            checked(cudaMemcpy(dst, region.device, n, cudaMemcpyDeviceToHost));
            dst += n;
        }
    }
    if (ring_bytes > 0) {
        rec.rings.resize(ring_bytes);
        auto* dst = rec.rings.data();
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
    if (disk_.save(rec)) {
        ++disk_saves_;
        event("parked-disk", capture);
        return true;
    }
    return false;
}
} // namespace strata::hy4_flash
