#include "strata/hy4flash_gguf/conversation_cache.hpp"
#include "strata/hy4flash_gguf/kv_cache.hpp"
#include "strata/hy4flash_gguf/indexer.hpp"
#include "own/device.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/hy4flash_gguf/mtp.hpp"
#include "strata/hy4flash_gguf/serve.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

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
    if (s.gguf) {
        h = session_hash_string(*s.gguf, h);
        // C9: Strengthen saved-chat key with exact file size + hash of the first 64 KiB GGUF header
        // so replacing a model file at the same path never silently restores incompatible KV!
        struct HeaderSig {
            uint64_t size = 0;
            int64_t mtime_ns = 0;
            uint64_t hdr_hash = 0;
        };
        static std::mutex sig_mu;
        static std::unordered_map<std::string, HeaderSig> sig_cache;
        std::error_code ec;
        const uint64_t fsz = std::filesystem::file_size(*s.gguf, ec);
        if (!ec) {
            const auto mt = std::filesystem::last_write_time(*s.gguf, ec);
            const int64_t mt_ns = ec ? 0 : static_cast<int64_t>(mt.time_since_epoch().count());
            uint64_t hdr_h = 0;
            bool cached_hit = false;
            {
                std::lock_guard<std::mutex> lk(sig_mu);
                auto it = sig_cache.find(*s.gguf);
                if (it != sig_cache.end() && it->second.size == fsz && it->second.mtime_ns == mt_ns) {
                    hdr_h = it->second.hdr_hash;
                    cached_hit = true;
                }
            }
            if (!cached_hit) {
                hdr_h = session_fnv1a_init();
                std::ifstream f(*s.gguf, std::ios::binary);
                if (f) {
                    std::vector<uint8_t> buf(65536);
                    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
                    const std::streamsize got = f.gcount();
                    if (got > 0) hdr_h = session_fnv1a_update(hdr_h, buf.data(), static_cast<std::size_t>(got));
                }
                std::lock_guard<std::mutex> lk(sig_mu);
                sig_cache[*s.gguf] = HeaderSig{fsz, mt_ns, hdr_h};
            }
            h = session_fnv1a_update(h, &fsz, sizeof(fsz));
            h = session_fnv1a_update(h, &hdr_h, sizeof(hdr_h));
        }
    }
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

size_t estimate_capture_bytes(const ServeState& s, int capture, int group,
                              const std::vector<ImageSpanHash>& live_images,
                              size_t group_bytes, size_t ring_bytes) {
    size_t n_spans = 0;
    for (const auto& ih : live_images) {
        if (ih.start + ih.rows <= capture) ++n_spans;
    }
    size_t heat_bytes = 0;
    if (s.g && s.fo && s.fo->dense && s.g->n_experts > 0) {
        size_t n_moe_layers = 0;
        for (const auto& l : s.g->layers) {
            if (l.expert_ordinal >= 0) ++n_moe_layers;
        }
        heat_bytes = n_moe_layers * static_cast<size_t>(s.g->n_experts) * sizeof(uint16_t);
    }
    return size_t(capture) * sizeof(int32_t) +
           n_spans * sizeof(SessionImageSpan) +
           size_t(capture / group) * group_bytes +
           ring_bytes + heat_bytes;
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
    if (const char* e = std::getenv("STRATA_HY4_FLASH_SESSION_DEBOUNCE_MS")) {
        const int v = std::atoi(e);
        if (v >= 0) bg_debounce_ms_ = v;
    }
    if (const char* e = std::getenv("STRATA_HY4_FLASH_SESSION_MIN_TOKENS")) {
        const int v = std::atoi(e);
        if (v >= 0) bg_min_tokens_ = v;
    }
    if (tier_.ssd_enabled()) {
        bg_writer_.start(cfg.ram_budget_bytes, bg_debounce_ms_, [this](bool is_evict, int tokens) {
            event_locked(is_evict ? "evicted-ssd-bg" : "parked-ssd-bg", tokens);
        });
    }
}

ConversationCache::~ConversationCache() {
    bg_writer_.stop();
}

void ConversationCache::cancel_pending_background_save() {
    bg_writer_.cancel_debounced();
}

void ConversationCache::flush_background_saves() {
    bg_writer_.flush();
}

void ConversationCache::event_locked(const char* name, int tokens) const {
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

// Note: `serve.cpp` serializes `resume()`, `clear()`, and save requests on the single serving thread,
// so `detach_inflight_ids()` + `clear_ram()` never race concurrent foreground `resume()` calls.
void ConversationCache::clear() {
    cancel_pending_background_save();
    bg_writer_.detach_inflight_ids();
    prompt_ckpt_.clear();
    system_ckpt_.clear();
    std::lock_guard<std::mutex> tlk(tier_mu_);
    tier_.clear_ram();
}

size_t ConversationCache::parked_count() const {
    std::lock_guard<std::mutex> tlk(tier_mu_);
    return tier_.ram_entry_count();
}
size_t ConversationCache::used_bytes() const {
    size_t tier_bytes = 0;
    {
        std::lock_guard<std::mutex> tlk(tier_mu_);
        tier_bytes = tier_.ram_used_bytes();
    }
    return tier_bytes + bg_writer_.untracked_write_bytes();
}
size_t ConversationCache::evictions() const {
    std::lock_guard<std::mutex> tlk(tier_mu_);
    const auto& st = tier_.stats();
    return static_cast<size_t>(st.ram_evict_to_ssd + st.ram_evict_dropped);
}
bool ConversationCache::disk_enabled() const {
    std::lock_guard<std::mutex> tlk(tier_mu_);
    return tier_.ssd_enabled();
}
size_t ConversationCache::disk_saves() const {
    std::lock_guard<std::mutex> tlk(tier_mu_);
    const auto& st = tier_.stats();
    return static_cast<size_t>(st.ram_evict_to_ssd + st.ssd_direct_parks);
}
size_t ConversationCache::disk_restores() const {
    std::lock_guard<std::mutex> tlk(tier_mu_);
    return static_cast<size_t>(tier_.stats().ssd_restores);
}
Session3TierStats ConversationCache::stats() const {
    std::lock_guard<std::mutex> tlk(tier_mu_);
    return tier_.stats();
}
std::string ConversationCache::telemetry_info_line() const {
    std::lock_guard<std::mutex> tlk(tier_mu_);
    return tier_.telemetry_info_line();
}

bool ConversationCache::capture_ring_checkpoint(const ServeState& s, int pos, const std::vector<int32_t>& ids,
                                                const std::vector<ImageSpanHash>& images, int32_t rope_delta,
                                                RingCheckpoint& out) {
    if (!s.cache || !s.g || !s.cache->has_rings() || pos <= 0 || static_cast<int>(ids.size()) < pos)
        return false;
    if (s.cache->len < pos) return false;
    const int rcap = ring_capacity(*s.cache);
    const int rmin = std::max(s.cache->ring_valid_lo, std::max(0, s.cache->len - rcap));
    if (!swa_can_reuse(*s.cache, rmin, s.cache->len, pos)) return false;

    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    std::vector<Region> dummy_regions;
    std::vector<RingRegion> ring_regions;
    append_regions(dummy_regions, ring_regions, *s.cache, nullptr, group);
    if (s.mtp) append_regions(dummy_regions, ring_regions, s.mtp->kv_cache(), nullptr, group);
    size_t ring_bytes = 0;
    for (const auto& r : ring_regions) ring_bytes += r.bytes;
    if (ring_bytes == 0) return false;

    try {
        checked(strata::hy4_flash::own::device_sync());
        out.rings.resize(ring_bytes);
        auto* dst = out.rings.data();
        for (const auto& r : ring_regions) {
            checked(cudaMemcpy(dst, r.device, r.bytes, cudaMemcpyDeviceToHost));
            if (r.is_pos) {
                auto* p = reinterpret_cast<int32_t*>(dst);
                const size_t cnt = r.bytes / sizeof(int32_t);
                for (size_t i = 0; i < cnt; ++i)
                    if (p[i] >= pos) p[i] = KvCache::kInvalidPos;
            }
            dst += r.bytes;
        }
        out.pos = pos;
        out.ring_min_pos = rmin;
        out.model_key = compute_model_key(s);
        out.geometry_key = compute_geometry_key(s);
        out.kv_format = static_cast<uint32_t>(kv_format(*s.cache));
        out.ids.assign(ids.begin(), ids.begin() + pos);
        out.images.clear();
        for (const auto& ih : images)
            if (ih.start + ih.rows <= pos) out.images.push_back(ih);
        out.rope_delta = out.images.empty() ? 0 : rope_delta;
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata serve: SWA ring checkpoint capture failed: %s\n", e.what());
        (void) cudaGetLastError();
        out.clear();
        return false;
    }
}

bool ConversationCache::checkpoint_prompt_rings(const ServeState& s, int pos, const std::vector<int32_t>& ids,
                                                const std::vector<ImageSpanHash>& images, int32_t rope_delta) {
    return capture_ring_checkpoint(s, pos, ids, images, rope_delta, prompt_ckpt_);
}

bool ConversationCache::checkpoint_system_rings(const ServeState& s, int pos, const std::vector<int32_t>& ids,
                                                const std::vector<ImageSpanHash>& images, int32_t rope_delta) {
    return capture_ring_checkpoint(s, pos, ids, images, rope_delta, system_ckpt_);
}

bool ConversationCache::checkpoint_turn_end_rings(const ServeState& s, int pos, const std::vector<int32_t>& ids,
                                                  const std::vector<ImageSpanHash>& images, int32_t rope_delta) {
    return capture_ring_checkpoint(s, pos, ids, images, rope_delta, turn_end_ckpt_);
}

bool ConversationCache::has_system_checkpoint_for(const std::vector<int32_t>& ids, int pos) const {
    if (!system_ckpt_.valid() || pos <= 0 || system_ckpt_.pos != pos || static_cast<int>(ids.size()) < pos)
        return false;
    return std::equal(system_ckpt_.ids.begin(), system_ckpt_.ids.end(), ids.begin());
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
    const int live_ring_min = has_rings ? std::max(s.cache->ring_valid_lo, std::max(0, s.cache->len - rcap)) : 0;

    int best = aligned(std::min(common, last));
    if (!swa_can_reuse(*s.cache, live_ring_min, available, best)) best = 0;

    // C1: Check lightweight (~11 MB) SWA ring checkpoints (prompt-end & system-prompt boundary).
    // Because sparse KV & pooled indexer keys stay resident up to `available`, restoring just the
    // 30 SWA rings (~0.5 ms) resumes follow-up turns after thinking-strip AND shared system prompts!
    const uint64_t mkey = compute_model_key(s);
    const uint64_t gkey = compute_geometry_key(s);
    const uint32_t kvfmt = static_cast<uint32_t>(kv_format(*s.cache));
    const RingCheckpoint* chosen_ckpt = nullptr;
    int ckpt_best = best;
    if (has_rings && available > 0) {
        const RingCheckpoint* cands[3] = {&turn_end_ckpt_, &prompt_ckpt_, &system_ckpt_};
        for (const RingCheckpoint* ck : cands) {
            if (!ck->valid() || ck->pos > available) continue;
            if (ck->model_key != mkey || ck->geometry_key != gkey || ck->kv_format != kvfmt) continue;
            // Verify live sparse KV still matches ck->ids[0..ck->pos) so sparse KV + indexer are 100% consistent.
            if (!std::equal(ck->ids.begin(), ck->ids.end(), live.begin())) continue;
            const int ck_common = image_safe_prefix(shared_prefix(ck->ids, prompt, ck->pos), ck->images, prompt_images);
            const int target = aligned(std::min(ck_common, last));
            if (target > ckpt_best && swa_can_reuse(*s.cache, ck->ring_min_pos, ck->pos, target)) {
                ckpt_best = target;
                chosen_ckpt = ck;
            }
        }
    }

    auto restore_ring_ckpt = [&](const RingCheckpoint& ck, int target) -> bool {
        IndexerCache* target_idx = (s.fo && s.fo->dense) ? forward_indexer(*s.fo->dense) : nullptr;
        if (target_idx && target > target_idx->valid_pos) return false;
        if (s.mtp && target > s.mtp->position()) return false;
        std::vector<Region> dummy_regions;
        std::vector<RingRegion> ring_regions;
        append_regions(dummy_regions, ring_regions, *s.cache, nullptr, group);
        if (s.mtp) append_regions(dummy_regions, ring_regions, s.mtp->kv_cache(), nullptr, group);
        size_t ring_bytes = 0;
        for (const auto& r : ring_regions) ring_bytes += r.bytes;
        if (ck.rings.size() != ring_bytes || ring_bytes == 0) return false;
        try {
            checked(strata::hy4_flash::own::device_sync());
            const auto* src = ck.rings.data();
            for (const auto& r : ring_regions) {
                checked(cudaMemcpy(r.device, src, r.bytes, cudaMemcpyHostToDevice));
                src += r.bytes;
            }
            if ((target < ck.pos || (s.cache->ssd_spill && target < s.cache->len)) &&
                !kv_cache_swa_truncate(*s.cache, target, nullptr)) return false;
            s.cache->ring_valid_lo = std::max(0, ck.ring_min_pos);
            set_position(*s.cache, target_idx, target);
            if (s.mtp) {
                set_position(s.mtp->kv_cache(), &s.mtp->indexer_cache(), target);
                s.mtp->forget_speculation();
            }
            std::fprintf(stderr, "HY4_FLASH_SWA_CKPT_RESTORE kind=%s pos=%d->%d ring_mib=%.2f\n",
                         (&ck == &turn_end_ckpt_) ? "turn_end" : ((&ck == &prompt_ckpt_) ? "prompt" : "system"),
                         ck.pos, target,
                         static_cast<double>(ring_bytes) / (1024.0 * 1024.0));
            return true;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata serve: SWA ring checkpoint restore failed (%s)\n", e.what());
            (void) cudaGetLastError();
            return false;
        }
    };

    if (chosen_ckpt != nullptr) best = ckpt_best;

    const bool ssd_spill_active = s.cache->ssd_spill || (s.mtp && s.mtp->kv_cache().ssd_spill);
    auto finalize_live_rings = [&] {
        if (!has_rings && !ssd_spill_active) return;
        if (best == 0 && s.cache->len > 0) {
            if (!kv_cache_reset(*s.cache, nullptr)) throw std::runtime_error("kv_cache_reset failed");
        } else if (best > 0 && best < s.cache->len) {
            if (!kv_cache_swa_truncate(*s.cache, best, nullptr))
                throw std::runtime_error("kv_cache_swa_truncate failed");
        }
    };

    const bool tier_is_enabled = [&] {
        // E12 SSD spill stores sparse KV in a compact circular host ring + SSD file; skip full-session
        // contiguous snapshots until ring-aware export/import exists.
        if (ssd_spill_active) return false;
        std::lock_guard<std::mutex> tlk(tier_mu_);
        return tier_.enabled();
    }();
    if (!tier_is_enabled) {
        if (chosen_ckpt != nullptr && restore_ring_ckpt(*chosen_ckpt, best)) {
            if (restored_rope_delta_out)
                *restored_rope_delta_out = (best > 0 && !prompt_images.empty()) ? chosen_ckpt->rope_delta : 0;
            return best;
        }
        if (chosen_ckpt != nullptr) best = 0;
        finalize_live_rings();
        if (restored_rope_delta_out)
            *restored_rope_delta_out = (best > 0 && !prompt_images.empty()) ? live_rope_delta : 0;
        return best;
    }

    const std::vector<SessionImageSpan> prompt_spans = to_session_spans(prompt_images);
    auto swa_check = [&](int32_t rmin, int stored_len, int target_len) -> bool {
        return swa_can_reuse(*s.cache, rmin, stored_len, target_len);
    };
    Session3TierManager::Match match;
    std::shared_ptr<const SessionPayload> ram_donor;
    session_disk_detail::RawIo ssd_open_io;
    uint64_t ssd_open_fsz = 0;
    std::filesystem::path pinned_ssd_path;
    struct SsdPinGuard {
        std::mutex& mu;
        Session3TierManager& mgr;
        AsyncSessionSpillWriter& writer;
        std::filesystem::path& path;
        ~SsdPinGuard() {
            if (!path.empty()) {
                bool need_reconcile = false;
                {
                    std::lock_guard<std::mutex> tlk(mu);
                    mgr.unpin_ssd_restore(path);
                    need_reconcile = mgr.ssd_over_quota();
                    path.clear();
                }
                if (need_reconcile) {
                    try { writer.request_quota_reconcile(); } catch (...) {}
                }
            }
        }
    } ssd_pin_guard{tier_mu_, tier_, bg_writer_, pinned_ssd_path};
    {
        std::lock_guard<std::mutex> tlk(tier_mu_);
        for (int attempt = 0; attempt < 8; ++attempt) {
            match = tier_.find_best(mkey, gkey, kvfmt, prompt, prompt_spans, group, best, swa_check);
            if (match.tier == Session3TierManager::Tier::Ram) {
                // Acquire shared ownership under tier_mu_ so an in-flight spill commit cannot drop the donor.
                ram_donor = tier_.restore_ram_shared(match.ram_id, /*count_restore=*/false);
                break;
            }
            if (match.tier == Session3TierManager::Tier::Ssd) {
                // Acquire BOTH a restore pin and an open file handle under tier_mu_ so concurrent eviction,
                // C2 supersession, or disk-floor reclamation cannot delete the donor before we read it.
                if (ssd_open_io.open_read_regular(match.ssd_path, ssd_open_fsz)) {
                    tier_.pin_ssd_restore(match.ssd_path);
                    pinned_ssd_path = match.ssd_path;
                    break;
                }
                tier_.mark_ssd_restore_failed(match.ssd_path);
                match = Session3TierManager::Match{};
                continue;
            }
            break;
        }
    }
    const bool have_donor = (match.tier != Session3TierManager::Tier::None);
    if (have_donor) {
        best = match.matched_tokens;
        chosen_ckpt = nullptr;
    }

    int capture = aligned(available);
    if (keep_turn && !have_donor && (common >= capture || chosen_ckpt != nullptr)) capture = 0;
    if (capture > 0 && has_rings && !swa_can_reuse(*s.cache, live_ring_min, s.cache->len, capture)) capture = 0;

    // Skip re-parking when an identical prefix image (same tokens AND same image hashes) is already parked in RAM.
    const uint64_t protect_ram_id = (match.tier == Session3TierManager::Tier::Ram) ? match.ram_id : 0;
    if (capture > 0) {
        const std::vector<SessionImageSpan> live_spans = to_session_spans(live_images, capture);
        std::lock_guard<std::mutex> tlk(tier_mu_);
        if (tier_.touch_if_parked_in_ram(live, size_t(capture), live_spans, live_ring_min, protect_ram_id)) {
            capture = 0;
        }
    }
    if (!capture && !have_donor) {
        if (chosen_ckpt != nullptr && restore_ring_ckpt(*chosen_ckpt, best)) {
            if (restored_rope_delta_out)
                *restored_rope_delta_out = (best > 0 && !prompt_images.empty()) ? chosen_ckpt->rope_delta : 0;
            return best;
        }
        if (chosen_ckpt != nullptr) best = 0;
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

    // Step 1: Park live GPU conversation into Tier-2 RAM (throttling before capture if SSD writes lag budget).
    if (capture > 0) {
        Session3TierManager::DeferredSpillList deferred_evicts;
        std::pair<uint64_t, std::shared_ptr<const SessionPayload>> deferred_direct{0, nullptr};
        auto cleanup_unqueued_inflight = [&]() {
            if (deferred_evicts.empty() && deferred_direct.first == 0) return;
            std::lock_guard<std::mutex> tlk(tier_mu_);
            for (const auto& ev : deferred_evicts) {
                if (ev.first != 0) tier_.complete_inflight_evict(ev.first);
            }
            if (deferred_direct.first != 0) tier_.complete_inflight_evict(deferred_direct.first);
            deferred_evicts.clear();
            deferred_direct = {0, nullptr};
        };
        try {
            const size_t est_bytes = estimate_capture_bytes(s, capture, group, live_images, group_bytes, ring_bytes);
            auto resident_with_detached_donor = [&]() -> size_t {
                std::lock_guard<std::mutex> tlk(tier_mu_);
                size_t r = tier_.ram_resident_bytes();
                if (ram_donor && !tier_.contains_ram_id(match.ram_id)) r += ram_donor->memory_bytes();
                return r;
            };
            bg_writer_.wait_for_write_budget(est_bytes, resident_with_detached_donor());
            // Keep peak transient DRAM <= ram_budget + 1 payload (including SSD-only budget == 0!) when a
            // detached/in-flight RAM donor is retained: skip capturing another outgoing conversation if both
            // would coexist past the transient bound.
            const bool exceeds_donor_bound = [&]() -> bool {
                if (!ram_donor) return false;
                std::lock_guard<std::mutex> tlk(tier_mu_);
                if (tier_.contains_resident_ram_id(match.ram_id)) return false;
                const size_t budget = tier_.ram_budget_bytes();
                const size_t d_bytes = ram_donor->memory_bytes();
                const size_t res_bytes = tier_.ram_resident_bytes();
                return res_bytes + std::min(d_bytes, est_bytes) > budget;
            }();
            if (exceeds_donor_bound) {
                std::lock_guard<std::mutex> tlk(tier_mu_);
                event_locked("skipped", capture);
            } else {
                SessionPayload captured;
                capture_device_payload(s, regions, ring_regions, live, live_images,
                                       capture, group, live_ring_min, live_rope_delta,
                                       group_bytes, ring_bytes, captured);
                if (bg_writer_.running()) {
                    auto shared_cap = std::make_shared<SessionPayload>(std::move(captured));
                    const size_t cap_bytes = shared_cap->memory_bytes();
                    Session3TierManager::ParkOutcome outcome = Session3TierManager::ParkOutcome::Skipped;
                    bool flushed_empty = false;
                    for (;;) {
                        const size_t avail_slots = bg_writer_.available_urgent_slots();
                        if (avail_slots == 0) {
                            bg_writer_.wait_for_write_budget(cap_bytes, resident_with_detached_donor());
                            continue;
                        }
                        bool need_drain = false;
                        bool direct_queued = false;
                        {
                            std::lock_guard<std::mutex> tlk(tier_mu_);
                            outcome = tier_.park_shared_defer_evicts(
                                shared_cap, protect_ram_id, ram_admit, deferred_evicts, deferred_direct,
                                /*allow_sync_fallback=*/false, avail_slots, &need_drain);
                            direct_queued = (deferred_direct.second != nullptr);
                            if (!need_drain) {
                                if (outcome == Session3TierManager::ParkOutcome::ParkedRam) {
                                    event_locked("parked-ram", capture);
                                } else if (outcome == Session3TierManager::ParkOutcome::SpilledDirectSsd) {
                                    event_locked(direct_queued ? "queued-ssd-direct" : "parked-ssd-direct", capture);
                                } else if (outcome == Session3TierManager::ParkOutcome::Skipped) {
                                    event_locked("skipped", capture);
                                }
                            }
                        }
                        const bool had_batch = !deferred_evicts.empty() || deferred_direct.second != nullptr;
                        bg_writer_.enqueue_urgent(deferred_evicts, &deferred_direct);
                        deferred_evicts.clear();
                        deferred_direct = {0, nullptr};
                        if (!need_drain) break;
                        // Release tier_mu_ and let the sole background writer drain before retrying eviction/spill.
                        if (!had_batch) {
                            if (flushed_empty) {
                                std::lock_guard<std::mutex> tlk(tier_mu_);
                                event_locked("skipped", capture);
                                break;
                            }
                            bg_writer_.flush();
                            flushed_empty = true;
                        } else {
                            flushed_empty = false;
                            bg_writer_.wait_for_write_budget(cap_bytes, resident_with_detached_donor());
                        }
                    }
                } else {
                    std::lock_guard<std::mutex> tlk(tier_mu_);
                    const auto outcome = tier_.park(std::move(captured), protect_ram_id, ram_admit);
                    if (outcome == Session3TierManager::ParkOutcome::ParkedRam) {
                        event_locked("parked-ram", capture);
                    } else if (outcome == Session3TierManager::ParkOutcome::SpilledDirectSsd) {
                        event_locked("parked-ssd-direct", capture);
                    } else if (outcome == Session3TierManager::ParkOutcome::Skipped) {
                        event_locked("skipped", capture);
                    }
                }
            }
        } catch (const std::bad_alloc&) {
            cleanup_unqueued_inflight();
            std::lock_guard<std::mutex> tlk(tier_mu_);
            event_locked("skipped", capture);
        }
    }

    // Step 2: Restore winning donor (zero-copy shared_ptr from Tier-2 RAM, or unlocked Tier-3 SSD load).
    if (match.tier == Session3TierManager::Tier::Ssd) {
        if (bg_writer_.running()) {
            // Throttle BEFORE allocating the full SessionDiskRecord using verified file size.
            size_t resident_now = 0;
            {
                std::lock_guard<std::mutex> tlk(tier_mu_);
                resident_now = tier_.ram_resident_bytes();
            }
            bg_writer_.wait_for_write_budget(static_cast<size_t>(ssd_open_fsz), resident_now);
        }
        SessionDiskRecord rec;
        const bool read_ok = SessionDiskStore::load_verified_open(
            ssd_open_io, ssd_open_fsz, mkey, gkey, kvfmt, rec);
        ssd_open_io.close();
        if (!pinned_ssd_path.empty()) {
            bool need_reconcile = false;
            {
                std::lock_guard<std::mutex> tlk(tier_mu_);
                tier_.unpin_ssd_restore(pinned_ssd_path);
                need_reconcile = tier_.ssd_over_quota();
                pinned_ssd_path.clear();
            }
            if (need_reconcile) bg_writer_.request_quota_reconcile();
        }
        // Revalidate loaded record against requested prompt prefix, image spans, and SWA ring floor so a
        // concurrent atomic replacement published before index commit can never restore mismatched SWA state.
        bool record_matches_selection = false;
        if (read_ok) {
            const int rec_common = image_safe_prefix_spans(
                shared_prefix(rec.ids, prompt, static_cast<int>(rec.ids.size())),
                rec.image_spans, prompt_spans);
            const int rec_aligned = aligned(std::min(rec_common, last));
            record_matches_selection =
                (best > 0 && rec_aligned >= best &&
                 swa_can_reuse(*s.cache, rec.ring_min_pos, static_cast<int>(rec.ids.size()), best));
        }
        std::shared_ptr<const SessionPayload> disk_donor;
        bool loaded_ssd = false;
        if (!read_ok) {
            std::lock_guard<std::mutex> tlk(tier_mu_);
            tier_.mark_ssd_restore_failed(match.ssd_path);
        } else if (record_matches_selection) {
            Session3TierManager::DeferredSpillList deferred_evicts;
            try {
                disk_donor = std::make_shared<SessionPayload>(SessionPayload::from_disk_record(std::move(rec)));
                if (bg_writer_.running()) {
                    const size_t donor_bytes = disk_donor->memory_bytes();
                    bool first_iter = true;
                    bool flushed_empty = false;
                    for (;;) {
                        const size_t avail_slots = bg_writer_.available_urgent_slots();
                        if (avail_slots == 0) {
                            size_t resident_now = 0;
                            {
                                std::lock_guard<std::mutex> tlk(tier_mu_);
                                resident_now = tier_.ram_resident_bytes();
                            }
                            bg_writer_.wait_for_write_budget(donor_bytes, resident_now);
                            continue;
                        }
                        bool need_drain = false;
                        {
                            std::lock_guard<std::mutex> tlk(tier_mu_);
                            loaded_ssd = tier_.complete_ssd_restore_shared(
                                match.ssd_path, disk_donor, ram_admit, protect_ram_id, &deferred_evicts,
                                /*allow_sync_fallback=*/false, avail_slots, &need_drain, first_iter);
                        }
                        first_iter = false;
                        const bool had_batch = !deferred_evicts.empty();
                        bg_writer_.enqueue_urgent(deferred_evicts, nullptr);
                        deferred_evicts.clear();
                        if (!need_drain) break;
                        if (!had_batch) {
                            if (flushed_empty) {
                                loaded_ssd = true;  // payload is verified in disk_donor; skip RAM promotion
                                break;
                            }
                            bg_writer_.flush();
                            flushed_empty = true;
                        } else {
                            flushed_empty = false;
                            size_t resident_now = 0;
                            {
                                std::lock_guard<std::mutex> tlk(tier_mu_);
                                resident_now = tier_.ram_resident_bytes();
                            }
                            bg_writer_.wait_for_write_budget(donor_bytes, resident_now);
                        }
                    }
                } else {
                    std::lock_guard<std::mutex> tlk(tier_mu_);
                    loaded_ssd = tier_.complete_ssd_restore_shared(
                        match.ssd_path, disk_donor, ram_admit, protect_ram_id, nullptr);
                }
            } catch (const std::bad_alloc&) {
                if (!deferred_evicts.empty()) {
                    std::lock_guard<std::mutex> tlk(tier_mu_);
                    for (const auto& ev : deferred_evicts) {
                        if (ev.first != 0) tier_.complete_inflight_evict(ev.first);
                    }
                    deferred_evicts.clear();
                }
                loaded_ssd = (disk_donor != nullptr);
            }
        }
        if (loaded_ssd && disk_donor &&
            restore_device_payload(s, *disk_donor, regions, ring_regions, target_idx,
                                   best, group, group_bytes, ring_bytes)) {
            if (restored_rope_delta_out)
                *restored_rope_delta_out = prompt_images.empty() ? 0 : disk_donor->rope_delta;
            std::lock_guard<std::mutex> tlk(tier_mu_);
            event_locked("restored-ssd", best);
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
        if (ram_donor &&
            restore_device_payload(s, *ram_donor, regions, ring_regions, target_idx,
                                   best, group, group_bytes, ring_bytes)) {
            if (restored_rope_delta_out)
                *restored_rope_delta_out = prompt_images.empty() ? 0 : ram_donor->rope_delta;
            std::lock_guard<std::mutex> tlk(tier_mu_);
            tier_.note_ram_restore();
            event_locked("restored-ram", best);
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
        if (chosen_ckpt != nullptr && restore_ring_ckpt(*chosen_ckpt, best)) {
            if (restored_rope_delta_out)
                *restored_rope_delta_out = (best > 0 && !prompt_images.empty()) ? chosen_ckpt->rope_delta : 0;
            return best;
        }
        if (chosen_ckpt != nullptr) best = 0;
        if (restored_rope_delta_out)
            *restored_rope_delta_out = (best > 0 && !prompt_images.empty()) ? live_rope_delta : 0;
        finalize_live_rings();
    }
    return best;
}

bool ConversationCache::park_live_to_disk(const ServeState& s, float* hidden, const std::vector<int32_t>& live,
                                          const std::vector<ImageSpanHash>& live_images,
                                          int32_t live_rope_delta) {
    if (!disk_enabled() || !s.cache || !s.g || live.empty() || s.cache->ssd_spill ||
        (s.mtp && s.mtp->kv_cache().ssd_spill)) return false;
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    auto aligned = [&](int n) { return std::max(0, (n / group) * group); };
    const int available = std::min(int(live.size()), s.cache->len);
    int capture = aligned(available);
    if (capture <= 0) return false;
    const bool has_rings = s.cache->has_rings();
    const int rcap = has_rings ? ring_capacity(*s.cache) : 0;
    const int live_ring_min = has_rings ? std::max(s.cache->ring_valid_lo, std::max(0, s.cache->len - rcap)) : 0;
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

    if (bg_writer_.running()) {
        const size_t est_bytes = estimate_capture_bytes(s, capture, group, live_images, group_bytes, ring_bytes);
        size_t resident_now = 0;
        {
            std::lock_guard<std::mutex> tlk(tier_mu_);
            resident_now = tier_.ram_resident_bytes();
        }
        bg_writer_.wait_for_write_budget(est_bytes, resident_now);
    }
    checked(strata::hy4_flash::own::device_sync());
    SessionPayload captured;
    capture_device_payload(s, regions, ring_regions, live, live_images,
                           capture, group, live_ring_min, live_rope_delta,
                           group_bytes, ring_bytes, captured);
    if (bg_writer_.running()) {
        // Route explicit synchronous direct save through the sole background writer so it never races
        // an in-flight unlocked execute_ssd_write().
        return bg_writer_.write_sync_direct(std::make_shared<SessionPayload>(std::move(captured)));
    }
    std::lock_guard<std::mutex> tlk(tier_mu_);
    if (tier_.park_ssd_direct(captured)) {
        event_locked("parked-ssd-direct", capture);
        return true;
    }
    return false;
}

bool ConversationCache::schedule_background_disk_save(const ServeState& s, float* hidden,
                                                      const std::vector<int32_t>& live,
                                                      const std::vector<ImageSpanHash>& live_images,
                                                      int32_t live_rope_delta) {
    if (!bg_writer_.running() || !disk_enabled() || !s.cache || !s.g || live.empty() || s.cache->ssd_spill ||
        (s.mtp && s.mtp->kv_cache().ssd_spill)) return false;
    const int group = std::max(1, s.g->idx_key_dim > 0 ? s.g->idx_kpool : 1);
    auto aligned = [&](int n) { return std::max(0, (n / group) * group); };
    const int available = std::min(int(live.size()), s.cache->len);
    int capture = aligned(available);
    // C2: Skip short chats (< bg_min_tokens_, default 1024) to avoid churning SSD for tiny turns.
    if (capture < bg_min_tokens_) return false;
    const bool has_rings = s.cache->has_rings();
    const int rcap = has_rings ? ring_capacity(*s.cache) : 0;
    const int live_ring_min = has_rings ? std::max(s.cache->ring_valid_lo, std::max(0, s.cache->len - rcap)) : 0;
    if (has_rings && !swa_can_reuse(*s.cache, live_ring_min, s.cache->len, capture)) return false;

    IndexerCache* target_idx = (s.fo && s.fo->dense) ? forward_indexer(*s.fo->dense) : nullptr;
    if (target_idx) capture = std::min(capture, aligned(target_idx->valid_pos));
    if (capture < bg_min_tokens_) return false;
    std::vector<Region> regions;
    std::vector<RingRegion> ring_regions;
    append_regions(regions, ring_regions, *s.cache, target_idx, group);
    if (s.mtp) {
        capture = std::min(capture, aligned(s.mtp->position()));
        if (capture < bg_min_tokens_) return false;
        append_regions(regions, ring_regions, s.mtp->kv_cache(), &s.mtp->indexer_cache(), group);
        regions.push_back({hidden + s.g->hidden_dim, nullptr, 0, size_t(group) * s.g->hidden_dim * sizeof(float)});
    }
    size_t group_bytes = 0;
    for (const auto& region : regions) group_bytes += region.bytes_per_group;
    size_t ring_bytes = 0;
    for (const auto& ring : ring_regions) ring_bytes += ring.bytes;

    const size_t est_bytes = estimate_capture_bytes(s, capture, group, live_images, group_bytes, ring_bytes);
    size_t resident_now = 0;
    {
        std::lock_guard<std::mutex> tlk(tier_mu_);
        resident_now = tier_.ram_resident_bytes();
    }
    bg_writer_.wait_for_write_budget(est_bytes, resident_now);
    checked(strata::hy4_flash::own::device_sync());
    SessionPayload captured;
    capture_device_payload(s, regions, ring_regions, live, live_images,
                           capture, group, live_ring_min, live_rope_delta,
                           group_bytes, ring_bytes, captured);
    bg_writer_.schedule_debounced(std::make_shared<SessionPayload>(std::move(captured)));
    return true;
}
} // namespace strata::hy4_flash
