#pragma once
// engine/src/glimmer/glimmer_kv_pool.hpp - Pure-CPU paged global KV allocator, Radix prefix cache,
// and 3-tier (VRAM -> RAM -> NVMe SSD) slab tracker for Muse-Glimmer C1-C64 batching.
//
// Invariants:
//   - 64-token global pages, single lockstep refcount[] + free_list across all 13 global layers.
//   - O(1) share_prefix() increments refcount[] without copying KV bytes.
//   - Lazy CoW on partial-page writes (reports CowCopy pairs before mutation).
//   - Atomic prepare_write(): verifies sufficient free pages BEFORE mutating refcounts/page tables.
//   - Deferred pending_release: pages dropped while async GPU commits are in flight are held in
//     pending_release until complete_release(fence) is called — never prematurely recycled!
//   - Hash-matched Radix prefix cache with image-digest safety (different image digests never alias!).
//   - Demand-aware idle-then-active victim selection (evict_idle_cached, pick_active_victim).
//   - 3-tier TieredKvTracker: Tier 0 VRAM pages -> Tier 1 RAM pages -> Tier 2 16 KiB-aligned
//     O_DIRECT NVMe SSD 4,096-token slabs + atomic persistent prefix snapshot manifest.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer {

inline constexpr int64_t kKvPageTokens = 64;
inline constexpr int64_t kKvGlobalLayers = 13;
inline constexpr int64_t kKvSsdSlabTokens = 4096;
inline constexpr size_t  kKvDirectAlignBytes = 16384; // 16 KiB O_DIRECT alignment

struct KvCowCopy {
    int32_t src = -1;
    int32_t dst = -1;
};

struct KvPrepareResult {
    bool ok = false;
    int64_t dirty_lo = 0;
    int64_t dirty_hi = -1;
    std::vector<KvCowCopy> cow_copies;
    std::string err;
};

struct KvPendingRelease {
    uint64_t fence = 0;
    std::vector<int32_t> pages;
};

struct KvSlotCandidate {
    int slot = -1;
    bool active = false;
    bool cached = false;
    bool protected_slot = false;
    uint64_t last_used = 0;
    int64_t held_pages = 0;
    int64_t need_pages = 0;
    int64_t exclusive_pages = 0;
};

struct KvPageHashKey {
    uint64_t parent_hash = 0;
    uint64_t tokens_hash = 0;
    uint64_t image_digest = 0; // 0 for text-only pages; non-zero isolates image prefixes safely
    uint64_t isolation_tag = 0; // 0 for standard requests; non-zero isolates MongrelKV namespaces

    bool operator==(const KvPageHashKey& o) const noexcept {
        return parent_hash == o.parent_hash &&
               tokens_hash == o.tokens_hash &&
               image_digest == o.image_digest &&
               isolation_tag == o.isolation_tag;
    }
};

struct KvPageHashKeyHasher {
    size_t operator()(const KvPageHashKey& k) const noexcept {
        uint64_t h = k.parent_hash ^ (k.tokens_hash * 0x9e3779b97f4a7c15ull);
        h ^= (k.image_digest + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
        if (k.isolation_tag != 0) {
            h ^= (k.isolation_tag + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
        }
        return static_cast<size_t>(h);
    }
};

inline uint64_t fnv1a_hash_tokens(const int32_t* tokens, int64_t count, uint64_t seed = 14695981039346656037ull) noexcept {
    uint64_t h = seed;
    for (int64_t i = 0; i < count; ++i) {
        uint32_t v = static_cast<uint32_t>(tokens[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= (v & 0xFFu);
            h *= 1099511628211ull;
            v >>= 8;
        }
    }
    return h;
}

inline uint64_t mix_image_digest(uint64_t base, uint64_t img_digest) noexcept {
    return base ^ (img_digest + 0x9e3779b97f4a7c15ull + (base << 6) + (base >> 2));
}

// Pure-CPU lockstep refcounted physical page allocator for 13 global layers (64 tokens/page).
struct SharedKvPageCore {
    int64_t total_pages = 0;
    int64_t page_size = kKvPageTokens;
    int64_t max_slots = 0;
    int64_t max_pages_per_slot = 0;

    std::vector<uint32_t> refcount;
    std::vector<int32_t> free_list;
    std::vector<KvPendingRelease> pending_releases;
    std::vector<int32_t> page_tables;     // [max_slots * max_pages_per_slot], -1 = unmapped
    std::vector<int64_t> active_pages;    // [max_slots]
    std::vector<uint8_t> slot_isolated;   // [max_slots]: 1 when slot holds MongrelKV-hydrated state
    std::vector<uint64_t> slot_isolation_tag; // [max_slots]: cryptographic isolation tag (0 = standard)

    // Radix prefix cache: hash(parent, tokens, image_digest) -> phys_page
    std::unordered_map<KvPageHashKey, int32_t, KvPageHashKeyHasher> radix_map;
    std::vector<KvPageHashKey> phys_key;
    std::vector<uint8_t> phys_cached;     // 1 if pinned in radix_map with a cache refcount

    // Telemetry
    int64_t used_pages = 0;
    int64_t peak_used_pages = 0;
    int64_t pending_release_pages = 0;
    uint64_t alloc_ops = 0;
    uint64_t free_ops = 0;
    uint64_t cow_page_copies = 0;
    uint64_t prefix_share_calls = 0;
    uint64_t prefix_shared_pages = 0;
    uint64_t radix_hits = 0;
    uint64_t radix_misses = 0;
    uint64_t evict_ops = 0;
    uint64_t evicted_pages = 0;

    void init(int64_t n_pages, int64_t n_slots, int64_t max_pages_slot,
              int64_t ps = kKvPageTokens) {
        total_pages = std::max<int64_t>(0, n_pages);
        page_size = std::max<int64_t>(1, ps);
        max_slots = std::max<int64_t>(0, n_slots);
        max_pages_per_slot = std::max<int64_t>(0, max_pages_slot);

        refcount.assign(static_cast<size_t>(total_pages), 0u);
        free_list.resize(static_cast<size_t>(total_pages));
        for (int64_t i = 0; i < total_pages; ++i) {
            free_list[static_cast<size_t>(i)] = static_cast<int32_t>(total_pages - 1 - i);
        }
        pending_releases.clear();
        page_tables.assign(static_cast<size_t>(max_slots * max_pages_per_slot), -1);
        active_pages.assign(static_cast<size_t>(max_slots), 0);
        slot_isolated.assign(static_cast<size_t>(max_slots), 0u);
        slot_isolation_tag.assign(static_cast<size_t>(max_slots), 0ull);

        radix_map.clear();
        phys_key.assign(static_cast<size_t>(total_pages), KvPageHashKey{});
        phys_cached.assign(static_cast<size_t>(total_pages), 0u);

        used_pages = 0;
        peak_used_pages = 0;
        pending_release_pages = 0;
        alloc_ops = 0;
        free_ops = 0;
        cow_page_copies = 0;
        prefix_share_calls = 0;
        prefix_shared_pages = 0;
        radix_hits = 0;
        radix_misses = 0;
        evict_ops = 0;
        evicted_pages = 0;
    }

    int32_t* slot_pt(int slot) noexcept {
        return page_tables.data() + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);
    }

    const int32_t* slot_pt(int slot) const noexcept {
        return page_tables.data() + static_cast<size_t>(slot) * static_cast<size_t>(max_pages_per_slot);
    }

    int64_t free_pages() const noexcept {
        return static_cast<int64_t>(free_list.size());
    }

    void set_slot_isolated(int slot, bool isolated, uint64_t tag = 0) noexcept {
        if (slot < 0 || slot >= max_slots) return;
        slot_isolated[static_cast<size_t>(slot)] = isolated ? 1u : 0u;
        slot_isolation_tag[static_cast<size_t>(slot)] = isolated ? (tag ? tag : 1ull) : 0ull;
    }

    bool is_slot_isolated(int slot) const noexcept {
        if (slot < 0 || slot >= max_slots) return false;
        return slot_isolated[static_cast<size_t>(slot)] != 0u;
    }

    uint64_t isolation_tag_of(int slot) const noexcept {
        if (slot < 0 || slot >= max_slots) return 0ull;
        return slot_isolation_tag[static_cast<size_t>(slot)];
    }

    // Exact physical pages prepare_write would allocate for [pos0, pos0 + n_tokens), or -1 if invalid.
    int64_t estimate_write_pages(int slot, int64_t pos0, int64_t n_tokens) const noexcept {
        if (n_tokens <= 0) return 0;
        if (slot < 0 || slot >= max_slots || pos0 < 0) return -1;
        const int64_t p0 = pos0 / page_size;
        const int64_t p1 = (pos0 + n_tokens - 1) / page_size;
        if (p1 >= max_pages_per_slot) return -1;
        const int32_t* pt = slot_pt(slot);
        int64_t need = 0;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = pt[p];
            if (phys < 0 || refcount[static_cast<size_t>(phys)] != 1u) ++need;
        }
        return need;
    }

    int64_t exclusive_pages(int slot) const noexcept {
        if (slot < 0 || slot >= max_slots) return 0;
        const int32_t* pt = slot_pt(slot);
        const int64_t act = active_pages[static_cast<size_t>(slot)];
        int64_t count = 0;
        for (int64_t p = 0; p < act; ++p) {
            const int32_t phys = pt[p];
            if (phys >= 0 && static_cast<size_t>(phys) < refcount.size() &&
                refcount[static_cast<size_t>(phys)] == 1u) {
                ++count;
            }
        }
        return count;
    }

    // Decrement refcount; if `defer_fence > 0`, hold 0-ref pages in pending_releases until fence retires.
    void drop_phys_ref(int32_t phys, uint64_t defer_fence = 0) {
        if (phys < 0 || static_cast<size_t>(phys) >= refcount.size()) return;
        uint32_t& rc = refcount[static_cast<size_t>(phys)];
        if (rc == 0) return;
        --rc;
        if (rc == 0) {
            if (defer_fence > 0) {
                if (!pending_releases.empty() && pending_releases.back().fence == defer_fence) {
                    pending_releases.back().pages.push_back(phys);
                } else {
                    KvPendingRelease pr;
                    pr.fence = defer_fence;
                    pr.pages.push_back(phys);
                    pending_releases.push_back(std::move(pr));
                }
                ++pending_release_pages;
            } else {
                free_list.push_back(phys);
                --used_pages;
                ++free_ops;
            }
        }
    }

    // Retire deferred releases whose async GPU commit fence <= completed_fence.
    int64_t complete_release(uint64_t completed_fence) {
        int64_t freed = 0;
        size_t w = 0;
        for (size_t i = 0; i < pending_releases.size(); ++i) {
            if (pending_releases[i].fence <= completed_fence) {
                for (int32_t phys : pending_releases[i].pages) {
                    if (refcount[static_cast<size_t>(phys)] == 0u) {
                        free_list.push_back(phys);
                        --used_pages;
                        --pending_release_pages;
                        ++free_ops;
                        ++freed;
                    }
                }
            } else {
                if (w != i) pending_releases[w] = std::move(pending_releases[i]);
                ++w;
            }
        }
        pending_releases.resize(w);
        return freed;
    }

    // Release logical pages >= first_logical_page on `slot` (optionally deferred by `defer_fence`).
    void release_from(int slot, int64_t first_logical_page, uint64_t defer_fence = 0) {
        if (slot < 0 || slot >= max_slots) return;
        if (first_logical_page < 0) first_logical_page = 0;
        int64_t& act = active_pages[static_cast<size_t>(slot)];
        if (first_logical_page >= act) return;
        int32_t* pt = slot_pt(slot);
        for (int64_t p = first_logical_page; p < act; ++p) {
            const int32_t phys = pt[p];
            if (phys >= 0) {
                drop_phys_ref(phys, defer_fence);
                pt[p] = -1;
            }
        }
        act = first_logical_page;
    }

    // Atomic prepare_write: verifies sufficient free pages BEFORE mutating refcounts or page table.
    KvPrepareResult prepare_write(int slot, int64_t pos0, int64_t n_tokens,
                                  uint64_t defer_fence = 0) {
        KvPrepareResult res;
        res.dirty_lo = max_pages_per_slot;
        res.dirty_hi = -1;
        if (n_tokens <= 0) {
            res.ok = true;
            return res;
        }
        if (slot < 0 || slot >= max_slots || pos0 < 0) {
            res.err = "glimmer_kv_pool: invalid slot or negative pos0";
            return res;
        }
        const int64_t p0 = pos0 / page_size;
        const int64_t p1 = (pos0 + n_tokens - 1) / page_size;
        if (p1 >= max_pages_per_slot) {
            res.err = "glimmer_kv_pool: logical page out of range";
            return res;
        }
        int32_t* pt = slot_pt(slot);
        int64_t need_alloc = 0;
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t phys = pt[p];
            if (phys < 0 || refcount[static_cast<size_t>(phys)] != 1u) ++need_alloc;
        }
        if (need_alloc == 0) {
            res.ok = true;
            return res;
        }
        if (static_cast<int64_t>(free_list.size()) < need_alloc) {
            res.err = "glimmer_kv_pool: out of physical pages (" + std::to_string(used_pages) +
                      "/" + std::to_string(total_pages) + " used, need " +
                      std::to_string(need_alloc) + ")";
            return res;
        }
        for (int64_t p = p0; p <= p1; ++p) {
            const int32_t old_phys = pt[p];
            if (old_phys >= 0 && refcount[static_cast<size_t>(old_phys)] == 1u) continue;
            const int32_t new_phys = free_list.back();
            free_list.pop_back();
            refcount[static_cast<size_t>(new_phys)] = 1u;
            ++used_pages;
            if (used_pages > peak_used_pages) peak_used_pages = used_pages;
            ++alloc_ops;
            if (old_phys >= 0) {
                const bool partial_head = (p == p0) && ((pos0 % page_size) != 0);
                const bool partial_tail = (p == p1) && (((pos0 + n_tokens) % page_size) != 0);
                if (partial_head || partial_tail) {
                    res.cow_copies.push_back({old_phys, new_phys});
                    ++cow_page_copies;
                }
                drop_phys_ref(old_phys, defer_fence);
            }
            pt[p] = new_phys;
            if (p < res.dirty_lo) res.dirty_lo = p;
            if (p > res.dirty_hi) res.dirty_hi = p;
        }
        if (p1 + 1 > active_pages[static_cast<size_t>(slot)]) {
            active_pages[static_cast<size_t>(slot)] = p1 + 1;
        }
        res.ok = true;
        return res;
    }

    // O(1) zero-copy CoW prefix share from `from_slot` to `to_slot` across [0, ceil(upto_tokens / page_size)).
    bool share_prefix(int from_slot, int to_slot, int64_t upto_tokens,
                      int64_t& n_pages_out, std::string& err, uint64_t defer_fence = 0) {
        n_pages_out = (upto_tokens > 0) ? ((upto_tokens + page_size - 1) / page_size) : 0;
        if (from_slot < 0 || from_slot >= max_slots || to_slot < 0 || to_slot >= max_slots) {
            err = "glimmer_kv_pool: share_prefix invalid slot";
            return false;
        }
        if (is_slot_isolated(from_slot) || is_slot_isolated(to_slot)) {
            err = "glimmer_kv_pool: share_prefix refused across MongrelKV-isolated slot";
            return false;
        }
        if (n_pages_out > max_pages_per_slot) {
            err = "glimmer_kv_pool: share_prefix page count exceeds max_pages_per_slot";
            return false;
        }
        const int32_t* from_pt = slot_pt(from_slot);
        int32_t* to_pt = slot_pt(to_slot);
        for (int64_t p = 0; p < n_pages_out; ++p) {
            if (from_pt[p] < 0) {
                err = "glimmer_kv_pool: share_prefix encountered unmapped source page";
                return false;
            }
        }
        // Increment source refs first so self-overlapping shares never hit 0.
        for (int64_t p = 0; p < n_pages_out; ++p) {
            ++refcount[static_cast<size_t>(from_pt[p])];
        }
        release_from(to_slot, 0, defer_fence);
        for (int64_t p = 0; p < n_pages_out; ++p) to_pt[p] = from_pt[p];
        active_pages[static_cast<size_t>(to_slot)] = n_pages_out;
        ++prefix_share_calls;
        prefix_shared_pages += static_cast<uint64_t>(n_pages_out);
        return true;
    }

    // Publish full, immutable logical pages of `slot` into the Radix prefix cache.
    // `image_digests` (optional, size >= n_full_pages) isolates multimodal prefixes by image digest.
    int64_t publish_radix_prefix(int slot, const int32_t* tokens, int64_t n_tokens,
                                 const uint64_t* page_image_digests = nullptr) {
        if (slot < 0 || slot >= max_slots || !tokens || n_tokens < page_size) return 0;
        if (is_slot_isolated(slot)) return 0; // MongrelKV-hydrated slots never publish into text radix cache
        const int64_t n_full = n_tokens / page_size;
        const int32_t* pt = slot_pt(slot);
        int64_t inserted = 0;
        uint64_t parent_h = 0;
        for (int64_t p = 0; p < n_full; ++p) {
            const int32_t phys = pt[p];
            if (phys < 0) break;
            const uint64_t img_d = page_image_digests ? page_image_digests[p] : 0ull;
            const uint64_t tok_h = fnv1a_hash_tokens(tokens + p * page_size, page_size);
            const KvPageHashKey key{parent_h, tok_h, img_d};
            if (radix_map.find(key) == radix_map.end()) {
                if (!phys_cached[static_cast<size_t>(phys)]) {
                    radix_map.emplace(key, phys);
                    phys_key[static_cast<size_t>(phys)] = key;
                    phys_cached[static_cast<size_t>(phys)] = 1u;
                    ++refcount[static_cast<size_t>(phys)]; // cache pin reference
                    ++inserted;
                }
            }
            parent_h = mix_image_digest(parent_h ^ tok_h, img_d);
        }
        return inserted;
    }

    // Match longest cached Radix prefix for `tokens` on `slot` (with image-digest safety).
    // Returns number of matched full pages (caller advances pos0 by matched_pages * page_size).
    int64_t match_and_bind_radix_prefix(int slot, const int32_t* tokens, int64_t n_tokens,
                                        const uint64_t* page_image_digests = nullptr,
                                        uint64_t defer_fence = 0) {
        if (slot < 0 || slot >= max_slots || !tokens || n_tokens < page_size) return 0;
        if (is_slot_isolated(slot)) return 0; // MongrelKV-hydrated slots never alias standard text radix entries
        const int64_t n_full = std::min<int64_t>(n_tokens / page_size, max_pages_per_slot);
        std::vector<int32_t> matched;
        matched.reserve(static_cast<size_t>(n_full));
        uint64_t parent_h = 0;
        for (int64_t p = 0; p < n_full; ++p) {
            const uint64_t img_d = page_image_digests ? page_image_digests[p] : 0ull;
            const uint64_t tok_h = fnv1a_hash_tokens(tokens + p * page_size, page_size);
            const KvPageHashKey key{parent_h, tok_h, img_d};
            auto it = radix_map.find(key);
            if (it == radix_map.end()) {
                ++radix_misses;
                break;
            }
            matched.push_back(it->second);
            ++radix_hits;
            parent_h = mix_image_digest(parent_h ^ tok_h, img_d);
        }
        if (matched.empty()) return 0;
        for (int32_t phys : matched) ++refcount[static_cast<size_t>(phys)];
        release_from(slot, 0, defer_fence);
        int32_t* pt = slot_pt(slot);
        for (size_t p = 0; p < matched.size(); ++p) pt[p] = matched[p];
        active_pages[static_cast<size_t>(slot)] = static_cast<int64_t>(matched.size());
        ++prefix_share_calls;
        prefix_shared_pages += static_cast<uint64_t>(matched.size());
        return static_cast<int64_t>(matched.size());
    }

    // Evict unreferenced Radix cache entries (refcount == 1, owned only by cache) until `need_pages` free.
    int64_t evict_idle_cached(int64_t need_pages, uint64_t defer_fence = 0) {
        if (need_pages <= 0) return 0;
        int64_t freed = 0;
        for (auto it = radix_map.begin(); it != radix_map.end() && free_pages() < need_pages;) {
            const int32_t phys = it->second;
            if (phys >= 0 && static_cast<size_t>(phys) < refcount.size() &&
                refcount[static_cast<size_t>(phys)] == 1u) {
                phys_cached[static_cast<size_t>(phys)] = 0u;
                it = radix_map.erase(it);
                drop_phys_ref(phys, defer_fence);
                ++freed;
                ++evict_ops;
                ++evicted_pages;
            } else {
                ++it;
            }
        }
        return freed;
    }

    // Demand-aware idle-slot eviction order: uncached -> prefer_slot -> LRU cached.
    static std::vector<int> pick_idle_evict_order(const std::vector<KvSlotCandidate>& candidates,
                                                  int prefer_slot = -1) {
        std::vector<KvSlotCandidate> elig;
        for (const auto& c : candidates) {
            if (c.slot < 0 || c.active || c.protected_slot || c.held_pages <= 0) continue;
            elig.push_back(c);
        }
        std::sort(elig.begin(), elig.end(),
                  [prefer_slot](const KvSlotCandidate& a, const KvSlotCandidate& b) {
                      if (a.cached != b.cached) return !a.cached;
                      const bool pa = (prefer_slot >= 0 && a.slot == prefer_slot);
                      const bool pb = (prefer_slot >= 0 && b.slot == prefer_slot);
                      if (pa != pb) return pa;
                      if (a.last_used != b.last_used) return a.last_used < b.last_used;
                      if (a.held_pages != b.held_pages) return a.held_pages > b.held_pages;
                      return a.slot < b.slot;
                  });
        std::vector<int> order;
        order.reserve(elig.size());
        for (const auto& c : elig) order.push_back(c.slot);
        return order;
    }

    // Demand-aware active-victim selector when idle eviction cannot satisfy deficit.
    static int pick_active_victim(const std::vector<KvSlotCandidate>& candidates,
                                  int64_t deficit = 0) {
        const KvSlotCandidate* best = nullptr;
        auto better = [deficit](const KvSlotCandidate& a, const KvSlotCandidate& b) {
            const bool a_need = a.need_pages > 0;
            const bool b_need = b.need_pages > 0;
            if (a_need != b_need) return a_need;
            if (deficit > 0) {
                const bool a_solves = (a.need_pages + a.exclusive_pages) >= deficit;
                const bool b_solves = (b.need_pages + b.exclusive_pages) >= deficit;
                if (a_solves != b_solves) return a_solves;
            }
            if (a.need_pages != b.need_pages) return a.need_pages > b.need_pages;
            const bool a_excl = a.exclusive_pages > 0;
            const bool b_excl = b.exclusive_pages > 0;
            if (a_excl != b_excl) return a_excl;
            if (a.last_used != b.last_used) return a.last_used > b.last_used;
            if (a.exclusive_pages != b.exclusive_pages) return a.exclusive_pages > b.exclusive_pages;
            if (a.held_pages != b.held_pages) return a.held_pages > b.held_pages;
            return a.slot > b.slot;
        };
        for (const auto& c : candidates) {
            if (c.slot < 0 || !c.active) continue;
            if (c.need_pages <= 0 && c.exclusive_pages <= 0 && c.held_pages <= 0) continue;
            if (!best || better(c, *best)) best = &c;
        }
        return best ? best->slot : -1;
    }
};

// --- 3-Tier Global KV Tracker (Tier 0 VRAM -> Tier 1 RAM -> Tier 2 16 KiB-aligned NVMe SSD slabs) ---
enum class KvTier : uint8_t {
    Tier0Vram = 0,
    Tier1Ram  = 1,
    Tier2Ssd  = 2,
};

struct KvSsdSlabRecord {
    uint64_t slab_id = 0;
    KvPageHashKey prefix_key{};
    int64_t start_token = 0;
    int64_t token_count = 0;      // typically kKvSsdSlabTokens (4096)
    uint64_t file_offset = 0;     // 16 KiB-aligned for O_DIRECT
    uint64_t aligned_bytes = 0;   // rounded up to kKvDirectAlignBytes
    uint64_t payload_bytes = 0;
    uint32_t kv_qtype = 0;
    uint32_t crc32 = 0;
};

inline uint64_t align_up_16k(uint64_t n) noexcept {
    return (n + kKvDirectAlignBytes - 1) & ~(uint64_t{kKvDirectAlignBytes} - 1);
}

// E12: Default-enable Tier-2 SSD KV spill directory on tight-RAM PCs (<= 16 GiB RAM, <= 18 GiB reported)
// or whenever the planner already spilled global KV overflow to Tier-2 SSD. Explicit --kv-spill-dir wins
// (passing "off" or "none" disables).
inline std::string resolve_default_kv_spill_dir(const std::string& explicit_dir,
                                                uint64_t total_ram_bytes,
                                                uint64_t ssd_tier2_bytes,
                                                uint64_t min_free_disk_bytes = 4ull << 30) {
    if (!explicit_dir.empty()) {
        if (explicit_dir == "off" || explicit_dir == "none" || explicit_dir == "0") return "";
        return explicit_dir;
    }
    constexpr uint64_t kTightRamThreshold = 18ull << 30; // covers 16 GiB RAM hosts cleanly
    const bool tight_ram = (total_ram_bytes > 0 && total_ram_bytes <= kTightRamThreshold);
    if (!tight_ram && ssd_tier2_bytes == 0) return "";
    std::error_code ec;
    auto base = std::filesystem::temp_directory_path(ec);
    if (ec || base.empty()) return "";
    auto dir = base / "strata-glimmer-kv-spill";
    std::filesystem::create_directories(dir, ec);
    if (ec || !std::filesystem::is_directory(dir, ec)) return "";
    const auto sp = std::filesystem::space(dir, ec);
    if (!ec && sp.available < min_free_disk_bytes) return "";
    return dir.string();
}

inline uint32_t kv_slab_crc32(const uint8_t* data, size_t n) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

class TieredKvTracker {
public:
    TieredKvTracker() = default;

    void configure(uint64_t tier0_budget_bytes, uint64_t tier1_budget_bytes,
                   uint64_t tier2_budget_bytes, const std::string& manifest_path = "") {
        tier_budget_[0] = tier0_budget_bytes;
        tier_budget_[1] = tier1_budget_bytes;
        tier_budget_[2] = tier2_budget_bytes;
        manifest_path_ = manifest_path;
        if (!manifest_path_.empty()) {
            const auto p = std::filesystem::path(manifest_path_);
            spill_dir_ = p.parent_path().string();
            slab_file_path_ = (p.parent_path() / "glimmer_kv_slabs.bin").string();
        } else {
            spill_dir_.clear();
            slab_file_path_.clear();
        }
    }

    const std::string& spill_dir() const noexcept { return spill_dir_; }
    const std::string& manifest_path() const noexcept { return manifest_path_; }
    bool ssd_spill_active() const noexcept { return !slab_file_path_.empty(); }

    // Write a 16 KiB-aligned payload slab to the NVMe Tier-2 spill file, record CRC32 & metadata,
    // and atomically flush the manifest.
    bool spill_slab_to_disk(const KvPageHashKey& key, int64_t start_token, int64_t token_count,
                            const void* data, uint64_t payload_bytes, uint32_t kv_qtype,
                            KvSsdSlabRecord& out_rec) {
        if (slab_file_path_.empty() || !data || payload_bytes == 0) return false;
        const uint32_t crc = kv_slab_crc32(static_cast<const uint8_t*>(data), static_cast<size_t>(payload_bytes));
        KvSsdSlabRecord rec{};
        if (!add_ssd_slab(key, start_token, token_count, payload_bytes, kv_qtype, crc, rec)) return false;
        std::fstream f(slab_file_path_, std::ios::binary | std::ios::in | std::ios::out);
        if (!f.is_open()) {
            std::ofstream create_f(slab_file_path_, std::ios::binary | std::ios::trunc);
            if (!create_f) {
                release(KvTier::Tier2Ssd, rec.aligned_bytes);
                slabs_.pop_back();
                return false;
            }
            create_f.close();
            f.open(slab_file_path_, std::ios::binary | std::ios::in | std::ios::out);
        }
        if (!f) {
            release(KvTier::Tier2Ssd, rec.aligned_bytes);
            slabs_.pop_back();
            return false;
        }
        f.seekp(static_cast<std::streamoff>(rec.file_offset), std::ios::beg);
        f.write(static_cast<const char*>(data), static_cast<std::streamsize>(payload_bytes));
        if (rec.aligned_bytes > payload_bytes) {
            std::vector<char> pad(static_cast<size_t>(rec.aligned_bytes - payload_bytes), 0);
            f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        }
        f.flush();
        if (!f || !save_manifest_atomic()) {
            release(KvTier::Tier2Ssd, rec.aligned_bytes);
            slabs_.pop_back();
            return false;
        }
        out_rec = rec;
        return true;
    }

    // Read a spilled slab back from the Tier-2 NVMe file and verify its CRC32 checksum.
    bool load_slab_from_disk(const KvSsdSlabRecord& rec, std::vector<uint8_t>& out_data) const {
        if (slab_file_path_.empty() || rec.payload_bytes == 0) return false;
        std::ifstream f(slab_file_path_, std::ios::binary);
        if (!f) return false;
        f.seekg(static_cast<std::streamoff>(rec.file_offset), std::ios::beg);
        out_data.resize(static_cast<size_t>(rec.payload_bytes));
        if (!f.read(reinterpret_cast<char*>(out_data.data()), static_cast<std::streamsize>(rec.payload_bytes))) {
            out_data.clear();
            return false;
        }
        if (kv_slab_crc32(out_data.data(), out_data.size()) != rec.crc32) {
            out_data.clear();
            return false;
        }
        return true;
    }

    uint64_t budget(KvTier t) const noexcept { return tier_budget_[static_cast<int>(t)]; }
    uint64_t used(KvTier t) const noexcept { return tier_used_[static_cast<int>(t)]; }

    bool reserve(KvTier t, uint64_t bytes) noexcept {
        const int idx = static_cast<int>(t);
        if (tier_budget_[idx] > 0 && tier_used_[idx] + bytes > tier_budget_[idx]) return false;
        tier_used_[idx] += bytes;
        return true;
    }

    void release(KvTier t, uint64_t bytes) noexcept {
        const int idx = static_cast<int>(t);
        tier_used_[idx] = (tier_used_[idx] > bytes) ? (tier_used_[idx] - bytes) : 0;
    }

    // Registers a 4,096-token 16 KiB-aligned NVMe SSD slab (returns false if over Tier-2 budget).
    bool add_ssd_slab(const KvPageHashKey& key, int64_t start_token, int64_t token_count,
                      uint64_t payload_bytes, uint32_t kv_qtype, uint32_t crc32,
                      KvSsdSlabRecord& out_rec) {
        const uint64_t aligned = align_up_16k(payload_bytes);
        if (!reserve(KvTier::Tier2Ssd, aligned)) return false;
        out_rec.slab_id = next_slab_id_++;
        out_rec.prefix_key = key;
        out_rec.start_token = start_token;
        out_rec.token_count = token_count;
        out_rec.file_offset = next_file_offset_;
        out_rec.aligned_bytes = aligned;
        out_rec.payload_bytes = payload_bytes;
        out_rec.kv_qtype = kv_qtype;
        out_rec.crc32 = crc32;
        next_file_offset_ += aligned;
        slabs_.push_back(out_rec);
        return true;
    }

    const KvSsdSlabRecord* find_ssd_slab(const KvPageHashKey& key) const noexcept {
        for (const auto& s : slabs_) {
            if (s.prefix_key == key) return &s;
        }
        return nullptr;
    }

    const std::vector<KvSsdSlabRecord>& ssd_slabs() const noexcept { return slabs_; }

    // Atomic persistent prefix snapshot manifest (write temp -> flush -> rename).
    bool save_manifest_atomic(const std::string& path_override = "") const {
        const std::string& path = path_override.empty() ? manifest_path_ : path_override;
        if (path.empty()) return false;
        const std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return false;
            const uint32_t magic = 0x4B564D31u; // "KVM1"
            const uint32_t version = 1u;
            const uint64_t count = static_cast<uint64_t>(slabs_.size());
            f.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
            f.write(reinterpret_cast<const char*>(&version), sizeof(version));
            f.write(reinterpret_cast<const char*>(&count), sizeof(count));
            for (const auto& s : slabs_) {
                f.write(reinterpret_cast<const char*>(&s), sizeof(s));
            }
            f.flush();
            if (!f) return false;
        }
        std::remove(path.c_str());
        return std::rename(tmp.c_str(), path.c_str()) == 0;
    }

    bool load_manifest(const std::string& path_override = "") {
        const std::string& path = path_override.empty() ? manifest_path_ : path_override;
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, version = 0;
        uint64_t count = 0;
        f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        f.read(reinterpret_cast<char*>(&version), sizeof(version));
        f.read(reinterpret_cast<char*>(&count), sizeof(count));
        if (!f || magic != 0x4B564D31u || version != 1u || count > (1ull << 20)) return false;
        std::vector<KvSsdSlabRecord> loaded(static_cast<size_t>(count));
        for (uint64_t i = 0; i < count; ++i) {
            f.read(reinterpret_cast<char*>(&loaded[static_cast<size_t>(i)]), sizeof(KvSsdSlabRecord));
            if (!f) return false;
        }
        slabs_ = std::move(loaded);
        tier_used_[2] = 0;
        next_file_offset_ = 0;
        next_slab_id_ = 1;
        for (const auto& s : slabs_) {
            tier_used_[2] += s.aligned_bytes;
            const uint64_t end = s.file_offset + s.aligned_bytes;
            if (end > next_file_offset_) next_file_offset_ = end;
            if (s.slab_id >= next_slab_id_) next_slab_id_ = s.slab_id + 1;
        }
        return true;
    }

private:
    uint64_t tier_budget_[3] = {0, 0, 0};
    uint64_t tier_used_[3] = {0, 0, 0};
    std::string manifest_path_;
    std::string spill_dir_;
    std::string slab_file_path_;
    std::vector<KvSsdSlabRecord> slabs_;
    uint64_t next_slab_id_ = 1;
    uint64_t next_file_offset_ = 0;
};

} // namespace strata::glimmer
