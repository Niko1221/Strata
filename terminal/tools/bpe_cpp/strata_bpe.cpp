// strata_bpe.cpp - Zero-dependency, 100% lock-free, GIL-free C++20 byte-level BPE + pre-tokenizer.
//
// Architectural invariants:
// 1. Immutable after strata_bpe_create(): all vocab, merge, ignore_merges, and special-token tables
//    are strictly read-only const data. ZERO mutexes, ZERO atomics, ZERO shared mutable state on encode.
// 2. Per-thread / stack scratch buffers (thread_local): linear multi-core scaling across 1..N threads.
// 3. Dynamic std::vector output buffers: handles 524,288+ token prompts with zero stack overflow
//    and zero truncation.
// 4. Pure C ABI (ctypes.CDLL releases Python's GIL across the entire encode call).

#include "unicode_tables.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __AVX2__
#include <immintrin.h>
#endif

using namespace strata_uc;

namespace {

constexpr uint32_t RANK_INF = std::numeric_limits<uint32_t>::max();
constexpr uint64_t EMPTY_KEY = std::numeric_limits<uint64_t>::max();

enum PreKind : int32_t {
    PRE_QWEN35    = 0,
    PRE_DEEPSEEK3 = 1,
    PRE_QWEN2     = 2,
    PRE_LING32    = 3,
    PRE_O200K     = 4,
    PRE_NEMOCHONK = 5,
};

// ------------------------------------------------------------------ Fast 64-bit mixing / hashing
static inline uint64_t hash_u64(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return x;
}

static inline uint64_t hash_bytes(const uint8_t* p, size_t n) noexcept {
    constexpr uint64_t K = 0x9e3779b97f4a7c15ULL;
    if (n <= 8) {
        uint64_t v = 0;
        if (n >= 4) {
            uint32_t lo, hi;
            std::memcpy(&lo, p, 4);
            std::memcpy(&hi, p + n - 4, 4);
            v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        } else if (n > 0) {
            v = static_cast<uint64_t>(p[0]) |
                (static_cast<uint64_t>(p[n >> 1]) << 8) |
                (static_cast<uint64_t>(p[n - 1]) << 16);
        }
        return hash_u64((v ^ (static_cast<uint64_t>(n) * K)) * 0xbf58476d1ce4e5b9ULL);
    }
    uint64_t h = K ^ (static_cast<uint64_t>(n) * 0xbf58476d1ce4e5b9ULL);
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = (h ^ v) * 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 8;
    }
    if (i < n) {
        uint64_t tail;
        std::memcpy(&tail, p + n - 8, 8);
        h = (h ^ tail) * 0x94d049bb133111ebULL;
        h ^= h >> 31;
    }
    return h;
}

// ------------------------------------------------------------------ Flat immutable merge table
struct MergeSlot {
    uint64_t key;        // (uint64_t(left_id) << 32) | right_id; EMPTY_KEY if unused
    uint32_t rank;
    int32_t  merged_id;
};

struct MergeTable {
    std::vector<MergeSlot> slots;
    size_t mask = 0;

    void build(const int32_t* lefts, const int32_t* rights, const int32_t* mergeds, size_t n) {
        size_t cap = 16;
        while (cap < n * 5 / 2 + 16) cap <<= 1;
        slots.assign(cap, MergeSlot{EMPTY_KEY, RANK_INF, -1});
        mask = cap - 1;
        for (size_t i = 0; i < n; ++i) {
            uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(lefts[i])) << 32) |
                         static_cast<uint64_t>(static_cast<uint32_t>(rights[i]));
            size_t idx = static_cast<size_t>(hash_u64(k)) & mask;
            while (slots[idx].key != EMPTY_KEY && slots[idx].key != k) {
                idx = (idx + 1) & mask;
            }
            slots[idx].key = k;
            slots[idx].rank = static_cast<uint32_t>(i);
            slots[idx].merged_id = mergeds[i];
        }
    }

    inline bool lookup(int32_t a, int32_t b, uint32_t& out_rank, int32_t& out_merged) const noexcept {
        uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                     static_cast<uint64_t>(static_cast<uint32_t>(b));
        size_t idx = static_cast<size_t>(hash_u64(k)) & mask;
        while (true) {
            const MergeSlot& s = slots[idx];
            if (s.key == k) {
                out_rank = s.rank;
                out_merged = s.merged_id;
                return true;
            }
            if (s.key == EMPTY_KEY) {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
};

// ------------------------------------------------------------------ Immutable piece->id table (for ignore_merges)
struct ExactVocabSlot {
    uint64_t hash;
    uint32_t offset;
    uint32_t len;
    int32_t  token_id; // -1 if empty
};

struct ExactVocabTable {
    std::vector<uint8_t> arena;
    std::vector<ExactVocabSlot> slots;
    size_t mask = 0;
    bool enabled = false;

    void build(const uint8_t* blob, const uint32_t* offsets, const uint32_t* lens,
               const int32_t* ids, size_t n) {
        enabled = true;
        size_t total = 0;
        for (size_t i = 0; i < n; ++i) total += lens[i];
        arena.resize(total);
        size_t cap = 16;
        while (cap < n * 5 / 2 + 16) cap <<= 1;
        slots.assign(cap, ExactVocabSlot{0, 0, 0, -1});
        mask = cap - 1;
        uint32_t cur = 0;
        for (size_t i = 0; i < n; ++i) {
            uint32_t len = lens[i];
            const uint8_t* p = blob + offsets[i];
            if (len > 0) std::memcpy(arena.data() + cur, p, len);
            uint64_t h = hash_bytes(p, len);
            size_t idx = static_cast<size_t>(h) & mask;
            while (slots[idx].token_id != -1) {
                if (slots[idx].hash == h && slots[idx].len == len &&
                    (len == 0 || std::memcmp(arena.data() + slots[idx].offset, p, len) == 0)) {
                    break;
                }
                idx = (idx + 1) & mask;
            }
            slots[idx] = ExactVocabSlot{h, cur, len, ids[i]};
            cur += len;
        }
    }

    inline int32_t lookup(const uint8_t* p, size_t len) const noexcept {
        if (!enabled) return -1;
        uint64_t h = hash_bytes(p, len);
        size_t idx = static_cast<size_t>(h) & mask;
        while (true) {
            const ExactVocabSlot& s = slots[idx];
            if (s.token_id == -1) return -1;
            if (s.hash == h && s.len == len &&
                (len == 0 || std::memcmp(arena.data() + s.offset, p, len) == 0)) {
                return s.token_id;
            }
            idx = (idx + 1) & mask;
        }
    }
};

// ------------------------------------------------------------------ Immutable flat special-token trie
struct TrieNode {
    uint32_t edge_start = 0;
    uint16_t edge_count = 0;
    int32_t  token_id   = -1;
};

struct TrieEdge {
    uint8_t  ch;
    uint32_t next_node;
};

struct SpecialTrie {
    std::vector<TrieNode> nodes;
    std::vector<TrieEdge> edges;
    uint8_t first_mask[256] = {};
    bool active = false;
    uint8_t n_starters = 0;
    uint8_t starter_bytes[4] = {};

    void build(const std::vector<std::pair<std::string, int32_t>>& items) {
        std::memset(first_mask, 0, sizeof(first_mask));
        nodes.clear();
        edges.clear();
        active = false;
        n_starters = 0;
        if (items.empty()) return;

        struct BuildNode {
            std::vector<std::pair<uint8_t, uint32_t>> ch;
            int32_t token_id = -1;
        };
        std::vector<BuildNode> bn(1);
        for (const auto& [lit, id] : items) {
            if (lit.empty()) continue;
            uint8_t b0 = static_cast<uint8_t>(lit[0]);
            if (!first_mask[b0]) {
                first_mask[b0] = 1;
                if (n_starters < 4) starter_bytes[n_starters] = b0;
                n_starters = static_cast<uint8_t>(std::min<int>(n_starters + 1, 255));
            }
            uint32_t cur = 0;
            for (unsigned char c : lit) {
                uint32_t nxt = 0;
                for (const auto& kv : bn[cur].ch) {
                    if (kv.first == c) {
                        nxt = kv.second;
                        break;
                    }
                }
                if (nxt == 0) {
                    nxt = static_cast<uint32_t>(bn.size());
                    bn[cur].ch.emplace_back(c, nxt);
                    bn.emplace_back();
                }
                cur = nxt;
            }
            bn[cur].token_id = id;
        }

        nodes.resize(bn.size());
        for (size_t i = 0; i < bn.size(); ++i) {
            auto& ch = bn[i].ch;
            std::sort(ch.begin(), ch.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            nodes[i].edge_start = static_cast<uint32_t>(edges.size());
            nodes[i].edge_count = static_cast<uint16_t>(ch.size());
            nodes[i].token_id   = bn[i].token_id;
            for (const auto& kv : ch) {
                edges.push_back(TrieEdge{kv.first, kv.second});
            }
        }
        active = true;
    }

    inline size_t match_longest(const uint8_t* data, size_t pos, size_t end, int32_t& out_id) const noexcept {
        uint32_t cur = 0;
        size_t best_len = 0;
        int32_t best_id = -1;
        size_t i = pos;
        while (i < end) {
            const TrieNode& nd = nodes[cur];
            uint16_t cnt = nd.edge_count;
            if (cnt == 0) break;
            uint8_t c = data[i];
            const TrieEdge* base = edges.data() + nd.edge_start;
            uint32_t nxt = 0;
            if (cnt <= 8) {
                for (uint16_t k = 0; k < cnt; ++k) {
                    if (base[k].ch == c) {
                        nxt = base[k].next_node;
                        break;
                    }
                }
            } else {
                uint16_t lo = 0, hi = cnt;
                while (lo < hi) {
                    uint16_t mid = static_cast<uint16_t>((lo + hi) >> 1);
                    if (base[mid].ch < c) lo = mid + 1;
                    else hi = mid;
                }
                if (lo < cnt && base[lo].ch == c) nxt = base[lo].next_node;
            }
            if (nxt == 0) break;
            cur = nxt;
            ++i;
            if (nodes[cur].token_id >= 0) {
                best_len = i - pos;
                best_id  = nodes[cur].token_id;
            }
        }
        out_id = best_id;
        return best_len;
    }
};

// ------------------------------------------------------------------ Thread-local lock-free scratch & L2-hot piece cache
constexpr size_t TLS_CACHE_BITS = 12; // 4096 slots * 64B = 256 KB per thread (fits cleanly in Xeon L2!)
constexpr size_t TLS_CACHE_SIZE = 1u << TLS_CACHE_BITS;
constexpr size_t TLS_CACHE_MASK = TLS_CACHE_SIZE - 1;
constexpr size_t TLS_CACHE_MAX_BYTES = 24;
constexpr size_t TLS_CACHE_MAX_TOKS  = 4;

struct alignas(64) PieceCacheSlot {
    uint64_t tok_uid  = 0;
    uint64_t hash     = 0;
    uint8_t  byte_len = 0;
    uint8_t  n_toks   = 0;
    uint8_t  bytes[TLS_CACHE_MAX_BYTES];
    int32_t  toks[TLS_CACHE_MAX_TOKS];
};

struct HeapItem {
    uint64_t key; // (uint64_t(rank) << 32) | uint32_t(pos)
    int32_t  left;
    int32_t  right;
};

struct ThreadScratch {
    std::vector<int32_t>  out_ids;
    std::vector<int64_t>  out_marks;
    std::vector<int32_t>  bpe_ids;
    std::vector<int32_t>  bpe_nxt;
    std::vector<int32_t>  bpe_prv;
    std::vector<HeapItem> bpe_heap;
    std::unique_ptr<PieceCacheSlot[]> piece_cache;
    // Resume-mark context for one plain slice (cleared whenever marks_ptr is null).
    std::vector<int64_t>* marks_ptr = nullptr;
    const uint8_t*        marks_end  = nullptr;
    int64_t               marks_base = 0;
    int64_t               marks_chars = 0;
    int64_t               marks_off = 0;
    int64_t               marks_last = -512;

    void ensure_cache() {
        if (!piece_cache) [[unlikely]] {
            piece_cache = std::make_unique<PieceCacheSlot[]>(TLS_CACHE_SIZE);
        }
    }
};

thread_local ThreadScratch g_tls;
std::atomic<uint64_t> g_next_tok_uid{1};

// ------------------------------------------------------------------ UTF-8 & character helpers
struct DecodedCp {
    uint32_t cp;
    size_t   next;
};

static inline DecodedCp decode_utf8(const uint8_t* p, size_t pos, size_t end) noexcept {
    uint8_t b0 = p[pos];
    if (b0 < 0x80u) [[likely]] {
        return {b0, pos + 1};
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < end) {
        return {(static_cast<uint32_t>(b0 & 0x1Fu) << 6) | static_cast<uint32_t>(p[pos + 1] & 0x3Fu), pos + 2};
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < end) {
        return {(static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                (static_cast<uint32_t>(p[pos + 1] & 0x3Fu) << 6) |
                static_cast<uint32_t>(p[pos + 2] & 0x3Fu), pos + 3};
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < end) {
        return {(static_cast<uint32_t>(b0 & 0x07u) << 18) |
                (static_cast<uint32_t>(p[pos + 1] & 0x3Fu) << 12) |
                (static_cast<uint32_t>(p[pos + 2] & 0x3Fu) << 6) |
                static_cast<uint32_t>(p[pos + 3] & 0x3Fu), pos + 4};
    }
    return {0xFFFDu, pos + 1};
}

static inline size_t count_utf8_cps(const uint8_t* p, size_t n) noexcept {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        c += (static_cast<int8_t>(p[i]) >= -64);
    }
    return c;
}

static inline bool is_ascii_alpha(uint32_t cp) noexcept {
    return ((cp | 0x20u) - 'a') < 26u && cp < 0x80u;
}

static inline bool is_ascii_punct_ds3(uint32_t cp) noexcept {
    return (cp >= 0x21u && cp <= 0x2Fu) ||
           (cp >= 0x3Au && cp <= 0x40u) ||
           (cp >= 0x5Bu && cp <= 0x60u) ||
           (cp >= 0x7Bu && cp <= 0x7Eu);
}

static inline bool is_ds3_cjk(uint32_t cp) noexcept {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) || (cp >= 0x3040u && cp <= 0x30FFu);
}

static inline size_t match_contraction_ci(const uint8_t* p, size_t pos, size_t end) noexcept {
    if (pos + 1 >= end || p[pos] != '\'') return 0;
    uint8_t c1 = p[pos + 1] | 0x20u;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < end) {
        uint8_t c2 = p[pos + 2] | 0x20u;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

// Fast AVX2 / scalar scan for 2 starter bytes (e.g. '<' and 0xEF for DeepSeek-V4.1)
static inline size_t find_two_bytes(const uint8_t* data, size_t pos, size_t len,
                                    uint8_t s0, uint8_t s1) noexcept {
#ifdef __AVX2__
    const __m256i v0 = _mm256_set1_epi8(static_cast<char>(s0));
    const __m256i v1 = _mm256_set1_epi8(static_cast<char>(s1));
    while (pos + 32 <= len) {
        __m256i chunk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + pos));
        __m256i cmp = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, v0), _mm256_cmpeq_epi8(chunk, v1));
        uint32_t m = static_cast<uint32_t>(_mm256_movemask_epi8(cmp));
        if (m != 0) {
            return pos + static_cast<size_t>(__builtin_ctz(m));
        }
        pos += 32;
    }
#endif
    while (pos < len && data[pos] != s0 && data[pos] != s1) ++pos;
    return pos;
}

// ------------------------------------------------------------------ Immutable Tokenizer Handle
struct StrataBPE {
    std::atomic<uint64_t> uid{0};
    int32_t         pre_kind = PRE_QWEN35;
    int32_t         vocab_size = 0;
    bool            ignore_merges = false;
    bool            use_tls_cache = true;
    bool            has_nl_special = false;
    int32_t         byte_to_id[256] = {};
    MergeTable      merges;
    ExactVocabTable exact_vocab;
    SpecialTrie     always_trie;
    SpecialTrie     special_trie;

    // -------------------------------------------------------------- BPE merge (exact rank-ordered, leftmost tie-break)
    inline bool bpe_piece_uncached(const uint8_t* p, size_t len, std::vector<int32_t>& out,
                                   ThreadScratch& sc) const noexcept {
        if (len == 0) return true;

        if (ignore_merges) {
            int32_t id = exact_vocab.lookup(p, len);
            if (id >= 0) {
                out.push_back(id);
                return true;
            }
        }

        if (len == 1) {
            int32_t id = byte_to_id[p[0]];
            if (id < 0) [[unlikely]] return false;
            out.push_back(id);
            return true;
        }

        if (len == 2) {
            int32_t a = byte_to_id[p[0]];
            int32_t b = byte_to_id[p[1]];
            if (a < 0 || b < 0) [[unlikely]] return false;
            uint32_t r;
            int32_t m;
            if (merges.lookup(a, b, r, m)) {
                if (m < 0 || m >= vocab_size) [[unlikely]] return false;
                out.push_back(m);
            } else {
                out.push_back(a);
                out.push_back(b);
            }
            return true;
        }

        if (len <= 64) {
            int32_t  ids[64];
            uint32_t pair_rank[64];
            int32_t  pair_merged[64];
            size_t   n = len;

            for (size_t i = 0; i < n; ++i) {
                int32_t id = byte_to_id[p[i]];
                if (id < 0) [[unlikely]] return false;
                ids[i] = id;
            }
            for (size_t i = 0; i + 1 < n; ++i) {
                uint32_t r;
                int32_t m;
                if (merges.lookup(ids[i], ids[i + 1], r, m)) {
                    pair_rank[i] = r;
                    pair_merged[i] = m;
                } else {
                    pair_rank[i] = RANK_INF;
                    pair_merged[i] = -1;
                }
            }

            while (n > 1) {
                uint32_t best_rank = RANK_INF;
                size_t   best = 0;
                for (size_t i = 0; i + 1 < n; ++i) {
                    if (pair_rank[i] < best_rank) {
                        best_rank = pair_rank[i];
                        best = i;
                    }
                }
                if (best_rank == RANK_INF) break;

                ids[best] = pair_merged[best];
                --n;
                if (best + 1 < n) {
                    std::memmove(ids + best + 1, ids + best + 2, (n - best - 1) * sizeof(int32_t));
                    std::memmove(pair_rank + best + 1, pair_rank + best + 2, (n - best - 1) * sizeof(uint32_t));
                    std::memmove(pair_merged + best + 1, pair_merged + best + 2, (n - best - 1) * sizeof(int32_t));
                }
                if (best > 0) {
                    uint32_t r;
                    int32_t m;
                    if (merges.lookup(ids[best - 1], ids[best], r, m)) {
                        pair_rank[best - 1] = r;
                        pair_merged[best - 1] = m;
                    } else {
                        pair_rank[best - 1] = RANK_INF;
                        pair_merged[best - 1] = -1;
                    }
                }
                if (best + 1 < n) {
                    uint32_t r;
                    int32_t m;
                    if (merges.lookup(ids[best], ids[best + 1], r, m)) {
                        pair_rank[best] = r;
                        pair_merged[best] = m;
                    } else {
                        pair_rank[best] = RANK_INF;
                        pair_merged[best] = -1;
                    }
                }
            }

            for (size_t i = 0; i < n; ++i) {
                if (ids[i] < 0 || ids[i] >= vocab_size) [[unlikely]] return false;
                out.push_back(ids[i]);
            }
            return true;
        }

        // Long piece (> 64 bytes): O(n log n) linked-array + binary min-heap in thread_local scratch
        auto& ids  = sc.bpe_ids;
        auto& nxt  = sc.bpe_nxt;
        auto& prv  = sc.bpe_prv;
        auto& heap = sc.bpe_heap;

        ids.resize(len);
        nxt.resize(len);
        prv.resize(len);
        heap.clear();

        for (size_t i = 0; i < len; ++i) {
            int32_t id = byte_to_id[p[i]];
            if (id < 0) [[unlikely]] return false;
            ids[i] = id;
            nxt[i] = (i + 1 < len) ? static_cast<int32_t>(i + 1) : -1;
            prv[i] = static_cast<int32_t>(i) - 1;
        }

        auto heap_cmp = [](const HeapItem& a, const HeapItem& b) noexcept {
            return a.key > b.key;
        };

        for (size_t i = 0; i + 1 < len; ++i) {
            uint32_t r;
            int32_t m;
            if (merges.lookup(ids[i], ids[i + 1], r, m)) {
                heap.push_back(HeapItem{(static_cast<uint64_t>(r) << 32) | static_cast<uint32_t>(i),
                                        ids[i], ids[i + 1]});
            }
        }
        std::make_heap(heap.begin(), heap.end(), heap_cmp);

        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), heap_cmp);
            HeapItem top = heap.back();
            heap.pop_back();
            int32_t i = static_cast<int32_t>(top.key & 0xFFFFFFFFu);
            int32_t j = nxt[i];
            if (ids[i] != top.left || j < 0 || ids[j] != top.right) {
                continue;
            }
            uint32_t r_chk;
            int32_t merged_id;
            if (!merges.lookup(top.left, top.right, r_chk, merged_id)) continue;

            ids[i] = merged_id;
            ids[j] = -1;
            int32_t k = nxt[j];
            nxt[i] = k;
            if (k >= 0) {
                prv[k] = i;
                uint32_t r2;
                int32_t m2;
                if (merges.lookup(ids[i], ids[k], r2, m2)) {
                    heap.push_back(HeapItem{(static_cast<uint64_t>(r2) << 32) | static_cast<uint32_t>(i),
                                            ids[i], ids[k]});
                    std::push_heap(heap.begin(), heap.end(), heap_cmp);
                }
            }
            int32_t pr = prv[i];
            if (pr >= 0) {
                uint32_t r2;
                int32_t m2;
                if (merges.lookup(ids[pr], ids[i], r2, m2)) {
                    heap.push_back(HeapItem{(static_cast<uint64_t>(r2) << 32) | static_cast<uint32_t>(pr),
                                            ids[pr], ids[i]});
                    std::push_heap(heap.begin(), heap.end(), heap_cmp);
                }
            }
        }

        for (int32_t cur = 0; cur >= 0; cur = nxt[cur]) {
            int32_t id = ids[cur];
            if (id < 0 || id >= vocab_size) [[unlikely]] return false;
            out.push_back(id);
        }
        return true;
    }

    inline void note_piece_marks(const uint8_t* p, size_t len,
                                 const std::vector<int32_t>& out, ThreadScratch& sc) const noexcept {
        if (sc.marks_ptr == nullptr) return;
        sc.marks_off += static_cast<int64_t>(count_utf8_cps(p, len));
        if (len == 0 || p[len - 1] != '\n' || sc.marks_off >= sc.marks_chars) return;
        if (sc.marks_off - sc.marks_last < 512) return;
        const uint8_t* nxt = p + len;
        if (nxt >= sc.marks_end) return;
        uint8_t b = *nxt;
        bool ws = (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f' ||
                   (b >= 0x1C && b <= 0x1F));
        if (b < 0x80u && !ws) {
            sc.marks_ptr->push_back(sc.marks_base + sc.marks_off);
            sc.marks_ptr->push_back(static_cast<int64_t>(out.size()));
            sc.marks_last = sc.marks_off;
        }
    }

    inline bool emit_piece(const uint8_t* p, size_t len, std::vector<int32_t>& out,
                           ThreadScratch& sc) const noexcept {
        if (len == 0) return true;
        if (len == 1 && !ignore_merges) {
            int32_t id = byte_to_id[p[0]];
            if (id < 0) [[unlikely]] return false;
            out.push_back(id);
            note_piece_marks(p, len, out, sc);
            return true;
        }
        if (use_tls_cache && len <= TLS_CACHE_MAX_BYTES) {
            uint64_t h = hash_bytes(p, len);
            PieceCacheSlot& slot = sc.piece_cache[static_cast<size_t>(h) & TLS_CACHE_MASK];
            const uint64_t cur_uid = uid.load(std::memory_order_relaxed);
            if (slot.tok_uid == cur_uid && slot.hash == h && slot.byte_len == len &&
                std::memcmp(slot.bytes, p, len) == 0) {
                for (uint8_t k = 0; k < slot.n_toks; ++k) {
                    out.push_back(slot.toks[k]);
                }
                note_piece_marks(p, len, out, sc);
                return true;
            }
            size_t before = out.size();
            if (!bpe_piece_uncached(p, len, out, sc)) [[unlikely]] return false;
            size_t produced = out.size() - before;
            if (produced <= TLS_CACHE_MAX_TOKS) {
                slot.tok_uid  = cur_uid;
                slot.hash     = h;
                slot.byte_len = static_cast<uint8_t>(len);
                slot.n_toks   = static_cast<uint8_t>(produced);
                std::memcpy(slot.bytes, p, len);
                for (size_t k = 0; k < produced; ++k) {
                    slot.toks[k] = out[before + k];
                }
            }
            note_piece_marks(p, len, out, sc);
            return true;
        }
        if (!bpe_piece_uncached(p, len, out, sc)) return false;
        note_piece_marks(p, len, out, sc);
        return true;
    }

    // -------------------------------------------------------------- Pre-tokenizer: DEEPSEEK3 (FUSED 1-PASS!)
    // Exact Stage 3 on an isolated slice (used only for rare CJK runs which may contain Katakana punct)
    bool split_ds3_stage3(const uint8_t* data, size_t s, size_t e,
                          std::vector<int32_t>& out, ThreadScratch& sc) const noexcept {
        size_t pos = s;
        size_t unmatched_start = s;
        bool has_unmatched = false;

        auto flush_unmatched = [&](size_t upto) noexcept -> bool {
            if (has_unmatched) {
                has_unmatched = false;
                if (!emit_piece(data + unmatched_start, upto - unmatched_start, out, sc)) return false;
            }
            return true;
        };

        while (pos < e) {
            auto d0 = decode_utf8(data, pos, e);
            uint32_t cp = d0.cp;
            uint8_t  f0 = flags(cp);
            size_t   m_end = 0;

            if (is_ascii_punct_ds3(cp) && d0.next < e && is_ascii_alpha(data[d0.next])) {
                size_t q = d0.next + 1;
                while (q < e && is_ascii_alpha(data[q])) ++q;
                m_end = q;
            } else if (f0 & (UC_L | UC_M)) {
                size_t q = d0.next;
                while (q < e) {
                    auto dq = decode_utf8(data, q, e);
                    if (!(flags(dq.cp) & (UC_L | UC_M))) break;
                    q = dq.next;
                }
                m_end = q;
            } else if (cp != '\r' && cp != '\n' && !(f0 & (UC_L | UC_P | UC_S)) && d0.next < e) {
                auto d1 = decode_utf8(data, d0.next, e);
                if (flags(d1.cp) & (UC_L | UC_M)) {
                    size_t q = d1.next;
                    while (q < e) {
                        auto dq = decode_utf8(data, q, e);
                        if (!(flags(dq.cp) & (UC_L | UC_M))) break;
                        q = dq.next;
                    }
                    m_end = q;
                }
            }

            if (m_end == 0) {
                if (f0 & (UC_P | UC_S)) {
                    size_t q = d0.next;
                    while (q < e) {
                        auto dq = decode_utf8(data, q, e);
                        if (!(flags(dq.cp) & (UC_P | UC_S))) break;
                        q = dq.next;
                    }
                    while (q < e && (data[q] == '\r' || data[q] == '\n')) ++q;
                    m_end = q;
                } else if (cp == ' ' && d0.next < e) {
                    auto d1 = decode_utf8(data, d0.next, e);
                    if (flags(d1.cp) & (UC_P | UC_S)) {
                        size_t q = d1.next;
                        while (q < e) {
                            auto dq = decode_utf8(data, q, e);
                            if (!(flags(dq.cp) & (UC_P | UC_S))) break;
                            q = dq.next;
                        }
                        while (q < e && (data[q] == '\r' || data[q] == '\n')) ++q;
                        m_end = q;
                    }
                }
            }

            if (m_end == 0 && (f0 & UC_WS)) {
                size_t ws_end = d0.next;
                size_t last_nl_end = (cp == '\r' || cp == '\n') ? d0.next : 0;
                size_t prev_ws_start = pos;
                while (ws_end < e) {
                    auto dq = decode_utf8(data, ws_end, e);
                    if (!(flags(dq.cp) & UC_WS)) break;
                    prev_ws_start = ws_end;
                    if (dq.cp == '\r' || dq.cp == '\n') last_nl_end = dq.next;
                    ws_end = dq.next;
                }
                if (last_nl_end > 0) m_end = last_nl_end;
                else if (ws_end == e) m_end = ws_end;
                else if (prev_ws_start > pos) m_end = prev_ws_start;
                else m_end = ws_end;
            }

            if (m_end > 0) {
                if (!flush_unmatched(pos)) return false;
                if (!emit_piece(data + pos, m_end - pos, out, sc)) return false;
                pos = m_end;
            } else {
                if (!has_unmatched) {
                    has_unmatched = true;
                    unmatched_start = pos;
                }
                pos = d0.next;
            }
        }
        return flush_unmatched(e);
    }

    // Fused single-pass DeepSeek3 scanner: eliminates Stages 1 & 2 re-scans and fast-paths ASCII!
    bool split_deepseek3(const uint8_t* data, size_t s, size_t e,
                         std::vector<int32_t>& out, ThreadScratch& sc) const noexcept {
        size_t pos = s;
        size_t unmatched_start = s;
        bool has_unmatched = false;

        auto flush_unmatched = [&](size_t upto) noexcept -> bool {
            if (has_unmatched) {
                has_unmatched = false;
                if (!emit_piece(data + unmatched_start, upto - unmatched_start, out, sc)) return false;
            }
            return true;
        };

        auto consume_letters_non_cjk = [&](size_t q) noexcept -> size_t {
            while (q < e) {
                uint8_t b = data[q];
                if (b < 0x80u) [[likely]] {
                    if (!(ASCII_FLAGS[b] & UC_L)) break;
                    ++q;
                } else {
                    auto dq = decode_utf8(data, q, e);
                    if (is_ds3_cjk(dq.cp) || !(flags(dq.cp) & (UC_L | UC_M))) break;
                    q = dq.next;
                }
            }
            return q;
        };

        auto consume_punct_non_cjk = [&](size_t q) noexcept -> size_t {
            while (q < e) {
                uint8_t b = data[q];
                if (b < 0x80u) [[likely]] {
                    if (!(ASCII_FLAGS[b] & (UC_P | UC_S))) break;
                    ++q;
                } else {
                    auto dq = decode_utf8(data, q, e);
                    if (is_ds3_cjk(dq.cp) || !(flags(dq.cp) & (UC_P | UC_S))) break;
                    q = dq.next;
                }
            }
            while (q < e && (data[q] == '\r' || data[q] == '\n')) ++q;
            return q;
        };

        while (pos < e) {
            uint8_t b0 = data[pos];
            if (b0 < 0x80u) [[likely]] {
                uint8_t f0 = ASCII_FLAGS[b0];
                // Stage 1 fast path: ASCII digit \p{N}{1,3}
                if (f0 & UC_N) {
                    if (!flush_unmatched(pos)) return false;
                    size_t q = pos + 1;
                    int cnt = 1;
                    while (q < e && cnt < 3) {
                        uint8_t b = data[q];
                        if (b < 0x80u) [[likely]] {
                            if (!(ASCII_FLAGS[b] & UC_N)) break;
                            ++q;
                        } else {
                            auto dq = decode_utf8(data, q, e);
                            if (!(flags(dq.cp) & UC_N)) break;
                            q = dq.next;
                        }
                        ++cnt;
                    }
                    if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                    pos = q;
                    continue;
                }

                // Stage 3 Arm 2 fast path: ASCII letter
                if (f0 & UC_L) {
                    if (!flush_unmatched(pos)) return false;
                    size_t q = consume_letters_non_cjk(pos + 1);
                    if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                    pos = q;
                    continue;
                }

                // Stage 3 fast path: non-newline ASCII whitespace (' ', '\t', '\v', '\f')
                // Arm 2 allows ANY [^\r\n\p{L}\p{P}\p{S}] (including ' ', '\t', '\v', '\f') before [\p{L}\p{M}]+;
                // Arm 3 allows ONLY ' ' before [\p{P}\p{S}]+[\r\n]*.
                if ((f0 & UC_WS) && b0 != '\r' && b0 != '\n') {
                    if (pos + 1 < e) {
                        uint8_t b1 = data[pos + 1];
                        if (b1 < 0x80u) [[likely]] {
                            uint8_t f1 = ASCII_FLAGS[b1];
                            if (f1 & UC_L) {
                                // Arm 2: ws + letters
                                if (!flush_unmatched(pos)) return false;
                                size_t q = consume_letters_non_cjk(pos + 2);
                                if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                                pos = q;
                                continue;
                            }
                            if (b0 == ' ' && (f1 & (UC_P | UC_S))) {
                                // Arm 3: " " + punct/sym + [\r\n]*
                                if (!flush_unmatched(pos)) return false;
                                size_t q = consume_punct_non_cjk(pos + 2);
                                if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                                pos = q;
                                continue;
                            }
                        } else {
                            auto d1 = decode_utf8(data, pos + 1, e);
                            if (!is_ds3_cjk(d1.cp)) {
                                uint8_t f1 = flags(d1.cp);
                                if (f1 & (UC_L | UC_M)) {
                                    if (!flush_unmatched(pos)) return false;
                                    size_t q = consume_letters_non_cjk(d1.next);
                                    if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                                    pos = q;
                                    continue;
                                }
                                if (b0 == ' ' && (f1 & (UC_P | UC_S))) {
                                    if (!flush_unmatched(pos)) return false;
                                    size_t q = consume_punct_non_cjk(d1.next);
                                    if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                                    pos = q;
                                    continue;
                                }
                            }
                        }
                    }
                    // Fall through to Arm 4/5/6 whitespace handling below
                }

                // Stage 3 Arm 1 & Arm 3 fast path: ASCII punct/symbol
                if (f0 & (UC_P | UC_S)) {
                    if (!flush_unmatched(pos)) return false;
                    size_t q;
                    if (is_ascii_punct_ds3(b0) && pos + 1 < e && is_ascii_alpha(data[pos + 1])) {
                        q = pos + 2;
                        while (q < e && is_ascii_alpha(data[q])) ++q;
                    } else {
                        q = consume_punct_non_cjk(pos + 1);
                    }
                    if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                    pos = q;
                    continue;
                }

                // Stage 3 Arm 4/5/6 fast path: ASCII whitespace (\s)
                if (f0 & UC_WS) {
                    if (!flush_unmatched(pos)) return false;
                    size_t ws_end = pos + 1;
                    size_t last_nl_end = (b0 == '\r' || b0 == '\n') ? (pos + 1) : 0;
                    size_t prev_ws_start = pos;
                    bool hit_piece_end = false;
                    while (ws_end < e) {
                        uint8_t b = data[ws_end];
                        if (b < 0x80u) [[likely]] {
                            uint8_t fb = ASCII_FLAGS[b];
                            if (!(fb & UC_WS)) {
                                if (fb & UC_N) hit_piece_end = true;
                                break;
                            }
                            prev_ws_start = ws_end;
                            if (b == '\r' || b == '\n') last_nl_end = ws_end + 1;
                            ++ws_end;
                        } else {
                            auto dq = decode_utf8(data, ws_end, e);
                            uint8_t fq = flags(dq.cp);
                            if (!(fq & UC_WS)) {
                                if ((fq & UC_N) || is_ds3_cjk(dq.cp)) hit_piece_end = true;
                                break;
                            }
                            prev_ws_start = ws_end;
                            ws_end = dq.next;
                        }
                    }
                    size_t m_end;
                    if (last_nl_end > 0) m_end = last_nl_end;
                    else if (ws_end == e || hit_piece_end) m_end = ws_end;
                    else if (prev_ws_start > pos) m_end = prev_ws_start;
                    else m_end = ws_end;
                    if (!emit_piece(data + pos, m_end - pos, out, sc)) return false;
                    pos = m_end;
                    continue;
                }

                // Remaining ASCII: C0 controls (0x00..0x1F except ws, and 0x7F)
                // Can be Arm 2 optional prefix [^\r\n\p{L}\p{P}\p{S}]? if followed by non-CJK [\p{L}\p{M}]
                if (pos + 1 < e) {
                    auto d1 = decode_utf8(data, pos + 1, e);
                    if (!is_ds3_cjk(d1.cp) && (flags(d1.cp) & (UC_L | UC_M))) {
                        if (!flush_unmatched(pos)) return false;
                        size_t q = consume_letters_non_cjk(d1.next);
                        if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                        pos = q;
                        continue;
                    }
                }
                if (!has_unmatched) {
                    has_unmatched = true;
                    unmatched_start = pos;
                }
                ++pos;
                continue;
            }

            // Non-ASCII path (b0 >= 0x80)
            auto d0 = decode_utf8(data, pos, e);
            uint32_t cp = d0.cp;
            uint8_t f0 = flags(cp);

            // Stage 1: non-ASCII \p{N}{1,3}
            if (f0 & UC_N) {
                if (!flush_unmatched(pos)) return false;
                size_t q = d0.next;
                int cnt = 1;
                while (q < e && cnt < 3) {
                    auto dq = decode_utf8(data, q, e);
                    if (!(flags(dq.cp) & UC_N)) break;
                    q = dq.next;
                    ++cnt;
                }
                if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                pos = q;
                continue;
            }

            // Stage 2: CJK run [一-龥぀-ゟ゠-ヿ]+ -> isolated Stage 3!
            if (is_ds3_cjk(cp)) {
                if (!flush_unmatched(pos)) return false;
                size_t q = d0.next;
                while (q < e && data[q] >= 0x80u) {
                    auto dq = decode_utf8(data, q, e);
                    if (!is_ds3_cjk(dq.cp)) break;
                    q = dq.next;
                }
                if (!split_ds3_stage3(data, pos, q, out, sc)) return false;
                pos = q;
                continue;
            }

            // Stage 3 Arm 2: non-CJK [\p{L}\p{M}]+
            if (f0 & (UC_L | UC_M)) {
                if (!flush_unmatched(pos)) return false;
                size_t q = consume_letters_non_cjk(d0.next);
                if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                pos = q;
                continue;
            }

            // Stage 3 Arm 2 optional prefix: non-CJK, non-digit, non-L/P/S followed by non-CJK [\p{L}\p{M}]
            if (!(f0 & (UC_P | UC_S)) && d0.next < e) {
                auto d1 = decode_utf8(data, d0.next, e);
                if (!is_ds3_cjk(d1.cp) && (flags(d1.cp) & (UC_L | UC_M))) {
                    if (!flush_unmatched(pos)) return false;
                    size_t q = consume_letters_non_cjk(d1.next);
                    if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                    pos = q;
                    continue;
                }
            }

            // Stage 3 Arm 3: non-CJK [\p{P}\p{S}]+[\r\n]*
            if (f0 & (UC_P | UC_S)) {
                if (!flush_unmatched(pos)) return false;
                size_t q = consume_punct_non_cjk(d0.next);
                if (!emit_piece(data + pos, q - pos, out, sc)) return false;
                pos = q;
                continue;
            }

            // Stage 3 Arm 4/5/6: non-ASCII whitespace (\u00a0, \u2028, etc.)
            if (f0 & UC_WS) {
                if (!flush_unmatched(pos)) return false;
                size_t ws_end = d0.next;
                size_t last_nl_end = 0;
                size_t prev_ws_start = pos;
                bool hit_piece_end = false;
                while (ws_end < e) {
                    auto dq = decode_utf8(data, ws_end, e);
                    uint8_t fq = flags(dq.cp);
                    if (!(fq & UC_WS)) {
                        if ((fq & UC_N) || is_ds3_cjk(dq.cp)) hit_piece_end = true;
                        break;
                    }
                    prev_ws_start = ws_end;
                    if (dq.cp == '\r' || dq.cp == '\n') last_nl_end = dq.next;
                    ws_end = dq.next;
                }
                size_t m_end;
                if (last_nl_end > 0) m_end = last_nl_end;
                else if (ws_end == e || hit_piece_end) m_end = ws_end;
                else if (prev_ws_start > pos) m_end = prev_ws_start;
                else m_end = ws_end;
                if (!emit_piece(data + pos, m_end - pos, out, sc)) return false;
                pos = m_end;
                continue;
            }

            // Unmatched non-ASCII char (e.g. unassigned Cn, Cf)
            if (!has_unmatched) {
                has_unmatched = true;
                unmatched_start = pos;
            }
            pos = d0.next;
        }
        return flush_unmatched(e);
    }

    // -------------------------------------------------------------- Pre-tokenizer: QWEN35 / QWEN2 / LING32
    template <bool HAS_M>
    bool split_qwen_family(const uint8_t* data, size_t s, size_t e,
                           std::vector<int32_t>& out, ThreadScratch& sc) const noexcept {
        constexpr uint8_t WORD_MASK  = HAS_M ? (UC_L | UC_M) : UC_L;
        constexpr uint8_t PUNCT_EXCL = UC_WS | UC_L | UC_N | (HAS_M ? UC_M : 0);

        size_t pos = s;
        while (pos < e) {
            auto d0 = decode_utf8(data, pos, e);
            uint32_t cp = d0.cp;
            uint8_t  f0 = flags(cp);
            size_t   m_end = 0;

            if (cp == '\'') {
                size_t clen = match_contraction_ci(data, pos, e);
                if (clen > 0) m_end = pos + clen;
            }

            if (m_end == 0) {
                if (f0 & WORD_MASK) {
                    size_t q = d0.next;
                    while (q < e) {
                        auto dq = decode_utf8(data, q, e);
                        if (!(flags(dq.cp) & WORD_MASK)) break;
                        q = dq.next;
                    }
                    m_end = q;
                } else if (cp != '\r' && cp != '\n' && !(f0 & (UC_L | UC_N)) && d0.next < e) {
                    auto d1 = decode_utf8(data, d0.next, e);
                    if (flags(d1.cp) & WORD_MASK) {
                        size_t q = d1.next;
                        while (q < e) {
                            auto dq = decode_utf8(data, q, e);
                            if (!(flags(dq.cp) & WORD_MASK)) break;
                            q = dq.next;
                        }
                        m_end = q;
                    }
                }
            }

            if (m_end == 0 && (f0 & UC_N)) {
                m_end = d0.next;
            }

            if (m_end == 0) {
                if (!(f0 & PUNCT_EXCL)) {
                    size_t q = d0.next;
                    while (q < e) {
                        auto dq = decode_utf8(data, q, e);
                        if (flags(dq.cp) & PUNCT_EXCL) break;
                        q = dq.next;
                    }
                    while (q < e && (data[q] == '\r' || data[q] == '\n')) ++q;
                    m_end = q;
                } else if (cp == ' ' && d0.next < e) {
                    auto d1 = decode_utf8(data, d0.next, e);
                    if (!(flags(d1.cp) & PUNCT_EXCL)) {
                        size_t q = d1.next;
                        while (q < e) {
                            auto dq = decode_utf8(data, q, e);
                            if (flags(dq.cp) & PUNCT_EXCL) break;
                            q = dq.next;
                        }
                        while (q < e && (data[q] == '\r' || data[q] == '\n')) ++q;
                        m_end = q;
                    }
                }
            }

            if (m_end == 0 && (f0 & UC_WS)) {
                size_t ws_end = d0.next;
                size_t last_nl_end = (cp == '\r' || cp == '\n') ? d0.next : 0;
                size_t prev_ws_start = pos;
                while (ws_end < e) {
                    auto dq = decode_utf8(data, ws_end, e);
                    if (!(flags(dq.cp) & UC_WS)) break;
                    prev_ws_start = ws_end;
                    if (dq.cp == '\r' || dq.cp == '\n') last_nl_end = dq.next;
                    ws_end = dq.next;
                }
                if (last_nl_end > 0) m_end = last_nl_end;
                else if (ws_end == e) m_end = ws_end;
                else if (prev_ws_start > pos) m_end = prev_ws_start;
                else m_end = ws_end;
            }

            if (m_end > 0) {
                if (!emit_piece(data + pos, m_end - pos, out, sc)) return false;
                pos = m_end;
            } else {
                pos = d0.next;
            }
        }
        return true;
    }

    // -------------------------------------------------------------- Pre-tokenizer: O200K / NEMOCHONK
    static inline bool is_o200k_up(uint8_t f) noexcept {
        return (f & UC_M) || ((f & UC_L) && !(f & UC_LL));
    }
    static inline bool is_o200k_lo(uint8_t f) noexcept {
        return (f & UC_M) || ((f & UC_L) && !(f & UC_LU_LT));
    }

    template <bool WITH_CONTRACT>
    static inline size_t match_o200k_arm1_at(const uint8_t* data, size_t start, size_t e) noexcept {
        size_t u_end = start;
        size_t last_lo_end = 0;
        while (u_end < e) {
            auto d = decode_utf8(data, u_end, e);
            uint8_t f = flags(d.cp);
            if (!is_o200k_up(f)) break;
            if (is_o200k_lo(f)) last_lo_end = d.next;
            u_end = d.next;
        }
        size_t l_end = u_end;
        while (l_end < e) {
            auto d = decode_utf8(data, l_end, e);
            if (!is_o200k_lo(flags(d.cp))) break;
            l_end = d.next;
        }
        size_t res = 0;
        if (l_end > u_end) res = l_end;
        else if (last_lo_end > 0) res = last_lo_end;
        else return 0;

        if constexpr (WITH_CONTRACT) {
            res += match_contraction_ci(data, res, e);
        }
        return res;
    }

    template <bool WITH_CONTRACT>
    static inline size_t match_o200k_arm2_at(const uint8_t* data, size_t start, size_t e) noexcept {
        size_t u_end = start;
        while (u_end < e) {
            auto d = decode_utf8(data, u_end, e);
            if (!is_o200k_up(flags(d.cp))) break;
            u_end = d.next;
        }
        if (u_end == start) return 0;
        size_t l_end = u_end;
        while (l_end < e) {
            auto d = decode_utf8(data, l_end, e);
            if (!is_o200k_lo(flags(d.cp))) break;
            l_end = d.next;
        }
        if constexpr (WITH_CONTRACT) {
            l_end += match_contraction_ci(data, l_end, e);
        }
        return l_end;
    }

    template <bool IS_NEMOCHONK>
    bool split_o200k_family(const uint8_t* data, size_t s, size_t e,
                            std::vector<int32_t>& out, ThreadScratch& sc) const noexcept {
        constexpr bool WITH_CONTRACT = !IS_NEMOCHONK;
        constexpr uint8_t PUNCT_EXCL = UC_WS | UC_L | UC_N;

        size_t pos = s;
        while (pos < e) {
            auto d0 = decode_utf8(data, pos, e);
            uint32_t cp = d0.cp;
            uint8_t  f0 = flags(cp);
            size_t   m_end = 0;

            bool can_prefix = (cp != '\r' && cp != '\n' && !(f0 & (UC_L | UC_N)));

            if (can_prefix && d0.next < e) {
                m_end = match_o200k_arm1_at<WITH_CONTRACT>(data, d0.next, e);
            }
            if (m_end == 0 && (f0 & (UC_L | UC_M))) {
                m_end = match_o200k_arm1_at<WITH_CONTRACT>(data, pos, e);
            }

            if (m_end == 0) {
                if (can_prefix && d0.next < e) {
                    m_end = match_o200k_arm2_at<WITH_CONTRACT>(data, d0.next, e);
                }
                if (m_end == 0 && (f0 & (UC_L | UC_M))) {
                    m_end = match_o200k_arm2_at<WITH_CONTRACT>(data, pos, e);
                }
            }

            if (m_end == 0 && (f0 & UC_N)) {
                if constexpr (!IS_NEMOCHONK) {
                    size_t q = d0.next;
                    int cnt = 1;
                    while (q < e && cnt < 3) {
                        auto dq = decode_utf8(data, q, e);
                        if (!(flags(dq.cp) & UC_N)) break;
                        q = dq.next;
                        ++cnt;
                    }
                    m_end = q;
                } else {
                    size_t q = d0.next;
                    size_t total = 1;
                    while (q < e) {
                        auto dq = decode_utf8(data, q, e);
                        if (!(flags(dq.cp) & UC_N)) break;
                        q = dq.next;
                        ++total;
                    }
                    size_t take = (total % 3 == 0) ? 3 : (total % 3);
                    size_t r = d0.next;
                    for (size_t k = 1; k < take; ++k) {
                        r = decode_utf8(data, r, e).next;
                    }
                    m_end = r;
                }
            }

            if (m_end == 0) {
                if (!(f0 & PUNCT_EXCL)) {
                    size_t q = d0.next;
                    while (q < e) {
                        auto dq = decode_utf8(data, q, e);
                        if (flags(dq.cp) & PUNCT_EXCL) break;
                        q = dq.next;
                    }
                    while (q < e && (data[q] == '\r' || data[q] == '\n' || data[q] == '/')) ++q;
                    m_end = q;
                } else if (cp == ' ' && d0.next < e) {
                    auto d1 = decode_utf8(data, d0.next, e);
                    if (!(flags(d1.cp) & PUNCT_EXCL)) {
                        size_t q = d1.next;
                        while (q < e) {
                            auto dq = decode_utf8(data, q, e);
                            if (flags(dq.cp) & PUNCT_EXCL) break;
                            q = dq.next;
                        }
                        while (q < e && (data[q] == '\r' || data[q] == '\n' || data[q] == '/')) ++q;
                        m_end = q;
                    }
                }
            }

            if (m_end == 0 && (f0 & UC_WS)) {
                size_t ws_end = d0.next;
                size_t last_nl_end = (cp == '\r' || cp == '\n') ? d0.next : 0;
                size_t prev_ws_start = pos;
                while (ws_end < e) {
                    auto dq = decode_utf8(data, ws_end, e);
                    if (!(flags(dq.cp) & UC_WS)) break;
                    prev_ws_start = ws_end;
                    if (dq.cp == '\r' || dq.cp == '\n') last_nl_end = dq.next;
                    ws_end = dq.next;
                }
                if (last_nl_end > 0) m_end = last_nl_end;
                else if (ws_end == e) m_end = ws_end;
                else if (prev_ws_start > pos) m_end = prev_ws_start;
                else m_end = ws_end;
            }

            if (m_end > 0) {
                if (!emit_piece(data + pos, m_end - pos, out, sc)) return false;
                pos = m_end;
            } else {
                pos = d0.next;
            }
        }
        return true;
    }

    inline bool encode_plain_slice(const uint8_t* data, size_t s, size_t e,
                                   std::vector<int32_t>& out, ThreadScratch& sc) const noexcept {
        if (s >= e) return true;
        switch (pre_kind) {
            case PRE_DEEPSEEK3: return split_deepseek3(data, s, e, out, sc);
            case PRE_QWEN35:    return split_qwen_family<true>(data, s, e, out, sc);
            case PRE_QWEN2:
            case PRE_LING32:    return split_qwen_family<false>(data, s, e, out, sc);
            case PRE_O200K:     return split_o200k_family<false>(data, s, e, out, sc);
            case PRE_NEMOCHONK: return split_o200k_family<true>(data, s, e, out, sc);
            default:            return split_qwen_family<true>(data, s, e, out, sc);
        }
    }

    inline bool encode_plain_slice_marked(const uint8_t* data, size_t s, size_t e,
                                          int64_t base_off, int64_t slice_chars, bool emit_marks,
                                          std::vector<int32_t>& out, ThreadScratch& sc) const noexcept {
        if (s >= e) return true;
        if (!emit_marks || slice_chars < 1024) return encode_plain_slice(data, s, e, out, sc);
        sc.marks_ptr = &sc.out_marks;
        sc.marks_end = data + e;
        sc.marks_base = base_off;
        sc.marks_chars = slice_chars;
        sc.marks_off = 0;
        sc.marks_last = -512;
        bool ok = encode_plain_slice(data, s, e, out, sc);
        sc.marks_ptr = nullptr;
        return ok;
    }

    // -------------------------------------------------------------- Full encode_marked (100% lock-free)
    bool encode_marked(const uint8_t* data, size_t len, bool parse_special,
                       const int64_t* plain_spans, size_t n_plain_spans,
                       bool want_marks, ThreadScratch& sc) const noexcept {
        if (use_tls_cache) sc.ensure_cache();
        auto& out   = sc.out_ids;
        auto& marks = sc.out_marks;
        out.clear();
        marks.clear();
        if (len > 256) {
            size_t est = len / 3 + 64;
            if (out.capacity() < est) out.reserve(est);
        }
        const bool emit_plain_marks = want_marks && !has_nl_special;

        const SpecialTrie& trie = parse_special ? special_trie : always_trie;
        if (!trie.active || len == 0) {
            int64_t chars = static_cast<int64_t>(count_utf8_cps(data, len));
            return encode_plain_slice_marked(data, 0, len, 0, chars, emit_plain_marks, out, sc);
        }

        size_t span_idx = 0;
        int64_t plain_end = 0;
        size_t cp_cursor = 0;
        size_t cp_byte_pos = 0;

        auto advance_cp_to = [&](size_t target_byte) noexcept -> size_t {
            if (target_byte > cp_byte_pos) {
                cp_cursor += count_utf8_cps(data + cp_byte_pos, target_byte - cp_byte_pos);
                cp_byte_pos = target_byte;
            }
            return cp_cursor;
        };

        size_t text_pos = 0;
        int64_t text_pos_cp = 0;
        size_t scan = 0;
        const uint8_t* fmask = trie.first_mask;
        const bool two_starters = (trie.n_starters == 2);
        const bool one_starter  = (trie.n_starters == 1);
        const uint8_t s0 = trie.starter_bytes[0];
        const uint8_t s1 = trie.starter_bytes[1];

        while (scan < len) {
            if (one_starter) {
                const void* found = std::memchr(data + scan, s0, len - scan);
                if (!found) break;
                scan = static_cast<size_t>(static_cast<const uint8_t*>(found) - data);
            } else if (two_starters) {
                scan = find_two_bytes(data, scan, len, s0, s1);
                if (scan >= len) break;
            } else {
                while (scan < len && !fmask[data[scan]]) ++scan;
                if (scan >= len) break;
            }

            int32_t tok_id = -1;
            size_t mlen = trie.match_longest(data, scan, len, tok_id);
            if (mlen == 0) {
                scan = decode_utf8(data, scan, len).next;
                continue;
            }

            size_t m_end = scan + mlen;
            if (n_plain_spans > 0) {
                int64_t start_cp = static_cast<int64_t>(advance_cp_to(scan));
                while (span_idx < n_plain_spans && plain_spans[span_idx * 2] <= start_cp) {
                    int64_t sp_end = plain_spans[span_idx * 2 + 1];
                    if (sp_end > plain_end) plain_end = sp_end;
                    ++span_idx;
                }
                if (start_cp < plain_end) {
                    scan = m_end;
                    continue;
                }
            }

            if (scan > text_pos) {
                int64_t slice_chars = static_cast<int64_t>(count_utf8_cps(data + text_pos, scan - text_pos));
                if (!encode_plain_slice_marked(data, text_pos, scan, text_pos_cp, slice_chars,
                                               emit_plain_marks, out, sc)) return false;
                text_pos_cp += slice_chars;
            }
            out.push_back(tok_id);
            text_pos_cp += static_cast<int64_t>(count_utf8_cps(data + scan, m_end - scan));
            text_pos = m_end;
            scan = m_end;
            if (want_marks) {
                size_t end_cp = advance_cp_to(m_end);
                marks.push_back(static_cast<int64_t>(end_cp));
                marks.push_back(static_cast<int64_t>(out.size()));
            }
        }

        if (text_pos < len) {
            int64_t slice_chars = static_cast<int64_t>(count_utf8_cps(data + text_pos, len - text_pos));
            if (!encode_plain_slice_marked(data, text_pos, len, text_pos_cp, slice_chars,
                                           emit_plain_marks, out, sc)) return false;
        }
        return true;
    }
};

} // namespace

// ================================================================== C ABI (GIL-free via ctypes.CDLL)
extern "C" {

struct StrataEncodeResult {
    const int32_t* ids;
    size_t         n_ids;
    const int64_t* marks;
    size_t         n_marks;
    int32_t        status;
};

void* strata_bpe_create(
    int32_t pre_kind,
    int32_t vocab_size,
    int32_t ignore_merges,
    const int32_t* byte_to_id_256,
    const int32_t* merge_lefts,
    const int32_t* merge_rights,
    const int32_t* merge_mergeds,
    size_t n_merges,
    const uint8_t* exact_blob,
    const uint32_t* exact_offsets,
    const uint32_t* exact_lens,
    const int32_t* exact_ids,
    size_t n_exact,
    const uint8_t* sp_blob,
    const uint32_t* sp_offsets,
    const uint32_t* sp_lens,
    const int32_t* sp_ids,
    const uint8_t* sp_types,
    size_t n_specials
) {
    auto* tok = new StrataBPE();
    tok->uid.store(g_next_tok_uid.fetch_add(1, std::memory_order_relaxed), std::memory_order_relaxed);
    tok->pre_kind = pre_kind;
    tok->vocab_size = vocab_size;
    tok->ignore_merges = (ignore_merges != 0);
    std::memcpy(tok->byte_to_id, byte_to_id_256, 256 * sizeof(int32_t));
    tok->merges.build(merge_lefts, merge_rights, merge_mergeds, n_merges);

    if (tok->ignore_merges && n_exact > 0) {
        tok->exact_vocab.build(exact_blob, exact_offsets, exact_lens, exact_ids, n_exact);
    }

    std::vector<std::pair<std::string, int32_t>> all_sp;
    std::vector<std::pair<std::string, int32_t>> always_sp;
    all_sp.reserve(n_specials);
    for (size_t i = 0; i < n_specials; ++i) {
        std::string s(reinterpret_cast<const char*>(sp_blob + sp_offsets[i]), sp_lens[i]);
        if (s.find('\n') != std::string::npos) tok->has_nl_special = true;
        all_sp.emplace_back(s, sp_ids[i]);
        if (sp_types[i] == 4) {
            always_sp.emplace_back(std::move(s), sp_ids[i]);
        }
    }
    tok->special_trie.build(all_sp);
    tok->always_trie.build(always_sp);
    return tok;
}

void strata_bpe_destroy(void* handle) {
    delete static_cast<StrataBPE*>(handle);
}

void strata_bpe_set_tls_cache(void* handle, int32_t enabled) {
    if (handle) {
        static_cast<StrataBPE*>(handle)->use_tls_cache = (enabled != 0);
    }
}

void strata_bpe_encode(
    void* handle,
    const uint8_t* utf8_data,
    size_t utf8_len,
    int32_t parse_special,
    const int64_t* plain_spans,
    size_t n_plain_spans,
    int32_t want_marks,
    StrataEncodeResult* out_res
) {
    const auto* tok = static_cast<const StrataBPE*>(handle);
    ThreadScratch& sc = g_tls;
    bool ok = tok->encode_marked(
        utf8_data, utf8_len,
        parse_special != 0,
        plain_spans, n_plain_spans,
        want_marks != 0,
        sc
    );
    out_res->ids     = sc.out_ids.data();
    out_res->n_ids   = sc.out_ids.size();
    out_res->marks   = sc.out_marks.data();
    out_res->n_marks = sc.out_marks.size() / 2;
    out_res->status  = ok ? 0 : -1;
}

void strata_bpe_clear_caches(void* handle) {
    if (handle) {
        auto* tok = static_cast<StrataBPE*>(handle);
        tok->uid.store(g_next_tok_uid.fetch_add(1, std::memory_order_relaxed), std::memory_order_relaxed);
    }
}

size_t strata_ids_to_csv(const int32_t* ids, size_t n, char* out, size_t out_cap) {
    if (n == 0 || !ids || !out) return 0;
    char* p = out;
    char* const end = out + out_cap;
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) {
            if (p >= end) return 0;
            *p++ = ',';
        }
        auto [ptr, ec] = std::to_chars(p, end, ids[i]);
        if (ec != std::errc{}) return 0;
        p = ptr;
    }
    return static_cast<size_t>(p - out);
}

} // extern "C"

