#ifndef STRATA_D4Q4_QWEN4_NGRAM_H
#define STRATA_D4Q4_QWEN4_NGRAM_H

/*
 * Pure C11 zero-dependency, zero-allocation runtime bridge (Q4D4 v2, DSE1-native):
 * Converts Qwen4 token IDs -> DeepSeek-V4.1 (DSV41) compressed `ctok` IDs and
 * exact `DSE1` (engram.bin / ds4_model.cu:7844-7856) multi-layer, multi-head
 * Engram row IDs [nl, (ngram - 1) * heads].
 *
 * Optimizations:
 *  - Zero hardware `idiv` in hot path via precomputed 64-bit Barrett reciprocals
 *    (MSVC `__umulh` / GCC-Clang `__uint128_t`), 100% bit-exact C signed `%`.
 *  - O(1) 256-entry root-byte trie dispatch + hybrid linear/binary edge search.
 *  - O(1) boundary-safe fast path + incremental prefix-diff sliding window.
 *  - Pure C11 (`cl /TC /std:c11`, `gcc -std=c11 -pedantic`), also `extern "C"` safe.
 */

#if defined(_MSC_VER) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#if defined(__cplusplus)
#  if defined(_MSC_VER)
#    define D4Q4_RESTRICT __restrict
#  elif defined(__GNUC__) || defined(__clang__)
#    define D4Q4_RESTRICT __restrict__
#  else
#    define D4Q4_RESTRICT
#  endif
#else
#  define D4Q4_RESTRICT restrict
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define D4Q4_MAGIC_0 'Q'
#define D4Q4_MAGIC_1 '4'
#define D4Q4_MAGIC_2 'D'
#define D4Q4_MAGIC_3 '4'
#define D4Q4_VERSION 2u

#define D4Q4_FLAG_IS_SPECIAL          (1u << 0)
#define D4Q4_FLAG_BOUNDARY_SAFE_LEFT  (1u << 1)
#define D4Q4_FLAG_BOUNDARY_SAFE_RIGHT (1u << 2)
#define D4Q4_FLAG_RAW_UTF8_FRAGMENT   (1u << 3)
#define D4Q4_FAST_COUNT_FALLBACK      0xFFu

#define D4Q4_MAX_LAYERS 4u
#define D4Q4_MAX_COLS   32u
#define D4Q4_MAX_NGRAM  8u
#define D4Q4_MAX_WINDOW 64u
#define D4Q4_MAX_HIST   256u

#if defined(_MSC_VER)
#pragma pack(push, 1)
#define D4Q4_PACKED
#else
#define D4Q4_PACKED __attribute__((packed))
#endif

typedef struct D4Q4_PACKED {
    uint32_t utf8_offset;
    uint16_t utf8_len;
    uint8_t  fast_count;
    uint8_t  flags;
    int32_t  fast_ctoks[4];
} d4q4_qwen4_entry_t;

typedef struct D4Q4_PACKED {
    uint32_t edge_start;
    uint16_t edge_count;
    uint16_t reserved;
    int32_t  ctok_id;
} d4q4_trie_node_t;

typedef struct D4Q4_PACKED {
    uint8_t  byte_val;
    uint8_t  pad[3];
    uint32_t next_node;
} d4q4_trie_edge_t;

#if defined(_MSC_VER)
#pragma pack(pop)
#endif

typedef char d4q4_assert_entry_sz[(sizeof(d4q4_qwen4_entry_t) == 24) ? 1 : -1];
typedef char d4q4_assert_node_sz[(sizeof(d4q4_trie_node_t) == 12) ? 1 : -1];
typedef char d4q4_assert_edge_sz[(sizeof(d4q4_trie_edge_t) == 8) ? 1 : -1];

typedef struct {
    int32_t  ctok;
    uint32_t nl;
    uint32_t cols;
    int64_t  row_ids[D4Q4_MAX_LAYERS][D4Q4_MAX_COLS];
} d4q4_dse1_lookup_t;

typedef struct {
    int32_t            emitted_ctoks[32];
    uint32_t           emitted_count;
    d4q4_dse1_lookup_t lookups[8];
    uint32_t           lookup_count;
    bool               used_fast_path;
} d4q4_step_out_t;

typedef struct {
    uint32_t qwen4_vocab_size;
    uint32_t ds4_vocab_size;
    uint32_t nl;
    uint32_t ngram;
    uint32_t heads;
    uint32_t hd;
    int32_t  pad;
    uint32_t cols;

    int64_t*            multipliers;   /* [nl * ngram] */
    int64_t*            primes;        /* [nl * cols] */
    uint64_t*           prime_recips;  /* [nl * cols] */
    int64_t*            offsets;       /* [nl * cols] */
    d4q4_qwen4_entry_t* qwen4_entries; /* [qwen4_vocab_size] */
    uint8_t*            utf8_blob;
    uint32_t            utf8_blob_len;
    d4q4_trie_node_t*   trie_nodes;
    uint32_t            trie_node_count;
    d4q4_trie_edge_t*   trie_edges;
    uint32_t            trie_edge_count;
    int32_t             root_next[256];
} d4q4_map_t;

typedef struct {
    const d4q4_map_t* map;
    uint8_t  byte_win[D4Q4_MAX_WINDOW];
    uint32_t win_tok_end_bytes[64];
    size_t   byte_len;
    size_t   window_emitted_tokens;
    int32_t  ctok_hist[D4Q4_MAX_HIST];
    size_t   hist_len;
    bool     prev_right_safe;
    uint64_t fast_path_hits;
    uint64_t reseg_hits;
} d4q4_stream_t;

static inline int64_t d4q4_wrap_mul_i64(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a * (uint64_t)b);
}

static inline uint64_t d4q4_barrett_recip_u64(uint64_t p) {
    if (p <= 1ULL) return 0ULL;
    return ((0ULL - p) / p) + 1ULL;
}

static inline uint64_t d4q4_mulhi_u64(uint64_t a, uint64_t b) {
#if defined(_MSC_VER) && defined(_M_X64)
    return __umulh(a, b);
#elif defined(__SIZEOF_INT128__)
    __extension__ unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    return (uint64_t)(prod >> 64);
#else
    uint64_t a_lo = (uint32_t)a, a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b, b_hi = b >> 32;
    uint64_t p0 = a_lo * b_lo, p1 = a_lo * b_hi, p2 = a_hi * b_lo, p3 = a_hi * b_hi;
    uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    return p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
#endif
}

static inline int64_t d4q4_fast_mod_i64(int64_t a, uint64_t p, uint64_t recip) {
    if (p <= 1ULL) return 0;
    const bool neg = (a < 0);
    const uint64_t mag = neg ? (0ULL - (uint64_t)a) : (uint64_t)a;
    const uint64_t q = d4q4_mulhi_u64(mag, recip);
    uint64_t r = mag - q * p;
    while (r >= p) r -= p;
    return neg ? (int64_t)(0ULL - r) : (int64_t)r;
}

static inline void d4q4_map_free(d4q4_map_t* m) {
    if (!m) return;
    free(m->multipliers);
    free(m->primes);
    free(m->prime_recips);
    free(m->offsets);
    free(m->qwen4_entries);
    free(m->utf8_blob);
    free(m->trie_nodes);
    free(m->trie_edges);
    memset(m, 0, sizeof(*m));
}

static inline void d4q4_map_init_tables(d4q4_map_t* m) {
    for (uint32_t i = 0; i < 256u; ++i) m->root_next[i] = -1;
    if (m->trie_node_count > 0 && m->trie_nodes) {
        const d4q4_trie_node_t* root = &m->trie_nodes[0];
        for (uint32_t i = 0; i < root->edge_count; ++i) {
            const d4q4_trie_edge_t* ed = &m->trie_edges[root->edge_start + i];
            m->root_next[ed->byte_val] = (int32_t)ed->next_node;
        }
    }
}

static inline int d4q4_map_load(const char* path, d4q4_map_t* m) {
    if (!path || !m) return -1;
    memset(m, 0, sizeof(*m));
    FILE* fp = fopen(path, "rb");
    if (!fp) return -1;

    uint8_t magic[4];
    uint32_t ver = 0;
    if (fread(magic, 1, 4, fp) != 4 ||
        magic[0] != D4Q4_MAGIC_0 || magic[1] != D4Q4_MAGIC_1 ||
        magic[2] != D4Q4_MAGIC_2 || magic[3] != D4Q4_MAGIC_3 ||
        fread(&ver, 4, 1, fp) != 1 || ver != D4Q4_VERSION) {
        fclose(fp);
        return -2;
    }

    if (fread(&m->qwen4_vocab_size, 4, 1, fp) != 1 ||
        fread(&m->ds4_vocab_size, 4, 1, fp) != 1 ||
        fread(&m->nl, 4, 1, fp) != 1 ||
        fread(&m->ngram, 4, 1, fp) != 1 ||
        fread(&m->heads, 4, 1, fp) != 1 ||
        fread(&m->hd, 4, 1, fp) != 1 ||
        fread(&m->pad, 4, 1, fp) != 1) {
        fclose(fp);
        return -3;
    }

    if (m->nl == 0 || m->nl > D4Q4_MAX_LAYERS ||
        m->ngram < 2 || m->ngram > D4Q4_MAX_NGRAM || m->heads == 0) {
        fclose(fp);
        return -4;
    }
    m->cols = (m->ngram - 1u) * m->heads;
    if (m->cols == 0 || m->cols > D4Q4_MAX_COLS) {
        fclose(fp);
        return -4;
    }

    const size_t n_mult = (size_t)m->nl * m->ngram;
    const size_t n_cols = (size_t)m->nl * m->cols;
    m->multipliers  = (int64_t*)malloc(n_mult * sizeof(int64_t));
    m->primes       = (int64_t*)malloc(n_cols * sizeof(int64_t));
    m->prime_recips = (uint64_t*)malloc(n_cols * sizeof(uint64_t));
    m->offsets      = (int64_t*)malloc(n_cols * sizeof(int64_t));
    m->qwen4_entries = (d4q4_qwen4_entry_t*)malloc((size_t)(m->qwen4_vocab_size ? m->qwen4_vocab_size : 1u) * sizeof(d4q4_qwen4_entry_t));
    if (!m->multipliers || !m->primes || !m->prime_recips || !m->offsets || !m->qwen4_entries) {
        fclose(fp);
        d4q4_map_free(m);
        return -5;
    }

    if (fread(m->multipliers, sizeof(int64_t), n_mult, fp) != n_mult ||
        fread(m->primes, sizeof(int64_t), n_cols, fp) != n_cols ||
        fread(m->offsets, sizeof(int64_t), n_cols, fp) != n_cols) {
        fclose(fp);
        d4q4_map_free(m);
        return -6;
    }
    for (size_t i = 0; i < n_cols; ++i) {
        if (m->primes[i] <= 0) {
            fclose(fp);
            d4q4_map_free(m);
            return -7;
        }
        m->prime_recips[i] = d4q4_barrett_recip_u64((uint64_t)m->primes[i]);
    }

    if (m->qwen4_vocab_size > 0 &&
        fread(m->qwen4_entries, sizeof(d4q4_qwen4_entry_t), m->qwen4_vocab_size, fp) != m->qwen4_vocab_size) {
        fclose(fp);
        d4q4_map_free(m);
        return -8;
    }

    if (fread(&m->utf8_blob_len, 4, 1, fp) != 1) {
        fclose(fp);
        d4q4_map_free(m);
        return -9;
    }
    m->utf8_blob = (uint8_t*)malloc(m->utf8_blob_len ? m->utf8_blob_len : 1u);
    if (!m->utf8_blob || (m->utf8_blob_len > 0 && fread(m->utf8_blob, 1, m->utf8_blob_len, fp) != m->utf8_blob_len)) {
        fclose(fp);
        d4q4_map_free(m);
        return -10;
    }

    if (fread(&m->trie_node_count, 4, 1, fp) != 1) {
        fclose(fp);
        d4q4_map_free(m);
        return -11;
    }
    m->trie_nodes = (d4q4_trie_node_t*)malloc((size_t)(m->trie_node_count ? m->trie_node_count : 1u) * sizeof(d4q4_trie_node_t));
    if (!m->trie_nodes || (m->trie_node_count > 0 &&
        fread(m->trie_nodes, sizeof(d4q4_trie_node_t), m->trie_node_count, fp) != m->trie_node_count)) {
        fclose(fp);
        d4q4_map_free(m);
        return -12;
    }

    if (fread(&m->trie_edge_count, 4, 1, fp) != 1) {
        fclose(fp);
        d4q4_map_free(m);
        return -13;
    }
    m->trie_edges = (d4q4_trie_edge_t*)malloc((size_t)(m->trie_edge_count ? m->trie_edge_count : 1u) * sizeof(d4q4_trie_edge_t));
    if (!m->trie_edges || (m->trie_edge_count > 0 &&
        fread(m->trie_edges, sizeof(d4q4_trie_edge_t), m->trie_edge_count, fp) != m->trie_edge_count)) {
        fclose(fp);
        d4q4_map_free(m);
        return -14;
    }
    fclose(fp);

    /* Fail-closed structural bounds validation */
    for (uint32_t i = 0; i < m->qwen4_vocab_size; ++i) {
        if ((uint64_t)m->qwen4_entries[i].utf8_offset + (uint64_t)m->qwen4_entries[i].utf8_len > m->utf8_blob_len) {
            d4q4_map_free(m);
            return -15;
        }
    }
    for (uint32_t i = 0; i < m->trie_node_count; ++i) {
        if ((uint64_t)m->trie_nodes[i].edge_start + (uint64_t)m->trie_nodes[i].edge_count > m->trie_edge_count) {
            d4q4_map_free(m);
            return -16;
        }
    }
    for (uint32_t i = 0; i < m->trie_edge_count; ++i) {
        if (m->trie_edges[i].next_node >= m->trie_node_count) {
            d4q4_map_free(m);
            return -17;
        }
    }

    d4q4_map_init_tables(m);
    return 0;
}

static inline int d4q4_map_load_mem(const uint8_t* buf, size_t len, d4q4_map_t* m) {
    if (!buf || !m || len < 36u) return -1;
    memset(m, 0, sizeof(*m));
    size_t pos = 0;
    #define D4Q4_MREAD(dst, nbytes) do { \
        if (pos + (nbytes) > len) { d4q4_map_free(m); return -2; } \
        if ((nbytes) > 0) memcpy((dst), buf + pos, (nbytes)); \
        pos += (nbytes); \
    } while (0)

    uint8_t magic[4];
    uint32_t ver = 0;
    D4Q4_MREAD(magic, 4u);
    D4Q4_MREAD(&ver, 4u);
    if (magic[0] != D4Q4_MAGIC_0 || magic[1] != D4Q4_MAGIC_1 ||
        magic[2] != D4Q4_MAGIC_2 || magic[3] != D4Q4_MAGIC_3 || ver != D4Q4_VERSION) {
        return -2;
    }
    D4Q4_MREAD(&m->qwen4_vocab_size, 4u);
    D4Q4_MREAD(&m->ds4_vocab_size, 4u);
    D4Q4_MREAD(&m->nl, 4u);
    D4Q4_MREAD(&m->ngram, 4u);
    D4Q4_MREAD(&m->heads, 4u);
    D4Q4_MREAD(&m->hd, 4u);
    D4Q4_MREAD(&m->pad, 4u);

    if (m->nl == 0 || m->nl > D4Q4_MAX_LAYERS || m->ngram < 2 || m->ngram > D4Q4_MAX_NGRAM || m->heads == 0) {
        return -4;
    }
    m->cols = (m->ngram - 1u) * m->heads;
    if (m->cols == 0 || m->cols > D4Q4_MAX_COLS) return -4;

    const size_t n_mult = (size_t)m->nl * m->ngram;
    const size_t n_cols = (size_t)m->nl * m->cols;
    m->multipliers  = (int64_t*)malloc(n_mult * sizeof(int64_t));
    m->primes       = (int64_t*)malloc(n_cols * sizeof(int64_t));
    m->prime_recips = (uint64_t*)malloc(n_cols * sizeof(uint64_t));
    m->offsets      = (int64_t*)malloc(n_cols * sizeof(int64_t));
    m->qwen4_entries = (d4q4_qwen4_entry_t*)malloc((size_t)(m->qwen4_vocab_size ? m->qwen4_vocab_size : 1u) * sizeof(d4q4_qwen4_entry_t));
    if (!m->multipliers || !m->primes || !m->prime_recips || !m->offsets || !m->qwen4_entries) {
        d4q4_map_free(m);
        return -5;
    }
    D4Q4_MREAD(m->multipliers, n_mult * sizeof(int64_t));
    D4Q4_MREAD(m->primes, n_cols * sizeof(int64_t));
    D4Q4_MREAD(m->offsets, n_cols * sizeof(int64_t));
    for (size_t i = 0; i < n_cols; ++i) {
        if (m->primes[i] <= 0) { d4q4_map_free(m); return -7; }
        m->prime_recips[i] = d4q4_barrett_recip_u64((uint64_t)m->primes[i]);
    }
    if (m->qwen4_vocab_size > 0) {
        D4Q4_MREAD(m->qwen4_entries, (size_t)m->qwen4_vocab_size * sizeof(d4q4_qwen4_entry_t));
    }
    D4Q4_MREAD(&m->utf8_blob_len, 4u);
    m->utf8_blob = (uint8_t*)malloc(m->utf8_blob_len ? m->utf8_blob_len : 1u);
    if (!m->utf8_blob) { d4q4_map_free(m); return -10; }
    if (m->utf8_blob_len > 0) D4Q4_MREAD(m->utf8_blob, m->utf8_blob_len);

    D4Q4_MREAD(&m->trie_node_count, 4u);
    m->trie_nodes = (d4q4_trie_node_t*)malloc((size_t)(m->trie_node_count ? m->trie_node_count : 1u) * sizeof(d4q4_trie_node_t));
    if (!m->trie_nodes) { d4q4_map_free(m); return -12; }
    if (m->trie_node_count > 0) D4Q4_MREAD(m->trie_nodes, (size_t)m->trie_node_count * sizeof(d4q4_trie_node_t));

    D4Q4_MREAD(&m->trie_edge_count, 4u);
    m->trie_edges = (d4q4_trie_edge_t*)malloc((size_t)(m->trie_edge_count ? m->trie_edge_count : 1u) * sizeof(d4q4_trie_edge_t));
    if (!m->trie_edges) { d4q4_map_free(m); return -14; }
    if (m->trie_edge_count > 0) D4Q4_MREAD(m->trie_edges, (size_t)m->trie_edge_count * sizeof(d4q4_trie_edge_t));
    #undef D4Q4_MREAD

    for (uint32_t i = 0; i < m->qwen4_vocab_size; ++i) {
        if ((uint64_t)m->qwen4_entries[i].utf8_offset + (uint64_t)m->qwen4_entries[i].utf8_len > m->utf8_blob_len) {
            d4q4_map_free(m);
            return -15;
        }
    }
    for (uint32_t i = 0; i < m->trie_node_count; ++i) {
        if ((uint64_t)m->trie_nodes[i].edge_start + (uint64_t)m->trie_nodes[i].edge_count > m->trie_edge_count) {
            d4q4_map_free(m);
            return -16;
        }
    }
    for (uint32_t i = 0; i < m->trie_edge_count; ++i) {
        if (m->trie_edges[i].next_node >= m->trie_node_count) {
            d4q4_map_free(m);
            return -17;
        }
    }
    d4q4_map_init_tables(m);
    return 0;
}

static inline int32_t d4q4_trie_longest_match(
    const d4q4_map_t* D4Q4_RESTRICT m,
    const uint8_t* D4Q4_RESTRICT data,
    size_t len,
    size_t pos,
    uint32_t* D4Q4_RESTRICT out_mlen
) {
    *out_mlen = 0;
    if (m->trie_node_count == 0 || pos >= len) return -1;
    const int32_t first = m->root_next[data[pos]];
    if (first < 0) return -1;

    uint32_t node = (uint32_t)first;
    size_t cur = pos + 1;
    int32_t best_id = m->trie_nodes[node].ctok_id;
    uint32_t best_len = (best_id >= 0) ? 1u : 0u;

    while (cur < len) {
        const uint8_t b = data[cur];
        const d4q4_trie_node_t nd = m->trie_nodes[node];
        const uint32_t cnt = nd.edge_count;
        if (cnt == 0) break;
        const d4q4_trie_edge_t* base = m->trie_edges + nd.edge_start;
        int64_t nxt = -1;
        if (cnt <= 8u) {
            for (uint32_t i = 0; i < cnt; ++i) {
                if (base[i].byte_val == b) { nxt = (int64_t)base[i].next_node; break; }
                if (base[i].byte_val > b) break;
            }
        } else {
            int64_t lo = 0, hi = (int64_t)cnt - 1;
            while (lo <= hi) {
                const int64_t mid = (lo + hi) >> 1;
                const uint8_t eb = base[mid].byte_val;
                if (eb == b) { nxt = (int64_t)base[mid].next_node; break; }
                if (eb < b) lo = mid + 1; else hi = mid - 1;
            }
        }
        if (nxt < 0) break;
        node = (uint32_t)nxt;
        ++cur;
        if (m->trie_nodes[node].ctok_id >= 0) {
            best_id = m->trie_nodes[node].ctok_id;
            best_len = (uint32_t)(cur - pos);
        }
    }
    *out_mlen = best_len;
    return best_id;
}

/* Zero-idiv Barrett fast-mod DSE1 hash: 100% bit-identical to ds4_model.cu:7844-7856 */
static inline void d4q4_hash_dse1_at(
    const d4q4_map_t* D4Q4_RESTRICT m,
    const int32_t* D4Q4_RESTRICT ctoks,
    size_t count,
    size_t pos,
    d4q4_dse1_lookup_t* D4Q4_RESTRICT out
) {
    if (!out) return;
    if (!m || m->nl == 0 || m->nl > D4Q4_MAX_LAYERS || m->cols == 0 || m->cols > D4Q4_MAX_COLS ||
        m->ngram < 2u || m->ngram > D4Q4_MAX_NGRAM || !m->multipliers || !m->primes ||
        !m->prime_recips || !m->offsets) {
        out->ctok = -1;
        out->nl = 0;
        out->cols = 0;
        return;
    }
    out->nl = m->nl;
    out->cols = m->cols;
    if (!ctoks || pos >= count || ctoks[pos] < 0) {
        out->ctok = (!ctoks || pos >= count) ? -1 : ctoks[pos];
        for (uint32_t l = 0; l < m->nl; ++l)
            for (uint32_t c = 0; c < m->cols; ++c) out->row_ids[l][c] = -1;
        return;
    }
    out->ctok = ctoks[pos];

    const uint32_t ngram = m->ngram;
    const uint32_t heads = m->heads;
    const uint32_t cols = m->cols;
    const int64_t pad_val = (int64_t)m->pad;

    for (uint32_t l = 0; l < m->nl; ++l) {
        const int64_t* D4Q4_RESTRICT mult = m->multipliers + (size_t)l * ngram;
        const int64_t* D4Q4_RESTRICT prm  = m->primes      + (size_t)l * cols;
        const uint64_t* D4Q4_RESTRICT rcp = m->prime_recips + (size_t)l * cols;
        const int64_t* D4Q4_RESTRICT off  = m->offsets     + (size_t)l * cols;
        int64_t prod[D4Q4_MAX_NGRAM];
        bool blocked = false;
        for (uint32_t s = 0; s < ngram; ++s) {
            blocked = blocked || (pos < (size_t)s) || (ctoks[pos - s] < 0);
            const int64_t tk = blocked ? pad_val : (int64_t)ctoks[pos - s];
            prod[s] = d4q4_wrap_mul_i64(tk, mult[s]);
        }
        int64_t rolling = prod[0];
        for (uint32_t n = 1; n < ngram; ++n) {
            rolling ^= prod[n];
            const uint32_t base_c = (n - 1u) * heads;
            for (uint32_t h = 0; h < heads; ++h) {
                const uint32_t c = base_c + h;
                out->row_ids[l][c] = d4q4_fast_mod_i64(rolling, (uint64_t)prm[c], rcp[c]) + off[c];
            }
        }
    }
}

static inline void d4q4_stream_init(d4q4_stream_t* s, const d4q4_map_t* map) {
    memset(s, 0, sizeof(*s));
    s->map = map;
    s->prev_right_safe = true;
}

static inline void d4q4_stream_reset_boundary(d4q4_stream_t* s) {
    s->byte_len = 0;
    s->window_emitted_tokens = 0;
    s->prev_right_safe = true;
}

static inline void d4q4_stream_seed_window(d4q4_stream_t* s, uint32_t offset, uint16_t len, uint8_t emitted_cnt) {
    const size_t copy_len = (len <= D4Q4_MAX_WINDOW) ? (size_t)len : D4Q4_MAX_WINDOW;
    memcpy(s->byte_win, s->map->utf8_blob + offset + (len - copy_len), copy_len);
    s->byte_len = copy_len;
    s->window_emitted_tokens = emitted_cnt;
    for (size_t i = 0; i < emitted_cnt && i < 64u; ++i) {
        s->win_tok_end_bytes[i] = (uint32_t)copy_len;
    }
}

static inline void d4q4_stream_commit_prefix(d4q4_stream_t* s, size_t min_bytes_to_free) {
    size_t commit_tokens = 0, cut_byte = 0;
    for (size_t i = 0; i < s->window_emitted_tokens && i < 64u; ++i) {
        commit_tokens = i + 1;
        cut_byte = s->win_tok_end_bytes[i];
        if (cut_byte >= min_bytes_to_free) break;
    }
    if (cut_byte == 0 || cut_byte >= s->byte_len) {
        s->byte_len = 0;
        s->window_emitted_tokens = 0;
        return;
    }
    memmove(s->byte_win, s->byte_win + cut_byte, s->byte_len - cut_byte);
    s->byte_len -= cut_byte;
    s->window_emitted_tokens -= commit_tokens;
    for (size_t i = 0; i < s->window_emitted_tokens && (i + commit_tokens) < 64u; ++i) {
        s->win_tok_end_bytes[i] = s->win_tok_end_bytes[i + commit_tokens] - (uint32_t)cut_byte;
    }
}

static inline void d4q4_stream_append_ctok(d4q4_stream_t* D4Q4_RESTRICT s, int32_t ctok, d4q4_step_out_t* D4Q4_RESTRICT out) {
    if (s->hist_len == D4Q4_MAX_HIST) {
        memmove(s->ctok_hist, s->ctok_hist + 1, (D4Q4_MAX_HIST - 1u) * sizeof(int32_t));
        --s->hist_len;
    }
    s->ctok_hist[s->hist_len++] = ctok;
    if (out->emitted_count < 32u) out->emitted_ctoks[out->emitted_count++] = ctok;
    if (out->lookup_count < 8u) {
        d4q4_hash_dse1_at(s->map, s->ctok_hist, s->hist_len, s->hist_len - 1u, &out->lookups[out->lookup_count++]);
    }
}

static inline void d4q4_stream_push(d4q4_stream_t* D4Q4_RESTRICT s, int32_t qwen4_tid, d4q4_step_out_t* D4Q4_RESTRICT out) {
    if (!out) return;
    out->emitted_count = 0;
    out->lookup_count = 0;
    out->used_fast_path = false;
    if (!s || !s->map) return;

    const d4q4_map_t* m = s->map;
    if (qwen4_tid < 0 || (uint32_t)qwen4_tid >= m->qwen4_vocab_size) {
        d4q4_stream_reset_boundary(s);
        return;
    }
    const d4q4_qwen4_entry_t e = m->qwen4_entries[(uint32_t)qwen4_tid];
    if ((e.flags & D4Q4_FLAG_IS_SPECIAL) != 0 || e.utf8_len == 0) {
        d4q4_stream_reset_boundary(s);
        return;
    }

    const bool curr_left_safe  = (e.flags & D4Q4_FLAG_BOUNDARY_SAFE_LEFT) != 0;
    const bool curr_right_safe = (e.flags & D4Q4_FLAG_BOUNDARY_SAFE_RIGHT) != 0;
    const bool is_raw_frag     = (e.flags & D4Q4_FLAG_RAW_UTF8_FRAGMENT) != 0;
    const bool boundary_safe   = (s->prev_right_safe || curr_left_safe) && !is_raw_frag;

    if (boundary_safe && e.fast_count != D4Q4_FAST_COUNT_FALLBACK && e.fast_count >= 1u && e.fast_count <= 4u) {
        ++s->fast_path_hits;
        out->used_fast_path = true;
        s->byte_len = 0;
        s->window_emitted_tokens = 0;
        for (uint8_t i = 0; i < e.fast_count; ++i) {
            d4q4_stream_append_ctok(s, e.fast_ctoks[i], out);
        }
        if (!curr_right_safe) {
            d4q4_stream_seed_window(s, e.utf8_offset, e.utf8_len, e.fast_count);
        }
        s->prev_right_safe = curr_right_safe;
        return;
    }

    ++s->reseg_hits;
    const uint8_t* piece_ptr = m->utf8_blob + e.utf8_offset;
    const size_t piece_len = e.utf8_len;
    if (s->byte_len + piece_len > D4Q4_MAX_WINDOW) {
        d4q4_stream_commit_prefix(s, s->byte_len + piece_len - D4Q4_MAX_WINDOW);
    }

    const size_t copy_len = (piece_len <= D4Q4_MAX_WINDOW) ? piece_len : D4Q4_MAX_WINDOW;
    if (s->byte_len + copy_len > D4Q4_MAX_WINDOW) {
        s->byte_len = 0;
        s->window_emitted_tokens = 0;
    }
    memcpy(s->byte_win + s->byte_len, piece_ptr + (piece_len - copy_len), copy_len);
    s->byte_len += copy_len;

    int32_t seg[64];
    uint32_t seg_end_byte[64];
    size_t seg_len = 0;
    size_t pos = 0;
    while (pos < s->byte_len && seg_len < 64u) {
        uint32_t mlen = 0;
        const int32_t cid = d4q4_trie_longest_match(m, s->byte_win, s->byte_len, pos, &mlen);
        if (cid >= 0 && mlen > 0) {
            seg[seg_len] = cid;
            pos += mlen;
            seg_end_byte[seg_len] = (uint32_t)pos;
            ++seg_len;
        } else {
            ++pos;
        }
    }

    const size_t old_cnt = (s->window_emitted_tokens <= s->hist_len) ? s->window_emitted_tokens : s->hist_len;
    const size_t win_base = s->hist_len - old_cnt;
    size_t common = 0;
    while (common < old_cnt && common < seg_len && s->ctok_hist[win_base + common] == seg[common]) {
        ++common;
    }
    s->hist_len = win_base + common;
    for (size_t i = 0; i < seg_len && i < 64u; ++i) {
        s->win_tok_end_bytes[i] = seg_end_byte[i];
    }
    for (size_t i = common; i < seg_len; ++i) {
        d4q4_stream_append_ctok(s, seg[i], out);
    }
    if (curr_right_safe) {
        s->byte_len = 0;
        s->window_emitted_tokens = 0;
    } else {
        s->window_emitted_tokens = seg_len;
    }
    s->prev_right_safe = curr_right_safe;
}

#ifdef __cplusplus
}
#endif

#endif /* STRATA_D4Q4_QWEN4_NGRAM_H */
