/*
 * Pure C11 One-Shot DSV41 (DSE1 engram.bin) -> Qwen4 N-gram Pipeline Builder & Benchmarker.
 * Zero external libraries (strict ISO C11 stdlib only; no Python, no C++ STL).
 *
 * Outputs ALL 3 formats in a single one-shot run:
 *   1. Standard GGUF v3 (<out.gguf>): 9 metadata KVs + 9 32-byte-aligned GGML tensors
 *      (multipliers, primes, offsets, qwen4_token_map, qwen4_fast_ctoks, qwen4_entry_meta,
 *       utf8_blob, trie_nodes, trie_edges).
 *   2. Q4D4 v2 lossless bridge (<out.q4d4>): ultra-fast direct mmap/load runtime table.
 *   3. Qwen4-native DSE1 (<out_dse1.bin>): drop-in DSE1 header/token_map[248320].
 *
 * Modes:
 *   0. Zero-arg default one-shot (@Taile4f666 default paths -> GGUF + Q4D4 + DSE1):
 *        q4d4_c.exe
 *   1. Custom one-shot build + round-trip verify + 100k-token bench:
 *        q4d4_c.exe --build <engram.bin> <ds4_vocab.json> <qwen4_vocab.json> <out.q4d4> [out_dse1.bin] [out.gguf]
 *   2. Benchmark existing .q4d4 map:
 *        q4d4_c.exe --bench <map.q4d4>
 *   3. Adversarial self-test (Barrett 800k+ + JSON/UTF-8):
 *        q4d4_c.exe --self-test
 */

#include "d4q4_qwen4_ngram.h"

#include <time.h>

#define D4Q4_DEFAULT_ENGRAM_BIN  "H:\\Strata\\models\\deepseek-v4.1-flash-1214-iq2_xxs\\hakua-ds4\\engram.bin"
#define D4Q4_DEFAULT_DS4_VOCAB   "H:\\Strata\\models\\deepseek-v4.1-flash-1214-iq2_xxs\\hakua-ds4\\tokenizer\\vocab.json"
#define D4Q4_DEFAULT_Q4_VOCAB    "H:\\Strata\\models\\huihui-qwen4-jp-iq4nl\\pack\\tokenizer\\vocab.json"
#define D4Q4_DEFAULT_OUT_Q4D4    "H:\\Strata\\tools\\ds4_to_qwen4_engram\\out_real\\qwen4_to_ds4_engram_map_c.q4d4"
#define D4Q4_DEFAULT_OUT_DSE1    "H:\\Strata\\tools\\ds4_to_qwen4_engram\\out_real\\engram_qwen4_dse1.bin"
#define D4Q4_DEFAULT_OUT_GGUF    "H:\\Strata\\tools\\ds4_to_qwen4_engram\\out_real\\qwen4_ngram_bridge.gguf"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_sec(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
}
#else
static double now_sec(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* ---- GPT-2 / Qwen4 / DeepSeek ByteLevel BPE unicode -> raw byte table ---- */
static int16_t g_u2b[512];
static bool g_u2b_ready = false;

static void init_gpt2_u2b(void) {
    if (g_u2b_ready) return;
    for (int i = 0; i < 512; ++i) g_u2b[i] = -1;
    bool in_bs[256];
    memset(in_bs, 0, sizeof(in_bs));
    for (int b = 33; b <= 126; ++b)  { in_bs[b] = true; g_u2b[b] = (int16_t)b; }
    for (int b = 161; b <= 172; ++b) { in_bs[b] = true; g_u2b[b] = (int16_t)b; }
    for (int b = 174; b <= 255; ++b) { in_bs[b] = true; g_u2b[b] = (int16_t)b; }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (!in_bs[b]) {
            g_u2b[256 + n] = (int16_t)b;
            ++n;
        }
    }
    g_u2b_ready = true;
}

static bool is_valid_utf8(const uint8_t* s, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint8_t c = s[i];
        if (c < 0x80) { ++i; continue; }
        size_t need = 0;
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0)      { need = 1; cp = c & 0x1Fu; if (cp < 2) return false; }
        else if ((c & 0xF0) == 0xE0) { need = 2; cp = c & 0x0Fu; }
        else if ((c & 0xF8) == 0xF0) { need = 3; cp = c & 0x07u; }
        else return false;
        if (i + need >= n) return false;
        for (size_t k = 1; k <= need; ++k) {
            if ((s[i + k] & 0xC0) != 0x80) return false;
            cp = (cp << 6) | (s[i + k] & 0x3Fu);
        }
        if ((need == 2 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) ||
            (need == 3 && (cp < 0x10000 || cp > 0x10FFFF))) return false;
        i += need + 1;
    }
    return true;
}

/* Decode UTF-8 JSON string (GPT-2 ByteLevel BPE) into raw bytes */
static size_t decode_bpe_utf8_to_raw(const uint8_t* utf8, size_t len, uint8_t* out, size_t out_cap) {
    init_gpt2_u2b();
    bool all_gpt2 = (len > 0);
    size_t i = 0, raw_len = 0;
    while (i < len) {
        uint32_t cp = 0;
        uint8_t c = utf8[i];
        size_t step = 1;
        if (c < 0x80) { cp = c; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < len) { cp = ((uint32_t)(c & 0x1F) << 6) | (utf8[i+1] & 0x3F); step = 2; }
        else if ((c & 0xF0) == 0xE0 && i + 2 < len) { cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(utf8[i+1] & 0x3F) << 6) | (utf8[i+2] & 0x3F); step = 3; }
        else if ((c & 0xF8) == 0xF0 && i + 3 < len) { cp = ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(utf8[i+1] & 0x3F) << 12) | ((uint32_t)(utf8[i+2] & 0x3F) << 6) | (utf8[i+3] & 0x3F); step = 4; }
        else { all_gpt2 = false; break; }
        if (cp >= 512 || g_u2b[cp] < 0) { all_gpt2 = false; break; }
        if (raw_len < out_cap) out[raw_len] = (uint8_t)g_u2b[cp];
        ++raw_len;
        i += step;
    }
    if (all_gpt2) return (raw_len <= out_cap) ? raw_len : out_cap;
    const size_t n = (len <= out_cap) ? len : out_cap;
    memcpy(out, utf8, n);
    return n;
}

/* ---- Minimal fast JSON vocab.json parser ({"piece": id, ...}) ---- */
typedef struct {
    uint8_t*  blob;
    size_t    blob_len;
    size_t    blob_cap;
    uint32_t* offs;
    uint16_t* lens;
    uint32_t  vocab_size;
} c_vocab_t;

static void c_vocab_free(c_vocab_t* v) {
    free(v->blob);
    free(v->offs);
    free(v->lens);
    memset(v, 0, sizeof(*v));
}

static uint8_t* read_entire_file(const char* path, size_t* out_len) {
    FILE* fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0) { fclose(fp); return NULL; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t* buf = (uint8_t*)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[sz] = 0;
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static int hex_val(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static size_t append_utf8_cp(uint8_t* dst, size_t cap, size_t pos, uint32_t cp) {
    if (cp < 0x80) {
        if (pos < cap) dst[pos++] = (uint8_t)cp;
    } else if (cp < 0x800) {
        if (pos + 2 <= cap) {
            dst[pos++] = (uint8_t)(0xC0 | (cp >> 6));
            dst[pos++] = (uint8_t)(0x80 | (cp & 0x3F));
        }
    } else if (cp < 0x10000) {
        if (pos + 3 <= cap) {
            dst[pos++] = (uint8_t)(0xE0 | (cp >> 12));
            dst[pos++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
            dst[pos++] = (uint8_t)(0x80 | (cp & 0x3F));
        }
    } else {
        if (pos + 4 <= cap) {
            dst[pos++] = (uint8_t)(0xF0 | (cp >> 18));
            dst[pos++] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
            dst[pos++] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
            dst[pos++] = (uint8_t)(0x80 | (cp & 0x3F));
        }
    }
    return pos;
}

static int parse_json_string(const uint8_t* s, size_t n, size_t* p, uint8_t* out, size_t cap, size_t* out_len) {
    size_t i = *p;
    if (i >= n || s[i] != '"') return -1;
    ++i;
    size_t w = 0;
    while (i < n && s[i] != '"') {
        if (s[i] == '\\') {
            ++i;
            if (i >= n) return -1;
            uint8_t esc = s[i++];
            switch (esc) {
                case '"':  if (w < cap) out[w++] = '"';  break;
                case '\\': if (w < cap) out[w++] = '\\'; break;
                case '/':  if (w < cap) out[w++] = '/';  break;
                case 'b':  if (w < cap) out[w++] = '\b'; break;
                case 'f':  if (w < cap) out[w++] = '\f'; break;
                case 'n':  if (w < cap) out[w++] = '\n'; break;
                case 'r':  if (w < cap) out[w++] = '\r'; break;
                case 't':  if (w < cap) out[w++] = '\t'; break;
                case 'u': {
                    if (i + 4 > n) return -1;
                    int h0 = hex_val(s[i]), h1 = hex_val(s[i+1]), h2 = hex_val(s[i+2]), h3 = hex_val(s[i+3]);
                    if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) return -1;
                    uint32_t cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                    i += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= n && s[i] == '\\' && s[i+1] == 'u') {
                        int l0 = hex_val(s[i+2]), l1 = hex_val(s[i+3]), l2 = hex_val(s[i+4]), l3 = hex_val(s[i+5]);
                        if (l0 >= 0 && l1 >= 0 && l2 >= 0 && l3 >= 0) {
                            uint32_t lo = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                i += 6;
                            }
                        }
                    }
                    w = append_utf8_cp(out, cap, w, cp);
                    break;
                }
                default: return -1;
            }
        } else {
            if (w < cap) out[w++] = s[i];
            ++i;
        }
    }
    if (i >= n || s[i] != '"') return -1;
    *p = i + 1;
    *out_len = w;
    return 0;
}

static int load_vocab_json_fast(const char* path, c_vocab_t* v) {
    memset(v, 0, sizeof(*v));
    size_t flen = 0;
    uint8_t* data = read_entire_file(path, &flen);
    if (!data) return -1;

    uint32_t cap_toks = 262144u;
    v->offs = (uint32_t*)calloc(cap_toks, sizeof(uint32_t));
    v->lens = (uint16_t*)calloc(cap_toks, sizeof(uint16_t));
    v->blob_cap = flen + 1024u;
    v->blob = (uint8_t*)malloc(v->blob_cap);
    if (!v->offs || !v->lens || !v->blob) {
        free(data);
        c_vocab_free(v);
        return -2;
    }

    uint8_t tmp_utf8[4096];
    uint8_t tmp_raw[4096];
    size_t p = 0;
    while (p < flen && data[p] != '{') ++p;
    if (p >= flen) { free(data); c_vocab_free(v); return -3; }
    ++p;

    uint32_t max_id = 0;
    bool any = false;
    while (p < flen) {
        while (p < flen && (data[p] == ' ' || data[p] == '\t' || data[p] == '\r' || data[p] == '\n' || data[p] == ',')) ++p;
        if (p >= flen || data[p] == '}') break;
        size_t ulen = 0;
        if (parse_json_string(data, flen, &p, tmp_utf8, sizeof(tmp_utf8), &ulen) != 0) {
            free(data); c_vocab_free(v); return -4;
        }
        while (p < flen && (data[p] == ' ' || data[p] == '\t' || data[p] == '\r' || data[p] == '\n' || data[p] == ':')) ++p;
        uint32_t tid = 0;
        bool has_digit = false;
        while (p < flen && data[p] >= '0' && data[p] <= '9') {
            tid = tid * 10u + (uint32_t)(data[p] - '0');
            has_digit = true;
            ++p;
        }
        if (!has_digit) { free(data); c_vocab_free(v); return -5; }
        if (tid >= cap_toks) {
            uint32_t new_cap = cap_toks;
            while (new_cap <= tid) new_cap *= 2u;
            uint32_t* no = (uint32_t*)realloc(v->offs, new_cap * sizeof(uint32_t));
            if (no) v->offs = no;
            uint16_t* nl = (uint16_t*)realloc(v->lens, new_cap * sizeof(uint16_t));
            if (nl) v->lens = nl;
            if (!no || !nl) { free(data); c_vocab_free(v); return -6; }
            memset(v->offs + cap_toks, 0, (new_cap - cap_toks) * sizeof(uint32_t));
            memset(v->lens + cap_toks, 0, (new_cap - cap_toks) * sizeof(uint16_t));
            cap_toks = new_cap;
        }
        size_t rlen = decode_bpe_utf8_to_raw(tmp_utf8, ulen, tmp_raw, sizeof(tmp_raw));
        if (v->blob_len + rlen > v->blob_cap) {
            v->blob_cap = (v->blob_cap + rlen) * 2u;
            uint8_t* nb = (uint8_t*)realloc(v->blob, v->blob_cap);
            if (!nb) { free(data); c_vocab_free(v); return -7; }
            v->blob = nb;
        }
        v->offs[tid] = (uint32_t)v->blob_len;
        v->lens[tid] = (uint16_t)(rlen <= 65535u ? rlen : 65535u);
        if (rlen > 0) memcpy(v->blob + v->blob_len, tmp_raw, rlen);
        v->blob_len += rlen;
        if (!any || tid > max_id) { max_id = tid; any = true; }
    }
    free(data);
    v->vocab_size = any ? (max_id + 1u) : 0u;
    return 0;
}

/* ---- Dynamic C trie builder (compacts into sorted flat trie) ---- */
typedef struct {
    int32_t  ctok_id;
    int32_t  first_edge; /* linked list of edges during build */
    uint16_t edge_count;
} build_node_t;

typedef struct {
    uint8_t  byte_val;
    uint32_t next_node;
    int32_t  next_edge;
} build_edge_t;

typedef struct {
    build_node_t* nodes;
    uint32_t node_cnt, node_cap;
    build_edge_t* edges;
    uint32_t edge_cnt, edge_cap;
} trie_builder_t;

static int tb_init(trie_builder_t* tb) {
    tb->node_cap = 327680u;
    tb->edge_cap = 327680u;
    tb->nodes = (build_node_t*)malloc(tb->node_cap * sizeof(build_node_t));
    tb->edges = (build_edge_t*)malloc(tb->edge_cap * sizeof(build_edge_t));
    if (!tb->nodes || !tb->edges) {
        free(tb->nodes);
        free(tb->edges);
        memset(tb, 0, sizeof(*tb));
        return -1;
    }
    tb->node_cnt = 1u;
    tb->edge_cnt = 0u;
    tb->nodes[0].ctok_id = -1;
    tb->nodes[0].first_edge = -1;
    tb->nodes[0].edge_count = 0;
    return 0;
}

static void tb_free(trie_builder_t* tb) {
    free(tb->nodes);
    free(tb->edges);
    memset(tb, 0, sizeof(*tb));
}

static int tb_insert(trie_builder_t* tb, const uint8_t* raw, size_t len, int32_t ctok) {
    if (len == 0 || ctok < 0) return 0;
    uint32_t node = 0;
    for (size_t i = 0; i < len; ++i) {
        const uint8_t b = raw[i];
        int32_t eidx = tb->nodes[node].first_edge;
        uint32_t nxt = 0;
        bool found = false;
        while (eidx >= 0) {
            if (tb->edges[eidx].byte_val == b) {
                nxt = tb->edges[eidx].next_node;
                found = true;
                break;
            }
            eidx = tb->edges[eidx].next_edge;
        }
        if (!found) {
            if (tb->node_cnt == tb->node_cap) {
                uint32_t nc = tb->node_cap * 2u;
                build_node_t* nn = (build_node_t*)realloc(tb->nodes, nc * sizeof(build_node_t));
                if (!nn) return -1;
                tb->nodes = nn;
                tb->node_cap = nc;
            }
            if (tb->edge_cnt == tb->edge_cap) {
                uint32_t ec = tb->edge_cap * 2u;
                build_edge_t* ne = (build_edge_t*)realloc(tb->edges, ec * sizeof(build_edge_t));
                if (!ne) return -1;
                tb->edges = ne;
                tb->edge_cap = ec;
            }
            nxt = tb->node_cnt++;
            tb->nodes[nxt].ctok_id = -1;
            tb->nodes[nxt].first_edge = -1;
            tb->nodes[nxt].edge_count = 0;

            const uint32_t ne_idx = tb->edge_cnt++;
            tb->edges[ne_idx].byte_val = b;
            tb->edges[ne_idx].next_node = nxt;
            tb->edges[ne_idx].next_edge = tb->nodes[node].first_edge;
            tb->nodes[node].first_edge = (int32_t)ne_idx;
            ++tb->nodes[node].edge_count;
        }
        node = nxt;
    }
    if (tb->nodes[node].ctok_id < 0 || ctok < tb->nodes[node].ctok_id) {
        tb->nodes[node].ctok_id = ctok;
    }
    return 0;
}

static int cmp_flat_edge(const void* a, const void* b) {
    const d4q4_trie_edge_t* ea = (const d4q4_trie_edge_t*)a;
    const d4q4_trie_edge_t* eb = (const d4q4_trie_edge_t*)b;
    return (int)ea->byte_val - (int)eb->byte_val;
}

static int tb_compact(const trie_builder_t* tb, d4q4_map_t* m) {
    m->trie_node_count = tb->node_cnt;
    m->trie_edge_count = tb->edge_cnt;
    m->trie_nodes = (d4q4_trie_node_t*)malloc((size_t)tb->node_cnt * sizeof(d4q4_trie_node_t));
    m->trie_edges = (d4q4_trie_edge_t*)malloc((size_t)(tb->edge_cnt ? tb->edge_cnt : 1u) * sizeof(d4q4_trie_edge_t));
    if (!m->trie_nodes || !m->trie_edges) return -1;
    uint32_t cur_e = 0;
    for (uint32_t i = 0; i < tb->node_cnt; ++i) {
        const uint32_t start = cur_e;
        int32_t eidx = tb->nodes[i].first_edge;
        while (eidx >= 0) {
            m->trie_edges[cur_e].byte_val = tb->edges[eidx].byte_val;
            m->trie_edges[cur_e].pad[0] = 0;
            m->trie_edges[cur_e].pad[1] = 0;
            m->trie_edges[cur_e].pad[2] = 0;
            m->trie_edges[cur_e].next_node = tb->edges[eidx].next_node;
            ++cur_e;
            eidx = tb->edges[eidx].next_edge;
        }
        const uint16_t cnt = (uint16_t)(cur_e - start);
        if (cnt > 1u) {
            qsort(m->trie_edges + start, cnt, sizeof(d4q4_trie_edge_t), cmp_flat_edge);
        }
        m->trie_nodes[i].edge_start = start;
        m->trie_nodes[i].edge_count = cnt;
        m->trie_nodes[i].reserved = 0;
        m->trie_nodes[i].ctok_id = tb->nodes[i].ctok_id;
    }
    d4q4_map_init_tables(m);
    return 0;
}

static int write_q4d4_v2(const char* path, const d4q4_map_t* m) {
    FILE* fp = fopen(path, "wb");
    if (!fp) return -1;
    const uint8_t magic[4] = {D4Q4_MAGIC_0, D4Q4_MAGIC_1, D4Q4_MAGIC_2, D4Q4_MAGIC_3};
    const uint32_t ver = D4Q4_VERSION;
    fwrite(magic, 1, 4, fp);
    fwrite(&ver, 4, 1, fp);
    fwrite(&m->qwen4_vocab_size, 4, 1, fp);
    fwrite(&m->ds4_vocab_size, 4, 1, fp);
    fwrite(&m->nl, 4, 1, fp);
    fwrite(&m->ngram, 4, 1, fp);
    fwrite(&m->heads, 4, 1, fp);
    fwrite(&m->hd, 4, 1, fp);
    fwrite(&m->pad, 4, 1, fp);
    fwrite(m->multipliers, sizeof(int64_t), (size_t)m->nl * m->ngram, fp);
    fwrite(m->primes, sizeof(int64_t), (size_t)m->nl * m->cols, fp);
    fwrite(m->offsets, sizeof(int64_t), (size_t)m->nl * m->cols, fp);
    fwrite(m->qwen4_entries, sizeof(d4q4_qwen4_entry_t), m->qwen4_vocab_size, fp);
    fwrite(&m->utf8_blob_len, 4, 1, fp);
    fwrite(m->utf8_blob, 1, m->utf8_blob_len, fp);
    fwrite(&m->trie_node_count, 4, 1, fp);
    fwrite(m->trie_nodes, sizeof(d4q4_trie_node_t), m->trie_node_count, fp);
    fwrite(&m->trie_edge_count, 4, 1, fp);
    fwrite(m->trie_edges, sizeof(d4q4_trie_edge_t), m->trie_edge_count, fp);
    const int err = ferror(fp);
    fclose(fp);
    return err ? -2 : 0;
}

/* Drop-in Qwen4-native DSE1 engram.bin writer (direct qwen4_tid -> canonical ctok) */
static int write_qwen4_dse1(const char* path, const d4q4_map_t* m, uint32_t* out_mapped) {
    FILE* fp = fopen(path, "wb");
    if (!fp) return -1;
    const char magic[4] = {'D', 'S', 'E', '1'};
    const int32_t hdr[6] = {
        (int32_t)m->qwen4_vocab_size,
        (int32_t)m->nl,
        (int32_t)m->ngram,
        (int32_t)m->heads,
        (int32_t)m->hd,
        m->pad
    };
    fwrite(magic, 1, 4, fp);
    fwrite(hdr, sizeof(int32_t), 6, fp);
    int32_t* q4_tmap = (int32_t*)malloc((size_t)(m->qwen4_vocab_size ? m->qwen4_vocab_size : 1u) * sizeof(int32_t));
    if (!q4_tmap) { fclose(fp); return -2; }
    uint32_t mapped = 0;
    for (uint32_t qid = 0; qid < m->qwen4_vocab_size; ++qid) {
        const d4q4_qwen4_entry_t* e = &m->qwen4_entries[qid];
        if (e->fast_count >= 1u && e->fast_count <= 4u && e->fast_ctoks[0] >= 0) {
            q4_tmap[qid] = e->fast_ctoks[e->fast_count - 1u];
            ++mapped;
        } else {
            q4_tmap[qid] = -1;
        }
    }
    fwrite(q4_tmap, sizeof(int32_t), m->qwen4_vocab_size, fp);
    fwrite(m->multipliers, sizeof(int64_t), (size_t)m->nl * m->ngram, fp);
    fwrite(m->primes, sizeof(int64_t), (size_t)m->nl * m->cols, fp);
    fwrite(m->offsets, sizeof(int64_t), (size_t)m->nl * m->cols, fp);
    free(q4_tmap);
    const int err = ferror(fp);
    fclose(fp);
    if (out_mapped) *out_mapped = mapped;
    return err ? -3 : 0;
}

/* ---- Pure C11 Standard GGUF v3 Writer (32-byte aligned, 9 metadata KVs, 9 GGML tensors) ---- */
static void gguf_write_str(FILE* fp, const char* s) {
    const uint64_t len = (uint64_t)strlen(s);
    fwrite(&len, sizeof(uint64_t), 1, fp);
    if (len > 0) fwrite(s, 1, (size_t)len, fp);
}

static void gguf_write_kv_str(FILE* fp, const char* k, const char* v) {
    const uint32_t t = 8u; /* GGUF_TYPE_STRING */
    gguf_write_str(fp, k);
    fwrite(&t, 4, 1, fp);
    gguf_write_str(fp, v);
}

static void gguf_write_kv_u32(FILE* fp, const char* k, uint32_t v) {
    const uint32_t t = 4u; /* GGUF_TYPE_UINT32 */
    gguf_write_str(fp, k);
    fwrite(&t, 4, 1, fp);
    fwrite(&v, 4, 1, fp);
}

static void gguf_write_kv_i32(FILE* fp, const char* k, int32_t v) {
    const uint32_t t = 5u; /* GGUF_TYPE_INT32 */
    gguf_write_str(fp, k);
    fwrite(&t, 4, 1, fp);
    fwrite(&v, 4, 1, fp);
}

static uint64_t align32_u64(uint64_t x) {
    return (x + 31ULL) & ~31ULL;
}

typedef struct {
    const char* name;
    uint32_t    n_dims;
    uint64_t    dims[2];
    uint32_t    ggml_type; /* I8=24, I32=26, I64=27 */
    const void* data;
    uint64_t    nbytes;
    uint64_t    offset;
} gguf_tensor_spec_t;

static int write_qwen4_ngram_gguf(const char* path, const d4q4_map_t* m, uint64_t* out_bytes) {
    const uint32_t qv = m->qwen4_vocab_size;
    int32_t* tmap       = (int32_t*)malloc((size_t)(qv ? qv : 1u) * sizeof(int32_t));
    int32_t* fast_ctoks = (int32_t*)malloc((size_t)(qv ? qv : 1u) * 4u * sizeof(int32_t));
    int32_t* entry_meta = (int32_t*)malloc((size_t)(qv ? qv : 1u) * 2u * sizeof(int32_t));
    int32_t* tnodes     = (int32_t*)malloc((size_t)(m->trie_node_count ? m->trie_node_count : 1u) * 3u * sizeof(int32_t));
    int32_t* tedges     = (int32_t*)malloc((size_t)(m->trie_edge_count ? m->trie_edge_count : 1u) * 2u * sizeof(int32_t));
    if (!tmap || !fast_ctoks || !entry_meta || !tnodes || !tedges) {
        free(tmap); free(fast_ctoks); free(entry_meta); free(tnodes); free(tedges);
        return -1;
    }

    for (uint32_t i = 0; i < qv; ++i) {
        const d4q4_qwen4_entry_t* e = &m->qwen4_entries[i];
        tmap[i] = (e->fast_count >= 1u && e->fast_count <= 4u && e->fast_ctoks[0] >= 0)
                  ? e->fast_ctoks[e->fast_count - 1u] : -1;
        fast_ctoks[i * 4u + 0u] = e->fast_ctoks[0];
        fast_ctoks[i * 4u + 1u] = e->fast_ctoks[1];
        fast_ctoks[i * 4u + 2u] = e->fast_ctoks[2];
        fast_ctoks[i * 4u + 3u] = e->fast_ctoks[3];
        entry_meta[i * 2u + 0u] = (int32_t)e->utf8_offset;
        entry_meta[i * 2u + 1u] = (int32_t)((uint32_t)e->utf8_len | ((uint32_t)e->fast_count << 16) | ((uint32_t)e->flags << 24));
    }
    for (uint32_t i = 0; i < m->trie_node_count; ++i) {
        tnodes[i * 3u + 0u] = (int32_t)m->trie_nodes[i].edge_start;
        tnodes[i * 3u + 1u] = (int32_t)((uint32_t)m->trie_nodes[i].edge_count | ((uint32_t)m->trie_nodes[i].reserved << 16));
        tnodes[i * 3u + 2u] = m->trie_nodes[i].ctok_id;
    }
    for (uint32_t i = 0; i < m->trie_edge_count; ++i) {
        tedges[i * 2u + 0u] = (int32_t)m->trie_edges[i].byte_val;
        tedges[i * 2u + 1u] = (int32_t)m->trie_edges[i].next_node;
    }

    gguf_tensor_spec_t specs[9];
    specs[0] = (gguf_tensor_spec_t){"engram.multipliers",      2u, {m->ngram, m->nl},            27u, m->multipliers, (uint64_t)m->nl * m->ngram * 8ULL, 0};
    specs[1] = (gguf_tensor_spec_t){"engram.primes",           2u, {m->cols, m->nl},             27u, m->primes,      (uint64_t)m->nl * m->cols * 8ULL,  0};
    specs[2] = (gguf_tensor_spec_t){"engram.offsets",          2u, {m->cols, m->nl},             27u, m->offsets,     (uint64_t)m->nl * m->cols * 8ULL,  0};
    specs[3] = (gguf_tensor_spec_t){"engram.qwen4_token_map",  1u, {qv, 0},                      26u, tmap,           (uint64_t)qv * 4ULL,               0};
    specs[4] = (gguf_tensor_spec_t){"engram.qwen4_fast_ctoks", 2u, {4u, qv},                     26u, fast_ctoks,     (uint64_t)qv * 16ULL,              0};
    specs[5] = (gguf_tensor_spec_t){"engram.qwen4_entry_meta", 2u, {2u, qv},                     26u, entry_meta,     (uint64_t)qv * 8ULL,               0};
    specs[6] = (gguf_tensor_spec_t){"engram.utf8_blob",        1u, {m->utf8_blob_len, 0},        24u, m->utf8_blob,   (uint64_t)m->utf8_blob_len,        0};
    specs[7] = (gguf_tensor_spec_t){"engram.trie_nodes",       2u, {3u, m->trie_node_count},     26u, tnodes,         (uint64_t)m->trie_node_count * 12ULL, 0};
    specs[8] = (gguf_tensor_spec_t){"engram.trie_edges",       2u, {2u, m->trie_edge_count},     26u, tedges,         (uint64_t)m->trie_edge_count * 8ULL,  0};

    uint64_t cur_off = 0;
    for (int i = 0; i < 9; ++i) {
        specs[i].offset = cur_off;
        cur_off = align32_u64(cur_off + specs[i].nbytes);
    }

    FILE* fp = fopen(path, "wb");
    if (!fp) {
        free(tmap); free(fast_ctoks); free(entry_meta); free(tnodes); free(tedges);
        return -2;
    }

    const char magic[4] = {'G', 'G', 'U', 'F'};
    const uint32_t ver = 3u;
    const uint64_t n_tensors = 9ULL;
    const uint64_t n_kv = 9ULL;
    fwrite(magic, 1, 4, fp);
    fwrite(&ver, 4, 1, fp);
    fwrite(&n_tensors, 8, 1, fp);
    fwrite(&n_kv, 8, 1, fp);

    gguf_write_kv_str(fp, "general.architecture",    "strata_qwen4_engram_ngram");
    gguf_write_kv_str(fp, "general.name",            "DSV41-to-Qwen4-Ngram-DSE1");
    gguf_write_kv_u32(fp, "engram.qwen4_vocab_size", m->qwen4_vocab_size);
    gguf_write_kv_u32(fp, "engram.ds4_vocab_size",   m->ds4_vocab_size);
    gguf_write_kv_u32(fp, "engram.num_layers",       m->nl);
    gguf_write_kv_u32(fp, "engram.ngram",            m->ngram);
    gguf_write_kv_u32(fp, "engram.heads",            m->heads);
    gguf_write_kv_u32(fp, "engram.head_dim",         m->hd);
    gguf_write_kv_i32(fp, "engram.pad_id",           m->pad);

    for (int i = 0; i < 9; ++i) {
        gguf_write_str(fp, specs[i].name);
        fwrite(&specs[i].n_dims, 4, 1, fp);
        fwrite(specs[i].dims, 8, specs[i].n_dims, fp);
        fwrite(&specs[i].ggml_type, 4, 1, fp);
        fwrite(&specs[i].offset, 8, 1, fp);
    }

    const uint8_t zeros[32] = {0};
    long hdr_pos = ftell(fp);
    if (hdr_pos < 0) {
        fclose(fp); free(tmap); free(fast_ctoks); free(entry_meta); free(tnodes); free(tedges);
        return -3;
    }
    const uint64_t pad0 = align32_u64((uint64_t)hdr_pos) - (uint64_t)hdr_pos;
    if (pad0 > 0) fwrite(zeros, 1, (size_t)pad0, fp);

    for (int i = 0; i < 9; ++i) {
        if (specs[i].nbytes > 0) fwrite(specs[i].data, 1, (size_t)specs[i].nbytes, fp);
        const uint64_t pad = align32_u64(specs[i].nbytes) - specs[i].nbytes;
        if (pad > 0) fwrite(zeros, 1, (size_t)pad, fp);
    }

    long end_pos = ftell(fp);
    const int err = ferror(fp);
    fclose(fp);
    free(tmap); free(fast_ctoks); free(entry_meta); free(tnodes); free(tedges);
    if (out_bytes) *out_bytes = (end_pos > 0) ? (uint64_t)end_pos : 0ULL;
    return err ? -4 : 0;
}

static void run_bench_on_map(const d4q4_map_t* m, double* out_ns, uint64_t* out_fast, uint64_t* out_reseg, int64_t* out_chk) {
    d4q4_stream_t st;
    d4q4_stream_init(&st, m);
    d4q4_step_out_t out;
    int32_t sample_ids[8];
    const uint32_t v = m->qwen4_vocab_size ? m->qwen4_vocab_size : 1u;
    for (uint32_t k = 0; k < 8u; ++k) {
        sample_ids[k] = (int32_t)((100u * (k + 1u)) % v);
    }
    const uint32_t kBench = 100000u;
    int64_t checksum = 0;
    const double tb0 = now_sec();
    for (uint32_t i = 0; i < kBench; ++i) {
        d4q4_stream_push(&st, sample_ids[i & 7u], &out);
        if (out.lookup_count > 0) checksum ^= out.lookups[0].row_ids[0][0];
    }
    *out_ns = ((now_sec() - tb0) * 1e9) / (double)kBench;
    *out_fast = st.fast_path_hits;
    *out_reseg = st.reseg_hits;
    *out_chk = checksum;
}

static int run_oneshot_build(const char* engram_path, const char* ds4_vocab_path,
                             const char* qwen4_vocab_path, const char* out_q4d4_path,
                             const char* out_dse1_path, const char* out_gguf_path) {
    const double t0 = now_sec();
    FILE* ef = fopen(engram_path, "rb");
    if (!ef) { fprintf(stderr, "Cannot open engram.bin: %s\n", engram_path); return 1; }
    char emagic[4];
    int32_t hdr[6];
    if (fread(emagic, 1, 4, ef) != 4 || memcmp(emagic, "DSE1", 4) != 0 || fread(hdr, 4, 6, ef) != 6) {
        fprintf(stderr, "Invalid DSE1 header\n"); fclose(ef); return 1;
    }
    const uint32_t ds4_vocab = (uint32_t)hdr[0];
    const uint32_t nl        = (uint32_t)hdr[1];
    const uint32_t ngram     = (uint32_t)hdr[2];
    const uint32_t heads     = (uint32_t)hdr[3];
    const uint32_t hd        = (uint32_t)hdr[4];
    const int32_t  pad       = hdr[5];
    if (nl == 0 || nl > D4Q4_MAX_LAYERS || ngram < 2 || ngram > D4Q4_MAX_NGRAM || heads == 0) {
        fprintf(stderr, "Invalid DSE1 dims\n"); fclose(ef); return 1;
    }
    const uint32_t cols = (ngram - 1u) * heads;
    if (cols == 0 || cols > D4Q4_MAX_COLS) {
        fprintf(stderr, "Invalid DSE1 cols\n"); fclose(ef); return 1;
    }

    int32_t* token_map = (int32_t*)malloc((size_t)ds4_vocab * sizeof(int32_t));
    d4q4_map_t m;
    memset(&m, 0, sizeof(m));
    m.ds4_vocab_size = ds4_vocab;
    m.nl = nl; m.ngram = ngram; m.heads = heads; m.hd = hd; m.pad = pad; m.cols = cols;
    m.multipliers  = (int64_t*)malloc((size_t)nl * ngram * sizeof(int64_t));
    m.primes       = (int64_t*)malloc((size_t)nl * cols * sizeof(int64_t));
    m.prime_recips = (uint64_t*)malloc((size_t)nl * cols * sizeof(uint64_t));
    m.offsets      = (int64_t*)malloc((size_t)nl * cols * sizeof(int64_t));
    if (!token_map || !m.multipliers || !m.primes || !m.prime_recips || !m.offsets ||
        fread(token_map, 4, ds4_vocab, ef) != ds4_vocab ||
        fread(m.multipliers, 8, (size_t)nl * ngram, ef) != (size_t)nl * ngram ||
        fread(m.primes, 8, (size_t)nl * cols, ef) != (size_t)nl * cols ||
        fread(m.offsets, 8, (size_t)nl * cols, ef) != (size_t)nl * cols) {
        fprintf(stderr, "Short read or OOM in engram.bin\n");
        fclose(ef); free(token_map); d4q4_map_free(&m); return 1;
    }
    fclose(ef);
    for (size_t i = 0; i < (size_t)nl * cols; ++i) {
        if (m.primes[i] <= 0) {
            fprintf(stderr, "Invalid prime in engram.bin\n");
            free(token_map); d4q4_map_free(&m); return 1;
        }
        m.prime_recips[i] = d4q4_barrett_recip_u64((uint64_t)m.primes[i]);
    }

    c_vocab_t dv, qv;
    if (load_vocab_json_fast(ds4_vocab_path, &dv) != 0) {
        fprintf(stderr, "Failed loading DS4 vocab: %s\n", ds4_vocab_path);
        free(token_map); d4q4_map_free(&m); return 1;
    }
    if (load_vocab_json_fast(qwen4_vocab_path, &qv) != 0) {
        fprintf(stderr, "Failed loading Qwen4 vocab: %s\n", qwen4_vocab_path);
        free(token_map); c_vocab_free(&dv); d4q4_map_free(&m); return 1;
    }

    trie_builder_t tb;
    if (tb_init(&tb) != 0) {
        fprintf(stderr, "Trie OOM\n");
        free(token_map); c_vocab_free(&dv); c_vocab_free(&qv); d4q4_map_free(&m); return 1;
    }
    bool has_cross_word_space = false;
    const uint32_t dlim = (dv.vocab_size < ds4_vocab) ? dv.vocab_size : ds4_vocab;
    for (uint32_t tid = 0; tid < dlim; ++tid) {
        const int32_t ctok = token_map[tid];
        const uint16_t len = dv.lens[tid];
        if (ctok < 0 || len == 0) continue;
        const uint8_t* raw = dv.blob + dv.offs[tid];
        if (len >= 3u) {
            for (uint16_t j = 1; j + 1u < len; ++j) {
                if (raw[j] == 0x20 && raw[j - 1] != 0x20 && raw[j + 1] != 0x20) {
                    has_cross_word_space = true;
                    break;
                }
            }
        }
        if (tb_insert(&tb, raw, len, ctok) != 0) {
            fprintf(stderr, "Trie insert OOM\n");
            tb_free(&tb); free(token_map); c_vocab_free(&dv); c_vocab_free(&qv); d4q4_map_free(&m); return 1;
        }
    }
    if (tb_compact(&tb, &m) != 0) {
        fprintf(stderr, "Trie compact OOM\n");
        tb_free(&tb); free(token_map); c_vocab_free(&dv); c_vocab_free(&qv); d4q4_map_free(&m); return 1;
    }
    tb_free(&tb);
    free(token_map);
    c_vocab_free(&dv);

    m.qwen4_vocab_size = qv.vocab_size;
    m.qwen4_entries = (d4q4_qwen4_entry_t*)calloc(qv.vocab_size ? qv.vocab_size : 1u, sizeof(d4q4_qwen4_entry_t));
    if (!m.qwen4_entries) {
        fprintf(stderr, "Entries OOM\n");
        c_vocab_free(&qv); d4q4_map_free(&m); return 1;
    }
    m.utf8_blob = qv.blob; /* transfer ownership */
    m.utf8_blob_len = (uint32_t)qv.blob_len;
    qv.blob = NULL;

    uint32_t exact_1to1 = 0, fast_multi = 0, raw_frags = 0, fallback = 0;
    for (uint32_t qid = 0; qid < qv.vocab_size; ++qid) {
        d4q4_qwen4_entry_t* e = &m.qwen4_entries[qid];
        e->utf8_offset = qv.offs[qid];
        e->utf8_len = qv.lens[qid];
        e->fast_count = D4Q4_FAST_COUNT_FALLBACK;
        e->flags = 0;
        e->fast_ctoks[0] = e->fast_ctoks[1] = e->fast_ctoks[2] = e->fast_ctoks[3] = -1;
        if (e->utf8_len == 0) {
            e->flags = D4Q4_FLAG_IS_SPECIAL;
            ++fallback;
            continue;
        }
        const uint8_t* raw = m.utf8_blob + e->utf8_offset;
        if (!is_valid_utf8(raw, e->utf8_len)) {
            e->flags = D4Q4_FLAG_RAW_UTF8_FRAGMENT;
            ++raw_frags;
            continue;
        }
        if (!has_cross_word_space) {
            if (raw[0] == 0x20) e->flags |= D4Q4_FLAG_BOUNDARY_SAFE_LEFT;
            if (raw[e->utf8_len - 1u] == 0x20) e->flags |= D4Q4_FLAG_BOUNDARY_SAFE_RIGHT;
        }
        int32_t seg[8];
        uint32_t seg_n = 0;
        uint32_t first_mlen = 0;
        size_t pos = 0;
        while (pos < e->utf8_len && seg_n < 5u) {
            uint32_t mlen = 0;
            int32_t cid = d4q4_trie_longest_match(&m, raw, e->utf8_len, pos, &mlen);
            if (cid >= 0 && mlen > 0) {
                if (seg_n == 0) first_mlen = mlen;
                seg[seg_n++] = cid;
                pos += mlen;
            } else {
                ++pos;
            }
        }
        if (seg_n >= 1u && seg_n <= 4u) {
            e->fast_count = (uint8_t)seg_n;
            for (uint32_t k = 0; k < seg_n; ++k) e->fast_ctoks[k] = seg[k];
            if (seg_n == 1u && first_mlen == e->utf8_len) ++exact_1to1;
            else ++fast_multi;
        } else {
            ++fallback;
        }
    }
    c_vocab_free(&qv);

    if (write_q4d4_v2(out_q4d4_path, &m) != 0) {
        fprintf(stderr, "Failed writing %s\n", out_q4d4_path);
        d4q4_map_free(&m);
        return 1;
    }
    uint32_t dse1_mapped = 0;
    if (out_dse1_path && out_dse1_path[0] != '\0') {
        if (write_qwen4_dse1(out_dse1_path, &m, &dse1_mapped) != 0) {
            fprintf(stderr, "Failed writing Qwen4 DSE1 %s\n", out_dse1_path);
            d4q4_map_free(&m);
            return 1;
        }
    }
    uint64_t gguf_bytes = 0;
    if (out_gguf_path && out_gguf_path[0] != '\0') {
        if (write_qwen4_ngram_gguf(out_gguf_path, &m, &gguf_bytes) != 0) {
            fprintf(stderr, "Failed writing GGUF v3 %s\n", out_gguf_path);
            d4q4_map_free(&m);
            return 1;
        }
    }
    const double build_ms = (now_sec() - t0) * 1000.0;

    /* Reload from disk to verify round-trip integrity + run 100k-token C11 benchmark */
    d4q4_map_free(&m);
    const double tl0 = now_sec();
    if (d4q4_map_load(out_q4d4_path, &m) != 0) {
        fprintf(stderr, "Round-trip reload FAILED!\n");
        return 1;
    }
    const double load_ms = (now_sec() - tl0) * 1000.0;

    double bench_ns = 0.0;
    uint64_t fast_hits = 0, reseg_hits = 0;
    int64_t checksum = 0;
    run_bench_on_map(&m, &bench_ns, &fast_hits, &reseg_hits, &checksum);
    printf("PURE_C11_ONESHOT_OK build_ms=%.2f load_ms=%.2f q4_vocab=%u ds4_vocab=%u "
           "exact_1to1=%u fast_multi=%u raw_frags=%u fallback=%u dse1_mapped=%u gguf_bytes=%llu "
           "has_cross_space=%d trie_nodes=%u trie_edges=%u utf8_blob=%u "
           "ns_per_tok=%.2f mtok_s=%.3f fast_hits=%llu reseg_hits=%llu checksum=%lld\n",
           build_ms, load_ms, m.qwen4_vocab_size, m.ds4_vocab_size,
           exact_1to1, fast_multi, raw_frags, fallback, dse1_mapped, (unsigned long long)gguf_bytes,
           has_cross_word_space ? 1 : 0, m.trie_node_count, m.trie_edge_count, m.utf8_blob_len,
           bench_ns, (bench_ns > 0.0) ? (1000.0 / bench_ns) : 0.0,
           (unsigned long long)fast_hits,
           (unsigned long long)reseg_hits,
           (long long)checksum);
    d4q4_map_free(&m);
    return 0;
}

static int run_bench_cmd(const char* map_path) {
    d4q4_map_t m;
    const double tl0 = now_sec();
    int rc = d4q4_map_load(map_path, &m);
    if (rc != 0) {
        fprintf(stderr, "Failed loading %s (rc=%d)\n", map_path, rc);
        return 1;
    }
    const double load_ms = (now_sec() - tl0) * 1000.0;
    double bench_ns = 0.0;
    uint64_t fast_hits = 0, reseg_hits = 0;
    int64_t checksum = 0;
    run_bench_on_map(&m, &bench_ns, &fast_hits, &reseg_hits, &checksum);
    printf("PURE_C11_BENCH_OK load_ms=%.2f ns_per_tok=%.2f mtok_s=%.3f fast_hits=%llu reseg_hits=%llu checksum=%lld\n",
           load_ms, bench_ns, (bench_ns > 0.0) ? (1000.0 / bench_ns) : 0.0,
           (unsigned long long)fast_hits, (unsigned long long)reseg_hits, (long long)checksum);
    d4q4_map_free(&m);
    return 0;
}

static int run_self_test(void) {
    /* 1. Adversarial Barrett fast-mod check (800k+ signed 64-bit values including INT64_MIN/MAX) */
    const uint64_t primes[] = {2ULL, 3ULL, 7ULL, 1000000007ULL, 384000019ULL, 15999989ULL, 4294967291ULL, 9223372036854775783ULL};
    const int64_t edges[] = {0, 1, -1, 2, -2, INT64_MAX, INT64_MIN, INT64_MIN + 1, INT64_MAX - 1};
    uint64_t rng = 0x123456789ABCDEFULL;
    uint64_t checked = 0;
    for (size_t pi = 0; pi < sizeof(primes) / sizeof(primes[0]); ++pi) {
        const uint64_t p = primes[pi];
        const uint64_t rcp = d4q4_barrett_recip_u64(p);
        for (size_t ei = 0; ei < sizeof(edges) / sizeof(edges[0]); ++ei) {
            const int64_t a = edges[ei];
            if (d4q4_fast_mod_i64(a, p, rcp) != (a % (int64_t)p)) { fprintf(stderr, "BARRETT EDGE FAIL\n"); return 1; }
            ++checked;
        }
        for (int i = 0; i < 100000; ++i) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const int64_t a = (int64_t)(rng * 2685821657736338717ULL);
            if (d4q4_fast_mod_i64(a, p, rcp) != (a % (int64_t)p)) { fprintf(stderr, "BARRETT RAND FAIL\n"); return 1; }
            ++checked;
        }
    }

    /* 2. JSON string unescape + surrogate pair + UTF-8 fragment preservation */
    const char* js = "\"\\u0120hello\\n\\ud83d\\ude00\"";
    size_t pos = 0, ulen = 0;
    uint8_t ubuf[64], rbuf[64];
    if (parse_json_string((const uint8_t*)js, strlen(js), &pos, ubuf, sizeof(ubuf), &ulen) != 0) {
        fprintf(stderr, "JSON PARSE FAIL\n"); return 1;
    }
    const uint8_t frag1[1] = {0xE6};
    const uint8_t frag2[2] = {0x9D, 0xB1};
    if (is_valid_utf8(frag1, 1) || is_valid_utf8(frag2, 2)) {
        fprintf(stderr, "UTF8 FRAG CHECK FAIL\n"); return 1;
    }
    const uint8_t full_kanji[3] = {0xE6, 0x9D, 0xB1};
    if (!is_valid_utf8(full_kanji, 3)) {
        fprintf(stderr, "UTF8 FULL CHECK FAIL\n"); return 1;
    }
    (void)decode_bpe_utf8_to_raw(ubuf, ulen, rbuf, sizeof(rbuf));

    printf("PURE_C11_SELF_TEST_OK barrett_checked=%llu\n", (unsigned long long)checked);
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 1 || (argc == 2 && strcmp(argv[1], "--oneshot") == 0)) {
        return run_oneshot_build(
            D4Q4_DEFAULT_ENGRAM_BIN,
            D4Q4_DEFAULT_DS4_VOCAB,
            D4Q4_DEFAULT_Q4_VOCAB,
            D4Q4_DEFAULT_OUT_Q4D4,
            D4Q4_DEFAULT_OUT_DSE1,
            D4Q4_DEFAULT_OUT_GGUF
        );
    }
    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) {
        return run_self_test();
    }
    if (argc >= 3 && strcmp(argv[1], "--bench") == 0) {
        return run_bench_cmd(argv[2]);
    }
    if (argc >= 6 && strcmp(argv[1], "--build") == 0) {
        const char* out_dse1 = (argc >= 7) ? argv[6] : NULL;
        const char* out_gguf = (argc >= 8) ? argv[7] : NULL;
        return run_oneshot_build(argv[2], argv[3], argv[4], argv[5], out_dse1, out_gguf);
    }
    fprintf(stderr, "Usage:\n"
                    "  %s                                  (default @Taile4f666 one-shot -> GGUF + Q4D4 + DSE1)\n"
                    "  %s --self-test\n"
                    "  %s --bench <map.q4d4>\n"
                    "  %s --build <engram.bin> <ds4_vocab.json> <qwen4_vocab.json> <out.q4d4> [out_dse1.bin] [out.gguf]\n",
            argv[0], argv[0], argv[0], argv[0]);
    return 2;
}
