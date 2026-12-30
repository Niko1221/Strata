#pragma once
// Cleanroom exact-reply-token ledger (C4 / Plan 2 G3) and GGUF tokenizer vocab loader
// for Hy4.1-Flash CUDA serving & Suffix-SAM helpers (C6).
//
// Preserves exact generated assistant reply token IDs across multi-turn chats so client/server
// BPE re-tokenization drift never breaks KV prefix reuse (`RESUME`) back to 0.

#include "strata/hy4flash_gguf/suffix_sam.hpp"
#include "strata/hy4flash_gguf/vision.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::hy4_flash {

namespace reply_ledger_detail {

inline bool read_exact(std::ifstream& f, void* dst, std::size_t n) {
    if (n == 0) return true;
    return static_cast<bool>(f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n)));
}

template <typename T>
inline bool read_pod(std::ifstream& f, T& out) {
    return read_exact(f, &out, sizeof(T));
}

inline bool read_gguf_str(std::ifstream& f, std::string& out) {
    uint64_t len = 0;
    if (!read_pod(f, len) || len > (64ull << 20)) return false;
    out.resize(static_cast<std::size_t>(len));
    return len == 0 || read_exact(f, out.data(), static_cast<std::size_t>(len));
}

inline bool skip_gguf_str(std::ifstream& f) {
    uint64_t len = 0;
    if (!read_pod(f, len) || len > (64ull << 20)) return false;
    if (len == 0) return true;
    f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
    return static_cast<bool>(f);
}

inline std::size_t scalar_size(uint32_t vtype) noexcept {
    switch (vtype) {
    case 0: case 1: case 7: return 1; // U8, I8, BOOL
    case 2: case 3:         return 2; // U16, I16
    case 4: case 5: case 6: return 4; // U32, I32, F32
    case 10: case 11: case 12: return 8; // U64, I64, F64
    default: return 0;
    }
}

inline bool skip_gguf_value(std::ifstream& f, uint32_t vtype, int depth = 0) {
    if (depth > 4) return false;
    if (vtype == 8) return skip_gguf_str(f);
    if (vtype == 9) {
        uint32_t etype = 0;
        uint64_t count = 0;
        if (!read_pod(f, etype) || !read_pod(f, count) || count > (1ull << 25)) return false;
        const std::size_t ssz = scalar_size(etype);
        if (ssz > 0) {
            f.seekg(static_cast<std::streamoff>(count * ssz), std::ios::cur);
            return static_cast<bool>(f);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(f, etype, depth + 1)) return false;
        }
        return true;
    }
    const std::size_t ssz = scalar_size(vtype);
    if (ssz == 0) return false;
    f.seekg(static_cast<std::streamoff>(ssz), std::ios::cur);
    return static_cast<bool>(f);
}

/// Decode GPT-2 / Byte-Level BPE piece bytes (maps U+0100..U+0143 back to raw bytes) so
/// re-tokenized byte sequences compare identically across BPE splits.
inline std::string decode_bpe_piece(const std::string& raw, bool is_special) {
    if (is_special || raw.empty()) return raw;
    // Build byte-level BPE unicode->byte table once.
    static const int* b2u_inv = []() -> const int* {
        static int inv[512];
        for (int i = 0; i < 512; ++i) inv[i] = -1;
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const int cp = direct[b] ? b : (256 + n++);
            if (cp >= 0 && cp < 512) inv[cp] = b;
        }
        return inv;
    }();
    std::string out;
    out.reserve(raw.size());
    std::size_t i = 0;
    while (i < raw.size()) {
        const unsigned char c0 = static_cast<unsigned char>(raw[i]);
        uint32_t cp = 0;
        std::size_t adv = 1;
        if (c0 < 0x80u) {
            cp = c0;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < raw.size()) {
            cp = ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(raw[i + 1]) & 0x3Fu);
            adv = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < raw.size()) {
            cp = ((c0 & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(raw[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(raw[i + 2]) & 0x3Fu);
            adv = 3;
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < raw.size()) {
            cp = ((c0 & 0x07u) << 18) |
                 ((static_cast<unsigned char>(raw[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(raw[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(raw[i + 3]) & 0x3Fu);
            adv = 4;
        } else {
            out.push_back(raw[i]);
            ++i;
            continue;
        }
        if (cp < 512 && b2u_inv[cp] >= 0) {
            out.push_back(static_cast<char>(b2u_inv[cp]));
        } else {
            out.append(raw, i, adv);
        }
        i += adv;
    }
    return out;
}

} // namespace reply_ledger_detail

struct Hy4VocabTable {
    std::vector<std::string> pieces;     ///< decoded byte string per token ID
    std::vector<uint8_t> is_special;     ///< 1 for control/special tokens
    std::unordered_map<std::string, int32_t> piece_to_id; ///< C6: reverse piece lookup for SuffixShadowCodec
    std::size_t max_piece_len = 0;
    int32_t digit0_id = -1;              ///< contiguous ASCII '0'..'9' base ID (for SuffixSamDrafter C6)

    bool ready() const noexcept { return !pieces.empty(); }
    int32_t size() const noexcept { return static_cast<int32_t>(pieces.size()); }

    void clear() {
        pieces.clear();
        is_special.clear();
        piece_to_id.clear();
        max_piece_len = 0;
        digit0_id = -1;
    }

    void build_reverse_map() {
        piece_to_id.clear();
        max_piece_len = 0;
        piece_to_id.reserve(pieces.size());
        for (std::size_t i = 0; i < pieces.size(); ++i) {
            if (is_special[i] || pieces[i].empty()) continue;
            if (pieces[i].size() <= 64) {
                piece_to_id.emplace(pieces[i], static_cast<int32_t>(i));
                if (pieces[i].size() > max_piece_len) max_piece_len = pieces[i].size();
            }
        }
    }

    bool encode_greedy(const char* data, std::size_t len, std::vector<int32_t>& out) const {
        out.clear();
        if (!ready() || piece_to_id.empty()) return false;
        if (len == 0) return true;
        out.reserve(len / 3 + 4);
        std::size_t pos = 0;
        std::string key;
        while (pos < len) {
            const std::size_t lim = std::min(max_piece_len, len - pos);
            bool matched = false;
            for (std::size_t l = lim; l >= 1; --l) {
                key.assign(data + pos, l);
                auto it = piece_to_id.find(key);
                if (it != piece_to_id.end()) {
                    out.push_back(it->second);
                    pos += l;
                    matched = true;
                    break;
                }
            }
            if (!matched) return false;
        }
        return true;
    }

    /// C6: Build a SuffixShadowCodec backed by this vocab table (caller keeps Hy4VocabTable alive).
    SuffixShadowCodec make_suffix_shadow_codec() const noexcept {
        SuffixShadowCodec c{};
        c.ctx = const_cast<Hy4VocabTable*>(this);
        c.piece = [](void* ctx, int32_t id, const char** data, std::size_t* len) -> bool {
            const auto* vt = static_cast<const Hy4VocabTable*>(ctx);
            if (!vt || id < 0 || id >= vt->size()) return false;
            const std::string& p = vt->pieces[static_cast<std::size_t>(id)];
            *data = p.data();
            *len = p.size();
            return true;
        };
        c.decode = [](void* ctx, const int32_t* ids, std::size_t n, std::string& out) -> bool {
            const auto* vt = static_cast<const Hy4VocabTable*>(ctx);
            return vt != nullptr && vt->decode_span(ids, n, out);
        };
        c.encode = [](void* ctx, const char* data, std::size_t len, std::vector<int32_t>& out) -> bool {
            const auto* vt = static_cast<const Hy4VocabTable*>(ctx);
            return vt != nullptr && vt->encode_greedy(data, len, out);
        };
        return c;
    }

    void detect_digit0() {
        digit0_id = -1;
        const std::size_t n = pieces.size();
        for (std::size_t i = 0; i + 9 < n; ++i) {
            if (pieces[i].size() != 1 || pieces[i][0] != '0') continue;
            bool ok = true;
            for (int d = 1; d <= 9; ++d) {
                if (pieces[i + static_cast<std::size_t>(d)].size() != 1 ||
                    pieces[i + static_cast<std::size_t>(d)][0] != static_cast<char>('0' + d)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                digit0_id = static_cast<int32_t>(i);
                return;
            }
        }
    }

    bool decode_span(const int32_t* ids, std::size_t n, std::string& out) const {
        out.clear();
        if (!ready()) return false;
        out.reserve(n * 4);
        const int32_t vsz = size();
        for (std::size_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= vsz) return false;
            out.append(pieces[static_cast<std::size_t>(id)]);
        }
        return true;
    }

    /// Load tokenizer pieces directly from a GGUF v2/v3 header (`tokenizer.ggml.tokens` & `token_type`).
    bool load_from_gguf(const std::string& gguf_path) {
        clear();
        std::ifstream f(gguf_path, std::ios::binary);
        if (!f) return false;
        char magic[4] = {};
        uint32_t version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!reply_ledger_detail::read_exact(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !reply_ledger_detail::read_pod(f, version) || version < 2 || version > 3 ||
            !reply_ledger_detail::read_pod(f, n_tensors) || !reply_ledger_detail::read_pod(f, n_kv)) {
            return false;
        }
        std::vector<std::string> raw_tokens;
        std::vector<int32_t> token_types;
        bool got_tokens = false, got_types = false;
        for (uint64_t k = 0; k < n_kv; ++k) {
            std::string key;
            uint32_t vtype = 0;
            if (!reply_ledger_detail::read_gguf_str(f, key) || !reply_ledger_detail::read_pod(f, vtype))
                return false;
            if (key == "tokenizer.ggml.tokens" && vtype == 9) {
                uint32_t etype = 0;
                uint64_t count = 0;
                if (!reply_ledger_detail::read_pod(f, etype) || etype != 8 ||
                    !reply_ledger_detail::read_pod(f, count) || count == 0 || count > (1ull << 21)) {
                    return false;
                }
                raw_tokens.resize(static_cast<std::size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    if (!reply_ledger_detail::read_gguf_str(f, raw_tokens[static_cast<std::size_t>(i)]))
                        return false;
                }
                got_tokens = true;
            } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
                uint32_t etype = 0;
                uint64_t count = 0;
                if (!reply_ledger_detail::read_pod(f, etype) || etype != 5 ||
                    !reply_ledger_detail::read_pod(f, count) || count > (1ull << 21)) {
                    return false;
                }
                token_types.resize(static_cast<std::size_t>(count));
                if (count > 0 && !reply_ledger_detail::read_exact(
                                     f, token_types.data(), static_cast<std::size_t>(count) * sizeof(int32_t))) {
                    return false;
                }
                got_types = true;
            } else {
                if (!reply_ledger_detail::skip_gguf_value(f, vtype)) return false;
            }
            if (got_tokens && got_types) break;
        }
        if (!got_tokens || raw_tokens.empty()) return false;
        pieces.resize(raw_tokens.size());
        is_special.assign(raw_tokens.size(), 0);
        for (std::size_t i = 0; i < raw_tokens.size(); ++i) {
            const bool sp = (i < token_types.size() && (token_types[i] == 3 || token_types[i] == 4));
            is_special[i] = sp ? 1 : 0;
            pieces[i] = reply_ledger_detail::decode_bpe_piece(raw_tokens[i], sp);
        }
        detect_digit0();
        build_reverse_map();
        return true;
    }
};

/// Bounded exact-reply-token ledger (C4): records exact generated reply token IDs and splices
/// them back into follow-up prompts whenever re-tokenization alters BPE boundaries without
/// changing decoded bytes.
class Hy4ReplyLedger {
public:
    static constexpr std::size_t kMaxEntries = 64;

    void clear() { recs_.clear(); }
    std::size_t size() const noexcept { return recs_.size(); }

    static bool enabled() noexcept {
        static const bool on = [] {
            const char* e = std::getenv("STRATA_HY4_FLASH_EXACT_REPLY");
            if (e != nullptr) return std::atoi(e) != 0;
            const char* e2 = std::getenv("HY4_EXACT_REPLY_TOKENS");
            if (e2 != nullptr) return std::atoi(e2) != 0;
            return true;
        }();
        return on;
    }

    static uint64_t hash_ids(const int32_t* p, std::size_t n) noexcept {
        uint64_t h = 14695981039346656037ull;
        for (std::size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint32_t>(p[i]);
            h *= 1099511628211ull;
        }
        return h;
    }

    void record(const std::vector<int32_t>& prompt_ids, const std::vector<int32_t>& reply_ids_in,
                const std::vector<int32_t>& stop_tokens, const Hy4VocabTable& vocab) {
        if (!vocab.ready() || prompt_ids.empty() || reply_ids_in.empty()) return;
        std::size_t rlen = reply_ids_in.size();
        while (rlen > 0) {
            const int32_t tail = reply_ids_in[rlen - 1];
            const bool is_stop = std::find(stop_tokens.begin(), stop_tokens.end(), tail) != stop_tokens.end() ||
                                 tail == 120008 || tail == 120025;
            if (!is_stop) break;
            --rlen;
        }
        if (rlen == 0) return;

        std::string text;
        if (!vocab.decode_span(reply_ids_in.data(), rlen, text) || text.empty()) return;

        const uint64_t ph = hash_ids(prompt_ids.data(), prompt_ids.size());
        for (std::size_t i = 0; i < recs_.size(); ++i) {
            if (recs_[i].prefix_hash == ph && recs_[i].prompt_ids == prompt_ids) {
                recs_[i].reply_ids.assign(reply_ids_in.begin(), reply_ids_in.begin() + static_cast<long>(rlen));
                recs_[i].reply_text = std::move(text);
                if (i + 1 < recs_.size()) {
                    Record tmp = std::move(recs_[i]);
                    recs_.erase(recs_.begin() + static_cast<long>(i));
                    recs_.push_back(std::move(tmp));
                }
                return;
            }
        }
        if (recs_.size() >= kMaxEntries) recs_.erase(recs_.begin());
        Record r;
        r.prompt_ids = prompt_ids;
        r.reply_ids.assign(reply_ids_in.begin(), reply_ids_in.begin() + static_cast<long>(rlen));
        r.reply_text = std::move(text);
        r.prefix_hash = ph;
        recs_.push_back(std::move(r));
    }

    /// Canonicalize re-tokenized assistant replies inside `ids` (never touching image spans).
    /// When `max_prompt_tokens > 0`, any splice that would grow `ids.size()` past `max_prompt_tokens`
    /// is skipped so canonicalization can never overflow the engine's reserved context window.
    /// When called before `encode_pictures` (`images.empty()`), only spans strictly preceding
    /// the first image placeholder token (120120) are spliced, so any trailing image spans
    /// shift uniformly by `ids.size() - pre_canon_len`.
    /// Returns the number of reply spans spliced back to their exact original generated tokens.
    int canonicalize(std::vector<int32_t>& ids, const Hy4VocabTable& vocab,
                     const std::vector<ImageSpanHash>& images = {},
                     int* out_replaced_tokens = nullptr,
                     std::size_t max_prompt_tokens = 0) const {
        if (out_replaced_tokens) *out_replaced_tokens = 0;
        if (!vocab.ready() || recs_.empty() || ids.empty() || !images.empty()) return 0;

        const auto first_img_it = std::find(ids.begin(), ids.end(), 120120);
        std::size_t img_limit = static_cast<std::size_t>(first_img_it - ids.begin());
        if (img_limit == 0) return 0;

        int splices = 0;
        int replaced_toks = 0;
        std::size_t min_prompt_len = 0;
        const int32_t vsz = vocab.size();

        for (int pass = 0; pass < 32; ++pass) {
            int best_idx = -1;
            std::size_t best_plen = ~std::size_t{0};
            for (std::size_t i = 0; i < recs_.size(); ++i) {
                const Record& rec = recs_[i];
                const std::size_t plen = rec.prompt_ids.size();
                if (plen <= min_prompt_len || plen >= img_limit || plen >= best_plen) continue;
                if (std::equal(rec.prompt_ids.begin(), rec.prompt_ids.end(), ids.begin())) {
                    best_plen = plen;
                    best_idx = static_cast<int>(i);
                }
            }
            if (best_idx < 0) break;

            const Record& rec = recs_[static_cast<std::size_t>(best_idx)];
            const std::size_t pos = rec.prompt_ids.size();
            min_prompt_len = pos;

            const std::size_t rlen = rec.reply_ids.size();
            if (pos + rlen <= img_limit &&
                std::equal(rec.reply_ids.begin(), rec.reply_ids.end(), ids.begin() + static_cast<long>(pos))) {
                continue;
            }

            std::string decoded;
            decoded.reserve(rec.reply_text.size() + 32);
            std::size_t j = pos;
            bool aborted = false;
            while (j < img_limit && decoded.size() < rec.reply_text.size()) {
                const int32_t tid = ids[j];
                if (tid < 0 || tid >= vsz || tid == 120120) {
                    aborted = true;
                    break;
                }
                decoded.append(vocab.pieces[static_cast<std::size_t>(tid)]);
                ++j;
            }
            if (!aborted && j > pos && decoded == rec.reply_text) {
                const std::size_t old_span = j - pos;
                if (max_prompt_tokens > 0 && ids.size() + rlen > max_prompt_tokens + old_span) {
                    continue;
                }
                ids.erase(ids.begin() + static_cast<long>(pos), ids.begin() + static_cast<long>(j));
                ids.insert(ids.begin() + static_cast<long>(pos), rec.reply_ids.begin(), rec.reply_ids.end());
                img_limit = img_limit - old_span + rlen;
                ++splices;
                replaced_toks += static_cast<int>(old_span);
                min_prompt_len = pos + rlen;
            }
        }
        if (out_replaced_tokens) *out_replaced_tokens = replaced_toks;
        return splices;
    }

private:
    struct Record {
        std::vector<int32_t> prompt_ids;
        std::vector<int32_t> reply_ids;
        std::string reply_text;
        uint64_t prefix_hash = 0;
    };
    std::vector<Record> recs_;
};

} // namespace strata::hy4_flash
