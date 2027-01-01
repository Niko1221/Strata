// SPDX-License-Identifier: MIT
// hy4_session_g3g4.h - Shared pure-C++20 host utilities for Hy4.1-Flash Plan 2 G3 & G4
// (used by both AMD HIP `hy4_convcache.h`/`hy4_serve.hip.h` and Intel Arc SYCL `sy_serve.h`):
//   - G3 (Exact Reply-Token Preservation): loads the exact token_id -> decoded byte piece table
//     from GGUF (`tokenizer.ggml.tokens`) or legacy `.strata` (`tokenizer.hf.json`), records every
//     turn's exact generated reply tokens, and canonicalizes follow-up prompts whenever a client /
//     server re-tokenizes an identical reply text into different BPE token boundaries (100% byte-exact
//     equality required before splicing; client edits are never altered).
//   - G4 (Image-Hash Prefix Reuse): hashes each resized picture's RGB pixels + merged grid (oh, ow)
//     + vision config (independent of temp file path!) into deterministic synthetic prefix key IDs
//     strictly above vocab_size, allowing prefix reuse BEFORE the first picture AND ACROSS identical
//     pictures while rejecting different same-size pictures, resized pictures, and text-only mismatches,
//     and preserving 3D mRoPE `pos.delta` without re-encoding already-cached pictures.
#pragma once

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "hy4_json.h"
#include "hy4_vision.h"

namespace hy4 {

// ============================================================================
// G3: VocabTable + Exact Reply-Token Ledger
// ============================================================================

namespace detail {

// Inverse GPT-2 byte-level BPE mapping: Unicode codepoint [0..323] -> raw byte [0..255], or -1.
inline const std::array<int, 324>& gpt2_unicode_to_byte() {
    static const std::array<int, 324> tbl = [] {
        std::array<int, 324> t{};
        t.fill(-1);
        auto is_direct = [](int b) {
            return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        };
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (is_direct(b)) {
                t[static_cast<size_t>(b)] = b;
            } else {
                t[static_cast<size_t>(256 + n)] = b;
                ++n;
            }
        }
        return t;
    }();
    return tbl;
}

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Decode one UTF-8 codepoint starting at s[pos]; advances pos. Returns -1 on invalid UTF-8.
inline int32_t utf8_next(const std::string& s, size_t& pos) {
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80u) { ++pos; return c0; }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        if ((c1 & 0xC0u) == 0x80u) {
            pos += 2;
            return ((c0 & 0x1Fu) << 6) | (c1 & 0x3Fu);
        }
    } else if ((c0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            pos += 3;
            return ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
        }
    } else if ((c0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[pos + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[pos + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[pos + 3]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            pos += 4;
            return ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
        }
    }
    ++pos;
    return -1;
}

inline std::string decode_vocab_piece(const std::string& raw, bool gpt2_bpe, bool is_special = false) {
    if (raw.empty() || is_special) return raw;
    // SentencePiece / byte fallback token "<0xXX>"
    if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
        const int hi = hex_nibble(raw[3]), lo = hex_nibble(raw[4]);
        if (hi >= 0 && lo >= 0) return std::string(1, static_cast<char>((hi << 4) | lo));
    }
    if (gpt2_bpe) {
        const auto& u2b = gpt2_unicode_to_byte();
        std::string out;
        out.reserve(raw.size());
        size_t pos = 0;
        while (pos < raw.size()) {
            const size_t start = pos;
            const int32_t cp = utf8_next(raw, pos);
            if (cp >= 0 && cp < static_cast<int32_t>(u2b.size()) && u2b[static_cast<size_t>(cp)] >= 0) {
                out.push_back(static_cast<char>(u2b[static_cast<size_t>(cp)]));
            } else {
                // Non-GPT2-table codepoint (e.g. literal CJK / special tag): preserve exact UTF-8 bytes
                out.append(raw, start, pos - start);
            }
        }
        return out;
    }
    // SentencePiece U+2581 ('▁' = 0xE2 0x96 0x81) -> ASCII space
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        if (i + 2 < raw.size() &&
            static_cast<unsigned char>(raw[i]) == 0xE2u &&
            static_cast<unsigned char>(raw[i + 1]) == 0x96u &&
            static_cast<unsigned char>(raw[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i++]);
        }
    }
    return out;
}

}  // namespace detail

/// Lightweight token_id -> decoded byte string table for G3 exact reply-token preservation.
struct VocabTable {
    std::vector<std::string> pieces;
    std::vector<uint8_t> is_special;

    bool ready() const { return !pieces.empty(); }
    int size() const { return static_cast<int>(pieces.size()); }

    void clear() {
        pieces.clear();
        is_special.clear();
    }

    // Direct test/programmatic injection of decoded pieces (raw UTF-8 byte strings).
    void set_pieces(std::vector<std::string> decoded_pieces, std::vector<uint8_t> special_flags = {}) {
        pieces = std::move(decoded_pieces);
        is_special = std::move(special_flags);
        if (is_special.size() < pieces.size()) is_special.resize(pieces.size(), 0);
    }

    bool decode_span(const int32_t* ids, size_t n, std::string& out) const {
        out.clear();
        if (pieces.empty()) return false;
        for (size_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || static_cast<size_t>(id) >= pieces.size()) return false;
            out.append(pieces[static_cast<size_t>(id)]);
        }
        return true;
    }

    // Load directly from a GGUF v3 file (`tokenizer.ggml.tokens`, `tokenizer.ggml.model`, `tokenizer.ggml.token_type`)
    // via a streaming header scan (no full file mmap, ~15 ms for 120K vocab).
    bool load_from_gguf(const std::string& path) {
        clear();
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        auto rd = [&](void* dst, size_t n) -> bool { return std::fread(dst, 1, n, f) == n; };
        auto skip = [&](uint64_t n) -> bool {
#ifdef _WIN32
            return _fseeki64(f, static_cast<__int64>(n), SEEK_CUR) == 0;
#else
            return fseeko(f, static_cast<off_t>(n), SEEK_CUR) == 0;
#endif
        };
        auto rd_str = [&](std::string& s) -> bool {
            uint64_t n = 0;
            if (!rd(&n, 8) || n > (64ull << 20)) return false;
            s.resize(static_cast<size_t>(n));
            return n == 0 || rd(&s[0], static_cast<size_t>(n));
        };
        auto scalar_sz = [](uint32_t vt) -> size_t {
            switch (vt) {
                case 0: case 1: case 7: return 1;
                case 2: case 3: return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: return 0;
            }
        };
        auto skip_val = [&](auto&& self, uint32_t vt) -> bool {
            if (vt == 8) {
                uint64_t len = 0;
                return rd(&len, 8) && len <= (64ull << 20) && skip(len);
            }
            if (vt == 9) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
                const size_t ssz = scalar_sz(et);
                if (ssz > 0) return skip(cnt * ssz);
                for (uint64_t i = 0; i < cnt; ++i)
                    if (!self(self, et)) return false;
                return true;
            }
            const size_t ssz = scalar_sz(vt);
            return ssz > 0 && skip(ssz);
        };

        uint32_t magic = 0, ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!rd(&magic, 4) || !rd(&ver, 4) || !rd(&n_tensors, 8) || !rd(&n_kv, 8) || magic != 0x46554747u) {
            std::fclose(f);
            return false;
        }
        static const std::string kKeyModel("tokenizer.ggml.model");
        static const std::string kKeyTokens("tokenizer.ggml.tokens");
        static const std::string kKeyTokenType("tokenizer.ggml.token_type");
        std::string tok_model = "gpt2";
        std::vector<std::string> raw_tokens;
        std::vector<int32_t> tok_types;
        for (uint64_t k = 0; k < n_kv; ++k) {
            std::string key;
            uint32_t vt = 0;
            if (!rd_str(key) || !rd(&vt, 4)) break;
            if (key == kKeyModel && vt == 8) {
                if (!rd_str(tok_model)) break;
            } else if (key == kKeyTokens && vt == 9) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!rd(&et, 4) || !rd(&cnt, 8)) break;
                if (et == 8 && cnt <= (1ull << 21)) {
                    raw_tokens.resize(static_cast<size_t>(cnt));
                    bool ok = true;
                    for (uint64_t i = 0; i < cnt; ++i) {
                        if (!rd_str(raw_tokens[static_cast<size_t>(i)])) { ok = false; break; }
                    }
                    if (!ok) { raw_tokens.clear(); break; }
                } else {
                    for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(skip_val, et)) break;
                }
            } else if (key == kKeyTokenType && vt == 9) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!rd(&et, 4) || !rd(&cnt, 8)) break;
                if ((et == 4 || et == 5) && cnt <= (1ull << 21)) {
                    tok_types.resize(static_cast<size_t>(cnt));
                    if (!rd(tok_types.data(), static_cast<size_t>(cnt) * 4)) { tok_types.clear(); break; }
                } else {
                    const size_t ssz = scalar_sz(et);
                    if (ssz > 0) { if (!skip(cnt * ssz)) break; }
                    else { for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(skip_val, et)) break; }
                }
            } else {
                if (!skip_val(skip_val, vt)) break;
            }
        }
        std::fclose(f);
        if (raw_tokens.empty()) return false;
        const bool is_gpt2 = (tok_model == "gpt2" || tok_model == "bpe");
        pieces.resize(raw_tokens.size());
        is_special.assign(raw_tokens.size(), 0);
        for (size_t i = 0; i < raw_tokens.size(); ++i) {
            // Token type 3 = control/special, 4 = user-defined special tag
            const bool sp = (i < tok_types.size() && (tok_types[i] == 3 || tok_types[i] == 4));
            is_special[i] = sp ? 1 : 0;
            pieces[i] = detail::decode_vocab_piece(raw_tokens[i], is_gpt2, sp);
        }
        return true;
    }

    // Load from legacy `.strata` embedded `tokenizer.hf.json` string.
    bool load_from_hf_tokenizer_json(const std::string& json_text) {
        clear();
        if (json_text.empty()) return false;
        try {
            const JVal root = json_parse(json_text);
            int max_id = -1;
            const JVal* model = root.get("model");
            const JVal* vocab = model ? model->get("vocab") : nullptr;
            if (vocab && vocab->t == JVal::Obj) {
                for (const auto& kv : vocab->o) {
                    const int id = static_cast<int>(kv.second.i());
                    if (id > max_id) max_id = id;
                }
            }
            const JVal* added = root.get("added_tokens");
            if (added && added->t == JVal::Arr) {
                for (const auto& item : added->a) {
                    const JVal* idv = item.get("id");
                    if (idv) {
                        const int id = static_cast<int>(idv->i());
                        if (id > max_id) max_id = id;
                    }
                }
            }
            if (max_id < 0 || max_id > (1 << 21)) return false;
            pieces.assign(static_cast<size_t>(max_id + 1), std::string());
            is_special.assign(static_cast<size_t>(max_id + 1), 0);
            if (vocab && vocab->t == JVal::Obj) {
                for (const auto& kv : vocab->o) {
                    const int id = static_cast<int>(kv.second.i());
                    if (id >= 0 && id <= max_id) {
                        pieces[static_cast<size_t>(id)] = detail::decode_vocab_piece(kv.first, true, false);
                    }
                }
            }
            if (added && added->t == JVal::Arr) {
                for (const auto& item : added->a) {
                    const JVal* idv = item.get("id");
                    const JVal* cv = item.get("content");
                    if (idv && cv) {
                        const int id = static_cast<int>(idv->i());
                        if (id >= 0 && id <= max_id) {
                            const JVal* spv = item.get("special");
                            const bool sp = spv ? spv->b : true;
                            is_special[static_cast<size_t>(id)] = sp ? 1 : 0;
                            pieces[static_cast<size_t>(id)] = detail::decode_vocab_piece(cv->str(), true, sp);
                        }
                    }
                }
            }
            return true;
        } catch (...) {
            clear();
            return false;
        }
    }

    // Auto-load from either a GGUF file or a legacy `.strata` file.
    bool load_from_model_file(const std::string& path) {
        if (is_gguf_file(path)) return load_from_gguf(path);
        strata::artifact::StrataFileReader rd;
        std::string err;
        if (!rd.open(path, err)) return false;
        try {
            const JVal m = json_parse(rd.manifest_json());
            if (const JVal* tj = m.get("tokenizer_json")) return load_from_hf_tokenizer_json(tj->str());
        } catch (...) {
        }
        return false;
    }
};

inline bool exact_reply_tokens_env_on() {
    const char* e = std::getenv("HY4_EXACT_REPLY_TOKENS");
    return e == nullptr || std::strcmp(e, "0") != 0;
}

struct ReplyTurnRecord {
    std::vector<int32_t> prompt_key;  // exact prefix key IDs [0..prompt_len) (includes G4 image hash IDs!)
    std::vector<int32_t> reply_ids;   // exact emitted reply token IDs (stop token stripped)
    std::string reply_text;           // exact decoded byte string of reply_ids
    uint64_t prefix_hash = 0;
};

/// Bounded exact-reply-token ledger (Plan 2 G3):
/// Records every generated turn's exact token IDs and decoded text, and splices those exact
/// resident reply tokens back into follow-up prompts whenever client/server re-tokenization
/// changed BPE boundaries without changing a single byte of text.
class ReplyTokenLedger {
public:
    static constexpr size_t kMaxEntries = 64;

    void clear() { recs_.clear(); }
    size_t size() const { return recs_.size(); }

    static uint64_t hash_prefix(const int32_t* p, size_t n) {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint32_t>(p[i]);
            h *= 1099511628211ull;
        }
        return h;
    }

    void record(const std::vector<int32_t>& prompt_key_ids, const int32_t* reply_toks, size_t reply_len,
                int32_t eos_id, int32_t eot_id, const VocabTable& vocab) {
        if (!vocab.ready() || prompt_key_ids.empty() || !reply_toks || reply_len == 0) return;
        // Strip trailing stop tokens (EOS / EOT) because templates re-emit their own turn delimiter on the next turn.
        while (reply_len > 0 && (reply_toks[reply_len - 1] == eos_id || reply_toks[reply_len - 1] == eot_id)) {
            --reply_len;
        }
        if (reply_len == 0) return;

        std::string text;
        if (!vocab.decode_span(reply_toks, reply_len, text) || text.empty()) return;

        const uint64_t ph = hash_prefix(prompt_key_ids.data(), prompt_key_ids.size());
        // Deduplicate / refresh existing record for the same prompt prefix + reply
        for (size_t i = 0; i < recs_.size(); ++i) {
            if (recs_[i].prefix_hash == ph && recs_[i].prompt_key == prompt_key_ids) {
                recs_[i].reply_ids.assign(reply_toks, reply_toks + reply_len);
                recs_[i].reply_text = std::move(text);
                // Move to back (MRU)
                if (i + 1 < recs_.size()) {
                    ReplyTurnRecord tmp = std::move(recs_[i]);
                    recs_.erase(recs_.begin() + static_cast<long>(i));
                    recs_.push_back(std::move(tmp));
                }
                return;
            }
        }
        if (recs_.size() >= kMaxEntries) recs_.erase(recs_.begin());
        ReplyTurnRecord r;
        r.prompt_key = prompt_key_ids;
        r.reply_ids.assign(reply_toks, reply_toks + reply_len);
        r.reply_text = std::move(text);
        r.prefix_hash = ph;
        recs_.push_back(std::move(r));
    }

    /// Canonicalize re-tokenized assistant replies inside `model_ids` and `key_ids` (must have equal length).
    /// When `max_prompt_tokens > 0`, skip any splice that would grow `model_ids.size()` past `max_prompt_tokens`.
    /// Returns the number of reply spans spliced back to their exact original generated tokens.
    int canonicalize(std::vector<int32_t>& model_ids, std::vector<int32_t>& key_ids,
                     const VocabTable& vocab, int32_t vocab_size, int* out_replaced_tokens = nullptr,
                     size_t max_prompt_tokens = 0) const {
        if (out_replaced_tokens) *out_replaced_tokens = 0;
        if (!vocab.ready() || recs_.empty() || model_ids.size() != key_ids.size()) return 0;

        int splices = 0;
        int replaced_toks = 0;
        size_t min_prompt_len = 0;
        // Walk forward through multi-turn conversation chains (Turn 1 -> Turn 2 -> ... -> Turn N)
        for (int pass = 0; pass < 32; ++pass) {
            // Find the earliest matching turn record whose prompt_key matches key_ids[0..plen) and plen > min_prompt_len
            int best_idx = -1;
            size_t best_plen = SIZE_MAX;
            for (size_t i = 0; i < recs_.size(); ++i) {
                const ReplyTurnRecord& rec = recs_[i];
                const size_t plen = rec.prompt_key.size();
                if (plen <= min_prompt_len || plen >= key_ids.size()) continue;
                if (plen >= best_plen) continue;
                if (std::equal(rec.prompt_key.begin(), rec.prompt_key.end(), key_ids.begin())) {
                    best_plen = plen;
                    best_idx = static_cast<int>(i);
                }
            }
            if (best_idx < 0) break;

            const ReplyTurnRecord& rec = recs_[static_cast<size_t>(best_idx)];
            const size_t pos = rec.prompt_key.size();
            min_prompt_len = pos;

            // Already exact token-for-token? Great — advance past this turn to check later turns in the chain!
            const size_t rlen = rec.reply_ids.size();
            if (pos + rlen <= model_ids.size() &&
                std::equal(rec.reply_ids.begin(), rec.reply_ids.end(), model_ids.begin() + static_cast<long>(pos)) &&
                std::equal(rec.reply_ids.begin(), rec.reply_ids.end(), key_ids.begin() + static_cast<long>(pos))) {
                continue;
            }

            // Decode incoming tokens starting at `pos` until byte length reaches `rec.reply_text.size()`.
            // Stop immediately if we hit a synthetic vision key ID (>= vocab_size) or out-of-vocab ID.
            std::string decoded;
            decoded.reserve(rec.reply_text.size() + 32);
            size_t j = pos;
            bool aborted = false;
            while (j < model_ids.size() && decoded.size() < rec.reply_text.size()) {
                if (key_ids[j] >= vocab_size || model_ids[j] < 0 || model_ids[j] >= vocab.size()) {
                    aborted = true;
                    break;
                }
                decoded.append(vocab.pieces[static_cast<size_t>(model_ids[j])]);
                ++j;
            }
            if (!aborted && j > pos && decoded == rec.reply_text) {
                const size_t old_span = j - pos;
                if (max_prompt_tokens > 0 && model_ids.size() + rlen > max_prompt_tokens + old_span) {
                    continue;
                }
                model_ids.erase(model_ids.begin() + static_cast<long>(pos), model_ids.begin() + static_cast<long>(j));
                model_ids.insert(model_ids.begin() + static_cast<long>(pos), rec.reply_ids.begin(), rec.reply_ids.end());
                key_ids.erase(key_ids.begin() + static_cast<long>(pos), key_ids.begin() + static_cast<long>(j));
                key_ids.insert(key_ids.begin() + static_cast<long>(pos), rec.reply_ids.begin(), rec.reply_ids.end());
                ++splices;
                replaced_toks += static_cast<int>(old_span);
            }
        }
        if (out_replaced_tokens) *out_replaced_tokens = replaced_toks;
        return splices;
    }

private:
    std::vector<ReplyTurnRecord> recs_;
};

// ============================================================================
// G4: Image-Hash Prefix Reuse (Pixels + Grid + Vision Config -> Synthetic Key IDs)
// ============================================================================

inline uint64_t splitmix64_mix(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/// Strong 64-bit content + grid + vision-config hash of one prepared picture.
/// Deliberately NEVER hashes `rec.file` (server writes a fresh random temp path per request).
inline uint64_t hash_image_rec(const ImageRec& rec, const VitCfg& cfg, int64_t image_max_pixels) noexcept {
    uint64_t h = 0x485934494D473034ULL;  // "HY4IMG04"
    auto mix_u64 = [&](uint64_t v) {
        h ^= splitmix64_mix(v);
        h *= 1099511628211ULL;
    };
    const int oh = rec.h / 32;
    const int ow = rec.w / 32;
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(rec.h)));
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(rec.w)));
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(oh)));
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(ow)));
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(cfg.patch)));
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(cfg.merge)));
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(cfg.hidden)));
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(cfg.out_hidden)));
    mix_u64(static_cast<uint64_t>(image_max_pixels));
    mix_u64(static_cast<uint64_t>(rec.rgb.size()));
    // Hash pixel payload in fast 8-byte blocks + tail bytes
    const uint8_t* p = rec.rgb.data();
    const size_t n = rec.rgb.size();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 1099511628211ULL;
    }
    for (; i < n; ++i) {
        h = (h ^ static_cast<uint64_t>(p[i])) * 1099511628211ULL;
    }
    return splitmix64_mix(h);
}

/// Deterministic synthetic vision prefix key ID strictly above vocab_size (signed int32_t positive range).
inline int32_t make_vision_prefix_id(uint64_t img_hash, int tok_idx, int32_t vocab_size) noexcept {
    const uint32_t base = static_cast<uint32_t>(std::max<int32_t>(vocab_size, 1));
    const uint32_t span = static_cast<uint32_t>(INT32_MAX) - base;
    if (span == 0u) return INT32_MAX;
    const uint64_t x = splitmix64_mix(img_hash ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok_idx)) * 0x9E3779B97F4A7C15ULL));
    return static_cast<int32_t>(base + static_cast<uint32_t>(x % static_cast<uint64_t>(span)));
}

/// Build the prefix-matching key vector `out_key_ids` (same length as `expanded_ids`) where every text
/// token keeps its real token ID and every image span `k` position `t` gets `make_vision_prefix_id(img_hashes[k], t, vocab_size)`.
inline bool build_prefix_key_ids(const std::vector<int32_t>& expanded_ids, int image_token,
                                 const std::vector<ImageRec>& recs, const std::vector<uint64_t>& img_hashes,
                                 int32_t vocab_size, std::vector<int32_t>& out_key_ids,
                                 std::vector<ImageSpan>& out_spans, RopePos& out_pos, std::string& err) {
    out_key_ids = expanded_ids;
    out_spans.clear();
    out_pos = RopePos{};
    if (recs.empty()) return true;
    if (recs.size() != img_hashes.size()) {
        err = "image hash count mismatch";
        return false;
    }
    if (!build_image_spans(expanded_ids, image_token, recs, out_spans, out_pos, err)) return false;
    for (size_t k = 0; k < out_spans.size(); ++k) {
        const ImageSpan& sp = out_spans[k];
        const uint64_t ih = img_hashes[k];
        for (int t = 0; t < sp.n; ++t) {
            out_key_ids[static_cast<size_t>(sp.start + t)] = make_vision_prefix_id(ih, t, vocab_size);
        }
    }
    return true;
}

/// Clamp a prefix reuse boundary `start` so it NEVER splits inside an image span and always keeps >= 1 tail token.
inline int clamp_prefix_for_images(int start, const std::vector<ImageSpan>& spans, int prompt_len) noexcept {
    if (start <= 0 || prompt_len <= 1) return 0;
    int c = std::min(start, prompt_len - 1);
    for (const ImageSpan& sp : spans) {
        const int end_pos = sp.start + sp.n;
        if (c > sp.start && c < end_pos) {
            c = sp.start;
            break;
        }
    }
    return std::max(0, c);
}

/// Clamp + align (e.g. align=4 for SYCL IndexPool ring rewind) without ever landing inside an image span.
inline int align_prefix_for_images(int start, const std::vector<ImageSpan>& spans, int prompt_len, int align) noexcept {
    int c = clamp_prefix_for_images(start, spans, prompt_len);
    if (align > 1) {
        c = (c / align) * align;
        // Re-check: rounding down might have stepped into the tail of a preceding image span!
        for (const ImageSpan& sp : spans) {
            const int end_pos = sp.start + sp.n;
            if (c > sp.start && c < end_pos) {
                c = (sp.start / align) * align;
                // Re-scan in case multiple adjacent images exist
                return align_prefix_for_images(c, spans, prompt_len, align);
            }
        }
    }
    return std::max(0, c);
}

/// Return how many images still need ViT encoding (i.e. span ends strictly after `start`).
inline int count_uncached_images(const std::vector<ImageSpan>& spans, int start) noexcept {
    int n = 0;
    for (const ImageSpan& sp : spans) {
        if (sp.start + sp.n > start) ++n;
    }
    return n;
}

}  // namespace hy4
