// include/strata/core/token_mask.hpp - serve's constrained decoding (serve/constrain.py), the engine's half.
//
// With `mask=1` on GEN/GENI the engine asks the server before every verify window (`MQ` or `MQ d1 ...`) and reads one
// line back:
//   MF                 free: the window as always (drafts, MTP, lookup)
//   MF cut=<id,...>    free, but the accepted tokens end at the first of these ids (the end of thinking)
//   MK <base64>        a one-token window whose head logits outside the mask are set to kMaskedLogit before the
//                      request's own sampler picks; little-endian uint32 words, bit v = token v allowed
//   MKN <n> <b0> ...   a constrained window of up to n rows: row i is the mask for the token after the engine's
//                      i-th draft (the same encoding as MK, one after another). `token_mask=2` engines send
//                      "MQ d1 .. dT-1" and the server answers MKN only when it verified the drafts through the grammar.
// Header-only and backend-neutral.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "strata/kernels/verify_kernels.hpp"  // strata::kernels::kVerifyMaxT

namespace strata::core {

constexpr float kMaskedLogit = -1e30f;   // finite: no inf arithmetic in penalties or softmax

/// Popcount helper (portable across GCC/Clang/MSVC).
inline int mask_popcount32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (int) ((((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#endif
}

/// base64 (standard alphabet, '=' padding) -> little-endian uint32 words. False on a bad character or a length that
/// is not a whole number of 32-bit words.
inline bool mask_b64_words(const char* s, std::vector<uint32_t>& out) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::vector<uint8_t> bytes;
    uint32_t acc = 0;
    int bits = 0;
    for (const char* p = s; *p != '\0' && *p != ' ' && *p != '\r' && *p != '\n'; ++p) {
        if (*p == '=') break;
        const int v = val(*p);
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t) v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back((uint8_t) ((acc >> bits) & 0xFFu));
        }
    }
    if (bytes.size() % 4 != 0) return false;
    out.assign(bytes.size() / 4, 0u);
    for (size_t w = 0; w < out.size(); ++w)
        out[w] = (uint32_t) bytes[4 * w] | ((uint32_t) bytes[4 * w + 1] << 8) | ((uint32_t) bytes[4 * w + 2] << 16) |
                 ((uint32_t) bytes[4 * w + 3] << 24);
    return true;
}

/// Parse the server's reply to MQ (single-row or multi-row).
/// `masked`: true for MK/MKN; `words` holds `rows * n_words` little-endian uint32 words back to back.
/// `cut`: populated on `MF cut=<id,...>`.
inline bool mask_parse_reply_rows(const std::string& line, bool& masked, int& rows,
                                  std::vector<uint32_t>& words, std::vector<int32_t>& cut, std::string& err) {
    masked = false;
    rows = 0;
    words.clear();
    cut.clear();
    if (line.rfind("MKN ", 0) == 0) {
        const char* p = line.c_str() + 4;
        char* e = nullptr;
        const long n = std::strtol(p, &e, 10);
        if (e == p || *e != ' ') { err = "a bad MKN row count"; return false; }
        if (n < 1) { err = "MKN with rows < 1"; return false; }
        if (n > strata::kernels::kVerifyMaxT) { err = "MKN rows above kVerifyMaxT"; return false; }
        p = e + 1;
        std::vector<uint32_t> row;
        int64_t n_words = -1;
        for (int i = 0; i < n; ++i) {
            if (!mask_b64_words(p, row) || row.empty()) { err = "a bad MKN mask row"; return false; }
            if (n_words < 0) n_words = (int64_t) row.size();
            else if ((int64_t) row.size() != n_words) { err = "MKN rows of different widths"; return false; }
            words.insert(words.end(), row.begin(), row.end());
            for (; *p != '\0' && *p != ' '; ++p) {}
            if (i + 1 < n) {
                if (*p != ' ') { err = "MKN with fewer rows than its header"; return false; }
                ++p;
            }
        }
        if (*p != '\0' && *p != '\r' && *p != '\n') { err = "MKN with more rows than its header"; return false; }
        masked = true;
        rows = (int) n;
        return true;
    }
    if (line.rfind("MK ", 0) == 0) {
        if (!mask_b64_words(line.c_str() + 3, words) || words.empty()) { err = "a bad MK mask"; return false; }
        masked = true;
        rows = 1;
        return true;
    }
    if (line == "MF") return true;
    if (line.rfind("MF cut=", 0) == 0) {
        const char* p = line.c_str() + 7;
        while (*p != '\0') {
            char* e = nullptr;
            const long v = std::strtol(p, &e, 10);
            if (e == p || v < 0) { err = "a bad MF cut list"; return false; }
            cut.push_back((int32_t) v);
            p = *e == ',' ? e + 1 : e;
            if (*e != ',' && *e != '\0') { err = "a bad MF cut list"; return false; }
        }
        return true;
    }
    err = "expected MK, MKN or MF after MQ, got: " + line.substr(0, 40);
    return false;
}

inline bool mask_parse_reply(const std::string& line, bool& masked, std::vector<uint32_t>& words,
                             std::vector<int32_t>& cut, std::string& err) {
    int rows = 0;
    if (!mask_parse_reply_rows(line, masked, rows, words, cut, err)) return false;
    if (rows > 1) { err = "MKN with more than one row"; return false; }
    return true;
}

/// Fast CPU popcount of allowed token bits in [0, n_vocab). Used to fail closed on empty masks before launching GPU
/// kernels or sampling.
inline int64_t mask_count_allowed(const uint32_t* words, int64_t n_words, int64_t n_vocab) {
    if (words == nullptr || n_words <= 0 || n_vocab <= 0) return 0;
    const int64_t full_words = n_vocab >> 5;
    const int64_t lim = full_words < n_words ? full_words : n_words;
    int64_t allowed = 0;
    for (int64_t w = 0; w < lim; ++w) allowed += mask_popcount32(words[w]);
    const int rem = (int) (n_vocab & 31);
    if (rem > 0 && full_words < n_words) {
        const uint32_t tail_mask = (1u << rem) - 1u;
        allowed += mask_popcount32(words[full_words] & tail_mask);
    }
    return allowed;
}

/// Host reference: set every token outside the mask to kMaskedLogit; returns how many tokens in [0, n_vocab) are allowed.
inline int64_t mask_apply_row(float* row, int64_t n_vocab, const uint32_t* words, int64_t n_words) {
    int64_t allowed = 0;
    for (int64_t v = 0; v < n_vocab; ++v) {
        const int64_t w = v >> 5;
        if (w < n_words && ((words[w] >> (v & 31)) & 1u)) ++allowed;
        else row[v] = kMaskedLogit;
    }
    return allowed;
}

/// Cap free-window accepted drafts at the first cut id among outv[0..a).
inline int mask_cut_accepted(const int32_t* outv, int a, const std::vector<int32_t>& cut) {
    if (cut.empty()) return a;
    for (int i = 0; i < a; ++i)
        for (const int32_t c : cut)
            if (outv[i] == c) return i;
    return a;
}

/// Whether token v is allowed by the mask row.
inline bool mask_allows(const uint32_t* words, int64_t n_words, int64_t v) {
    return words != nullptr && v >= 0 && (v >> 5) < n_words && (((words[v >> 5] >> (v & 31)) & 1u) != 0u);
}

/// Allowed token with the highest logit (lowest id wins ties); -1 if none.
inline int32_t mask_argmax(const float* row, int64_t n_vocab, const uint32_t* words, int64_t n_words) {
    int32_t best = -1;
    for (int64_t v = 0; v < n_vocab; ++v)
        if (mask_allows(words, n_words, v) && (best < 0 || row[v] > row[best])) best = (int32_t) v;
    return best;
}

}  // namespace strata::core
