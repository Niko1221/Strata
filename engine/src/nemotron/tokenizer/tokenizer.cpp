// tokenizer: GPT-2 byte-level BPE of the Nemotron 3.5 Lightning GGUF
// src/nemotron/nemotron_tokenizer.cpp - GPT-2 byte-level BPE of the Nemotron 3.5 Lightning GGUF
// (tokenizer.ggml.model = gpt2, pre = pixtral -> tekken-like pre-split + ignore_merges, as llama.cpp's
// LLAMA_VOCAB_PRE_TYPE_TEKKEN branch).  The vocabulary arrays are read straight from the GGUF header: the shared
// MetaValue keeps only a sample of huge string arrays, so the tokenizer scans the kv section itself.
#include "tokenizer/tokenizer.hpp"

#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nemotron {

namespace {

std::string utf8_enc(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s += (char)cp;
    } else if (cp < 0x800) {
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 0x3F));
    } else {
        s += (char)(0xE0 | (cp >> 12));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    }
    return s;
}

struct KvScanner {
    std::ifstream f;
    uint64_t n_kv = 0;
    uint64_t n_tensors = 0;
    std::vector<std::string> tokens, merges;
    std::string model, pre;

    explicit KvScanner(const std::string& path) : f(path, std::ios::binary) {
        if (!f) throw std::runtime_error("cannot open " + path);
    }
    template <class T>
    T rd() {
        T v;
        f.read(reinterpret_cast<char*>(&v), sizeof(T));
        return v;
    }
    std::string rd_str() {
        const uint64_t n = rd<uint64_t>();
        if (n > (1ull << 28)) throw std::runtime_error("GGUF: implausible string length");
        std::string s((size_t)n, '\0');
        if (n) f.read(&s[0], (std::streamsize)n);
        return s;
    }
    void skip(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: f.seekg(1, std::ios::cur); break;
            case 2: case 3: f.seekg(2, std::ios::cur); break;
            case 4: case 5: case 6: f.seekg(4, std::ios::cur); break;
            case 10: case 11: case 12: f.seekg(8, std::ios::cur); break;
            case 8: { const uint64_t n = rd<uint64_t>(); f.seekg((std::streamoff)n, std::ios::cur); break; }
            case 9: {
                const uint32_t et = rd<uint32_t>();
                const uint64_t n = rd<uint64_t>();
                for (uint64_t i = 0; i < n; ++i) skip(et);
                break;
            }
            default: throw std::runtime_error("GGUF: bad kv value type");
        }
    }
    std::vector<std::string> rd_arr() {
        const uint32_t et = rd<uint32_t>();
        const uint64_t n = rd<uint64_t>();
        std::vector<std::string> out;
        if (et == 8) {
            out.reserve((size_t)n);
            for (uint64_t i = 0; i < n; ++i) out.push_back(rd_str());
        } else {
            for (uint64_t i = 0; i < n; ++i) skip(et);
        }
        return out;
    }
    bool read() {
        char magic[4];
        f.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) return false;
        rd<uint32_t>();
        n_tensors = rd<uint64_t>();
        n_kv = rd<uint64_t>();
        for (uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = rd_str();
            const uint32_t t = rd<uint32_t>();
            if (key == "tokenizer.ggml.tokens" && t == 9) tokens = rd_arr();
            else if (key == "tokenizer.ggml.merges" && t == 9) merges = rd_arr();
            else if (key == "tokenizer.ggml.model" && t == 8) model = rd_str();
            else if (key == "tokenizer.ggml.pre" && t == 8) pre = rd_str();
            else skip(t);
        }
        return true;
    }
};

std::vector<std::string> split_utf8(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        size_t len = c < 0x80 ? 1 : (c < 0xE0 ? 2 : (c < 0xF0 ? 3 : 4));
        if (i + len > s.size()) len = 1;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

}  // namespace

std::string Tokenizer::init(const GgufFile& f) {
    *this = Tokenizer{};
    try {
        KvScanner sc(f.path());
        if (!sc.read()) return "nemotron tokenizer: " + f.path() + " is not a GGUF";
        if (sc.model != "gpt2") return "nemotron tokenizer: unsupported tokenizer.ggml.model '" + sc.model + "'";
        if (sc.tokens.empty()) return "nemotron tokenizer: tokenizer.ggml.tokens is missing";
        id_to_piece_ = std::move(sc.tokens);
        piece_to_id_.reserve(id_to_piece_.size() * 2);
        for (size_t i = 0; i < id_to_piece_.size(); ++i) piece_to_id_.emplace(id_to_piece_[i], (int32_t)i);
        merge_rank_.reserve(sc.merges.size() * 2);
        for (size_t i = 0; i < sc.merges.size(); ++i) merge_rank_.emplace(sc.merges[i], (int32_t)i);

        // GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to U+0100..
        bool used[256] = {};
        for (int b = '!'; b <= '~'; ++b) used[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) used[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) used[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = used[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            std::string ch = utf8_enc(cp);
            byte_to_char_[(uint8_t)b] = ch;
            char_to_byte_[ch] = (uint8_t)b;
        }
        return {};
    } catch (const std::exception& e) {
        return std::string("nemotron tokenizer: ") + e.what();
    }
}

void Tokenizer::presplit(const std::string& text, std::vector<std::string>& out) const {
    // Simplified tekken/pixtral pre-split: letters (any non-ASCII counts as a letter), one digit per piece,
    // punctuation runs, whitespace runs, newline runs; a single space glues to the following word/punctuation.
    const size_t n = text.size();
    size_t i = 0;
    auto sp = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v'; };
    auto let = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; };
    auto dig = [](unsigned char c) { return c >= '0' && c <= '9'; };
    while (i < n) {
        const unsigned char c = (unsigned char)text[i];
        if (c == '\n' || c == '\r') {
            size_t j = i;
            while (j < n && (text[j] == '\n' || text[j] == '\r')) ++j;
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (sp(c)) {
            size_t j = i;
            while (j < n && sp((unsigned char)text[j]) && text[j] != '\n' && text[j] != '\r') ++j;
            if (j == i + 1 && c == ' ' && j < n && !sp((unsigned char)text[j])) {
                // one space before the next token
                if (let((unsigned char)text[j])) {
                    size_t e = j;
                    while (e < n && let((unsigned char)text[e])) ++e;
                    out.push_back(text.substr(i, e - i));
                    i = e;
                    continue;
                }
                if (!dig((unsigned char)text[j])) {
                    size_t e = j;
                    while (e < n && !sp((unsigned char)text[e]) && !let((unsigned char)text[e]) && !dig((unsigned char)text[e])) ++e;
                    out.push_back(text.substr(i, e - i));
                    i = e;
                    continue;
                }
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (let(c)) {
            size_t e = i;
            while (e < n && let((unsigned char)text[e])) ++e;
            out.push_back(text.substr(i, e - i));
            i = e;
            continue;
        }
        if (dig(c)) {
            out.push_back(text.substr(i, 1));
            ++i;
            continue;
        }
        size_t e = i;
        while (e < n && !sp((unsigned char)text[e]) && !let((unsigned char)text[e]) && !dig((unsigned char)text[e])) ++e;
        out.push_back(text.substr(i, e - i));
        i = e;
    }
}

std::vector<int32_t> Tokenizer::encode_piece(const std::string& piece) const {
    std::string enc;
    enc.reserve(piece.size() * 2);
    for (unsigned char ch : piece) enc += byte_to_char_.at(ch);
    auto whole = piece_to_id_.find(enc);
    if (whole != piece_to_id_.end()) return {whole->second};   // ignore_merges

    std::vector<std::string> syms = split_utf8(enc);
    while (syms.size() > 1) {
        int32_t best = INT32_MAX;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            const std::string key = syms[i] + " " + syms[i + 1];
            auto it = merge_rank_.find(key);
            if (it != merge_rank_.end() && it->second < best) {
                best = it->second;
                best_i = i;
            }
        }
        if (best == INT32_MAX) break;
        const std::string key = syms[best_i] + " " + syms[best_i + 1];
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
            if (i + 1 < syms.size() && syms[i] + " " + syms[i + 1] == key) {
                next.push_back(syms[i] + syms[i + 1]);
                i += 2;
            } else {
                next.push_back(syms[i]);
                ++i;
            }
        }
        syms.swap(next);
    }
    std::vector<int32_t> ids;
    ids.reserve(syms.size());
    for (const auto& s : syms) {
        auto it = piece_to_id_.find(s);
        if (it != piece_to_id_.end()) ids.push_back(it->second);
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<std::string> pieces;
    presplit(text, pieces);
    std::vector<int32_t> out;
    for (const auto& p : pieces) {
        auto ids = encode_piece(p);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

std::string Tokenizer::piece_bytes(int32_t id) const {
    if (id < 0 || (size_t)id >= id_to_piece_.size()) return {};
    std::string out;
    for (const auto& ch : split_utf8(id_to_piece_[(size_t)id])) {
        auto it = char_to_byte_.find(ch);
        if (it != char_to_byte_.end()) out += (char)it->second;
        else out += ch;
    }
    return out;
}

int32_t Tokenizer::token_id(const std::string& piece) const {
    auto it = piece_to_id_.find(piece);
    return it == piece_to_id_.end() ? -1 : it->second;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += piece_bytes(id);
    return out;
}

}  // namespace strata::nemotron
