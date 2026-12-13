#pragma once
#include <bit>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace strata::core {
// Native protocol: logit_bias=id:value,id:value. -100 is a hard exclusion, not a finite penalty.
inline bool parse_logit_bias(const std::string& text, int vocab, std::vector<float>& out, std::string& error) {
    out.clear();
    if (text.empty() || vocab <= 0) { error = "empty logit_bias or invalid vocabulary"; return false; }
    std::vector<float> bias((size_t) vocab, 0.0f);
    std::vector<bool> seen((size_t) vocab, false);
    const char* p = text.c_str();
    int banned = 0;
    for (;;) {
        if (*p < '0' || *p > '9') { error = "invalid logit_bias token ID"; return false; }
        char* end = nullptr;
        const unsigned long id = std::strtoul(p, &end, 10);
        if (*end != ':' || id >= (unsigned long) vocab || seen[id]) {
            error = "logit_bias ID outside vocabulary, duplicated, or missing ':'"; return false;
        }
        p = end + 1;
        const float value = std::strtof(p, &end);
        if (end == p || !std::isfinite(value) || value < -100 || value > 100 || (*end && *end != ',')) {
            error = "invalid logit_bias value (expected -100..100)"; return false;
        }
        seen[id] = true;
        bias[id] = value == -100 ? -std::numeric_limits<float>::infinity() : value;
        banned += value == -100;
        if (!*end) break;
        p = end + 1;
    }
    if (banned == vocab) { error = "logit_bias bans the entire vocabulary"; return false; }
    out = std::move(bias);
    return true;
}

// The suffix selects the format, never the byte count: a valid text row can
// be exactly vocab * 4 bytes. Read once at startup, before accepting requests.
inline bool load_logit_bias_file(const std::string& path, int vocab, std::vector<float>& dst, std::string& error) {
    dst.clear();
    if (vocab <= 0) { error = "invalid logit_bias vocabulary"; return false; }
    std::ifstream file(path, std::ios::binary);
    if (!file) { error = "cannot open logit_bias file"; return false; }
    if (!path.ends_with(".f32") && !path.ends_with(".bin")) {
        std::string text;
        std::getline(file, text);
        if (!file.eof() && !text.empty() && text.back() == '\r') text.pop_back();
        if (file.peek() != std::char_traits<char>::eof() || file.bad() ||
            text.find('\0') != std::string::npos || text.find('\r') != std::string::npos) {
            error = "expected one logit_bias text line"; return false;
        }
        return parse_logit_bias(text, vocab, dst, error);
    }

    static_assert(std::endian::native == std::endian::little &&
                  sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto bytes = std::streamoff(vocab) * 4;
    if (!file.seekg(0, std::ios::end) || file.tellg() != bytes || !file.seekg(0)) {
        error = "expected one little-endian float32 logit_bias per token"; return false;
    }
    std::vector<float> bias((size_t) vocab);
    if (!file.read(reinterpret_cast<char*>(bias.data()), bytes)) {
        error = "cannot read logit_bias file"; return false;
    }
    int banned = 0;
    for (float& value : bias) {
        if (!std::isfinite(value) || value < -100 || value > 100) {
            error = "invalid logit_bias value (expected -100..100)"; return false;
        }
        if (value == -100) { value = -std::numeric_limits<float>::infinity(); ++banned; }
    }
    if (banned == vocab) { error = "logit_bias bans the entire vocabulary"; return false; }
    dst = std::move(bias);
    return true;
}

// Both inputs are validated, with bans already represented as -infinity.
// Finite sums stay finite, even when they happen to equal -100.
inline bool merge_logit_bias(const std::vector<float>& defaults, std::vector<float>& request, std::string& error) {
    if (defaults.empty()) return true;
    if (request.empty()) { request = defaults; return true; }
    if (request.size() != defaults.size()) { error = "logit_bias vocabulary size mismatch"; return false; }
    int available = 0;
    for (size_t i = 0; i < request.size(); ++i) {
        request[i] += defaults[i];
        available += std::isfinite(request[i]);
    }
    if (!available) { error = "combined logit_bias bans the entire vocabulary"; return false; }
    return true;
}
} // namespace strata::core
