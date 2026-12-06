#pragma once
#include <cmath>
#include <cstdio>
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

// Engine-level default logit bias file loader (e.g. Qwen4 Language Guard):
// Accepts either a binary little-endian float32[vocab] table (.f32) or a text id:value list.
// Values <= -100.0f are converted to -infinity (hard exclusion inside the GPU sampling kernel).
inline bool load_logit_bias_file(const std::string& path, int vocab, std::vector<float>& out, std::string& error) {
    out.clear();
    if (path.empty() || vocab <= 0) { error = "empty logit_bias file path or invalid vocabulary"; return false; }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { error = "cannot open logit_bias file: " + path; return false; }
    const std::streamoff sz = f.tellg();
    f.seekg(0, std::ios::beg);
    const size_t expected_bin = (size_t) vocab * sizeof(float);
    if (sz == (std::streamoff) expected_bin) {
        std::vector<float> bias((size_t) vocab, 0.0f);
        if (!f.read(reinterpret_cast<char*>(bias.data()), (std::streamsize) expected_bin)) {
            error = "failed reading binary logit_bias file: " + path;
            return false;
        }
        int banned = 0;
        for (float& v : bias) {
            if (std::isnan(v)) { error = "NaN in binary logit_bias file: " + path; return false; }
            if (v <= -100.0f) { v = -std::numeric_limits<float>::infinity(); ++banned; }
        }
        if (banned == vocab) { error = "logit_bias file bans the entire vocabulary"; return false; }
        out = std::move(bias);
        return true;
    }
    std::string text((size_t) sz, '\0');
    if (sz > 0 && !f.read(&text[0], (std::streamsize) sz)) {
        error = "failed reading text logit_bias file: " + path;
        return false;
    }
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) text.pop_back();
    return parse_logit_bias(text, vocab, out, error);
}

// Merge engine-default logit bias with an optional per-request bias; -inf dominates.
inline std::vector<float> merge_logit_bias(const std::vector<float>& base, const std::vector<float>& req) {
    if (base.empty()) return req;
    if (req.empty()) return base;
    const size_t n = base.size();
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        if (std::isinf(base[i]) && base[i] < 0) out[i] = base[i];
        else if (std::isinf(req[i]) && req[i] < 0) out[i] = req[i];
        else out[i] = base[i] + req[i];
    }
    return out;
}
} // namespace strata::core
