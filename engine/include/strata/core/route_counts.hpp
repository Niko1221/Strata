// ai-factory: STRATA_ROUTE_COUNTS=<path> counts every routed (layer, expert) pair - on the prompt path and on the
// answer path, on every stage of a layer split - and writes the totals after each request. A restart continues from
// the file when it was written for the same model, so the counts add up over days of real work. Off (the variable
// unset) nothing is counted and nothing below runs.
//
// File: "STRC", uint32 version 1, uint32 layers, uint32 experts, then layers*experts uint64 prompt counts and the same
// for the answer (row-major, layer first), little-endian.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace strata::core::route_counts {

struct State {
    int layers = 0, experts = 0;
    std::unique_ptr<std::atomic<uint64_t>[]> prompt, answer;
};

inline State& state() {
    static State s;
    return s;
}

inline const char* path() {
    static const char* p = [] {
        const char* v = std::getenv("STRATA_ROUTE_COUNTS");
        return (v != nullptr && *v != '\0') ? v : nullptr;
    }();
    return p;
}

inline bool on() { return path() != nullptr && state().layers > 0; }

/// Allocate the counters once, continuing an existing file of the same shape.
inline void init(int layers, int experts) {
    State& s = state();
    if (path() == nullptr || s.layers > 0 || layers <= 0 || experts <= 0) return;
    const size_t n = (size_t) layers * (size_t) experts;
    s.prompt.reset(new std::atomic<uint64_t>[n]);
    s.answer.reset(new std::atomic<uint64_t>[n]);
    for (size_t i = 0; i < n; ++i) {
        s.prompt[i].store(0, std::memory_order_relaxed);
        s.answer[i].store(0, std::memory_order_relaxed);
    }
    if (std::FILE* f = std::fopen(path(), "rb")) {
        char magic[4] = {};
        uint32_t hdr[3] = {};
        std::vector<uint64_t> v(2 * n);
        const bool same = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "STRC", 4) == 0 &&
                          std::fread(hdr, 4, 3, f) == 3 && hdr[0] == 1 && hdr[1] == (uint32_t) layers &&
                          hdr[2] == (uint32_t) experts && std::fread(v.data(), 8, v.size(), f) == v.size();
        std::fclose(f);
        if (same)
            for (size_t i = 0; i < n; ++i) {
                s.prompt[i].store(v[i], std::memory_order_relaxed);
                s.answer[i].store(v[n + i], std::memory_order_relaxed);
            }
        std::fprintf(stderr, "strata serve: routing counts %s %s\n", same ? "continue from" : "start over (another model) at",
                     path());
    } else {
        std::fprintf(stderr, "strata serve: routing counts start at %s\n", path());
    }
    s.experts = experts;
    s.layers = layers;   // last: on() turns true once the counters exist
}

/// Count `n` routed expert ids of one layer (negative or out-of-range ids are skipped).
inline void add(bool prompt, int64_t layer, const int32_t* ids, int64_t n) {
    State& s = state();
    if (s.layers <= 0 || layer < 0 || layer >= s.layers || ids == nullptr) return;
    std::atomic<uint64_t>* row = (prompt ? s.prompt : s.answer).get() + (size_t) layer * (size_t) s.experts;
    for (int64_t i = 0; i < n; ++i)
        if (ids[i] >= 0 && ids[i] < s.experts) row[ids[i]].fetch_add(1, std::memory_order_relaxed);
}

/// Write the totals (atomically: a temporary file, then a rename).
inline void write() {
    if (!on()) return;
    State& s = state();
    const size_t n = (size_t) s.layers * (size_t) s.experts;
    std::vector<uint64_t> v(2 * n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = s.prompt[i].load(std::memory_order_relaxed);
        v[n + i] = s.answer[i].load(std::memory_order_relaxed);
    }
    const std::string tmp = std::string(path()) + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return;
    const uint32_t hdr[3] = {1u, (uint32_t) s.layers, (uint32_t) s.experts};
    bool ok = std::fwrite("STRC", 1, 4, f) == 4 && std::fwrite(hdr, 4, 3, f) == 3 &&
              std::fwrite(v.data(), 8, v.size(), f) == v.size();
    ok = std::fclose(f) == 0 && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path(), ec);
    if (!ok || ec) std::filesystem::remove(tmp, ec);
}

}  // namespace strata::core::route_counts
