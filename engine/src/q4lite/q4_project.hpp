#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "strata/artifact/gguf_reader.hpp"
#include <charconv>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace q4_project {
inline int positive(const std::string& s) {
    int n = 0;
    auto r = std::from_chars(s.data(), s.data() + s.size(), n);
    return r.ec == std::errc{} && r.ptr == s.data() + s.size() && n > 0 ? n : 0;
}
struct Options {
    std::string file;
    int first = 1, last = -1, single = 0;
    bool requested = false, mode_seen = false, range_seen = false, dir_seen = false;
    template<class Next> bool parse(const std::string& a, Next next) {
        requested = true;
        if (a == "--control-vector" && file.empty()) { file = next(); return !file.empty(); }
        if (a == "--cvec-mode") {
            if (mode_seen) return false;
            mode_seen = true;
            return std::string(next()) == "project";
        }
        if (a == "--control-vector-layer-range") {
            if (range_seen) return false;
            range_seen = true;
            first = positive(next()); last = positive(next());
            return first && first <= last;
        }
        if (a != "--cvec-dir" || dir_seen) return false;
        dir_seen = true;
        std::string v = next();
        if (v == "per-layer") { single = 0; return true; }
        return v.rfind("single:", 0) == 0 && (single = positive(v.substr(7))) != 0;
    }
    std::vector<float> load(int layers, int d) {
        if (last == -1) last = layers;
        if (first < 1 || first > last || last > layers || single > layers || d <= 0)
            throw std::runtime_error("invalid trunk range");
        strata::GgufFile f(file);
        auto arch = f.get("general.architecture");
        if (!arch || arch->s != "controlvector" || f.file_size() < f.data_start())
            throw std::runtime_error("expected controlvector GGUF");
        const auto bytes = f.file_size() - f.data_start();
        std::vector<float> out(size_t(last - first + 1) * d);
        for (int l = first; l <= last; ++l) {
            const auto key = "direction." + std::to_string(single ? single : l);
            float* row = out.data() + size_t(l - first) * d;
            bool found = false;
            for (const auto& t : f.tensors()) {
                if (t.name != key) continue;
                if (found || t.type != 0 || t.shape.size() != 1 || t.shape[0] != uint64_t(d) ||
                    t.offset > bytes || sizeof(float) * d > bytes - t.offset)
                    throw std::runtime_error("invalid " + key);
                found = true;
                std::memcpy(row, f.tensor_data(t), sizeof(float) * d);
                double norm = 0;
                for (int j = 0; j < d; ++j) norm += double(row[j]) * row[j];
                if (!(norm > 0) || !std::isfinite(norm)) throw std::runtime_error("bad norm: " + key);
                norm = std::sqrt(norm);
                for (int j = 0; j < d; ++j) row[j] = float(row[j] / norm);
            }
            if (!found) throw std::runtime_error("missing " + key);
        }
        return out;
    }
};
}
