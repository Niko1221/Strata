#pragma once
#include "model.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace fnx {
// Fixed for the lifetime of all sessions, caches and captured graphs.
struct Projection {
    int first = 1, last = NL;
    float scale = 1;
    std::vector<float> rows;
    bool selected(int l) const { return !rows.empty() && scale != 0 && first <= l + 1 && l + 1 <= last; }
    void put(int l, const Tensor& t) {
        if (t.type != T_F32 || t.n_dims != 1 || t.ne[0] != N || t.nbytes != N * sizeof(float))
            throw std::runtime_error("expected F32 model-width direction: " + t.name);
        float* v = rows.data() + size_t(l - 1) * N;
        std::memcpy(v, t.data, t.nbytes);
        double norm = 0;
        for (int i = 0; i < N; ++i) norm += double(v[i]) * v[i];
        if (!std::isfinite(norm) || norm <= 0) throw std::runtime_error("invalid direction: " + t.name);
        norm = std::sqrt(norm);
        for (int i = 0; i < N; ++i) v[i] = float(v[i] / norm);
    }
};
inline Projection& projection() { static Projection p; return p; }
inline void parse_projection(int& argc, char** argv) {
    Projection p;
    std::string path;
    bool mode = false, range = false, dir = false;
    int single = 0, out = 1;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + k);
            return argv[i];
        };
        auto index = [](const std::string& s) {
            size_t n; int l = std::stoi(s, &n);
            if (n != s.size() || l < 1 || l > NL) throw std::runtime_error("invalid global layer");
            return l;
        };
        if (k == "--control-vector" || k == "--control-vector-scaled") {
            if (!path.empty()) throw std::runtime_error("one projection file required");
            path = value();
            if (k == "--control-vector-scaled") {
                auto pos = path.rfind(':');
                if (pos == std::string::npos) throw std::runtime_error("expected FILE:SCALE");
                size_t n; p.scale = std::stof(path.substr(pos + 1), &n);
                if (pos + 1 + n != path.size() || !std::isfinite(p.scale)) throw std::runtime_error("invalid scale");
                path.resize(pos);
            }
            if (path.empty()) throw std::runtime_error("empty direction path");
        } else if (k == "--control-vector-layer-range" && !range) {
            range = true; p.first = index(value()); p.last = index(value());
        } else if (k == "--cvec-mode" && !mode && value() == "project") mode = true;
        else if (k == "--cvec-dir" && !dir) {
            dir = true; auto d = value();
            if (!d.compare(0, 7, "single:")) single = index(d.substr(7));
            else if (d != "per-layer") throw std::runtime_error("invalid direction policy");
        } else if (!k.compare(0, 16, "--control-vector") || !k.compare(0, 7, "--cvec-"))
            throw std::runtime_error("unsupported or repeated projection option: " + k);
        else argv[out++] = argv[i];
    }
    if (out == argc) return;
    if (FNX_27B || !mode || path.empty() || p.first > p.last)
        throw std::runtime_error("Flash-Next requires --cvec-mode project, one vector and ordered layers");
    Gguf file(path);
    p.rows.resize(size_t(NL) * N);
    for (int l = p.first; l <= p.last; ++l) p.put(l, file.t("direction." + std::to_string(single ? single : l)));
    projection() = std::move(p);
    argc = out; argv[out] = nullptr;
}
} // namespace fnx
