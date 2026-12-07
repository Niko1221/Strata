// q4_cvec.hpp - the control vector (--control-vector-scaled ...) for strata-q4-lite: the loader of the generic engine
// (program/generate.cpp `load_control_vectors`, llama.cpp's `common_control_vector_load` with the projection-mode patch)
// into the tables of kernels/cvec.hpp, which q4_engine.cu applies after every steered layer's FFN write on all hc streams.
//
//   project:  h <- h - s_l (h . v_l) v_l        add:  h <- h + d_l
//
// Same flags and the same semantics as strata.exe, so one vector file serves the GGUF packs and the .strata builds.
// A served request switches it with the GEN key cvec=0|1 (absent = on); the engine starts with it on.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cvec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

struct Q4CvecOpts {
    std::vector<std::pair<std::string, float>> files;   // --control-vector-scaled FILE:SCALE (repeatable), --control-vector FILE (scale 1)
    int first = 0, last = 0;                            // --control-vector-layer-range A B (0 0: every layer that has a direction)
    int mode = 0;                                       // --cvec-mode project (0) | add (1)
    int single = -1;                                    // --cvec-dir single:L (project only): layer L's direction on every steered layer
    int combine = 0;                                    // --cvec-combine sum (0) | separate (1: one projection per file, project only)
    bool any() const { return !files.empty(); }
};

// "FILE:SCALE" (the last colon that is followed by a number; a Windows drive letter stays in the path)
inline bool q4_cvec_parse_scaled(const std::string& v, Q4CvecOpts& o, std::string& err) {
    const size_t c = v.find_last_of(':');
    if (c == std::string::npos || c == 0 || c + 1 >= v.size()) { err = "--control-vector-scaled FILE:SCALE, got " + v; return false; }
    char* e = nullptr;
    const double s = std::strtod(v.c_str() + c + 1, &e);
    if (*e || !std::isfinite(s)) { err = "--control-vector-scaled: bad scale in " + v; return false; }
    o.files.emplace_back(v.substr(0, c), static_cast<float>(s));
    return true;
}

inline bool q4_cvec_parse_combine(const std::string& v, Q4CvecOpts& o, std::string& err) {
    if (v == "sum") { o.combine = 0; return true; }
    if (v == "separate") { o.combine = 1; return true; }
    err = "--cvec-combine sum|separate, got " + v;
    return false;
}

inline bool q4_cvec_parse_dir(const std::string& v, Q4CvecOpts& o, std::string& err) {
    if (v == "per-layer") { o.single = -1; return true; }
    if (v.rfind("single:", 0) == 0) {
        char* e = nullptr;
        const long l = std::strtol(v.c_str() + 7, &e, 10);
        if (!*e && l >= 1) { o.single = static_cast<int>(l); return true; }
    }
    err = "--cvec-dir per-layer|single:L, got " + v;
    return false;
}

// Load, combine and upload.  `summary` is the INFO word (project:8-33), empty when no vector was asked for.
inline bool q4_cvec_load(const Q4CvecOpts& o, int n_layers, int n_embd, int hc, std::string& summary, std::string& err) {
    summary.clear();
    if (!o.any()) return true;
    const int64_t L = n_layers, N = n_embd;
    if (o.combine == 1 && o.mode != 0) { err = "--cvec-combine separate needs --cvec-mode project"; return false; }
    const int64_t R = o.combine == 1 ? static_cast<int64_t>(o.files.size()) : 1;   // separate: one direction per file
    std::vector<float> data(static_cast<size_t>(L * N), 0.0f), each(R > 1 ? static_cast<size_t>(R * L * N) : 0, 0.0f);
    std::vector<bool> have(static_cast<size_t>(L), false), have_each(R > 1 ? static_cast<size_t>(R * L) : 0, false);
    int64_t fj = -1;
    for (const auto& [path, scale] : o.files) {
        ++fj;
        try {
            strata::GgufFile f(path);
            const strata::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") { err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')"; return false; }
            const strata::MetaValue* hint = f.get("controlvector.model_hint");
            if (hint != nullptr && hint->s != "qwen4exp")
                std::fprintf(stderr, "q4-lite: %s was made for '%s', not qwen4exp\n", path.c_str(), hint->s.c_str());
            int found = 0;
            for (const strata::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != static_cast<uint64_t>(N)) { err = path + ": " + t.name + " must be " + std::to_string(N) + " f32"; return false; }
                const uint64_t need = static_cast<uint64_t>(N) * sizeof(float);
                const uint64_t payload = f.file_size() >= f.data_start() ? f.file_size() - f.data_start() : 0;
                if (t.offset > payload || need > payload - t.offset) { err = path + ": " + t.name + " is truncated"; return false; }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                for (int64_t j = 0; j < N; ++j) data[static_cast<size_t>(l * N + j)] += scale * src[j];
                if (R > 1) {
                    for (int64_t j = 0; j < N; ++j) each[static_cast<size_t>((fj * L + l) * N + j)] = scale * src[j];
                    have_each[static_cast<size_t>(fj * L + l)] = true;
                }
                have[static_cast<size_t>(l)] = true;
                ++found;
            }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int first = o.first <= 0 ? 1 : o.first;
    const int last = (o.last <= 0 || o.last >= L) ? static_cast<int>(L) - 1 : o.last;
    const int single = o.mode == 0 ? o.single : -1;
    if (single >= 0 && (single >= L || !have[static_cast<size_t>(single)])) { err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer"; return false; }
    std::vector<float> dir(static_cast<size_t>(L * R * N), 0.0f), s(static_cast<size_t>(L * R), 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last && R > 1; ++l) {   // separate: row l*R + j is file j's unit direction, s its norm
        const int64_t src = single >= 0 ? single : l;
        bool any = false;
        for (int64_t j = 0; j < R; ++j) {
            if (!have_each[static_cast<size_t>(j * L + src)]) continue;
            const float* d = each.data() + static_cast<size_t>((j * L + src) * N);
            double nrm = 0.0;
            for (int64_t q = 0; q < N; ++q) nrm += static_cast<double>(d[q]) * d[q];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[static_cast<size_t>(l * R + j)] = static_cast<float>(nrm);
            for (int64_t q = 0; q < N; ++q) dir[static_cast<size_t>((l * R + j) * N + q)] = static_cast<float>(d[q] / nrm);
            any = true;
        }
        if (any) ++steered;
    }
    for (int64_t l = first; l <= last && R == 1; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[static_cast<size_t>(src)]) continue;
        const float* d = data.data() + static_cast<size_t>(src * N);
        if (o.mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += static_cast<double>(d[j]) * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[static_cast<size_t>(l)] = static_cast<float>(nrm);
            for (int64_t j = 0; j < N; ++j) dir[static_cast<size_t>(l * N + j)] = static_cast<float>(d[j] / nrm);
        } else {
            s[static_cast<size_t>(l)] = 1.0f;
            std::copy(d, d + N, dir.begin() + static_cast<size_t>(l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!strata::kernels::cvec_upload(dir, s, o.mode, first, last, N, hc, err, static_cast<int>(R))) return false;
    summary = std::string(o.mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) + (single >= 0 ? ":single" + std::to_string(single) : "") +
              (R > 1 ? ":rank" + std::to_string(R) : "");
    const std::string rk = R > 1 ? ", " + std::to_string(R) + " directions per layer" : "";
    std::fprintf(stderr, "q4-lite: control vector mode = %s, dir = %s, layers %d..%d (%d steered)%s\n", o.mode == 0 ? "project" : "add",
                 single >= 0 ? "single" : "per-layer", first, last, steered, rk.c_str());
    return true;
}
