// metal/src/engine/cvec.cpp - Metal host state for control vectors (ESP / --control-vector-scaled).
// Implements the strata::kernels::cvec* API (include/strata/kernels/cvec.hpp) and mirrors live state
// into Window's unified-memory Metal buffers via metal_cvec_bind / metal_cvec_gen / metal_cvec_copy_tables.
#include "strata/kernels/cvec.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::metal_engine {
namespace {
struct MetalCvecHost {
    std::mutex mu;
    strata::kernels::Cvec meta{};
    std::vector<float> dir_host;
    std::vector<float> s_host;
    int on_host = 0;
    int* on_gpu = nullptr;
    float* s_gpu = nullptr;
    uint64_t gen = 0;
};
MetalCvecHost& metal_cvec_host() {
    static MetalCvecHost h;
    return h;
}
}  // namespace

void metal_cvec_bind(int* on_gpu_ptr, float* s_gpu_ptr) {
    auto& h = metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    h.on_gpu = on_gpu_ptr;
    h.s_gpu = s_gpu_ptr;
    if (h.on_gpu) *h.on_gpu = h.on_host;
    if (h.s_gpu && !h.s_host.empty()) std::memcpy(h.s_gpu, h.s_host.data(), h.s_host.size() * sizeof(float));
}

uint64_t metal_cvec_gen() {
    auto& h = metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    return h.gen;
}

void metal_cvec_copy_tables(std::vector<float>& dir, std::vector<float>& s, int& on) {
    auto& h = metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    dir = h.dir_host;
    s = h.s_host;
    on = h.on_host;
}
}  // namespace strata::metal_engine

namespace strata::kernels {

const Cvec& cvec() {
    return strata::metal_engine::metal_cvec_host().meta;
}

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, std::string& err) {
    if (n_embd < 1 || n_embd > 4096 || hc < 1) {
        err = "control vector: unsupported geometry";
        return false;
    }
    if (first < 1 || last < first || (size_t) last >= s.size() || (mode != 0 && mode != 1)) {
        err = "control vector: invalid layer range or mode";
        return false;
    }
    if (s.empty() || dir.size() != s.size() * (size_t) n_embd) {
        err = "control vector: bad table sizes";
        return false;
    }
    for (float a : s) {
        if (!std::isfinite(a)) {
            err = "control vector: non-finite scale";
            return false;
        }
    }
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    h.dir_host = dir;
    h.s_host = s;
    h.on_host = 1;
    if (h.on_gpu) *h.on_gpu = 1;
    if (h.s_gpu && h.meta.steered.size() == s.size()) {
        std::memcpy(h.s_gpu, h.s_host.data(), h.s_host.size() * sizeof(float));
    }
    h.meta.dir = h.dir_host.data();
    h.meta.s = h.s_host.data();
    h.meta.on = &h.on_host;
    h.meta.mode = mode;
    h.meta.first = first;
    h.meta.last = last;
    h.meta.n_embd = n_embd;
    h.meta.hc = hc;
    h.meta.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) h.meta.steered[l] = s[l] != 0.0f;
    ++h.gen;
    return true;
}

bool cvec_replicate(std::string&) { return true; }

void cvec_set_enabled(bool on) {
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    if (!h.meta.loaded()) return;
    const int v = on ? 1 : 0;
    if (v == h.on_host) return;
    h.on_host = v;
    if (h.on_gpu) *h.on_gpu = v;
}

bool cvec_enabled() {
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    return h.meta.loaded() && h.on_host != 0;
}

bool cvec_tables(const float** dir, const float** s, const int** on) {
    auto& h = strata::metal_engine::metal_cvec_host();
    std::lock_guard<std::mutex> lk(h.mu);
    if (!h.meta.loaded()) return false;
    *dir = h.dir_host.data();
    *s = h.s_host.data();
    *on = &h.on_host;
    return true;
}

void cvec_apply(float*, int64_t, int64_t, int64_t, const float*, int64_t, const float*, int64_t, bool, void*) {
    // Dispatched directly inside Metal Window::layer / prompt_chunk / pc_chunk / pc_chunk_multi.
}

}  // namespace strata::kernels
