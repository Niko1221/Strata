#pragma once
// Control vector on the residual stream (Strata control-vector feature ported
// to the dense Q38 runner). Off by default; when a vector is loaded, each
// steered layer applies, after its FFN write:
//   project: h <- h - alpha (h . u) u, u = d_l / |d_l|
//   add:     h <- h + alpha d_l
// Only tensors whose width equals the model hidden size are accepted.
#include "strata/qwen38/admission.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::qwen38 {
namespace cvec_detail {
// Q38 and DSV41 include this header in the same executable.
static __global__ void cvec_apply_kernel(float* __restrict__ x, int T, int hidden,
                                  const float* __restrict__ dir, float s,
                                  int layer, int mode) {
    const int tok = blockIdx.x;
    if (tok >= T) return;
    float* row = x + static_cast<size_t>(tok) * hidden;
    const float* d = dir + static_cast<size_t>(layer) * hidden;
    if (mode == 1) {
        for (int k = threadIdx.x; k < hidden; k += 256) row[k] += d[k];
        return;
    }
    __shared__ float dot_part[8], dot_all;
    const int i = threadIdx.x;
    float acc = 0.f;
    for (int k = i; k < hidden; k += 256) acc = fmaf(row[k], d[k], acc);
    for (int stride = 16; stride; stride >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, stride);
    if ((i & 31) == 0) dot_part[i >> 5] = acc;
    __syncthreads();
    if (i == 0) {
        float v = 0.f;
        for (int w = 0; w < 8; ++w) v += dot_part[w];
        dot_all = v;
    }
    __syncthreads();
    const float a = s * dot_all;
    for (int k = i; k < hidden; k += 256) row[k] = fmaf(-a, d[k], row[k]);
}
} // namespace cvec_detail

struct CvecRuntime {
    float* d_dir = nullptr;
    int first = 1, last = -1, mode = 0;
    float alpha = 1.f;
    CvecRuntime() = default;
    CvecRuntime(const CvecRuntime&) = delete;
    CvecRuntime& operator=(const CvecRuntime&) = delete;
    ~CvecRuntime() { if (d_dir) cudaFree(d_dir); }
    // Callers pass zero-based trunk indices; CLI and GGUF use one-based layers.
    void apply(float* x, int T, int hidden, int index, cudaStream_t s) const {
        if (!d_dir || index < first - 1 || index >= last) return;
        cvec_detail::cvec_apply_kernel<<<T, 256, 0, s>>>(x, T, hidden, d_dir, alpha, index - (first - 1), mode);
    }
};

inline std::vector<float> cvec_read(const std::string& path, float alpha, int first, int last,
                                    int mode, int hidden, int trunk_layers) {
    if (first < 1 || last < first || last > trunk_layers || hidden <= 0 ||
        (mode != 0 && mode != 1) || !std::isfinite(alpha) || alpha == 0.f)
        throw std::runtime_error("invalid control vector range, mode, width or scale");
    strata::GgufFile f(path, {}, true);
    std::vector<float> dirs(size_t(last - first + 1) * hidden);
    for (int l = first; l <= last; ++l) {
        const auto name = "direction." + std::to_string(l);
        const auto* t = f.find(name);
        if (!t || t->type != 0 || t->shape.size() != 1 || t->shape[0] != uint64_t(hidden))
            throw std::runtime_error("missing or invalid F32 control vector: " + name);
        float* row = dirs.data() + size_t(l - first) * hidden;
        std::memcpy(row, f.tensor_data(*t), size_t(hidden) * sizeof(float));
        double norm2 = 0;
        for (int k = 0; k < hidden; ++k) norm2 += double(row[k]) * row[k];
        if (!(norm2 > 0) || !std::isfinite(norm2))
            throw std::runtime_error("zero or nonfinite control vector: " + name);
        const double factor = mode == 0 ? 1.0 / std::sqrt(norm2) : double(alpha);
        for (int k = 0; k < hidden; ++k) {
            row[k] = float(row[k] * factor);
            if (!std::isfinite(row[k])) throw std::runtime_error("control vector overflow: " + name);
        }
    }
    return dirs;
}

inline void cvec_load(CvecRuntime& out, const std::string& path, float alpha, int first,
                      int last, int mode, int hidden, int trunk_layers) {
    if (out.d_dir) throw std::runtime_error("control vector already loaded");
    const auto dirs = cvec_read(path, alpha, first, last, mode, hidden, trunk_layers);
    const size_t bytes = dirs.size() * sizeof(float);
    float* device = nullptr;
    auto status = cudaMalloc(&device, bytes);
    if (status == cudaSuccess) status = cudaMemcpy(device, dirs.data(), bytes, cudaMemcpyHostToDevice);
    if (status != cudaSuccess) {
        if (device) cudaFree(device);
        throw std::runtime_error(std::string("control vector upload: ") + cudaGetErrorString(status));
    }
    out.first = first; out.last = last; out.mode = mode; out.alpha = alpha;
    out.d_dir = device;
}
} // namespace strata::qwen38
