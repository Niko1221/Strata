// d4q4_loader.hpp - C++20 header-only D4Q4 v2 loader & forward hook for strata::kernels::ple_block.
// Maps frozen DS41214 Engram (L1 + L14, 6144-d each) into Qwen4-35B PLE embedding space (2048-d).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::d4q4 {

inline constexpr std::array<char, 4> kMagic = {'D', '4', 'Q', '4'};
inline constexpr int32_t kFormatVersion = 2;

struct TensorF32 {
    std::vector<uint32_t> shape;
    std::vector<float> data;
};

class D4Q4AdapterV2 {
public:
    int32_t d_src = 0;
    int32_t d_out = 0;
    int32_t hidden = 0;

    [[nodiscard]] static D4Q4AdapterV2 load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("D4Q4: failed to open " + path);

        std::array<char, 4> magic{};
        int32_t ver = 0, ds = 0, dout = 0, hid = 0, nt = 0;
        f.read(magic.data(), 4);
        f.read(reinterpret_cast<char*>(&ver), 4);
        f.read(reinterpret_cast<char*>(&ds), 4);
        f.read(reinterpret_cast<char*>(&dout), 4);
        f.read(reinterpret_cast<char*>(&hid), 4);
        f.read(reinterpret_cast<char*>(&nt), 4);
        if (!f || magic != kMagic || ver != kFormatVersion) {
            throw std::runtime_error("D4Q4: invalid magic or unsupported version");
        }

        D4Q4AdapterV2 m;
        m.d_src = ds;
        m.d_out = dout;
        m.hidden = hid;

        for (int32_t i = 0; i < nt; ++i) {
            uint32_t nlen = 0, ndim = 0;
            f.read(reinterpret_cast<char*>(&nlen), 4);
            f.read(reinterpret_cast<char*>(&ndim), 4);
            std::string name(nlen, '\0');
            f.read(name.data(), nlen);

            TensorF32 t;
            t.shape.resize(ndim);
            f.read(reinterpret_cast<char*>(t.shape.data()), static_cast<std::streamsize>(ndim * sizeof(uint32_t)));
            size_t nel = 1;
            for (uint32_t d : t.shape) nel *= d;
            t.data.resize(nel);
            f.read(reinterpret_cast<char*>(t.data.data()), static_cast<std::streamsize>(nel * sizeof(float)));
            if (!f) throw std::runtime_error("D4Q4: truncated tensor " + name);
            m.tensors_.emplace(std::move(name), std::move(t));
        }
        m.bind_views();
        return m;
    }

    // Computes predicted Qwen4 PLE embedding [d_out] from DS4 L1 [d_src] and L14 [d_src].
    void forward(std::span<const float> e1, std::span<const float> e14, std::span<float> out_emb) const {
        if (static_cast<int32_t>(e1.size()) != d_src ||
            static_cast<int32_t>(e14.size()) != d_src ||
            static_cast<int32_t>(out_emb.size()) != d_out) {
            throw std::invalid_argument("D4Q4: span size mismatch in forward()");
        }
        std::vector<float> x1(static_cast<size_t>(d_src));
        std::vector<float> x14(static_cast<size_t>(d_src));
        std::vector<float> a(static_cast<size_t>(hidden));
        std::vector<float> g(static_cast<size_t>(hidden));
        std::vector<float> fused(static_cast<size_t>(d_out), 0.0f);

        rmsnorm(e1, norm1_, x1);
        matvec(fc1_a_, x1, a, hidden, d_src);
        matvec(fc1_g_, x1, g, hidden, d_src);
        for (int32_t i = 0; i < hidden; ++i) g[static_cast<size_t>(i)] = silu(g[static_cast<size_t>(i)]) * a[static_cast<size_t>(i)];
        matvec_acc(fc1_o_, g, fused, d_out, hidden);

        rmsnorm(e14, norm14_, x14);
        matvec(fc14_a_, x14, a, hidden, d_src);
        matvec(fc14_g_, x14, g, hidden, d_src);
        for (int32_t i = 0; i < hidden; ++i) g[static_cast<size_t>(i)] = silu(g[static_cast<size_t>(i)]) * a[static_cast<size_t>(i)];
        matvec_acc(fc14_o_, g, fused, d_out, hidden);

        std::vector<float> n_fused(static_cast<size_t>(d_out));
        std::vector<float> proj(static_cast<size_t>(d_out));
        rmsnorm(fused, out_norm_, n_fused);
        matvec(out_proj_w_, n_fused, proj, d_out, d_out);
        for (int32_t i = 0; i < d_out; ++i) {
            const auto idx = static_cast<size_t>(i);
            out_emb[idx] = fused[idx] + proj[idx] + out_proj_b_[idx];
        }
    }

    // Safe pre-hook for strata::kernels::ple_block:
    //   out_emb = (1 - alpha) * qwen4_emb + alpha * adapter(e1, e14)
    // alpha <= 0.0f is bitwise identity to native Qwen4 PLE.
    void blend_ple_emb(std::span<const float> qwen4_emb, std::span<const float> e1,
                       std::span<const float> e14, float alpha, std::span<float> out_emb) const {
        if (static_cast<int32_t>(qwen4_emb.size()) != d_out ||
            static_cast<int32_t>(out_emb.size()) != d_out) {
            throw std::invalid_argument("D4Q4: span size mismatch in blend_ple_emb()");
        }
        if (alpha <= 0.0f) {
            if (out_emb.data() != qwen4_emb.data()) {
                std::ranges::copy(qwen4_emb, out_emb.begin());
            }
            return;
        }
        std::vector<float> pred(static_cast<size_t>(d_out));
        forward(e1, e14, pred);
        const float keep = 1.0f - alpha;
        for (int32_t i = 0; i < d_out; ++i) {
            const auto idx = static_cast<size_t>(i);
            out_emb[idx] = keep * qwen4_emb[idx] + alpha * pred[idx];
        }
    }

private:
    std::unordered_map<std::string, TensorF32> tensors_;
    std::span<const float> norm1_, fc1_a_, fc1_g_, fc1_o_;
    std::span<const float> norm14_, fc14_a_, fc14_g_, fc14_o_;
    std::span<const float> out_norm_, out_proj_w_, out_proj_b_;

    [[nodiscard]] std::span<const float> req(std::string_view name) const {
        auto it = tensors_.find(std::string(name));
        if (it == tensors_.end()) throw std::runtime_error("D4Q4: missing " + std::string(name));
        return it->second.data;
    }

    void bind_views() {
        norm1_ = req("norm1.weight");
        fc1_a_ = req("fc1_a.weight");
        fc1_g_ = req("fc1_g.weight");
        fc1_o_ = req("fc1_o.weight");
        norm14_ = req("norm14.weight");
        fc14_a_ = req("fc14_a.weight");
        fc14_g_ = req("fc14_g.weight");
        fc14_o_ = req("fc14_o.weight");
        out_norm_ = req("out_norm.weight");
        out_proj_w_ = req("out_proj.weight");
        out_proj_b_ = req("out_proj.bias");
    }

    [[nodiscard]] static inline float silu(float x) noexcept {
        return x / (1.0f + std::exp(-x));
    }

    static inline void rmsnorm(std::span<const float> x, std::span<const float> w, std::span<float> y) noexcept {
        double ss = 0.0;
        for (float v : x) ss += static_cast<double>(v) * static_cast<double>(v);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(x.size())) + 1e-6f);
        for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * w[i];
    }

    static inline void matvec(std::span<const float> W, std::span<const float> x, std::span<float> y,
                              int32_t rows, int32_t cols) noexcept {
        for (int32_t r = 0; r < rows; ++r) {
            const float* wr = W.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            float acc = 0.0f;
            for (int32_t c = 0; c < cols; ++c) acc += wr[c] * x[static_cast<size_t>(c)];
            y[static_cast<size_t>(r)] = acc;
        }
    }

    static inline void matvec_acc(std::span<const float> W, std::span<const float> x, std::span<float> y,
                                  int32_t rows, int32_t cols) noexcept {
        for (int32_t r = 0; r < rows; ++r) {
            const float* wr = W.data() + static_cast<size_t>(r) * static_cast<size_t>(cols);
            float acc = y[static_cast<size_t>(r)];
            for (int32_t c = 0; c < cols; ++c) acc += wr[c] * x[static_cast<size_t>(c)];
            y[static_cast<size_t>(r)] = acc;
        }
    }
};

}  // namespace strata::d4q4
