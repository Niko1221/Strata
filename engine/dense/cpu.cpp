#include "backend.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace dense {
class Host final : public Backend {
    std::vector<std::unique_ptr<void, decltype(&std::free)>> allocations;

    void *allocate(size_t n) override {
        std::unique_ptr<void, decltype(&std::free)> memory(std::malloc(n), &std::free);
        if (!memory) throw std::bad_alloc();
        allocations.push_back(std::move(memory));
        return allocations.back().get();
    }
    void upload(void *to, const void *from, size_t n) override {
        std::memcpy(to, from, n);
    }
    void download(float *to, const float *from, int count) override {
        std::copy_n(from, count, to);
    }
    void row(Matrix m, int index, float *y) override {
        const uint8_t *w = m.data + m.stride * index;
        dispatch(m.type, [&](auto t) {
            for (int i = 0; i < m.cols; ++i) y[i] = unpack<t.value>(w, i);
        });
    }
    void project(Matrix m, const float *x, float *y, bool residual) override {
        dispatch(m.type, [&](auto t) {
            for (int r = 0; r < m.rows; ++r) {
                const uint8_t *w = m.data + m.stride * r;
                double total = 0;
                if constexpr (t.value == SD_Q8) {
                    for (int c = 0; c < m.cols; c += 32, w += 34) {
                        float dot = 0;
                        for (int j = 0; j < 32; ++j) dot += (int(w[2 + j] ^ 128) - 128) * x[c + j];
                        total += half_value(w) * dot;
                    }
                } else {
                    for (int i = 0; i < m.cols; ++i) total += double(unpack<t.value>(w, i)) * x[i];
                }
                y[r] = float(total) + (residual ? y[r] : 0.0f);
            }
        });
    }
    void norm(Matrix weight, const float *x, float *y, float eps, int heads) override {
        dispatch(weight.type, [&](auto t) {
            for (int h = 0; h < heads; ++h) {
                const int off = h * weight.cols;
                double ss = 0;
                for (int i = 0; i < weight.cols; ++i) ss += double(x[off+i]) * x[off+i];
                const float scale = float(1.0 / std::sqrt(ss / weight.cols + eps));
                for (int i = 0; i < weight.cols; ++i)
                    y[off+i] = x[off+i] * scale * unpack<t.value>(weight.data, i);
            }
        });
    }
    void rope(float *x, int heads, int width, int pos, float base) override {
        const int half = width / 2;
        for (int j = 0; j < half; ++j) {
            const float theta = pos * std::pow(base, -float(j) / half);
            const float c = std::cos(theta), s = std::sin(theta);
            for (int i = j; i < width * heads; i += width) {
                const float a = x[i], b = x[i + half];
                x[i] = c * a - s * b;
                x[i + half] = s * a + c * b;
            }
        }
    }
    void attend(sd_config cfg, const float *q, const float *k, const float *v,
                int length, float *scores, float *out) override {
        const int width = cfg.head_dim, stride = width * cfg.kv_heads;
        for (int h = 0; h < cfg.heads; ++h) {
            const int kv = h / (cfg.heads / cfg.kv_heads);
            float best = -INFINITY;
            for (int j = 0; j < length; ++j) {
                const float *key = k + size_t(j) * stride + kv * width;
                double dot = 0;
                for (int i = 0; i < width; ++i) dot += double(q[h * width + i]) * key[i];
                scores[j] = float(dot / std::sqrt(double(width)));
                best = std::max(best, scores[j]);
            }
            double total = 0;
            for (int j = 0; j < length; ++j) total += (scores[j] = std::exp(scores[j] - best));
            for (int i = 0; i < width; ++i) {
                double sum = 0;
                for (int j = 0; j < length; ++j)
                    sum += double(scores[j]) * v[size_t(j) * stride + kv * width + i];
                out[h * width + i] = float(sum / total);
            }
        }
    }
    void remove_component(float *x, const float *u, int n, float alpha) override {
        double dot = 0;
        for (int i = 0; i < n; ++i) dot += double(u[i]) * x[i];
        for (int i = 0; i < n; ++i) x[i] -= alpha * dot * u[i];
    }
    void swiglu(float *gate, const float *up, int n) override {
        for (int i = 0; i < n; ++i) gate[i] = gate[i] / (1 + std::exp(-gate[i])) * up[i];
    }
};
std::unique_ptr<Backend> cpu() { return std::make_unique<Host>(); }
} // namespace dense
