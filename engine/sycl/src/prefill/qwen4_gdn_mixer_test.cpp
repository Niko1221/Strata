#include "qwen4_gdn_mixer.hpp"
#include "strata/prefill/kernels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <utility>
#include <chrono>

namespace {
constexpr int kSize = 128, kKeys = 16, kHeads = 32, kDim = kSize * kHeads;
constexpr int kQkv = 2 * kSize * kKeys + kDim, kStride = kDim + 64;
constexpr float kEps = 1e-6f;

double logistic(double x) { return 1 / (1 + std::exp(-x)); }

void reference(int tokens, const std::vector<float>& qkv, const std::vector<float>& ab,
               const std::vector<float>& z, const std::vector<float>& weights, const std::vector<float>& dt,
               const std::vector<float>& rate, const std::vector<float>& norm, std::vector<float>& history,
               std::vector<double>& state, std::vector<float>& output) {
    std::vector<double> h(kQkv);
    for (int t = 0; t < tokens; ++t) {
        for (int ch = 0; ch < kQkv; ++ch) {
            auto* past = history.data() + ch * 3;
            const auto* w = weights.data() + ch * 4;
            const float x = qkv[(size_t) t * kQkv + ch];
            const double y = double(past[0]) * w[0] + double(past[1]) * w[1] + double(past[2]) * w[2] + double(x) * w[3];
            h[ch] = y * logistic(y);
            past[0] = past[1]; past[1] = past[2]; past[2] = x;
        }
        for (int k = 0; k < 2 * kKeys; ++k) {
            double sum = kEps;
            for (int j = 0; j < kSize; ++j) sum += h[k * kSize + j] * h[k * kSize + j];
            const double f = 1 / std::sqrt(sum);
            for (int j = 0; j < kSize; ++j) h[k * kSize + j] *= f;
        }
        for (int head = 0; head < kHeads; ++head) {
            const double a = double(ab[(size_t) t * 2 * kHeads + head]) + dt[head];
            const double g = std::exp((a > 20 ? a : std::log1p(std::exp(a))) * rate[head]);
            const double beta = logistic(ab[(size_t) t * 2 * kHeads + kHeads + head]);
            const double* q = h.data() + (head % kKeys) * kSize;
            const double* k = q + kKeys * kSize;
            const double* value = h.data() + 2 * kKeys * kSize + head * kSize;
            std::array<double, kSize> delta{}, out{};
            for (int key = 0; key < kSize; ++key) {
                const double* s = state.data() + key * kDim + head * kSize;
                for (int v = 0; v < kSize; ++v) delta[v] += k[key] * s[v];
            }
            for (int v = 0; v < kSize; ++v) delta[v] = (value[v] - g * delta[v]) * beta;
            for (int key = 0; key < kSize; ++key) {
                double* s = state.data() + key * kDim + head * kSize;
                for (int v = 0; v < kSize; ++v) {
                    s[v] = g * s[v] + delta[v] * k[key];
                    out[v] += q[key] * s[v];
                }
            }
            double squares = kEps;
            for (double& v : out) {
                v /= std::sqrt(double(kSize));
                squares += v * v / kSize;
            }
            const double scale = 1 / std::sqrt(squares);
            for (int v = 0; v < kSize; ++v) {
                const size_t at = (size_t) t * kDim + head * kSize + v;
                output[at] = out[v] * scale * norm[v] * logistic(z[at]);
            }
        }
    }
}

}  // namespace

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    if (!strata::prefill::qwen4_gdn_mixer::supports(q.get_device())) return 77;
    uint32_t rng = 14293;
    auto draw = [&](float scale) {
        rng = rng * 1664525u + 1013904223u;
        return (float(rng >> 8) * (2.f / 16777216.f) - 1.f) * scale;
    };
    const auto make = [&](size_t n, float scale, float offset = 0.f) {
        std::vector<float> v(n);
        for (auto& x : v) x = offset + draw(scale);
        return v;
    };
    const auto device = [&](const std::vector<float>& v) {
        auto* ptr = sycl::malloc_device<float>(v.size(), q);
        q.memcpy(ptr, v.data(), v.size() * sizeof(float)).wait_and_throw();
        return ptr;
    };
    auto history = make(kQkv * 3, .3f);
    const auto initial = make(kDim * kSize, .03f);
    auto state = std::vector<double>(initial.begin(), initial.end());
    const auto conv = make(kQkv * 4, .4f, .2f), dt = make(kHeads, .3f);
    const auto rate = make(kHeads, .2f, -.4f), norm = make(kSize, .15f, 1.f);
    auto* dstate = device(initial);
    auto* dhistory = device(history);
    auto* fallback_state = device(initial);
    auto* fallback_history = device(history);
    auto* dconv = device(conv);
    auto* ddt = device(dt);
    auto* drate = device(rate);
    auto* dnorm = device(norm);
    bool pass = true;
    for (const int tokens : {2, 3, 37, 500, 2048, 2, 16, 5, 100}) {
        const auto qkv = make((size_t) tokens * kQkv, .4f);
        const auto ab = make((size_t) tokens * 2 * kHeads, .7f), z = make((size_t) tokens * kDim, .8f);
        auto* dqkv = device(qkv);
        auto* dab = device(ab);
        auto* dz = device(z);
        const size_t size = (size_t) tokens * kStride;
        auto* dy = sycl::malloc_device<sycl::half>(size, q);
        q.memset(dy, 0, size * sizeof(sycl::half)).wait_and_throw();
        const auto start = std::chrono::steady_clock::now();
        strata::prefill::qwen4_gdn_mixer::run(q,
            {dstate, dhistory, dqkv, dab, dz, dconv, ddt, drate, dnorm, reinterpret_cast<uint16_t*>(dy), tokens, kStride, kEps});
        q.wait_and_throw();
        const double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

        auto* h = sycl::malloc_device<float>((size_t) tokens * kQkv, q);
        auto* gate = sycl::malloc_device<float>((size_t) tokens * kHeads, q);
        auto* beta = sycl::malloc_device<float>((size_t) tokens * kHeads, q);
        auto* y = sycl::malloc_device<float>((size_t) tokens * kDim, q);
        auto* y16 = sycl::malloc_device<sycl::half>(size, q);
        q.memset(y16, 0, size * sizeof(sycl::half));
        strata::prefill::gdn_gates(dab, ddt, drate, gate, beta, tokens, &q);
        strata::prefill::gdn_conv(fallback_history, dqkv, dconv, h, tokens, kEps, &q);
        strata::prefill::gdn_recurrence(fallback_state, h, gate, beta, dz, dnorm, kEps,
            y, reinterpret_cast<uint16_t*>(y16), tokens, &q, kStride);

        std::vector<float> reference_y((size_t) tokens * kDim), gpu_state(state.size()), gpu_history(history.size());
        std::vector<float> original_state(state.size()), original_history(history.size());
        std::vector<sycl::half> gpu_y(size);
        std::vector<sycl::half> original_y(size);
        q.memcpy(gpu_y.data(), dy, gpu_y.size() * sizeof(sycl::half));
        q.memcpy(gpu_state.data(), dstate, gpu_state.size() * sizeof(float));
        q.memcpy(gpu_history.data(), dhistory, gpu_history.size() * sizeof(float));
        q.memcpy(original_y.data(), y16, size * sizeof(sycl::half));
        q.memcpy(original_state.data(), fallback_state, original_state.size() * sizeof(float));
        q.memcpy(original_history.data(), fallback_history, original_history.size() * sizeof(float)).wait_and_throw();
        reference(tokens, qkv, ab, z, conv, dt, rate, norm, history, state, reference_y);
        double se = 0, old_se = 0, ss = 0, ye = 0, old_ye = 0, ys = 0;
        bool padding = true;
        for (size_t i = 0; i < state.size(); ++i) {
            se += std::pow(gpu_state[i] - state[i], 2);
            old_se += std::pow(original_state[i] - state[i], 2);
            ss += state[i] * state[i];
        }
        for (int t = 0; t < tokens; ++t) {
            for (int j = 0; j < kDim; ++j) {
                const double expected = (float) sycl::half(reference_y[(size_t) t * kDim + j]);
                ye += std::pow((float) gpu_y[(size_t) t * kStride + j] - expected, 2);
                old_ye += std::pow((float) original_y[(size_t) t * kStride + j] - expected, 2);
                ys += expected * expected;
            }
            for (int j = kDim; j < kStride; ++j) padding &= (float) gpu_y[(size_t) t * kStride + j] == 0.f;
        }
        const double state_error = std::sqrt(se / ss), output_error = std::sqrt(ye / ys);
        const double original_state_error = std::sqrt(old_se / ss), original_output_error = std::sqrt(old_ye / ys);
        const bool exact_history = gpu_history == history && original_history == history;
        const bool ok = state_error <= 1e-4 && output_error <= 1e-4 &&
            original_state_error <= 1e-4 && original_output_error <= 1e-4 && exact_history && padding;
        std::printf("tokens=%d C16 GPU ms %.3f relative RMS vs FP64"
                    " state C16 %.3e original %.3e output C16 %.3e original %.3e history %s padding %s %s\n",
                    tokens, gpu_ms, state_error, original_state_error, output_error, original_output_error,
                    exact_history ? "exact" : "different",
                    padding ? "intact" : "overwritten", ok ? "PASS" : "FAIL");
        pass &= ok;
        sycl::free(dqkv, q); sycl::free(dab, q); sycl::free(dz, q); sycl::free(dy, q);
        sycl::free(h, q); sycl::free(gate, q); sycl::free(beta, q); sycl::free(y, q); sycl::free(y16, q);
    }
    sycl::free(dnorm, q); sycl::free(drate, q); sycl::free(ddt, q); sycl::free(dconv, q);
    sycl::free(dhistory, q); sycl::free(dstate, q);
    sycl::free(fallback_history, q); sycl::free(fallback_state, q);
    return pass ? 0 : 1;
}
