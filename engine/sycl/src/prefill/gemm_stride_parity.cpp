#include "strata/prefill/gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "../qwen4_bmg.hpp"
#include "strata/sycl_queue.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr int64_t T = 3, N = 5, K = 32, LDY = N + 3;
constexpr float guard = -123.0f;

uint16_t bf16(float value) {
    return uint16_t(std::bit_cast<uint32_t>(value) >> 16);
}

bool run(bool native, int64_t ldx, float beta, int64_t scratch_rows, bool prepared = false) {
    auto& queue = dpct::get_in_order_queue();
    strata::prefill::Gemm gemm;
    std::string error;
    if (!gemm.init(&queue, scratch_rows * K, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }
    std::vector<uint16_t> x(size_t(T * ldx), native ? 0x7e00 : 0x7fc0);
    std::vector<uint16_t> weight(size_t(N * K));
    std::vector<uint8_t> blocks(size_t(N * 34));
    const uint16_t half_x[T] = {0x3800, 0x3c00, 0x3e00};
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < K; ++k)
            x[size_t(t * ldx + k)] = native ? half_x[t] : bf16(float(t + 1) / 2);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            weight[size_t(n * K + k)] = prepared ? sycl::bit_cast<uint16_t>(sycl::half(float(n + 1) / 32)) : bf16(float(n + 1) / 4);
            blocks[size_t(n * 34 + 2 + k)] = uint8_t(n + 1);
        }
        const uint16_t scale = 0x2800;  // FP16 1/32, exactly representable.
        std::memcpy(blocks.data() + n * 34, &scale, sizeof(scale));
    }
    std::vector<float> y(size_t(T * LDY), guard);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) y[size_t(t * LDY + n)] = 0.25f;
    auto* dx = sycl::malloc_device<uint16_t>(x.size(), queue);
    auto* dw = sycl::malloc_device<uint16_t>(weight.size(), queue);
    auto* db = sycl::malloc_device<uint8_t>(blocks.size(), queue);
    auto* dy = sycl::malloc_device<float>(y.size(), queue);
    queue.memcpy(dx, x.data(), x.size() * sizeof(uint16_t));
    queue.memcpy(dw, weight.data(), weight.size() * sizeof(uint16_t));
    queue.memcpy(db, blocks.data(), blocks.size());
    queue.memcpy(dy, y.data(), y.size() * sizeof(float)).wait();
    if (prepared) gemm.native(dx, 1 /* GGML_TYPE_F16 */, dw, dy, T, N, K, LDY, beta, ldx);
    else if (native) gemm.native(dx, 8 /* GGML_TYPE_Q8_0 */, db, dy, T, N, K, LDY, beta, ldx);
    else gemm.bf16(dx, dw, dy, T, N, K, LDY, beta, ldx);
    queue.memcpy(y.data(), dy, y.size() * sizeof(float)).wait();
    bool good = true;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < LDY; ++n) {
            const float expected = n < N
                ? float(t + 1) / 2 * float(n + 1) * (native ? 1.0f : 8.0f) + beta * 0.25f
                : guard;
            const float actual = y[size_t(t * LDY + n)];
            if (!std::isfinite(actual) || std::abs(actual - expected) > 1e-5f) {
                std::fprintf(stderr, "%s stride=%lld beta=%.0f scratch=%lld [%lld,%lld]: %.9g != %.9g\n",
                             native ? "native" : "bf16", (long long)ldx, beta, (long long)scratch_rows,
                             (long long)t, (long long)n, actual, expected);
                good = false;
            }
        }
    sycl::free(dx, queue);
    sycl::free(dw, queue);
    sycl::free(db, queue);
    sycl::free(dy, queue);
    return good;
}

// For HC down, compare with the original chunk-512 schedule. For the skinny
// GDN and scalar projections, calls below 512 rows use the original fixed-order kernel.
bool qwen4_prompt_panels(int outputs, int inner, int split, float beta, int first_panel = 0) {
    auto& q = dpct::get_in_order_queue();
    if (!strata::qwen4_bmg::supported(q.get_device())) return true;
    constexpr int rows = 767;
    const int ldx = inner + 8, ldy = outputs + 8;
    strata::prefill::Gemm gemm;
    std::string error;
    if (!gemm.init(&q, 0, error)) return false;
    auto* x = sycl::malloc_shared<uint16_t>(rows * ldx, q);
    auto* w = sycl::malloc_shared<uint16_t>(outputs * inner, q);
    auto* full = sycl::malloc_shared<float>(rows * ldy, q);
    auto* ref = sycl::malloc_shared<float>(rows * ldy, q);
    if (!x || !w || !full || !ref) throw std::bad_alloc();
    std::mt19937 rng(37);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    for (int i = 0; i < rows * ldx; ++i) x[i] = bf16(value(rng));
    for (int i = 0; i < outputs * inner; ++i) w[i] = bf16(value(rng));
    std::fill_n(ref, rows * ldy, guard);
    std::fill_n(full, rows * ldy, guard);
    gemm.bf16(x, w, ref, split, outputs, inner, ldy, beta, ldx);
    gemm.bf16(x + split * ldx, w, ref + split * ldy, rows - split, outputs, inner, ldy, beta, ldx);
    {
        strata::qwen4_bmg::PromptPanelScope panels(gemm, rows, first_panel);
        gemm.bf16(x, w, full, rows, outputs, inner, ldy, beta, ldx);
    }
    q.wait_and_throw();
    const bool equal = std::memcmp(ref, full, rows * ldy * sizeof(float)) == 0;
    if (!equal) std::fprintf(stderr, "Qwen4 projection differs: N=%d K=%d split=%d beta=%g\n", outputs, inner, split, beta);
    sycl::free(ref, q); sycl::free(full, q); sycl::free(w, q); sycl::free(x, q);
    return equal;
}

#ifndef STRATA_SYCL_NO_ONEMKL
bool qwen4_f16_panels(bool output_projection) {
    auto& q = dpct::get_in_order_queue();
    if (!strata::qwen4_bmg::supported(q.get_device())) return true;
    const int n = output_projection ? 2048 : 8192;
    const int k = output_projection ? 4096 : 2048;
    const int max_rows = output_projection ? 2355 : 1023;
    constexpr int first = 256;
    strata::prefill::Gemm gemm;
    std::string error;
    if (!gemm.init(&q, size_t(n) * k, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }
    std::mt19937 random(341u);
    std::vector<uint8_t> blocks(size_t(n) * (k / 32) * 34);
    for (auto& code : blocks) code = uint8_t(random());
    for (size_t i = 0; i < blocks.size(); i += 34) {
        const uint16_t scale = uint16_t(0x2400u + random() % 0x1000u);
        std::memcpy(blocks.data() + i, &scale, sizeof(scale));
    }
    auto* quantized = sycl::malloc_device<uint8_t>(blocks.size(), q);
    auto* weights = sycl::malloc_device<uint16_t>(size_t(n) * k, q);
    auto* x = sycl::malloc_shared<uint16_t>(size_t(max_rows) * k, q);
    auto* ref = sycl::malloc_shared<float>(size_t(max_rows) * n, q);
    auto* got = sycl::malloc_shared<float>(size_t(max_rows) * n, q);
    if (!quantized || !weights || !x || !ref || !got) throw std::bad_alloc();
    for (size_t i = 0; i < size_t(max_rows) * k; ++i)
        x[i] = sycl::bit_cast<uint16_t>(sycl::half(float(int(random() % 16383u) - 8191) / 8192.f));
    q.memcpy(quantized, blocks.data(), blocks.size());
    strata::kernels::dequant_f16(8, quantized, 0, n, k, weights, &q);
    bool equal = true;
    for (int t : {output_projection ? 2051 : 819, max_rows}) {
        for (int row = 0; row < t;) {
            const int next = row == 0 ? first : std::min(t, row + 512);
            gemm.native(x + size_t(row) * k, 1, weights, ref + size_t(row) * n, next - row, n, k);
            row = next;
        }
        const strata::qwen4_bmg::PromptPanelScope panels(gemm, t, first);
        gemm.native(x, 1, weights, got, t, n, k);
        q.wait_and_throw();
        if (std::memcmp(ref, got, size_t(t) * n * sizeof(float)) != 0) {
            std::fprintf(stderr, "Qwen4 FP16 projection differs: T=%d N=%d K=%d\n", t, n, k);
            equal = false;
        }
    }
    sycl::free(quantized, q); sycl::free(x, q); sycl::free(ref, q); sycl::free(got, q);
    sycl::free(weights, q);
    return equal;
}
#endif
}  // namespace

int main() try {
    for (int64_t stride : {K, K + 8})
        for (float beta : {0.0f, 1.0f}) {
            if (!run(false, stride, beta, N)) return 1;
            for (int64_t scratch_rows : {N, int64_t(2)})
                for (bool prepared : {false, true})
                    if (!run(true, stride, beta, scratch_rows, prepared)) return 1;
        }
    auto& queue = dpct::get_in_order_queue();
    if (strata::qwen4_bmg::verify(queue.get_device()))
        strata::qwen4_bmg::resident_serving.store(true, std::memory_order_relaxed);
    if (!qwen4_prompt_panels(256, 8192, 512, 0.0f)) return 1;
    for (float beta : {0.0f, 1.0f})
        if (!qwen4_prompt_panels(256, 8192, 256, beta, 256)) return 1;
    for (int outputs : {1, 32})
        for (float beta : {0.0f, 1.0f})
            if (!qwen4_prompt_panels(outputs, 2048, 384, beta)) return 1;
#ifndef STRATA_SYCL_NO_ONEMKL
    if (!qwen4_f16_panels(false) || !qwen4_f16_panels(true)) return 1;
#endif
    std::puts("GEMM tight/padded input, padded output, beta 0/1, and native row slices: PASS");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
