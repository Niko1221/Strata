// Link with the Glimmer HIP quant object.
// Compare to a CPU dot product, since a single-token GPU reference can share
// the same wave reduction error as the multi-token kernel.
#include "hip/glimmer_hip_quant.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::glimmer;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main() {
    constexpr int k = 1024, rows = 1032;
    std::mt19937 rng(391);
    constexpr int max_tokens = 21;
    std::vector<float> input(k * max_tokens), result(rows * max_tokens);
    std::mt19937 extra(392);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = (int((i < k ? rng : extra)() % 65536) - 32768) / 65536.f;

    float *x = nullptr, *y = nullptr;
    uint8_t *weights = nullptr, *q = nullptr, *repacked = nullptr;
    __half* dequant = nullptr;
    std::vector<uint8_t> packed(max_tokens * k / 32 * 36);
    CHECK(hipMalloc(&x, input.size() * sizeof(float)) == hipSuccess);
    CHECK(hipMalloc(&y, result.size() * sizeof(float)) == hipSuccess);
    CHECK(hipMalloc(&q, packed.size()) == hipSuccess);
    CHECK(hipMalloc(&weights, rows * (k / 256) * 144) == hipSuccess);
    CHECK(hipMalloc(&repacked, rows * (k / 256) * 144) == hipSuccess);
    CHECK(hipMalloc(&dequant, rows * k * sizeof(__half)) == hipSuccess);

    CHECK(hipMemcpy(x, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    glimmer_quantize_q8_1(x, q, k, max_tokens, nullptr);
    CHECK(hipMemcpy(packed.data(), q, packed.size(), hipMemcpyDeviceToHost) == hipSuccess);
    std::vector<double> activation(k);
    for (int i = 0; i < k; ++i) {
        const auto* block = packed.data() + (i / 32) * 36;
        __half scale;
        std::memcpy(&scale, block, sizeof(scale));
        activation[i] = double(__half2float(scale)) * static_cast<int8_t>(block[4 + i % 32]);
    }

    bool ok = true;
    std::vector<__half> dense(rows * k);
    for (int type : {18, 12, 21, 22}) { // IQ3_XXS, Q4_K, IQ3_S and IQ2_S
        const int stride = type == 18 ? 98 : type == 21 ? 110 : type == 22 ? 82 : 144;
        std::vector<uint8_t> data(rows * (k / 256) * stride);
        for (auto& b : data) b = static_cast<uint8_t>(rng());
        for (size_t i = 0; i < data.size(); i += stride) {
            // Power-of-two scale for exact FP16 dequantization. Zero Q4_K's
            // minimum to exclude the independently rounded Q8_1 block sum.
            data[i] = 0;
            data[i + 1] = 0x18;
            if (type == 12) data[i + 2] = data[i + 3] = 0;
        }
        CHECK(hipMemcpy(weights, data.data(), data.size(), hipMemcpyHostToDevice) == hipSuccess);
        CHECK(glimmer_dequant_tile_fp16(type, weights, dequant, 0, rows, k, nullptr));
        CHECK(hipMemcpy(dense.data(), dequant, dense.size() * sizeof(__half), hipMemcpyDeviceToHost) == hipSuccess);
        std::vector<double> expected(rows);
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < k; ++i)
                expected[r] += activation[i] * __half2float(dense[r * k + i]);

        for (int n : {256, 768, rows}) { // 8-way split, 4-way split, unsplit
            CHECK(glimmer_gemv_q8_1(type, weights, q, y, k, n, 1, nullptr));
            CHECK(hipMemcpy(result.data(), y, n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
            double diff = 0, norm = 0;
            for (int r = 0; r < n; ++r) {
                const double err = expected[r] - result[r];
                diff += err * err;
                norm += expected[r] * expected[r];
            }
            const double rel = std::sqrt(diff / norm);
            std::printf("type=%d n=%d relative L2=%.8g\n", type, n, rel);
            ok = ok && std::isfinite(rel) && rel < 1e-5;
        }

        // An odd row count tests the last block. Compare both exact widths
        // and their tails to the original three-column dispatch.
        constexpr int n = rows - 3;
        const int dst = glimmer_repack_target_qtype(type);
        if (dst)
            CHECK(glimmer_repack_iq_gpu(type, weights, dst, repacked, k, rows, nullptr));
        for (int fmt : {type, dst}) {
            if (!fmt) continue;
            const auto* ptr = fmt == type ? weights : repacked;
            for (int tokens : {4, 5, 16, 20, 21}) {
                const size_t bytes = size_t(n) * tokens * sizeof(float);
                std::vector<float> reference(size_t(n) * tokens);
                CHECK(glimmer_gemv_q8_1(fmt, ptr, q, y, k, n, tokens, nullptr, false));
                CHECK(hipMemcpy(reference.data(), y, bytes, hipMemcpyDeviceToHost) == hipSuccess);
                CHECK(hipMemset(y, 0xff, result.size() * sizeof(float)) == hipSuccess);
                CHECK(glimmer_gemv_q8_1(fmt, ptr, q, y, k, n, tokens, nullptr, true));
                CHECK(hipMemcpy(result.data(), y, bytes + sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
                CHECK(std::memcmp(reference.data(), result.data(), bytes) == 0);
                CHECK(std::isnan(result[n * tokens]));
                std::printf("type=%d n=%d tokens=%d wide parity passed\n", fmt, n, tokens);
            }
        }
    }
    CHECK(hipFree(dequant) == hipSuccess);
    CHECK(hipFree(repacked) == hipSuccess);
    CHECK(hipFree(weights) == hipSuccess);
    CHECK(hipFree(q) == hipSuccess);
    CHECK(hipFree(y) == hipSuccess);
    CHECK(hipFree(x) == hipSuccess);
    return ok ? 0 : 1;
}
