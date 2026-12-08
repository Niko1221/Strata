// tests/clean_p2/kv_manifold_test.cpp - CPU unit test for ManifoldKV (kv_manifold.hpp).
// Validates:
// 1. Struct sizes, alignment, and 16-byte page run multiples for kv_stream compatibility across 2/3/4/5-bit formats.
// 2. Lloyd-Max 2/3/4/5-bit codebooks, antisymmetry, and threshold quantization.
// 3. Asymmetric Key/Value scaling: exact projection s_t* gives unbiased <q, k_hat> == <q, k>;
//    OLS scale minimizes Value reconstruction MSE.
// 4. Exact theoretical N(0, 1) Lloyd-Max distortion bounds (delta_5 ~ 0.0025, delta_4 ~ 0.0095, delta_3 ~ 0.0345,
//    delta_2 ~ 0.1175) and monotonic distortion improvement from 2-bit -> 3-bit -> 4-bit -> 5-bit.
// 5. Zero-vector edge case (no NaN/Inf) across all 4 formats.
#include "strata/kernels/kv_manifold.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

void fwht256_host(float* x) {
    constexpr int n = 256;
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < n; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    for (int i = 0; i < n; ++i) x[i] *= (1.0f / 16.0f);
}

int g_fail = 0;
#define CHECK(cond, msg, ...)                                                 \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL: " msg "\n", ##__VA_ARGS__);           \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

}  // namespace

int main() {
    std::printf("=== kv_manifold_test (CPU, 2/3/4/5-bit) ===\n");

    // 1. Sizes and kv_stream 16-byte page alignment
    CHECK(sizeof(k::block_manifold_2b) == 68, "block_manifold_2b size %zu != 68", sizeof(k::block_manifold_2b));
    CHECK(sizeof(k::block_manifold_3b) == 100, "block_manifold_3b size %zu != 100", sizeof(k::block_manifold_3b));
    CHECK(sizeof(k::block_manifold_4b) == 132, "block_manifold_4b size %zu != 132", sizeof(k::block_manifold_4b));
    CHECK(sizeof(k::block_manifold_5b) == 164, "block_manifold_5b size %zu != 164", sizeof(k::block_manifold_5b));
    for (int bits : {2, 3, 4, 5}) {
        CHECK((2 * 4 * k::kv_manifold_bytes_per_head(256, bits)) % 16 == 0,
              "manifold_%db page bytes not 16B aligned", bits);
    }
    CHECK(k::kv_manifold_bytes_per_head(256, 4) < k::kv_q4_bytes_per_head(256), "manifold_4b not smaller than q4_0");
    CHECK(k::kv_manifold_bytes_per_head(256, 2) * 2 < k::kv_q4_bytes_per_head(256), "manifold_2b not >2x smaller than q4_0");

    // 2. Codebook antisymmetry & quantization round-trip for 2/3/4/5-bit
    for (int i = 0; i < 4; ++i) {
        CHECK(std::fabs(k::manifold_cb2((uint8_t) i) + k::manifold_cb2((uint8_t) (3 - i))) < 1e-6f, "cb2 antisym %d", i);
        CHECK(k::manifold_quant_2b(k::manifold_cb2((uint8_t) i)) == (uint8_t) i, "cb2 roundtrip %d", i);
    }
    for (int i = 0; i < 8; ++i) {
        CHECK(std::fabs(k::manifold_cb3((uint8_t) i) + k::manifold_cb3((uint8_t) (7 - i))) < 1e-6f, "cb3 antisym %d", i);
        CHECK(k::manifold_quant_3b(k::manifold_cb3((uint8_t) i)) == (uint8_t) i, "cb3 roundtrip %d", i);
    }
    for (int i = 0; i < 16; ++i) {
        CHECK(std::fabs(k::manifold_cb4((uint8_t) i) + k::manifold_cb4((uint8_t) (15 - i))) < 1e-6f, "cb4 antisym %d", i);
        CHECK(k::manifold_quant_4b(k::manifold_cb4((uint8_t) i)) == (uint8_t) i, "cb4 roundtrip %d", i);
    }
    for (int i = 0; i < 32; ++i) {
        CHECK(std::fabs(k::manifold_cb5((uint8_t) i) + k::manifold_cb5((uint8_t) (31 - i))) < 1e-6f, "cb5 antisym %d", i);
        CHECK(k::manifold_quant_5b(k::manifold_cb5((uint8_t) i)) == (uint8_t) i, "cb5 roundtrip %d", i);
    }

    // 3. Zero-vector edge case across all 4 formats
    {
        float zeros[256] = {};
        float out[256] = {};
        k::block_manifold_2b b2{};
        k::block_manifold_3b b3{};
        k::block_manifold_4b b4{};
        k::block_manifold_5b b5{};
        k::quantize_block_manifold_2b_host(zeros, b2, false);
        k::dequantize_block_manifold_2b_host(b2, out);
        for (int i = 0; i < 256; ++i) CHECK(out[i] == 0.0f && std::isfinite(out[i]), "2b zero vector non-zero");
        k::quantize_block_manifold_3b_host(zeros, b3, false);
        k::dequantize_block_manifold_3b_host(b3, out);
        for (int i = 0; i < 256; ++i) CHECK(out[i] == 0.0f && std::isfinite(out[i]), "3b zero vector non-zero");
        k::quantize_block_manifold_4b_host(zeros, b4, true);
        k::dequantize_block_manifold_4b_host(b4, out);
        for (int i = 0; i < 256; ++i) CHECK(out[i] == 0.0f && std::isfinite(out[i]), "4b zero vector non-zero");
        k::quantize_block_manifold_5b_host(zeros, b5, true);
        k::dequantize_block_manifold_5b_host(b5, out);
        for (int i = 0; i < 256; ++i) CHECK(out[i] == 0.0f && std::isfinite(out[i]), "5b zero vector non-zero");
    }

    // 4. Unbiased Key inner product & monotonic Value MSE across 2/3/4/5-bit over 512 random vectors with heavy outliers
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int N = 512;
    double sum_mse[4] = {};
    double sum_self[4] = {};
    double sum_energy = 0.0;

    for (int n = 0; n < N; ++n) {
        float x[256];
        for (int i = 0; i < 256; ++i) x[i] = nd(rng);
        x[0] *= 12.0f;
        x[17] *= 8.0f;
        fwht256_host(x);

        float xv[4][256], xk[4][256];
        {
            k::block_manifold_2b bv{}, bk{};
            k::quantize_block_manifold_2b_host(x, bv, true);  k::dequantize_block_manifold_2b_host(bv, xv[0]);
            k::quantize_block_manifold_2b_host(x, bk, false); k::dequantize_block_manifold_2b_host(bk, xk[0]);
        }
        {
            k::block_manifold_3b bv{}, bk{};
            k::quantize_block_manifold_3b_host(x, bv, true);  k::dequantize_block_manifold_3b_host(bv, xv[1]);
            k::quantize_block_manifold_3b_host(x, bk, false); k::dequantize_block_manifold_3b_host(bk, xk[1]);
        }
        {
            k::block_manifold_4b bv{}, bk{};
            k::quantize_block_manifold_4b_host(x, bv, true);  k::dequantize_block_manifold_4b_host(bv, xv[2]);
            k::quantize_block_manifold_4b_host(x, bk, false); k::dequantize_block_manifold_4b_host(bk, xk[2]);
        }
        {
            k::block_manifold_5b bv{}, bk{};
            k::quantize_block_manifold_5b_host(x, bv, true);  k::dequantize_block_manifold_5b_host(bv, xv[3]);
            k::quantize_block_manifold_5b_host(x, bk, false); k::dequantize_block_manifold_5b_host(bk, xk[3]);
        }

        for (int i = 0; i < 256; ++i) {
            sum_energy += (double) x[i] * x[i];
            for (int b = 0; b < 4; ++b) {
                const double e = x[i] - xv[b][i];
                sum_mse[b] += e * e;
                sum_self[b] += (double) x[i] * xk[b][i];
            }
        }
    }

    const double rel[4] = {sum_mse[0] / sum_energy, sum_mse[1] / sum_energy,
                           sum_mse[2] / sum_energy, sum_mse[3] / sum_energy};
    const double ratio[4] = {sum_self[0] / sum_energy, sum_self[1] / sum_energy,
                             sum_self[2] / sum_energy, sum_self[3] / sum_energy};

    std::printf("  rel MSE: 2b=%.5f, 3b=%.5f, 4b=%.5f, 5b=%.5f\n", rel[0], rel[1], rel[2], rel[3]);
    std::printf("  key projection <k, k_hat>/||k||^2: 2b=%.6f, 3b=%.6f, 4b=%.6f, 5b=%.6f (ideal 1.000000)\n",
                ratio[0], ratio[1], ratio[2], ratio[3]);

    CHECK(rel[0] < 0.13,  "manifold_2b rel MSE %.5f exceeds 0.13", rel[0]);
    CHECK(rel[1] < 0.042, "manifold_3b rel MSE %.5f exceeds 0.042", rel[1]);
    CHECK(rel[2] < 0.012, "manifold_4b rel MSE %.5f exceeds 0.012", rel[2]);
    CHECK(rel[3] < 0.0035, "manifold_5b rel MSE %.5f exceeds 0.0035", rel[3]);
    CHECK(rel[3] < rel[2] && rel[2] < rel[1] && rel[1] < rel[0], "distortion not strictly decreasing with bits");
    for (int b = 0; b < 4; ++b) {
        CHECK(std::fabs(ratio[b] - 1.0) < 2e-3, "manifold_%db key projection bias %.6f", b + 2, ratio[b]);
    }

    if (g_fail > 0) {
        std::fprintf(stderr, "kv_manifold_test FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("kv_manifold_test PASSED\n");
    return 0;
}
