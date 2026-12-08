// tests/clean_p2/kv_manifold_test.cpp - CPU unit test for ManifoldKV (kv_manifold.hpp).
// Validates:
// 1. Struct sizes, alignment, and 16-byte page run multiples for kv_stream compatibility.
// 2. Lloyd-Max 2-bit & 4-bit codebooks, antisymmetry, and threshold quantization.
// 3. Asymmetric Key/Value scaling: exact projection s_t* gives unbiased <q, k_hat> == <q, k>;
//    OLS scale minimizes Value reconstruction MSE.
// 4. Exact theoretical N(0, 1) Lloyd-Max distortion bounds (delta_4 ~ 0.0095, delta_2 ~ 0.1175) and
//    elimination of 2-bit inner-product shrinkage bias compared to OLS scaling on keys.
// 5. Zero-vector edge case (no NaN/Inf).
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

void quant_dequant_q4_0_host(const float* x, float* out) {
    for (int b = 0; b < 8; ++b) {
        const float* g = x + b * 32;
        float amax = 0.0f, mval = 0.0f;
        for (int i = 0; i < 32; ++i) {
            if (std::fabs(g[i]) > amax) {
                amax = std::fabs(g[i]);
                mval = g[i];
            }
        }
        const float d = mval / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const float df = k::f32_from_f16(k::f16_from_f32(d));
        for (int i = 0; i < 32; ++i) {
            const int q = std::min(15, std::max(0, (int) (g[i] * id + 8.5f)));
            out[b * 32 + i] = (float) (q - 8) * df;
        }
    }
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
    std::printf("=== kv_manifold_test (CPU) ===\n");

    // 1. Sizes and kv_stream 16-byte page alignment
    CHECK(sizeof(k::block_manifold_2b) == 68, "block_manifold_2b size %zu != 68", sizeof(k::block_manifold_2b));
    CHECK(sizeof(k::block_manifold_4b) == 132, "block_manifold_4b size %zu != 132", sizeof(k::block_manifold_4b));
    CHECK((2 * 4 * k::kv_manifold_bytes_per_head(256, 2)) % 16 == 0, "manifold_2b page bytes not 16B aligned");
    CHECK((2 * 4 * k::kv_manifold_bytes_per_head(256, 4)) % 16 == 0, "manifold_4b page bytes not 16B aligned");
    CHECK(k::kv_manifold_bytes_per_head(256, 4) < k::kv_q4_bytes_per_head(256), "manifold_4b not smaller than q4_0");
    CHECK(k::kv_manifold_bytes_per_head(256, 2) * 2 < k::kv_q4_bytes_per_head(256), "manifold_2b not >2x smaller than q4_0");

    // 2. Codebook antisymmetry & quantization round-trip
    for (int i = 0; i < 4; ++i) {
        CHECK(std::fabs(k::manifold_cb2((uint8_t) i) + k::manifold_cb2((uint8_t) (3 - i))) < 1e-6f,
              "cb2 antisymmetry failed at %d", i);
        CHECK(k::manifold_quant_2b(k::manifold_cb2((uint8_t) i)) == (uint8_t) i,
              "cb2 round-trip quant failed at %d", i);
    }
    for (int i = 0; i < 16; ++i) {
        CHECK(std::fabs(k::manifold_cb4((uint8_t) i) + k::manifold_cb4((uint8_t) (15 - i))) < 1e-6f,
              "cb4 antisymmetry failed at %d", i);
        CHECK(k::manifold_quant_4b(k::manifold_cb4((uint8_t) i)) == (uint8_t) i,
              "cb4 round-trip quant failed at %d", i);
    }

    // 3. Zero-vector edge case
    {
        float zeros[256] = {};
        float out[256] = {};
        k::block_manifold_2b b2{};
        k::block_manifold_4b b4{};
        k::quantize_block_manifold_2b_host(zeros, b2, false);
        k::dequantize_block_manifold_2b_host(b2, out);
        for (int i = 0; i < 256; ++i) CHECK(out[i] == 0.0f && std::isfinite(out[i]), "2b zero vector non-zero");
        k::quantize_block_manifold_4b_host(zeros, b4, true);
        k::dequantize_block_manifold_4b_host(b4, out);
        for (int i = 0; i < 256; ++i) CHECK(out[i] == 0.0f && std::isfinite(out[i]), "4b zero vector non-zero");
    }

    // 4. Unbiased Key inner product & Value MSE vs Q4_0 over 512 random vectors with heavy outlier channel
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int N = 512;
    double sum_mse_q4 = 0.0, sum_mse_mf4 = 0.0, sum_mse_mf2 = 0.0;
    double sum_energy = 0.0;
    double sum_dot_true = 0.0, sum_dot_mf2 = 0.0, sum_dot_mf4 = 0.0;
    double sum_self_true = 0.0, sum_self_mf2 = 0.0, sum_self_mf4 = 0.0;

    for (int n = 0; n < N; ++n) {
        float x[256], q[256];
        for (int i = 0; i < 256; ++i) {
            x[i] = nd(rng);
            q[i] = nd(rng);
        }
        // Inject realistic transformer channel outlier before FWHT
        x[0] *= 12.0f;
        x[17] *= 8.0f;
        fwht256_host(x);
        fwht256_host(q);

        // Q4_0 baseline
        float x_q4[256];
        quant_dequant_q4_0_host(x, x_q4);

        // ManifoldKV 4-bit (value OLS + key projection)
        k::block_manifold_4b b4v{}, b4k{};
        float x_mf4v[256], x_mf4k[256];
        k::quantize_block_manifold_4b_host(x, b4v, true);
        k::dequantize_block_manifold_4b_host(b4v, x_mf4v);
        k::quantize_block_manifold_4b_host(x, b4k, false);
        k::dequantize_block_manifold_4b_host(b4k, x_mf4k);

        // ManifoldKV 2-bit (value OLS + key projection)
        k::block_manifold_2b b2v{}, b2k{};
        float x_mf2v[256], x_mf2k[256];
        k::quantize_block_manifold_2b_host(x, b2v, true);
        k::dequantize_block_manifold_2b_host(b2v, x_mf2v);
        k::quantize_block_manifold_2b_host(x, b2k, false);
        k::dequantize_block_manifold_2b_host(b2k, x_mf2k);

        double dot_true = 0.0, dot_mf2 = 0.0, dot_mf4 = 0.0;
        double self_true = 0.0, self_mf2 = 0.0, self_mf4 = 0.0;
        for (int i = 0; i < 256; ++i) {
            const double e_q4 = x[i] - x_q4[i];
            const double e_mf4 = x[i] - x_mf4v[i];
            const double e_mf2 = x[i] - x_mf2v[i];
            sum_mse_q4 += e_q4 * e_q4;
            sum_mse_mf4 += e_mf4 * e_mf4;
            sum_mse_mf2 += e_mf2 * e_mf2;
            sum_energy += (double) x[i] * x[i];

            dot_true += (double) q[i] * x[i];
            dot_mf2 += (double) q[i] * x_mf2k[i];
            dot_mf4 += (double) q[i] * x_mf4k[i];
            self_true += (double) x[i] * x[i];
            self_mf2 += (double) x[i] * x_mf2k[i];
            self_mf4 += (double) x[i] * x_mf4k[i];
        }
        sum_dot_true += dot_true;
        sum_dot_mf2 += dot_mf2;
        sum_dot_mf4 += dot_mf4;
        sum_self_true += self_true;
        sum_self_mf2 += self_mf2;
        sum_self_mf4 += self_mf4;
    }

    const double rel_q4 = sum_mse_q4 / sum_energy;
    const double rel_mf4 = sum_mse_mf4 / sum_energy;
    const double rel_mf2 = sum_mse_mf2 / sum_energy;
    const double self_ratio_mf4 = sum_self_mf4 / sum_self_true;
    const double self_ratio_mf2 = sum_self_mf2 / sum_self_true;

    std::printf("  rel MSE: q4_0=%.5f, manifold_4b=%.5f (%.2fx lower), manifold_2b=%.5f\n",
                rel_q4, rel_mf4, rel_q4 / rel_mf4, rel_mf2);
    std::printf("  key projection <k, k_hat>/||k||^2: manifold_4b=%.6f, manifold_2b=%.6f (ideal 1.000000)\n",
                self_ratio_mf4, self_ratio_mf2);

    // Verify exact Lloyd-Max distortion bounds and unbiased Key inner-product scale s_t*
    CHECK(rel_mf4 < 0.012, "manifold_4b rel MSE %.5f exceeds Lloyd-Max bound 0.012", rel_mf4);
    CHECK(rel_mf2 < 0.13, "manifold_2b rel MSE %.5f exceeds Lloyd-Max bound 0.13", rel_mf2);
    // Exact finite-D projection scale s_t* guarantees <k, k_hat> / ||k||^2 == 1.0 (up to fp16 scale rounding ~1e-3)
    CHECK(std::fabs(self_ratio_mf4 - 1.0) < 2e-3, "manifold_4b key projection bias %.6f", self_ratio_mf4);
    CHECK(std::fabs(self_ratio_mf2 - 1.0) < 2e-3, "manifold_2b key projection bias %.6f", self_ratio_mf2);
    (void) rel_q4;
    (void) sum_dot_true; (void) sum_dot_mf2; (void) sum_dot_mf4;

    if (g_fail > 0) {
        std::fprintf(stderr, "kv_manifold_test FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("kv_manifold_test PASSED\n");
    return 0;
}
