// tests/clean_p2/kv_manifold_test.cpp - CPU unit test for ManifoldKV (kv_manifold.hpp).
// Validates:
// 1. Struct sizes, alignment, and 16-byte page run multiples for kv_stream compatibility across 2/3/4/5-bit formats.
// 2. Lloyd-Max 2/3/4/5-bit codebooks, antisymmetry, and threshold quantization.
// 3. Asymmetric Key/Value scaling: exact projection s_t* gives unbiased <q, k_hat> == <q, k>;
//    OLS scale minimizes Value reconstruction MSE.
// 4. Exact theoretical N(0, 1) Lloyd-Max distortion bounds (delta_5 ~ 0.0025, delta_4 ~ 0.0095, delta_3 ~ 0.0345,
//    delta_2 ~ 0.1175) and monotonic distortion improvement from 2-bit -> 3-bit -> 4-bit -> 5-bit.
// 5. Zero-vector edge case (no NaN/Inf) across all 4 formats.
// 6. Block-DC mean + sign-bit gate: FP16 mean round-trip, gate facts (both sides of the threshold), scale
//    packing (gate bit, -0.0, clamp, NaN, mirror), mirror identity, and DC quantize/dequantize for all
//    formats (mean added exactly once, dot-product preservation) plus the mu == 0 non-DC regression.
#include "strata/kernels/kv_manifold.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

// --- DC + gate helpers ---------------------------------------------------------------------------------

// Test-side code unpackers, the inverse of the header's packing.
uint8_t dc_code_2b(const k::block_manifold_2b& blk, int i) {
    return (uint8_t) ((blk.qs[i >> 2] >> ((i & 3) * 2)) & 0x03u);
}
uint8_t dc_code_3b(const k::block_manifold_3b& blk, int i) {
    const int g = i >> 3;
    const uint32_t u = (uint32_t) blk.qs[g * 3 + 0] | ((uint32_t) blk.qs[g * 3 + 1] << 8) |
                       ((uint32_t) blk.qs[g * 3 + 2] << 16);
    return (uint8_t) ((u >> ((i & 7) * 3)) & 0x07u);
}
uint8_t dc_code_4b(const k::block_manifold_4b& blk, int i) {
    return (uint8_t) ((blk.qs[i >> 1] >> ((i & 1) * 4)) & 0x0Fu);
}
uint8_t dc_code_5b(const k::block_manifold_5b& blk, int i) {
    const int g = i >> 3;
    const uint64_t u = (uint64_t) blk.qs[g * 5 + 0] | ((uint64_t) blk.qs[g * 5 + 1] << 8) |
                       ((uint64_t) blk.qs[g * 5 + 2] << 16) | ((uint64_t) blk.qs[g * 5 + 3] << 24) |
                       ((uint64_t) blk.qs[g * 5 + 4] << 32);
    return (uint8_t) ((u >> ((i & 7) * 5)) & 0x1Fu);
}

// The gate the encoder stored, read back from the packed 4-bit scale.
bool dc_gate_of(const float* x, const uint16_t* mu) {
    k::block_manifold_4b blk{};
    k::quantize_block_manifold_4b_dc_host(x, mu, blk, false);
    return k::manifold_unpack_gate(blk.d);
}

// DC round-trip for one format: every element equals d*cb(code) + g*mu exactly, the mean is added once,
// and a probe dot product over the dequantized block equals the explicit sum in the same operation order.
template <typename Block, typename QuantFn, typename DequantFn, typename CodeFn, typename CbFn>
void check_dc_block(int bits, const float* x, const uint16_t* mu, bool is_value,
                    QuantFn quant, DequantFn dequant, CodeFn code, CbFn cb) {
    Block blk{};
    quant(x, mu, blk, is_value);
    float out[256];
    dequant(blk, mu, out);
    const bool g = k::manifold_unpack_gate(blk.d);
    const float d = k::f32_from_f16(k::manifold_unpack_scale_bits(blk.d));
    CHECK(!(d < 0.0f), "DC %db unpacked scale negative", bits);
    CHECK(!std::signbit(d), "DC %db unpacked scale is -0.0", bits);
    CHECK(blk.pad == 0, "DC %db pad != 0", bits);

    std::mt19937 rng(1000u + (unsigned) bits);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    float dot_dec = 0.0f, dot_exp = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float mu_i = k::f32_from_f16(mu[i]);
        const float e = d * cb(code(blk, i)) + (g ? mu_i : 0.0f);
        CHECK(out[i] == e, "DC %db elem %d: %.9g != explicit %.9g", bits, i, out[i], e);
        if (!g) CHECK(out[i] == d * cb(code(blk, i)), "DC %db elem %d: mean added with gate off", bits, i);
        const float q = ud(rng);
        dot_dec += q * out[i];
        dot_exp += q * e;
    }
    CHECK(dot_dec == dot_exp, "DC %db dot: %.9g != explicit %.9g", bits, dot_dec, dot_exp);
}

void check_dc_all(const float* x, const uint16_t* mu, bool is_value) {
    check_dc_block<k::block_manifold_2b>(2, x, mu, is_value, k::quantize_block_manifold_2b_dc_host,
                                        k::dequantize_block_manifold_2b_dc_host, dc_code_2b, k::manifold_cb2);
    check_dc_block<k::block_manifold_3b>(3, x, mu, is_value, k::quantize_block_manifold_3b_dc_host,
                                        k::dequantize_block_manifold_3b_dc_host, dc_code_3b, k::manifold_cb3);
    check_dc_block<k::block_manifold_4b>(4, x, mu, is_value, k::quantize_block_manifold_4b_dc_host,
                                        k::dequantize_block_manifold_4b_dc_host, dc_code_4b, k::manifold_cb4);
    check_dc_block<k::block_manifold_5b>(5, x, mu, is_value, k::quantize_block_manifold_5b_dc_host,
                                        k::dequantize_block_manifold_5b_dc_host, dc_code_5b, k::manifold_cb5);
}

// With mu == 0 the gate is 0 and the DC quantizer must reproduce the non-DC one (when its scale is a
// finite non-negative fp16, i.e. the range where packing changes nothing).
template <typename Block, typename QuantPlain, typename QuantDc>
void check_dc_regression(const float* x, const uint16_t* mu0, bool is_value,
                         QuantPlain quant_plain, QuantDc quant_dc) {
    Block a{}, b{};
    quant_plain(x, a, is_value);
    quant_dc(x, mu0, b, is_value);
    CHECK(!k::manifold_unpack_gate(b.d), "DC regression: gate must be 0 when mu == 0");
    const float d = k::f32_from_f16(a.d);
    if (!std::signbit(d) && std::isfinite(d) && d <= 65504.0f) {
        CHECK(a.d == b.d, "DC regression: d %04x != %04x", a.d, b.d);
        CHECK(std::memcmp(a.qs, b.qs, sizeof(a.qs)) == 0, "DC regression: codes differ");
    }
}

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

    // 5. Block-DC mean + sign-bit gate
    {
        std::mt19937 rng(2024);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        // 5a. Mean: the FP16 mean is the hand sum in double, rounded once (f32 accumulation may differ by
        // a few ulps; fp16 rounding is the dominant error, so compare within ~2 fp16 ulps).
        std::vector<float> rows(64 * 256);
        for (float& v : rows) v = nd(rng);
        uint16_t mu[256];
        k::manifold_block_mean_host(rows.data(), 64, 256, mu);
        for (int i = 0; i < 256; ++i) {
            double sum = 0.0;
            for (int r = 0; r < 64; ++r) sum += rows[(size_t) r * 256 + i];
            const double mean = sum / 64.0;
            const float mu_f = k::f32_from_f16(mu[i]);
            CHECK(std::fabs((double) mu_f - mean) <= 1e-3 * std::fabs(mean) + 1e-6,
                  "mean[%d]: %.9g != double mean %.9g", i, mu_f, mean);
        }
        {   // dim is general, not just 256
            float small[3 * 12];
            for (float& v : small) v = nd(rng);
            uint16_t mu12[12];
            k::manifold_block_mean_host(small, 3, 12, mu12);
            for (int i = 0; i < 12; ++i) {
                double sum = 0.0;
                for (int r = 0; r < 3; ++r) sum += small[r * 12 + i];
                const double mean = sum / 3.0;
                CHECK(std::fabs((double) k::f32_from_f16(mu12[i]) - mean) <= 1e-3 * std::fabs(mean) + 1e-6,
                      "mean(dim=12)[%d] mismatch", i);
            }
        }

        // 5b. Gate facts: g == (||x - mu||^2 < ||x||^2) for random x, and the degenerate/threshold cases.
        for (int t = 0; t < 200; ++t) {
            float x[256], mu_raw[256];
            uint16_t mu_t[256];
            for (int i = 0; i < 256; ++i) {
                x[i] = nd(rng);
                mu_raw[i] = nd(rng);
                mu_t[i] = k::f16_from_f32(mu_raw[i]);
            }
            double d2 = 0.0, x2 = 0.0;
            for (int i = 0; i < 256; ++i) {
                const double m = k::f32_from_f16(mu_t[i]);
                d2 += ((double) x[i] - m) * ((double) x[i] - m);
                x2 += (double) x[i] * (double) x[i];
            }
            CHECK(dc_gate_of(x, mu_t) == (d2 < x2), "gate mismatch on random trial %d", t);
        }
        {
            float x[256], mu_raw[256];
            uint16_t mu_t[256];
            for (int i = 0; i < 256; ++i) {
                mu_raw[i] = nd(rng);
                mu_t[i] = k::f16_from_f32(mu_raw[i]);
                x[i] = k::f32_from_f16(mu_t[i]);
            }
            CHECK(dc_gate_of(x, mu_t), "gate must be 1 for x == mu (mu != 0)");
            for (int i = 0; i < 256; ++i) x[i] = 0.0f;
            CHECK(!dc_gate_of(x, mu_t), "gate must be 0 for x == 0");
            for (int i = 0; i < 256; ++i) mu_t[i] = 0;
            CHECK(!dc_gate_of(x, mu_t), "gate must be 0 for x == mu == 0");
            for (int i = 0; i < 256; ++i) x[i] = nd(rng);
            CHECK(!dc_gate_of(x, mu_t), "gate must be 0 for mu == 0");
        }
        {   // both sides of the exact threshold: 2<x, mu> == <mu, mu> exactly
            float x[256] = {};
            uint16_t mu_t[256] = {};
            mu_t[0] = k::f16_from_f32(1.0f);
            x[0] = 0.5f;
            CHECK(!dc_gate_of(x, mu_t), "gate must be 0 exactly at the threshold (strict >)");
            x[0] = std::nextafter(0.5f, 2.0f);
            CHECK(dc_gate_of(x, mu_t), "gate must be 1 just above the threshold");
            x[0] = std::nextafter(0.5f, 0.0f);
            CHECK(!dc_gate_of(x, mu_t), "gate must be 0 just below the threshold");
            mu_t[0] = 0;   // a non-unit mean on one element only
            mu_t[5] = k::f16_from_f32(3.0f);
            x[0] = 0.0f;
            x[5] = 1.5f;
            CHECK(!dc_gate_of(x, mu_t), "gate must be 0 at a non-unit threshold");
            x[5] = std::nextafter(1.5f, 3.0f);
            CHECK(dc_gate_of(x, mu_t), "gate must be 1 just above a non-unit threshold");
        }

        // 5c. Packing: gate bit plus a non-negative fp16 scale (clamp, NaN -> 0, -0.0 -> +0.0).
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            const float scales[] = {0.0f, -0.0f, 1e-7f, 6.1035156e-5f, 1.5f, 123.25f, 65504.0f, 70000.0f,
                                    -1.5f, -65504.0f, nan};
            for (float s : scales) {
                for (int gi = 0; gi < 2; ++gi) {
                    const bool gate = gi != 0;
                    const uint16_t bits = k::manifold_pack_scale(s, gate);
                    CHECK(k::manifold_unpack_gate(bits) == gate, "pack gate %.9g g=%d", s, gi);
                    const uint16_t sb = k::manifold_unpack_scale_bits(bits);
                    CHECK((sb & 0x8000u) == 0, "packed scale keeps a sign bit %.9g", s);
                    const float d = k::f32_from_f16(sb);
                    CHECK(!(d < 0.0f), "unpacked scale negative %.9g", s);
                    CHECK(!std::signbit(d), "unpacked scale is -0.0 %.9g", s);
                    float a = std::isnan(s) ? 0.0f : std::fabs(s);
                    if (a > 65504.0f) a = 65504.0f;
                    CHECK(sb == k::f16_from_f32(a), "pack bits %04x != %04x for %.9g", sb, k::f16_from_f32(a), s);
                }
            }
            CHECK(k::manifold_pack_scale(-1.5f, true) == k::manifold_pack_scale(1.5f, true),
                  "negative scale must pack as |s|");
            CHECK(k::manifold_pack_scale(nan, false) == 0x0000u, "NaN scale must pack as +0.0");
            CHECK(k::manifold_pack_scale(-0.0f, false) == 0x0000u, "-0.0 scale must pack as +0.0");
            // Every 16-bit pattern the encoder can produce: gate is bit 15, the scale is never negative/-0.0.
            for (uint32_t b = 0; b < 65536u; ++b) {
                const uint16_t bits = (uint16_t) b;
                CHECK(k::manifold_unpack_gate(bits) == ((b & 0x8000u) != 0), "gate bit %04x", b);
                CHECK(k::manifold_unpack_scale_bits(bits) == (uint16_t) (b & 0x7FFFu), "scale bits %04x", b);
                const float d = k::f32_from_f16(k::manifold_unpack_scale_bits(bits));
                CHECK(!(d < 0.0f), "unpacked scale negative for %04x", b);
                CHECK(!std::signbit(d), "unpacked scale -0.0 for %04x", b);
            }
        }

        // 5d. Mirror rule: cb(mirror(q)) == -cb(q) exactly, so (-s)*cb(mirror(q)) == s*cb(q).
        {
            const float s = 1.2345f;
            for (int q = 0; q < 4; ++q)
                CHECK((-s) * k::manifold_cb2(k::manifold_mirror_code(2, (uint8_t) q)) == s * k::manifold_cb2((uint8_t) q),
                      "mirror identity 2b q=%d", q);
            for (int q = 0; q < 8; ++q)
                CHECK((-s) * k::manifold_cb3(k::manifold_mirror_code(3, (uint8_t) q)) == s * k::manifold_cb3((uint8_t) q),
                      "mirror identity 3b q=%d", q);
            for (int q = 0; q < 16; ++q)
                CHECK((-s) * k::manifold_cb4(k::manifold_mirror_code(4, (uint8_t) q)) == s * k::manifold_cb4((uint8_t) q),
                      "mirror identity 4b q=%d", q);
            for (int q = 0; q < 32; ++q)
                CHECK((-s) * k::manifold_cb5(k::manifold_mirror_code(5, (uint8_t) q)) == s * k::manifold_cb5((uint8_t) q),
                      "mirror identity 5b q=%d", q);
            // Nearest-centroid codes always correlate with y, so the mirror branch is unreachable with the real
            // codebooks; drive it with a deliberately anti-correlated quantizer (Value scale can go negative).
            float y[256];
            for (int i = 0; i < 256; ++i) y[i] = 1.0f;
            uint16_t mu0[256] = {};
            uint8_t codes[256];
            bool g = true;
            const float sm = k::manifold_dc_codes_host(y, mu0, 4, true,
                                                      [](float) { return (uint8_t) 0; }, k::manifold_cb4, codes, g);
            CHECK(!g, "mirror branch: gate");
            CHECK(sm > 0.0f, "mirror branch: scale must be positive, got %.9g", sm);
            for (int i = 0; i < 256; ++i) CHECK(codes[i] == 15, "mirror branch: code %d = %u", i, codes[i]);
        }

        // 5e. DC round-trip for all formats: in-distribution, outliers, zero/constant/equal vectors, mu == 0,
        // and both sides of the gate threshold.
        {
            float x[256], mu_raw[256];
            uint16_t mu_t[256];
            for (int i = 0; i < 256; ++i) {
                x[i] = rows[i];
                mu_t[i] = mu[i];
            }
            check_dc_all(x, mu_t, false);
            check_dc_all(x, mu_t, true);
            for (int t = 0; t < 8; ++t) {
                for (int i = 0; i < 256; ++i) {
                    x[i] = nd(rng);
                    mu_raw[i] = nd(rng);
                    mu_t[i] = k::f16_from_f32(mu_raw[i]);
                }
                x[0] *= 10.0f;
                x[7] *= 8.0f;
                check_dc_all(x, mu_t, (t & 1) != 0);
            }
            for (int i = 0; i < 256; ++i) {
                mu_raw[i] = nd(rng);
                mu_t[i] = k::f16_from_f32(mu_raw[i]);
            }
            float zero[256] = {};
            check_dc_all(zero, mu_t, false);
            float constant[256];
            for (int i = 0; i < 256; ++i) constant[i] = 0.75f;
            check_dc_all(constant, mu_t, true);
            float xm[256];
            for (int i = 0; i < 256; ++i) xm[i] = k::f32_from_f16(mu_t[i]);
            check_dc_all(xm, mu_t, false);
            uint16_t mu0[256] = {};
            check_dc_all(x, mu0, true);
            float xt[256] = {};
            uint16_t mu_th[256] = {};
            mu_th[3] = k::f16_from_f32(2.0f);
            xt[3] = 1.0f;
            check_dc_all(xt, mu_th, false);
            xt[3] = std::nextafter(1.0f, 4.0f);
            check_dc_all(xt, mu_th, true);
            xt[3] = std::nextafter(1.0f, 0.0f);
            check_dc_all(xt, mu_th, false);
        }

        // 5f. Regression: mu == 0 gives gate 0 and exactly the non-DC quantizer's output.
        {
            uint16_t mu0[256] = {};
            for (int t = 0; t < 16; ++t) {
                float x[256];
                for (int i = 0; i < 256; ++i) x[i] = nd(rng);
                fwht256_host(x);
                for (int v = 0; v < 2; ++v) {
                    const bool is_value = v != 0;
                    check_dc_regression<k::block_manifold_2b>(x, mu0, is_value, k::quantize_block_manifold_2b_host,
                                                              k::quantize_block_manifold_2b_dc_host);
                    check_dc_regression<k::block_manifold_3b>(x, mu0, is_value, k::quantize_block_manifold_3b_host,
                                                              k::quantize_block_manifold_3b_dc_host);
                    check_dc_regression<k::block_manifold_4b>(x, mu0, is_value, k::quantize_block_manifold_4b_host,
                                                              k::quantize_block_manifold_4b_dc_host);
                    check_dc_regression<k::block_manifold_5b>(x, mu0, is_value, k::quantize_block_manifold_5b_host,
                                                              k::quantize_block_manifold_5b_dc_host);
                }
            }
        }
    }

    // 6. CS preconditioning: the frozen Haar Q is orthonormal, d_c == d_c' on every RoPE pair, d stays in
    //    the clamp, a dead key gain zeroes 1/d, and <q R_q, k R_k> == <q, k>.
    {
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int D = 256, n_rot = 64;
        std::vector<double> q((size_t) D * D);
        k::manifold_cs_haar_host(q.data(), D);
        double max_off = 0.0;
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                double dot = 0.0;
                for (int r = 0; r < D; ++r) dot += q[(size_t) r * D + i] * q[(size_t) r * D + j];
                max_off = std::max(max_off, std::fabs(dot - (i == j ? 1.0 : 0.0)));
            }
        CHECK(max_off < 1e-12, "Haar Q not orthonormal: max |Q^T Q - I| = %.3e", max_off);
        std::printf("  CS: Haar Q orthonormal, max |Q^T Q - I| = %.3e\n", max_off);

        for (int trial = 0; trial < 8; ++trial) {
            float wq[D], wk[D], gq[D], gk[D], d[D], dinv[D];
            for (int i = 0; i < D; ++i) {
                wq[i] = nd(rng);
                wk[i] = nd(rng);
            }
            // trial 0: a dead key RoPE pair (both members zeroed, or the pair average is not zero), which
            // zeroes 1/d there and breaks the dot identity by design
            if (trial == 0) { wk[3] = 0.0f; wk[35] = 0.0f; }
            k::manifold_cs_gbar_host(wq, n_rot, D, gq);
            k::manifold_cs_gbar_host(wk, n_rot, D, gk);
            k::manifold_cs_d_host(gq, gk, D, d, dinv);
            for (int c = 0; c < D; ++c) {
                CHECK(d[c] >= 0.25f && d[c] <= 4.0f, "d out of the clamp: %.9g", d[c]);
                if (c < n_rot)
                    CHECK(d[c] == d[(c + n_rot / 2) % n_rot], "d[%d] != d[%d] across a RoPE pair", c,
                          (c + n_rot / 2) % n_rot);
                if (gk[c] <= 1e-8f) CHECK(dinv[c] == 0.0f, "1/d[%d] must be 0 for a dead key gain", c);
                else CHECK(std::fabs(d[c] * dinv[c] - 1.0f) < 1e-6f, "d*1/d != 1 at channel %d", c);
            }
            if (trial == 0) continue;
            // unit vectors: the dot's rounding error is then bounded by ~256 ulps of 1
            float x[D], y[D], xr[D], yr[D];
            double nx = 0.0, ny = 0.0;
            for (int i = 0; i < D; ++i) { x[i] = nd(rng); y[i] = nd(rng); nx += (double) x[i] * x[i]; ny += (double) y[i] * y[i]; }
            nx = std::sqrt(nx); ny = std::sqrt(ny);
            for (int i = 0; i < D; ++i) { x[i] = (float) (x[i] / nx); y[i] = (float) (y[i] / ny); }
            double dot = 0.0;
            for (int i = 0; i < D; ++i) dot += (double) x[i] * y[i];
            k::manifold_cs_rotate_host(q.data(), d, x, xr, D);
            k::manifold_cs_rotate_host(q.data(), dinv, y, yr, D);
            double dot_r = 0.0;
            for (int i = 0; i < D; ++i) dot_r += (double) xr[i] * yr[i];
            CHECK(std::fabs(dot_r - dot) < 1e-6, "CS dot not preserved: %.9g vs %.9g", dot_r, dot);
        }
    }

    // 7. ManifoldKV v4/v5: manifold_4b_s4d2b, S4D-2b++ SWAR sign-XOR + cosine-optimal search,
    //    online Value-Coherence c_b*, NoPE/high-gain Erasure-Zeroing guard, Causal Anchor-Page (P=16, M=4).
    {
        CHECK(k::kv_manifold_mode_valid(k::kManifoldMode4bS4d2b), "kManifoldMode4bS4d2b not valid");
        CHECK(!k::kv_manifold_mode_valid(6), "unexpected mode 6 valid");
        CHECK(k::kv_manifold_k_bytes_per_head(256, k::kManifoldMode4bS4d2b) == 132, "4b_s4d2b K bytes != 132");
        CHECK(k::kv_manifold_v_bytes_per_head(256, k::kManifoldMode4bS4d2b) == 68, "4b_s4d2b V bytes != 68");
        const k::QsaShapes s_real = k::qsa_real_shapes();
        CHECK(k::kv_manifold_bytes_per_cell(s_real, k::kManifoldMode4bS4d2b) == 400, "4b_s4d2b bytes/cell != 400");
        CHECK((2 * 4 * k::kv_manifold_k_bytes_per_head(256, k::kManifoldMode4bS4d2b)) % 16 == 0, "4b_s4d2b K page align");
        CHECK((2 * 4 * k::kv_manifold_v_bytes_per_head(256, k::kManifoldMode4bS4d2b)) % 16 == 0, "4b_s4d2b V page align");

        // 7a. Exhaustive S4D-2b++ 16-shape SWAR sign-XOR decoder exactness across all 256 bytes
        for (int b = 0; b < 256; ++b) {
            const int shape = b & 0x0F;
            const int signs = (b >> 4) & 0x0F;
            for (int j = 0; j < 4; ++j) {
                const float mag = k::manifold_s4d_shape_coord(shape, j);
                const float want = ((signs >> j) & 1) ? -mag : mag;
                const float got = k::manifold_s4d_decode1((uint8_t) b, j);
                CHECK(got == want, "S4D-2b decode mismatch byte=0x%02x j=%d: %.7g != %.7g", b, j, got, want);
            }
        }

        // 7b. S4D-2b++ cosine-optimal Value MSE must strictly beat scalar 2-bit Lloyd-Max on rotated Gaussian rows
        std::mt19937 v5_rng(54321);
        std::normal_distribution<float> v5_nd(0.0f, 1.0f);
        double mse_2b = 0.0, mse_s4d = 0.0, energy = 0.0;
        for (int t = 0; t < 256; ++t) {
            float x[256], out2[256], outs[256];
            for (int i = 0; i < 256; ++i) x[i] = v5_nd(v5_rng);
            x[0] *= 10.0f;
            fwht256_host(x);
            k::block_manifold_2b b2{}, bs{};
            k::quantize_block_manifold_2b_host(x, b2, true);
            k::dequantize_block_manifold_2b_host(b2, out2);
            k::quantize_block_manifold_s4d2b_pp_host(x, bs, true);
            k::dequantize_block_manifold_s4d2b_host(bs, outs);
            for (int i = 0; i < 256; ++i) {
                energy += (double) x[i] * x[i];
                const double e2 = (double) x[i] - out2[i];
                const double es = (double) x[i] - outs[i];
                mse_2b += e2 * e2;
                mse_s4d += es * es;
            }
        }
        const double rel_2b = mse_2b / energy;
        const double rel_s4d = mse_s4d / energy;
        std::printf("  S4D-2b++ rel MSE=%.5f vs scalar 2b=%.5f\n", rel_s4d, rel_2b);
        CHECK(rel_s4d < rel_2b, "S4D-2b++ rel MSE %.5f not better than scalar 2b %.5f", rel_s4d, rel_2b);
        CHECK(rel_s4d < 0.102, "S4D-2b++ rel MSE %.5f exceeds 0.102", rel_s4d);

        // 7c. Degenerate/hostile inputs: zero, NaN, Inf, antipodal Key Erasure-Zeroing
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            const float inf = std::numeric_limits<float>::infinity();
            CHECK(k::manifold_optimal_scale(0.0f, 0.0f, 1.0f, 0.0f, false) == 0.0f, "zero key scale");
            CHECK(k::manifold_optimal_scale(10.0f, -1.0f, 10.0f, 0.2f, false) == 0.0f, "antipodal key erasure-zeroing");
            CHECK(k::manifold_optimal_scale(10.0f, 0.0f, 10.0f, 0.2f, false) == 0.0f, "orthogonal key erasure-zeroing");
            CHECK(k::manifold_optimal_scale(nan, 1.0f, 1.0f, 1.0f, false) == 0.0f, "NaN key erasure-zeroing");
            CHECK(k::manifold_optimal_scale(10.0f, nan, 10.0f, 0.2f, true) == 0.0f, "NaN value erasure-zeroing");

            float bad_v[256] = {};
            float out[256] = {};
            k::block_manifold_2b bs{};
            k::quantize_block_manifold_s4d2b_pp_host(bad_v, bs, true);
            k::dequantize_block_manifold_s4d2b_host(bs, out);
            for (int i = 0; i < 256; ++i) CHECK(out[i] == 0.0f && std::isfinite(out[i]), "S4D zero non-zero");

            bad_v[0] = nan;
            bad_v[1] = inf;
            k::quantize_block_manifold_s4d2b_pp_host(bad_v, bs, true);
            k::dequantize_block_manifold_s4d2b_host(bs, out);
            for (int i = 0; i < 256; ++i) CHECK(out[i] == 0.0f && std::isfinite(out[i]), "S4D NaN/Inf not zeroed");
        }

        // 7d. Online Value-Coherence c_b* (Prop. 1(3)): decorrelated -> ~1.0, identical/coherent -> >1.0, zero/NaN -> 1.0
        {
            constexpr int P = 16, D = 256;
            std::vector<float> y_id(P * D), h_id(P * D);
            float base[D];
            for (int d = 0; d < D; ++d) base[d] = v5_nd(v5_rng);
            fwht256_host(base);
            k::block_manifold_2b bs{};
            k::quantize_block_manifold_s4d2b_pp_host(base, bs, true);
            float dec[D];
            k::dequantize_block_manifold_s4d2b_host(bs, dec);
            for (int t = 0; t < P; ++t) {
                std::memcpy(y_id.data() + t * D, base, sizeof(base));
                std::memcpy(h_id.data() + t * D, dec, sizeof(dec));
            }
            const float c_id = k::manifold_online_value_coherence_scale_host(y_id.data(), h_id.data(), P, D);
            CHECK(c_id >= 1.0f && std::isfinite(c_id), "c_b* identical out of bounds: %.6f", c_id);

            std::vector<float> y_shared(P * D), h_shared(P * D);
            for (int t = 0; t < P; ++t) {
                float row[D], row_hat[D];
                for (int d = 0; d < D; ++d) row[d] = base[d] + 0.15f * v5_nd(v5_rng);
                fwht256_host(row);
                k::quantize_block_manifold_s4d2b_pp_host(row, bs, true);
                k::dequantize_block_manifold_s4d2b_host(bs, row_hat);
                std::memcpy(y_shared.data() + t * D, row, sizeof(row));
                std::memcpy(h_shared.data() + t * D, row_hat, sizeof(row_hat));
            }
            const float c_shared = k::manifold_online_value_coherence_scale_host(y_shared.data(), h_shared.data(), P, D);
            CHECK(c_shared > 1.01f && c_shared < 1.25f, "c_b* coherent block unexpected: %.6f", c_shared);

            std::vector<float> zeros(P * D, 0.0f);
            CHECK(k::manifold_online_value_coherence_scale_host(zeros.data(), zeros.data(), P, D) == 1.0f, "c_b* zeros");
            zeros[0] = std::numeric_limits<float>::quiet_NaN();
            CHECK(k::manifold_online_value_coherence_scale_host(zeros.data(), zeros.data(), P, D) == 1.0f, "c_b* NaN");
        }

        // 7e. NoPE / high-gain sensitivity policy & Causal Anchor-Page (P=16, M=4)
        {
            const auto nope = k::manifold_detect_nope_high_gain_sensitivity(0.0, 1.0, 8.0, 256);
            CHECK(nope.is_nope && nope.enforce_erasure_zeroing && nope.min_key_bits == 4, "NoPE policy");
            const auto higain = k::manifold_detect_nope_high_gain_sensitivity(1000000.0, 4.0, 8.0, 128);
            CHECK(!higain.is_nope && higain.is_high_gain && higain.enforce_erasure_zeroing && higain.min_key_bits == 4,
                  "High-gain policy");
            const auto std_rope = k::manifold_detect_nope_high_gain_sensitivity(1000000.0, 1.0, 12.0, 256);
            CHECK(!std_rope.is_nope && !std_rope.is_high_gain && std_rope.min_key_bits == 2, "Standard RoPE policy");

            constexpr k::ManifoldCausalAnchorConfig anc{};
            CHECK(anc.macro_tokens() == 64, "anchor macro_tokens != 64");
            CHECK(anc.is_anchor_page(0) && !anc.is_anchor_page(1) && !anc.is_anchor_page(3) && anc.is_anchor_page(4),
                  "anchor page cadence");
            CHECK(anc.anchor_page_index(7) == 4 && anc.anchor_page_index(8) == 8, "anchor page index");
        }
    }

    if (g_fail > 0) {
        std::fprintf(stderr, "kv_manifold_test FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("kv_manifold_test PASSED\n");
    return 0;
}
