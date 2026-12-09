// q36_requant (include/strata/kernels/q36_requant.hpp, STRATA_Q36_REQUANT_DOWN, ): IQ4_XS -> IQ4_NL and Q4_K -> Q5_K rewritten rows dequantize to the
// same values as the source rows (Q4_K -> Q5_K bit for bit; IQ4_XS -> IQ4_NL within the fp16 rounding of the block scale).  No GPU, no model.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "strata/artifact/dequant.hpp"
#include "strata/kernels/q36_requant.hpp"

using namespace strata::kernels;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static uint32_t rng_state = 12345u;
static uint32_t rnd() { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

int main() {
    // the switch: only "1" is on
    CHECK(!q36_requant_parse(nullptr) && !q36_requant_parse("") && !q36_requant_parse("0") && !q36_requant_parse("11") && q36_requant_parse("1"));
    CHECK(q36_requant_target(23) == 20 && q36_requant_target(12) == 13 && q36_requant_target(20) == 0 && q36_requant_target(16) == 0);
    CHECK(q36_requant_row_bytes(23, 512) == 272 && q36_requant_row_bytes(20, 512) == 288 && q36_requant_row_bytes(12, 512) == 288 &&
          q36_requant_row_bytes(13, 512) == 352 && q36_requant_row_bytes(23, 100) == 0 && q36_requant_row_bytes(20, 48) == 0 && q36_requant_row_bytes(99, 512) == 0);

    const int64_t k = 512, rows = 5;
    // IQ4_XS rows with random scales and indices; a normal fp16 d
    {
        const size_t sr = q36_requant_row_bytes(23, k), dr = q36_requant_row_bytes(20, k);
        std::vector<uint8_t> src(sr * rows), dst(dr * rows);
        for (auto& b : src) b = (uint8_t) rnd();
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < k / 256; ++b) {
                const uint16_t d = strata::quant::fp32_to_fp16(0.001f + (float) (rnd() % 1000) * 1e-5f);
                std::memcpy(&src[(size_t) r * sr + (size_t) b * 136], &d, 2);
            }
        CHECK(q36_requant_rows(23, src.data(), dst.data(), rows, k));
        double worst = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < k / 256; ++b) {
                float a[256], c[256];
                strata::dequantize_iq4_xs(&src[(size_t) r * sr + (size_t) b * 136], a);
                for (int g = 0; g < 8; ++g) strata::dequantize_iq4_nl(&dst[(size_t) r * dr + (size_t) b * 144 + (size_t) g * 18], c + 32 * g);
                for (int i = 0; i < 256; ++i) {
                    // fp16 rounds the scale to 11 significant bits: relative error of a value <= 2^-11 (plus a subnormal scale's absolute step)
                    const double tol = std::fabs((double) a[i]) * (1.0 / 2048) + 1e-7;
                    worst = std::fmax(worst, std::fabs((double) a[i] - (double) c[i]) - tol);
                    CHECK(std::fabs((double) a[i] - (double) c[i]) <= tol);
                }
            }
        CHECK(worst <= 0);
    }
    // Q4_K rows -> Q5_K: every value equal
    {
        const size_t sr = q36_requant_row_bytes(12, k), dr = q36_requant_row_bytes(13, k);
        std::vector<uint8_t> src(sr * rows), dst(dr * rows);
        for (auto& b : src) b = (uint8_t) rnd();
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < k / 256; ++b) {
                const uint16_t d = strata::quant::fp32_to_fp16(0.002f + (float) (rnd() % 100) * 1e-4f), m = strata::quant::fp32_to_fp16(0.003f);
                std::memcpy(&src[(size_t) r * sr + (size_t) b * 144], &d, 2);
                std::memcpy(&src[(size_t) r * sr + (size_t) b * 144 + 2], &m, 2);
            }
        CHECK(q36_requant_rows(12, src.data(), dst.data(), rows, k));
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < k / 256; ++b) {
                float a[256], c[256];
                strata::dequantize_q4_K(&src[(size_t) r * sr + (size_t) b * 144], a);
                strata::dequantize_q5_K(&dst[(size_t) r * dr + (size_t) b * 176], c);
                CHECK(std::memcmp(a, c, sizeof a) == 0);
            }
    }
    // refusals write nothing
    {
        std::vector<uint8_t> src(1024, 7), dst(1024, 9);
        CHECK(!q36_requant_rows(20, src.data(), dst.data(), 1, 256));     // IQ4_NL is already fast: no target
        CHECK(!q36_requant_rows(23, src.data(), dst.data(), 1, 200));     // not a multiple of 256
        CHECK(dst[0] == 9 && dst[1023] == 9);
    }
    if (failed) { std::fprintf(stderr, "q36_requant_test: %d failure(s)\n", failed); return 1; }
    std::printf("q36_requant_test: ok\n");
    return 0;
}
