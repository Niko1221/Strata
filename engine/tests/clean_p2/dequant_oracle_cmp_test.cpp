// TRANSITION TEST: the clean dequantisers (dequant_clean.hpp) bit for bit against the current dequant.hpp (compiled black box,
// dequant_oracle_tu.cpp) on random blocks of every type, every half pattern, scale/min helper and the codebook.
#include "strata/artifact/dequant_clean.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "dequant_oracle.hpp"
#include "vec_util.hpp"

using namespace strata;

struct T {
    const char* name;
    int id;
    int bytes, elems;
    void (*fn)(const uint8_t*, float*);
};

int main(int argc, char** argv) {
    const long nblk = argc > 1 ? std::atol(argv[1]) : 200000;
    const T types[] = {
        {"Q2_0", cp2::OQ2_0, 18, 64, dequantize_q2_0},   {"Q8_0", cp2::OQ8_0, 34, 32, dequantize_q8_0},
        {"Q4_0", cp2::OQ4_0, 18, 32, dequantize_q4_0},   {"Q5_0", cp2::OQ5_0, 22, 32, dequantize_q5_0},
        {"Q5_1", cp2::OQ5_1, 24, 32, dequantize_q5_1},   {"IQ4_NL", cp2::OIQ4_NL, 18, 32, dequantize_iq4_nl},
        {"Q6_K", cp2::OQ6_K, 210, 256, dequantize_q6_K}, {"Q4_K", cp2::OQ4_K, 144, 256, dequantize_q4_K},
        {"Q5_K", cp2::OQ5_K, 176, 256, dequantize_q5_K}, {"Q3_K", cp2::OQ3_K, 110, 256, dequantize_q3_K},
        {"IQ4_XS", cp2::OIQ4_XS, 136, 256, dequantize_iq4_xs},
    };
    int fail = 0;
    std::mt19937_64 rng(20261201);
    for (const T& t : types) {
        std::vector<uint8_t> blk(t.bytes);
        std::vector<float> a(t.elems), b(t.elems);
        long bad = 0, nan_skip = 0;
        for (long it = 0; it < nblk; ++it) {
            for (int i = 0; i < t.bytes; i += 8) {
                uint64_t r = rng();
                std::memcpy(&blk[i], &r, std::min(8, t.bytes - i));
            }
            // vary the scale magnitude so subnormal / large halves occur often
            if ((it & 3) == 0) {
                blk[1] = (uint8_t)(blk[1] & 0x83);
                if (t.id == cp2::OQ6_K) blk[209] = blk[209] & 0x83;
                if (t.id == cp2::OQ3_K) blk[109] = blk[109] & 0x83;
            }
            t.fn(blk.data(), a.data());
            cp2::oracle_block(t.id, blk.data(), b.data());
            for (int i = 0; i < t.elems; ++i) {
                const uint32_t ua = cp2::f2u(a[i]), ub = cp2::f2u(b[i]);
                if (ua != ub) {
                    if (a[i] != a[i] && b[i] != b[i]) { ++nan_skip; continue; }
                    ++bad;
                }
            }
        }
        std::printf("%s %-7s %ld blocks: %ld differing elements (%ld NaN-vs-NaN skipped)\n", bad ? "FAIL" : "ok  ", t.name, nblk, bad, nan_skip);
        if (bad) ++fail;
    }
    // every half pattern
    long bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const float a = fp16_to_fp32((uint16_t)h), b = cp2::oracle_fp16((uint16_t)h);
        if (cp2::f2u(a) != cp2::f2u(b)) ++bad;
        if (cp2::f2u(bf16_to_fp32((uint16_t)h)) != cp2::f2u(cp2::oracle_bf16((uint16_t)h))) ++bad;
    }
    std::printf("%s fp16/bf16 all patterns: %ld differ\n", bad ? "FAIL" : "ok  ", bad);
    if (bad) ++fail;
    // scale/min helper
    bad = 0;
    for (int it = 0; it < 4096; ++it) {
        uint8_t q[12];
        for (auto& x : q) x = (uint8_t)rng();
        for (int j = 0; j < 8; ++j) {
            uint8_t d1, m1, d2, m2;
            get_scale_min_k4(j, q, d1, m1);
            cp2::oracle_scale_min(j, q, d2, m2);
            bad += (d1 != d2) + (m1 != m2);
        }
    }
    for (int i = 0; i < 16; ++i) bad += (kvalues_iq4nl[i] != cp2::oracle_kvalue(i));
    std::printf("%s get_scale_min_k4 / kvalues: %ld differ\n", bad ? "FAIL" : "ok  ", bad);
    if (bad) ++fail;
    // row converters
    {
        std::vector<uint8_t> raw(4096);
        for (auto& x : raw) x = (uint8_t)rng();
        std::vector<float> a(1024), b(1024);
        long bd = 0;
        dequantize_f16(raw.data(), a.data(), 1024); cp2::oracle_f16_row(raw.data(), b.data(), 1024);
        for (int i = 0; i < 1024; ++i) bd += (cp2::f2u(a[i]) != cp2::f2u(b[i]));
        dequantize_bf16(raw.data(), a.data(), 1024); cp2::oracle_bf16_row(raw.data(), b.data(), 1024);
        for (int i = 0; i < 1024; ++i) bd += (cp2::f2u(a[i]) != cp2::f2u(b[i]));
        dequantize_f32(raw.data(), a.data(), 1024); cp2::oracle_f32_row(raw.data(), b.data(), 1024);
        for (int i = 0; i < 1024; ++i) bd += (cp2::f2u(a[i]) != cp2::f2u(b[i]));
        std::printf("%s f16/bf16/f32 rows: %ld differ\n", bd ? "FAIL" : "ok  ", bd);
        if (bd) ++fail;
    }
    std::printf("%s\n", fail ? "FAILED" : "PASSED");
    return fail ? 1 : 0;
}
