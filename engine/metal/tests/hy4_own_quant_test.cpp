// engine/metal/tests/hy4_own_quant_test.cpp - hy4q (src/hy4flash_gguf/own_quant) against FORMAT-SPEC.md.  Plain C++, no device.
//
//   * the golden vectors of tests/hy4_format_vectors (real blocks, float64 expected values): the float32 dequantiser's output
//     must equal the float64 value rounded to float32, bit for bit (zero of either sign counts as equal, nothing else);
//   * synthetic blocks the real data did not cover (sc = m = 63, nibbles 0 and 15, Q6_K scales -128 / 127 and q = -32 / 31,
//     a subnormal and the largest normal half d, Q3_K and IQ2_XXS extremes) against a float64 oracle written here in a
//     different shape from the implementation (index arithmetic by the spec's own (group, run, position) names);
//   * quantize_q8_0 on rows with ties, an all-zero block, a subnormal scale, and random rows;
//   * f32_to_f16 / f16_to_f32: every half round-trips, random floats and exact midpoints against a brute-force nearest search.
//
//   hy4_own_quant_test [vector_dir]      exit 0 = all passed
#include "own_quant.h"
#include "iq3xxs_grid.h"
#include "iq_grids.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef HY4_VECTOR_DIR
#define HY4_VECTOR_DIR "tests/hy4_format_vectors"
#endif

namespace {

int g_fail = 0, g_checks = 0;
#define CHECK(cond, ...)                                  \
    do {                                                  \
        ++g_checks;                                       \
        if (!(cond)) {                                    \
            ++g_fail;                                     \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                     \
            std::printf("\n");                            \
        }                                                 \
    } while (0)

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
bool same_float(float a, float b) { return bits_of(a) == bits_of(b) || (a == 0.0f && b == 0.0f); }

std::vector<uint8_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
std::vector<double> read_expected(const std::string& path) {
    std::vector<double> v;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line))
        if (!line.empty()) v.push_back(std::strtod(line.c_str(), nullptr));
    return v;
}

// ---- the golden vectors ----------------------------------------------------------------------------------------------
void golden(const std::string& dir, const char* name, int type, size_t n) {
    const std::vector<uint8_t> bin = read_bin(dir + "/" + name + ".bin");
    const std::vector<double> want = read_expected(dir + "/" + name + ".expected.txt");
    const size_t rb = hy4q::try_row_bytes(type, n);
    CHECK(!bin.empty() && want.size() == n && bin.size() == rb, "%s: bin %zu bytes (want %zu), %zu expected values (want %zu)", name,
          bin.size(), rb, want.size(), n);
    if (bin.size() != rb || want.size() != n) return;
    std::vector<float> got(n);
    CHECK(hy4q::dequant_row_try(type, bin.data(), got.data(), n), "%s: dequant failed", name);
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i)
        if (!same_float(got[i], (float) want[i])) {
            if (bad++ < 4) std::printf("  %s[%zu]: got %.9g (0x%08x) want %.9g (0x%08x) float64 %.17g\n", name, i, got[i], bits_of(got[i]),
                                       (float) want[i], bits_of((float) want[i]), want[i]);
        }
    CHECK(bad == 0, "%s: %zu of %zu values differ from the float64 vector rounded to float32", name, bad, n);
    std::printf("golden %-12s %5zu values, %zu mismatches\n", name, n, bad);
}

// ---- float64 oracles (spec names: group g, run l, position j; sub-block t) ---------------------------------------------
double half_d(const uint8_t* p) { return (double) hy4q::f16_to_f32((uint16_t) (p[0] | (p[1] << 8))); }

std::vector<double> oracle_q4k(const uint8_t* b) {
    const double d = half_d(b), dmin = half_d(b + 2);
    int sc[8], m[8];
    for (int j = 0; j < 4; ++j) {
        sc[j] = b[4 + j] & 63;
        m[j] = b[4 + j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = (b[4 + j + 4] & 15) + 16 * (b[4 + j - 4] >> 6);
        m[j] = (b[4 + j + 4] >> 4) + 16 * (b[4 + j] >> 6);
    }
    std::vector<double> y(256);
    for (int g = 0; g < 4; ++g)
        for (int h = 0; h < 2; ++h)
            for (int l = 0; l < 32; ++l) {
                const int byte = b[16 + 32 * g + l];
                const int q = h ? byte >> 4 : byte & 15;
                const int j = 2 * g + h;
                y[64 * g + 32 * h + l] = d * sc[j] * q - dmin * m[j];
            }
    return y;
}
std::vector<double> oracle_q6k(const uint8_t* b) {
    const double d = half_d(b + 208);
    std::vector<double> y(256);
    for (int n = 0; n < 2; ++n)
        for (int p = 0; p < 4; ++p)
            for (int l = 0; l < 32; ++l) {
                const int qlb = b[64 * n + (p % 2) * 32 + l];
                const int low4 = p < 2 ? qlb & 15 : qlb >> 4;
                const int high2 = (b[128 + 32 * n + l] >> (2 * p)) & 3;
                const int q = low4 + 16 * high2 - 32;
                const int s = 8 * n + 2 * p + l / 16;
                y[128 * n + 32 * p + l] = d * (double) (int8_t) b[192 + s] * q;
            }
    return y;
}
std::vector<double> oracle_q3k(const uint8_t* b) {
    const double d = half_d(b + 108);
    std::vector<double> y(256);
    for (int h = 0; h < 2; ++h)
        for (int s = 0; s < 4; ++s)
            for (int l = 0; l < 32; ++l) {
                const int e = 128 * h + 32 * s + l;
                const int lo = (b[32 + 32 * h + l] >> (2 * s)) & 3;
                const int hb = (b[l] >> (4 * h + s)) & 1;
                const int q = hb ? lo : lo - 4;
                const int t = e / 16;
                const int u = (t < 8 ? (b[96 + t] & 15) : (b[96 + t - 8] >> 4)) + 16 * ((b[96 + 8 + t % 4] >> (2 * (t / 4))) & 3);
                y[e] = d * (u - 32) * q;
            }
    return y;
}
std::vector<double> oracle_q8_0(const uint8_t* b) {
    const double d = half_d(b);
    std::vector<double> y(32);
    for (int i = 0; i < 32; ++i) y[i] = d * (double) (int8_t) b[2 + i];
    return y;
}
std::vector<double> oracle_q1_0(const uint8_t* b) {
    const double d = half_d(b);
    std::vector<double> y(128);
    for (int i = 0; i < 128; ++i) y[i] = ((b[2 + (i >> 3)] >> (i & 7)) & 1) ? d : -d;
    return y;
}
std::vector<double> oracle_q2k(const uint8_t* b) {
    const double d = half_d(b + 80), dmin = half_d(b + 82);
    std::vector<double> y(256);
    for (int i = 0; i < 256; ++i) {
        const int n = i / 128, r = i % 128, s = r / 32, h = (r % 32) / 16, l = r % 16;
        const int sb = 8 * n + 2 * s + h;
        const int q = (b[16 + 32 * n + 16 * h + l] >> (2 * s)) & 3;
        y[i] = (d * (b[sb] & 15)) * q - (dmin * (b[sb] >> 4));
    }
    return y;
}
std::vector<double> oracle_q5k(const uint8_t* b) {
    const double d = half_d(b), dmin = half_d(b + 2);
    int sc[8], m[8];
    for (int j = 0; j < 4; ++j) {
        sc[j] = b[4 + j] & 63;
        m[j] = b[4 + j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        sc[j] = (b[4 + j + 4] & 15) + 16 * (b[4 + j - 4] >> 6);
        m[j] = (b[4 + j + 4] >> 4) + 16 * (b[4 + j] >> 6);
    }
    std::vector<double> y(256);
    for (int g = 0; g < 4; ++g)
        for (int h = 0; h < 2; ++h)
            for (int l = 0; l < 32; ++l) {
                const int j = 2 * g + h;
                const int lo = h ? (b[48 + 32 * g + l] >> 4) : (b[48 + 32 * g + l] & 15);
                const int hi = ((b[16 + l] >> j) & 1) ? 16 : 0;
                y[64 * g + 32 * h + l] = (d * sc[j]) * (lo + hi) - (dmin * m[j]);
            }
    return y;
}
std::vector<double> oracle_iq2xs(const uint8_t* b) {
    const double d = half_d(b);
    std::vector<double> y(256);
    for (int g = 0; g < 8; ++g) {
        const double db[2] = {d * (0.5 + (b[66 + g] & 15)) * 0.25, d * (0.5 + (b[66 + g] >> 4)) * 0.25};
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = (uint16_t) (b[2 + 8 * g + 2 * l] | (b[2 + 8 * g + 2 * l + 1] << 8));
            const uint64_t g64 = hy4q::kIq2xsGrid[q & 511];
            const int v = q >> 9;
            const int S = (__builtin_popcount((unsigned) v) & 1) ? (v | 128) : v;
            for (int j = 0; j < 8; ++j) {
                const double mag = (double) ((g64 >> (8 * j)) & 255u);
                y[32 * g + 8 * l + j] = db[l / 2] * mag * (((S >> j) & 1) ? -1.0 : 1.0);
            }
        }
    }
    return y;
}
std::vector<double> oracle_iq2s(const uint8_t* b) {
    const double d = half_d(b);
    std::vector<double> y(256);
    for (int g = 0; g < 8; ++g) {
        const double db[2] = {d * (0.5 + (b[74 + g] & 15)) * 0.25, d * (0.5 + (b[74 + g] >> 4)) * 0.25};
        for (int l = 0; l < 4; ++l) {
            const int idx = b[2 + 4 * g + l] | (((int) b[66 + g] << (8 - 2 * l)) & 0x300);
            const uint64_t g64 = hy4q::kIq2sGrid[idx];
            const int S = b[34 + 4 * g + l];
            for (int j = 0; j < 8; ++j) {
                const double mag = (double) ((g64 >> (8 * j)) & 255u);
                y[32 * g + 8 * l + j] = db[l / 2] * mag * (((S >> j) & 1) ? -1.0 : 1.0);
            }
        }
    }
    return y;
}
std::vector<double> oracle_iq3xxs(const uint8_t* b) {
    const double d = half_d(b);
    std::vector<double> y(256);
    for (int g = 0; g < 8; ++g) {
        uint32_t aux = 0;
        for (int k = 0; k < 4; ++k) aux |= (uint32_t) b[66 + 4 * g + k] << (8 * k);
        const double db = d * (0.5 + (double) (aux >> 28)) * 0.5;
        for (int l = 0; l < 4; ++l) {
            const int v = (int) ((aux >> (7 * l)) & 127);
            const int S = (__builtin_popcount((unsigned) v) & 1) ? (v | 128) : v;
            const uint32_t g0 = hy4q::kIq3xxsGrid[b[2 + 8 * g + 2 * l]];
            const uint32_t g1 = hy4q::kIq3xxsGrid[b[2 + 8 * g + 2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                y[32 * g + 8 * l + j] = db * (double) ((g0 >> (8 * j)) & 255u) * (((S >> j) & 1) ? -1.0 : 1.0);
                y[32 * g + 8 * l + 4 + j] = db * (double) ((g1 >> (8 * j)) & 255u) * (((S >> (4 + j)) & 1) ? -1.0 : 1.0);
            }
        }
    }
    return y;
}
std::vector<double> oracle_iq3s(const uint8_t* b) {
    const double d = half_d(b);
    std::vector<double> y(256);
    for (int g = 0; g < 8; ++g) {
        const int sc = (g & 1) ? (b[106 + g / 2] >> 4) : (b[106 + g / 2] & 15);
        const double db = d * (1.0 + 2.0 * sc);
        for (int l = 0; l < 4; ++l) {
            const int idx0 = b[2 + 8 * g + 2 * l] | (((int) b[66 + g] << (8 - 2 * l)) & 256);
            const int idx1 = b[2 + 8 * g + 2 * l + 1] | (((int) b[66 + g] << (7 - 2 * l)) & 256);
            const uint32_t g0 = hy4q::kIq3sGrid[idx0], g1 = hy4q::kIq3sGrid[idx1];
            const int S = b[74 + 4 * g + l];
            for (int j = 0; j < 4; ++j) {
                y[32 * g + 8 * l + j] = db * (double) ((g0 >> (8 * j)) & 255u) * (((S >> j) & 1) ? -1.0 : 1.0);
                y[32 * g + 8 * l + 4 + j] = db * (double) ((g1 >> (8 * j)) & 255u) * (((S >> (4 + j)) & 1) ? -1.0 : 1.0);
            }
        }
    }
    return y;
}
std::vector<double> oracle_iq4nl(const uint8_t* b) {
    const double d = half_d(b);
    std::vector<double> y(32);
    for (int j = 0; j < 16; ++j) {
        y[j] = d * (double) hy4q::kIq4nlValues[b[2 + j] & 15];
        y[16 + j] = d * (double) hy4q::kIq4nlValues[b[2 + j] >> 4];
    }
    return y;
}
std::vector<double> oracle_iq4xs(const uint8_t* b) {
    const double d = half_d(b);
    const uint16_t sh = (uint16_t) (b[2] | (b[3] << 8));
    std::vector<double> y(256);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const double dl = d * (ls - 32);
        for (int j = 0; j < 16; ++j) {
            y[32 * ib + j] = dl * (double) hy4q::kIq4nlValues[b[8 + 16 * ib + j] & 15];
            y[32 * ib + 16 + j] = dl * (double) hy4q::kIq4nlValues[b[8 + 16 * ib + j] >> 4];
        }
    }
    return y;
}

void synthetic(const char* name, int type, const std::vector<uint8_t>& blocks, size_t nblocks, std::vector<double> (*oracle)(const uint8_t*)) {
    const size_t bb = hy4q::block_bytes(type), be = hy4q::block_elems(type);
    std::vector<float> got(nblocks * be);
    CHECK(hy4q::dequant_row_try(type, blocks.data(), got.data(), nblocks * be), "%s: dequant failed", name);
    size_t bad = 0;
    for (size_t k = 0; k < nblocks; ++k) {
        const std::vector<double> want = oracle(blocks.data() + k * bb);
        for (size_t i = 0; i < be; ++i)
            if (!same_float(got[k * be + i], (float) want[i])) {
                if (bad++ < 4) std::printf("  %s block %zu [%zu]: got %.9g want %.9g\n", name, k, i, got[k * be + i], (float) want[i]);
            }
    }
    CHECK(bad == 0, "%s: %zu mismatches", name, bad);
    std::printf("synthetic %-26s %3zu blocks, %zu mismatches\n", name, nblocks, bad);
}

void put_half(uint8_t* p, uint16_t h) {
    p[0] = (uint8_t) (h & 255);
    p[1] = (uint8_t) (h >> 8);
}

void synthetic_blocks() {
    std::mt19937 rng(12345);
    const uint16_t kHalves[] = {0x0001, 0x000d, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0x8001, 0xbc00, 0xfbff, 0x0000, 0x8000};
    // Q4_K: all scales and minimums 63, nibbles all 0 / all 15 / random, subnormal and maximal d
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<uint8_t> b(144);
                put_half(b.data(), dh);
                put_half(b.data() + 2, kHalves[(mode + 3) % 11]);
                for (int i = 4; i < 16; ++i) b[i] = mode == 3 ? (uint8_t) rng() : 0xff;   // every 6-bit field 63 (high 2 bits set too)
                for (int i = 16; i < 144; ++i) b[i] = mode == 0 ? 0x00 : mode == 1 ? 0xff : (uint8_t) rng();
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("Q4_K sc=m=63, nibbles 0/15", hy4q::Q4_K, v, v.size() / 144, oracle_q4k);
    }
    // Q6_K: scales -128 and 127, q extremes -32 (ql = 0, qh = 0) and 31 (ql = 0xff, qh = 0xff)
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 6; ++mode) {
                std::vector<uint8_t> b(210);
                const bool hi = mode & 1;
                for (int i = 0; i < 128; ++i) b[i] = mode >= 4 ? (uint8_t) rng() : hi ? 0xff : 0x00;
                for (int i = 128; i < 192; ++i) b[i] = mode >= 4 ? (uint8_t) rng() : hi ? 0xff : 0x00;
                for (int i = 192; i < 208; ++i) b[i] = mode >= 4 ? (uint8_t) rng() : (mode & 2) ? 0x7f : 0x80;
                put_half(b.data() + 208, dh);
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("Q6_K scales -128/127, q -32/31", hy4q::Q6_K, v, v.size() / 210, oracle_q6k);
    }
    // Q3_K: random, plus all-zero and all-one masks
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 5; ++mode) {
                std::vector<uint8_t> b(110);
                for (int i = 0; i < 108; ++i) b[i] = mode == 0 ? 0x00 : mode == 1 ? 0xff : (uint8_t) rng();
                put_half(b.data() + 108, dh);
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("Q3_K extremes + random", hy4q::Q3_K, v, v.size() / 110, oracle_q3k);
    }
    // Q8_0
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<uint8_t> b(34);
                put_half(b.data(), dh);
                for (int i = 0; i < 32; ++i) b[2 + i] = mode == 0 ? 0x80 : mode == 1 ? 0x7f : (uint8_t) rng();
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("Q8_0 -128/127 + random", hy4q::Q8_0, v, v.size() / 34, oracle_q8_0);
    }
    // Q1_0 (18 B / 128)
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<uint8_t> b(18);
                put_half(b.data(), dh);
                for (int i = 2; i < 18; ++i) b[i] = mode == 0 ? 0x00 : mode == 1 ? 0xff : mode == 2 ? 0xaa : (uint8_t) rng();
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("Q1_0 extremes + random", hy4q::Q1_0, v, v.size() / 18, oracle_q1_0);
    }
    // Q2_K (84 B / 256)
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<uint8_t> b(84);
                for (int i = 0; i < 80; ++i) b[i] = mode == 0 ? 0x00 : mode == 1 ? 0xff : (uint8_t) rng();
                put_half(b.data() + 80, dh);
                put_half(b.data() + 82, kHalves[(mode + 2) % 11]);
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("Q2_K extremes + random", hy4q::Q2_K, v, v.size() / 84, oracle_q2k);
    }
    // Q5_K (176 B / 256)
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<uint8_t> b(176);
                put_half(b.data(), dh);
                put_half(b.data() + 2, kHalves[(mode + 5) % 11]);
                for (int i = 4; i < 176; ++i) b[i] = mode == 0 ? 0x00 : mode == 1 ? 0xff : (uint8_t) rng();
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("Q5_K extremes + random", hy4q::Q5_K, v, v.size() / 176, oracle_q5k);
    }
    // IQ2_XS (74 B / 256), IQ2_S (82 B / 256), IQ3_XXS (98 B / 256), IQ3_S (110 B / 256)
    auto gen_iq = [&](const char* label, int type, size_t bb, std::vector<double> (*oracle)(const uint8_t*)) {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 5; ++mode) {
                std::vector<uint8_t> b(bb);
                for (size_t i = 2; i < bb; ++i) b[i] = mode == 0 ? 0x00 : mode == 1 ? 0xff : (uint8_t) rng();
                put_half(b.data(), dh);
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic(label, type, v, v.size() / bb, oracle);
    };
    gen_iq("IQ2_XS extremes + random", hy4q::IQ2_XS, 74, oracle_iq2xs);
    gen_iq("IQ2_S extremes + random", hy4q::IQ2_S, 82, oracle_iq2s);
    gen_iq("IQ3_XXS extremes + random", hy4q::IQ3_XXS, 98, oracle_iq3xxs);
    gen_iq("IQ3_S extremes + random", hy4q::IQ3_S, 110, oracle_iq3s);
    // IQ4_NL (18 B / 32)
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 4; ++mode) {
                std::vector<uint8_t> b(18);
                put_half(b.data(), dh);
                for (int i = 0; i < 16; ++i)
                    b[2 + i] = mode == 0 ? (uint8_t) ((i << 4) | i) : mode == 1 ? 0xff : (uint8_t) rng();
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("IQ4_NL all nibbles + rnd", hy4q::IQ4_NL, v, v.size() / 18, oracle_iq4nl);
    }
    // IQ4_XS (136 B / 256)
    {
        std::vector<uint8_t> v;
        for (uint16_t dh : kHalves)
            for (int mode = 0; mode < 5; ++mode) {
                std::vector<uint8_t> b(136);
                for (int i = 2; i < 136; ++i) b[i] = mode == 0 ? 0x00 : mode == 1 ? 0xff : (uint8_t) rng();
                put_half(b.data(), dh);
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("IQ4_XS extremes + random", hy4q::IQ4_XS, v, v.size() / 136, oracle_iq4xs);
    }
    // F16 row dequant
    {
        uint8_t raw[22];
        for (int i = 0; i < 11; ++i) put_half(raw + 2 * i, kHalves[i]);
        float out[11];
        CHECK(hy4q::dequant_row_try(hy4q::F16, raw, out, 11), "F16 dequant");
        for (int i = 0; i < 11; ++i) CHECK(same_float(out[i], hy4q::f16_to_f32(kHalves[i])), "F16[%d]", i);
    }
}

// ---- IQ2_XXS: the grid and the sign rule against the spec's worked block ----------------------------------------------
void iq2xxs_worked_example() {
    // FORMAT-SPEC section 10: first block of blk.1.ffn_gate_exps.weight, 66 bytes.
    const char* hex =
        "2200a225903a74d66bbf4057934fcac31c9fcf02904ba0f0fafb86f004868cd1dcc69c350e28e21a5282749061e8990e18a15a006b99f19c0aed913a622dac072fcb";
    uint8_t b[66];
    for (int i = 0; i < 66; ++i) {
        unsigned v;
        std::sscanf(hex + 2 * i, "%2x", &v);
        b[i] = (uint8_t) v;
    }
    float y[256];
    CHECK(hy4q::dequant_row_try(hy4q::IQ2_XXS, b, y, 256), "iq2_xxs worked example: dequant failed");
    const double db = 2.0265579223632812e-06 * 11.5 * 0.25;
    const int sign_tab_run0[8] = {1, 1, -1, 1, -1, -1, -1, 1};   // S[116] bits 0..7: 0 0 1 0 1 1 1 0
    const int g162[8] = {8, 8, 8, 8, 43, 25, 8, 25};             // G[162] (spec: digits 0 0 0 0 2 1 0 1)
    for (int j = 0; j < 8; ++j) CHECK(same_float(y[j], (float) (db * g162[j] * sign_tab_run0[j])), "iq2_xxs example y[%d] = %.9g", j, y[j]);
    CHECK(std::fabs(y[0] - 4.66108322e-05f) < 1e-12f && std::fabs(y[4] + 2.50533223e-04f) < 1e-11f, "iq2_xxs example values vs the spec text");
    CHECK(std::fabs(y[255] - 5.06639481e-05f) < 1e-11f, "iq2_xxs example y[255] = %.9g (spec: 5.06639481e-05)", y[255]);
}

// float64 oracle in the spec's (group, run, position) terms, on synthetic blocks, with the sign byte built another way
// the grid is read from the spec's data file here (a different route than the generated header the implementation uses)
int g_grid_digit[256][8];
bool load_grid_file(const std::string& path) {
    std::ifstream f(path);
    std::string line;
    int rows = 0;
    while (std::getline(f, line)) {
        int idx = -1;
        char digits[16] = {};
        if (std::sscanf(line.c_str(), "%d %15s", &idx, digits) != 2 || idx < 0 || idx > 255 || std::strlen(digits) != 8) continue;
        for (int j = 0; j < 8; ++j) g_grid_digit[idx][j] = digits[j] - '0';
        ++rows;
    }
    return rows == 256;
}
std::vector<double> oracle_iq2xxs(const uint8_t* b) {
    const double d = half_d(b);
    std::vector<double> y(256);
    for (int g = 0; g < 8; ++g) {
        uint32_t w0 = 0, w1 = 0;
        for (int k = 0; k < 4; ++k) {
            w0 |= (uint32_t) b[2 + 8 * g + k] << (8 * k);
            w1 |= (uint32_t) b[2 + 8 * g + 4 + k] << (8 * k);
        }
        const double db = d * (0.5 + (double) (w1 >> 28)) * 0.25;
        for (int l = 0; l < 4; ++l) {
            const int a = (w0 >> (8 * l)) & 255, v = (w1 >> (7 * l)) & 127;
            // S[v]: the byte with the low 7 bits v whose total popcount is even
            int ones = __builtin_popcount((unsigned) v);
            const int S = (ones % 2 == 0) ? v : v + 128;
            for (int j = 0; j < 8; ++j) {
                static const double kVal[3] = {8, 25, 43};   // digit 0 = 8, 1 = 25, 2 = 43
                y[32 * g + 8 * l + j] = db * kVal[g_grid_digit[a][j]] * (((S >> j) & 1) ? -1.0 : 1.0);
            }
        }
    }
    return y;
}

// ---- the Q8_0 quantiser ---------------------------------------------------------------------------------------------------
struct Q8Row {
    std::vector<float> x;
    const char* name;
};

void expect_block(const char* name, const float* x, int want_d_half, const int8_t* want_q) {
    uint8_t out[34];
    hy4q::quantize_q8_0(x, 32, out);
    const int dh = out[0] | (out[1] << 8);
    CHECK(dh == want_d_half, "%s: stored d half 0x%04x, want 0x%04x", name, dh, want_d_half);
    int bad = 0;
    for (int i = 0; i < 32; ++i)
        if ((int8_t) out[2 + i] != want_q[i]) {
            if (bad++ < 4) std::printf("  %s q[%d] = %d, want %d\n", name, i, (int8_t) out[2 + i], want_q[i]);
        }
    CHECK(bad == 0, "%s: %d wrong quants", name, bad);
    std::printf("q8_0 case %-34s d = 0x%04x, %d wrong quants\n", name, dh, bad);
}

void q8_0_cases() {
    // ties: amax = 127 -> d = 1, id = 1, so x = k + 0.5 rounds half AWAY from zero (not to even)
    {
        float x[32] = {};
        int8_t q[32] = {};
        x[0] = 127.0f; q[0] = 127;
        x[1] = 0.5f;   q[1] = 1;
        x[2] = -0.5f;  q[2] = -1;
        x[3] = 1.5f;   q[3] = 2;
        x[4] = -1.5f;  q[4] = -2;
        x[5] = 2.5f;   q[5] = 3;    // half-to-even would give 2
        x[6] = -2.5f;  q[6] = -3;
        x[7] = 126.5f; q[7] = 127;  // half-to-even would give 126
        x[8] = -126.5f; q[8] = -127;
        x[9] = 0.49999997f; q[9] = 0;
        x[10] = -0.49999997f; q[10] = 0;
        expect_block("ties, d = 1", x, 0x3c00, q);
    }
    // ties with d = 0.25 (amax = 31.75), id = 4: x = 0.125 -> 0.5, -0.375 -> -1.5
    {
        float x[32] = {};
        int8_t q[32] = {};
        x[0] = -31.75f; q[0] = -127;
        x[1] = 0.125f;  q[1] = 1;
        x[2] = -0.125f; q[2] = -1;
        x[3] = -0.375f; q[3] = -2;
        x[4] = 0.375f;  q[4] = 2;
        x[5] = 0.0625f; q[5] = 0;
        expect_block("ties, d = 0.25", x, 0x3400, q);
    }
    // an amax tie between a positive and a negative element
    {
        float x[32] = {};
        int8_t q[32] = {};
        x[3] = 12.7f;  q[3] = 127;
        x[17] = -12.7f; q[17] = -127;
        expect_block("amax tie +/-", x, hy4q::f32_to_f16(12.7f / 127.0f), q);
    }
    // all zero: d = 0 (half 0), every quant 0, nothing divides by zero
    {
        float x[32] = {};
        int8_t q[32] = {};
        expect_block("all zero", x, 0x0000, q);
        float y[32];
        for (int i = 0; i < 32; ++i) y[i] = i == 5 ? -0.0f : 0.0f;
        expect_block("all (signed) zero", y, 0x0000, q);
    }
    // subnormal scale: d = 13 * 2^-24 (half 0x000d), amax = 127 d
    {
        const float d = 13.0f / 16777216.0f;
        float x[32] = {};
        int8_t q[32] = {};
        x[0] = 127.0f * d; q[0] = 127;
        x[1] = -127.0f * d; q[1] = -127;
        x[2] = 5.0f * d; q[2] = 5;
        x[3] = -64.0f * d; q[3] = -64;
        expect_block("subnormal scale 13 * 2^-24", x, 0x000d, q);
    }
    // a scale that the half rounds: q comes from the UNROUNDED float32 id, the stored d is half(d)
    {
        float x[32];
        for (int i = 0; i < 32; ++i) x[i] = (float) (i - 16) * 0.0731f;
        const float amax = 16.0f * 0.0731f;   // |x[0]|
        const float d = amax / 127.0f, id = 1.0f / d;
        int8_t q[32];
        for (int i = 0; i < 32; ++i) {
            const float v = x[i] * id;
            q[i] = (int8_t) std::lround(v);   // lround: half away from zero
        }
        expect_block("scale rounded to half", x, hy4q::f32_to_f16(d), q);
        uint8_t out[34];
        hy4q::quantize_q8_0(x, 32, out);
        const float dh = hy4q::f16_to_f32((uint16_t) (out[0] | (out[1] << 8)));
        CHECK(dh != d, "the half scale must differ from the float32 scale in this case (%.9g vs %.9g)", dh, d);
    }
    // random rows of 3072 (an embedding row): the dequantised value is within the half-step of the input
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        const size_t n = 3072;
        std::vector<float> x(n), back(n);
        std::vector<uint8_t> q(hy4q::row_bytes(hy4q::Q8_0, n));
        for (float& v : x) v = nd(rng);
        hy4q::quantize_q8_0(x.data(), n, q.data());
        CHECK(hy4q::dequant_row_try(hy4q::Q8_0, q.data(), back.data(), n), "q8_0 round trip: dequant failed");
        size_t bad = 0;
        for (size_t k = 0; k < n / 32; ++k) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[32 * k + i]));
            const double d = amax / 127.0;
            for (int i = 0; i < 32; ++i)
                if (std::fabs((double) back[32 * k + i] - x[32 * k + i]) > 0.5 * d * (1 + 1e-6) + 127 * d * 1e-3) ++bad;
        }
        CHECK(bad == 0, "q8_0 round trip: %zu elements outside the half-step", bad);
        std::printf("q8_0 random row 3072: %zu elements outside the half-step bound\n", bad);
    }
}

// ---- half <-> float -------------------------------------------------------------------------------------------------------
void half_tests() {
    size_t bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) {
        const int e = (h >> 10) & 31;
        if (e == 31 && (h & 1023)) continue;   // NaN payloads
        const float f = hy4q::f16_to_f32((uint16_t) h);
        if (hy4q::f32_to_f16(f) != (uint16_t) h) ++bad;
    }
    CHECK(bad == 0, "half round trip: %zu values", bad);
    CHECK(hy4q::f16_to_f32(0x000d) == 13.0f / 16777216.0f, "0x000d = 13 * 2^-24");
    CHECK(hy4q::f16_to_f32(0x0130) == 304.0f / 16777216.0f, "0x0130 = 304 * 2^-24");
    CHECK(hy4q::f16_to_f32(0x7bff) == 65504.0f, "0x7bff = 65504");
    CHECK(hy4q::f16_to_f32(0x9d0e) < 0.0f && hy4q::f16_to_f32(0x0e9d) == 4.036426544189453e-04f, "0x0e9d (spec section 2)");
    CHECK(hy4q::f32_to_f16(65520.0f) == 0x7c00, "65520 rounds to inf (the tie goes to the even neighbour 0x7c00)");
    CHECK(hy4q::f32_to_f16(65519.99f) == 0x7bff, "65519.99 -> 65504");
    CHECK(hy4q::f32_to_f16(1e-9f) == 0x0000 && hy4q::f32_to_f16(-1e-9f) == 0x8000, "underflow keeps the sign");

    // all non-negative finite half values in order; brute-force nearest with ties to the even mantissa
    std::vector<double> hv;
    for (uint32_t h = 0; h < 0x7c00; ++h) hv.push_back((double) hy4q::f16_to_f32((uint16_t) h));
    auto nearest = [&](double v) -> uint16_t {
        const size_t hi = (size_t) (std::lower_bound(hv.begin(), hv.end(), v) - hv.begin());
        if (hi == hv.size()) return 0x7c00;   // above the largest finite: only reached for >= 65520 here
        if (hi == 0) return 0;
        const double lo_d = v - hv[hi - 1], hi_d = hv[hi] - v;
        if (lo_d < hi_d) return (uint16_t) (hi - 1);
        if (hi_d < lo_d) return (uint16_t) hi;
        return (uint16_t) (((hi - 1) & 1) == 0 ? hi - 1 : hi);   // tie: the even one
    };
    std::mt19937_64 rng(99);
    size_t nbad = 0, ntest = 0;
    for (int it = 0; it < 400000; ++it) {
        const double v = std::ldexp((double) (rng() >> 11) / 9007199254740992.0 + 0.5, (int) (rng() % 40) - 28);   // 2^-28 .. 2^12
        const float f = (float) v;
        if ((double) f >= 65520.0) continue;
        ++ntest;
        if (hy4q::f32_to_f16(f) != nearest((double) f)) {
            if (nbad++ < 4) std::printf("  half(%.9g) = 0x%04x, nearest 0x%04x\n", f, hy4q::f32_to_f16(f), nearest((double) f));
        }
    }
    // exact midpoints between neighbouring halves (representable in float32 for all of them)
    for (uint32_t h = 0; h + 1 < 0x7c00; ++h) {
        const float mid = (float) (0.5 * (hv[h] + hv[h + 1]));
        if ((double) mid != 0.5 * (hv[h] + hv[h + 1])) continue;
        ++ntest;
        if (hy4q::f32_to_f16(mid) != nearest((double) mid)) {
            if (nbad++ < 4) std::printf("  half(mid %.9g) = 0x%04x, nearest-even 0x%04x\n", mid, hy4q::f32_to_f16(mid), nearest((double) mid));
        }
    }
    CHECK(nbad == 0, "f32_to_f16 vs brute-force nearest-even: %zu of %zu wrong", nbad, ntest);
    std::printf("half: %zu float32 values checked against the brute-force nearest-even half, %zu wrong\n", ntest, nbad);
}

void geometry_tests() {
    CHECK(hy4q::row_bytes(hy4q::Q8_0, 3072) == 3072 / 32 * 34, "Q8_0 row");
    CHECK(hy4q::row_bytes(hy4q::Q1_0, 1536) == 12 * 18, "Q1_0 row");
    CHECK(hy4q::row_bytes(hy4q::Q2_K, 1536) == 6 * 84, "Q2_K row");
    CHECK(hy4q::row_bytes(hy4q::Q4_K, 1536) == 6 * 144, "Q4_K row");
    CHECK(hy4q::row_bytes(hy4q::Q5_K, 1536) == 6 * 176, "Q5_K row");
    CHECK(hy4q::row_bytes(hy4q::Q6_K, 1536) == 6 * 210, "Q6_K row");
    CHECK(hy4q::row_bytes(hy4q::Q3_K, 1536) == 6 * 110, "Q3_K row");
    CHECK(hy4q::row_bytes(hy4q::IQ2_XXS, 1536) == 6 * 66, "IQ2_XXS row");
    CHECK(hy4q::row_bytes(hy4q::IQ2_XS, 1536) == 6 * 74, "IQ2_XS row");
    CHECK(hy4q::row_bytes(hy4q::IQ2_S, 1536) == 6 * 82, "IQ2_S row");
    CHECK(hy4q::row_bytes(hy4q::IQ3_XXS, 1536) == 6 * 98, "IQ3_XXS row");
    CHECK(hy4q::row_bytes(hy4q::IQ3_S, 1536) == 6 * 110, "IQ3_S row");
    CHECK(hy4q::row_bytes(hy4q::IQ4_NL, 96) == 3 * 18, "IQ4_NL row");
    CHECK(hy4q::row_bytes(hy4q::IQ4_XS, 1536) == 6 * 136, "IQ4_XS row");
    CHECK(hy4q::row_bytes(hy4q::BF16, 3072) == 6144 && hy4q::row_bytes(hy4q::F32, 3072) == 12288 && hy4q::row_bytes(hy4q::F16, 8) == 16, "float rows");
    CHECK(hy4q::try_row_bytes(hy4q::Q8_0, 33) == 0 && hy4q::try_row_bytes(999, 32) == 0, "bad n / unknown type give 0");
    CHECK(hy4q::block_elems(hy4q::Q4_K) == 256 && hy4q::block_bytes(hy4q::Q4_K) == 144 && hy4q::block_elems(7) == 0, "block geometry");
    CHECK(hy4q::block_elems(hy4q::Q1_0) == 128 && hy4q::block_bytes(hy4q::Q1_0) == 18, "Q1_0 geometry");
    CHECK(std::string(hy4q::type_name(hy4q::Q4_K)) == "q4_K" && std::string(hy4q::type_name(8)) == "q8_0" &&
          std::string(hy4q::type_name(hy4q::Q1_0)) == "q1_0" && std::string(hy4q::type_name(hy4q::IQ4_XS)) == "iq4_xs", "names");
    // the float formats
    const uint8_t bf[8] = {0xa6, 0x3c, 0x7a, 0xbc, 0xa2, 0xbc, 0x0b, 0x3d};   // FORMAT-SPEC section 5
    float y[4];
    CHECK(hy4q::dequant_row_try(hy4q::BF16, bf, y, 4), "bf16");
    CHECK(y[0] == 0.0202636719f && y[1] == -0.0152587891f && y[2] == -0.0197753906f && y[3] == 0.0339355469f, "bf16 values %.10g %.10g", y[0], y[1]);
    float one = 1.0f, back = 0;
    uint8_t raw[4];
    std::memcpy(raw, &one, 4);
    CHECK(hy4q::dequant_row_try(hy4q::F32, raw, &back, 1) && back == 1.0f, "f32");
    CHECK(!hy4q::dequant_row_try(hy4q::F8_E4M3, raw, &back, 1), "F8_E4M3 has geometry only");
    CHECK(!hy4q::dequant_row_try(hy4q::Q4_K, raw, &back, 100), "n not a whole number of blocks is refused");
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : HY4_VECTOR_DIR;
    std::printf("hy4_own_quant_test, vectors in %s\n", dir.c_str());
    golden(dir, "q4k_gate", hy4q::Q4_K, 2048);
    golden(dir, "q4k_down", hy4q::Q4_K, 2048);
    golden(dir, "q6k_down", hy4q::Q6_K, 2048);
    golden(dir, "q8_0_ffn", hy4q::Q8_0, 256);
    golden(dir, "q8_0_embd", hy4q::Q8_0, 256);
    golden(dir, "bf16_out", hy4q::BF16, 32);
    golden(dir, "q3k_gate", hy4q::Q3_K, 2048);
    golden(dir, "iq2xxs_gate", hy4q::IQ2_XXS, 2048);
    iq2xxs_worked_example();
    CHECK(load_grid_file(dir + "/iq2xxs_grid.txt"), "cannot read %s/iq2xxs_grid.txt", dir.c_str());
    {   // IQ2_XXS synthetic: random blocks, all sign / grid / scale fields exercised
        std::mt19937 rng(321);
        std::vector<uint8_t> v;
        const uint16_t kD[] = {0x0022, 0x0001, 0x7bff, 0x3c00, 0xb400};
        for (uint16_t dh : kD)
            for (int k = 0; k < 40; ++k) {
                std::vector<uint8_t> b(66);
                for (auto& c : b) c = (uint8_t) rng();
                put_half(b.data(), dh);
                v.insert(v.end(), b.begin(), b.end());
            }
        synthetic("IQ2_XXS random", hy4q::IQ2_XXS, v, v.size() / 66, oracle_iq2xxs);
    }
    synthetic_blocks();
    q8_0_cases();
    half_tests();
    geometry_tests();
    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "PASSED", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
