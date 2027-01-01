// Host-side reference for the Hy4-Flash GGUF block formats, written from phaseA-tests/hy4gguf/FORMAT-SPEC.md only.
// Used by pgemm_test.cu, prefill_slot_parity.cu and act_rule_accuracy_test.cpp. Header only, no CUDA.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "own/act_format.hpp"

namespace pgref {

constexpr int kQ8_0 = 8, kQ4_K = 12, kQ6_K = 14, kQ1_0 = 41;

inline int block_elems(int t) { return t == kQ8_0 ? 32 : (t == kQ1_0 ? 128 : 256); }
inline int block_bytes(int t) { return t == kQ8_0 ? 34 : (t == kQ4_K ? 144 : (t == kQ1_0 ? 18 : 210)); }
inline std::size_t row_bytes(int t, int64_t k) { return static_cast<std::size_t>(k / block_elems(t)) * block_bytes(t); }

/// IEEE binary16 -> double, subnormals kept.
inline double half_to_double(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0) v = std::ldexp(static_cast<double>(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(1.0 + m / 1024.0, e - 15);
    return s ? -v : v;
}

/// float -> binary16, round to nearest even (host helper for the activation rules A..C of the accuracy test).
inline uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t ex = static_cast<int32_t>((x >> 23) & 0xff) - 127;
    uint32_t man = x & 0x7fffffu;
    if (((x >> 23) & 0xff) == 0xff) return static_cast<uint16_t>(sign | 0x7c00u | (man ? 0x200u : 0));
    if (ex > 15) return static_cast<uint16_t>(sign | 0x7c00u);
    if (ex >= -14) {
        uint32_t h = (static_cast<uint32_t>(ex + 15) << 10) | (man >> 13);
        const uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    if (ex < -25) return static_cast<uint16_t>(sign);
    man |= 0x800000u;
    const int shift = -ex - 14 + 13;   // 14 .. 24
    uint32_t h = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) ++h;
    return static_cast<uint16_t>(sign | h);
}

inline double round_half(double v) { return half_to_double(float_to_half(static_cast<float>(v))); }

inline uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }

/// Dequantise one block to float64 exactly as FORMAT-SPEC.md defines it.
inline void dequant_block(int type, const uint8_t* b, double* y) {
    if (type == kQ8_0) {
        const double d = half_to_double(rd16(b));
        for (int i = 0; i < 32; ++i) y[i] = d * static_cast<int8_t>(b[2 + i]);
    } else if (type == kQ1_0) {
        const double d = half_to_double(rd16(b));
        for (int i = 0; i < 128; ++i) y[i] = ((b[2 + (i >> 3)] >> (i & 7)) & 1u) ? d : -d;
    } else if (type == kQ4_K) {
        const double d = half_to_double(rd16(b)), dmin = half_to_double(rd16(b + 2));
        const uint8_t* sc = b + 4;
        const uint8_t* qs = b + 16;
        for (int j = 0; j < 8; ++j) {
            int s, m;
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (sc[j + 4] & 15) + 16 * (sc[j - 4] >> 6);
                m = (sc[j + 4] >> 4) + 16 * (sc[j] >> 6);
            }
            const int g = j / 2, h = j % 2;
            for (int l = 0; l < 32; ++l) {
                const int q = h == 0 ? (qs[32 * g + l] & 15) : (qs[32 * g + l] >> 4);
                y[64 * g + 32 * h + l] = d * s * q - dmin * m;
            }
        }
    } else {
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        const double d = half_to_double(rd16(b + 208));
        for (int n = 0; n < 2; ++n)
            for (int p = 0; p < 4; ++p)
                for (int l = 0; l < 32; ++l) {
                    const int lo = (p < 2) ? (ql[64 * n + 32 * (p & 1) + l] & 15) : (ql[64 * n + 32 * (p & 1) + l] >> 4);
                    const int hi = (qh[32 * n + l] >> (2 * p)) & 3;
                    const int q = lo + 16 * hi - 32;
                    const int s = 8 * n + 2 * p + l / 16;
                    y[128 * n + 32 * p + l] = d * sc[s] * q;
                }
    }
}

/// The 6-bit scale/min split of a Q4_K block (for the product oracle).
inline void q4k_scales(const uint8_t* b, int j, int& s, int& m) {
    const uint8_t* sc = b + 4;
    if (j < 4) {
        s = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        s = (sc[j + 4] & 15) + 16 * (sc[j - 4] >> 6);
        m = (sc[j + 4] >> 4) + 16 * (sc[j] >> 6);
    }
}

struct Dot {
    double val = 0, mag = 0;
};

/// The float64 semantics of rule E for one weight row (K values, in its blocks) times one activation row (K/32 ActBlocks).
/// Q8_0 / Q6_K: sum_i w_i * (d_a q_i). Q4_K: sum_i (d sc q_i) * (d_a qa_i)  -  dmin m_j * s_a per 32-block, s_a the float s.
/// `mag` is the sum of the absolute values of the terms (the min term as |dmin m s|).
inline Dot oracle_dot(int type, const uint8_t* w, int64_t K, const strata::hy4_flash::own::ActBlock* a) {
    Dot r;
    const int be = block_elems(type);
    std::vector<double> y(256);
    for (int64_t kb = 0; kb < K / be; ++kb) {
        const uint8_t* blk = w + kb * block_bytes(type);
        if (type == kQ4_K) {
            const double d = half_to_double(rd16(blk)), dmin = half_to_double(rd16(blk + 2));
            const uint8_t* qs = blk + 16;
            for (int j = 0; j < 8; ++j) {
                int s, m;
                q4k_scales(blk, j, s, m);
                const auto& ab = a[kb * 8 + j];
                const int g = j / 2, h = j % 2;
                double sum = 0, asum = 0;
                int sumq = 0;
                for (int l = 0; l < 32; ++l) {
                    const int q = h == 0 ? (qs[32 * g + l] & 15) : (qs[32 * g + l] >> 4);
                    const double t = d * s * q * (static_cast<double>(ab.d) * ab.q[l]);
                    sum += t;
                    sumq += ab.q[l];
                    asum += std::fabs(t);
                }
                const double mt = dmin * m * (static_cast<double>(ab.d) * sumq);   // rule E: s = d * sum of the rounded integers (float64)
                r.val += sum - mt;
                r.mag += asum + std::fabs(mt);
            }
        } else {
            dequant_block(type, blk, y.data());
            for (int i = 0; i < be; ++i) {
                const auto& ab = a[(kb * be + i) / 32];
                const double t = y[i] * (static_cast<double>(ab.d) * ab.q[(kb * be + i) % 32]);
                r.val += t;
                r.mag += std::fabs(t);
            }
        }
    }
    return r;
}

/// Quantise `rows` rows of K floats by rule E (host reference).
inline std::vector<strata::hy4_flash::own::ActBlock> quantize_rows(const float* x, const int32_t* ids, int64_t K,
                                                                   int64_t ld, int64_t rows) {
    std::vector<strata::hy4_flash::own::ActBlock> out(static_cast<std::size_t>(rows * ((K + 31) / 32)));
    const int64_t nb = (K + 31) / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t sr = ids ? ids[r] : r;
        for (int64_t b = 0; b < nb; ++b) {
            float tmp[32];
            for (int i = 0; i < 32; ++i) {
                const int64_t c = b * 32 + i;
                tmp[i] = c < K ? x[sr * ld + c] : 0.f;
            }
            strata::hy4_flash::own::quantize_act_block(tmp, &out[static_cast<std::size_t>(r * nb + b)]);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Random blocks.

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t s) : g(s) {}
    uint32_t u() { return static_cast<uint32_t>(g()); }
    int range(int lo, int hi) { return lo + static_cast<int>(u() % static_cast<uint32_t>(hi - lo + 1)); }
    double uni() { return (u() >> 8) * (1.0 / 16777216.0); }
};

/// A random half in [2^lo_e, 2^hi_e) (sign +), as the bit pattern.
inline uint16_t rand_half(Rng& r, int lo_e, int hi_e) {
    const int e = r.range(lo_e + 15, hi_e + 15 - 1);
    return static_cast<uint16_t>((e << 10) | (r.u() & 1023));
}
inline void wr16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}

/// style 0: ordinary weights (d around 1e-4..1e-2), 1: all nibbles/quants at an extreme and scales at their limits,
/// 2: the smallest and largest half d (subnormal and 65504), 3: all bytes random including d (finite only).
inline void random_block(Rng& r, int type, uint8_t* b, int style) {
    const int nb = block_bytes(type);
    for (int i = 0; i < nb; ++i) b[i] = static_cast<uint8_t>(r.u());
    auto dval = [&](int which) -> uint16_t {
        if (style == 2) return which == 0 ? uint16_t(r.range(1, 40)) : uint16_t(0x7bff);   // subnormal / 65504
        return rand_half(r, -14, -6);
    };
    if (type == kQ8_0) {
        wr16(b, dval(0));
        if (style == 1) {
            const int8_t v = (r.u() & 1) ? 127 : -128;
            for (int i = 0; i < 32; ++i) b[2 + i] = static_cast<uint8_t>(v);
        }
        if (style == 2)
            for (int i = 0; i < 32; ++i) b[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(r.range(-127, 127)));
    } else if (type == kQ1_0) {
        wr16(b, dval(0));
        if (style == 1) {
            const uint8_t pat = (r.u() & 1) ? 0xff : 0x00;
            for (int i = 0; i < 16; ++i) b[2 + i] = pat;
        }
    } else if (type == kQ4_K) {
        wr16(b, dval(0));
        wr16(b + 2, style == 2 ? dval(1) : dval(1));
        if (style == 1) {
            const uint8_t nib = (r.u() & 1) ? 0xff : 0x00;
            for (int i = 0; i < 128; ++i) b[16 + i] = nib;
            for (int i = 0; i < 12; ++i) b[4 + i] = 0xff;   // every sc = 63, m = 63
        }
    } else {
        wr16(b + 208, dval(0));
        if (style == 1) {
            for (int i = 0; i < 16; ++i) b[192 + i] = (i & 1) ? 0x7f : 0x80;   // 127 / -128
            const bool hi = r.u() & 1;
            for (int i = 0; i < 128; ++i) b[i] = hi ? 0xff : 0x00;             // q = 31 (all ones) or -32 (all zeros)
            for (int i = 0; i < 64; ++i) b[128 + i] = hi ? 0xff : 0x00;
        }
    }
}

inline std::vector<uint8_t> random_matrix(Rng& r, int type, int64_t rows, int64_t K, int style = 0) {
    std::vector<uint8_t> m(static_cast<std::size_t>(rows) * row_bytes(type, K));
    const std::size_t nb = static_cast<std::size_t>(rows) * static_cast<std::size_t>(K / block_elems(type));
    for (std::size_t i = 0; i < nb; ++i) random_block(r, type, m.data() + i * block_bytes(type), style);
    return m;
}

inline bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(static_cast<std::size_t>(n));
    const std::size_t got = n > 0 ? std::fread(out.data(), 1, out.size(), f) : 0;
    std::fclose(f);
    return got == out.size();
}

inline bool read_doubles(const std::string& path, std::vector<double>& out) {
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return false;
    char line[256];
    out.clear();
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '\n' || line[0] == 0) continue;
        out.push_back(std::strtod(line, nullptr));
    }
    std::fclose(f);
    return true;
}

}  // namespace pgref
