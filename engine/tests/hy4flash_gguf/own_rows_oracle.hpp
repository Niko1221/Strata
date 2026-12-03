// Shared by the CPU-row tests: the float64 oracle written from FORMAT-SPEC.md (block decoders, the product of a weight row
// and a rule-E activation row) and the synthetic data generators (random and edge weight blocks, activation families).
#pragma once
#include "strata/hy4flash_gguf/cpu/own_rows.hpp"
#include "own/act_format.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rows = strata::hy4_flash::cpu::own_rows;
namespace own = strata::hy4_flash::own;
using own::ActBlock;

// ---- the float64 oracle (FORMAT-SPEC sections 1-4) --------------------------------------------------------------------
inline double half_d(std::uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(static_cast<double>(m), -24) : std::ldexp(static_cast<double>(1024 + m), e - 25);
    return s ? -v : v;
}
inline std::uint16_t le16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }

struct Q4K { double d, dmin; int sc[8], mn[8], q[256]; };
inline Q4K unpack_q4k(const std::uint8_t* b) {
    Q4K o;
    o.d = half_d(le16(b));
    o.dmin = half_d(le16(b + 2));
    const std::uint8_t* s = b + 4;
    for (int j = 0; j < 8; ++j) {
        if (j < 4) { o.sc[j] = s[j] & 63; o.mn[j] = s[j + 4] & 63; }
        else {
            o.sc[j] = (s[j + 4] & 15) + 16 * (s[j - 4] >> 6);
            o.mn[j] = (s[j + 4] >> 4) + 16 * (s[j] >> 6);
        }
    }
    for (int i = 0; i < 256; ++i) {
        const int g = i / 64, h = (i / 32) % 2, l = i % 32;
        const int byte = b[16 + 32 * g + l];
        o.q[i] = h ? byte >> 4 : byte & 15;
    }
    return o;
}
struct Q6K { double d; int sc[16], q[256]; };
inline Q6K unpack_q6k(const std::uint8_t* b) {
    Q6K o;
    o.d = half_d(le16(b + 208));
    for (int s = 0; s < 16; ++s) o.sc[s] = static_cast<std::int8_t>(b[192 + s]);
    for (int i = 0; i < 256; ++i) {
        const int n = i / 128, p = (i / 32) % 4, l = i % 32;
        const int ql = b[64 * n + 32 * (p % 2) + l];
        const int low4 = p < 2 ? ql & 15 : ql >> 4;
        const int high2 = (b[128 + 32 * n + l] >> (2 * p)) & 3;
        o.q[i] = low4 + 16 * high2 - 32;
    }
    return o;
}

// dequantised values of one block (the golden-vector check)
inline void dequant_block(int type, const std::uint8_t* b, double* y) {
    if (type == rows::kTypeQ8_0) {
        const double d = half_d(le16(b));
        for (int i = 0; i < 32; ++i) y[i] = d * static_cast<std::int8_t>(b[2 + i]);
    } else if (type == rows::kTypeQ4_K) {
        const Q4K u = unpack_q4k(b);
        for (int i = 0; i < 256; ++i) {
            const int j = 2 * (i / 64) + (i / 32) % 2;
            y[i] = u.d * u.sc[j] * u.q[i] - u.dmin * u.mn[j];
        }
    } else {
        const Q6K u = unpack_q6k(b);
        for (int i = 0; i < 256; ++i) y[i] = u.d * u.sc[i / 16] * u.q[i];
    }
}

/// The product of a weight row and a rule-E activation row in float64.  `mag` = sum |w_i a_i| + the minimum-term
/// magnitude (Q4_K: sum_j dmin*m_j*|s_j|).  The activation's s enters ONLY here (one place), as the block stores it.
inline double act_sum_term(const ActBlock& a) { return static_cast<double>(a.s); }
inline double oracle_dot(int type, const std::uint8_t* row, std::int64_t k, const ActBlock* a, double* mag) {
    double sum = 0, m = 0;
    const int be = rows::block_elems(type);
    for (std::int64_t blk = 0; blk < k / be; ++blk) {
        const std::uint8_t* b = row + blk * rows::block_bytes(type);
        if (type == rows::kTypeQ8_0) {
            const double d = half_d(le16(b));
            const ActBlock& x = a[blk];
            for (int i = 0; i < 32; ++i) {
                const double t = d * static_cast<std::int8_t>(b[2 + i]) * (static_cast<double>(x.d) * x.q[i]);
                sum += t;
                m += std::fabs(t);
            }
        } else if (type == rows::kTypeQ6_K) {
            const Q6K u = unpack_q6k(b);
            for (int i = 0; i < 256; ++i) {
                const ActBlock& x = a[blk * 8 + i / 32];
                const double t = u.d * u.sc[i / 16] * u.q[i] * (static_cast<double>(x.d) * x.q[i % 32]);
                sum += t;
                m += std::fabs(t);
            }
        } else {
            const Q4K u = unpack_q4k(b);
            for (int j = 0; j < 8; ++j) {
                const ActBlock& x = a[blk * 8 + j];
                double isum = 0, wa = 0;
                for (int l = 0; l < 32; ++l) {
                    isum += static_cast<double>(u.q[32 * j + l]) * x.q[l];
                    const double w = u.d * u.sc[j] * u.q[32 * j + l] - u.dmin * u.mn[j];
                    wa += std::fabs(w * (static_cast<double>(x.d) * x.q[l]));
                }
                const double mint = u.dmin * u.mn[j] * act_sum_term(x);
                sum += u.d * u.sc[j] * x.d * isum - mint;
                m += wa + std::fabs(mint);
            }
        }
    }
    *mag = m;
    return sum;
}

// ---- data -------------------------------------------------------------------------------------------------------------
struct Rng {
    std::uint32_t s;
    std::uint32_t next() { s = s * 1664525u + 1013904223u; return s >> 8; }
    double uni() { return (next() & 0xFFFFFF) / 16777216.0; }
    double gauss() { double a = 0; for (int i = 0; i < 12; ++i) a += uni(); return a - 6.0; }
};

inline std::uint16_t make_half(Rng& r, int style) {
    switch (style % 6) {
        case 0: return static_cast<std::uint16_t>(0x0400 + (r.next() % (0x3C00 - 0x0400)));   // 2^-14 .. 1 (normal)
        case 1: return static_cast<std::uint16_t>(1 + r.next() % 1023);                       // subnormal
        case 2: return 0x7BFF;                                                                // the largest normal, 65504
        case 3: return static_cast<std::uint16_t>(0x8000 | (0x0400 + r.next() % 0x2000));     // negative
        default: return static_cast<std::uint16_t>(0x2000 + r.next() % 0x1800);               // 2^-8 .. 2^2
    }
}

/// style 0..5 selects the half scales; edge >= 0 picks a synthetic edge pattern for all the quants / scales
inline std::vector<std::uint8_t> make_row(int type, std::int64_t k, Rng& r, int hstyle, int edge) {
    const std::size_t bb = rows::block_bytes(type), nb = static_cast<std::size_t>(k / rows::block_elems(type));
    std::vector<std::uint8_t> row(nb * bb);
    for (std::size_t b = 0; b < nb; ++b) {
        std::uint8_t* p = row.data() + b * bb;
        for (std::size_t i = 0; i < bb; ++i) p[i] = static_cast<std::uint8_t>(r.next());
        const std::uint16_t d = make_half(r, hstyle + static_cast<int>(b));
        auto put = [&](std::size_t at, std::uint16_t h) { p[at] = h & 255; p[at + 1] = h >> 8; };
        if (type == rows::kTypeQ8_0) {
            put(0, d);
            if (edge == 1) std::memset(p + 2, 0x80, 32);          // all -128
            if (edge == 2) std::memset(p + 2, 0x7F, 32);          // all 127
            if (edge == 3) for (int i = 0; i < 32; ++i) p[2 + i] = (i & 1) ? 0x80 : 0x7F;
        } else if (type == rows::kTypeQ4_K) {
            put(0, d);
            put(2, make_half(r, hstyle + static_cast<int>(b) + 3));
            if (edge >= 1) std::memset(p + 4, 0xFF, 12);          // every sc_j = m_j = 63
            if (edge == 1) std::memset(p + 16, 0x00, 128);        // nibbles all 0
            if (edge == 2) std::memset(p + 16, 0xFF, 128);        // nibbles all 15
            if (edge == 3) std::memset(p + 16, 0xF0, 128);        // low 0, high 15
        } else {
            put(208, d);
            if (edge >= 1) {
                for (int s = 0; s < 16; ++s) p[192 + s] = (edge == 3 && (s & 1)) ? 0x7F : 0x80;   // -128 and 127
                if (edge == 1) { std::memset(p, 0x00, 128); std::memset(p + 128, 0x00, 64); }       // q = -32
                if (edge == 2) { std::memset(p, 0xFF, 128); std::memset(p + 128, 0xFF, 64); }       // q = 31
            }
        }
    }
    return row;
}

/// activation families
inline std::vector<float> make_act(std::int64_t k, Rng& r, int family) {
    std::vector<float> x(static_cast<std::size_t>(k));
    for (std::int64_t i = 0; i < k; ++i) {
        const double g = r.gauss();
        switch (family) {
            case 0: x[i] = static_cast<float>(g * 1.7); break;
            case 1: x[i] = static_cast<float>(g * 0.003); break;
            case 2: x[i] = static_cast<float>(3.0 + g); break;                       // offset
            case 3: x[i] = static_cast<float>((r.next() % 50 == 0 ? 400.0 : 1.0) * g); break;   // outliers
            case 4: x[i] = (i / 32) % 3 == 0 ? 0.0f : static_cast<float>(g * 5.0); break;       // zero blocks
            case 5: x[i] = (i % 32 == 7) ? 1.0f : (i % 32 == 20) ? -1.0f : static_cast<float>(g * 0.2); break;   // a +/- tie at the max
            case 6: x[i] = (i % 2) ? 1.0f : -1.0f; break;                            // every q = +-127
            case 7: {                                                                // exact halves of the grid: amax 127
                const int m = static_cast<int>(i % 32);
                x[i] = m == 0 ? 127.0f : m == 1 ? -127.0f : (m % 2 ? 1.0f : -1.0f) * (static_cast<float>(m % 11) + 0.5f);
                break;
            }
            default: x[i] = static_cast<float>(g * 4000.0); break;
        }
    }
    return x;
}
inline constexpr int kFamilies = 9;

