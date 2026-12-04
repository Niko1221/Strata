// tests/q4lite/q4_test_util.hpp - shared helpers of the q4lite expert tests: the golden codec file, the Compact file's Section 1 / 3 / 5, a deterministic RNG.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "strata/artifact/strata_reader.hpp"
#include "strata/ling32/ling32_json.hpp"
#include "q4_codec.hpp"

namespace q4t {

struct GoldCode {
    int code = 0, n_sb = 0;
    std::vector<uint8_t> raw;
    std::vector<float> dec;
};
struct Golden {
    uint8_t e8p[2048];
    std::vector<GoldCode> codes;
};

inline bool load_golden(const std::string& path, Golden& g) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, "Q4GOLD01", 8) == 0 && std::fread(g.e8p, 1, 2048, f) == 2048;
    while (ok) {
        int32_t hd[2];
        if (std::fread(hd, 4, 2, f) != 2) break;
        GoldCode c;
        c.code = hd[0];
        c.n_sb = hd[1];
        c.raw.resize(static_cast<size_t>(c.n_sb) * strata::q4lite::sb_bytes(c.code));
        c.dec.resize(static_cast<size_t>(c.n_sb) * 256);
        ok = std::fread(c.raw.data(), 1, c.raw.size(), f) == c.raw.size() && std::fread(c.dec.data(), 4, c.dec.size(), f) == c.dec.size();
        if (ok) g.codes.push_back(std::move(c));
    }
    std::fclose(f);
    return ok && !g.codes.empty();
}

// Section 5 of a .strata file: records with encoded bytes, the file's fp16 decode and two reference dots
struct Sec5Rec {
    int code = 0;
    size_t n = 0;
    std::vector<uint8_t> enc;
    std::vector<uint16_t> dec_f16;
    double dot_f32 = 0, dot_fwht = 0;
};
struct Sec5 {
    std::vector<float> x;
    std::vector<Sec5Rec> recs;
};

inline bool load_sec5(const strata::artifact::StrataFileReader& rd, Sec5& out, std::string& err) {
    std::vector<uint8_t> s5;
    if (!rd.read_section(5, s5, err)) return false;
    uint32_t jl;
    std::memcpy(&jl, s5.data(), 4);
    const auto hdr = strata::ling32::json::json_parse(std::string(reinterpret_cast<const char*>(s5.data()) + 4, jl));
    const uint8_t* blob = s5.data() + 4 + jl;
    const size_t x_off = static_cast<size_t>(hdr.at("x_offset").i());
    const auto& recs = hdr.at("records");
    const size_t n0 = static_cast<size_t>(recs.a[0].at("n_elems").i());
    out.x.resize(n0);
    std::memcpy(out.x.data(), blob + x_off, n0 * 4);
    for (const auto& r : recs.a) {
        Sec5Rec rec;
        rec.code = static_cast<int>(r.at("code_id").i());
        rec.n = static_cast<size_t>(r.at("n_elems").i());
        const size_t eo = static_cast<size_t>(r.at("enc_offset").i()), eb = static_cast<size_t>(r.at("enc_bytes").i()), dof = static_cast<size_t>(r.at("dec_f16_offset").i());
        rec.enc.assign(blob + eo, blob + eo + eb);
        rec.dec_f16.resize(rec.n);
        std::memcpy(rec.dec_f16.data(), blob + dof, rec.n * 2);
        rec.dot_f32 = r.at("dot_f32").f();
        rec.dot_fwht = r.at("dot_fwht128").f();
        out.recs.push_back(std::move(rec));
    }
    return true;
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            exp = 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
inline uint16_t f32_to_f16_bits(float f) {   // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (man ? 0x200u : 0));
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        man |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t h = man >> shift;
        const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;
    return static_cast<uint16_t>(sign | h);
}

// bitwise equal, except that +0.0 and -0.0 are the same weight (the python golden decodes an E8P magnitude 0 with the sign bit set to -0.0)
inline bool same_f32(float a, float b) {
    if (a == 0.0f && b == 0.0f) return true;
    return std::memcmp(&a, &b, 4) == 0;
}

struct Rng {   // xorshift64*, deterministic
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 88172645463325252ull) {}
    uint64_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 2685821657736338717ull;
    }
    float uniform() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }
    float gauss() {   // Box-Muller
        const float u1 = uniform() + 1e-7f, u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
    }
};

}  // namespace q4t

#define Q4T_CHECK(cond, ...)                                  \
    do {                                                      \
        if (!(cond)) {                                        \
            std::printf("FAIL %s:%d  ", __FILE__, __LINE__);  \
            std::printf(__VA_ARGS__);                         \
            std::printf("\n");                                \
            ++g_fail;                                         \
        }                                                     \
    } while (0)
