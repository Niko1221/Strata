// src/q4lite/q4_moe_cpu.cpp - see q4_moe_cpu.hpp.  Build this file WITHOUT floating-point contraction beyond the explicit fmaf calls (the CMake does: -ffp-contract=off, /fp:precise).
#include "q4_moe_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace strata::q4lite::cpu {

float half_to_float(uint16_t h) {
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

const uint8_t* e8p_table() {
    static const std::vector<uint8_t> t = [] {
        std::vector<uint8_t> v(2048);
        build_e8p_codebook(v.data());
        return v;
    }();
    return t.data();
}

void sb_decode_raw(int code, const uint8_t* blk, int32_t q[256], float eff[4], const uint8_t* e8p) {
    const float D = half_to_float(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
    for (int g = 0; g < 4; ++g) eff[g] = D * (static_cast<float>(blk[2 + g]) / 255.0f);
    const uint8_t* pl = blk + 6;
    switch (code) {
    case 1:
        for (int i = 0; i < 256; ++i) {
            int b = pl[i / 5];
            for (int k = i % 5; k > 0; --k) b /= 3;
            q[i] = (b % 3) - 1;
        }
        break;
    case 2:
        for (int i = 0; i < 256; ++i) q[i] = (pl[i >> 2] >> (2 * (i & 3))) & 3;
        break;
    case 3:
        for (int i = 0; i < 256; ++i) q[i] = ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
        break;
    case 4:
        for (int i = 0; i < 256; ++i) q[i] = (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15);
        break;
    case 5:
        for (int i = 0; i < 256; ++i) q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
        break;
    case 6:
        for (int i = 0; i < 256; ++i) q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) | (((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4);
        break;
    case 7: {
        const uint8_t* tab = e8p ? e8p : e8p_table();
        for (int l = 0; l < 32; ++l) {
            const int idx = pl[2 * l], sg = pl[2 * l + 1];
            for (int j = 0; j < 8; ++j) {
                const int m = tab[idx * 8 + j];
                q[8 * l + j] = ((sg >> j) & 1) ? -m : m;
            }
        }
        break;
    }
    case 8:
        for (int i = 0; i < 256; ++i) q[i] = static_cast<int8_t>(pl[i]);
        break;
    default:
        for (int i = 0; i < 256; ++i) q[i] = 0;
        break;
    }
}

void decode_row(int code, const uint8_t* row, int K, float* w, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    for (int sb = 0; sb < K / 256; ++sb) {
        int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
        for (int i = 0; i < 256; ++i) w[sb * 256 + i] = (static_cast<float>(q[i]) - sk_half(code)) * eff[i >> 6];
    }
}

float dot_row(int code, const uint8_t* row, int K, const float* x, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    const float half = sk_half(code);
    float lane[32];
    for (int l = 0; l < 32; ++l) lane[l] = 0.0f;
    for (int sb = 0; sb < K / 256; ++sb) {
        int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
        for (int l = 0; l < 32; ++l) {
            float s = 0.0f;
            for (int j = 0; j < 8; ++j) s = std::fmaf(static_cast<float>(q[8 * l + j]) - half, x[sb * 256 + 8 * l + j], s);
            lane[l] = std::fmaf(eff[l >> 3], s, lane[l]);
        }
    }
    for (int o = 16; o >= 1; o >>= 1)
        for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
    return lane[0];
}

float dot_row_q8(int code, const uint8_t* row, int K, const Q8Block* xq, const uint8_t* e8p) {
    const int sbb = sb_bytes(code);
    const float half = sk_half(code);
    const bool sgn = code_signed(code);
    float lane[32];
    for (int l = 0; l < 32; ++l) lane[l] = 0.0f;
    for (int sb = 0; sb < K / 256; ++sb) {
        int32_t q[256];
        float eff[4];
        sb_decode_raw(code, row + static_cast<size_t>(sb) * sbb, q, eff, e8p);
        for (int l = 0; l < 32; ++l) {
            const int g = l >> 3;
            const Q8Block& xb = xq[sb * 4 + g];
            int32_t isum = 0;
            for (int j = 0; j < 8; ++j) isum += q[8 * l + j] * static_cast<int32_t>(xb.qs[(l & 7) * 8 + j]);
            if (sgn) {
                lane[l] = std::fmaf(eff[g] * xb.d, static_cast<float>(isum), lane[l]);
            } else {
                const float t = std::fmaf(xb.d, static_cast<float>(isum), -((half * 0.125f) * xb.s));
                lane[l] = std::fmaf(eff[g], t, lane[l]);
            }
        }
    }
    for (int o = 16; o >= 1; o >>= 1)
        for (int l = 0; l < o; ++l) lane[l] = lane[l] + lane[l + o];
    return lane[0];
}

void quant_q8(const float* x, Q8Block* out, int K) {
    for (int b = 0; b < K / 64; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) amax = std::fmax(amax, std::fabs(x[b * 64 + i]));
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int qsum = 0;
        for (int i = 0; i < 64; ++i) {
            int q = static_cast<int>(std::nearbyint(x[b * 64 + i] * inv));
            q = std::max(-127, std::min(127, q));
            out[b].qs[i] = static_cast<int8_t>(q);
            qsum += q;
        }
        out[b].d = d;
        out[b].s = d * static_cast<float>(qsum);
    }
}

void fwht128(const float* x, float* y, int K) {
    for (int b = 0; b < K / 128; ++b) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = x[b * 128 + i];
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j] = a + c;
                    v[j + h] = a - c;
                }
        for (int i = 0; i < 128; ++i) y[b * 128 + i] = v[i] * kNorm128;
    }
}

void expert_gu(const ExpertSlab& e, int D, int I, const float* x_rot, bool q8, float* gu, const uint8_t* e8p) {
    const int sbb = sb_bytes(e.gu_code);
    const uint8_t* W = e.body + 2 * I;
    std::vector<Q8Block> xq;
    if (q8) {
        xq.resize(D / 64);
        quant_q8(x_rot, xq.data(), D);
    }
    for (int r = 0; r < 2 * I; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * (D / 256) * sbb;
        gu[r] = q8 ? dot_row_q8(e.gu_code, row, D, xq.data(), e8p) : dot_row(e.gu_code, row, D, x_rot, e8p);
    }
}

void expert_act(const ExpertSlab& e, int I, const float* gu, float lim, bool post_silu, float* act) {
    for (int i = 0; i < I; ++i) {
        const uint16_t h = static_cast<uint16_t>(e.body[2 * i] | (e.body[2 * i + 1] << 8));
        act[i] = q4_swiglu(gu[i], gu[I + i], lim, post_silu ? 1 : 0) / half_to_float(h);
    }
    fwht128(act, act, I);
}

void expert_dn(const ExpertSlab& e, int D, int I, const float* act, bool q8, float* ye, const uint8_t* e8p) {
    const int sbb = sb_bytes(e.dn_code);
    const uint8_t* W = e.body + e.dn_off;
    std::vector<Q8Block> aq;
    if (q8) {
        aq.resize(I / 64);
        quant_q8(act, aq.data(), I);
    }
    for (int r = 0; r < D; ++r) {
        const uint8_t* row = W + static_cast<size_t>(r) * (I / 256) * sbb;
        ye[r] = q8 ? dot_row_q8(e.dn_code, row, I, aq.data(), e8p) : dot_row(e.dn_code, row, I, act, e8p);
    }
}

void expert_forward(const ExpertSlab& e, int D, int I, const float* x_rot, float lim, bool post_silu, bool q8, float* ye, const uint8_t* e8p) {
    std::vector<float> gu(2 * I), act(I);
    expert_gu(e, D, I, x_rot, q8, gu.data(), e8p);
    expert_act(e, I, gu.data(), lim, post_silu, act.data());
    expert_dn(e, D, I, act.data(), q8, ye, e8p);
}

}  // namespace strata::q4lite::cpu
