// engine/metal/src/hy4flash_gguf/own_quant.cpp - see own_quant.h.  Written only from FORMAT-SPEC.md.
#include "own_quant.h"

#include "iq2xxs_grid.h"
#include "iq3xxs_grid.h"
#include "iq_grids.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hy4q {

namespace {

struct Geo {
    int type;
    const char* name;
    size_t elems, bytes;
};

// FORMAT-SPEC: Q8_0 sec. 2, Q4_K sec. 3, Q6_K sec. 4, BF16 / F32 / F16 / F8_E4M3 sec. 5, Q3_K sec. 9, IQ2_XXS sec. 10.
const Geo kGeo[] = {
    {F32, "f32", 1, 4},       {F16, "f16", 1, 2},         {BF16, "bf16", 1, 2},       {F8_E4M3, "f8_e4m3", 1, 1},
    {Q8_0, "q8_0", 32, 34},   {Q1_0, "q1_0", 128, 18},    {Q2_K, "q2_K", 256, 84},    {Q3_K, "q3_K", 256, 110},
    {Q4_K, "q4_K", 256, 144}, {Q5_K, "q5_K", 256, 176},   {Q6_K, "q6_K", 256, 210},   {IQ2_XXS, "iq2_xxs", 256, 66},
    {IQ2_XS, "iq2_xs", 256, 74}, {IQ2_S, "iq2_s", 256, 82}, {IQ3_XXS, "iq3_xxs", 256, 98}, {IQ3_S, "iq3_s", 256, 110},
    {IQ4_NL, "iq4_nl", 32, 18},  {IQ4_XS, "iq4_xs", 256, 136},
};

const Geo* find(int type) {
    for (const Geo& g : kGeo)
        if (g.type == type) return &g;
    return nullptr;
}

inline uint16_t le16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }
inline uint32_t le32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
inline float half_at(const uint8_t* p) { return f16_to_f32(le16(p)); }

[[noreturn]] void die(const char* what, int type) {
    std::fprintf(stderr, "strata_hy4_flash_metal: %s (type %d)\n", what, type);
    std::exit(2);
}

// ---- Q8_0: y = d * qs[i] ---------------------------------------------------------------------------------------------
void dq_q8_0(const uint8_t* b, float* out) {
    const float d = half_at(b);
    for (int i = 0; i < 32; ++i) out[i] = d * (float) (int8_t) b[2 + i];
}

// ---- Q4_K: y = d * sc_j * q - dmin * m_j  (sub-block j of 32; element i = 64 g + 32 h + l, j = 2 g + h) ---------------
void q4k_scale_min(const uint8_t* s, int j, int& sc, int& m) {
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 15) + 16 * (s[j - 4] >> 6);
        m = (s[j + 4] >> 4) + 16 * (s[j] >> 6);
    }
}
void dq_q4_k(const uint8_t* b, float* out) {
    const float d = half_at(b), dmin = half_at(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* qs = b + 16;
    for (int i = 0; i < 256; ++i) {
        const int g = i >> 6, h = (i >> 5) & 1, l = i & 31;
        const int j = 2 * g + h;
        int sc, m;
        q4k_scale_min(scales, j, sc, m);
        const int byte = qs[32 * g + l];
        const int q = h == 0 ? (byte & 15) : (byte >> 4);
        // both products are exact in float32 (11 + 6 + 4 bits, 11 + 6 bits); one rounding in the subtraction
        out[i] = d * (float) (sc * q) - dmin * (float) m;
    }
}

// ---- Q6_K: y = d * scales[s] * q, q = low4 + 16 high2 - 32 -----------------------------------------------------------
void dq_q6_k(const uint8_t* b, float* out) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* scales = (const int8_t*) (b + 192);
    const float d = half_at(b + 208);
    for (int i = 0; i < 256; ++i) {
        const int n = i >> 7, p = (i >> 5) & 3, l = i & 31;
        const int lowbyte = ql[64 * n + 32 * (p & 1) + l];
        const int low4 = p < 2 ? (lowbyte & 15) : (lowbyte >> 4);
        const int high2 = (qh[32 * n + l] >> (2 * p)) & 3;
        const int q = low4 + 16 * high2 - 32;
        const int s = 8 * n + 2 * p + (l >> 4);
        out[i] = d * (float) ((int) scales[s] * q);   // |scale * q| <= 4096: exact, and d * that is exact (11 + 13 bits)
    }
}

// ---- Q3_K: y = d * sc_t * q, sc_t = u_t - 32, q = lo (high bit set) or lo - 4 -----------------------------------------
void dq_q3_k(const uint8_t* b, float* out) {
    const uint8_t* hmask = b;
    const uint8_t* qs = b + 32;
    const uint8_t* scales = b + 96;
    const float d = half_at(b + 108);
    for (int e = 0; e < 256; ++e) {
        const int h = e >> 7, s = (e >> 5) & 3, l = e & 31;
        const int lo = (qs[32 * h + l] >> (2 * s)) & 3;
        const int hb = (hmask[l] >> (e >> 5)) & 1;
        const int q = hb ? lo : lo - 4;
        const int t = e >> 4;
        const int low4 = t < 8 ? (scales[t] & 15) : (scales[t - 8] >> 4);
        const int high2 = (scales[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
        const int sc = low4 + 16 * high2 - 32;
        out[e] = d * (float) (sc * q);
    }
}

// ---- IQ2_XXS: y = db_g * G[a_l][j] * (bit j of S[v_l] ? -1 : +1), db_g = d (0.5 + n) 0.25 ------------------------------
inline int sign_byte(int v) {   // FORMAT-SPEC sec. 10: bit 7 makes the popcount of the byte even
    int pc = 0;
    for (int k = 0; k < 7; ++k) pc += (v >> k) & 1;
    return v | ((pc & 1) << 7);
}
void dq_iq2_xxs(const uint8_t* b, float* out) {
    const float d = half_at(b);
    for (int g = 0; g < 8; ++g) {
        const uint32_t w0 = le32(b + 2 + 8 * g), w1 = le32(b + 6 + 8 * g);
        const float db = d * (0.5f + (float) (w1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const int a = (int) ((w0 >> (8 * l)) & 255);
            const int s = sign_byte((int) ((w1 >> (7 * l)) & 127));
            for (int j = 0; j < 8; ++j) {
                const float v = db * (float) kIq2xxsGrid[a][j];
                out[32 * g + 8 * l + j] = ((s >> j) & 1) ? -v : v;
            }
        }
    }
}

// ---- IQ3_XXS: 98 B per 256 weights: d(f16) + qs[64] + scales_and_signs[8 x u32] -------------------------------------
void dq_iq3_xxs(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* qs = b + 2;
    const uint8_t* ss = b + 66;
    for (int g = 0; g < 8; ++g) {
        const uint32_t aux32 = le32(ss + 4 * g);
        const float db = d * (0.5f + (float) (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const int s = sign_byte((int) ((aux32 >> (7 * l)) & 127));
            const uint32_t g0 = kIq3xxsGrid[qs[8 * g + 2 * l]];
            const uint32_t g1 = kIq3xxsGrid[qs[8 * g + 2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                const float v0 = db * (float) ((g0 >> (8 * j)) & 255u);
                const float v1 = db * (float) ((g1 >> (8 * j)) & 255u);
                out[32 * g + 8 * l + j] = ((s >> j) & 1) ? -v0 : v0;
                out[32 * g + 8 * l + 4 + j] = ((s >> (4 + j)) & 1) ? -v1 : v1;
            }
        }
    }
}

// ---- Q1_0 (type 41): 18 B per 128 weights: fp16 d + 16 B +/-1 sign bits ---------------------------------------------
void dq_q1_0(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const float nd = -d;
    const uint8_t* qs = b + 2;
    for (int i = 0; i < 16; ++i) {
        const uint8_t bits = qs[i];
        for (int j = 0; j < 8; ++j) out[8 * i + j] = ((bits >> j) & 1u) ? d : nd;
    }
}

// ---- Q2_K (type 10): 84 B per 256 weights: scales[16] + qs[64] + fp16 d + fp16 dmin ---------------------------------
void dq_q2_k(const uint8_t* b, float* out) {
    const uint8_t* scales = b;
    const uint8_t* qs = b + 16;
    const float d = half_at(b + 80), dmin = half_at(b + 82);
    for (int n = 0; n < 2; ++n) {
        for (int s = 0; s < 4; ++s) {
            for (int h = 0; h < 2; ++h) {
                const int sb = 8 * n + 2 * s + h;
                const float dl = d * (float) (scales[sb] & 15u);
                const float ml = dmin * (float) (scales[sb] >> 4);
                const uint8_t* q = qs + 32 * n + 16 * h;
                float* o = out + 128 * n + 32 * s + 16 * h;
                for (int l = 0; l < 16; ++l) o[l] = dl * (float) ((q[l] >> (2 * s)) & 3u) - ml;
            }
        }
    }
}

// ---- Q5_K (type 13): 176 B per 256 weights: fp16 d + fp16 dmin + scales[12] + qh[32] + qs[128] ----------------------
void dq_q5_k(const uint8_t* b, float* out) {
    const float d = half_at(b), dmin = half_at(b + 2);
    const uint8_t* scales = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48;
    for (int j = 0; j < 8; ++j) {
        int sc, m;
        q4k_scale_min(scales, j, sc, m);
        const float dl = d * (float) sc, ml = dmin * (float) m;
        const int g = j >> 1, hh = j & 1;
        const uint8_t hm = (uint8_t) (1u << j);
        const uint8_t* q = qs + 32 * g;
        float* o = out + 32 * j;
        for (int l = 0; l < 32; ++l) {
            const int lo = hh ? (q[l] >> 4) : (q[l] & 15);
            const int hi = (qh[l] & hm) ? 16 : 0;
            o[l] = dl * (float) (lo + hi) - ml;
        }
    }
}

// ---- IQ2_XS (type 17): 74 B per 256 weights: fp16 d + u16 qs[32] + u8 scales[8] -------------------------------------
void dq_iq2_xs(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* qs = b + 2;
    const uint8_t* scales = b + 66;
    for (int g = 0; g < 8; ++g) {
        const float db0 = d * (0.5f + (float) (scales[g] & 15u)) * 0.25f;
        const float db1 = d * (0.5f + (float) (scales[g] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q16 = le16(qs + 8 * g + 2 * l);
            const uint64_t g64 = kIq2xsGrid[q16 & 511u];
            const int s = sign_byte((int) (q16 >> 9));
            const float db = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                const float v = db * (float) ((g64 >> (8 * j)) & 255u);
                out[32 * g + 8 * l + j] = ((s >> j) & 1) ? -v : v;
            }
        }
    }
}

// ---- IQ2_S (type 22): 82 B per 256 weights: fp16 d + qs[32] + signs[32] + qh[8] + scales[8] -------------------------
void dq_iq2_s(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* qs = b + 2;
    const uint8_t* signs = b + 34;
    const uint8_t* qh = b + 66;
    const uint8_t* scales = b + 74;
    for (int g = 0; g < 8; ++g) {
        const float db0 = d * (0.5f + (float) (scales[g] & 15u)) * 0.25f;
        const float db1 = d * (0.5f + (float) (scales[g] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = (uint32_t) qs[4 * g + l] | (((uint32_t) qh[g] << (8 - 2 * l)) & 0x300u);
            const uint64_t g64 = kIq2sGrid[idx];
            const uint8_t s = signs[4 * g + l];
            const float db = l < 2 ? db0 : db1;
            for (int j = 0; j < 8; ++j) {
                const float v = db * (float) ((g64 >> (8 * j)) & 255u);
                out[32 * g + 8 * l + j] = ((s >> j) & 1u) ? -v : v;
            }
        }
    }
}

// ---- IQ3_S (type 21): 110 B per 256 weights: fp16 d + qs[64] + qh[8] + signs[32] + scales[4] ------------------------
void dq_iq3_s(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* qs = b + 2;
    const uint8_t* qh = b + 66;
    const uint8_t* signs = b + 74;
    const uint8_t* scales = b + 106;
    for (int g = 0; g < 8; ++g) {
        const uint32_t sc_nib = (g & 1) ? (scales[g >> 1] >> 4) : (scales[g >> 1] & 15u);
        const float db = d * (1.0f + 2.0f * (float) sc_nib);
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx0 = (uint32_t) qs[8 * g + 2 * l] | (((uint32_t) qh[g] << (8 - 2 * l)) & 0x100u);
            const uint32_t idx1 = (uint32_t) qs[8 * g + 2 * l + 1] | (((uint32_t) qh[g] << (7 - 2 * l)) & 0x100u);
            const uint32_t g0 = kIq3sGrid[idx0];
            const uint32_t g1 = kIq3sGrid[idx1];
            const uint8_t s = signs[4 * g + l];
            for (int j = 0; j < 4; ++j) {
                const float v0 = db * (float) ((g0 >> (8 * j)) & 255u);
                const float v1 = db * (float) ((g1 >> (8 * j)) & 255u);
                out[32 * g + 8 * l + j] = ((s >> j) & 1u) ? -v0 : v0;
                out[32 * g + 8 * l + 4 + j] = ((s >> (4 + j)) & 1u) ? -v1 : v1;
            }
        }
    }
}

// ---- IQ4_NL (type 20): 18 B per 32 weights: fp16 d + qs[16] ---------------------------------------------------------
void dq_iq4_nl(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint8_t* qs = b + 2;
    for (int j = 0; j < 16; ++j) {
        out[j] = d * (float) kIq4nlValues[qs[j] & 15u];
        out[16 + j] = d * (float) kIq4nlValues[qs[j] >> 4];
    }
}

// ---- IQ4_XS (type 23): 136 B per 256 weights: fp16 d + u16 scales_h + scales_l[4] + qs[128] -------------------------
void dq_iq4_xs(const uint8_t* b, float* out) {
    const float d = half_at(b);
    const uint16_t scales_h = le16(b + 2);
    const uint8_t* scales_l = b + 4;
    const uint8_t* qs = b + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = (int) ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 15u) |
                       (int) (((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t* q = qs + 16 * ib;
        float* o = out + 32 * ib;
        for (int j = 0; j < 16; ++j) {
            o[j] = dl * (float) kIq4nlValues[q[j] & 15u];
            o[16 + j] = dl * (float) kIq4nlValues[q[j] >> 4];
        }
    }
}

}  // namespace

size_t block_elems(int type) {
    const Geo* g = find(type);
    return g ? g->elems : 0;
}
size_t block_bytes(int type) {
    const Geo* g = find(type);
    return g ? g->bytes : 0;
}
size_t try_row_bytes(int type, size_t n) {
    const Geo* g = find(type);
    if (g == nullptr || n % g->elems != 0) return 0;
    return n / g->elems * g->bytes;
}
size_t row_bytes(int type, size_t n) {
    const Geo* g = find(type);
    if (g == nullptr) die("tensor type is not known to the hy4-flash Metal engine", type);
    if (n % g->elems != 0) die("row length is not a whole number of blocks", type);
    return n / g->elems * g->bytes;
}
const char* type_name(int type) {
    if (const Geo* g = find(type)) return g->name;
    static thread_local char buf[24];
    std::snprintf(buf, sizeof buf, "type%d", type);
    return buf;
}

bool can_dequant(int type) {
    switch (type) {
        case F32: case F16: case BF16: case Q8_0: case Q1_0: case Q2_K: case Q3_K: case Q4_K: case Q5_K: case Q6_K:
        case IQ2_XXS: case IQ2_XS: case IQ2_S: case IQ3_XXS: case IQ3_S: case IQ4_NL: case IQ4_XS: return true;
        default: return false;
    }
}

bool dequant_row_try(int type, const void* bytes, float* out, size_t n, const char** why) {
    auto fail = [&](const char* m) {
        if (why) *why = m;
        return false;
    };
    const Geo* g = find(type);
    if (g == nullptr) return fail("unknown tensor type");
    if (!can_dequant(type)) return fail("no dequantiser for this type");
    if (n % g->elems != 0) return fail("row length is not a whole number of blocks");
    const uint8_t* p = (const uint8_t*) bytes;
    switch (type) {
        case F32:
            for (size_t i = 0; i < n; ++i) {
                uint32_t u = le32(p + 4 * i);
                std::memcpy(&out[i], &u, 4);
            }
            return true;
        case F16:
            for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(le16(p + 2 * i));
            return true;
        case BF16:
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(le16(p + 2 * i));
            return true;
        default: break;
    }
    for (size_t k = 0; k < n / g->elems; ++k) {
        const uint8_t* b = p + k * g->bytes;
        float* o = out + k * g->elems;
        switch (type) {
            case Q8_0: dq_q8_0(b, o); break;
            case Q1_0: dq_q1_0(b, o); break;
            case Q2_K: dq_q2_k(b, o); break;
            case Q4_K: dq_q4_k(b, o); break;
            case Q5_K: dq_q5_k(b, o); break;
            case Q6_K: dq_q6_k(b, o); break;
            case Q3_K: dq_q3_k(b, o); break;
            case IQ2_XXS: dq_iq2_xxs(b, o); break;
            case IQ2_XS: dq_iq2_xs(b, o); break;
            case IQ2_S: dq_iq2_s(b, o); break;
            case IQ3_XXS: dq_iq3_xxs(b, o); break;
            case IQ3_S: dq_iq3_s(b, o); break;
            case IQ4_NL: dq_iq4_nl(b, o); break;
            case IQ4_XS: dq_iq4_xs(b, o); break;
            default: return fail("no dequantiser for this type");
        }
    }
    return true;
}

void dequant_row(int type, const void* bytes, float* out, size_t n) {
    const char* why = "";
    if (!dequant_row_try(type, bytes, out, n, &why)) {
        std::fprintf(stderr, "strata_hy4_flash_metal: cannot dequantise type %d (%s): %s\n", type, type_name(type), why);
        std::exit(2);
    }
}

void quantize_q8_0(const float* row, size_t n, uint8_t* out) {
    if (n % 32 != 0) die("quantize_q8_0: row length is not a multiple of 32", Q8_0);
    for (size_t k = 0; k < n / 32; ++k) {
        const float* x = row + 32 * k;
        uint8_t* o = out + 34 * k;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fabs(x[i]) > amax ? std::fabs(x[i]) : amax;
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = f32_to_f16(d);
        o[0] = (uint8_t) (dh & 255);
        o[1] = (uint8_t) (dh >> 8);
        for (int i = 0; i < 32; ++i) {
            const float v = x[i] * id;               // float32 product, then round half away from zero
            long q = (long) std::round(v);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            o[2 + i] = (uint8_t) (int8_t) q;
        }
    }
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 31, m = h & 1023;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = sign;
        } else {   // subnormal: m * 2^-24, exact in float32
            const float v = (float) m * (1.0f / 16777216.0f);
            std::memcpy(&bits, &v, 4);
            bits |= sign;
        }
    } else if (e == 31) {
        bits = sign | 0x7f800000u | (m << 13);
    } else {
        bits = sign | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = (int) ((x >> 23) & 255);
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 255) return (uint16_t) (sign | 0x7c00u | (mant ? (0x200u | (mant >> 13)) : 0u));
    const int e = exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;   // below half the smallest subnormal (or a float32 subnormal / zero)
        const uint32_t m = mant | 0x800000u;
        const int shift = 14 - e;              // 13 + (1 - e)
        uint32_t half = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return (uint16_t) (sign | half);
    }
    uint32_t half = ((uint32_t) e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;   // a carry into the exponent is right (and may reach inf)
    return (uint16_t) (sign | half);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace hy4q
