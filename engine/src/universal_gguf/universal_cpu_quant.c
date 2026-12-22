// engine/src/universal_gguf/universal_cpu_quant.c
// Pure C11 universal dequantizers & L1-tiled ISA-dispatched quantized dot products
// covering all 27 GGUF quantization formats including GSQ-RCO mixed I/K-quants, MXFP4, NVFP4, TQ1_0, TQ2_0.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include "universal_cpu_isa.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float e8m0_to_fp32_half_c(uint8_t x) {
    uint32_t bits;
    if (x < 2u) {
        bits = 0x00200000u << x;
    } else {
        bits = (uint32_t)(x - 1u) << 23;
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float ue4m3_to_fp32_c(uint8_t s) {
    if (s == 0u) return 0.0f;
    const uint32_t e = (s >> 3) & 0x0Fu;
    const uint32_t m = s & 0x07u;
    uint32_t bits;
    if (e == 0u) {
        const float sub = ((float)m / 8.0f) * (1.0f / 64.0f);
        return sub * 0.5f;
    }
    bits = ((e + 120u - 1u) << 23) | (m << 20);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline void get_scale_min_k4_c(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j - 0] >> 6) << 4));
    }
}

static const int8_t k_mxfp4_vals_x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

int strata_cpu_quant_block_info(int qtype, int* block_elems, int* block_bytes) {
    int e = 0, b = 0;
    switch (qtype) {
    case STRATA_QTYPE_F32:     e = 1;   b = 4;   break;
    case STRATA_QTYPE_F16:     e = 1;   b = 2;   break;
    case STRATA_QTYPE_BF16:    e = 1;   b = 2;   break;
    case STRATA_QTYPE_Q4_0:    e = 32;  b = 18;  break;
    case STRATA_QTYPE_Q4_1:    e = 32;  b = 20;  break;
    case STRATA_QTYPE_Q5_0:    e = 32;  b = 22;  break;
    case STRATA_QTYPE_Q5_1:    e = 32;  b = 24;  break;
    case STRATA_QTYPE_Q8_0:    e = 32;  b = 34;  break;
    case STRATA_QTYPE_Q2_K:    e = 256; b = 84;  break;
    case STRATA_QTYPE_Q3_K:    e = 256; b = 110; break;
    case STRATA_QTYPE_Q4_K:    e = 256; b = 144; break;
    case STRATA_QTYPE_Q5_K:    e = 256; b = 176; break;
    case STRATA_QTYPE_Q6_K:    e = 256; b = 210; break;
    case STRATA_QTYPE_IQ2_XXS: e = 256; b = 66;  break;
    case STRATA_QTYPE_IQ2_XS:  e = 256; b = 74;  break;
    case STRATA_QTYPE_IQ3_XXS: e = 256; b = 98;  break;
    case STRATA_QTYPE_IQ1_S:   e = 256; b = 50;  break;
    case STRATA_QTYPE_IQ4_NL:  e = 32;  b = 18;  break;
    case STRATA_QTYPE_IQ3_S:   e = 256; b = 110; break;
    case STRATA_QTYPE_IQ2_S:   e = 256; b = 82;  break;
    case STRATA_QTYPE_IQ4_XS:  e = 256; b = 136; break;
    case STRATA_QTYPE_IQ1_M:   e = 256; b = 56;  break;
    case STRATA_QTYPE_TQ1_0:   e = 256; b = 54;  break;
    case STRATA_QTYPE_TQ2_0:   e = 256; b = 66;  break;
    case STRATA_QTYPE_MXFP4:   e = 32;  b = 17;  break;
    case STRATA_QTYPE_NVFP4:   e = 64;  b = 36;  break;
    case STRATA_QTYPE_Q2_0:    e = 64;  b = 18;  break;
    default: return 0;
    }
    if (block_elems) *block_elems = e;
    if (block_bytes) *block_bytes = b;
    return 1;
}

int strata_cpu_quant_supported(int qtype) {
    return strata_cpu_quant_block_info(qtype, NULL, NULL);
}

size_t strata_cpu_quant_row_bytes(int qtype, int64_t n) {
    int e = 0, b = 0;
    if (n < 0 || !strata_cpu_quant_block_info(qtype, &e, &b) || (n % e) != 0) return 0;
    return (size_t)(n / e) * (size_t)b;
}

// ---- Per-format C11 block dequantizers ----

static void dequant_q4_0_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 18;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        float* yb = y + i * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[2 + j];
            yb[j]      = (float)((int)(q & 0x0Fu) - 8) * d;
            yb[j + 16] = (float)((int)(q >> 4)    - 8) * d;
        }
    }
}

static void dequant_q4_1_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 20;
        uint16_t dh, mh; memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const float m = strata_fp16_to_f32_c(mh);
        float* yb = y + i * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[4 + j];
            yb[j]      = (float)(q & 0x0Fu) * d + m;
            yb[j + 16] = (float)(q >> 4)    * d + m;
        }
    }
}

static void dequant_q5_0_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 22;
        uint16_t dh; uint32_t qh;
        memcpy(&dh, p, 2); memcpy(&qh, p + 2, 4);
        const float d = strata_fp16_to_f32_c(dh);
        float* yb = y + i * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[6 + j];
            const int x0 = (int)((q & 0x0Fu) | (((qh >> j) << 4) & 0x10u)) - 16;
            const int x1 = (int)((q >> 4)    | ((qh >> (j + 12)) & 0x10u)) - 16;
            yb[j]      = (float)x0 * d;
            yb[j + 16] = (float)x1 * d;
        }
    }
}

static void dequant_q5_1_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 24;
        uint16_t dh, mh; uint32_t qh;
        memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2); memcpy(&qh, p + 4, 4);
        const float d = strata_fp16_to_f32_c(dh);
        const float m = strata_fp16_to_f32_c(mh);
        float* yb = y + i * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[8 + j];
            const int x0 = (int)((q & 0x0Fu) | (((qh >> j) << 4) & 0x10u));
            const int x1 = (int)((q >> 4)    | ((qh >> (j + 12)) & 0x10u));
            yb[j]      = (float)x0 * d + m;
            yb[j + 16] = (float)x1 * d + m;
        }
    }
}

static void dequant_q8_0_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 34;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const int8_t* qs = (const int8_t*)(p + 2);
        float* yb = y + i * 32;
        for (int j = 0; j < 32; ++j) yb[j] = (float)qs[j] * d;
    }
}

static void dequant_q2_0_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 18;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        float* yb = y + i * 64;
        for (int j = 0; j < 64; ++j) {
            const uint8_t q = (p[2 + (j >> 2)] >> ((j & 3) * 2)) & 3u;
            yb[j] = (float)((int)q - 1) * d;
        }
    }
}

static void dequant_mxfp4_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 17;
        const float d = e8m0_to_fp32_half_c(p[0]);
        float* yb = y + i * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[1 + j];
            yb[j]      = (float)k_mxfp4_vals_x2[q & 0x0Fu] * d;
            yb[j + 16] = (float)k_mxfp4_vals_x2[q >> 4]    * d;
        }
    }
}

static void dequant_nvfp4_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 36;
        for (int s = 0; s < 4; ++s) {
            const float d = ue4m3_to_fp32_c(p[s]);
            float* yb = y + i * 64 + s * 16;
            const uint8_t* qs = p + 4 + s * 8;
            for (int j = 0; j < 8; ++j) {
                yb[j]     = (float)k_mxfp4_vals_x2[qs[j] & 0x0Fu] * d;
                yb[j + 8] = (float)k_mxfp4_vals_x2[qs[j] >> 4]    * d;
            }
        }
    }
}

static void dequant_q2_K_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 84;
        const uint8_t* sc = p;
        const uint8_t* q  = p + 16;
        uint16_t dh, mh; memcpy(&dh, p + 80, 2); memcpy(&mh, p + 82, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const float min_v = strata_fp16_to_f32_c(mh);
        float* out = y + i * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t s0 = sc[is++];
                float dl = d * (float)(s0 & 0x0Fu);
                float ml = min_v * (float)(s0 >> 4);
                for (int l = 0; l < 16; ++l) *out++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                uint8_t s1 = sc[is++];
                dl = d * (float)(s1 & 0x0Fu);
                ml = min_v * (float)(s1 >> 4);
                for (int l = 0; l < 16; ++l) *out++ = dl * (float)((q[16 + l] >> shift) & 3u) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

static void dequant_q3_K_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 110;
        const uint8_t* hm = p;
        const uint8_t* q  = p + 32;
        uint32_t aux[4];
        memcpy(aux, p + 96, 12);
        const uint32_t kmask1 = 0x03030303u;
        const uint32_t kmask2 = 0x0f0f0f0fu;
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = (const int8_t*)aux;
        uint16_t dh; memcpy(&dh, p + 108, 2);
        const float d_all = strata_fp16_to_f32_c(dh);
        float* out = y + i * 256;
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int v = (int)((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    *out++ = dl * (float)v;
                }
                dl = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int v = (int)((q[16 + l] >> shift) & 3u) - ((hm[16 + l] & m) ? 0 : 4);
                    *out++ = dl * (float)v;
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

static void dequant_q4_K_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 144;
        uint16_t dh, mh; memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2);
        const float d    = strata_fp16_to_f32_c(dh);
        const float dmin = strata_fp16_to_f32_c(mh);
        const uint8_t* sc = p + 4;
        const uint8_t* q  = p + 16;
        float* out = y + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_c(is + 0, sc, &sc0, &m0);
            get_scale_min_k4_c(is + 1, sc, &sc1, &m1);
            const float d1 = d * (float)sc0, mn1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, mn2 = dmin * (float)m1;
            for (int l = 0; l < 32; ++l) *out++ = d1 * (float)(q[l] & 0x0Fu) - mn1;
            for (int l = 0; l < 32; ++l) *out++ = d2 * (float)(q[l] >> 4)    - mn2;
            q += 32;
            is += 2;
        }
    }
}

static void dequant_q5_K_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 176;
        uint16_t dh, mh; memcpy(&dh, p, 2); memcpy(&mh, p + 2, 2);
        const float d    = strata_fp16_to_f32_c(dh);
        const float dmin = strata_fp16_to_f32_c(mh);
        const uint8_t* sc = p + 4;
        const uint8_t* qh = p + 16;
        const uint8_t* ql = p + 48;
        float* out = y + i * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_c(is + 0, sc, &sc0, &m0);
            get_scale_min_k4_c(is + 1, sc, &sc1, &m1);
            const float d1 = d * (float)sc0, mn1 = dmin * (float)m0;
            const float d2 = d * (float)sc1, mn2 = dmin * (float)m1;
            for (int l = 0; l < 32; ++l) *out++ = d1 * (float)((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - mn1;
            for (int l = 0; l < 32; ++l) *out++ = d2 * (float)((ql[l] >> 4)    + ((qh[l] & u2) ? 16 : 0)) - mn2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static void dequant_q6_K_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 210;
        const uint8_t* ql = p;
        const uint8_t* qh = p + 128;
        const int8_t*  sc = (const int8_t*)(p + 192);
        uint16_t dh; memcpy(&dh, p + 208, 2);
        const float d = strata_fp16_to_f32_c(dh);
        float* out = y + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                out[l +  0] = d * (float)sc[is + 0] * (float)q1;
                out[l + 32] = d * (float)sc[is + 2] * (float)q2;
                out[l + 64] = d * (float)sc[is + 4] * (float)q3;
                out[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            out += 128;
            ql  += 64;
            qh  += 32;
            sc  += 8;
        }
    }
}

static void dequant_iq2_xxs_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 66;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        float* out = y + i * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux0, aux1;
            memcpy(&aux0, p + 2 + ib32 * 8, 4);
            memcpy(&aux1, p + 6 + ib32 * 8, 4);
            const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint64_t grid = iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
                const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
                for (int j = 0; j < 8; ++j) {
                    const float gv = (float)((grid >> (8 * j)) & 0xFFu);
                    out[j] = db * gv * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                out += 8;
            }
        }
    }
}

static void dequant_iq2_xs_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 74;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        float* out = y + i * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc = p[66 + ib32];
            const float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + (float)(sc >> 4))    * 0.25f;
            for (int l = 0; l < 4; ++l) {
                uint16_t q16;
                memcpy(&q16, p + 2 + (ib32 * 4 + l) * 2, 2);
                const float dl = (l < 2) ? db0 : db1;
                const uint64_t grid = iq2xs_grid[q16 & 511u];
                const uint8_t signs = ksigns_iq2xs[q16 >> 9];
                for (int j = 0; j < 8; ++j) {
                    const float gv = (float)((grid >> (8 * j)) & 0xFFu);
                    out[j] = dl * gv * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                out += 8;
            }
        }
    }
}

static void dequant_iq2_s_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 82;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const uint8_t* qs = p + 2;
        const uint8_t* signs_base = p + 34;
        const uint8_t* qh = p + 66;
        const uint8_t* sc = p + 74;
        float* out = y + i * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db0 = d * (0.5f + (float)(sc[ib32] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + (float)(sc[ib32] >> 4))    * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? db0 : db1;
                const uint32_t idx = (uint32_t)qs[ib32 * 4 + l] | (((uint32_t)(qh[ib32] >> (2 * l)) & 3u) << 8);
                const uint64_t grid = iq2s_grid[idx];
                const uint8_t sbyte = signs_base[ib32 * 4 + l];
                for (int j = 0; j < 8; ++j) {
                    const float gv = (float)((grid >> (8 * j)) & 0xFFu);
                    out[j] = dl * gv * ((sbyte & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                }
                out += 8;
            }
        }
    }
}

static void dequant_iq3_xxs_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 98;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const uint8_t* qs = p + 2;
        const uint8_t* sn = p + 66;
        float* out = y + i * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux; memcpy(&aux, sn + ib32 * 4, 4);
            const float db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
                const uint32_t g0 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
                const uint32_t g1 = iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    out[j + 0] = db * (float)((g0 >> (8 * j)) & 0xFFu) * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    out[j + 4] = db * (float)((g1 >> (8 * j)) & 0xFFu) * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                out += 8;
            }
        }
    }
}

static void dequant_iq3_s_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 110;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 66;
        const uint8_t* signs_base = p + 74;
        const uint8_t* sc = p + 106;
        float* out = y + i * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint8_t sc4 = (ib32 & 1) ? (sc[ib32 >> 1] >> 4) : (sc[ib32 >> 1] & 0x0Fu);
            const float db = d * (1.0f + 2.0f * (float)sc4);
            for (int l = 0; l < 4; ++l) {
                const uint32_t i0 = (uint32_t)qs[ib32 * 8 + 2 * l + 0] | (((uint32_t)(qh[ib32] >> (2 * l + 0)) & 1u) << 8);
                const uint32_t i1 = (uint32_t)qs[ib32 * 8 + 2 * l + 1] | (((uint32_t)(qh[ib32] >> (2 * l + 1)) & 1u) << 8);
                const uint32_t g0 = iq3s_grid[i0];
                const uint32_t g1 = iq3s_grid[i1];
                const uint8_t sbyte = signs_base[ib32 * 4 + l];
                for (int j = 0; j < 4; ++j) {
                    out[j + 0] = db * (float)((g0 >> (8 * j)) & 0xFFu) * ((sbyte & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    out[j + 4] = db * (float)((g1 >> (8 * j)) & 0xFFu) * ((sbyte & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                out += 8;
            }
        }
    }
}

static void dequant_iq1_s_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 50;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const uint8_t* qs = p + 2;
        const uint8_t* qh = p + 34;
        float* out = y + i * 256;
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t qhv; memcpy(&qhv, qh + ib * 2, 2);
            const float dl = d * (float)(2 * ((qhv >> 12) & 7u) + 1);
            const float delta = (qhv & 0x8000u) ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = (uint32_t)qs[ib * 4 + l] | (((uint32_t)(qhv >> (3 * l)) & 7u) << 8);
                const uint64_t gp = iq1s_grid[idx];
                for (int j = 0; j < 8; ++j) {
                    const int8_t qv = (int8_t)((gp >> (8 * j)) & 0xFFu);
                    out[j] = dl * ((float)qv + delta);
                }
                out += 8;
            }
        }
    }
}

static void dequant_iq1_m_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 56;
        const uint8_t* qs = p;
        const uint8_t* qh = p + 32;
        uint16_t sc[4]; memcpy(sc, p + 48, 8);
        const uint16_t scale_u16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                              ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
        const float d = strata_fp16_to_f32_c(scale_u16);
        float* out = y + i * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t sc_ib = (uint16_t)(sc[ib / 2] >> (6 * (ib & 1)));
            const float dl0 = d * (float)(2 * (sc_ib & 7u) + 1);
            const float dl1 = d * (float)(2 * ((sc_ib >> 3) & 7u) + 1);
            for (int l = 0; l < 4; ++l) {
                const int hf = l >> 1;
                const float dl = hf ? dl1 : dl0;
                const uint8_t qhb = qh[2 * ib + hf];
                const uint32_t idx = (uint32_t)qs[4 * ib + l] | (((uint32_t)qhb << ((l & 1) ? 4 : 8)) & 0x700u);
                const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
                const uint64_t gp = iq1s_grid[idx];
                for (int j = 0; j < 8; ++j) {
                    const int8_t qv = (int8_t)((gp >> (8 * j)) & 0xFFu);
                    out[j] = dl * ((float)qv + delta);
                }
                out += 8;
            }
        }
    }
}

static void dequant_iq4_nl_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 18;
        uint16_t dh; memcpy(&dh, p, 2);
        const float d = strata_fp16_to_f32_c(dh);
        float* yb = y + i * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = p[2 + j];
            yb[j]      = d * (float)kvalues_iq4nl[q & 0x0Fu];
            yb[j + 16] = d * (float)kvalues_iq4nl[q >> 4];
        }
    }
}

static void dequant_iq4_xs_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 136;
        uint16_t dh, sh; memcpy(&dh, p, 2); memcpy(&sh, p + 2, 2);
        const float d = strata_fp16_to_f32_c(dh);
        const uint8_t* sl = p + 4;
        const uint8_t* qs = p + 8;
        float* out = y + i * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (float)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                out[j +  0] = dl * (float)kvalues_iq4nl[qs[j] & 0x0Fu];
                out[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
            }
            out += 32;
            qs  += 16;
        }
    }
}

static void dequant_tq1_0_c(const uint8_t* src, float* y, int64_t nb) {
    // GGUF TQ1_0: 256 ternary trits packed base-3 in 48 bytes qs (5 trits/byte = 240) + 4 bytes qh (4 trits/byte = 16) + 2 bytes fp16 d = 54 bytes.
    static const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 54;
        const uint8_t* qs = p;
        const uint8_t* qh = p + 48;
        uint16_t dh; memcpy(&dh, p + 52, 2);
        const float d = strata_fp16_to_f32_c(dh);
        float* out = y + i * 256;
        for (int j = 0; j < 48 - (48 % 32); j += 32) {
            for (int n = 0; n < 5; ++n) {
                for (int m = 0; m < 32; ++m) {
                    uint8_t q = (uint8_t)(qs[j + m] * pow3[n]);
                    uint16_t xi = ((uint16_t)q * 3u) >> 8;
                    *out++ = (float)((int)xi - 1) * d;
                }
            }
        }
        for (int j = 32; j < 48; j += 16) {
            for (int n = 0; n < 5; ++n) {
                for (int m = 0; m < 16; ++m) {
                    uint8_t q = (uint8_t)(qs[j + m] * pow3[n]);
                    uint16_t xi = ((uint16_t)q * 3u) >> 8;
                    *out++ = (float)((int)xi - 1) * d;
                }
            }
        }
        for (int n = 0; n < 4; ++n) {
            for (int m = 0; m < 4; ++m) {
                uint8_t q = (uint8_t)(qh[m] * pow3[n]);
                uint16_t xi = ((uint16_t)q * 3u) >> 8;
                *out++ = (float)((int)xi - 1) * d;
            }
        }
    }
}

static void dequant_tq2_0_c(const uint8_t* src, float* y, int64_t nb) {
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* p = src + i * 66;
        const uint8_t* qs = p;
        uint16_t dh; memcpy(&dh, p + 64, 2);
        const float d = strata_fp16_to_f32_c(dh);
        float* out = y + i * 256;
        for (int j = 0; j < 64; j += 32) {
            for (int l = 0; l < 4; ++l) {
                for (int m = 0; m < 32; ++m) {
                    const int q = (int)((qs[j + m] >> (l * 2)) & 3u) - 1;
                    *out++ = (float)q * d;
                }
            }
        }
    }
}

int strata_cpu_dequant_row(int qtype, const void* src, float* dst, int64_t n) {
    int be = 0, bb = 0;
    if (n < 0 || !strata_cpu_quant_block_info(qtype, &be, &bb) || (n % be) != 0) return 0;
    const int64_t nb = n / be;
    const uint8_t* p = (const uint8_t*)src;
    switch (qtype) {
    case STRATA_QTYPE_F32:     memcpy(dst, src, (size_t)n * 4); return 1;
    case STRATA_QTYPE_F16: {
        const uint16_t* h = (const uint16_t*)src;
        for (int64_t i = 0; i < n; ++i) dst[i] = strata_fp16_to_f32_c(h[i]);
        return 1;
    }
    case STRATA_QTYPE_BF16: {
        const uint16_t* b = (const uint16_t*)src;
        for (int64_t i = 0; i < n; ++i) dst[i] = strata_bf16_to_f32_c(b[i]);
        return 1;
    }
    case STRATA_QTYPE_Q4_0:    dequant_q4_0_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q4_1:    dequant_q4_1_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q5_0:    dequant_q5_0_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q5_1:    dequant_q5_1_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q8_0:    dequant_q8_0_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q2_0:    dequant_q2_0_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_MXFP4:   dequant_mxfp4_c(p, dst, nb);   return 1;
    case STRATA_QTYPE_NVFP4:   dequant_nvfp4_c(p, dst, nb);   return 1;
    case STRATA_QTYPE_Q2_K:    dequant_q2_K_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q3_K:    dequant_q3_K_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q4_K:    dequant_q4_K_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q5_K:    dequant_q5_K_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_Q6_K:    dequant_q6_K_c(p, dst, nb);    return 1;
    case STRATA_QTYPE_IQ2_XXS: dequant_iq2_xxs_c(p, dst, nb); return 1;
    case STRATA_QTYPE_IQ2_XS:  dequant_iq2_xs_c(p, dst, nb);  return 1;
    case STRATA_QTYPE_IQ2_S:   dequant_iq2_s_c(p, dst, nb);   return 1;
    case STRATA_QTYPE_IQ3_XXS: dequant_iq3_xxs_c(p, dst, nb); return 1;
    case STRATA_QTYPE_IQ3_S:   dequant_iq3_s_c(p, dst, nb);   return 1;
    case STRATA_QTYPE_IQ1_S:   dequant_iq1_s_c(p, dst, nb);   return 1;
    case STRATA_QTYPE_IQ1_M:   dequant_iq1_m_c(p, dst, nb);   return 1;
    case STRATA_QTYPE_IQ4_NL:  dequant_iq4_nl_c(p, dst, nb);  return 1;
    case STRATA_QTYPE_IQ4_XS:  dequant_iq4_xs_c(p, dst, nb);  return 1;
    case STRATA_QTYPE_TQ1_0:   dequant_tq1_0_c(p, dst, nb);   return 1;
    case STRATA_QTYPE_TQ2_0:   dequant_tq2_0_c(p, dst, nb);   return 1;
    default: return 0;
    }
}

float strata_cpu_vec_dot_q(int qtype, const void* w_row, const float* x, int64_t n) {
    // Direct fused SIMD dispatch for the hottest formats.
    switch (qtype) {
    case STRATA_QTYPE_F32:  return strata_cpu_dot_f32((const float*)w_row, x, n);
    case STRATA_QTYPE_F16:  return strata_vec_dot_f16_dispatch(w_row, x, n);
    case STRATA_QTYPE_BF16: return strata_vec_dot_bf16_dispatch(w_row, x, n);
    case STRATA_QTYPE_Q8_0: return strata_vec_dot_q8_0_dispatch(w_row, x, n);
    case STRATA_QTYPE_Q4_0: return strata_vec_dot_q4_0_dispatch(w_row, x, n);
    default: break;
    }
    // L1-hot 256-float stack-tiled dequant + ISA-dispatched SIMD dot for all K-quants, I-quants (GSQ-RCO), FP4, ternary.
    int be = 0, bb = 0;
    if (!strata_cpu_quant_block_info(qtype, &be, &bb) || (n % be) != 0) return 0.0f;
    float tile[256];
    const int64_t tile_blocks = 256 / be;
    const int64_t tile_elems  = tile_blocks * be;
    const size_t  tile_bytes  = (size_t)tile_blocks * (size_t)bb;
    const uint8_t* p = (const uint8_t*)w_row;
    double sum = 0.0;
    int64_t pos = 0;
    while (pos < n) {
        const int64_t chunk = (n - pos >= tile_elems) ? tile_elems : (n - pos);
        const size_t  cbytes = (size_t)(chunk / be) * (size_t)bb;
        strata_cpu_dequant_row(qtype, p, tile, chunk);
        sum += (double)strata_cpu_dot_f32(tile, x + pos, chunk);
        p += (chunk == tile_elems) ? tile_bytes : cbytes;
        pos += chunk;
    }
    return (float)sum;
}
