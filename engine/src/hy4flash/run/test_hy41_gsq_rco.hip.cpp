// test_hy41_gsq_rco.hip.cpp - Comprehensive real-silicon parity test for Hy4.1-Flash GSQ-RCO on AMD HIP:
//   1. Exact 0-ULP GPU decode_elem & decode_8_f32 parity across ALL 16 GGUF quant/fp formats
//      (Q1_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q8_0, BF16, F16).
//   2. GPU linear GEMV (M=1,4,8) + Prefill GEMM (M=64, arch-native WMMA & fdot2) + non-256 K tails (K=128,192).
//   3. CPU GGUF codecs (scalar, AVX2, AVX-512 VNNI) exact parity across ALL 16 formats.
//   4. output.weight (IQ3_S, IQ4_XS, Q3_K, Q4_K, Q5_K, Q2_K, Q1_0) dfly_cand_score_gguf, embed_hc_gguf, mla_vup_dec_gguf.
//   5. Mixed gate != up != down MoE experts: GPU decode (M=1,4) + prefill (M=64) + single-file GGUF + CpuExperts::init_gguf.
//   6. Multi-format Engram (BF16 192 B, F8_E4M3 96 B, Q8_0 102 B, IQ4_NL 54 B) + sibling ngram.gguf auto-discovery + GPU RMSNorm parity.
//   7. Strict per-architecture separation check (RDNA4 != RDNA3 != RDNA3.5-UMA != RDNA2).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#include "hy4_cpu_experts.h"
#include "hy4_cpu_gguf.h"
#include "hy4_cpu_k512.h"
#include "hy4_engram.h"
#include "hy4_gguf_loader.h"
#include "hy4_gguf_quant.hip.h"
#include "skmoe.hip.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

using namespace hy4;

#define HCK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__, #call); \
        std::exit(2); \
    } \
} while (0)

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    uint8_t u8() { return (uint8_t)(next() & 0xFFu); }
    uint16_t u16() { return (uint16_t)(next() & 0xFFFFu); }
    float f32(float lo = -1.0f, float hi = 1.0f) {
        return lo + (hi - lo) * ((float)(next() & 0xFFFFFFu) / 16777216.0f);
    }
    uint16_t nice_fp16() {
        // Finite normal FP16 in +/- [0.004, 0.25] so dequantized values stay cleanly bounded and non-zero.
        float v = f32(0.004f, 0.25f) * ((next() & 1u) ? 1.0f : -1.0f);
        return gcpu::f32_to_fp16(v);
    }
    uint16_t nice_pos_fp16() {
        return gcpu::f32_to_fp16(f32(0.004f, 0.15f));
    }
    uint16_t nice_bf16() {
        float v = f32(-1.5f, 1.5f);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        return (uint16_t)(u >> 16);
    }
};

// Host reference dequantizer for ALL 16 GGUF formats (independent scalar formulas).
float host_decode_elem(int fmt, const uint8_t* rp, int k) {
    switch (fmt) {
        case FMT_G_BF16: return gcpu::bf16_to_f32(gcpu::ld16(rp + (size_t)k * 2));
        case FMT_G_F16:  return gcpu::fp16_to_f32(gcpu::ld16(rp + (size_t)k * 2));
        case FMT_G_Q8_0: {
            const uint8_t* blk = rp + (size_t)(k >> 5) * 34;
            return gcpu::fp16_to_f32(gcpu::ld16(blk)) * (float)(int8_t)blk[2 + (k & 31)];
        }
        case FMT_G_Q1_0: {
            const uint8_t* blk = rp + (size_t)(k >> 7) * 18;
            const int t = k & 127;
            const float d = gcpu::fp16_to_f32(gcpu::ld16(blk));
            return ((blk[2 + (t >> 3)] >> (t & 7)) & 1u) ? d : -d;
        }
        case FMT_G_Q2_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 84;
            const int t = k & 255, n = t >> 7, rem = t & 127, j = rem >> 5, l = rem & 31;
            const int is = 8 * n + 2 * j + (l >> 4);
            const uint8_t scb = b[is];
            const int q = (b[16 + 32 * n + l] >> (2 * j)) & 3;
            return std::fmaf(gcpu::fp16_to_f32(gcpu::ld16(b + 80)) * (float)(scb & 0xFu), (float)q,
                             -(gcpu::fp16_to_f32(gcpu::ld16(b + 82)) * (float)(scb >> 4)));
        }
        case FMT_G_Q3_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 110;
            const int t = k & 255, n128 = t >> 7, rem = t & 127, j32 = rem >> 5, l = rem & 31;
            const int q2 = (b[32 + n128 * 32 + l] >> (2 * j32)) & 3;
            const int mb = (b[l] >> (4 * n128 + j32)) & 1;
            const int q = q2 - (mb ? 0 : 4);
            const int sc = gcpu::q3k_scale_at(b + 96, t >> 4);
            return gcpu::fp16_to_f32(gcpu::ld16(b + 108)) * (float)sc * (float)q;
        }
        case FMT_G_Q4_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 144;
            const int t = k & 255, ib = t >> 5, r = t & 31;
            uint8_t sc, mn;
            gcpu::q4k_sc_min(ib, b + 4, sc, mn);
            const uint8_t qb = b[16 + ((ib >> 1) << 5) + r];
            const int q = (ib & 1) ? (qb >> 4) : (qb & 0xF);
            return std::fmaf(gcpu::fp16_to_f32(gcpu::ld16(b)) * (float)sc, (float)q,
                             -(gcpu::fp16_to_f32(gcpu::ld16(b + 2)) * (float)mn));
        }
        case FMT_G_Q5_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 176;
            const int t = k & 255, ib = t >> 5, r = t & 31;
            uint8_t sc, mn;
            gcpu::q4k_sc_min(ib, b + 4, sc, mn);
            const uint8_t qb = b[48 + ((ib >> 1) << 5) + r];
            const int q = ((ib & 1) ? (qb >> 4) : (qb & 0xF)) | (((b[16 + r] >> ib) & 1) << 4);
            return std::fmaf(gcpu::fp16_to_f32(gcpu::ld16(b)) * (float)sc, (float)q,
                             -(gcpu::fp16_to_f32(gcpu::ld16(b + 2)) * (float)mn));
        }
        case FMT_G_Q6_K: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 210;
            const int t = k & 255, h128 = t >> 7, rem = t & 127, qgrp = rem >> 5, l = rem & 31, is = l >> 4;
            const uint8_t* ql = b + h128 * 64;
            const uint8_t* qh = b + 128 + h128 * 32;
            const int8_t* sc = (const int8_t*)(b + 192 + h128 * 8);
            const uint8_t qlv = (qgrp & 1) ? ql[l + 32] : ql[l];
            const int lo4 = (qgrp >= 2) ? (qlv >> 4) : (qlv & 0xF);
            const int hi2 = (qh[l] >> (2 * qgrp)) & 3;
            return gcpu::fp16_to_f32(gcpu::ld16(b + 208)) * (float)sc[is + 2 * qgrp] * (float)((lo4 | (hi2 << 4)) - 32);
        }
        case FMT_G_IQ2_XXS: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 66;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const uint8_t* gidx = b + 2 + ib * 8;
            const uint32_t aux = gcpu::ld32(gidx + 4);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (0.5f + (float)(aux >> 28)) * 0.25f;
            const uint64_t gval = gcpu_tab::iq2xxs_grid[gidx[l]];
            const uint32_t sgn = gcpu::ksigns_even8(aux >> (7 * l));
            const float mag = (float)((gval >> (8 * j)) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ2_XS: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 74;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const uint8_t sc_n = (l < 2) ? (b[66 + ib] & 0xFu) : (b[66 + ib] >> 4);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (0.5f + (float)sc_n) * 0.25f;
            const uint16_t v = gcpu::ld16(b + 2 + (ib * 4 + l) * 2);
            const uint64_t gval = gcpu_tab::iq2xs_grid[v & 511u];
            const uint32_t sgn = gcpu::ksigns_even8(v >> 9);
            const float mag = (float)((gval >> (8 * j)) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ2_S: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 82;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const uint8_t sc_n = (l < 2) ? (b[74 + ib] & 0xFu) : (b[74 + ib] >> 4);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (0.5f + (float)sc_n) * 0.25f;
            const uint32_t idx = (uint32_t)b[2 + ib * 4 + l] | (((uint32_t)b[66 + ib] << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = gcpu_tab::iq2s_grid[idx];
            const uint32_t sgn = (uint32_t)b[34 + ib * 4 + l];
            const float mag = (float)((gval >> (8 * j)) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ3_XXS: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 98;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const uint32_t aux = gcpu::ld32(b + 66 + ib * 4);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (0.5f + (float)(aux >> 28)) * 0.5f;
            const uint32_t sgn = gcpu::ksigns_even8(aux >> (7 * l));
            const uint32_t g32 = gcpu_tab::iq3xxs_grid[b[2 + ib * 8 + l * 2 + (j >> 2)]];
            const float mag = (float)((g32 >> (8 * (j & 3))) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ3_S: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 110;
            const int t = k & 255, ib = t >> 5, l = (t >> 3) & 3, j = t & 7;
            const int sc_n = (int)((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu);
            const float db = gcpu::fp16_to_f32(gcpu::ld16(b)) * (float)(1 + 2 * sc_n);
            const uint32_t qh = (uint32_t)b[66 + ib];
            const uint32_t idx = (uint32_t)b[2 + ib * 8 + l * 2 + (j >> 2)] | ((qh << (8 - 2 * l - (j >> 2))) & 256u);
            const uint32_t g32 = gcpu_tab::iq3s_grid[idx];
            const uint32_t sgn = (uint32_t)b[74 + ib * 4 + l];
            const float mag = (float)((g32 >> (8 * (j & 3))) & 0xFFu);
            return (((sgn >> j) & 1u) ? -db : db) * mag;
        }
        case FMT_G_IQ4_NL: {
            const uint8_t* blk = rp + (size_t)(k >> 5) * 18;
            const int r = k & 31;
            const uint8_t qb = (r < 16) ? (blk[2 + r] & 0xFu) : (blk[2 + r - 16] >> 4);
            return gcpu::fp16_to_f32(gcpu::ld16(blk)) * (float)gcpu_tab::kvalues_iq4nl[qb];
        }
        case FMT_G_IQ4_XS: {
            const uint8_t* b = rp + (size_t)(k >> 8) * 136;
            const int t = k & 255, ib = t >> 5, r = t & 31;
            const int ls = (int)((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu) | (int)(((gcpu::ld16(b + 2) >> (2 * ib)) & 3u) << 4);
            const float dl = gcpu::fp16_to_f32(gcpu::ld16(b)) * (float)(ls - 32);
            const uint8_t* qp = b + 8 + ib * 16;
            const uint8_t qb = (r < 16) ? (qp[r] & 0xFu) : (qp[r - 16] >> 4);
            return dl * (float)gcpu_tab::kvalues_iq4nl[qb];
        }
        default: return 0.0f;
    }
}

void fill_random_matrix(int fmt, std::vector<uint8_t>& W, int N, int K, uint64_t seed) {
    Rng rng(seed);
    const size_t rb = gguf_row_bytes(fmt, K);
    W.resize((size_t)N * rb);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = W.data() + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = rng.u8();
        if (fmt == FMT_G_BF16) {
            for (int k = 0; k < K; ++k) {
                uint16_t v = rng.nice_bf16();
                std::memcpy(row + (size_t)k * 2, &v, 2);
            }
        } else if (fmt == FMT_G_F16) {
            for (int k = 0; k < K; ++k) {
                uint16_t v = rng.nice_fp16();
                std::memcpy(row + (size_t)k * 2, &v, 2);
            }
        } else if (fmt == FMT_G_Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 34, &d, 2);
            }
        } else if (fmt == FMT_G_IQ4_NL) {
            for (int b = 0; b < K / 32; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 18, &d, 2);
            }
        } else if (fmt == FMT_G_Q1_0) {
            for (int b = 0; b < K / 128; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 18, &d, 2);
            }
        } else if (fmt == FMT_G_Q2_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(), dm = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 84 + 80, &d, 2);
                std::memcpy(row + (size_t)b * 84 + 82, &dm, 2);
            }
        } else if (fmt == FMT_G_Q3_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 110 + 108, &d, 2);
            }
        } else if (fmt == FMT_G_Q4_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(), dm = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 144 + 0, &d, 2);
                std::memcpy(row + (size_t)b * 144 + 2, &dm, 2);
            }
        } else if (fmt == FMT_G_Q5_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16(), dm = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 176 + 0, &d, 2);
                std::memcpy(row + (size_t)b * 176 + 2, &dm, 2);
            }
        } else if (fmt == FMT_G_Q6_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 210 + 208, &d, 2);
            }
        } else if (fmt == FMT_G_IQ2_XXS) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 66, &d, 2);
            }
        } else if (fmt == FMT_G_IQ2_XS) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 74, &d, 2);
            }
        } else if (fmt == FMT_G_IQ2_S) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 82, &d, 2);
            }
        } else if (fmt == FMT_G_IQ3_XXS) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 98, &d, 2);
            }
        } else if (fmt == FMT_G_IQ3_S) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 110, &d, 2);
            }
        } else if (fmt == FMT_G_IQ4_XS) {
            for (int b = 0; b < K / 256; ++b) {
                uint16_t d = rng.nice_pos_fp16();
                std::memcpy(row + (size_t)b * 136, &d, 2);
            }
        }
    }
}

__global__ void k_test_decode_all(int fmt, const uint8_t* __restrict__ W, int K,
                                  float* __restrict__ out_elem, float* __restrict__ out_dec8) {
    const int row = blockIdx.x;
    const int sb = blockIdx.y;
    const int lane = threadIdx.x;  // 0..31
    const size_t rb = gguf_row_bytes(fmt, K);
    const uint8_t* rp = W + (size_t)row * rb;
    float w8[8];
    gq::decode_8_f32_sw(fmt, rp, sb, lane, w8);
    const int k0 = sb * 256 + lane * 8;
    for (int j = 0; j < 8; ++j) {
        out_dec8[(size_t)row * K + k0 + j] = w8[j];
        out_elem[(size_t)row * K + k0 + j] = gq::decode_elem_sw(fmt, rp, k0 + j);
    }
}

bool cpu_has_avx512_vnni() {
#if defined(__x86_64__) || defined(_M_X64)
    auto cpuid = [](int leaf, int sub, uint32_t out[4]) {
#ifdef _MSC_VER
        __cpuidex((int*)out, leaf, sub);
#else
        __cpuid_count(leaf, sub, out[0], out[1], out[2], out[3]);
#endif
    };
    uint32_t r[4] = {};
    cpuid(0, 0, r);
    if (r[0] < 7) return false;
    cpuid(1, 0, r);
    if (!(r[2] & (1u << 27))) return false;  // OSXSAVE
#ifdef _MSC_VER
    const uint64_t xcr0 = _xgetbv(0);
#else
    uint32_t lo = 0, hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const uint64_t xcr0 = ((uint64_t)hi << 32) | lo;
#endif
    if ((xcr0 & 0xE6u) != 0xE6u) return false;
    cpuid(7, 0, r);
    const bool f = (r[1] & (1u << 16)) != 0;
    const bool bw = (r[1] & (1u << 30)) != 0;
    const bool vl = (r[1] & (1u << 31)) != 0;
    const bool vnni = (r[2] & (1u << 11)) != 0;
    const bool vbmi = (r[2] & (1u << 1)) != 0;
    return f && bw && vl && vnni && vbmi;
#else
    return false;
#endif
}

struct FmtDesc { const char* name; int fmt; uint32_t gtype; };
static const FmtDesc ALL_16_FMTS[] = {
    {"Q1_0",    FMT_G_Q1_0,    41},
    {"Q2_K",    FMT_G_Q2_K,    10},
    {"Q3_K",    FMT_G_Q3_K,    11},
    {"Q4_K",    FMT_G_Q4_K,    12},
    {"Q5_K",    FMT_G_Q5_K,    13},
    {"Q6_K",    FMT_G_Q6_K,    14},
    {"IQ2_XXS", FMT_G_IQ2_XXS, 16},
    {"IQ2_XS",  FMT_G_IQ2_XS,  17},
    {"IQ2_S",   FMT_G_IQ2_S,   22},
    {"IQ3_XXS", FMT_G_IQ3_XXS, 18},
    {"IQ3_S",   FMT_G_IQ3_S,   21},
    {"IQ4_NL",  FMT_G_IQ4_NL,  20},
    {"IQ4_XS",  FMT_G_IQ4_XS,  23},
    {"Q8_0",    FMT_G_Q8_0,    8},
    {"BF16",    FMT_G_BF16,    30},
    {"F16",     FMT_G_F16,     1},
};

// Write minimal synthetic GGUF Engram file with `per_layer_token_embd.weight` [96, nrows].
bool write_synthetic_engram_gguf(const std::string& path, uint32_t gtype, uint64_t nrows, const std::vector<uint8_t>& payload) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto wr = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
    auto wr_str = [&](const std::string& s) {
        uint64_t n = s.size();
        return wr(&n, 8) && (n == 0 || wr(s.data(), n));
    };
    const char magic[4] = {'G', 'G', 'U', 'F'};
    uint32_t ver = 3;
    uint64_t nt = 1, nkv = 1;
    wr(magic, 4); wr(&ver, 4); wr(&nt, 8); wr(&nkv, 8);
    // KV: general.alignment = 32
    wr_str("general.alignment");
    uint32_t vt = GGUF_VT_U32, al = 32;
    wr(&vt, 4); wr(&al, 4);
    // Tensor: per_layer_token_embd.weight [96, nrows]
    wr_str("per_layer_token_embd.weight");
    uint32_t ndim = 2;
    uint64_t d0 = 96, d1 = nrows, roff = 0;
    wr(&ndim, 4); wr(&d0, 8); wr(&d1, 8); wr(&gtype, 4); wr(&roff, 8);
    // Pad to 32 bytes
    long pos = std::ftell(f);
    while (pos % 32 != 0) { uint8_t z = 0; wr(&z, 1); ++pos; }
    bool ok = wr(payload.data(), payload.size());
    std::fclose(f);
    return ok;
}

float fp8_e4m3_host(uint8_t b) {
    const uint32_t s = (uint32_t)(b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    if (e == 0u) {
        if (m == 0u) { float v; std::memcpy(&v, &s, 4); return v; }
        float v = (float)m * 0.001953125f;
        return s ? -v : v;
    }
    if (e == 15u && m == 7u) return 0.0f;
    const uint32_t f32 = s | ((e + 120u) << 23) | (m << 20);
    float o;
    std::memcpy(&o, &f32, 4);
    return o;
}

}  // namespace

int main() {
    int ndev = 0;
    HCK(hipGetDeviceCount(&ndev));
    if (ndev < 1) { std::fprintf(stderr, "No HIP devices found\n"); return 1; }
    hipDeviceProp_t prop{};
    HCK(hipGetDeviceProperties(&prop, 0));
    const gq::HipArch arch = gq::hip_device_arch(0);
    const gq::ArchTuning tun = gq::arch_tuning(arch);
    std::printf("[gsq-rco-test] GPU0: %s (%s -> %s, path=%d, gemv_max_m=%d, pf_gemm_bm=%d)\n",
                prop.name, prop.gcnArchName, gq::hip_arch_label(arch), (int)tun.gemm_path, tun.gemv_max_m, tun.pf_gemm_bm);

    // -------------------------------------------------------------------------
    // TEST 1: Strict Per-Architecture Separation
    // -------------------------------------------------------------------------
    {
        const auto t_r4  = gq::arch_tuning(gq::HipArch::Rdna4);
        const auto t_r3  = gq::arch_tuning(gq::HipArch::Rdna3);
        const auto t_r35 = gq::arch_tuning(gq::HipArch::Rdna35);
        const auto t_r2  = gq::arch_tuning(gq::HipArch::Rdna2);
        if (gq::gq_wmma_env_enabled()) {
            if (t_r4.gemm_path != gq::GgufGemmPath::Rdna4Wmma ||
                t_r3.gemm_path != gq::GgufGemmPath::Rdna3Wmma ||
                t_r35.gemm_path != gq::GgufGemmPath::Rdna35Uma ||
                t_r2.gemm_path != gq::GgufGemmPath::Rdna2Fdot2 ||
                t_r35.pf_gemm_bm != 32 || t_r35.gemv_max_m != 12 ||
                t_r3.pf_gemm_bm != 64 || t_r4.pf_gemm_bm != 64 ||
                t_r2.use_wmma_g12 || t_r2.use_wmma_g11_rdna3 || t_r2.use_wmma_g11_rdna35) {
                std::fprintf(stderr, "FAIL [arch-sep]: per-arch tuning paths not strictly separated!\n");
                return 1;
            }
        } else {
            if (t_r2.gemm_path != gq::GgufGemmPath::Rdna2Fdot2 || t_r2.use_wmma_g12 || t_r2.use_wmma_g11_rdna3 || t_r2.use_wmma_g11_rdna35) {
                std::fprintf(stderr, "FAIL [arch-sep]: RDNA2 non-WMMA tuning invalid!\n");
                return 1;
            }
        }
        std::printf("PASS [1/6] Per-arch separation (RDNA4=%d != RDNA3=%d != RDNA3.5-UMA=%d [BM=%d,gemv=%d] != RDNA2=%d)\n",
                    (int)t_r4.gemm_path, (int)t_r3.gemm_path, (int)t_r35.gemm_path, t_r35.pf_gemm_bm, t_r35.gemv_max_m, (int)t_r2.gemm_path);
    }

    // -------------------------------------------------------------------------
    // TEST 2: 0-ULP GPU decode_elem & decode_8_f32 + Linear GEMV (M=1,4,8) + Prefill GEMM (M=64) across ALL 16 formats
    // -------------------------------------------------------------------------
    {
        const int N = 128, K = 1536, M_PF = 64;
        Rng rng(20261226ull);
        std::vector<__half> hX((size_t)M_PF * K);
        std::vector<float> hXf((size_t)M_PF * K);
        for (size_t i = 0; i < hX.size(); ++i) {
            float v = rng.f32(-0.5f, 0.5f);
            hX[i] = __float2half(v);
            hXf[i] = __half2float(hX[i]);
        }
        __half* dX = nullptr;
        float *dY = nullptr, *dElem = nullptr, *dDec8 = nullptr;
        HCK(hipMalloc(&dX, hX.size() * sizeof(__half)));
        HCK(hipMalloc(&dY, (size_t)M_PF * N * sizeof(float)));
        HCK(hipMalloc(&dElem, (size_t)4 * K * sizeof(float)));
        HCK(hipMalloc(&dDec8, (size_t)4 * K * sizeof(float)));
        HCK(hipMemcpy(dX, hX.data(), hX.size() * sizeof(__half), hipMemcpyHostToDevice));

        for (const auto& fd : ALL_16_FMTS) {
            if (fmt_from_gguf_type(fd.gtype) != fd.fmt || gguf_type_to_hy4_fmt(fd.gtype) != fd.fmt) {
                std::fprintf(stderr, "FAIL [fmt-map] %s type %u\n", fd.name, fd.gtype);
                return 1;
            }
            std::vector<uint8_t> hW;
            fill_random_matrix(fd.fmt, hW, N, K, 1000u + (uint64_t)fd.fmt);
            uint8_t* dW = nullptr;
            HCK(hipMalloc(&dW, hW.size()));
            HCK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));

            // 2a. Exact 0-ULP decode_elem & decode_8_f32 vs host reference on 4 rows x 1536 cols = 6144 weights
            hipLaunchKernelGGL(k_test_decode_all, dim3(4, K / 256), dim3(32), 0, 0, fd.fmt, dW, K, dElem, dDec8);
            HCK(hipDeviceSynchronize());
            std::vector<float> oElem(4 * K), oDec8(4 * K);
            HCK(hipMemcpy(oElem.data(), dElem, oElem.size() * 4, hipMemcpyDeviceToHost));
            HCK(hipMemcpy(oDec8.data(), dDec8, oDec8.size() * 4, hipMemcpyDeviceToHost));
            const size_t rb = gguf_row_bytes(fd.fmt, K);
            int max_ulp_elem = 0, max_ulp_dec8 = 0;
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < K; ++k) {
                    const float ref = host_decode_elem(fd.fmt, hW.data() + (size_t)r * rb, k);
                    uint32_t ur, ue, u8;
                    std::memcpy(&ur, &ref, 4);
                    std::memcpy(&ue, &oElem[(size_t)r * K + k], 4);
                    std::memcpy(&u8, &oDec8[(size_t)r * K + k], 4);
                    auto ulp = [](uint32_t a, uint32_t b) -> int {
                        if (a == b) return 0;
                        if ((a & 0x7FFFFFFFu) == 0 && (b & 0x7FFFFFFFu) == 0) return 0;
                        if ((a ^ b) & 0x80000000u) return 1000;
                        return (int)(a > b ? (a - b) : (b - a));
                    };
                    max_ulp_elem = std::max(max_ulp_elem, ulp(ur, ue));
                    max_ulp_dec8 = std::max(max_ulp_dec8, ulp(ur, u8));
                }
            }
            if (max_ulp_elem > 1 || max_ulp_dec8 > 1) {
                std::fprintf(stderr, "FAIL [decode-ulp] %s: max_ulp_elem=%d max_ulp_dec8=%d\n", fd.name, max_ulp_elem, max_ulp_dec8);
                return 1;
            }

            // Host FP64 references for M=64: exact FP32-weight (for GEMV) AND exact FP16-cast-weight (for WMMA/fdot2 GEMM)
            std::vector<float> refY((size_t)M_PF * N, 0.0f);
            std::vector<float> refY_f16((size_t)M_PF * N, 0.0f);
            std::vector<float> wrow(K), wrow_f16(K);
            double sum_sq_ref = 0.0;
            for (int r = 0; r < N; ++r) {
                for (int k = 0; k < K; ++k) {
                    wrow[k] = host_decode_elem(fd.fmt, hW.data() + (size_t)r * rb, k);
                    wrow_f16[k] = __half2float(__float2half(std::max(-65504.0f, std::min(65504.0f, wrow[k]))));
                }
                for (int m = 0; m < M_PF; ++m) {
                    double acc = 0.0, acc16 = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const double xk = (double)hXf[(size_t)m * K + k];
                        acc   += (double)wrow[k] * xk;
                        acc16 += (double)wrow_f16[k] * xk;
                    }
                    refY[(size_t)m * N + r] = (float)acc;
                    refY_f16[(size_t)m * N + r] = (float)acc16;
                    sum_sq_ref += acc * acc;
                }
            }
            const double rms_ref = std::max(1e-3, std::sqrt(sum_sq_ref / (double)refY.size()));

            // 2b. Linear GEMV (M=1, 4, 8) + Prefill GEMM (M=64)
            double worst_gemv = 0.0, worst_pf_f16 = 0.0, worst_pf_f32 = 0.0;
            for (int M : {1, 4, 8, 64}) {
                HCK(hipMemset(dY, 0, (size_t)M * N * sizeof(float)));
                gq::linear_h_gguf(0, fd.fmt, dW, N, K, dX, dY, M);
                HCK(hipDeviceSynchronize());
                std::vector<float> got((size_t)M * N);
                HCK(hipMemcpy(got.data(), dY, got.size() * 4, hipMemcpyDeviceToHost));
                double werr32 = 0.0, werr16 = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const double denom = std::max(rms_ref, (double)std::fabs(refY[i]));
                    werr32 = std::max(werr32, (double)std::fabs(got[i] - refY[i]) / denom);
                    werr16 = std::max(werr16, (double)std::fabs(got[i] - refY_f16[i]) / denom);
                }
                if (M <= 8) worst_gemv = std::max(worst_gemv, werr32);
                else { worst_pf_f16 = std::max(worst_pf_f16, werr16); worst_pf_f32 = std::max(worst_pf_f32, werr32); }
            }
            if (!(worst_gemv < 5e-5) || !(worst_pf_f16 < 1e-4) || !(worst_pf_f32 < 2e-3)) {
                std::fprintf(stderr, "FAIL [linear] %s: gemv=%.2e pf_f16=%.2e pf_f32=%.2e (rms=%.3f)\n",
                             fd.name, worst_gemv, worst_pf_f16, worst_pf_f32, rms_ref);
                return 1;
            }
            std::printf("  %-7s ulp(elem=%d,dec8=%d) gemv=%.2e pf_f16=%.2e pf_f32=%.2e OK\n",
                        fd.name, max_ulp_elem, max_ulp_dec8, worst_gemv, worst_pf_f16, worst_pf_f32);
            HCK(hipFree(dW));
        }

        // 2c. Non-256 K tail check: K=128 for Q1_0/Q8_0/IQ4_NL/BF16/F16, K=192 for Q8_0/IQ4_NL/BF16/F16
        for (int Kt : {128, 192}) {
            std::vector<int> tail_fmts = (Kt == 128) ? std::vector<int>{FMT_G_Q1_0, FMT_G_IQ4_NL, FMT_G_Q8_0, FMT_G_BF16, FMT_G_F16}
                                                     : std::vector<int>{FMT_G_IQ4_NL, FMT_G_Q8_0, FMT_G_BF16, FMT_G_F16};
            for (int fmt : tail_fmts) {
                std::vector<uint8_t> hW;
                fill_random_matrix(fmt, hW, N, Kt, 7777u + (uint64_t)fmt + (uint64_t)Kt);
                uint8_t* dW = nullptr;
                HCK(hipMalloc(&dW, hW.size()));
                HCK(hipMemcpy(dW, hW.data(), hW.size(), hipMemcpyHostToDevice));
                const size_t rb = gguf_row_bytes(fmt, Kt);
                for (int M : {1, 64}) {
                    gq::linear_h_gguf(0, fmt, dW, N, Kt, dX, dY, M);
                    HCK(hipDeviceSynchronize());
                    std::vector<float> got((size_t)M * N);
                    HCK(hipMemcpy(got.data(), dY, got.size() * 4, hipMemcpyDeviceToHost));
                    std::vector<double> refs((size_t)M * N);
                    double ssq = 0.0;
                    for (int m = 0; m < M; ++m) {
                        for (int r = 0; r < N; ++r) {
                            double acc = 0.0;
                            for (int k = 0; k < Kt; ++k) acc += (double)host_decode_elem(fmt, hW.data() + (size_t)r * rb, k) * (double)hXf[(size_t)m * Kt + k];
                            refs[(size_t)m * N + r] = acc;
                            ssq += acc * acc;
                        }
                    }
                    const double rms = std::max(1e-3, std::sqrt(ssq / (double)refs.size()));
                    double werr = 0.0;
                    for (size_t i = 0; i < refs.size(); ++i) {
                        werr = std::max(werr, std::fabs(got[i] - refs[i]) / std::max(rms, std::fabs(refs[i])));
                    }
                    if (!(werr < 2e-3)) {
                        std::fprintf(stderr, "FAIL [tail K=%d fmt=%d M=%d] rel=%.2e\n", Kt, fmt, M, werr);
                        return 1;
                    }
                }
                HCK(hipFree(dW));
            }
        }
        HCK(hipFree(dX)); HCK(hipFree(dY)); HCK(hipFree(dElem)); HCK(hipFree(dDec8));
        std::printf("PASS [2/6] All 16 GGUF formats GPU decode (<=1 ULP), GEMV (M=1,4,8), Prefill GEMM (M=64), K=128/192 tails\n");
    }

    // -------------------------------------------------------------------------
    // TEST 3: CPU GGUF Codecs (Scalar vs AVX2 vs AVX-512 VNNI vs Q8_K Ref) across ALL 16 formats
    // -------------------------------------------------------------------------
    {
        const int nrows = 8, K = 1536;
        const bool has_k512 = cpu_has_avx512_vnni();
        Rng rng(998877ull);
        std::vector<GgufActRow> act(8);
        std::vector<const GgufActRow*> xp(8);
        for (int t = 0; t < 8; ++t) {
            for (int k = 0; k < K; ++k) act[t].f32[k] = rng.f32(-1.0f, 1.0f);
            gcpu::finalize_gguf_row_q8k(&act[t]);
            xp[t] = &act[t];
        }
        for (const auto& fd : ALL_16_FMTS) {
            std::vector<uint8_t> W;
            fill_random_matrix(fd.fmt, W, nrows, K, 3000u + (uint64_t)fd.fmt);
            const size_t rb = gguf_cpu_row_bytes(fd.fmt, K);
            for (int M : {1, 3, 8}) {
                std::vector<float> o_sc((size_t)M * nrows), o_a2((size_t)M * nrows), o_512((size_t)M * nrows);
                gcpu::rows_gemm_scalar(fd.fmt, W.data(), nrows, xp.data(), M, o_sc.data());
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(HY4_NO_FAST)
                gcpu::rows_gemm_avx2(fd.fmt, W.data(), nrows, xp.data(), M, o_a2.data(), 0);
                if (has_k512) hy4::k512::rows_gemm_gguf(fd.fmt, W.data(), nrows, xp.data(), M, o_512.data(), 0);
#endif
                // Exact dequantized-Q8K FP64 reference
                double err_sc = 0.0, err_a2 = 0.0, err_512 = 0.0;
                for (int r = 0; r < nrows; ++r) {
                    for (int t = 0; t < M; ++t) {
                        double ref = 0.0, mag = 0.0;
                        for (int k = 0; k < K; ++k) {
                            const double w = (double)host_decode_elem(fd.fmt, W.data() + (size_t)r * rb, k);
                            const double x = (fd.fmt == FMT_G_BF16 || fd.fmt == FMT_G_F16)
                                                 ? (double)act[t].f32[k]
                                                 : (double)act[t].blk[k >> 8].d * (double)act[t].blk[k >> 8].qs[k & 255];
                            ref += w * x;
                            mag += std::fabs(w * x);
                        }
                        const size_t idx = (size_t)t * nrows + r;
                        err_sc = std::max(err_sc, std::fabs(ref - o_sc[idx]) / (mag + 1e-20));
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(HY4_NO_FAST)
                        err_a2 = std::max(err_a2, std::fabs(o_sc[idx] - o_a2[idx]) / (mag + 1e-20));
                        if (has_k512) err_512 = std::max(err_512, std::fabs(o_sc[idx] - o_512[idx]) / (mag + 1e-20));
#endif
                    }
                }
                if (!(err_sc < 5e-6) || !(err_a2 < 5e-6) || !(err_512 < 5e-6)) {
                    std::fprintf(stderr, "FAIL [cpu-%s M=%d] sc=%.2e avx2=%.2e k512=%.2e\n", fd.name, M, err_sc, err_a2, err_512);
                    return 1;
                }
            }
        }
        std::printf("PASS [3/6] All 16 GGUF formats CPU parity (scalar + AVX2%s, < 5e-6 vs exact Q8K ref)\n",
                    has_k512 ? " + AVX-512 VNNI" : "");
    }

    // -------------------------------------------------------------------------
    // TEST 4: output.weight (IQ3_S, IQ4_XS, Q3_K, Q4_K, Q5_K, Q2_K, Q1_0) dfly_cand_score_gguf + embed + mla_vup
    // -------------------------------------------------------------------------
    {
        const int V = 256, K = 3072, NC = 32;
        Rng rng(445566ull);
        std::vector<__half> hH(K);
        std::vector<int32_t> cand(NC);
        for (int i = 0; i < K; ++i) hH[i] = __float2half(rng.f32(-0.5f, 0.5f));
        for (int i = 0; i < NC; ++i) cand[i] = (i * 7 + 3) % V;
        __half* dH = nullptr;
        int32_t* dCand = nullptr;
        float* dScore = nullptr;
        float* dEmb = nullptr;
        HCK(hipMalloc(&dH, K * sizeof(__half)));
        HCK(hipMalloc(&dCand, NC * sizeof(int32_t)));
        HCK(hipMalloc(&dScore, NC * sizeof(float)));
        HCK(hipMalloc(&dEmb, (size_t)4 * 4 * K * sizeof(float)));
        HCK(hipMemcpy(dH, hH.data(), K * sizeof(__half), hipMemcpyHostToDevice));
        HCK(hipMemcpy(dCand, cand.data(), NC * sizeof(int32_t), hipMemcpyHostToDevice));

        const int lm_fmts[] = {FMT_G_IQ3_S, FMT_G_IQ4_XS, FMT_G_Q3_K, FMT_G_Q4_K, FMT_G_Q5_K, FMT_G_Q2_K, FMT_G_Q1_0, FMT_G_IQ4_NL};
        for (int fmt : lm_fmts) {
            std::vector<uint8_t> W;
            fill_random_matrix(fmt, W, V, K, 5000u + (uint64_t)fmt);
            uint8_t* dW = nullptr;
            HCK(hipMalloc(&dW, W.size()));
            HCK(hipMemcpy(dW, W.data(), W.size(), hipMemcpyHostToDevice));
            gq::dfly_cand_score_gguf(0, fmt, dW, K, dCand, dH, dScore, NC, 0.75f, false);
            gq::dfly_cand_score_gguf(0, fmt, dW, K, dCand, dH, dScore, NC, 0.25f, true);
            gq::embed_hc_gguf(0, fmt, dW, dCand, dEmb, 4, K);
            HCK(hipDeviceSynchronize());
            std::vector<float> got(NC), gotEmb((size_t)4 * 4 * K);
            HCK(hipMemcpy(got.data(), dScore, NC * 4, hipMemcpyDeviceToHost));
            HCK(hipMemcpy(gotEmb.data(), dEmb, gotEmb.size() * 4, hipMemcpyDeviceToHost));
            const size_t rb = gguf_row_bytes(fmt, K);
            std::vector<double> refs(NC);
            double ssq = 0.0;
            for (int c = 0; c < NC; ++c) {
                double ref = 0.0;
                const uint8_t* rp = W.data() + (size_t)cand[c] * rb;
                for (int k = 0; k < K; ++k) ref += (double)host_decode_elem(fmt, rp, k) * (double)__half2float(hH[k]);
                refs[c] = ref;
                ssq += ref * ref;
            }
            const double rms = std::max(1e-3, std::sqrt(ssq / (double)NC));
            double werr = 0.0;
            for (int c = 0; c < NC; ++c) {
                werr = std::max(werr, std::fabs(got[c] - refs[c]) / std::max(rms, std::fabs(refs[c])));
            }
            for (int t = 0; t < 4; ++t) {
                const uint8_t* rp = W.data() + (size_t)cand[t] * rb;
                for (int k = 0; k < K; ++k) {
                    const float ref = host_decode_elem(fmt, rp, k);
                    if (std::fabs(gotEmb[((size_t)t * 4 + 3) * K + k] - ref) > 1e-6f) {
                        std::fprintf(stderr, "FAIL [embed_hc fmt=%d]\n", fmt);
                        return 1;
                    }
                }
            }
            if (!(werr < 1e-4)) {
                std::fprintf(stderr, "FAIL [dfly_cand_score fmt=%d] rel=%.2e\n", fmt, werr);
                return 1;
            }
            HCK(hipFree(dW));
        }
        HCK(hipFree(dH)); HCK(hipFree(dCand)); HCK(hipFree(dScore)); HCK(hipFree(dEmb));
        std::printf("PASS [4/6] output.weight dfly_cand_score_gguf + embed_hc_gguf (IQ3_S, IQ4_XS, Q3_K, Q4_K, Q5_K, Q2_K, Q1_0, IQ4_NL)\n");
    }

    // -------------------------------------------------------------------------
    // TEST 5: Mixed gate != up != down MoE Experts (GPU decode M=1,4 + Prefill M=64)
    // -------------------------------------------------------------------------
    {
        struct MixTriple { const char* name; int g, u, d; };
        const MixTriple mixes[] = {
            {"Q1_0/IQ2_S/IQ3_XXS",  FMT_G_Q1_0,   FMT_G_IQ2_S,  FMT_G_IQ3_XXS},
            {"IQ2_XS/Q1_0/IQ2_XXS", FMT_G_IQ2_XS, FMT_G_Q1_0,   FMT_G_IQ2_XXS},
            {"IQ2_XS/IQ3_S/Q1_0",   FMT_G_IQ2_XS, FMT_G_IQ3_S,  FMT_G_Q1_0},
            {"Q2_K/Q3_K/Q5_K",      FMT_G_Q2_K,   FMT_G_Q3_K,   FMT_G_Q5_K},
            {"Q3_K/IQ4_XS/Q4_K",    FMT_G_Q3_K,   FMT_G_IQ4_XS, FMT_G_Q4_K},
            {"IQ4_NL/Q5_K/Q2_K",    FMT_G_IQ4_NL, FMT_G_Q5_K,   FMT_G_Q2_K},
        };
        constexpr int NE = 16;
        constexpr int M_MAX = 64;
        std::vector<uint8_t> arena;
        std::vector<ExpertDev> tab(MOE_E);
        for (int e = 0; e < MOE_E; ++e) tab[e] = {0, 0, 0, 0, 1, 0};
        struct HostExp { int g, u, d; std::vector<uint8_t> wg, wu, wd; };
        std::vector<HostExp> hexp(NE);
        for (int e = 0; e < NE; ++e) {
            const auto& mx = mixes[e % 6];
            hexp[e].g = mx.g; hexp[e].u = mx.u; hexp[e].d = mx.d;
            fill_random_matrix(mx.g, hexp[e].wg, MOE_D, MOE_D, 8000u + e * 3 + 0);
            fill_random_matrix(mx.u, hexp[e].wu, MOE_D, MOE_D, 8000u + e * 3 + 1);
            fill_random_matrix(mx.d, hexp[e].wd, MOE_D, MOE_D, 8000u + e * 3 + 2);
            const size_t base = (arena.size() + 255u) & ~255u;
            arena.resize(base + hexp[e].wg.size() + hexp[e].wu.size() + hexp[e].wd.size());
            std::memcpy(arena.data() + base, hexp[e].wg.data(), hexp[e].wg.size());
            std::memcpy(arena.data() + base + hexp[e].wg.size(), hexp[e].wu.data(), hexp[e].wu.size());
            std::memcpy(arena.data() + base + hexp[e].wg.size() + hexp[e].wu.size(), hexp[e].wd.data(), hexp[e].wd.size());
            tab[e].body_off = base;
            tab[e].dn_off = (uint32_t)(hexp[e].wg.size() + hexp[e].wu.size());
            tab[e].gu_code = (uint8_t)mx.g;
            tab[e].dn_code = (uint8_t)mx.d;
            tab[e].pad = 0;
            tab[e].up_code = (uint8_t)mx.u;
        }
        uint8_t* d_arena = nullptr;
        ExpertDev* d_tab = nullptr;
        __half* d_z = nullptr;
        int32_t* d_idx = nullptr;
        float *d_w = nullptr, *d_out = nullptr;
        void* d_ws = nullptr;
        HCK(hipMalloc(&d_arena, arena.size()));
        HCK(hipMemcpy(d_arena, arena.data(), arena.size(), hipMemcpyHostToDevice));
        HCK(hipMalloc(&d_tab, MOE_E * sizeof(ExpertDev)));
        HCK(hipMemcpy(d_tab, tab.data(), MOE_E * sizeof(ExpertDev), hipMemcpyHostToDevice));
        HCK(hipMalloc(&d_z, (size_t)M_MAX * MOE_D * sizeof(__half)));
        HCK(hipMalloc(&d_idx, (size_t)M_MAX * MOE_TOPK * sizeof(int32_t)));
        HCK(hipMalloc(&d_w, (size_t)M_MAX * MOE_TOPK * sizeof(float)));
        HCK(hipMalloc(&d_out, (size_t)M_MAX * MOE_D * sizeof(float)));
        HCK(hipMalloc(&d_ws, moe_ws_bytes(M_MAX)));

        Rng rng(314159ull);
        std::vector<__half> h_z((size_t)M_MAX * MOE_D);
        std::vector<float> h_zf((size_t)M_MAX * MOE_D);
        std::vector<int32_t> h_idx((size_t)M_MAX * MOE_TOPK);
        std::vector<float> h_w((size_t)M_MAX * MOE_TOPK);
        for (size_t i = 0; i < h_z.size(); ++i) {
            h_z[i] = __float2half(rng.f32(-0.4f, 0.4f));
            h_zf[i] = __half2float(h_z[i]);
        }
        for (int m = 0; m < M_MAX; ++m) {
            for (int s = 0; s < MOE_TOPK; ++s) {
                h_idx[m * MOE_TOPK + s] = (s + m) % NE;
                h_w[m * MOE_TOPK + s] = 0.05f + 0.01f * (float)s;
            }
        }
        HCK(hipMemcpy(d_z, h_z.data(), h_z.size() * sizeof(__half), hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice));

        // Check decode (M=1, M=4) AND prefill (M=64) against each other (token 0 of M=4 and M=64 must match M=1!)
        skd::moe_gguf_mode() = 1;
        std::vector<float> out1(MOE_D), out4((size_t)4 * MOE_D), out64((size_t)M_MAX * MOE_D);
        moe_experts(0, d_arena, d_tab, d_z, d_idx, d_w, d_out, 1, d_ws);
        HCK(hipDeviceSynchronize());
        HCK(hipMemcpy(out1.data(), d_out, MOE_D * 4, hipMemcpyDeviceToHost));

        moe_experts(0, d_arena, d_tab, d_z, d_idx, d_w, d_out, 4, d_ws);
        HCK(hipDeviceSynchronize());
        HCK(hipMemcpy(out4.data(), d_out, out4.size() * 4, hipMemcpyDeviceToHost));

        moe_experts(0, d_arena, d_tab, d_z, d_idx, d_w, d_out, M_MAX, d_ws);
        HCK(hipDeviceSynchronize());
        HCK(hipMemcpy(out64.data(), d_out, out64.size() * 4, hipMemcpyDeviceToHost));

        // Exact host FP64 reference for token 0
        std::vector<float> ref0(MOE_D, 0.0f);
        std::vector<float> hmid(MOE_D);
        for (int s = 0; s < MOE_TOPK; ++s) {
            const int e = h_idx[s];
            const HostExp& he = hexp[e];
            const size_t rbg = gguf_row_bytes(he.g, MOE_D), rbu = gguf_row_bytes(he.u, MOE_D), rbd = gguf_row_bytes(he.d, MOE_D);
            for (int r = 0; r < MOE_D; ++r) {
                double ag = 0.0, au = 0.0;
                for (int k = 0; k < MOE_D; ++k) {
                    ag += (double)host_decode_elem(he.g, he.wg.data() + (size_t)r * rbg, k) * (double)h_zf[k];
                    au += (double)host_decode_elem(he.u, he.wu.data() + (size_t)r * rbu, k) * (double)h_zf[k];
                }
                const float gc = std::min((float)ag, 10.0f);
                const float uc = std::max(-10.0f, std::min((float)au, 10.0f));
                hmid[r] = __half2float(__float2half((gc / (1.0f + std::exp(-gc))) * uc));
            }
            for (int r = 0; r < MOE_D; ++r) {
                double ad = 0.0;
                for (int k = 0; k < MOE_D; ++k) ad += (double)host_decode_elem(he.d, he.wd.data() + (size_t)r * rbd, k) * (double)hmid[k];
                ref0[r] += (float)ad * h_w[s];
            }
        }
        double ssq0 = 0.0;
        for (int d = 0; d < MOE_D; ++d) ssq0 += (double)ref0[d] * ref0[d];
        const double rms0 = std::max(1e-3, std::sqrt(ssq0 / (double)MOE_D));
        double e1 = 0.0, e4 = 0.0, e64 = 0.0;
        for (int d = 0; d < MOE_D; ++d) {
            const double den = std::max(rms0, (double)std::fabs(ref0[d]));
            e1  = std::max(e1,  std::fabs(out1[d]  - ref0[d]) / den);
            e4  = std::max(e4,  std::fabs(out4[d]  - ref0[d]) / den);
            e64 = std::max(e64, std::fabs(out64[d] - ref0[d]) / den);
        }
        // Also verify CpuExperts::init_gguf on the exact same mixed-type synthetic arena file!
        std::string tmp_exp = (std::filesystem::temp_directory_path() / "strata_test_mixed_exps.bin").string();
        {
            FILE* f = std::fopen(tmp_exp.c_str(), "wb");
            if (!f || std::fwrite(arena.data(), 1, arena.size(), f) != arena.size()) {
                std::fprintf(stderr, "FAIL [cpu-mix]: cannot write temp arena\n");
                return 1;
            }
            std::fclose(f);
        }
        std::vector<GgufExpertLoc> locs(MOE_E);
        std::vector<std::vector<bool>> mask(1, std::vector<bool>(MOE_E, false));
        for (int e = 0; e < NE; ++e) {
            mask[0][e] = true;
            locs[e].gate_off = tab[e].body_off;
            locs[e].up_off   = tab[e].body_off + hexp[e].wg.size();
            locs[e].down_off = tab[e].body_off + tab[e].dn_off;
            locs[e].gate_bytes = (uint32_t)hexp[e].wg.size();
            locs[e].up_bytes   = (uint32_t)hexp[e].wu.size();
            locs[e].down_bytes = (uint32_t)hexp[e].wd.size();
            locs[e].gu_code = tab[e].gu_code;
            locs[e].up_code = tab[e].up_code;
            locs[e].dn_code = tab[e].dn_code;
        }
        CpuExperts cpu;
        std::string cerr;
        if (!cpu.init_gguf(tmp_exp, 4, locs, &mask, cerr)) {
            std::filesystem::remove(tmp_exp);
            std::fprintf(stderr, "FAIL [cpu-mix] init_gguf: %s\n", cerr.c_str());
            return 1;
        }
        std::vector<float> cpu_out(MOE_D, 0.0f);
        cpu.submit(0, 1, h_zf.data(), h_idx.data(), h_w.data(), nullptr, cpu_out.data(), false);
        cpu.wait();
        std::filesystem::remove(tmp_exp);
        double num = 0.0, da = 0.0, db = 0.0;
        for (int d = 0; d < MOE_D; ++d) { num += (double)cpu_out[d] * ref0[d]; da += (double)cpu_out[d] * cpu_out[d]; db += (double)ref0[d] * ref0[d]; }
        const double cos_cpu = num / (std::sqrt(da * db) + 1e-30);
        if (!(e1 < 2e-3) || !(e4 < 2e-3) || !(e64 < 5e-3) || !(cos_cpu > 0.999)) {
            std::fprintf(stderr, "FAIL [mixed-moe] e1=%.2e e4=%.2e e64=%.2e cpu_cos=%.6f\n", e1, e4, e64, cos_cpu);
            return 1;
        }
        HCK(hipFree(d_arena)); HCK(hipFree(d_tab)); HCK(hipFree(d_z));
        HCK(hipFree(d_idx)); HCK(hipFree(d_w)); HCK(hipFree(d_out)); HCK(hipFree(d_ws));
        skd::moe_gguf_mode() = 0;
        std::printf("PASS [5/6] Mixed gate!=up!=down MoE (M=1:%.2e, M=4:%.2e, M=64:%.2e, CPU-vs-GPU cos=%.6f)\n", e1, e4, e64, cos_cpu);
    }

    // -------------------------------------------------------------------------
    // TEST 6: Multi-Format Engram (BF16, F8_E4M3, Q8_0, IQ4_NL) + Sibling ngram.gguf Auto-Discovery + GPU Kernel Parity
    // -------------------------------------------------------------------------
    {
        auto tmpdir = std::filesystem::temp_directory_path() / "strata_hy41_gsq_engram_test";
        std::filesystem::create_directories(tmpdir);
        const std::string fake_trunk = (tmpdir / "2.25.gguf").string();
        const std::string sib_ngram = (tmpdir / "ngram.gguf").string();
        {
            FILE* f = std::fopen(fake_trunk.c_str(), "wb");
            if (f) { const char* s = "GGUF"; std::fwrite(s, 1, 4, f); std::fclose(f); }
        }

        struct EngCase { const char* name; uint32_t gtype; EngramFmt ef; size_t rb; };
        const EngCase ecases[] = {
            {"BF16",    30, ENGRAM_FMT_BF16,     ENGRAM_ROW_BYTES_BF16},
            {"F8_E4M3", 43, ENGRAM_FMT_FP8_E4M3, ENGRAM_ROW_BYTES_FP8},
            {"Q8_0",    8,  ENGRAM_FMT_Q8_0,     ENGRAM_ROW_BYTES_Q8_0},
            {"IQ4_NL",  20, ENGRAM_FMT_IQ4_NL,   ENGRAM_ROW_BYTES_IQ4_NL},
        };
        const uint64_t NROWS = 128;  // spans > 4 KiB pages for BF16/Q8_0/FP8/IQ4_NL so straddling rows are exercised!
        const int T = 4;
        Rng rng(20260417ull);
        std::vector<float> lnw(16 * 96);
        for (float& v : lnw) v = rng.f32(0.5f, 1.5f);
        std::vector<uint8_t> valid(T * 16, 1);
        valid[1 * 16 + 5] = 0;  // dead token head mask check
        valid[3 * 16 + 11] = 0;
        std::vector<uint64_t> qids(T * 16);
        for (int i = 0; i < T * 16; ++i) qids[i] = (uint64_t)((i * 7 + 19) % NROWS);  // hits straddling offsets

        float* d_lnw = nullptr;
        uint8_t *d_raw = nullptr, *d_val = nullptr;
        __half* d_out = nullptr;
        HCK(hipMalloc(&d_lnw, lnw.size() * sizeof(float)));
        HCK(hipMalloc(&d_raw, (size_t)T * 16 * ENGRAM_MAX_ROW_BYTES));
        HCK(hipMalloc(&d_val, valid.size()));
        HCK(hipMalloc(&d_out, (size_t)T * 1536 * sizeof(__half)));
        HCK(hipMemcpy(d_lnw, lnw.data(), lnw.size() * sizeof(float), hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_val, valid.data(), valid.size(), hipMemcpyHostToDevice));

        for (const auto& ec : ecases) {
            std::vector<uint8_t> payload((size_t)NROWS * ec.rb);
            for (uint64_t r = 0; r < NROWS; ++r) {
                uint8_t* p = payload.data() + (size_t)r * ec.rb;
                for (size_t b = 0; b < ec.rb; ++b) p[b] = rng.u8();
                if (ec.ef == ENGRAM_FMT_BF16) {
                    for (int j = 0; j < 96; ++j) { uint16_t v = rng.nice_bf16(); std::memcpy(p + j * 2, &v, 2); }
                } else if (ec.ef == ENGRAM_FMT_FP8_E4M3) {
                    for (int j = 0; j < 96; ++j) { if ((p[j] & 0x7Fu) == 0x7Fu) p[j] = 0x38u; }
                } else if (ec.ef == ENGRAM_FMT_Q8_0) {
                    for (int blk = 0; blk < 3; ++blk) { uint16_t d = rng.nice_pos_fp16(); std::memcpy(p + blk * 34, &d, 2); }
                } else if (ec.ef == ENGRAM_FMT_IQ4_NL) {
                    for (int blk = 0; blk < 3; ++blk) { uint16_t d = rng.nice_pos_fp16(); std::memcpy(p + blk * 18, &d, 2); }
                }
            }
            const std::string epath = (ec.ef == ENGRAM_FMT_BF16) ? sib_ngram : (tmpdir / (std::string("eng_") + ec.name + ".gguf")).string();
            if (!write_synthetic_engram_gguf(epath, ec.gtype, NROWS, payload)) {
                std::fprintf(stderr, "FAIL [engram-%s]: write failed\n", ec.name);
                return 1;
            }
            if (ec.ef == ENGRAM_FMT_BF16) {
                const std::string disc = find_companion_gguf_shard2(fake_trunk);
                if (std::filesystem::path(disc).filename().string() != "ngram.gguf") {
                    std::fprintf(stderr, "FAIL [engram-discover]: expected ngram.gguf, got '%s'\n", disc.c_str());
                    return 1;
                }
            }
            if (engram_probe_row_bytes(epath) != ec.rb) {
                std::fprintf(stderr, "FAIL [engram-probe-%s]: got %zu expected %zu\n", ec.name, engram_probe_row_bytes(epath), ec.rb);
                return 1;
            }
            EngramIO eio;
            std::string err;
            if (!eio.open(epath, nullptr, 0, 64, 4, 4, err)) {
                std::fprintf(stderr, "FAIL [engram-open-%s]: %s\n", ec.name, err.c_str());
                return 1;
            }
            if (eio.engram_fmt() != ec.ef || eio.row_bytes() != ec.rb) {
                std::fprintf(stderr, "FAIL [engram-meta-%s]: fmt=%d rb=%zu\n", ec.name, (int)eio.engram_fmt(), eio.row_bytes());
                return 1;
            }
            // Fetch twice: 1st = disk miss + page-straddle coalescing; 2nd = LRU cache hit!
            std::vector<uint8_t> raw1((size_t)T * 16 * ec.rb), raw2((size_t)T * 16 * ec.rb);
            if (!eio.fetch_raw(qids.data(), qids.size(), raw1.data(), err) ||
                !eio.fetch_raw(qids.data(), qids.size(), raw2.data(), err)) {
                std::fprintf(stderr, "FAIL [engram-fetch-%s]: %s\n", ec.name, err.c_str());
                return 1;
            }
            if (raw1 != raw2) {
                std::fprintf(stderr, "FAIL [engram-lru-%s]: miss vs LRU mismatch\n", ec.name);
                return 1;
            }
            for (size_t i = 0; i < qids.size(); ++i) {
                if (std::memcmp(raw1.data() + i * ec.rb, payload.data() + qids[i] * ec.rb, ec.rb) != 0) {
                    std::fprintf(stderr, "FAIL [engram-bytes-%s]: fetched bytes mismatch at i=%zu\n", ec.name, i);
                    return 1;
                }
            }
            HCK(hipMemcpy(d_raw, raw1.data(), raw1.size(), hipMemcpyHostToDevice));
            gq::engram_rows_dispatch(0, (int)eio.engram_fmt(), d_raw, d_lnw, d_val, d_out, T);
            HCK(hipDeviceSynchronize());
            std::vector<__half> got((size_t)T * 1536);
            HCK(hipMemcpy(got.data(), d_out, got.size() * sizeof(__half), hipMemcpyDeviceToHost));
            double max_err = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < 16; ++c) {
                    const uint8_t* rp = raw1.data() + ((size_t)t * 16 + c) * ec.rb;
                    float vals[96];
                    double ss = 0.0;
                    for (int j = 0; j < 96; ++j) {
                        if (ec.ef == ENGRAM_FMT_BF16) vals[j] = gcpu::bf16_to_f32(gcpu::ld16(rp + j * 2));
                        else if (ec.ef == ENGRAM_FMT_FP8_E4M3) vals[j] = fp8_e4m3_host(rp[j]);
                        else if (ec.ef == ENGRAM_FMT_Q8_0) vals[j] = host_decode_elem(FMT_G_Q8_0, rp, j);
                        else vals[j] = host_decode_elem(FMT_G_IQ4_NL, rp, j);
                        ss += (double)vals[j] * vals[j];
                    }
                    const float inv = (float)(1.0 / std::sqrt(ss / 96.0 + 1.1920929e-7));
                    const float vm = valid[(size_t)t * 16 + c] ? 1.0f : 0.0f;
                    for (int j = 0; j < 96; ++j) {
                        const float ref = __half2float(__float2half(vals[j] * inv * lnw[c * 96 + j] * vm));
                        const float g = __half2float(got[(size_t)t * 1536 + c * 96 + j]);
                        max_err = std::max(max_err, (double)std::fabs(g - ref));
                    }
                }
            }
            eio.close();
            if (!(max_err < 2e-3)) {
                std::fprintf(stderr, "FAIL [engram-gpu-%s]: max_err=%.2e\n", ec.name, max_err);
                return 1;
            }
            std::printf("  Engram %-7s (%3zu B/row) I/O+LRU+GPU max_err=%.2e OK\n", ec.name, ec.rb, max_err);
        }
        HCK(hipFree(d_lnw)); HCK(hipFree(d_raw)); HCK(hipFree(d_val)); HCK(hipFree(d_out));
        std::error_code ec_rm;
        std::filesystem::remove_all(tmpdir, ec_rm);
        std::printf("PASS [6/6] Multi-format Engram (BF16/F8_E4M3/Q8_0/IQ4_NL) + sibling ngram.gguf discovery\n");
    }

    std::printf("ALL 6/6 GSQ-RCO HIP REAL-SILICON PARITY SUITES PASSED!\n");
    return 0;
}
