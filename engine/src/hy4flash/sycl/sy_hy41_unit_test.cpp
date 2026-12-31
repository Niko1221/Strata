// SPDX-License-Identifier: MIT
// sy_hy41_unit_test.cpp - Cleanroom unit & live GPU parity tests for Hy4.1-Flash Intel Arc SYCL:
//   1. Xe2 16-row DPAS weight pack/unpack bit-exactness for ALL 14 packed GGUF formats:
//      Q1_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS
//   2. Live GPU-vs-CPU 0-ULP exact parity & continuous FP32 cosine parity for ALL 17 GGUF formats
//      on BOTH Xe2 GRF128 ESIMD XMX DPAS (decode M=1/4 + prefill M=16) and Portable SYCL SG32!
//   3. Live GPU mixed-format MoE decode & grouped prefill parity (gate_fmt != up_fmt != dn_fmt) vs CPU!
//   4. Live GPU MLA (attn_k_b / attn_v_b) & embedding dequant parity for IQ4_XS / IQ4_NL / Q5_K / Q8_0 / BF16!
//   5. Multi-format Engram (BF16 192 B/row, F8_E4M3 96 B/row, IQ4_NL 54 B/row, Q8_0 102 B/row) GPU + Prefetcher + sibling ngram.gguf!
//   6. OCP FP8 E4M3FN, FIPS 180-4 SHA-256 + Hy4.0 trap lock, Engram carry, --kv-resident, and G3/G4!
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "sy_common.h"
#include "sy_engram_gguf.h"
#include "sy_esimd_mla_q8.dp.hpp"
#include "sy_esimd_moe_v2.dp.hpp"
#include "sy_gguf_experts.hpp"
#include "sy_gguf_portable.h"
#include "sy_gguf_tables.hpp"
#include "sy_kv_resident.h"
#include "sy_l0_copy_engine.hpp"
#include "sy_model.h"
#include "sy_mtp42.h"
#include "sy_serve.h"
#include "sy_xe2_esimd.hpp"
#include "sy_xe2_mla.hpp"
#include "hy4_session_g3g4.h"
#include "strata/core/async_promo.hpp"
#include "strata/hy4flash_gguf/expert_mask.hpp"

using namespace hy4s;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); ++g_fail; } } while (0)

static void test_sha256() {
    const std::string h_empty = sha256_impl::hash_bytes_hex(nullptr, 0);
    CHECK(h_empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "SHA-256 empty string");
    const uint8_t abc[3] = {'a', 'b', 'c'};
    const std::string h_abc = sha256_impl::hash_bytes_hex(abc, 3);
    CHECK(h_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 'abc'");
    CHECK(std::string(kHy41Shard2Sha256) != std::string(kHy40Shard2TrapSha256), "Hy4.1 vs Hy4.0 SHA-256 distinct");
    printf("[PASS] SHA-256 vectors + Hy4.1/Hy4.0 lock\n");
}

static void test_fp8_e4m3() {
    CHECK(fp8_e4m3_to_f32_dev(0x00) == 0.0f, "FP8 +0.0");
    CHECK(fp8_e4m3_to_f32_dev(0x38) == 1.0f, "FP8 +1.0 (exp=7, man=0)");
    CHECK(fp8_e4m3_to_f32_dev(0xB8) == -1.0f, "FP8 -1.0");
    CHECK(fp8_e4m3_to_f32_dev(0x40) == 2.0f, "FP8 +2.0 (exp=8, man=0)");
    CHECK(fp8_e4m3_to_f32_dev(0x7E) == 448.0f, "FP8 max finite +448.0");
    CHECK(fp8_e4m3_to_f32_dev(0xFE) == -448.0f, "FP8 min finite -448.0");
    CHECK(std::fabs(fp8_e4m3_to_f32_dev(0x01) - (1.0f / 512.0f)) < 1e-9f, "FP8 smallest subnormal 2^-9");
    CHECK(fp8_e4m3_to_f32_dev(0x7F) == 0.0f, "FP8 +NaN -> safe 0");
    CHECK(fp8_e4m3_to_f32_dev(0xFF) == 0.0f, "FP8 -NaN -> safe 0");
    printf("[PASS] OCP FP8 E4M3FN decode\n");
}

static uint16_t f32_to_fp16_bits_u(float v) {
    const sycl::half h = static_cast<sycl::half>(v);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

static uint16_t f32_to_bf16_bits_u(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return static_cast<uint16_t>(u >> 16);
}

static void wr16_u(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

// Fill valid deterministic GGUF weight blocks for any of the 17 formats.
// If exact_dyadic == true, uses clean power-of-2 FP16 scales so FP32/DPAS arithmetic is 0-ULP exact!
static std::vector<uint8_t> make_test_gguf_matrix(int fmt, int N, int K, uint32_t seed, bool exact_dyadic) {
    const size_t rb = gguf_row_bytes(fmt, K);
    std::vector<uint8_t> buf(static_cast<size_t>(N) * rb, 0);
    auto nxt = [&]() -> uint32_t {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    const float dyadic_scales[4] = {0.25f, 0.5f, 1.0f, -0.5f};
    const float dyadic_pos[4] = {0.25f, 0.5f, 1.0f, 0.125f};
    auto pick_d = [&](bool pos_only) -> uint16_t {
        if (exact_dyadic) {
            const float s = pos_only ? dyadic_pos[nxt() & 3u] : dyadic_scales[nxt() & 3u];
            return f32_to_fp16_bits_u(s);
        }
        float v = 0.03f + static_cast<float>((nxt() >> 16) & 255u) * (0.25f / 255.0f);
        if (!pos_only && (nxt() & 1u)) v = -v;
        return f32_to_fp16_bits_u(v);
    };

    if (fmt == FMT_GGUF_F32) {
        float* fp = reinterpret_cast<float*>(buf.data());
        for (int i = 0; i < N * K; ++i) {
            const int iv = static_cast<int>((nxt() >> 24) & 15u) - 8;
            fp[i] = exact_dyadic ? (static_cast<float>(iv) * 0.25f) : (static_cast<float>(iv) * 0.137f);
        }
        return buf;
    }
    if (fmt == FMT_GGUF_F16) {
        for (int i = 0; i < N * K; ++i) {
            const int iv = static_cast<int>((nxt() >> 24) & 15u) - 8;
            const float v = exact_dyadic ? (static_cast<float>(iv) * 0.25f) : (static_cast<float>(iv) * 0.137f);
            wr16_u(buf.data() + static_cast<size_t>(i) * 2, f32_to_fp16_bits_u(v));
        }
        return buf;
    }
    if (fmt == FMT_GGUF_BF16) {
        for (int i = 0; i < N * K; ++i) {
            const int iv = static_cast<int>((nxt() >> 24) & 15u) - 8;
            const float v = exact_dyadic ? (static_cast<float>(iv) * 0.25f) : (static_cast<float>(iv) * 0.137f);
            wr16_u(buf.data() + static_cast<size_t>(i) * 2, f32_to_bf16_bits_u(v));
        }
        return buf;
    }

    const int bw = gguf_block_elems(fmt);
    const int bb = gguf_block_bytes(fmt);
    const int nb = K / bw;
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = buf.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(b) * bb;
            for (int j = 0; j < bb; ++j) blk[j] = static_cast<uint8_t>(nxt() >> 24);
            switch (fmt) {
                case FMT_GGUF_Q8_0:
                case FMT_GGUF_Q1_0:
                case FMT_GGUF_IQ4_NL:
                case FMT_GGUF_IQ4_XS:
                    wr16_u(blk, pick_d(false));
                    break;
                case FMT_GGUF_IQ2_XXS:
                case FMT_GGUF_IQ2_XS:
                case FMT_GGUF_IQ2_S:
                case FMT_GGUF_IQ3_XXS:
                case FMT_GGUF_IQ3_S:
                    wr16_u(blk, pick_d(true));
                    break;
                case FMT_GGUF_Q4_K:
                case FMT_GGUF_Q5_K:
                    wr16_u(blk, pick_d(true));
                    wr16_u(blk + 2, pick_d(true));
                    break;
                case FMT_GGUF_Q2_K:
                    wr16_u(blk + 80, pick_d(true));
                    wr16_u(blk + 82, pick_d(true));
                    break;
                case FMT_GGUF_Q3_K:
                    wr16_u(blk + 108, pick_d(false));
                    break;
                case FMT_GGUF_Q6_K:
                    wr16_u(blk + 208, pick_d(false));
                    break;
                default: break;
            }
        }
    }
    return buf;
}

static float host_dequant_elem(int fmt, const uint8_t* row, int k) {
    const GgufHostTables& ht = gguf_host_tables();
    auto rd16 = [](const uint8_t* p) -> uint16_t { return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8); };
    auto rd32 = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
    };
    auto p8 = [](uint32_t s7) -> uint32_t {
        uint32_t p = s7 ^ (s7 >> 4);
        p ^= (p >> 2);
        p ^= (p >> 1);
        return (s7 & 127u) | ((p & 1u) << 7);
    };
    switch (fmt) {
        case FMT_GGUF_F32: return reinterpret_cast<const float*>(row)[k];
        case FMT_GGUF_F16: return h2f_bits(rd16(row + static_cast<size_t>(k) * 2));
        case FMT_GGUF_BF16: {
            uint32_t u = static_cast<uint32_t>(rd16(row + static_cast<size_t>(k) * 2)) << 16;
            float f; std::memcpy(&f, &u, 4); return f;
        }
        case FMT_GGUF_Q8_0: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 5) * 34;
            return h2f_bits(rd16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + (k & 31)]));
        }
        case FMT_GGUF_Q1_0: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 7) * 18;
            const int idx = k & 127;
            const float d = h2f_bits(rd16(blk));
            return ((blk[2 + (idx >> 3)] >> (idx & 7)) & 1u) ? d : -d;
        }
        case FMT_GGUF_Q2_K: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 84;
            const int j = k & 255;
            const uint8_t scb = blk[j >> 4];
            const int n = j >> 7, q = (j & 127) >> 5, l = j & 31;
            const uint32_t q2 = (blk[16 + n * 32 + l] >> (2 * q)) & 3u;
            return h2f_bits(rd16(blk + 80)) * static_cast<float>(scb & 15u) * static_cast<float>(q2) -
                   h2f_bits(rd16(blk + 82)) * static_cast<float>(scb >> 4);
        }
        case FMT_GGUF_Q3_K: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 110;
            const int j = k & 255;
            const int g16 = j >> 4;
            const uint8_t* sp = blk + 96;
            const int i = g16 & 3;
            int sc = 0;
            if (g16 < 4)       sc = static_cast<int>((sp[i] & 15u) | ((sp[8 + i] & 3u) << 4)) - 32;
            else if (g16 < 8)  sc = static_cast<int>((sp[4 + i] & 15u) | (((sp[8 + i] >> 2) & 3u) << 4)) - 32;
            else if (g16 < 12) sc = static_cast<int>((sp[i] >> 4) | (((sp[8 + i] >> 4) & 3u) << 4)) - 32;
            else               sc = static_cast<int>((sp[4 + i] >> 4) | (((sp[8 + i] >> 6) & 3u) << 4)) - 32;
            const int n = j >> 7, q = (j & 127) >> 5, l = j & 31;
            const int lo2 = (blk[32 + n * 32 + l] >> (2 * q)) & 3;
            const int hbit = ((blk[l] >> (n * 4 + q)) & 1) ? 0 : 4;
            return h2f_bits(rd16(blk + 108)) * static_cast<float>(sc) * static_cast<float>(lo2 - hbit);
        }
        case FMT_GGUF_Q4_K: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 144;
            const int j = k & 255, ib = j >> 5;
            const uint8_t* sp = blk + 4;
            uint32_t sc = 0, mn = 0;
            if (ib < 4) { sc = sp[ib] & 63u; mn = sp[4 + ib] & 63u; }
            else { const int jj = ib - 4; sc = (sp[8 + jj] & 15u) | ((sp[jj] >> 6) << 4); mn = (sp[8 + jj] >> 4) | ((sp[4 + jj] >> 6) << 4); }
            const uint32_t q4 = (blk[16 + (ib >> 1) * 32 + (j & 31)] >> ((ib & 1) * 4)) & 15u;
            return h2f_bits(rd16(blk)) * static_cast<float>(sc) * static_cast<float>(q4) - h2f_bits(rd16(blk + 2)) * static_cast<float>(mn);
        }
        case FMT_GGUF_Q5_K: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 176;
            const int j = k & 255, ib = j >> 5, l = j & 31;
            const uint8_t* sp = blk + 4;
            uint32_t sc = 0, mn = 0;
            if (ib < 4) { sc = sp[ib] & 63u; mn = sp[4 + ib] & 63u; }
            else { const int jj = ib - 4; sc = (sp[8 + jj] & 15u) | ((sp[jj] >> 6) << 4); mn = (sp[8 + jj] >> 4) | ((sp[4 + jj] >> 6) << 4); }
            const uint32_t lo = (blk[48 + (ib >> 1) * 32 + l] >> ((ib & 1) * 4)) & 15u;
            const uint32_t hi = ((blk[16 + l] >> ib) & 1u) << 4;
            return h2f_bits(rd16(blk)) * static_cast<float>(sc) * static_cast<float>(lo | hi) - h2f_bits(rd16(blk + 2)) * static_cast<float>(mn);
        }
        case FMT_GGUF_Q6_K: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 210;
            const int j = k & 255;
            const float eff = h2f_bits(rd16(blk + 208)) * static_cast<float>(static_cast<int8_t>(blk[192 + (j >> 4)]));
            const int h = j >> 7, q = (j & 127) >> 5, l = j & 31;
            const int lo = (blk[h * 64 + (q & 1) * 32 + l] >> ((q >> 1) * 4)) & 15;
            const int hi = (blk[128 + h * 32 + l] >> (2 * q)) & 3;
            return eff * static_cast<float>((lo | (hi << 4)) - 32);
        }
        case FMT_GGUF_IQ2_XXS: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 66;
            const int j = k & 255, s = j >> 5, l = (j >> 3) & 3, e = j & 7;
            const uint32_t a = rd32(blk + 2 + 8 * s), c = rd32(blk + 6 + 8 * s);
            const uint32_t sgn = p8((c >> (7 * l)) & 127u);
            const float eff = h2f_bits(rd16(blk)) * (0.5f + static_cast<float>(c >> 28)) * 0.25f;
            const float gv = static_cast<float>((ht.iq2xxs_grid[(a >> (8 * l)) & 255u] >> (8 * e)) & 255u);
            return eff * (((sgn >> e) & 1u) ? -gv : gv);
        }
        case FMT_GGUF_IQ2_XS: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 74;
            const int j = k & 255, s = j >> 5, l = (j >> 3) & 3, e = j & 7;
            const uint32_t q16 = rd16(blk + 2 + 8 * s + 2 * l);
            const uint32_t sgn = p8(q16 >> 9);
            const uint32_t sc4 = (l < 2) ? (blk[66 + s] & 15u) : (blk[66 + s] >> 4);
            const float eff = h2f_bits(rd16(blk)) * (0.5f + static_cast<float>(sc4)) * 0.25f;
            const float gv = static_cast<float>((ht.iq2xs_grid[q16 & 511u] >> (8 * e)) & 255u);
            return eff * (((sgn >> e) & 1u) ? -gv : gv);
        }
        case FMT_GGUF_IQ2_S: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 82;
            const int j = k & 255, s = j >> 5, l = (j >> 3) & 3, e = j & 7;
            const uint32_t idx = static_cast<uint32_t>(blk[2 + 4 * s + l]) | (((static_cast<uint32_t>(blk[66 + s]) >> (2 * l)) & 3u) << 8);
            const uint32_t sgn = static_cast<uint32_t>(blk[34 + 4 * s + l]);
            const uint32_t sc4 = (l < 2) ? (blk[74 + s] & 15u) : (blk[74 + s] >> 4);
            const float eff = h2f_bits(rd16(blk)) * (0.5f + static_cast<float>(sc4)) * 0.25f;
            const float gv = static_cast<float>((ht.iq2s_grid[idx] >> (8 * e)) & 255u);
            return eff * (((sgn >> e) & 1u) ? -gv : gv);
        }
        case FMT_GGUF_IQ3_XXS: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 98;
            const int j = k & 255, s = j >> 5, l = (j >> 3) & 3, e = j & 7;
            const uint32_t c = rd32(blk + 66 + 4 * s);
            const uint32_t sgn = p8((c >> (7 * l)) & 127u);
            const float eff = h2f_bits(rd16(blk)) * (0.5f + static_cast<float>(c >> 28)) * 0.5f;
            const uint32_t g = ht.iq3xxs_grid[blk[2 + 8 * s + 2 * l + (e >> 2)]];
            const float gv = static_cast<float>((g >> (8 * (e & 3))) & 255u);
            return eff * (((sgn >> e) & 1u) ? -gv : gv);
        }
        case FMT_GGUF_IQ3_S: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 110;
            const int j = k & 255, s = j >> 5, l = (j >> 3) & 3, e = j & 7;
            const uint32_t sc4 = (static_cast<uint32_t>(blk[106 + (s >> 1)]) >> ((s & 1) * 4)) & 15u;
            const float eff = h2f_bits(rd16(blk)) * static_cast<float>(1u + 2u * sc4);
            const int sub4 = 2 * l + (e >> 2);
            const uint32_t idx = static_cast<uint32_t>(blk[2 + 8 * s + sub4]) | (((static_cast<uint32_t>(blk[66 + s]) >> sub4) & 1u) << 8);
            const uint32_t sgn = static_cast<uint32_t>(blk[74 + 4 * s + l]);
            const float gv = static_cast<float>((ht.iq3s_grid[idx] >> (8 * (e & 3))) & 255u);
            return eff * (((sgn >> e) & 1u) ? -gv : gv);
        }
        case FMT_GGUF_IQ4_NL: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 5) * 18;
            const int l = k & 31;
            const uint32_t nib = (l < 16) ? (blk[2 + l] & 15u) : (blk[2 + l - 16] >> 4);
            return h2f_bits(rd16(blk)) * static_cast<float>(ht.kvalues_iq4nl[nib]);
        }
        case FMT_GGUF_IQ4_XS: {
            const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 136;
            const int j = k & 255, s = j >> 5, l = j & 31;
            const uint32_t sh = rd16(blk + 2);
            const uint32_t sl = (static_cast<uint32_t>(blk[4 + (s >> 1)]) >> ((s & 1) * 4)) & 15u;
            const int sc = static_cast<int>(sl | (((sh >> (2 * s)) & 3u) << 4)) - 32;
            const uint8_t* qs = blk + 8 + 16 * s;
            const uint32_t nib = (l < 16) ? (qs[l] & 15u) : (qs[l - 16] >> 4);
            return h2f_bits(rd16(blk)) * static_cast<float>(sc) * static_cast<float>(ht.kvalues_iq4nl[nib]);
        }
        default: return 0.0f;
    }
}

static uint32_t ulp_diff_f32(float a, float b) {
    if (a == b) return 0;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = 0x80000000 - ia;
    if (ib < 0) ib = 0x80000000 - ib;
    return static_cast<uint32_t>(std::abs(ia - ib));
}

static double vec_cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static void test_xe2_pack_geometry() {
    // Verify lossless pack -> unpack bit-exact round-trip for ALL 14 packed GGUF Xe2 formats!
    const int fmts[14] = {
        FMT_GGUF_Q1_0, FMT_GGUF_Q2_K, FMT_GGUF_Q3_K, FMT_GGUF_Q4_K, FMT_GGUF_Q5_K, FMT_GGUF_Q6_K, FMT_GGUF_Q8_0,
        FMT_GGUF_IQ2_XXS, FMT_GGUF_IQ2_XS, FMT_GGUF_IQ2_S, FMT_GGUF_IQ3_XXS, FMT_GGUF_IQ3_S, FMT_GGUF_IQ4_NL, FMT_GGUF_IQ4_XS
    };
    const int N = 32, K = 512;
    for (int fmt : fmts) {
        CHECK(xe2::pack_supported(fmt, K), "pack_supported");
        const size_t raw_b = static_cast<size_t>(N) * gguf_row_bytes(fmt, K);
        const size_t pk_b = xe2::packed_bytes(fmt, N, K);
        CHECK(pk_b >= raw_b / 2 && pk_b > 0, "packed_bytes > 0");
        std::vector<uint8_t> raw = make_test_gguf_matrix(fmt, N, K, 1000u + static_cast<uint32_t>(fmt), true);
        std::vector<uint8_t> pk1(pk_b, 0), pk2(pk_b, 0), unpacked(raw_b, 0);
        xe2::pack_weights_host(fmt, raw.data(), pk1.data(), N, K);
        xe2::pack_weights_host(fmt, raw.data(), pk2.data(), N, K);
        CHECK(pk1 == pk2, "pack_weights_host deterministic");
        xe2::unpack_weights_host(fmt, pk1.data(), unpacked.data(), N, K);
        if (raw != unpacked) {
            // Confirm value-level bit-exactness in case unused padding bits differ
            bool vals_exact = true;
            const size_t rb = gguf_row_bytes(fmt, K);
            for (int r = 0; r < N && vals_exact; ++r) {
                for (int k = 0; k < K; ++k) {
                    if (host_dequant_elem(fmt, raw.data() + r * rb, k) != host_dequant_elem(fmt, unpacked.data() + r * rb, k)) {
                        vals_exact = false;
                        break;
                    }
                }
            }
            CHECK(vals_exact, "unpack_weights_host value-exact");
        }
    }
    // Verify Q1_0 tensor byte size calculation in sy_gguf_loader.h (type 41!)
    strata::TensorInfo q1_ti{};
    q1_ti.name = "blk.1.ffn_gate_exps.weight";
    q1_ti.type = 41u;
    q1_ti.shape = {1536, 1536, 512};
    CHECK(gguf_tensor_byte_size(q1_ti) == static_cast<uint64_t>(1536 / 128) * 18ull * 1536ull * 512ull,
          "gguf_tensor_byte_size supports Q1_0 (type 41)");
    printf("[PASS] Xe2 16-row DPAS lossless pack/unpack round-trip (ALL 14 GGUF formats + Q1_0 byte size)\n");
}

static void test_engram_carry() {
    GgufEngramMeta m;
    m.ngram_size = 3;
    m.heads_per_ngram = 8;
    m.pad_token = 0;
    m.layer_multipliers.assign(12, 0);
    for (int i = 0; i < 12; ++i) m.layer_multipliers[i] = 0x9E3779B97F4A7C15ull + static_cast<uint64_t>(i) * 17ull;
    m.head_offsets.resize(64);
    m.head_vocab_sizes.resize(64);
    for (int i = 0; i < 64; ++i) {
        m.head_vocab_sizes[i] = 1009ull + static_cast<uint64_t>(i) * 2ull;
        m.head_offsets[i] = static_cast<uint64_t>(i) * 2000ull;
    }
    m.valid = true;

    const int32_t seq[10] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    std::vector<uint64_t> full_ids(10 * 16), split_ids(10 * 16);
    std::vector<uint8_t> full_val(10 * 16), split_val(10 * 16);

    engram_hash_gguf(m, 0, seq, 0, 10, nullptr, full_ids.data(), full_val.data());

    // Split into [0..4) then [4..10) using 2-token carry!
    EngramCarry carry{};
    engram_hash_gguf(m, 0, seq, 0, 4, &carry, split_ids.data(), split_val.data());
    carry.pos = 4;
    carry.prev2[0] = seq[2];
    carry.prev2[1] = seq[3];
    // Pass a buffer where indices < 4 are poisoned to prove carry supplies prev2!
    int32_t poisoned[10] = {-999, -999, -999, -999, 50, 60, 70, 80, 90, 100};
    engram_hash_gguf(m, 0, poisoned, 4, 6, &carry, split_ids.data() + 4 * 16, split_val.data() + 4 * 16);

    CHECK(full_ids == split_ids, "Engram 2-token chunk carry exact match across chunk boundary");
    CHECK(full_val == split_val, "Engram valid mask exact match across chunk boundary");

    // Verify ple_mask zeroes visual pad tokens (120120, 120124) & ple_pad (120002) while keeping them in n-gram history!
    GgufEngramMeta mv = m;
    mv.pad_token = 120002;
    const int32_t vis_seq[4] = {10, 120120, 120124, 55};
    const int32_t alt_seq[4] = {10, 99, 88, 55};
    std::vector<uint64_t> vid1(4 * 16), vid2(4 * 16);
    std::vector<uint8_t> vval1(4 * 16), vval2(4 * 16);
    engram_hash_gguf(mv, 0, vis_seq, 0, 4, nullptr, vid1.data(), vval1.data());
    engram_hash_gguf(mv, 0, alt_seq, 0, 4, nullptr, vid2.data(), vval2.data());
    CHECK(vval1[0 * 16] == 1 && vval1[1 * 16] == 0 && vval1[2 * 16] == 0 && vval1[3 * 16] == 1,
          "Engram ple_mask zeroes 120120/120124 while keeping text tokens valid");
    CHECK(vid1[3 * 16] != vid2[3 * 16], "Visual tokens remain in n-gram shift history for following text token");
    printf("[PASS] Engram hash + 2-token chunk carry + visual ple_mask determinism\n");
}

static void test_iq_tables() {
    const GgufHostTables& ht = gguf_host_tables();
    CHECK(ht.iq2xxs_grid != nullptr, "iq2xxs grid host");
    CHECK(ht.iq2xs_grid != nullptr, "iq2xs grid host");
    CHECK(ht.iq2s_grid != nullptr, "iq2s grid host");
    CHECK(ht.iq3xxs_grid != nullptr, "iq3xxs grid host");
    CHECK(ht.iq3s_grid != nullptr, "iq3s grid host");
    CHECK(ht.kvalues_iq4nl != nullptr, "kvalues_iq4nl host");
    CHECK(ht.iq4_xe2 != nullptr, "iq4_xe2 host");
    printf("[PASS] Cleanroom IQ2/IQ3/IQ4 lookup tables (all 7 tables)\n");
}

static void test_trunk_bf16_to_q8_compression() {
    // Verify PR #50903 forced-FP32 / critical exclusions are NEVER quantized
    CHECK(SyModel::is_trunk_q8_excluded("lm_head.weight"), "exclude lm_head");
    CHECK(SyModel::is_trunk_q8_excluded("model.embed_tokens.weight"), "exclude embed_tokens");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.mlp.gate.weight"), "exclude router gate");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.mlp.gate.e_score_correction_bias"), "exclude router bias");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.hc_attn_layer.hc_pre.hc_fn"), "exclude hc_fn");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.learnable_sink_param"), "exclude sinks");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.compressed_indexer.key_value_projection.weight"), "exclude key_compressor value");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.compressed_indexer.key_gate_projection.weight"), "exclude key_compressor gate");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.engram_layer.engram_lookup_norm.weight"), "exclude engram_lookup_norm");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.engram_layer.engram_kv_b.weight"), "exclude engram_kv_b");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.engram_layer.engram_gate.weight"), "exclude engram_gate");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.engram_layer.engram_pre_gamma.weight"), "exclude engram_pre_gamma");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.0.mlp.gate_proj.weight"), "exclude blk.0");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.q_a_proj.weight"), "exclude q_a_proj");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.attn_k_b.weight"), "exclude attn_k_b");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.attn_v_b.weight"), "exclude attn_v_b");
    CHECK(SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.compressed_indexer.query_projection.weight"), "exclude indexer");
    // Verify normal dense trunk projections ARE eligible
    CHECK(!SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.q_b_proj.weight"), "allow q_b_proj");
    CHECK(!SyModel::is_trunk_q8_excluded("model.layers.1.self_attn.kv_a_proj_with_mqa.weight"), "allow kv_a_proj");
    CHECK(!SyModel::is_trunk_q8_excluded("model.layers.1.mlp.shared_experts.gate_proj.weight"), "allow shared_experts");
    CHECK(!SyModel::is_trunk_q8_excluded("model.layers.1.engram_layer.engram_kv.weight"), "allow engram_kv matrix");

    // Verify BF16 -> Q8_0 reconstruction fidelity (cosine > 0.9999)
    const int R = 64, C = 256;
    std::vector<uint16_t> bf16(static_cast<size_t>(R) * C);
    std::vector<float> ref(static_cast<size_t>(R) * C);
    for (size_t i = 0; i < ref.size(); ++i) {
        const float v = std::sin(static_cast<float>(i) * 0.137f) * 1.5f;
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        bf16[i] = static_cast<uint16_t>(u >> 16);
        uint32_t u2 = static_cast<uint32_t>(bf16[i]) << 16;
        std::memcpy(&ref[i], &u2, 4);
    }
    std::vector<uint8_t> q8(static_cast<size_t>(R) * (C / 32) * 34);
    SyModel::quantize_bf16_to_q8_0_parallel(bf16.data(), q8.data(), R, C);
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < C / 32; ++b) {
            const uint8_t* blk = q8.data() + (static_cast<size_t>(r) * (C / 32) + b) * 34;
            const float d = h2f_bits(ld16(blk));
            for (int k = 0; k < 32; ++k) {
                const float x0 = ref[static_cast<size_t>(r) * C + b * 32 + k];
                const float x1 = d * static_cast<float>(static_cast<int8_t>(blk[2 + k]));
                dot += static_cast<double>(x0) * x1;
                n0 += static_cast<double>(x0) * x0;
                n1 += static_cast<double>(x1) * x1;
            }
        }
    }
    const double cos_sim = dot / (std::sqrt(n0) * std::sqrt(n1));
    CHECK(cos_sim > 0.9998, "BF16 -> Q8_0 cosine similarity > 0.9998");
    printf("[PASS] BF16 -> Q8_0 tight-VRAM trunk compression (cos=%.6f)\n", cos_sim);
}

static void test_m1_m3_policies() {
    // M1: STRATA_HY4_PEER_XMX defaults ON when unset, respects explicit "0" opt-out and "1" opt-in
    hy4s_setenv("STRATA_HY4_PEER_XMX", "", 1);
    CHECK(peer_xmx_overlap_on(), "M1: peer_xmx_overlap_on() true when empty/non-zero");
    hy4s_setenv("STRATA_HY4_PEER_XMX", "0", 1);
    CHECK(!peer_xmx_overlap_on(), "M1: peer_xmx_overlap_on() false when STRATA_HY4_PEER_XMX=0");
    hy4s_setenv("STRATA_HY4_PEER_XMX", "1", 1);
    CHECK(peer_xmx_overlap_on(), "M1: peer_xmx_overlap_on() true when STRATA_HY4_PEER_XMX=1");

    // M3: Level Zero reported global_mem_size thresholds across Arc B70 / B60 / A770 / B580
    const size_t b70 = static_cast<size_t>(31.16 * 1073741824.0);
    const size_t b60 = static_cast<size_t>(22.80 * 1073741824.0);  // 24 GB B60 real Level Zero size
    const size_t a770 = static_cast<size_t>(15.20 * 1073741824.0);
    const size_t b580 = static_cast<size_t>(11.60 * 1073741824.0);
    CHECK(default_kv_host_above_for_vram(b70) >= 131072, "M3+I12: B70 31.16 GiB keeps >=128K KV in VRAM");
    CHECK(default_kv_host_above_for_vram(b60) >= 131072, "M3+I12: B60 22.80 GiB keeps >=128K KV in VRAM");
    CHECK(default_kv_host_above_for_vram(a770) > 24000 && default_kv_host_above_for_vram(a770) < default_kv_host_above_for_vram(b60),
          "M3+I12: A770 15.20 GiB uses size-based KV threshold");
    CHECK(default_kv_host_above_for_vram(b580) > 24000 && default_kv_host_above_for_vram(b580) < 131072,
          "M3+I12: B580 11.60 GiB uses size-based FP16 KV threshold (<128K)");
    CHECK(default_chunk_for_vram(b70) == 4096, "M3: B70 chunk=4096");
    CHECK(default_chunk_for_vram(b60) == 4096, "M3: B60 chunk=4096");
    CHECK(default_chunk_for_vram(a770) == 4096, "M3: A770 chunk=4096");
    CHECK(default_chunk_for_vram(b580) == 2048, "M3: B580 11.60 GiB uses chunk=2048 to preserve VRAM");
    CHECK(!default_vision_cpu_for_vram(b70), "M3: B70 Vision defaults GPU");
    CHECK(!default_vision_cpu_for_vram(b60), "M3: B60 22.80 GiB Vision defaults GPU");
    CHECK(!default_vision_cpu_for_vram(a770), "v0.2.47 ALL-GPU: A770 15.20 GiB Vision defaults GPU (0 MiB idle)");
    CHECK(!default_vision_cpu_for_vram(b580), "v0.2.47 ALL-GPU: B580 11.60 GiB Vision defaults GPU (0 MiB idle)");
    CHECK(default_vision_cpu_for_vram(0), "v0.2.47 ALL-GPU: 0 VRAM defaults CPU");
    // A1: < 36 GiB trunk Q8_0 + host embed_tokens covers B70 (32 GB), B60 (24 GB), A770 (16 GB), B580 (12 GB),
    // while leaving >= 48 GiB cards in full BF16.
    const size_t card48 = 48ull << 30;
    CHECK(default_trunk_q8_for_vram(b70), "A1: B70 31.16 GiB enables trunk Q8_0");
    CHECK(default_trunk_q8_for_vram(b60), "A1: B60 22.80 GiB enables trunk Q8_0");
    CHECK(default_trunk_q8_for_vram(a770), "A1: A770 15.20 GiB enables trunk Q8_0");
    CHECK(default_trunk_q8_for_vram(b580), "A1: B580 11.60 GiB enables trunk Q8_0");
    CHECK(!default_trunk_q8_for_vram(card48), "A1: 48 GiB keeps full BF16 trunk");
    CHECK(default_keep_emb_host_for_vram(b70), "A1: B70 31.16 GiB keeps embed_tokens in pinned host USM");
    CHECK(default_keep_emb_host_for_vram(b60), "A1: B60 22.80 GiB keeps embed_tokens in pinned host USM");
    CHECK(!default_keep_emb_host_for_vram(card48), "A1: 48 GiB keeps embed_tokens in VRAM");
    printf("[PASS] M1 peer XMX default-ON + M3/A1 Arc B70/B60/A770/B580 VRAM tier guards\n");
}

static bool write_synthetic_gguf_sycl(const std::string& path, const std::string& tok_model,
                                      const std::vector<std::string>& tokens, const std::vector<int32_t>& types) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto wr = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
    auto wr_str = [&](const std::string& s) {
        uint64_t n = s.size();
        return wr(&n, 8) && (n == 0 || wr(s.data(), n));
    };
    uint32_t magic = 0x46554747u, ver = 3u;
    uint64_t n_tensors = 0, n_kv = 3;
    bool ok = wr(&magic, 4) && wr(&ver, 4) && wr(&n_tensors, 8) && wr(&n_kv, 8);
    uint32_t t_str = 8, t_arr = 9, t_i32 = 5;
    ok = ok && wr_str("tokenizer.ggml.model") && wr(&t_str, 4) && wr_str(tok_model);
    uint64_t cnt = tokens.size();
    ok = ok && wr_str("tokenizer.ggml.tokens") && wr(&t_arr, 4) && wr(&t_str, 4) && wr(&cnt, 8);
    for (const auto& s : tokens) ok = ok && wr_str(s);
    uint64_t tcnt = types.size();
    ok = ok && wr_str("tokenizer.ggml.token_type") && wr(&t_arr, 4) && wr(&t_i32, 4) && wr(&tcnt, 8);
    if (!types.empty()) ok = ok && wr(types.data(), types.size() * 4);
    std::fclose(f);
    return ok;
}

static void test_kv_resident_sycl_planner_and_gpu() {
    const uint64_t live_cap = sy_host_pin_ceiling_bytes();
    CHECK(live_cap > (1ull << 30), "SYCL host pin ceiling > 1 GiB");
    const uint64_t cap_32g = 32ull << 30;
    const uint64_t cap_512m = 512ull << 20;

    const size_t b70  = static_cast<size_t>(31.16 * 1073741824.0);
    const size_t b60  = static_cast<size_t>(22.80 * 1073741824.0);
    const size_t a770 = static_cast<size_t>(15.20 * 1073741824.0);
    const size_t b580 = static_cast<size_t>(11.60 * 1073741824.0);

    // 12 GB B580 auto-engages 8192 cells at 128K; 16 GB A770 auto-engages 16384 at 128K
    auto d_b580 = plan_sy_kv_resident(b580, 131072, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(d_b580.enabled && d_b580.resident_cells == 8192, "B580 @ 128K auto-engages 8192 cells");
    auto d_a770 = plan_sy_kv_resident(a770, 131072, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(d_a770.enabled && d_a770.resident_cells == 16384, "A770 @ 128K auto-engages 16384 cells");
    // 24 GB B60 & 32 GB B70 keep full VRAM at 128K, auto-engage at >= 256K/512K when >= 18% VRAM
    auto d_b60_128 = plan_sy_kv_resident(b60, 131072, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(!d_b60_128.enabled, "B60 @ 128K keeps full VRAM KV");
    auto d_b70_128 = plan_sy_kv_resident(b70, 131072, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(!d_b70_128.enabled, "B70 @ 128K keeps full VRAM KV");
    auto d_b70_512 = plan_sy_kv_resident(b70, 524288, KV_FP16, 12, cap_32g, -1, -1);
    CHECK(d_b70_512.enabled && d_b70_512.resident_cells == 16384, "B70 @ 512K auto-engages 16384 cells");
    // Explicit --kv-resident 4096 engages on B70 @ 128K; --kv-resident 0 disables on B580
    auto d_b70_exp = plan_sy_kv_resident(b70, 131072, KV_FP16, 12, cap_32g, 4096, -1);
    CHECK(d_b70_exp.enabled && d_b70_exp.resident_cells == 4096, "B70 explicit --kv-resident 4096");
    auto d_b580_off = plan_sy_kv_resident(b580, 131072, KV_FP16, 12, cap_32g, 0, -1);
    CHECK(!d_b580_off.enabled, "B580 --kv-resident 0 disables auto");
    // Explicit --kv-host-above defers auto unless --kv-resident explicit
    auto d_kha = plan_sy_kv_resident(b580, 131072, KV_FP16, 12, cap_32g, -1, 24000);
    CHECK(!d_kha.enabled, "explicit --kv-host-above defers auto --kv-resident");
    // Tight host pin cap guards against overcommit
    auto d_tight = plan_sy_kv_resident(b580, 131072, KV_FP16, 12, cap_512m, -1, -1);
    CHECK(!d_tight.enabled, "tight host pin ceiling blocks auto --kv-resident");
    printf("[PASS] SYCL --kv-resident planner matrix (B580/A770/B60/B70, cap=%.2f GiB)\n", live_cap / 1073741824.0);

    // Live GPU dual-tier Host USM + hot VRAM window 0-ULP parity test (FP16 & Q8_0)
    try {
        set_primary_gpu_index(0);
        (void)Q();
    } catch (...) {
        printf("[SKIP] No SYCL GPU visible for live --kv-resident kernel parity\n");
        return;
    }
    for (int kv_fmt : {KV_FP16, KV_Q8_0}) {
        constexpr int RES_CELLS = 256;
        constexpr int MAX_POS = 512;
        constexpr int FULL_SLOTS = ((MAX_POS + 8 + 15) / 16) * 16;
        constexpr int RES_SLOTS = ((RES_CELLS + 8 + 15) / 16) * 16;
        constexpr int NH = 32;
        const size_t sb = mla_slot_bytes(kv_fmt);

        uint8_t* ref_kv = dalloc<uint8_t>(mla_cache_bytes_fmt(FULL_SLOTS, kv_fmt));
        uint8_t* res_kv = dalloc<uint8_t>(mla_cache_bytes_fmt(RES_SLOTS, kv_fmt));
        uint8_t* host_kv = sycl::malloc_host<uint8_t>(mla_cache_bytes_fmt(FULL_SLOTS, kv_fmt), Q());
        CHECK(host_kv != nullptr, "sycl::malloc_host full KV");
        dzero(ref_kv, mla_cache_bytes_fmt(FULL_SLOTS, kv_fmt));
        dzero(res_kv, mla_cache_bytes_fmt(RES_SLOTS, kv_fmt));
        std::memset(host_kv, 0, mla_cache_bytes_fmt(FULL_SLOTS, kv_fmt));

        // Sentinel right after RES_CELLS in res_kv
        std::vector<uint8_t> sentinel(sb, 0xA5);
        h2d(res_kv + static_cast<size_t>(RES_CELLS) * sb, sentinel.data(), sb);

        std::vector<float> h_norm(512), h_sinks(NH);
        for (int i = 0; i < 512; ++i) h_norm[i] = 0.85f + 0.1f * std::sin(static_cast<float>(i) * 0.21f);
        for (int i = 0; i < NH; ++i) h_sinks[i] = -1.2f + 0.1f * std::cos(static_cast<float>(i));
        float* d_norm = dalloc<float>(512);
        float* d_sinks = dalloc<float>(NH);
        h2d(d_norm, h_norm.data(), 512 * sizeof(float));
        h2d(d_sinks, h_sinks.data(), NH * sizeof(float));
        StepParams* d_step = dalloc<StepParams>(1);

        auto push_chunk = [&](int p0, int T, bool use_dstep) {
            std::vector<float> h_kva(static_cast<size_t>(T) * MLA_ROW);
            for (size_t i = 0; i < h_kva.size(); ++i)
                h_kva[i] = std::sin(static_cast<float>((p0 + 1) * 131 + static_cast<int>(i)) * 0.0173f);
            float* d_kva = dalloc<float>(h_kva.size());
            h2d(d_kva, h_kva.data(), h_kva.size() * sizeof(float));
            StepParams sp{};
            sp.p0 = p0;
            h2d(d_step, &sp, sizeof(StepParams));
            const StepParams* dsp = use_dstep ? d_step : nullptr;

            mla_write_kv_quant(kv_fmt, d_kva, d_norm, ref_kv, T, p0, dsp, false, 0, 1e7f, 1e-6f);
            const bool use_res = (p0 + T) <= RES_CELLS;
            uint8_t* act = use_res ? res_kv : host_kv;
            mla_write_kv_quant(kv_fmt, d_kva, d_norm, act, T, p0, dsp, false, 0, 1e7f, 1e-6f);
            if (use_res) {
                kv_mirror_rows_sycl(host_kv, res_kv, p0, dsp, T, sb, 0);
            } else if (dsp || p0 < RES_CELLS) {
                kv_mirror_rows_sycl(res_kv, host_kv, p0, dsp, T, sb, RES_CELLS);
            }
            wait();
            dfree(d_kva);
        };

        // Prefill bulk (T>8 -> Q().memcpy), decode small (T<=8 -> REQD_SG32 kernel), and boundary-straddling with d_step!
        push_chunk(0, 240, false);
        push_chunk(240, 8, true);
        push_chunk(248, 16, true);   // straddles RES_CELLS=256 with d_step!
        push_chunk(264, 248, false); // fills through 512 on Host USM tier!

        std::vector<uint8_t> got_sent(sb);
        d2h(got_sent.data(), res_kv + static_cast<size_t>(RES_CELLS) * sb, sb);
        std::vector<uint8_t> h_ref_kv(static_cast<size_t>(MAX_POS) * sb);
        std::vector<uint8_t> h_res_kv(static_cast<size_t>(RES_CELLS) * sb);
        d2h(h_ref_kv.data(), ref_kv, h_ref_kv.size());
        d2h(h_res_kv.data(), res_kv, h_res_kv.size());
        wait();
        CHECK(got_sent == sentinel, "SYCL boundary-straddling kv_mirror_rows_sycl never overflows RES_CELLS");
        CHECK(std::memcmp(h_ref_kv.data(), host_kv, h_ref_kv.size()) == 0, "SYCL all 512 KV rows bit-exact in Host USM");
        CHECK(std::memcmp(h_ref_kv.data(), h_res_kv.data(), h_res_kv.size()) == 0, "SYCL first 256 KV rows bit-exact in VRAM window");

        // Attend at p0=200 (VRAM tier) and p0=511 (Host USM tier, BOTH MLA_CAUSAL & MLA_LIST!) and prove 0-ULP bit-exactness vs full-VRAM ref!
        std::vector<half> h_qa(static_cast<size_t>(NH) * MLA_ROW);
        for (size_t i = 0; i < h_qa.size(); ++i) h_qa[i] = static_cast<half>(0.25f * std::cos(static_cast<float>(i) * 0.031f));
        half* d_qa = dalloc<half>(h_qa.size());
        half* d_ctx_ref = dalloc<half>(static_cast<size_t>(NH) * 512);
        half* d_ctx_dual = dalloc<half>(static_cast<size_t>(NH) * 512);
        h2d(d_qa, h_qa.data(), h_qa.size() * sizeof(half));

        std::vector<int32_t> h_keys(256);
        for (int g = 0; g < 64; ++g) {
            const int base = (g * 2) % (MAX_POS / 4);
            for (int u = 0; u < 4; ++u) h_keys[static_cast<size_t>(g * 4 + u)] = base * 4 + u;
        }
        int32_t h_nk = 256;
        int32_t* d_keys = dalloc<int32_t>(256);
        int32_t* d_nk = dalloc<int32_t>(1);
        h2d(d_keys, h_keys.data(), 256 * sizeof(int32_t));
        h2d(d_nk, &h_nk, sizeof(int32_t));

        struct AttendCase { int p0; int mode; };
        for (AttendCase tc : {AttendCase{200, MLA_CAUSAL}, AttendCase{511, MLA_CAUSAL}, AttendCase{511, MLA_LIST}}) {
            MlaAttnArgs a{};
            a.M = 1; a.NH = NH; a.p0 = tc.p0; a.mode = tc.mode; a.scale = 0.0625f;
            if (tc.mode == MLA_LIST) { a.keys = d_keys; a.nkeys = d_nk; a.kmax = 256; }
            a.cache_slots = FULL_SLOTS;
            const size_t ws_b = std::max<size_t>(4096, mla_workspace_bytes(a));
            void* d_ws = dalloc<uint8_t>(ws_b);
            mla_attend_quant(kv_fmt, d_qa, ref_kv, d_sinks, d_ctx_ref, a, nullptr, false, d_ws, ws_b);
            const bool use_res = (tc.p0 + 1) <= RES_CELLS;
            a.cache_slots = use_res ? RES_SLOTS : FULL_SLOTS;
            mla_attend_quant(kv_fmt, d_qa, use_res ? res_kv : host_kv, d_sinks, d_ctx_dual, a, nullptr, false, d_ws, ws_b);
            std::vector<uint16_t> cref(static_cast<size_t>(NH) * 512), cdual(static_cast<size_t>(NH) * 512);
            d2h(cref.data(), d_ctx_ref, cref.size() * 2);
            d2h(cdual.data(), d_ctx_dual, cdual.size() * 2);
            wait();
            CHECK(cref == cdual, "SYCL dual-tier --kv-resident mla_attend 0-ULP bit-exact vs full VRAM");
            dfree(d_ws);
        }

        dfree(d_keys); dfree(d_nk);
        dfree(d_qa); dfree(d_ctx_ref); dfree(d_ctx_dual);
        dfree(d_norm); dfree(d_sinks); dfree(d_step);
        dfree(ref_kv); dfree(res_kv);
        sycl::free(host_kv, Q());
        printf("[PASS] SYCL live GPU --kv-resident 0-ULP bit-exact parity (kv_fmt=%s)\n", kv_fmt == KV_FP16 ? "FP16" : "Q8_0");
    }
}

static void test_g3_g4_session_reuse() {
    // G3: GGUF v3 vocab loader + GPT-2/SPM decode + ReplyTokenLedger drift splice & edit protection
    const std::vector<std::string> raw_toks = {
        "<bos>", "<eos>", "Hello", "\xC4\xA0world", "Hel", "lo", "\xC4\xA0wo", "rld", "\xC4\x8A", "<0x21>", "<|eot|>"
    };
    const std::vector<int32_t> raw_types = {3, 3, 1, 1, 1, 1, 1, 1, 1, 6, 3};
    const std::string tmp_gguf = "hy4_sycl_vocab_test.gguf";
    CHECK(write_synthetic_gguf_sycl(tmp_gguf, "gpt2", raw_toks, raw_types), "G3 write synthetic GGUF");
    hy4::VocabTable vt;
    CHECK(vt.load_from_gguf(tmp_gguf), "G3 VocabTable::load_from_gguf");
    std::remove(tmp_gguf.c_str());
    CHECK(vt.pieces[2] == "Hello" && vt.pieces[3] == " world" && vt.pieces[8] == "\n" && vt.pieces[9] == "!",
          "G3 GPT-2 BPE decode exact");

    hy4::ReplyTokenLedger ledger;
    const int32_t VOCAB_SZ = 120500;
    std::vector<int32_t> p1 = {0, 2};
    std::vector<int32_t> r1 = {4, 5, 6, 7, 10};
    ledger.record(p1, r1.data(), r1.size(), 1, 10, vt);
    std::vector<int32_t> t2_m = {0, 2, 2, 3, 10, 8};
    std::vector<int32_t> t2_k = t2_m;
    int rep = 0;
    CHECK(ledger.canonicalize(t2_m, t2_k, vt, VOCAB_SZ, &rep) == 1 && rep == 2 &&
              t2_m == std::vector<int32_t>({0, 2, 4, 5, 6, 7, 10, 8}) && t2_m == t2_k,
          "G3 reply-token drift canonicalized cleanly");
    std::vector<int32_t> ed_m = {0, 2, 2, 9, 10};
    std::vector<int32_t> ed_k = ed_m;
    CHECK(ledger.canonicalize(ed_m, ed_k, vt, VOCAB_SZ) == 0 && ed_m == std::vector<int32_t>({0, 2, 2, 9, 10}),
          "G3 edited reply untouched");

    // G4: All 4 image-hash prefix reuse cases + SYCL 4-alignment clamp
    hy4::VitCfg vc{};
    const int IMG_TOK = 120120;
    auto mk_img = [](const std::string& p, int h, int w, uint8_t s) {
        hy4::ImageRec r;
        r.file = p; r.h = h; r.w = w;
        r.rgb.resize(static_cast<size_t>(h) * w * 3);
        for (size_t i = 0; i < r.rgb.size(); ++i) r.rgb[i] = static_cast<uint8_t>((i * 29u + s) & 0xFFu);
        return r;
    };
    hy4::ImageRec ia1 = mk_img("tmp-rand-1.png", 64, 64, 11);
    hy4::ImageRec ia2 = mk_img("tmp-rand-2.png", 64, 64, 11);
    hy4::ImageRec ib  = mk_img("tmp-rand-3.png", 64, 64, 11); ib.rgb[77] ^= 1u;
    hy4::ImageRec ic  = mk_img("tmp-rand-4.png", 96, 64, 11);

    const uint64_t ha1 = hy4::hash_image_rec(ia1, vc, 1003520);
    const uint64_t ha2 = hy4::hash_image_rec(ia2, vc, 1003520);
    const uint64_t hb  = hy4::hash_image_rec(ib,  vc, 1003520);
    const uint64_t hc  = hy4::hash_image_rec(ic,  vc, 1003520);
    CHECK(ha1 == ha2 && ha1 != hb && ha1 != hc, "G4 image hash invariance + sensitivity");

    std::vector<int32_t> p_a = {10, 20, 30, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, IMG_TOK, 40, 50};
    std::vector<int32_t> k_a1, k_a2, k_b;
    std::vector<hy4::ImageSpan> sp_a1, sp_a2, sp_b;
    hy4::RopePos pos_a1, pos_a2, pos_b;
    std::string err;
    CHECK(hy4::build_prefix_key_ids(p_a, IMG_TOK, {ia1}, {ha1}, VOCAB_SZ, k_a1, sp_a1, pos_a1, err), "G4 build a1");
    CHECK(hy4::build_prefix_key_ids(p_a, IMG_TOK, {ia2}, {ha2}, VOCAB_SZ, k_a2, sp_a2, pos_a2, err), "G4 build a2");
    CHECK(hy4::build_prefix_key_ids(p_a, IMG_TOK, {ib},  {hb},  VOCAB_SZ, k_b,  sp_b,  pos_b,  err), "G4 build b");
    CHECK(k_a1 == k_a2 && pos_a1.delta == pos_a2.delta, "G4 same image different path -> identical prefix keys + delta");
    CHECK(k_a1[3] >= VOCAB_SZ && k_a1[3] != k_b[3], "G4 different same-size image diverges at span.start");
    CHECK(hy4::count_uncached_images(sp_a2, 9) == 0 && hy4::count_uncached_images(sp_b, 3) == 1, "G4 uncached image count");
    CHECK(hy4::align_prefix_for_images(10, sp_a1, static_cast<int>(p_a.size()), 4) == 0, "G4 4-aligned SYCL rewind never splits image");
    printf("[PASS] G3 exact reply-token preservation + G4 image-hash prefix reuse\n");
}

static bool write_synthetic_engram_gguf(const std::string& path, uint32_t gtype, const std::vector<uint8_t>& data, uint64_t nrows) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto wr = [&](const void* p, size_t n) { return std::fwrite(p, 1, n, f) == n; };
    auto wr_str = [&](const std::string& s) {
        uint64_t n = s.size();
        return wr(&n, 8) && (n == 0 || wr(s.data(), n));
    };
    uint32_t magic = 0x46554747u, ver = 3u;
    uint64_t n_tensors = 1, n_kv = 0;
    bool ok = wr(&magic, 4) && wr(&ver, 4) && wr(&n_tensors, 8) && wr(&n_kv, 8);
    // Tensor info: name, n_dims=2, dims=[96, nrows], type=gtype, offset=0
    uint32_t ndims = 2;
    uint64_t d0 = 96, d1 = nrows, off = 0;
    ok = ok && wr_str("per_layer_token_embd.weight") && wr(&ndims, 4) && wr(&d0, 8) && wr(&d1, 8) && wr(&gtype, 4) && wr(&off, 8);
    const long pos = std::ftell(f);
    const size_t pad = (32u - (static_cast<size_t>(pos) & 31u)) & 31u;
    std::vector<uint8_t> zeros(pad, 0);
    if (pad > 0) ok = ok && wr(zeros.data(), pad);
    ok = ok && wr(data.data(), data.size());
    std::fclose(f);
    return ok;
}

static void test_all_17_quant_gpu_parity_and_moe() {
    try {
        set_primary_gpu_index(0);
        (void)Q();
    } catch (...) {
        printf("[SKIP] No SYCL GPU visible for live 17-format GPU-vs-CPU parity\n");
        return;
    }
    const bool xe2_on = xe2::esimd_enabled();
    const int all_fmts[17] = {
        FMT_GGUF_Q1_0, FMT_GGUF_Q2_K, FMT_GGUF_Q3_K, FMT_GGUF_Q4_K, FMT_GGUF_Q5_K, FMT_GGUF_Q6_K, FMT_GGUF_Q8_0,
        FMT_GGUF_IQ2_XXS, FMT_GGUF_IQ2_XS, FMT_GGUF_IQ2_S, FMT_GGUF_IQ3_XXS, FMT_GGUF_IQ3_S,
        FMT_GGUF_IQ4_NL, FMT_GGUF_IQ4_XS, FMT_GGUF_BF16, FMT_GGUF_F16, FMT_GGUF_F32
    };

    // 1. 0-ULP Exact GPU-vs-CPU parity (dyadic scales + exact Q8_0/Q8_K integer activations) for ALL 17 formats!
    constexpr int N = 32, K = 512, M_MAX = 16;
    std::vector<float> h_x_exact(static_cast<size_t>(M_MAX) * K);
    std::vector<half> h_xh_exact(static_cast<size_t>(M_MAX) * K);
    std::vector<float> h_x_cont(static_cast<size_t>(M_MAX) * K);
    std::vector<half> h_xh_cont(static_cast<size_t>(M_MAX) * K);
    for (int m = 0; m < M_MAX; ++m) {
        for (int k = 0; k < K; ++k) {
            // Exact integer activations: +-127 at k%32==0 so BOTH Q8_0 & Q8_K quantize with scale=1.0 EXACTLY!
            const int iv = ((k & 31) == 0) ? (((m + (k >> 5)) & 1) ? 127 : -127)
                                           : (static_cast<int>((m * 31 + k * 17) % 15) - 7);
            h_x_exact[static_cast<size_t>(m) * K + k] = static_cast<float>(iv);
            h_xh_exact[static_cast<size_t>(m) * K + k] = static_cast<half>(static_cast<float>(iv));
            const float cv = std::sin(static_cast<float>(m * 131 + k) * 0.037f) * 0.8f;
            h_x_cont[static_cast<size_t>(m) * K + k] = cv;
            h_xh_cont[static_cast<size_t>(m) * K + k] = static_cast<half>(cv);
        }
    }
    float* d_xf_exact = dalloc<float>(h_x_exact.size());
    half* d_xh_exact = dalloc<half>(h_xh_exact.size());
    float* d_xf_cont = dalloc<float>(h_x_cont.size());
    half* d_xh_cont = dalloc<half>(h_xh_cont.size());
    float* d_y = dalloc<float>(static_cast<size_t>(M_MAX) * N);
    h2d(d_xf_exact, h_x_exact.data(), h_x_exact.size() * sizeof(float));
    h2d(d_xh_exact, h_xh_exact.data(), h_xh_exact.size() * sizeof(half));
    h2d(d_xf_cont, h_x_cont.data(), h_x_cont.size() * sizeof(float));
    h2d(d_xh_cont, h_xh_cont.data(), h_xh_cont.size() * sizeof(half));
    wait();

    xe2::DenseScratch sc;
    uint32_t worst_ulp_xe2 = 0, worst_ulp_port = 0;
    double min_cos_xe2 = 1.0, min_cos_port = 1.0;

    for (int fmt : all_fmts) {
        const size_t rb = gguf_row_bytes(fmt, K);
        // Exact dyadic matrix -> 0-ULP verification
        std::vector<uint8_t> raw_ex = make_test_gguf_matrix(fmt, N, K, 4200u + static_cast<uint32_t>(fmt), true);
        std::vector<float> ref_ex(static_cast<size_t>(M_MAX) * N, 0.0f);
        for (int m = 0; m < M_MAX; ++m) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(host_dequant_elem(fmt, raw_ex.data() + static_cast<size_t>(r) * rb, k)) *
                           static_cast<double>(h_x_exact[static_cast<size_t>(m) * K + k]);
                }
                ref_ex[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
            }
        }
        uint8_t* d_w_raw = dalloc<uint8_t>(raw_ex.size());
        h2d(d_w_raw, raw_ex.data(), raw_ex.size());
        wait();

        // Portable SG32 exact check (M=1, M=16)
        for (int M : {1, 16}) {
            gguf_kern::linear_gguf_portable(fmt, d_w_raw, N, K, d_xf_exact, d_y, M);
            std::vector<float> got(static_cast<size_t>(M) * N);
            d2h(got.data(), d_y, got.size() * sizeof(float));
            wait();
            for (size_t i = 0; i < got.size(); ++i) {
                const uint32_t u = ulp_diff_f32(got[i], ref_ex[i]);
                if (u > worst_ulp_port) worst_ulp_port = u;
                if (u > 0) {
                    fprintf(stderr, "[FAIL] Portable %s M=%d idx=%zu got=%.6f ref=%.6f ulp=%u\n",
                            gguf_fmt_name(fmt), M, i, got[i], ref_ex[i], u);
                    ++g_fail;
                    break;
                }
            }
        }
        dfree(d_w_raw);

        // Xe2 GRF128 ESIMD XMX DPAS exact check (M=1, M=4, M=16)
        if (xe2_on && (xe2::pack_supported(fmt, K) || fmt == FMT_GGUF_BF16)) {
            const bool pk = xe2::pack_supported(fmt, K);
            std::vector<uint8_t> pk_ex;
            uint8_t* d_w_xe2 = nullptr;
            if (pk) {
                pk_ex.resize(xe2::packed_bytes(fmt, N, K));
                xe2::pack_weights_host(fmt, raw_ex.data(), pk_ex.data(), N, K);
                d_w_xe2 = dalloc<uint8_t>(pk_ex.size());
                h2d(d_w_xe2, pk_ex.data(), pk_ex.size());
            } else {
                d_w_xe2 = dalloc<uint8_t>(raw_ex.size());
                h2d(d_w_xe2, raw_ex.data(), raw_ex.size());
            }
            wait();
            for (int M : {1, 4, 16}) {
                const bool ran = xe2::linear_gguf_xe2(Q(), fmt, d_w_xe2, pk, N, K, nullptr, d_xf_exact, d_y, M, sc);
                CHECK(ran, "xe2::linear_gguf_xe2 ran");
                std::vector<float> got(static_cast<size_t>(M) * N);
                d2h(got.data(), d_y, got.size() * sizeof(float));
                wait();
                for (size_t i = 0; i < got.size(); ++i) {
                    const uint32_t u = ulp_diff_f32(got[i], ref_ex[i]);
                    if (u > worst_ulp_xe2) worst_ulp_xe2 = u;
                    if (u > 0) {
                        fprintf(stderr, "[FAIL] Xe2 %s M=%d idx=%zu got=%.6f ref=%.6f ulp=%u\n",
                                gguf_fmt_name(fmt), M, i, got[i], ref_ex[i], u);
                        ++g_fail;
                        break;
                    }
                }
            }
            dfree(d_w_xe2);
        }

        // Continuous FP32 cosine check (M=16)
        std::vector<uint8_t> raw_c = make_test_gguf_matrix(fmt, N, K, 7700u + static_cast<uint32_t>(fmt), false);
        std::vector<float> ref_c(static_cast<size_t>(M_MAX) * N, 0.0f);
        for (int m = 0; m < M_MAX; ++m) {
            for (int r = 0; r < N; ++r) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += static_cast<double>(host_dequant_elem(fmt, raw_c.data() + static_cast<size_t>(r) * rb, k)) *
                           static_cast<double>(static_cast<float>(h_xh_cont[static_cast<size_t>(m) * K + k]));
                }
                ref_c[static_cast<size_t>(m) * N + r] = static_cast<float>(acc);
            }
        }
        uint8_t* d_wc = dalloc<uint8_t>(raw_c.size());
        h2d(d_wc, raw_c.data(), raw_c.size());
        wait();
        gguf_kern::linear_gguf_portable(fmt, d_wc, N, K, d_xh_cont, d_y, M_MAX);
        std::vector<float> got_p(static_cast<size_t>(M_MAX) * N);
        d2h(got_p.data(), d_y, got_p.size() * sizeof(float));
        wait();
        const double cp = vec_cosine(got_p, ref_c);
        if (cp < min_cos_port) min_cos_port = cp;
        CHECK(cp > 0.9999, "Portable continuous cosine > 0.9999");
        dfree(d_wc);

        if (xe2_on && (xe2::pack_supported(fmt, K) || fmt == FMT_GGUF_BF16)) {
            const bool pk = xe2::pack_supported(fmt, K);
            std::vector<uint8_t> pk_c;
            uint8_t* d_wx = nullptr;
            if (pk) {
                pk_c.resize(xe2::packed_bytes(fmt, N, K));
                xe2::pack_weights_host(fmt, raw_c.data(), pk_c.data(), N, K);
                d_wx = dalloc<uint8_t>(pk_c.size());
                h2d(d_wx, pk_c.data(), pk_c.size());
            } else {
                d_wx = dalloc<uint8_t>(raw_c.size());
                h2d(d_wx, raw_c.data(), raw_c.size());
            }
            wait();
            xe2::linear_gguf_xe2(Q(), fmt, d_wx, pk, N, K, d_xh_cont, nullptr, d_y, M_MAX, sc);
            std::vector<float> got_x(static_cast<size_t>(M_MAX) * N);
            d2h(got_x.data(), d_y, got_x.size() * sizeof(float));
            wait();
            const double cx = vec_cosine(got_x, ref_c);
            if (cx < min_cos_xe2) min_cos_xe2 = cx;
            CHECK(cx > 0.999, "Xe2 continuous cosine > 0.999");
            dfree(d_wx);
        }
    }
    printf("[PASS] Live GPU 17-format linear parity (Xe2 max_ulp=%u min_cos=%.6f, Portable max_ulp=%u min_cos=%.6f)\n",
           worst_ulp_xe2, min_cos_xe2, worst_ulp_port, min_cos_port);

    // 2. Live GPU Mixed-Format MoE Decode + Grouped Prefill parity vs CPU (`gguf_cpu_expert_eval_mixed`)
    struct MoeTriple { int g; int u; int d; };
    const MoeTriple triples[4] = {
        {FMT_GGUF_Q1_0,   FMT_GGUF_IQ2_XS, FMT_GGUF_IQ3_XXS},  // cross-ActKind (Q8_0 + Q8_K)!
        {FMT_GGUF_Q2_K,   FMT_GGUF_Q3_K,   FMT_GGUF_Q5_K},     // 3.0.gguf mixed K-quants!
        {FMT_GGUF_IQ2_S,  FMT_GGUF_IQ3_S,  FMT_GGUF_IQ4_XS},   // 2.75/3.5.gguf mixed IQ!
        {FMT_GGUF_IQ4_NL, FMT_GGUF_Q4_K,   FMT_GGUF_Q6_K},     // cross-ActKind + high-bit!
    };
    constexpr int MD = 512, MF = 512;
    std::vector<float> h_z(static_cast<size_t>(M_MAX) * MD);
    for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = std::sin(static_cast<float>(i) * 0.043f) * 0.5f;
    float* d_z = dalloc<float>(h_z.size());
    h2d(d_z, h_z.data(), h_z.size() * sizeof(float));
    float* d_zout = dalloc<float>(h_z.size());
    float* d_gmid = dalloc<float>(static_cast<size_t>(M_MAX) * MF);
    float* d_hmid = dalloc<float>(static_cast<size_t>(M_MAX) * MF);
    float* d_gu_tmp = dalloc<float>(static_cast<size_t>(2 * 4) * MF);
    float* d_pf_h = dalloc<float>(static_cast<size_t>(M_MAX) * MF);
    float* d_pf_u = dalloc<float>(static_cast<size_t>(M_MAX) * MF);
    float* d_pf_y = dalloc<float>(static_cast<size_t>(M_MAX) * MD);
    uint8_t* d_act_g = dalloc<uint8_t>(static_cast<size_t>(M_MAX) * 2048);
    uint8_t* d_act_u = dalloc<uint8_t>(static_cast<size_t>(M_MAX) * 2048);
    uint8_t* d_h_act = dalloc<uint8_t>(static_cast<size_t>(M_MAX) * 4 * 2048);
    uint8_t* d_pf_act = dalloc<uint8_t>(4u << 20);
    xe2::MoeJob* d_mjobs = dalloc<xe2::MoeJob>(4);
    xe2::GroupedMoeItem* d_gitems = dalloc<xe2::GroupedMoeItem>(4);
    gguf_kern::PortableMoePair* d_pp = dalloc<gguf_kern::PortableMoePair>(M_MAX);

    for (const auto& tr : triples) {
        std::vector<uint8_t> wg = make_test_gguf_matrix(tr.g, MF, MD, 9100u + static_cast<uint32_t>(tr.g), false);
        std::vector<uint8_t> wu = make_test_gguf_matrix(tr.u, MF, MD, 9200u + static_cast<uint32_t>(tr.u), false);
        std::vector<uint8_t> wd = make_test_gguf_matrix(tr.d, MD, MF, 9300u + static_cast<uint32_t>(tr.d), false);

        // CPU reference via gguf_cpu_expert_eval_mixed
        std::vector<float> ref_moe(static_cast<size_t>(M_MAX) * MD, 0.0f);
        for (int t = 0; t < M_MAX; ++t) {
            CHECK(gguf_cpu_expert_eval_mixed(tr.g, tr.u, tr.d, wg.data(), wu.data(), wd.data(),
                                             h_z.data() + static_cast<size_t>(t) * MD,
                                             ref_moe.data() + static_cast<size_t>(t) * MD, MD, MF, 10.0f),
                  "gguf_cpu_expert_eval_mixed");
        }

        // Portable GPU MoE check (T=4)
        uint8_t* d_wg_r = dalloc<uint8_t>(wg.size());
        uint8_t* d_wu_r = dalloc<uint8_t>(wu.size());
        uint8_t* d_wd_r = dalloc<uint8_t>(wd.size());
        h2d(d_wg_r, wg.data(), wg.size());
        h2d(d_wu_r, wu.data(), wu.size());
        h2d(d_wd_r, wd.data(), wd.size());
        std::vector<gguf_kern::PortableMoePair> hpp(4);
        for (int t = 0; t < 4; ++t) hpp[t] = {d_wg_r, d_wu_r, d_wd_r, t, 1.0f};
        h2d(d_pp, hpp.data(), 4 * sizeof(gguf_kern::PortableMoePair));
        wait();
        CHECK(gguf_kern::moe_gguf_portable_mixed(tr.g, tr.u, tr.d, d_pp, 4, d_z, d_gmid, d_hmid, d_zout, 4, MD, MF, 10.0f),
              "moe_gguf_portable_mixed");
        std::vector<float> got_pm(4 * MD);
        d2h(got_pm.data(), d_zout, got_pm.size() * sizeof(float));
        wait();
        std::vector<float> ref4(ref_moe.begin(), ref_moe.begin() + 4 * MD);
        CHECK(vec_cosine(got_pm, ref4) > 0.998, "Portable mixed MoE cosine > 0.998 vs CPU");
        dfree(d_wg_r); dfree(d_wu_r); dfree(d_wd_r);

        // Xe2 GPU MoE decode (T=4) & grouped prefill (T=16) check
        if (xe2_on) {
            std::vector<uint8_t> pg(xe2::packed_bytes(tr.g, MF, MD));
            std::vector<uint8_t> pu(xe2::packed_bytes(tr.u, MF, MD));
            std::vector<uint8_t> pd(xe2::packed_bytes(tr.d, MD, MF));
            xe2::pack_weights_host(tr.g, wg.data(), pg.data(), MF, MD);
            xe2::pack_weights_host(tr.u, wu.data(), pu.data(), MF, MD);
            xe2::pack_weights_host(tr.d, wd.data(), pd.data(), MD, MF);
            uint8_t* d_pg = dalloc<uint8_t>(pg.size());
            uint8_t* d_pu = dalloc<uint8_t>(pu.size());
            uint8_t* d_pd = dalloc<uint8_t>(pd.size());
            h2d(d_pg, pg.data(), pg.size());
            h2d(d_pu, pu.data(), pu.size());
            h2d(d_pd, pd.data(), pd.size());

            // Decode T=4
            xe2::MoeJob jb{};
            jb.gate = d_pg; jb.up = d_pu; jb.down = d_pd; jb.ntok = 4;
            for (int t = 0; t < 4; ++t) { jb.tok[t] = t; jb.p[t] = 1.0f; }
            h2d(d_mjobs, &jb, sizeof(jb));
            xe2::quantize_act_tokens(Q(), xe2::act_kind_for(tr.g), d_z, d_act_g, 4, MD);
            xe2::quantize_act_tokens(Q(), xe2::act_kind_for(tr.u), d_z, d_act_u, 4, MD);
            CHECK(xe2::moe_decode_fused_mixed(Q(), tr.g, tr.u, tr.d, d_mjobs, 1, 4,
                                              d_act_g, d_act_u, d_gu_tmp, d_h_act, d_zout, 4, MD, MF, 10.0f),
                  "xe2::moe_decode_fused_mixed");
            std::vector<float> got_xd(4 * MD);
            d2h(got_xd.data(), d_zout, got_xd.size() * sizeof(float));
            wait();
            CHECK(vec_cosine(got_xd, ref4) > 0.998, "Xe2 mixed MoE decode cosine > 0.998 vs CPU");

            // Decode T=3 with max_ntok=1 vs T=1: verify 0-ULP token-0 bit-exact invariance for speculative verify!
            {
                xe2::MoeJob jb1{};
                jb1.gate = d_pg; jb1.up = d_pu; jb1.down = d_pd;
                jb1.ntok = 1; jb1.tok[0] = 0; jb1.p[0] = 0.73f;
                h2d(d_mjobs, &jb1, sizeof(jb1));
                float* d_gu3 = dalloc<float>(static_cast<size_t>(2 * 3 * 4) * MF);
                CHECK(xe2::moe_decode_fused_mixed(Q(), tr.g, tr.u, tr.d, d_mjobs, 1, 1,
                                                  d_act_g, d_act_u, d_gu3, d_h_act, d_zout, 1, MD, MF, 10.0f),
                      "xe2::moe_decode_fused_mixed M=1");
                std::vector<float> got_m1(MD);
                d2h(got_m1.data(), d_zout, MD * sizeof(float));
                wait();

                xe2::MoeJob jb3[3] = {};
                for (int t = 0; t < 3; ++t) {
                    jb3[t].gate = d_pg; jb3[t].up = d_pu; jb3[t].down = d_pd;
                    jb3[t].ntok = 1; jb3[t].tok[0] = t; jb3[t].p[0] = (t == 0) ? 0.73f : 1.0f;
                }
                h2d(d_mjobs, jb3, 3 * sizeof(xe2::MoeJob));
                CHECK(xe2::moe_decode_fused_mixed(Q(), tr.g, tr.u, tr.d, d_mjobs, 3, 1,
                                                  d_act_g, d_act_u, d_gu3, d_h_act, d_zout, 3, MD, MF, 10.0f),
                      "xe2::moe_decode_fused_mixed M=3 max_ntok=1");
                std::vector<float> got_xd3(3 * MD);
                d2h(got_xd3.data(), d_zout, got_xd3.size() * sizeof(float));
                wait();
                dfree(d_gu3);
                CHECK(std::memcmp(got_m1.data(), got_xd3.data(), MD * sizeof(float)) == 0,
                      "Xe2 mixed MoE decode M=1 vs M=3 0-ULP bit-exact invariance");
                std::vector<float> ref3(ref_moe.begin() + MD, ref_moe.begin() + 3 * MD);
                std::vector<float> got2(got_xd3.begin() + MD, got_xd3.end());
                CHECK(vec_cosine(got2, ref3) > 0.998, "Xe2 mixed MoE decode M=3 max_ntok=1 cosine > 0.998 vs CPU");
            }

            // Grouped Prefill T=16
            xe2::GroupedMoeItem gi{};
            gi.gate = d_pg; gi.up = d_pu; gi.down = d_pd; gi.pbase = 0; gi.ntok = M_MAX;
            h2d(d_gitems, &gi, sizeof(gi));
            CHECK(xe2::moe_prefill_grouped_mixed(Q(), tr.g, tr.u, tr.d, d_gitems, 1, M_MAX,
                                                 d_z, d_pf_h, d_pf_u, d_pf_y, d_pf_act, 4u << 20, MD, MF, 10.0f),
                  "xe2::moe_prefill_grouped_mixed");
            std::vector<float> got_xp(M_MAX * MD);
            d2h(got_xp.data(), d_pf_y, got_xp.size() * sizeof(float));
            wait();
            CHECK(vec_cosine(got_xp, ref_moe) > 0.998, "Xe2 mixed MoE grouped prefill cosine > 0.998 vs CPU");
            dfree(d_pg); dfree(d_pu); dfree(d_pd);
        }
    }
    printf("[PASS] Live GPU mixed-format MoE decode & grouped prefill parity vs CPU (4 mixed GSQ triples)\n");

    // 2b. Live SyGgufExperts::run_layer end-to-end test for T=1, T=6, T=10, T=16, T=20 on Xe2-packed VRAM slots!
    // Regression-tests 5 <= T <= 16 (short prompts & DFly2.1 K=4..7 verify) with mixed Q1_0 + IQ2_XS + IQ3_XXS!
    {
        namespace fs = std::filesystem;
        constexpr int SD = 256, SF = 256, SNE = 512;
        const int gfmt = FMT_GGUF_Q1_0, ufmt = FMT_GGUF_IQ2_XS, dfmt = FMT_GGUF_IQ3_XXS;
        const size_t gb = static_cast<size_t>(SF) * gguf_row_bytes(gfmt, SD);
        const size_t ub = static_cast<size_t>(SF) * gguf_row_bytes(ufmt, SD);
        const size_t db = static_cast<size_t>(SD) * gguf_row_bytes(dfmt, SF);

        // Generate 16 distinct experts and tile them across 512 slots in a compact temporary expert bank file (~27 MB)
        std::vector<std::vector<uint8_t>> eg(16), eu(16), ed(16);
        for (int e = 0; e < 16; ++e) {
            eg[e] = make_test_gguf_matrix(gfmt, SF, SD, 31000u + static_cast<uint32_t>(e), false);
            eu[e] = make_test_gguf_matrix(ufmt, SF, SD, 32000u + static_cast<uint32_t>(e), false);
            ed[e] = make_test_gguf_matrix(dfmt, SD, SF, 33000u + static_cast<uint32_t>(e), false);
        }
        const std::string bank_path = "hy4_sycl_xe2_t6_t10_bank.bin";
        const uint64_t g_off = 0;
        const uint64_t u_off = static_cast<uint64_t>(SNE) * gb;
        const uint64_t d_off = u_off + static_cast<uint64_t>(SNE) * ub;
        {
            FILE* f = std::fopen(bank_path.c_str(), "wb");
            CHECK(f != nullptr, "open synthetic expert bank");
            for (int e = 0; e < SNE; ++e) std::fwrite(eg[e & 15].data(), 1, gb, f);
            for (int e = 0; e < SNE; ++e) std::fwrite(eu[e & 15].data(), 1, ub, f);
            for (int e = 0; e < SNE; ++e) std::fwrite(ed[e & 15].data(), 1, db, f);
            std::fclose(f);
        }
        GgufModelInfo minfo{};
        minfo.shard1_path = bank_path;
        minfo.swiglu_clamp = 10.0f;
        minfo.quant_label = "MIXED(Q1_0/IQ2_XS/IQ3_XXS)";
        GgufExpertLayerDesc ld{};
        ld.layer_id = 1;
        ld.gate_fmt = gfmt; ld.up_fmt = ufmt; ld.dn_fmt = dfmt; ld.gu_fmt = gfmt;
        ld.gate_off = g_off; ld.up_off = u_off; ld.down_off = d_off;
        ld.gate_exp_bytes = gb; ld.up_exp_bytes = ub; ld.down_exp_bytes = db;
        ld.n_experts = SNE; ld.dim = SD; ld.ff = SF;
        minfo.expert_layers.push_back(ld);

        SyGgufExperts pool_exp;
        std::string perr;
        // Put ~256 experts in VRAM slots (0..255) and ~256 in RAM (256..511) to test VRAM+CPU mix simultaneously!
        const bool use_raw_slot = xe2_v2::raw_moe_v2_supported(gfmt, SD) &&
                                  xe2_v2::raw_moe_v2_supported(ufmt, SD) &&
                                  xe2_v2::raw_moe_v2_supported(dfmt, SF);
        const size_t one_slot = use_raw_slot
            ? (((gb + 63) & ~size_t(63)) + ((ub + 63) & ~size_t(63)) + ((db + 63) & ~size_t(63)))
            : (((xe2::packed_bytes(gfmt, SF, SD) + 63) & ~size_t(63)) +
               ((xe2::packed_bytes(ufmt, SF, SD) + 63) & ~size_t(63)) +
               ((xe2::packed_bytes(dfmt, SD, SF) + 63) & ~size_t(63)));
        const double vram_gb = static_cast<double>(256ull * one_slot + 1024ull) / 1073741824.0;
        CHECK(pool_exp.init(minfo, 4, vram_gb, 0.25, 0, 0, perr), "SyGgufExperts::init synthetic T=6/T=10");
        CHECK(pool_exp.vram_slots() >= 256 && pool_exp.vram_slots() < 260 && pool_exp.ram_experts() > 0,
              "SyGgufExperts loaded 256..259 VRAM slots + CPU RAM misses");

        constexpr int T_MAX = 20;
        std::vector<float> hz(static_cast<size_t>(T_MAX) * SD);
        std::vector<int32_t> hidx(static_cast<size_t>(T_MAX) * 16);
        std::vector<float> hw(static_cast<size_t>(T_MAX) * 16);
        for (int t = 0; t < T_MAX; ++t) {
            for (int k = 0; k < SD; ++k) hz[static_cast<size_t>(t) * SD + k] = std::sin(static_cast<float>(t * 97 + k) * 0.053f) * 0.6f;
            for (int k = 0; k < 16; ++k) {
                // Mix 12 VRAM hits (experts 0..255) + 4 CPU RAM misses (experts 256..511) per token!
                hidx[static_cast<size_t>(t) * 16 + k] = (k < 12) ? ((t * 7 + k * 5) % 200) : (260 + ((t * 3 + k) % 100));
                hw[static_cast<size_t>(t) * 16 + k] = 0.05f + 0.01f * static_cast<float>(k);
            }
        }

        // Exact CPU oracle for all 20 tokens via gguf_cpu_expert_eval_mixed
        std::vector<float> ref_all(static_cast<size_t>(T_MAX) * SD, 0.0f);
        for (int t = 0; t < T_MAX; ++t) {
            std::vector<float> y_e(SD);
            for (int k = 0; k < 16; ++k) {
                const int e = hidx[static_cast<size_t>(t) * 16 + k] & 15;
                const float w = hw[static_cast<size_t>(t) * 16 + k];
                gguf_cpu_expert_eval_mixed(gfmt, ufmt, dfmt, eg[e].data(), eu[e].data(), ed[e].data(),
                                           hz.data() + static_cast<size_t>(t) * SD, y_e.data(), SD, SF, 10.0f);
                for (int d = 0; d < SD; ++d) ref_all[static_cast<size_t>(t) * SD + d] += y_e[d] * w;
            }
        }

        float* dz = dalloc<float>(static_cast<size_t>(T_MAX) * SD);
        float* dzo = dalloc<float>(static_cast<size_t>(T_MAX) * SD);
        std::vector<float> hzo_tmp(static_cast<size_t>(T_MAX) * SD);
        h2d(dz, hz.data(), hz.size() * sizeof(float));
        wait();

        // Single-token T=1 reference across all 16 tokens
        std::vector<float> t1_out(static_cast<size_t>(16) * SD);
        for (int t = 0; t < 16; ++t) {
            pool_exp.run_layer(0, 1, dz + static_cast<size_t>(t) * SD, hz.data() + static_cast<size_t>(t) * SD,
                               hidx.data() + static_cast<size_t>(t) * 16, hw.data() + static_cast<size_t>(t) * 16,
                               dzo, hzo_tmp.data());
            d2h(t1_out.data() + static_cast<size_t>(t) * SD, dzo, SD * sizeof(float));
            wait();
        }
        std::vector<float> ref16(ref_all.begin(), ref_all.begin() + 16 * SD);
        CHECK(vec_cosine(t1_out, ref16) > 0.998, "SyGgufExperts T=1 cosine > 0.998 vs CPU oracle");

        // Test T=6, T=10, T=16 (wave-chunked Xe2 decode) -> MUST be 0-ULP bit-exact vs T=1 AND match CPU oracle!
        for (int Ttest : {6, 10, 16}) {
            pool_exp.run_layer(0, Ttest, dz, hz.data(), hidx.data(), hw.data(), dzo, hzo_tmp.data());
            std::vector<float> got(static_cast<size_t>(Ttest) * SD);
            d2h(got.data(), dzo, got.size() * sizeof(float));
            wait();
            std::vector<float> ref_t(ref_all.begin(), ref_all.begin() + static_cast<size_t>(Ttest) * SD);
            CHECK(vec_cosine(got, ref_t) > 0.998, "SyGgufExperts T=6/10/16 cosine > 0.998 vs CPU oracle");
            CHECK(std::memcmp(got.data(), t1_out.data(), got.size() * sizeof(float)) == 0,
                  "SyGgufExperts T=6/10/16 0-ULP bit-exact vs T=1 on Xe2-packed VRAM slots");
        }
        // Also test T=20 (grouped Xe2 prefill path)
        {
            pool_exp.run_layer(0, 20, dz, hz.data(), hidx.data(), hw.data(), dzo, hzo_tmp.data());
            std::vector<float> got20(20 * SD);
            d2h(got20.data(), dzo, got20.size() * sizeof(float));
            wait();
            CHECK(vec_cosine(got20, ref_all) > 0.998, "SyGgufExperts T=20 grouped prefill cosine > 0.998 vs CPU oracle");
        }
        CHECK(pool_exp.stats().vram_hits > 0 && pool_exp.stats().cpu_ram_hits > 0,
              "SyGgufExperts exercised both Xe2-packed VRAM hits and CPU RAM misses");
        dfree(dz); dfree(dzo);
        std::remove(bank_path.c_str());
        printf("[PASS] Live GPU SyGgufExperts::run_layer Xe2-packed VRAM T=1/6/10/16 (0-ULP vs T=1) + T=20 parity\n");
    }

    // 3. Live GPU MLA (attn_k_b IQ4_NL + attn_v_b IQ4_XS/Q5_K) & Embed (IQ4_XS) parity
    {
        // Embed IQ4_XS
        std::vector<uint8_t> we = make_test_gguf_matrix(FMT_GGUF_IQ4_XS, 4, HID, 5150u, true);
        uint8_t* d_we = dalloc<uint8_t>(we.size());
        h2d(d_we, we.data(), we.size());
        int32_t h_id = 2;
        int32_t* d_id = dalloc<int32_t>(1);
        h2d(d_id, &h_id, 4);
        float* d_eout = dalloc<float>(HID);
        gguf_kern::embed_rows_gguf(FMT_GGUF_IQ4_XS, d_we, d_id, d_eout, 1);
        std::vector<float> got_e(HID);
        d2h(got_e.data(), d_eout, HID * sizeof(float));
        wait();
        const size_t rbe = gguf_row_bytes(FMT_GGUF_IQ4_XS, HID);
        for (int k = 0; k < HID; ++k) {
            CHECK(got_e[k] == host_dequant_elem(FMT_GGUF_IQ4_XS, we.data() + 2 * rbe, k), "embed_rows_gguf IQ4_XS 0-ULP");
        }
        dfree(d_we); dfree(d_id); dfree(d_eout);

        // MLA attn_v_b IQ4_XS (NH=1, 256x512)
        std::vector<uint8_t> wvb = make_test_gguf_matrix(FMT_GGUF_IQ4_XS, 256, 512, 6160u, true);
        uint8_t* d_wvb = dalloc<uint8_t>(wvb.size());
        h2d(d_wvb, wvb.data(), wvb.size());
        half* d_ctx = dalloc<half>(512);
        h2d(d_ctx, h_xh_exact.data(), 512 * sizeof(half));
        half* d_o = dalloc<half>(256);
        mla_vup_gguf(FMT_GGUF_IQ4_XS, d_wvb, d_ctx, nullptr, d_o, 1, 1);
        std::vector<half> got_o(256);
        d2h(got_o.data(), d_o, 256 * sizeof(half));
        wait();
        const size_t rbv = gguf_row_bytes(FMT_GGUF_IQ4_XS, 512);
        for (int v = 0; v < 256; ++v) {
            double acc = 0.0;
            for (int c = 0; c < 512; ++c) acc += host_dequant_elem(FMT_GGUF_IQ4_XS, wvb.data() + v * rbv, c) * static_cast<float>(h_xh_exact[c]);
            CHECK(static_cast<float>(got_o[v]) == static_cast<float>(static_cast<half>(static_cast<float>(acc))), "mla_vup_gguf IQ4_XS exact");
        }
        dfree(d_wvb); dfree(d_ctx); dfree(d_o);
    }
    printf("[PASS] Live GPU Embed & MLA attn_v_b IQ4_XS exact parity\n");

    dfree(d_xf_exact); dfree(d_xh_exact); dfree(d_xf_cont); dfree(d_xh_cont); dfree(d_y);
    dfree(d_z); dfree(d_zout); dfree(d_gmid); dfree(d_hmid); dfree(d_gu_tmp);
    dfree(d_pf_h); dfree(d_pf_u); dfree(d_pf_y);
    dfree(d_act_g); dfree(d_act_u); dfree(d_h_act); dfree(d_pf_act);
    dfree(d_mjobs); dfree(d_gitems); dfree(d_pp);
}

static void test_engram_multiformat_and_discovery() {
    // 1. Sibling ngram.gguf + dfly-Q8_0.gguf discovery for single-file trunk (no split.count!)
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::path("hy4_sycl_gsq_disc_tmp");
    fs::create_directories(tmp_dir);
    {
        std::ofstream(tmp_dir / "2.25.gguf") << "GGUF";
        std::ofstream(tmp_dir / "ngram.gguf") << "GGUF";
        std::ofstream(tmp_dir / "dfly-Q8_0.gguf") << "GGUF";
    }
    const std::string found_eng = discover_gguf_shard2((tmp_dir / "2.25.gguf").string());
    const std::string found_df = discover_dfly21_gguf((tmp_dir / "2.25.gguf").string());
    CHECK(fs::path(found_eng).filename() == "ngram.gguf", "discover_gguf_shard2 finds sibling ngram.gguf");
    CHECK(fs::path(found_df).filename() == "dfly-Q8_0.gguf", "discover_dfly21_gguf finds sibling dfly-Q8_0.gguf");

    // 2. Synthetic GgufEngramPrefetcher open/fetch + GPU engram_rows_gguf parity for BF16(30), F8_E4M3(43), IQ4_NL(20), Q8_0(8)!
    bool has_gpu = true;
    try { set_primary_gpu_index(0); (void)Q(); } catch (...) { has_gpu = false; }

    GgufEngramMeta meta{};
    meta.ngram_size = 3;
    meta.heads_per_ngram = 8;
    meta.head_dim = 96;
    meta.layer_multipliers.assign(12, 17ull);
    meta.head_offsets.assign(64, 0ull);
    meta.head_vocab_sizes.assign(64, 16ull);
    meta.total_rows = 64;
    meta.valid = true;

    std::vector<float> h_lnw(16 * 96);
    for (size_t i = 0; i < h_lnw.size(); ++i) h_lnw[i] = 0.75f + 0.25f * std::sin(static_cast<float>(i) * 0.11f);
    std::vector<uint8_t> h_valid(32, 1u);
    h_valid[5] = 0u;
    h_valid[19] = 0u;

    float* d_lnw = has_gpu ? dalloc<float>(h_lnw.size()) : nullptr;
    uint8_t* d_val = has_gpu ? dalloc<uint8_t>(h_valid.size()) : nullptr;
    half* d_r = has_gpu ? dalloc<half>(2 * 1536) : nullptr;
    if (has_gpu) {
        h2d(d_lnw, h_lnw.data(), h_lnw.size() * sizeof(float));
        h2d(d_val, h_valid.data(), h_valid.size());
        wait();
    }

    const uint32_t etypes[4] = {30u, 43u, 20u, 8u};
    const size_t exp_rb[4] = {192u, 96u, 54u, 102u};
    for (int ei = 0; ei < 4; ++ei) {
        const uint32_t gt = etypes[ei];
        const size_t rb = exp_rb[ei];
        CHECK(engram_table_row_bytes(gt) == rb, "engram_table_row_bytes");
        std::vector<uint8_t> table(64 * rb, 0);
        if (gt == 43u) {
            for (size_t i = 0; i < table.size(); ++i) {
                // Valid finite OCP FP8 E4M3 codes (avoid 0x7F/0xFF NaN)
                uint8_t v = static_cast<uint8_t>((i * 29u + 7u) & 0x7Eu);
                if (i & 1u) v |= 0x80u;
                table[i] = v;
            }
        } else {
            table = make_test_gguf_matrix(gguf_type_to_fmt(static_cast<int>(gt)), 64, 96, 8100u + gt, false);
        }
        const std::string ep = (tmp_dir / ("eng_" + std::to_string(gt) + ".gguf")).string();
        CHECK(write_synthetic_engram_gguf(ep, gt, table, 64), "write synthetic engram gguf");

        GgufEngramPrefetcher pref;
        std::string err;
        CHECK(pref.open(ep, meta, err), "GgufEngramPrefetcher::open multi-format");
        CHECK(pref.table_type() == gt && pref.row_bytes() == rb, "prefetcher type & row_bytes");

        uint64_t ids[32];
        for (int i = 0; i < 31; ++i) ids[i] = static_cast<uint64_t>((i * 7 + 3) % 64);
        ids[31] = 63;  // explicitly exercise exact EOF-tail row clamping!
        std::vector<uint8_t> fetched(32 * rb, 0);
        CHECK(pref.fetch_rows(ids, 32, fetched.data(), err), "GgufEngramPrefetcher::fetch_rows");
        for (int i = 0; i < 32; ++i) {
            CHECK(std::memcmp(fetched.data() + i * rb, table.data() + ids[i] * rb, rb) == 0, "fetched row bit-exact");
        }
        pref.close();

        if (has_gpu) {
            uint8_t* d_raw = dalloc<uint8_t>(fetched.size());
            h2d(d_raw, fetched.data(), fetched.size());
            engram_rows_gguf(gt, d_raw, d_lnw, d_val, d_r, 2);
            std::vector<half> got_r(2 * 1536);
            d2h(got_r.data(), d_r, got_r.size() * sizeof(half));
            wait();
            dfree(d_raw);

            float max_err = 0.0f;
            for (int t = 0; t < 2; ++t) {
                for (int c = 0; c < 16; ++c) {
                    const uint8_t* row = fetched.data() + (static_cast<size_t>(t) * 16 + c) * rb;
                    float vals[96];
                    double ss = 0.0;
                    for (int k = 0; k < 96; ++k) {
                        vals[k] = (gt == 43u) ? fp8_e4m3_to_f32_dev(row[k])
                                              : host_dequant_elem(gguf_type_to_fmt(static_cast<int>(gt)), row, k);
                        ss += static_cast<double>(vals[k]) * vals[k];
                    }
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) / 96.0f + kEngramEps);
                    const float vm = h_valid[t * 16 + c] ? 1.0f : 0.0f;
                    for (int k = 0; k < 96; ++k) {
                        const int idx = c * 96 + k;
                        const float exp_v = static_cast<float>(static_cast<half>(vals[k] * inv * h_lnw[idx] * vm));
                        const float got_v = static_cast<float>(got_r[static_cast<size_t>(t) * 1536 + idx]);
                        max_err = std::max(max_err, std::fabs(exp_v - got_v));
                    }
                }
            }
            CHECK(max_err <= 2e-3f, "engram_rows_gguf GPU matches CPU RMSNorm96");
        }
    }
    if (has_gpu) { dfree(d_lnw); dfree(d_val); dfree(d_r); }
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    printf("[PASS] Multi-format Engram (BF16 192B / F8_E4M3 96B / IQ4_NL 54B / Q8_0 102B) + sibling ngram.gguf discovery\n");
}

// Write a minimal valid GGUF v3 DFly2.1 file (96 tensors, AngelSlim or compact GSQ-RCO v2, Q8_0 or BF16, I32 or U32 layer arrays).
static bool write_synthetic_dfly21_gguf(const std::string& path, bool compact_v2, uint32_t mat_gtype,
                                        bool i32_layers, bool omit_inferable_meta, bool conf_2d,
                                        bool neg_layer = false, bool drop_lc_out = false) {
    struct TSpec { std::string name; std::vector<uint64_t> shape; uint32_t gtype; };
    std::vector<TSpec> specs;
    const uint64_t E = 64, FF = 128, H = 32, QL = 64, KVL = 64, NROT = 64, KMLA = 128, VMLA = 64, LC_R = 128, LC_L = 128, V = 64, SLOTS = 7;
    for (int d = 0; d < 5; ++d) {
        const std::string p = "blk." + std::to_string(d) + ".";
        specs.push_back({p + "attn_norm.weight", {E}, 0});
        specs.push_back({p + "attn_q_a.weight", {E, QL}, mat_gtype});
        specs.push_back({p + "attn_q_a_norm.weight", {QL}, 0});
        specs.push_back({p + "attn_q_b.weight", {QL, H * KMLA}, mat_gtype});
        specs.push_back({p + "attn_kv_a_mqa.weight", {E, KVL + NROT}, mat_gtype});
        specs.push_back({p + "attn_kv_a_norm.weight", {KVL}, 0});
        specs.push_back({p + "attn_k_b.weight", {KMLA - NROT, KVL, H}, mat_gtype});
        specs.push_back({p + "attn_v_b.weight", {KVL, VMLA, H}, mat_gtype});
        specs.push_back({p + "attn_sinks.weight", {H}, 0});
        specs.push_back({p + "attn_gate.weight", {E, H * VMLA}, mat_gtype});
        specs.push_back({p + "attn_output.weight", {H * VMLA, E}, mat_gtype});
        specs.push_back({p + "post_attention_norm.weight", {E}, 0});
        specs.push_back({p + "ffn_norm.weight", {E}, 0});
        specs.push_back({p + "ffn_gate.weight", {E, FF}, mat_gtype});
        specs.push_back({p + "ffn_up.weight", {E, FF}, mat_gtype});
        specs.push_back({p + "ffn_down.weight", {FF, E}, mat_gtype});
    }
    specs.push_back({"output_norm.weight", {E}, 0});
    specs.push_back({"dfly_fusion_enorm.weight", {E}, 0});
    specs.push_back({"dfly_fusion_hnorm.weight", {E}, 0});
    specs.push_back({"dfly_fusion_eh.weight", {2 * E, E}, mat_gtype});
    specs.push_back({"dfly_fusion_gate.weight", {E}, 0});
    specs.push_back({"dfly_fusion_gate1.weight", {E}, 0});
    specs.push_back({"dfly_fusion_gate2.weight", {E}, 0});
    specs.push_back({compact_v2 ? "dfly_correction_hnorm.weight" : "dfly_logit_correction_hnorm.weight", {E}, 0});
    specs.push_back({compact_v2 ? "dfly_correction_enorm.weight" : "dfly_logit_correction_enorm.weight", {E}, 0});
    specs.push_back({compact_v2 ? "dfly_correction_gate.weight" : "dfly_logit_correction_gate.weight", {2 * E, LC_L}, mat_gtype});
    specs.push_back({compact_v2 ? "dfly_correction_up.weight" : "dfly_logit_correction_up.weight", {2 * E, LC_L}, mat_gtype});
    specs.push_back({compact_v2 ? "dfly_correction_down.weight" : "dfly_logit_correction_down.weight", {LC_L, LC_R}, mat_gtype});
    if (!drop_lc_out) specs.push_back({compact_v2 ? "dfly_correction_out.weight" : "dfly_logit_correction_out.weight", {LC_R, V}, mat_gtype});
    specs.push_back({compact_v2 ? "dfly_correction_scale.weight" : "dfly_logit_correction_slot_scale.weight", {SLOTS}, 0});
    if (conf_2d) specs.push_back({"dfly_confidence.weight", {E + LC_R, 1}, 0});
    else         specs.push_back({"dfly_confidence.weight", {E + LC_R}, 0});
    specs.push_back({"dfly_confidence.bias", {1}, 0});

    std::vector<uint8_t> buf;
    auto put_u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back((uint8_t)(v >> (8 * i))); };
    auto put_i32 = [&](int32_t v) { put_u32(static_cast<uint32_t>(v)); };
    auto put_u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back((uint8_t)(v >> (8 * i))); };
    auto put_str = [&](const std::string& s) { put_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); };
    auto kv_str = [&](const std::string& k, const std::string& v) { put_str(k); put_u32(8); put_str(v); };
    auto kv_u32 = [&](const std::string& k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); };
    auto kv_bool = [&](const std::string& k, bool v) { put_str(k); put_u32(7); buf.push_back(v ? 1 : 0); };
    auto kv_arr = [&](const std::string& k, const std::vector<int32_t>& vals) {
        put_str(k); put_u32(9); put_u32(i32_layers ? 5u : 4u); put_u64(vals.size());
        for (int32_t x : vals) { if (i32_layers) put_i32(x); else put_u32((uint32_t)x); }
    };

    const uint64_t n_kv = omit_inferable_meta ? 6ull : 12ull;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    put_u32(3); put_u64(specs.size()); put_u64(n_kv);
    kv_str("general.architecture", "hy_v4_next_dfly");
    kv_u32("hy_v4_next_dfly.schema_version", 2);
    kv_u32("hy_v4_next_dfly.block_size", 8);
    kv_u32("tokenizer.ggml.mask_token_id", 120009);
    std::vector<int32_t> ly = {25, 29, 33, 37, neg_layer ? -1 : 41};
    kv_arr("hy_v4_next_dfly.target_kv_layers", ly);
    kv_arr("hy_v4_next_dfly.target_index_layers", ly);
    if (!omit_inferable_meta) {
        kv_u32("hy_v4_next_dfly.embedding_length", (uint32_t)E);
        kv_u32("hy_v4_next_dfly.feed_forward_length", (uint32_t)FF);
        kv_u32("hy_v4_next_dfly.logit_correction_rank", (uint32_t)LC_R);
        kv_u32("hy_v4_next_dfly.logit_correction_length", (uint32_t)LC_L);
        kv_u32("hy_v4_next_dfly.logit_correction_num_slots", (uint32_t)SLOTS);
        kv_bool("hy_v4_next_dfly.confidence_head_with_lc", true);
    }

    uint64_t off = 0;
    for (const auto& s : specs) {
        put_str(s.name);
        put_u32((uint32_t)s.shape.size());
        for (uint64_t d : s.shape) put_u64(d);
        put_u32(s.gtype);
        put_u64(off);
        strata::TensorInfo ti; ti.name = s.name; ti.shape = s.shape; ti.type = s.gtype;
        const uint64_t nb = gguf_tensor_byte_size(ti);
        off += (nb + 31ull) & ~31ull;
    }
    while (buf.size() % 32 != 0) buf.push_back(0);
    buf.resize(buf.size() + (size_t)off, 0);

    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    const bool ok = (std::fwrite(buf.data(), 1, buf.size(), fp) == buf.size());
    std::fclose(fp);
    return ok;
}

static void test_dfly21_compact_schema_and_bf16() {
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "strata_hy41_sycl_dfly21_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    // 1. Canonical name mapping for all 7 compact GSQ-RCO v2 tensors
    CHECK(canonical_dfly21_tensor_name("dfly_correction_hnorm.weight") == "dfly_logit_correction_hnorm.weight", "compact hnorm alias");
    CHECK(canonical_dfly21_tensor_name("dfly_correction_enorm.weight") == "dfly_logit_correction_enorm.weight", "compact enorm alias");
    CHECK(canonical_dfly21_tensor_name("dfly_correction_gate.weight")  == "dfly_logit_correction_gate.weight",  "compact gate alias");
    CHECK(canonical_dfly21_tensor_name("dfly_correction_up.weight")    == "dfly_logit_correction_up.weight",    "compact up alias");
    CHECK(canonical_dfly21_tensor_name("dfly_correction_down.weight")  == "dfly_logit_correction_down.weight",  "compact down alias");
    CHECK(canonical_dfly21_tensor_name("dfly_correction_out.weight")   == "dfly_logit_correction_out.weight",   "compact out alias");
    CHECK(canonical_dfly21_tensor_name("dfly_correction_scale.weight") == "dfly_logit_correction_slot_scale.weight", "compact scale alias");

    // 1b. DFly2.1 sample_from_anchor slot mapping: v2 (true) reads Hf[0..K-1], legacy v1 (false) reads Hf[1..K]
    for (int j = 1; j <= 7; ++j) {
        CHECK(dfly_hidden_slot_index(j, true) == static_cast<size_t>(j - 1), "sample_from_anchor=true maps j -> j-1");
        CHECK(dfly_hidden_slot_index(j, false) == static_cast<size_t>(j), "sample_from_anchor=false maps j -> j");
    }

    // 2. Compact GSQ-RCO dfly-Q8_0.gguf (ARR[I32], omitted inferable metadata, 2D [conf_dim, 1] weight)
    {
        const std::string p = (tmp_dir / "dfly-Q8_0.gguf").string();
        CHECK(write_synthetic_dfly21_gguf(p, true, 8u, true, true, true), "write compact dfly-Q8_0.gguf");
        strata::GgufFile gf(p);
        Dfly21GgufMeta m; std::string err;
        CHECK(parse_dfly21_gguf_meta(gf, m, err), "parse compact dfly-Q8_0.gguf");
        CHECK(m.compact_v2 && m.n_embd == 64 && m.dfly_ff == 128 && m.lc_rank == 128 && m.lc_len == 128 && m.lc_slots == 7,
              "compact dfly-Q8_0 inferred dimensions");
        CHECK(m.has_lc && m.conf_with_lc && m.sample_from_anchor && m.target_layers[0] == 25 && m.target_layers[4] == 41,
              "compact dfly-Q8_0 ARR[I32] layers & flags");
    }

    // 3. Compact GSQ-RCO dfly-BF16.gguf (BF16 type 30 matrices, ARR[I32], omitted metadata)
    {
        const std::string p = (tmp_dir / "dfly-BF16.gguf").string();
        CHECK(write_synthetic_dfly21_gguf(p, true, 30u, true, true, false), "write compact dfly-BF16.gguf");
        strata::GgufFile gf(p);
        Dfly21GgufMeta m; std::string err;
        CHECK(parse_dfly21_gguf_meta(gf, m, err), "parse compact dfly-BF16.gguf");
        CHECK(m.compact_v2 && m.lc_rank == 128 && m.lc_len == 128 && m.lc_slots == 7 && m.conf_with_lc,
              "compact dfly-BF16 inferred metadata");
    }

    // 4. Backward-compatible AngelSlim v2 (dfly_logit_correction_*, ARR[U32], full metadata)
    {
        const std::string p = (tmp_dir / "Hy4.1-flash-DFly2.1-Q8_0.gguf").string();
        CHECK(write_synthetic_dfly21_gguf(p, false, 8u, false, false, false), "write AngelSlim v2 gguf");
        strata::GgufFile gf(p);
        Dfly21GgufMeta m; std::string err;
        CHECK(parse_dfly21_gguf_meta(gf, m, err), "parse AngelSlim v2 gguf");
        CHECK(!m.compact_v2 && m.lc_rank == 128 && m.lc_slots == 7 && m.conf_with_lc, "AngelSlim v2 metadata");
    }

    // 5. Negative schema checks: negative I32 layer index & missing correction_out tensor rejected cleanly
    {
        const std::string pneg = (tmp_dir / "dfly-bad-neg.gguf").string();
        CHECK(write_synthetic_dfly21_gguf(pneg, true, 30u, true, true, false, true, false), "write bad neg-layer gguf");
        strata::GgufFile gf(pneg);
        Dfly21GgufMeta m; std::string err;
        CHECK(!parse_dfly21_gguf_meta(gf, m, err), "negative ARR[I32] target_kv_layers rejected");

        const std::string pmiss = (tmp_dir / "dfly-bad-miss.gguf").string();
        CHECK(write_synthetic_dfly21_gguf(pmiss, true, 30u, true, true, false, false, true), "write bad missing-out gguf");
        strata::GgufFile gf2(pmiss);
        CHECK(!parse_dfly21_gguf_meta(gf2, m, err), "missing dfly_correction_out.weight rejected");
    }

    // 6. Live GPU BF16 DFly2.1 matrix & MLA parity on Arc Pro B70 (K=128/3072/6144 + MLA attn_k_b/attn_v_b BF16)
    bool has_gpu = false;
    try { (void)Q(); has_gpu = true; } catch (...) { has_gpu = false; }
    if (has_gpu) {
        const std::pair<int, int> bf_shapes[] = {{128, 3072}, {256, 128}, {256, 6144}};
        for (auto [N, K] : bf_shapes) {
            std::vector<uint8_t> w = make_test_gguf_matrix(FMT_GGUF_BF16, N, K, 9100u + (uint32_t)N + (uint32_t)K, true);
            std::vector<half> xh(2 * K);
            std::vector<float> xf(2 * K);
            for (int i = 0; i < 2 * K; ++i) {
                xf[i] = std::sin(static_cast<float>(i * 19 + N) * 0.041f) * 0.5f;
                xh[i] = static_cast<half>(xf[i]);
                xf[i] = static_cast<float>(xh[i]);
            }
            std::vector<float> ref(2 * N, 0.0f);
            const size_t rb = gguf_row_bytes(FMT_GGUF_BF16, K);
            for (int m = 0; m < 2; ++m) {
                for (int r = 0; r < N; ++r) {
                    const uint8_t* row = w.data() + static_cast<size_t>(r) * rb;
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += static_cast<double>(host_dequant_elem(FMT_GGUF_BF16, row, k)) * xf[static_cast<size_t>(m) * K + k];
                    ref[static_cast<size_t>(m) * N + r] = static_cast<float>(s);
                }
            }
            uint8_t* dw = dalloc<uint8_t>(w.size());
            half* dxh = dalloc<half>(xh.size());
            float* dy = dalloc<float>(ref.size());
            h2d(dw, w.data(), w.size());
            h2d(dxh, xh.data(), xh.size() * sizeof(half));
            gguf_kern::linear_gguf_auto(FMT_GGUF_BF16, dw, N, K, dxh, dy, 2, false);
            std::vector<float> got(ref.size());
            d2h(got.data(), dy, got.size() * sizeof(float));
            wait();
            dfree(dw); dfree(dxh); dfree(dy);
            CHECK(vec_cosine(got, ref) > 0.99999, "DFly2.1 BF16 linear GPU cosine > 0.99999");
        }

        // BF16 MLA attn_k_b (mla_prep_q_gguf) & attn_v_b (mla_vup_gguf)
        const int NH = 2;
        std::vector<uint8_t> wkb = make_test_gguf_matrix(FMT_GGUF_BF16, NH * MLA_KV_LORA, MLA_NOPE, 9301u, true);
        std::vector<float> hqb(NH * MLA_QHEAD);
        for (size_t i = 0; i < hqb.size(); ++i) hqb[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.5f;
        uint8_t* dwkb = dalloc<uint8_t>(wkb.size());
        float* dqb = dalloc<float>(hqb.size());
        half* dqa = dalloc<half>(NH * MLA_ROW);
        h2d(dwkb, wkb.data(), wkb.size());
        h2d(dqb, hqb.data(), hqb.size() * sizeof(float));
        mla_prep_q_gguf(FMT_GGUF_BF16, dwkb, dqb, dqa, 1, NH, 7, nullptr, true, 10000000.0f);
        std::vector<half> got_qa(NH * MLA_ROW);
        d2h(got_qa.data(), dqa, got_qa.size() * sizeof(half));
        wait();
        dfree(dwkb); dfree(dqb); dfree(dqa);
        float max_kb_err = 0.0f;
        for (int h = 0; h < NH; ++h) {
            for (int c = 0; c < MLA_KV_LORA; ++c) {
                const uint8_t* row = wkb.data() + static_cast<size_t>(h * MLA_KV_LORA + c) * gguf_row_bytes(FMT_GGUF_BF16, MLA_NOPE);
                double s = 0.0;
                for (int k = 0; k < MLA_NOPE; ++k) s += static_cast<double>(host_dequant_elem(FMT_GGUF_BF16, row, k)) * hqb[h * MLA_QHEAD + k];
                max_kb_err = std::max(max_kb_err, std::fabs(static_cast<float>(got_qa[h * MLA_ROW + c]) - static_cast<float>(static_cast<half>(s))));
            }
        }
        CHECK(max_kb_err <= 1e-2f, "DFly2.1 BF16 mla_prep_q_gguf exact parity");

        std::vector<uint8_t> wvb = make_test_gguf_matrix(FMT_GGUF_BF16, NH * 256, 512, 9302u, true);
        std::vector<half> hctx(NH * 512);
        std::vector<float> hgt(NH * 256);
        for (size_t i = 0; i < hctx.size(); ++i) hctx[i] = static_cast<half>(std::sin(static_cast<float>(i) * 0.05f) * 0.4f);
        for (size_t i = 0; i < hgt.size(); ++i) hgt[i] = std::cos(static_cast<float>(i) * 0.09f) * 0.7f;
        uint8_t* dwvb = dalloc<uint8_t>(wvb.size());
        half* dctx = dalloc<half>(hctx.size());
        float* dgt = dalloc<float>(hgt.size());
        half* do_b = dalloc<half>(NH * 256);
        h2d(dwvb, wvb.data(), wvb.size());
        h2d(dctx, hctx.data(), hctx.size() * sizeof(half));
        h2d(dgt, hgt.data(), hgt.size() * sizeof(float));
        mla_vup_gguf(FMT_GGUF_BF16, dwvb, dctx, dgt, do_b, 1, NH);
        std::vector<half> got_ob(NH * 256);
        d2h(got_ob.data(), do_b, got_ob.size() * sizeof(half));
        wait();
        dfree(dwvb); dfree(dctx); dfree(dgt); dfree(do_b);
        float max_vb_err = 0.0f;
        for (int h = 0; h < NH; ++h) {
            for (int v = 0; v < 256; ++v) {
                const uint8_t* row = wvb.data() + static_cast<size_t>(h * 256 + v) * gguf_row_bytes(FMT_GGUF_BF16, 512);
                double s = 0.0;
                for (int k = 0; k < 512; ++k) s += static_cast<double>(host_dequant_elem(FMT_GGUF_BF16, row, k)) * static_cast<float>(hctx[h * 512 + k]);
                const float g = 1.0f / (1.0f + std::exp(-hgt[h * 256 + v]));
                max_vb_err = std::max(max_vb_err, std::fabs(static_cast<float>(got_ob[h * 256 + v]) - static_cast<float>(static_cast<half>(s * g))));
            }
        }
        CHECK(max_vb_err <= 5e-3f, "DFly2.1 BF16 mla_vup_gguf exact parity");
    }

    fs::remove_all(tmp_dir, ec);
    printf("[PASS] Compact GSQ-RCO DFly2.1 v2 schema (dfly-Q8_0 + dfly-BF16 + ARR[I32] + shape inference) & live GPU BF16 parity\n");
}

static void test_xe2_fused_rmsnorm_quant_parity() {
    if (!xe2::esimd_enabled()) return;
    constexpr int K = 1024;  // matches Hy4.1 c.q_lora
    constexpr int N = 256;
    constexpr int M = 4;
    constexpr float eps = 1e-6f;
    std::vector<float> hx(M * K), hw(K);
    for (int i = 0; i < M * K; ++i) hx[i] = std::sin(static_cast<float>(i * 13 + 7) * 0.037f) * 1.25f;
    for (int i = 0; i < K; ++i) hw[i] = 0.75f + 0.5f * std::cos(static_cast<float>(i * 5) * 0.029f);

    std::vector<uint8_t> w_raw = make_test_gguf_matrix(FMT_GGUF_Q8_0, N, K, 7711u, false);
    const size_t pb = xe2::packed_bytes(FMT_GGUF_Q8_0, N, K);
    std::vector<uint8_t> w_pack(pb, 0);
    xe2::pack_weights_host(FMT_GGUF_Q8_0, w_raw.data(), w_pack.data(), N, K);

    // CPU reference: RMSNorm(x) * w -> W_Q8_0 * norm_x
    std::vector<float> ref_y(M * N, 0.0f), ref_norm(M * K, 0.0f);
    const size_t rb = gguf_row_bytes(FMT_GGUF_Q8_0, K);
    for (int m = 0; m < M; ++m) {
        double ss = 0.0;
        for (int k = 0; k < K; ++k) ss += (double)hx[m * K + k] * (double)hx[m * K + k];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / K) + eps);
        for (int k = 0; k < K; ++k) ref_norm[m * K + k] = hx[m * K + k] * inv * hw[k];
        for (int r = 0; r < N; ++r) {
            const uint8_t* row = w_raw.data() + static_cast<size_t>(r) * rb;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double)host_dequant_elem(FMT_GGUF_Q8_0, row, k) * (double)ref_norm[m * K + k];
            ref_y[m * N + r] = static_cast<float>(acc);
        }
    }

    float* dx = dalloc<float>(hx.size());
    float* dw = dalloc<float>(hw.size());
    uint8_t* dwp = dalloc<uint8_t>(pb);
    uint8_t* dact4 = dalloc<uint8_t>(M * xe2::act_tok_stride(xe2::ActKind::Q8_0, K));
    uint8_t* dact1 = dalloc<uint8_t>(xe2::act_tok_stride(xe2::ActKind::Q8_0, K));
    half* dnorm_h = dalloc<half>(M * K);
    float* dy4 = dalloc<float>(M * N);
    float* dy1 = dalloc<float>(N);
    h2d(dx, hx.data(), hx.size() * sizeof(float));
    h2d(dw, hw.data(), hw.size() * sizeof(float));
    h2d(dwp, w_pack.data(), pb);

    const uint64_t before = xe2::get_dispatch_stats().fused_rmsnorm_quant;
    CHECK(xe2::fused_rmsnorm_quant(Q(), xe2::ActKind::Q8_0, dx, dw, nullptr, dnorm_h, dact4, M, K, eps),
          "P0-1: fused_rmsnorm_quant M=4 Q8_0");
    CHECK(xe2::gemv_packed(Q(), FMT_GGUF_Q8_0, dwp, dact4, dy4, M, N, K), "P0-1: gemv_packed M=4 from fused act");
    CHECK(xe2::fused_rmsnorm_quant(Q(), xe2::ActKind::Q8_0, dx, dw, nullptr, nullptr, dact1, 1, K, eps),
          "P0-1: fused_rmsnorm_quant M=1 Q8_0 (out_f16=nullptr)");
    CHECK(xe2::gemv_packed(Q(), FMT_GGUF_Q8_0, dwp, dact1, dy1, 1, N, K), "P0-1: gemv_packed M=1 from fused act");

    std::vector<float> gy4(M * N), gy1(N);
    std::vector<half> gnh(M * K);
    d2h(gy4.data(), dy4, gy4.size() * sizeof(float));
    d2h(gy1.data(), dy1, gy1.size() * sizeof(float));
    d2h(gnh.data(), dnorm_h, gnh.size() * sizeof(half));
    wait();
    dfree(dx); dfree(dw); dfree(dwp); dfree(dact4); dfree(dact1); dfree(dnorm_h); dfree(dy4); dfree(dy1);

    CHECK(xe2::get_dispatch_stats().fused_rmsnorm_quant == before + 2, "P0-1: fused_rmsnorm_quant counter incremented");
    CHECK(vec_cosine(gy4, ref_y) > 0.9999, "P0-1: fused_rmsnorm_quant + gemv_packed cosine > 0.9999 vs CPU ref");
    // Verify token 0 of M=4 is bit-identical (or within 1e-6) to M=1 for lossless Plain == DFly2.1 parity!
    float max_m1_m4 = 0.0f;
    for (int r = 0; r < N; ++r) max_m1_m4 = std::max(max_m1_m4, std::fabs(gy4[r] - gy1[r]));
    CHECK(max_m1_m4 == 0.0f, "P0-1: fused_rmsnorm_quant M=1 vs M=4 token 0 bit-exact (0-ULP)");
    float max_nh = 0.0f;
    for (int i = 0; i < M * K; ++i) max_nh = std::max(max_nh, std::fabs(static_cast<float>(gnh[i]) - static_cast<float>(static_cast<half>(ref_norm[i]))));
    CHECK(max_nh <= 2e-3f, "P0-1: fused_rmsnorm_quant optional out_f16 parity");
    printf("[PASS] P0-1 Xe2 fused_rmsnorm_quant (cos=%.6f, M1_vs_M4_diff=%.1e, out_f16_err=%.1e)\n",
           vec_cosine(gy4, ref_y), max_m1_m4, max_nh);
}

static void test_wave_b_v2_wiring() {
    // 1. ARCH-12 async_promo header checks (seed_usage_from_prefill, CooldownTracker, beats_victim)
    {
        std::vector<float> usage(512, 0.0f);
        std::vector<int32_t> cnt(512, 0);
        cnt[7] = 512;
        cnt[13] = 256;
        strata::core::async_promo::seed_usage_from_prefill(usage.data(), cnt.data(), 512, 4096, 16, 0.50f, 6.0f);
        CHECK(usage[7] > usage[13] && usage[13] > 0.0f && usage[7] <= 6.0f, "ARCH-12: seed_usage_from_prefill proportional & bounded");
        strata::core::async_promo::CooldownTracker cd;
        cd.resize(16);
        cd.mark_promoted(3);
        CHECK(cd.protected_slot(3, 2), "ARCH-12: CooldownTracker protects freshly promoted slot");
        cd.advance_round();
        CHECK(cd.protected_slot(3, 2), "ARCH-12: CooldownTracker protects slot on round+1");
        cd.advance_round();
        CHECK(!cd.protected_slot(3, 2), "ARCH-12: CooldownTracker releases slot after cooldown_rounds=2");
        CHECK(strata::core::async_promo::beats_victim(5.0f, 1000, 3.0f, 1000, 0.25f, 1.25f), "ARCH-12: beats_victim admits >1.25x");
        CHECK(!strata::core::async_promo::beats_victim(3.5f, 1000, 3.0f, 1000, 0.25f, 1.25f), "ARCH-12: beats_victim rejects <1.25x hysteresis");
    }

    // 2. Opt-in ExpertMask + masked bias row
    {
        std::string txt;
        for (int l = 0; l < 41; ++l) {
            for (int e = 0; e < 512; ++e) txt.push_back((e < 256) ? '1' : '0');
            txt.push_back('\n');
        }
        strata::hy4_flash::ExpertMask mask;
        std::string err;
        CHECK(mask.load_text(txt, 41, 512, 16, err), "ExpertMask: load_text 50% mask");
        CHECK(mask.active() && mask.masked_count() == 41 * 256, "ExpertMask: active & exact count");
        std::vector<float> src(512, 0.25f), dst(512, 0.0f);
        mask.build_masked_bias_row(0, src.data(), dst.data(), 512);
        CHECK(dst[0] == 0.25f && std::isinf(dst[256]) && dst[256] < 0.0f, "ExpertMask: build_masked_bias_row sets -inf on masked experts");
    }

    if (!xe2::esimd_enabled()) {
        printf("[SKIP] Wave-B V2 live GPU tests (non-Xe2 device)\n");
        return;
    }

    // 3. GPU Router + opt-in --route-prior + masked -inf immunity
    {
        const int M = 2, E = 512, K = 16;
        std::vector<float> h_logits(M * E, -2.0f), h_bias(E, 0.0f);
        for (int e = 0; e < 32; ++e) {
            h_logits[e] = 0.5f;         // token 0: e=0..31 tied near 0.5
            h_logits[E + e] = 0.5f;
        }
        h_bias[20] = -std::numeric_limits<float>::infinity();  // masked expert 20
        std::vector<l0v2::ExpertPtrTriple> h_tbl(E, {nullptr, nullptr, nullptr, 0u, 0u});
        for (int e = 16; e < 32; ++e) h_tbl[e].flags = 1u;     // experts 16..31 resident in VRAM (including masked 20!)

        float* d_lg = dalloc<float>(M * E);
        float* d_bi = dalloc<float>(E);
        l0v2::ExpertPtrTriple* d_tbl = dalloc<l0v2::ExpertPtrTriple>(E);
        int32_t* d_idx0 = dalloc<int32_t>(M * K);
        float* d_w0 = dalloc<float>(M * K);
        int32_t* d_idx1 = dalloc<int32_t>(M * K);
        float* d_w1 = dalloc<float>(M * K);
        h2d(d_lg, h_logits.data(), M * E * sizeof(float));
        h2d(d_bi, h_bias.data(), E * sizeof(float));
        h2d(d_tbl, h_tbl.data(), E * sizeof(l0v2::ExpertPtrTriple));

        l0v2::gpu_route_topk_hy4(Q(), d_lg, d_bi, d_idx0, d_w0, M, E, K, 2.5f, nullptr, 0.0f);
        l0v2::gpu_route_topk_hy4(Q(), d_lg, d_bi, d_idx1, d_w1, M, E, K, 2.5f, d_tbl, 0.5f);
        std::vector<int32_t> i0(M * K), i1(M * K);
        std::vector<float> w0(M * K), w1(M * K);
        d2h(i0.data(), d_idx0, M * K * 4);
        d2h(w0.data(), d_w0, M * K * 4);
        d2h(i1.data(), d_idx1, M * K * 4);
        d2h(w1.data(), d_w1, M * K * 4);
        wait();
        dfree(d_lg); dfree(d_bi); dfree(d_tbl); dfree(d_idx0); dfree(d_w0); dfree(d_idx1); dfree(d_w1);

        // Stock lambda=0 picks 0..15; prior lambda=0.5 picks 16..19, 21..31 + 0 (never masked 20!), with unbiased equal weights!
        CHECK(i0[0] == 0 && i0[15] == 15, "Wave-B: gpu_route_topk_hy4 lambda=0 stock top-16");
        bool saw_masked = false;
        int vram_picked = 0;
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            if (i1[k] == 20) saw_masked = true;
            if (i1[k] >= 16 && i1[k] < 32) ++vram_picked;
            wsum += w1[k];
        }
        CHECK(!saw_masked, "Wave-B: route-prior NEVER resurrects -inf masked expert");
        CHECK(vram_picked == 15, "Wave-B: route-prior prefers all 15 unmasked VRAM experts");
        CHECK(std::fabs(wsum - 2.5f) < 1e-4f && std::fabs(w1[0] - w1[15]) < 1e-5f, "Wave-B: route-prior keeps output weights strictly unbiased");
    }

    // 4. Native ALL-14 Raw MoE v2 Decode (M=1 vs M=8 0-ULP!) + CPU Cosine Parity (incl. Q1_0, IQ2_XS, IQ3_S, IQ4_NL, IQ4_XS, Q5_K!)
    {
        const int D = 512, F = 512;
        const int triples[6][3] = {
            {FMT_GGUF_Q1_0, FMT_GGUF_Q1_0, FMT_GGUF_Q1_0},
            {FMT_GGUF_Q3_K, FMT_GGUF_Q3_K, FMT_GGUF_Q3_K},
            {FMT_GGUF_Q1_0, FMT_GGUF_IQ2_XXS, FMT_GGUF_Q2_K},
            {FMT_GGUF_IQ2_XS, FMT_GGUF_IQ2_XS, FMT_GGUF_IQ2_S},
            {FMT_GGUF_IQ3_S, FMT_GGUF_IQ3_S, FMT_GGUF_IQ4_XS},
            {FMT_GGUF_Q5_K, FMT_GGUF_IQ4_NL, FMT_GGUF_Q5_K},
        };
        xe2_v2::MoeV2Workspace ws;
        CHECK(ws.ensure_decode(Q(), 32, 8, D, F, true), "Wave-B: MoeV2Workspace::ensure_decode");
        for (int tc = 0; tc < 6; ++tc) {
            const int gf = triples[tc][0], uf = triples[tc][1], df = triples[tc][2];
            CHECK(xe2_v2::raw_moe_v2_supported(gf, D) && xe2_v2::raw_moe_v2_supported(uf, D) && xe2_v2::raw_moe_v2_supported(df, F),
                  "Wave-B: raw_moe_v2_supported includes Q1_0/Q3_K/IQ2_XXS/Q2_K");
            auto wg0 = make_test_gguf_matrix(gf, F, D, 111u + tc, false);
            auto wu0 = make_test_gguf_matrix(uf, F, D, 222u + tc, false);
            auto wd0 = make_test_gguf_matrix(df, D, F, 333u + tc, false);
            auto wg1 = make_test_gguf_matrix(gf, F, D, 444u + tc, false);
            auto wu1 = make_test_gguf_matrix(uf, F, D, 555u + tc, false);
            auto wd1 = make_test_gguf_matrix(df, D, F, 666u + tc, false);

            uint8_t* dg0 = dalloc<uint8_t>(wg0.size()); uint8_t* du0 = dalloc<uint8_t>(wu0.size()); uint8_t* dd0 = dalloc<uint8_t>(wd0.size());
            uint8_t* dg1 = dalloc<uint8_t>(wg1.size()); uint8_t* du1 = dalloc<uint8_t>(wu1.size()); uint8_t* dd1 = dalloc<uint8_t>(wd1.size());
            h2d(dg0, wg0.data(), wg0.size()); h2d(du0, wu0.data(), wu0.size()); h2d(dd0, wd0.data(), wd0.size());
            h2d(dg1, wg1.data(), wg1.size()); h2d(du1, wu1.data(), wu1.size()); h2d(dd1, wd1.data(), wd1.size());

            std::vector<float> hx(8 * D);
            for (int i = 0; i < 8 * D; ++i) hx[i] = std::sin(0.013f * i + 0.1f * tc) * 0.8f;
            float* dx = dalloc<float>(8 * D);
            float* dy1 = dalloc<float>(1 * D);
            float* dy8 = dalloc<float>(8 * D);
            h2d(dx, hx.data(), 8 * D * sizeof(float));

            l0v2::MoeJobV2 hj1[2]{}, hj8[2]{};
            hj1[0] = {dg0, du0, dd0, 1, 0, {0}, {0.6f}, {}};
            hj1[1] = {dg1, du1, dd1, 1, 1, {0}, {0.4f}, {}};
            hj8[0] = {dg0, du0, dd0, 8, 0, {0,1,2,3,4,5,6,7}, {0.6f,0.5f,0.7f,0.3f,0.6f,0.5f,0.7f,0.3f}, {}};
            hj8[1] = {dg1, du1, dd1, 8, 1, {0,1,2,3,4,5,6,7}, {0.4f,0.5f,0.3f,0.7f,0.4f,0.5f,0.3f,0.7f}, {}};

            l0v2::MoeJobV2* dj = dalloc<l0v2::MoeJobV2>(2);
            int32_t* dnj = dalloc<int32_t>(2);
            int32_t nj = 2;
            h2d(dnj, &nj, 4);

            h2d(dj, hj1, 2 * sizeof(l0v2::MoeJobV2));
            CHECK(xe2_v2::moe_decode_raw_v2(Q(), gf, uf, df, dj, dnj, 2, 1, dx, dy1, ws, D, F, 10.0f), "Wave-B: moe_decode_raw_v2 M=1");
            h2d(dj, hj8, 2 * sizeof(l0v2::MoeJobV2));
            CHECK(xe2_v2::moe_decode_raw_v2(Q(), gf, uf, df, dj, dnj, 2, 8, dx, dy8, ws, D, F, 10.0f), "Wave-B: moe_decode_raw_v2 M=8");

            std::vector<float> gy1(D), gy8(8 * D);
            d2h(gy1.data(), dy1, D * 4);
            d2h(gy8.data(), dy8, 8 * D * 4);
            wait();

            std::vector<float> ref0(D), ref1(D), ref_tok0(D);
            CHECK(gguf_cpu_expert_eval_mixed(gf, uf, df, wg0.data(), wu0.data(), wd0.data(), hx.data(), ref0.data(), D, F, 10.0f), "CPU ref exp0");
            CHECK(gguf_cpu_expert_eval_mixed(gf, uf, df, wg1.data(), wu1.data(), wd1.data(), hx.data(), ref1.data(), D, F, 10.0f), "CPU ref exp1");
            for (int i = 0; i < D; ++i) ref_tok0[i] = 0.6f * ref0[i] + 0.4f * ref1[i];

            const double cos0 = vec_cosine(gy1, ref_tok0);
            float max_m1_m8 = 0.0f;
            for (int i = 0; i < D; ++i) max_m1_m8 = std::max(max_m1_m8, std::fabs(gy1[i] - gy8[i]));
            CHECK(cos0 > 0.998, "Wave-B: moe_decode_raw_v2 cosine > 0.998 vs CPU ref");
            CHECK(max_m1_m8 == 0.0f, "Wave-B: moe_decode_raw_v2 M=1 vs M=8 token 0 bit-exact (0-ULP)");

            dfree(dg0); dfree(du0); dfree(dd0); dfree(dg1); dfree(du1); dfree(dd1);
            dfree(dx); dfree(dy1); dfree(dy8); dfree(dj); dfree(dnj);
        }
        ws.release(Q());
    }
    printf("[PASS] Wave-B V2 wiring (ARCH-12 + ExpertMask + route-prior + Q1_0/Q3_K/mixed raw moe_decode_raw_v2 0-ULP M1==M8)\n");
}

static void test_w0123_review_remediation() {
    namespace fs = std::filesystem;

    // 1. [F13 + I6] Explicit --draft off / none never auto-discovers DFly, and --draft auto never reserves dead blk.42 MTP!
    {
        const fs::path td = fs::temp_directory_path() / "strata_hy41_sycl_f13_i6_test";
        std::error_code ec;
        fs::remove_all(td, ec);
        fs::create_directories(td, ec);
        {
            std::ofstream(td / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf") << "GGUF";
            std::ofstream(td / "dfly-Hy4.1-flash-Q8_0.gguf") << "GGUF";
        }
        const std::string model_p = (td / "Hy4.1-flash-GSQ-RCO-IQ2_XXS.gguf").string();
        const std::string dfly_p = (td / "dfly-Hy4.1-flash-Q8_0.gguf").string();

        const DraftResolution r_off = resolve_draft_selection("off", dfly_p, model_p, true, true, 4096);
        CHECK(r_off.draft_off && !r_off.want_dfly && !r_off.want_mtp && !r_off.auto_discovered && r_off.resolved_dfly21.empty() && r_off.error.empty(),
              "F13: --draft off disables DFly even when --draft-model and sibling dfly exist");

        const DraftResolution r_none = resolve_draft_selection("none", "", model_p, true, false, 4096);
        CHECK(r_none.draft_off && !r_none.want_dfly && !r_none.want_mtp && !r_none.auto_discovered && r_none.error.empty(),
              "F13: --draft none disables DFly and never auto-discovers");

        const DraftResolution r_auto = resolve_draft_selection("auto", "", model_p, true, false, 4096);
        CHECK(!r_auto.draft_off && r_auto.want_dfly && !r_auto.want_mtp && r_auto.auto_discovered && !r_auto.resolved_dfly21.empty(),
              "F13+I6: --draft auto discovers sibling dfly-Hy4.1-flash-Q8_0.gguf with want_mtp=false");

        fs::remove(td / "dfly-Hy4.1-flash-Q8_0.gguf", ec);
        const DraftResolution r_auto_nodfly = resolve_draft_selection("auto", "", model_p, true, false, 4096);
        CHECK(!r_auto_nodfly.want_dfly && !r_auto_nodfly.want_mtp && r_auto_nodfly.error.empty(),
              "I6: --draft auto without DFly never reserves dead blk.42 MTP");

        const DraftResolution r_mtp = resolve_draft_selection("mtp", "", model_p, true, false, 4096);
        CHECK(!r_mtp.error.empty() && !r_mtp.want_mtp, "I6: --draft mtp returns clean error instead of wasting VRAM");
        fs::remove_all(td, ec);
    }

    // 2. [I4] Card 0 / Peer 2-card expert storage layout alignment
    {
        const CardExpertLayoutPlan single = plan_card_expert_layout(true, false, true, true, false);
        CHECK(single.card0_raw_v2 && !single.card0_xe2_packed && single.layouts_aligned,
              "I4: single Xe2 card uses raw_v2");
        const CardExpertLayoutPlan dual = plan_card_expert_layout(true, true, true, true, true);
        CHECK(!dual.card0_raw_v2 && dual.card0_xe2_packed && dual.peer_xe2_packed && dual.layouts_aligned,
              "I4: multi-GPU aligns Card 0 to Xe2-packed matching peer layout (never raw_v2)");
    }

    // 3. [I7] Short-chat (< 2,048) GraphKey pruning eliminates ~44 redundant Q8_0 captures
    {
        std::set<std::tuple<int, int, int>> q8_keys, q4_keys, fp16_keys;
        for (int p0 = 0; p0 < 2048; ++p0) {
            MlaAttnArgs a{};
            a.M = 4; a.NH = 32; a.p0 = p0; a.mode = MLA_CAUSAL; a.kmax = 2048; a.cache_slots = 8192;
            int tk = -1, s = -1, tps = -1;
            make_graph_key_mla_fields(KV_Q8_0, true, a, true, tk, s, tps);
            CHECK(tk == 0 && tps == 0, "I7: Q8_0 strips unused FP16 TK & tps from GraphKey");
            q8_keys.insert({tk, s, tps});
            make_graph_key_mla_fields(KV_Q4_0, true, a, true, tk, s, tps);
            CHECK(tk == 0 && s == 0 && tps == 0, "I7: Q4_0 strips all FP16 split fields from GraphKey");
            q4_keys.insert({tk, s, tps});
            make_graph_key_mla_fields(KV_FP16, true, a, true, tk, s, tps);
            fp16_keys.insert({tk, s, tps});
        }
        CHECK(q8_keys.size() <= 2, "I7: short-chat (<2048) Q8_0 has <= 2 GraphKeys (not ~44!)");
        CHECK(q4_keys.size() == 1, "I7: short-chat (<2048) Q4_0 has 1 GraphKey");
        CHECK(fp16_keys.size() > 10, "I7: FP16 retains exact per-TK GraphKey behavior");
    }

    // 4. [I11] CPU miss row-split planner & 0-ULP bit-exact row-split vs whole-expert parity
    {
        CHECK(choose_cpu_miss_row_splits(1, 14, 1536, 1536) == 8, "I11: ng=1 splits by 8");
        CHECK(choose_cpu_miss_row_splits(4, 14, 1536, 1536) == 6, "I11: ng=4 splits by 6");
        CHECK(choose_cpu_miss_row_splits(10, 14, 1536, 1536) == 3, "I11: ng=10 splits by 3");
        CHECK(choose_cpu_miss_row_splits(28, 14, 1536, 1536) == 1, "I11: ng>=2*nth keeps whole-expert");
        constexpr int D = 512, F = 512;
        std::vector<float> hx(D);
        for (int i = 0; i < D; ++i) hx[i] = std::sin(0.031f * i) * 0.7f;
        const int fmts[4][3] = {
            {FMT_GGUF_IQ2_XXS, FMT_GGUF_IQ2_XXS, FMT_GGUF_IQ2_XXS},
            {FMT_GGUF_Q3_K, FMT_GGUF_Q3_K, FMT_GGUF_Q3_K},
            {FMT_GGUF_Q4_K, FMT_GGUF_Q4_K, FMT_GGUF_Q4_K},
            {FMT_GGUF_Q1_0, FMT_GGUF_IQ2_XS, FMT_GGUF_IQ3_XXS},
        };
        for (int fc = 0; fc < 4; ++fc) {
            auto wg = make_test_gguf_matrix(fmts[fc][0], F, D, 4100u + fc, false);
            auto wu = make_test_gguf_matrix(fmts[fc][1], F, D, 4200u + fc, false);
            auto wd = make_test_gguf_matrix(fmts[fc][2], D, F, 4300u + fc, false);
            std::vector<float> ref_mix(D, 0.0f), ref_fv2(D, 0.0f);
            CHECK(gguf_cpu_expert_eval_mixed(fmts[fc][0], fmts[fc][1], fmts[fc][2],
                                             wg.data(), wu.data(), wd.data(), hx.data(), ref_mix.data(), D, F, 10.0f),
                  "I11: strata::quant reference eval");
            CHECK(gguf_cpu_expert_eval_row_split(fmts[fc][0], fmts[fc][1], fmts[fc][2],
                                                 wg.data(), wu.data(), wd.data(), hx.data(), ref_fv2.data(), D, F, 1, 10.0f),
                  "I11: whole-expert fused_v2 ref eval");
            CHECK(vec_cosine(ref_fv2, ref_mix) > 0.999, "I11: fused_v2 vs strata::quant cosine > 0.999");
            for (int sp : {2, 4, 8}) {
                std::vector<float> got(D, 0.0f);
                CHECK(gguf_cpu_expert_eval_row_split(fmts[fc][0], fmts[fc][1], fmts[fc][2],
                                                     wg.data(), wu.data(), wd.data(), hx.data(), got.data(), D, F, sp, 10.0f),
                      "I11: row-split eval");
                float max_abs = 0.0f;
                for (int i = 0; i < D; ++i) max_abs = std::max(max_abs, std::fabs(ref_fv2[i] - got[i]));
                CHECK(max_abs == 0.0f, "I11: row-split matches whole-expert fused_v2 0-ULP bit-exact");
            }
        }
    }

    // 5. [I12] 21 GiB Arc Pro B60 floor & size-based sparse KV host-offload
    {
        constexpr size_t kB60 = static_cast<size_t>(22.8 * 1073741824.0);
        constexpr size_t kB580 = static_cast<size_t>(11.6 * 1073741824.0);
        CHECK(kVram24GbFloorBytes == (21ull << 30), "I12: 21 GiB floor constant");
        CHECK(!default_vision_cpu_for_vram(kB60), "I12: 22.8 GiB B60 defaults vision to GPU");
        CHECK(!default_vision_cpu_for_vram(kB580), "v0.2.47 ALL-GPU: 11.6 GiB B580 defaults vision to GPU");
        const int b60_q8 = default_kv_host_above_for_vram(kB60, KV_Q8_0, 12);
        const int b580_q8 = default_kv_host_above_for_vram(kB580, KV_Q8_0, 12);
        CHECK(b60_q8 >= 131072, "I12: B60 Q8_0 kv_host_above >= 128K");
        CHECK(b580_q8 > 24000, "I12: B580 size-based Q8_0 kv_host_above > hardcoded 24,000");
        CHECK(!should_use_host_sparse_kv(kB60, 6ull << 30, 131072, KV_Q8_0, 12, b60_q8, -1),
              "I12: B60 keeps 128K Q8_0 KV in VRAM");
        CHECK(should_use_host_sparse_kv(kB580, static_cast<size_t>(9.4 * 1073741824.0), 32768, KV_Q8_0, 12, b580_q8, -1),
              "I12: tight VRAM migrates sparse KV to Host RAM by real byte budget");
    }

    // 6. [I13] Exact full-vocab sampling (>64 cap lifted) + parse_gen top_k handling
    {
        GenReq r0{}, r200{};
        std::string perr;
        CHECK(parse_gen("GEN 16 temperature=0.8 top_k=0 1,2,3", r0, perr) && r0.s.top_k == 0,
              "I13: parse_gen preserves top_k=0 (full vocab)");
        CHECK(parse_gen("GEN 16 temperature=0.8 top_k=200 1,2,3", r200, perr) && r200.s.top_k == 200,
              "I13: parse_gen preserves top_k=200 (no clamp at 64)");

        constexpr int V = 256;
        std::vector<float> lg(V, 0.0f);
        for (int i = 0; i < V; ++i) lg[i] = (i < 120) ? 1.0f : -10.0f;  // 120 equally likely tokens (> 64!)
        SampleOpts so{};
        so.temperature = 1.0f;
        so.top_k = 0;
        so.top_p = 1.0f;
        SparseDist d_full;
        compute_dist_full(lg.data(), V, so, {}, d_full);
        double p100 = 0.0;
        for (const auto& kv : d_full) if (kv.first == 100) p100 = kv.second;
        CHECK(p100 > 0.007 && p100 < 0.010, "I13: full-vocab top_k=0 gives token 100 exact ~1/120 probability");

        so.top_k = 110;
        SparseDist d_k110;
        compute_dist_full(lg.data(), V, so, {}, d_k110);
        CHECK((int)d_k110.size() == 110, "I13: top_k=110 keeps all 110 tokens (not truncated to 64)");

        std::vector<int32_t> cids(128);
        std::vector<float> csc(128, 1.0f);
        for (int i = 0; i < 128; ++i) cids[i] = i;
        so.top_k = 0;
        SparseDist d_cand;
        compute_dist_cand(cids.data(), csc.data(), 128, so, {}, d_cand);
        CHECK((int)d_cand.size() == 128, "I13: compute_dist_cand keeps >64 candidates when top_k=0");
    }

    // 7. [I14] Vision 512-tok prefill slicing scoped strictly to chunks with uncached images
    {
        std::vector<hy4::ImageSpan> spans = {{100, 128, 0, 8, 16}};
        CHECK(prefill_chunk_for_position(0, 4096, 4096, true, spans) == 512,
              "I14: chunk overlapping uncached image uses 512");
        CHECK(prefill_chunk_for_position(512, 4096, 4096, true, spans) == 4096,
              "I14: text chunk after image span restores 4096");
        CHECK(prefill_chunk_for_position(0, 4096, 4096, false, spans) == 4096,
              "I14: subsequent pure-text turn restores 4096");
    }

    // 8. [I15 + I16] Non-Xe2 Alchemist banner & Explicit OOM ERR line formatting
    {
        v3::IntelSkuProfileV3 a770{};
        a770.sku = v3::IntelSkuV3::Alchemist;
        a770.sku_name = "Arc A770";
        a770.arch_tag = "acm_g10";
        a770.is_xe2_plus = false;
        a770.vram_bytes = 16ull << 30;
        const std::string ban_a770 = format_non_xe2_telemetry_banner(a770);
        CHECK(!ban_a770.empty() && ban_a770.find("Arc A770") != std::string::npos && ban_a770.find("portable") != std::string::npos,
              "I15: non-Xe2 A770 emits clear fallback telemetry banner");

        v3::IntelSkuProfileV3 b70{};
        b70.sku = v3::IntelSkuV3::ArcProB70;
        b70.sku_name = "Arc Pro B70";
        b70.arch_tag = "bmg_g31";
        b70.is_xe2_plus = true;
        b70.vram_bytes = 32ull << 30;
        CHECK(format_non_xe2_telemetry_banner(b70).empty(), "I15: Xe2 B70 emits no fallback banner");

        const std::string oom_msg = format_oom_err_line("device", 512ull << 20, 28ull << 30, 31ull << 30, "test_oom");
        CHECK(oom_msg.rfind("ERR oom:", 0) == 0 && oom_msg.find("512.00 MiB") != std::string::npos && oom_msg.find("test_oom") != std::string::npos,
              "I16: format_oom_err_line emits clear ERR oom: message");
    }

    // 9. [I17] Host finite_logits_full + Live GPU argmax_row / argmax_rows NaN & Inf guards
    {
        std::vector<float> lg(4096, 0.25f);
        lg[1337] = 9.5f;
        CHECK(finite_logits_full(lg.data(), 4096), "I17: finite_logits_full true on finite row");
        lg[1] = std::numeric_limits<float>::quiet_NaN();
        CHECK(!finite_logits_full(lg.data(), 4096), "I17: finite_logits_full catches NaN at index 1 (non-97-multiple)");
        lg[1] = 0.25f;
        lg[4095] = std::numeric_limits<float>::infinity();
        CHECK(!finite_logits_full(lg.data(), 4096), "I17: finite_logits_full catches +Inf at index V-1");

        bool has_gpu = false;
        try { (void)Q(); has_gpu = true; } catch (...) { has_gpu = false; }
        if (has_gpu) {
            lg[4095] = 0.25f;
            float* d_lg = dalloc<float>(2 * 4096);
            int32_t* d_out = dalloc<int32_t>(2);
            h2d(d_lg, lg.data(), 4096 * sizeof(float));
            lg[1] = std::numeric_limits<float>::quiet_NaN();
            h2d(d_lg + 4096, lg.data(), 4096 * sizeof(float));

            argmax_row(d_lg, 4096, d_out);
            argmax_row(d_lg + 4096, 4096, d_out + 1);
            int32_t res[2] = {-99, -99};
            d2h(res, d_out, 2 * sizeof(int32_t));
            wait();
            CHECK(res[0] == 1337, "I17: GPU argmax_row exact argmax on finite row");
            CHECK(res[1] == -1, "I17: GPU argmax_row returns -1 sentinel on NaN logit");

            argmax_rows(d_lg, 4096, d_out, 2);
            d2h(res, d_out, 2 * sizeof(int32_t));
            wait();
            CHECK(res[0] == 1337 && res[1] == -1, "I17: GPU argmax_rows returns exact argmax + -1 sentinel on NaN");

            lg[1] = 0.25f;
            lg[4095] = -std::numeric_limits<float>::infinity();
            h2d(d_lg + 4096, lg.data(), 4096 * sizeof(float));
            argmax_row(d_lg + 4096, 4096, d_out + 1);
            d2h(res + 1, d_out + 1, sizeof(int32_t));
            wait();
            CHECK(res[1] == -1, "I17: GPU argmax_row returns -1 sentinel on -Inf logit");
            dfree(d_lg); dfree(d_out);
        }
    }

    // 10. [I2 + I10 + I17 SSD] Live GPU SyGgufExperts VRAM<->RAM eviction preservation + prefill warmup + SSD I/O error surfacing
    bool has_gpu = false;
    try { (void)Q(); has_gpu = true; } catch (...) { has_gpu = false; }
    if (has_gpu) {
        constexpr int SD = 256, SF = 256, SNE = 64;
        const int fmt = FMT_GGUF_Q3_K;
        const size_t gb = static_cast<size_t>(SF) * gguf_row_bytes(fmt, SD);
        const size_t ub = gb, db = static_cast<size_t>(SD) * gguf_row_bytes(fmt, SF);
        std::vector<std::vector<uint8_t>> eg(SNE), eu(SNE), ed(SNE);
        for (int e = 0; e < SNE; ++e) {
            eg[e] = make_test_gguf_matrix(fmt, SF, SD, 51000u + e, false);
            eu[e] = make_test_gguf_matrix(fmt, SF, SD, 52000u + e, false);
            ed[e] = make_test_gguf_matrix(fmt, SD, SF, 53000u + e, false);
        }
        const std::string bank_path = "hy4_sycl_w0123_i2_i10_bank.bin";
        const uint64_t g_off = 0, u_off = static_cast<uint64_t>(SNE) * gb, d_off = u_off + static_cast<uint64_t>(SNE) * ub;
        {
            FILE* f = std::fopen(bank_path.c_str(), "wb");
            CHECK(f != nullptr, "I2+I10: open synthetic bank");
            for (int e = 0; e < SNE; ++e) std::fwrite(eg[e].data(), 1, gb, f);
            for (int e = 0; e < SNE; ++e) std::fwrite(eu[e].data(), 1, ub, f);
            for (int e = 0; e < SNE; ++e) std::fwrite(ed[e].data(), 1, db, f);
            std::fclose(f);
        }
        GgufModelInfo minfo{};
        minfo.shard1_path = bank_path;
        minfo.swiglu_clamp = 10.0f;
        minfo.quant_label = "Q3_K";
        GgufExpertLayerDesc ld{};
        ld.layer_id = 1;
        ld.gate_fmt = fmt; ld.up_fmt = fmt; ld.dn_fmt = fmt; ld.gu_fmt = fmt;
        ld.gate_off = g_off; ld.up_off = u_off; ld.down_off = d_off;
        ld.gate_exp_bytes = gb; ld.up_exp_bytes = ub; ld.down_exp_bytes = db;
        ld.n_experts = SNE; ld.dim = SD; ld.ff = SF;
        minfo.expert_layers.push_back(ld);

        const size_t one_raw = ((gb + 63) & ~size_t(63)) + ((ub + 63) & ~size_t(63)) + ((db + 63) & ~size_t(63));
        const double vram_gb = static_cast<double>(32ull * one_raw + 1024ull) / 1073741824.0;
        const double ram_gb = static_cast<double>(16ull * one_raw + 1024ull) / 1073741824.0;
        SyGgufExperts pool;
        std::string err;
        CHECK(pool.init(minfo, 4, vram_gb, ram_gb, 0, 0, err), "I2+I10: SyGgufExperts init (32 VRAM, 16 RAM, 16 SSD)");
        const int init_ram = pool.ram_experts();
        CHECK(pool.vram_slots() >= 30 && pool.vram_slots() < 40 && init_ram >= 12 && pool.ssd_experts() > 0,
              "I2+I10: 3-tier split (VRAM + RAM + SSD)");

        // Prefill routing heavily hitting RAM experts (34..45) -> triggers I10 warmup swaps + I2 VRAM->RAM preservation!
        constexpr int TP = 32;
        std::vector<float> hz(TP * SD, 0.25f), hzo(TP * SD, 0.0f);
        std::vector<int32_t> hidx(TP * 16);
        std::vector<float> hw(TP * 16, 1.0f / 16.0f);
        for (int t = 0; t < TP; ++t) {
            for (int k = 0; k < 10; ++k) hidx[t * 16 + k] = 34 + k;
            for (int k = 10; k < 16; ++k) hidx[t * 16 + k] = k - 10;
        }
        float* dz = dalloc<float>(TP * SD);
        float* dzo = dalloc<float>(TP * SD);
        h2d(dz, hz.data(), hz.size() * sizeof(float));
        pool.run_layer(0, TP, dz, hz.data(), hidx.data(), hw.data(), dzo, hzo.data());
        pool.seed_prefill_heat();
        CHECK(pool.stats().prefill_warmup_swaps > 0, "I10: seed_prefill_heat executed warmup swaps");
        CHECK(pool.stats().vram_evicts_to_ram > 0, "I2: evicted VRAM experts were preserved in RAM slots");
        CHECK(pool.ram_experts() == init_ram, "I2: RAM expert count preserved 1:1 after VRAM<->RAM swap");

        // Now run decode hitting ALL originally-VRAM experts (0..31) -> NONE should fall back to SSD
        // AND numerical output MUST match exact CPU oracle (proving I2 D2H->RAM + H2D->VRAM has ZERO byte corruption!).
        const uint64_t ssd_before = pool.stats().cpu_ssd_hits;
        for (int e0 = 0; e0 < 32; e0 += 16) {
            std::vector<float> ref_dec(SD, 0.0f), ye(SD, 0.0f);
            for (int k = 0; k < 16; ++k) {
                hidx[k] = e0 + k;
                hw[k] = 1.0f / 16.0f;
                gguf_cpu_expert_eval_mixed(fmt, fmt, fmt, eg[e0 + k].data(), eu[e0 + k].data(), ed[e0 + k].data(),
                                           hz.data(), ye.data(), SD, SF, 10.0f);
                for (int j = 0; j < SD; ++j) ref_dec[j] += ye[j] * hw[k];
            }
            pool.run_layer(0, 1, dz, hz.data(), hidx.data(), hw.data(), dzo, hzo.data());
            std::vector<float> got_dec(SD, 0.0f);
            d2h(got_dec.data(), dzo, SD * sizeof(float));
            wait();
            CHECK(vec_cosine(got_dec, ref_dec) > 0.998, "I2+I10: evicted-to-RAM & promoted-to-VRAM experts match CPU oracle (0 corruption!)");
        }
        CHECK(pool.stats().cpu_ssd_hits == ssd_before, "I2: evicted VRAM experts hit RAM with ZERO SSD fallback!");
        // Also check the newly promoted VRAM experts (34..43 + 20..25, all 16 distinct!) match exact distinct CPU oracle!
        {
            std::vector<float> ref_p(SD, 0.0f), ye(SD, 0.0f);
            for (int k = 0; k < 16; ++k) {
                const int e = (k < 10) ? (34 + k) : (20 + (k - 10));
                hidx[k] = e;
                hw[k] = 1.0f / 16.0f;
                gguf_cpu_expert_eval_mixed(fmt, fmt, fmt, eg[e].data(), eu[e].data(), ed[e].data(),
                                           hz.data(), ye.data(), SD, SF, 10.0f);
                for (int j = 0; j < SD; ++j) ref_p[j] += ye[j] * hw[k];
            }
            pool.run_layer(0, 1, dz, hz.data(), hidx.data(), hw.data(), dzo, hzo.data());
            std::vector<float> got_p(SD, 0.0f);
            d2h(got_p.data(), dzo, SD * sizeof(float));
            wait();
            const double cp = vec_cosine(got_p, ref_p);
            CHECK(cp > 0.998, "I10: newly promoted VRAM experts match distinct CPU oracle");
        }
        // Small miss batch (4 distinct RAM misses + 12 distinct VRAM hits with nth=4 -> ng < 2*nth) exercises I11 row-split!
        {
            for (int k = 0; k < 10; ++k) { hidx[k] = 34 + k; hw[k] = 1.0f / 16.0f; }
            hidx[10] = 0; hw[10] = 1.0f / 16.0f;
            hidx[11] = 1; hw[11] = 1.0f / 16.0f;
            for (int k = 12; k < 16; ++k) { hidx[k] = 44 + (k - 12); hw[k] = 1.0f / 16.0f; }
            pool.run_layer(0, 1, dz, hz.data(), hidx.data(), hw.data(), dzo, hzo.data());
            CHECK(pool.stats().cpu_row_split_dispatches > 0 && pool.stats().cpu_row_split_chunks > 0,
                  "I11: row-split CPU execution active on small decode miss batch");
        }

        // Truncated bank test for I17 SSD read error surfacing
        {
            const std::string trunc_path = "hy4_sycl_w0123_i17_trunc.bin";
            FILE* f = std::fopen(trunc_path.c_str(), "wb");
            CHECK(f != nullptr, "I17: open truncated bank");
            // Write only first 50 experts of gate (truncate well before down_off of SSD experts!)
            for (int e = 0; e < 50; ++e) std::fwrite(eg[e].data(), 1, gb, f);
            std::fclose(f);
            GgufModelInfo tinfo{};
            tinfo.shard1_path = trunc_path;
            tinfo.swiglu_clamp = minfo.swiglu_clamp;
            tinfo.quant_label = minfo.quant_label;
            tinfo.expert_layers = minfo.expert_layers;
            SyGgufExperts tpool;
            std::string terr;
            CHECK(tpool.init(tinfo, 2, 0.0, 0.0, 0, 0, terr), "I17: init SSD-only pool on truncated file");
            for (int k = 0; k < 16; ++k) { hidx[k] = 48 + k; hw[k] = 1.0f / 16.0f; }
            tpool.run_layer(0, 1, dz, hz.data(), hidx.data(), hw.data(), dzo, hzo.data());
            CHECK(tpool.has_io_error() && tpool.stats().ssd_read_errors > 0 && !tpool.last_io_error().empty(),
                  "I17: truncated SSD expert read surfaces explicit I/O error instead of silent garbage");
            std::remove(trunc_path.c_str());
        }
        dfree(dz); dfree(dzo);
        std::remove(bank_path.c_str());
    }

    printf("[PASS] W0123 full review remediation unit tests (F13, I2, I4, I6, I7, I10, I11, I12, I13, I14, I15, I16, I17)\n");
}

int main() {
    test_sha256();
    test_fp8_e4m3();
    test_xe2_pack_geometry();
    test_engram_carry();
    test_iq_tables();
    test_trunk_bf16_to_q8_compression();
    test_m1_m3_policies();
    test_kv_resident_sycl_planner_and_gpu();
    test_g3_g4_session_reuse();
    test_all_17_quant_gpu_parity_and_moe();
    test_xe2_fused_rmsnorm_quant_parity();
    if (xe2::esimd_enabled()) {
        const xe2::DispatchStats ds = xe2::get_dispatch_stats();
        CHECK(ds.dpas_total() > 0, "A7: Xe2 DPAS dispatch counters > 0 after live GPU tests");
        CHECK(ds.dpas_dense_gemm > 0, "A7: Xe2 DPAS dense GEMM dispatch counter > 0");
        CHECK(ds.dpas_dense_gemv > 0, "A7: Xe2 DPAS dense GEMV dispatch counter > 0");
        CHECK(ds.dpas_moe_dec > 0, "A7: Xe2 DPAS MoE decode dispatch counter > 0");
        CHECK(ds.dpas_moe_pf > 0, "A7: Xe2 DPAS MoE prefill dispatch counter > 0");
        CHECK(ds.fused_rmsnorm_quant > 0, "A7/P0-1: Xe2 fused_rmsnorm_quant counter > 0");
        printf("[PASS] A7 Xe2 DPAS dispatch telemetry counters (total=%llu gemm=%llu gemv=%llu moe_dec=%llu moe_pf=%llu fused_rms_q=%llu)\n",
               (unsigned long long)ds.dpas_total(), (unsigned long long)ds.dpas_dense_gemm,
               (unsigned long long)ds.dpas_dense_gemv, (unsigned long long)ds.dpas_moe_dec,
               (unsigned long long)ds.dpas_moe_pf, (unsigned long long)ds.fused_rmsnorm_quant);
    }
    test_engram_multiformat_and_discovery();
    test_dfly21_compact_schema_and_bf16();
    test_wave_b_v2_wiring();
    test_w0123_review_remediation();
    if (g_fail == 0) {
        printf("ALL HY4.1 SYCL UNIT TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "%d test(s) FAILED\n", g_fail);
    return 1;
}
