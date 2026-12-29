// SPDX-License-Identifier: MIT
// test_hy4_sycl_v2.dp.cpp - Standalone unit, numerical accuracy, WDDM command_graph safety, and
// Arc Pro B70 (Xe2 bmg-g31) kernel benchmark harness for Hy4.1-Flash SYCL Rewrite #7 + #8:
//   1. sy_esimd_moe_v2: Raw-GGUF MT=4/8 ESIMD s8 XMX DPAS MoE prefill (IQ2_XXS, IQ2_S, Q2_K, Q3_K folded,
//      IQ3_XXS, Q4_K, Q6_K, Q8_0, mixed gate!=up) vs old 2-token `gemv16<F, 2>` (`hy4s::xe2::moe_prefill_grouped`)!
//   2. sy_l0_copy_engine: Level Zero V2 Copy Engine (`qc`) + 512-slot streaming ring + Layer-Major 32K-128K
//      superchunk scheduler + WDDM-safe GPU-side resident routing + SYCL `command_graph` replay!
//   3. sy_esimd_mla_q8: Tiled ESIMD Q8_0 MLA attention vs scalar `mla_attend_quant`, XMX DPAS `indexer_score_xmx_v2`
//      vs scalar `score_dev_impl`, and BF16 XMX `bf16_gemm_xmx_v2` vs scalar BF16 GEMV!
//
// Build command (Windows/Linux oneAPI icpx, Xe2 AOT bmg-g31):
//   icpx -fsycl -fsycl-targets=spir64_gen -fsycl-device-code-split=per_kernel \
//        -Xsycl-target-backend=spir64_gen "-device bmg-g31 -options \"-cl-fp32-correctly-rounded-divide-sqrt\"" \
//        -std=c++20 -O2 -Iengine/include -Iengine/src/hy4flash/sycl \
//        engine/src/hy4flash/sycl/test_hy4_sycl_v2.dp.cpp \
//        engine/src/hy4flash/sycl/sy_esimd_moe_v2.dp.cpp \
//        engine/src/hy4flash/sycl/sy_l0_copy_engine.cpp \
//        engine/src/hy4flash/sycl/sy_esimd_mla_q8.dp.cpp \
//        engine/src/hy4flash/sycl/sy_xe2_esimd.dp.cpp \
//        engine/src/hy4flash/sycl/sy_mla.cpp \
//        engine/src/hy4flash/sycl/sy_gguf_tables.cpp \
//        -o test_hy4_sycl_v2.exe

#include "sy_common.h"
#include "sy_esimd_mla_q8.dp.hpp"
#include "sy_esimd_moe_v2.dp.hpp"
#include "sy_gguf_tables.hpp"
#include "sy_indexer.h"
#include "sy_l0_copy_engine.hpp"
#include "sy_mla.h"
#include "sy_xe2_esimd.hpp"
#include "sy_xe2_mla.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
double elapsed_ms(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint16_t f32_to_fp16(float f) {
    const sycl::half h = static_cast<sycl::half>(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float fp16_to_f32(uint16_t bits) {
    sycl::half h;
    std::memcpy(&h, &bits, 2);
    return static_cast<float>(h);
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void wr16(uint8_t* p, uint16_t v) { p[0] = static_cast<uint8_t>(v & 0xFFu); p[1] = static_cast<uint8_t>(v >> 8); }
uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8); }
uint32_t rd32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
uint32_t parity_s8(uint32_t s7) {
    uint32_t p = s7 ^ (s7 >> 4);
    p ^= (p >> 2);
    p ^= (p >> 1);
    return (s7 & 127u) | ((p & 1u) << 7);
}

struct ErrMetrics {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cosine = 1.0;
};

ErrMetrics compare_vecs(const float* got, const float* ref, size_t n) {
    ErrMetrics m{};
    double dot = 0.0, ng = 0.0, nr = 0.0, nd = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i];
        if (!std::isfinite(g)) { m.max_abs = 1e9; m.cosine = 0.0; return m; }
        const double d = std::fabs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        nd += d * d;
    }
    m.rel_l2 = (nr > 0.0) ? std::sqrt(nd / nr) : std::sqrt(nd);
    m.cosine = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    return m;
}

// -----------------------------------------------------------------------------
// Cleanroom Raw-GGUF Synthetic Weight Generator & Exact CPU Dequantizer
// -----------------------------------------------------------------------------
void fill_raw_gguf_matrix(int fmt, uint8_t* out, int N, int K, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t rb = hy4s::gguf_row_bytes(fmt, K);
    const int nb = K / hy4s::gguf_block_elems(fmt);
    const int bb = hy4s::gguf_block_bytes(fmt);
    std::memset(out, 0, static_cast<size_t>(N) * rb);

    for (int r = 0; r < N; ++r) {
        uint8_t* row = out + static_cast<size_t>(r) * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * bb;
            const float d = 0.002f + 0.003f * (static_cast<float>(rng() & 255u) / 255.0f);
            const float dmin = 0.001f + 0.002f * (static_cast<float>(rng() & 255u) / 255.0f);
            if (fmt == hy4s::FMT_GGUF_Q8_0) {
                wr16(blk, f32_to_fp16(d));
                for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 255) - 127));
            } else if (fmt == hy4s::FMT_GGUF_Q2_K) {
                for (int i = 0; i < 16; ++i) blk[i] = static_cast<uint8_t>((rng() & 15u) | ((rng() & 15u) << 4));
                for (int i = 0; i < 64; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 255u);
                wr16(blk + 80, f32_to_fp16(d * 0.5f));
                wr16(blk + 82, f32_to_fp16(dmin * 0.5f));
            } else if (fmt == hy4s::FMT_GGUF_Q3_K) {
                for (int i = 0; i < 32; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);       // hmask
                for (int i = 0; i < 64; ++i) blk[32 + i] = static_cast<uint8_t>(rng() & 255u);  // qs
                for (int i = 0; i < 12; ++i) blk[96 + i] = static_cast<uint8_t>(rng() & 255u);  // scales
                // Explicitly inject worst-case Q3_K folding boundaries: sc = -32 (raw 0) with q = -4 (lo2=0, hm=0) -> (-q)*sc = -128!
                // AND sc = +31 (raw 63) with q = -4 -> (-q)*sc = +124!
                if (r < 4 && b == 0) {
                    blk[0] = 0x00u;     // hmask bits = 0 -> hbit = 4
                    blk[32] = 0x00u;    // lo2 = 0 -> q = -4
                    blk[96] = 0x00u;    // g16=0: lo4=0, hi2=0 -> sc = 0 - 32 = -32!
                    blk[104] = 0x00u;
                    blk[97] = 0x0Fu;    // g16=1: lo4=15, hi2=3 -> sc = 63 - 32 = +31!
                    blk[105] = 0x03u;
                }
                wr16(blk + 108, f32_to_fp16(d * 0.25f));
            } else if (fmt == hy4s::FMT_GGUF_Q4_K) {
                wr16(blk, f32_to_fp16(d * 0.1f));
                wr16(blk + 2, f32_to_fp16(dmin * 0.1f));
                for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng() & 255u);
                for (int i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>(rng() & 255u);
            } else if (fmt == hy4s::FMT_GGUF_Q6_K) {
                for (int i = 0; i < 128; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
                for (int i = 0; i < 64; ++i) blk[128 + i] = static_cast<uint8_t>(rng() & 255u);
                for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rng() % 63) - 31));
                wr16(blk + 208, f32_to_fp16(d * 0.05f));
            } else if (fmt == hy4s::FMT_GGUF_IQ2_XXS) {
                wr16(blk, f32_to_fp16(d * 0.15f));
                for (int i = 2; i < 66; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            } else if (fmt == hy4s::FMT_GGUF_IQ2_S) {
                wr16(blk, f32_to_fp16(d * 0.15f));
                for (int i = 2; i < 82; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            } else if (fmt == hy4s::FMT_GGUF_IQ3_XXS) {
                wr16(blk, f32_to_fp16(d * 0.08f));
                for (int i = 2; i < 98; ++i) blk[i] = static_cast<uint8_t>(rng() & 255u);
            }
        }
    }
}

float cpu_dequant_elem(int fmt, const uint8_t* row, int k) {
    const auto& tbl = hy4s::gguf_host_tables();
    if (fmt == hy4s::FMT_GGUF_Q8_0) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 5) * 34u;
        return fp16_to_f32(rd16(blk)) * static_cast<float>(static_cast<int8_t>(blk[2 + (k & 31)]));
    } else if (fmt == hy4s::FMT_GGUF_Q2_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 84u;
        const int j = k & 255;
        const float d = fp16_to_f32(rd16(blk + 80));
        const float dmin = fp16_to_f32(rd16(blk + 82));
        const uint8_t scb = blk[j >> 4];
        const int n = j >> 7, q = (j & 127) >> 5, l = j & 31;
        const uint32_t q2 = (blk[16 + n * 32 + l] >> (2 * q)) & 3u;
        return d * static_cast<float>(scb & 15u) * static_cast<float>(q2) - dmin * static_cast<float>(scb >> 4);
    } else if (fmt == hy4s::FMT_GGUF_Q3_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 110u;
        const int j = k & 255;
        const int g16 = j >> 4;
        const float d = fp16_to_f32(rd16(blk + 108));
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
        return d * static_cast<float>(sc) * static_cast<float>(lo2 - hbit);
    } else if (fmt == hy4s::FMT_GGUF_Q4_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 144u;
        const int j = k & 255;
        const int ib = j >> 5;
        const float d = fp16_to_f32(rd16(blk));
        const float dmin = fp16_to_f32(rd16(blk + 2));
        const uint8_t* sp = blk + 4;
        uint32_t sc = 0, mn = 0;
        if (ib < 4) { sc = sp[ib] & 63u; mn = sp[4 + ib] & 63u; }
        else {
            const int jj = ib - 4;
            sc = (sp[8 + jj] & 15u) | ((sp[jj] >> 6) << 4);
            mn = (sp[8 + jj] >> 4) | ((sp[4 + jj] >> 6) << 4);
        }
        const uint32_t q4 = (blk[16 + (ib >> 1) * 32 + (j & 31)] >> ((ib & 1) * 4)) & 15u;
        return d * static_cast<float>(sc) * static_cast<float>(q4) - dmin * static_cast<float>(mn);
    } else if (fmt == hy4s::FMT_GGUF_Q6_K) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 210u;
        const int j = k & 255;
        const float d = fp16_to_f32(rd16(blk + 208));
        const float eff = d * static_cast<float>(static_cast<int8_t>(blk[192 + (j >> 4)]));
        const int h = j >> 7, q = (j & 127) >> 5, l = j & 31;
        const int lo = (blk[h * 64 + (q & 1) * 32 + l] >> ((q >> 1) * 4)) & 15;
        const int hi = (blk[128 + h * 32 + l] >> (2 * q)) & 3;
        return eff * static_cast<float>((lo | (hi << 4)) - 32);
    } else if (fmt == hy4s::FMT_GGUF_IQ2_XXS) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 66u;
        const int j = k & 255;
        const int s = j >> 5, l = (j >> 3) & 3, e = j & 7;
        const float d = fp16_to_f32(rd16(blk));
        const uint32_t a = rd32(blk + 2 + 8 * s);
        const uint32_t c = rd32(blk + 6 + 8 * s);
        const uint32_t idx = (a >> (8 * l)) & 255u;
        const uint32_t sgn = parity_s8((c >> (7 * l)) & 127u);
        const float eff = d * (0.5f + static_cast<float>(c >> 28)) * 0.25f;
        const float gv = static_cast<float>((tbl.iq2xxs_grid[idx] >> (8 * e)) & 255u);
        return eff * (((sgn >> e) & 1u) ? -gv : gv);
    } else if (fmt == hy4s::FMT_GGUF_IQ2_S) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 82u;
        const int j = k & 255;
        const int s = j >> 5, l = (j >> 3) & 3, e = j & 7;
        const float d = fp16_to_f32(rd16(blk));
        const uint32_t idx = static_cast<uint32_t>(blk[2 + 4 * s + l]) |
                             (((static_cast<uint32_t>(blk[66 + s]) >> (2 * l)) & 3u) << 8);
        const uint32_t sgn = static_cast<uint32_t>(blk[34 + 4 * s + l]);
        const uint32_t sc4 = (l < 2) ? (blk[74 + s] & 15u) : (blk[74 + s] >> 4);
        const float eff = d * (0.5f + static_cast<float>(sc4)) * 0.25f;
        const float gv = static_cast<float>((tbl.iq2s_grid[idx] >> (8 * e)) & 255u);
        return eff * (((sgn >> e) & 1u) ? -gv : gv);
    } else if (fmt == hy4s::FMT_GGUF_IQ3_XXS) {
        const uint8_t* blk = row + static_cast<size_t>(k >> 8) * 98u;
        const int j = k & 255;
        const int s = j >> 5, l = (j >> 3) & 3, e = j & 7;
        const float d = fp16_to_f32(rd16(blk));
        const uint32_t c = rd32(blk + 66 + 4 * s);
        const uint32_t sgn = parity_s8((c >> (7 * l)) & 127u);
        const float eff = d * (0.5f + static_cast<float>(c >> 28)) * 0.5f;
        const uint32_t g = tbl.iq3xxs_grid[blk[2 + 8 * s + 2 * l + (e >> 2)]];
        const float gv = static_cast<float>((g >> (8 * (e & 3))) & 255u);
        return eff * (((sgn >> e) & 1u) ? -gv : gv);
    }
    return 0.0f;
}

// CPU reference matching exact Q8_1 activation quantization (round half away from zero) to verify 0-bug kernel math!
void cpu_quant_q81_row(const float* x, int K, std::vector<float>& x_deq) {
    x_deq.resize(K);
    for (int b = 0; b < K; b += 32) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b + i]));
        const float d = amax / 127.0f;
        const float inv = amax > 1e-30f ? 127.0f / amax : 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float y = x[b + i] * inv;
            const int q = static_cast<int>(y + (y < 0.0f ? -0.5f : 0.5f));
            x_deq[b + i] = static_cast<float>(static_cast<int8_t>(q)) * d;
        }
    }
}

void cpu_moe_ref(int g_fmt, int u_fmt, int d_fmt,
                 const uint8_t* w_g, const uint8_t* w_u, const uint8_t* w_d,
                 const float* x, float* y, int D, int F, float clamp_lim, bool quant_act) {
    std::vector<float> x_use(x, x + D);
    if (quant_act) cpu_quant_q81_row(x, D, x_use);
    const size_t rbg = hy4s::gguf_row_bytes(g_fmt, D);
    const size_t rbu = hy4s::gguf_row_bytes(u_fmt, D);
    const size_t rbd = hy4s::gguf_row_bytes(d_fmt, F);

    std::vector<float> h(F);
    for (int r = 0; r < F; ++r) {
        double sg = 0.0, su = 0.0;
        for (int k = 0; k < D; ++k) {
            sg += static_cast<double>(cpu_dequant_elem(g_fmt, w_g + static_cast<size_t>(r) * rbg, k)) * x_use[k];
            su += static_cast<double>(cpu_dequant_elem(u_fmt, w_u + static_cast<size_t>(r) * rbu, k)) * x_use[k];
        }
        float gv = static_cast<float>(sg), uv = static_cast<float>(su);
        if (clamp_lim > 0.0f) {
            gv = std::min(gv, clamp_lim);
            uv = std::clamp(uv, -clamp_lim, clamp_lim);
        }
        h[r] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
    std::vector<float> h_use = h;
    if (quant_act) cpu_quant_q81_row(h.data(), F, h_use);
    for (int r = 0; r < D; ++r) {
        double sd = 0.0;
        for (int k = 0; k < F; ++k) {
            sd += static_cast<double>(cpu_dequant_elem(d_fmt, w_d + static_cast<size_t>(r) * rbd, k)) * h_use[k];
        }
        y[r] = static_cast<float>(sd);
    }
}

const char* fmt_name(int fmt) {
    switch (fmt) {
        case hy4s::FMT_GGUF_IQ2_XXS: return "IQ2_XXS";
        case hy4s::FMT_GGUF_IQ2_S:   return "IQ2_S";
        case hy4s::FMT_GGUF_Q2_K:    return "Q2_K";
        case hy4s::FMT_GGUF_Q3_K:    return "Q3_K";
        case hy4s::FMT_GGUF_IQ3_XXS: return "IQ3_XXS";
        case hy4s::FMT_GGUF_Q4_K:    return "Q4_K";
        case hy4s::FMT_GGUF_Q6_K:    return "Q6_K";
        case hy4s::FMT_GGUF_Q8_0:    return "Q8_0";
        default: return "UNKNOWN";
    }
}

// -----------------------------------------------------------------------------
// Suite 1: Raw-GGUF ESIMD MoE v2 Accuracy Tests (ALL Formats, MT=4 & MT=8, Mixed!)
// -----------------------------------------------------------------------------
int test_moe_v2_accuracy(sycl::queue& q) {
    std::printf("\n=== Suite 1: Raw-GGUF ESIMD s8 XMX DPAS MoE v2 Accuracy ===\n");
    int fails = 0;
    const int D = 256, F = 256;
    const int nexp = 3;
    const int ntoks[3] = {13, 37, 71};  // covers tail rows, MT=4 multi-block, MT=8 multi-block!
    const int P = ntoks[0] + ntoks[1] + ntoks[2];
    const int T = 48;
    const float clamp_lim = 10.0f;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
    std::vector<float> h_z(static_cast<size_t>(T) * D);
    for (float& v : h_z) v = dist(rng);
    std::vector<int32_t> h_ptok(P);
    for (int i = 0; i < P; ++i) h_ptok[i] = static_cast<int32_t>(rng() % T);

    float* d_z = sycl::malloc_device<float>(h_z.size(), q);
    int32_t* d_ptok = sycl::malloc_device<int32_t>(P, q);
    float* d_y = sycl::malloc_device<float>(static_cast<size_t>(P) * D, q);
    hy4s::xe2_v2::RawMoeItem* d_items = sycl::malloc_device<hy4s::xe2_v2::RawMoeItem>(nexp, q);
    q.memcpy(d_z, h_z.data(), h_z.size() * sizeof(float)).wait();
    q.memcpy(d_ptok, h_ptok.data(), P * sizeof(int32_t)).wait();

    hy4s::xe2_v2::MoeV2Workspace ws;

    struct Case { int gf, uf, df, mt; const char* label; };
    const std::vector<Case> cases = {
        {hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_IQ2_XXS, 4, "IQ2_XXS MT=4 (GRF128)"},
        {hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_IQ2_XXS, 8, "IQ2_XXS MT=8 (GRF256)"},
        {hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_IQ2_S,   4, "IQ2_S   MT=4 (L1 grid)"},
        {hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_IQ2_S,   8, "IQ2_S   MT=8 (L1 grid)"},
        {hy4s::FMT_GGUF_Q2_K,    hy4s::FMT_GGUF_Q2_K,    hy4s::FMT_GGUF_Q2_K,    4, "Q2_K    MT=4 (folded)"},
        {hy4s::FMT_GGUF_Q2_K,    hy4s::FMT_GGUF_Q2_K,    hy4s::FMT_GGUF_Q2_K,    8, "Q2_K    MT=8 (folded)"},
        {hy4s::FMT_GGUF_Q3_K,    hy4s::FMT_GGUF_Q3_K,    hy4s::FMT_GGUF_Q3_K,    4, "Q3_K    MT=4 (-(q*sc) int8 fold!)"},
        {hy4s::FMT_GGUF_Q3_K,    hy4s::FMT_GGUF_Q3_K,    hy4s::FMT_GGUF_Q3_K,    8, "Q3_K    MT=8 (-(q*sc) int8 fold!)"},
        {hy4s::FMT_GGUF_IQ3_XXS, hy4s::FMT_GGUF_IQ3_XXS, hy4s::FMT_GGUF_IQ3_XXS, 4, "IQ3_XXS MT=4"},
        {hy4s::FMT_GGUF_Q4_K,    hy4s::FMT_GGUF_Q4_K,    hy4s::FMT_GGUF_Q4_K,    8, "Q4_K    MT=8"},
        {hy4s::FMT_GGUF_Q6_K,    hy4s::FMT_GGUF_Q6_K,    hy4s::FMT_GGUF_Q6_K,    4, "Q6_K    MT=4"},
        {hy4s::FMT_GGUF_Q8_0,    hy4s::FMT_GGUF_Q8_0,    hy4s::FMT_GGUF_Q8_0,    8, "Q8_0    MT=8"},
        {hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_Q2_K,    hy4s::FMT_GGUF_Q3_K,    4, "MIXED   IQ2_S/Q2_K/Q3_K MT=4"},
        {hy4s::FMT_GGUF_IQ2_S,   hy4s::FMT_GGUF_Q2_K,    hy4s::FMT_GGUF_Q3_K,    8, "MIXED   IQ2_S/Q2_K/Q3_K MT=8"},
    };

    for (const auto& tc : cases) {
        const size_t bg = static_cast<size_t>(F) * hy4s::gguf_row_bytes(tc.gf, D);
        const size_t bu = static_cast<size_t>(F) * hy4s::gguf_row_bytes(tc.uf, D);
        const size_t bd = static_cast<size_t>(D) * hy4s::gguf_row_bytes(tc.df, F);
        std::vector<std::vector<uint8_t>> hg(nexp), hu(nexp), hd(nexp);
        std::vector<uint8_t*> dg(nexp), du(nexp), dd(nexp);
        std::vector<hy4s::xe2_v2::RawMoeItem> items(nexp);
        int pcur = 0;
        for (int e = 0; e < nexp; ++e) {
            hg[e].resize(bg); hu[e].resize(bu); hd[e].resize(bd);
            fill_raw_gguf_matrix(tc.gf, hg[e].data(), F, D, 100u + e * 3 + tc.gf);
            fill_raw_gguf_matrix(tc.uf, hu[e].data(), F, D, 200u + e * 3 + tc.uf);
            fill_raw_gguf_matrix(tc.df, hd[e].data(), D, F, 300u + e * 3 + tc.df);
            dg[e] = sycl::malloc_device<uint8_t>(bg, q);
            du[e] = sycl::malloc_device<uint8_t>(bu, q);
            dd[e] = sycl::malloc_device<uint8_t>(bd, q);
            q.memcpy(dg[e], hg[e].data(), bg);
            q.memcpy(du[e], hu[e].data(), bu);
            q.memcpy(dd[e], hd[e].data(), bd);
            items[e] = {dg[e], du[e], dd[e], pcur, ntoks[e]};
            pcur += ntoks[e];
        }
        q.memcpy(d_items, items.data(), nexp * sizeof(hy4s::xe2_v2::RawMoeItem)).wait();

        hy4s::xe2_v2::set_mt_override(tc.mt);
        q.memset(d_y, 0, static_cast<size_t>(P) * D * sizeof(float)).wait();
        const bool ok = hy4s::xe2_v2::moe_prefill_raw_v2(
            q, tc.gf, tc.uf, tc.df, d_items, nexp, T, P, d_z, d_ptok, d_y, ws, D, F, clamp_lim);
        q.wait_and_throw();

        std::vector<float> got(static_cast<size_t>(P) * D);
        q.memcpy(got.data(), d_y, got.size() * sizeof(float)).wait();

        std::vector<float> ref_q8(static_cast<size_t>(P) * D), ref_fp32(static_cast<size_t>(P) * D);
        for (int e = 0; e < nexp; ++e) {
            for (int r = 0; r < ntoks[e]; ++r) {
                const int p = items[e].pbase + r;
                const int tok = h_ptok[p];
                cpu_moe_ref(tc.gf, tc.uf, tc.df, hg[e].data(), hu[e].data(), hd[e].data(),
                            h_z.data() + static_cast<size_t>(tok) * D,
                            ref_q8.data() + static_cast<size_t>(p) * D, D, F, clamp_lim, true);
                cpu_moe_ref(tc.gf, tc.uf, tc.df, hg[e].data(), hu[e].data(), hd[e].data(),
                            h_z.data() + static_cast<size_t>(tok) * D,
                            ref_fp32.data() + static_cast<size_t>(p) * D, D, F, clamp_lim, false);
            }
        }
        const ErrMetrics m_exact = compare_vecs(got.data(), ref_q8.data(), got.size());
        const ErrMetrics m_fp32 = compare_vecs(got.data(), ref_fp32.data(), got.size());
        const bool pass = ok && m_exact.max_abs < 1e-3 && m_exact.cosine >= 0.99999 && m_fp32.cosine >= 0.9995;
        std::printf("  %-34s | vs_q8_ref max=%.2e cos=%.6f | vs_fp32 cos=%.6f | %s\n",
                    tc.label, m_exact.max_abs, m_exact.cosine, m_fp32.cosine, pass ? "PASS" : "FAIL");
        if (!pass) ++fails;

        for (int e = 0; e < nexp; ++e) {
            sycl::free(dg[e], q); sycl::free(du[e], q); sycl::free(dd[e], q);
        }
    }
    hy4s::xe2_v2::set_mt_override(0);

    // Check Q3_K raw vs packed memory savings (exact Hy4.1 geometry: 3 x 1536 x 1536 x 20,992 experts).
    const size_t q3_raw_exp = 3u * 1536u * hy4s::gguf_row_bytes(hy4s::FMT_GGUF_Q3_K, 1536);
    const size_t q3_pak_exp = 3u * hy4s::xe2::packed_bytes(hy4s::FMT_GGUF_Q3_K, 1536, 1536);
    const double saved_gib = static_cast<double>(q3_pak_exp - q3_raw_exp) * 20992.0 / (1024.0 * 1024.0 * 1024.0);
    std::printf("  [Q3_K Footprint] raw=%.2f MiB/exp vs packed=%.2f MiB/exp (+%.2f%% bloat eliminated = +%.2f GiB reclaimed across 20,992 experts!)\n",
                q3_raw_exp / 1048576.0, q3_pak_exp / 1048576.0,
                100.0 * (static_cast<double>(q3_pak_exp) / q3_raw_exp - 1.0), saved_gib);

    ws.release(q);
    sycl::free(d_z, q); sycl::free(d_ptok, q); sycl::free(d_y, q); sycl::free(d_items, q);
    return fails;
}

// -----------------------------------------------------------------------------
// Suite 2: L0 V2 Copy Engine, 512-Slot Ring, Layer-Major Superchunker & GPU Router
// -----------------------------------------------------------------------------
int test_l0_copy_and_router(sycl::queue& q) {
    std::printf("\n=== Suite 2: Level Zero V2 Copy Engine, 512-Slot Ring, Superchunker & GPU Router ===\n");
    int fails = 0;

    // 2A. L0 Copy Engine + 512-slot streaming ring wrap-around test.
    hy4s::l0v2::L0CopyEngine ce;
    const bool ce_ok = ce.init(q, "test_v2");
    const auto& ci = ce.info();
    std::printf("  [L0CopyEngine] init=%d l0_v2=%d copy_engine=%d direct_l0=%d ordinal=%d ambiguous=%d\n",
                ce_ok, ci.l0_v2_detected, ci.using_copy_engine, ci.using_direct_l0, ci.copy_queue_ordinal, ci.loader_ambiguous);
    if (!ce_ok) ++fails;

    hy4s::l0v2::ExpertStreamRing ring;
    constexpr size_t kSlotBytes = 64 * 1024;  // 64 KiB test slots -> 512 slots = 32 MiB VRAM
    const bool ring_ok = ring.init(q, ce, 512, kSlotBytes, 64ull << 20, true);
    if (!ring_ok || ring.num_slots() != 512) {
        std::printf("  [ExpertStreamRing 512] FAIL (init=%d slots=%d)\n", ring_ok, ring.num_slots());
        ++fails;
    } else {
        uint32_t* d_sum = sycl::malloc_device<uint32_t>(1, q);
        q.memset(d_sum, 0, sizeof(uint32_t)).wait();
        // Push 600 slots (forces wrap-around past 512!) in waves of 16 and verify checksum on compute queue!
        uint64_t expected_sum = 0;
        int wave_slots[16];
        for (int w = 0; w < 600; w += 16) {
            const int wn = std::min(16, 600 - w);
            for (int i = 0; i < wn; ++i) {
                const int sidx = ring.acquire_next_slot();
                wave_slots[i] = sidx;
                uint32_t* hp = reinterpret_cast<uint32_t*>(ring.slot(sidx).host_ptr);
                const uint32_t tag = static_cast<uint32_t>(w + i + 1);
                hp[0] = tag;
                hp[kSlotBytes / 4 - 1] = tag * 3u;
                expected_sum += tag + tag * 3u;
                ring.submit_h2d(sidx, hp, kSlotBytes, 0, w + i);
            }
            ring.barrier_compute_for_wave(q, wave_slots, wn);
            sycl::event ev_last{};
            for (int i = 0; i < wn; ++i) {
                const uint32_t* dp = reinterpret_cast<const uint32_t*>(ring.slot(wave_slots[i]).dev_ptr);
                ev_last = q.single_task([=]() {
                    *d_sum += dp[0] + dp[kSlotBytes / 4 - 1];
                });
            }
            ring.mark_wave_consumed(wave_slots, wn, ev_last);
        }
        ring.drain();
        q.wait_and_throw();
        uint32_t got_sum = 0;
        q.memcpy(&got_sum, d_sum, sizeof(uint32_t)).wait();
        sycl::free(d_sum, q);
        const bool pass = (got_sum == static_cast<uint32_t>(expected_sum)) && (ring.stats().ring_wraps >= 1);
        std::printf("  [ExpertStreamRing 512] slots=%d submitted=%llu wraps=%llu checksum=%u/%u | %s\n",
                    ring.num_slots(), (unsigned long long)ring.stats().slots_submitted,
                    (unsigned long long)ring.stats().ring_wraps, got_sum, (unsigned)expected_sum, pass ? "PASS" : "FAIL");
        if (!pass) ++fails;
        ring.release();
    }

    // 2B. Layer-Major 32K & 128K Superchunk Scheduler math verification (devcloud2 31.5 GiB & 64 GiB workstation).
    {
        const auto p32_devcloud = hy4s::l0v2::plan_layer_major_superchunk(131072, 4096, 20ull << 30, 4ull << 30, 32768);
        const auto p128_ws = hy4s::l0v2::plan_layer_major_superchunk(131072, 4096, 48ull << 30, 4ull << 30, 131072);
        const bool pass = (p32_devcloud.superchunk_tokens == 32768 && p32_devcloud.fp16_x_bytes == (768ull << 20) &&
                           p32_devcloud.io_reduction_factor >= 8.0 &&
                           p128_ws.superchunk_tokens == 131072 && p128_ws.io_reduction_factor >= 32.0);
        std::printf("  [LayerMajorPlan] 32K(devcloud2): S=%d x_fp16=%.0f MiB io_cut=%.1fx | 128K(64G): S=%d x_fp16=%.0f MiB io_cut=%.1fx | %s\n",
                    p32_devcloud.subchunks_per_super, p32_devcloud.fp16_x_bytes / 1048576.0, p32_devcloud.io_reduction_factor,
                    p128_ws.subchunks_per_super, p128_ws.fp16_x_bytes / 1048576.0, p128_ws.io_reduction_factor,
                    pass ? "PASS" : "FAIL");
        if (!pass) ++fails;
    }

    // 2C. GPU-side Hy4.1 top-k router + deduplicated resident jobs (M=8) + prefill CSR + SYCL command_graph test!
    {
        const int M = 8, E = 512, topk = 16;
        const float rscale = 3.998f;
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> ld(-4.0f, 4.0f);
        std::vector<float> h_logits(M * E), h_bias(E);
        for (float& v : h_logits) v = ld(rng);
        for (float& v : h_bias) v = ld(rng) * 0.25f;
        // Inject an exact tie between expert 17 and expert 42 for token 0 to verify lowest-index tie-break!
        h_logits[17] = 5.0f; h_bias[17] = 0.0f;
        h_logits[42] = 5.0f; h_bias[42] = 0.0f;

        float* d_logits = sycl::malloc_device<float>(M * E, q);
        float* d_bias = sycl::malloc_device<float>(E, q);
        int32_t* d_idx = sycl::malloc_device<int32_t>(M * topk, q);
        float* d_w = sycl::malloc_device<float>(M * topk, q);
        hy4s::l0v2::ExpertPtrTriple* d_tbl = sycl::malloc_device<hy4s::l0v2::ExpertPtrTriple>(E, q);
        hy4s::l0v2::MoeJobV2* d_jobs = sycl::malloc_device<hy4s::l0v2::MoeJobV2>(M * topk, q);
        int32_t* d_njobs = sycl::malloc_device<int32_t>(2, q);

        std::vector<hy4s::l0v2::ExpertPtrTriple> h_tbl(E);
        for (int e = 0; e < E; ++e) {
            h_tbl[e] = {reinterpret_cast<const uint8_t*>(0x100000ull + e * 64ull),
                        reinterpret_cast<const uint8_t*>(0x200000ull + e * 64ull),
                        reinterpret_cast<const uint8_t*>(0x300000ull + e * 64ull), 1u, 0u};
        }
        q.memcpy(d_logits, h_logits.data(), M * E * sizeof(float));
        q.memcpy(d_bias, h_bias.data(), E * sizeof(float));
        q.memcpy(d_tbl, h_tbl.data(), E * sizeof(hy4s::l0v2::ExpertPtrTriple)).wait();

        // Capture & replay inside SYCL command_graph (WDDM safety check: 0 hangs, 0 DEVICE_LOST!)
#if HY4S_HAS_GRAPH
        if (hy4s::dev_caps().has_graph) {
            sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> cg(q.get_context(), q.get_device());
            cg.begin_recording(q);
            hy4s::l0v2::gpu_route_topk_hy4(q, d_logits, d_bias, d_idx, d_w, M, E, topk, rscale);
            hy4s::l0v2::gpu_prep_resident_jobs(q, d_idx, d_w, d_tbl, d_jobs, d_njobs, M, E, topk);
            cg.end_recording(q);
            auto exec_g = cg.finalize();
            for (int rep = 0; rep < 10; ++rep) q.ext_oneapi_graph(exec_g);
            q.wait_and_throw();
        } else
#endif
        {
            hy4s::l0v2::gpu_route_topk_hy4(q, d_logits, d_bias, d_idx, d_w, M, E, topk, rscale);
            hy4s::l0v2::gpu_prep_resident_jobs(q, d_idx, d_w, d_tbl, d_jobs, d_njobs, M, E, topk);
            q.wait_and_throw();
        }

        std::vector<int32_t> g_idx(M * topk);
        std::vector<float> g_w(M * topk);
        std::vector<hy4s::l0v2::MoeJobV2> g_jobs(M * topk);
        int32_t g_njobs[2] = {};
        q.memcpy(g_idx.data(), d_idx, M * topk * sizeof(int32_t));
        q.memcpy(g_w.data(), d_w, M * topk * sizeof(float));
        q.memcpy(g_jobs.data(), d_jobs, M * topk * sizeof(hy4s::l0v2::MoeJobV2));
        q.memcpy(g_njobs, d_njobs, sizeof(g_njobs)).wait();

        // CPU reference router + deduplication check
        int bad_idx = 0, bad_jobs = 0;
        double max_werr = 0.0;
        std::vector<std::vector<std::pair<int, float>>> exp_toks(E);
        for (int m = 0; m < M; ++m) {
            std::vector<float> p(E), s(E);
            std::vector<int> ord(E);
            for (int e = 0; e < E; ++e) {
                p[e] = 1.0f / (1.0f + std::exp(-h_logits[m * E + e]));
                s[e] = p[e] + h_bias[e];
                ord[e] = e;
            }
            std::partial_sort(ord.begin(), ord.begin() + topk, ord.end(),
                              [&](int a, int b) { return s[a] > s[b] || (s[a] == s[b] && a < b); });
            float wsum = 0.0f;
            for (int k = 0; k < topk; ++k) wsum += p[ord[k]];
            for (int k = 0; k < topk; ++k) {
                if (g_idx[m * topk + k] != ord[k]) ++bad_idx;
                const float rw = p[ord[k]] / (wsum + 1e-20f) * rscale;
                max_werr = std::max(max_werr, static_cast<double>(std::fabs(g_w[m * topk + k] - rw)));
                exp_toks[ord[k]].push_back({m, rw});
            }
        }
        int ref_njobs = 0;
        for (int e = 0; e < E; ++e) {
            if (exp_toks[e].empty()) continue;
            if (ref_njobs >= g_njobs[0]) { ++bad_jobs; break; }
            const auto& jb = g_jobs[ref_njobs];
            if (jb.expert_id != e || jb.ntok != static_cast<int>(exp_toks[e].size()) || jb.gate != h_tbl[e].gate) ++bad_jobs;
            for (int r = 0; r < jb.ntok && r < static_cast<int>(exp_toks[e].size()); ++r) {
                if (jb.tok[r] != exp_toks[e][r].first) ++bad_jobs;
            }
            ++ref_njobs;
        }
        if (g_njobs[0] != ref_njobs || g_njobs[1] != 0) ++bad_jobs;
        const bool pass = (bad_idx == 0 && max_werr < 1e-5 && bad_jobs == 0);
        std::printf("  [GpuResidentRouter + Graph] M=%d uniq_jobs=%d/%d misses=%d idx_err=%d w_err=%.2e | %s\n",
                    M, g_njobs[0], ref_njobs, g_njobs[1], bad_idx, max_werr, pass ? "PASS" : "FAIL");
        if (!pass) ++fails;

        sycl::free(d_logits, q); sycl::free(d_bias, q); sycl::free(d_idx, q); sycl::free(d_w, q);
        sycl::free(d_tbl, q); sycl::free(d_jobs, q); sycl::free(d_njobs, q);
    }

    ce.shutdown();
    return fails;
}

// -----------------------------------------------------------------------------
// Suite 3: Tiled ESIMD Q8_0 MLA, XMX Sparse Indexer & BF16 XMX `lm_head` Accuracy
// -----------------------------------------------------------------------------
int test_mla_indexer_bf16_accuracy(sycl::queue& q) {
    std::printf("\n=== Suite 3: Tiled ESIMD Q8_0 MLA, XMX Indexer & BF16 XMX lm_head Accuracy ===\n");
    int fails = 0;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    // 3A. Tiled ESIMD Q8_0 MLA Attention (SWA window ring + Sparse list + Split-K + Sinks!)
    {
        const int cache_slots = 520;
        const int M = 4, NH = 64;
        const float theta = 10000.0f, eps = 1e-6f;
        std::vector<float> h_kv(cache_slots * hy4s::MLA_ROW), h_nw(hy4s::MLA_KV_LORA), h_sinks(NH);
        for (float& v : h_kv) v = dist(rng);
        for (float& v : h_nw) v = 0.7f + 0.3f * std::fabs(dist(rng));
        for (float& v : h_sinks) v = dist(rng) * 0.5f;

        float* d_kv = sycl::malloc_device<float>(h_kv.size(), q);
        float* d_nw = sycl::malloc_device<float>(h_nw.size(), q);
        float* d_sinks = sycl::malloc_device<float>(NH, q);
        uint8_t* d_cache = sycl::malloc_device<uint8_t>(cache_slots * hy4s::mla_v2::kMlaQ8SlotBytes, q);
        q.memcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float));
        q.memcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float));
        q.memcpy(d_sinks, h_sinks.data(), NH * sizeof(float)).wait();

        const bool wok = hy4s::mla_v2::mla_write_kv_q8_esimd_v2(q, d_kv, d_nw, d_cache, cache_slots, 0, nullptr, false, cache_slots, theta, eps);
        q.wait_and_throw();

        std::vector<hy4s::half> h_qa(static_cast<size_t>(M) * NH * hy4s::MLA_ROW);
        for (auto& v : h_qa) v = static_cast<hy4s::half>(dist(rng));
        hy4s::half* d_qa = sycl::malloc_device<hy4s::half>(h_qa.size(), q);
        hy4s::half* d_ctx_new = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * hy4s::MLA_KV_LORA, q);
        hy4s::half* d_ctx_ref = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * hy4s::MLA_KV_LORA, q);
        q.memcpy(d_qa, h_qa.data(), h_qa.size() * sizeof(hy4s::half)).wait();

        hy4s::MlaAttnArgs a{};
        a.M = M; a.NH = NH; a.p0 = 514; a.mode = hy4s::MLA_WINDOW; a.window = 512;
        a.ring = cache_slots; a.cache_slots = cache_slots; a.scale = 1.0f / std::sqrt(192.0f);

        // Reference: existing scalar mla_attend_quant on the exact same Q8_0 cache!
        hy4s::mla_attend_quant(hy4s::KV_Q8_0, d_qa, d_cache, d_sinks, d_ctx_ref, a, nullptr, false, nullptr, 0);
        q.wait_and_throw();

        const size_t ws_b = hy4s::mla_v2::mla_q8_workspace_bytes(M, NH, 4);
        void* d_ws = sycl::malloc_device<uint8_t>(ws_b, q);

        for (int sp : {1, 4}) {
            q.memset(d_ctx_new, 0, static_cast<size_t>(M) * NH * hy4s::MLA_KV_LORA * sizeof(hy4s::half)).wait();
            const bool aok = hy4s::mla_v2::mla_attend_q8_esimd_v2(q, d_qa, d_cache, d_sinks, d_ctx_new, a, nullptr, false, d_ws, ws_b, sp);
            q.wait_and_throw();
            std::vector<hy4s::half> g_h(static_cast<size_t>(M) * NH * hy4s::MLA_KV_LORA);
            std::vector<hy4s::half> r_h(g_h.size());
            q.memcpy(g_h.data(), d_ctx_new, g_h.size() * sizeof(hy4s::half));
            q.memcpy(r_h.data(), d_ctx_ref, r_h.size() * sizeof(hy4s::half)).wait();
            std::vector<float> gf(g_h.size()), rf(r_h.size());
            for (size_t i = 0; i < g_h.size(); ++i) { gf[i] = static_cast<float>(g_h[i]); rf[i] = static_cast<float>(r_h[i]); }
            const ErrMetrics m = compare_vecs(gf.data(), rf.data(), gf.size());
            const bool pass = wok && aok && m.max_abs < 2e-3 && m.cosine >= 0.9999;
            std::printf("  [MLA Q8_0 ESIMD SWA-64h splits=%d] max_err=%.2e cos=%.6f | %s\n",
                        sp, m.max_abs, m.cosine, pass ? "PASS" : "FAIL");
            if (!pass) ++fails;
        }
        sycl::free(d_ws, q); sycl::free(d_qa, q); sycl::free(d_ctx_new, q); sycl::free(d_ctx_ref, q);
        sycl::free(d_kv, q); sycl::free(d_nw, q); sycl::free(d_sinks, q); sycl::free(d_cache, q);
    }

    // 3B. XMX DPAS Sparse Indexer vs scalar score_dev_impl (T=8, G=2048, StepParams!)
    {
        const int T = 8, p0 = 8184, G = (p0 + T) >> 2, ldS = G + 16;
        const float hscale = 1.0f / std::sqrt(128.0f);
        std::vector<hy4s::half> h_iq(static_cast<size_t>(T) * 2048), h_pool(static_cast<size_t>(G) * 128);
        std::vector<float> h_hw(static_cast<size_t>(T) * 16);
        for (auto& v : h_iq) v = static_cast<hy4s::half>(dist(rng));
        for (auto& v : h_pool) v = static_cast<hy4s::half>(dist(rng));
        for (auto& v : h_hw) v = 0.5f + std::fabs(dist(rng));

        hy4s::half* d_iq = sycl::malloc_device<hy4s::half>(h_iq.size(), q);
        hy4s::half* d_pool = sycl::malloc_device<hy4s::half>(h_pool.size(), q);
        float* d_hw = sycl::malloc_device<float>(h_hw.size(), q);
        float* d_sc_new = sycl::malloc_device<float>(static_cast<size_t>(T) * ldS, q);
        float* d_sc_ref = sycl::malloc_device<float>(static_cast<size_t>(T) * ldS, q);
        hy4s::StepParams* d_step = sycl::malloc_device<hy4s::StepParams>(1, q);
        hy4s::StepParams h_step{}; h_step.p0 = p0; h_step.tree_on = 0;

        q.memcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(hy4s::half));
        q.memcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(hy4s::half));
        q.memcpy(d_hw, h_hw.data(), h_hw.size() * sizeof(float));
        q.memcpy(d_step, &h_step, sizeof(hy4s::StepParams)).wait();

        hy4s::idx::score_dev(d_iq, d_hw, d_pool, d_sc_ref, d_step, ldS, hscale, T);
        const bool iok = hy4s::mla_v2::indexer_score_xmx_v2(q, d_iq, d_hw, d_pool, nullptr, d_sc_new, p0, G, {}, d_step, ldS, hscale, T);
        q.wait_and_throw();

        std::vector<float> gn(static_cast<size_t>(T) * ldS), gr(static_cast<size_t>(T) * ldS);
        q.memcpy(gn.data(), d_sc_new, gn.size() * sizeof(float));
        q.memcpy(gr.data(), d_sc_ref, gr.size() * sizeof(float)).wait();
        double max_e = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
        int inf_mismatch = 0;
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < G; ++g) {
                const float a = gn[static_cast<size_t>(t) * ldS + g];
                const float b = gr[static_cast<size_t>(t) * ldS + g];
                if (std::isinf(a) != std::isinf(b)) ++inf_mismatch;
                else if (std::isfinite(a)) {
                    max_e = std::max(max_e, static_cast<double>(std::fabs(a - b)));
                    dot += static_cast<double>(a) * b;
                    ng += static_cast<double>(a) * a;
                    nr += static_cast<double>(b) * b;
                }
            }
        }
        const double cos = (ng > 0 && nr > 0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
        const bool pass = iok && inf_mismatch == 0 && max_e < 1e-3 && cos >= 0.99999;
        std::printf("  [Indexer XMX DPAS T=%d G=%d] max_err=%.2e cos=%.6f inf_mis=%d | %s\n",
                    T, G, max_e, cos, inf_mismatch, pass ? "PASS" : "FAIL");
        if (!pass) ++fails;

        sycl::free(d_iq, q); sycl::free(d_pool, q); sycl::free(d_hw, q);
        sycl::free(d_sc_new, q); sycl::free(d_sc_ref, q); sycl::free(d_step, q);
    }

    // 3C. Fast Vectorized BF16 XMX `lm_head` / Router (M = 1, 4, 8, 64; N = 2048 & 40000 strip-crossing!)
    {
        const int N = 40000, K = 512;  // N > 32768 tests 32K strip slicing!
        std::vector<uint16_t> h_w(static_cast<size_t>(N) * K);
        for (auto& v : h_w) v = f32_to_bf16(dist(rng) * 0.25f);
        uint16_t* d_w = sycl::malloc_device<uint16_t>(h_w.size(), q);
        q.memcpy(d_w, h_w.data(), h_w.size() * sizeof(uint16_t)).wait();

        for (int M : {1, 4, 8, 64}) {
            std::vector<uint16_t> h_x(static_cast<size_t>(M) * K);
            for (auto& v : h_x) v = f32_to_bf16(dist(rng));
            uint16_t* d_x = sycl::malloc_device<uint16_t>(h_x.size(), q);
            float* d_y = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
            q.memcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t)).wait();

            const bool bok = hy4s::mla_v2::bf16_gemm_xmx_v2(q, d_w, d_x, nullptr, nullptr, d_y, M, N, K);
            q.wait_and_throw();
            std::vector<float> got(static_cast<size_t>(M) * N);
            q.memcpy(got.data(), d_y, got.size() * sizeof(float)).wait();

            // Verify 256 sampled rows spanning strip 0 (0..32767) and strip 1 (32768..39999)
            std::vector<float> gs, rs;
            for (int m = 0; m < M; m += std::max(1, M / 4)) {
                for (int n : {0, 15, 16, 127, 1024, 32767, 32768, 32783, 39984, 39999}) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += static_cast<double>(bf16_to_f32(h_w[static_cast<size_t>(n) * K + k])) * bf16_to_f32(h_x[static_cast<size_t>(m) * K + k]);
                    gs.push_back(got[static_cast<size_t>(m) * N + n]);
                    rs.push_back(static_cast<float>(s));
                }
            }
            const ErrMetrics m = compare_vecs(gs.data(), rs.data(), gs.size());
            const bool pass = bok && m.max_abs < 1e-3 && m.cosine >= 0.999999;
            std::printf("  [BF16 XMX lm_head M=%2d N=%d K=%d] max_err=%.2e cos=%.6f | %s\n",
                        M, N, K, m.max_abs, m.cosine, pass ? "PASS" : "FAIL");
            if (!pass) ++fails;
            sycl::free(d_x, q); sycl::free(d_y, q);
        }
        sycl::free(d_w, q);
    }

    return fails;
}

// -----------------------------------------------------------------------------
// Suite 4: Real-Silicon Benchmarks on Arc Pro B70 (`bmg-g31`)
// -----------------------------------------------------------------------------
void run_benchmarks(sycl::queue& q) {
    std::printf("\n=== Suite 4: Arc Pro B70 Real-Silicon Kernel Benchmarks ===\n");

    // 4A. MoE Prefill Headline Benchmark: sy_esimd_moe_v2 (raw GGUF MT=4/8) vs old 2-token gemv16<F, 2>!
    // Hy4.1 real shape: D = 1536, F = 1536, wave of 32 experts x 128 tok/expert = 4,096 pairs (1/16 of 1 layer @ Tc=4096).
    {
        const int D = 1536, F = 1536, nexp = 32, ntok_e = 128;
        const int P = nexp * ntok_e;
        const int T = 4096;
        const double flops_wave = static_cast<double>(P) * 3.0 * 2.0 * D * F;  // 3 GEMMs * 2*M*N*K
        const int fmts[4] = {hy4s::FMT_GGUF_IQ2_XXS, hy4s::FMT_GGUF_IQ2_S, hy4s::FMT_GGUF_Q2_K, hy4s::FMT_GGUF_Q3_K};

        std::vector<float> h_z(static_cast<size_t>(T) * D, 0.25f);
        std::vector<int32_t> h_ptok(P);
        for (int i = 0; i < P; ++i) h_ptok[i] = i % T;

        float* d_z_uniq = sycl::malloc_device<float>(h_z.size(), q);
        float* d_z_pack = sycl::malloc_device<float>(static_cast<size_t>(P) * D, q);
        float* d_h_old = sycl::malloc_device<float>(static_cast<size_t>(P) * F, q);
        float* d_y = sycl::malloc_device<float>(static_cast<size_t>(P) * D, q);
        int32_t* d_ptok = sycl::malloc_device<int32_t>(P, q);
        const size_t old_act_b = static_cast<size_t>(P) * hy4s::xe2::act_tok_stride(hy4s::xe2::ActKind::Q8_K, D);
        uint8_t* d_old_act = sycl::malloc_device<uint8_t>(old_act_b, q);
        hy4s::xe2_v2::RawMoeItem* d_items_v2 = sycl::malloc_device<hy4s::xe2_v2::RawMoeItem>(nexp, q);
        hy4s::xe2::GroupedMoeItem* d_items_old = sycl::malloc_device<hy4s::xe2::GroupedMoeItem>(nexp, q);

        q.memcpy(d_z_uniq, h_z.data(), h_z.size() * sizeof(float));
        q.memcpy(d_z_pack, h_z.data(), h_z.size() * sizeof(float));
        q.memcpy(d_ptok, h_ptok.data(), P * sizeof(int32_t)).wait();

        hy4s::xe2_v2::MoeV2Workspace ws;
        std::printf("\n  --- Bench 1: MoE Prefill (D=%d, F=%d, %d exp x %d tok = %d pairs; x16 = 1 full 512-exp layer @ Tc=4096) ---\n",
                    D, F, nexp, ntok_e, P);
        std::printf("  %-8s | %10s | %10s | %10s | %9s | %9s | %10s\n",
                    "Format", "Old gemv2", "V2 MT=4", "V2 MT=8", "Speedup", "V2 TOPS", "CPU Repack");

        for (int fmt : fmts) {
            const size_t raw_m = static_cast<size_t>(F) * hy4s::gguf_row_bytes(fmt, D);
            const size_t pak_m = hy4s::xe2::packed_bytes(fmt, F, D);
            std::vector<uint8_t> h_raw(raw_m * 3u);
            fill_raw_gguf_matrix(fmt, h_raw.data(), F, D, 900 + fmt);
            fill_raw_gguf_matrix(fmt, h_raw.data() + raw_m, F, D, 901 + fmt);
            fill_raw_gguf_matrix(fmt, h_raw.data() + 2 * raw_m, D, F, 902 + fmt);

            // Time host CPU repacking for 1 expert (x32 for wave)
            std::vector<uint8_t> h_pak(pak_m * 3u);
            auto t_rp = Clock::now();
            hy4s::xe2::pack_weights_host(fmt, h_raw.data(), h_pak.data(), F, D);
            hy4s::xe2::pack_weights_host(fmt, h_raw.data() + raw_m, h_pak.data() + pak_m, F, D);
            hy4s::xe2::pack_weights_host(fmt, h_raw.data() + 2 * raw_m, h_pak.data() + 2 * pak_m, D, F);
            const double repack_wave_ms = elapsed_ms(t_rp) * nexp;

            // Allocate 32 distinct expert slabs on GPU so L2 behavior matches real 512-expert streaming!
            uint8_t* d_raw_all = sycl::malloc_device<uint8_t>(static_cast<size_t>(nexp) * 3u * raw_m, q);
            uint8_t* d_pak_all = sycl::malloc_device<uint8_t>(static_cast<size_t>(nexp) * 3u * pak_m, q);
            std::vector<hy4s::xe2_v2::RawMoeItem> v2_it(nexp);
            std::vector<hy4s::xe2::GroupedMoeItem> old_it(nexp);
            for (int e = 0; e < nexp; ++e) {
                uint8_t* rb = d_raw_all + static_cast<size_t>(e) * 3u * raw_m;
                uint8_t* pb = d_pak_all + static_cast<size_t>(e) * 3u * pak_m;
                q.memcpy(rb, h_raw.data(), 3u * raw_m);
                q.memcpy(pb, h_pak.data(), 3u * pak_m);
                v2_it[e] = {rb, rb + raw_m, rb + 2u * raw_m, e * ntok_e, ntok_e};
                old_it[e] = {pb, pb + pak_m, pb + 2u * pak_m, e * ntok_e, ntok_e};
            }
            q.memcpy(d_items_v2, v2_it.data(), nexp * sizeof(hy4s::xe2_v2::RawMoeItem));
            q.memcpy(d_items_old, old_it.data(), nexp * sizeof(hy4s::xe2::GroupedMoeItem)).wait();

            // Warmup & time Old 2-token gemv16<F, 2>
            hy4s::xe2::moe_prefill_grouped(q, fmt, fmt, d_items_old, nexp, P, d_z_pack, d_h_old, d_y, d_old_act, old_act_b, D, F, 10.0f);
            q.wait_and_throw();
            const int old_iters = 3;
            auto t0 = Clock::now();
            for (int it = 0; it < old_iters; ++it) {
                hy4s::xe2::moe_prefill_grouped(q, fmt, fmt, d_items_old, nexp, P, d_z_pack, d_h_old, d_y, d_old_act, old_act_b, D, F, 10.0f);
            }
            q.wait_and_throw();
            const double old_ms = elapsed_ms(t0) / old_iters;

            // Warmup & time V2 MT=4 (pre-quantized unique tokens, matching 1x/layer quantization across 16 waves!)
            hy4s::xe2_v2::set_mt_override(4);
            hy4s::xe2_v2::moe_prefill_raw_v2(q, fmt, fmt, fmt, d_items_v2, nexp, T, P, d_z_uniq, d_ptok, d_y, ws, D, F, 10.0f);
            q.wait_and_throw();
            const int v2_iters = 10;
            auto t1 = Clock::now();
            for (int it = 0; it < v2_iters; ++it) {
                hy4s::xe2_v2::moe_prefill_raw_prequant_v2(q, fmt, fmt, fmt, d_items_v2, nexp, P, ws.xq_tok, ws.dx_tok, d_ptok, d_y, ws, D, F, 10.0f);
            }
            q.wait_and_throw();
            const double mt4_ms = elapsed_ms(t1) / v2_iters;

            // Warmup & time V2 MT=8 (pre-quantized unique tokens)
            hy4s::xe2_v2::set_mt_override(8);
            hy4s::xe2_v2::moe_prefill_raw_prequant_v2(q, fmt, fmt, fmt, d_items_v2, nexp, P, ws.xq_tok, ws.dx_tok, d_ptok, d_y, ws, D, F, 10.0f);
            q.wait_and_throw();
            auto t2 = Clock::now();
            for (int it = 0; it < v2_iters; ++it) {
                hy4s::xe2_v2::moe_prefill_raw_prequant_v2(q, fmt, fmt, fmt, d_items_v2, nexp, P, ws.xq_tok, ws.dx_tok, d_ptok, d_y, ws, D, F, 10.0f);
            }
            q.wait_and_throw();
            const double mt8_ms = elapsed_ms(t2) / v2_iters;

            const double best_v2 = std::min(mt4_ms, mt8_ms);
            const double tops = (flops_wave / (best_v2 * 1e-3)) / 1e12;
            std::printf("  %-8s | %7.2f ms | %7.2f ms | %7.2f ms | %8.2fx | %6.1f TF | %7.1f ms\n",
                        fmt_name(fmt), old_ms, mt4_ms, mt8_ms, old_ms / best_v2, tops, repack_wave_ms);

            sycl::free(d_raw_all, q);
            sycl::free(d_pak_all, q);
        }
        hy4s::xe2_v2::set_mt_override(0);
        ws.release(q);
        sycl::free(d_z_uniq, q); sycl::free(d_z_pack, q); sycl::free(d_h_old, q); sycl::free(d_y, q);
        sycl::free(d_ptok, q); sycl::free(d_old_act, q); sycl::free(d_items_v2, q); sycl::free(d_items_old, q);
    }

    // 4B. Tiled ESIMD Q8_0 MLA vs Scalar `mla_attend_quant` (non-zero pseudo-random data to avoid CCS zero-compression!)
    {
        std::printf("\n  --- Bench 2: Tiled ESIMD Q8_0 MLA vs Scalar mla_attend_quant ---\n");
        const int slots = 2048;
        std::vector<uint8_t> h_cache(slots * hy4s::mla_v2::kMlaQ8SlotBytes);
        for (size_t i = 0; i < h_cache.size(); ++i) h_cache[i] = static_cast<uint8_t>((i * 131u + 17u) & 0x3Fu);
        uint8_t* d_cache = sycl::malloc_device<uint8_t>(h_cache.size(), q);
        q.memcpy(d_cache, h_cache.data(), h_cache.size()).wait();
        for (auto cfg : std::vector<std::tuple<int, int, int, const char*>>{
                 {1, 64, 512, "SWA-64h M=1 win=512"},
                 {8, 64, 512, "SWA-64h M=8 win=512"},
                 {1, 32, 2048, "Sp-32h  M=1 k=2048"},
                 {8, 32, 2048, "Sp-32h  M=8 k=2048"},
                 {64, 64, 512, "SWA-64h M=64 win=512"}}) {
            const int M = std::get<0>(cfg), NH = std::get<1>(cfg), win = std::get<2>(cfg);
            hy4s::half* d_qa = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * hy4s::MLA_ROW, q);
            hy4s::half* d_ctx = sycl::malloc_device<hy4s::half>(static_cast<size_t>(M) * NH * hy4s::MLA_KV_LORA, q);
            q.memset(d_qa, 0x35, static_cast<size_t>(M) * NH * hy4s::MLA_ROW * sizeof(hy4s::half)).wait();
            hy4s::MlaAttnArgs a{};
            a.M = M; a.NH = NH; a.p0 = win; a.mode = hy4s::MLA_WINDOW; a.window = win;
            a.ring = slots; a.cache_slots = slots; a.scale = 1.0f / std::sqrt(192.0f);
            const int sp = hy4s::mla_v2::mla_q8_choose_splits(a);
            const size_t ws_b = hy4s::mla_v2::mla_q8_workspace_bytes(M, NH, sp);
            void* d_ws = ws_b ? sycl::malloc_device<uint8_t>(ws_b, q) : nullptr;

            hy4s::mla_attend_quant(hy4s::KV_Q8_0, d_qa, d_cache, nullptr, d_ctx, a, nullptr, false, nullptr, 0);
            hy4s::mla_v2::mla_attend_q8_esimd_v2(q, d_qa, d_cache, nullptr, d_ctx, a, nullptr, false, d_ws, ws_b);
            q.wait_and_throw();

            const int iters = (M >= 64) ? 5 : 20;
            auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i)
                hy4s::mla_attend_quant(hy4s::KV_Q8_0, d_qa, d_cache, nullptr, d_ctx, a, nullptr, false, nullptr, 0);
            q.wait_and_throw();
            const double old_ms = elapsed_ms(t0) / iters;

            auto t1 = Clock::now();
            for (int i = 0; i < iters; ++i)
                hy4s::mla_v2::mla_attend_q8_esimd_v2(q, d_qa, d_cache, nullptr, d_ctx, a, nullptr, false, d_ws, ws_b);
            q.wait_and_throw();
            const double new_ms = elapsed_ms(t1) / iters;

            std::printf("  %-22s (splits=%2d) | old=%6.3f ms | v2=%6.3f ms | speedup=%6.2fx\n",
                        std::get<3>(cfg), sp, old_ms, new_ms, old_ms / new_ms);
            if (d_ws) sycl::free(d_ws, q);
            sycl::free(d_qa, q); sycl::free(d_ctx, q);
        }
        sycl::free(d_cache, q);
    }

    // 4C. XMX DPAS Sparse Indexer vs Scalar `score_dev_impl` @ 128K context (G = 32,768 pools!)
    {
        std::printf("\n  --- Bench 3: XMX DPAS Indexer vs Scalar score_dev_impl @ 128K (G=32,768 pools) ---\n");
        const int G = 32768, ldS = G + 16;
        std::vector<hy4s::half> h_pool(static_cast<size_t>(G) * 128u);
        for (size_t i = 0; i < h_pool.size(); ++i) h_pool[i] = static_cast<hy4s::half>(0.01f * static_cast<int>((i * 37u) % 23u - 11));
        hy4s::half* d_pool = sycl::malloc_device<hy4s::half>(h_pool.size(), q);
        hy4s::StepParams* d_step = sycl::malloc_device<hy4s::StepParams>(1, q);
        hy4s::StepParams hs{}; hs.p0 = G * 4 - 8; hs.tree_on = 0;
        q.memcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(hy4s::half));
        q.memcpy(d_step, &hs, sizeof(hs)).wait();

        for (int T : {1, 8}) {
            hy4s::half* d_iq = sycl::malloc_device<hy4s::half>(static_cast<size_t>(T) * 2048u, q);
            float* d_hw = sycl::malloc_device<float>(static_cast<size_t>(T) * 16u, q);
            float* d_sc = sycl::malloc_device<float>(static_cast<size_t>(T) * ldS, q);
            q.memset(d_iq, 0x35, static_cast<size_t>(T) * 2048u * sizeof(hy4s::half));
            q.memset(d_hw, 0x3F, static_cast<size_t>(T) * 16u * sizeof(float)).wait();

            hy4s::idx::score_dev(d_iq, d_hw, d_pool, d_sc, d_step, ldS, 0.088f, T);
            hy4s::mla_v2::indexer_score_xmx_v2(q, d_iq, d_hw, d_pool, nullptr, d_sc, hs.p0, G, {}, d_step, ldS, 0.088f, T);
            q.wait_and_throw();

            const int iters = 20;
            auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i) hy4s::idx::score_dev(d_iq, d_hw, d_pool, d_sc, d_step, ldS, 0.088f, T);
            q.wait_and_throw();
            const double old_ms = elapsed_ms(t0) / iters;

            auto t1 = Clock::now();
            for (int i = 0; i < iters; ++i)
                hy4s::mla_v2::indexer_score_xmx_v2(q, d_iq, d_hw, d_pool, nullptr, d_sc, hs.p0, G, {}, d_step, ldS, 0.088f, T);
            q.wait_and_throw();
            const double new_ms = elapsed_ms(t1) / iters;
            std::printf("  128K Indexer T=%d (x12 layers) | old=%6.3f ms (%5.2f ms/12L) | v2=%6.3f ms (%5.2f ms/12L) | speedup=%5.2fx\n",
                        T, old_ms, old_ms * 12.0, new_ms, new_ms * 12.0, old_ms / new_ms);
            sycl::free(d_iq, q); sycl::free(d_hw, q); sycl::free(d_sc, q);
        }
        sycl::free(d_pool, q); sycl::free(d_step, q);
    }

    // 4D. BF16 XMX `lm_head` [120832 x 3072] (708 MiB) vs old scalar BF16 GEMV (incompressible random BF16 weights!)
    {
        std::printf("\n  --- Bench 4: BF16 XMX lm_head [120832 x 3072] (708 MiB) vs old BF16 MV ---\n");
        const int N = 120832, K = 3072;
        uint16_t* d_w = sycl::malloc_device<uint16_t>(static_cast<size_t>(N) * K, q);
        // Fill with incompressible pseudo-random BF16 values on GPU so hardware CCS never inflates measured BW!
        q.parallel_for(sycl::range<1>(static_cast<size_t>(N) * K / 2u), [=](sycl::id<1> id) {
            const uint32_t x = static_cast<uint32_t>(id[0]) * 1664525u + 1013904223u;
            const uint16_t b0 = static_cast<uint16_t>(0x3C00u | (x & 0x03FFu));
            const uint16_t b1 = static_cast<uint16_t>(0xBC00u | ((x >> 16) & 0x03FFu));
            reinterpret_cast<uint32_t*>(d_w)[id[0]] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
        }).wait();
        for (int M : {1, 4, 8, 64}) {
            uint16_t* d_xb = sycl::malloc_device<uint16_t>(static_cast<size_t>(M) * K, q);
            float* d_xf = sycl::malloc_device<float>(static_cast<size_t>(M) * K, q);
            float* d_y = sycl::malloc_device<float>(static_cast<size_t>(M) * N, q);
            q.memset(d_xb, 0x3C, static_cast<size_t>(M) * K * sizeof(uint16_t));
            q.memset(d_xf, 0x3E, static_cast<size_t>(M) * K * sizeof(float)).wait();

            hy4s::xe2::gemv_raw_gguf(q, hy4s::FMT_GGUF_BF16, reinterpret_cast<const uint8_t*>(d_w), d_xf, nullptr, d_y, M, N, K);
            hy4s::mla_v2::bf16_gemm_xmx_v2(q, d_w, d_xb, nullptr, nullptr, d_y, M, N, K);
            q.wait_and_throw();

            const int iters = (M >= 64) ? 5 : 15;
            auto t0 = Clock::now();
            for (int i = 0; i < iters; ++i)
                hy4s::xe2::gemv_raw_gguf(q, hy4s::FMT_GGUF_BF16, reinterpret_cast<const uint8_t*>(d_w), d_xf, nullptr, d_y, M, N, K);
            q.wait_and_throw();
            const double old_ms = elapsed_ms(t0) / iters;

            auto t1 = Clock::now();
            for (int i = 0; i < iters; ++i)
                hy4s::mla_v2::bf16_gemm_xmx_v2(q, d_w, d_xb, nullptr, nullptr, d_y, M, N, K);
            q.wait_and_throw();
            const double new_ms = elapsed_ms(t1) / iters;

            const double bw_gbs = (static_cast<double>(N) * K * 2.0 / (new_ms * 1e-3)) / 1e9;
            std::printf("  lm_head M=%2d | old=%6.2f ms | v2=%6.2f ms | eff_BW=%5.1f GB/s | speedup=%5.2fx\n",
                        M, old_ms, new_ms, bw_gbs, old_ms / new_ms);
            sycl::free(d_xb, q); sycl::free(d_xf, q); sycl::free(d_y, q);
        }
        sycl::free(d_w, q);
    }

    // 4E. Level Zero Copy Engine Async H2D Bandwidth Benchmark (64 MiB pinned stream)
    {
        std::printf("\n  --- Bench 5: Level Zero V2 Copy Engine Pinned H2D Bandwidth (64 MiB) ---\n");
        hy4s::l0v2::L0CopyEngine ce;
        ce.init(q, "bench");
        constexpr size_t kBytes = 64ull << 20;
        uint8_t* h_src = sycl::malloc_host<uint8_t>(kBytes, q);
        uint8_t* d_dst = sycl::malloc_device<uint8_t>(kBytes, q);
        std::memset(h_src, 0x5A, kBytes);

        // Warmup
        q.memcpy(d_dst, h_src, kBytes).wait();
        ce.memcpy_h2d_async(d_dst, h_src, kBytes).wait();

        const int iters = 10;
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) q.memcpy(d_dst, h_src, kBytes);
        q.wait_and_throw();
        const double q_ms = elapsed_ms(t0) / iters;

        auto t1 = Clock::now();
        for (int i = 0; i < iters; ++i) ce.memcpy_h2d_async(d_dst, h_src, kBytes);
        ce.copy_queue().wait_and_throw();
        const double ce_ms = elapsed_ms(t1) / iters;

        double dir_ms = 0.0;
        if (ce.info().using_direct_l0) {
            ce.direct_memcpy(d_dst, h_src, kBytes);
            ce.direct_sync();
            auto t2 = Clock::now();
            for (int i = 0; i < iters; ++i) ce.direct_memcpy(d_dst, h_src, kBytes);
            ce.direct_sync();
            dir_ms = elapsed_ms(t2) / iters;
        }
        const double gib = static_cast<double>(kBytes) / 1e9;
        std::printf("  64 MiB H2D | Q()=%.2f ms (%.1f GB/s) | L0_CE=%.2f ms (%.1f GB/s) | direct_l0=%.2f ms (%.1f GB/s)\n",
                    q_ms, gib / (q_ms * 1e-3), ce_ms, gib / (ce_ms * 1e-3),
                    dir_ms, dir_ms > 0.0 ? (gib / (dir_ms * 1e-3)) : 0.0);

        sycl::free(h_src, q);
        sycl::free(d_dst, q);
        ce.shutdown();
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    }

    sycl::queue& q = hy4s::Q();
    const auto& caps = hy4s::dev_caps();
    std::printf("HY4_SYCL_V2_TEST device=\"%s\" backend=%s vram=%.2fGiB eu=%u xe2=%d graph=%d\n",
                caps.name.c_str(), caps.is_level_zero ? "level_zero" : "other",
                caps.global_mem / (1024.0 * 1024.0 * 1024.0), caps.eu_count,
                caps.is_xe2_plus ? 1 : 0, caps.has_graph ? 1 : 0);

    hy4s::xe2_v2::reset_moe_v2_stats();
    hy4s::mla_v2::reset_mla_v2_stats();

    int fails = 0;
    fails += test_moe_v2_accuracy(q);
    fails += test_l0_copy_and_router(q);
    fails += test_mla_indexer_bf16_accuracy(q);

    if (do_bench && fails == 0) {
        run_benchmarks(q);
    }

    const auto ms = hy4s::xe2_v2::get_moe_v2_stats();
    const auto as = hy4s::mla_v2::get_mla_v2_stats();
    std::printf("\nHY4_SYCL_V2_DISPATCH_STATS gu_fused=%llu gu_mixed=%llu dn=%llu mt4=%llu mt8=%llu q3k_fold=%llu iq2s_l1=%llu tok_q=%llu "
                "mla_q8=%llu mla_merge=%llu idx_xmx=%llu bf16_gemv=%llu bf16_gemm=%llu\n",
                (unsigned long long)ms.raw_gu_fused_launches,
                (unsigned long long)ms.raw_gu_mixed_launches,
                (unsigned long long)ms.raw_dn_launches,
                (unsigned long long)ms.mt4_launches,
                (unsigned long long)ms.mt8_launches,
                (unsigned long long)ms.q3k_folded_launches,
                (unsigned long long)ms.iq2s_l1_launches,
                (unsigned long long)ms.tokens_quantized_once,
                (unsigned long long)as.mla_q8_esimd_launches,
                (unsigned long long)as.mla_q8_splitk_merges,
                (unsigned long long)as.indexer_xmx_launches,
                (unsigned long long)as.bf16_xmx_gemv_launches,
                (unsigned long long)as.bf16_xmx_gemm_launches);

    std::printf("\nOVERALL RESULT: %s (fails=%d)\n", fails == 0 ? "ALL PASS" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
