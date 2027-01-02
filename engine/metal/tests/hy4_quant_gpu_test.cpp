// engine/metal/tests/hy4_quant_gpu_test.cpp - Real-Metal verification of the entire hy4-flash cleanroom MSL library:
//   1. Dense GEMV (gemv_*, 4 tiles, nt = 1 & 3) for golden vectors AND all 17 quant formats
//      (F32, F16, BF16, Q8_0, Q1_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS);
//   2. DenseGemvF32: decode (including xprep_strided on Q3_K/Q4_K/Q6_K and per-head append_heads on BF16/IQ4_XS/Q4_K)
//      AND prefill hy4_flash_mm MMA (n_tok = 32) across all 17 formats;
//   3. MoeF32 (homogeneous + heterogeneous gate != up split gate/up_glu + T-invariance T=1 vs T=3 bit-exact)
//      AND MoeMmF32 prefill grouped GEMM (hy4_flash_mm2_* MPP f32) across all GSQ-RCO expert formats;
//   4. hy4_flash_engram_rows across all 6 Engram formats: BF16 (192 B), F8_E4M3 (96 B), IQ4_NL (54 B), Q8_0 (102 B),
//      F16 (192 B), F32 (384 B) vs independent float64 CPU oracle;
//   5. Synthetic single-file GGUF v3 trunk (no split.count, mixed Q1_0/IQ2_XS/IQ2_S/IQ3_S/Q2_K/Q5_K/IQ4_XS experts +
//      IQ3_S output.weight) + automatic sibling ngram.gguf (BF16, 192 B/row) discovery + explicit --engram override
//      (IQ4_NL 54 B/row and Q8_0 102 B/row).
//
//   hy4_quant_gpu_test [vector_dir]      exit 0 = all passed
#include "dfly.h"
#include "dispatch.h"
#include "engram.h"
#include "hy4_flash_kernels.h"
#include "model.h"
#include "mtl_rt.h"
#include "own_quant.h"
#include "strata/hy4flash_gguf/engram.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifndef HY4_VECTOR_DIR
#define HY4_VECTOR_DIR "tests/hy4_format_vectors"
#endif

namespace {

int g_fail = 0, g_checks = 0;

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

int plane_of(int type) { return strata_hy4_flash_metal::xprep_kind(type); }

struct Case {
    std::string name;
    int type;
    uint32_t n_in;
    std::vector<uint8_t> w;     // weight bytes
    std::vector<double> want;   // float64 weights, row-major [n_out][n_in]
};

// Build deterministic valid quantized blocks (well-behaved finite half scales so every dot stays in normal FP32 range).
std::vector<uint8_t> make_random_weights(int type, uint32_t n_in, uint32_t n_out, uint32_t seed) {
    const size_t be = hy4q::block_elems(type);
    const size_t bb = hy4q::block_bytes(type);
    const size_t rb = hy4q::row_bytes(type, n_in);
    std::vector<uint8_t> w(rb * n_out);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    if (type == hy4q::F32) {
        for (size_t i = 0; i < (size_t) n_in * n_out; ++i) {
            const float f = dist(rng);
            std::memcpy(w.data() + 4 * i, &f, 4);
        }
        return w;
    }
    if (type == hy4q::F16) {
        for (size_t i = 0; i < (size_t) n_in * n_out; ++i) {
            const uint16_t h = hy4q::f32_to_f16(dist(rng));
            w[2 * i] = (uint8_t) (h & 0xFFu);
            w[2 * i + 1] = (uint8_t) (h >> 8);
        }
        return w;
    }
    if (type == hy4q::BF16) {
        for (size_t i = 0; i < (size_t) n_in * n_out; ++i) {
            const float f = dist(rng);
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t) (u >> 16);
            w[2 * i] = (uint8_t) (b & 0xFFu);
            w[2 * i + 1] = (uint8_t) (b >> 8);
        }
        return w;
    }
    static constexpr uint16_t kScales[] = {0x2400, 0x2800, 0x2c00, 0x3000, 0xa800, 0xac00, 0x2000, 0x3400};
    auto put_h = [](uint8_t* p, uint16_t h) {
        p[0] = (uint8_t) (h & 0xFFu);
        p[1] = (uint8_t) (h >> 8);
    };
    const size_t nblk = (size_t) n_out * (n_in / be);
    for (size_t bi = 0; bi < nblk; ++bi) {
        uint8_t* b = w.data() + bi * bb;
        for (size_t j = 0; j < bb; ++j) b[j] = (uint8_t) (rng() & 0xFFu);
        const uint16_t d0 = kScales[bi & 7u];
        const uint16_t d1 = kScales[(bi + 3u) & 7u];
        switch (type) {
            case hy4q::Q8_0: case hy4q::Q1_0: case hy4q::IQ2_XXS: case hy4q::IQ2_XS: case hy4q::IQ2_S:
            case hy4q::IQ3_XXS: case hy4q::IQ3_S: case hy4q::IQ4_NL: case hy4q::IQ4_XS:
                put_h(b, d0);
                break;
            case hy4q::Q4_K: case hy4q::Q5_K:
                put_h(b, d0);
                put_h(b + 2, d1);
                break;
            case hy4q::Q2_K:
                put_h(b + 80, d0);
                put_h(b + 82, d1);
                break;
            case hy4q::Q3_K:
                put_h(b + 108, d0);
                break;
            case hy4q::Q6_K:
                put_h(b + 208, d0);
                break;
            default:
                break;
        }
    }
    return w;
}

std::vector<double> dequant_to_f64(int type, const uint8_t* w, uint32_t n_in, uint32_t n_out) {
    const size_t rb = hy4q::row_bytes(type, n_in);
    std::vector<double> out((size_t) n_in * n_out);
    std::vector<float> tmp(n_in);
    for (uint32_t r = 0; r < n_out; ++r) {
        hy4q::dequant_row(type, w + (size_t) r * rb, tmp.data(), n_in);
        for (uint32_t k = 0; k < n_in; ++k) out[(size_t) r * n_in + k] = (double) tmp[k];
    }
    return out;
}

Case make_synth_case(const std::string& label, int type, uint32_t n_in, uint32_t n_out, uint32_t seed) {
    Case c;
    c.name = label;
    c.type = type;
    c.n_in = n_in;
    c.w = make_random_weights(type, n_in, n_out, seed);
    c.want = dequant_to_f64(type, c.w.data(), n_in, n_out);
    return c;
}

void fill_act(float* dst, std::vector<double>& xd, size_t n, uint32_t seed) {
    xd.resize(n);
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float f = ((float) (seed >> 8) / 8388608.0f) - 1.0f;
        dst[i] = f;
        xd[i] = (double) f;
    }
}

double silu_clamped_f64(double g, double u, double limit) {
    const double g2 = std::min(g, limit);
    const double u2 = std::max(-limit, std::min(limit, u));
    return (g2 / (1.0 + std::exp(-g2))) * u2;
}

// ---- Suite 2: DenseGemvF32 (decode xprep/raw/heads + prefill hy4_flash_mm MMA across all 17 formats) ----------------
void test_dense_gemv_and_mm(mtl::Context& cx, int lib) {
    std::printf("\n--- Suite 2: DenseGemvF32 (decode + xprep_strided + per-head + prefill hy4_flash_mm) ---\n");
    const int all_types[] = {
        hy4q::F32, hy4q::F16, hy4q::BF16, hy4q::Q8_0, hy4q::Q1_0, hy4q::Q2_K, hy4q::Q3_K, hy4q::Q4_K, hy4q::Q5_K,
        hy4q::Q6_K, hy4q::IQ2_XXS, hy4q::IQ2_XS, hy4q::IQ2_S, hy4q::IQ3_XXS, hy4q::IQ3_S, hy4q::IQ4_NL, hy4q::IQ4_XS,
    };
    const uint32_t n_in = 256, n_out = 72;   // non-multiple of 64 to exercise edge tile store in hy4_flash_mm too
    for (int type : all_types) {
        const uint32_t rb = (uint32_t) hy4q::row_bytes(type, n_in);
        const std::vector<uint8_t> w = make_random_weights(type, n_in, n_out, 5000u + (uint32_t) type);
        const std::vector<double> wd = dequant_to_f64(type, w.data(), n_in, n_out);
        mtl::Buffer W = cx.alloc(w.size() + 256);
        std::memcpy(W.ptr, w.data(), w.size());
        strata::hy4_flash::DenseGemvF32 op(cx, lib, type, n_in, n_out, rb, strata::hy4_flash::GemvHeads{}, /*allow_mm=*/true);
        for (uint32_t nt : {1u, 3u, 35u}) {   // 1 & 3 hit decode GEMV (incl. xprep_strided); 35 hits hy4_flash_mm MMA!
            const uint32_t x_stride = n_in + 16;   // non-contiguous stride to exercise xprep_strided & hy4_flash_mm stride
            const uint32_t y_stride = n_out + 8;
            mtl::Buffer x = cx.alloc(4 * (size_t) nt * x_stride);
            mtl::Buffer y = cx.alloc(4 * (size_t) nt * y_stride);
            std::vector<double> xd;
            fill_act(x.as<float>(), xd, (size_t) nt * x_stride, 7000u + (uint32_t) type * 37u + nt);
            std::vector<mtl::Dispatch> ds;
            op.append(ds, W, 0, x, x_stride, y, y_stride, 0, nt);
            cx.run_graph(ds);
            double worst = 0;
            size_t bad = 0;
            for (uint32_t t = 0; t < nt; ++t)
                for (uint32_t r = 0; r < n_out; ++r) {
                    double dot = 0, sabs = 0;
                    for (uint32_t k = 0; k < n_in; ++k) {
                        const double term = wd[(size_t) r * n_in + k] * xd[(size_t) t * x_stride + k];
                        dot += term;
                        sabs += std::fabs(term);
                    }
                    const double got = (double) y.as<float>()[(size_t) t * y_stride + r];
                    const bool is_mm_half = nt > 8u && strata::hy4_flash::prefill_mm_enabled() &&
                                            strata::hy4_flash::prefill_mm_half();
                    const double err = std::fabs(got - dot);
                    const double bound = is_mm_half ? (2.5e-3 * sabs + 1e-4) : (1e-5 * sabs + 1e-30);
                    worst = std::fmax(worst, err / bound);
                    ++g_checks;
                    if (!(err <= bound)) {
                        if (bad++ < 2)
                            std::printf("  FAIL DenseGemvF32 %-8s nt=%2u t=%u r=%u: got %.9g want %.9g\n",
                                        hy4q::type_name(type), nt, t, r, got, dot);
                    }
                }
            if (bad) ++g_fail;
            if (nt == 35u)
                std::printf("DenseGemvF32 %-8s (decode+xprep+MM nt=1,3,35): worst err/bound = %.3g%s\n",
                            hy4q::type_name(type), worst, bad ? "  <-- FAIL" : "");
        }
    }
    // Per-head append_heads on raw-x (BF16, IQ4_XS) AND xprep (Q4_K), for both decode (nt=3) and prefill MM (nt=17)
    for (int type : {hy4q::BF16, hy4q::IQ4_XS, hy4q::Q4_K}) {
        const uint32_t H = 4, hin = 256, hout = 64;
        const uint32_t rb = (uint32_t) hy4q::row_bytes(type, hin);
        const uint32_t hw = rb * hout;
        const std::vector<uint8_t> w = make_random_weights(type, hin, H * hout, 9100u + (uint32_t) type);
        const std::vector<double> wd = dequant_to_f64(type, w.data(), hin, H * hout);
        mtl::Buffer W = cx.alloc(w.size() + 256);
        std::memcpy(W.ptr, w.data(), w.size());
        strata::hy4_flash::DenseGemvF32 op(cx, lib, type, hin, hout, rb,
                                           strata::hy4_flash::GemvHeads{hw, hin, hout}, /*allow_mm=*/true);
        for (uint32_t nt : {3u, 17u}) {
            mtl::Buffer x = cx.alloc(4 * (size_t) nt * H * hin);
            mtl::Buffer y = cx.alloc(4 * (size_t) nt * H * hout);
            std::vector<double> xd;
            fill_act(x.as<float>(), xd, (size_t) nt * H * hin, 9200u + (uint32_t) type * 13u + nt);
            std::vector<mtl::Dispatch> ds;
            op.append_heads(ds, W, 0, x, H * hin, y, H * hout, 0, nt, H);
            cx.run_graph(ds);
            size_t bad = 0;
            double worst = 0;
            for (uint32_t t = 0; t < nt; ++t)
                for (uint32_t h = 0; h < H; ++h)
                    for (uint32_t r = 0; r < hout; ++r) {
                        double dot = 0, sabs = 0;
                        for (uint32_t k = 0; k < hin; ++k) {
                            const double term =
                                wd[((size_t) h * hout + r) * hin + k] * xd[(size_t) t * H * hin + h * hin + k];
                            dot += term;
                            sabs += std::fabs(term);
                        }
                        const double got = (double) y.as<float>()[(size_t) t * H * hout + h * hout + r];
                        const bool is_mm_half = nt > 8u && strata::hy4_flash::prefill_mm_enabled() &&
                                                strata::hy4_flash::prefill_mm_half();
                        const double err = std::fabs(got - dot);
                        const double bound = is_mm_half ? (2.5e-3 * sabs + 1e-4) : (1e-5 * sabs + 1e-30);
                        worst = std::fmax(worst, err / bound);
                        ++g_checks;
                        if (!(err <= bound)) ++bad;
                    }
            if (bad) ++g_fail;
            std::printf("DenseGemvF32 heads %-6s nt=%2u H=%u: worst err/bound = %.3g%s\n", hy4q::type_name(type), nt, H,
                        worst, bad ? "  <-- FAIL" : "");
        }
    }
}

// ---- Suite 3: MoeF32 (homogeneous + heterogeneous split gate/up + T invariance) & MoeMmF32 prefill grouped GEMM ----
void test_moe_all(mtl::Context& cx, int lib, bool has_mpp) {
    std::printf("\n--- Suite 3: MoeF32 (homogeneous + heterogeneous gate!=up + T-invariance) & MoeMmF32 ---\n");
    const uint32_t n_lat = 256, n_ff = 256, n_exp = 4, topk = 2;
    const float limit = 10.0f;

    auto run_moe_case = [&](int g_type, int u_type, int d_type, bool test_mm) {
        const uint32_t g_rb = (uint32_t) hy4q::row_bytes(g_type, n_lat);
        const uint32_t u_rb = (uint32_t) hy4q::row_bytes(u_type, n_lat);
        const uint32_t d_rb = (uint32_t) hy4q::row_bytes(d_type, n_ff);
        const size_t g_sz = (size_t) g_rb * n_ff;
        const size_t u_sz = (size_t) u_rb * n_ff;
        const size_t d_sz = (size_t) d_rb * n_lat;
        const size_t slot_stride = ((g_sz + u_sz + d_sz + 255) / 256) * 256;

        mtl::Buffer W = cx.alloc(slot_stride * n_exp);
        std::memset(W.ptr, 0, W.bytes);
        std::vector<std::vector<double>> wg(n_exp), wu(n_exp), wd(n_exp);
        for (uint32_t e = 0; e < n_exp; ++e) {
            const uint32_t s = 12000u + e * 97u + (uint32_t) g_type * 7u + (uint32_t) u_type * 13u + (uint32_t) d_type * 19u;
            const auto bg = make_random_weights(g_type, n_lat, n_ff, s);
            const auto bu = make_random_weights(u_type, n_lat, n_ff, s + 1);
            const auto bd = make_random_weights(d_type, n_ff, n_lat, s + 2);
            uint8_t* base = W.as<uint8_t>() + e * slot_stride;
            std::memcpy(base, bg.data(), g_sz);
            std::memcpy(base + g_sz, bu.data(), u_sz);
            std::memcpy(base + g_sz + u_sz, bd.data(), d_sz);
            wg[e] = dequant_to_f64(g_type, bg.data(), n_lat, n_ff);
            wu[e] = dequant_to_f64(u_type, bu.data(), n_lat, n_ff);
            wd[e] = dequant_to_f64(d_type, bd.data(), n_ff, n_lat);
        }

        const uint32_t n_tok = 3;
        const int32_t ids[6] = {2, 0, 1, 2, 0, 3};
        const float rw[6] = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f};
        mtl::Buffer x = cx.alloc(4 * (size_t) n_tok * n_lat);
        std::vector<double> xd;
        fill_act(x.as<float>(), xd, (size_t) n_tok * n_lat, 15000u + (uint32_t) g_type * 17u);

        // FP64 oracle for all 3 tokens
        std::vector<double> want((size_t) n_tok * n_lat, 0.0);
        std::vector<double> scale_ref((size_t) n_tok * n_lat, 0.0);
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t slot = 0; slot < topk; ++slot) {
                const uint32_t e = (uint32_t) ids[t * topk + slot];
                const double w_e = (double) rw[t * topk + slot];
                std::vector<double> hv(n_ff);
                for (uint32_t f = 0; f < n_ff; ++f) {
                    double dg = 0, du = 0;
                    for (uint32_t k = 0; k < n_lat; ++k) {
                        dg += wg[e][(size_t) f * n_lat + k] * xd[(size_t) t * n_lat + k];
                        du += wu[e][(size_t) f * n_lat + k] * xd[(size_t) t * n_lat + k];
                    }
                    hv[f] = silu_clamped_f64(dg, du, (double) limit);
                }
                for (uint32_t o = 0; o < n_lat; ++o) {
                    double dn = 0, sabs = 0;
                    for (uint32_t f = 0; f < n_ff; ++f) {
                        const double term = wd[e][(size_t) o * n_ff + f] * hv[f];
                        dn += term;
                        sabs += std::fabs(term);
                    }
                    want[(size_t) t * n_lat + o] += dn * w_e;
                    scale_ref[(size_t) t * n_lat + o] += sabs * std::fabs(w_e);
                }
            }
        }

        // Run MoeF32 for T = 3
        strata::hy4_flash::MoeF32 moe(cx, lib, g_type, u_type, d_type, n_lat, n_ff);
        strata::hy4_flash::MoePlan mp3;
        mp3.build(ids, rw, n_tok, topk);
        mtl::Buffer plan3 = cx.alloc(4 * mp3.buf.size());
        std::memcpy(plan3.ptr, mp3.buf.data(), 4 * mp3.buf.size());
        mtl::Buffer xp = cx.alloc(4 * std::max<size_t>(16, moe.xp_floats(n_tok)));
        mtl::Buffer hbuf = cx.alloc(4 * (size_t) n_tok * topk * n_ff);
        mtl::Buffer hp = cx.alloc(4 * std::max<size_t>(16, moe.hp_floats(n_tok * topk)));
        mtl::Buffer ye = cx.alloc(4 * (size_t) n_tok * topk * n_lat);
        mtl::Buffer y3 = cx.alloc(4 * (size_t) n_tok * n_lat);
        strata::hy4_flash::MoeArgs ma{};
        ma.gate_off = 0;
        ma.up_off = g_sz;
        ma.down_off = g_sz + u_sz;
        ma.gu_stride = slot_stride;
        ma.d_stride = slot_stride;
        ma.gu_row = g_rb;
        ma.d_row = d_rb;
        ma.n_latent = n_lat;
        ma.n_ff = n_ff;
        ma.n_tok = n_tok;
        ma.topk = topk;
        ma.n_group = mp3.n_group;
        ma.off_gexp = mp3.off_gexp;
        ma.off_gstart = mp3.off_gstart;
        ma.off_etok = mp3.off_etok;
        ma.off_ew = mp3.off_ew;
        ma.off_tokent = mp3.off_tokent;
        ma.limit = limit;
        std::vector<mtl::Dispatch> ds;
        if (moe.split_gu()) {
            strata::hy4_flash::MoeArgs ma_up = ma;
            ma_up.gu_row = u_rb;
            moe.append_split(ds, ma, ma_up, W, plan3, x, 0, xp, hbuf, hp, ye, y3, 0);
        } else {
            moe.append(ds, ma, W, plan3, x, 0, xp, hbuf, hp, ye, y3, 0);
        }
        cx.run_graph(ds);

        // Also run token 0 alone (T = 1) to verify 0-ULP T-invariance!
        strata::hy4_flash::MoePlan mp1;
        mp1.build(ids, rw, 1, topk);
        mtl::Buffer plan1 = cx.alloc(4 * mp1.buf.size());
        std::memcpy(plan1.ptr, mp1.buf.data(), 4 * mp1.buf.size());
        mtl::Buffer y1 = cx.alloc(4 * n_lat);
        strata::hy4_flash::MoeArgs ma1 = ma;
        ma1.n_tok = 1;
        ma1.n_group = mp1.n_group;
        ma1.off_gexp = mp1.off_gexp;
        ma1.off_gstart = mp1.off_gstart;
        ma1.off_etok = mp1.off_etok;
        ma1.off_ew = mp1.off_ew;
        ma1.off_tokent = mp1.off_tokent;
        ds.clear();
        if (moe.split_gu()) {
            strata::hy4_flash::MoeArgs ma1_up = ma1;
            ma1_up.gu_row = u_rb;
            moe.append_split(ds, ma1, ma1_up, W, plan1, x, 0, xp, hbuf, hp, ye, y1, 0);
        } else {
            moe.append(ds, ma1, W, plan1, x, 0, xp, hbuf, hp, ye, y1, 0);
        }
        cx.run_graph(ds);

        size_t bad = 0, tidiff = 0;
        double worst = 0;
        for (uint32_t t = 0; t < n_tok; ++t)
            for (uint32_t o = 0; o < n_lat; ++o) {
                const float gf = y3.as<float>()[(size_t) t * n_lat + o];
                const double err = std::fabs((double) gf - want[(size_t) t * n_lat + o]);
                const double bound = 2e-5 * scale_ref[(size_t) t * n_lat + o] + 1e-6;
                worst = std::fmax(worst, err / bound);
                ++g_checks;
                if (!(err <= bound)) ++bad;
                if (t == 0) {
                    uint32_t b3 = 0, b1 = 0;
                    std::memcpy(&b3, &gf, 4);
                    std::memcpy(&b1, &y1.as<float>()[o], 4);
                    ++g_checks;
                    if (b3 != b1) ++tidiff;
                }
            }
        if (bad || tidiff) ++g_fail;
        std::printf("MoeF32 %-7s/%-7s/%-7s %s: worst err/bound = %.3g, T1-vs-T3 diffs = %zu%s\n",
                    hy4q::type_name(g_type), hy4q::type_name(u_type), hy4q::type_name(d_type),
                    moe.split_gu() ? "[split]" : "[fused]", worst, tidiff, (bad || tidiff) ? "  <-- FAIL" : "");

        // Prefill MoeMmF32 grouped GEMM: test BOTH Metal 3 simdgroup_matrix (M1-M4 fallback) AND Metal 4 MPP f16 TK=64 (M5)
        if (test_mm && g_type == u_type && strata::hy4_flash::MoeMmF32::supports(g_type, d_type) &&
            strata_hy4_flash_metal::prefill_moe_mm_on()) {
            auto run_mm_variant = [&](bool mpp_mode, bool half_mode, int tk_val, const char* label) {
                strata::hy4_flash::MoeMmTile tile;
                tile.tm = 64;
                tile.tn = (mpp_mode || !half_mode) ? 64 : 32;
                tile.sgm = 4;
                tile.sgn = (!mpp_mode && !half_mode) ? 2 : 1;
                tile.half = half_mode;
                tile.mpp = mpp_mode;
                tile.tk = tk_val;
                strata::hy4_flash::MoeMmF32 mm(cx, lib, n_lat, n_ff, tile, tile, mtl::Constants().i(60, 1), g_type, d_type);
                std::vector<int32_t> tl;
                const uint32_t n_tile =
                    strata::hy4_flash::MoeMmF32::tiles(mp3.buf.data() + mp3.off_gstart, mp3.n_group, tile.tm, tl);
                mtl::Buffer tbuf = cx.alloc(4 * std::max<size_t>(2, tl.size()));
                std::memcpy(tbuf.ptr, tl.data(), 4 * tl.size());
                mtl::Buffer ymm = cx.alloc(4 * (size_t) n_tok * n_lat);
                strata::hy4_flash::Hy4FlashMmArgs mma{};
                mma.gate_off = ma.gate_off;
                mma.up_off = ma.up_off;
                mma.down_off = ma.down_off;
                mma.gu_stride = ma.gu_stride;
                mma.d_stride = ma.d_stride;
                mma.gu_row = ma.gu_row;
                mma.d_row = ma.d_row;
                mma.n_latent = n_lat;
                mma.n_ff = n_ff;
                mma.n_tile = n_tile;
                mma.off_gexp = mp3.off_gexp;
                mma.off_gstart = mp3.off_gstart;
                mma.off_etok = mp3.off_etok;
                mma.off_ew = mp3.off_ew;
                mma.limit = limit;
                ds.clear();
                mm.append_gu(ds, mma, W, plan3, tbuf, x, 0, hbuf);
                mm.append_down(ds, mma, W, plan3, tbuf, hbuf, ye);
                moe.append_combine(ds, ma, ye, plan3, ymm, 0);
                cx.run_graph(ds);
                size_t mm_bad = 0;
                double mm_worst = 0;
                for (uint32_t t = 0; t < n_tok; ++t)
                    for (uint32_t o = 0; o < n_lat; ++o) {
                        const double got = (double) ymm.as<float>()[(size_t) t * n_lat + o];
                        const double err = std::fabs(got - want[(size_t) t * n_lat + o]);
                        const double bound = half_mode ? (4e-3 * scale_ref[(size_t) t * n_lat + o] + 2e-3)
                                                       : (2e-5 * scale_ref[(size_t) t * n_lat + o] + 1e-6);
                        mm_worst = std::fmax(mm_worst, err / bound);
                        ++g_checks;
                        if (!(err <= bound)) ++mm_bad;
                    }
                if (mm_bad) ++g_fail;
                std::printf("MoeMmF32 %-7s/%-7s (%s): worst err/bound = %.3g%s\n", hy4q::type_name(g_type),
                            hy4q::type_name(d_type), label, mm_worst, mm_bad ? "  <-- FAIL" : "");
            };
            run_mm_variant(false, true, 32, "SG f16");
            run_mm_variant(false, false, 32, "SG f32");
            if (has_mpp) {
                run_mm_variant(true, true, 64, "MPP f16 k64");
                run_mm_variant(true, false, 32, "MPP f32");
            }
        }
    };

    // Homogeneous across all GSQ-RCO & legacy expert quant types (also validates MoeMmF32 prefill grouped GEMM)
    run_moe_case(hy4q::Q1_0, hy4q::Q1_0, hy4q::Q1_0, true);
    run_moe_case(hy4q::Q2_K, hy4q::Q2_K, hy4q::Q5_K, true);
    run_moe_case(hy4q::Q3_K, hy4q::Q3_K, hy4q::Q4_K, true);
    run_moe_case(hy4q::Q5_K, hy4q::Q5_K, hy4q::Q2_K, true);
    run_moe_case(hy4q::Q6_K, hy4q::Q6_K, hy4q::Q3_K, true);
    run_moe_case(hy4q::IQ2_XXS, hy4q::IQ2_XXS, hy4q::IQ2_XXS, true);
    run_moe_case(hy4q::IQ2_XS, hy4q::IQ2_XS, hy4q::IQ2_S, true);
    run_moe_case(hy4q::IQ2_S, hy4q::IQ2_S, hy4q::IQ2_XS, true);
    run_moe_case(hy4q::IQ3_XXS, hy4q::IQ3_XXS, hy4q::IQ3_XXS, true);
    run_moe_case(hy4q::IQ3_S, hy4q::IQ3_S, hy4q::IQ4_XS, true);
    run_moe_case(hy4q::IQ4_NL, hy4q::IQ4_NL, hy4q::IQ4_NL, true);
    run_moe_case(hy4q::IQ4_XS, hy4q::IQ4_XS, hy4q::IQ3_S, true);
    // Heterogeneous gate != up (exercises split hy4_flash_moe_gate + hy4_flash_moe_up_glu + mixed xprep/raw)
    run_moe_case(hy4q::Q1_0, hy4q::IQ2_S, hy4q::IQ3_XXS, false);
    run_moe_case(hy4q::Q4_K, hy4q::Q1_0, hy4q::Q3_K, false);
    run_moe_case(hy4q::Q3_K, hy4q::Q4_K, hy4q::Q5_K, false);
    run_moe_case(hy4q::Q2_K, hy4q::Q5_K, hy4q::IQ4_XS, false);
}

// ---- Suite 4: Multi-format Engram row decode kernel (BF16, F8_E4M3, IQ4_NL, Q8_0, F16, F32) -------------------------
double f8_e4m3_f64(uint8_t b) {
    const double s = (b & 0x80u) ? -1.0 : 1.0;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 7u;
    if (e == 0xFu && m == 7u) return NAN;
    if (e == 0) return s * ((double) m / 8.0) * 0.015625;
    return s * (1.0 + (double) m / 8.0) * std::ldexp(1.0, (int) e - 7);
}

void test_engram_rows(mtl::Context& cx, int lib) {
    std::printf("\n--- Suite 4: hy4_flash_engram_rows (BF16, F8_E4M3, IQ4_NL, Q8_0, F16, F32) ---\n");
    struct EngramRowArgs {
        uint32_t dim, columns, row_bytes, out_stride;
        float eps;
        uint32_t row_type;
    };
    const uint32_t dim = 96, cols = 16, n_tok = 3;
    const float eps = 1.1920929e-07f;
    mtl::Pipeline p = cx.pipeline(lib, "hy4_flash_engram_rows");

    mtl::Buffer wnorm = cx.alloc(4 * (size_t) cols * dim);
    std::vector<double> wd;
    fill_act(wnorm.as<float>(), wd, (size_t) cols * dim, 22001u);

    mtl::Buffer valid = cx.alloc(4 * (size_t) n_tok * cols);
    for (uint32_t i = 0; i < n_tok * cols; ++i) valid.as<float>()[i] = (i % 5 == 0) ? 0.0f : 1.0f;

    const struct {
        int type;
        uint32_t row_bytes;
    } fmts[] = {
        {hy4q::BF16, 192}, {hy4q::F8_E4M3, 96}, {hy4q::IQ4_NL, 54},
        {hy4q::Q8_0, 102}, {hy4q::F16, 192},    {hy4q::F32, 384},
    };
    for (const auto& f : fmts) {
        const uint32_t n_rows = n_tok * cols;
        std::vector<uint8_t> raw;
        std::vector<double> vals((size_t) n_rows * dim);
        if (f.type == hy4q::F8_E4M3) {
            raw.resize((size_t) n_rows * f.row_bytes);
            std::mt19937 rng(23000u);
            for (size_t i = 0; i < raw.size(); ++i) {
                uint8_t b = (uint8_t) (rng() & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu;   // avoid NaN
                raw[i] = b;
                vals[i] = f8_e4m3_f64(b);
            }
        } else {
            raw = make_random_weights(f.type, dim, n_rows, 24000u + (uint32_t) f.type);
            vals = dequant_to_f64(f.type, raw.data(), dim, n_rows);
        }
        mtl::Buffer rows_b = cx.alloc(raw.size() + 64);
        std::memcpy(rows_b.ptr, raw.data(), raw.size());
        mtl::Buffer y = cx.alloc(4 * (size_t) n_tok * cols * dim);
        EngramRowArgs a{dim, cols, f.row_bytes, cols * dim, eps, (uint32_t) f.type};
        mtl::Dispatch d;
        d.p = &p;
        d.args = {mtl::Arg::B(rows_b), mtl::Arg::B(wnorm), mtl::Arg::B(valid), mtl::Arg::B(y), mtl::Arg::V(a)};
        d.grid[0] = n_rows;
        d.tg[0] = 256;
        cx.run({d});

        size_t bad = 0;
        double worst = 0;
        for (uint32_t r = 0; r < n_rows; ++r) {
            double ss = 0;
            for (uint32_t k = 0; k < dim; ++k) ss += vals[(size_t) r * dim + k] * vals[(size_t) r * dim + k];
            const double scale = 1.0 / std::sqrt(ss / (double) dim + (double) eps);
            const double keep = (double) valid.as<float>()[r];
            const uint32_t c = r % cols;
            for (uint32_t k = 0; k < dim; ++k) {
                const double want = vals[(size_t) r * dim + k] * scale * wd[(size_t) c * dim + k] * keep;
                const double got = (double) y.as<float>()[(size_t) r * dim + k];
                const double err = std::fabs(got - want);
                const double bound = 1e-5 * std::fabs(want) + 1e-6;
                worst = std::fmax(worst, err / bound);
                ++g_checks;
                if (!(err <= bound)) ++bad;
            }
        }
        if (bad) ++g_fail;
        std::printf("engram_rows %-8s (%3u B/row): %u rows, worst err/bound = %.3g%s\n", hy4q::type_name(f.type),
                    f.row_bytes, n_rows, worst, bad ? "  <-- FAIL" : "");
    }
}

// ---- Suite 5: Synthetic GGUF v3 single-file trunk + sibling ngram.gguf + --engram override -------------------------
struct GgufWriter {
    std::vector<uint8_t> buf;
    void u32(uint32_t v) {
        const uint8_t* p = (const uint8_t*) &v;
        buf.insert(buf.end(), p, p + 4);
    }
    void u64(uint64_t v) {
        const uint8_t* p = (const uint8_t*) &v;
        buf.insert(buf.end(), p, p + 8);
    }
    void f32(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u32(u);
    }
    void str(const std::string& s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string& k, const std::string& v) { str(k); u32(8); str(v); }
    void kv_u32(const std::string& k, uint32_t v) { str(k); u32(4); u32(v); }
    void kv_f32(const std::string& k, float v) { str(k); u32(6); f32(v); }
    void kv_bool(const std::string& k, uint8_t v) { str(k); u32(7); buf.push_back(v); }
    void kv_i32_arr(const std::string& k, const std::vector<int32_t>& vs) {
        str(k); u32(9); u32(5); u64(vs.size());
        for (int32_t v : vs) {
            uint32_t u = 0; std::memcpy(&u, &v, 4); u32(u);
        }
    }
    void kv_u32_arr(const std::string& k, const std::vector<uint32_t>& vs) {
        str(k); u32(9); u32(4); u64(vs.size());
        for (uint32_t v : vs) u32(v);
    }
    void kv_u64_arr(const std::string& k, const std::vector<uint64_t>& vs) {
        str(k); u32(9); u32(10); u64(vs.size());
        for (uint64_t v : vs) u64(v);
    }
    void pad32() {
        while (buf.size() % 32 != 0) buf.push_back(0);
    }
    bool write(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        f.write((const char*) buf.data(), (std::streamsize) buf.size());
        return (bool) f;
    }
};

void write_engram_gguf(const std::string& path, uint32_t gguf_type, uint64_t n_rows) {
    GgufWriter w;
    w.u32(0x46554747u);
    w.u32(3);
    w.u64(1);   // 1 tensor
    w.u64(1);   // 1 KV
    w.kv_str("general.architecture", "hy_v4_flash");
    w.str("per_layer_token_embd.weight");
    w.u32(2);
    w.u64(96);
    w.u64(n_rows);
    w.u32(gguf_type);
    w.u64(0);
    w.pad32();
    const size_t stride = hy4q::row_bytes((int) gguf_type, 96);
    for (uint64_t i = 0; i < n_rows; ++i) w.buf.insert(w.buf.end(), stride, (uint8_t) (i + 1));
    w.write(path);
}

void write_trunk_gguf(const std::string& path) {
    // Minimal 3-block single-file trunk (block 0 dense, block 1 sliding MoE, block 2 sparse MoE), NO split.count,
    // NO per_layer_token_embd.weight, with mixed expert types (Q1_0 / IQ2_XS / IQ2_S & Q2_K / Q5_K / IQ4_XS) and
    // output.weight = IQ3_S.
    const uint32_t n_blk = 3, n_exp = 2, lat = 256, eff = 256;
    struct TSpec {
        std::string name;
        std::vector<uint64_t> shape;
        uint32_t type;
    };
    const std::vector<TSpec> specs = {
        {"output.weight", {256, 32}, (uint32_t) hy4q::IQ3_S},
        {"blk.1.ffn_gate_exps.weight", {lat, eff, n_exp}, (uint32_t) hy4q::Q1_0},
        {"blk.1.ffn_up_exps.weight", {lat, eff, n_exp}, (uint32_t) hy4q::IQ2_XS},
        {"blk.1.ffn_down_exps.weight", {eff, lat, n_exp}, (uint32_t) hy4q::IQ2_S},
        {"blk.2.ffn_gate_exps.weight", {lat, eff, n_exp}, (uint32_t) hy4q::Q2_K},
        {"blk.2.ffn_up_exps.weight", {lat, eff, n_exp}, (uint32_t) hy4q::Q5_K},
        {"blk.2.ffn_down_exps.weight", {eff, lat, n_exp}, (uint32_t) hy4q::IQ4_XS},
    };
    // 1 Engram table at block 1, ngram_size = 2 -> 1 ngram order x 2 heads = 2 columns, 4 rows each = 8 rows total
    GgufWriter w;
    w.u32(0x46554747u);
    w.u32(3);
    w.u64(specs.size());
    w.u64(33);   // KV count
    w.kv_str("general.architecture", "hy_v4_flash");
    w.kv_u32("hy_v4_flash.block_count", n_blk);
    w.kv_u32("hy_v4_flash.embedding_length", 256);
    w.kv_u32("hy_v4_flash.feed_forward_length", 256);
    w.kv_u32("hy_v4_flash.vocab_size", 32);
    w.kv_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    w.kv_u32("hy_v4_flash.hyper_connection.count", 4);
    w.kv_u32("hy_v4_flash.leading_dense_block_count", 1);
    w.kv_u32("hy_v4_flash.expert_count", n_exp);
    w.kv_u32("hy_v4_flash.expert_used_count", 1);
    w.kv_u32("hy_v4_flash.expert_latent_length", lat);
    w.kv_u32("hy_v4_flash.expert_feed_forward_length", eff);
    w.kv_u32("hy_v4_flash.expert_shared_count", 1);
    w.kv_u32("hy_v4_flash.expert_gating_func", 2);
    w.kv_u32("hy_v4_flash.rope.dimension_count", 64);
    w.kv_f32("hy_v4_flash.rope.freq_base", 10000.0f);
    w.kv_u32("hy_v4_flash.attention.head_count_kv", 1);
    w.kv_u32("hy_v4_flash.attention.kv_lora_rank", 512);
    w.kv_u32("hy_v4_flash.attention.key_length", 576);
    w.kv_u32("hy_v4_flash.attention.sliding_window", 512);
    w.kv_u32("hy_v4_flash.embedding_length_per_layer_input", 96);
    w.kv_u32("hy_v4_flash.ple.ngram_size", 2);
    w.kv_u32("hy_v4_flash.ple.heads_per_ngram", 2);
    w.kv_u32("hy_v4_flash.context_length", 1024);
    w.kv_u32_arr("hy_v4_flash.attention.head_count", {32, 32, 32});
    w.kv_u32_arr("hy_v4_flash.attention.sliding_window_pattern", {1, 1, 0});
    w.kv_u32_arr("hy_v4_flash.attention.indexer.types", {0, 0, 1});
    w.kv_u32_arr("hy_v4_flash.ple.layers", {1});
    w.kv_u64_arr("hy_v4_flash.ple.head_offsets", {0, 4});
    w.kv_u64_arr("hy_v4_flash.ple.head_vocab_sizes", {4, 4});
    w.kv_u64_arr("hy_v4_flash.ple.layer_multipliers", {3, 5});
    w.kv_u32("hy_v4_flash.engram.pad_token_id", 2);
    std::vector<int32_t> tmap(32);
    for (int i = 0; i < 32; ++i) tmap[(size_t) i] = (i * 7 + 3) % 32;
    w.kv_i32_arr("hy_v4_flash.engram.token_map", tmap);

    uint64_t off = 0;
    for (const auto& t : specs) {
        w.str(t.name);
        w.u32((uint32_t) t.shape.size());
        for (uint64_t d : t.shape) w.u64(d);
        w.u32(t.type);
        w.u64(off);
        uint64_t rows = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) rows *= t.shape[i];
        const uint64_t bytes = (uint64_t) hy4q::row_bytes((int) t.type, (size_t) t.shape[0]) * rows;
        off = (off + bytes + 31ull) & ~31ull;
    }
    w.pad32();
    w.buf.resize(w.buf.size() + (size_t) off, 0);
    w.write(path);
}

void test_single_trunk_and_engram_discovery() {
    std::printf("\n--- Suite 5: Single-file trunk + sibling ngram.gguf + --engram override ---\n");
    const std::string dir = "/tmp/hy4_quant_gpu_test_" + std::to_string((long) ::getpid());
    ::mkdir(dir.c_str(), 0700);
    const std::string trunk = dir + "/2.25.gguf";
    const std::string sib = dir + "/ngram.gguf";
    const std::string alt_iq4 = dir + "/custom_iq4nl.gguf";
    const std::string alt_q8 = dir + "/custom_q8.gguf";
    write_trunk_gguf(trunk);
    write_engram_gguf(sib, (uint32_t) hy4q::BF16, 8);
    write_engram_gguf(alt_iq4, (uint32_t) hy4q::IQ4_NL, 8);
    write_engram_gguf(alt_q8, (uint32_t) hy4q::Q8_0, 8);

    auto check = [&](bool ok, const char* msg) {
        ++g_checks;
        if (!ok) {
            ++g_fail;
            std::printf("  FAIL loader: %s\n", msg);
        }
    };

    // 1) Automatic sibling ngram.gguf discovery (BF16, 192 B/row) + mixed expert types + IQ3_S output.weight
    {
        strata::hy4_flash::Model m;
        const std::string err = strata::hy4_flash::open(m, trunk, 1024, false);
        check(err.empty(), err.c_str());
        check(m.engram_path == sib, "sibling ngram.gguf path");
        check(m.engram_type == (uint32_t) hy4q::BF16, "sibling BF16 engram_type");
        check(m.engram_row_bytes == 192u, "sibling BF16 192 B/row");
        check(m.engram_rows == 8u, "sibling 8 rows");
        check(m.experts.size() == 2, "2 expert ordinals");
        if (m.experts.size() == 2) {
            check(m.experts[0].type[0] == hy4q::Q1_0 && m.experts[0].type[1] == hy4q::IQ2_XS &&
                      m.experts[0].type[2] == hy4q::IQ2_S,
                  "ordinal 0 mixed Q1_0/IQ2_XS/IQ2_S");
            check(m.experts[1].type[0] == hy4q::Q2_K && m.experts[1].type[1] == hy4q::Q5_K &&
                      m.experts[1].type[2] == hy4q::IQ4_XS,
                  "ordinal 1 mixed Q2_K/Q5_K/IQ4_XS");
        }
        const gguf::Tensor* outw = m.find("output.weight");
        check(outw != nullptr && outw->type == hy4q::IQ3_S, "output.weight IQ3_S");
        // Verify pure-GGUF EngramSupply::open() works with EMPTY pack_dir (reads hy_v4_flash.engram.token_map directly!)
        std::vector<int32_t> tmap_loaded;
        std::string tm_err;
        check(strata::hy4_flash::engram_token_map_load_or_gguf("", m.shard1_path, tmap_loaded, tm_err) &&
                  tmap_loaded.size() == 32 && tmap_loaded[0] == 3 && tmap_loaded[1] == 10,
              "engram_token_map_load_or_gguf without --pack");
        strata::hy4_flash::EngramSupply esup;
        const std::string eopen_err = esup.open(m, "");
        check(eopen_err.empty() && esup.ready() && esup.n_tables() == 1 && esup.row_bytes() == 192u,
              "EngramSupply::open without --pack (pure GGUF + sibling ngram.gguf)");
        if (eopen_err.empty() && tmap_loaded.size() == 32) {
            // Immediately adopt each prefetch. Check both columns even if the worker starts after issue().
            int32_t prev = 2;  // pad token
            for (int32_t pos = 0; pos < 32; ++pos) {
                const int32_t tok = 3 + pos % 5;
                std::string e = esup.prefetch_next(&tok, &pos, &prev, 1, pos);
                if (e.empty()) e = esup.issue(&tok, &pos, &prev, 1, pos);
                const uint8_t* got = e.empty() ? esup.join(1, e) : nullptr;
                check(got != nullptr && e.empty(), "join immediately adopted Engram prefetch");
                if (!got) break;
                const int bucket = ((tmap_loaded[tok] * 3) ^ (tmap_loaded[prev] * 5)) % 4;
                for (int col = 0; col < 2; ++col) {
                    const uint8_t* row = got + col * esup.row_bytes();
                    const int marker = 1 + 4 * col + bucket;
                    check(std::all_of(row, row + esup.row_bytes(), [marker](uint8_t v) { return v == marker; }),
                          "prefetch returned the wrong Engram row");
                }
                prev = tok;
            }
            check(esup.next_chunk_prefetch_hits() == 32, "all matching Engram prefetches were adopted");
        }
        std::printf("loader sibling ngram.gguf: type=%s row=%u B, ord0=%s/%s/%s, ord1=%s/%s/%s\n",
                    hy4q::type_name((int) m.engram_type), m.engram_row_bytes,
                    hy4q::type_name(m.experts[0].type[0]), hy4q::type_name(m.experts[0].type[1]),
                    hy4q::type_name(m.experts[0].type[2]), hy4q::type_name(m.experts[1].type[0]),
                    hy4q::type_name(m.experts[1].type[1]), hy4q::type_name(m.experts[1].type[2]));
    }
    // 2) Explicit --engram override: IQ4_NL (54 B/row)
    {
        strata::hy4_flash::Model m;
        const std::string err = strata::hy4_flash::open(m, trunk, 1024, false, alt_iq4);
        check(err.empty(), err.c_str());
        check(m.engram_path == alt_iq4 && m.engram_type == (uint32_t) hy4q::IQ4_NL && m.engram_row_bytes == 54u,
              "--engram IQ4_NL 54 B/row");
        std::printf("loader --engram IQ4_NL:    type=%s row=%u B\n", hy4q::type_name((int) m.engram_type),
                    m.engram_row_bytes);
    }
    // 3) Explicit --engram override: Q8_0 (102 B/row)
    {
        strata::hy4_flash::Model m;
        const std::string err = strata::hy4_flash::open(m, trunk, 1024, false, alt_q8);
        check(err.empty(), err.c_str());
        check(m.engram_path == alt_q8 && m.engram_type == (uint32_t) hy4q::Q8_0 && m.engram_row_bytes == 102u,
              "--engram Q8_0 102 B/row");
        std::printf("loader --engram Q8_0:      type=%s row=%u B\n", hy4q::type_name((int) m.engram_type),
                    m.engram_row_bytes);
    }
    // 4) --no-engram suppresses both sibling ngram.gguf and explicit --engram override
    {
        strata::hy4_flash::Model m;
        const std::string err = strata::hy4_flash::open(m, trunk, 1024, false, alt_q8, /*no_engram=*/true);
        check(err.empty(), err.c_str());
        check(m.no_engram && m.engram_path.empty() && m.engram_row_bytes == 0u && m.engram_type == 0u,
              "--no-engram suppresses sibling ngram.gguf and --engram");
        check(strata::hy4_flash::describe(m).find("disabled (--no-engram)") != std::string::npos,
              "--no-engram reflected in describe()");
        std::printf("loader --no-engram:        suppressed (engram_path='%s', row=%u B)\n", m.engram_path.c_str(),
                    m.engram_row_bytes);
    }
#ifdef STRATA_VERSION_STR
    check(std::string(STRATA_VERSION_STR) != "0.1.95" && !std::string(STRATA_VERSION_STR).empty(),
          "STRATA_VERSION_STR wired from engine/CMakeLists.txt (not stale 0.1.95)");
#else
    check(false, "STRATA_VERSION_STR must be defined by CMake");
#endif

    ::unlink(trunk.c_str());
    ::unlink(sib.c_str());
    ::unlink(alt_iq4.c_str());
    ::unlink(alt_q8.c_str());
    ::rmdir(dir.c_str());
}

// ---- Suite 6: Compact GSQ-RCO DFly2.1 v2 schema (dfly-Q8_0 / dfly-BF16, omitted metadata, ARR[I32]) + discovery ----
void test_dfly21_compact_schema_and_discovery() {
    std::printf("\n--- Suite 6: Compact GSQ-RCO DFly2.1 v2 schema (Q8_0 & BF16, ARR[I32]) & discovery ---\n");
    const std::string dir = "/tmp/hy4_dfly_schema_test_" + std::to_string((long) ::getpid());
    ::mkdir(dir.c_str(), 0755);

    auto write_dfly = [](const std::string& path, bool compact, int mat_type, bool i32_layers, int32_t first_layer) {
        const uint64_t E = 64, FF = 128, H = 4, QL = 64, KVL = 32, ROT = 32, QK = 64, V = 32, LCI = 64, LCR = 32,
                       LCS = 7, VOC = 128;
        struct TSpec {
            std::string name;
            std::vector<uint64_t> shape;
            uint32_t type;
        };
        std::vector<TSpec> ts;
        for (int l = 0; l < 5; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            ts.push_back({p + "attn_norm.weight", {E}, hy4q::F32});
            ts.push_back({p + "attn_q_a.weight", {E, QL}, (uint32_t) mat_type});
            ts.push_back({p + "attn_q_a_norm.weight", {QL}, hy4q::F32});
            ts.push_back({p + "attn_q_b.weight", {QL, H * QK}, (uint32_t) mat_type});
            ts.push_back({p + "attn_kv_a_mqa.weight", {E, KVL + ROT}, (uint32_t) mat_type});
            ts.push_back({p + "attn_kv_a_norm.weight", {KVL}, hy4q::F32});
            ts.push_back({p + "attn_k_b.weight", {QK - ROT, KVL, H}, (uint32_t) mat_type});
            ts.push_back({p + "attn_v_b.weight", {KVL, V, H}, (uint32_t) mat_type});
            ts.push_back({p + "attn_sinks.weight", {H}, hy4q::F32});
            ts.push_back({p + "attn_gate.weight", {E, H * V}, (uint32_t) mat_type});
            ts.push_back({p + "attn_output.weight", {H * V, E}, (uint32_t) mat_type});
            ts.push_back({p + "post_attention_norm.weight", {E}, hy4q::F32});
            ts.push_back({p + "ffn_norm.weight", {E}, hy4q::F32});
            ts.push_back({p + "ffn_gate.weight", {E, FF}, (uint32_t) mat_type});
            ts.push_back({p + "ffn_up.weight", {E, FF}, (uint32_t) mat_type});
            ts.push_back({p + "ffn_down.weight", {FF, E}, (uint32_t) mat_type});
        }
        ts.push_back({"output_norm.weight", {E}, hy4q::F32});
        ts.push_back({"dfly_fusion_enorm.weight", {E}, hy4q::F32});
        ts.push_back({"dfly_fusion_hnorm.weight", {E}, hy4q::F32});
        ts.push_back({"dfly_fusion_eh.weight", {2 * E, E}, (uint32_t) mat_type});
        ts.push_back({"dfly_fusion_gate.weight", {E}, hy4q::F32});
        ts.push_back({"dfly_fusion_gate1.weight", {E}, hy4q::F32});
        ts.push_back({"dfly_fusion_gate2.weight", {E}, hy4q::F32});
        const std::string lc_pre = compact ? "dfly_correction_" : "dfly_logit_correction_";
        ts.push_back({lc_pre + "hnorm.weight", {E}, hy4q::F32});
        ts.push_back({lc_pre + "enorm.weight", {E}, hy4q::F32});
        ts.push_back({lc_pre + "gate.weight", {2 * E, LCI}, (uint32_t) mat_type});
        ts.push_back({lc_pre + "up.weight", {2 * E, LCI}, (uint32_t) mat_type});
        ts.push_back({lc_pre + "down.weight", {LCI, LCR}, (uint32_t) mat_type});
        ts.push_back({lc_pre + "out.weight", {LCR, VOC}, (uint32_t) mat_type});
        ts.push_back({compact ? "dfly_correction_scale.weight" : "dfly_logit_correction_slot_scale.weight", {LCS},
                      hy4q::F32});
        ts.push_back({"dfly_confidence.weight", {E + LCR, 1}, hy4q::F32});
        ts.push_back({"dfly_confidence.bias", {1}, hy4q::F32});

        const uint64_t n_kv = compact ? 11ull : 24ull;
        const std::string A = "hy_v4_next_dfly.";
        GgufWriter w;
        w.u32(0x46554747u);
        w.u32(3);
        w.u64(ts.size());
        w.u64(n_kv);
        w.kv_str("general.architecture", "hy_v4_next_dfly");
        w.kv_u32(A + "schema_version", 2);
        w.kv_u32(A + "block_size", 8);
        w.kv_u32(A + "block_count", 5);
        w.kv_u32(A + "embedding_length", (uint32_t) E);
        w.kv_u32(A + "rope.dimension_count", (uint32_t) ROT);
        w.kv_f32(A + "rope.freq_base", 1e7f);
        w.kv_f32(A + "attention.layer_norm_rms_epsilon", 1e-5f);
        w.kv_bool(A + "attention.causal", 1);
        w.kv_u32("tokenizer.ggml.mask_token_id", 120009);
        if (!compact) {
            // Standard AngelSlim v2 explicitly populates all optional keys.
            w.kv_u32(A + "feed_forward_length", (uint32_t) FF);
            w.kv_u32(A + "attention.head_count", (uint32_t) H);
            w.kv_u32(A + "attention.q_lora_rank", (uint32_t) QL);
            w.kv_u32(A + "attention.kv_lora_rank", (uint32_t) KVL);
            w.kv_u32(A + "attention.key_length", (uint32_t) (KVL + ROT));
            w.kv_u32(A + "attention.key_length_mla", (uint32_t) QK);
            w.kv_u32(A + "attention.value_length_mla", (uint32_t) V);
            w.kv_u32(A + "logit_correction_length", (uint32_t) LCI);
            w.kv_u32(A + "logit_correction_rank", (uint32_t) LCR);
            w.kv_u32(A + "logit_correction_num_slots", (uint32_t) LCS);
            w.kv_bool(A + "has_logit_correction", 1);
            w.kv_bool(A + "confidence_head_with_lc", 1);
            w.kv_bool(A + "sample_from_anchor", 1);
        }
        // Compact GSQ-RCO deliberately omits the shape-inferable metadata keys above and uses ARR[I32].
        if (i32_layers) w.kv_i32_arr(A + "target_kv_layers", {first_layer, 29, 33, 37, 41});
        else w.kv_u32_arr(A + "target_kv_layers", {(uint32_t) first_layer, 29u, 33u, 37u, 41u});

        uint64_t off = 0;
        for (const auto& t : ts) {
            w.str(t.name);
            w.u32((uint32_t) t.shape.size());
            for (uint64_t d : t.shape) w.u64(d);
            w.u32(t.type);
            w.u64(off);
            uint64_t rows = 1;
            for (size_t i = 1; i < t.shape.size(); ++i) rows *= t.shape[i];
            const uint64_t bytes = (uint64_t) hy4q::row_bytes((int) t.type, (size_t) t.shape[0]) * rows;
            off = (off + bytes + 31ull) & ~31ull;
        }
        w.pad32();
        w.buf.resize(w.buf.size() + (size_t) off, 0);
        w.write(path);
    };

    const std::string dq8 = dir + "/dfly-Q8_0.gguf";
    const std::string dbf = dir + "/dfly-BF16.gguf";
    const std::string dstd = dir + "/Hy4.1-flash-DFly2.1-Q8_0.gguf";
    const std::string dbad = dir + "/dfly-bad-neg.gguf";
    const std::string dummy_trunk = dir + "/2.25.gguf";
    write_dfly(dq8, true, hy4q::Q8_0, true, 25);
    write_dfly(dbf, true, hy4q::BF16, true, 25);
    write_dfly(dstd, false, hy4q::Q8_0, false, 25);
    write_dfly(dbad, true, hy4q::Q8_0, true, -3);

    auto check = [&](bool ok, const char* msg) {
        ++g_checks;
        if (!ok) {
            ++g_fail;
            std::printf("  FAIL dfly schema: %s\n", msg);
        }
    };

    // 1) Compact GSQ-RCO dfly-Q8_0.gguf (omitted metadata + ARR[I32])
    {
        strata::hy4_flash::DflyHeaderInfo info;
        const std::string err = strata::hy4_flash::inspect_dfly21_header(dq8, info);
        check(err.empty(), err.c_str());
        check(info.compact_v2 && info.matrix_type == hy4q::Q8_0, "compact Q8_0 detected");
        check(info.n_ff == 128 && info.n_head == 4 && info.q_lora == 64 && info.kv_lora == 32 && info.kv_w == 64 &&
                  info.qk == 64 && info.v_head == 32 && info.lc_inter == 64 && info.lc_rank == 32 &&
                  info.lc_slots == 7 && info.has_lc && info.conf_with_lc && info.sample_from_anchor &&
                  info.vocab == 128,
              "compact Q8_0 shape-inferred metadata");
        check(info.target_layers[0] == 25 && info.target_layers[1] == 29 && info.target_layers[2] == 33 &&
                  info.target_layers[3] == 37 && info.target_layers[4] == 41,
              "compact Q8_0 ARR[I32] target_kv_layers");
        std::printf("dfly compact Q8_0:         compact=%d mat=%s lc=%d/%d/%d conf_lc=%d layers=[%d,%d,%d,%d,%d]\n",
                    info.compact_v2 ? 1 : 0, hy4q::type_name(info.matrix_type), info.lc_inter, info.lc_rank,
                    info.lc_slots, info.conf_with_lc ? 1 : 0, info.target_layers[0], info.target_layers[1],
                    info.target_layers[2], info.target_layers[3], info.target_layers[4]);
    }
    // 2) Compact GSQ-RCO dfly-BF16.gguf (omitted metadata + ARR[I32])
    {
        strata::hy4_flash::DflyHeaderInfo info;
        const std::string err = strata::hy4_flash::inspect_dfly21_header(dbf, info);
        check(err.empty(), err.c_str());
        check(info.compact_v2 && info.matrix_type == hy4q::BF16, "compact BF16 detected");
        check(info.lc_inter == 64 && info.lc_rank == 32 && info.lc_slots == 7 && info.conf_with_lc,
              "compact BF16 shape-inferred metadata");
        std::printf("dfly compact BF16:         compact=%d mat=%s lc=%d/%d/%d conf_lc=%d\n", info.compact_v2 ? 1 : 0,
                    hy4q::type_name(info.matrix_type), info.lc_inter, info.lc_rank, info.lc_slots,
                    info.conf_with_lc ? 1 : 0);
    }
    // 3) Standard AngelSlim v2 schema still parses cleanly
    {
        strata::hy4_flash::DflyHeaderInfo info;
        const std::string err = strata::hy4_flash::inspect_dfly21_header(dstd, info);
        check(err.empty(), err.c_str());
        check(!info.compact_v2 && info.matrix_type == hy4q::Q8_0, "standard v2 detected");
        std::printf("dfly standard v2 Q8_0:     compact=%d mat=%s\n", info.compact_v2 ? 1 : 0,
                    hy4q::type_name(info.matrix_type));
    }
    // 4) Negative ARR[I32] target_kv_layers rejected cleanly
    {
        strata::hy4_flash::DflyHeaderInfo info;
        const std::string err = strata::hy4_flash::inspect_dfly21_header(dbad, info);
        check(!err.empty(), "negative ARR[I32] target_kv_layers must fail");
    }
    // 5) Deterministic auto_discover_dfly21 ranking (2.1/4.1 Q8 -> compact Q8 -> compact BF16)
    ::unlink(dbad.c_str());
    check(strata::hy4_flash::auto_discover_dfly21(dummy_trunk) == dstd, "discover prefers explicit 2.1/4.1 Q8_0");
    ::unlink(dstd.c_str());
    check(strata::hy4_flash::auto_discover_dfly21(dummy_trunk) == dq8, "discover prefers dfly-Q8_0 over dfly-BF16");
    ::unlink(dq8.c_str());
    check(strata::hy4_flash::auto_discover_dfly21(dummy_trunk) == dbf, "discover finds solo dfly-BF16");
    ::unlink(dbf.c_str());
    ::rmdir(dir.c_str());
}

// ---- Suite 7: DFly2.1 radix top-N candidate gather + rank-128 candidate scorer + argmax (Q8_0, BF16, F16, F32) ----
void test_dfly_topn_candidate_gather(mtl::Context& cx, int lib) {
    std::printf("\n--- Suite 7: DFly2.1 radix top-N candidate gather & rank-128 scorer (Q8_0, BF16, F16, F32) ---\n");
    struct TopnArgs { uint32_t vocab, n_cand, k_slots; };
    struct LcCandArgs { uint32_t n_cand, lc_rank, row_bytes, out_type, slot; };
    struct CandArgmaxArgs { uint32_t n_cand; };

    const uint32_t V = 4096, RV = 512, K = 4, R = 128;
    mtl::Pipeline p_topn = cx.pipeline(lib, "hy4_flash_dfly_topn");
    mtl::Pipeline p_cand = cx.pipeline(lib, "hy4_flash_dfly_lc_cand_score");
    mtl::Pipeline p_am = cx.pipeline(lib, "hy4_flash_dfly_cand_argmax");

    mtl::Buffer base = cx.alloc(4ull * K * V);
    std::mt19937 rng(77701u);
    std::uniform_real_distribution<float> u(-10.0f, 10.0f);
    for (uint32_t s = 0; s < K; ++s) {
        float* row = base.as<float>() + (size_t) s * V;
        for (uint32_t v = 0; v < V; ++v) row[v] = u(rng);
        // Inject explicit ties around the top-RV boundary to stress deterministic tie-breaking
        row[100] = 5.0f; row[200] = 5.0f; row[300] = 5.0f;
        row[42 + s * 7] = 15.0f;
    }

    mtl::Buffer cids = cx.alloc(4ull * K * RV);
    mtl::Buffer cbase = cx.alloc(4ull * K * RV);
    {
        TopnArgs ta{V, RV, K};
        mtl::Dispatch d;
        d.p = &p_topn;
        d.args = {mtl::Arg::B(base), mtl::Arg::B(cids), mtl::Arg::B(cbase), mtl::Arg::V(ta)};
        d.grid[0] = K;
        d.tg[0] = 256;
        cx.run({d});
    }

    // Verify top-RV set matches CPU reference for all K slots
    size_t topn_bad = 0;
    for (uint32_t s = 0; s < K; ++s) {
        const float* row = base.as<float>() + (size_t) s * V;
        std::vector<std::pair<float, int32_t>> ref(V);
        for (uint32_t v = 0; v < V; ++v) ref[v] = {row[v], (int32_t) v};
        std::partial_sort(ref.begin(), ref.begin() + RV, ref.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::vector<int32_t> want_ids(RV);
        for (uint32_t i = 0; i < RV; ++i) want_ids[i] = ref[i].second;
        std::sort(want_ids.begin(), want_ids.end());

        const int32_t* gi = cids.as<int32_t>() + (size_t) s * RV;
        const float* gb = cbase.as<float>() + (size_t) s * RV;
        for (uint32_t i = 0; i < RV; ++i) {
            ++g_checks;
            if (gi[i] != want_ids[i] || gb[i] != row[gi[i]]) ++topn_bad;
        }
    }
    if (topn_bad) ++g_fail;
    std::printf("dfly_topn V=%u RV=%u K=%u: mismatches = %zu%s\n", V, RV, K, topn_bad, topn_bad ? "  <-- FAIL" : "");

    // Verify candidate rank-128 scorer + argmax across Q8_0, BF16, F16, F32
    mtl::Buffer lc = cx.alloc(4 * R);
    std::vector<double> lcd;
    fill_act(lc.as<float>(), lcd, R, 88801u);
    mtl::Buffer scales = cx.alloc(4 * K);
    for (uint32_t s = 0; s < K; ++s) scales.as<float>()[s] = 0.25f + 0.1f * (float) s;
    mtl::Buffer cscores = cx.alloc(4 * RV);
    mtl::Buffer out_id = cx.alloc(4);

    for (int t : {hy4q::Q8_0, hy4q::BF16, hy4q::F16, hy4q::F32}) {
        const uint32_t rb = (uint32_t) hy4q::row_bytes(t, R);
        const std::vector<uint8_t> w = make_random_weights(t, R, V, 99000u + (uint32_t) t);
        const std::vector<double> wd = dequant_to_f64(t, w.data(), R, V);
        mtl::Buffer W = cx.alloc(w.size() + 64);
        std::memcpy(W.ptr, w.data(), w.size());

        const uint32_t slot = 2;
        const size_t coff = 4ull * slot * RV;
        std::vector<mtl::Dispatch> ds;
        {
            LcCandArgs la{RV, R, rb, (uint32_t) t, slot};
            mtl::Dispatch d;
            d.p = &p_cand;
            d.args = {mtl::Arg::B(W), mtl::Arg::B(cids, coff), mtl::Arg::B(cbase, coff), mtl::Arg::B(lc),
                      mtl::Arg::B(scales), mtl::Arg::B(cscores), mtl::Arg::V(la)};
            d.grid[0] = (RV + 7u) / 8u;
            d.tg[0] = 256;
            ds.push_back(d);
        }
        {
            CandArgmaxArgs ca{RV};
            mtl::Dispatch d;
            d.p = &p_am;
            d.args = {mtl::Arg::B(cscores), mtl::Arg::B(cids, coff), mtl::Arg::B(out_id), mtl::Arg::V(ca)};
            d.grid[0] = 1;
            d.tg[0] = 256;
            ds.push_back(d);
        }
        cx.run_graph(ds);

        size_t bad = 0;
        double worst = 0;
        double best_ref = -1e30;
        int32_t best_tok = 0;
        const int32_t* gi = cids.as<int32_t>() + (size_t) slot * RV;
        const float* gb = cbase.as<float>() + (size_t) slot * RV;
        for (uint32_t i = 0; i < RV; ++i) {
            const int32_t tok = gi[i];
            double dot = 0, sabs = 0;
            for (uint32_t d = 0; d < R; ++d) {
                const double term = wd[(size_t) tok * R + d] * lcd[d];
                dot += term;
                sabs += std::fabs(term);
            }
            const double want = (double) gb[i] + (double) scales.as<float>()[slot] * dot;
            const double got = (double) cscores.as<float>()[i];
            const double err = std::fabs(got - want);
            const double bound = 2e-5 * (std::fabs((double) gb[i]) + sabs) + 1e-5;
            worst = std::fmax(worst, err / bound);
            ++g_checks;
            if (!(err <= bound)) ++bad;
            if (want > best_ref || (want == best_ref && tok < best_tok)) {
                best_ref = want;
                best_tok = tok;
            }
        }
        ++g_checks;
        const bool tok_ok = out_id.as<int32_t>()[0] == best_tok;
        if (!tok_ok) ++bad;
        if (bad) ++g_fail;
        std::printf("dfly_lc_cand %-6s RV=%u: worst err/bound = %.3g, argmax=%d (want %d)%s\n",
                    hy4q::type_name(t), RV, worst, out_id.as<int32_t>()[0], best_tok, bad ? "  <-- FAIL" : "");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : HY4_VECTOR_DIR;
    std::vector<Case> cases;
    auto add = [&](const char* name, const char* file, int type, uint32_t n_in) {
        Case c{name, type, n_in, read_bin(dir + "/" + file + ".bin"), read_expected(dir + "/" + file + ".expected.txt")};
        if (c.w.empty() || c.want.empty() || c.want.size() % n_in != 0) {
            std::printf("FAIL: cannot read the vector %s in %s\n", file, dir.c_str());
            std::exit(1);
        }
        cases.push_back(std::move(c));
    };
    add("Q8_0 ffn", "q8_0_ffn", hy4q::Q8_0, 64);
    add("Q8_0 embd", "q8_0_embd", hy4q::Q8_0, 32);
    add("BF16", "bf16_out", hy4q::BF16, 16);
    add("Q4_K gate", "q4k_gate", hy4q::Q4_K, 256);
    add("Q4_K down", "q4k_down", hy4q::Q4_K, 256);
    add("Q6_K down", "q6k_down", hy4q::Q6_K, 256);
    add("Q3_K gate", "q3k_gate", hy4q::Q3_K, 256);
    add("IQ2_XXS gate", "iq2xxs_gate", hy4q::IQ2_XXS, 256);
    {   // F32: the Q4_K gate's float32 values written out as F32 weights
        const Case& q = cases[3];
        Case c{"F32 (q4k_gate values)", hy4q::F32, 256, {}, q.want};
        c.w.resize(q.want.size() * 4);
        for (size_t i = 0; i < q.want.size(); ++i) {
            const float f = (float) q.want[i];
            std::memcpy(&c.w[4 * i], &f, 4);
        }
        for (size_t i = 0; i < q.want.size(); ++i) c.want[i] = (double) (float) q.want[i];
        cases.push_back(std::move(c));
    }
    // Synthetic cases for ALL remaining formats (so all 17 formats are verified through gemv_*)
    cases.push_back(make_synth_case("F16 synth", hy4q::F16, 256, 16, 101));
    cases.push_back(make_synth_case("Q1_0 synth", hy4q::Q1_0, 256, 16, 102));
    cases.push_back(make_synth_case("Q2_K synth", hy4q::Q2_K, 256, 16, 103));
    cases.push_back(make_synth_case("Q5_K synth", hy4q::Q5_K, 256, 16, 104));
    cases.push_back(make_synth_case("IQ2_XS synth", hy4q::IQ2_XS, 256, 16, 105));
    cases.push_back(make_synth_case("IQ2_S synth", hy4q::IQ2_S, 256, 16, 106));
    cases.push_back(make_synth_case("IQ3_XXS synth", hy4q::IQ3_XXS, 256, 16, 107));
    cases.push_back(make_synth_case("IQ3_S synth", hy4q::IQ3_S, 256, 16, 108));
    cases.push_back(make_synth_case("IQ4_NL synth", hy4q::IQ4_NL, 256, 16, 109));
    cases.push_back(make_synth_case("IQ4_XS synth", hy4q::IQ4_XS, 256, 16, 110));

    mtl::Context cx;
    cx.lock_safe_math();
    const bool has_mpp = strata::hy4_flash::probe_moe_mpp(cx);
    std::printf("device: %s (metal4=%d, coop_k4/mpp=%d)\n", cx.device_name().c_str(),
                cx.supports_metal4() ? 1 : 0, has_mpp ? 1 : 0);
    std::string why;
    const double t0 = mtl::now_s();
    const int lib = cx.compile_try(strata_hy4_flash_metal::hy4_flash_kernel_files(has_mpp),
                                   strata_hy4_flash_metal::hy4_flash_prelude(), false, &why);
    if (lib < 0) {
        std::printf("FAIL: the hy4-flash library does not compile:\n%s\n", why.c_str());
        return 1;
    }
    std::printf("the hy4-flash library compiled in %.2f s (%zu files, prelude NO_GGML_COMMON)\n", mtl::now_s() - t0,
                strata_hy4_flash_metal::hy4_flash_kernel_files(has_mpp).size());
    mtl::Pipeline pprep = cx.pipeline(lib, "xprep");

    std::printf("\n--- Suite 1: Dense GEMV (gemv_*, all 17 formats, 4 tiles, nt = 1 & 3) ---\n");
    const strata_hy4_flash_metal::GemvTile tiles[] = {{32, 1, 4, 1}, {8, 1, 4, 1}, {32, 2, 8, 2}, {4, 2, 4, 1}};
    for (const Case& c : cases) {
        const uint32_t n_in = c.n_in;
        const uint32_t n_out = (uint32_t) (c.want.size() / n_in);
        const uint32_t rb = (uint32_t) hy4q::row_bytes(c.type, n_in);
        if ((size_t) rb * n_out != c.w.size()) {
            std::printf("FAIL %s: %zu weight bytes, want %u\n", c.name.c_str(), c.w.size(), rb * n_out);
            ++g_fail;
            continue;
        }
        mtl::Buffer W = cx.alloc(c.w.size() + 512);
        std::memcpy(W.ptr, c.w.data(), c.w.size());
        for (int nt : {1, 3}) {
            mtl::Buffer x = cx.alloc(4 * (size_t) n_in * nt);
            std::vector<double> xd;
            fill_act(x.as<float>(), xd, (size_t) n_in * nt, 12345u + (uint32_t) c.type);
            const size_t plane = (size_t) 4 * n_in * nt;
            mtl::Buffer xp = cx.alloc(4 * (4 * (size_t) n_in * nt + (size_t) n_in / 16 * nt));
            {
                mtl::Dispatch d;
                d.p = &pprep;
                const uint32_t n = n_in, ntk = (uint32_t) nt;
                d.args = {mtl::Arg::B(x), mtl::Arg::B(xp), mtl::Arg::V(n), mtl::Arg::V(ntk)};
                d.tg[0] = 256;
                d.grid[0] = (n_in / 16 * nt + 255) / 256;
                cx.run({d});
            }
            for (const auto& t : tiles) {
                const int unit = strata_hy4_flash_metal::gemv_unit(c.type);
                if ((int) n_in / unit < t.ks) continue;
                mtl::Pipeline p = cx.pipeline(lib, t.name(c.type), mtl::Constants().i(0, nt));
                mtl::Buffer y = cx.alloc(4 * (size_t) n_out * nt);
                strata::hy4_flash::GemvArgs a{n_in, n_out, (uint32_t) nt, rb, n_in, n_out};
                mtl::Dispatch d;
                d.p = &p;
                d.args = {mtl::Arg::B(W), mtl::Arg::B(xp, plane * plane_of(c.type)), mtl::Arg::B(xp, plane * 4),
                          mtl::Arg::B(y), mtl::Arg::V(a)};
                d.grid[0] = (n_out + t.rows_per_tg() - 1) / t.rows_per_tg();
                d.tg[0] = (uint32_t) t.sg * 32;
                cx.run({d});
                double worst = 0;
                size_t bad = 0;
                for (int tk = 0; tk < nt; ++tk)
                    for (uint32_t r = 0; r < n_out; ++r) {
                        double dot = 0, sabs = 0;
                        for (uint32_t k = 0; k < n_in; ++k) {
                            const double term = c.want[(size_t) r * n_in + k] * xd[(size_t) tk * n_in + k];
                            dot += term;
                            sabs += std::fabs(term);
                        }
                        const double got = (double) y.as<float>()[(size_t) tk * n_out + r];
                        const double err = std::fabs(got - dot), bound = 1e-5 * sabs + 1e-30;
                        worst = std::fmax(worst, err / bound);
                        ++g_checks;
                        if (!(err <= bound)) {
                            if (bad++ < 3)
                                std::printf("    %s tile %s tok %d row %u: gpu %.9g oracle %.9g (sum|wx| %.3g)\n",
                                            c.name.c_str(), t.name(c.type).c_str(), tk, r, got, dot, sabs);
                        }
                    }
                if (bad) ++g_fail;
                std::printf("%-22s %-18s tokens %d: %2u rows, worst error / bound = %.3g%s\n", c.name.c_str(),
                            t.name(c.type).c_str(), nt, n_out, worst, bad ? "   <-- FAIL" : "");
            }
        }
    }

    test_dense_gemv_and_mm(cx, lib);
    test_moe_all(cx, lib, has_mpp);
    test_engram_rows(cx, lib);
    test_single_trunk_and_engram_discovery();
    test_dfly21_compact_schema_and_discovery();
    test_dfly_topn_candidate_gather(cx, lib);

    std::printf("\n%s: %d outputs checked, %d failing runs\n", g_fail ? "FAILED" : "PASSED", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
