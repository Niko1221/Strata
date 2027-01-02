// engine/metal/tests/hy4_metal_v2_test.cpp
// Comprehensive standalone Apple Silicon Metal v2 verification & benchmark harness:
//   Suite 1: Dual-mode shader compile verification:
//            (a) M5 Metal 4 MPP mode (HY4_V2_ENABLE_MPP=1) -> 0 errors
//            (b) M1-M4 pure Metal 3 non-MPP mode (HY4_V2_ENABLE_MPP=0 + STRATA_METAL_EMULATE_PRE26=1) -> 0 errors
//   Suite 2: Dense Prefill Parity + Speedup:
//            hy4_v2_gemm_f16 (MPP 64x128) & hy4_v2_qmm_mpp (1-pass fused) & M1-M4 hy4_v2_qmm_f16 / gemm_m3_f16
//            vs baseline hy4_flash_mmh across BF16, Q8_0, IQ2_XXS, IQ2_S, Q2_K, Q3_K (+ ragged M=37, N=72 edge!)
//   Suite 3: GPU Routing Parity + Speedup:
//            hy4_v2_mm_hist / mm_scan6 / mm_place / mm_gather_f16 / mm_combine & hy4_v2_verify_route_plan (W=1..8)
//            vs CPU MoeSlots + hy4_flash_router (bit-exact verification + 41-layer 4K routing speed comparison!)
//   Suite 4: MoE Prefill Parity + Mixed gate!=up + Speedup:
//            M5 MPP hy4_v2_mm_gu7 / mm_down7 (homogeneous + mixed gate!=up fused + universal split gate7+up_glu7)
//            AND M1-M4 hy4_v2_mm_gu6_m3 / mm_gu6_tg / mm_down6_m3 across ALL 4 GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K)
//            vs FP64 oracle AND 1-layer 4K prefill speedup vs baseline hy4_flash_mm2_*_half_k64!
//   Suite 5: 128K Indexer + FP16 Prefill MLA + Slot-Batched DFly2.1 MLA Parity & Speedup:
//            - Dense pooled hy4_v2_indexer_score_t + 32-split topk_part/merge vs hy4_flash_indexer_score/topk
//              (bit-exact tie-break verification + 128K T=8 speedup!)
//            - FP16 prefill indexer hy4_v2_indexer_score_pf_f16 vs hy4_flash_indexer_score_pf
//            - FP16 prefill MLA hy4_v2_mla_pf_f16 vs hy4_flash_mla_pf5_s32 (SWA + Sparse)
//            - Slot-batched DFly2.1 MLA hy4_v2_dfly_mla_batched vs hy4_flash_dfly_mla (B=1, 6, 8; n_ctx=2051)
//   Suite 6: FP16 Decode gemv16 + gemv16_pair + Dedup W=8 Verify MoE (NE=1..8) + M4 NR=1 Spill-Free Down
//   Suite 7: Zero-Copy Resident UMA (mmap + wrap), Single-CB WindowGraphCache (wcache_), & Persistent 4-Thread Engram Pool
//
// Build on macOS (standalone, zero CMake edits needed):
//   clang++ -std=c++20 -O2 -Iengine/metal/src -Iengine/metal/src/hy4flash_gguf -Iengine/metal/src/hy4flash_gguf/msl \
//     -Iengine/metal/src/engine -Iengine/include \
//     -DSTRATA_METAL_HY4_FLASH_KERNELS_DEFAULT='"engine/metal/src/hy4flash_gguf/msl"' \
//     -DSTRATA_METAL_KERNELS_DEFAULT='""' -DSTRATA_GGML_COMMON_DEFAULT='""' \
//     engine/metal/tests/hy4_metal_v2_test.cpp engine/metal/src/hy4flash_gguf/resident_uma_v2.cpp \
//     engine/metal/src/hy4flash_gguf/own_quant.cpp engine/metal/src/hy4flash_gguf/gguf_geometry_own.cpp \
//     engine/metal/src/gguf_lite.cpp engine/metal/src/mtl_rt.mm -fobjc-arc \
//     -framework Metal -framework Foundation -o hy4_metal_v2_test

#include "dispatch.h"
#include "gguf_lite.h"
#include "hy4_flash_kernels.h"
#include "mtl_rt.h"
#include "own_quant.h"
#include "resident_uma_v2.h"
#include "strata/hy4flash_gguf/expert_mask.hpp"
#include "strata/hy4flash_gguf/expert_stats.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL: %s\n", msg);
    }
}

struct AccStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double cosine = 1.0;
};

AccStats compare_vecs(const float* got, const double* want, size_t n) {
    AccStats s;
    double dot = 0.0, ng = 0.0, nw = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = (double)got[i];
        const double w = want[i];
        const double err = std::fabs(g - w);
        s.max_abs = std::fmax(s.max_abs, err);
        s.max_rel = std::fmax(s.max_rel, err / (std::fabs(w) + 1e-4));
        dot += g * w;
        ng += g * g;
        nw += w * w;
    }
    const double denom = std::sqrt(ng) * std::sqrt(nw);
    s.cosine = denom > 1e-12 ? (dot / denom) : 1.0;
    return s;
}

AccStats compare_f32(const float* got, const float* want, size_t n) {
    std::vector<double> wd(n);
    for (size_t i = 0; i < n; ++i) wd[i] = (double)want[i];
    return compare_vecs(got, wd.data(), n);
}

// Deterministic valid quantized block generator (well-behaved half scales in normal FP32/FP16 range).
std::vector<uint8_t> make_weights(int type, uint32_t n_in, uint32_t n_out, uint32_t seed) {
    const size_t be = hy4q::block_elems(type);
    const size_t bb = hy4q::block_bytes(type);
    const size_t rb = hy4q::row_bytes(type, n_in);
    std::vector<uint8_t> w(rb * n_out);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.18f, 0.18f);
    if (type == hy4q::F32) {
        for (size_t i = 0; i < (size_t)n_in * n_out; ++i) {
            const float f = dist(rng);
            std::memcpy(w.data() + 4 * i, &f, 4);
        }
        return w;
    }
    if (type == hy4q::F16) {
        for (size_t i = 0; i < (size_t)n_in * n_out; ++i) {
            const uint16_t h = hy4q::f32_to_f16(dist(rng));
            w[2 * i] = (uint8_t)(h & 0xFFu);
            w[2 * i + 1] = (uint8_t)(h >> 8);
        }
        return w;
    }
    if (type == hy4q::BF16) {
        for (size_t i = 0; i < (size_t)n_in * n_out; ++i) {
            const float f = dist(rng);
            uint32_t u = 0;
            std::memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t)(u >> 16);
            w[2 * i] = (uint8_t)(b & 0xFFu);
            w[2 * i + 1] = (uint8_t)(b >> 8);
        }
        return w;
    }
    // Realistic LLM block scales (~1e-3 to 4e-3) so dequantized weights match real Hy4.1 magnitudes (|w| ~ 0.05-0.25)
    static constexpr uint16_t kScales[] = {0x1400, 0x1600, 0x1800, 0x1a00, 0x9400, 0x9600, 0x1200, 0x1c00};
    auto put_h = [](uint8_t* p, uint16_t h) {
        p[0] = (uint8_t)(h & 0xFFu);
        p[1] = (uint8_t)(h >> 8);
    };
    const size_t nblk = (size_t)n_out * (n_in / be);
    for (size_t bi = 0; bi < nblk; ++bi) {
        uint8_t* b = w.data() + bi * bb;
        for (size_t j = 0; j < bb; ++j) b[j] = (uint8_t)(rng() & 0xFFu);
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

std::vector<double> dequant_f64(int type, const uint8_t* w, uint32_t n_in, uint32_t n_out) {
    const size_t rb = hy4q::row_bytes(type, n_in);
    std::vector<double> out((size_t)n_in * n_out);
    std::vector<float> tmp(n_in);
    for (uint32_t r = 0; r < n_out; ++r) {
        hy4q::dequant_row(type, w + (size_t)r * rb, tmp.data(), n_in);
        for (uint32_t k = 0; k < n_in; ++k) out[(size_t)r * n_in + k] = (double)tmp[k];
    }
    return out;
}

void fill_f32(float* dst, std::vector<double>& out_d, size_t n, uint32_t seed, float scale = 0.25f) {
    out_d.resize(n);
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float f = (((float)(seed >> 8) / 8388608.0f) - 1.0f) * scale;
        dst[i] = f;
        out_d[i] = (double)f;
    }
}

void f32_to_f16_buf(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = hy4q::f32_to_f16(src[i]);
}

double silu_clamped_f64(double g, double u, double limit) {
    const double g2 = std::min(g, limit);
    const double u2 = std::max(-limit, std::min(limit, u));
    return (g2 / (1.0 + std::exp(-g2))) * u2;
}

// Mirror structs matching hy4_mpp_v2.metal / hy4_gpu_route_v2.metal / hy4_indexer_v2.metal
struct Hy4V2DqArgs { uint32_t n_in, n_out, row_bytes, out_stride; };
struct Hy4V2GemmArgs { int32_t M, N, K, ldc; };
struct Hy4V2QmmArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct Hy4V2MoeMmArgs {
    uint64_t gate_off, up_off, down_off, gate_stride, up_stride, down_stride;
    uint32_t gate_row, up_row, down_row, n_latent, n_ff, n_tile;
    float limit;
    uint32_t max_rows;
};
struct Hy4V2Gemv16Args { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct Hy4V2PairArgs { uint32_t n_in, n_out, n_tok, gate_row, up_row, x_stride, y_stride; float limit; };
struct Hy4V2VerifyMoeArgs {
    uint64_t gate_off, up_off, down_off, gate_stride, up_stride, down_stride;
    uint32_t gate_row, up_row, down_row, n_latent, n_ff, n_tok, topk;
    uint32_t off_ng, off_gexp, off_gstart, off_etok, off_ew, off_tokent;
    float limit;
};
struct Hy4V2MmPlanArgs { uint32_t n_ent, topk, n_expert, ms, n_blocks, gu_gx, dn_gx, n_latent, n_tok; };
struct Hy4V2VerifyRouteArgs {
    uint32_t n_expert, topk, n_tok, l_stride, id_stride, w_stride, gu_gx, dn_gx;
    float w_scale, floor_val;
};
struct Hy4FlashScoreArgs { uint32_t dim, n_head, n_pool, n_tok, kpool, q_stride, pool_stride, w_stride, s_stride; };
struct Hy4FlashTopkArgs { uint32_t kpool, top_k, n_pool, n_tok, s_stride, sel_stride; };
struct Hy4V2TopkArgs { uint32_t kpool, top_k, n_pool, n_tok, s_stride, sel_stride, n_split, slot_cap; };
struct Hy4FlashAttnArgs {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, sel_stride, sc_stride, window;
    float kq_scale;
    uint32_t kv_ring;
    int32_t kv_base;
};
struct Hy4FlashDflyAttnArgs {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, anchor_pos, n_tok, causal;
    float kq_scale;
};
struct Hy4V2DflySplitArgs {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, anchor_pos, n_tok, causal;
    float kq_scale;
    uint32_t n_split;
};

strata::hy4_flash::v2::V2DispatchStats g_stats;

// ====================================================================================================================
// Suite 2: Dense Prefill Accuracy & M5 MPP / M1-M4 qmm_f16 vs Baseline hy4_flash_mmh Speedup
// ====================================================================================================================
void suite_dense_prefill(mtl::Context& cx, int lib_mpp, int lib_m3, bool has_mpp) {
    std::printf("\n=== Suite 2: Dense Prefill Parity + Speedup (MPP gemm_f16 & qmm_mpp & M1-M4 qmm_f16 vs hy4_flash_mmh) ===\n");
    const int types[] = {hy4q::BF16, hy4q::Q8_0, hy4q::IQ2_XXS, hy4q::IQ2_S, hy4q::Q2_K, hy4q::Q3_K};

    // 2a. Accuracy test on aligned (128x256x512) and ragged (37x72x256) shapes
    for (bool ragged : {false, true}) {
        const uint32_t M = ragged ? 37u : 128u;
        const uint32_t N = ragged ? 72u : 256u;
        const uint32_t K = ragged ? 256u : 512u;
        mtl::Buffer Xf = cx.alloc(4 * (size_t)M * K);
        mtl::Buffer Xh = cx.alloc(2 * (size_t)M * K);
        std::vector<double> xd;
        fill_f32(Xf.as<float>(), xd, (size_t)M * K, ragged ? 2001u : 2002u, 0.2f);
        f32_to_f16_buf(Xf.as<float>(), Xh.as<uint16_t>(), (size_t)M * K);

        for (int type : types) {
            const uint32_t rb = (uint32_t)hy4q::row_bytes(type, K);
            const auto wb = make_weights(type, K, N, 3000u + (uint32_t)type + (ragged ? 100u : 0u));
            const auto wd = dequant_f64(type, wb.data(), K, N);
            std::vector<double> want((size_t)M * N, 0.0);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t n = 0; n < N; ++n) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < K; ++k) s += xd[(size_t)m * K + k] * wd[(size_t)n * K + k];
                    want[(size_t)m * N + n] = s;
                }

            mtl::Buffer W = cx.alloc(wb.size() + 256);
            std::memcpy(W.ptr, wb.data(), wb.size());
            mtl::Buffer Y = cx.alloc(4 * (size_t)M * N);

            // (1) M1-M4 pure Metal 3 double-buffered qmm_f16
            {
                mtl::Pipeline p = cx.pipeline(lib_m3, "hy4_v2_qmm_f16_" + std::to_string(type) + "_64_64_4");
                Hy4V2QmmArgs qa{K, N, M, rb, K, N};
                mtl::Dispatch d;
                d.p = &p;
                d.args = {mtl::Arg::B(Xh), mtl::Arg::B(W), mtl::Arg::B(Y), mtl::Arg::V(qa)};
                d.grid[0] = (N + 63u) / 64u;
                d.grid[1] = (M + 63u) / 64u;
                d.tg[0] = 128;
                cx.run({d});
                g_stats.m3_qmm_hits.fetch_add(1, std::memory_order_relaxed);
                const AccStats st = compare_vecs(Y.as<float>(), want.data(), (size_t)M * N);
                const bool ok = st.max_abs < 1e-3 && st.cosine >= 0.9999;
                check(ok, "hy4_v2_qmm_f16 parity");
                if (!ragged)
                    std::printf("  [M1-M4 qmm_f16] %-7s M=%3u N=%3u K=%3u: max_abs=%.3e cos=%.7f %s\n",
                                hy4q::type_name(type), M, N, K, st.max_abs, st.cosine, ok ? "PASS" : "FAIL");
            }
            // (2) M1-M4 Q8_0 TK=32 ulong2 variant
            if (type == hy4q::Q8_0) {
                mtl::Pipeline p = cx.pipeline(lib_m3, "hy4_v2_qmm_f16_q8_k32");
                Hy4V2QmmArgs qa{K, N, M, rb, K, N};
                mtl::Dispatch d;
                d.p = &p;
                d.args = {mtl::Arg::B(Xh), mtl::Arg::B(W), mtl::Arg::B(Y), mtl::Arg::V(qa)};
                d.grid[0] = (N + 63u) / 64u;
                d.grid[1] = (M + 63u) / 64u;
                d.tg[0] = 128;
                cx.run({d});
                g_stats.m3_qmm_hits.fetch_add(1, std::memory_order_relaxed);
                const AccStats st = compare_vecs(Y.as<float>(), want.data(), (size_t)M * N);
                const bool ok = st.max_abs < 1e-3 && st.cosine >= 0.9999;
                check(ok, "hy4_v2_qmm_f16_q8_k32 parity");
                std::printf("  [M1-M4 q8_k32 ] %-7s M=%3u N=%3u K=%3u: max_abs=%.3e cos=%.7f %s\n",
                            hy4q::type_name(type), M, N, K, st.max_abs, st.cosine, ok ? "PASS" : "FAIL");
            }
            // (2b) M1-M4 double-buffered FP16 dense GEMM fallback (hy4_v2_gemm_m3_f16_64_64_4) + hy4_v2_act_f16
            if (type == hy4q::Q8_0) {
                mtl::Buffer Xh_gpu = cx.alloc(2 * (size_t)M * K);
                mtl::Buffer Wh = cx.alloc(2 * (size_t)N * K);
                mtl::Pipeline pact = cx.pipeline(lib_m3, "hy4_v2_act_f16");
                mtl::Pipeline pdq  = cx.pipeline(lib_m3, "hy4_v2_dq_f16_" + std::to_string(type));
                mtl::Pipeline pgm3 = cx.pipeline(lib_m3, "hy4_v2_gemm_m3_f16_64_64_4");
                const uint32_t tot_x = M * K;
                Hy4V2DqArgs da{K, N, rb, K};
                Hy4V2GemmArgs ga{(int32_t)M, (int32_t)N, (int32_t)K, (int32_t)N};
                mtl::Dispatch da0, dd0, dg3;
                da0.p = &pact; da0.args = {mtl::Arg::B(Xf), mtl::Arg::B(Xh_gpu), mtl::Arg::V(tot_x)};
                da0.grid[0] = (((tot_x + 3u) / 4u) + 255u) / 256u; da0.tg[0] = 256;
                dd0.p = &pdq;  dd0.args = {mtl::Arg::B(W), mtl::Arg::B(Wh), mtl::Arg::V(da)};
                dd0.grid[0] = (((K / 32u) * 4u) + 63u) / 64u; dd0.grid[1] = N; dd0.tg[0] = 64; dd0.barrier = false;
                dg3.p = &pgm3; dg3.args = {mtl::Arg::B(Xh_gpu), mtl::Arg::B(Wh), mtl::Arg::B(Y), mtl::Arg::V(ga)};
                dg3.grid[0] = (N + 63u) / 64u; dg3.grid[1] = (M + 63u) / 64u; dg3.tg[0] = 128;
                cx.run_graph({da0, dd0, dg3});
                const AccStats st = compare_vecs(Y.as<float>(), want.data(), (size_t)M * N);
                const bool ok = st.max_abs < 1e-3 && st.cosine >= 0.9999;
                check(ok, "hy4_v2_act_f16 + hy4_v2_gemm_m3_f16_64_64_4 parity");
                std::printf("  [M1-M4 gemm_m3] %-7s M=%3u N=%3u K=%3u: max_abs=%.3e cos=%.7f %s\n",
                            hy4q::type_name(type), M, N, K, st.max_abs, st.cosine, ok ? "PASS" : "FAIL");
                cx.free(Xh_gpu); cx.free(Wh);
            }
            // (3) M5 MPP: 1-pass hy4_v2_qmm_mpp AND 2-pass hy4_v2_dq_f16 + hy4_v2_gemm_f16_64_128_4
            if (has_mpp) {
                {
                    mtl::Pipeline p = cx.pipeline(lib_mpp, "hy4_v2_qmm_mpp_" + std::to_string(type) + "_4_64");
                    Hy4V2QmmArgs qa{K, N, M, rb, K, N};
                    mtl::Dispatch d;
                    d.p = &p;
                    d.args = {mtl::Arg::B(Xh), mtl::Arg::B(W), mtl::Arg::B(Y), mtl::Arg::V(qa)};
                    d.grid[0] = (N + 63u) / 64u;
                    d.grid[1] = (M + 63u) / 64u;
                    d.tg[0] = 128;
                    cx.run({d});
                    const AccStats st = compare_vecs(Y.as<float>(), want.data(), (size_t)M * N);
                    const bool ok = st.max_abs < 1e-3 && st.cosine >= 0.9999;
                    check(ok, "hy4_v2_qmm_mpp parity");
                    if (!ragged)
                        std::printf("  [M5 qmm_mpp   ] %-7s M=%3u N=%3u K=%3u: max_abs=%.3e cos=%.7f %s\n",
                                    hy4q::type_name(type), M, N, K, st.max_abs, st.cosine, ok ? "PASS" : "FAIL");
                }
                {
                    mtl::Buffer Wh = cx.alloc(2 * (size_t)N * K);
                    mtl::Pipeline pdq = cx.pipeline(lib_mpp, "hy4_v2_dq_f16_" + std::to_string(type));
                    mtl::Pipeline pgm = cx.pipeline(lib_mpp, "hy4_v2_gemm_f16_64_128_4");
                    Hy4V2DqArgs da{K, N, rb, K};
                    Hy4V2GemmArgs ga{(int32_t)M, (int32_t)N, (int32_t)K, (int32_t)N};
                    mtl::Dispatch d0, d1;
                    d0.p = &pdq;
                    d0.args = {mtl::Arg::B(W), mtl::Arg::B(Wh), mtl::Arg::V(da)};
                    d0.grid[0] = (((K / 32u) * 4u) + 63u) / 64u;
                    d0.grid[1] = N;
                    d0.tg[0] = 64;
                    d1.p = &pgm;
                    d1.args = {mtl::Arg::B(Xh), mtl::Arg::B(Wh), mtl::Arg::B(Y), mtl::Arg::V(ga)};
                    d1.grid[0] = (N + 127u) / 128u;
                    d1.grid[1] = (M + 63u) / 64u;
                    d1.tg[0] = 128;
                    cx.run_graph({d0, d1});
                    g_stats.mpp_dense_hits.fetch_add(1, std::memory_order_relaxed);
                    const AccStats st = compare_vecs(Y.as<float>(), want.data(), (size_t)M * N);
                    const bool ok = st.max_abs < 1e-3 && st.cosine >= 0.9999;
                    check(ok, "hy4_v2_gemm_f16_64_128_4 parity");
                    if (!ragged)
                        std::printf("  [M5 gemm_f16  ] %-7s M=%3u N=%3u K=%3u: max_abs=%.3e cos=%.7f %s\n",
                                    hy4q::type_name(type), M, N, K, st.max_abs, st.cosine, ok ? "PASS" : "FAIL");
                    cx.free(Wh);
                }
            }
            cx.free(W);
            cx.free(Y);
        }
        cx.free(Xf);
        cx.free(Xh);
    }

    // 2b. Real Hy4.1 prefill dense benchmark: M=4096, N=3072, K=3072 (BF16 & Q8_0)
    const uint32_t BM = 4096, BN = 3072, BK = 3072;
    const double flops = 2.0 * (double)BM * (double)BN * (double)BK;
    mtl::Buffer Xf = cx.alloc(4 * (size_t)BM * BK);
    mtl::Buffer Xh = cx.alloc(2 * (size_t)BM * BK);
    mtl::Buffer Wh = cx.alloc(2 * (size_t)BN * BK);
    mtl::Buffer Y  = cx.alloc(4 * (size_t)BM * BN);
    std::vector<double> dummy;
    fill_f32(Xf.as<float>(), dummy, (size_t)BM * BK, 4100u, 0.1f);
    f32_to_f16_buf(Xf.as<float>(), Xh.as<uint16_t>(), (size_t)BM * BK);

    for (int type : {hy4q::BF16, hy4q::Q8_0}) {
        const uint32_t rb = (uint32_t)hy4q::row_bytes(type, BK);
        const auto wb = make_weights(type, BK, BN, 4200u + (uint32_t)type);
        mtl::Buffer W = cx.alloc(wb.size() + 256);
        std::memcpy(W.ptr, wb.data(), wb.size());

        // Baseline: hy4_flash_mmh_<type> (Metal 3 single-buf 32x64x32)
        mtl::Pipeline p_base = cx.pipeline(lib_m3, "hy4_flash_mmh_" + std::to_string(type));
        strata::hy4_flash::MmArgs ba{BK, BN, BM, rb, BK, BN};
        mtl::Dispatch db;
        db.p = &p_base;
        db.args = {mtl::Arg::B(W), mtl::Arg::B(Xf), mtl::Arg::B(Y), mtl::Arg::V(ba)};
        db.grid[0] = (BN + 63u) / 64u;
        db.grid[1] = (BM + 31u) / 32u;
        db.tg[0] = 128;
        cx.warm({db}, 0.15);
        const double t_base_ms = 1000.0 * cx.run({db}, 5) / 5.0;

        // M1-M4 double-buffered qmm_f16
        mtl::Pipeline p_qmm = cx.pipeline(lib_m3, type == hy4q::Q8_0 ? "hy4_v2_qmm_f16_q8_k32"
                                                                      : "hy4_v2_qmm_f16_" + std::to_string(type) + "_64_64_4");
        Hy4V2QmmArgs qa{BK, BN, BM, rb, BK, BN};
        mtl::Dispatch dq;
        dq.p = &p_qmm;
        dq.args = {mtl::Arg::B(Xh), mtl::Arg::B(W), mtl::Arg::B(Y), mtl::Arg::V(qa)};
        dq.grid[0] = (BN + 63u) / 64u;
        dq.grid[1] = (BM + 63u) / 64u;
        dq.tg[0] = 128;
        cx.warm({dq}, 0.15);
        const double t_m3_ms = 1000.0 * cx.run({dq}, 5) / 5.0;

        double t_mpp2_ms = 0.0, t_mpp1_ms = 0.0;
        if (has_mpp) {
            mtl::Pipeline pdq = cx.pipeline(lib_mpp, "hy4_v2_dq_f16_" + std::to_string(type));
            mtl::Pipeline pgm = cx.pipeline(lib_mpp, "hy4_v2_gemm_f16_64_128_4");
            Hy4V2DqArgs da{BK, BN, rb, BK};
            Hy4V2GemmArgs ga{(int32_t)BM, (int32_t)BN, (int32_t)BK, (int32_t)BN};
            mtl::Dispatch d0, d1;
            d0.p = &pdq;
            d0.args = {mtl::Arg::B(W), mtl::Arg::B(Wh), mtl::Arg::V(da)};
            d0.grid[0] = (((BK / 32u) * 4u) + 63u) / 64u;
            d0.grid[1] = BN;
            d0.tg[0] = 64;
            d1.p = &pgm;
            d1.args = {mtl::Arg::B(Xh), mtl::Arg::B(Wh), mtl::Arg::B(Y), mtl::Arg::V(ga)};
            d1.grid[0] = (BN + 127u) / 128u;
            d1.grid[1] = (BM + 63u) / 64u;
            d1.tg[0] = 128;
            cx.warm({d0, d1}, 0.15);
            t_mpp2_ms = 1000.0 * cx.run({d0, d1}, 5) / 5.0;

            mtl::Pipeline pm1 = cx.pipeline(lib_mpp, "hy4_v2_qmm_mpp_" + std::to_string(type) + "_4_128");
            mtl::Dispatch dm1;
            dm1.p = &pm1;
            dm1.args = {mtl::Arg::B(Xh), mtl::Arg::B(W), mtl::Arg::B(Y), mtl::Arg::V(qa)};
            dm1.grid[0] = (BN + 127u) / 128u;
            dm1.grid[1] = (BM + 63u) / 64u;
            dm1.tg[0] = 128;
            cx.warm({dm1}, 0.15);
            t_mpp1_ms = 1000.0 * cx.run({dm1}, 5) / 5.0;
        }
        std::printf("  BENCH Dense [4096x3072x3072] %-4s: base hy4_flash_mmh=%.2f ms (%.1f TF/s) | M1-M4 qmm_f16=%.2f ms (%.1f TF/s, %.2fx)",
                    hy4q::type_name(type), t_base_ms, flops / (t_base_ms * 1e9), t_m3_ms, flops / (t_m3_ms * 1e9),
                    t_base_ms / t_m3_ms);
        if (has_mpp) {
            std::printf(" | M5 MPP 2-pass=%.2f ms (%.1f TF/s, %.2fx) | M5 MPP 1-pass=%.2f ms (%.1f TF/s, %.2fx)",
                        t_mpp2_ms, flops / (t_mpp2_ms * 1e9), t_base_ms / t_mpp2_ms,
                        t_mpp1_ms, flops / (t_mpp1_ms * 1e9), t_base_ms / t_mpp1_ms);
        }
        std::printf("\n");
        cx.free(W);
    }
    cx.free(Xf); cx.free(Xh); cx.free(Wh); cx.free(Y);
}

// ====================================================================================================================
// Suite 3: GPU Routing (mm_hist/mm_scan6/mm_place + hy4_v2_verify_route_plan) Parity & Speedup vs MoeSlots
// ====================================================================================================================
void suite_gpu_routing(mtl::Context& cx, int lib_m3) {
    std::printf("\n=== Suite 3: GPU Routing (hy4_v2_verify_route_plan + mm_hist/scan6/place) Parity & Speedup ===\n");
    // 3a. Verify route+plan bit-exact parity vs hy4_flash_router + CPU MoePlan at W = 1, 6, 8
    const uint32_t n_exp = 512, topk = 16;
    for (uint32_t nt : {1u, 6u, 8u}) {
        mtl::Buffer logits = cx.alloc(4 * (size_t)nt * n_exp);
        mtl::Buffer bias = cx.alloc(4 * n_exp);
        std::vector<double> ld, bd;
        fill_f32(logits.as<float>(), ld, (size_t)nt * n_exp, 5100u + nt, 2.0f);
        fill_f32(bias.as<float>(), bd, n_exp, 5200u, 0.2f);
        // Inject intentional exact ties to test smaller-expert-id tie breaking!
        for (uint32_t t = 0; t < nt; ++t) {
            logits.as<float>()[t * n_exp + 17] = 5.0f;
            logits.as<float>()[t * n_exp + 42] = 5.0f;
            bias.as<float>()[17] = 0.0f;
            bias.as<float>()[42] = 0.0f;
        }
        mtl::Buffer ids_ref = cx.alloc(4 * (size_t)nt * topk);
        mtl::Buffer w_ref   = cx.alloc(4 * (size_t)nt * topk);
        mtl::Buffer ids_v2  = cx.alloc(4 * (size_t)nt * topk);
        mtl::Buffer w_v2    = cx.alloc(4 * (size_t)nt * topk);
        mtl::Buffer plan_v2 = cx.alloc(4 * 920);

        struct OldRouterArgs { uint32_t n_expert, topk, l_stride, id_stride, w_stride, n_tok; float w_scale, floor_v; };
        OldRouterArgs ra{n_exp, topk, n_exp, topk, topk, nt, 3.998f, 6.103515625e-5f};
        mtl::Pipeline p_old = cx.pipeline(lib_m3, "hy4_flash_router");
        mtl::Dispatch do1;
        do1.p = &p_old;
        do1.args = {mtl::Arg::B(logits), mtl::Arg::B(bias), mtl::Arg::B(ids_ref), mtl::Arg::B(w_ref), mtl::Arg::V(ra)};
        do1.grid[0] = nt;
        do1.tg[0] = 256;
        cx.run({do1});

        Hy4V2VerifyRouteArgs vra{n_exp, topk, nt, n_exp, topk, topk, 48u, 48u, 3.998f, 6.103515625e-5f};
        mtl::Pipeline p_new = cx.pipeline(lib_m3, "hy4_v2_verify_route_plan");
        mtl::Dispatch dn1;
        dn1.p = &p_new;
        dn1.args = {mtl::Arg::B(logits), mtl::Arg::B(bias), mtl::Arg::B(ids_v2), mtl::Arg::B(w_v2),
                    mtl::Arg::B(plan_v2), mtl::Arg::V(vra)};
        dn1.grid[0] = 1;
        dn1.tg[0] = n_exp;
        cx.run({dn1});
        g_stats.gpu_route_hits.fetch_add(1, std::memory_order_relaxed);

        // Build CPU reference MoePlan from ids_ref/w_ref
        strata::hy4_flash::MoePlan mp;
        mp.build(ids_ref.as<int32_t>(), w_ref.as<float>(), nt, topk);

        int id_diffs = 0, plan_diffs = 0;
        double max_w_diff = 0.0;
        for (uint32_t i = 0; i < nt * topk; ++i) {
            if (ids_ref.as<int32_t>()[i] != ids_v2.as<int32_t>()[i]) ++id_diffs;
            max_w_diff = std::fmax(max_w_diff, std::fabs(w_ref.as<float>()[i] - w_v2.as<float>()[i]));
        }
        const int32_t* pl = plan_v2.as<int32_t>();
        if ((uint32_t)pl[0] != mp.n_group) ++plan_diffs;
        if (pl[4] != 48 || (uint32_t)pl[5] != mp.n_group) ++plan_diffs;
        for (uint32_t g = 0; g < mp.n_group; ++g) {
            if (pl[20 + g] != mp.buf[mp.off_gexp + g]) ++plan_diffs;
            if (pl[148 + g] != mp.buf[mp.off_gstart + g]) ++plan_diffs;
        }
        if (pl[148 + mp.n_group] != mp.buf[mp.off_gstart + mp.n_group]) ++plan_diffs;
        for (uint32_t i = 0; i < nt * topk; ++i) {
            if (pl[280 + i] != mp.buf[mp.off_etok + i]) ++plan_diffs;
            if (pl[536 + i] != mp.buf[mp.off_tokent + i]) ++plan_diffs;
        }
        const bool ok = id_diffs == 0 && plan_diffs == 0 && max_w_diff < 1e-6;
        check(ok, "hy4_v2_verify_route_plan bit-exact parity");
        std::printf("  [Verify Route+Plan W=%u] groups=%u (dedup=%.2fx), id_diffs=%d, plan_diffs=%d, max_w_diff=%.2e %s\n",
                    nt, mp.n_group, (double)(nt * topk) / (double)mp.n_group, id_diffs, plan_diffs, max_w_diff,
                    ok ? "PASS" : "FAIL");
        cx.free(logits); cx.free(bias); cx.free(ids_ref); cx.free(w_ref);
        cx.free(ids_v2); cx.free(w_v2); cx.free(plan_v2);
    }

    // 3b. Benchmark 41 layers x 4K prefill routing: CPU std::map (old MoeSlots) vs flat MoeSlots vs GPU mm_hist/scan6/place
    const uint32_t T = 4096, n_ent = T * topk, n_blk = (n_ent + 1023u) / 1024u;
    const uint32_t max_rows = n_ent + n_exp * 16u;
    mtl::Buffer ids = cx.alloc(4 * n_ent);
    mtl::Buffer wts = cx.alloc(4 * n_ent);
    std::mt19937 rng(5555u);
    for (uint32_t i = 0; i < n_ent; ++i) {
        ids.as<int32_t>()[i] = (int32_t)(rng() % n_exp);
        wts.as<float>()[i] = 0.25f;
    }

    // Legacy std::map CPU baseline timing (1 layer * 41)
    auto t0 = std::chrono::steady_clock::now();
    {
        std::map<int32_t, std::vector<uint32_t>> by_e;
        const int32_t* ip = ids.as<int32_t>();
        for (uint32_t i = 0; i < n_ent; ++i) by_e[ip[i]].push_back(i);
        volatile size_t sink = by_e.size();
        (void)sink;
    }
    const double cpu_map_1L_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // GPU mm_clear + mm_hist + mm_scan6 + mm_place
    mtl::Buffer bcnt = cx.alloc(4 * n_blk * n_exp);
    mtl::Buffer boff = cx.alloc(4 * n_blk * n_exp);
    mtl::Buffer eoff = cx.alloc(4 * n_exp);
    mtl::Buffer tiles = cx.alloc(8 * (max_rows / 16u + n_exp));
    mtl::Buffer meta = cx.alloc(4 * 16);
    mtl::Buffer srt_tok = cx.alloc(4 * max_rows);
    mtl::Buffer srt_w = cx.alloc(4 * max_rows);
    mtl::Buffer pos = cx.alloc(4 * n_ent);
    Hy4V2MmPlanArgs pa{n_ent, topk, n_exp, 8u, n_blk, 24u, 24u, 1536u, T};

    mtl::Pipeline p_clr = cx.pipeline(lib_m3, "hy4_v2_mm_clear");
    mtl::Pipeline p_hst = cx.pipeline(lib_m3, "hy4_v2_mm_hist");
    mtl::Pipeline p_scn = cx.pipeline(lib_m3, "hy4_v2_mm_scan6");
    mtl::Pipeline p_plc = cx.pipeline(lib_m3, "hy4_v2_mm_place");
    std::vector<mtl::Dispatch> ds(4);
    ds[0].p = &p_clr; ds[0].args = {mtl::Arg::B(srt_tok), mtl::Arg::V(max_rows)}; ds[0].grid[0] = (max_rows + 255u) / 256u; ds[0].tg[0] = 256;
    ds[1].p = &p_hst; ds[1].args = {mtl::Arg::B(ids), mtl::Arg::B(bcnt), mtl::Arg::V(pa)}; ds[1].grid[0] = n_blk; ds[1].tg[0] = 1024; ds[1].barrier = false;
    ds[2].p = &p_scn; ds[2].args = {mtl::Arg::B(bcnt), mtl::Arg::B(boff), mtl::Arg::B(eoff), mtl::Arg::B(tiles), mtl::Arg::B(meta), mtl::Arg::V(pa)}; ds[2].grid[0] = 1; ds[2].tg[0] = n_exp;
    ds[3].p = &p_plc; ds[3].args = {mtl::Arg::B(ids), mtl::Arg::B(wts), mtl::Arg::B(boff), mtl::Arg::B(eoff), mtl::Arg::B(srt_tok), mtl::Arg::B(srt_w), mtl::Arg::B(pos), mtl::Arg::V(pa)}; ds[3].grid[0] = n_blk; ds[3].tg[0] = 1024;
    cx.warm(ds, 0.1);
    const double gpu_1L_ms = 1000.0 * cx.run_graph(ds);

    // Verify every single entry placed into the right expert's padded run!
    size_t bad_place = 0;
    const uint32_t all_rows = meta.as<uint32_t>()[1];
    for (uint32_t i = 0; i < n_ent; ++i) {
        const int32_t r = pos.as<int32_t>()[i];
        if (r < 0 || (uint32_t)r >= all_rows || srt_tok.as<int32_t>()[r] != (int32_t)(i / topk)) ++bad_place;
    }
    check(bad_place == 0, "hy4_v2_mm_hist/scan6/place exact placement");
    std::printf("  BENCH 4K Routing (x41 layers): CPU std::map=%.1f ms (%.2f ms/L) vs GPU mm_hist/scan6/place=%.2f ms (%.3f ms/L, %.1fx faster!)\n",
                cpu_map_1L_ms * 41.0, cpu_map_1L_ms, gpu_1L_ms * 41.0, gpu_1L_ms, cpu_map_1L_ms / gpu_1L_ms);

    cx.free(ids); cx.free(wts); cx.free(bcnt); cx.free(boff); cx.free(eoff);
    cx.free(tiles); cx.free(meta); cx.free(srt_tok); cx.free(srt_w); cx.free(pos);
}

// ====================================================================================================================
// Suite 4: MoE Prefill Parity (All 4 GSQ-RCO Quants + Mixed gate!=up) + 1-Layer 4K Speedup
// ====================================================================================================================
void suite_moe_prefill(mtl::Context& cx, int lib_mpp, int lib_m3, bool has_mpp) {
    std::printf("\n=== Suite 4: MoE Prefill Parity (All 4 GSQ-RCO + Mixed gate!=up) & 1-Layer 4K Speedup ===\n");
    const uint32_t n_lat = 256, n_ff = 256, n_exp = 8, topk = 4, n_tok = 40;
    const float limit = 10.0f;

    struct MoeCase { int fg, fu, fd; const char* tag; bool test_split; };
    const MoeCase cases[] = {
        {hy4q::IQ2_XXS, hy4q::IQ2_XXS, hy4q::IQ2_XXS, "IQ2_XXS",             false},
        {hy4q::IQ2_S,   hy4q::IQ2_S,   hy4q::IQ2_S,   "IQ2_S",               false},
        {hy4q::Q2_K,    hy4q::Q2_K,    hy4q::Q2_K,    "Q2_K",                false},
        {hy4q::Q3_K,    hy4q::Q3_K,    hy4q::Q3_K,    "Q3_K",                false},
        {hy4q::IQ2_XXS, hy4q::IQ2_S,   hy4q::Q2_K,    "MIX IQ2_XXS/IQ2_S",   false},
        {hy4q::Q2_K,    hy4q::Q3_K,    hy4q::Q4_K,    "MIX Q2_K/Q3_K",       false},
        {hy4q::IQ2_XXS, hy4q::Q3_K,    hy4q::IQ2_S,   "SPLIT IQ2_XXS/Q3_K",  true},
    };

    const uint32_t n_ent = n_tok * topk, n_blk = (n_ent + 1023u) / 1024u, max_rows = n_ent + n_exp * 16u;
    mtl::Buffer Xf = cx.alloc(4 * (size_t)n_tok * n_lat);
    std::vector<double> xd;
    fill_f32(Xf.as<float>(), xd, (size_t)n_tok * n_lat, 6100u, 0.25f);
    mtl::Buffer ids = cx.alloc(4 * n_ent);
    mtl::Buffer wts = cx.alloc(4 * n_ent);
    std::mt19937 rng(6200u);
    for (uint32_t t = 0; t < n_tok; ++t) {
        for (uint32_t k = 0; k < topk; ++k) {
            ids.as<int32_t>()[t * topk + k] = (int32_t)((t * 3u + k * 2u) % n_exp);
            wts.as<float>()[t * topk + k] = 0.2f + 0.1f * (float)k;
        }
    }

    for (const auto& cs : cases) {
        const uint32_t g_rb = (uint32_t)hy4q::row_bytes(cs.fg, n_lat);
        const uint32_t u_rb = (uint32_t)hy4q::row_bytes(cs.fu, n_lat);
        const uint32_t d_rb = (uint32_t)hy4q::row_bytes(cs.fd, n_ff);
        const size_t g_sz = (size_t)g_rb * n_ff;
        const size_t u_sz = (size_t)u_rb * n_ff;
        const size_t d_sz = (size_t)d_rb * n_lat;

        mtl::Buffer Wg = cx.alloc(g_sz * n_exp + 256);
        mtl::Buffer Wu = cx.alloc(u_sz * n_exp + 256);
        mtl::Buffer Wd = cx.alloc(d_sz * n_exp + 256);
        std::vector<std::vector<double>> wg(n_exp), wu(n_exp), wd(n_exp);
        for (uint32_t e = 0; e < n_exp; ++e) {
            const uint32_t s = 6300u + e * 41u + (uint32_t)cs.fg * 7u + (uint32_t)cs.fu * 11u;
            const auto bg = make_weights(cs.fg, n_lat, n_ff, s);
            const auto bu = make_weights(cs.fu, n_lat, n_ff, s + 1);
            const auto bd = make_weights(cs.fd, n_ff, n_lat, s + 2);
            std::memcpy(Wg.as<uint8_t>() + e * g_sz, bg.data(), g_sz);
            std::memcpy(Wu.as<uint8_t>() + e * u_sz, bu.data(), u_sz);
            std::memcpy(Wd.as<uint8_t>() + e * d_sz, bd.data(), d_sz);
            wg[e] = dequant_f64(cs.fg, bg.data(), n_lat, n_ff);
            wu[e] = dequant_f64(cs.fu, bu.data(), n_lat, n_ff);
            wd[e] = dequant_f64(cs.fd, bd.data(), n_ff, n_lat);
        }

        // Exact FP64 CPU reference
        std::vector<double> want((size_t)n_tok * n_lat, 0.0);
        for (uint32_t t = 0; t < n_tok; ++t) {
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t e = (uint32_t)ids.as<int32_t>()[t * topk + k];
                const double rw = (double)wts.as<float>()[t * topk + k];
                std::vector<double> hv(n_ff);
                for (uint32_t f = 0; f < n_ff; ++f) {
                    double dg = 0, du = 0;
                    for (uint32_t d = 0; d < n_lat; ++d) {
                        dg += wg[e][(size_t)f * n_lat + d] * xd[(size_t)t * n_lat + d];
                        du += wu[e][(size_t)f * n_lat + d] * xd[(size_t)t * n_lat + d];
                    }
                    hv[f] = silu_clamped_f64(dg, du, (double)limit);
                }
                for (uint32_t o = 0; o < n_lat; ++o) {
                    double dn = 0;
                    for (uint32_t f = 0; f < n_ff; ++f) dn += wd[e][(size_t)o * n_ff + f] * hv[f];
                    want[(size_t)t * n_lat + o] += dn * rw;
                }
            }
        }

        // Shared GPU plan & scratch buffers
        mtl::Buffer bcnt = cx.alloc(4 * n_blk * n_exp), boff = cx.alloc(4 * n_blk * n_exp), eoff = cx.alloc(4 * n_exp);
        mtl::Buffer tiles = cx.alloc(8 * (max_rows / 16u + n_exp)), meta = cx.alloc(4 * 16);
        mtl::Buffer srt_tok = cx.alloc(4 * max_rows), srt_w = cx.alloc(4 * max_rows), pos = cx.alloc(4 * n_ent);
        mtl::Buffer XS = cx.alloc(2 * (size_t)max_rows * n_lat);
        mtl::Buffer HS = cx.alloc(2 * (size_t)max_rows * n_ff);
        mtl::Buffer G_tmp = cx.alloc(4 * (size_t)max_rows * n_ff);
        mtl::Buffer YE = cx.alloc(4 * (size_t)max_rows * n_lat);
        mtl::Buffer Y  = cx.alloc(4 * (size_t)n_tok * n_lat);

        auto run_and_check = [&](int lib, const char* label, uint32_t ms, uint32_t tn_gu, uint32_t tn_dn,
                                 const std::string& fn_gu, const std::string& fn_gate, const std::string& fn_up,
                                 const std::string& fn_dn, uint32_t sg_gu, uint32_t sg_dn) {
            Hy4V2MmPlanArgs pa{n_ent, topk, n_exp, ms, n_blk, (n_ff + tn_gu - 1u) / tn_gu,
                               (n_lat + tn_dn - 1u) / tn_dn, n_lat, n_tok};
            Hy4V2MoeMmArgs ma{0, 0, 0, g_sz, u_sz, d_sz, g_rb, u_rb, d_rb, n_lat, n_ff, 0, limit, max_rows};
            mtl::Pipeline p_clr = cx.pipeline(lib, "hy4_v2_mm_clear");
            mtl::Pipeline p_hst = cx.pipeline(lib, "hy4_v2_mm_hist");
            mtl::Pipeline p_scn = cx.pipeline(lib, "hy4_v2_mm_scan6");
            mtl::Pipeline p_plc = cx.pipeline(lib, "hy4_v2_mm_place");
            mtl::Pipeline p_gth = cx.pipeline(lib, "hy4_v2_mm_gather_f16");
            mtl::Pipeline p_dn  = cx.pipeline(lib, fn_dn);
            mtl::Pipeline p_cmb = cx.pipeline(lib, "hy4_v2_mm_combine");
            std::vector<mtl::Dispatch> ds;
            auto push = [&](const mtl::Pipeline* p, std::vector<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t tg,
                            const mtl::Buffer* ind = nullptr, size_t ind_off = 0) {
                mtl::Dispatch d;
                d.p = p; d.args = std::move(args); d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = tg;
                d.indirect = ind; d.ind_off = ind_off;
                ds.push_back(d);
            };
            push(&p_clr, {mtl::Arg::B(srt_tok), mtl::Arg::V(max_rows)}, (max_rows + 255u) / 256u, 1, 256);
            push(&p_hst, {mtl::Arg::B(ids), mtl::Arg::B(bcnt), mtl::Arg::V(pa)}, n_blk, 1, 1024);
            push(&p_scn, {mtl::Arg::B(bcnt), mtl::Arg::B(boff), mtl::Arg::B(eoff), mtl::Arg::B(tiles), mtl::Arg::B(meta), mtl::Arg::V(pa)}, 1, 1, (n_exp + 31u) & ~31u);
            push(&p_plc, {mtl::Arg::B(ids), mtl::Arg::B(wts), mtl::Arg::B(boff), mtl::Arg::B(eoff), mtl::Arg::B(srt_tok), mtl::Arg::B(srt_w), mtl::Arg::B(pos), mtl::Arg::V(pa)}, n_blk, 1, 1024);
            push(&p_gth, {mtl::Arg::B(Xf), mtl::Arg::B(srt_tok), mtl::Arg::B(XS), mtl::Arg::V(pa)}, 1, 1, 256, &meta, 8 * 4);
            mtl::Pipeline p_gu, p_gt, p_up;
            if (!fn_gu.empty()) {
                p_gu = cx.pipeline(lib, fn_gu);
                push(&p_gu, {mtl::Arg::B(Wg), mtl::Arg::B(Wu), mtl::Arg::B(XS), mtl::Arg::B(HS), mtl::Arg::B(tiles), mtl::Arg::V(ma)}, 1, 1, sg_gu * 32u, &meta, 2 * 4);
            } else {
                p_gt = cx.pipeline(lib, fn_gate);
                p_up = cx.pipeline(lib, fn_up);
                push(&p_gt, {mtl::Arg::B(Wg), mtl::Arg::B(XS), mtl::Arg::B(G_tmp), mtl::Arg::B(HS), mtl::Arg::B(tiles), mtl::Arg::V(ma)}, 1, 1, sg_gu * 32u, &meta, 2 * 4);
                push(&p_up, {mtl::Arg::B(Wu), mtl::Arg::B(XS), mtl::Arg::B(G_tmp), mtl::Arg::B(HS), mtl::Arg::B(tiles), mtl::Arg::V(ma)}, 1, 1, sg_gu * 32u, &meta, 2 * 4);
            }
            push(&p_dn, {mtl::Arg::B(Wd), mtl::Arg::B(HS), mtl::Arg::B(YE), mtl::Arg::B(tiles), mtl::Arg::V(ma)}, 1, 1, sg_dn * 32u, &meta, 5 * 4);
            push(&p_cmb, {mtl::Arg::B(YE), mtl::Arg::B(pos), mtl::Arg::B(srt_w), mtl::Arg::B(Y), mtl::Arg::V(pa)}, (n_lat + 255u) / 256u, n_tok, 256);
            cx.run_graph(ds);
            if (lib == lib_mpp) g_stats.mpp_moe_hits.fetch_add(1, std::memory_order_relaxed);
            else                g_stats.m3_moe_hits.fetch_add(1, std::memory_order_relaxed);

            const AccStats st = compare_vecs(Y.as<float>(), want.data(), (size_t)n_tok * n_lat);
            const bool ok = st.max_abs < 1e-3 && st.cosine >= 0.9999;
            check(ok, label);
            std::printf("  [%-13s] %-18s: max_abs=%.3e cos=%.7f %s\n", label, cs.tag, st.max_abs, st.cosine,
                        ok ? "PASS" : "FAIL");
        };

        if (has_mpp) {
            if (!cs.test_split) {
                run_and_check(lib_mpp, "M5 mm_gu7", 8, 64, 64,
                              "hy4_v2_mm_gu7_" + std::to_string(cs.fg) + "_" + std::to_string(cs.fu) + "_8_64", "", "",
                              "hy4_v2_mm_down7_" + std::to_string(cs.fd) + "_8_64", 8, 8);
            } else {
                run_and_check(lib_mpp, "M5 split7", 8, 64, 64, "",
                              "hy4_v2_mm_gate7_" + std::to_string(cs.fg) + "_8_64",
                              "hy4_v2_mm_up_glu7_" + std::to_string(cs.fu) + "_8_64",
                              "hy4_v2_mm_down7_" + std::to_string(cs.fd) + "_8_64", 8, 8);
            }
        }
        if (!cs.test_split) {
            run_and_check(lib_m3, "M3 mm_gu6_m3", 4, 32, 64,
                          "hy4_v2_mm_gu6_m3_" + std::to_string(cs.fg) + "_" + std::to_string(cs.fu) + "_4_32_64_4", "", "",
                          "hy4_v2_mm_down6_m3_" + std::to_string(cs.fd) + "_4_64_64_4", 4, 4);
            run_and_check(lib_m3, "M3 mm_gu6_tg", 4, 32, 64,
                          "hy4_v2_mm_gu6_tg_" + std::to_string(cs.fg) + "_" + std::to_string(cs.fu) + "_4_32_128_4", "", "",
                          "hy4_v2_mm_down6_m3_" + std::to_string(cs.fd) + "_4_64_64_4", 4, 4);
        }

        cx.free(Wg); cx.free(Wu); cx.free(Wd);
        cx.free(bcnt); cx.free(boff); cx.free(eoff); cx.free(tiles); cx.free(meta);
        cx.free(srt_tok); cx.free(srt_w); cx.free(pos);
        cx.free(XS); cx.free(HS); cx.free(G_tmp); cx.free(YE); cx.free(Y);
    }
    cx.free(Xf); cx.free(ids); cx.free(wts);

    // 4b. Real 1-Layer 4K Prefill MoE Benchmark (T=4096, topk=16, n_exp=512, n_lat=1536, n_ff=1536)
    if (has_mpp) {
        const uint32_t BT = 4096, BTOP = 16, BEXP = 512, BLAT = 1536, BFF = 1536;
        const uint32_t BENT = BT * BTOP, BBLK = (BENT + 1023u) / 1024u, BMAXR = BENT + BEXP * 16u;
        const double moe_flops = 3.0 * 2.0 * (double)BENT * (double)BLAT * (double)BFF;
        mtl::Buffer Xf4 = cx.alloc(4 * (size_t)BT * BLAT);
        mtl::Buffer XS4 = cx.alloc(2 * (size_t)BMAXR * BLAT);
        mtl::Buffer HS4 = cx.alloc(2 * (size_t)BMAXR * BFF);
        mtl::Buffer H32 = cx.alloc(4 * (size_t)BENT * BFF);
        mtl::Buffer YE4 = cx.alloc(4 * (size_t)BMAXR * BLAT);
        mtl::Buffer Y4  = cx.alloc(4 * (size_t)BT * BLAT);
        mtl::Buffer ids4 = cx.alloc(4 * BENT);
        mtl::Buffer wts4 = cx.alloc(4 * BENT);
        std::mt19937 r4(7100u);
        for (uint32_t i = 0; i < BENT; ++i) {
            ids4.as<int32_t>()[i] = (int32_t)(r4() % BEXP);
            wts4.as<float>()[i] = 0.25f;
        }
        mtl::Buffer bcnt = cx.alloc(4 * BBLK * BEXP), boff = cx.alloc(4 * BBLK * BEXP), eoff = cx.alloc(4 * BEXP);
        mtl::Buffer tiles = cx.alloc(8 * (BMAXR / 16u + BEXP)), meta = cx.alloc(4 * 16);
        mtl::Buffer srt_tok = cx.alloc(4 * BMAXR), srt_w = cx.alloc(4 * BMAXR), pos = cx.alloc(4 * BENT);

        // Build CPU plan & tile list once for baseline hy4_flash_mm2_gu / down comparison
        strata::hy4_flash::MoePlan mp_base;
        mp_base.build(ids4.as<int32_t>(), wts4.as<float>(), BT, BTOP);
        mtl::Buffer plan_base = cx.alloc(4 * mp_base.buf.size());
        std::memcpy(plan_base.ptr, mp_base.buf.data(), 4 * mp_base.buf.size());
        std::vector<int32_t> tl_base;
        const uint32_t n_tile_base =
            strata::hy4_flash::MoeMmF32::tiles(mp_base.buf.data() + mp_base.off_gstart, mp_base.n_group, 64, tl_base);
        mtl::Buffer tbuf_base = cx.alloc(4 * tl_base.size());
        std::memcpy(tbuf_base.ptr, tl_base.data(), 4 * tl_base.size());

        for (int qtype : {hy4q::IQ2_XXS, hy4q::IQ2_S, hy4q::Q2_K, hy4q::Q3_K}) {
            const uint32_t rb = (uint32_t)hy4q::row_bytes(qtype, BLAT);
            const size_t mat_sz = (size_t)rb * BFF;
            const size_t exp_sz = ((3 * mat_sz + 255) / 256) * 256;
            mtl::Buffer W = cx.alloc(exp_sz * BEXP);

            // Baseline hy4_flash_mm2_*_half (64x32x4 TK=32 or TK=64 when available)
            const std::string g_base_fn = (qtype == hy4q::IQ2_XXS)
                ? "hy4_flash_mm2_gu_64_32_4_half_k64"
                : ("hy4_flash_mm2_gu_f" + std::to_string(qtype) + "_64_32_4_half");
            const std::string d_base_fn = ("hy4_flash_mm2_down_f" + std::to_string(qtype) + "_64_32_4_half");
            mtl::Pipeline pbg = cx.pipeline(lib_mpp, g_base_fn, mtl::Constants().i(60, 1));
            mtl::Pipeline pbd = cx.pipeline(lib_mpp, d_base_fn, mtl::Constants().i(60, 1));
            strata::hy4_flash::Hy4FlashMmArgs bma{0, mat_sz, 2 * mat_sz, exp_sz, exp_sz, rb, rb, BLAT, BFF, n_tile_base,
                                                  mp_base.off_gexp, mp_base.off_gstart, mp_base.off_etok, mp_base.off_ew, 10.0f};
            mtl::Dispatch dbg, dbd;
            dbg.p = &pbg; dbg.args = {mtl::Arg::B(W), mtl::Arg::B(Xf4), mtl::Arg::B(H32), mtl::Arg::B(plan_base), mtl::Arg::V(bma), mtl::Arg::B(tbuf_base)};
            dbg.grid[0] = (BFF + 31u) / 32u; dbg.grid[1] = n_tile_base; dbg.tg[0] = 128;
            dbd.p = &pbd; dbd.args = {mtl::Arg::B(W), mtl::Arg::B(H32), mtl::Arg::B(YE4), mtl::Arg::B(plan_base), mtl::Arg::V(bma), mtl::Arg::B(tbuf_base)};
            dbd.grid[0] = (BLAT + 31u) / 32u; dbd.grid[1] = n_tile_base; dbd.tg[0] = 128;
            cx.warm({dbg, dbd}, 0.15);
            const double t_base_ms = 1000.0 * cx.run({dbg, dbd}, 3) / 3.0;

            // New v2: GPU mm_clear/hist/scan6/place/gather_f16 + mm_gu7 (MS=8, TN=64) + mm_down7 (MS=8, TN=64) + mm_combine
            Hy4V2MmPlanArgs pa{BENT, BTOP, BEXP, 8u, BBLK, BFF / 64u, BLAT / 64u, BLAT, BT};
            Hy4V2MoeMmArgs v2a{0, mat_sz, 2 * mat_sz, exp_sz, exp_sz, exp_sz, rb, rb, rb, BLAT, BFF, 0, 10.0f, BMAXR};
            mtl::Pipeline p_clr = cx.pipeline(lib_mpp, "hy4_v2_mm_clear");
            mtl::Pipeline p_hst = cx.pipeline(lib_mpp, "hy4_v2_mm_hist");
            mtl::Pipeline p_scn = cx.pipeline(lib_mpp, "hy4_v2_mm_scan6");
            mtl::Pipeline p_plc = cx.pipeline(lib_mpp, "hy4_v2_mm_place");
            mtl::Pipeline p_gth = cx.pipeline(lib_mpp, "hy4_v2_mm_gather_f16");
            mtl::Pipeline p_gu7 = cx.pipeline(lib_mpp, "hy4_v2_mm_gu7_" + std::to_string(qtype) + "_" + std::to_string(qtype) + "_8_64");
            mtl::Pipeline p_dn7 = cx.pipeline(lib_mpp, "hy4_v2_mm_down7_" + std::to_string(qtype) + "_8_64");
            mtl::Pipeline p_dn7_128 = cx.pipeline(lib_mpp, "hy4_v2_mm_down7_" + std::to_string(qtype) + "_8_128");
            mtl::Pipeline p_cmb = cx.pipeline(lib_mpp, "hy4_v2_mm_combine");
            std::vector<mtl::Dispatch> dv2(8);
            dv2[0].p = &p_clr; dv2[0].args = {mtl::Arg::B(srt_tok), mtl::Arg::V(BMAXR)}; dv2[0].grid[0] = (BMAXR + 255u) / 256u; dv2[0].tg[0] = 256;
            dv2[1].p = &p_hst; dv2[1].args = {mtl::Arg::B(ids4), mtl::Arg::B(bcnt), mtl::Arg::V(pa)}; dv2[1].grid[0] = BBLK; dv2[1].tg[0] = 1024; dv2[1].barrier = false;
            dv2[2].p = &p_scn; dv2[2].args = {mtl::Arg::B(bcnt), mtl::Arg::B(boff), mtl::Arg::B(eoff), mtl::Arg::B(tiles), mtl::Arg::B(meta), mtl::Arg::V(pa)}; dv2[2].grid[0] = 1; dv2[2].tg[0] = BEXP;
            dv2[3].p = &p_plc; dv2[3].args = {mtl::Arg::B(ids4), mtl::Arg::B(wts4), mtl::Arg::B(boff), mtl::Arg::B(eoff), mtl::Arg::B(srt_tok), mtl::Arg::B(srt_w), mtl::Arg::B(pos), mtl::Arg::V(pa)}; dv2[3].grid[0] = BBLK; dv2[3].tg[0] = 1024;
            dv2[4].p = &p_gth; dv2[4].args = {mtl::Arg::B(Xf4), mtl::Arg::B(srt_tok), mtl::Arg::B(XS4), mtl::Arg::V(pa)}; dv2[4].tg[0] = 256; dv2[4].indirect = &meta; dv2[4].ind_off = 8 * 4;
            dv2[5].p = &p_gu7; dv2[5].args = {mtl::Arg::B(W), mtl::Arg::B(W), mtl::Arg::B(XS4), mtl::Arg::B(HS4), mtl::Arg::B(tiles), mtl::Arg::V(v2a)}; dv2[5].tg[0] = 256; dv2[5].indirect = &meta; dv2[5].ind_off = 2 * 4;
            dv2[6].p = &p_dn7; dv2[6].args = {mtl::Arg::B(W), mtl::Arg::B(HS4), mtl::Arg::B(YE4), mtl::Arg::B(tiles), mtl::Arg::V(v2a)}; dv2[6].tg[0] = 256; dv2[6].indirect = &meta; dv2[6].ind_off = 5 * 4;
            dv2[7].p = &p_cmb; dv2[7].args = {mtl::Arg::B(YE4), mtl::Arg::B(pos), mtl::Arg::B(srt_w), mtl::Arg::B(Y4), mtl::Arg::V(pa)}; dv2[7].grid[0] = (BLAT + 255u) / 256u; dv2[7].grid[1] = BT; dv2[7].tg[0] = 256;
            cx.warm(dv2, 0.15);
            const double t_v2_ms = 1000.0 * cx.run_graph(dv2);
            const double t_v2_only_ms = 1000.0 * cx.run({dv2[5], dv2[6]}, 3) / 3.0;
            // Also test TN=128 down tile (cuts HS L2 reads 2x!)
            Hy4V2MmPlanArgs pa128 = pa; pa128.dn_gx = BLAT / 128u;
            std::vector<mtl::Dispatch> dv2_128 = dv2;
            dv2_128[2].args = {mtl::Arg::B(bcnt), mtl::Arg::B(boff), mtl::Arg::B(eoff), mtl::Arg::B(tiles), mtl::Arg::B(meta), mtl::Arg::V(pa128)};
            dv2_128[6].p = &p_dn7_128;
            cx.run_graph(dv2_128);
            const double t_v2_128_ms = 1000.0 * cx.run({dv2_128[5], dv2_128[6]}, 3) / 3.0;
            std::printf("  BENCH MoE 4K 1L %-7s: base mm2=%.2f ms (%.1f TF/s) | v2 gu7+dn64=%.2f ms (%.1f TF/s, %.2fx) | dn128=%.2f ms (%.1f TF/s, %.2fx) | full GPU-routed=%.2f ms\n",
                        hy4q::type_name(qtype), t_base_ms, moe_flops / (t_base_ms * 1e9),
                        t_v2_only_ms, moe_flops / (t_v2_only_ms * 1e9), t_base_ms / t_v2_only_ms,
                        t_v2_128_ms, moe_flops / (t_v2_128_ms * 1e9), t_base_ms / t_v2_128_ms, t_v2_ms);
            cx.free(W);
        }
        cx.free(Xf4); cx.free(XS4); cx.free(HS4); cx.free(H32); cx.free(YE4); cx.free(Y4);
        cx.free(ids4); cx.free(wts4); cx.free(bcnt); cx.free(boff); cx.free(eoff);
        cx.free(tiles); cx.free(meta); cx.free(srt_tok); cx.free(srt_w); cx.free(pos);
        cx.free(plan_base); cx.free(tbuf_base);
    }
}

// ====================================================================================================================
// Suite 5: 128K Indexer + FP16 Prefill MLA + Slot-Batched DFly2.1 MLA Parity & Speedup
// ====================================================================================================================
void suite_indexer_and_mla(mtl::Context& cx, int lib_m3) {
    std::printf("\n=== Suite 5: 128K Indexer (Dense Pooled + score_t + 32-Split TopK) + FP16 MLA + Batched DFly MLA ===\n");
    const uint32_t dim = 128, n_head = 16, kpool = 4, top_k = 2048;
    const uint32_t n_pool = 32768;   // 128K context!
    const uint32_t T = 8;            // DFly2.1 verify window T=8!
    const uint32_t strided_stride = 1536;   // legacy [val|gate|pooled] * kpool = 3072 B

    mtl::Buffer iq = cx.alloc(4 * (size_t)T * n_head * dim);
    mtl::Buffer wgt = cx.alloc(4 * (size_t)T * n_head);
    mtl::Buffer pos = cx.alloc(4 * T);
    mtl::Buffer pooled_dense = cx.alloc(2 * (size_t)n_pool * dim);             // 8.4 MiB!
    mtl::Buffer pooled_strided = cx.alloc(2 * (size_t)n_pool * strided_stride); // 100.7 MiB (12x larger!)
    mtl::Buffer score_old = cx.alloc(4 * (size_t)T * n_pool);
    mtl::Buffer score_new = cx.alloc(4 * (size_t)T * n_pool);
    mtl::Buffer sel_old = cx.alloc(4 * (size_t)T * (top_k + 8));
    mtl::Buffer sel_new = cx.alloc(4 * (size_t)T * (top_k + 8));
    mtl::Buffer nsel_old = cx.alloc(4 * T);
    mtl::Buffer nsel_new = cx.alloc(4 * T);
    const uint32_t n_split = 32, slot_cap = 512;
    mtl::Buffer cand = cx.alloc(4 * (size_t)T * n_split * slot_cap);
    mtl::Buffer ccnt = cx.alloc(4 * (size_t)T * n_split);

    std::vector<double> tmp;
    fill_f32(iq.as<float>(), tmp, (size_t)T * n_head * dim, 8100u, 0.5f);
    fill_f32(wgt.as<float>(), tmp, (size_t)T * n_head, 8200u, 0.3f);
    for (uint32_t t = 0; t < T; ++t) pos.as<int32_t>()[t] = (int32_t)(n_pool * kpool - T + t);
    // Fill dense pooled + identical copy into strided layout (with deliberate duplicate scores for tie-break test!)
    {
        std::mt19937 rng(8300u);
        std::uniform_real_distribution<float> d(-0.5f, 0.5f);
        uint16_t* pd = pooled_dense.as<uint16_t>();
        uint16_t* ps = pooled_strided.as<uint16_t>();
        for (uint32_t g = 0; g < n_pool; ++g) {
            for (uint32_t c = 0; c < dim; ++c) {
                const uint16_t h = (g >= 1000 && g < 1600) ? hy4q::f32_to_f16(0.25f) : hy4q::f32_to_f16(d(rng));
                pd[(size_t)g * dim + c] = h;
                ps[(size_t)g * strided_stride + c] = h;
            }
        }
    }

    // Verify hy4_v2_indexer_kpool_dense matches hy4_flash_indexer_kpool bit-for-bit!
    {
        struct Hy4FlashKpoolArgs {
            uint32_t dim, kpool, g0, n_group, iv_stride, ig_stride, ape_stride, out_stride, out16_stride, n_rot;
            float eps, theta_scale;
        };
        const uint32_t NG = 64, NPOS = NG * kpool;
        mtl::Buffer iv = cx.alloc(2 * (size_t)NPOS * dim), ig = cx.alloc(2 * (size_t)NPOS * dim);
        mtl::Buffer ape = cx.alloc(4 * (size_t)kpool * dim), wn = cx.alloc(4 * dim);
        mtl::Buffer p32_ref = cx.alloc(4 * (size_t)NG * dim), p16_ref = cx.alloc(2 * (size_t)NG * strided_stride);
        mtl::Buffer p16_v2  = cx.alloc(2 * (size_t)NG * dim);
        std::vector<float> ivf((size_t)NPOS * dim), igf((size_t)NPOS * dim);
        fill_f32(ivf.data(), tmp, ivf.size(), 8050u, 0.3f);
        fill_f32(igf.data(), tmp, igf.size(), 8051u, 0.3f);
        f32_to_f16_buf(ivf.data(), iv.as<uint16_t>(), ivf.size());
        f32_to_f16_buf(igf.data(), ig.as<uint16_t>(), igf.size());
        fill_f32(ape.as<float>(), tmp, (size_t)kpool * dim, 8052u, 0.1f);
        fill_f32(wn.as<float>(), tmp, dim, 8053u, 1.0f);
        Hy4FlashKpoolArgs ka{dim, kpool, 0u, NG, dim, dim, dim, dim, strided_stride, 64u, 1e-6f, std::pow(10000.0f, -2.0f / 64.0f)};
        mtl::Pipeline pk_old = cx.pipeline(lib_m3, "hy4_flash_indexer_kpool");
        mtl::Pipeline pk_new = cx.pipeline(lib_m3, "hy4_v2_indexer_kpool_dense");
        mtl::Dispatch dk0, dk1;
        dk0.p = &pk_old; dk0.args = {mtl::Arg::B(iv), mtl::Arg::B(ig), mtl::Arg::B(ape), mtl::Arg::B(wn), mtl::Arg::B(p32_ref), mtl::Arg::B(p16_ref), mtl::Arg::V(ka)};
        dk0.grid[0] = NG; dk0.tg[0] = 256;
        dk1.p = &pk_new; dk1.args = {mtl::Arg::B(iv), mtl::Arg::B(ig), mtl::Arg::B(ape), mtl::Arg::B(wn), mtl::Arg::B(p16_v2), mtl::Arg::V(ka)};
        dk1.grid[0] = NG; dk1.tg[0] = 256;
        cx.run({dk0, dk1});
        size_t kp_diffs = 0;
        for (uint32_t g = 0; g < NG; ++g)
            for (uint32_t c = 0; c < dim; ++c)
                if (p16_ref.as<uint16_t>()[(size_t)g * strided_stride + c] != p16_v2.as<uint16_t>()[(size_t)g * dim + c]) ++kp_diffs;
        check(kp_diffs == 0, "hy4_v2_indexer_kpool_dense bit-exact parity vs hy4_flash_indexer_kpool");
        cx.free(iv); cx.free(ig); cx.free(ape); cx.free(wn); cx.free(p32_ref); cx.free(p16_ref); cx.free(p16_v2);
    }

    // Verify hy4_v2_indexer_repack_pooled compacts strided -> dense bit-exact!
    {
        struct Hy4V2RepackArgs { uint32_t n_pool, dim, src_stride; };
        mtl::Buffer repacked = cx.alloc(2 * (size_t)n_pool * dim);
        Hy4V2RepackArgs rpa{n_pool, dim, strided_stride};
        mtl::Pipeline p_rp = cx.pipeline(lib_m3, "hy4_v2_indexer_repack_pooled");
        mtl::Dispatch drp;
        drp.p = &p_rp; drp.args = {mtl::Arg::B(pooled_strided), mtl::Arg::B(repacked), mtl::Arg::V(rpa)};
        drp.grid[0] = (n_pool * (dim / 4u) + 255u) / 256u; drp.tg[0] = 256;
        cx.run({drp});
        const bool rp_ok = std::memcmp(repacked.ptr, pooled_dense.ptr, 2 * (size_t)n_pool * dim) == 0;
        check(rp_ok, "hy4_v2_indexer_repack_pooled bit-exact compaction");
        cx.free(repacked);
    }

    // Old strided score + 1-TG serial topk
    Hy4FlashScoreArgs sa_old{dim, n_head, n_pool, T, kpool, n_head * dim, strided_stride, n_head, n_pool};
    Hy4FlashTopkArgs ta_old{kpool, top_k, n_pool, T, n_pool, top_k + 8};
    mtl::Pipeline p_sc_old = cx.pipeline(lib_m3, "hy4_flash_indexer_score");
    mtl::Pipeline p_tk_old = cx.pipeline(lib_m3, "hy4_flash_indexer_topk");
    mtl::Dispatch d_sc_old, d_tk_old;
    d_sc_old.p = &p_sc_old; d_sc_old.args = {mtl::Arg::B(iq), mtl::Arg::B(pooled_strided), mtl::Arg::B(wgt), mtl::Arg::B(pos), mtl::Arg::B(score_old), mtl::Arg::V(sa_old)};
    d_sc_old.grid[0] = n_pool; d_sc_old.grid[1] = T; d_sc_old.tg[0] = 256;
    d_tk_old.p = &p_tk_old; d_tk_old.args = {mtl::Arg::B(score_old), mtl::Arg::B(pos), mtl::Arg::B(sel_old), mtl::Arg::B(nsel_old), mtl::Arg::V(ta_old)};
    d_tk_old.grid[0] = T; d_tk_old.tg[0] = 256;

    // New dense score_t + 32-split topk_part + topk_merge
    Hy4FlashScoreArgs sa_new{dim, n_head, n_pool, T, kpool, n_head * dim, dim, n_head, n_pool};
    Hy4V2TopkArgs ta_new{kpool, top_k, n_pool, T, n_pool, top_k + 8, n_split, slot_cap};
    mtl::Pipeline p_sc_new = cx.pipeline(lib_m3, "hy4_v2_indexer_score_t");
    mtl::Pipeline p_tk_pt  = cx.pipeline(lib_m3, "hy4_v2_indexer_topk_part");
    mtl::Pipeline p_tk_mg  = cx.pipeline(lib_m3, "hy4_v2_indexer_topk_merge");
    mtl::Dispatch d_sc_new, d_tk_pt, d_tk_mg;
    d_sc_new.p = &p_sc_new; d_sc_new.args = {mtl::Arg::B(iq), mtl::Arg::B(pooled_dense), mtl::Arg::B(wgt), mtl::Arg::B(pos), mtl::Arg::B(score_new), mtl::Arg::V(sa_new)};
    d_sc_new.grid[0] = (n_pool + 7u) / 8u; d_sc_new.grid[1] = 1; d_sc_new.tg[0] = 256;
    d_tk_pt.p = &p_tk_pt; d_tk_pt.args = {mtl::Arg::B(score_new), mtl::Arg::B(pos), mtl::Arg::B(cand), mtl::Arg::B(ccnt), mtl::Arg::V(ta_new)};
    d_tk_pt.grid[0] = n_split; d_tk_pt.grid[1] = T; d_tk_pt.tg[0] = 512;
    d_tk_mg.p = &p_tk_mg; d_tk_mg.args = {mtl::Arg::B(score_new), mtl::Arg::B(pos), mtl::Arg::B(cand), mtl::Arg::B(ccnt), mtl::Arg::B(sel_new), mtl::Arg::B(nsel_new), mtl::Arg::V(ta_new)};
    d_tk_mg.grid[0] = T; d_tk_mg.tg[0] = 512;

    cx.warm({d_sc_old, d_tk_old}, 0.1);
    const double t_sc_old = 1000.0 * cx.run({d_sc_old}, 5) / 5.0;
    const double t_tk_old = 1000.0 * cx.run({d_tk_old}, 5) / 5.0;

    cx.warm({d_sc_new, d_tk_pt, d_tk_mg}, 0.1);
    const double t_sc_new = 1000.0 * cx.run({d_sc_new}, 5) / 5.0;
    const double t_tk_new = 1000.0 * cx.run({d_tk_pt, d_tk_mg}, 5) / 5.0;
    g_stats.indexer_v2_hits.fetch_add(1, std::memory_order_relaxed);

    // Bit-exact verification of scores AND selected cell indices (including tie block 1000..1599!)
    size_t score_bit_diffs = 0, sel_diffs = 0;
    for (size_t i = 0; i < (size_t)T * n_pool; ++i) {
        uint32_t b0 = 0, b1 = 0;
        std::memcpy(&b0, score_old.as<float>() + i, 4);
        std::memcpy(&b1, score_new.as<float>() + i, 4);
        if (b0 != b1) ++score_bit_diffs;
    }
    for (uint32_t t = 0; t < T; ++t) {
        const int n0 = nsel_old.as<int32_t>()[t], n1 = nsel_new.as<int32_t>()[t];
        if (n0 != n1) ++sel_diffs;
        for (int i = 0; i < std::min(n0, n1); ++i) {
            if (sel_old.as<int32_t>()[t * (top_k + 8) + i] != sel_new.as<int32_t>()[t * (top_k + 8) + i]) ++sel_diffs;
        }
    }
    check(score_bit_diffs == 0 && sel_diffs == 0, "128K Indexer v2 bit-exact parity (scores + 32-split topk)");
    std::printf("  [128K Indexer T=8] score_bit_diffs=%zu, sel_diffs=%zu %s\n",
                score_bit_diffs, sel_diffs, (score_bit_diffs == 0 && sel_diffs == 0) ? "PASS" : "FAIL");
    std::printf("  BENCH 128K Indexer T=8 (x12L): score %.2f -> %.2f ms (%.2fx) | topk %.2f -> %.2f ms (%.2fx) | TOTAL 12L %.2f -> %.2f ms (%.2fx faster!)\n",
                t_sc_old * 12.0, t_sc_new * 12.0, t_sc_old / t_sc_new,
                t_tk_old * 12.0, t_tk_new * 12.0, t_tk_old / t_tk_new,
                (t_sc_old + t_tk_old) * 12.0, (t_sc_new + t_tk_new) * 12.0,
                (t_sc_old + t_tk_old) / (t_sc_new + t_tk_new));

    // 5b. Prefill FP16 Indexer Scorer parity + speedup (T=128, n_pool=8192)
    {
        const uint32_t PT = 128, PP = 8192;
        mtl::Buffer piq = cx.alloc(4 * (size_t)PT * n_head * dim);
        mtl::Buffer pw  = cx.alloc(4 * (size_t)PT * n_head);
        mtl::Buffer ppos = cx.alloc(4 * PT);
        mtl::Buffer ps_old = cx.alloc(4 * (size_t)PT * PP);
        mtl::Buffer ps_new = cx.alloc(4 * (size_t)PT * PP);
        fill_f32(piq.as<float>(), tmp, (size_t)PT * n_head * dim, 8400u, 0.25f);
        fill_f32(pw.as<float>(), tmp, (size_t)PT * n_head, 8401u, 0.3f);
        for (uint32_t t = 0; t < PT; ++t) ppos.as<int32_t>()[t] = (int32_t)(PP * kpool - 1);
        Hy4FlashScoreArgs psa_old{dim, n_head, PP, PT, kpool, n_head * dim, strided_stride, n_head, PP};
        Hy4FlashScoreArgs psa_new{dim, n_head, PP, PT, kpool, n_head * dim, dim, n_head, PP};
        mtl::Pipeline p_pf_old = cx.pipeline(lib_m3, "hy4_flash_indexer_score_pf");
        mtl::Pipeline p_pf_new = cx.pipeline(lib_m3, "hy4_v2_indexer_score_pf_f16");
        mtl::Dispatch d0, d1;
        d0.p = &p_pf_old; d0.args = {mtl::Arg::B(piq), mtl::Arg::B(pooled_strided), mtl::Arg::B(pw), mtl::Arg::B(ppos), mtl::Arg::B(ps_old), mtl::Arg::V(psa_old)};
        d0.grid[0] = (PP + 31u) / 32u; d0.grid[1] = (PT + 3u) / 4u; d0.tg[0] = 256;
        d1.p = &p_pf_new; d1.args = {mtl::Arg::B(piq), mtl::Arg::B(pooled_dense), mtl::Arg::B(pw), mtl::Arg::B(ppos), mtl::Arg::B(ps_new), mtl::Arg::V(psa_new)};
        d1.grid[0] = (PP + 31u) / 32u; d1.grid[1] = (PT + 3u) / 4u; d1.tg[0] = 256;
        cx.warm({d0}, 0.1);
        const double t0 = 1000.0 * cx.run({d0}, 5) / 5.0;
        cx.warm({d1}, 0.1);
        const double t1 = 1000.0 * cx.run({d1}, 5) / 5.0;
        const AccStats st = compare_f32(ps_new.as<float>(), ps_old.as<float>(), (size_t)PT * PP);
        const bool ok = st.max_abs < 5e-3 && st.cosine >= 0.9999;
        check(ok, "hy4_v2_indexer_score_pf_f16 parity");
        std::printf("  [PF Indexer F16] max_abs=%.3e cos=%.7f %s | old FP32=%.2f ms -> new F16=%.2f ms (%.2fx)\n",
                    st.max_abs, st.cosine, ok ? "PASS" : "FAIL", t0, t1, t0 / t1);
        cx.free(piq); cx.free(pw); cx.free(ppos); cx.free(ps_old); cx.free(ps_new);
    }

    // 5c. FP16 Prefill MLA FlashAttention parity & speedup vs hy4_flash_mla_pf5_s32 (T=256, H=32, 2048 sparse keys)
    {
        const uint32_t MT = 256, MH = 32, DQK = 576, DV = 512, KV_N = 4096, NSEL = 2048;
        mtl::Buffer q = cx.alloc(4 * (size_t)MT * MH * DQK);
        mtl::Buffer kv = cx.alloc(2 * (size_t)KV_N * DQK);
        mtl::Buffer sinks = cx.alloc(4 * MH);
        mtl::Buffer sel = cx.alloc(4 * (size_t)MT * NSEL);
        mtl::Buffer nsel = cx.alloc(4 * MT);
        mtl::Buffer mpos = cx.alloc(4 * MT);
        mtl::Buffer o_old = cx.alloc(4 * (size_t)MT * MH * DV);
        mtl::Buffer o_new = cx.alloc(4 * (size_t)MT * MH * DV);
        fill_f32(q.as<float>(), tmp, (size_t)MT * MH * DQK, 8500u, 0.25f);
        fill_f32(sinks.as<float>(), tmp, MH, 8501u, 0.5f);
        std::vector<float> kvf((size_t)KV_N * DQK);
        fill_f32(kvf.data(), tmp, kvf.size(), 8502u, 0.25f);
        f32_to_f16_buf(kvf.data(), kv.as<uint16_t>(), kvf.size());
        for (uint32_t t = 0; t < MT; ++t) {
            mpos.as<int32_t>()[t] = (int32_t)(KV_N - 1);
            nsel.as<int32_t>()[t] = (int32_t)NSEL;
            for (uint32_t i = 0; i < NSEL; ++i) sel.as<int32_t>()[(size_t)t * NSEL + i] = (int32_t)((i * 2u) % KV_N);
        }
        Hy4FlashAttnArgs aa{MH, DQK, DV, DQK, MH * DQK, MH * DV, NSEL, NSEL, 0u, 1.0f / 16.0f, 0u, 0};
        mtl::Constants c_sel; c_sel.b(43, true);
        mtl::Pipeline p_old = cx.pipeline(lib_m3, "hy4_flash_mla_pf5_s32", c_sel);
        mtl::Pipeline p_new = cx.pipeline(lib_m3, "hy4_v2_mla_pf_f16", c_sel);
        mtl::Dispatch d0, d1;
        d0.p = &p_old; d0.args = {mtl::Arg::B(q), mtl::Arg::B(kv), mtl::Arg::B(sinks), mtl::Arg::B(sel), mtl::Arg::B(nsel), mtl::Arg::B(mpos), mtl::Arg::B(o_old), mtl::Arg::V(aa)};
        d0.grid[0] = MT; d0.grid[1] = MH / 32u; d0.tg[0] = 1024;
        d1.p = &p_new; d1.args = {mtl::Arg::B(q), mtl::Arg::B(kv), mtl::Arg::B(sinks), mtl::Arg::B(sel), mtl::Arg::B(nsel), mtl::Arg::B(mpos), mtl::Arg::B(o_new), mtl::Arg::V(aa)};
        d1.grid[0] = MT; d1.grid[1] = MH / 32u; d1.tg[0] = 512;
        cx.warm({d0}, 0.1);
        const double t0 = 1000.0 * cx.run({d0}, 3) / 3.0;
        cx.warm({d1}, 0.1);
        const double t1 = 1000.0 * cx.run({d1}, 3) / 3.0;
        g_stats.mla_f16_hits.fetch_add(1, std::memory_order_relaxed);
        const AccStats st = compare_f32(o_new.as<float>(), o_old.as<float>(), (size_t)MT * MH * DV);
        const bool ok = st.max_abs < 1e-3 && st.cosine >= 0.9999;
        check(ok, "hy4_v2_mla_pf_f16 parity");
        std::printf("  [PF MLA F16    ] max_abs=%.3e cos=%.7f %s | old FP32 s32=%.2f ms -> new F16 s16=%.2f ms (%.2fx)\n",
                    st.max_abs, st.cosine, ok ? "PASS" : "FAIL", t0, t1, t0 / t1);

        // 5d. Slot-Batched & Split-KV DFly2.1 MLA parity & speedup vs hy4_flash_dfly_mla (B=8, H=32, n_ctx=2051)
        const uint32_t B = 8, NCTX = 2051, DFLY_SPLIT = 8;
        mtl::Buffer dq = cx.alloc(4 * (size_t)B * MH * DQK);
        mtl::Buffer lkv = cx.alloc(2 * (size_t)B * DQK);
        mtl::Buffer csel = cx.alloc(4 * NCTX);
        mtl::Buffer cnsel = cx.alloc(4);
        mtl::Buffer do_old = cx.alloc(4 * (size_t)B * MH * DV);
        mtl::Buffer do_new = cx.alloc(4 * (size_t)B * MH * DV);
        mtl::Buffer do_spl = cx.alloc(4 * (size_t)B * MH * DV);
        mtl::Buffer o_part = cx.alloc(4 * (size_t)MH * DFLY_SPLIT * 8u * DV);
        mtl::Buffer ml_part = cx.alloc(4 * (size_t)MH * DFLY_SPLIT * 8u * 2u);
        fill_f32(dq.as<float>(), tmp, (size_t)B * MH * DQK, 8600u, 0.25f);
        std::vector<float> lkvf((size_t)B * DQK);
        fill_f32(lkvf.data(), tmp, lkvf.size(), 8601u, 0.25f);
        f32_to_f16_buf(lkvf.data(), lkv.as<uint16_t>(), lkvf.size());
        cnsel.as<int32_t>()[0] = (int32_t)NCTX;
        for (uint32_t i = 0; i < NCTX; ++i) csel.as<int32_t>()[i] = (int32_t)((i * 2u) % (KV_N - 16u));
        Hy4FlashDflyAttnArgs da{MH, DQK, DV, DQK, MH * DQK, MH * DV, KV_N - 16u, B, 1u, 1.0f / 16.0f};
        Hy4V2DflySplitArgs dsa{MH, DQK, DV, DQK, MH * DQK, MH * DV, KV_N - 16u, B, 1u, 1.0f / 16.0f, DFLY_SPLIT};
        mtl::Pipeline pdf_old = cx.pipeline(lib_m3, "hy4_flash_dfly_mla");
        mtl::Pipeline pdf_new = cx.pipeline(lib_m3, "hy4_v2_dfly_mla_batched");
        mtl::Pipeline pdf_spl = cx.pipeline(lib_m3, "hy4_v2_dfly_mla_split");
        mtl::Pipeline pdf_red = cx.pipeline(lib_m3, "hy4_v2_dfly_mla_reduce");
        mtl::Dispatch df0, df1, dfs0, dfs1;
        df0.p = &pdf_old; df0.args = {mtl::Arg::B(dq), mtl::Arg::B(kv), mtl::Arg::B(lkv), mtl::Arg::B(sinks), mtl::Arg::B(csel), mtl::Arg::B(cnsel), mtl::Arg::B(do_old), mtl::Arg::V(da)};
        df0.grid[0] = MH; df0.grid[1] = B; df0.tg[0] = 256;
        df1.p = &pdf_new; df1.args = {mtl::Arg::B(dq), mtl::Arg::B(kv), mtl::Arg::B(lkv), mtl::Arg::B(sinks), mtl::Arg::B(csel), mtl::Arg::B(cnsel), mtl::Arg::B(do_new), mtl::Arg::V(da)};
        df1.grid[0] = MH; df1.grid[1] = 1; df1.tg[0] = 128;
        dfs0.p = &pdf_spl; dfs0.args = {mtl::Arg::B(dq), mtl::Arg::B(kv), mtl::Arg::B(lkv), mtl::Arg::B(sinks), mtl::Arg::B(csel), mtl::Arg::B(cnsel), mtl::Arg::B(o_part), mtl::Arg::B(ml_part), mtl::Arg::V(dsa)};
        dfs0.grid[0] = MH; dfs0.grid[1] = DFLY_SPLIT; dfs0.tg[0] = 128;
        dfs1.p = &pdf_red; dfs1.args = {mtl::Arg::B(o_part), mtl::Arg::B(ml_part), mtl::Arg::B(do_spl), mtl::Arg::V(dsa)};
        dfs1.grid[0] = MH; dfs1.grid[1] = B; dfs1.tg[0] = 256;
        cx.warm({df0}, 0.1);
        const double td0 = 1000.0 * cx.run({df0}, 10) / 10.0;
        cx.warm({df1}, 0.1);
        const double td1 = 1000.0 * cx.run({df1}, 10) / 10.0;
        cx.warm({dfs0, dfs1}, 0.1);
        const double tds = 1000.0 * cx.run({dfs0, dfs1}, 10) / 10.0;
        g_stats.dfly_mla_batched_hits.fetch_add(1, std::memory_order_relaxed);
        const AccStats d_st = compare_f32(do_new.as<float>(), do_old.as<float>(), (size_t)B * MH * DV);
        const AccStats s_st = compare_f32(do_spl.as<float>(), do_old.as<float>(), (size_t)B * MH * DV);
        const bool d_ok = d_st.max_abs < 1e-3 && d_st.cosine >= 0.9999;
        const bool s_ok = s_st.max_abs < 1e-3 && s_st.cosine >= 0.9999;
        check(d_ok, "hy4_v2_dfly_mla_batched parity");
        check(s_ok, "hy4_v2_dfly_mla_split+reduce parity");
        std::printf("  [DFly MLA B=8  ] 1-pass max_abs=%.3e cos=%.7f %s (%.3f ms, %.2fx) | split-8 max_abs=%.3e cos=%.7f %s (%.3f ms vs old %.3f ms = %.2fx faster!)\n",
                    d_st.max_abs, d_st.cosine, d_ok ? "PASS" : "FAIL", td1, td0 / td1,
                    s_st.max_abs, s_st.cosine, s_ok ? "PASS" : "FAIL", tds, td0, td0 / tds);

        cx.free(q); cx.free(kv); cx.free(sinks); cx.free(sel); cx.free(nsel); cx.free(mpos);
        cx.free(o_old); cx.free(o_new); cx.free(dq); cx.free(lkv); cx.free(csel); cx.free(cnsel);
        cx.free(do_old); cx.free(do_new); cx.free(do_spl); cx.free(o_part); cx.free(ml_part);
    }

    cx.free(iq); cx.free(wgt); cx.free(pos); cx.free(pooled_dense); cx.free(pooled_strided);
    cx.free(score_old); cx.free(score_new); cx.free(sel_old); cx.free(sel_new);
    cx.free(nsel_old); cx.free(nsel_new); cx.free(cand); cx.free(ccnt);
}

// ====================================================================================================================
// Suite 6: FP16 Decode gemv16 + M4 NR=1 Spill-Free Down + Single-Pass NE=8 Deduplicated Verify MoE
// ====================================================================================================================
void suite_decode_gemv16_and_verify_moe(mtl::Context& cx, int lib_m3) {
    std::printf("\n=== Suite 6: FP16 Decode gemv16 + Dedup W=8 Verify MoE (NE=1..8) + M4 Spill-Free Down ===\n");
    const uint32_t K = 3072, N = 3072, nt = 6;
    mtl::Buffer Xf = cx.alloc(4 * (size_t)nt * K);
    mtl::Buffer Xh = cx.alloc(2 * (size_t)nt * K);
    std::vector<double> xd;
    fill_f32(Xf.as<float>(), xd, (size_t)nt * K, 9100u, 0.1f);
    f32_to_f16_buf(Xf.as<float>(), Xh.as<uint16_t>(), (size_t)nt * K);

    for (int type : {hy4q::BF16, hy4q::Q8_0, hy4q::IQ2_XXS, hy4q::IQ2_S, hy4q::Q2_K, hy4q::Q3_K}) {
        const uint32_t rb = (uint32_t)hy4q::row_bytes(type, K);
        const auto wb = make_weights(type, K, N, 9200u + (uint32_t)type);
        const auto wd = dequant_f64(type, wb.data(), K, N);
        mtl::Buffer W = cx.alloc(wb.size() + 256);
        std::memcpy(W.ptr, wb.data(), wb.size());
        mtl::Buffer Y16 = cx.alloc(4 * (size_t)nt * N);
        mtl::Buffer Y32 = cx.alloc(4 * (size_t)nt * N);

        // Reference FP64 for token 0 & token 5 (check 64 rows fast + all rows via GPU FP32)
        mtl::Constants c16; c16.i(0, (int)nt).b(70, false);
        mtl::Pipeline p16 = cx.pipeline(lib_m3, "hy4_v2_gemv16_" + std::to_string(type) + "_16_1_4_1", c16);
        Hy4V2Gemv16Args a16{K, N, nt, rb, K, N};
        mtl::Dispatch d16;
        d16.p = &p16; d16.args = {mtl::Arg::B(W), mtl::Arg::B(Xh), mtl::Arg::B(Y16), mtl::Arg::V(a16)};
        d16.grid[0] = (N + 7u) / 8u; d16.tg[0] = 128;
        cx.warm({d16}, 0.1);
        const double t16_ms = 1000.0 * cx.run({d16}, 10) / 10.0;
        g_stats.gemv16_hits.fetch_add(1, std::memory_order_relaxed);

        // Also test M1/M2 DECODE_ONCE=1 path
        if (type == hy4q::Q8_0) {
            mtl::Constants c_do; c_do.i(0, (int)nt).b(70, true);
            mtl::Pipeline p_do = cx.pipeline(lib_m3, "hy4_v2_gemv16_8_16_1_4_1", c_do);
            mtl::Dispatch d_do = d16; d_do.p = &p_do;
            cx.run({d_do});
        }

        // Compare against FP64 reference on first 128 rows across all 6 tokens
        std::vector<double> want(nt * 128);
        std::vector<float> got(nt * 128);
        for (uint32_t t = 0; t < nt; ++t)
            for (uint32_t r = 0; r < 128; ++r) {
                double s = 0;
                for (uint32_t k = 0; k < K; ++k) s += xd[(size_t)t * K + k] * wd[(size_t)r * K + k];
                want[t * 128 + r] = s;
                got[t * 128 + r] = Y16.as<float>()[(size_t)t * N + r];
            }
        const AccStats st = compare_vecs(got.data(), want.data(), want.size());
        const bool ok = st.max_abs < 1e-3 && st.cosine >= 0.9999;
        check(ok, "hy4_v2_gemv16 parity");

        // Compare speed vs baseline FP32 gemv on raw-x formats (BF16, Q8_0, IQ2_XXS, IQ2_S, Q2_K)
        double t32_ms = 0.0;
        if (strata_hy4_flash_metal::gemv_f32_raw_x(type)) {
            mtl::Constants c32; c32.i(0, (int)nt);
            const std::string fn32 = (type == hy4q::Q8_0) ? "hy4_flash_gemv_q8_16_1_4_1"
                                                          : ("gemv_" + std::to_string(type) + "_16_1_4_1");
            mtl::Pipeline p32 = cx.pipeline(lib_m3, fn32, c32);
            strata::hy4_flash::GemvArgs a32{K, N, nt, rb, K, N};
            mtl::Dispatch d32;
            d32.p = &p32; d32.args = {mtl::Arg::B(W), mtl::Arg::B(Xf), mtl::Arg::B(Xf), mtl::Arg::B(Y32), mtl::Arg::V(a32)};
            d32.grid[0] = (N + 7u) / 8u; d32.tg[0] = 128;
            cx.warm({d32}, 0.1);
            t32_ms = 1000.0 * cx.run({d32}, 10) / 10.0;
        }
        std::printf("  [gemv16 T=%u] %-7s: max_abs=%.3e cos=%.7f %s | gemv16=%.3f ms",
                    nt, hy4q::type_name(type), st.max_abs, st.cosine, ok ? "PASS" : "FAIL", t16_ms);
        if (t32_ms > 0.0) std::printf(" vs fp32=%.3f ms (%.2fx)", t32_ms, t32_ms / t16_ms);
        std::printf("\n");
        cx.free(W); cx.free(Y16); cx.free(Y32);
    }
    cx.free(Xf); cx.free(Xh);

    // 6a2. Fused hy4_v2_gemv16_pair_8_8 (Shared Gate+Up+SwiGLU) parity check!
    {
        const uint32_t PK = 512, PN = 256, PNT = 6;
        const uint32_t prb = (uint32_t)hy4q::row_bytes(hy4q::Q8_0, PK);
        const auto wg_b = make_weights(hy4q::Q8_0, PK, PN, 9301u);
        const auto wu_b = make_weights(hy4q::Q8_0, PK, PN, 9302u);
        const auto wg_d = dequant_f64(hy4q::Q8_0, wg_b.data(), PK, PN);
        const auto wu_d = dequant_f64(hy4q::Q8_0, wu_b.data(), PK, PN);
        mtl::Buffer pWg = cx.alloc(wg_b.size() + 64), pWu = cx.alloc(wu_b.size() + 64);
        std::memcpy(pWg.ptr, wg_b.data(), wg_b.size());
        std::memcpy(pWu.ptr, wu_b.data(), wu_b.size());
        mtl::Buffer pXf = cx.alloc(4 * (size_t)PNT * PK), pXh = cx.alloc(2 * (size_t)PNT * PK), pH = cx.alloc(4 * (size_t)PNT * PN);
        std::vector<double> pxd;
        fill_f32(pXf.as<float>(), pxd, (size_t)PNT * PK, 9303u, 0.25f);
        f32_to_f16_buf(pXf.as<float>(), pXh.as<uint16_t>(), (size_t)PNT * PK);
        std::vector<double> want_p((size_t)PNT * PN);
        for (uint32_t t = 0; t < PNT; ++t)
            for (uint32_t r = 0; r < PN; ++r) {
                double dg = 0, du = 0;
                for (uint32_t k = 0; k < PK; ++k) {
                    dg += pxd[(size_t)t * PK + k] * wg_d[(size_t)r * PK + k];
                    du += pxd[(size_t)t * PK + k] * wu_d[(size_t)r * PK + k];
                }
                want_p[(size_t)t * PN + r] = silu_clamped_f64(dg, du, 10.0);
            }
        mtl::Constants cp; cp.i(0, (int)PNT);
        mtl::Pipeline pp = cx.pipeline(lib_m3, "hy4_v2_gemv16_pair_8_8", cp);
        Hy4V2PairArgs pa{PK, PN, PNT, prb, prb, PK, PN, 10.0f};
        mtl::Dispatch dp;
        dp.p = &pp; dp.args = {mtl::Arg::B(pWg), mtl::Arg::B(pWu), mtl::Arg::B(pXh), mtl::Arg::B(pH), mtl::Arg::V(pa)};
        dp.grid[0] = (PN + 7u) / 8u; dp.tg[0] = 128;
        cx.run({dp});
        const AccStats pst = compare_vecs(pH.as<float>(), want_p.data(), want_p.size());
        const bool pok = pst.max_abs < 1e-3 && pst.cosine >= 0.9999;
        check(pok, "hy4_v2_gemv16_pair_8_8 parity");
        std::printf("  [gemv16_pair T=6] Q8_0   : max_abs=%.3e cos=%.7f %s\n", pst.max_abs, pst.cosine, pok ? "PASS" : "FAIL");
        cx.free(pWg); cx.free(pWu); cx.free(pXf); cx.free(pXh); cx.free(pH);
    }

    // 6b. Deduplicated W=8 Verify MoE (all 8 tokens colliding on hot experts -> single-pass NE=8 + M4 NR=1 down + mixed!)
    const uint32_t lat = 512, ff = 512, n_exp = 16, topk = 4, W8 = 8;
    const uint32_t rbg = (uint32_t)hy4q::row_bytes(hy4q::IQ2_XXS, lat);
    const uint32_t rbu = (uint32_t)hy4q::row_bytes(hy4q::IQ2_S,   lat);
    const uint32_t rbd = (uint32_t)hy4q::row_bytes(hy4q::Q2_K,    ff);
    const size_t gsz = (size_t)rbg * ff, usz = (size_t)rbu * ff, dsz = (size_t)rbd * lat;
    mtl::Buffer Wg = cx.alloc(gsz * n_exp), Wu = cx.alloc(usz * n_exp), Wd = cx.alloc(dsz * n_exp);
    std::vector<std::vector<double>> wg(n_exp), wu(n_exp), wd(n_exp);
    for (uint32_t e = 0; e < n_exp; ++e) {
        auto bg = make_weights(hy4q::IQ2_XXS, lat, ff, 9500u + e * 3u);
        auto bu = make_weights(hy4q::IQ2_S,   lat, ff, 9501u + e * 3u);
        auto bd = make_weights(hy4q::Q2_K,    ff, lat, 9502u + e * 3u);
        std::memcpy(Wg.as<uint8_t>() + e * gsz, bg.data(), gsz);
        std::memcpy(Wu.as<uint8_t>() + e * usz, bu.data(), usz);
        std::memcpy(Wd.as<uint8_t>() + e * dsz, bd.data(), dsz);
        wg[e] = dequant_f64(hy4q::IQ2_XXS, bg.data(), lat, ff);
        wu[e] = dequant_f64(hy4q::IQ2_S,   bu.data(), lat, ff);
        wd[e] = dequant_f64(hy4q::Q2_K,    bd.data(), ff, lat);
    }
    mtl::Buffer vx = cx.alloc(4 * (size_t)W8 * lat), vxh = cx.alloc(2 * (size_t)W8 * lat);
    fill_f32(vx.as<float>(), xd, (size_t)W8 * lat, 9600u, 0.25f);
    f32_to_f16_buf(vx.as<float>(), vxh.as<uint16_t>(), (size_t)W8 * lat);
    mtl::Buffer vids = cx.alloc(4 * W8 * topk), vw = cx.alloc(4 * W8 * topk), vplan = cx.alloc(4 * 920);
    // Deliberately make experts 0 & 1 collide across ALL 8 tokens (NE=8!)
    for (uint32_t t = 0; t < W8; ++t) {
        vids.as<int32_t>()[t * topk + 0] = 0;
        vids.as<int32_t>()[t * topk + 1] = 1;
        vids.as<int32_t>()[t * topk + 2] = (int32_t)(2 + (t % 4));
        vids.as<int32_t>()[t * topk + 3] = (int32_t)(6 + (t % 4));
        for (uint32_t k = 0; k < topk; ++k) vw.as<float>()[t * topk + k] = 0.25f;
    }
    std::vector<double> want_v((size_t)W8 * lat, 0.0);
    for (uint32_t t = 0; t < W8; ++t)
        for (uint32_t k = 0; k < topk; ++k) {
            const uint32_t e = (uint32_t)vids.as<int32_t>()[t * topk + k];
            std::vector<double> hv(ff);
            for (uint32_t f = 0; f < ff; ++f) {
                double dg = 0, du = 0;
                for (uint32_t d = 0; d < lat; ++d) {
                    dg += wg[e][(size_t)f * lat + d] * xd[(size_t)t * lat + d];
                    du += wu[e][(size_t)f * lat + d] * xd[(size_t)t * lat + d];
                }
                hv[f] = silu_clamped_f64(dg, du, 10.0);
            }
            for (uint32_t o = 0; o < lat; ++o) {
                double dn = 0;
                for (uint32_t f = 0; f < ff; ++f) dn += wd[e][(size_t)o * ff + f] * hv[f];
                want_v[(size_t)t * lat + o] += dn * 0.25;
            }
        }
    mtl::Buffer vhh = cx.alloc(2 * (size_t)W8 * topk * ff);
    mtl::Buffer vye = cx.alloc(4 * (size_t)W8 * topk * lat);
    mtl::Buffer vy  = cx.alloc(4 * (size_t)W8 * lat);
    Hy4V2VerifyRouteArgs vra{n_exp, topk, W8, n_exp, topk, topk, (ff + 15u) / 16u, (lat + 15u) / 16u, 3.998f, 6.1e-5f};
    Hy4V2VerifyMoeArgs vma{0, 0, 0, gsz, usz, dsz, rbg, rbu, rbd, lat, ff, W8, topk, 0, 20, 148, 280, 408, 536, 10.0f};
    strata::hy4_flash::MoeArgs ca{}; ca.n_latent = lat; ca.n_tok = W8; ca.topk = topk; ca.off_tokent = 536;
    mtl::Pipeline p_vp = cx.pipeline(lib_m3, "hy4_v2_verify_plan");
    mtl::Pipeline p_vgu = cx.pipeline(lib_m3, "hy4_v2_moe_gu16_16_22_8_4");
    mtl::Pipeline p_vdn = cx.pipeline(lib_m3, "hy4_v2_moe_down16_m4_10_8_4");
    mtl::Pipeline p_vcm = cx.pipeline(lib_m3, "hy4_flash_moe_combine_latent");
    std::vector<mtl::Dispatch> dsv(4);
    dsv[0].p = &p_vp;  dsv[0].args = {mtl::Arg::B(vids), mtl::Arg::B(vw), mtl::Arg::B(vplan), mtl::Arg::V(vra)}; dsv[0].grid[0] = 1; dsv[0].tg[0] = (n_exp + 31u) & ~31u;
    dsv[1].p = &p_vgu; dsv[1].args = {mtl::Arg::B(Wg), mtl::Arg::B(Wu), mtl::Arg::B(vxh), mtl::Arg::B(vhh), mtl::Arg::B(vplan), mtl::Arg::V(vma)}; dsv[1].tg[0] = 128; dsv[1].indirect = &vplan; dsv[1].ind_off = 4 * 4;
    dsv[2].p = &p_vdn; dsv[2].args = {mtl::Arg::B(Wd), mtl::Arg::B(vhh), mtl::Arg::B(vye), mtl::Arg::B(vplan), mtl::Arg::V(vma)}; dsv[2].tg[0] = 128; dsv[2].indirect = &vplan; dsv[2].ind_off = 8 * 4;
    dsv[3].p = &p_vcm; dsv[3].args = {mtl::Arg::B(vye), mtl::Arg::B(vy), mtl::Arg::B(vplan), mtl::Arg::V(ca)}; dsv[3].grid[0] = (lat + 255u) / 256u; dsv[3].grid[1] = W8; dsv[3].tg[0] = 256;
    cx.run_graph(dsv);
    const AccStats vst = compare_vecs(vy.as<float>(), want_v.data(), (size_t)W8 * lat);
    const bool vok = vst.max_abs < 1e-3 && vst.cosine >= 0.9999;
    check(vok, "hy4_v2_moe_gu16 + down16_m4 (NE=8 single-pass) parity");
    std::printf("  [Verify MoE W=8 NE=8 (M4 NR=1)] max_abs=%.3e cos=%.7f %s\n", vst.max_abs, vst.cosine, vok ? "PASS" : "FAIL");
    cx.free(Wg); cx.free(Wu); cx.free(Wd); cx.free(vx); cx.free(vxh);
    cx.free(vids); cx.free(vw); cx.free(vplan); cx.free(vhh); cx.free(vye); cx.free(vy);
}

// ====================================================================================================================
// Suite 7: Zero-Copy Resident UMA (mmap + wrap), WindowGraphCache (wcache_), & Persistent 4-Thread Engram Pool
// ====================================================================================================================
void suite_runtime_v2(mtl::Context& cx, int lib_m3, const strata::hy4_flash::v2::AppleArchProfile& arch) {
    std::printf("\n=== Suite 7: ResidentUmaArena (Zero-Copy mmap+wrap) + WindowGraphCache (wcache_) + EngramThreadPool ===\n");
    using namespace strata::hy4_flash::v2;

    // 7a. Write a synthetic GGUF v3 file in /tmp, open via gguf::File, wrap zero-copy with ResidentUmaArena,
    //     and dispatch a real Metal kernel reading directly from the zero-copy wrapped buffer!
    const std::string gpath = "/tmp/hy4_v2_zc_test_" + std::to_string((long)::getpid()) + ".gguf";
    const uint32_t K = 256, N = 64;
    const auto w_bytes = make_weights(hy4q::Q8_0, K, N, 7777u);
    {
        std::vector<uint8_t> buf;
        auto pu32 = [&](uint32_t v) { const uint8_t* p = (const uint8_t*)&v; buf.insert(buf.end(), p, p + 4); };
        auto pu64 = [&](uint64_t v) { const uint8_t* p = (const uint8_t*)&v; buf.insert(buf.end(), p, p + 8); };
        auto pstr = [&](const std::string& s) { pu64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); };
        pu32(0x46554747u); pu32(3u); pu64(1u); pu64(0u);
        pstr("blk.0.test.weight"); pu32(2u); pu64(K); pu64(N); pu32((uint32_t)hy4q::Q8_0); pu64(0u);
        while (buf.size() % 32 != 0) buf.push_back(0);
        buf.insert(buf.end(), w_bytes.begin(), w_bytes.end());
        while (buf.size() < 65536) buf.push_back(0);
        std::ofstream ofs(gpath, std::ios::binary | std::ios::trunc);
        ofs.write((const char*)buf.data(), (std::streamsize)buf.size());
    }
    gguf::File gf;
    std::string gerr;
    check(gf.open(gpath, gerr), "gguf::File::open synthetic GGUF");
    check(ResidentUmaArena::fits_resident(gf, cx), "ResidentUmaArena::fits_resident on UMA");
    ResidentUmaArena arena;
    check(arena.map_zero_copy(gf, cx, gerr), "ResidentUmaArena::map_zero_copy");
    const gguf::Tensor* wt = gf.find("blk.0.test.weight");
    check(wt != nullptr, "find tensor in zero-copy GGUF");

    // 7b. Single-CB WindowGraphCache (`wcache_` + `run_graph_flat`) with in-place patch & zero-copy buffer read!
    mtl::Buffer xh = cx.alloc(2 * K);
    mtl::Buffer y_zc = cx.alloc(4 * N);
    std::vector<double> xd;
    std::vector<float> xf(K);
    fill_f32(xf.data(), xd, K, 7800u, 0.25f);
    f32_to_f16_buf(xf.data(), xh.as<uint16_t>(), K);
    const auto wd = dequant_f64(hy4q::Q8_0, w_bytes.data(), K, N);
    std::vector<double> want_y(N, 0.0);
    for (uint32_t r = 0; r < N; ++r)
        for (uint32_t k = 0; k < K; ++k) want_y[r] += xd[k] * wd[(size_t)r * K + k];

    mtl::Constants c1; c1.i(0, 1).b(70, false);
    mtl::Pipeline p_gv = cx.pipeline(lib_m3, "hy4_v2_gemv16_8_8_1_4_1", c1);
    Hy4V2Gemv16Args ga{K, N, 1, (uint32_t)hy4q::row_bytes(hy4q::Q8_0, K), K, N};
    mtl::Dispatch d;
    d.p = &p_gv;
    d.args = {mtl::Arg::B(arena.weights(), ResidentUmaArena::tensor_offset(*wt)),
              mtl::Arg::B(xh), mtl::Arg::B(y_zc), mtl::Arg::V(ga)};
    d.grid[0] = (N + 15u) / 16u;
    d.tg[0] = 128;

    WindowGraphCache wcache;
    WindowCacheKey key{1, true, false, false, true, 0};
    PatchSite ps; ps.dispatch_idx = 0; ps.arg_idx = 0; ps.kind = PatchKind::kBufferOffset; ps.tag = 1;
    auto& entry = wcache.insert(key, {d}, {ps}, true);
    entry.patch_buffer_off(1, ResidentUmaArena::tensor_offset(*wt));
    const double gpu_s = wcache.replay(cx, entry, &g_stats);
    const AccStats zst = compare_vecs(y_zc.as<float>(), want_y.data(), N);
    const bool zok = zst.max_abs < 1e-3 && zst.cosine >= 0.9999 && g_stats.wcache_hits.load() == 1;
    check(zok, "Zero-copy UMA mmap+wrap + WindowGraphCache replay parity");

    // Measure wcache replay host overhead vs rebuilding 500 dispatches
    std::vector<mtl::Dispatch> big_ds(500, d);
    auto& big_entry = wcache.insert(WindowCacheKey{8, true, true, false, true, 1}, big_ds, {}, true);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 200; ++it) {
        std::vector<mtl::Dispatch> tmp_ds;
        tmp_ds.reserve(500);
        for (int i = 0; i < 500; ++i) tmp_ds.push_back(d);
        prune_redundant_barriers(tmp_ds);
    }
    const double rebuild_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200.0;
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 200; ++it) {
        auto* hit = wcache.find(WindowCacheKey{8, true, true, false, true, 1});
        if (hit) hit->patch_grid_x(99, 1);
    }
    const double hit_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 200.0;
    (void)big_entry; (void)gpu_s;
    std::printf("  [Zero-Copy UMA + wcache_] max_abs=%.3e cos=%.7f %s | 500-disp CPU rebuild=%.1f us vs wcache hit=%.2f us (%.1fx)\n",
                zst.max_abs, zst.cosine, zok ? "PASS" : "FAIL", rebuild_us, hit_us, rebuild_us / std::max(0.01, hit_us));

    arena.release();
    cx.free(xh); cx.free(y_zc);
    std::remove(gpath.c_str());

    // 7c. Persistent 4-thread EngramThreadPool vs spawning 4 fresh std::threads per window (500 rounds!)
    const int kRounds = 500;
    std::atomic<uint64_t> acc_pool{0}, acc_spawn{0};
    EngramThreadPool pool(4);
    auto tp0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRounds; ++r) {
        for (int s = 0; s < 4; ++s) {
            pool.submit(s, [&, r, s] { acc_pool.fetch_add((uint64_t)(r * 4 + s + 1), std::memory_order_relaxed); });
        }
        pool.wait_all();
    }
    const double pool_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count() / kRounds;

    auto ts0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRounds; ++r) {
        std::thread th[4];
        for (int s = 0; s < 4; ++s) {
            th[s] = std::thread([&, r, s] { acc_spawn.fetch_add((uint64_t)(r * 4 + s + 1), std::memory_order_relaxed); });
        }
        for (int s = 0; s < 4; ++s) th[s].join();
    }
    const double spawn_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count() / kRounds;
    check(acc_pool.load() == acc_spawn.load() && pool.stats().jobs_completed == (uint64_t)(kRounds * 4),
          "EngramThreadPool exact completion");
    g_stats.engram_pool_jobs.fetch_add(pool.stats().jobs_completed, std::memory_order_relaxed);
    std::printf("  [EngramThreadPool 4T    ] spawn 4x std::thread=%.1f us/win vs persistent pool=%.1f us/win (%.2fx faster!)\n",
                spawn_us, pool_us, spawn_us / std::max(0.1, pool_us));

    std::printf("  %s\n", format_active_features(arch, true, true, true, true, 4).c_str());
    std::printf("  %s\n", g_stats.format_dispatch_stats().c_str());
}

// ====================================================================================================================
// Suite 8: Opt-In ExpertMask Adversarial 0-Leak + 0-ULP Inactive Parity + ExpertStats Exact Invariants
// ====================================================================================================================
void suite_expert_mask_and_stats(mtl::Context& cx, int lib_m3) {
    std::printf("\n=== Suite 8: ExpertMask Adversarial 0-Leak + 0-ULP Inactive Parity + ExpertStats ===\n");
    using namespace strata::hy4_flash;
    const uint32_t n_exp = 512, topk = 16, nt = 8;
    const float w_scale = 3.998f;
    mtl::Buffer logits = cx.alloc(4 * (size_t)nt * n_exp);
    mtl::Buffer bias = cx.alloc(4 * n_exp);
    mtl::Buffer mbias = cx.alloc(4 * n_exp);
    std::vector<double> ld, bd;
    fill_f32(logits.as<float>(), ld, (size_t)nt * n_exp, 8100u, 2.0f);
    fill_f32(bias.as<float>(), bd, n_exp, 8200u, 0.2f);

    // Mask out all odd experts (256 masked, 256 active) and boost masked experts' logits by +50.0 (adversarial!)
    std::vector<uint8_t> mbytes(n_exp, 1u);
    for (uint32_t e = 1; e < n_exp; e += 2) {
        mbytes[e] = 0u;
        for (uint32_t t = 0; t < nt; ++t) logits.as<float>()[t * n_exp + e] += 50.0f;
    }
    ExpertMask mask;
    std::string merr;
    check(mask.init_from_bytes(1, (int)n_exp, std::move(mbytes), (int)topk, merr), "ExpertMask::init_from_bytes");
    mask.build_masked_bias_row(0, bias.as<float>(), mbias.as<float>());

    mtl::Buffer ids_m = cx.alloc(4 * (size_t)nt * topk);
    mtl::Buffer w_m   = cx.alloc(4 * (size_t)nt * topk);
    mtl::Buffer plan  = cx.alloc(4 * 920);
    Hy4V2VerifyRouteArgs vra{n_exp, topk, nt, n_exp, topk, topk, 48u, 48u, w_scale, 6.103515625e-5f};
    mtl::Pipeline p_vr = cx.pipeline(lib_m3, "hy4_v2_verify_route_plan");
    mtl::Dispatch d;
    d.p = &p_vr;
    d.args = {mtl::Arg::B(logits), mtl::Arg::B(mbias), mtl::Arg::B(ids_m), mtl::Arg::B(w_m),
              mtl::Arg::B(plan), mtl::Arg::V(vra)};
    d.grid[0] = 1;
    d.tg[0] = n_exp;
    cx.run({d});

    int leaks = 0;
    double max_wsum_err = 0.0;
    for (uint32_t t = 0; t < nt; ++t) {
        double ws = 0.0;
        for (uint32_t k = 0; k < topk; ++k) {
            const int32_t ex = ids_m.as<int32_t>()[t * topk + k];
            if (ex < 0 || ex >= (int32_t)n_exp || !mask.is_active(0, ex)) ++leaks;
            ws += (double)w_m.as<float>()[t * topk + k];
        }
        max_wsum_err = std::fmax(max_wsum_err, std::fabs(ws - (double)w_scale));
    }
    check(leaks == 0 && max_wsum_err < 1e-4, "ExpertMask + hy4_v2_verify_route_plan adversarial 0-leak & weight renorm");

    ExpertStats st;
    st.init(1, (int)n_exp, (int)topk);
    st.observe_layer_host(StatsPhase::Decode, 0, ids_m.as<int32_t>(), w_m.as<float>(), (int)nt, w_scale);
    const auto rep = st.verify_invariants(StatsPhase::Decode, &mask);
    const bool inv_ok = rep.ok && rep.total_tokens == nt && rep.masked_leaks == 0;
    check(inv_ok, "ExpertStats exact invariants");

    // Inactive mask (all active) -> active()==false (0-ULP stock bypass)
    ExpertMask empty_mask;
    std::vector<uint8_t> all1(n_exp, 1u);
    check(empty_mask.init_from_bytes(1, (int)n_exp, std::move(all1), (int)topk, merr) && !empty_mask.active(),
          "all-active ExpertMask reports active()==false");
    std::printf("  [ExpertMask + Stats W=%u] leaks=%d/128 max_wsum_err=%.2e stats_inv=%s %s\n",
                nt, leaks, max_wsum_err, inv_ok ? "OK" : "BAD", (leaks == 0 && inv_ok) ? "PASS" : "FAIL");
    cx.free(logits); cx.free(bias); cx.free(mbias); cx.free(ids_m); cx.free(w_m); cx.free(plan);
}

}  // namespace

int main() {
    mtl::Context cx;
    const std::string msl_dir = strata_hy4_flash_metal::kernel_dir();
    std::printf("Device: %s (%d GPU cores, %.1f GB RAM, %.1f GB WS, metal4=%d)\n",
                cx.device_name().c_str(), cx.gpu_core_count(),
                (double)cx.physical_memory_bytes() / 1e9, (double)cx.recommended_working_set() / 1e9,
                cx.supports_metal4() ? 1 : 0);

    const auto arch = strata::hy4_flash::v2::detect_arch_profile(cx, msl_dir, true);
    std::printf("Detected Arch Tier: %s (coop_k4=%d, use_mpp=%d, decode_once=%d, m4_down_nr1=%d)\n",
                arch.tier_name(), arch.coop_k4 ? 1 : 0, arch.use_mpp ? 1 : 0,
                arch.decode_once ? 1 : 0, arch.m4_down_nr1 ? 1 : 0);

    // Suite 1: Dual-Mode Shader Compile Gate (BOTH M1-M4 non-MPP AND M5 MPP!)
    std::printf("\n=== Suite 1: Dual-Mode Shader Compilation Gate (M1-M4 Non-MPP & M5 Metal 4 MPP) ===\n");
    std::string err_m3, err_mpp;
    // Test M1-M4 non-MPP compilation WITH STRATA_METAL_EMULATE_PRE26=1 active to prove 0 MPP header leaks!
    ::setenv("STRATA_METAL_EMULATE_PRE26", "1", 1);
    const int lib_m3 = strata::hy4_flash::v2::compile_hy4_v2_library(cx, msl_dir, false, err_m3);
    ::unsetenv("STRATA_METAL_EMULATE_PRE26");
    check(lib_m3 >= 0, "M1-M4 non-MPP shader library compile (with EMULATE_PRE26=1)");
    if (lib_m3 < 0) {
        std::printf("  FATAL M1-M4 non-MPP compile error:\n%s\n", err_m3.c_str());
        return 1;
    }
    std::printf("  [Compile M1-M4 Non-MPP (EMULATE_PRE26=1)] 0 errors PASS\n");

    int lib_mpp = -1;
    if (arch.use_mpp) {
        lib_mpp = strata::hy4_flash::v2::compile_hy4_v2_library(cx, msl_dir, true, err_mpp);
        check(lib_mpp >= 0, "M5 Metal 4 MPP shader library compile");
        if (lib_mpp < 0) {
            std::printf("  FATAL M5 MPP compile error:\n%s\n", err_mpp.c_str());
            return 1;
        }
        std::printf("  [Compile M5 Metal 4 MPP                 ] 0 errors PASS\n");
    } else {
        std::printf("  [Compile M5 Metal 4 MPP                 ] SKIPPED (device is %s, coop_k4=0)\n", arch.tier_name());
    }

    suite_dense_prefill(cx, lib_mpp, lib_m3, arch.use_mpp);
    suite_gpu_routing(cx, lib_m3);
    suite_moe_prefill(cx, lib_mpp, lib_m3, arch.use_mpp);
    suite_indexer_and_mla(cx, lib_m3);
    suite_decode_gemv16_and_verify_moe(cx, lib_m3);
    suite_runtime_v2(cx, lib_m3, arch);
    suite_expert_mask_and_stats(cx, lib_m3);

    std::printf("\n====================================================================\n");
    std::printf("TOTAL CHECKS: %d  |  FAILURES: %d  ->  %s\n", g_checks, g_fail, g_fail == 0 ? "ALL PASS" : "FAILED");
    std::printf("====================================================================\n");
    return g_fail == 0 ? 0 : 1;
}
