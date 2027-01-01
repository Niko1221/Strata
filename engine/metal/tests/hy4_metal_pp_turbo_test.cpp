// engine/metal/tests/hy4_metal_pp_turbo_test.cpp
// Cleanroom Verification Harness for Hy4.1-Flash Metal v4 Prefill Turbo (M5 Metal 4 MPP + M1-M4 Metal 3):
//   Host Suites:
//     H1: M1-M4 MSL strip safety (0 MetalPerformancePrimitives refs after strip_mpp_blocks, all Metal 3 kernels intact).
//     H2: Rule-2 zero-env telemetry formatting & reset for all 6 v4_* dispatch counters.
//   Apple Silicon Metal GPU Suites (#ifdef __APPLE__):
//     M1: Dual-mode full library compile (M1-M4 stripped non-MPP + M5 Metal 4 MPP).
//     M2: End-to-end Unabsorbed SWA Flash-MLA parity (qb_rope_to_hm + pack_kv_pad + dq_transpose_kb + bgemm_hm +
//         unabs_swa_{m3,mpp}) vs FP64 oracle across ragged T, S, swa_prev, and sliding window boundaries.
//     M3: Absorbed DSA Sparse MPP Flash-MLA parity (q_pack_dsa_f16 + dsa_mla_mpp_h16_{f32,f16}) vs FP64 oracle.
//     M4: Multi-bucket GPU MoE planner (64/32/16) + mixed-quant MPP MoE GEMM (IQ2_XXS/Q4_K/Q3_K + Q1_0/Q2_K/Q8_0) +
//         clamped SwiGLU + vectorized combine_f16 vs FP64 oracle (using own_quant::dequant_row).
//     M5: Indexer Prefill scorer parity for BOTH M1-M4 causal-skip (hy4_v2_indexer_score_pf_f16) AND M5 MPP
//         (hy4_v4_idx_score_pf_mpp) on ragged n_pool / n_tok vs FP64 oracle.
//     M6: Fused 1-dispatch Prefill iHC (hy4_v4_hc_pre_norm_pf_{0,8}) + Post-Norm HC-Post (hy4_v4_post_norm_hc_post)
//         parity on ragged T=19 vs FP64 oracle.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "resident_uma_v2.h"

#ifdef __APPLE__
#include "hy4_flash_kernels.h"
#include "mtl_rt.h"
#include "own_quant.h"
#endif

namespace {

using namespace strata::hy4_flash;

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("  FAIL: %s\n", msg);
    }
}

std::string read_txt(const std::string& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

std::string strip_mpp_blocks_local(const std::string& src) {
    std::string out;
    out.reserve(src.size());
    std::istringstream iss(src);
    std::string line;
    int skip_depth = 0;
    while (std::getline(iss, line)) {
        const std::size_t first = line.find_first_not_of(" \t");
        const std::string trimmed = (first == std::string::npos) ? "" : line.substr(first);
        if (skip_depth == 0) {
            if (trimmed.rfind("#if", 0) == 0 && trimmed.find("HY4_V2_ENABLE_MPP") != std::string::npos) {
                skip_depth = 1;
                out += "// [non-MPP build: Metal 4 MPP section omitted]\n";
                continue;
            }
            out += line;
            out += '\n';
        } else {
            if (trimmed.rfind("#if", 0) == 0) ++skip_depth;
            else if (trimmed.rfind("#endif", 0) == 0) --skip_depth;
        }
    }
    return out;
}

std::string locate_msl_dir() {
    if (const char* e = std::getenv("STRATA_METAL_HY4_FLASH_KERNELS"); e != nullptr && *e != '\0')
        return std::string(e);
#ifdef STRATA_METAL_HY4_FLASH_KERNELS_DEFAULT
    if (!read_txt(std::string(STRATA_METAL_HY4_FLASH_KERNELS_DEFAULT) + "/hy4_pp_turbo_v4.metal").empty())
        return std::string(STRATA_METAL_HY4_FLASH_KERNELS_DEFAULT);
#endif
    for (const char* cand : {"engine/metal/src/hy4flash_gguf/msl", "../engine/metal/src/hy4flash_gguf/msl",
                             "../src/hy4flash_gguf/msl"}) {
        if (!read_txt(std::string(cand) + "/hy4_pp_turbo_v4.metal").empty()) return std::string(cand);
    }
    return "engine/metal/src/hy4flash_gguf/msl";
}

// ====================================================================================================================
// Suite H1: M1-M4 MSL Strip Safety
// ====================================================================================================================
void suite_h1_strip_safety() {
    std::printf("\n[Suite H1] M1-M4 MSL Strip Safety (hy4_pp_turbo_v4.metal + hy4_indexer_v2.metal)\n");
    const std::string msl = locate_msl_dir();
    const std::string v4_src = read_txt(msl + "/hy4_pp_turbo_v4.metal");
    const std::string idx_src = read_txt(msl + "/hy4_indexer_v2.metal");
    check(!v4_src.empty(), "H1: located hy4_pp_turbo_v4.metal");
    check(!idx_src.empty(), "H1: located hy4_indexer_v2.metal");
    if (v4_src.empty() || idx_src.empty()) return;

    check(v4_src.find("MetalPerformancePrimitives") != std::string::npos,
          "H1: hy4_pp_turbo_v4.metal contains Metal 4 MPP section");
    const std::string stripped = strip_mpp_blocks_local(v4_src);
    check(stripped.find("MetalPerformancePrimitives") == std::string::npos,
          "H1: stripped M1-M4 hy4_pp_turbo_v4.metal has ZERO MetalPerformancePrimitives refs");
    check(stripped.find("mpp::tensor_ops") == std::string::npos,
          "H1: stripped M1-M4 hy4_pp_turbo_v4.metal has ZERO mpp::tensor_ops refs");
    check(stripped.find("hy4_v4_qb_rope_to_hm_f16") != std::string::npos &&
          stripped.find("hy4_v4_pack_kv_pad") != std::string::npos &&
          stripped.find("hy4_v4_dq_transpose_kb") != std::string::npos &&
          stripped.find("hy4_v4_batched_gemm_m3_hm_h") != std::string::npos &&
          stripped.find("hy4_v4_unabs_swa_m3") != std::string::npos &&
          stripped.find("hy4_v4_mm_scan_bucket") != std::string::npos &&
          stripped.find("hy4_v4_moe_swiglu_f16") != std::string::npos &&
          stripped.find("hy4_v4_mm_combine_f16") != std::string::npos &&
          stripped.find("hy4_v4_hc_pre_norm_pf") != std::string::npos &&
          stripped.find("hy4_v4_post_norm_hc_post") != std::string::npos,
          "H1: stripped M1-M4 source preserves all Metal 3 fallback & shared v4 kernels");
    check(idx_src.find("MetalPerformancePrimitives") == std::string::npos,
          "H1: hy4_indexer_v2.metal has ZERO MPP dependencies");
    std::printf("  MSL M1-M4 strip safety: CLEAN (0 MPP tokens in stripped build)\n");
}

// ====================================================================================================================
// Suite H2: Rule-2 Zero-Env Telemetry Counters
// ====================================================================================================================
void suite_h2_telemetry() {
    std::printf("\n[Suite H2] Rule-2 v4 Telemetry Counters\n");
    v2::V2DispatchStats st;
    st.reset();
    st.v4_unabs_swa_hits.store(30);
    st.v4_dsa_mpp_hits.store(12);
    st.v4_moe_bucket_hits.store(41);
    st.v4_idx_mpp_hits.store(192);
    st.v4_hc_pf_hits.store(84);
    st.v4_post_hc_hits.store(84);
    const std::string line = st.format_dispatch_stats();
    check(line.find("v4_unabs_swa=30") != std::string::npos &&
          line.find("v4_dsa_mpp=12") != std::string::npos &&
          line.find("v4_moe_bkt=41") != std::string::npos &&
          line.find("v4_idx_mpp=192") != std::string::npos &&
          line.find("v4_hc_pf=84") != std::string::npos &&
          line.find("v4_post_hc=84") != std::string::npos,
          "H2: format_dispatch_stats includes all 6 v4_* counters");
    st.reset();
    const std::string zline = st.format_dispatch_stats();
    check(zline.find("v4_unabs_swa=0") != std::string::npos &&
          zline.find("v4_moe_bkt=0") != std::string::npos &&
          zline.find("v4_post_hc=0") != std::string::npos,
          "H2: reset() zeros all v4_* counters");
    std::printf("  Telemetry format: %s\n", line.c_str());
}

#ifdef __APPLE__
// Mirror structs matching hy4_pp_turbo_v4.metal
struct Hy4V4QbHmArgs {
    uint32_t n_tok, t_pad, n_head, head_dim, n_rot;
    float theta_scale;
    uint32_t pos_stride, mlen1, mlen2;
};
struct Hy4V4PackKvArgs {
    uint32_t swa_total, s_pad, kv_stride;
};
struct Hy4V4DqTransKbArgs {
    uint32_t n_head, kv_lora, nope, row_bytes, head_bytes;
};
struct V2DqArgs {
    uint32_t n_in, n_out, row_bytes, out_stride;
};
struct Hy4V4BatchedGemmArgs {
    int32_t M, N, K, ldc;
    uint64_t w_stride_h, y_stride_h;
};
struct Hy4V4UnabsSwaArgs {
    uint32_t n_tok, t_pad, n_head, swa_prev, swa_total, s_pad, window;
    float kq_scale;
};
struct Hy4V4QPackDsaArgs {
    uint32_t n_head, qk_dim, nope_dim, kv_lora, kv_w;
};
struct AttnArgs {
    uint32_t n_head, d_qk, d_v, kv_stride, q_stride, o_stride, sel_stride, sc_stride, window;
    float kq_scale;
    uint32_t kv_ring;
    int32_t kv_base;
};
struct Hy4V2MmPlanArgs {
    uint32_t n_ent, topk, n_expert, ms, n_blocks, gu_gx, dn_gx, n_latent, n_tok;
};
struct Hy4V4BucketPlanArgs {
    uint32_t n_ent, topk, n_expert, n_blocks, gu_gx, dn_gx, n_latent, n_ff, n_tok, tile_cap;
};
struct Hy4V4MoeMatArgs {
    uint64_t w_off, w_stride;
    uint32_t row_bytes, K, N;
    float limit;
};
struct Hy4V4CombineArgs {
    uint32_t n_latent, topk, n_tok, flags;
};
struct ScoreArgs {
    uint32_t dim, n_head, n_pool, n_tok, kpool, q_stride, pool_stride, w_stride, s_stride;
};
struct Hy4V4HcPrePfArgs {
    uint32_t n_embd, x_stride, fn_row_bytes, n_tok, flags;
    float eps, norm_eps, hc_eps, hc_mag;
};
struct Hy4V4PostHcArgs {
    uint32_t n_embd, x_stride, y_stride;
    float eps;
};

void fill_q8_0_rows(std::mt19937& rng, uint8_t* dst, size_t n_rows, size_t n_cols, float amp = 0.25f) {
    std::uniform_real_distribution<float> dist(-amp, amp);
    const size_t nb = n_cols / 32u;
    const size_t rb = nb * 34u;
    for (size_t r = 0; r < n_rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            float x[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) { x[i] = dist(rng); amax = std::max(amax, std::fabs(x[i])); }
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            uint8_t* p = dst + r * rb + b * 34u;
            const uint16_t dh = hy4q::f32_to_f16(d);
            std::memcpy(p, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const int q = std::clamp((int)std::lround(x[i] * id), -127, 127);
                p[2 + i] = (uint8_t)(int8_t)q;
            }
        }
    }
}

void fill_valid_quant_bytes(std::mt19937& rng, int gguf_type, uint8_t* dst, size_t n_rows, size_t n_cols) {
    if (gguf_type == hy4q::Q8_0) {
        fill_q8_0_rows(rng, dst, n_rows, n_cols, 0.2f);
        return;
    }
    const size_t rb = hy4q::row_bytes(gguf_type, (int)n_cols);
    std::uniform_int_distribution<int> byte_d(0, 255);
    const uint16_t small_h = hy4q::f32_to_f16(0.015f);
    const uint16_t small_h2 = hy4q::f32_to_f16(0.008f);
    const uint16_t tiny_h = hy4q::f32_to_f16(0.0006f);
    const uint16_t tiny_h2 = hy4q::f32_to_f16(0.0004f);
    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)byte_d(rng);
        // Clamp fp16 block scales to realistic LLM magnitudes (~0.1-0.5 weight range).
        if (gguf_type == hy4q::IQ2_XXS) {
            for (size_t b = 0; b < n_cols / 256u; ++b) std::memcpy(row + b * 66u, &small_h, 2);
        } else if (gguf_type == hy4q::IQ2_XS) {
            for (size_t b = 0; b < n_cols / 256u; ++b) std::memcpy(row + b * 74u, &small_h, 2);
        } else if (gguf_type == hy4q::IQ2_S) {
            for (size_t b = 0; b < n_cols / 256u; ++b) std::memcpy(row + b * 82u, &small_h, 2);
        } else if (gguf_type == hy4q::IQ3_XXS) {
            for (size_t b = 0; b < n_cols / 256u; ++b) std::memcpy(row + b * 98u, &small_h2, 2);
        } else if (gguf_type == hy4q::IQ3_S) {
            for (size_t b = 0; b < n_cols / 256u; ++b) std::memcpy(row + b * 110u, &tiny_h, 2);
        } else if (gguf_type == hy4q::Q1_0) {
            for (size_t b = 0; b < n_cols / 128u; ++b) std::memcpy(row + b * 18u, &small_h, 2);
        } else if (gguf_type == hy4q::Q2_K) {
            for (size_t b = 0; b < n_cols / 256u; ++b) {
                std::memcpy(row + b * 84u + 80u, &small_h2, 2);
                std::memcpy(row + b * 84u + 82u, &small_h2, 2);
            }
        } else if (gguf_type == hy4q::Q3_K) {
            for (size_t b = 0; b < n_cols / 256u; ++b) std::memcpy(row + b * 110u + 108u, &small_h2, 2);
        } else if (gguf_type == hy4q::Q4_K) {
            for (size_t b = 0; b < n_cols / 256u; ++b) {
                std::memcpy(row + b * 144u + 0u, &tiny_h, 2);
                std::memcpy(row + b * 144u + 2u, &tiny_h2, 2);
            }
        } else if (gguf_type == hy4q::Q5_K) {
            for (size_t b = 0; b < n_cols / 256u; ++b) {
                std::memcpy(row + b * 176u + 0u, &tiny_h, 2);
                std::memcpy(row + b * 176u + 2u, &tiny_h2, 2);
            }
        } else if (gguf_type == hy4q::Q6_K) {
            for (size_t b = 0; b < n_cols / 256u; ++b) std::memcpy(row + b * 210u + 208u, &tiny_h, 2);
        } else if (gguf_type == hy4q::IQ4_NL) {
            for (size_t b = 0; b < n_cols / 32u; ++b) std::memcpy(row + b * 18u, &tiny_h, 2);
        } else if (gguf_type == hy4q::IQ4_XS) {
            for (size_t b = 0; b < n_cols / 256u; ++b) std::memcpy(row + b * 136u, &tiny_h, 2);
        } else if (gguf_type == hy4q::BF16) {
            std::uniform_real_distribution<float> bf_d(-0.2f, 0.2f);
            for (size_t c = 0; c < n_cols; ++c) {
                float v = bf_d(rng);
                uint32_t u = 0; std::memcpy(&u, &v, 4);
                uint16_t b16 = (uint16_t)(u >> 16);
                std::memcpy(row + c * 2u, &b16, 2);
            }
        }
    }
}

void run_metal_gpu_suites() {
    mtl::Context cx;
    const std::string msl_dir = locate_msl_dir();
    const bool has_mpp = v2::probe_coop_k4(cx, msl_dir);
    std::printf("\n[Suite M1] Dual-Mode Full Library Compile (%s, coop_k4=%d)\n",
                cx.device_name().c_str(), has_mpp ? 1 : 0);

    std::string err_m3, err_m5;
    const int lib_m3 = v2::compile_hy4_v2_library(cx, msl_dir, /*enable_mpp=*/false, err_m3);
    check(lib_m3 >= 0, "M1: Pure Metal 3 (M1-M4 stripped non-MPP) full library compile");
    if (lib_m3 < 0) {
        std::printf("  M1 non-MPP error:\n%s\n", err_m3.c_str());
        return;
    }
    int lib_m5 = -1;
    if (has_mpp) {
        lib_m5 = v2::compile_hy4_v2_library(cx, msl_dir, /*enable_mpp=*/true, err_m5);
        check(lib_m5 >= 0, "M1: Metal 4 MPP (M5) full library compile");
        if (lib_m5 < 0) std::printf("  M1 MPP error:\n%s\n", err_m5.c_str());
    }

    // ---- Suite M2: End-to-End Unabsorbed SWA Flash-MLA (M3 + M5 MPP) ----
    std::printf("\n[Suite M2] Unabsorbed SWA Flash-MLA End-to-End Parity (M1-M4 + M5 MPP)\n");
    auto test_unabs_swa = [&](const char* label, uint32_t H, uint32_t T, uint32_t prev, uint32_t win, int32_t p0) {
        const uint32_t S = prev + T;
        const uint32_t t_pad = ((T + 31u) / 32u) * 32u;
        const uint32_t s_pad = ((S + 127u) / 128u) * 128u;
        const float theta_scale = std::pow(10000.0f, -2.0f / 64.0f);
        const float kq_scale = 1.0f / std::sqrt(256.0f);
        std::mt19937 rng(4200u + T + prev);
        std::uniform_real_distribution<float> dist(-0.22f, 0.22f);

        const size_t kb_rb = hy4q::row_bytes(hy4q::Q8_0, 192);
        const size_t vb_rb = hy4q::row_bytes(hy4q::Q8_0, 512);
        mtl::Buffer qb_b = cx.alloc(4ull * T * H * 256u);
        mtl::Buffer pos_b = cx.alloc(4ull * T);
        mtl::Buffer kv_b = cx.alloc(2ull * S * 576u);
        mtl::Buffer wkb_b = cx.alloc((size_t)H * 512u * kb_rb);
        mtl::Buffer wvb_b = cx.alloc((size_t)H * 256u * vb_rb);
        mtl::Buffer sinks_b = cx.alloc(4ull * H);
        mtl::Buffer gproj_b = cx.alloc(4ull * T * H * 256u);

        mtl::Buffer q_hm_b = cx.alloc(2ull * H * t_pad * 256u);
        mtl::Buffer c_kv_b = cx.alloc(2ull * s_pad * 512u);
        mtl::Buffer k_pe_b = cx.alloc(2ull * s_pad * 64u);
        mtl::Buffer wkb_t_b = cx.alloc(2ull * H * 192u * 512u);
        mtl::Buffer wvb_h_b = cx.alloc(2ull * H * 256u * 512u);
        mtl::Buffer k_nope_b = cx.alloc(2ull * H * s_pad * 192u);
        mtl::Buffer v_hm_b = cx.alloc(2ull * H * s_pad * 256u);
        mtl::Buffer out_b = cx.alloc(2ull * T * H * 256u);

        for (size_t i = 0; i < (size_t)T * H * 256u; ++i) {
            qb_b.as<float>()[i] = dist(rng);
            gproj_b.as<float>()[i] = dist(rng) * 3.0f;
        }
        for (uint32_t t = 0; t < T; ++t) pos_b.as<int32_t>()[t] = p0 + (int32_t)t;
        for (size_t i = 0; i < (size_t)S * 576u; ++i) kv_b.as<uint16_t>()[i] = hy4q::f32_to_f16(dist(rng));
        for (uint32_t h = 0; h < H; ++h) sinks_b.as<float>()[h] = (h % 4 == 0) ? 3.5f : -1.2f;
        fill_q8_0_rows(rng, wkb_b.as<uint8_t>(), (size_t)H * 512u, 192u, 0.25f);
        fill_q8_0_rows(rng, wvb_b.as<uint8_t>(), (size_t)H * 256u, 512u, 0.25f);

        // FP64 oracle: dequantize W_K_B & W_V_B, project K_nope & V, RoPE qb, compute causal SWA + sigmoid(gproj)!
        std::vector<double> wkb_f((size_t)H * 512u * 192u);
        std::vector<double> wvb_f((size_t)H * 256u * 512u);
        {
            std::vector<float> tmp192(192), tmp512(512);
            for (size_t r = 0; r < (size_t)H * 512u; ++r) {
                hy4q::dequant_row(hy4q::Q8_0, wkb_b.as<uint8_t>() + r * kb_rb, tmp192.data(), 192u);
                for (int c = 0; c < 192; ++c) wkb_f[r * 192u + c] = tmp192[c];
            }
            for (size_t r = 0; r < (size_t)H * 256u; ++r) {
                hy4q::dequant_row(hy4q::Q8_0, wvb_b.as<uint8_t>() + r * vb_rb, tmp512.data(), 512u);
                for (int c = 0; c < 512; ++c) wvb_f[r * 512u + c] = tmp512[c];
            }
        }
        std::vector<double> ref((size_t)T * H * 256u, 0.0);
        for (uint32_t h = 0; h < H; ++h) {
            std::vector<double> Kn((size_t)S * 192u, 0.0);
            std::vector<double> V((size_t)S * 256u, 0.0);
            for (uint32_t s = 0; s < S; ++s) {
                double ckv[512];
                for (int k = 0; k < 512; ++k) ckv[k] = hy4q::f16_to_f32(kv_b.as<uint16_t>()[s * 576u + k]);
                for (int c = 0; c < 192; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < 512; ++k) acc += ckv[k] * wkb_f[((size_t)h * 512u + k) * 192u + c];
                    Kn[(size_t)s * 192u + c] = acc;
                }
                for (int c = 0; c < 256; ++c) {
                    double acc = 0.0;
                    for (int k = 0; k < 512; ++k) acc += ckv[k] * wvb_f[((size_t)h * 256u + c) * 512u + k];
                    V[(size_t)s * 256u + c] = acc;
                }
            }
            for (uint32_t t = 0; t < T; ++t) {
                double qrow[256];
                const float* qsrc = qb_b.as<float>() + ((size_t)t * H + h) * 256u;
                for (int c = 0; c < 192; ++c) qrow[c] = qsrc[c];
                const double pos_d = (double)pos_b.as<int32_t>()[t];
                for (int j = 0; j < 32; ++j) {
                    const double ang = pos_d * std::pow((double)theta_scale, (double)j);
                    const double cs = std::cos(ang), sn = std::sin(ang);
                    const double x0 = qsrc[192 + j], x1 = qsrc[192 + 32 + j];
                    qrow[192 + j] = x0 * cs - x1 * sn;
                    qrow[192 + 32 + j] = x0 * sn + x1 * cs;
                }
                const int q_pos = (int)(prev + t);
                const int lo = std::max(0, q_pos - (int)win + 1);
                const int hi = q_pos;
                std::vector<double> sc((size_t)(hi - lo + 1));
                double mx = (double)sinks_b.as<float>()[h];
                for (int k = lo; k <= hi; ++k) {
                    double dot = 0.0;
                    for (int c = 0; c < 192; ++c) dot += qrow[c] * Kn[(size_t)k * 192u + c];
                    for (int c = 0; c < 64; ++c)
                        dot += qrow[192 + c] * (double)hy4q::f16_to_f32(kv_b.as<uint16_t>()[(size_t)k * 576u + 512u + c]);
                    sc[(size_t)(k - lo)] = dot * kq_scale;
                    mx = std::max(mx, sc[(size_t)(k - lo)]);
                }
                double z = std::exp((double)sinks_b.as<float>()[h] - mx);
                double oacc[256]{};
                for (int k = lo; k <= hi; ++k) {
                    const double e = std::exp(sc[(size_t)(k - lo)] - mx);
                    z += e;
                    for (int c = 0; c < 256; ++c) oacc[c] += e * V[(size_t)k * 256u + c];
                }
                const float* gp = gproj_b.as<float>() + ((size_t)t * H + h) * 256u;
                for (int c = 0; c < 256; ++c) {
                    const double sig = 1.0 / (1.0 + std::exp(-(double)gp[c]));
                    ref[((size_t)t * H + h) * 256u + c] = (oacc[c] / z) * sig;
                }
            }
        }

        auto run_variant = [&](const char* tag, int lib, bool mpp) {
            mtl::Pipeline p_q = cx.pipeline(lib, "hy4_v4_qb_rope_to_hm_f16");
            mtl::Pipeline p_pk = cx.pipeline(lib, "hy4_v4_pack_kv_pad");
            mtl::Pipeline p_dkb = cx.pipeline(lib, "hy4_v4_dq_transpose_kb_8");
            mtl::Pipeline p_dvb = cx.pipeline(lib, "hy4_v2_dq_f16_8");
            mtl::Pipeline p_gk = cx.pipeline(lib, mpp ? "hy4_v4_bgemm_mpp_hm_64_64_4" : "hy4_v4_batched_gemm_m3_hm_h");
            mtl::Pipeline p_gv = cx.pipeline(lib, mpp ? "hy4_v4_bgemm_mpp_hm_64_128_4" : "hy4_v4_batched_gemm_m3_hm_h");
            mtl::Pipeline p_att = cx.pipeline(lib, mpp ? "hy4_v4_unabs_swa_mpp" : "hy4_v4_unabs_swa_m3");

            std::vector<mtl::Dispatch> ds;
            {
                Hy4V4QbHmArgs qa{T, t_pad, H, 256u, 64u, theta_scale, 0u, 0u, 0u};
                mtl::Dispatch d; d.p = &p_q;
                d.args = {mtl::Arg::B(qb_b), mtl::Arg::B(q_hm_b), mtl::Arg::B(pos_b), mtl::Arg::V(qa)};
                d.grid[0] = t_pad; d.grid[1] = H; d.tg[0] = 128; ds.push_back(d);
            }
            {
                Hy4V4PackKvArgs pa{S, s_pad, 576u};
                mtl::Dispatch d; d.p = &p_pk;
                d.args = {mtl::Arg::B(kv_b), mtl::Arg::B(c_kv_b), mtl::Arg::B(k_pe_b), mtl::Arg::V(pa)};
                d.grid[0] = s_pad; d.tg[0] = 256; ds.push_back(d);
            }
            {
                Hy4V4DqTransKbArgs ta{H, 512u, 192u, (uint32_t)kb_rb, (uint32_t)(512u * kb_rb)};
                mtl::Dispatch d; d.p = &p_dkb;
                d.args = {mtl::Arg::B(wkb_b), mtl::Arg::B(wkb_t_b), mtl::Arg::V(ta)};
                d.grid[0] = 512u / 16u; d.grid[1] = 192u / 16u; d.grid[2] = H; d.tg[0] = 256; ds.push_back(d);
            }
            {
                V2DqArgs da{512u, H * 256u, (uint32_t)vb_rb, 512u};
                mtl::Dispatch d; d.p = &p_dvb;
                d.args = {mtl::Arg::B(wvb_b), mtl::Arg::B(wvb_h_b), mtl::Arg::V(da)};
                d.grid[0] = (((512u / 32u) * 4u) + 63u) / 64u; d.grid[1] = H * 256u; d.tg[0] = 64; ds.push_back(d);
            }
            {
                Hy4V4BatchedGemmArgs ka{(int32_t)s_pad, 192, 512, 192, 192ull * 512ull, (uint64_t)s_pad * 192ull};
                mtl::Dispatch d; d.p = &p_gk;
                d.args = {mtl::Arg::B(c_kv_b), mtl::Arg::B(wkb_t_b), mtl::Arg::B(k_nope_b), mtl::Arg::V(ka)};
                d.grid[0] = 192u / 64u; d.grid[1] = s_pad / 64u; d.grid[2] = H; d.tg[0] = 128; ds.push_back(d);
            }
            {
                Hy4V4BatchedGemmArgs va{(int32_t)s_pad, 256, 512, 256, 256ull * 512ull, (uint64_t)s_pad * 256ull};
                mtl::Dispatch d; d.p = &p_gv;
                d.args = {mtl::Arg::B(c_kv_b), mtl::Arg::B(wvb_h_b), mtl::Arg::B(v_hm_b), mtl::Arg::V(va)};
                d.grid[0] = mpp ? 2u : 4u; d.grid[1] = s_pad / 64u; d.grid[2] = H; d.tg[0] = 128; ds.push_back(d);
            }
            {
                Hy4V4UnabsSwaArgs ua{T, t_pad, H, prev, S, s_pad, win, kq_scale};
                mtl::Dispatch d; d.p = &p_att;
                d.args = {mtl::Arg::B(q_hm_b), mtl::Arg::B(k_nope_b), mtl::Arg::B(k_pe_b), mtl::Arg::B(v_hm_b),
                          mtl::Arg::B(sinks_b), mtl::Arg::B(gproj_b), mtl::Arg::B(out_b), mtl::Arg::V(ua)};
                d.grid[0] = mpp ? ((T + 31u) / 32u) : ((T + 15u) / 16u);
                d.grid[1] = H; d.tg[0] = mpp ? 128u : 256u; ds.push_back(d);
            }
            const double ms = cx.run_graph(ds) * 1e3;
            double merr = 0.0;
            const uint16_t* got = out_b.as<uint16_t>();
            for (size_t i = 0; i < ref.size(); ++i)
                merr = std::max(merr, std::fabs((double)hy4q::f16_to_f32(got[i]) - ref[i]));
            std::printf("  %-18s %-20s max_err=%.3e  %.3f ms\n", label, tag, merr, ms);
            check(merr < 6e-3, tag);
        };

        run_variant("unabs_swa_m3", lib_m3, false);
        if (lib_m5 >= 0) run_variant("unabs_swa_mpp", lib_m5, true);

        cx.free(qb_b); cx.free(pos_b); cx.free(kv_b); cx.free(wkb_b); cx.free(wvb_b);
        cx.free(sinks_b); cx.free(gproj_b); cx.free(q_hm_b); cx.free(c_kv_b); cx.free(k_pe_b);
        cx.free(wkb_t_b); cx.free(wvb_h_b); cx.free(k_nope_b); cx.free(v_hm_b); cx.free(out_b);
    };
    test_unabs_swa("SWA_ragged_T77", 16, 77, 51, 64, 100);
    test_unabs_swa("SWA_win_T135",   16, 135, 100, 128, 600);

    // ---- Suite M3: Absorbed DSA Sparse MPP Flash-MLA (M5 MPP) ----
    if (lib_m5 >= 0) {
        std::printf("\n[Suite M3] Absorbed DSA Sparse MPP Flash-MLA Parity (H=32, T=17, nk=259)\n");
        constexpr uint32_t H = 32u, T = 17u, NK = 259u, NROW = 512u;
        const float kq_scale = 1.0f / std::sqrt(256.0f);
        std::mt19937 rng(7777u);
        std::uniform_real_distribution<float> dist(-0.22f, 0.22f);
        mtl::Buffer Q_b = cx.alloc(4ull * T * H * 576u);
        mtl::Buffer qb_b = cx.alloc(4ull * T * H * 256u);
        mtl::Buffer qh_b = cx.alloc(2ull * T * H * 576u);
        mtl::Buffer kv_b = cx.alloc(2ull * NROW * 576u);
        mtl::Buffer sk_b = cx.alloc(4ull * H);
        mtl::Buffer sel_b = cx.alloc(4ull * T * 2051u);
        mtl::Buffer nsel_b = cx.alloc(4ull * T);
        mtl::Buffer of_b = cx.alloc(4ull * T * H * 512u);
        mtl::Buffer oh_b = cx.alloc(2ull * T * H * 512u);

        for (size_t i = 0; i < (size_t)T * H * 576u; ++i) Q_b.as<float>()[i] = dist(rng);
        for (size_t i = 0; i < (size_t)T * H * 256u; ++i) qb_b.as<float>()[i] = dist(rng);
        for (size_t i = 0; i < (size_t)NROW * 576u; ++i) kv_b.as<uint16_t>()[i] = hy4q::f32_to_f16(dist(rng));
        for (uint32_t h = 0; h < H; ++h) sk_b.as<float>()[h] = (h % 5 == 0) ? 2.5f : -1.0f;
        for (uint32_t t = 0; t < T; ++t) {
            nsel_b.as<int32_t>()[t] = (int32_t)NK;
            for (uint32_t j = 0; j < NK; ++j) sel_b.as<int32_t>()[t * 2051u + j] = (int32_t)((j * 13u + t * 5u) % NROW);
        }

        std::vector<double> ref((size_t)T * H * 512u, 0.0);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                double qv[576];
                for (int c = 0; c < 512; ++c) qv[c] = Q_b.as<float>()[((size_t)t * H + h) * 576u + c];
                for (int c = 0; c < 64; ++c) qv[512 + c] = qb_b.as<float>()[((size_t)t * H + h) * 256u + 192u + c];
                std::vector<double> sc(NK);
                double mx = sk_b.as<float>()[h];
                for (uint32_t j = 0; j < NK; ++j) {
                    const int s = sel_b.as<int32_t>()[t * 2051u + j];
                    double dot = 0.0;
                    for (int c = 0; c < 576; ++c) dot += qv[c] * hy4q::f16_to_f32(kv_b.as<uint16_t>()[(size_t)s * 576u + c]);
                    sc[j] = dot * kq_scale;
                    mx = std::max(mx, sc[j]);
                }
                double z = std::exp((double)sk_b.as<float>()[h] - mx);
                for (uint32_t j = 0; j < NK; ++j) {
                    const double e = std::exp(sc[j] - mx);
                    z += e;
                    const int s = sel_b.as<int32_t>()[t * 2051u + j];
                    for (int c = 0; c < 512; ++c)
                        ref[((size_t)t * H + h) * 512u + c] += e * hy4q::f16_to_f32(kv_b.as<uint16_t>()[(size_t)s * 576u + c]);
                }
                for (int c = 0; c < 512; ++c) ref[((size_t)t * H + h) * 512u + c] /= z;
            }
        }

        mtl::Pipeline p_pk = cx.pipeline(lib_m5, "hy4_v4_q_pack_dsa_f16");
        mtl::Pipeline p_f32 = cx.pipeline(lib_m5, "hy4_v4_dsa_mla_mpp_h16_f32");
        mtl::Pipeline p_f16 = cx.pipeline(lib_m5, "hy4_v4_dsa_mla_mpp_h16_f16");
        Hy4V4QPackDsaArgs qa{H, 256u, 192u, 512u, 576u};
        AttnArgs aa{H, 576u, 512u, 576u, H * 576u, H * 512u, 2051u, 2051u, 0u, kq_scale, 0u, 0};
        mtl::Dispatch dp; dp.p = &p_pk;
        dp.args = {mtl::Arg::B(Q_b), mtl::Arg::B(qb_b), mtl::Arg::B(qh_b), mtl::Arg::V(qa)};
        dp.grid[0] = H; dp.grid[1] = T; dp.tg[0] = 256;
        mtl::Dispatch d32; d32.p = &p_f32;
        d32.args = {mtl::Arg::B(qh_b), mtl::Arg::B(kv_b), mtl::Arg::B(sk_b), mtl::Arg::B(sel_b),
                    mtl::Arg::B(nsel_b), mtl::Arg::B(of_b), mtl::Arg::B(oh_b), mtl::Arg::V(aa)};
        d32.grid[0] = T; d32.grid[1] = H / 16u; d32.tg[0] = 128;
        mtl::Dispatch d16 = d32; d16.p = &p_f16;
        const double ms = cx.run_graph({dp, d32, d16}) * 1e3;
        double e32 = 0.0, e16 = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            e32 = std::max(e32, std::fabs((double)of_b.as<float>()[i] - ref[i]));
            e16 = std::max(e16, std::fabs((double)hy4q::f16_to_f32(oh_b.as<uint16_t>()[i]) - ref[i]));
        }
        std::printf("  DSA MPP H16 (nk=259): err_f32=%.3e  err_f16=%.3e  %.3f ms\n", e32, e16, ms);
        check(e32 < 4e-3 && e16 < 5e-3, "M3: hy4_v4_dsa_mla_mpp_h16 f32 & f16 parity");

        cx.free(Q_b); cx.free(qb_b); cx.free(qh_b); cx.free(kv_b); cx.free(sk_b);
        cx.free(sel_b); cx.free(nsel_b); cx.free(of_b); cx.free(oh_b);
    }

    // ---- Suite M4: Multi-Bucket MoE Planner + 64/32/16 Mixed-Quant MPP + SwiGLU + Combine-F16 ----
    std::printf("\n[Suite M4] Multi-Bucket MoE Planner (64/32/16) + Mixed-Quant MPP + Combine-F16\n");
    {
        constexpr uint32_t T = 192u, TOPK = 4u, NE = 32u, LAT = 256u, FF = 512u;
        constexpr uint32_t NENT = T * TOPK;
        constexpr uint32_t NBLK = (NENT + 1023u) / 1024u;
        constexpr uint32_t MAX_ROWS = ((NENT + 15u * NE + 15u) / 16u) * 16u;
        constexpr uint32_t TCAP = NE + (NENT + 15u) / 16u + 16u;
        const float clamp_lim = 7.0f;

        std::mt19937 rng(24001u);
        std::uniform_real_distribution<float> xdist(-0.4f, 0.4f);

        // Construct Zipfian routing hitting ALL buckets: 0, 1..16 (16), 17..32 (32), 33..48 (32+16), 49..64 (64), 65..140 (64+...)!
        std::vector<int32_t> h_ids(NENT);
        std::vector<float> h_rw(NENT);
        std::vector<uint32_t> cnts(NE, 0u);
        for (uint32_t t = 0; t < T; ++t) {
            int32_t picked[TOPK];
            for (uint32_t k = 0; k < TOPK; ++k) {
                int32_t e = (k == 0) ? (int32_t)(t % 3u) :
                            (k == 1) ? (int32_t)(3u + (t % 5u)) :
                            (k == 2) ? (int32_t)(8u + (t % 11u)) :
                                       (int32_t)(19u + (t % 11u));
                // leave experts 30, 31 with 0 tokens to verify 0-count handling!
                picked[k] = e;
                h_ids[t * TOPK + k] = e;
                h_rw[t * TOPK + k] = 0.4f + 0.15f * (float)k;
                cnts[(size_t)e]++;
            }
            (void)picked;
        }
        uint32_t exp_rows = 0, exp_64 = 0, exp_32 = 0, exp_16 = 0;
        for (uint32_t e = 0; e < NE; ++e) {
            const uint32_t ns = (cnts[e] + 15u) / 16u;
            exp_rows += ns * 16u;
            exp_64 += ns >> 2;
            const uint32_t rem = ns & 3u;
            if (rem >= 2u) exp_32++;
            if (rem & 1u) exp_16++;
        }

        mtl::Buffer ids_b = cx.alloc(4ull * NENT);
        mtl::Buffer rw_b = cx.alloc(4ull * NENT);
        mtl::Buffer x_b = cx.alloc(4ull * T * LAT);
        mtl::Buffer bcnt_b = cx.alloc(4ull * NBLK * NE);
        mtl::Buffer boff_b = cx.alloc(4ull * NBLK * NE);
        mtl::Buffer eoff_b = cx.alloc(4ull * NE);
        mtl::Buffer tiles_b = cx.alloc(8ull * 3ull * TCAP);
        mtl::Buffer meta_b = cx.alloc(4ull * 32u);
        mtl::Buffer srt_tok_b = cx.alloc(4ull * MAX_ROWS);
        mtl::Buffer srt_w_b = cx.alloc(4ull * MAX_ROWS);
        mtl::Buffer pos_b = cx.alloc(4ull * NENT);
        mtl::Buffer xs_b = cx.alloc(2ull * MAX_ROWS * LAT);
        mtl::Buffer gtmp_b = cx.alloc(4ull * MAX_ROWS * FF);
        mtl::Buffer ye_b = cx.alloc(4ull * MAX_ROWS * std::max(LAT, FF));
        mtl::Buffer hs_b = cx.alloc(2ull * MAX_ROWS * FF);
        mtl::Buffer yf32_b = cx.alloc(4ull * T * LAT);
        mtl::Buffer yf16_b = cx.alloc(2ull * T * LAT);

        std::memcpy(ids_b.ptr, h_ids.data(), 4ull * NENT);
        std::memcpy(rw_b.ptr, h_rw.data(), 4ull * NENT);
        for (size_t i = 0; i < (size_t)T * LAT; ++i) x_b.as<float>()[i] = xdist(rng);

        // Verify planner + combine on M1-M4 (lib_m3) FIRST!
        {
            mtl::Pipeline p_clr = cx.pipeline(lib_m3, "hy4_v2_mm_clear");
            mtl::Pipeline p_hst = cx.pipeline(lib_m3, "hy4_v2_mm_hist");
            mtl::Pipeline p_scn = cx.pipeline(lib_m3, "hy4_v4_mm_scan_bucket");
            mtl::Pipeline p_plc = cx.pipeline(lib_m3, "hy4_v2_mm_place");
            mtl::Pipeline p_gth = cx.pipeline(lib_m3, "hy4_v2_mm_gather_f16");
            Hy4V2MmPlanArgs pa{NENT, TOPK, NE, 4u, NBLK, (FF + 127u) / 128u, (LAT + 127u) / 128u, LAT, T};
            Hy4V4BucketPlanArgs bpa{NENT, TOPK, NE, NBLK, (FF + 127u) / 128u, (LAT + 127u) / 128u, LAT, FF, T, TCAP};
            std::vector<mtl::Dispatch> ds;
            { mtl::Dispatch d; d.p = &p_clr; d.args = {mtl::Arg::B(srt_tok_b), mtl::Arg::V(MAX_ROWS)};
              d.grid[0] = (MAX_ROWS + 255u) / 256u; d.tg[0] = 256; ds.push_back(d); }
            { mtl::Dispatch d; d.p = &p_hst; d.args = {mtl::Arg::B(ids_b), mtl::Arg::B(bcnt_b), mtl::Arg::V(pa)};
              d.grid[0] = NBLK; d.tg[0] = 1024; ds.push_back(d); }
            { mtl::Dispatch d; d.p = &p_scn; d.args = {mtl::Arg::B(bcnt_b), mtl::Arg::B(boff_b), mtl::Arg::B(eoff_b),
              mtl::Arg::B(tiles_b), mtl::Arg::B(meta_b), mtl::Arg::V(bpa)}; d.grid[0] = 1; d.tg[0] = NE; ds.push_back(d); }
            { mtl::Dispatch d; d.p = &p_plc; d.args = {mtl::Arg::B(ids_b), mtl::Arg::B(rw_b), mtl::Arg::B(boff_b),
              mtl::Arg::B(eoff_b), mtl::Arg::B(srt_tok_b), mtl::Arg::B(srt_w_b), mtl::Arg::B(pos_b), mtl::Arg::V(pa)};
              d.grid[0] = NBLK; d.tg[0] = 1024; ds.push_back(d); }
            { mtl::Dispatch d; d.p = &p_gth; d.args = {mtl::Arg::B(x_b), mtl::Arg::B(srt_tok_b), mtl::Arg::B(xs_b),
              mtl::Arg::V(pa)}; d.indirect = &meta_b; d.ind_off = 22u * 4u; d.tg[0] = 256; ds.push_back(d); }
            cx.run_graph(ds);
            const uint32_t* m = meta_b.as<uint32_t>();
            std::printf("  Bucket scan: rows=%u(exp %u) t64=%u(%u) t32=%u(%u) t16=%u(%u)\n",
                        m[0], exp_rows, m[1], exp_64, m[2], exp_32, m[3], exp_16);
            check(m[0] == exp_rows && m[1] == exp_64 && m[2] == exp_32 && m[3] == exp_16 &&
                  m[28] == exp_rows * (FF / 4u), "M4: hy4_v4_mm_scan_bucket exact bucket counts & meta");
        }

        // Full mixed-quant MoE MPP pipeline test on M5!
        if (lib_m5 >= 0) {
            struct Case { const char* name; int tg, tu, td; };
            const Case cases[] = {
                {"IQ2_XXS+Q4_K+Q3_K",   hy4q::IQ2_XXS, hy4q::Q4_K,   hy4q::Q3_K},
                {"Q1_0+Q2_K+Q8_0",      hy4q::Q1_0,    hy4q::Q2_K,   hy4q::Q8_0},
                {"IQ2_XS+IQ2_S+IQ3_XXS",hy4q::IQ2_XS,  hy4q::IQ2_S,  hy4q::IQ3_XXS},
                {"IQ3_S+Q5_K+Q6_K",     hy4q::IQ3_S,   hy4q::Q5_K,   hy4q::Q6_K},
                {"IQ4_NL+IQ4_XS+BF16",  hy4q::IQ4_NL,  hy4q::IQ4_XS, hy4q::BF16},
            };
            for (const Case& c : cases) {
                const size_t grb = hy4q::row_bytes(c.tg, LAT), urb = hy4q::row_bytes(c.tu, LAT),
                             drb = hy4q::row_bytes(c.td, FF);
                const size_t gstr = (size_t)FF * grb, ustr = (size_t)FF * urb, dstr = (size_t)LAT * drb;
                mtl::Buffer wg_b = cx.alloc((size_t)NE * gstr);
                mtl::Buffer wu_b = cx.alloc((size_t)NE * ustr);
                mtl::Buffer wd_b = cx.alloc((size_t)NE * dstr);
                fill_valid_quant_bytes(rng, c.tg, wg_b.as<uint8_t>(), (size_t)NE * FF, LAT);
                fill_valid_quant_bytes(rng, c.tu, wu_b.as<uint8_t>(), (size_t)NE * FF, LAT);
                fill_valid_quant_bytes(rng, c.td, wd_b.as<uint8_t>(), (size_t)NE * LAT, FF);

                // FP64 oracle (using FP16-rounded x to match XS input, exact Hy4.1 clamped SwiGLU + weighted combine)
                std::vector<double> ref((size_t)T * LAT, 0.0);
                std::vector<float> wr(std::max(LAT, FF));
                std::vector<double> wg_d((size_t)NE * FF * LAT), wu_d((size_t)NE * FF * LAT), wd_d((size_t)NE * LAT * FF);
                for (size_t r = 0; r < (size_t)NE * FF; ++r) {
                    hy4q::dequant_row(c.tg, wg_b.as<uint8_t>() + r * grb, wr.data(), LAT);
                    for (uint32_t k = 0; k < LAT; ++k) wg_d[r * LAT + k] = wr[k];
                    hy4q::dequant_row(c.tu, wu_b.as<uint8_t>() + r * urb, wr.data(), LAT);
                    for (uint32_t k = 0; k < LAT; ++k) wu_d[r * LAT + k] = wr[k];
                }
                for (size_t r = 0; r < (size_t)NE * LAT; ++r) {
                    hy4q::dequant_row(c.td, wd_b.as<uint8_t>() + r * drb, wr.data(), FF);
                    for (uint32_t k = 0; k < FF; ++k) wd_d[r * FF + k] = wr[k];
                }
                for (uint32_t t = 0; t < T; ++t) {
                    double xv[LAT];
                    for (uint32_t k = 0; k < LAT; ++k) xv[k] = hy4q::f16_to_f32(hy4q::f32_to_f16(x_b.as<float>()[t * LAT + k]));
                    for (uint32_t s = 0; s < TOPK; ++s) {
                        const uint32_t e = (uint32_t)h_ids[t * TOPK + s];
                        const double w = h_rw[t * TOPK + s];
                        double h_act[FF];
                        for (uint32_t f = 0; f < FF; ++f) {
                            double g = 0.0, u = 0.0;
                            for (uint32_t k = 0; k < LAT; ++k) {
                                g += xv[k] * wg_d[((size_t)e * FF + f) * LAT + k];
                                u += xv[k] * wu_d[((size_t)e * FF + f) * LAT + k];
                            }
                            g = std::min(g, (double)clamp_lim);
                            u = std::clamp(u, -(double)clamp_lim, (double)clamp_lim);
                            const double y = (g / (1.0 + std::exp(-g))) * u;
                            h_act[f] = hy4q::f16_to_f32(hy4q::f32_to_f16((float)y));
                        }
                        for (uint32_t d = 0; d < LAT; ++d) {
                            double acc = 0.0;
                            for (uint32_t f = 0; f < FF; ++f) acc += h_act[f] * wd_d[((size_t)e * LAT + d) * FF + f];
                            ref[(size_t)t * LAT + d] += w * acc;
                        }
                    }
                }

                const int bkts[3] = {64, 32, 16};
                mtl::Pipeline pg[3], pu[3], pd[3];
                for (int bi = 0; bi < 3; ++bi) {
                    pg[bi] = cx.pipeline(lib_m5, "hy4_v4_moe_mm_" + std::to_string(c.tg) + "_" + std::to_string(bkts[bi]));
                    pu[bi] = cx.pipeline(lib_m5, "hy4_v4_moe_upglu_" + std::to_string(c.tu) + "_" + std::to_string(bkts[bi]));
                    pd[bi] = cx.pipeline(lib_m5, "hy4_v4_moe_mm_" + std::to_string(c.td) + "_" + std::to_string(bkts[bi]));
                }
                mtl::Pipeline p_cb = cx.pipeline(lib_m5, "hy4_v4_mm_combine_f16");

                Hy4V4MoeMatArgs ga{0ull, gstr, (uint32_t)grb, LAT, FF, clamp_lim};
                Hy4V4MoeMatArgs ua{0ull, ustr, (uint32_t)urb, LAT, FF, clamp_lim};
                Hy4V4MoeMatArgs da{0ull, dstr, (uint32_t)drb, FF, LAT, clamp_lim};
                const size_t t_offs[3] = {0ull, 8ull * TCAP, 16ull * TCAP};
                const uint32_t gu_ind[3] = {4u * 4u, 7u * 4u, 10u * 4u};
                const uint32_t dn_ind[3] = {13u * 4u, 16u * 4u, 19u * 4u};
                std::vector<mtl::Dispatch> ds;
                for (int bi = 0; bi < 3; ++bi) {
                    mtl::Dispatch d; d.p = &pg[bi];
                    d.args = {mtl::Arg::B(wg_b), mtl::Arg::B(xs_b), mtl::Arg::B(gtmp_b), mtl::Arg::B(tiles_b, t_offs[bi]), mtl::Arg::V(ga)};
                    d.indirect = &meta_b; d.ind_off = gu_ind[bi]; d.tg[0] = 128; ds.push_back(d);
                }
                for (int bi = 0; bi < 3; ++bi) {
                    mtl::Dispatch d; d.p = &pu[bi];
                    d.args = {mtl::Arg::B(wu_b), mtl::Arg::B(xs_b), mtl::Arg::B(gtmp_b), mtl::Arg::B(hs_b), mtl::Arg::B(tiles_b, t_offs[bi]), mtl::Arg::V(ua)};
                    d.indirect = &meta_b; d.ind_off = gu_ind[bi]; d.tg[0] = 128; ds.push_back(d);
                }
                for (int bi = 0; bi < 3; ++bi) {
                    mtl::Dispatch d; d.p = &pd[bi];
                    d.args = {mtl::Arg::B(wd_b), mtl::Arg::B(hs_b), mtl::Arg::B(ye_b), mtl::Arg::B(tiles_b, t_offs[bi]), mtl::Arg::V(da)};
                    d.indirect = &meta_b; d.ind_off = dn_ind[bi]; d.tg[0] = 128; ds.push_back(d);
                }
                {
                    Hy4V4CombineArgs ca{LAT, TOPK, T, 3u};
                    mtl::Dispatch d; d.p = &p_cb;
                    d.args = {mtl::Arg::B(ye_b), mtl::Arg::B(pos_b), mtl::Arg::B(srt_w_b), mtl::Arg::B(yf32_b), mtl::Arg::B(yf16_b), mtl::Arg::V(ca)};
                    d.grid[0] = ((LAT / 4u) + 63u) / 64u; d.grid[1] = T; d.tg[0] = 64; ds.push_back(d);
                }
                const double ms = cx.run_graph(ds) * 1e3;
                double e32 = 0.0, e16 = 0.0, rmax = 1e-9;
                for (size_t i = 0; i < ref.size(); ++i) {
                    rmax = std::max(rmax, std::fabs(ref[i]));
                    e32 = std::max(e32, std::fabs((double)yf32_b.as<float>()[i] - ref[i]));
                    e16 = std::max(e16, std::fabs((double)hy4q::f16_to_f32(yf16_b.as<uint16_t>()[i]) - ref[i]));
                }
                const double rel32 = e32 / rmax;
                std::printf("  MoE Bucket MPP %-21s max_ref=%.2f err_f32=%.3e (rel=%.3e) err_f16=%.3e  %.3f ms\n",
                            c.name, rmax, e32, rel32, e16, ms);
                check(rel32 < 3e-3 && e16 / rmax < 5e-3, c.name);
                cx.free(wg_b); cx.free(wu_b); cx.free(wd_b);
            }
        }
        cx.free(ids_b); cx.free(rw_b); cx.free(x_b); cx.free(bcnt_b); cx.free(boff_b); cx.free(eoff_b);
        cx.free(tiles_b); cx.free(meta_b); cx.free(srt_tok_b); cx.free(srt_w_b); cx.free(pos_b);
        cx.free(xs_b); cx.free(gtmp_b); cx.free(ye_b); cx.free(hs_b); cx.free(yf32_b); cx.free(yf16_b);
    }

    // ---- Suite M5: Indexer Prefill Scorer (M1-M4 Causal Skip + M5 MPP) ----
    std::printf("\n[Suite M5] Indexer Prefill Scorer Parity (M1-M4 causal-skip + M5 MPP, n_pool=139, T=19)\n");
    {
        constexpr uint32_t DIM = 128u, H = 16u, NPOOL = 139u, T = 19u, KPOOL = 4u;
        std::mt19937 rng(55123u);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        mtl::Buffer iq_b = cx.alloc(4ull * T * H * DIM);
        mtl::Buffer pool_b = cx.alloc(2ull * (NPOOL + 64u) * DIM);
        mtl::Buffer w_b = cx.alloc(4ull * T * H);
        mtl::Buffer pos_b = cx.alloc(4ull * T);
        mtl::Buffer sc_b = cx.alloc(4ull * T * NPOOL);

        for (size_t i = 0; i < (size_t)T * H * DIM; ++i) iq_b.as<float>()[i] = dist(rng);
        for (size_t i = 0; i < (size_t)(NPOOL + 64u) * DIM; ++i) pool_b.as<uint16_t>()[i] = hy4q::f32_to_f16(dist(rng));
        for (size_t i = 0; i < (size_t)T * H; ++i) w_b.as<float>()[i] = std::fabs(dist(rng)) + 0.05f;
        // Start pos around pool 50 so pools > 60 exercise causal tile early-exit & partial causal masking!
        for (uint32_t t = 0; t < T; ++t) pos_b.as<int32_t>()[t] = 200 + (int32_t)t * 15;

        std::vector<double> ref((size_t)T * NPOOL, -std::numeric_limits<double>::infinity());
        for (uint32_t t = 0; t < T; ++t) {
            const int pt = pos_b.as<int32_t>()[t];
            for (uint32_t g = 0; g < NPOOL; ++g) {
                if ((int)(KPOOL * g + KPOOL - 1u) > pt) { ref[(size_t)t * NPOOL + g] = -INFINITY; continue; }
                double tot = 0.0;
                for (uint32_t h = 0; h < H; ++h) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < DIM; ++d)
                        dot += (double)iq_b.as<float>()[((size_t)t * H + h) * DIM + d] *
                               (double)hy4q::f16_to_f32(pool_b.as<uint16_t>()[(size_t)g * DIM + d]);
                    tot += std::max(dot, 0.0) * (double)w_b.as<float>()[(size_t)t * H + h];
                }
                ref[(size_t)t * NPOOL + g] = tot;
            }
        }

        ScoreArgs sa{DIM, H, NPOOL, T, KPOOL, H * DIM, DIM, H, NPOOL};
        auto check_sc = [&](const char* tag, int lib, const char* fn, uint32_t gx, uint32_t gy, uint32_t nth) {
            mtl::Pipeline p = cx.pipeline(lib, fn);
            mtl::Dispatch d; d.p = &p;
            d.args = {mtl::Arg::B(iq_b), mtl::Arg::B(pool_b), mtl::Arg::B(w_b), mtl::Arg::B(pos_b),
                      mtl::Arg::B(sc_b), mtl::Arg::V(sa)};
            d.grid[0] = gx; d.grid[1] = gy; d.tg[0] = nth;
            const double ms = cx.run_graph({d}) * 1e3;
            double merr = 0.0;
            bool inf_ok = true;
            for (size_t i = 0; i < ref.size(); ++i) {
                const float g = sc_b.as<float>()[i];
                if (std::isinf(ref[i])) { if (!(std::isinf(g) && g < 0.0f)) inf_ok = false; }
                else merr = std::max(merr, std::fabs((double)g - ref[i]));
            }
            std::printf("  %-26s max_err=%.3e  inf_ok=%d  %.3f ms\n", tag, merr, inf_ok ? 1 : 0, ms);
            check(inf_ok && merr < 8e-3, tag);
        };
        check_sc("hy4_v2_indexer_score_pf", lib_m3, "hy4_v2_indexer_score_pf_f16", (NPOOL + 31u) / 32u, (T + 3u) / 4u, 256);
        if (lib_m5 >= 0)
            check_sc("hy4_v4_idx_score_pf_mpp", lib_m5, "hy4_v4_idx_score_pf_mpp", (NPOOL + 63u) / 64u, (T + 3u) / 4u, 128);
        cx.free(iq_b); cx.free(pool_b); cx.free(w_b); cx.free(pos_b); cx.free(sc_b);
    }

    // ---- Suite M6: Fused Prefill iHC + Post-Norm HC-Post ----
    std::printf("\n[Suite M6] Fused Prefill iHC (T=19, F32 & Q8_0) + Post-Norm HC-Post Parity\n");
    {
        constexpr uint32_t T = 19u, E = 3072u, K = 4u * E;
        std::mt19937 rng(66111u);
        std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
        mtl::Buffer x_b = cx.alloc(4ull * T * K);
        mtl::Buffer fn_f32_b = cx.alloc(4ull * 8u * K);
        mtl::Buffer fn_q8_b = cx.alloc(8ull * hy4q::row_bytes(hy4q::Q8_0, K));
        mtl::Buffer sc_b = cx.alloc(4ull * 2u);
        mtl::Buffer base_b = cx.alloc(4ull * 8u);
        mtl::Buffer nw_b = cx.alloc(4ull * E);
        mtl::Buffer pre_b = cx.alloc(4ull * T * 4u);
        mtl::Buffer post_b = cx.alloc(4ull * T * 4u);
        mtl::Buffer of_b = cx.alloc(4ull * T * E);
        mtl::Buffer oh_b = cx.alloc(2ull * T * E);
        mtl::Buffer out_hc_b = cx.alloc(4ull * T * K);

        for (size_t i = 0; i < (size_t)T * K; ++i) x_b.as<float>()[i] = dist(rng);
        for (size_t i = 0; i < (size_t)8u * K; ++i) fn_f32_b.as<float>()[i] = dist(rng);
        fill_q8_0_rows(rng, fn_q8_b.as<uint8_t>(), 8u, K, 0.2f);
        sc_b.as<float>()[0] = 0.14f; sc_b.as<float>()[1] = 0.21f;
        for (int i = 0; i < 8; ++i) base_b.as<float>()[i] = -0.08f + 0.03f * i;
        for (uint32_t i = 0; i < E; ++i) nw_b.as<float>()[i] = 0.85f + dist(rng);

        auto test_hc = [&](const char* tag, int ftype, const mtl::Buffer& fn_b) {
            const uint32_t rb = (uint32_t)hy4q::row_bytes(ftype, K);
            mtl::Pipeline p = cx.pipeline(lib_m3, "hy4_v4_hc_pre_norm_pf_" + std::to_string(ftype));
            Hy4V4HcPrePfArgs ha{E, K, rb, T, 3u, 1e-5f, 1e-5f, 1e-4f, 2.0f};
            mtl::Dispatch d; d.p = &p;
            d.args = {mtl::Arg::B(x_b), mtl::Arg::B(fn_b), mtl::Arg::B(sc_b), mtl::Arg::B(base_b),
                      mtl::Arg::B(nw_b), mtl::Arg::B(pre_b), mtl::Arg::B(post_b), mtl::Arg::B(of_b),
                      mtl::Arg::B(oh_b), mtl::Arg::V(ha)};
            d.grid[0] = (T + 3u) / 4u; d.tg[0] = 256;
            const double ms = cx.run_graph({d}) * 1e3;

            std::vector<float> fn_deq(8ull * K);
            for (int r = 0; r < 8; ++r)
                hy4q::dequant_row(ftype, fn_b.as<uint8_t>() + (size_t)r * rb, fn_deq.data() + (size_t)r * K, K);
            double err_f32 = 0.0, err_f16 = 0.0, err_gate = 0.0;
            for (uint32_t t = 0; t < T; ++t) {
                const float* xt = x_b.as<float>() + (size_t)t * K;
                double ss = 0.0;
                for (uint32_t k = 0; k < K; ++k) ss += (double)xt[k] * xt[k];
                const double inv = 1.0 / std::sqrt(ss / K + 1e-5);
                double pr[4], po[4];
                for (int h = 0; h < 4; ++h) {
                    double d0 = 0.0, d1 = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        d0 += (double)xt[k] * fn_deq[(size_t)h * K + k];
                        d1 += (double)xt[k] * fn_deq[(size_t)(4 + h) * K + k];
                    }
                    pr[h] = 1.0 / (1.0 + std::exp(-(d0 * inv * sc_b.as<float>()[0] + base_b.as<float>()[h]))) + 1e-4;
                    po[h] = (1.0 / (1.0 + std::exp(-(d1 * inv * sc_b.as<float>()[1] + base_b.as<float>()[4 + h])))) * 2.0 + 1e-4;
                    err_gate = std::max(err_gate, std::fabs((double)pre_b.as<float>()[t * 4u + h] - pr[h]));
                    err_gate = std::max(err_gate, std::fabs((double)post_b.as<float>()[t * 4u + h] - po[h]));
                }
                std::vector<double> cr(E);
                double ss2 = 0.0;
                for (uint32_t i = 0; i < E; ++i) {
                    cr[i] = xt[i] * pr[0] + xt[E + i] * pr[1] + xt[2 * E + i] * pr[2] + xt[3 * E + i] * pr[3];
                    ss2 += cr[i] * cr[i];
                }
                const double inv2 = 1.0 / std::sqrt(ss2 / E + 1e-5);
                for (uint32_t i = 0; i < E; ++i) {
                    const double want = cr[i] * inv2 * nw_b.as<float>()[i];
                    err_f32 = std::max(err_f32, std::fabs((double)of_b.as<float>()[(size_t)t * E + i] - want));
                    err_f16 = std::max(err_f16, std::fabs((double)hy4q::f16_to_f32(oh_b.as<uint16_t>()[(size_t)t * E + i]) - want));
                }
            }
            std::printf("  %-24s err_gate=%.3e  err_f32=%.3e  err_f16=%.3e  %.3f ms\n",
                        tag, err_gate, err_f32, err_f16, ms);
            check(err_gate < 1e-4 && err_f32 < 1e-4 && err_f16 < 2.5e-3, tag);
        };
        test_hc("hc_pre_norm_pf (F32)",  hy4q::F32,  fn_f32_b);
        test_hc("hc_pre_norm_pf (Q8_0)", hy4q::Q8_0, fn_q8_b);

        // Post-Norm + HC-Post parity using of_b as y and post_b as post!
        mtl::Pipeline p_ph = cx.pipeline(lib_m3, "hy4_v4_post_norm_hc_post");
        Hy4V4PostHcArgs pha{E, K, E, 1e-5f};
        mtl::Dispatch dp; dp.p = &p_ph;
        dp.args = {mtl::Arg::B(of_b), mtl::Arg::B(nw_b), mtl::Arg::B(x_b), mtl::Arg::B(post_b),
                   mtl::Arg::B(out_hc_b), mtl::Arg::V(pha)};
        dp.grid[0] = T; dp.tg[0] = 256;
        const double ms_ph = cx.run_graph({dp}) * 1e3;
        double err_ph = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            const float* yt = of_b.as<float>() + (size_t)t * E;
            double ss = 0.0;
            for (uint32_t i = 0; i < E; ++i) ss += (double)yt[i] * yt[i];
            const double inv = 1.0 / std::sqrt(ss / E + 1e-5);
            for (uint32_t h = 0; h < 4; ++h) {
                const double pv = post_b.as<float>()[t * 4u + h];
                for (uint32_t i = 0; i < E; ++i) {
                    const double want = (double)x_b.as<float>()[(size_t)t * K + h * E + i] +
                                        ((double)yt[i] * inv * (double)nw_b.as<float>()[i]) * pv;
                    err_ph = std::max(err_ph, std::fabs((double)out_hc_b.as<float>()[(size_t)t * K + h * E + i] - want));
                }
            }
        }
        std::printf("  %-24s err=%.3e  %.3f ms\n", "post_norm_hc_post", err_ph, ms_ph);
        check(err_ph < 2e-5, "M6: hy4_v4_post_norm_hc_post parity");

        cx.free(x_b); cx.free(fn_f32_b); cx.free(fn_q8_b); cx.free(sc_b); cx.free(base_b);
        cx.free(nw_b); cx.free(pre_b); cx.free(post_b); cx.free(of_b); cx.free(oh_b); cx.free(out_hc_b);
    }
}
#endif

}  // namespace

int main() {
    std::printf("=== Hy4.1-Flash Metal v4 Prefill Turbo Verification Harness ===\n");
    suite_h1_strip_safety();
    suite_h2_telemetry();
#ifdef __APPLE__
    run_metal_gpu_suites();
#endif
    std::printf("\n=== SUMMARY: %d/%d checks passed (%d failed) ===\n", g_checks - g_fail, g_checks, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
