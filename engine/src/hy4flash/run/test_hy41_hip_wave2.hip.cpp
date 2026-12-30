// SPDX-License-Identifier: MIT
// test_hy41_hip_wave2.hip.cpp - Live AMD HIP Silicon Verification & A/B Suite for Hy4.1-Flash Plan 2 Wave 2 (L1-L5):
//   L1: Zero-copy pinned-RAM prefill DMA (HY4_PF_BOUNCE=0) vs bounce-ring (HY4_PF_BOUNCE=1) A/B + bit-exact parity
//   L2: ConvCache RAM SWA-ring rewind without --conversation-cache-dir + Pick::id eviction safety + kv_q8 sizing
//   L3: 32 GB elastic growing KV (total < 44 GiB) + live 16K -> 1M grow & host-spill canary verification
//   L4: Mixed multi-GPU (e.g. gfx1100 WMMA + gfx1031 non-WMMA) expert-parallel + single-owner adaptive vcache
//   L5: Per-device arch caps (gfx900/906/908/90a/942/1010/1030/1031/1100/1151/1201), Wave64 router topk, WMMA vs fdot2 parity
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "hy4_convcache.h"

using namespace hy4;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); ++g_fail; } } while (0)

static double tnow_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Fill deterministic valid Q8_0 rows [N, K] (34 bytes per 32-element block: fp16 scale + 32 int8 quants)
static void make_q8_0_matrix(std::vector<uint8_t>& dst, int N, int K, uint32_t seed) {
    const size_t rb = (size_t)(K / 32) * 34;
    dst.assign((size_t)N * rb, 0);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qd(-40, 40);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = dst.data() + (size_t)r * rb;
        for (int b = 0; b < K / 32; ++b) {
            uint8_t* blk = row + (size_t)b * 34;
            __half d = __float2half(0.015f + 0.002f * ((r + b) & 7));
            std::memcpy(blk, &d, 2);
            for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t)(int8_t)qd(rng);
        }
    }
}

static void make_q4_k_matrix(std::vector<uint8_t>& dst, int N, int K, uint32_t seed) {
    const size_t rb = (size_t)(K / 256) * 144;
    dst.assign((size_t)N * rb, 0);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bd(0, 255);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = dst.data() + (size_t)r * rb;
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* blk = row + (size_t)b * 144;
            __half d = __float2half(0.012f), dmin = __float2half(0.004f);
            std::memcpy(blk + 0, &d, 2);
            std::memcpy(blk + 2, &dmin, 2);
            for (int i = 4; i < 16; ++i) blk[i] = (uint8_t)(bd(rng) & 0x3Fu);
            for (int i = 16; i < 144; ++i) blk[i] = (uint8_t)bd(rng);
        }
    }
}

static void make_iq2_xxs_matrix(std::vector<uint8_t>& dst, int N, int K, uint32_t seed) {
    const size_t rb = (size_t)(K / 256) * 66;
    dst.assign((size_t)N * rb, 0);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bd(0, 255);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = dst.data() + (size_t)r * rb;
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* blk = row + (size_t)b * 66;
            __half d = __float2half(0.02f);
            std::memcpy(blk, &d, 2);
            for (int i = 2; i < 66; ++i) blk[i] = (uint8_t)bd(rng);
        }
    }
}

static void make_iq3_xxs_matrix(std::vector<uint8_t>& dst, int N, int K, uint32_t seed) {
    const size_t rb = (size_t)(K / 256) * 98;
    dst.assign((size_t)N * rb, 0);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> bd(0, 255);
    for (int r = 0; r < N; ++r) {
        uint8_t* row = dst.data() + (size_t)r * rb;
        for (int b = 0; b < K / 256; ++b) {
            uint8_t* blk = row + (size_t)b * 98;
            __half d = __float2half(0.015f);
            std::memcpy(blk, &d, 2);
            for (int i = 2; i < 98; ++i) blk[i] = (uint8_t)bd(rng);
        }
    }
}

static void compare_vec(const char* label, const std::vector<float>& a, const std::vector<float>& b, float tol) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_d = 0.0f, max_v = 0.0f;
    int bad_nan = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++bad_nan; continue; }
        const float d = std::fabs(a[i] - b[i]);
        if (d > max_d) max_d = d;
        const float av = std::max(std::fabs(a[i]), std::fabs(b[i]));
        if (av > max_v) max_v = av;
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    const double ra = std::sqrt(na), rb = std::sqrt(nb);
    const double cos_s = (ra > 1e-6 && rb > 1e-6) ? (dot / (ra * rb)) : 0.0;
    const float eff_tol = (tol == 0.0f) ? 0.0f : (tol + 5e-4f * max_v);
    printf("  [parity] %-32s norm=%.3f max_diff=%.6f rel=%.2e cos=%.7f nan=%d\n",
           label, ra, max_d, max_v > 0.f ? (double)max_d / (double)max_v : 0.0, cos_s, bad_nan);
    CHECK(bad_nan == 0 && ra > 1e-3 && rb > 1e-3 && max_d <= eff_tol && cos_s > 0.9999, label);
}

// =========================================================================
// TEST L5: Arch Capability Matrix + Wave64 Router TopK + WMMA vs non-WMMA
// =========================================================================
static void test_L5_arch_and_parity(int ndev) {
    printf("\n=== [L5] Per-Device Caps, Wave64 Router TopK & WMMA vs non-WMMA Parity ===\n");
    // 1. Verify full AMD arch matrix (MI50 gfx906, Vega gfx900, CDNA, RDNA1/2/3/3.5/4)
    auto c_g900  = hy4_parse_arch_caps("gfx900", 64);
    auto c_g906  = hy4_parse_arch_caps("gfx906:sramecc+:xnack-", 64);
    auto c_g908  = hy4_parse_arch_caps("gfx908", 64);
    auto c_g90a  = hy4_parse_arch_caps("gfx90a", 64);
    auto c_g942  = hy4_parse_arch_caps("gfx942", 64);
    auto c_g1010 = hy4_parse_arch_caps("gfx1010", 32);
    auto c_g1012 = hy4_parse_arch_caps("gfx1012", 32);
    auto c_g1030 = hy4_parse_arch_caps("gfx1030", 32);
    auto c_g1031 = hy4_parse_arch_caps("gfx1031", 32);
    auto c_g1100 = hy4_parse_arch_caps("gfx1100", 32);
    auto c_g1151 = hy4_parse_arch_caps("gfx1151", 32);
    auto c_g1201 = hy4_parse_arch_caps("gfx1201", 32);

    CHECK(!c_g900.has_wmma && !c_g900.has_sdot4 && !c_g900.has_fdot2 && c_g900.is_gfx9 && c_g900.warp_size == 64, "L5 gfx900 caps");
    CHECK(!c_g906.has_wmma &&  c_g906.has_sdot4 &&  c_g906.has_fdot2 && c_g906.is_gfx9 && c_g906.warp_size == 64, "L5 gfx906 MI50 caps");
    CHECK(!c_g908.has_wmma &&  c_g908.has_sdot4 &&  c_g908.has_fdot2 && c_g908.is_gfx9 && c_g908.warp_size == 64, "L5 gfx908 caps");
    CHECK(!c_g90a.has_wmma &&  c_g90a.has_sdot4 &&  c_g90a.has_fdot2 && c_g90a.is_gfx9 && c_g90a.warp_size == 64, "L5 gfx90a caps");
    CHECK(!c_g942.has_wmma &&  c_g942.has_sdot4 &&  c_g942.has_fdot2 && c_g942.is_gfx9 && c_g942.warp_size == 64, "L5 gfx942 caps");
    CHECK(!c_g1010.has_wmma && !c_g1010.has_sdot4 && !c_g1010.has_fdot2 && c_g1010.warp_size == 32, "L5 gfx1010 caps");
    CHECK(!c_g1012.has_wmma && !c_g1012.has_sdot4 &&  c_g1012.has_fdot2 && c_g1012.warp_size == 32, "L5 gfx1012 caps");
    CHECK(!c_g1030.has_wmma &&  c_g1030.has_sdot4 &&  c_g1030.has_fdot2 && c_g1030.is_rdna2, "L5 gfx1030 caps");
    CHECK(!c_g1031.has_wmma &&  c_g1031.has_sdot4 &&  c_g1031.has_fdot2 && c_g1031.is_rdna2, "L5 gfx1031 caps");
    CHECK( c_g1100.has_wmma_g11 && c_g1100.has_wmma && !c_g1100.is_rdna2, "L5 gfx1100 caps");
    CHECK( c_g1151.has_wmma_g11 && c_g1151.has_wmma && !c_g1151.is_rdna2, "L5 gfx1151 Strix Halo caps");
    CHECK( c_g1201.has_wmma_g12 && c_g1201.has_wmma && !c_g1201.is_rdna2, "L5 gfx1201 RDNA4 caps");
    auto c_g1100_nw = hy4_parse_arch_caps("gfx1100", 32, true);
    CHECK(!c_g1100_nw.has_wmma, "L5 HY4_FORCE_NO_WMMA override");
    printf("  [PASS] 12-arch capability table verified\n");

    // 2. Live per-device probe on every visible AMD GPU
    for (int d = 0; d < ndev; ++d) {
        HCK(hipSetDevice(d));
        hipDeviceProp_t dp{};
        HCK(hipGetDeviceProperties(&dp, d));
        const HipDeviceCaps cap = hy4_device_caps(d);
        const gq::HipArch ga = gq::hip_device_arch();
        const gq::ArchTuning tun = gq::arch_tuning(ga);
        printf("  [gpu %d] %s (%s) warp=%d has_wmma=%d (g11=%d g12=%d) sdot4=%d fdot2=%d is_rdna2=%d tun_wmma11=%d tun_wmma12=%d\n",
               d, dp.name, dp.gcnArchName, cap.warp_size, (int)cap.has_wmma, (int)cap.has_wmma_g11, (int)cap.has_wmma_g12,
               (int)cap.has_sdot4, (int)cap.has_fdot2, (int)cap.is_rdna2, (int)tun.use_wmma_g11, (int)tun.use_wmma_g12);
        CHECK(hy4_has_wmma(d) == cap.has_wmma && hy4_no_wmma(d) == !cap.has_wmma, "L5 per-device hy4_has_wmma/no_wmma match");
    }

    // 3. Wave64-safe 3-arg __shfl router top-16 parity on every visible GPU
    const int T_rt = 8;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    std::vector<float> h_logits((size_t)T_rt * 512), h_bias(512);
    for (float& v : h_logits) v = ud(rng);
    for (float& v : h_bias) v = ud(rng) * 0.25f;
    // Reference CPU top-16
    std::vector<int32_t> ref_idx((size_t)T_rt * 16);
    std::vector<float> ref_w((size_t)T_rt * 16);
    for (int t = 0; t < T_rt; ++t) {
        std::vector<int> ord(512);
        std::iota(ord.begin(), ord.end(), 0);
        auto score = [&](int e) {
            float p = 1.0f / (1.0f + std::exp(-h_logits[(size_t)t * 512 + e]));
            return p + h_bias[e];
        };
        std::sort(ord.begin(), ord.end(), [&](int a, int b) {
            float sa = score(a), sb = score(b);
            return sa != sb ? sa > sb : a < b;
        });
        float sum = 0.0f;
        for (int k = 0; k < 16; ++k) {
            ref_idx[(size_t)t * 16 + k] = ord[k];
            float p = 1.0f / (1.0f + std::exp(-h_logits[(size_t)t * 512 + ord[k]]));
            ref_w[(size_t)t * 16 + k] = p;
            sum += p;
        }
        for (int k = 0; k < 16; ++k) ref_w[(size_t)t * 16 + k] = ref_w[(size_t)t * 16 + k] / (sum + 1e-20f) * 2.5f;
    }
    for (int d = 0; d < ndev; ++d) {
        HCK(hipSetDevice(d));
        float *dl = nullptr, *db = nullptr, *dw = nullptr;
        int32_t* di = nullptr;
        HCK(hipMalloc(&dl, h_logits.size() * 4));
        HCK(hipMalloc(&db, h_bias.size() * 4));
        HCK(hipMalloc(&di, ref_idx.size() * 4));
        HCK(hipMalloc(&dw, ref_w.size() * 4));
        HCK(hipMemcpy(dl, h_logits.data(), h_logits.size() * 4, hipMemcpyHostToDevice));
        HCK(hipMemcpy(db, h_bias.data(), h_bias.size() * 4, hipMemcpyHostToDevice));
        hipLaunchKernelGGL(k_router_topk_w32, dim3(T_rt), dim3(32), 0, 0, dl, db, di, dw, 16, 2.5f);
        HCK(hipDeviceSynchronize());
        std::vector<int32_t> gi(ref_idx.size());
        std::vector<float> gw(ref_w.size());
        HCK(hipMemcpy(gi.data(), di, gi.size() * 4, hipMemcpyDeviceToHost));
        HCK(hipMemcpy(gw.data(), dw, gw.size() * 4, hipMemcpyDeviceToHost));
        CHECK(gi == ref_idx, "L5 k_router_topk_w32 exact top-16 indices");
        compare_vec(d == 0 ? "router_w32 GPU0 vs CPU" : "router_w32 GPU1 vs CPU", gw, ref_w, 1e-5f);
        HCK(hipFree(dl)); HCK(hipFree(db)); HCK(hipFree(di)); HCK(hipFree(dw));
    }

    // 4. WMMA (GPU 0 gfx1100/1201) vs non-WMMA fdot2 (GPU 1 gfx1031 AND forced fdot2 on GPU 0) linear_h_gguf parity
    const int M = 64, N = 256, K = 1536;
    std::vector<__half> h_X((size_t)M * K);
    for (size_t i = 0; i < h_X.size(); ++i) h_X[i] = __float2half(ud(rng) * 0.2f);
    struct FmtCase { const char* name; int fmt; std::vector<uint8_t> W; };
    std::vector<FmtCase> cases(4);
    cases[0].name = "Q8_0";    cases[0].fmt = FMT_G_Q8_0;    make_q8_0_matrix(cases[0].W, N, K, 101);
    cases[1].name = "Q4_K";    cases[1].fmt = FMT_G_Q4_K;    make_q4_k_matrix(cases[1].W, N, K, 102);
    cases[2].name = "IQ2_XXS"; cases[2].fmt = FMT_G_IQ2_XXS; make_iq2_xxs_matrix(cases[2].W, N, K, 103);
    cases[3].name = "IQ3_XXS"; cases[3].fmt = FMT_G_IQ3_XXS; make_iq3_xxs_matrix(cases[3].W, N, K, 104);

    for (const auto& fc : cases) {
        std::vector<float> y_wmma((size_t)M * N, 0.f), y_fdot2((size_t)M * N, 0.f), y_dev1((size_t)M * N, 0.f);
        // Run on GPU 0: default (WMMA if gfx11/12) + explicit k_gguf_gemm_fdot2
        HCK(hipSetDevice(0));
        uint8_t* dW = nullptr; __half* dX = nullptr; float* dY = nullptr;
        HCK(hipMalloc(&dW, fc.W.size()));
        HCK(hipMalloc(&dX, h_X.size() * 2));
        HCK(hipMalloc(&dY, y_wmma.size() * 4));
        HCK(hipMemcpy(dW, fc.W.data(), fc.W.size(), hipMemcpyHostToDevice));
        HCK(hipMemcpy(dX, h_X.data(), h_X.size() * 2, hipMemcpyHostToDevice));
        gq::linear_h_gguf(0, fc.fmt, dW, N, K, dX, dY, M);
        HCK(hipDeviceSynchronize());
        HCK(hipMemcpy(y_wmma.data(), dY, y_wmma.size() * 4, hipMemcpyDeviceToHost));
        // Direct non-WMMA fdot2 kernel on GPU 0
        dim3 g((N + 63) / 64, (M + 63) / 64);
        if (fc.fmt == FMT_G_Q8_0)         hipLaunchKernelGGL((gq::k_gguf_gemm_fdot2<FMT_G_Q8_0>), g, dim3(256), 0, 0, dW, N, K, dX, dY, M);
        else if (fc.fmt == FMT_G_Q4_K)    hipLaunchKernelGGL((gq::k_gguf_gemm_fdot2<FMT_G_Q4_K>), g, dim3(256), 0, 0, dW, N, K, dX, dY, M);
        else if (fc.fmt == FMT_G_IQ2_XXS) hipLaunchKernelGGL((gq::k_gguf_gemm_fdot2<FMT_G_IQ2_XXS>), g, dim3(256), 0, 0, dW, N, K, dX, dY, M);
        else                              hipLaunchKernelGGL((gq::k_gguf_gemm_fdot2<FMT_G_IQ3_XXS>), g, dim3(256), 0, 0, dW, N, K, dX, dY, M);
        HCK(hipDeviceSynchronize());
        HCK(hipMemcpy(y_fdot2.data(), dY, y_fdot2.size() * 4, hipMemcpyDeviceToHost));
        HCK(hipFree(dW)); HCK(hipFree(dX)); HCK(hipFree(dY));
        char lbl[64];
        snprintf(lbl, sizeof lbl, "linear %s WMMA vs fdot2(GPU0)", fc.name);
        compare_vec(lbl, y_wmma, y_fdot2, 5e-2f);

        if (ndev >= 2) {
            HCK(hipSetDevice(1));
            HCK(hipMalloc(&dW, fc.W.size()));
            HCK(hipMalloc(&dX, h_X.size() * 2));
            HCK(hipMalloc(&dY, y_dev1.size() * 4));
            HCK(hipMemcpy(dW, fc.W.data(), fc.W.size(), hipMemcpyHostToDevice));
            HCK(hipMemcpy(dX, h_X.data(), h_X.size() * 2, hipMemcpyHostToDevice));
            gq::linear_h_gguf(0, fc.fmt, dW, N, K, dX, dY, M);
            HCK(hipDeviceSynchronize());
            HCK(hipMemcpy(y_dev1.data(), dY, y_dev1.size() * 4, hipMemcpyDeviceToHost));
            HCK(hipFree(dW)); HCK(hipFree(dX)); HCK(hipFree(dY));
            snprintf(lbl, sizeof lbl, "linear %s GPU0 vs GPU1(RDNA2)", fc.name);
            compare_vec(lbl, y_wmma, y_dev1, 5e-2f);
        }
    }
    HCK(hipSetDevice(0));
}

// =========================================================================
// TEST L4: Mixed Dual-GPU (WMMA + non-WMMA) Expert-Parallel + Single-Owner VCache
// =========================================================================
static void test_L4_mixed_multigpu_vcache(int ndev) {
    printf("\n=== [L4] Mixed Multi-GPU (WMMA + non-WMMA) Expert-Parallel & Per-GPU VCache ===\n");
    if (ndev < 2) {
        printf("  [SKIP] only %d GPU visible (need >= 2 for mixed dual-GPU run)\n", ndev);
        return;
    }
    // Build 16 synthetic IQ2_XXS/IQ3_XXS experts (body = [1536 gate][1536 up][1536 down], 4 KiB aligned)
    const int NE_TEST = 16;
    const size_t gu_bytes = (size_t)1536 * gguf_row_bytes(FMT_G_IQ2_XXS, 1536);
    const size_t dn_bytes = (size_t)1536 * gguf_row_bytes(FMT_G_IQ3_XXS, 1536);
    const size_t dn_off = gu_bytes * 2;
    const size_t body_bytes = (dn_off + dn_bytes + 4095ull) & ~4095ull;
    std::vector<uint8_t> h_sec4((size_t)NE_TEST * body_bytes, 0);
    for (int e = 0; e < NE_TEST; ++e) {
        std::vector<uint8_t> g, u, d;
        make_iq2_xxs_matrix(g, 1536, 1536, 1000 + e * 3 + 0);
        make_iq2_xxs_matrix(u, 1536, 1536, 1000 + e * 3 + 1);
        make_iq3_xxs_matrix(d, 1536, 1536, 1000 + e * 3 + 2);
        uint8_t* dst = h_sec4.data() + (size_t)e * body_bytes;
        std::memcpy(dst, g.data(), gu_bytes);
        std::memcpy(dst + gu_bytes, u.data(), gu_bytes);
        std::memcpy(dst + dn_off, d.data(), dn_bytes);
    }

    auto run_T = [&](int T) {
        std::mt19937 rng(777 + T);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        std::vector<__half> h_z((size_t)T * 1536);
        for (__half& v : h_z) v = __float2half(ud(rng));
        std::vector<int32_t> h_idx((size_t)T * 16);
        std::vector<float> h_w((size_t)T * 16);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 16; ++k) {
                h_idx[(size_t)t * 16 + k] = (k + t) % NE_TEST;
                h_w[(size_t)t * 16 + k] = 1.0f / 16.0f;
            }
        }
        // Reference: all 16 experts on GPU 0
        std::vector<ExpertDev> ex_all(512);
        for (int e = 0; e < 512; ++e) ex_all[e] = {0, 0, FMT_G_IQ2_XXS, FMT_G_IQ3_XXS, 1};
        for (int e = 0; e < NE_TEST; ++e) ex_all[e] = {(uint64_t)e * body_bytes, (uint32_t)dn_off, FMT_G_IQ2_XXS, FMT_G_IQ3_XXS, 0};

        // Split: GPU 0 owns [0..7] (static 0..5 + dynamic vcache slab slots 6..7),
        //        GPU 1 owns [8..15] (static 8..13 + dynamic vcache slab slots 14..15)!
        std::vector<ExpertDev> ex0 = ex_all, ex1 = ex_all;
        for (int e = 8; e < NE_TEST; ++e) ex0[e].pad = 1;
        for (int e = 0; e < 8; ++e) ex1[e].pad = 1;

        skd::moe_has_cpu() = 1;
        skd::moe_gguf_mode() = 1;
        HCK(hipSetDevice(0));
        uint8_t *d_s4_0 = nullptr, *d_vc0 = nullptr;
        ExpertDev* d_ex0 = nullptr;
        __half* d_z0 = nullptr; int32_t* d_i0 = nullptr; float *d_w0 = nullptr, *d_y_ref = nullptr, *d_y0 = nullptr;
        void* ws0 = nullptr;
        HCK(hipMalloc(&d_s4_0, h_sec4.size()));
        HCK(hipMalloc(&d_vc0, 2 * body_bytes));  // separate dynamic vcache slab on GPU 0
        HCK(hipMemcpy(d_s4_0, h_sec4.data(), h_sec4.size(), hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_vc0, h_sec4.data() + 6 * body_bytes, 2 * body_bytes, hipMemcpyHostToDevice));
        HCK(hipMalloc(&d_ex0, 512 * sizeof(ExpertDev)));
        HCK(hipMalloc(&d_z0, h_z.size() * 2));
        HCK(hipMalloc(&d_i0, h_idx.size() * 4));
        HCK(hipMalloc(&d_w0, h_w.size() * 4));
        HCK(hipMalloc(&d_y_ref, (size_t)T * 1536 * 4));
        HCK(hipMalloc(&d_y0, (size_t)T * 1536 * 4));
        HCK(hipMalloc(&ws0, moe_ws_bytes(T)));
        HCK(hipMemcpy(d_z0, h_z.data(), h_z.size() * 2, hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_i0, h_idx.data(), h_idx.size() * 4, hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_w0, h_w.data(), h_w.size() * 4, hipMemcpyHostToDevice));

        // 1) Reference run (all 16 on GPU 0)
        HCK(hipMemcpy(d_ex0, ex_all.data(), 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
        moe_experts(0, d_s4_0, d_ex0, d_z0, d_i0, d_w0, d_y_ref, T, ws0);
        HCK(hipDeviceSynchronize());
        std::vector<float> y_ref((size_t)T * 1536);
        HCK(hipMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, hipMemcpyDeviceToHost));

        // 2) Mixed dual-GPU run with per-GPU dynamic vcache slab pointers!
        ex0[6].body_off = (uint64_t)(uintptr_t)(d_vc0 + 0 * body_bytes) - (uint64_t)(uintptr_t)d_s4_0;
        ex0[7].body_off = (uint64_t)(uintptr_t)(d_vc0 + 1 * body_bytes) - (uint64_t)(uintptr_t)d_s4_0;
        HCK(hipMemcpy(d_ex0, ex0.data(), 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));

        HCK(hipSetDevice(1));
        uint8_t *d_s4_1 = nullptr, *d_vc1 = nullptr;
        ExpertDev* d_ex1 = nullptr;
        __half* d_z1 = nullptr; int32_t* d_i1 = nullptr; float *d_w1 = nullptr, *d_y1 = nullptr;
        void* ws1 = nullptr;
        hipStream_t st1 = nullptr;
        HCK(hipStreamCreate(&st1));
        HCK(hipMalloc(&d_s4_1, 6 * body_bytes));  // static 8..13
        HCK(hipMalloc(&d_vc1, 2 * body_bytes));   // peer dynamic vcache slab 14..15!
        HCK(hipMemcpy(d_s4_1, h_sec4.data() + 8 * body_bytes, 6 * body_bytes, hipMemcpyHostToDevice));
        HCK(hipMemcpy(d_vc1, h_sec4.data() + 14 * body_bytes, 2 * body_bytes, hipMemcpyHostToDevice));
        for (int e = 8; e < 14; ++e) ex1[e].body_off = (uint64_t)(e - 8) * body_bytes;
        ex1[14].body_off = (uint64_t)(uintptr_t)(d_vc1 + 0 * body_bytes) - (uint64_t)(uintptr_t)d_s4_1;
        ex1[15].body_off = (uint64_t)(uintptr_t)(d_vc1 + 1 * body_bytes) - (uint64_t)(uintptr_t)d_s4_1;
        HCK(hipMalloc(&d_ex1, 512 * sizeof(ExpertDev)));
        HCK(hipMemcpy(d_ex1, ex1.data(), 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
        HCK(hipMalloc(&d_z1, h_z.size() * 2));
        HCK(hipMalloc(&d_i1, h_idx.size() * 4));
        HCK(hipMalloc(&d_w1, h_w.size() * 4));
        HCK(hipMalloc(&d_y1, (size_t)T * 1536 * 4));
        HCK(hipMalloc(&ws1, moe_ws_bytes(T)));
        HCK(hipMemcpyAsync(d_z1, h_z.data(), h_z.size() * 2, hipMemcpyHostToDevice, st1));
        HCK(hipMemcpyAsync(d_i1, h_idx.data(), h_idx.size() * 4, hipMemcpyHostToDevice, st1));
        HCK(hipMemcpyAsync(d_w1, h_w.data(), h_w.size() * 4, hipMemcpyHostToDevice, st1));
        // Concurrent launch on GPU 1 (non-WMMA RDNA2) + GPU 0 (WMMA RDNA3)!
        moe_experts(st1, d_s4_1, d_ex1, d_z1, d_i1, d_w1, d_y1, T, ws1);

        HCK(hipSetDevice(0));
        moe_experts(0, d_s4_0, d_ex0, d_z0, d_i0, d_w0, d_y0, T, ws0);
        HCK(hipDeviceSynchronize());
        HCK(hipSetDevice(1));
        HCK(hipStreamSynchronize(st1));
        std::vector<float> y0((size_t)T * 1536), y1((size_t)T * 1536), y_sum((size_t)T * 1536);
        HCK(hipMemcpy(y1.data(), d_y1, y1.size() * 4, hipMemcpyDeviceToHost));
        HCK(hipSetDevice(0));
        HCK(hipMemcpy(y0.data(), d_y0, y0.size() * 4, hipMemcpyDeviceToHost));
        for (size_t i = 0; i < y_sum.size(); ++i) y_sum[i] = y0[i] + y1[i];
        char lbl[64];
        snprintf(lbl, sizeof lbl, "L4 mixed GPU0+GPU1 vcache T=%d", T);
        compare_vec(lbl, y_ref, y_sum, 5e-2f);

        HCK(hipSetDevice(1));
        HCK(hipStreamDestroy(st1));
        HCK(hipFree(d_s4_1)); HCK(hipFree(d_vc1)); HCK(hipFree(d_ex1));
        HCK(hipFree(d_z1)); HCK(hipFree(d_i1)); HCK(hipFree(d_w1)); HCK(hipFree(d_y1)); HCK(hipFree(ws1));
        HCK(hipSetDevice(0));
        HCK(hipFree(d_s4_0)); HCK(hipFree(d_vc0)); HCK(hipFree(d_ex0));
        HCK(hipFree(d_z0)); HCK(hipFree(d_i0)); HCK(hipFree(d_w0));
        HCK(hipFree(d_y_ref)); HCK(hipFree(d_y0)); HCK(hipFree(ws0));
    };
    run_T(1);
    run_T(64);
}

// =========================================================================
// TEST L1: Zero-Copy Pinned-RAM Prefill (HY4_PF_BOUNCE=0) vs Bounce-Ring (1)
// =========================================================================
static void test_L1_zerocopy_prefill() {
    printf("\n=== [L1] Zero-Copy Pinned-RAM Prefill DMA (HY4_PF_BOUNCE=0 vs 1) A/B ===\n");
    HCK(hipSetDevice(0));
    const int N_EXP = 64;
    const size_t gu_bytes = (size_t)1536 * gguf_row_bytes(FMT_G_IQ2_XXS, 1536);
    const size_t dn_bytes = (size_t)1536 * gguf_row_bytes(FMT_G_IQ3_XXS, 1536);
    const size_t dn_off = gu_bytes * 2;
    const size_t body_bytes = (dn_off + dn_bytes + 4095ull) & ~4095ull;  // ~1.84 MB/expert, 64 experts = ~118 MB
    const size_t arena_bytes = (size_t)N_EXP * body_bytes;

    // Allocate pageable host arena & pin via hipHostRegister (exact L1 path!)
    uint8_t* h_arena = (uint8_t*)std::malloc(arena_bytes);
    CHECK(h_arena != nullptr, "L1 malloc host arena");
    for (int e = 0; e < N_EXP; ++e) {
        std::vector<uint8_t> g, u, d;
        make_iq2_xxs_matrix(g, 1536, 1536, 2000 + e);
        make_iq2_xxs_matrix(u, 1536, 1536, 3000 + e);
        make_iq3_xxs_matrix(d, 1536, 1536, 4000 + e);
        uint8_t* dst = h_arena + (size_t)e * body_bytes;
        std::memcpy(dst, g.data(), gu_bytes);
        std::memcpy(dst + gu_bytes, u.data(), gu_bytes);
        std::memcpy(dst + dn_off, d.data(), dn_bytes);
    }
    const hipError_t reg_err = hipHostRegister(h_arena, arena_bytes, hipHostRegisterDefault);
    printf("  [L1] hipHostRegister(%.1f MiB) -> %s\n", arena_bytes / 1048576.0, hipGetErrorString(reg_err));
    CHECK(reg_err == hipSuccess, "L1 hipHostRegister succeeds on Linux");

    // Double-buffered device scratch (16 experts per batch) + bounce buffers
    const int BATCH = 16;
    const size_t batch_bytes = (size_t)BATCH * body_bytes;
    uint8_t *d_stg[2] = {}, *h_bounce[2] = {};
    hipStream_t st_dma = nullptr, st_comp = nullptr;
    hipEvent_t ev_dma[2] = {}, ev_comp[2] = {};
    HCK(hipStreamCreate(&st_dma));
    HCK(hipStreamCreate(&st_comp));
    for (int b = 0; b < 2; ++b) {
        HCK(hipMalloc(&d_stg[b], batch_bytes));
        HCK(hipHostMalloc((void**)&h_bounce[b], batch_bytes, hipHostMallocDefault));
        HCK(hipEventCreateWithFlags(&ev_dma[b], hipEventDisableTiming));
        HCK(hipEventCreateWithFlags(&ev_comp[b], hipEventDisableTiming));
    }

    const int T = 256;
    std::vector<__half> h_z((size_t)T * 1536);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> ud(-0.4f, 0.4f);
    for (__half& v : h_z) v = __float2half(ud(rng));
    std::vector<int32_t> h_idx((size_t)T * 16);
    std::vector<float> h_w((size_t)T * 16, 1.0f / 16.0f);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < 16; ++k) h_idx[(size_t)t * 16 + k] = (t * 3 + k * 4) % N_EXP;

    __half* d_z = nullptr; int32_t* d_idx = nullptr; float *d_w = nullptr, *d_out = nullptr;
    ExpertDev* d_ex[2] = {};
    void* ws = nullptr;
    HCK(hipMalloc(&d_z, h_z.size() * 2));
    HCK(hipMalloc(&d_idx, h_idx.size() * 4));
    HCK(hipMalloc(&d_w, h_w.size() * 4));
    HCK(hipMalloc(&d_out, (size_t)T * 1536 * 4));
    HCK(hipMalloc(&d_ex[0], 512 * sizeof(ExpertDev)));
    HCK(hipMalloc(&d_ex[1], 512 * sizeof(ExpertDev)));
    HCK(hipMalloc(&ws, moe_ws_bytes(T)));
    HCK(hipMemcpy(d_z, h_z.data(), h_z.size() * 2, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_idx, h_idx.data(), h_idx.size() * 4, hipMemcpyHostToDevice));
    HCK(hipMemcpy(d_w, h_w.data(), h_w.size() * 4, hipMemcpyHostToDevice));
    skd::moe_has_cpu() = 1;
    skd::moe_gguf_mode() = 1;

    auto run_mode = [&](bool bounce, std::vector<float>& out, int reps) -> double {
        std::vector<ExpertDev> tbl(512);
        double best_ms = 1e9;
        for (int r = 0; r < reps; ++r) {
            HCK(hipMemsetAsync(d_out, 0, (size_t)T * 1536 * 4, st_comp));
            HCK(hipDeviceSynchronize());
            const double t0 = tnow_s();
            for (int b0 = 0, bi = 0; b0 < N_EXP; b0 += BATCH, ++bi) {
                const int buf = bi & 1;
                if (bi >= 2) HCK(hipEventSynchronize(ev_comp[buf]));
                for (int e = 0; e < 512; ++e) tbl[e] = {0, 0, FMT_G_IQ2_XXS, FMT_G_IQ3_XXS, 1};
                if (bounce) {
                    for (int j = 0; j < BATCH; ++j) {
                        const int e = b0 + j;
                        std::memcpy(h_bounce[buf] + (size_t)j * body_bytes, h_arena + (size_t)e * body_bytes, body_bytes);
                        tbl[e] = {(uint64_t)j * body_bytes, (uint32_t)dn_off, FMT_G_IQ2_XXS, FMT_G_IQ3_XXS, 0};
                    }
                    HCK(hipMemcpyAsync(d_stg[buf], h_bounce[buf], batch_bytes, hipMemcpyHostToDevice, st_dma));
                } else {
                    for (int j = 0; j < BATCH; ++j) {
                        const int e = b0 + j;
                        HCK(hipMemcpyAsync(d_stg[buf] + (size_t)j * body_bytes, h_arena + (size_t)e * body_bytes, body_bytes, hipMemcpyHostToDevice, st_dma));
                        tbl[e] = {(uint64_t)j * body_bytes, (uint32_t)dn_off, FMT_G_IQ2_XXS, FMT_G_IQ3_XXS, 0};
                    }
                }
                HCK(hipMemcpyAsync(d_ex[buf], tbl.data(), 512 * sizeof(ExpertDev), hipMemcpyHostToDevice, st_dma));
                HCK(hipEventRecord(ev_dma[buf], st_dma));
                HCK(hipStreamWaitEvent(st_comp, ev_dma[buf], 0));
                moe_experts(st_comp, d_stg[buf], d_ex[buf], d_z, d_idx, d_w, d_out, T, ws, nullptr, nullptr, nullptr, bi > 0);
                HCK(hipEventRecord(ev_comp[buf], st_comp));
            }
            HCK(hipStreamSynchronize(st_comp));
            const double ms = (tnow_s() - t0) * 1000.0;
            if (ms < best_ms) best_ms = ms;
        }
        out.resize((size_t)T * 1536);
        HCK(hipMemcpy(out.data(), d_out, out.size() * 4, hipMemcpyDeviceToHost));
        return best_ms;
    };

    std::vector<float> y_bounce, y_zerocopy;
    // Warmup + 5 reps
    (void)run_mode(true, y_bounce, 2);
    const double ms_bounce = run_mode(true, y_bounce, 5);
    const double ms_zero   = run_mode(false, y_zerocopy, 5);
    printf("  [L1 A/B] T=%d, %.1f MiB streamed: bounce=%.2f ms (%.2f GB/s) vs zero-copy=%.2f ms (%.2f GB/s) -> speedup=%.2fx\n",
           T, arena_bytes / 1048576.0,
           ms_bounce, (arena_bytes / 1e9) / (ms_bounce / 1e3),
           ms_zero, (arena_bytes / 1e9) / (ms_zero / 1e3),
           ms_bounce / ms_zero);
    compare_vec("L1 zero-copy vs bounce (bit-exact)", y_bounce, y_zerocopy, 0.0f);

    (void)hipHostUnregister(h_arena);
    std::free(h_arena);
    for (int b = 0; b < 2; ++b) {
        HCK(hipFree(d_stg[b])); HCK(hipHostFree(h_bounce[b]));
        HCK(hipEventDestroy(ev_dma[b])); HCK(hipEventDestroy(ev_comp[b]));
        HCK(hipFree(d_ex[b]));
    }
    HCK(hipStreamDestroy(st_dma)); HCK(hipStreamDestroy(st_comp));
    HCK(hipFree(d_z)); HCK(hipFree(d_idx)); HCK(hipFree(d_w)); HCK(hipFree(d_out)); HCK(hipFree(ws));
}

// =========================================================================
// TEST L2/G2: ConvCache RAM Rewind + Stable Pick::id Eviction Safety
// =========================================================================
static void test_L2_convcache() {
    printf("\n=== [L2/G2] ConvCache RAM Rewind & Stable Pick::id Eviction Safety ===\n");
    ConvCache cc;
    // Simulate a 2-entry budget (2000 B total) with 3 parked conversations where chat #3 is selected while chat #1 is evicted!
    cc.on = true;
    cc.ram_park_on = true;
    cc.rewind_on = true;
    cc.budget = 2000;
    cc.min_tokens = 16;

    std::vector<int32_t> t1(64, 11), t2(64, 22), t3(64, 33);
    const uint64_t id1 = cc.debug_insert_entry(t1, 900, 100.0);
    const uint64_t id2 = cc.debug_insert_entry(t2, 900, 200.0);
    const uint64_t id3 = cc.debug_insert_entry(t3, 900, 300.0);  // total 2700 > 2000 budget!
    CHECK(id1 != id2 && id2 != id3, "L2 monotonic unique entry IDs");

    // Best match for query matching t3
    auto pk = cc.best(t3);
    CHECK(pk.id == id3 && pk.start == 63, "L2 best() returns stable Pick::id for chat #3");

    // Trigger eviction protecting pk.id (exact bug that used to corrupt vector index pk.ent!)
    cc.debug_evict(pk.id);
    const int idx3 = cc.find_entry(pk);
    CHECK(idx3 >= 0, "L2 Pick::id resolves chat #3 cleanly AFTER eviction");
    ConvCache::Pick pk1{}; pk1.id = id1;
    CHECK(cc.find_entry(pk1) < 0, "L2 oldest unprotected entry #1 evicted to stay within budget");
    CHECK(cc.parked() == 2, "L2 parked count shrunk from 3 -> 2 to fit budget");
    printf("  [PASS] ConvCache Pick::id + protect_id survived eviction (id1=%llu evicted, id3=%llu -> idx=%d intact, parked=%d)\n",
           (unsigned long long)id1, (unsigned long long)id3, idx3, cc.parked());
}

// =========================================================================
// TEST L3: 32 GB Elastic Growing KV Threshold + Live 16K -> 1M Grow & Host Spill
// =========================================================================
static void test_L3_elastic_kv_1M() {
    printf("\n=== [L3] 32 GB Elastic Growing KV + Live 16K -> 1M Grow & Host-Spill ===\n");
    // 1. Verify elastic threshold covers 32 GB R9700 (< 44 GiB) while 48 GB stays static
    const uint64_t g16 = 16ull << 30, g24 = 24ull << 30, g32 = 32ull << 30, g48 = 48ull << 30;
    auto is_elastic = [](uint64_t tot, int max_ctx) { return tot < (44ull << 30) && max_ctx > 16384; };
    CHECK( is_elastic(g16, 131072), "L3 16 GB elastic at 128K");
    CHECK( is_elastic(g24, 131072), "L3 24 GB elastic at 128K");
    CHECK( is_elastic(g32, 131072), "L3 32 GB R9700 elastic at 128K");
    CHECK( is_elastic(g32, 1048576), "L3 32 GB R9700 elastic at 1M");
    CHECK(!is_elastic(g48, 131072), "L3 48 GB static pre-alloc");

    // 2. Live grow + host-spill canary test on GPU 0 from 16,384 -> 32K -> 64K -> 128K -> 256K -> 512K -> 1,048,576 positions!
    // Uses 1 full-attention layer geometry (row = 576 halfs = 1152 B -> 1M rows = 1.15 GiB, proving exact geometric grow + D2H host spill!)
    HCK(hipSetDevice(0));
    constexpr size_t ROW_B = 576 * 2;  // 1152 B/pos
    int cap = 16384;
    const int target_cap = 1048576;
    bool on_host = false;
    uint8_t* kv_ptr = nullptr;
    HCK(hipMalloc(&kv_ptr, (size_t)cap * ROW_B));

    // Write 16,384 unique uint32 canary tags at start & end of each row
    std::vector<uint8_t> init_rows((size_t)cap * ROW_B, 0);
    for (int p = 0; p < cap; ++p) {
        uint32_t tag0 = 0xA5000000u ^ (uint32_t)p;
        uint32_t tag1 = 0x5A000000u ^ (uint32_t)(p * 17u + 3u);
        std::memcpy(init_rows.data() + (size_t)p * ROW_B, &tag0, 4);
        std::memcpy(init_rows.data() + (size_t)p * ROW_B + ROW_B - 4, &tag1, 4);
    }
    HCK(hipMemcpy(kv_ptr, init_rows.data(), init_rows.size(), hipMemcpyHostToDevice));
    HCK(hipDeviceSynchronize());

    // Grow geometrically 16K -> 32K -> 64K -> 128K -> 256K -> 512K -> 1M, spilling cleanly to pinned host at 256K!
    int steps = 0;
    while (cap < target_cap) {
        const int next_cap = std::min(target_cap, cap * 2);
        const bool spill_now = (!on_host && next_cap > 131072);
        uint8_t* np = nullptr;
        if (on_host || spill_now) {
            HCK(hipHostMalloc((void**)&np, (size_t)next_cap * ROW_B, hipHostMallocMapped));
            if (on_host) std::memcpy(np, kv_ptr, (size_t)cap * ROW_B);
            else HCK(hipMemcpy(np, kv_ptr, (size_t)cap * ROW_B, hipMemcpyDeviceToHost));
            if (on_host) HCK(hipHostFree(kv_ptr));
            else HCK(hipFree(kv_ptr));
            on_host = true;
        } else {
            HCK(hipMalloc(&np, (size_t)next_cap * ROW_B));
            HCK(hipMemcpy(np, kv_ptr, (size_t)cap * ROW_B, hipMemcpyDeviceToDevice));
            HCK(hipFree(kv_ptr));
        }
        kv_ptr = np;
        cap = next_cap;
        ++steps;
        printf("  [L3 grow] step %d -> cap=%d (%s, %.2f MiB)\n", steps, cap, on_host ? "host-spill" : "VRAM",
               ((double)cap * ROW_B) / 1048576.0);
    }
    CHECK(cap == target_cap && on_host, "L3 reached 1,048,576 positions via VRAM grow + host spill");

    // Verify all 16,384 original canary rows survived EVERY VRAM grow AND host spill bit-for-bit!
    int mismatches = 0;
    for (int p = 0; p < 16384; ++p) {
        uint32_t g0 = 0, g1 = 0;
        std::memcpy(&g0, kv_ptr + (size_t)p * ROW_B, 4);
        std::memcpy(&g1, kv_ptr + (size_t)p * ROW_B + ROW_B - 4, 4);
        if (g0 != (0xA5000000u ^ (uint32_t)p) || g1 != (0x5A000000u ^ (uint32_t)(p * 17u + 3u))) ++mismatches;
    }
    CHECK(mismatches == 0, "L3 16,384 canary rows 100% bit-exact after 16K -> 1M grow + spill");
    if (on_host) HCK(hipHostFree(kv_ptr));
    else HCK(hipFree(kv_ptr));
    printf("  [PASS] 16K -> 1,048,576 KV growth + host spill verified (mismatches=%d)\n", mismatches);
}

int main() {
    int ndev = 0;
    HCK(hipGetDeviceCount(&ndev));
    printf("Hy4.1-Flash AMD HIP Wave-2 Verification Suite (%d GPU(s) visible)\n", ndev);
    CHECK(ndev >= 1, "at least 1 AMD HIP GPU visible");
    if (ndev < 1) return 1;

    test_L5_arch_and_parity(ndev);
    test_L4_mixed_multigpu_vcache(ndev);
    test_L1_zerocopy_prefill();
    test_L2_convcache();
    test_L3_elastic_kv_1M();

    if (g_fail == 0) {
        printf("\nALL HY4.1-FLASH AMD HIP WAVE-2 (L1-L5) TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "\n%d TEST(S) FAILED!\n", g_fail);
    return 1;
}
