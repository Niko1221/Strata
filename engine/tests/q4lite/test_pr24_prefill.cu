// engine/tests/q4lite/test_pr24_prefill.cu - Phase 2 PR 2.4 numerical parity tests:
//   1. Unified Single-Grid Multi-Codec MoE Prefill (STRATA_Q4_MOE_UNIFIED=1 vs 0) bit-exactness + FP16 TC parity across codes {1..8}.
//   2. Fused [12352, 2048] GDN Input GEMM (dense_gemm_gdn_in_fused vs separate dense_gemm + FP32 a/b).
//   3. BF16 4-Stream HC Residual Prefill (q4_hc_bf16_prefill.cuh vs FP32 hc_inject + hc_norm + fwht128 + hc_mix).
#include "../../src/q4lite/q4_codec.hpp"
#include "../../src/q4lite/q4_glue.hpp"
#include "../../src/q4lite/q4_hc_bf16_prefill.cuh"
#include "../../src/q4lite/q4_moe.hpp"
#include "../../src/q4lite/q4_prefill.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::q4lite;
using namespace strata::q4lite::gpu;

namespace {

#define CK(call) do {                                                                      \
    cudaError_t _e = (call);                                                               \
    if (_e != cudaSuccess) {                                                               \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1);                                                                      \
    }                                                                                      \
} while (0)

void fill_random_sk_matrix(std::vector<uint8_t>& out, int code, int rows, int K, std::mt19937& rng) {
    const size_t sb = static_cast<size_t>(sb_bytes(code));
    const size_t nsb = static_cast<size_t>(K) >> 8;
    out.resize(static_cast<size_t>(rows) * nsb * sb);
    std::uniform_int_distribution<int> ubyte(0, 255);
    std::uniform_int_distribution<int> utrit(0, 242);
    std::uniform_real_distribution<float> udh(0.05f, 0.25f);
    for (int r = 0; r < rows; ++r) {
        for (size_t s = 0; s < nsb; ++s) {
            uint8_t* blk = out.data() + (static_cast<size_t>(r) * nsb + s) * sb;
            const __half dh = __float2half(udh(rng));
            std::memcpy(blk, &dh, 2);
            for (int g = 0; g < 4; ++g) blk[2 + g] = static_cast<uint8_t>(40 + (ubyte(rng) % 200));
            if (code == 1) {
                for (size_t i = 6; i < sb; ++i) blk[i] = static_cast<uint8_t>(utrit(rng));
            } else {
                for (size_t i = 6; i < sb; ++i) blk[i] = static_cast<uint8_t>(ubyte(rng));
            }
        }
    }
}

bool test_unified_moe_prefill(int dev, cudaStream_t stream) {
    std::printf("[PR 2.4] Test 1: Unified Single-Grid Multi-Codec MoE Prefill (codes {1..8})\n");
    constexpr int E = 32;
    constexpr int D = 2048;
    constexpr int I = 512;
    constexpr int top_k = 8;
    constexpr int N = 64;
    constexpr int P = N * top_k;
    const int codes[8] = {1, 2, 3, 4, 5, 6, 7, 8};

    std::mt19937 rng(20260204);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<ExpertDesc> h_desc(E);
    std::vector<uint8_t> h_sec4;
    unsigned gu_mask = 0, dn_mask = 0;

    for (int e = 0; e < E; ++e) {
        const int gc = codes[e % 8];
        const int dc = codes[(e * 3 + 2) % 8];
        gu_mask |= (1u << gc);
        dn_mask |= (1u << dc);

        std::vector<uint8_t> w_gu, w_dn;
        fill_random_sk_matrix(w_gu, gc, 2 * I, D, rng);
        fill_random_sk_matrix(w_dn, dc, D, I, rng);

        // Align slab to 256 bytes
        while (h_sec4.size() & 255u) h_sec4.push_back(0);
        const uint64_t off = h_sec4.size();
        const size_t sxd_bytes = static_cast<size_t>(I) * 2;
        const size_t dn_off = sxd_bytes + w_gu.size();
        const size_t body_bytes = dn_off + w_dn.size();
        h_sec4.resize(off + body_bytes);

        __half* sxd = reinterpret_cast<__half*>(h_sec4.data() + off);
        for (int i = 0; i < I; ++i) sxd[i] = __float2half(1.0f);
        std::memcpy(h_sec4.data() + off + sxd_bytes, w_gu.data(), w_gu.size());
        std::memcpy(h_sec4.data() + off + dn_off, w_dn.data(), w_dn.size());

        h_desc[e].off = off;
        h_desc[e].gu_code = gc;
        h_desc[e].dn_code = dc;
        h_desc[e].dn_off = static_cast<uint32_t>(dn_off);
        h_desc[e].body_bytes = static_cast<uint32_t>(body_bytes);
    }

    std::vector<int> h_idx(P);
    std::uniform_int_distribution<int> edist(0, E - 1);
    for (int t = 0; t < N; ++t) {
        for (int k = 0; k < top_k; ++k) h_idx[t * top_k + k] = (t * 5 + k * 3 + edist(rng)) % E;
    }

    std::vector<float> h_x(static_cast<size_t>(N) * D);
    std::vector<float> h_act(static_cast<size_t>(P) * I);
    for (float& v : h_x) v = dist(rng);
    for (float& v : h_act) v = dist(rng);

    uint8_t* d_sec4 = nullptr;
    ExpertDesc* d_desc = nullptr;
    int* d_idx = nullptr;
    float *d_x = nullptr, *d_act = nullptr;
    float *d_gu_ref = nullptr, *d_gu_uni = nullptr;
    float *d_ye_ref = nullptr, *d_ye_uni = nullptr;

    CK(cudaMalloc(&d_sec4, h_sec4.size()));
    CK(cudaMalloc(&d_desc, h_desc.size() * sizeof(ExpertDesc)));
    CK(cudaMalloc(&d_idx, h_idx.size() * sizeof(int)));
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMalloc(&d_act, h_act.size() * sizeof(float)));
    CK(cudaMalloc(&d_gu_ref, static_cast<size_t>(P) * 2 * I * sizeof(float)));
    CK(cudaMalloc(&d_gu_uni, static_cast<size_t>(P) * 2 * I * sizeof(float)));
    CK(cudaMalloc(&d_ye_ref, static_cast<size_t>(P) * D * sizeof(float)));
    CK(cudaMalloc(&d_ye_uni, static_cast<size_t>(P) * D * sizeof(float)));

    CK(cudaMemcpy(d_sec4, h_sec4.data(), h_sec4.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_desc, h_desc.data(), h_desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(float), cudaMemcpyHostToDevice));

    GroupWork gw{};
    if (!grouped_alloc(gw, P, E)) {
        std::fprintf(stderr, "grouped_alloc failed\n");
        return false;
    }

    const int prev_i8 = g_pf_i8_moe;
    const int prev_ov = g_moe_unified_override;
    bool all_ok = true;

    for (int ns_mode : {2, 1}) {
        g_pf_i8_moe = ns_mode;
        CK(cudaMemsetAsync(d_gu_ref, 0, static_cast<size_t>(P) * 2 * I * sizeof(float), stream));
        CK(cudaMemsetAsync(d_gu_uni, 0, static_cast<size_t>(P) * 2 * I * sizeof(float), stream));
        CK(cudaMemsetAsync(d_ye_ref, 0, static_cast<size_t>(P) * D * sizeof(float), stream));
        CK(cudaMemsetAsync(d_ye_uni, 0, static_cast<size_t>(P) * D * sizeof(float), stream));

        // Reference per-code launch loop (unified = 0)
        g_moe_unified_override = 0;
        grouped_tc_route(gw, d_idx, P, stream);
        if (!grouped_tc_gu(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_x, d_gu_ref, 0, gu_mask, stream)) {
            std::fprintf(stderr, "grouped_tc_gu ref failed (ns=%d)\n", ns_mode);
            all_ok = false;
            break;
        }
        if (!grouped_tc_dn(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_act, d_ye_ref, 0, dn_mask, stream)) {
            std::fprintf(stderr, "grouped_tc_dn ref failed (ns=%d)\n", ns_mode);
            all_ok = false;
            break;
        }

        // Unified single-grid launch (unified = 1)
        g_moe_unified_override = 1;
        grouped_tc_route(gw, d_idx, P, stream);
        if (!grouped_tc_gu(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_x, d_gu_uni, 0, gu_mask, stream)) {
            std::fprintf(stderr, "grouped_tc_gu unified failed (ns=%d)\n", ns_mode);
            all_ok = false;
            break;
        }
        grouped_tc_route(gw, d_idx, P, stream);
        if (!grouped_tc_dn(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_act, d_ye_uni, 0, dn_mask, stream)) {
            std::fprintf(stderr, "grouped_tc_dn unified failed (ns=%d)\n", ns_mode);
            all_ok = false;
            break;
        }
        CK(cudaStreamSynchronize(stream));

        std::vector<float> gu_ref(static_cast<size_t>(P) * 2 * I), gu_uni(static_cast<size_t>(P) * 2 * I);
        std::vector<float> ye_ref(static_cast<size_t>(P) * D), ye_uni(static_cast<size_t>(P) * D);
        CK(cudaMemcpy(gu_ref.data(), d_gu_ref, gu_ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gu_uni.data(), d_gu_uni, gu_uni.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ye_ref.data(), d_ye_ref, ye_ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ye_uni.data(), d_ye_uni, ye_uni.size() * 4, cudaMemcpyDeviceToHost));

        float max_gu = 0.0f, max_ye = 0.0f;
        int n_nan = 0;
        for (size_t i = 0; i < gu_ref.size(); ++i) {
            if (!std::isfinite(gu_uni[i])) ++n_nan;
            max_gu = std::fmax(max_gu, std::fabs(gu_ref[i] - gu_uni[i]));
        }
        for (size_t i = 0; i < ye_ref.size(); ++i) {
            if (!std::isfinite(ye_uni[i])) ++n_nan;
            max_ye = std::fmax(max_ye, std::fabs(ye_ref[i] - ye_uni[i]));
        }
        std::printf("  NS=%d: GU max_abs_diff=%.6g, DN max_abs_diff=%.6g, NaNs=%d -> %s\n",
                    ns_mode, max_gu, max_ye, n_nan, (n_nan == 0 && max_gu == 0.0f && max_ye == 0.0f) ? "BIT-EXACT PASS" : "FAIL");
        if (n_nan != 0 || max_gu != 0.0f || max_ye != 0.0f) all_ok = false;
    }

    // FP16 TC MoE parity vs scalar grouped_gu/dn across all codes {1..8} (including partial nt tiles and MODE 0 / 4 on Volta sm_70+)
    g_pf_i8_moe = 0;
    CK(cudaMemsetAsync(d_gu_ref, 0, static_cast<size_t>(P) * 2 * I * sizeof(float), stream));
    CK(cudaMemsetAsync(d_ye_ref, 0, static_cast<size_t>(P) * D * sizeof(float), stream));
    grouped_route(gw, d_idx, P, stream);
    grouped_gu(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_x, d_gu_ref, stream);
    grouped_dn(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_act, d_ye_ref, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<float> gu_sc(static_cast<size_t>(P) * 2 * I), ye_sc(static_cast<size_t>(P) * D);
    CK(cudaMemcpy(gu_sc.data(), d_gu_ref, gu_sc.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ye_sc.data(), d_ye_ref, ye_sc.size() * 4, cudaMemcpyDeviceToHost));

    for (int tc_mode : {0, 4}) {
        CK(cudaMemsetAsync(d_gu_uni, 0, static_cast<size_t>(P) * 2 * I * sizeof(float), stream));
        CK(cudaMemsetAsync(d_ye_uni, 0, static_cast<size_t>(P) * D * sizeof(float), stream));
        grouped_tc_route(gw, d_idx, P, stream);
        if (!grouped_tc_gu(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_x, d_gu_uni, tc_mode, gu_mask, stream) ||
            !grouped_tc_dn(gw, d_sec4, d_desc, 0, nullptr, P, top_k, D, I, d_act, d_ye_uni, tc_mode, dn_mask, stream)) {
            std::fprintf(stderr, "grouped_tc fp16 failed (mode=%d)\n", tc_mode);
            all_ok = false;
            break;
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<float> gu_tc(gu_sc.size()), ye_tc(ye_sc.size());
        CK(cudaMemcpy(gu_tc.data(), d_gu_uni, gu_tc.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ye_tc.data(), d_ye_uni, ye_tc.size() * 4, cudaMemcpyDeviceToHost));
        float max_gu = 0.0f, max_ye = 0.0f;
        double sq_diff_gu = 0.0, sq_ref_gu = 0.0, sq_diff_ye = 0.0, sq_ref_ye = 0.0;
        int n_nan = 0;
        for (size_t i = 0; i < gu_sc.size(); ++i) {
            if (!std::isfinite(gu_tc[i])) ++n_nan;
            const float d = std::fabs(gu_sc[i] - gu_tc[i]);
            max_gu = std::fmax(max_gu, d);
            sq_diff_gu += static_cast<double>(d) * d;
            sq_ref_gu  += static_cast<double>(gu_sc[i]) * gu_sc[i];
        }
        for (size_t i = 0; i < ye_sc.size(); ++i) {
            if (!std::isfinite(ye_tc[i])) ++n_nan;
            const float d = std::fabs(ye_sc[i] - ye_tc[i]);
            max_ye = std::fmax(max_ye, d);
            sq_diff_ye += static_cast<double>(d) * d;
            sq_ref_ye  += static_cast<double>(ye_sc[i]) * ye_sc[i];
        }
        const float rel_gu = static_cast<float>(std::sqrt(sq_diff_gu / std::max(1e-12, sq_ref_gu)));
        const float rel_ye = static_cast<float>(std::sqrt(sq_diff_ye / std::max(1e-12, sq_ref_ye)));
        const float abs_tol = (tc_mode == 0) ? 2e-3f : 0.15f;
        const float rel_tol = (tc_mode == 0) ? 1e-4f : 2e-3f;
        const bool ok = (n_nan == 0 && max_gu < abs_tol && max_ye < abs_tol && rel_gu < rel_tol && rel_ye < rel_tol);
        std::printf("  FP16 TC mode=%d vs scalar: GU max=%.6g (rms_rel=%.6g), DN max=%.6g (rms_rel=%.6g), NaNs=%d -> %s\n",
                    tc_mode, max_gu, rel_gu, max_ye, rel_ye, n_nan, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
    }

    g_pf_i8_moe = prev_i8;
    g_moe_unified_override = prev_ov;
    grouped_free(gw);
    cudaFree(d_sec4); cudaFree(d_desc); cudaFree(d_idx); cudaFree(d_x); cudaFree(d_act);
    cudaFree(d_gu_ref); cudaFree(d_gu_uni); cudaFree(d_ye_ref); cudaFree(d_ye_uni);
    (void) dev;
    return all_ok;
}

bool test_fused_gdn_in(int dev, cudaStream_t stream) {
    std::printf("[PR 2.4] Test 2: Fused [12352, 2048] GDN Input GEMM (4 -> 1 launch)\n");
    int maj = 0, mnr = 0;
    CK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev));
    constexpr int rows_qkv = 8192;
    constexpr int rows_z   = 4096;
    constexpr int hv       = 32;
    constexpr int K        = 2048;
    constexpr int N        = 64;

    std::mt19937 rng(20260205);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<float> h_xr(static_cast<size_t>(N) * K), h_xf(static_cast<size_t>(N) * K);
    std::vector<float> h_wa(static_cast<size_t>(hv) * K), h_wb(static_cast<size_t>(hv) * K);
    for (float& v : h_xr) v = dist(rng);
    for (float& v : h_xf) v = dist(rng);
    for (float& v : h_wa) v = dist(rng);
    for (float& v : h_wb) v = dist(rng);

    std::vector<float> ref_a(static_cast<size_t>(N) * hv), ref_b(static_cast<size_t>(N) * hv);
    for (int t = 0; t < N; ++t) {
        for (int h = 0; h < hv; ++h) {
            double sa = 0.0, sb = 0.0;
            for (int k = 0; k < K; ++k) {
                sa += static_cast<double>(h_wa[static_cast<size_t>(h) * K + k]) * static_cast<double>(h_xf[static_cast<size_t>(t) * K + k]);
                sb += static_cast<double>(h_wb[static_cast<size_t>(h) * K + k]) * static_cast<double>(h_xf[static_cast<size_t>(t) * K + k]);
            }
            ref_a[static_cast<size_t>(t) * hv + h] = static_cast<float>(sa);
            ref_b[static_cast<size_t>(t) * hv + h] = static_cast<float>(sb);
        }
    }

    float *d_xr = nullptr, *d_xf = nullptr, *d_wa = nullptr, *d_wb = nullptr;
    float *d_qkv_ref = nullptr, *d_z_ref = nullptr;
    float *d_qkv_fus = nullptr, *d_z_fus = nullptr, *d_a_fus = nullptr, *d_b_fus = nullptr;
    CK(cudaMalloc(&d_xr, h_xr.size() * 4));
    CK(cudaMalloc(&d_xf, h_xf.size() * 4));
    CK(cudaMalloc(&d_wa, h_wa.size() * 4));
    CK(cudaMalloc(&d_wb, h_wb.size() * 4));
    CK(cudaMalloc(&d_qkv_ref, static_cast<size_t>(N) * rows_qkv * 4));
    CK(cudaMalloc(&d_z_ref,   static_cast<size_t>(N) * rows_z * 4));
    CK(cudaMalloc(&d_qkv_fus, static_cast<size_t>(N) * rows_qkv * 4));
    CK(cudaMalloc(&d_z_fus,   static_cast<size_t>(N) * rows_z * 4));
    CK(cudaMalloc(&d_a_fus,   static_cast<size_t>(N) * hv * 4));
    CK(cudaMalloc(&d_b_fus,   static_cast<size_t>(N) * hv * 4));
    CK(cudaMemcpy(d_xr, h_xr.data(), h_xr.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xf, h_xf.data(), h_xf.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * 4, cudaMemcpyHostToDevice));

    const int prev_i8d = g_pf_i8_dense;
    const int pairs[2][2] = {{6, 6}, {8, 4}};
    bool all_ok = true;

    for (int p = 0; p < 2; ++p) {
        const int cq = pairs[p][0], cz = pairs[p][1];
        std::vector<uint8_t> h_wq, h_wz;
        fill_random_sk_matrix(h_wq, cq, rows_qkv, K, rng);
        fill_random_sk_matrix(h_wz, cz, rows_z, K, rng);
        uint8_t *d_wq = nullptr, *d_wz = nullptr;
        CK(cudaMalloc(&d_wq, h_wq.size()));
        CK(cudaMalloc(&d_wz, h_wz.size()));
        CK(cudaMemcpy(d_wq, h_wq.data(), h_wq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wz, h_wz.data(), h_wz.size(), cudaMemcpyHostToDevice));

        if (maj < 8) {
            const int prev_m = g_dense_tc_mode;
            const bool fused_ret = dense_gemm_gdn_in_fused(d_wq, cq, rows_qkv, d_wz, cz, rows_z, d_wa, d_wb, hv, K,
                                                           d_xr, d_xf, N, d_qkv_fus, d_z_fus, d_a_fus, d_b_fus, true, stream);
            g_dense_tc_mode = 0;
            const bool ok0 = dense_gemm(d_wq, cq, rows_qkv, K, nullptr, nullptr, d_xr, N, d_qkv_ref, rows_qkv, stream) &&
                             dense_gemm(d_wz, cz, rows_z,   K, nullptr, nullptr, d_xr, N, d_z_ref,   rows_z,   stream);
            g_dense_tc_mode = 4;
            const bool ok4 = dense_gemm(d_wq, cq, rows_qkv, K, nullptr, nullptr, d_xr, N, d_qkv_fus, rows_qkv, stream) &&
                             dense_gemm(d_wz, cz, rows_z,   K, nullptr, nullptr, d_xr, N, d_z_fus,   rows_z,   stream);
            g_dense_tc_mode = prev_m;
            CK(cudaStreamSynchronize(stream));
            if (fused_ret || !ok0 || !ok4) {
                std::fprintf(stderr, "pre-sm_80 fallback/dense_gemm check failed (fused=%d ok0=%d ok4=%d)\n", fused_ret ? 1 : 0, ok0 ? 1 : 0, ok4 ? 1 : 0);
                all_ok = false;
            } else {
                std::vector<float> q0(static_cast<size_t>(N) * rows_qkv), q4(static_cast<size_t>(N) * rows_qkv);
                std::vector<float> z0(static_cast<size_t>(N) * rows_z),   z4(static_cast<size_t>(N) * rows_z);
                CK(cudaMemcpy(q0.data(), d_qkv_ref, q0.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(q4.data(), d_qkv_fus, q4.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(z0.data(), d_z_ref,   z0.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(z4.data(), d_z_fus,   z4.size() * 4, cudaMemcpyDeviceToHost));
                float mq = 0.0f, mz = 0.0f;
                double sq_dq = 0.0, sq_rq = 0.0, sq_dz = 0.0, sq_rz = 0.0;
                int n_nan = 0;
                for (size_t i = 0; i < q0.size(); ++i) {
                    if (!std::isfinite(q0[i]) || !std::isfinite(q4[i])) ++n_nan;
                    const float d = std::fabs(q0[i] - q4[i]);
                    mq = std::fmax(mq, d);
                    sq_dq += static_cast<double>(d) * d;
                    sq_rq += static_cast<double>(q0[i]) * q0[i];
                }
                for (size_t i = 0; i < z0.size(); ++i) {
                    if (!std::isfinite(z0[i]) || !std::isfinite(z4[i])) ++n_nan;
                    const float d = std::fabs(z0[i] - z4[i]);
                    mz = std::fmax(mz, d);
                    sq_dz += static_cast<double>(d) * d;
                    sq_rz += static_cast<double>(z0[i]) * z0[i];
                }
                const float rq = static_cast<float>(std::sqrt(sq_dq / std::max(1e-12, sq_rq)));
                const float rz = static_cast<float>(std::sqrt(sq_dz / std::max(1e-12, sq_rz)));
                const bool ok = (n_nan == 0 && mq < 0.15f && mz < 0.15f && rq < 2e-3f && rz < 2e-3f);
                std::printf("  (S%d_K, S%d_K) sm_%d%d fallback + FP16 TC mode 0 vs 4: QKV max=%.6g (rms_rel=%.6g) Z max=%.6g (rms_rel=%.6g) NaNs=%d -> %s\n",
                            cq, cz, maj, mnr, mq, rq, mz, rz, n_nan, ok ? "PASS" : "FAIL");
                if (!ok) all_ok = false;
            }
            cudaFree(d_wq); cudaFree(d_wz);
            continue;
        }
        for (bool exact : {true, false}) {
            g_pf_i8_dense = exact ? 2 : 1;
            if (!dense_gemm(d_wq, cq, rows_qkv, K, nullptr, nullptr, d_xr, N, d_qkv_ref, rows_qkv, stream) ||
                !dense_gemm(d_wz, cz, rows_z,   K, nullptr, nullptr, d_xr, N, d_z_ref,   rows_z,   stream)) {
                std::fprintf(stderr, "dense_gemm ref failed (cq=%d cz=%d)\n", cq, cz);
                all_ok = false;
                break;
            }
            if (!dense_gemm_gdn_in_fused(d_wq, cq, rows_qkv, d_wz, cz, rows_z, d_wa, d_wb, hv, K,
                                         d_xr, d_xf, N, d_qkv_fus, d_z_fus, d_a_fus, d_b_fus, exact, stream)) {
                std::fprintf(stderr, "dense_gemm_gdn_in_fused failed (cq=%d cz=%d)\n", cq, cz);
                all_ok = false;
                break;
            }
            CK(cudaStreamSynchronize(stream));

            std::vector<float> qref(static_cast<size_t>(N) * rows_qkv), qfus(static_cast<size_t>(N) * rows_qkv);
            std::vector<float> zref(static_cast<size_t>(N) * rows_z),   zfus(static_cast<size_t>(N) * rows_z);
            std::vector<float> afus(static_cast<size_t>(N) * hv),       bfus(static_cast<size_t>(N) * hv);
            CK(cudaMemcpy(qref.data(), d_qkv_ref, qref.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qfus.data(), d_qkv_fus, qfus.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(zref.data(), d_z_ref,   zref.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(zfus.data(), d_z_fus,   zfus.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(afus.data(), d_a_fus,   afus.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(bfus.data(), d_b_fus,   bfus.size() * 4, cudaMemcpyDeviceToHost));

            float mq = 0.0f, mz = 0.0f, ma = 0.0f, mb = 0.0f;
            for (size_t i = 0; i < qref.size(); ++i) mq = std::fmax(mq, std::fabs(qref[i] - qfus[i]));
            for (size_t i = 0; i < zref.size(); ++i) mz = std::fmax(mz, std::fabs(zref[i] - zfus[i]));
            for (size_t i = 0; i < ref_a.size(); ++i) ma = std::fmax(ma, std::fabs(ref_a[i] - afus[i]));
            for (size_t i = 0; i < ref_b.size(); ++i) mb = std::fmax(mb, std::fabs(ref_b[i] - bfus[i]));
            const float qz_tol = exact ? 1e-4f : 2.5e-4f;
            const bool ok = (mq < qz_tol && mz < qz_tol && ma < 1e-4f && mb < 1e-4f);
            std::printf("  (S%d_K, S%d_K) exact=%d: QKV=%.6g Z=%.6g A=%.6g B=%.6g -> %s\n",
                        cq, cz, exact ? 1 : 0, mq, mz, ma, mb, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        }
        cudaFree(d_wq); cudaFree(d_wz);
    }

    g_pf_i8_dense = prev_i8d;
    dense_release();
    cudaFree(d_xr); cudaFree(d_xf); cudaFree(d_wa); cudaFree(d_wb);
    cudaFree(d_qkv_ref); cudaFree(d_z_ref); cudaFree(d_qkv_fus); cudaFree(d_z_fus); cudaFree(d_a_fus); cudaFree(d_b_fus);
    return all_ok;
}

bool test_hc_bf16_prefill(cudaStream_t stream) {
    std::printf("[PR 2.4] Test 3: BF16 4-Stream HC Residual Prefill vs FP32 Reference\n");
    constexpr int N = 64;
    constexpr int hc = 4;
    constexpr int D = 2048;
    constexpr int HD = hc * D;
    constexpr float eps = 1e-6f;

    std::mt19937 rng(20260206);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<float> h_h(static_cast<size_t>(N) * HD), h_y(static_cast<size_t>(N) * D);
    std::vector<float> h_raw(static_cast<size_t>(N) * hc), h_nw(HD), h_u(static_cast<size_t>(N) * HD);
    for (float& v : h_h) v = dist(rng);
    for (float& v : h_y) v = dist(rng) * 0.25f;
    for (float& v : h_raw) v = dist(rng);
    for (float& v : h_nw) v = dist(rng) * 0.1f;
    for (float& v : h_u) v = dist(rng);

    float *d_h_ref = nullptr, *d_hn_ref = nullptr, *d_rot_ref = nullptr, *d_x_ref = nullptr;
    float *d_y = nullptr, *d_raw = nullptr, *d_nw = nullptr, *d_u = nullptr;
    uint16_t* d_h_bf16 = nullptr;
    float *d_rstd = nullptr, *d_rot_bf = nullptr, *d_x_bf = nullptr, *d_h_out = nullptr;

    CK(cudaMalloc(&d_h_ref, h_h.size() * 4));
    CK(cudaMalloc(&d_hn_ref, h_h.size() * 4));
    CK(cudaMalloc(&d_rot_ref, h_h.size() * 4));
    CK(cudaMalloc(&d_x_ref, static_cast<size_t>(N) * D * 4));
    CK(cudaMalloc(&d_y, h_y.size() * 4));
    CK(cudaMalloc(&d_raw, h_raw.size() * 4));
    CK(cudaMalloc(&d_nw, h_nw.size() * 4));
    CK(cudaMalloc(&d_u, h_u.size() * 4));
    CK(cudaMalloc(&d_h_bf16, h_h.size() * 2));
    CK(cudaMalloc(&d_rstd, static_cast<size_t>(N) * hc * 4));
    CK(cudaMalloc(&d_rot_bf, h_h.size() * 4));
    CK(cudaMalloc(&d_x_bf, static_cast<size_t>(N) * D * 4));
    CK(cudaMalloc(&d_h_out, h_h.size() * 4));

    CK(cudaMemcpy(d_h_ref, h_h.data(), h_h.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_y, h_y.data(), h_y.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_u, h_u.data(), h_u.size() * 4, cudaMemcpyHostToDevice));

    // FP32 reference sequence
    hc_f32_to_bf16(d_h_ref, d_h_bf16, h_h.size(), stream);
    hc_inject(d_h_ref, d_y, d_raw, N, hc, D, stream);
    hc_norm(d_h_ref, d_nw, N, hc, D, eps, d_hn_ref, stream);
    strata::ling32::gpu::fwht128(d_hn_ref, d_rot_ref, N, HD, stream);
    hc_mix(d_u, d_hn_ref, N, hc, D, d_x_ref, stream);

    // BF16 fused sequence
    hc_scatter_norm_fwht_bf16(d_h_bf16, d_y, d_raw, d_nw, hc, D, eps, N, d_rstd, d_rot_bf, stream);
    hc_mix_bf16(d_u, d_h_bf16, d_nw, d_rstd, hc, D, N, d_x_bf, stream);
    hc_bf16_to_f32(d_h_bf16, d_h_out, h_h.size(), stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<float> rot_ref(h_h.size()), rot_bf(h_h.size());
    std::vector<float> x_ref(static_cast<size_t>(N) * D), x_bf(static_cast<size_t>(N) * D);
    std::vector<float> href(h_h.size()), hbf(h_h.size());
    CK(cudaMemcpy(rot_ref.data(), d_rot_ref, rot_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rot_bf.data(),  d_rot_bf,  rot_bf.size() * 4,  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(x_ref.data(),   d_x_ref,   x_ref.size() * 4,   cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(x_bf.data(),    d_x_bf,    x_bf.size() * 4,    cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(href.data(),    d_h_ref,   href.size() * 4,    cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hbf.data(),     d_h_out,   hbf.size() * 4,     cudaMemcpyDeviceToHost));

    float max_rot = 0.0f, max_x = 0.0f, max_h = 0.0f;
    int n_nan = 0;
    for (size_t i = 0; i < rot_ref.size(); ++i) {
        if (!std::isfinite(rot_bf[i]) || !std::isfinite(hbf[i])) ++n_nan;
        max_rot = std::fmax(max_rot, std::fabs(rot_ref[i] - rot_bf[i]));
        max_h   = std::fmax(max_h,   std::fabs(href[i]    - hbf[i]));
    }
    for (size_t i = 0; i < x_ref.size(); ++i) {
        if (!std::isfinite(x_bf[i])) ++n_nan;
        max_x = std::fmax(max_x, std::fabs(x_ref[i] - x_bf[i]));
    }
    const bool ok = (n_nan == 0 && max_h < 2e-2f && max_rot < 5e-2f && max_x < 2e-2f);
    std::printf("  BF16 HC vs FP32: h_max=%.6g, rot_max=%.6g, x_max=%.6g, NaNs=%d -> %s\n",
                max_h, max_rot, max_x, n_nan, ok ? "PASS" : "FAIL");

    cudaFree(d_h_ref); cudaFree(d_hn_ref); cudaFree(d_rot_ref); cudaFree(d_x_ref);
    cudaFree(d_y); cudaFree(d_raw); cudaFree(d_nw); cudaFree(d_u);
    cudaFree(d_h_bf16); cudaFree(d_rstd); cudaFree(d_rot_bf); cudaFree(d_x_bf); cudaFree(d_h_out);
    return ok;
}

}  // namespace

int main() {
    int dev = 0;
    CK(cudaSetDevice(dev));
    if (!moe_init(dev)) {
        std::fprintf(stderr, "moe_init failed\n");
        return 1;
    }
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    bool ok = true;
    ok &= test_unified_moe_prefill(dev, stream);
    ok &= test_fused_gdn_in(dev, stream);
    ok &= test_hc_bf16_prefill(stream);

    cudaStreamDestroy(stream);
    std::printf("\n[PR 2.4] Overall: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
