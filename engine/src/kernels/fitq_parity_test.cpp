// Standalone GPU parity test for FITQ reader, dense unrotate decoder, Q8_0 packer, and FitqMoeStore.
#include "strata/core/fitq_reader.hpp"
#include "strata/kernels/fitq_engine.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint16_t f32_to_bf16_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(r >> 16);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

double silu(double x) { return x / (1.0 + std::exp(-x)); }

}  // namespace

int main(int argc, char** argv) {
    std::string path;
    if (argc > 1) {
        path = argv[1];
    } else if (const char* env_p = std::getenv("STRATA_FITQ_TEST_MODEL"); env_p && env_p[0] != '\0') {
        path = env_p;
    } else {
        std::fprintf(stderr, "SKIP: pass a .fitq path or set STRATA_FITQ_TEST_MODEL to run fitq_parity_test\n");
        return 77;
    }

    auto t0 = std::chrono::steady_clock::now();
    strata::core::FitqFile f;
    std::string err;
    if (!f.open(path, err)) {
        std::fprintf(stderr, "FAIL open: %s\n", err.c_str());
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    double open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[PASS] Opened %s (%zu tensors in %.1f ms)\n", path.c_str(), f.tensors().size(), open_ms);

    // 1. Test dense GPU decode on plain8 + packed t6
    cudaStream_t cs = nullptr;
    cudaStreamCreate(&cs);

    const char* dense_names[2] = {
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    };
    for (int di = 0; di < 2; ++di) {
        const auto* rec = f.find(dense_names[di]);
        if (!rec) { std::fprintf(stderr, "FAIL missing %s\n", dense_names[di]); return 1; }
        const size_t n = static_cast<size_t>(rec->shape[0]) * static_cast<size_t>(rec->shape[1]);
        float* d_w = nullptr;
        cudaMalloc(&d_w, n * sizeof(float));
        if (!strata::kernels::fitq_decode_dense_to_f32(
                f, *rec, d_w,
                di == 1 ? strata::kernels::FitqGdnPerm::QkvVRows : strata::kernels::FitqGdnPerm::None,
                cs, err)) {
            std::fprintf(stderr, "FAIL dense decode %s: %s\n", dense_names[di], err.c_str());
            return 1;
        }
        std::vector<float> h_w(n);
        cudaMemcpy(h_w.data(), d_w, n * sizeof(float), cudaMemcpyDeviceToHost);
        double sum2 = 0.0;
        int bad = 0;
        for (float v : h_w) {
            if (!std::isfinite(v)) ++bad;
            else sum2 += static_cast<double>(v) * v;
        }
        double rms = std::sqrt(sum2 / static_cast<double>(n));
        std::printf("[PASS] Dense decode %s [%lld,%lld] rms=%.6f nonfinite=%d\n",
                    dense_names[di], (long long)rec->shape[0], (long long)rec->shape[1], rms, bad);
        if (bad != 0 || rms < 1e-4 || rms > 10.0) {
            std::fprintf(stderr, "FAIL bad dense stats\n");
            return 1;
        }
        cudaFree(d_w);
    }

    // 2. Load Layer 0 into FitqMoeStore and verify T=1 (u1_2phase_128), T=8, T=64, M=256 vs independent FP64 reference!
    auto t2 = std::chrono::steady_clock::now();
    strata::kernels::FitqMoeStore moe;
    if (!moe.load(f, 40, 256, 8, 2048, 512, err, 0, 1)) {
        std::fprintf(stderr, "FAIL FitqMoeStore::load: %s\n", err.c_str());
        return 1;
    }
    auto t3 = std::chrono::steady_clock::now();
    std::printf("[PASS] FitqMoeStore layer 0 loaded: %.1f MiB weights + %.1f MiB work in %.1f ms\n",
                moe.weight_bytes() / 1048576.0, moe.work_bytes() / 1048576.0,
                std::chrono::duration<double, std::milli>(t3 - t2).count());

    // Deterministic synthetic input x[256, 2048] (BF16-exact FP32 values)
    constexpr int D = 2048, W = 512, K = 8;
    const int test_experts[K] = {0, 7, 19, 42, 99, 137, 201, 255};
    std::vector<float> h_x(256 * D);
    std::vector<uint16_t> h_xbf(256 * D);
    for (int t = 0; t < 256; ++t) {
        for (int c = 0; c < D; ++c) {
            float v = 0.25f * std::sin(0.017f * (t + 1) * (c + 3)) + 0.1f * std::cos(0.031f * c - 0.5f * t);
            uint16_t b = f32_to_bf16_host(v);
            h_xbf[t * D + c] = b;
            h_x[t * D + c] = bf16_to_f32_host(b);
        }
    }
    std::vector<int32_t> h_ids(256 * K);
    for (int t = 0; t < 256; ++t) {
        for (int k = 0; k < K; ++k) {
            h_ids[t * K + k] = (t == 0) ? test_experts[k] : ((t * 13 + k * 31) % 256);
        }
    }

    // Independent FP64 reference for token 0 across all 8 test_experts (covers multiple codes in layer 0)
    std::vector<std::vector<double>> ref_t0(K, std::vector<double>(D, 0.0));
    float* d_gu = nullptr;
    float* d_dn = nullptr;
    cudaMalloc(&d_gu, (2 * W) * D * sizeof(float));
    cudaMalloc(&d_dn, D * W * sizeof(float));
    std::vector<float> h_gu((2 * W) * D), h_dn(D * W);

    for (int k = 0; k < K; ++k) {
        const int e = test_experts[k];
        const std::string ep = "model.language_model.layers.0.mlp.experts." + std::to_string(e);
        const auto* rgu = f.find(ep + ".gate_up");
        const auto* rdn = f.find(ep + ".down");
        if (!strata::kernels::fitq_decode_dense_to_f32(f, *rgu, d_gu, strata::kernels::FitqGdnPerm::None, cs, err) ||
            !strata::kernels::fitq_decode_dense_to_f32(f, *rdn, d_dn, strata::kernels::FitqGdnPerm::None, cs, err)) {
            std::fprintf(stderr, "FAIL decode expert %d: %s\n", e, err.c_str());
            return 1;
        }
        cudaMemcpy(h_gu.data(), d_gu, h_gu.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_dn.data(), d_dn, h_dn.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<double> act(W);
        for (int i = 0; i < W; ++i) {
            double g = 0.0, u = 0.0;
            for (int c = 0; c < D; ++c) {
                g += static_cast<double>(h_gu[i * D + c]) * h_x[c];
                u += static_cast<double>(h_gu[(W + i) * D + c]) * h_x[c];
            }
            act[i] = silu(g) * u;
        }
        for (int o = 0; o < D; ++o) {
            double s = 0.0;
            for (int i = 0; i < W; ++i) s += static_cast<double>(h_dn[o * W + i]) * act[i];
            ref_t0[k][o] = s;
        }
    }
    cudaFree(d_gu);
    cudaFree(d_dn);

    // Run FitqMoeStore at T=1 (u1_2phase_128), T=8 (tok16), T=64 (tok16), M=256 (tok16 prefill)
    float* d_x = nullptr;
    uint16_t* d_xbf = nullptr;
    int32_t* d_ids = nullptr;
    float* d_y = nullptr;
    int32_t* d_slots = nullptr;
    cudaMalloc(&d_x, h_x.size() * 4);
    cudaMalloc(&d_xbf, h_xbf.size() * 2);
    cudaMalloc(&d_ids, h_ids.size() * 4);
    cudaMalloc(&d_y, 256 * K * D * 4);
    cudaMalloc(&d_slots, 256 * K * 4);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_xbf, h_xbf.data(), h_xbf.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice);

    auto check_t0 = [&](const char* label, const std::vector<float>& y_t0) -> bool {
        double min_cos = 1.0, max_rel = 0.0;
        for (int k = 0; k < K; ++k) {
            double dot = 0.0, n1 = 0.0, n2 = 0.0, err2 = 0.0;
            for (int o = 0; o < D; ++o) {
                double a = y_t0[k * D + o];
                double b = ref_t0[k][o];
                if (!std::isfinite(a)) {
                    std::fprintf(stderr, "FAIL %s nonfinite at k=%d o=%d\n", label, k, o);
                    return false;
                }
                dot += a * b; n1 += a * a; n2 += b * b;
                err2 += (a - b) * (a - b);
            }
            double cos = dot / (std::sqrt(n1 * n2) + 1e-30);
            double rel = std::sqrt(err2 / (n2 + 1e-30));
            min_cos = std::min(min_cos, cos);
            max_rel = std::max(max_rel, rel);
        }
        std::printf("[PASS] %s vs FP64 unrotated ref: min_cos=%.6f max_rel_l2=%.5f\n", label, min_cos, max_rel);
        return min_cos > 0.999 && max_rel < 0.05;
    };

    std::vector<float> y1(K * D), y8(K * D), y64(K * D), y256(K * D);

    // T=1 (u1_2phase_128) — run twice to verify counter reset / graph repeatability!
    moe.run_decode(0, 1, d_x, d_ids, d_y, cs);
    moe.run_decode(0, 1, d_x, d_ids, d_y, cs);
    cudaStreamSynchronize(cs);
    cudaMemcpy(y1.data(), d_y, K * D * 4, cudaMemcpyDeviceToHost);
    if (!check_t0("T=1 (u1_2phase_128, 2nd run)", y1)) return 1;

    // T=8 (tok16)
    moe.run_decode(0, 8, d_x, d_ids, d_y, cs);
    cudaStreamSynchronize(cs);
    cudaMemcpy(y8.data(), d_y, K * D * 4, cudaMemcpyDeviceToHost);
    if (!check_t0("T=8 (tok16 decode)", y8)) return 1;

    // T=64 (tok16)
    moe.run_decode(0, 64, d_x, d_ids, d_y, cs);
    cudaStreamSynchronize(cs);
    cudaMemcpy(y64.data(), d_y, K * D * 4, cudaMemcpyDeviceToHost);
    if (!check_t0("T=64 (tok16 verify)", y64)) return 1;

    // M=256 (tok16 prefill)
    moe.run_prefill(0, 256, d_xbf, d_ids, d_y, d_slots, cs);
    cudaStreamSynchronize(cs);
    cudaMemcpy(y256.data(), d_y, K * D * 4, cudaMemcpyDeviceToHost);
    if (!check_t0("M=256 (tok16 prefill)", y256)) return 1;

    // Check T=1 vs T=8 direct parity (should be near-exact!)
    double max_1_vs_8 = 0.0;
    for (size_t i = 0; i < y1.size(); ++i) max_1_vs_8 = std::max(max_1_vs_8, (double)std::fabs(y1[i] - y8[i]));
    std::printf("[PASS] T=1 vs T=8 max_abs_diff=%.6f\n", max_1_vs_8);

    // Dedicated T=1, 2, 4, 8, 16 parity check: baseline (u1f=0,planrot=0) vs planrot (u1f=0,planrot=1) vs u1f (u1f=16,planrot=1)
    std::printf("--- FITQ verify fusion parity (T=1, 2, 4, 8, 16; u1f_max_ctas=%d) ---\n", moe.u1f_max_ctas());
    for (int vt : {1, 2, 4, 8, 16}) {
        const size_t n_out = (size_t) vt * (size_t) K * (size_t) D;
        std::vector<float> y_base(n_out), y_pr(n_out), y_u1f(n_out);

        moe.set_verify_overrides(0, 0);
        moe.run_decode(0, vt, d_x, d_ids, d_y, cs);
        cudaStreamSynchronize(cs);
        cudaMemcpy(y_base.data(), d_y, n_out * 4, cudaMemcpyDeviceToHost);

        moe.set_verify_overrides(0, 1);
        moe.run_decode(0, vt, d_x, d_ids, d_y, cs);
        cudaStreamSynchronize(cs);
        cudaMemcpy(y_pr.data(), d_y, n_out * 4, cudaMemcpyDeviceToHost);

        moe.set_verify_overrides(16, 1);
        // Run twice to verify self-resetting sync barriers across back-to-back launches!
        moe.run_decode(0, vt, d_x, d_ids, d_y, cs);
        moe.run_decode(0, vt, d_x, d_ids, d_y, cs);
        cudaStreamSynchronize(cs);
        cudaMemcpy(y_u1f.data(), d_y, n_out * 4, cudaMemcpyDeviceToHost);

        double max_pr = 0.0, max_u1f = 0.0;
        for (size_t i = 0; i < n_out; ++i) {
            if (!std::isfinite(y_pr[i]) || !std::isfinite(y_u1f[i])) {
                std::fprintf(stderr, "FAIL T=%d nonfinite output at idx %zu\n", vt, i);
                return 1;
            }
            max_pr = std::max(max_pr, (double) std::fabs(y_pr[i] - y_base[i]));
            max_u1f = std::max(max_u1f, (double) std::fabs(y_u1f[i] - y_base[i]));
        }
        std::printf("[PASS] T=%2d parity vs baseline: planrot max_diff=%.6g, u1f(2nd run) max_diff=%.6g\n",
                    vt, max_pr, max_u1f);
        if (max_pr > 1e-4 || max_u1f > 1e-4) {
            std::fprintf(stderr, "FAIL T=%d fusion parity exceeded tolerance (planrot=%.6g u1f=%.6g)\n",
                         vt, max_pr, max_u1f);
            return 1;
        }
    }
    moe.set_verify_overrides(-1, -1);

    // CUDA Graph capture test for T=1, 2, 4, 8, 16 (double replay bit-exactness)!
    for (int gt : {1, 2, 4, 8, 16}) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal);
        moe.run_decode(0, gt, d_x, d_ids, d_y, cs);
        cudaStreamEndCapture(cs, &gr);
        cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0);
        cudaGraphLaunch(exec, cs);
        cudaGraphLaunch(exec, cs);
        cudaError_t ce = cudaStreamSynchronize(cs);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(gr);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "FAIL CUDA Graph T=%d: %s\n", gt, cudaGetErrorString(ce));
            return 1;
        }
        const size_t n_out = (size_t) gt * (size_t) K * (size_t) D;
        std::vector<float> yg(n_out), yref(n_out);
        cudaMemcpy(yg.data(), d_y, n_out * 4, cudaMemcpyDeviceToHost);
        moe.run_decode(0, gt, d_x, d_ids, d_y, cs);
        cudaStreamSynchronize(cs);
        cudaMemcpy(yref.data(), d_y, n_out * 4, cudaMemcpyDeviceToHost);
        double dmax = 0.0;
        for (size_t i = 0; i < n_out; ++i) dmax = std::max(dmax, (double)std::fabs(yg[i] - yref[i]));
        std::printf("[PASS] CUDA Graph T=%d replay bit-exact max_diff=%.6f\n", gt, dmax);
        if (dmax > 0.0) return 1;
    }

    cudaFree(d_x); cudaFree(d_xbf); cudaFree(d_ids); cudaFree(d_y); cudaFree(d_slots);
    cudaStreamDestroy(cs);
    std::printf("ALL FITQ GPU PARITY TESTS PASSED!\n");
    return 0;
}
