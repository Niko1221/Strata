// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_gguf.hpp"
#include "nc_elastic.hpp"
#include "nc_kernels.cuh"
#include "nc_mmproj.hpp"
#include "nc_strata.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, ((size_t)N * K + (size_t)M * (K + N)) * 4);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path (both FP32 and BF16 output)
    const size_t deq_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0, nullptr, nullptr, deq_elems);
    __nv_bfloat16* dc_bf16 = nullptr;
    cudaMalloc(&dc_bf16, M * N * 2);
    nc_linear(handle, da, W, dc_bf16, M, ddeq, 0, nullptr, nullptr, deq_elems);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    std::vector<uint16_t> g8b(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g8b.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0, dotb = 0, nab = 0;
    for (int i = 0; i < M * N; ++i) {
        dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i];
        float bv = bf16_to_f32(g8b[i]);
        dotb += bv*ref[i]; nab += bv*bv;
    }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);
    double cos8b = dotb / (std::sqrt(nab * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) f32=%.7f bf16=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8, cos8b);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc); cudaFree(dc_bf16);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999) && (cos8b > 0.9999);
}

static bool test_fp8_f32_scale_validation() {
    bool ok = true;
    const float valid[] = {1.0f, 0.5f, 2.0f, 0.0f};
    const uint8_t expected[] = {127, 126, 128, 0};
    uint8_t converted[4] = {};
    std::string err;
    if (!nc_f32_scales_to_e8m0(valid, 4, converted, "valid", err)) {
        std::printf("[FAIL] valid FP8 scales rejected: %s\n", err.c_str());
        ok = false;
    } else {
        for (size_t i = 0; i < 4; ++i) {
            if (converted[i] != expected[i]) {
                std::printf("[FAIL] valid scale %zu converted to %u, expected %u\n", i, converted[i], expected[i]);
                ok = false;
            }
        }
    }

    const float invalid[] = {
        1.5f,
        3.0f,
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    for (float scale : invalid) {
        uint8_t out = 0xA5;
        uint32_t bits;
        std::memcpy(&bits, &scale, sizeof(bits));
        err.clear();
        if (nc_f32_scales_to_e8m0(&scale, 1, &out, "invalid", err)) {
            std::printf("[FAIL] malformed FP8 scale was accepted (bits=%08x)\n", bits);
            ok = false;
        } else if (err.empty()) {
            std::printf("[FAIL] malformed FP8 scale rejection has no error message\n");
            ok = false;
        }
    }

    std::printf("[%s] FP8 F32 scale validation\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_gpu_e8m0_255_scale() {
    // Verify GPU d_e8m0_to_f32(255) decodes as 0.0f (matching CPU nc_cpu_mxfp4*.cpp), never +inf/NaN.
    const int L = 256, I = 256;
    std::vector<uint8_t> h_w1p((size_t)I * (L / 2), 0x33u);
    std::vector<uint8_t> h_w1s((size_t)I * (L / 32), 255u);
    std::vector<uint8_t> h_w2p((size_t)L * (I / 2), 0x33u);
    std::vector<uint8_t> h_w2s((size_t)L * (I / 32), 255u);
    std::vector<uint16_t> h_lat((size_t)L, f32_to_bf16(1.0f));
    int32_t h_tok = 0;
    float h_wt = 1.0f;

    uint8_t *d_w1p = nullptr, *d_w1s = nullptr, *d_w2p = nullptr, *d_w2s = nullptr;
    __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
    float *d_acc = nullptr, *d_wt = nullptr;
    int32_t *d_tok = nullptr;
    const uint8_t **d_w1p_arr = nullptr, **d_w1s_arr = nullptr, **d_w2p_arr = nullptr, **d_w2s_arr = nullptr;
    GpuExpertGroup* d_grp = nullptr;

    cudaMalloc(&d_w1p, h_w1p.size()); cudaMalloc(&d_w1s, h_w1s.size());
    cudaMalloc(&d_w2p, h_w2p.size()); cudaMalloc(&d_w2s, h_w2s.size());
    cudaMalloc(&d_lat, (size_t)L * 2); cudaMalloc(&d_inter, (size_t)I * 2);
    cudaMalloc(&d_acc, (size_t)L * 4); cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4);
    cudaMalloc(&d_w1p_arr, sizeof(void*)); cudaMalloc(&d_w1s_arr, sizeof(void*));
    cudaMalloc(&d_w2p_arr, sizeof(void*)); cudaMalloc(&d_w2s_arr, sizeof(void*));
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(d_w1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &h_tok, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &h_wt, 4, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* s1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* s2 = d_w2s;
    cudaMemcpy(d_w1p_arr, &p1, sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s_arr, &s1, sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p_arr, &p2, sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s_arr, &s2, sizeof(void*), cudaMemcpyHostToDevice);
    GpuExpertGroup grp{d_w1p, d_w1s, d_w2p, d_w2s, 0, 1};
    cudaMemcpy(d_grp, &grp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    std::vector<float> h_out(L);
    int bad = 0;
    for (int mode = 0; mode < 2; ++mode) {
        cudaMemset(d_acc, 0, (size_t)L * 4);
        if (mode == 0) {
            nc_mxfp4_experts_gpu_batched(d_lat, d_w1p_arr, d_w1s_arr, d_w2p_arr, d_w2s_arr,
                                         d_tok, d_wt, d_inter, d_acc, 1, L, I, 7.0f, nullptr);
        } else {
            nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_tok, d_wt, d_inter, d_acc, L, I, 7.0f, nullptr, false);
        }
        cudaDeviceSynchronize();
        cudaMemcpy(h_out.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);
        for (float v : h_out) {
            if (!std::isfinite(v) || v != 0.0f) ++bad;
        }
    }

    cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc); cudaFree(d_tok); cudaFree(d_wt);
    cudaFree(d_w1p_arr); cudaFree(d_w1s_arr); cudaFree(d_w2p_arr); cudaFree(d_w2s_arr); cudaFree(d_grp);

    const bool ok = (bad == 0);
    std::printf("[%s] GPU UE8M0 scale=255 -> 0.0f parity (batched+grouped): bad=%d\n",
                ok ? "PASS/CHECK" : "FAIL", bad);
    return ok;
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::MXFP4_BLK) {
            std::uniform_int_distribution<int> ed(122, 128);
            for (int b = 0; b < K / 32; ++b) row[(size_t)b * 17u] = (uint8_t)ed(rng);
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        } else if (qt == NcQuantType::IQ2_XXS || qt == NcQuantType::IQ2_XS || qt == NcQuantType::IQ2_S ||
                   qt == NcQuantType::IQ3_XXS || qt == NcQuantType::IQ3_S || qt == NcQuantType::IQ4_XS ||
                   qt == NcQuantType::IQ1_S || qt == NcQuantType::IQ4_NL) {
            const int blk_elems = nc_qtype_block_elems(qt);
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / blk_elems; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::IQ1_M) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 56u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t sc[4];
                std::memcpy(sc, p + 48, 8);
                sc[0] = (uint16_t)((sc[0] & 0x0FFFu) | ((d & 0x000Fu) << 12));
                sc[1] = (uint16_t)((sc[1] & 0x0FFFu) | ((d & 0x00F0u) << 8));
                sc[2] = (uint16_t)((sc[2] & 0x0FFFu) | ((d & 0x0F00u) << 4));
                sc[3] = (uint16_t)((sc[3] & 0x0FFFu) | (d & 0xF000u));
                std::memcpy(p + 48, sc, 8);
            }
        }
    }
}

// AVX-512 VNNI K-quant CPU rows must be bit-identical to the AVX2+FMA multi-token kernels.
static bool test_kquant_cpu_avx512_parity() {
    if (!nc_cpu_has_avx512()) {
        std::printf("[SKIP] K-quant CPU AVX-512 parity: AVX-512 VNNI not available at runtime\n");
        return true;
    }
    if (!nc_cpu_has_avx2()) {
        std::printf("[SKIP] K-quant CPU AVX-512 parity: AVX2 reference tier not available\n");
        return true;
    }
    std::mt19937 rng(20261219);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const NcQuantType qts[5] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0
    };
    const int K_list[3] = {768, 4096, 32};
    bool ok = true;
    int total_checks = 0, total_mismatch = 0;
    for (NcQuantType qt : qts) {
        const int nK = (qt == NcQuantType::Q8_0) ? 3 : 2;
        for (int ki = 0; ki < nK; ++ki) {
            const int K = K_list[ki];
            if (qt != NcQuantType::Q8_0 && K == 32) continue;
            const int N = 4;
            const size_t rb = nc_qtype_row_bytes(qt, K);
            std::vector<uint8_t> weights((size_t)N * rb);
            fill_valid_kquant(qt, weights.data(), N, K, rng);
            for (int cnt = 1; cnt <= NC_KQUANT_MAX_GROUP; ++cnt) {
                std::vector<float> act_f32((size_t)cnt * K);
                std::vector<NcCpuActQ8_1> acts((size_t)cnt * (size_t)(K / 32));
                for (float& x : act_f32) x = dist(rng);
                for (int m = 0; m < cnt; ++m) {
                    nc_quant_f32_to_q8_1_cpu(act_f32.data() + (size_t)m * K,
                                             acts.data() + (size_t)m * (size_t)(K / 32), K);
                }
                const NcCpuActQ8_1* ptrs[NC_KQUANT_MAX_GROUP] = {};
                for (int m = 0; m < cnt; ++m) ptrs[m] = acts.data() + (size_t)m * (size_t)(K / 32);
                for (int r = 0; r < N; ++r) {
                    const uint8_t* row = weights.data() + (size_t)r * rb;
                    float ref[NC_KQUANT_MAX_GROUP] = {}, got[NC_KQUANT_MAX_GROUP] = {};
                    nc_kquant_row_multi_tok_cpu_isa(1, qt, row, ptrs, cnt, K, ref);
                    nc_kquant_row_multi_tok_cpu_isa(3, qt, row, ptrs, cnt, K, got);
                    for (int m = 0; m < cnt; ++m) {
                        uint32_t a = 0, b = 0;
                        std::memcpy(&a, &ref[m], 4);
                        std::memcpy(&b, &got[m], 4);
                        ++total_checks;
                        if (a != b) {
                            ++total_mismatch;
                            if (total_mismatch <= 8) {
                                std::printf("[FAIL] K-quant AVX-512 parity %s K=%d cnt=%d row=%d tok=%d: avx2=%.9g avx512=%.9g\n",
                                            nc_qtype_name(qt), K, cnt, r, m, ref[m], got[m]);
                            }
                        }
                    }
                }
            }
        }
    }
    ok &= (total_mismatch == 0);
    std::printf("[%s] K-quant CPU AVX-512 vs AVX2 bit parity: checks=%d mismatches=%d\n",
                ok ? "PASS/CHECK" : "FAIL", total_checks, total_mismatch);

    // The CPU pool must evaluate a 32-token K-quant group identically to four 8-token groups (tokens are independent).
    {
        const int L = 768, I = 1024, T = NC_KQUANT_MAX_GROUP;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(NcQuantType::Q4_K, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(NcQuantType::Q6_K, I);
        std::vector<uint8_t> w1(w1b), w2(w2b);
        fill_valid_kquant(NcQuantType::Q4_K, w1.data(), I, L, rng);
        fill_valid_kquant(NcQuantType::Q6_K, w2.data(), L, I, rng);
        std::vector<float> lat((size_t)T * L);
        for (float& x : lat) x = dist(rng);
        std::vector<float> out32((size_t)T * L, 0.0f), out8((size_t)T * L, 0.0f);
        CpuMxfp4Pool pool(4);
        CpuExpertGroup g32{};
        g32.fmt = ExpertFmt::KQUANT; g32.w1_qtype = NcQuantType::Q4_K; g32.w2_qtype = NcQuantType::Q6_K;
        g32.w1_packed = w1.data(); g32.w2_packed = w2.data(); g32.count = T;
        for (int t = 0; t < T; ++t) { g32.token_idx[t] = t; g32.weight[t] = 0.75f; }
        pool.run_groups(&g32, 1, lat.data(), out32.data(), T, L, I, 16.0f);
        CpuExpertGroup g8[4] = {};
        for (int g = 0; g < 4; ++g) {
            g8[g].fmt = ExpertFmt::KQUANT; g8[g].w1_qtype = NcQuantType::Q4_K; g8[g].w2_qtype = NcQuantType::Q6_K;
            g8[g].w1_packed = w1.data(); g8[g].w2_packed = w2.data(); g8[g].count = 8;
            for (int j = 0; j < 8; ++j) {
                const int t = g * 8 + j;
                g8[g].token_idx[j] = t; g8[g].weight[j] = 0.75f;
            }
        }
        pool.run_groups(g8, 4, lat.data(), out8.data(), T, L, I, 16.0f);
        int pool_mismatch = 0;
        for (size_t i = 0; i < out32.size(); ++i) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &out32[i], 4);
            std::memcpy(&b, &out8[i], 4);
            if (a != b) ++pool_mismatch;
        }
        const bool pool_ok = (pool_mismatch == 0);
        std::printf("[%s] K-quant CPU pool 32-token group vs 4x8 groups: mismatches=%d\n",
                    pool_ok ? "PASS/CHECK" : "FAIL", pool_mismatch);
        ok &= pool_ok;
    }
    return ok;
}

// AVX2 and AVX-512 IQ2_XXS / IQ2_XS / IQ3_XXS / MXFP4 expert rows against the scalar reference (isa 0). The kernels sum in a
// different order, so the check is relative to the largest output.
static bool test_kquant_cpu_avx2_iq_parity() {
    if (!nc_cpu_has_avx2()) {
        std::printf("[SKIP] IQ/MXFP4 CPU AVX2 parity: AVX2 not available at runtime\n");
        return true;
    }
    std::mt19937 rng(20261220);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const NcQuantType qts[4] = {NcQuantType::IQ2_XXS, NcQuantType::IQ2_XS, NcQuantType::IQ3_XXS, NcQuantType::MXFP4_BLK};
    bool ok = true;
    for (NcQuantType qt : qts) {
        double worst = 0.0;
        for (int K : {768, 4096, 96}) {
            if (K == 96 && qt != NcQuantType::MXFP4_BLK) continue;  // odd block count: the AVX-512 MXFP4 tail
            const int N = 6;
            const size_t rb = nc_qtype_row_bytes(qt, K);
            std::vector<uint8_t> weights((size_t)N * rb);
            fill_valid_kquant(qt, weights.data(), N, K, rng);
            for (int cnt : {1, 2, 5, 16, NC_KQUANT_MAX_GROUP}) {
                std::vector<float> act_f32((size_t)cnt * K);
                std::vector<NcCpuActQ8_1> acts((size_t)cnt * (size_t)(K / 32));
                for (float& x : act_f32) x = dist(rng);
                const NcCpuActQ8_1* ptrs[NC_KQUANT_MAX_GROUP] = {};
                for (int m = 0; m < cnt; ++m) {
                    nc_quant_f32_to_q8_1_cpu(act_f32.data() + (size_t)m * K, acts.data() + (size_t)m * (size_t)(K / 32), K);
                    ptrs[m] = acts.data() + (size_t)m * (size_t)(K / 32);
                }
                double amax = 0.0, dmax = 0.0;
                for (int r = 0; r < N; ++r) {
                    float ref[NC_KQUANT_MAX_GROUP] = {}, got[NC_KQUANT_MAX_GROUP] = {};
                    nc_kquant_row_multi_tok_cpu_isa(0, qt, weights.data() + (size_t)r * rb, ptrs, cnt, K, ref);
                    for (int isa : {1, 3}) {
                        if (isa == 3 && !nc_cpu_has_avx512()) continue;
                        nc_kquant_row_multi_tok_cpu_isa(isa, qt, weights.data() + (size_t)r * rb, ptrs, cnt, K, got);
                        for (int m = 0; m < cnt; ++m) {
                            amax = std::max(amax, (double)std::fabs(ref[m]));
                            dmax = std::max(dmax, (double)std::fabs(ref[m] - got[m]));
                        }
                    }
                }
                worst = std::max(worst, dmax / (amax + 1e-30));
            }
        }
        const bool pass = worst < 2e-6;
        std::printf("[%s] IQ/MXFP4 CPU AVX2+AVX-512 vs scalar %-9s worst rel err %.2e\n", pass ? "PASS" : "FAIL", nc_qtype_name(qt), worst);
        ok &= pass;
    }
    return ok;
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[20] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K, NcQuantType::IQ2_XXS, NcQuantType::IQ2_XS, NcQuantType::IQ2_S,
        NcQuantType::IQ3_XXS, NcQuantType::IQ3_S, NcQuantType::IQ4_NL, NcQuantType::IQ4_XS,
        NcQuantType::IQ1_S, NcQuantType::IQ1_M, NcQuantType::MXFP4_BLK
    };
    // (w1, w2) expert pairs: each type with itself, then the mixed layers of the GSQ-RCO quants.
    std::vector<std::pair<NcQuantType, NcQuantType>> cases;
    for (NcQuantType q : qts) cases.push_back({q, q});
    cases.push_back({NcQuantType::MXFP4_BLK, NcQuantType::IQ2_XS});
    cases.push_back({NcQuantType::MXFP4_BLK, NcQuantType::IQ3_XXS});
    cases.push_back({NcQuantType::IQ3_XXS, NcQuantType::MXFP4_BLK});
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (const auto& pr : cases) {
        const NcQuantType qt = pr.first, qt2 = pr.second;
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + 16 * (K + N)) * 4);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt2, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt2, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt2;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt2, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 1b) Tensor-core grouped MoE (T=5 in one 64-token tile), where the pair is supported (sm_80+)
        double cos_tc = 1.0;
        int dev = 0, sm_major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
        const bool tc_pair = sm_major >= 8 && nc_kquant_grouped_tc_supported(qt, qt2, L, I);
        if (tc_pair) {
            cudaMemset(d_acc, 0, (size_t)T * L * 4);
            nc_kquant_experts_gpu_grouped(qt, qt2, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                          d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr, true);
            cudaDeviceSynchronize();
            std::vector<float> gpu_tc((size_t)T * L);
            cudaMemcpy(gpu_tc.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
            double dt = 0, na_t = 0, nb_t = 0;
            for (int i = 0; i < T * L; ++i) {
                dt += (double)cpu_out[i] * (double)gpu_tc[i];
                na_t += (double)cpu_out[i] * (double)cpu_out[i];
                nb_t += (double)gpu_tc[i] * (double)gpu_tc[i];
            }
            cos_tc = dt / (std::sqrt(na_t * nb_t) + 1e-12);
        }

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt2, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        char tc_txt[32] = "";
        if (tc_pair) std::snprintf(tc_txt, sizeof(tc_txt), " tc_grp5=%.7f", cos_tc);
        std::printf("[PASS/CHECK] K-Quant %-4s%s%s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f%s\n",
                    nc_qtype_name(qt), qt2 == qt ? "" : "/", qt2 == qt ? "" : nc_qtype_name(qt2), min_cos, cos_bat, cos_grp, tc_txt);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999 || cos_tc < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

// Tensor-core grouped prefill with full 64-token tiles: one expert with 100 tokens (two token chunks, shuffled token
// ids) against the dp4a grouped kernels fed the same tokens in groups of 8.
static bool test_kquant_grouped_tc_large() {
    int dev = 0, sm_major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm_major, cudaDevAttrComputeCapabilityMajor, dev);
    if (sm_major < 8) {
        std::printf("[SKIP] K-quant tensor-core grouped prefill: needs sm_80+\n");
        return true;
    }
    std::mt19937 rng(9119);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int L = 768, I = 1024, T = 100;
    const std::pair<NcQuantType, NcQuantType> pairs[] = {
        {NcQuantType::MXFP4_BLK, NcQuantType::IQ2_XS}, {NcQuantType::IQ3_XXS, NcQuantType::IQ2_XXS},
        {NcQuantType::IQ4_XS, NcQuantType::Q8_0}, {NcQuantType::IQ4_NL, NcQuantType::IQ3_XXS},
    };
    bool ok = true;
    for (const auto& pr : pairs) {
        const NcQuantType q1 = pr.first, q2 = pr.second;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(q1, L), w2b = (size_t)L * nc_qtype_row_bytes(q2, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(q1, hw1.data(), I, L, rng);
        fill_valid_kquant(q2, hw2.data(), L, I, rng);
        std::vector<uint16_t> lat((size_t)T * L);
        for (auto& v : lat) v = f32_to_bf16(dist(rng) * 0.5f);
        std::vector<int32_t> tok(T);
        std::vector<float> wt(T);
        for (int i = 0; i < T; ++i) { tok[i] = i; wt[i] = 0.3f + 0.01f * i; }
        std::shuffle(tok.begin(), tok.end(), rng);

        uint8_t *dw1, *dw2, *d_lq8, *d_gq8, *d_iq8;
        __nv_bfloat16 *d_lat, *d_inter;
        float *d_acc, *d_wt;
        int32_t* d_tok;
        GpuExpertGroup* d_grp;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, lat.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_lq8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_gq8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_iq8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_tok, (size_t)T * 4); cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMemcpy(d_tok, tok.data(), (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, wt.data(), (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup) * 16);

        std::vector<float> ref((size_t)T * L), got((size_t)T * L);
        // reference: groups of 8
        std::vector<GpuExpertGroup> g8;
        for (int i = 0; i < T; i += 8) g8.push_back(GpuExpertGroup{dw1, nullptr, dw2, nullptr, i, std::min(8, T - i)});
        cudaMemcpy(d_grp, g8.data(), g8.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        nc_kquant_experts_gpu_grouped(q1, q2, d_lat, T, d_grp, (int)g8.size(), T, d_tok, d_wt,
                                      d_inter, d_lq8, d_gq8, d_iq8, d_acc, L, I, 16.0f, nullptr, false);
        cudaDeviceSynchronize();
        cudaMemcpy(ref.data(), d_acc, ref.size() * 4, cudaMemcpyDeviceToHost);
        // tensor cores: one group of 100
        GpuExpertGroup g1{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &g1, sizeof(g1), cudaMemcpyHostToDevice);
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        nc_kquant_experts_gpu_grouped(q1, q2, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lq8, d_gq8, d_iq8, d_acc, L, I, 16.0f, nullptr, true);
        const cudaError_t e = cudaDeviceSynchronize();
        cudaMemcpy(got.data(), d_acc, got.size() * 4, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0, worst_row = 1.0;
        for (int t = 0; t < T; ++t) {
            double rd = 0, ra = 0, rb2 = 0;
            for (int i = 0; i < L; ++i) {
                const double a = ref[(size_t)t * L + i], b = got[(size_t)t * L + i];
                rd += a * b; ra += a * a; rb2 += b * b;
            }
            worst_row = std::min(worst_row, rd / (std::sqrt(ra * rb2) + 1e-30));
            dot += rd; na += ra; nb += rb2;
        }
        const double cs = dot / (std::sqrt(na * nb) + 1e-30);
        const bool pass = e == cudaSuccess && cs > 0.99999 && worst_row > 0.9999;
        std::printf("[%s] K-quant TC grouped %s/%s T=%d one group vs dp4a groups of 8: cos=%.7f worst token=%.7f%s\n",
                    pass ? "PASS" : "FAIL", nc_qtype_name(q1), nc_qtype_name(q2), T, cs, worst_row,
                    e == cudaSuccess ? "" : cudaGetErrorString(e));
        ok &= pass;
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_lq8); cudaFree(d_gq8);
        cudaFree(d_iq8); cudaFree(d_acc); cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_grp);
    }
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    // Multi-token T=3 fused Q8_1 parity (MTP verify batching)
    {
        const int Tm = 3;
        std::vector<float> h_st3((size_t)Tm * R * H), h_f3((size_t)Tm * H);
        std::vector<uint16_t> h_bf3((size_t)Tm * H);
        for (auto& x : h_st3) x = dist(rng);
        for (auto& x : h_bf3) x = f32_to_bf16(dist(rng));
        float *dst3 = nullptr, *df3 = nullptr;
        __nv_bfloat16 *din3 = nullptr, *dout3 = nullptr;
        uint8_t *dqf3 = nullptr, *dqr3 = nullptr;
        cudaMalloc(&dst3, h_st3.size() * 4); cudaMalloc(&df3, h_f3.size() * 4);
        cudaMalloc(&din3, h_bf3.size() * 2); cudaMalloc(&dout3, h_bf3.size() * 2);
        cudaMalloc(&dqf3, Tm * q8_bytes);    cudaMalloc(&dqr3, Tm * q8_bytes);
        cudaMemcpy(dst3, h_st3.data(), h_st3.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(din3, h_bf3.data(), h_bf3.size() * 2, cudaMemcpyHostToDevice);
        auto cmp3 = [&](const char* label) -> bool {
            cudaDeviceSynchronize();
            std::vector<uint8_t> a(Tm * q8_bytes), b(Tm * q8_bytes);
            cudaMemcpy(a.data(), dqf3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dqr3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) bad++;
            if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s (T=3): byte_diff=%d\n", label, bad);
            return bad == 0;
        };
        nc_wide_read_rmsnorm(dst3, d_rp, d_nw, dout3, Tm, H, R, 1e-5f, nullptr, true, dqf3);
        nc_quant_bf16_to_act_img(dout3, dqr3, Tm, H, nullptr);
        ok &= cmp3("wide_read_rmsnorm_T3");
        nc_bf16_to_f32(din3, df3, (int64_t)Tm * H, nullptr, dqf3, H);
        nc_quant_bf16_to_act_img(din3, dqr3, Tm, H, nullptr);
        ok &= cmp3("bf16_to_f32_T3");
        cudaFree(dst3); cudaFree(df3); cudaFree(din3); cudaFree(dout3); cudaFree(dqf3); cudaFree(dqr3);
    }

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (7 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, ((size_t)2052 + KV) * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        std::printf("[PASS/CHECK] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    (unsigned)to_res, (unsigned)ab_res);
        if (to_res != 1u || ab_res != 2u) ok = false;

        float* d_guard_dst = nullptr;
        float* d_guard_src = nullptr;
        cudaMalloc(&d_guard_dst, 4 * sizeof(float));
        cudaMalloc(&d_guard_src, 4 * sizeof(float));
        const float h_dst[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float h_src[4] = {10.0f, 20.0f, 30.0f, 40.0f};
        cudaMemcpy(d_guard_src, h_src, sizeof(h_src), cudaMemcpyHostToDevice);
        bool guard_ok = true;
        for (uint32_t expected : {1u, 2u}) {
            cudaMemcpy(d_guard_dst, h_dst, sizeof(h_dst), cudaMemcpyHostToDevice);
            *h_flag = 0;
            *h_abort = (expected == 2u) ? 1u : 0u;
            *h_to = 0;
            const uint64_t timeout = (expected == 1u) ? 5000000ULL : 5000000000ULL;
            nc_wait_flag_ge(d_flag, 1u, s, d_abort, timeout, d_to);
            nc_add_f32(d_guard_dst, d_guard_src, 4, s, d_to);
            cudaStreamSynchronize(s);
            float out[4];
            cudaMemcpy(out, d_guard_dst, sizeof(out), cudaMemcpyDeviceToHost);
            guard_ok &= (*h_to == expected) && std::equal(h_dst, h_dst + 4, out);
        }
        std::printf("[PASS/CHECK] Peer Direct Guarded Add: %s\n", guard_ok ? "OK" : "FAIL");
        if (!guard_ok) ok = false;
        cudaFree(d_guard_dst);
        cudaFree(d_guard_src);

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 GPU1->GPU0 test requires >= 2 CUDA devices (found %d)\n", dev_count);
        return ok;
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream, d_to_main);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow 2 chunks & return 1 OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

// Regression (fork PR #67): the top 24 SplitMix bits 0xFFFFFF + 0.5 round to 1.0 in float, -logf(-logf(1)) = +inf, and a token with
// logit -20 beat logit 0. With the draw clamped below 1 the logit-0 token must win for this seed.
static bool test_gumbel_top_draw_clamp() {
    float h[2] = {-20.0f, 0.0f};
    float* d_logits = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, sizeof(h));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    cudaMemcpy(d_logits, h, sizeof(h), cudaMemcpyHostToDevice);
    nc_sample_gumbel_f32(d_logits, 2, 1.0f, 0.0f, 0x70c243c2e68f4879ULL, d_id, d_val, nullptr);
    int32_t id = -1;
    cudaMemcpy(&id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_val); cudaFree(d_id);
    const bool ok = (id == 1);
    std::printf("[%s] Gumbel sampler top-draw clamp (seed 0x70c243c2e68f4879, logits [-20, 0]): picked %d\n", ok ? "PASS/CHECK" : "FAIL", (int)id);
    return ok;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    // Token 0 draws 0xFFFFFF in the top 24 bits. An infinite Gumbel would make it win.
    const float edge_logits[] = {-20.0f, 0.0f};
    int32_t edge_id = -1;
    float edge_score = std::numeric_limits<float>::quiet_NaN();
    cudaError_t err = cudaMemcpy(d_logits, edge_logits, sizeof(edge_logits), cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        nc_sample_gumbel_f32(d_logits, 2, 1.0f, 0.0f, 0x70c243c2e68f4879ULL, d_out_id, d_max_val, nullptr);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) err = cudaDeviceSynchronize();
    if (err == cudaSuccess) err = cudaMemcpy(&edge_id, d_out_id, sizeof(edge_id), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(&edge_score, d_max_val, sizeof(edge_score), cudaMemcpyDeviceToHost);
    const bool edge_ok = err == cudaSuccess && edge_id == 1 && std::isfinite(edge_score);
    std::printf("[%s] GPU Sampling top bin: err=%d id=%d score=%g\n",
                edge_ok ? "PASS/CHECK" : "FAIL", (int)err, edge_id, edge_score);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass && edge_ok;
}

static bool test_gpu_topk_histogram_filter() {
    const int V = 262144;
    std::vector<float> h_logits(V);
    for (int i = 0; i < V; ++i) {
        // 4096 logits sit within 8.0 of max (would overflow MAX_CAND=1024 under min_p=1e-6 at temp=0.7)
        h_logits[(size_t)i] = (i < 4096) ? (5.0f - 0.0005f * (float)i) : -12.0f;
    }
    h_logits[V - 1] = -INFINITY; // verify non-finite logits don't corrupt histogram indexing
    std::vector<int> expected_top20;
    for (int k = 0; k < 25; ++k) {
        int id = 5000 + k * 9973;
        h_logits[(size_t)id] = 12.0f - 0.2f * (float)k;
        if (k < 20) expected_top20.push_back(id);
    }
    float* d_logits = nullptr; float* d_max = nullptr; int32_t* d_cnt = nullptr;
    float* d_cval = nullptr; int32_t* d_cid = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max, 64 * sizeof(float));
    cudaMalloc(&d_cnt, sizeof(int32_t));
    cudaMalloc(&d_cval, 1024 * sizeof(float));
    cudaMalloc(&d_cid, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    // Without top_k histogram, min_p=0.0 overflows MAX_CAND=1024; with top_k=20 it must stay in [20, 1024]
    nc_filter_logits_f32(d_logits, V, 0.7f, 0.0f, d_max, d_cnt, d_cval, d_cid, 1024, nullptr, 0);
    int32_t cnt_no_topk = 0;
    cudaMemcpy(&cnt_no_topk, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    nc_filter_logits_f32(d_logits, V, 0.7f, 0.0f, d_max, d_cnt, d_cval, d_cid, 1024, nullptr, 20);
    int32_t cnt = 0;
    cudaMemcpy(&cnt, d_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
    bool pass = (cnt_no_topk > 1024 && cnt >= 20 && cnt <= 1024);
    if (pass) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        cudaMemcpy(vals.data(), d_cval, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(ids.data(), d_cid, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost);
        std::vector<std::pair<float, int>> cands;
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (int k = 0; k < 20; ++k) {
            if (cands[(size_t)k].second != expected_top20[(size_t)k]) pass = false;
        }
    }
    cudaFree(d_logits); cudaFree(d_max); cudaFree(d_cnt); cudaFree(d_cval); cudaFree(d_cid);
    std::printf("[%s] GPU top_k=20 histogram filter (min_p=0.0, V=%d): no_topk_cnt=%d topk_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, cnt_no_topk, cnt);
    return pass;
}

static bool test_mxfp4_tc_grouped_parity() {
#if defined(STRATA_USE_HIP)
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on HIP (nvcuda::wmma kernels are CUDA-only)\n");
    return true;
#endif
    if (nc_device_sm_version(0) < 70) {
        std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on sm_%d (< sm_70, no fp16 WMMA branch)\n", nc_device_sm_version(0));
        return true;
    }
    const int T = 32, L = 768, I = 768;
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return cos_sim > 0.999;
}

static bool test_moe_combine_determinism() {
    const int E = 16, K = 10, L = 768, I = 1024, T_DEC = 4, T_PF = 32;
    const float clamp = 7.0f;
    std::mt19937 rng(988203);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_int_distribution<int> sc(120, 130);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    const size_t w1p_b = (size_t)I * (L / 2), w1s_b = (size_t)I * (L / 32);
    const size_t w2p_b = (size_t)L * (I / 2), w2s_b = (size_t)L * (I / 32);
    std::vector<uint8_t> hw1p((size_t)E * w1p_b), hw1s((size_t)E * w1s_b);
    std::vector<uint8_t> hw2p((size_t)E * w2p_b), hw2s((size_t)E * w2s_b);
    for (auto& b : hw1p) b = (uint8_t)u8(rng);
    for (auto& b : hw2p) b = (uint8_t)u8(rng);
    for (auto& b : hw1s) b = (uint8_t)sc(rng);
    for (auto& b : hw2s) b = (uint8_t)sc(rng);

    std::vector<uint16_t> hlat((size_t)T_PF * L);
    for (auto& v : hlat) v = f32_to_bf16(dist(rng));

    uint8_t *dw1p = nullptr, *dw1s = nullptr, *dw2p = nullptr, *dw2s = nullptr;
    __nv_bfloat16 *dlat = nullptr, *dinter = nullptr;
    float *dacc = nullptr, *dslot = nullptr, *dwts = nullptr;
    int32_t *dtoks = nullptr, *dslts = nullptr;
    const uint8_t **pw1 = nullptr, **ps1 = nullptr, **pw2 = nullptr, **ps2 = nullptr;
    GpuExpertGroup* dgrps = nullptr;

    const size_t max_tasks = (size_t)T_PF * K;
    cudaMalloc(&dw1p, hw1p.size()); cudaMalloc(&dw1s, hw1s.size());
    cudaMalloc(&dw2p, hw2p.size()); cudaMalloc(&dw2s, hw2s.size());
    cudaMalloc(&dlat, hlat.size() * 2);
    cudaMalloc(&dinter, max_tasks * I * 2);
    cudaMalloc(&dacc, (size_t)T_PF * L * sizeof(float));
    cudaMalloc(&dslot, max_tasks * L * sizeof(float));
    cudaMalloc(&dtoks, max_tasks * sizeof(int32_t));
    cudaMalloc(&dslts, max_tasks * sizeof(int32_t));
    cudaMalloc(&dwts, max_tasks * sizeof(float));
    cudaMalloc(&pw1, K * sizeof(void*)); cudaMalloc(&ps1, K * sizeof(void*));
    cudaMalloc(&pw2, K * sizeof(void*)); cudaMalloc(&ps2, K * sizeof(void*));
    cudaMalloc(&dgrps, max_tasks * sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, hw1p.data(), hw1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, hw1s.data(), hw1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, hw2p.data(), hw2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, hw2s.data(), hw2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, hlat.data(), hlat.size() * 2, cudaMemcpyHostToDevice);

    // Build deterministic routing table [T_PF, K] with distinct experts per token and shared experts across tokens
    std::vector<int> r_exp(max_tasks);
    std::vector<float> r_wt(max_tasks);
    for (int t = 0; t < T_PF; ++t) {
        for (int k = 0; k < K; ++k) {
            r_exp[(size_t)t * K + k] = (t * 3 + k * 5 + 1) % E;
            r_wt[(size_t)t * K + k]  = 0.05f + 0.02f * (float)k + 0.001f * (float)t;
        }
    }

    bool ok = true;
    // 1. Batched T=1 row-by-row (2 runs) vs Grouped T=4 non-TC (8 runs): must be 0 differing bits
    std::vector<float> seq1((size_t)T_DEC * L), seq2((size_t)T_DEC * L);
    for (int rep = 0; rep < 2; ++rep) {
        std::vector<float>& dst = (rep == 0) ? seq1 : seq2;
        for (int t = 0; t < T_DEC; ++t) {
            std::vector<const uint8_t*> hw1(K), hs1(K), hw2(K), hs2(K);
            std::vector<int32_t> htk(K, 0), hsl(K);
            std::vector<float> hwt(K);
            for (int k = 0; k < K; ++k) {
                int e = r_exp[(size_t)t * K + k];
                hw1[k] = dw1p + (size_t)e * w1p_b; hs1[k] = dw1s + (size_t)e * w1s_b;
                hw2[k] = dw2p + (size_t)e * w2p_b; hs2[k] = dw2s + (size_t)e * w2s_b;
                hsl[k] = k;
                hwt[k] = r_wt[(size_t)t * K + k];
            }
            cudaMemcpy(pw1, hw1.data(), K * sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemcpy(ps1, hs1.data(), K * sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemcpy(pw2, hw2.data(), K * sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemcpy(ps2, hs2.data(), K * sizeof(void*), cudaMemcpyHostToDevice);
            cudaMemcpy(dtoks, htk.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(dslts, hsl.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice);
            cudaMemcpy(dwts,  hwt.data(), K * sizeof(float),   cudaMemcpyHostToDevice);
            cudaMemset(dacc, 0, (size_t)L * sizeof(float));
            nc_mxfp4_experts_gpu_batched(dlat + (size_t)t * L, pw1, ps1, pw2, ps2, dtoks, dwts,
                                         dinter, dacc, K, L, I, clamp, nullptr, dslot, dslts, 1, K);
            cudaDeviceSynchronize();
            cudaMemcpy(dst.data() + (size_t)t * L, dacc, (size_t)L * sizeof(float), cudaMemcpyDeviceToHost);
        }
    }
    size_t seq_rep_diff = 0;
    for (size_t i = 0; i < seq1.size(); ++i) seq_rep_diff += (std::memcmp(&seq1[i], &seq2[i], 4) != 0);

    auto build_groups = [&](int T, int max_g, std::vector<GpuExpertGroup>& grps,
                            std::vector<int32_t>& toks, std::vector<int32_t>& slts, std::vector<float>& wts) {
        grps.clear(); toks.clear(); slts.clear(); wts.clear();
        for (int e = 0; e < E; ++e) {
            std::vector<int> ts, ks;
            for (int t = 0; t < T; ++t)
                for (int k = 0; k < K; ++k)
                    if (r_exp[(size_t)t * K + k] == e) { ts.push_back(t); ks.push_back(k); }
            for (size_t off = 0; off < ts.size(); off += (size_t)max_g) {
                int c = (int)std::min<size_t>((size_t)max_g, ts.size() - off);
                GpuExpertGroup g{};
                g.w1_packed = dw1p + (size_t)e * w1p_b; g.w1_scale = dw1s + (size_t)e * w1s_b;
                g.w2_packed = dw2p + (size_t)e * w2p_b; g.w2_scale = dw2s + (size_t)e * w2s_b;
                g.tok_offset = (int32_t)toks.size();
                g.count = c;
                grps.push_back(g);
                for (int j = 0; j < c; ++j) {
                    int t = ts[off + j], k = ks[off + j];
                    toks.push_back(t);
                    slts.push_back(t * K + k);
                    wts.push_back(r_wt[(size_t)t * K + k]);
                }
            }
        }
    };

    std::vector<GpuExpertGroup> hgrps;
    std::vector<int32_t> htoks, hslts;
    std::vector<float> hwts;
    build_groups(T_DEC, 8, hgrps, htoks, hslts, hwts);
    cudaMemcpy(dgrps, hgrps.data(), hgrps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, htoks.data(), htoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dslts, hslts.data(), hslts.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dwts,  hwts.data(),  hwts.size()  * sizeof(float),   cudaMemcpyHostToDevice);

    size_t grp_vs_seq_diff = 0;
    for (int rep = 0; rep < 8; ++rep) {
        std::vector<float> got((size_t)T_DEC * L);
        cudaMemset(dacc, 0, got.size() * sizeof(float));
        nc_mxfp4_experts_gpu_grouped(dlat, dgrps, (int)hgrps.size(), dtoks, dwts, dinter, dacc,
                                     L, I, clamp, nullptr, false, dslot, dslts, T_DEC, K);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dacc, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < got.size(); ++i) grp_vs_seq_diff += (std::memcmp(&got[i], &seq1[i], 4) != 0);
    }

    // 2. Prefill TC grouped (T=32, use_tc=true): 8 runs must be 0 differing bits
    build_groups(T_PF, 64, hgrps, htoks, hslts, hwts);
    cudaMemcpy(dgrps, hgrps.data(), hgrps.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, htoks.data(), htoks.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dslts, hslts.data(), hslts.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dwts,  hwts.data(),  hwts.size()  * sizeof(float),   cudaMemcpyHostToDevice);

    std::vector<float> tc_ref((size_t)T_PF * L);
    size_t tc_rep_diff = 0;
    for (int rep = 0; rep < 8; ++rep) {
        std::vector<float> got((size_t)T_PF * L);
        cudaMemset(dacc, 0, got.size() * sizeof(float));
        nc_mxfp4_experts_gpu_grouped(dlat, dgrps, (int)hgrps.size(), dtoks, dwts, dinter, dacc,
                                     L, I, clamp, nullptr, true, dslot, dslts, T_PF, K);
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dacc, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (rep == 0) tc_ref = got;
        else for (size_t i = 0; i < got.size(); ++i) tc_rep_diff += (std::memcmp(&got[i], &tc_ref[i], 4) != 0);
    }

    const bool cuda_ok = (cudaGetLastError() == cudaSuccess);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dacc); cudaFree(dslot);
    cudaFree(dtoks); cudaFree(dslts); cudaFree(dwts);
    cudaFree(pw1); cudaFree(ps1); cudaFree(pw2); cudaFree(ps2); cudaFree(dgrps);

    ok = cuda_ok && (seq_rep_diff == 0) && (grp_vs_seq_diff == 0) && (tc_rep_diff == 0);
    std::printf("[%s] MoE MXFP4 combine determinism (batched==grouped + TC prefill): seq_rep=%zu grp_vs_seq=%zu tc_rep=%zu\n",
                ok ? "PASS/CHECK" : "FAIL", seq_rep_diff, grp_vs_seq_diff, tc_rep_diff);
    return ok;
}

static bool test_mmproj_gguf() {
    NcMmprojEncoder enc;
    std::vector<uint16_t> out;
    int toks = 0;
    std::string err;
    if (enc.encode_rgb(nullptr, 0, 0, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb should fail when unloaded\n");
        return false;
    }
    const char* mp = std::getenv("STRATA_TEST_MMPROJ");
    FILE* fp = (mp && mp[0]) ? std::fopen(mp, "rb") : nullptr;
    if (!fp) {
        std::printf("[PASS/CHECK] mmproj GGUF guard OK (STRATA_TEST_MMPROJ unset, skipped live encode)\n");
        return true;
    }
    std::fclose(fp);
    if (!enc.load(mp, 0, err)) {
        std::printf("[FAIL] mmproj load failed: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> rgb(56 * 56 * 3, 128);
    if (!enc.encode_rgb(rgb.data(), 56, 56, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb(56x56) failed: %s\n", err.c_str());
        return false;
    }
    const int expect_toks = enc.needs_img_break() ? 4 : 5;
    bool pass = (toks == expect_toks && (int)out.size() == expect_toks * 3072);
    std::printf("[%s] mmproj GGUF Pixtral (56x56 -> %d vision tokens, dim=%d)\n",
                pass ? "PASS/CHECK" : "FAIL", toks, enc.config().projection_dim);
    return pass;
}

// Minimal single-tensor F32 GGUF writer for reader-lifetime tests.
static bool write_minimal_gguf(const std::filesystem::path& path, float value) {
    std::vector<uint8_t> bytes;
    auto put_u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
    };
    auto put_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) bytes.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
    };
    auto put_str = [&](const std::string& s) {
        put_u64(static_cast<uint64_t>(s.size()));
        for (char c : s) bytes.push_back(static_cast<uint8_t>(c));
    };

    bytes.insert(bytes.end(), {'G', 'G', 'U', 'F'});
    put_u32(3);         // GGUF version
    put_u64(1);         // tensor count
    put_u64(0);         // metadata KV count
    put_str("x");       // tensor name
    put_u32(1);         // ndim
    put_u64(1);         // dim[0]
    put_u32(0);         // gguf type: F32
    put_u64(0);         // relative offset

    while (bytes.size() % 32 != 0) bytes.push_back(0);

    uint32_t fbits = 0;
    std::memcpy(&fbits, &value, sizeof(fbits));
    for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<uint8_t>((fbits >> (8 * i)) & 0xFF));

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(f);
}

// Regression test for the persistent per-thread Windows FILE-handle cache: after switching,
// reopening, or concurrently using readers, positional reads must return each shard path's own
// data. Guards the path-keyed handle hardening (5ea0ed998) with pure value assertions, so the
// same cases also run on POSIX, where pread() covers them natively.
static bool test_gguf_handle_lifetime() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "strata_nc_gguf_handle_test";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path file_a = dir / "a.gguf";
    const fs::path file_b = dir / "b.gguf";

    bool pass = true;
    do {
        if (!write_minimal_gguf(file_a, 1.0f) || !write_minimal_gguf(file_b, 2.0f)) {
            std::printf("[FAIL] could not create minimal GGUF test files\n");
            pass = false;
            break;
        }
        auto read_val = [&](NcGgufDir& g, const char* what, float want) -> bool {
            std::string err;
            std::vector<float> out;
            if (!g.read_tensor_f32("x", out, err)) {
                std::printf("[FAIL] %s read failed: %s\n", what, err.c_str());
                return false;
            }
            if (out.size() != 1 || out[0] != want) {
                std::printf("[FAIL] %s returned wrong value (expected %.1f)\n", what, want);
                return false;
            }
            return true;
        };

        // 1) One reader object, switched across GGUFs: the handle cache must not alias the
        //    previous shard's handle when the path changes, nor a stale handle on reopen.
        {
            NcGgufDir gguf;
            std::string err;
            if (!gguf.open(file_a.string(), err)) { std::printf("[FAIL] open(a): %s\n", err.c_str()); pass = false; break; }
            if (!read_val(gguf, "a.gguf", 1.0f)) { pass = false; break; }
            gguf.close();
            if (!gguf.open(file_b.string(), err)) { std::printf("[FAIL] open(b): %s\n", err.c_str()); pass = false; break; }
            if (!read_val(gguf, "b.gguf after switch", 2.0f)) { pass = false; break; }
            gguf.close();
            if (!gguf.open(file_a.string(), err)) { std::printf("[FAIL] reopen(a): %s\n", err.c_str()); pass = false; break; }
            if (!read_val(gguf, "a.gguf after reopen", 1.0f)) { pass = false; break; }
            gguf.close();
        }

        // 2) Concurrent readers: distinct paths interleaved, plus two readers sharing one path
        //    (one shared handle per path, positional reads keep them independent).
        {
            NcGgufDir ga, gb, ga2;
            std::string err;
            if (!ga.open(file_a.string(), err) || !gb.open(file_b.string(), err) ||
                !ga2.open(file_a.string(), err)) {
                std::printf("[FAIL] concurrent open: %s\n", err.c_str());
                pass = false;
                break;
            }
            if (!read_val(ga, "concurrent a (1st)", 1.0f) ||
                !read_val(gb, "concurrent b (1st)", 2.0f) ||
                !read_val(ga2, "concurrent a2 shared path", 1.0f) ||
                !read_val(gb, "concurrent b (2nd)", 2.0f) ||
                !read_val(ga, "concurrent a (2nd)", 1.0f)) {
                pass = false;
                break;
            }
            ga.close();
            gb.close();
            ga2.close();
        }
    } while (false);

    fs::remove_all(dir, ec);
    std::printf("[%s] GGUF reader lifetime (switch/reopen/concurrent path keying)\n", pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_dsa_indexer_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }
    const int T = 256, kv_len = 32768, H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

// nc_dsa_indexer_topk picks the single-block or the multi-block selection by T and context length. Run every input through
// both (no scratch = always single-block) on either side of the switch (8192 keys per row) and check each row against the
// exact top-K of its own scores. Repeated keys give tied scores: which of the keys tied at the K-th score are kept is
// unspecified, so there the keys above it must match and the tied ones only in number.
static bool test_dsa_topk_verify_rows() {
    const int H = 4, D = 128, K = 2048, T_MAX = 6, KV_MAX = 65536;
    std::mt19937 rng(8192);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T_MAX * H * D), hw((size_t)T_MAX * H), base((size_t)KV_MAX * D), hk(base.size());
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : base) x = f32_to_bf16(nd(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float* dsc = nullptr;
    int32_t* dtop = nullptr;
    uint32_t* dscr = nullptr;
    const size_t sc_bytes = (size_t)T_MAX * KV_MAX * sizeof(float), scr_bytes = ((size_t)2052 + KV_MAX) * sizeof(uint32_t);
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, sc_bytes); cudaMalloc(&dtop, (size_t)T_MAX * K * 4); cudaMalloc(&dscr, scr_bytes);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);

    int cases = 0, tied_rows = 0, bad_rows = 0;
    for (int n_uniq : {KV_MAX, 1000, 1}) {   // distinct keys; ~8-65 copies of each key; every score equal
        for (int j = 0; j < KV_MAX; ++j)
            std::memcpy(&hk[(size_t)j * D], &base[(size_t)(j % n_uniq) * D], D * sizeof(uint16_t));
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        for (int T : {1, 2, 4, 6}) {
            for (int kv : {K + T, 8192 * T, 8192 * T + 1, 8192 * T + 5000, KV_MAX}) {
                std::vector<float> sc((size_t)T * kv);
                std::vector<int32_t> top[2];
                for (int m = 0; m < 2; ++m) {
                    // Poison: scores past a row's causal end are huge, and the histogram scratch is not zero on entry.
                    cudaMemset(dsc, 0x7F, sc_bytes); cudaMemset(dscr, 0xFF, scr_bytes); cudaMemset(dtop, 0xFF, (size_t)T * K * 4);
                    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, kv - T, T, H, D, K, nullptr, m ? dscr : nullptr);
                    cudaDeviceSynchronize();
                    top[m].resize((size_t)T * K);
                    cudaMemcpy(top[m].data(), dtop, top[m].size() * 4, cudaMemcpyDeviceToHost);
                }
                cudaMemcpy(sc.data(), dsc, sc.size() * 4, cudaMemcpyDeviceToHost);
                ++cases;
                for (int t = 0; t < T; ++t) {
                    const int kv_len = kv - T + t + 1;
                    const float* row = sc.data() + (size_t)t * kv;
                    std::vector<float> sorted(row, row + kv_len);
                    std::nth_element(sorted.begin(), sorted.begin() + (K - 1), sorted.end(), std::greater<float>());
                    const float kth = sorted[K - 1];
                    const size_t n_above = (size_t)std::count_if(row, row + kv_len, [&](float v) { return v > kth; });
                    const bool tied = (size_t)std::count(row, row + kv_len, kth) > (size_t)K - n_above;
                    tied_rows += tied;
                    std::set<int32_t> all[2], above[2];
                    bool good = true;
                    for (int m = 0; m < 2; ++m) {
                        for (int i = 0; i < K; ++i) {
                            const int32_t j = top[m][(size_t)t * K + i];
                            if (j < 0 || j >= kv_len || row[j] < kth) { good = false; continue; }
                            all[m].insert(j);
                            if (row[j] > kth) above[m].insert(j);
                        }
                        good &= all[m].size() == (size_t)K && above[m].size() == n_above;
                    }
                    good &= above[0] == above[1] && (tied || all[0] == all[1]);
                    if (!good) {
                        ++bad_rows;
                        std::printf("[FAIL] DSA top-k: T=%d kv=%d row=%d distinct keys=%d\n", T, kv, t, n_uniq);
                    }
                }
            }
        }
    }
    const bool cuda_ok = cudaGetLastError() == cudaSuccess;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    const bool pass = bad_rows == 0 && tied_rows > 0 && cuda_ok;
    std::printf("[%s] DSA top-k for verify steps, single-block vs multi-block (T=1,2,4,6): %d cases, %d rows tied at the K-th "
                "score, bad rows=%d\n", pass ? "PASS/CHECK" : "FAIL", cases, tied_rows, bad_rows);
    return pass;
}

static bool test_dsa_topk_determinism() {
    const int H = 4, D = 128, K = 2048, T_MAX = 4, KV_MAX = 20000;
    std::mt19937 rng(451651);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T_MAX * H * D), hw((size_t)T_MAX * H), base((size_t)KV_MAX * D), hk(base.size());
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : base) x = f32_to_bf16(nd(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float* dsc = nullptr;
    int32_t* dtop = nullptr;
    uint32_t* dscr = nullptr;
    const size_t sc_bytes  = (size_t)T_MAX * KV_MAX * sizeof(float);
    const size_t scr_bytes = ((size_t)2052 + KV_MAX) * sizeof(uint32_t);
    cudaMalloc(&dq, hq.size() * 2);
    cudaMalloc(&dw, hw.size() * 2);
    cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, sc_bytes);
    cudaMalloc(&dtop, (size_t)T_MAX * K * sizeof(int32_t));
    cudaMalloc(&dscr, scr_bytes);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);

    bool ok = true;
    int checks = 0;
    for (int n_uniq : {KV_MAX, 500, 1}) {
        for (int j = 0; j < KV_MAX; ++j) {
            std::memcpy(&hk[(size_t)j * D], &base[(size_t)(j % n_uniq) * D], D * sizeof(uint16_t));
        }
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

        for (int kv : {2581, 9000, 17600, 20000}) {
            // 1. Single-block vs multi-block (twice each) at T=1: must be strictly ascending and bit-identical
            std::vector<int32_t> sb1(K), sb2(K), mb1(K), mb2(K);
            auto run_one = [&](int pos_start, int T, uint32_t* scr, std::vector<int32_t>& out) {
                cudaMemset(dtop, 0xFF, (size_t)T * K * 4);
                nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, pos_start, T, H, D, K, nullptr, scr, false);
                cudaDeviceSynchronize();
                out.resize((size_t)T * K);
                cudaMemcpy(out.data(), dtop, out.size() * 4, cudaMemcpyDeviceToHost);
            };
            run_one(kv - 1, 1, nullptr, sb1);
            run_one(kv - 1, 1, nullptr, sb2);
            run_one(kv - 1, 1, dscr,    mb1);
            run_one(kv - 1, 1, dscr,    mb2);
            ++checks;
            bool asc = true;
            for (int i = 1; i < K; ++i) asc &= (sb1[i - 1] >= 0 && sb1[i - 1] < sb1[i] && sb1[i] < kv);
            if (!asc || sb1 != sb2 || mb1 != mb2 || sb1 != mb1) {
                std::printf("[FAIL] DSA top-k determinism T=1 kv=%d uniq=%d asc=%d sb_rep=%d mb_rep=%d sb_eq_mb=%d\n",
                            kv, n_uniq, (int)asc, (int)(sb1 == sb2), (int)(mb1 == mb2), (int)(sb1 == mb1));
                ok = false;
            }

            // 2. T=1 row-by-row vs T=4 window (crosses multi-block T=1 vs single-block T=4 at kv=17600!)
            const int pos0 = kv - T_MAX;
            std::vector<int32_t> seq((size_t)T_MAX * K), win((size_t)T_MAX * K);
            for (int t = 0; t < T_MAX; ++t) {
                cudaMemset(dtop, 0xFF, (size_t)K * 4);
                nc_dsa_indexer_topk(dq + (size_t)t * H * D, dw + (size_t)t * H, dk, dsc, dtop,
                                    pos0 + t, 1, H, D, K, nullptr, dscr, false);
                cudaDeviceSynchronize();
                cudaMemcpy(seq.data() + (size_t)t * K, dtop, (size_t)K * 4, cudaMemcpyDeviceToHost);
            }
            run_one(pos0, T_MAX, dscr, win);
            ++checks;
            if (seq != win) {
                std::printf("[FAIL] DSA top-k T=1 vs T=4 kv=%d uniq=%d\n", kv, n_uniq);
                ok = false;
            }
        }
    }
    const bool cuda_ok = (cudaGetLastError() == cudaSuccess);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    ok &= cuda_ok;
    std::printf("[%s] DSA top-k determinism (tie-stable ascending, single vs multi-block, T=1 vs T=4): %d checks\n",
                ok ? "PASS/CHECK" : "FAIL", checks);
    return ok;
}

static bool test_dense_bf16_prefill_cache() {
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] Dense BF16 Prefill Cache: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, (size_t)N * K * 2);
    cudaMalloc(&d_bf16, (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    nc_cache_linear_bf16(w, d_bf16, nullptr);
    w.bf16 = d_bf16;
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e1);
    w.bf16 = d_bf16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr); cudaFree(d_bf16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense BF16 Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

// --peer-auto decision (no GPU needed): 2x RTX 3090, M.2 PCIe 4.0 x4 (~6.5 GB/s) vs Thunderbolt PCIe 3.0 x4 (~2.6 GB/s).
// MTP verify rollback (nc_rollback_copy): each descriptor gets exactly its history slot `accepted`, for aligned
// (uint4 path) and misaligned / odd-sized (byte path) buffers, every accepted index of a 6-slot history.
static bool test_rollback_copy() {
    const size_t sizes[4] = {4096, 1536, 1000, 786432};   // aligned, aligned, odd, the Nano SSM state
    const size_t offs[4]  = {0, 0, 3, 0};                  // the third one starts misaligned
    const int slots = 6;
    std::vector<uint8_t*> d_dst(4, nullptr), d_hist(4, nullptr);
    std::vector<NcRollbackDesc> descs(4);
    size_t max_b = 0;
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        ok = ok && cudaMalloc(&d_dst[i], sizes[i] + 16) == cudaSuccess && cudaMalloc(&d_hist[i], sizes[i] * slots + 16) == cudaSuccess;
        if (!ok) break;
        std::vector<uint8_t> h(sizes[i] * slots);
        for (size_t k = 0; k < h.size(); ++k) h[k] = (uint8_t)((k * 131u + (size_t)i * 17u) ^ (k >> 9));
        cudaMemcpy(d_hist[i] + offs[i], h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemset(d_dst[i], 0xA5, sizes[i] + 16);
        descs[(size_t)i] = {d_dst[i] + offs[i], d_hist[i] + offs[i], (unsigned long long)sizes[i]};
        max_b = std::max(max_b, sizes[i]);
    }
    NcRollbackDesc* d_desc = nullptr;
    ok = ok && cudaMalloc(&d_desc, sizeof(NcRollbackDesc) * 4) == cudaSuccess &&
         cudaMemcpy(d_desc, descs.data(), sizeof(NcRollbackDesc) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int acc = 0; ok && acc < slots; ++acc) {
        nc_rollback_copy(d_desc, 4, acc, max_b, 0);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        for (int i = 0; ok && i < 4; ++i) {
            std::vector<uint8_t> got(sizes[i] + 16), want(sizes[i]);
            cudaMemcpy(got.data(), d_dst[i], got.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(want.data(), d_hist[i] + offs[i] + (size_t)acc * sizes[i], sizes[i], cudaMemcpyDeviceToHost);
            ok = std::equal(want.begin(), want.end(), got.begin() + (ptrdiff_t)offs[i]);
            for (size_t k = 0; ok && k < offs[i]; ++k) ok = got[k] == 0xA5;                       // nothing before
            for (size_t k = offs[i] + sizes[i]; ok && k < got.size(); ++k) ok = got[k] == 0xA5;   // nothing after
        }
    }
    for (int i = 0; i < 4; ++i) { if (d_dst[i]) cudaFree(d_dst[i]); if (d_hist[i]) cudaFree(d_hist[i]); }
    if (d_desc) cudaFree(d_desc);
    std::printf("[PASS/CHECK] MTP rollback copy kernel (4 descriptors incl. misaligned/odd size, accepted 0..5): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

// MTP / --lookup drafts must fit one verify chunk (drafts + 1 <= max_chunk); --chunk 1 means plain decode.
static bool test_max_verify_drafts() {
    const int cases[][3] = {   // requested, max_chunk, expected
        {3, 1, 0}, {5, 1, 0}, {3, 2, 1}, {3, 3, 2}, {3, 4, 3}, {5, 4, 3},
        {2, 256, 2}, {5, 256, 5}, {0, 256, 0}, {-1, 4, 0}, {3, 0, 0}};
    bool ok = true;
    for (const auto& c : cases) ok = ok && nc_max_verify_drafts(c[0], c[1]) == c[2];
    std::printf("[PASS/CHECK] MTP / lookup drafts clamped to one verify chunk (11 cases incl. --chunk 1): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_peer_link_decision() {
    auto link = [](double gbs, double us, size_t mem = 24ull << 30, int sm = 86) {
        NcHostLink l; l.ok = true; l.h2d_gbs = gbs; l.d2h_small_us = us; l.total_mem = mem; l.sm_version = sm; return l;
    };
    const NcHostLink m2 = link(6.5, 18.0), tb = link(2.6, 30.0);
    bool ok = true;
    ok = ok && nc_peer_link_better(tb, m2);                        // eGPU primary, M.2 peer: swap
    ok = ok && !nc_peer_link_better(m2, tb);                       // already right
    ok = ok && !nc_peer_link_better(m2, m2);                       // equal links: keep
    ok = ok && nc_peer_link_better(link(4.0, 20.0), link(5.6, 22.0));    // exactly 1.4x bandwidth, exactly 1.1x latency
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(5.59, 20.0));  // just under 1.4x
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(8.0, 22.1));   // faster but latency over 1.1x
    NcHostLink bad = m2; bad.ok = false;
    ok = ok && !nc_peer_link_better(tb, bad) && !nc_peer_link_better(bad, m2);
    ok = ok && !nc_peer_link_better(tb, link(0.0, 18.0)) && !nc_peer_link_better(tb, link(std::nan(""), 18.0));
    ok = ok && nc_peer_swap_safe(tb, m2);                          // same SM and VRAM
    ok = ok && nc_peer_swap_safe(link(2.6, 30.0, 24ull << 30), link(6.5, 18.0, 23ull << 30));   // within 5%
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30), link(6.5, 18.0, 24ull << 30));  // VRAM differs
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30, 120), link(6.5, 18.0, 16ull << 30, 89));   // SM differs
    std::printf("[PASS/CHECK] --peer-auto link decision (better / keep / thresholds / invalid / swap guard): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

static bool test_dsa_kv_quant_parity() {
    if (nc_kv_row_bytes(256, NcKvType::BF16) != 512 ||
        nc_kv_row_bytes(256, NcKvType::Q8_0) != 272 ||
        nc_kv_row_bytes(256, NcKvType::Q4_0) != 144) {
        std::printf("[FAIL] nc_kv_row_bytes mismatch\n");
        return false;
    }

    const int kv_len = 640;
    const int n_heads = 16;
    const int head_dim = 256;
    const int topk = 256;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::vector<uint16_t> h_k((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_v((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    // Give 16 keys (even indices, present in sparse_idx) realistic alignment with the 16 Q heads
    for (int h = 0; h < n_heads; ++h) {
        int t_sig = ((h * 19) % (kv_len / 2)) * 2;
        for (int d = 0; d < head_dim; ++d) {
            float kv = bf16_u16_to_f32(h_k[(size_t)t_sig * head_dim + d]) + 0.8f * bf16_u16_to_f32(h_q[(size_t)h * head_dim + d]);
            h_k[(size_t)t_sig * head_dim + d] = f32_to_bf16_u16(kv);
        }
    }

    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2) % kv_len;

    void *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_sp = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_k_q8 = nullptr, *d_v_q8 = nullptr;
    void *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    void *d_o_bf16 = nullptr, *d_o_q8 = nullptr, *d_o_q4 = nullptr;
    void *d_split_o = nullptr, *d_split_ml = nullptr;

    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_k_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_v_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_k_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_v_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_k_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_v_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_o_bf16, h_q.size() * 2);
    cudaMalloc(&d_o_q8, h_q.size() * 2);
    cudaMalloc(&d_o_q4, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * sizeof(float));

    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Append in two chunks (600 + 40) to exercise pos_start > 0
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_bf16, d_v_bf16, 0, 600, head_dim, 0, NcKvType::BF16);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_bf16, d_v_bf16, 600, 40, head_dim, 0, NcKvType::BF16);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q8, d_v_q8, 0, 600, head_dim, 0, NcKvType::Q8_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q8, d_v_q8, 600, 40, head_dim, 0, NcKvType::Q8_0);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q4, d_v_q4, 0, 600, head_dim, 0, NcKvType::Q4_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q4, d_v_q4, 600, 40, head_dim, 0, NcKvType::Q4_0);

    auto run_and_cos = [&](const int32_t* sp, double& cos_q8, double& cos_q4) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf16, d_v_bf16, sp, topk, (__nv_bfloat16*)d_o_bf16, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q8,   d_v_q8,   sp, topk, (__nv_bfloat16*)d_o_q8,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q8_0);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q4,   d_v_q4,   sp, topk, (__nv_bfloat16*)d_o_q4,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q4_0);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_b(h_q.size()), o_8(h_q.size()), o_4(h_q.size());
        cudaMemcpy(o_b.data(), d_o_bf16, h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_8.data(), d_o_q8,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_4.data(), d_o_q4,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        auto calc_cos = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        cos_q8 = calc_cos(o_b, o_8);
        cos_q4 = calc_cos(o_b, o_4);
    };

    double c8_dense = 0.0, c4_dense = 0.0, c8_sp = 0.0, c4_sp = 0.0;
    run_and_cos(nullptr, c8_dense, c4_dense);
    run_and_cos((const int32_t*)d_sp, c8_sp, c4_sp);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_k_bf16); cudaFree(d_v_bf16);
    cudaFree(d_k_q8); cudaFree(d_v_q8);
    cudaFree(d_k_q4); cudaFree(d_v_q4);
    cudaFree(d_o_bf16); cudaFree(d_o_q8); cudaFree(d_o_q4);
    cudaFree(d_split_o); cudaFree(d_split_ml);

    bool pass = (c8_dense > 0.9995 && c4_dense > 0.985 && c8_sp > 0.9995 && c4_sp > 0.985);
    std::printf("[%s] DSA KV quant parity (dense: Q8_0 cos=%.6f, Q4_0 cos=%.6f | sparse: Q8_0 cos=%.6f, Q4_0 cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", c8_dense, c4_dense, c8_sp, c4_sp);
    return pass;
}

// --kv q5_0: the GPU writes ggml block_q5_0 bit-exactly as ggml's quantize_row_q5_0_ref (so the cache holds
// what llama.cpp's q5_0 cache would), the GGUF loader's CPU decoder reads it back, and both attention kernels use it:
// the 16-head mqa16 kernel (dense and DSA-sparse) and the generic split kernel (8 heads).
static bool test_dsa_kv_q5_0() {
    const int kv_len = 640, head_dim = 256, topk = 256;
    if (nc_kv_row_bytes(head_dim, NcKvType::Q5_0) != 176) {
        std::printf("[FAIL] nc_kv_row_bytes(Q5_0) != 176\n");
        return false;
    }
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };
    std::vector<uint16_t> h_k((size_t)kv_len * head_dim), h_v((size_t)kv_len * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (int d = 0; d < 32; ++d) h_k[d] = 0;                    // an all-zero block (d = 0)
    for (int d = 32; d < 64; ++d) h_k[d] = f32_to_bf16_u16(0.25f); // a constant block (all at the clamp)

    const size_t row_q5 = nc_kv_row_bytes(head_dim, NcKvType::Q5_0);
    const size_t row_bf = nc_kv_row_bytes(head_dim, NcKvType::BF16);
    void *d_k_in = nullptr, *d_v_in = nullptr, *d_k_q5 = nullptr, *d_v_q5 = nullptr, *d_k_bf = nullptr, *d_v_bf = nullptr;
    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_k_q5, (size_t)kv_len * row_q5);
    cudaMalloc(&d_v_q5, (size_t)kv_len * row_q5);
    cudaMalloc(&d_k_bf, (size_t)kv_len * row_bf);
    cudaMalloc(&d_v_bf, (size_t)kv_len * row_bf);
    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    const auto* kin = (const __nv_bfloat16*)d_k_in;
    const auto* vin = (const __nv_bfloat16*)d_v_in;
    for (NcKvType kt : {NcKvType::Q5_0, NcKvType::BF16}) {   // two chunks: pos_start > 0 too
        void* kc = (kt == NcKvType::BF16) ? d_k_bf : d_k_q5;
        void* vc = (kt == NcKvType::BF16) ? d_v_bf : d_v_q5;
        nc_kv_cache_append(kin, vin, kc, vc, 0, 600, head_dim, 0, kt);
        nc_kv_cache_append(kin + 600 * head_dim, vin + 600 * head_dim, kc, vc, 600, 40, head_dim, 0, kt);
    }
    cudaDeviceSynchronize();

    // 1) Format, against a CPU copy of ggml's quantize_row_q5_0_ref.
    auto f32_to_f16_u16 = [](float f) -> uint16_t {   // round-to-nearest-even, normal range (|d| < 1 here)
        uint32_t u = 0; std::memcpy(&u, &f, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const int32_t e = (int32_t)((u >> 23) & 0xFF) - 127 + 15;
        uint32_t m = u & 0x7FFFFFu;
        if (e <= 0) {                                   // subnormal half
            if (e < -10) return (uint16_t)sign;
            m |= 0x800000u;
            const int shift = 14 - e;
            uint32_t h = m >> shift;
            const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
            if (rem > half || (rem == half && (h & 1u))) ++h;
            return (uint16_t)(sign | h);
        }
        uint32_t h = ((uint32_t)e << 10) | (m >> 13);
        const uint32_t rem = m & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
        return (uint16_t)(sign | h);
    };
    bool fmt_ok = true;
    int64_t n_vals = 0, n_off1 = 0, n_bad = 0, n_scale_bad = 0;
    std::vector<uint8_t> h_q5((size_t)kv_len * row_q5);
    for (int which = 0; which < 2; ++which) {
        cudaMemcpy(h_q5.data(), which ? d_v_q5 : d_k_q5, h_q5.size(), cudaMemcpyDeviceToHost);
        const auto& src = which ? h_v : h_k;
        for (int64_t b = 0; b < (int64_t)kv_len * (head_dim / 32); ++b) {
            const uint8_t* blk = h_q5.data() + b * 22;
            float x[32], amax = 0.0f, vmax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                x[i] = bf16_u16_to_f32(src[(size_t)b * 32 + i]);
                if (std::fabs(x[i]) > amax) { amax = std::fabs(x[i]); vmax = x[i]; }
            }
            const float d = vmax / -16.0f, id = d ? 1.0f / d : 0.0f;
            uint16_t dh = 0; std::memcpy(&dh, blk, 2);
            if (dh != f32_to_f16_u16(d)) ++n_scale_bad;
            uint32_t qh = 0; std::memcpy(&qh, blk + 2, 4);
            for (int j = 0; j < 16; ++j) {
                for (int half = 0; half < 2; ++half) {
                    const int i = j + 16 * half;
                    volatile float t = x[i] * id;        // two roundings, as ggml's C code (no FMA contraction)
                    const int ref = std::min(31, (int)(int8_t)(t + 16.5f));
                    const int got = (half ? (blk[6 + j] >> 4) : (blk[6 + j] & 0xF)) | (int)(((qh >> i) & 1u) << 4);
                    ++n_vals;
                    if (got != ref) { if (std::abs(got - ref) == 1) ++n_off1; else ++n_bad; }
                }
            }
            float out[32];                               // and the loader's decoder agrees with the codes
            nc_dq::dequant_q5_0_block(blk, out);
            const float dd = nc_dq::fp16_to_f32(dh);
            for (int j = 0; j < 16; ++j) {
                const int lo = (blk[6 + j] & 0xF) | (int)(((qh >> j) & 1u) << 4);
                const int hi = (blk[6 + j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
                if (out[j] != dd * (float)(lo - 16) || out[j + 16] != dd * (float)(hi - 16)) ++n_bad;
            }
        }
    }
    fmt_ok = n_bad == 0 && n_scale_bad == 0 && n_off1 == 0;

    // 2) Attention through both kernels, against the BF16 cache.
    void *d_q = nullptr, *d_sp = nullptr, *d_o_bf = nullptr, *d_o_q5 = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    const int max_heads = 16;
    std::vector<uint16_t> h_q((size_t)max_heads * head_dim);
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2 + 1) % kv_len;
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_o_bf, h_q.size() * 2);
    cudaMalloc(&d_o_q5, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)max_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)max_heads * 32 * 2 * sizeof(float));
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    auto cos_vs_bf16 = [&](int n_heads, const int32_t* sp) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf, d_v_bf, sp, topk, (__nv_bfloat16*)d_o_bf, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q5, d_v_q5, sp, topk, (__nv_bfloat16*)d_o_q5, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q5_0);
        cudaDeviceSynchronize();
        const size_t n = (size_t)n_heads * head_dim;
        std::vector<uint16_t> a(n), b(n);
        cudaMemcpy(a.data(), d_o_bf, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_o_q5, n * 2, cudaMemcpyDeviceToHost);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
            dot += fa * fb; na += fa * fa; nb += fb * fb;
        }
        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    };
    const double c16_dense = cos_vs_bf16(16, nullptr);
    const double c16_sp    = cos_vs_bf16(16, (const int32_t*)d_sp);
    const double c8_dense  = cos_vs_bf16(8, nullptr);      // (n_heads & 15) != 0 -> k_mqa_attn_split
    const bool cuda_ok = cudaGetLastError() == cudaSuccess;

    for (void* p : {d_k_in, d_v_in, d_k_q5, d_v_q5, d_k_bf, d_v_bf, d_q, d_sp, d_o_bf, d_o_q5, d_split_o, d_split_ml}) cudaFree(p);

    const bool pass = cuda_ok && fmt_ok && c16_dense > 0.997 && c16_sp > 0.997 && c8_dense > 0.997;
    std::printf("[%s] DSA KV Q5_0 (ggml format %s: %lld codes, %lld off by 1, %lld bad, %lld bad scales | mqa16 dense cos=%.6f, sparse cos=%.6f | split cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", fmt_ok ? "OK" : "MISMATCH", (long long)n_vals, (long long)n_off1,
                (long long)n_bad, (long long)n_scale_bad, c16_dense, c16_sp, c8_dense);
    return pass;
}

#ifdef NC_SAMPLING_AVX2
static bool test_sampling_scans_avx2() {
    if (!nc_cpu_has_avx2()) {
        std::puts("[SKIP] Host sampling scans require AVX2");
        return true;
    }
    const float cut = std::log(0.005f);
    const float inf = std::numeric_limits<float>::infinity();
    const float values[] = {-0.0f, +0.0f, cut, std::nextafter(cut, -inf), std::nextafter(cut, inf),
                            -inf, std::numeric_limits<float>::quiet_NaN(), -10.0f};
    bool ok = true;
    std::vector<float> data(1040);
    std::vector<int> ids(data.size());
    for (int offset = 0; offset < 8; ++offset) {
        float* x = data.data() + offset;
        for (int n = 1017; n <= 1031; ++n) {
            for (int i = 0; i < n; ++i) x[i] = values[(i + offset) % 8];
            if (n % 2 == 0) x[n - 1] = 1.0f;
            float best = x[0];
            int count = nc_sampling_filter_avx2(x, n, cut, ids.data());
            int j = 0;
            for (int i = 0; i < n; ++i) {
                if (x[i] > best) best = x[i];
                if (x[i] >= cut) {
                    if (j >= count || ids[j] != i) ok = false;
                    ++j;
                }
            }
            const float got = nc_sampling_max_avx2(x, n);
            if (j != count || std::memcmp(&got, &best, sizeof(float))) ok = false;
        }
    }
    // Exercise the caller's conversion from block-relative to token indices.
    data.assign(2049, -20.0f);
    data[1023] = cut;
    data[1024] = 0.0f;
    data[2047] = std::nextafter(cut, -inf);
    data[2048] = -1.0f;
    NcSamplingDist d;
    nc_sampling_dist(data.data(), (int)data.size(), {1.0f, 1.0f, 0.005f, 0}, d);
    if (d.ids != std::vector<int>{1024, 2048, 1023}) ok = false;
    std::printf("[%s] Host sampling scans, tied logits, cutoff and tails\n", ok ? "PASS" : "FAIL");
    return ok;
}
#endif

// MTP speculative sampling (nc_sampling.hpp) must emit tokens distributed exactly as plain sampling with the same
// temperature / top_p / min_p / top_k. CPU only, fixed seeds.
static double ut_total_variation(const std::vector<double>& p, const std::vector<long>& cnt, long n) {
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) tv += std::fabs((double)cnt[i] / (double)n - p[i]);
    return 0.5 * tv;
}

static bool test_mtp_spec_sampling_single_step() {
    const int V = 64;
    const long N = 400000;
    const NcSamplingParams cfgs[4] = {{1.0f, 1.0f, 0.005f, 0}, {0.7f, 0.9f, 0.0f, 20},
                                      {1.3f, 0.95f, 0.05f, 0}, {1.0f, 1.0f, 0.0f, 0}};
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    int cases = 0;
    double worst_tv = 0.0, worst_tv_plain = 0.0, worst_acc_err = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> lg((size_t)V);
        for (auto& x : lg) x = nd(rng);
        for (const auto& sp : cfgs) {
            NcSamplingDist d;
            nc_sampling_dist(lg.data(), V, sp, d);
            std::vector<double> p((size_t)V, 0.0);
            for (size_t i = 0; i < d.ids.size(); ++i) p[(size_t)d.ids[i]] = d.w[i] / d.total;
            int outside = -1;   // a token the filters removed: must always be rejected
            for (int t = 0; t < V && outside < 0; ++t) if (p[(size_t)t] == 0.0) outside = t;
            const int drafts[3] = {d.ids[0], d.ids[d.ids.size() / 2], outside};
            for (int draft : drafts) {
                if (draft < 0) continue;
                std::vector<long> cnt((size_t)V, 0), cnt_plain((size_t)V, 0);
                long acc = 0;
                for (long n = 0; n < N; ++n) {
                    bool a = false;
                    cnt[(size_t)nc_spec_accept_or_resample(d, draft, rng, a)]++;
                    acc += a;
                    cnt_plain[(size_t)nc_sample_dist(d, rng)]++;
                }
                long leaked = 0;
                for (int t = 0; t < V; ++t) if (p[(size_t)t] == 0.0) leaked += cnt[(size_t)t];
                const double tv = ut_total_variation(p, cnt, N);
                const double tv_plain = ut_total_variation(p, cnt_plain, N);
                const double acc_err = std::fabs((double)acc / (double)N - p[(size_t)draft]);
                worst_tv = std::max(worst_tv, tv);
                worst_tv_plain = std::max(worst_tv_plain, tv_plain);
                worst_acc_err = std::max(worst_acc_err, acc_err);
                if (!(tv < 0.006) || leaked != 0 || !(acc_err < 0.004)) ok = false;
                ++cases;
            }
        }
    }
    std::printf("[PASS/CHECK] MTP speculative sampling, one step (%d cases x %ld draws): max TV %.5f (plain sampling %.5f), "
                "max |accept rate - p(draft)| %.5f: %s\n", cases, N, worst_tv, worst_tv_plain, worst_acc_err, ok ? "OK" : "FAIL");
    return ok;
}

// nc_sampling_dist() picks the top_k candidates with a min-heap when min_p is off; the result must match a full
// sort of the vocabulary (same token weights; a swap between tokens with equal logits is allowed). CPU only.
static bool test_sampling_dist_topk_heap() {
    const int V = 262144;
    std::mt19937_64 rng(4242);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> lg((size_t)V);
    for (auto& x : lg) x = nd(rng);
    for (int i = 0; i < V; i += 7919) lg[(size_t)i] = -std::numeric_limits<float>::infinity();
    const NcSamplingParams cfgs[] = {{0.7f, 1.0f, 0.0f, 20}, {0.7f, 0.95f, 0.0f, 20}, {0.8f, 1.0f, 0.01f, 40},
                                     {1.0f, 1.0f, 0.0f, 0}, {0.8f, 0.99f, 0.02f, 25}};
    bool ok = true;
    double worst_w = 0.0;
    int cases = 0;
    for (const auto& sp : cfgs) {
        NcSamplingDist d;
        nc_sampling_dist(lg.data(), V, sp, d);
        // Reference: collect candidates and sort the whole vocabulary (the pre-heap behaviour).
        float max_l = lg[0];
        for (int i = 1; i < V; ++i) if (lg[i] > max_l) max_l = lg[i];
        float cut = -1e30f;
        if (sp.min_p > 0.0f && sp.min_p < 1.0f) cut = max_l + sp.temp * std::log(sp.min_p);
        std::vector<std::pair<float, int>> c;
        c.reserve(4096);
        for (int i = 0; i < V; ++i) if (lg[i] >= cut) c.push_back({lg[i], i});
        std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (sp.top_k > 0 && (int)c.size() > sp.top_k) c.resize((size_t)sp.top_k);
        const float inv_t = 1.0f / sp.temp;
        double sum = 0.0;
        std::vector<double> p(c.size());
        for (size_t i = 0; i < c.size(); ++i) { p[i] = std::exp((double)((c[i].first - max_l) * inv_t)); sum += p[i]; }
        const double inv_sum = 1.0 / sum;
        for (auto& w : p) w *= inv_sum;
        size_t keep = p.size();
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            for (size_t i = 0; i < p.size(); ++i) { cum += p[i]; if (cum >= (double)sp.top_p) { keep = i + 1; break; } }
        }
        bool e = (d.ids.size() == keep);
        for (size_t i = 0; i < keep && e; ++i) {
            const double w = p[i];
            const double dw = std::fabs(d.w[i] - w);
            worst_w = std::max(worst_w, dw);
            if (dw > 1e-12) e = false;
            if (d.ids[i] != c[i].second && lg[(size_t)d.ids[i]] != lg[(size_t)c[i].second]) e = false;
        }
        if (!e) ok = false;
        ++cases;
    }
    std::printf("[%s] sampling_dist top_k heap vs full sort (%d configs, V=%d, max |dw| %.2e)\n",
                ok ? "PASS/CHECK" : "FAIL", cases, V, worst_w);
    return ok;
}

// Whole draft chains through nc_spec_verify_drafts on a toy model: the joint distribution of the first three emitted
// tokens must equal the product of the target conditionals, whatever the draft depth.
static bool test_mtp_spec_sampling_chain() {
    const int V = 8, L = 3;
    const long N = 1000000;
    const NcSamplingParams sp{0.8f, 0.95f, 0.02f, 0};
    auto mix = [](uint64_t x) {   // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    auto ctx_hash = [&](const std::vector<int>& ctx) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int t : ctx) h = mix(h ^ (uint64_t)(t + 1));
        return h;
    };
    auto toy_logits = [&](const std::vector<int>& ctx, std::vector<float>& out) {   // logits in [-3, 3)
        uint64_t h = ctx_hash(ctx);
        out.resize((size_t)V);
        for (auto& x : out) { h = mix(h); x = (float)((double)(h >> 11) * 0x1.0p-53 * 6.0 - 3.0); }
    };
    auto toy_draft = [&](const std::vector<int>& ctx) {   // deterministic drafter: usually the argmax, sometimes not
        std::vector<float> lg;
        toy_logits(ctx, lg);
        const uint64_t h = ctx_hash(ctx) >> 7;
        return (h % 3 == 0) ? (int)((h >> 3) % V) : nc_argmax_logits(lg.data(), V);
    };
    std::vector<double> p_ref((size_t)V * V * V, 0.0);
    {
        std::vector<float> lg;
        NcSamplingDist d0, d1, d2;
        toy_logits({}, lg);
        nc_sampling_dist(lg.data(), V, sp, d0);
        for (size_t a = 0; a < d0.ids.size(); ++a) {
            toy_logits({d0.ids[a]}, lg);
            nc_sampling_dist(lg.data(), V, sp, d1);
            for (size_t b = 0; b < d1.ids.size(); ++b) {
                toy_logits({d0.ids[a], d1.ids[b]}, lg);
                nc_sampling_dist(lg.data(), V, sp, d2);
                for (size_t c = 0; c < d2.ids.size(); ++c) {
                    p_ref[((size_t)d0.ids[a] * V + (size_t)d1.ids[b]) * V + (size_t)d2.ids[c]] =
                        (d0.w[a] / d0.total) * (d1.w[b] / d1.total) * (d2.w[c] / d2.total);
                }
            }
        }
    }
    bool ok = true;
    std::mt19937_64 rng(777);
    for (int depth = 0; depth <= 3; ++depth) {   // depth 0: no drafts, i.e. plain sampling (the control)
        std::vector<long> cnt(p_ref.size(), 0);
        long drafted = 0, accepted = 0;
        bool depth_ok = true;
        std::vector<int> out, drafts, step, ctx;
        std::vector<std::vector<float>> rows;
        for (long n = 0; n < N; ++n) {
            out.clear();
            while ((int)out.size() < L) {
                drafts.clear();
                ctx = out;
                for (int k = 0; k < depth; ++k) { drafts.push_back(toy_draft(ctx)); ctx.push_back(drafts.back()); }
                rows.assign((size_t)depth + 1, {});
                auto target = [&](int i) -> const float* {
                    std::vector<int> c = out;
                    c.insert(c.end(), drafts.begin(), drafts.begin() + i);
                    toy_logits(c, rows[(size_t)i]);
                    return rows[(size_t)i].data();
                };
                step.clear();
                const int acc = nc_spec_verify_drafts(drafts, V, sp, target, rng, step);
                if (acc < 0 || (int)step.size() != acc + 1) { depth_ok = false; break; }
                drafted += depth;
                accepted += acc;
                out.insert(out.end(), step.begin(), step.end());
            }
            if (!depth_ok) break;
            cnt[((size_t)out[0] * V + (size_t)out[1]) * V + (size_t)out[2]]++;
        }
        long leaked = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) if (p_ref[i] == 0.0) leaked += cnt[i];
        const double tv = ut_total_variation(p_ref, cnt, N);
        depth_ok = depth_ok && tv < 0.01 && leaked == 0;
        ok &= depth_ok;
        std::printf("[PASS/CHECK] MTP speculative sampling, draft chains depth %d (%ld x %d tokens): TV %.5f over %zu "
                    "outcomes, accept %.1f%%: %s\n", depth, N, L, tv, p_ref.size(),
                    100.0 * (double)accepted / (double)std::max(1L, drafted), depth_ok ? "OK" : "FAIL");
    }
    return ok;
}

static bool test_gpu_filtered_spec_sampling() {
    const int V = 262144;
    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));

    auto check_case = [&](const char* label, const std::vector<float>& h_logits,
                          const NcSamplingParams& sp, double tol) -> bool {
        cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);
        nc_filter_logits_f32(d_logits, V, sp.temp, sp.min_p, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr, sp.top_k);
        int32_t cnt = 0;
        cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
        NcSamplingDist d_ref, d_gpu;
        nc_sampling_dist(h_logits.data(), V, sp, d_ref);
        if (cnt > 0 && cnt <= 1024) {
            std::vector<float> vals((size_t)cnt);
            std::vector<int32_t> ids((size_t)cnt);
            cudaMemcpy(vals.data(), d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ids.data(), d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost);
            std::vector<std::pair<float, int>> cands;
            cands.reserve((size_t)cnt);
            for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
            nc_sampling_dist_from_cands(cands, sp, d_gpu);
        } else {
            nc_sampling_dist(h_logits.data(), V, sp, d_gpu);
        }
        // Compare probability mass per token id
        std::unordered_map<int, double> pref, pgpu;
        for (size_t i = 0; i < d_ref.ids.size(); ++i) pref[d_ref.ids[i]] = d_ref.w[i] / d_ref.total;
        for (size_t i = 0; i < d_gpu.ids.size(); ++i) pgpu[d_gpu.ids[i]] = d_gpu.w[i] / d_gpu.total;
        double max_diff = 0.0;
        for (const auto& kv : pref) max_diff = std::max(max_diff, std::fabs(kv.second - pgpu[kv.first]));
        for (const auto& kv : pgpu) max_diff = std::max(max_diff, std::fabs(kv.second - pref[kv.first]));
        bool ok = (max_diff <= tol);
        if (!ok) std::printf("[FAIL] GPU filtered spec sampling (%s): cnt=%d max_diff=%.3e tol=%.3e\n", label, cnt, max_diff, tol);
        return ok;
    };

    bool ok = true;
    // Case 1: NemoChonk default (min_p=0.005, top_p=1.0, top_k=0)
    {
        std::vector<float> lg(V, -12.0f);
        for (int i = 0; i < 40; ++i) lg[1000 + i * 7] = 10.0f - 0.15f * i;
        ok &= check_case("min_p=0.005", lg, NcSamplingParams{1.0f, 1.0f, 0.005f, 0}, 1e-12);
    }
    // Case 2: standard-v1 (min_p=0, top_k=20, top_p=0.95) wide (>20 above 1e-6)
    {
        std::vector<float> lg(V, -20.0f);
        for (int i = 0; i < 60; ++i) lg[500 + i * 13] = 8.0f - 0.10f * i;
        ok &= check_case("stdv1_wide", lg, NcSamplingParams{1.0f, 0.95f, 0.0f, 20}, 1e-12);
    }
    // Case 3: standard-v1 (min_p=0, top_k=20, top_p=0.95) peaked (cnt < 20)
    {
        std::vector<float> lg(V, -30.0f);
        lg[42] = 15.0f; lg[99] = 12.0f; lg[777] = 8.0f;
        ok &= check_case("stdv1_peaked", lg, NcSamplingParams{1.0f, 0.95f, 0.0f, 20}, 1e-5);
    }
    // Case 4: overflow (>1024 candidates) -> CPU partial_sort fallback
    {
        std::vector<float> lg(V, 0.0f);
        for (int i = 0; i < 2000; ++i) lg[i] = 5.0f - 0.001f * i;
        ok &= check_case("overflow_topk20", lg, NcSamplingParams{1.0f, 0.95f, 0.0f, 20}, 1e-12);
    }
    // Case 5 (P0-11): min_p=0, top_k=0, top_p=1 must preserve tail probability mass (no 1e-6f cut)
    {
        std::vector<float> lg(V, -14.0f);
        lg[0] = 0.0f;
        ok &= check_case("p0_11_minp0_tail", lg, NcSamplingParams{1.0f, 1.0f, 0.0f, 0}, 1e-12);
    }

    cudaFree(d_logits); cudaFree(d_max_val);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);
    std::printf("[%s] GPU-filtered MTP speculative sampling parity (5 cases, V=%d): %s\n",
                ok ? "PASS/CHECK" : "FAIL", V, ok ? "OK" : "FAIL");
    return ok;
}

static bool test_tekken_consecutive_turns() {
    using Msg = TekkenTokenizer::ChatMessage;
    using TC  = TekkenTokenizer::ToolCall;
    std::vector<Msg> in = {
        {"system", "sys", "", {}},
        {"user", "x", "", {}},
        {"user", "y", "", {}},
        {"user", "", "", {}},
        {"assistant", "a", "think1", {}},
        {"assistant", "b", "", {TC{"f", "{}"}}},
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    auto out = TekkenTokenizer::normalize_v15_messages(in);
    bool pass = (out.size() == 4) &&
                (out[0].role == "user" && out[0].content == "x\n\ny") &&
                (out[1].role == "assistant" && out[1].content == "a\n\nb" &&
                 out[1].reasoning_content == "think1" && out[1].tool_calls.size() == 1 &&
                 out[1].tool_calls[0].name == "f") &&
                (out[2].role == "tool" && out[2].content == "res1") &&
                (out[3].role == "tool" && out[3].content == "res2");
    std::printf("[%s] Tekken v15 consecutive user/assistant normalization (8->4 turns)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_tekken_available_tools_placement() {
    using Msg = TekkenTokenizer::ChatMessage;
    TekkenTokenizer tok;
    const std::string tools_json = "[{\"type\":\"function\"}]";
    auto idx_of = [](const std::vector<int>& v, int id) -> ptrdiff_t {
        auto it = std::find(v.begin(), v.end(), id);
        return it == v.end() ? -1 : (it - v.begin());
    };

    // 1. System + tools: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]...
    std::vector<Msg> both = {
        {"system", "Be brief", "", {}},
        {"user", "Hi", "", {}},
    };
    auto ids_both = tok.encode_chat_v15_messages(both, "low", tools_json);
    const ptrdiff_t p_sys = idx_of(ids_both, TekkenTokenizer::ID_SYS);
    const ptrdiff_t p_sys_end = idx_of(ids_both, TekkenTokenizer::ID_SYS_END);
    const ptrdiff_t p_tools = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS);
    const ptrdiff_t p_tools_end = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS_END);
    const ptrdiff_t p_settings = idx_of(ids_both, TekkenTokenizer::ID_SETTINGS);
    bool pass = (p_sys == 1) && (p_sys_end > p_sys) &&
                (p_tools == p_sys_end + 1) && (p_tools_end > p_tools) &&
                (p_settings == p_tools_end + 1);

    // 2. Tools without system: no [SYSTEM_PROMPT] wrapper, [AVAILABLE_TOOLS] directly after BOS
    std::vector<Msg> tools_only = {{"user", "Hi", "", {}}};
    auto ids_only = tok.encode_chat_v15_messages(tools_only, "low", tools_json);
    pass &= (idx_of(ids_only, TekkenTokenizer::ID_SYS) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SYS_END) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS) == 1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SETTINGS) == idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS_END) + 1);

    std::printf("[%s] Tekken v15 [AVAILABLE_TOOLS] placed after [/SYSTEM_PROMPT] before [MODEL_SETTINGS]\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_f32_to_bf16_cpu() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    const size_t N = 1029; // non-multiple of 8 to test scalar tail too
    std::vector<float> src(N);
    for (size_t i = 0; i < N; ++i) src[i] = dist(rng);
    // Inject edge cases: 0, -0, ties, inf, -inf, NaN
    src[0] = 0.0f;
    src[1] = -0.0f;
    uint32_t tie_even = 0x3F808000u; std::memcpy(&src[2], &tie_even, 4);
    uint32_t tie_odd  = 0x3F818000u; std::memcpy(&src[3], &tie_odd, 4);
    src[4] = std::numeric_limits<float>::infinity();
    src[5] = -std::numeric_limits<float>::infinity();
    src[6] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint16_t> dst(N, 0);
    nc_f32_to_bf16_cpu(src.data(), dst.data(), N);
    int bad = 0;
    for (size_t i = 0; i < N; ++i) {
        uint32_t u = 0; std::memcpy(&u, &src[i], 4);
        uint16_t ref = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                       ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                       : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        if (dst[i] != ref) ++bad;
    }
    bool pass = (bad == 0);
    std::printf("[%s] AVX2 f32->bf16 CPU staging parity (N=%zu): bad=%d\n",
                pass ? "PASS/CHECK" : "FAIL", N, bad);
    return pass;
}

static bool test_prefill_bf16_f16_linear() {
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(202612);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K), h_w_bf16(N * K), h_w_f16(N * K);
    std::vector<float> ref_bf16(M * N, 0.0f), ref_f16(M * N, 0.0f);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));
    for (int i = 0; i < N * K; ++i) {
        float v = nd(rng);
        h_w_bf16[i] = f32_to_bf16(v);
        h_w_f16[i] = ut_f32_to_f16(v);
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double sb = 0.0, sf = 0.0;
            for (int k = 0; k < K; ++k) {
                double a = bf16_to_f32(h_a[m * K + k]);
                sb += a * bf16_to_f32(h_w_bf16[n * K + k]);
                sf += a * nc_dq::fp16_to_f32(h_w_f16[n * K + k]);
            }
            ref_bf16[m * N + n] = (float)sb;
            ref_f16[m * N + n]  = (float)sf;
        }
    }

    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    const size_t scr_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    __nv_bfloat16 *da = nullptr, *dw_bf16 = nullptr, *dc_bf16 = nullptr, *dscr = nullptr;
    uint8_t* dw_f16 = nullptr;
    float* dc_f32 = nullptr;
    cudaMalloc(&da, M * K * 2);
    cudaMalloc(&dw_bf16, N * K * 2);
    cudaMalloc(&dw_f16, N * K * 2);
    cudaMalloc(&dc_bf16, M * N * 2);
    cudaMalloc(&dc_f32, M * N * 4);
    cudaMalloc(&dscr, scr_elems * 2);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_bf16, h_w_bf16.data(), N * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_f16, h_w_f16.data(), N * K * 2, cudaMemcpyHostToDevice);

    auto cos_f32 = [&](const std::vector<float>& ref) -> double {
        std::vector<float> got(M * N);
        cudaMemcpy(got.data(), dc_f32, M * N * 4, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { d += got[i] * ref[i]; na += got[i] * got[i]; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };
    auto cos_bf16 = [&](const std::vector<float>& ref) -> double {
        std::vector<uint16_t> got(M * N);
        cudaMemcpy(got.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { float v = bf16_to_f32(got[i]); d += v * ref[i]; na += v * v; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };

    NcLinearWeight wb{}; wb.qtype = NcQuantType::BF16; wb.bf16 = dw_bf16; wb.N = N; wb.K = K;
    nc_linear(handle, da, wb, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wb, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cb_b = cos_bf16(ref_bf16), cb_f = cos_f32(ref_bf16);

    NcLinearWeight wf{}; wf.qtype = NcQuantType::F16; wf.raw = dw_f16; wf.N = N; wf.K = K;
    nc_linear(handle, da, wf, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wf, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cf_b = cos_bf16(ref_f16), cf_f = cos_f32(ref_f16);

    cudaFree(da); cudaFree(dw_bf16); cudaFree(dw_f16); cudaFree(dc_bf16); cudaFree(dc_f32); cudaFree(dscr);
    cublasDestroy(handle);
    bool pass = (cb_b > 0.9999) && (cb_f > 0.99999) && (cf_b > 0.9999) && (cf_f > 0.99999);
    std::printf("[%s] Prefill Linear BF16/F16 (M=%d): BF16(bf16=%.7f f32=%.7f) F16(bf16=%.7f f32=%.7f)\n",
                pass ? "PASS/CHECK" : "FAIL", M, cb_b, cb_f, cf_b, cf_f);
    return pass;
}

// [AVAILABLE_TOOLS] must match mistral-common byte for byte: envelope order, ", " / ": " layout, request order inside
// "parameters", numbers as written, UTF-8 kept. Expected strings were produced by mistral-common 2.0.0rc1.
static bool test_tools_json_v15() {
    using namespace strata::nemochonk::http_detail;
    auto parse = [](const std::string& js, JVal& v) { JParser p{js, 0}; return p.parse_value(v); };
    const std::string req =
        "[{\"function\":{\"parameters\":{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\",\"description\":\"City\"},"
        "\"star_rating\":{\"type\":\"string\"}},\"required\":[\"location\"]},\"description\":\"Search hotels\",\"name\":\"Hotels_4_SearchHotel\"},\"type\":\"function\"},"
        "{\"type\":\"function\",\"function\":{\"name\":\"Movies_3_FindMovies\",\"description\":\"Find movies\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"genre\":{\"type\":\"string\"}},\"required\":[]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"b\",\"parameters\":{},\"strict\":true}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"zeta\",\"description\":\"A\\u00e7\\u00e3o\",\"parameters\":{\"z\":{\"default\":1.5,\"enum\":[1,2.0]},\"a\":{\"default\":null}}}}]";
    const std::string want =
        "[{\"type\": \"function\", \"function\": {\"name\": \"Hotels_4_SearchHotel\", \"description\": \"Search hotels\", \"parameters\": "
        "{\"type\": \"object\", \"properties\": {\"location\": {\"type\": \"string\", \"description\": \"City\"}, \"star_rating\": {\"type\": \"string\"}}, "
        "\"required\": [\"location\"]}}}, "
        "{\"type\": \"function\", \"function\": {\"name\": \"Movies_3_FindMovies\", \"description\": \"Find movies\", \"parameters\": "
        "{\"type\": \"object\", \"properties\": {\"genre\": {\"type\": \"string\"}}, \"required\": []}}}, "
        "{\"type\": \"function\", \"function\": {\"name\": \"b\", \"description\": \"\", \"parameters\": {}}}, "
        "{\"type\": \"function\", \"function\": {\"name\": \"zeta\", \"description\": \"A\xc3\xa7\xc3\xa3o\", \"parameters\": "
        "{\"z\": {\"default\": 1.5, \"enum\": [1, 2.0]}, \"a\": {\"default\": null}}}}]";
    JVal tools;
    const bool parsed = parse(req, tools);
    const std::string got = parsed ? render_tools_v15(tools) : std::string("(parse failed)");
    bool ok = parsed && got == want;
    if (!ok) {
        size_t i = 0;
        while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
        std::printf("  tools differ at byte %zu:\n  got : %s\n  want: %s\n", i, got.substr(i > 40 ? i - 40 : 0, 120).c_str(),
                    want.substr(i > 40 ? i - 40 : 0, 120).c_str());
    }
    // a history call's arguments are re-serialized the same way
    JVal args;
    if (!parse("{\"city\":\"Lisboa\",\"n\":2}", args)) ok = false;
    std::ostringstream as;
    args.dump_py(as);
    if (as.str() != "{\"city\": \"Lisboa\", \"n\": 2}") { std::printf("  args got: %s\n", as.str().c_str()); ok = false; }
    std::printf("[PASS/CHECK] [AVAILABLE_TOOLS] and history tool-call arguments match mistral-common byte for byte: %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

static bool test_http_json_escape_utf8() {
    // Valid ASCII, 2-byte (é), 3-byte (€), 4-byte (😀), plus invalid/truncated bytes (0x9c, 0xc5)
    std::string raw = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 ";
    raw.push_back((char)0x9C);
    raw.push_back((char)0xC5);
    std::string esc = http_detail::json_escape(raw);
    std::string expected = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \xEF\xBF\xBD\xEF\xBF\xBD";
    bool pass = (esc == expected);
    std::printf("[%s] HTTP json_escape UTF-8 sanitization (valid + 0x9c/0xc5)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_gdp_wy_prefill_parity() {
    const int H = 24, dk = 128, dv = 64, hh = 3;
    const float decay_lb = -0.35f;
    bool ok = true;

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    const size_t ws_bytes = nc_gdp_wy_workspace_bytes(128, H);
    void* d_ws = nullptr;
    cudaMalloc(&d_ws, ws_bytes);

    for (int mode = 0; mode < 2; ++mode) {
        const bool is_gguf = (mode == 1);
        const int T = (mode == 0) ? 96 : 77; // test both exact multiple of 32 and partial tail chunk
        std::mt19937 rng(77700 + mode);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        auto rand_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
            return v;
        };
        auto hq   = rand_bf16((size_t)T * H * dk);
        auto hk   = rand_bf16((size_t)T * H * hh * dk);
        auto hv   = rand_bf16((size_t)T * H * hh * dv);
        auto hdec = rand_bf16((size_t)T * H);
        auto hbet = rand_bf16((size_t)T * H * hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) {
            float alog = -0.6f + 0.08f * h;
            hA[h]  = is_gguf ? -std::exp(alog) : alog;
            hdt[h] = -0.8f + 0.04f * h;
        }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *do_ref, *do_wy;
        float *dA, *ddt, *ds_ref, *ds_wy;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2);
        cudaMalloc(&do_ref, (size_t)T * H * dv * 2); cudaMalloc(&do_wy, (size_t)T * H * dv * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds_ref, hssm0.size() * 4); cudaMalloc(&ds_wy, hssm0.size() * 4);

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_ref, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_wy,  hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, ds_ref, do_ref,
                          T, H, dk, dv, hh, decay_lb, nullptr, nullptr, is_gguf, is_gguf);
        bool ran = nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, dq, dkp, dvp, ddec, dbet,
                                     dA, ddt, ds_wy, do_wy, T, H, decay_lb, nullptr, is_gguf, is_gguf);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref((size_t)T * H * dv), ho_wy((size_t)T * H * dv);
        std::vector<float> hs_ref(hssm0.size()), hs_wy(hssm0.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_wy.data(),  do_wy,  ho_wy.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_ref.data(), ds_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_wy.data(),  ds_wy,  hs_wy.size() * 4,  cudaMemcpyDeviceToHost);

        double o_dot = 0, o_na = 0, o_nb = 0, o_max = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_wy[i]);
            o_dot += a * b; o_na += a * a; o_nb += b * b;
            o_max = std::max(o_max, std::abs(a - b));
        }
        double o_cos = o_dot / (std::sqrt(o_na * o_nb) + 1e-12);

        double s_dot = 0, s_na = 0, s_nb = 0, s_max = 0;
        for (size_t i = 0; i < hs_ref.size(); ++i) {
            double a = hs_ref[i], b = hs_wy[i];
            s_dot += a * b; s_na += a * a; s_nb += b * b;
            s_max = std::max(s_max, std::abs(a - b));
        }
        double s_cos = s_dot / (std::sqrt(s_na * s_nb) + 1e-12);
        bool pass = ran && o_cos > 0.99999 && s_cos > 0.99999 && o_max < 2e-2 && s_max < 2e-3;
        std::printf("[%s] GDP WY Chunked Prefill (%s, T=%d): out_cos=%.7f max=%.5f | ssm_cos=%.7f max=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", is_gguf ? "GGUF" : "ST", T, o_cos, o_max, s_cos, s_max);
        ok &= pass;

        if (mode == 0) {
            // Timing check on T=256 (standard prefill chunk)
            const int Tb = 256;
            __nv_bfloat16 *bq, *bk, *bv, *bdec, *bbet, *bo;
            cudaMalloc(&bq, (size_t)Tb * H * dk * 2);
            cudaMalloc(&bk, (size_t)Tb * H * hh * dk * 2);
            cudaMalloc(&bv, (size_t)Tb * H * hh * dv * 2);
            cudaMalloc(&bdec, (size_t)Tb * H * 2);
            cudaMalloc(&bbet, (size_t)Tb * H * hh * 2);
            cudaMalloc(&bo, (size_t)Tb * H * dv * 2);
            cudaMemset(bq, 0x3C, (size_t)Tb * H * dk * 2);
            cudaMemset(bk, 0x3C, (size_t)Tb * H * hh * dk * 2);
            cudaMemset(bv, 0x3C, (size_t)Tb * H * hh * dv * 2);
            cudaMemset(bdec, 0, (size_t)Tb * H * 2);
            cudaMemset(bbet, 0, (size_t)Tb * H * hh * 2);
            nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaDeviceSynchronize();
            cudaEvent_t e0, e1, e2;
            cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
            cudaEventRecord(e0);
            for (int it = 0; it < 5; ++it)
                nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            cudaEventRecord(e1);
            for (int it = 0; it < 5; ++it)
                nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaEventRecord(e2);
            cudaEventSynchronize(e2);
            float ms_ref = 0.0f, ms_wy = 0.0f;
            cudaEventElapsedTime(&ms_ref, e0, e1);
            cudaEventElapsedTime(&ms_wy,  e1, e2);
            std::printf("[BENCH] GDP Prefill (T=%d, H=%d): seq=%.3fms wy=%.3fms (%.2fx)\n",
                        Tb, H, ms_ref * 0.2f, ms_wy * 0.2f, ms_ref / (ms_wy + 1e-6f));
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
            cudaFree(bq); cudaFree(bk); cudaFree(bv); cudaFree(bdec); cudaFree(bbet); cudaFree(bo);
        }

        cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet);
        cudaFree(do_ref); cudaFree(do_wy); cudaFree(dA); cudaFree(ddt); cudaFree(ds_ref); cudaFree(ds_wy);
    }

    cudaFree(d_ws);
    cublasDestroy(cublas);
    return ok;
}

static bool test_mqa_tiled_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] MQA Tiled MMA TC Prefill: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }

    bool ok = true;
    const int D = 256, topk = 2048;
    struct Case { int T; int pos_start; int H; bool sparse; const char* tag; };
    const Case cases[] = {
        {64,  2048, 16, false, "dense-H16"},
        {64,  1024, 32, false, "dense-H32"},
        {64,  4096, 16, true,  "sparse-H16"},
    };
    for (const auto& tc : cases) {
        const int kv_len = tc.pos_start + tc.T;
        std::mt19937 rng(88800 + tc.H + (tc.sparse ? 100 : 0));
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<uint16_t> hq((size_t)tc.T * tc.H * D);
        std::vector<uint16_t> hk((size_t)kv_len * D);
        std::vector<uint16_t> hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> hsp;
        if (tc.sparse) {
            hsp.resize((size_t)tc.T * topk);
            for (int t = 0; t < tc.T; ++t) {
                const int max_p = tc.pos_start + t;
                for (int i = 0; i < topk; ++i) {
                    hsp[(size_t)t * topk + i] = (i * 2) % (max_p + 1);
                }
            }
        }

        __nv_bfloat16 *dq, *dk, *dv, *do_ref, *do_tc;
        int32_t* dsp = nullptr;
        float *dso, *dsml;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2);
        cudaMalloc(&do_ref, hq.size() * 2);
        cudaMalloc(&do_tc,  hq.size() * 2);
        cudaMalloc(&dso, (size_t)tc.H * 32 * D * 4);
        cudaMalloc(&dsml, (size_t)tc.H * 32 * 2 * 4);
        if (tc.sparse) {
            cudaMalloc(&dsp, hsp.size() * 4);
            cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice);
        }
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref(hq.size()), ho_tc(hq.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_tc.data(),  do_tc,  ho_tc.size() * 2,  cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_d = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_tc[i]);
            dot += a * b; na += a * a; nb += b * b;
            max_d = std::max(max_d, std::abs(a - b));
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        cudaEventRecord(e1);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_tc = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_tc,  e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        bool pass = (cos_s > 0.99999 && max_d < 2e-2);
        std::printf("[%s] MQA Tiled MMA TC (%s, T=%d, kv=%d): cos=%.7f max=%.5f | ref=%.3fms tc=%.3fms (%.2fx)\n",
                    pass ? "PASS/CHECK" : "FAIL", tc.tag, tc.T, kv_len, cos_s, max_d,
                    ms_ref * 0.2f, ms_tc * 0.2f, ms_ref / (ms_tc + 1e-6f));
        ok &= pass;

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_ref); cudaFree(do_tc);
        cudaFree(dso); cudaFree(dsml);
        if (dsp) cudaFree(dsp);
    }
    return ok;
}

static bool test_gdp_warp_fast_paths() {
    bool ok = true;
    /* 1. nc_gdp_recurrence with ssm_hist != nullptr (MTP rollback snapshots) + hh_outer + prebaked A */
    {
        const int T = 4, H = 24, dk = 128, dv = 64, n_hh = 3;
        const float decay_lb = -20.0f;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        auto mk_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(dist(rng));
            return v;
        };
        auto hq = mk_bf16((size_t)T * H * dk);
        auto hk = mk_bf16((size_t)T * H * n_hh * dk);
        auto hv = mk_bf16((size_t)T * H * n_hh * dv);
        auto hdec = mk_bf16((size_t)T * H);
        auto hbet = mk_bf16((size_t)T * H * n_hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -std::exp(dist(rng)); hdt[h] = dist(rng); }
        for (auto& x : hssm0) x = dist(rng) * 0.25f;

        std::vector<float> ref_s = hssm0;
        std::vector<float> ref_hist((size_t)T * H * dv * dk, 0.0f);
        std::vector<float> ref_o((size_t)T * H * dv, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float d_in = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                float sp = (d_in <= 20.0f) ? std::log1p(std::exp(d_in)) : d_in;
                float dec_f = std::exp(std::max(hA[h] * sp, decay_lb));
                float* S = ref_s.data() + (size_t)h * dv * dk;
                for (int i = 0; i < dv * dk; ++i) S[i] *= dec_f;
                for (int hh = 0; hh < n_hh; ++hh) {
                    size_t kh = ((size_t)t * n_hh + hh) * H + h;
                    double ksq = 0.0;
                    std::vector<double> kf(dk);
                    for (int i = 0; i < dk; ++i) { kf[i] = bf16_to_f32(hk[kh * dk + i]); ksq += kf[i] * kf[i]; }
                    double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                    for (int i = 0; i < dk; ++i) kf[i] *= kinv;
                    double bet = 1.0 / (1.0 + std::exp(-(double)bf16_to_f32(hbet[kh])));
                    for (int r = 0; r < dv; ++r) {
                        double kv = 0.0;
                        for (int i = 0; i < dk; ++i) kv += (double)S[(size_t)r * dk + i] * kf[i];
                        double delta = ((double)bf16_to_f32(hv[kh * dv + r]) - kv) * bet;
                        for (int i = 0; i < dk; ++i) S[(size_t)r * dk + i] = (float)((double)S[(size_t)r * dk + i] + delta * kf[i]);
                    }
                }
                double qsq = 0.0;
                std::vector<double> qf(dk);
                for (int i = 0; i < dk; ++i) { qf[i] = bf16_to_f32(hq[((size_t)t * H + h) * dk + i]); qsq += qf[i] * qf[i]; }
                double qinv = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)dk));
                for (int i = 0; i < dk; ++i) qf[i] *= qinv;
                for (int r = 0; r < dv; ++r) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += (double)S[(size_t)r * dk + i] * qf[i];
                    ref_o[((size_t)t * H + h) * dv + r] = (float)acc;
                }
                std::memcpy(ref_hist.data() + ((size_t)t * H + h) * dv * dk, S, (size_t)dv * dk * sizeof(float));
            }
        }

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
        float *dA, *ddt, *dssm, *dhist;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_o.size() * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&dssm, hssm0.size() * 4); cudaMalloc(&dhist, ref_hist.size() * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout,
                          T, H, dk, dv, n_hh, decay_lb, nullptr, dhist, true, true);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(ref_o.size());
        std::vector<float> gs(ref_s.size()), gh(ref_hist.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), dssm, gs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gh.data(), dhist, gh.size() * 4, cudaMemcpyDeviceToHost);
        double max_o = 0.0, max_s = 0.0, max_h = 0.0;
        for (size_t i = 0; i < go.size(); ++i)
            max_o = std::max(max_o, (double)std::abs(bf16_to_f32(go[i]) - bf16_to_f32(f32_to_bf16(ref_o[i]))));
        for (size_t i = 0; i < gs.size(); ++i) max_s = std::max(max_s, (double)std::abs(gs[i] - ref_s[i]));
        for (size_t i = 0; i < gh.size(); ++i) max_h = std::max(max_h, (double)std::abs(gh[i] - ref_hist[i]));
        bool pass = (max_o <= 1e-2 && max_s < 1e-4 && max_h < 1e-4);
        std::printf("[%s] GDP warp128x8 MTP+ssm_hist+hh_outer (T=4, H=24): max_o=%.6f max_s=%.2e max_hist=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_o, max_s, max_h);
        ok &= pass;
        cudaFree(dhist); cudaFree(dssm); cudaFree(ddt); cudaFree(dA);
        cudaFree(dout); cudaFree(dbet); cudaFree(ddec); cudaFree(dvp); cudaFree(dkp); cudaFree(dq);
    }

    /* 2. nc_gdp_o_norm_gated prefill warp64 path (T=64, H=24, dv=64, out_act_q8=nullptr) */
    {
        const int T = 64, H = 24, dv = 64;
        const float eps = 1e-5f;
        std::mt19937 rng(5151);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> hx((size_t)T * H * dv), hz((size_t)T * H * dv), hw((size_t)H * dv);
        for (auto& x : hx) x = f32_to_bf16(dist(rng));
        for (auto& x : hz) x = f32_to_bf16(dist(rng));
        for (auto& x : hw) x = f32_to_bf16(dist(rng) + 1.0f);
        __nv_bfloat16 *dx, *dz, *dw, *dout;
        cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dz, hz.size() * 2);
        cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dout, hx.size() * 2);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dz, hz.data(), hz.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        nc_gdp_o_norm_gated(dx, dz, dw, dout, T, H, dv, eps, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(hx.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        double max_d = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                size_t base = ((size_t)t * H + h) * dv;
                double ss = 0.0;
                double g[64];
                for (int i = 0; i < dv; ++i) {
                    double zv = bf16_to_f32(hz[base + i]);
                    g[i] = bf16_to_f32(hx[base + i]) * (zv / (1.0 + std::exp(-zv)));
                    ss += g[i] * g[i];
                }
                double inv = 1.0 / std::sqrt(ss / (double)dv + (double)eps);
                for (int i = 0; i < dv; ++i) {
                    float ref = bf16_to_f32(f32_to_bf16((float)(g[i] * inv * (double)bf16_to_f32(hw[(size_t)h * dv + i]))));
                    max_d = std::max(max_d, (double)std::abs(bf16_to_f32(go[base + i]) - ref));
                }
            }
        }
        bool pass = (max_d <= 1e-2);
        std::printf("[%s] GDP o_norm_gated warp64 prefill (T=64, H=24, dv=64): max_abs=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", max_d);
        ok &= pass;
        cudaFree(dout); cudaFree(dw); cudaFree(dz); cudaFree(dx);
    }
    return ok;
}

static bool test_prefix_split_pos() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // Turn 1 reasoning_effort=none: ends with [/INST][THINK][/THINK] -> split right after [/INST]
    const std::vector<int> t1_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t1_none.data(), (int)t1_none.size(), 0, EOS, INST_END) == 5);
    // Turn 2 reasoning_effort=none: prefers deeper Turn 2 [/INST] over Turn 1 EOS
    const std::vector<int> t2_none = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t2_none.data(), (int)t2_none.size(), 4, EOS, INST_END) == 9);
    // Turn 1 reasoning_effort=low: ends right on [/INST] -> 0 (end-of-prefill checkpoints it)
    const std::vector<int> t1_low = {1, INST, 100, 101, INST_END};
    ok &= (nc_prefix_split_pos(t1_low.data(), (int)t1_low.size(), 0, EOS, INST_END) == 0);
    // Turn 2 reasoning_effort=low: splits right after Turn 1 EOS
    const std::vector<int> t2_low = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END};
    ok &= (nc_prefix_split_pos(t2_low.data(), (int)t2_low.size(), 4, EOS, INST_END) == 6);
    // Boundary/empty cases
    ok &= (nc_prefix_split_pos(nullptr, 0, 0, EOS, INST_END) == 0);
    ok &= (nc_prefix_split_pos(t1_low.data(), 2, 0, EOS, INST_END) == 0);
    std::printf("[%s] Prefix split boundary (reasoning=none / low, turn 1-2): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_decode_serve_path() {
    bool ok = true;
    ok &= (nc_decode_serve_path("/tmp/a.png") == "/tmp/a.png");
    ok &= (nc_decode_serve_path("/tmp/my%20pic%251.png") == "/tmp/my pic%1.png");
    // Single-pass decode: `%2520` must become literal `%20`, never a space.
    ok &= (nc_decode_serve_path("a%2520b") == "a%20b");
    ok &= (nc_decode_serve_path("trail%") == "trail%");
    ok &= (nc_decode_serve_path("") == "");
    std::printf("[%s] Serve image path percent-decoding: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_strata_v3_kernels() {
    bool ok = true;
    // 1. FWHT-128 GPU vs CPU exact parity
    {
        const int T = 4, K = 768;
        std::vector<float> hx((size_t)T * K);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = std::sin((float)i * 0.137f) * 1.5f;
        float* dx = nullptr;
        NcBlockQ8_1_G64* dq = nullptr;
        cudaMalloc(&dx, hx.size() * 4);
        cudaMalloc(&dq, (size_t)T * (K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        nc_fwht128_quant_q8_1_f32_gpu(dx, dq, T, K, nullptr, true);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> gq((size_t)T * (K / 64));
        cudaMemcpy(gq.data(), dq, gq.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        cudaFree(dx); cudaFree(dq);

        std::vector<float> rot((size_t)K);
        std::vector<strata::quant::sk::BlockQ8_1_G64> cq((size_t)(K / 64));
        double max_d_err = 0.0;
        int max_q_diff = 0;
        for (int t = 0; t < T; ++t) {
            nc_fwht128_f32_cpu(hx.data() + (size_t)t * K, rot.data(), (size_t)K);
            strata::quant::sk::quantize_q8_1_g64(rot.data(), cq.data(), (size_t)K);
            for (int b = 0; b < K / 64; ++b) {
                const auto& gb = gq[(size_t)t * (K / 64) + b];
                const auto& cb = cq[(size_t)b];
                max_d_err = std::max(max_d_err, (double)std::fabs(gb.d - cb.d));
                for (int j = 0; j < 64; ++j) max_q_diff = std::max(max_q_diff, std::abs((int)gb.qs[j] - (int)cb.qs[j]));
            }
        }
        const bool pass = (max_d_err < 1e-4 && max_q_diff <= 1);
        std::printf("[%s] .strata FWHT-128 + Q8_1_G64 GPU vs CPU: max_d_err=%.2e max_q_diff=%d\n",
                    pass ? "PASS/CHECK" : "FAIL", max_d_err, max_q_diff);
        ok &= pass;
    }

    // 2. S8_K DP4A GEMV (M=1, M=4) + fused dequant+FWHT128 BF16 parity
    {
        const int M = 4, N = 64, K = 512;
        const int n_sb = K / 256;
        std::vector<uint8_t> hw((size_t)N * (size_t)n_sb * 262u, 0);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < n_sb; ++s) {
                uint8_t* blk = hw.data() + ((size_t)r * n_sb + s) * 262u;
                // D = 0.05 in fp16 (~0x2A66)
                blk[0] = 0x66; blk[1] = 0x2A;
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(120 + ((r + s + g) * 31) % 135);
                for (int i = 0; i < 256; ++i) {
                    int v = (((r * 17 + s * 73 + i * 29) % 251) - 125);
                    blk[6 + i] = static_cast<uint8_t>(static_cast<int8_t>(v));
                }
            }
        }
        std::vector<float> ha_f((size_t)M * K);
        std::vector<uint16_t> ha_b((size_t)M * K);
        for (size_t i = 0; i < ha_f.size(); ++i) {
            ha_f[i] = std::cos((float)i * 0.091f) * 1.2f;
            ha_b[i] = f32_to_bf16(ha_f[i]);
            ha_f[i] = bf16_to_f32(ha_b[i]);
        }
        // CPU reference: dequant S8_K + inverse FWHT-128 -> dot with ha_f
        std::vector<float> ref((size_t)M * N, 0.0f);
        std::vector<float> wrow((size_t)K);
        for (int r = 0; r < N; ++r) {
            strata::quant::sk::dequant_sk_row(hw.data() + (size_t)r * n_sb * 262u,
                                              strata::quant::sk::SkCode::S8_K, wrow.data(), (size_t)K);
            nc_fwht128_f32_cpu(wrow.data(), wrow.data(), (size_t)K);
            for (int m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double)wrow[(size_t)k] * (double)ha_f[(size_t)m * K + k];
                ref[(size_t)m * N + r] = (float)acc;
            }
        }

        cublasHandle_t cublas = nullptr;
        cublasCreate(&cublas);
        uint8_t *dw = nullptr, *dact = nullptr;
        __nv_bfloat16 *da = nullptr, *dscr = nullptr;
        float *dc_gemv = nullptr, *dc_tc = nullptr;
        cudaMalloc(&dw, hw.size());
        cudaMalloc(&dact, (size_t)6 * (K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMalloc(&da, ha_b.size() * 2);
        cudaMalloc(&dscr, (size_t)N * K * 2);
        cudaMalloc(&dc_gemv, (size_t)M * N * 4);
        cudaMalloc(&dc_tc, (size_t)M * N * 4);
        cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(da, ha_b.data(), ha_b.size() * 2, cudaMemcpyHostToDevice);

        NcLinearWeight lw;
        lw.qtype = NcQuantType::S8_K; lw.raw = dw; lw.N = N; lw.K = K; lw.fwht128 = true;
        nc_s8k_linear_f32_gpu(cublas, da, lw, dc_gemv, M, dscr, dact, nullptr, (size_t)N * K);
        nc_s8k_dequant_fwht128_bf16_gpu(dw, dscr, N, K, true, nullptr);
        nc_bf16_linear_f32(cublas, da, dscr, dc_tc, M, N, K, nullptr, nullptr);
        cudaDeviceSynchronize();

        std::vector<float> og((size_t)M * N), ot((size_t)M * N);
        cudaMemcpy(og.data(), dc_gemv, og.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ot.data(), dc_tc, ot.size() * 4, cudaMemcpyDeviceToHost);

        // Also test M=1, M=2, M=3 2-row/warp fast paths (k_s8k_gemv_dp4a_m1_r2 & m_r2<2|3>)
        auto cos_f = [](const std::vector<float>& a, const std::vector<float>& b) {
            double d = 0, na = 0, nb = 0;
            for (size_t i = 0; i < a.size(); ++i) { d += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
            return d / (std::sqrt(na * nb) + 1e-12);
        };
        double min_r2 = 1.0;
        for (int tm : {1, 2, 3}) {
            nc_s8k_linear_f32_gpu(cublas, da, lw, dc_gemv, tm, dscr, dact, nullptr, (size_t)N * K);
            cudaDeviceSynchronize();
            std::vector<float> ogm((size_t)tm * N), refm(ref.begin(), ref.begin() + (size_t)tm * N);
            cudaMemcpy(ogm.data(), dc_gemv, (size_t)tm * N * 4, cudaMemcpyDeviceToHost);
            min_r2 = std::min(min_r2, cos_f(refm, ogm));
        }
        const double cg = cos_f(ref, og), ct = cos_f(ref, ot);
        const bool pass = (cg > 0.9998 && min_r2 > 0.9998 && ct > 0.99995);
        std::printf("[%s] .strata S8_K GPU DP4A(M=1..4) & dequant+FWHT128 TC vs CPU: cos_m4=%.7f min_r2=%.7f cos_tc=%.7f\n",
                    pass ? "PASS/CHECK" : "FAIL", cg, min_r2, ct);
        ok &= pass;
        cudaFree(dw); cudaFree(dact); cudaFree(da); cudaFree(dscr); cudaFree(dc_gemv); cudaFree(dc_tc);
        cublasDestroy(cublas);
    }

    // 3. AVX2 S2_E8P CPU dot + multi-token GEMM bit-exact parity vs scalar
    {
        const size_t nrows = 32, ncols = 512, n_sb = ncols / 256, cnt = 6;
        std::vector<uint8_t> e8p_tab(2048);
        for (size_t i = 0; i < e8p_tab.size(); ++i) e8p_tab[i] = (uint8_t)((i * 37 + 13) % 120);
        std::vector<uint8_t> hw(nrows * n_sb * 70u, 0);
        for (size_t r = 0; r < nrows; ++r) {
            for (size_t s = 0; s < n_sb; ++s) {
                uint8_t* blk = hw.data() + (r * n_sb + s) * 70u;
                blk[0] = 0x66; blk[1] = 0x2A; // fp16 ~0.05
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(80 + ((r * 19 + s * 7 + g * 31) % 170));
                for (int i = 0; i < 64; ++i) blk[6 + i] = (uint8_t)((r * 53 + s * 17 + i * 29) & 0xFF);
            }
        }
        std::vector<strata::quant::sk::BlockQ8_1_G64> xs(cnt * (ncols / 64));
        for (size_t m = 0; m < cnt; ++m) {
            std::vector<float> v(ncols);
            for (size_t k = 0; k < ncols; ++k) v[k] = std::sin((float)(m * ncols + k) * 0.173f) * 1.3f;
            strata::quant::sk::quantize_q8_1_g64(v.data(), xs.data() + m * (ncols / 64), ncols);
        }
        std::vector<float> ref_gemm(cnt * nrows, 0.0f);
        for (size_t r = 0; r < nrows; ++r) {
            const uint8_t* row = hw.data() + r * n_sb * 70u;
            for (size_t m = 0; m < cnt; ++m) {
                float acc = 0.0f;
                for (size_t s = 0; s < n_sb; ++s) {
                    const uint8_t* blk = row + s * 70u;
                    const float D = nc_dq::fp16_to_f32(nc_dq::rd_u16(blk));
                    for (int g = 0; g < 4; ++g) {
                        const float eff = D * ((float)blk[2 + g] * (1.0f / 255.0f));
                        const auto& xb = xs[m * (ncols / 64) + s * 4 + g];
                        int32_t isum = 0;
                        for (int l = 0; l < 8; ++l) {
                            const uint8_t idx = blk[6 + (g * 8 + l) * 2 + 0];
                            const uint8_t sgn = blk[6 + (g * 8 + l) * 2 + 1];
                            for (int j = 0; j < 8; ++j) {
                                int w = ((sgn >> j) & 1u) ? -(int)e8p_tab[idx * 8 + j] : (int)e8p_tab[idx * 8 + j];
                                isum += w * (int)xb.qs[l * 8 + j];
                            }
                        }
                        acc += eff * xb.d * (float)isum;
                    }
                }
                ref_gemm[m * nrows + r] = acc;
            }
        }
        bool pass = true;
        double max_dot_err = 0.0, max_gemm_err = 0.0;
#if defined(NC_HAVE_AVX2_TU)
        if (nc_cpu_has_avx2()) {
            for (size_t r = 0; r < nrows; ++r) {
                float d = nc_s2_e8p_dot_q8_1_avx2_impl(hw.data() + r * n_sb * 70u, e8p_tab.data(), xs.data(), ncols);
                max_dot_err = std::max(max_dot_err, (double)std::fabs(d - ref_gemm[r]));
            }
            std::vector<float> got_gemm(cnt * nrows, 0.0f);
            nc_s2_e8p_gemm_q8_1_avx2_impl(hw.data(), e8p_tab.data(), xs.data(), got_gemm.data(), nrows, ncols, cnt);
            for (size_t i = 0; i < ref_gemm.size(); ++i) {
                max_gemm_err = std::max(max_gemm_err, (double)std::fabs(got_gemm[i] - ref_gemm[i]));
            }
            pass = (max_dot_err < 1e-4 && max_gemm_err < 1e-4);
        }
#endif
        std::printf("[%s] .strata S2_E8P CPU AVX2 dot & gemm vs scalar: max_dot=%.2e max_gemm=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_dot_err, max_gemm_err);
        ok &= pass;
    }

    // 4. .strata Mixed-Codec WMMA TC Prefill (MXFP4, S3_K, S2_E8P, T=40) vs DP4A grouped parity
#if !defined(STRATA_USE_HIP)
    {
        int dev = 0;
        cudaDeviceProp prop{};
        cudaGetDevice(&dev);
        cudaGetDeviceProperties(&prop, dev);
        if (prop.major >= 8) {
            const int T = 40, L = 256, I = 512, K_exp = 3;
            std::vector<uint8_t> e8p_tab(2048);
            for (size_t i = 0; i < e8p_tab.size(); ++i) e8p_tab[i] = (uint8_t)((i * 23 + 5) % 64);
            nc_strata_upload_e8p_table(e8p_tab.data(), dev);

            auto make_w = [&](uint8_t code, int out_d, int in_d, int seed) -> std::vector<uint8_t> {
                if (code == 9) {
                    const size_t nib = (size_t)out_d * (in_d / 2);
                    const size_t sc  = (size_t)out_d * (in_d / 32);
                    std::vector<uint8_t> buf(nib + sc);
                    for (size_t i = 0; i < nib; ++i) buf[i] = (uint8_t)((i * 37 + seed * 11) & 0xFF);
                    for (size_t i = 0; i < sc; ++i)  buf[nib + i] = (uint8_t)(122 + ((i + seed) % 6));
                    return buf;
                } else if (code == 3) {
                    const size_t n_sb = (size_t)out_d * (in_d / 256);
                    std::vector<uint8_t> buf(n_sb * 102u);
                    for (size_t s = 0; s < n_sb; ++s) {
                        uint8_t* p = buf.data() + s * 102u;
                        p[0] = 0x66; p[1] = 0x2E; // ~0.10
                        for (int g = 0; g < 4; ++g) p[2 + g] = (uint8_t)(100 + ((s + g + seed) * 29) % 150);
                        for (int i = 0; i < 96; ++i) p[6 + i] = (uint8_t)((s * 31 + i * 19 + seed) & 0xFF);
                    }
                    return buf;
                } else {
                    const size_t n_sb = (size_t)out_d * (in_d / 256);
                    std::vector<uint8_t> buf(n_sb * 70u);
                    for (size_t s = 0; s < n_sb; ++s) {
                        uint8_t* p = buf.data() + s * 70u;
                        p[0] = 0x66; p[1] = 0x26; // ~0.025
                        for (int g = 0; g < 4; ++g) p[2 + g] = (uint8_t)(100 + ((s + g + seed) * 37) % 150);
                        for (int i = 0; i < 64; ++i) p[6 + i] = (uint8_t)((s * 43 + i * 17 + seed) & 0xFF);
                    }
                    return buf;
                }
            };

            const uint8_t codes[3] = {9, 3, 7};
            std::vector<uint8_t*> d_w1(3), d_w2(3);
            for (int e = 0; e < 3; ++e) {
                auto b1 = make_w(codes[e], I, L, e * 10 + 1);
                auto b2 = make_w(codes[e], L, I, e * 10 + 2);
                cudaMalloc(&d_w1[e], b1.size()); cudaMemcpy(d_w1[e], b1.data(), b1.size(), cudaMemcpyHostToDevice);
                cudaMalloc(&d_w2[e], b2.size()); cudaMemcpy(d_w2[e], b2.data(), b2.size(), cudaMemcpyHostToDevice);
            }

            std::vector<float> h_lat((size_t)T * L);
            for (size_t i = 0; i < h_lat.size(); ++i) h_lat[i] = std::sin((float)i * 0.113f) * 0.9f;

            // Build DP4A groups (max 8/group) vs TC groups (up to 64/group -> 1 group of 40 per expert)
            std::vector<NcStrataMoeGroup> h_grp_dp4a, h_grp_tc;
            std::vector<int32_t> h_toks;
            std::vector<float>   h_wts;
            for (int e = 0; e < 3; ++e) {
                int start = (int)h_toks.size();
                for (int t = 0; t < T; ++t) {
                    h_toks.push_back(t);
                    h_wts.push_back(0.25f + 0.1f * (float)e);
                }
                h_grp_tc.push_back(NcStrataMoeGroup{d_w1[e], d_w2[e], start, T, codes[e], codes[e], 0});
                for (int t0 = 0; t0 < T; t0 += 8) {
                    int c = std::min(8, T - t0);
                    h_grp_dp4a.push_back(NcStrataMoeGroup{d_w1[e], d_w2[e], start + t0, c, codes[e], codes[e], 0});
                }
            }
            const int total_tasks = (int)h_toks.size();

            float *d_lat = nullptr, *d_inter = nullptr, *d_acc_dp4a = nullptr, *d_acc_tc = nullptr, *d_wts = nullptr;
            __nv_bfloat16* d_lat_bf16 = nullptr;
            NcBlockQ8_1_G64 *d_lat_q8 = nullptr, *d_int_q8 = nullptr;
            NcStrataMoeGroup *d_gd = nullptr, *d_gt = nullptr;
            int32_t* d_toks = nullptr;
            cudaMalloc(&d_lat, h_lat.size() * 4);
            cudaMalloc(&d_lat_bf16, h_lat.size() * 2);
            cudaMalloc(&d_lat_q8, (size_t)T * (L / 64) * sizeof(NcBlockQ8_1_G64));
            cudaMalloc(&d_inter, (size_t)total_tasks * I * 4);
            cudaMalloc(&d_int_q8, std::max((size_t)total_tasks * (I / 64) * sizeof(NcBlockQ8_1_G64), (size_t)T * L * 2));
            cudaMalloc(&d_acc_dp4a, (size_t)T * L * 4);
            cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
            cudaMalloc(&d_gd, h_grp_dp4a.size() * sizeof(NcStrataMoeGroup));
            cudaMalloc(&d_gt, h_grp_tc.size() * sizeof(NcStrataMoeGroup));
            cudaMalloc(&d_toks, h_toks.size() * 4);
            cudaMalloc(&d_wts, h_wts.size() * 4);
            cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_gd, h_grp_dp4a.data(), h_grp_dp4a.size() * sizeof(NcStrataMoeGroup), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gt, h_grp_tc.data(), h_grp_tc.size() * sizeof(NcStrataMoeGroup), cudaMemcpyHostToDevice);
            cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(d_acc_dp4a, 0, (size_t)T * L * 4);
            cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);

            nc_fwht128_quant_q8_1_f32_gpu(d_lat, d_lat_q8, T, L, nullptr, true);
            nc_strata_moe_grouped_gpu(d_gd, (int)h_grp_dp4a.size(), total_tasks, d_toks, d_wts,
                                      d_lat, d_lat_q8, d_inter, d_int_q8, d_acc_dp4a,
                                      L, I, 10.0f, true, nullptr, T, d_lat_bf16, false);
            nc_strata_moe_grouped_gpu(d_gt, (int)h_grp_tc.size(), total_tasks, d_toks, d_wts,
                                      d_lat, d_lat_q8, d_inter, d_int_q8, d_acc_tc,
                                      L, I, 10.0f, true, nullptr, T, d_lat_bf16, true);
            cudaDeviceSynchronize();

            std::vector<float> od((size_t)T * L), ot((size_t)T * L);
            cudaMemcpy(od.data(), d_acc_dp4a, od.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ot.data(), d_acc_tc, ot.size() * 4, cudaMemcpyDeviceToHost);
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < od.size(); ++i) {
                dot += (double)od[i] * ot[i]; na += (double)od[i] * od[i]; nb += (double)ot[i] * ot[i];
            }
            const double cos_tc = dot / (std::sqrt(na * nb) + 1e-12);
            const bool pass = (cos_tc > 0.9995);
            std::printf("[%s] .strata Mixed-Codec WMMA TC prefill (MXFP4+S3_K+S2_E8P, T=40) vs DP4A: cos=%.7f\n",
                        pass ? "PASS/CHECK" : "FAIL", cos_tc);
            ok &= pass;

            for (int e = 0; e < 3; ++e) { cudaFree(d_w1[e]); cudaFree(d_w2[e]); }
            cudaFree(d_lat); cudaFree(d_lat_bf16); cudaFree(d_lat_q8); cudaFree(d_inter); cudaFree(d_int_q8);
            cudaFree(d_acc_dp4a); cudaFree(d_acc_tc); cudaFree(d_gd); cudaFree(d_gt); cudaFree(d_toks); cudaFree(d_wts);
            (void)K_exp;
        }
    }
#endif

    // 5. Optional live Section 5 check if STRATA_TEST_STRATA is set
    if (const char* sp = std::getenv("STRATA_TEST_STRATA")) {
        if (sp[0]) {
            NcStrataFile sf;
            std::string err;
            int nrec = 0;
            const bool pass = sf.open(sp, err) && sf.verify_section5_cpu(err, &nrec) && nrec > 0;
            std::printf("[%s] .strata Section 5 live check (%s): %d codecs %s\n",
                        pass ? "PASS/CHECK" : "FAIL", sp, nrec, pass ? "OK" : err.c_str());
            ok &= pass;
        }
    }
    return ok;
}

static bool test_strata_fused_q8_epilogues() {
    auto cmp_q8 = [](const std::vector<NcBlockQ8_1_G64>& a, const std::vector<NcBlockQ8_1_G64>& b,
                     int& max_q_diff, float& max_d_rel, float& max_s_err) {
        max_q_diff = 0; max_d_rel = 0.0f; max_s_err = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            const float denom = std::max(1e-6f, std::fabs(a[i].d));
            max_d_rel = std::max(max_d_rel, std::fabs(a[i].d - b[i].d) / denom);
            max_s_err = std::max(max_s_err, std::fabs(a[i].s - b[i].s) / std::max(1e-4f, std::fabs(a[i].s) + 1.0f));
            for (int j = 0; j < 64; ++j) {
                max_q_diff = std::max(max_q_diff, std::abs((int)a[i].qs[j] - (int)b[i].qs[j]));
            }
        }
    };
    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    bool ok = true;

    // 1) WideResidual(R=3) + RMSNorm + FWHT128/Q8_1 (T=4, H=3072, do_fwht=true & false)
    {
        const int T = 4, H = 3072, R = 3;
        const float eps = 1e-6f;
        std::vector<float> h_st((size_t)T * R * H), h_rp = {0.3f, -0.4f, 0.7f};
        std::vector<uint16_t> h_nw((size_t)H);
        for (float& v : h_st) v = dist(rng);
        for (uint16_t& w : h_nw) w = f32_to_bf16_u16(0.5f + 0.5f * dist(rng));

        float *d_st = nullptr, *d_rp = nullptr;
        uint16_t *d_nw = nullptr, *d_out_ref = nullptr, *d_out_fus = nullptr;
        NcBlockQ8_1_G64 *d_q8_ref = nullptr, *d_q8_fus = nullptr;
        const size_t n_q8 = (size_t)T * (H / 64);
        cudaMalloc(&d_st, h_st.size() * sizeof(float));
        cudaMalloc(&d_rp, h_rp.size() * sizeof(float));
        cudaMalloc(&d_nw, h_nw.size() * 2);
        cudaMalloc(&d_out_ref, (size_t)T * H * 2);
        cudaMalloc(&d_out_fus, (size_t)T * H * 2);
        cudaMalloc(&d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64));
        cudaMalloc(&d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_st, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_rp, h_rp.data(), h_rp.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice);

        for (bool fwht : {true, false}) {
            nc_wide_read_rmsnorm(d_st, d_rp, (const __nv_bfloat16*)d_nw, (__nv_bfloat16*)d_out_ref, T, H, R, eps, 0, false, nullptr);
            nc_fwht128_quant_q8_1_bf16_gpu((const __nv_bfloat16*)d_out_ref, d_q8_ref, T, H, 0, fwht);
            nc_strata_wide_read_rmsnorm_q8_gpu(d_st, d_rp, (const __nv_bfloat16*)d_nw, (__nv_bfloat16*)d_out_fus, d_q8_fus, fwht, T, H, eps, false, 0);
            cudaDeviceSynchronize();
            std::vector<uint16_t> o_ref((size_t)T * H), o_fus((size_t)T * H);
            std::vector<NcBlockQ8_1_G64> q_ref(n_q8), q_fus(n_q8);
            cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(o_fus.data(), d_out_fus, o_fus.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(q_ref.data(), d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
            cudaMemcpy(q_fus.data(), d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
            int bf_diff = 0;
            for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_fus[i]) ++bf_diff;
            int mq = 0; float md = 0.0f, ms = 0.0f;
            cmp_q8(q_ref, q_fus, mq, md, ms);
            const bool pass = (cudaGetLastError() == cudaSuccess) && bf_diff == 0 && mq <= 1 && md < 1e-5f && ms < 1e-4f;
            std::printf("[%s] .strata fused wide_read_rmsnorm_q8 (fwht=%d): bf_diff=%d max_q_diff=%d d_rel=%.2e s_err=%.2e\n",
                        pass ? "PASS/CHECK" : "FAIL", (int)fwht, bf_diff, mq, md, ms);
            ok &= pass;
        }
        cudaFree(d_st); cudaFree(d_rp); cudaFree(d_nw); cudaFree(d_out_ref); cudaFree(d_out_fus);
        cudaFree(d_q8_ref); cudaFree(d_q8_fus);
    }

    // 2) ClampedReLU2 + FWHT128/Q8_1 (T=4, K=4096)
    {
        const int T = 4, K = 4096;
        const float clamp_scale = 16.0f;
        std::vector<uint16_t> h_x((size_t)T * K);
        for (uint16_t& v : h_x) v = f32_to_bf16_u16(dist(rng) * 8.0f);
        uint16_t *d_x_ref = nullptr, *d_x_fus = nullptr;
        NcBlockQ8_1_G64 *d_q8_ref = nullptr, *d_q8_fus = nullptr;
        const size_t n_q8 = (size_t)T * (K / 64);
        cudaMalloc(&d_x_ref, h_x.size() * 2);
        cudaMalloc(&d_x_fus, h_x.size() * 2);
        cudaMalloc(&d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64));
        cudaMalloc(&d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_x_ref, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x_fus, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);

        nc_clamped_relu2_inplace((__nv_bfloat16*)d_x_ref, (int64_t)T * K, clamp_scale, 0, nullptr, K);
        nc_fwht128_quant_q8_1_bf16_gpu((const __nv_bfloat16*)d_x_ref, d_q8_ref, T, K, 0, true);
        nc_strata_clamped_relu2_q8_gpu((__nv_bfloat16*)d_x_fus, d_q8_fus, true, T, K, clamp_scale, 0);
        cudaDeviceSynchronize();
        std::vector<uint16_t> o_ref((size_t)T * K), o_fus((size_t)T * K);
        std::vector<NcBlockQ8_1_G64> q_ref(n_q8), q_fus(n_q8);
        cudaMemcpy(o_ref.data(), d_x_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_fus.data(), d_x_fus, o_fus.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(q_ref.data(), d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        cudaMemcpy(q_fus.data(), d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bf_diff = 0;
        for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_fus[i]) ++bf_diff;
        int mq = 0; float md = 0.0f, ms = 0.0f;
        cmp_q8(q_ref, q_fus, mq, md, ms);
        const bool pass = (cudaGetLastError() == cudaSuccess) && bf_diff == 0 && mq <= 1 && md < 1e-5f && ms < 1e-4f;
        std::printf("[%s] .strata fused clamped_relu2_q8: bf_diff=%d max_q_diff=%d d_rel=%.2e s_err=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", bf_diff, mq, md, ms);
        ok &= pass;
        cudaFree(d_x_ref); cudaFree(d_x_fus); cudaFree(d_q8_ref); cudaFree(d_q8_fus);
    }

    // 3) GDP Gated-RMSNorm(dv=64) + FWHT128/Q8_1 (T=4, n_heads=24)
    {
        const int T = 4, n_heads = 24, dv = 64, K = n_heads * dv;
        const float eps = 1e-6f;
        std::vector<uint16_t> h_x((size_t)T * K), h_z((size_t)T * K), h_w((size_t)K);
        for (uint16_t& v : h_x) v = f32_to_bf16_u16(dist(rng));
        for (uint16_t& v : h_z) v = f32_to_bf16_u16(dist(rng));
        for (uint16_t& v : h_w) v = f32_to_bf16_u16(0.5f + 0.5f * dist(rng));
        uint16_t *d_x = nullptr, *d_z = nullptr, *d_w = nullptr, *d_o_ref = nullptr, *d_o_fus = nullptr;
        NcBlockQ8_1_G64 *d_q8_ref = nullptr, *d_q8_fus = nullptr;
        const size_t n_q8 = (size_t)T * (K / 64);
        cudaMalloc(&d_x, h_x.size() * 2); cudaMalloc(&d_z, h_z.size() * 2); cudaMalloc(&d_w, h_w.size() * 2);
        cudaMalloc(&d_o_ref, h_x.size() * 2); cudaMalloc(&d_o_fus, h_x.size() * 2);
        cudaMalloc(&d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64)); cudaMalloc(&d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_z, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);

        nc_gdp_o_norm_gated((const __nv_bfloat16*)d_x, (const __nv_bfloat16*)d_z, (const __nv_bfloat16*)d_w,
                            (__nv_bfloat16*)d_o_ref, T, n_heads, dv, eps, 0, nullptr);
        nc_fwht128_quant_q8_1_bf16_gpu((const __nv_bfloat16*)d_o_ref, d_q8_ref, T, K, 0, true);
        nc_strata_gdp_o_norm_gated_q8_gpu((const __nv_bfloat16*)d_x, (const __nv_bfloat16*)d_z, (const __nv_bfloat16*)d_w,
                                          (__nv_bfloat16*)d_o_fus, d_q8_fus, true, T, n_heads, eps, 0);
        cudaDeviceSynchronize();
        std::vector<uint16_t> o_ref((size_t)T * K), o_fus((size_t)T * K);
        std::vector<NcBlockQ8_1_G64> q_ref(n_q8), q_fus(n_q8);
        cudaMemcpy(o_ref.data(), d_o_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_fus.data(), d_o_fus, o_fus.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(q_ref.data(), d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        cudaMemcpy(q_fus.data(), d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        float max_bf_err = 0.0f;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            max_bf_err = std::max(max_bf_err, std::fabs(bf16_u16_to_f32(o_ref[i]) - bf16_u16_to_f32(o_fus[i])));
        }
        int mq = 0; float md = 0.0f, ms = 0.0f;
        cmp_q8(q_ref, q_fus, mq, md, ms);
        const bool pass = (cudaGetLastError() == cudaSuccess) && max_bf_err < 1e-4f && mq <= 1 && md < 1e-5f && ms < 1e-4f;
        std::printf("[%s] .strata fused gdp_o_norm_gated_q8: max_bf_err=%.2e max_q_diff=%d d_rel=%.2e s_err=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_bf_err, mq, md, ms);
        ok &= pass;
        cudaFree(d_x); cudaFree(d_z); cudaFree(d_w); cudaFree(d_o_ref); cudaFree(d_o_fus);
        cudaFree(d_q8_ref); cudaFree(d_q8_fus);
    }

    // 4) Peer-Wait + Add + RMSNorm(f32->bf16) + FWHT128/Q8_1 (T=4, L=768)
    {
        const int T = 4, L = 768;
        const float eps = 1e-6f;
        std::vector<float> h_a((size_t)T * L), h_p((size_t)T * L);
        std::vector<uint16_t> h_nw((size_t)L);
        for (float& v : h_a) v = dist(rng);
        for (float& v : h_p) v = dist(rng);
        for (uint16_t& w : h_nw) w = f32_to_bf16_u16(0.5f + 0.5f * dist(rng));
        float *d_a = nullptr, *d_p = nullptr, *d_sum = nullptr;
        uint16_t *d_nw = nullptr, *d_o_ref = nullptr, *d_o_fus = nullptr;
        NcBlockQ8_1_G64 *d_q8_ref = nullptr, *d_q8_fus = nullptr;
        const size_t n_q8 = (size_t)T * (L / 64);
        cudaMalloc(&d_a, h_a.size() * 4); cudaMalloc(&d_p, h_p.size() * 4); cudaMalloc(&d_sum, h_a.size() * 4);
        cudaMalloc(&d_nw, h_nw.size() * 2); cudaMalloc(&d_o_ref, (size_t)T * L * 2); cudaMalloc(&d_o_fus, (size_t)T * L * 2);
        cudaMalloc(&d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64)); cudaMalloc(&d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_p, h_p.data(), h_p.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_sum, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice);

        nc_add_f32(d_sum, d_p, (int64_t)T * L, 0);
        nc_rmsnorm_f32_to_bf16(d_sum, (const __nv_bfloat16*)d_nw, (__nv_bfloat16*)d_o_ref, T, L, eps, 0);
        nc_fwht128_quant_q8_1_bf16_gpu((const __nv_bfloat16*)d_o_ref, d_q8_ref, T, L, 0, true);
        nc_strata_wait_add_rmsnorm_q8_gpu(nullptr, 0u, d_a, d_p, (const __nv_bfloat16*)d_nw,
                                          (__nv_bfloat16*)d_o_fus, d_q8_fus, true, T, L, eps, 0);
        cudaDeviceSynchronize();
        std::vector<uint16_t> o_ref((size_t)T * L), o_fus((size_t)T * L);
        std::vector<NcBlockQ8_1_G64> q_ref(n_q8), q_fus(n_q8);
        cudaMemcpy(o_ref.data(), d_o_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_fus.data(), d_o_fus, o_fus.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(q_ref.data(), d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        cudaMemcpy(q_fus.data(), d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bf_diff = 0;
        for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_fus[i]) ++bf_diff;
        int mq = 0; float md = 0.0f, ms = 0.0f;
        cmp_q8(q_ref, q_fus, mq, md, ms);
        const bool pass = (cudaGetLastError() == cudaSuccess) && bf_diff == 0 && mq == 0 && md < 1e-6f && ms < 1e-5f;
        std::printf("[%s] .strata fused wait_add_rmsnorm_q8 (L=768): bf_diff=%d max_q_diff=%d d_rel=%.2e s_err=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", bf_diff, mq, md, ms);
        ok &= pass;

        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t* d_flag = nullptr;
        uint32_t* d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to, (void*)h_to, 0);
        *h_flag = 1;
        *h_to = 2;
        std::vector<float> h_nan(h_p.size(), std::numeric_limits<float>::quiet_NaN());
        cudaMemcpy(d_p, h_nan.data(), h_nan.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sum, d_a, h_a.size() * sizeof(float), cudaMemcpyDeviceToDevice);
        nc_rmsnorm_f32_to_bf16(d_sum, (const __nv_bfloat16*)d_nw, (__nv_bfloat16*)d_o_ref, T, L, eps, 0);
        nc_fwht128_quant_q8_1_bf16_gpu((const __nv_bfloat16*)d_o_ref, d_q8_ref, T, L, 0, true);
        nc_strata_wait_add_rmsnorm_q8_gpu(d_flag, 1u, d_a, d_p, (const __nv_bfloat16*)d_nw,
                                          (__nv_bfloat16*)d_o_fus, d_q8_fus, true, T, L, eps, 0,
                                          nullptr, 5000000000ULL, d_to);
        cudaDeviceSynchronize();
        cudaMemcpy(o_ref.data(), d_o_ref, o_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(q_ref.data(), d_q8_ref, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        cudaMemcpy(o_fus.data(), d_o_fus, o_fus.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(q_fus.data(), d_q8_fus, n_q8 * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int guard_bf_diff = 0;
        for (size_t i = 0; i < o_ref.size(); ++i) if (o_ref[i] != o_fus[i]) ++guard_bf_diff;
        int guard_mq = 0;
        float guard_md = 0.0f, guard_ms = 0.0f;
        cmp_q8(q_ref, q_fus, guard_mq, guard_md, guard_ms);
        const bool guard_pass = (*h_to == 2u) && guard_bf_diff == 0 && guard_mq == 0 &&
                                guard_md < 1e-6f && guard_ms < 1e-5f && cudaGetLastError() == cudaSuccess;
        std::printf("[PASS/CHECK] .strata fused wait status guard: bf_diff=%d max_q_diff=%d status=%u\n",
                    guard_bf_diff, guard_mq, (unsigned)*h_to);
        ok &= guard_pass;
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaFree(d_a); cudaFree(d_p); cudaFree(d_sum); cudaFree(d_nw);
        cudaFree(d_o_ref); cudaFree(d_o_fus); cudaFree(d_q8_ref); cudaFree(d_q8_fus);
    }
    return ok;
}

// The image disk cache: LRU by use under a size cap, damaged entries removed, age limit, other projectors' folders.
static bool test_image_disk_cache() {
    namespace fs = std::filesystem;
    bool ok = true;
    const fs::path root = fs::temp_directory_path() / ("nc_imgcache_test_" + std::to_string(nc_own_pid()));
    std::error_code ec;
    fs::remove_all(root, ec);
    const int dim = 4, toks = 1000;
    auto pic = [&](uint16_t seed) {
        std::vector<uint16_t> v((size_t)dim * toks);
        for (size_t i = 0; i < v.size(); ++i) v[i] = (uint16_t)(seed * 31 + i);
        return v;
    };
    const size_t entry = sizeof(NcImageDiskCache::Header) + (size_t)dim * toks * 2;
    {
        NcImageDiskCache d;
        d.open(root.string(), 0x1111, 2 * entry + 16, 30, dim);
        ok &= d.on();
#ifndef _WIN32
        ok &= (fs::status(d.dir).permissions() & fs::perms::all) == fs::perms::owner_all;   // POSIX dir bits; Windows maps ACLs, not these
#endif
        d.put(1, pic(1), toks);
        d.put(2, pic(2), toks);
        std::vector<uint16_t> got;
        int t = 0;
        ok &= d.get(1, got, t) && t == toks && got == pic(1);   // 1 is now the most recently used
        d.put(3, pic(3), toks);                                    // over the cap: 2 goes
        ok &= d.index.size() == 2 && d.index.count(1) && d.index.count(3) && !d.index.count(2) && d.evictions == 1;
        ok &= !d.get(2, got, t);
        d.put(4, pic(4), toks + 1);                                // wrong size for its token count: refused
        ok &= !d.index.count(4);
    }
    {
        NcImageDiskCache d;                                        // a restart reads the folder back
        d.open(root.string(), 0x1111, 2 * entry + 16, 30, dim);
        std::vector<uint16_t> got;
        int t = 0;
        ok &= d.index.size() == 2 && d.get(3, got, t) && got == pic(3);
        std::fstream f(d.file_of(3), std::ios::in | std::ios::out | std::ios::binary);  // damage 3's data
        f.seekp((std::streamoff)sizeof(NcImageDiskCache::Header) + 10);
        f.put('x').put('y');
        f.close();
        ok &= !d.get(3, got, t) && !fs::exists(d.file_of(3)) && !d.index.count(3);
        fs::last_write_time(d.file_of(1), fs::file_time_type::clock::now() - std::chrono::hours(24 * 40), ec);
    }
    {
        NcImageDiskCache d;                                        // 1 is unused for 40 days: removed at start
        d.open(root.string(), 0x1111, 2 * entry + 16, 30, dim);
        ok &= d.index.empty();
        d.put(5, pic(5), toks);
    }
    {
        const fs::path unrelated = root / NcImageDiskCache::hex16(0xdeadbeef01234567ull);
        fs::create_directories(unrelated, ec);
        NcImageDiskCache d;                                        // another projector: the old marked folder goes, unrelated stays
        const std::string line = d.open(root.string(), 0x2222, 2 * entry + 16, 30, dim);
        ok &= d.index.empty() && !fs::exists(root / NcImageDiskCache::hex16(0x1111)) &&
              fs::exists(unrelated) &&
              line.find("1 folder(s) of another projector") != std::string::npos;
    }
    fs::remove_all(root, ec);
    std::printf("[%s] Image disk cache (LRU cap, checksum, age, projector identity): %s\n", ok ? "PASS/CHECK" : "FAIL",
                ok ? "OK" : "BAD");
    return ok;
}

static bool test_serve_hold_bounds() {
    bool ok = true;
    int hn = -1, hid = -1;
    ok &= nc_parse_serve_hold("49152:35", hn, hid) && hn == 49152 && hid == 35;
    ok &= nc_parse_serve_hold("1:0", hn, hid) && hn == 1 && hid == 0;
    hn = 7; hid = 9;
    ok &= !nc_parse_serve_hold("0:35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("-5:35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:-1", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold(":35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:abc", hn, hid) && hn == 7 && hid == 9;

    // Draft cap near hold / max_new: guarantees gen_cnt + k + 1 <= cap and cur_pos == prompt + cap - 1.
    ok &= (nc_serve_max_drafts(10, 10) == 0);
    ok &= (nc_serve_max_drafts(9, 10) == 0);   // 1 token left -> plain 1-token step, no draft
    ok &= (nc_serve_max_drafts(8, 10) == 1);   // 2 tokens left -> at most 1 draft (+ 1 bonus = 2)
    ok &= (nc_serve_max_drafts(7, 10) == 2);
    ok &= (nc_serve_max_drafts(4, 10) == 5);
    ok &= (nc_serve_max_drafts(0, 100) == 5);

    // Simulate hold lifecycle with SlotHold: stops at hold_n unless hold_id (35 = [/THINK]) is emitted first.
    auto h = strata::core::slot_hold_from(5, 35, true);
    ok &= (strata::core::slot_cap(64, h) == 5);
    ok &= !strata::core::slot_hold_reached(h, 4, 64);
    ok &= strata::core::slot_hold_reached(h, 5, 64);
    strata::core::slot_hold_emitted(h, 35);
    ok &= !h.on && (strata::core::slot_cap(64, h) == 64);
    ok &= !strata::core::slot_hold_reached(h, 5, 64);

    std::printf("[%s] Serve GEN hold=N:ID parse and draft cap: %s\n", ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "BAD");
    return ok;
}

static bool test_kcopy_mapped_ring_coherence() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.canMapHostMemory) {
        std::printf("[SKIP] k_copy_bytes_sm mapped host coherence (canMapHostMemory=0)\n");
        return true;
    }
    constexpr size_t N = 2560; // sizeof(StrataGroupPacket)
    uint8_t* h_in = nullptr;
    uint8_t* h_out = nullptr;
    uint8_t* dm_in = nullptr;
    uint8_t* dm_out = nullptr;
    uint8_t* d_mid = nullptr;
    cudaHostAlloc((void**)&h_in,  N, cudaHostAllocMapped);
    cudaHostAlloc((void**)&h_out, N, cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&dm_in,  h_in,  0);
    cudaHostGetDevicePointer((void**)&dm_out, h_out, 0);
    cudaMalloc((void**)&d_mid, N);
    cudaStream_t s = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);

    bool ok = true;
    for (int iter = 0; iter < 128 && ok; ++iter) {
        const uint8_t pat = static_cast<uint8_t>((iter * 37 + 13) & 0xFF);
        for (size_t i = 0; i < N; ++i) h_in[i] = static_cast<uint8_t>((pat + i) & 0xFF);
        nc_copy_bytes_sm(d_mid,  dm_in, N, s); // H2D from reused mapped host address
        nc_copy_bytes_sm(dm_out, d_mid, N, s); // D2H to reused mapped host address
        cudaStreamSynchronize(s);
        for (size_t i = 0; i < N; ++i) {
            if (h_out[i] != static_cast<uint8_t>((pat + i) & 0xFF)) { ok = false; break; }
        }
    }
    std::printf("[%s] k_copy_bytes_sm mapped H2D/D2H 128-iter reuse coherence: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    cudaStreamDestroy(s);
    cudaFree(d_mid);
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
    return ok;
}

static bool test_bf16_gemv_r2_and_ksplit_parity() {
    struct Shape { int N; int K; };
    const Shape shapes[] = {
        {128, 3072},  // ksplit WPR=8 (DSA weights_proj)
        {256, 3072},  // ksplit WPR=4 (DSA wk/wv)
        {512, 3072},  // ksplit WPR=4 (MoE gate)
        {768, 3072},  // ksplit WPR=4 (MoE down_proj)
        {3072, 768},  // r2 (MoE up_proj)
    };
    std::mt19937 rng(77412);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    bool ok = true;
    double worst_rel = 0.0;

    for (const auto& sh : shapes) {
        const int N = sh.N, K = sh.K;
        const int maxM = 6;
        std::vector<uint16_t> hA((size_t)maxM * K), hW((size_t)N * K);
        for (auto& v : hA) v = f32_to_bf16(dist(rng));
        for (auto& v : hW) v = f32_to_bf16(dist(rng));

        __nv_bfloat16 *dA = nullptr, *dW = nullptr, *dC_bf16 = nullptr;
        float* dC_f32 = nullptr;
        cudaMalloc(&dA, hA.size() * 2);
        cudaMalloc(&dW, hW.size() * 2);
        cudaMalloc(&dC_bf16, (size_t)maxM * N * 2);
        cudaMalloc(&dC_f32, (size_t)maxM * N * 4);
        cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);

        for (int M : {1, 2, 3, 4, 5, 6}) {
            nc_bf16_linear(nullptr, dA, dW, dC_bf16, M, N, K, nullptr);
            nc_bf16_linear_f32(nullptr, dA, dW, dC_f32, M, N, K, nullptr);
            cudaDeviceSynchronize();

            std::vector<uint16_t> out_bf16((size_t)M * N);
            std::vector<float>    out_f32((size_t)M * N);
            cudaMemcpy(out_bf16.data(), dC_bf16, out_bf16.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(out_f32.data(),  dC_f32,  out_f32.size()  * 4, cudaMemcpyDeviceToHost);

            // Spot-check 16 rows across each M against exact FP64 CPU reference
            double max_err_f32 = 0.0, norm_ref = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int r = 0; r < N; r += std::max(1, N / 16)) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += (double)bf16_to_f32(hA[(size_t)m * K + k]) * (double)bf16_to_f32(hW[(size_t)r * K + k]);
                    }
                    const float got_f = out_f32[(size_t)m * N + r];
                    const float got_b = bf16_to_f32(out_bf16[(size_t)m * N + r]);
                    const float ref_b = bf16_to_f32(f32_to_bf16((float)ref));
                    max_err_f32 = std::max(max_err_f32, std::abs((double)got_f - ref));
                    norm_ref = std::max(norm_ref, std::abs(ref));
                    if (std::abs(got_b - ref_b) > 0.02f * std::max(1.0f, std::abs(ref_b))) {
                        std::printf("[FAIL] bf16_gemv M=%d N=%d K=%d r=%d bf16=%f ref=%f\n", M, N, K, r, got_b, ref_b);
                        ok = false;
                    }
                }
            }
            const double rel = max_err_f32 / (norm_ref + 1e-6);
            worst_rel = std::max(worst_rel, rel);
            if (rel > 1e-4) {
                std::printf("[FAIL] bf16_gemv_f32 M=%d N=%d K=%d rel=%.2e\n", M, N, K, rel);
                ok = false;
            }
        }
        cudaFree(dA); cudaFree(dW); cudaFree(dC_bf16); cudaFree(dC_f32);
    }
    std::printf("[%s] bf16_gemv r2 + ksplit exact parity (M=1..6, 5 shapes): worst_rel=%.2e\n",
                ok ? "PASS/CHECK" : "FAIL", worst_rel);
    return ok;
}

static bool test_decode_row_invariance() {
    bool ok = true;
    size_t gemv_diff_bits = 0;
    size_t mqa_diff_bits = 0;

    // 1. BF16 GEMV row-invariance across M=1 vs M=2,4,6,8 for every launch_bf16_gemv_small dispatch bucket
    struct Shape { int N; int K; const char* tag; };
    const Shape shapes[] = {
        {128,  3072, "ksplit8"},
        {512,  3072, "ksplit4"},
        {3072, 768,  "m1_r2_vs_m"},
        {4096, 3072, "m1_vs_m"},
    };
    std::mt19937 rng(64337);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (const auto& sh : shapes) {
        const int N = sh.N, K = sh.K, maxM = 8;
        std::vector<uint16_t> hA((size_t)maxM * K), hW((size_t)N * K);
        for (auto& v : hA) v = f32_to_bf16(dist(rng));
        for (auto& v : hW) v = f32_to_bf16(dist(rng));

        __nv_bfloat16 *dA = nullptr, *dW = nullptr, *dCb = nullptr;
        float* dCf = nullptr;
        cudaMalloc(&dA, hA.size() * 2);
        cudaMalloc(&dW, hW.size() * 2);
        cudaMalloc(&dCb, (size_t)maxM * N * 2);
        cudaMalloc(&dCf, (size_t)maxM * N * 4);
        cudaMemcpy(dA, hA.data(), hA.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);

        std::vector<uint16_t> ref_bf16((size_t)maxM * N);
        std::vector<float>    ref_f32((size_t)maxM * N);
        for (int m = 0; m < maxM; ++m) {
            nc_bf16_linear(nullptr, dA + (size_t)m * K, dW, dCb, 1, N, K, nullptr);
            nc_bf16_linear_f32(nullptr, dA + (size_t)m * K, dW, dCf, 1, N, K, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(ref_bf16.data() + (size_t)m * N, dCb, (size_t)N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ref_f32.data() + (size_t)m * N,  dCf, (size_t)N * 4, cudaMemcpyDeviceToHost);
        }

        for (int M : {2, 4, 6, 8}) {
            std::vector<uint16_t> got_bf16((size_t)M * N);
            std::vector<float>    got_f32((size_t)M * N);
            nc_bf16_linear(nullptr, dA, dW, dCb, M, N, K, nullptr);
            nc_bf16_linear_f32(nullptr, dA, dW, dCf, M, N, K, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(got_bf16.data(), dCb, got_bf16.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_f32.data(),  dCf, got_f32.size() * 4,  cudaMemcpyDeviceToHost);
            size_t db = 0, df = 0;
            for (size_t i = 0; i < (size_t)M * N; ++i) {
                db += (got_bf16[i] != ref_bf16[i]);
                df += (std::memcmp(&got_f32[i], &ref_f32[i], 4) != 0);
            }
            if (db || df) {
                std::printf("[FAIL] bf16_gemv row-invariance (%s M=%d N=%d K=%d): bf16_diff=%zu f32_diff=%zu\n",
                            sh.tag, M, N, K, db, df);
                ok = false;
            }
            gemv_diff_bits += db + df;
        }
        cudaFree(dA); cudaFree(dW); cudaFree(dCb); cudaFree(dCf);
    }

    // 2. MQA attention row-invariance across T=1 vs T=4,8 (dense across kv=128 boundary + sparse topk=2048, BF16 & Q8_0)
    const int H = 16, D = 256, maxT = 8, kv_total = 2600, topk = 2048;
    std::vector<uint16_t> hq((size_t)maxT * H * D), hk((size_t)kv_total * D), hv((size_t)kv_total * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hk) v = f32_to_bf16(dist(rng));
    for (auto& v : hv) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dk_in = nullptr, *dv_in = nullptr, *dout = nullptr;
    void *dk_bf = nullptr, *dv_bf = nullptr, *dk_q8 = nullptr, *dv_q8 = nullptr;
    float *dso = nullptr, *dsml = nullptr;
    int32_t* dsp = nullptr;
    cudaMalloc(&dq, hq.size() * 2);
    cudaMalloc(&dk_in, hk.size() * 2);
    cudaMalloc(&dv_in, hv.size() * 2);
    cudaMalloc(&dout, hq.size() * 2);
    cudaMalloc(&dk_bf, (size_t)kv_total * nc_kv_row_bytes(D, NcKvType::BF16));
    cudaMalloc(&dv_bf, (size_t)kv_total * nc_kv_row_bytes(D, NcKvType::BF16));
    cudaMalloc(&dk_q8, (size_t)kv_total * nc_kv_row_bytes(D, NcKvType::Q8_0));
    cudaMalloc(&dv_q8, (size_t)kv_total * nc_kv_row_bytes(D, NcKvType::Q8_0));
    cudaMalloc(&dso,  (size_t)maxT * H * 32 * D * sizeof(float));
    cudaMalloc(&dsml, (size_t)maxT * H * 32 * 2 * sizeof(float));
    cudaMalloc(&dsp,  (size_t)maxT * topk * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk_in, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv_in, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    nc_kv_cache_append(dk_in, dv_in, dk_bf, dv_bf, 0, kv_total, D, nullptr, NcKvType::BF16);
    nc_kv_cache_append(dk_in, dv_in, dk_q8, dv_q8, 0, kv_total, D, nullptr, NcKvType::Q8_0);

    std::vector<int32_t> hsp((size_t)maxT * topk);
    for (int t = 0; t < maxT; ++t) {
        for (int i = 0; i < topk; ++i) hsp[(size_t)t * topk + i] = i + t;
    }
    cudaMemcpy(dsp, hsp.data(), hsp.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    struct MqaCase { int pos_start; bool sparse; NcKvType kv; const char* tag; };
    const MqaCase mcases[] = {
        {125,  false, NcKvType::BF16, "dense-125-bf16"},
        {125,  false, NcKvType::Q8_0, "dense-125-q8"},
        {2500, true,  NcKvType::BF16, "sparse-2500-bf16"},
        {2500, true,  NcKvType::Q8_0, "sparse-2500-q8"},
    };
    for (const auto& mc : mcases) {
        const void* kc = (mc.kv == NcKvType::BF16) ? dk_bf : dk_q8;
        const void* vc = (mc.kv == NcKvType::BF16) ? dv_bf : dv_q8;
        std::vector<uint16_t> ref((size_t)maxT * H * D);
        for (int t = 0; t < maxT; ++t) {
            const int32_t* sp1 = mc.sparse ? (dsp + (size_t)t * topk) : nullptr;
            nc_mqa_attention(dq + (size_t)t * H * D, kc, vc, sp1, topk, dout, dso, dsml,
                             mc.pos_start + t, 1, H, D, nullptr, nullptr, mc.kv, true);
            cudaDeviceSynchronize();
            cudaMemcpy(ref.data() + (size_t)t * H * D, dout, (size_t)H * D * 2, cudaMemcpyDeviceToHost);
        }
        for (int T : {4, 8}) {
            std::vector<uint16_t> got((size_t)T * H * D);
            nc_mqa_attention(dq, kc, vc, mc.sparse ? dsp : nullptr, topk, dout, dso, dsml,
                             mc.pos_start, T, H, D, nullptr, nullptr, mc.kv, true);
            cudaDeviceSynchronize();
            cudaMemcpy(got.data(), dout, got.size() * 2, cudaMemcpyDeviceToHost);
            size_t dm = 0;
            for (size_t i = 0; i < got.size(); ++i) dm += (got[i] != ref[i]);
            if (dm) {
                std::printf("[FAIL] mqa row-invariance (%s T=%d): diff=%zu\n", mc.tag, T, dm);
                ok = false;
            }
            mqa_diff_bits += dm;
        }
    }
    const bool cuda_ok = (cudaGetLastError() == cudaSuccess);
    cudaFree(dq); cudaFree(dk_in); cudaFree(dv_in); cudaFree(dout);
    cudaFree(dk_bf); cudaFree(dv_bf); cudaFree(dk_q8); cudaFree(dv_q8);
    cudaFree(dso); cudaFree(dsml); cudaFree(dsp);
    ok &= cuda_ok;
    std::printf("[%s] Decode row-invariance (BF16 GEMV + MQA T<=8 vs T=1): gemv_diff=%zu mqa_diff=%zu\n",
                ok ? "PASS/CHECK" : "FAIL", gemv_diff_bits, mqa_diff_bits);
    return ok;
}

static bool test_strata_direct_d2h_and_pkt_copy() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.canMapHostMemory) {
        std::printf("[SKIP] strata direct D2H + no-fence H2D kcopy (canMapHostMemory=0)\n");
        return true;
    }
    constexpr int MAX_G = 64, T = 4, L = 768;
    struct Pkt { NcStrataMoeGroup g[MAX_G]; int32_t t[MAX_G]; float w[MAX_G]; };
    Pkt *h_pkt = nullptr, *dm_pkt = nullptr, *d_pkt = nullptr;
    cudaHostAlloc((void**)&h_pkt, sizeof(Pkt), cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&dm_pkt, h_pkt, 0);
    cudaMalloc((void**)&d_pkt, sizeof(Pkt));

    __nv_bfloat16 *d_lat = nullptr, *h_latb = nullptr, *dm_latb = nullptr;
    float *d_latf = nullptr, *d_accum = nullptr, *h_latf = nullptr, *dm_latf = nullptr;
    NcBlockQ8_1_G64* d_q8 = nullptr;
    cudaMalloc(&d_lat, (size_t)T * L * 2);
    cudaMalloc(&d_latf, (size_t)T * L * 4);
    cudaMalloc(&d_accum, (size_t)T * L * 4);
    cudaMalloc(&d_q8, (size_t)T * (L / 64) * sizeof(NcBlockQ8_1_G64));
    cudaHostAlloc((void**)&h_latf, (size_t)T * L * 4, cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&dm_latf, h_latf, 0);
    cudaHostAlloc((void**)&h_latb, (size_t)T * L * 2, cudaHostAllocMapped);
    cudaHostGetDevicePointer((void**)&dm_latb, h_latb, 0);

    cudaStream_t s = nullptr;
    cudaEvent_t ev = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);

    bool ok = true;
    Pkt chk{};
    std::vector<uint16_t> h_bf16((size_t)T * L);
    for (int iter = 0; iter < 64 && ok; ++iter) {
        const int ng = 1 + (iter % 15);
        const int nt = 1 + ((iter * 3) % 24);
        for (int i = 0; i < ng; ++i) {
            h_pkt->g[i] = NcStrataMoeGroup{
                reinterpret_cast<const uint8_t*>((uintptr_t)(0x10000 + iter * 64 + i * 16)),
                reinterpret_cast<const uint8_t*>((uintptr_t)(0x90000 + iter * 64 + i * 16)),
                i * 2, 1 + (i & 3), (uint8_t)(7 + (i & 1)), 9, 0};
        }
        for (int i = 0; i < nt; ++i) {
            h_pkt->t[i] = (iter + i) & 3;
            h_pkt->w[i] = 0.05f * (float)(1 + ((iter + i) & 7));
        }
        nc_copy_bytes_sm(d_pkt, dm_pkt, sizeof(Pkt), s, false);
        cudaMemcpyAsync(&chk, d_pkt, sizeof(Pkt), cudaMemcpyDeviceToHost, s);

        for (int i = 0; i < T * L; ++i) h_bf16[i] = f32_to_bf16((float)((iter + i) % 19 - 9) * 0.125f);
        cudaMemcpyAsync(d_lat, h_bf16.data(), h_bf16.size() * 2, cudaMemcpyHostToDevice, s);
        if ((iter & 1) == 0) {
            nc_strata_bf16_to_f32_and_fwht128_q8_gpu(d_lat, d_latf, d_q8, T, L, s, true, d_accum, dm_latf, nullptr);
        } else {
            nc_strata_bf16_to_f32_and_fwht128_q8_gpu(d_lat, d_latf, d_q8, T, L, s, true, d_accum, nullptr, dm_latb);
        }
        cudaEventRecord(ev, s);
        cudaEventSynchronize(ev);

        for (int i = 0; i < ng; ++i) {
            if (std::memcmp(&chk.g[i], &h_pkt->g[i], sizeof(NcStrataMoeGroup)) != 0) { ok = false; break; }
        }
        for (int i = 0; i < nt && ok; ++i) {
            if (chk.t[i] != h_pkt->t[i] || chk.w[i] != h_pkt->w[i]) { ok = false; break; }
        }
        if ((iter & 1) == 0) {
            for (int i = 0; i < T * L && ok; ++i) {
                if (h_latf[i] != bf16_to_f32(h_bf16[i])) { ok = false; break; }
            }
        } else {
            const uint16_t* got_b = reinterpret_cast<const uint16_t*>(h_latb);
            for (int i = 0; i < T * L && ok; ++i) {
                if (got_b[i] != h_bf16[i]) { ok = false; break; }
            }
        }
    }
    std::printf("[%s] strata direct D2H (f32+bf16) + H2D no-fence kcopy 64-iter reuse: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    cudaEventDestroy(ev); cudaStreamDestroy(s);
    cudaFree(d_pkt); cudaFreeHost(h_pkt);
    cudaFree(d_lat); cudaFree(d_latf); cudaFree(d_accum); cudaFree(d_q8);
    cudaFreeHost(h_latf); cudaFreeHost(h_latb);
    return ok;
}

static bool test_mxfp4_w1_unaligned_warp_divergence() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=97.
    // With I=97, blockIdx.x=6 gives rows 96-111; only row 96 (sub_wid=0) is valid.
    // In warp 0 (threads 0-31), sub_wid=0 is valid (threads 0-7) while sub_wid=1,2,3
    // are invalid (threads 8-31). Without the fix, threads 8-31 return early before
    // the full-mask shuffle, causing undefined behavior on CUDA. With the fix, all
    // threads reach the shuffle.
    std::mt19937 rng(888101);
    const int L = 64, I = 97, T = 2;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {1, 0};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };

    // CPU reference for grouped path
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped warp-divergence (inter_dim=%d): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_mxfp4_avx512_parity() {
    if (!nc_cpu_has_avx512()) {
        std::printf("[PASS/CHECK] MXFP4 AVX-512 parity skipped (CPU ISA=%s)\n", active_mxfp4_cpu_isa());
        return true;
    }
    const int L = 256, I = 128, M = 6;
    const int nbL = L / 32, nbI = I / 32;
    std::mt19937 rng(512);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(122, 129);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<uint8_t> w1_p((size_t)I * (L / 2)), w1_s((size_t)I * nbL);
    std::vector<uint8_t> w2_p((size_t)L * (I / 2)), w2_s((size_t)L * nbI);
    for (auto& b : w1_p) b = (uint8_t)byte_dist(rng);
    for (auto& b : w2_p) b = (uint8_t)byte_dist(rng);
    for (size_t i = 0; i < w1_s.size(); ++i) w1_s[i] = (i % 11 == 0) ? 0u : (uint8_t)exp_dist(rng);
    for (size_t i = 0; i < w2_s.size(); ++i) w2_s[i] = (i % 13 == 0) ? 0u : (uint8_t)exp_dist(rng);

    std::vector<float> lat((size_t)M * L);
    for (float& v : lat) v = nd(rng);

    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    auto ref_dot = [&](const uint8_t* pr, const uint8_t* sr, const float* x, int K) -> float {
        double acc = 0.0;
        for (int b = 0; b < K / 32; ++b) {
            if (sr[b] == 0 || sr[b] == 255) continue;
            float sc = nc_dq::e8m0_to_f32(sr[b]);
            double ba = 0.0;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = pr[b * 16 + j];
                ba += (double)kLut[byte & 0x0F] * x[b * 32 + 2 * j]
                    + (double)kLut[byte >> 4]   * x[b * 32 + 2 * j + 1];
            }
            acc += ba * (double)sc;
        }
        return (float)acc;
    };

    double max_err = 0.0;
    for (int r = 0; r < 8; ++r) {
        float got = mxfp4_dot_f32_avx2(w1_p.data() + (size_t)r * (L / 2),
                                       w1_s.data() + (size_t)r * nbL, lat.data(), L);
        float ref = ref_dot(w1_p.data() + (size_t)r * (L / 2), w1_s.data() + (size_t)r * nbL, lat.data(), L);
        max_err = std::max(max_err, (double)std::abs(got - ref));
    }

    CpuMxfp4Pool pool(2);
    std::vector<float> out_single((size_t)M * L, 0.0f), out_multi((size_t)M * L, 0.0f);
    for (int m = 0; m < M; ++m) {
        CpuExpertGroup g{};
        g.fmt = ExpertFmt::MXFP4;
        g.w1_packed = w1_p.data(); g.w1_scale = w1_s.data();
        g.w2_packed = w2_p.data(); g.w2_scale = w2_s.data();
        g.count = 1; g.token_idx[0] = m; g.weight[0] = 0.75f;
        pool.run_groups(&g, 1, lat.data(), out_single.data(), M, L, I, 16.0f);
    }
    CpuExpertGroup gm{};
    gm.fmt = ExpertFmt::MXFP4;
    gm.w1_packed = w1_p.data(); gm.w1_scale = w1_s.data();
    gm.w2_packed = w2_p.data(); gm.w2_scale = w2_s.data();
    gm.count = M;
    for (int m = 0; m < M; ++m) { gm.token_idx[m] = m; gm.weight[m] = 0.75f; }
    pool.run_groups(&gm, 1, lat.data(), out_multi.data(), M, L, I, 16.0f);

    double max_sm = 0.0;
    for (size_t i = 0; i < out_single.size(); ++i) {
        max_sm = std::max(max_sm, (double)std::abs(out_single[i] - out_multi[i]));
    }
    bool pass = (max_err < 1e-3 && max_sm < 1e-3);
    std::printf("[%s] MXFP4 AVX-512 parity (ISA=%s, L=%d, I=%d, M=%d): dot_err=%.3e 4row_vs_mtok=%.3e\n",
                pass ? "PASS/CHECK" : "FAIL", active_mxfp4_cpu_isa(), L, I, M, max_err, max_sm);
    return pass;
}

static bool test_random_default_seed() {
    std::vector<uint64_t> seeds(64);
    for (uint64_t& s : seeds) s = nc_random_seed();
    std::sort(seeds.begin(), seeds.end());
    const size_t uniq = (size_t)(std::unique(seeds.begin(), seeds.end()) - seeds.begin());
    bool ok = (uniq == seeds.size());
    std::printf("[%s] Random default seed per serve/HTTP request (64 consecutive draws): unique=%zu/%zu\n",
                ok ? "PASS/CHECK" : "FAIL", uniq, seeds.size());
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = true;
    ok &= test_auto_cpu_threads();
    ok &= test_mxfp4_avx512_parity();
    ok &= test_kquant_cpu_avx512_parity();
    ok &= test_kquant_cpu_avx2_iq_parity();
    ok &= test_f32_to_bf16_cpu();
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_gdp_warp_fast_paths();
    ok &= test_gdp_wy_prefill_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_fp8_block32_linear();
    ok &= test_fp8_f32_scale_validation();
    ok &= test_gpu_e8m0_255_scale();
    ok &= test_prefill_bf16_f16_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_kquant_cuda_and_cpu_parity();
    ok &= test_kquant_grouped_tc_large();
    ok &= test_fused_q8_epilogues();
    ok &= test_mqa16_and_256k_dsa_topk();
    ok &= test_mqa_tiled_tc_parity();
#if !defined(STRATA_USE_HIP)
    ok &= test_peer_direct_signal_mxfp4();
#else
    std::printf("[SKIP] Peer Direct signaling test: not ported to HIP yet\n");
#endif
    ok &= test_q8_1_subnormal_zero();
    ok &= test_mxfp4_w1_grouped_non_mult16();
    ok &= test_mxfp4_w1_unaligned_warp_divergence();
    ok &= test_router_topk_nonfinite_logits();
    ok &= test_prefix_kv_invalidation();
    ok &= test_elastic_vmm();
    ok &= test_eprof_peer_interleave_placement();
    ok &= test_gpu_sampling();
    ok &= test_gpu_topk_histogram_filter();
    ok &= test_sampling_dist_topk_heap();
    ok &= test_gumbel_top_draw_clamp();
    ok &= test_mxfp4_tc_grouped_parity();
    ok &= test_moe_combine_determinism();
    ok &= test_mmproj_gguf();
    ok &= test_gguf_handle_lifetime();
    ok &= test_dsa_indexer_tc_parity();
    ok &= test_dsa_topk_verify_rows();
    ok &= test_dsa_topk_determinism();
    ok &= test_dense_bf16_prefill_cache();
    ok &= test_dsa_kv_quant_parity();
    ok &= test_dsa_kv_q5_0();
#ifdef NC_SAMPLING_AVX2
    ok &= test_sampling_scans_avx2();
#endif
    ok &= test_mtp_spec_sampling_single_step();
    ok &= test_mtp_spec_sampling_chain();
    ok &= test_gpu_filtered_spec_sampling();
    ok &= test_tekken_consecutive_turns();
    ok &= test_tekken_available_tools_placement();
    ok &= test_http_json_escape_utf8();
    ok &= test_tools_json_v15();
    ok &= test_peer_link_decision();
    ok &= test_max_verify_drafts();
    ok &= test_rollback_copy();
    ok &= test_prefix_split_pos();
    ok &= test_decode_serve_path();
    ok &= test_strata_v3_kernels();
    ok &= test_strata_fused_q8_epilogues();
    ok &= test_serve_hold_bounds();
    ok &= test_image_disk_cache();
    ok &= test_kcopy_mapped_ring_coherence();
    ok &= test_bf16_gemv_r2_and_ksplit_parity();
    ok &= test_decode_row_invariance();
    ok &= test_strata_direct_d2h_and_pkt_copy();
    ok &= test_random_default_seed();
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
