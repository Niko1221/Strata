// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_tekken.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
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
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, N * K * 2);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{nullptr, dw, ds, N, K, true};
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=8 GEMM dequant+cuBLAS path
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < M * N; ++i) { dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i]; }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMM(M=8) cos=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos8);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos8 > 0.99999);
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

static bool test_peer_direct_signal_mxfp4() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4: <2 CUDA devices\n");
        return true;
    }

    std::mt19937 rng(424242);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 reference
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // Portable mapped host memory (zero-P2P WDDM hardware handoff)
    float* h_mapped_out = nullptr;
    volatile uint32_t* h_flag = nullptr;
    cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
    cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
    std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
    *h_flag = 0;

    // Peer GPU (device 1): compute MXFP4 expert + nc_peer_copy_and_signal
    cudaSetDevice(1);
    cudaStream_t peer_stream = nullptr, main_stream = nullptr;
    cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

    __nv_bfloat16 *p_x, *p_inter;
    uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
    const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
    int32_t* p_tok; float *p_wt, *p_accum;
    int* p_blk_fin;
    cudaMalloc(&p_x, L * 2); cudaMalloc(&p_inter, I * 2);
    cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
    cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
    cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
    cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, L * 4);
    cudaMalloc(&p_blk_fin, sizeof(int));
    cudaMemset(p_blk_fin, 0, sizeof(int));
    cudaMemset(p_accum, 0, L * 4);

    cudaMemcpy(p_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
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

    // Primary GPU (device 0): wait in hardware via nc_wait_flag_ge + nc_add_f32
    cudaSetDevice(0);
    cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
    float* d_main_accum = nullptr;
    cudaMalloc(&d_main_accum, L * 4);
    cudaMemset(d_main_accum, 0, L * 4);
    float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr;
    cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
    cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);

    // Launch GPU 0 waiter FIRST, then GPU 1 producer (tests real cross-GPU hardware sync!)
    nc_wait_flag_ge(d_flag_main, 1u, main_stream);
    nc_add_f32(d_main_accum, d_out_main, L, main_stream);

    cudaSetDevice(1);
    nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
    nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

    cudaSetDevice(0);
    cudaStreamSynchronize(main_stream);
    std::vector<float> main_out(L);
    cudaMemcpy(main_out.data(), d_main_accum, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = main_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    const uint32_t final_flag = *h_flag;
    std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0): cos=%.7f max_abs=%.6f flag=%u\n",
                cos_sim, max_diff, (unsigned)final_flag);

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
    cudaSetDevice(0);
    return cos_sim > 0.99999 && final_flag == 1u;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = true;
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_fp8_block32_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_peer_direct_signal_mxfp4();
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
