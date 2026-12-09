// ============================================================================
// bench_lightcone_131k_v2_1.cu
// @Taile4f666 Dual-GPU Fatbinary (sm_120 RTX 5060 Ti + sm_86 RTX 3080)
// Apples-to-Apples GPU Benchmark:
//   Dense (Scoring + GPU Warp-Ballot Top-K) vs Light-Cone v2 (CUDA Graph)
//
// Build on Windows (supports BOTH RTX 5060 Ti sm_120 AND RTX 3080 sm_86 natively!):
//   nvcc -O3 -std=c++17 ^
//     -gencode arch=compute_86,code=sm_86 ^
//     -gencode arch=compute_120,code=sm_120 ^
//     bench_lightcone_131k_v2_1.cu -o bench_lc_v2_1.exe
// ============================================================================

#include "hp_lightcone_qsa_decode_v2_1.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::kernels;

#define CHECK_CUDA(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        std::exit(1); \
    } \
} while (0)

__global__ void dense_score_kernel(const float* __restrict__ keys,
                                   const float* __restrict__ q_heads,
                                   int n_bid, int n_heads, int dim,
                                   float* __restrict__ out_scores) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < n_bid) {
        out_scores[b] = hp_exact_fp32_score(keys + size_t(b) * dim, q_heads, n_heads, dim);
    }
}

__global__ void build_all_l1_kernel(const float* __restrict__ keys, int n_bid, HpDeviceState st) {
    const int g1 = blockIdx.x;
    const int n_l1 = (n_bid + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    if (g1 < n_l1 && threadIdx.x == 0) {
        const int b0 = g1 * HpLightConeConfig::kL1Size;
        const int cnt = min(HpLightConeConfig::kL1Size, n_bid - b0);
        float* c1 = st.d_l1_center + size_t(g1) * HpLightConeConfig::kDim;
        bool group_finite = true;
        for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
            double s = 0.0;
            for (int i = 0; i < cnt; ++i) {
                const float v = keys[size_t(b0 + i) * HpLightConeConfig::kDim + d];
                if (!isfinite(v)) group_finite = false;
                s += double(v);
            }
            // Exact FP64 division by cnt (fixes tail-7-key float(1.0f/7.0f) * 7 * FLT_MAX -> +Inf overflow!)
            double mean = s / double(cnt);
            if (!isfinite(mean)) {
                group_finite = false;
                c1[d] = 0.0f;
            } else {
                if (mean > double(FLT_MAX)) mean = double(FLT_MAX);
                if (mean < -double(FLT_MAX)) mean = -double(FLT_MAX);
                c1[d] = float(mean);
                if (!isfinite(c1[d])) { group_finite = false; c1[d] = 0.0f; }
            }
        }
        double max_kn = 0.0, max_rad = 0.0;
        const double corr = __dadd_rd(1.0, -double(HpLightConeConfig::kDim) * 0x1p-52);
        for (int i = 0; i < cnt && group_finite; ++i) {
            const float* kb = keys + size_t(b0 + i) * HpLightConeConfig::kDim;
            double kn2 = 0.0, r2 = 0.0;
            for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
                const double kv = double(kb[d]);
                const double df = kv - double(c1[d]);
                kn2 = hp_add_up(kn2, hp_mul_up(kv, kv));
                r2  = hp_add_up(r2, hp_mul_up(df, df));
            }
            const double kn_i  = hp_sqrt_up(hp_div_up(kn2, corr));
            const double rad_i = hp_sqrt_up(hp_div_up(r2, corr));
            if (!isfinite(kn_i) || !isfinite(rad_i)) { group_finite = false; break; }
            max_kn  = fmax(max_kn, kn_i);
            max_rad = fmax(max_rad, rad_i);
        }
        st.d_l1_res_rad[g1]  = group_finite ? max_rad : INFINITY;
        st.d_l1_key_norm[g1] = group_finite ? max_kn  : INFINITY;
        st.d_l1_prev_ub[g1] = -1.0f;
        st.d_l1_prev_lb[g1] = -1.0f;
    }
}

static HpDeviceState alloc_state(int max_blocks, int n_heads) {
    HpDeviceState st;
    st.max_blocks = max_blocks;
    st.max_l1 = (max_blocks + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    st.max_l2 = (st.max_l1 + HpLightConeConfig::kL2Fanout - 1) / HpLightConeConfig::kL2Fanout;
    st.n_heads = n_heads;

    CHECK_CUDA(cudaMalloc(&st.d_l1_center,   size_t(st.max_l1) * HpLightConeConfig::kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_res_rad,  st.max_l1 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_key_norm, st.max_l1 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_prev_ub,  st.max_l1 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_prev_lb,  st.max_l1 * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&st.d_l2_center,   size_t(st.max_l2) * HpLightConeConfig::kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_radius,   st.max_l2 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_key_norm, st.max_l2 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_prev_ub,  st.max_l2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_prev_lb,  st.max_l2 * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&st.d_prev_q,      HpLightConeConfig::kMaxHeads * HpLightConeConfig::kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_has_prev_q,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_q_norms,     HpLightConeConfig::kMaxHeads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_dq_norms,    HpLightConeConfig::kMaxHeads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_prev_q_norms,HpLightConeConfig::kMaxHeads * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&st.d_seed_l1_ids, HpLightConeConfig::kSeedL1Groups * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_seed_scores, HpLightConeConfig::kSeedL1Groups * HpLightConeConfig::kL1Size * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_active_ids, st.max_l2 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_active_cnt, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_l0_active_ids, st.max_blocks * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_l0_active_cnt, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_use_bypass,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_tau_cutoff,  sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_ub_tmp,   st.max_l1 * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&st.d_scores,      st.max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_out_ids,     st.max_blocks * sizeof(int32_t)));
    return st;
}

static void free_state(HpDeviceState& st) {
    cudaFree(st.d_l1_center); cudaFree(st.d_l1_res_rad); cudaFree(st.d_l1_key_norm);
    cudaFree(st.d_l1_prev_ub); cudaFree(st.d_l1_prev_lb);
    cudaFree(st.d_l2_center); cudaFree(st.d_l2_radius); cudaFree(st.d_l2_key_norm);
    cudaFree(st.d_l2_prev_ub); cudaFree(st.d_l2_prev_lb);
    cudaFree(st.d_prev_q); cudaFree(st.d_has_prev_q);
    cudaFree(st.d_q_norms); cudaFree(st.d_dq_norms); cudaFree(st.d_prev_q_norms);
    cudaFree(st.d_seed_l1_ids); cudaFree(st.d_seed_scores);
    cudaFree(st.d_l2_active_ids); cudaFree(st.d_l2_active_cnt);
    cudaFree(st.d_l0_active_ids); cudaFree(st.d_l0_active_cnt);
    cudaFree(st.d_use_bypass); cudaFree(st.d_tau_cutoff); cudaFree(st.d_l1_ub_tmp);
    cudaFree(st.d_scores); cudaFree(st.d_out_ids);
}

int main(int argc, char** argv) {
    int dev = (argc > 1) ? std::atoi(argv[1]) : 0;
    CHECK_CUDA(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("Device %d: %s (sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);

    const int n_bid = 32768; // 131K tokens
    const int dim = HpLightConeConfig::kDim;
    const int n_heads = 4;
    const int width = 64;
    const int n_steps = 16;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_keys(size_t(n_bid) * dim);
    std::vector<float> center(dim);
    const int n_l1 = n_bid / HpLightConeConfig::kL1Size;
    for (int g = 0; g < n_l1; ++g) {
        float cn = 0.0f;
        for (int d = 0; d < dim; ++d) { center[d] = nd(rng); cn += center[d] * center[d]; }
        cn = 1.0f / std::sqrt(cn + 1e-8f);
        for (int d = 0; d < dim; ++d) center[d] *= cn;
        for (int b = g * HpLightConeConfig::kL1Size; b < (g + 1) * HpLightConeConfig::kL1Size; ++b)
            for (int d = 0; d < dim; ++d)
                h_keys[size_t(b) * dim + d] = center[d] + 0.015f * nd(rng);
    }

    std::vector<std::vector<float>> h_qs(n_steps, std::vector<float>(n_heads * dim));
    for (int h = 0; h < n_heads; ++h) {
        float qn = 0.0f;
        for (int d = 0; d < dim; ++d) { h_qs[0][h * dim + d] = nd(rng); qn += h_qs[0][h * dim + d] * h_qs[0][h * dim + d]; }
        qn = 1.0f / std::sqrt(qn + 1e-8f);
        for (int d = 0; d < dim; ++d) h_qs[0][h * dim + d] *= qn;
    }
    for (int t = 1; t < n_steps; ++t)
        for (int i = 0; i < n_heads * dim; ++i)
            h_qs[t][i] = h_qs[t - 1][i] + 0.005f * nd(rng);

    float *d_keys = nullptr, *d_q = nullptr;
    int32_t* d_step = nullptr;
    CHECK_CUDA(cudaMalloc(&d_keys, h_keys.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, n_heads * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_step, 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_keys, h_keys.data(), h_keys.size() * sizeof(float), cudaMemcpyHostToDevice));
    int32_t h_step[4] = { n_bid * 4 - 1, n_bid * 4, n_bid, width };
    CHECK_CUDA(cudaMemcpy(d_step, h_step, 4 * sizeof(int32_t), cudaMemcpyHostToDevice));

    HpDeviceState st = alloc_state(n_bid, n_heads);
    build_all_l1_kernel<<<st.max_l1, 1>>>(d_keys, n_bid, st);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    // Apples-to-apples Dense baseline: Dense Score + GPU Warp-Ballot Top-K (in CUDA Graph!)
    int32_t one = 1;
    CHECK_CUDA(cudaMemcpy(st.d_use_bypass, &one, sizeof(int32_t), cudaMemcpyHostToDevice));
    cudaGraph_t dense_graph;
    cudaGraphExec_t dense_exec;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    dense_score_kernel<<<(n_bid + 127) / 128, 128, 0, stream>>>(d_keys, d_q, n_bid, n_heads, dim, st.d_scores);
    hp_v2_topk_select_kernel<<<1, 256, 0, stream>>>(d_step, st);
    CHECK_CUDA(cudaStreamEndCapture(stream, &dense_graph));
    CHECK_CUDA(cudaGraphInstantiate(&dense_exec, dense_graph, nullptr, nullptr, 0));

    std::vector<std::vector<int32_t>> ref_topk(n_steps, std::vector<int32_t>(width));
    float dense_ms_tot = 0.0f;
    for (int t = 0; t < n_steps; ++t) {
        CHECK_CUDA(cudaMemcpyAsync(d_q, h_qs[t].data(), n_heads * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        CHECK_CUDA(cudaGraphLaunch(dense_exec, stream));
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        dense_ms_tot += ms;
        CHECK_CUDA(cudaMemcpy(ref_topk[t].data(), st.d_out_ids, width * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::sort(ref_topk[t].begin(), ref_topk[t].end());
    }
    const float dense_ms = dense_ms_tot / n_steps;
    std::printf("Dense QSA + GPU Top-K (131K, CUDA Graph): %.3f ms/step (1.00x)\n", dense_ms);
    CHECK_CUDA(cudaGraphExecDestroy(dense_exec));
    CHECK_CUDA(cudaGraphDestroy(dense_graph));

    // Light-Cone v2 Pareto Sweep (alpha = 1.0 Exact, alpha = 0.7 / 0.5 / 0.3 Approx)
    const float alphas[] = { 1.0f, 0.7f, 0.5f, 0.3f };
    for (float alpha : alphas) {
        st.radius_scale = alpha;
        CHECK_CUDA(cudaMemsetAsync(st.d_has_prev_q, 0, sizeof(int32_t), stream));
        std::vector<float> neg1(st.max_l1, -1.0f);
        CHECK_CUDA(cudaMemcpyAsync(st.d_l1_prev_ub, neg1.data(), st.max_l1 * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaGraph_t graph;
        cudaGraphExec_t graph_exec;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_lightcone_qsa_decode_v2(d_keys, d_q, d_step, st, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

        float hp_ms_tot = 0.0f;
        double l0_ratio_sum = 0.0;
        int exact_matches = 0;
        double recall_sum = 0.0;
        std::vector<int32_t> h_out(width);

        for (int t = 0; t < n_steps; ++t) {
            CHECK_CUDA(cudaMemcpyAsync(d_q, h_qs[t].data(), n_heads * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaEventRecord(ev0, stream));
            CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
            CHECK_CUDA(cudaEventRecord(ev1, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));

            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
            hp_ms_tot += ms;

            int32_t l0_cnt = 0;
            CHECK_CUDA(cudaMemcpy(&l0_cnt, st.d_l0_active_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_out.data(), st.d_out_ids, width * sizeof(int32_t), cudaMemcpyDeviceToHost));
            std::sort(h_out.begin(), h_out.end());

            if (h_out == ref_topk[t]) ++exact_matches;
            int inter = 0;
            for (int id : h_out) {
                if (std::binary_search(ref_topk[t].begin(), ref_topk[t].end(), id)) ++inter;
            }
            recall_sum += double(inter) / double(width);
            l0_ratio_sum += double(l0_cnt) / double(n_bid);
        }

        const float hp_ms = hp_ms_tot / n_steps;
        std::printf("alpha=%.1f | %.3f ms/step (%.2fx) | L0=%.1f%% | Recall@%d=%.2f%% | Exact=%d/%d\n",
                    alpha, hp_ms, dense_ms / hp_ms,
                    100.0 * l0_ratio_sum / n_steps, width,
                    100.0 * recall_sum / n_steps, exact_matches, n_steps);

        CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
    }


    // --- Adversarial Boundary Test (GPU): Tail-7-key FLT_MAX + Norm FP32-RU ---
    {
        const int n_adv = 1024 + 7; // 64 full L1 groups + 1 tail group of 7 extreme finite keys
        const int k_adv = 16;
        std::vector<float> h_ak(size_t(n_adv) * dim, 0.0f);
        for (int b = 0; b < 1024; ++b) h_ak[size_t(b) * dim + 0] = 1.0f;
        // Tail 7 keys with extreme finite FLT_MAX on dim 0 (reproduces v2 1.0f/7.0f -> +Inf -> NaN bug!)
        for (int b = 1024; b < n_adv; ++b) {
            h_ak[size_t(b) * dim + 0] = FLT_MAX;
            h_ak[size_t(b) * dim + 1] = 1.0f;
        }
        std::vector<float> h_aq(n_heads * dim, 0.0f);
        // Include a vector whose true L2 norm lies just above a float tie boundary + zero coords to trigger 0*Inf if unguarded
        h_aq[0] = 1.0e-30f;
        h_aq[1] = 1.0f;
        for (int h = 1; h < n_heads; ++h) h_aq[h * dim + 1] = 1.0f;

        float *d_ak = nullptr, *d_aq = nullptr;
        int32_t* d_astep = nullptr;
        CHECK_CUDA(cudaMalloc(&d_ak, h_ak.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_aq, h_aq.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_astep, 4 * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_ak, h_ak.data(), h_ak.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_aq, h_aq.data(), h_aq.size() * sizeof(float), cudaMemcpyHostToDevice));
        int32_t h_astep[4] = { n_adv * 4 - 1, n_adv * 4, n_adv, k_adv };
        CHECK_CUDA(cudaMemcpy(d_astep, h_astep, 4 * sizeof(int32_t), cudaMemcpyHostToDevice));

        HpDeviceState ast = alloc_state(n_adv, n_heads);
        ast.radius_scale = 1.0f;
        build_all_l1_kernel<<<ast.max_l1, 1>>>(d_ak, n_adv, ast);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemset(ast.d_has_prev_q, 0, sizeof(int32_t)));

        // Dense reference
        int32_t one_v = 1;
        CHECK_CUDA(cudaMemcpy(ast.d_use_bypass, &one_v, sizeof(int32_t), cudaMemcpyHostToDevice));
        dense_score_kernel<<<(n_adv + 127) / 128, 128>>>(d_ak, d_aq, n_adv, n_heads, dim, ast.d_scores);
        hp_v2_topk_select_kernel<<<1, 256>>>(d_astep, ast);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<int32_t> ref_adv(k_adv), got_adv(k_adv);
        CHECK_CUDA(cudaMemcpy(ref_adv.data(), ast.d_out_ids, k_adv * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::sort(ref_adv.begin(), ref_adv.end());

        // Light-Cone v2.1
        launch_lightcone_qsa_decode_v2(d_ak, d_aq, d_astep, ast, 0);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(got_adv.data(), ast.d_out_ids, k_adv * sizeof(int32_t), cudaMemcpyDeviceToHost));
        std::sort(got_adv.begin(), got_adv.end());

        float h_qn0 = 0.0f;
        CHECK_CUDA(cudaMemcpy(&h_qn0, ast.d_q_norms, sizeof(float), cudaMemcpyDeviceToHost));
        const double true_qn0 = std::hypot(1.0e-30, 1.0);
        const bool norm_ok = (double(h_qn0) >= true_qn0);
        const bool tail_ok = (got_adv == ref_adv);
        std::printf("Adversarial GPU Boundary Test | Tail-7 FLT_MAX Exact=%s | Norm-RU>=True=%s\n",
                    tail_ok ? "PASS" : "FAIL", norm_ok ? "PASS" : "FAIL");

        free_state(ast);
        cudaFree(d_ak); cudaFree(d_aq); cudaFree(d_astep);
        if (!tail_ok || !norm_ok) return 2;
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(stream));
    free_state(st);
    cudaFree(d_keys); cudaFree(d_q); cudaFree(d_step);
    return 0;
}
