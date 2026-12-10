// ============================================================================
// bench_lightcone_131k_v2.cu
// @Taile4f666 Dual-GPU Fatbinary (sm_120 RTX 5060 Ti + sm_86 RTX 3080)
// Apples-to-Apples GPU Benchmark:
//   Dense (Scoring + GPU Warp-Ballot Top-K) vs Light-Cone v2 (CUDA Graph)
//
// Build on Windows (supports BOTH RTX 5060 Ti sm_120 AND RTX 3080 sm_86 natively!):
//   nvcc -O3 -std=c++17 ^
//     -gencode arch=compute_86,code=sm_86 ^
//     -gencode arch=compute_120,code=sm_120 ^
//     bench_lightcone_131k_v2.cu -o bench_lc_v2.exe
// ============================================================================

#include "hp_lightcone_qsa_decode_v2.cuh"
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
        const float inv = 1.0f / float(cnt);
        float* c1 = st.d_l1_center + size_t(g1) * HpLightConeConfig::kDim;
        for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
            double s = 0.0;
            for (int i = 0; i < cnt; ++i) s += double(keys[size_t(b0 + i) * HpLightConeConfig::kDim + d]);
            c1[d] = float(s * double(inv));
        }
        double max_kn = 0.0, max_rad = 0.0;
        const double corr = __dadd_rd(1.0, -double(HpLightConeConfig::kDim) * 0x1p-52);
        for (int i = 0; i < cnt; ++i) {
            const float* kb = keys + size_t(b0 + i) * HpLightConeConfig::kDim;
            double kn2 = 0.0, r2 = 0.0;
            for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
                const double kv = double(kb[d]);
                const double df = kv - double(c1[d]);
                kn2 = hp_add_up(kn2, hp_mul_up(kv, kv));
                r2  = hp_add_up(r2, hp_mul_up(df, df));
            }
            max_kn  = fmax(max_kn, hp_sqrt_up(hp_div_up(kn2, corr)));
            max_rad = fmax(max_rad, hp_sqrt_up(hp_div_up(r2, corr)));
        }
        st.d_l1_res_rad[g1] = max_rad;
        st.d_l1_key_norm[g1] = max_kn;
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

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(stream));
    free_state(st);
    cudaFree(d_keys); cudaFree(d_q); cudaFree(d_step);
    return 0;
}
