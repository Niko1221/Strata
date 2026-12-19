// ============================================================================
// bench_lightcone_131k.cu
// @Taile4f666 (sm_120 RTX 5060 Ti / sm_86 RTX 3080, CUDA 13.5)
// 131K Context CUDA-Graph Capture + Exact Top-K + Pareto Sweep Benchmark
//
// Build on Windows:
//   nvcc -O3 -std=c++17 -arch=sm_120 bench_lightcone_131k.cu -o bench_lc_sm120.exe
//   nvcc -O3 -std=c++17 -arch=sm_86  bench_lightcone_131k.cu -o bench_lc_sm86.exe
// ============================================================================

#include "hp_lightcone_qsa_decode.cuh"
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

__global__ void dense_qsa_reference_kernel(const float* __restrict__ keys,
                                           const float* __restrict__ q_heads,
                                           int n_bid, int n_heads, int dim,
                                           float* __restrict__ out_scores) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < n_bid) {
        out_scores[b] = hp_exact_fp32_score(keys + size_t(b) * dim, q_heads, n_heads, dim);
    }
}

__global__ void build_all_l1_l2_kernel(const float* __restrict__ keys, int n_bid, HpDeviceState st) {
    // Simple one-time setup kernel using the exact same O(1) incremental append logic
    // (or per-group parallel build)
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
            st.d_l1_u_axis[size_t(g1) * HpLightConeConfig::kDim + d] = 0.0f;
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
        st.d_l1_a_min[g1] = 0.0;
        st.d_l1_a_max[g1] = 0.0;
        st.d_l1_u_norm_ub[g1] = 0.0;
        st.d_l1_axis_res[g1] = 0.0;
        st.d_l1_res_rad[g1] = max_rad;
        st.d_l1_key_norm[g1] = max_kn;
    }
}

__global__ void build_l2_from_l1_kernel(int n_bid, HpDeviceState st) {
    const int g2 = blockIdx.x;
    const int n_l1 = (n_bid + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    const int n_l2 = (n_l1 + HpLightConeConfig::kL2Fanout - 1) / HpLightConeConfig::kL2Fanout;
    if (g2 < n_l2 && threadIdx.x == 0) {
        const int l0 = g2 * HpLightConeConfig::kL2Fanout;
        const int l1 = min(n_l1, l0 + HpLightConeConfig::kL2Fanout);
        const float inv2 = 1.0f / float(max(1, l1 - l0));
        float* c2 = st.d_l2_center + size_t(g2) * HpLightConeConfig::kDim;
        for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
            double s = 0.0;
            for (int g = l0; g < l1; ++g) s += double(st.d_l1_center[size_t(g) * HpLightConeConfig::kDim + d]);
            c2[d] = float(s * double(inv2));
        }
        double r2_max = 0.0, kn2_max = 0.0;
        const double corr = __dadd_rd(1.0, -double(HpLightConeConfig::kDim) * 0x1p-52);
        for (int g = l0; g < l1; ++g) {
            const float* cg = st.d_l1_center + size_t(g) * HpLightConeConfig::kDim;
            double d2 = 0.0;
            for (int d = 0; d < HpLightConeConfig::kDim; ++d) {
                const double df = double(cg[d]) - double(c2[d]);
                d2 = hp_add_up(d2, hp_mul_up(df, df));
            }
            const double dist = hp_sqrt_up(hp_div_up(d2, corr));
            r2_max  = fmax(r2_max, hp_add_up(dist, st.d_l1_res_rad[g]));
            kn2_max = fmax(kn2_max, st.d_l1_key_norm[g]);
        }
        st.d_l2_radius[g2] = r2_max;
        st.d_l2_key_norm[g2] = kn2_max;
        st.d_l2_prev_ub[g2] = -1.0f;
        st.d_l2_prev_lb[g2] = -1.0f;
    }
}

static HpDeviceState alloc_state(int max_blocks, int n_heads) {
    HpDeviceState st;
    st.max_blocks = max_blocks;
    st.max_l1 = (max_blocks + HpLightConeConfig::kL1Size - 1) / HpLightConeConfig::kL1Size;
    st.max_l2 = (st.max_l1 + HpLightConeConfig::kL2Fanout - 1) / HpLightConeConfig::kL2Fanout;
    st.n_heads = n_heads;

    CHECK_CUDA(cudaMalloc(&st.d_l1_center,   size_t(st.max_l1) * HpLightConeConfig::kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_u_axis,   size_t(st.max_l1) * HpLightConeConfig::kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_a_min,    st.max_l1 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_a_max,    st.max_l1 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_res_rad,  st.max_l1 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_axis_res, st.max_l1 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_u_norm_ub,st.max_l1 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l1_key_norm, st.max_l1 * sizeof(double)));

    CHECK_CUDA(cudaMalloc(&st.d_l2_center,   size_t(st.max_l2) * HpLightConeConfig::kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_radius,   st.max_l2 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_key_norm, st.max_l2 * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_prev_ub,  st.max_l2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_prev_lb,  st.max_l2 * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&st.d_prev_q,      HpLightConeConfig::kMaxHeads * HpLightConeConfig::kDim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_has_prev_q,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_active_ids, st.max_l2 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_l2_active_cnt, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_l0_active_ids, st.max_blocks * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_l0_active_cnt, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_use_bypass,  sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&st.d_tau_cutoff,  sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_q_norms,     HpLightConeConfig::kMaxHeads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_dq_norms,    HpLightConeConfig::kMaxHeads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_prev_q_norms,HpLightConeConfig::kMaxHeads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_scores,      st.max_blocks * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&st.d_out_ids,     st.max_blocks * sizeof(int32_t)));
    return st;
}

static void free_state(HpDeviceState& st) {
    cudaFree(st.d_l1_center); cudaFree(st.d_l1_u_axis); cudaFree(st.d_l1_a_min); cudaFree(st.d_l1_a_max);
    cudaFree(st.d_l1_res_rad); cudaFree(st.d_l1_axis_res); cudaFree(st.d_l1_u_norm_ub); cudaFree(st.d_l1_key_norm);
    cudaFree(st.d_l2_center); cudaFree(st.d_l2_radius); cudaFree(st.d_l2_key_norm);
    cudaFree(st.d_l2_prev_ub); cudaFree(st.d_l2_prev_lb);
    cudaFree(st.d_prev_q); cudaFree(st.d_has_prev_q);
    cudaFree(st.d_l2_active_ids); cudaFree(st.d_l2_active_cnt);
    cudaFree(st.d_l0_active_ids); cudaFree(st.d_l0_active_cnt);
    cudaFree(st.d_use_bypass); cudaFree(st.d_tau_cutoff);
    cudaFree(st.d_q_norms); cudaFree(st.d_dq_norms); cudaFree(st.d_prev_q_norms);
    cudaFree(st.d_scores); cudaFree(st.d_out_ids);
}

int main() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    const int n_bid = 32768; // 131K tokens (4 tokens / QSA block)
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

    float *d_keys = nullptr, *d_q = nullptr, *d_ref_scores = nullptr;
    int32_t* d_step = nullptr;
    CHECK_CUDA(cudaMalloc(&d_keys, h_keys.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, n_heads * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref_scores, n_bid * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_step, 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_keys, h_keys.data(), h_keys.size() * sizeof(float), cudaMemcpyHostToDevice));

    int32_t h_step[4] = { n_bid * 4 - 1, n_bid * 4, n_bid, width };
    CHECK_CUDA(cudaMemcpy(d_step, h_step, 4 * sizeof(int32_t), cudaMemcpyHostToDevice));

    HpDeviceState st = alloc_state(n_bid, n_heads);
    build_all_l1_l2_kernel<<<st.max_l1, 1>>>(d_keys, n_bid, st);
    build_l2_from_l1_kernel<<<st.max_l2, 1>>>(n_bid, st);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Measure dense baseline
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    std::vector<std::vector<int>> ref_topk(n_steps, std::vector<int>(width));
    std::vector<float> h_ref(n_bid);
    float dense_ms_tot = 0.0f;
    for (int t = 0; t < n_steps; ++t) {
        CHECK_CUDA(cudaMemcpyAsync(d_q, h_qs[t].data(), n_heads * dim * sizeof(float), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaEventRecord(ev0, stream));
        dense_qsa_reference_kernel<<<(n_bid + 127) / 128, 128, 0, stream>>>(d_keys, d_q, n_bid, n_heads, dim, d_ref_scores);
        CHECK_CUDA(cudaEventRecord(ev1, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        dense_ms_tot += ms;

        CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref_scores, n_bid * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<std::pair<float, int>> sc(n_bid);
        for (int b = 0; b < n_bid; ++b) sc[b] = { h_ref[b], b };
        std::partial_sort(sc.begin(), sc.begin() + width, sc.end(), [](auto a, auto b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        for (int k = 0; k < width; ++k) ref_topk[t][k] = sc[k].second;
        std::sort(ref_topk[t].begin(), ref_topk[t].end());
    }
    const float dense_ms = dense_ms_tot / n_steps;
    std::printf("Dense QSA baseline (131K): %.3f ms/step\n", dense_ms);

    // Pareto Sweep: alpha = 1.0 (100% Exact) and approximate alpha in {0.7, 0.5, 0.3}
    const float alphas[] = { 1.0f, 0.7f, 0.5f, 0.3f };
    for (float alpha : alphas) {
        st.radius_scale = alpha;
        CHECK_CUDA(cudaMemsetAsync(st.d_has_prev_q, 0, sizeof(int32_t), stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Capture CUDA Graph ONCE
        cudaGraph_t graph;
        cudaGraphExec_t graph_exec;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_lightcone_qsa_decode(d_keys, d_q, d_step, st, stream);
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
    cudaFree(d_keys); cudaFree(d_q); cudaFree(d_ref_scores); cudaFree(d_step);
    return 0;
}
