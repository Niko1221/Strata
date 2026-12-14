// tests/q4lite/q4_vhead_topk_test.cu - Standalone 0-ULP parity, edge-case, CUDA-Graph, and latency test
// for opt-in lossless Top-64 Cauchy-Schwarz lm_head pruning (STRATA_BW_Q4_VHEAD_TOPK=1).
//
// Compares bw_vhead_topk64 + spec_sample_window_gpu_topk directly against production
// gemv_s8f / gemv_s8_split + spec_sample_window_gpu (full V=248,320 logits) across:
//   1. Default-OFF switch guard (STRATA_BW_Q4_VHEAD_TOPK unset -> false)
//   2. Peaked realistic LLM logits (V=248,320, K_in=2048) for N in {1, 2, 4, 8, 12, 16}, K in {1, 20, 40, 64}
//      - Both wire S8_K (gemv_s8f) and packed qp+ep (gemv_s8_split)
//      - Exact 0-ULP bit-equality on every (val, idx) pair + exact (d_keep, d_argmax) parity across RNG seeds
//   3. Adversarial exact ties across Top-K boundary (verifies smaller token ID tie-break)
//   4. Adversarial flat/overflow vocab (surv_cnt = V > kMaxSurv -> automatic full-vocab fallback)
//   5. CUDA Graph capture & replay bit-exactness
//   6. Optional --bench mode: measures real GPU latency (CUDA events) vs gemv_s8f + spec_sample_window_gpu.
#include "q4_bw.hpp"
#include "q4_gemv.hpp"
#include "q4_spec_sample_gpu.cuh"
#include "q4_vhead_bw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::q4lite;

namespace {

constexpr int kK = 2048;
constexpr int kNsb = 8;
constexpr int kSbBytes = 262;
constexpr int kGroups = 32;
constexpr int kTopKMax = 64;

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

void unset_env_var(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        std::exit(2);
    }
}

inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Host reference Top-K matching make_dist / spec_better (smaller token ID wins ties).
void host_topk(const float* logits, int V, int K, float* out_v, int32_t* out_i) {
    int n = 0;
    for (int r = 0; r < V; ++r) {
        const float x = logits[r];
        if (n == K && !(x > out_v[n - 1])) continue;
        int p = (n < K) ? n++ : (n - 1);
        while (p > 0 && out_v[p - 1] < x) {
            out_v[p] = out_v[p - 1];
            out_i[p] = out_i[p - 1];
            --p;
        }
        out_v[p] = x;
        out_i[p] = r;
    }
    for (int k = n; k < K; ++k) {
        out_v[k] = -3.402823466e+38f;
        out_i[k] = -1;
    }
}

// Pack host S8_K wire weights + matching packed qp/ep. Optionally plant peaked rows correlated with x_host
// to mimic realistic peaked LLM logit distributions (top ~30 tokens elevated by +6..+14 logits above background).
void make_s8k_weights(int V, const float* x_host, int N_plant, uint32_t seed, bool flat_zero, bool plant_ties,
                      std::vector<uint8_t>& wire, std::vector<int8_t>& qp, std::vector<float>& ep) {
    wire.assign(static_cast<size_t>(V) * kNsb * kSbBytes, 0);
    qp.assign(static_cast<size_t>(V) * kK, 0);
    ep.assign(static_cast<size_t>(V) * kGroups, 0.0f);

    if (flat_zero) return;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_int_distribution<int> sdist(90, 230);
    const uint16_t dh_bits = __half_as_ushort(__float2half(0.012f));
    const float dh_f = __half2float(__ushort_as_half(dh_bits));

    for (int r = 0; r < V; ++r) {
        for (int sb = 0; sb < kNsb; ++sb) {
            uint8_t* dst = wire.data() + (static_cast<size_t>(r) * kNsb + sb) * kSbBytes;
            std::memcpy(dst, &dh_bits, 2);
            for (int g = 0; g < 4; ++g) {
                const uint8_t sg = static_cast<uint8_t>(sdist(rng));
                dst[2 + g] = sg;
                ep[static_cast<size_t>(r) * kGroups + sb * 4 + g] = dh_f * (static_cast<float>(sg) / 255.0f);
            }
            int8_t* wq = reinterpret_cast<int8_t*>(dst + 6);
            int8_t* pq = qp.data() + static_cast<size_t>(r) * kK + sb * 256;
            for (int j = 0; j < 256; ++j) {
                const int8_t q = static_cast<int8_t>(qdist(rng));
                wq[j] = q;
                pq[j] = q;
            }
        }
    }

    // Plant peaked rows correlated with each planted token x_host[t] (clustered in low IDs + spread across vocab)
    if (x_host && N_plant > 0) {
        const uint16_t dh_peak_bits = __half_as_ushort(__float2half(0.018f));
        const float dh_peak_f = __half2float(__ushort_as_half(dh_peak_bits));
        for (int t = 0; t < N_plant; ++t) {
            const float* xt = x_host + static_cast<size_t>(t) * kK;
            for (int rank = 0; rank < 28; ++rank) {
                const int r = (rank < 12) ? (t * 17 + rank) % V : ((rank * 8731 + t * 131) % V);
                const float strength = 0.95f - 0.022f * static_cast<float>(rank);
                for (int sb = 0; sb < kNsb; ++sb) {
                    uint8_t* dst = wire.data() + (static_cast<size_t>(r) * kNsb + sb) * kSbBytes;
                    std::memcpy(dst, &dh_peak_bits, 2);
                    for (int g = 0; g < 4; ++g) {
                        const uint8_t sg = 220;
                        dst[2 + g] = sg;
                        ep[static_cast<size_t>(r) * kGroups + sb * 4 + g] = dh_peak_f * (static_cast<float>(sg) / 255.0f);
                    }
                    int8_t* wq = reinterpret_cast<int8_t*>(dst + 6);
                    int8_t* pq = qp.data() + static_cast<size_t>(r) * kK + sb * 256;
                    for (int j = 0; j < 256; ++j) {
                        const float xv = xt[sb * 256 + j];
                        int q = static_cast<int>(std::lround(strength * (xv >= 0.0f ? 90.0f : -90.0f))) + (qdist(rng) / 6);
                        q = std::max(-127, std::min(127, q));
                        wq[j] = static_cast<int8_t>(q);
                        pq[j] = static_cast<int8_t>(q);
                    }
                }
            }
        }
    }

    // Plant exact ties across widely separated vocab rows (forces identical FP32 logits across >=40 rows)
    if (plant_ties && V >= 256) {
        const int src_row = 7;
        for (int k = 1; k < 48; ++k) {
            const int dst_row = (src_row + k * 79) % V;
            std::memcpy(wire.data() + static_cast<size_t>(dst_row) * kNsb * kSbBytes,
                        wire.data() + static_cast<size_t>(src_row) * kNsb * kSbBytes,
                        static_cast<size_t>(kNsb) * kSbBytes);
            std::memcpy(qp.data() + static_cast<size_t>(dst_row) * kK,
                        qp.data() + static_cast<size_t>(src_row) * kK,
                        kK);
            std::memcpy(ep.data() + static_cast<size_t>(dst_row) * kGroups,
                        ep.data() + static_cast<size_t>(src_row) * kGroups,
                        kGroups * sizeof(float));
        }
    }
}

void check_case(const char* label, const gpu::BwVheadBitplane& bp, gpu::BwVheadScratch& sc,
                const uint8_t* d_wire, const int8_t* d_qp, const float* d_ep, bool use_qp,
                const float* d_x, int V, int N, int K,
                float* d_logits, float* d_top_v, int32_t* d_top_i,
                gpu::SpecGpuSamplerWs& ws, int32_t* d_keep_ref, int32_t* d_am_ref,
                int32_t* d_keep_opt, int32_t* d_am_opt, cudaStream_t st) {
    // Reference: production gemv_s8f (wire) or gemv_s8_split (packed qp+ep)
    if (use_qp) {
        gpu::gemv_s8_split(d_qp, d_ep, V, kK, d_x, N, d_logits, V, st);
    } else {
        gpu::gemv_s8f(d_wire, V, kK, d_x, N, d_logits, V, st);
    }
    gpu::bw_vhead_topk64(bp, sc, d_x, N, K, d_top_v, d_top_i, st);
    ck(cudaStreamSynchronize(st), "sync check_case");

    std::vector<float> h_logits(static_cast<size_t>(N) * V);
    std::vector<float> h_top_v(static_cast<size_t>(N) * kTopKMax);
    std::vector<int32_t> h_top_i(static_cast<size_t>(N) * kTopKMax);
    ck(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H logits");
    ck(cudaMemcpy(h_top_v.data(), d_top_v, h_top_v.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H top_v");
    ck(cudaMemcpy(h_top_i.data(), d_top_i, h_top_i.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H top_i");

    std::vector<float> ref_v(K);
    std::vector<int32_t> ref_i(K);
    int mismatches = 0;
    for (int t = 0; t < N; ++t) {
        host_topk(h_logits.data() + static_cast<size_t>(t) * V, V, K, ref_v.data(), ref_i.data());
        for (int k = 0; k < K; ++k) {
            const float gv = h_top_v[static_cast<size_t>(t) * kTopKMax + k];
            const int32_t gi = h_top_i[static_cast<size_t>(t) * kTopKMax + k];
            if (gi != ref_i[k] || f2u(gv) != f2u(ref_v[k])) {
                if (mismatches < 5) {
                    std::fprintf(stderr,
                                 "FAIL [%s] N=%d K=%d tok=%d rank=%d: got (idx=%d, val=%.8g [0x%08x]) != ref (idx=%d, val=%.8g [0x%08x])\n",
                                 label, N, K, t, k, gi, gv, f2u(gv), ref_i[k], ref_v[k], f2u(ref_v[k]));
                }
                ++mismatches;
            }
        }
    }
    if (mismatches > 0) {
        std::fprintf(stderr, "FAIL [%s] N=%d K=%d: %d total Top-K mismatches!\n", label, N, K, mismatches);
        std::exit(1);
    }

    // Verify rejection sampler bit-exact parity (spec_sample_window_gpu vs spec_sample_window_gpu_topk)
    if (N >= 2) {
        int win[16] = {};
        win[0] = 42 % V;
        for (int j = 0; j < N - 1; ++j) win[1 + j] = h_top_i[static_cast<size_t>(j) * kTopKMax + (j % std::min(K, 3))];
        std::mt19937_64 rng(0xC0FFEE1234ull + N * 31 + K);
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        std::vector<int> seq_empty, scratch;
        std::vector<gpu::SpecPenEntry> pen_host;
        for (int trial = 0; trial < 4; ++trial) {
            double u_rand[32] = {};
            for (int j = 0; j < 32; ++j) u_rand[j] = udist(rng);
            const float temp = (trial == 0) ? 1.0f : (trial == 1 ? 0.7f : (trial == 2 ? 0.2f : 1.3f));
            const float top_p = (trial == 3) ? 1.0f : 0.95f;
            const float min_p = (trial == 1) ? 0.05f : 0.0f;
            if (!gpu::spec_sample_window_gpu(ws, d_logits, V, N, win, temp, K, top_p, min_p,
                                             false, 1.0f, 0.0f, 0.0f, 0, -1, seq_empty, scratch, pen_host,
                                             u_rand, d_keep_ref, d_am_ref, st) ||
                !gpu::spec_sample_window_gpu_topk(ws, d_top_v, d_top_i, N, K, win, temp, top_p, min_p,
                                                  u_rand, d_keep_opt, d_am_opt, st)) {
                std::fprintf(stderr, "FAIL [%s] sampler launch failed\n", label);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync sampler");
            int32_t kr = 0, ko = 0, ar[16] = {}, ao[16] = {};
            ck(cudaMemcpy(&kr, d_keep_ref, sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H kr");
            ck(cudaMemcpy(&ko, d_keep_opt, sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ko");
            ck(cudaMemcpy(ar, d_am_ref, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ar");
            ck(cudaMemcpy(ao, d_am_opt, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H ao");
            if (kr != ko || ar[kr - 1] != ao[ko - 1]) {
                std::fprintf(stderr, "FAIL [%s] sampler mismatch N=%d K=%d trial=%d: keep %d vs %d, next %d vs %d\n",
                             label, N, K, trial, ko, kr, ao[ko - 1], ar[kr - 1]);
                std::exit(1);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("SKIP q4_vhead_topk_test: no CUDA device available\n");
        return 0;
    }
    ck(cudaSetDevice(0), "cudaSetDevice");

    // 1. Default-OFF switch check (must stay false when STRATA_BW_Q4_VHEAD_TOPK is unset)
    unset_env_var("STRATA_BW_Q4_VHEAD_TOPK");
    set_env_var("STRATA_BW_Q4", "1");
    if (bw::vhead_topk_on(0)) {
        std::fprintf(stderr, "FAIL: bw::vhead_topk_on(0) must be false when STRATA_BW_Q4_VHEAD_TOPK is unset\n");
        return 1;
    }
    set_env_var("STRATA_BW_Q4_VHEAD_TOPK", "1");
    if (!bw::vhead_on(0)) {
        cudaDeviceProp dp{};
        cudaGetDeviceProperties(&dp, 0);
        std::printf("SKIP q4_vhead_topk_test: bw::vhead_on(0)==false (GPU=%s sm_%d%d, build Q4LITE_BW_Q4=%s)\n",
                    dp.name, dp.major, dp.minor,
#ifdef Q4LITE_BW_Q4_ENABLED
                    "ON"
#else
                    "OFF"
#endif
        );
        return 0;
    }
    if (!bw::vhead_topk_on(0)) {
        std::fprintf(stderr, "FAIL: bw::vhead_topk_on(0) should be true when STRATA_BW_Q4=1 & STRATA_BW_Q4_VHEAD_TOPK=1\n");
        return 1;
    }

    cudaDeviceProp dp{};
    ck(cudaGetDeviceProperties(&dp, 0), "cudaGetDeviceProperties");
    std::printf("q4_vhead_topk_test: GPU=%s (sm_%d%d, %d SMs, tc80=%d)\n",
                dp.name, dp.major, dp.minor, dp.multiProcessorCount, bw::device_profile(0).has_tc_sm80 ? 1 : 0);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");

    // Shared test buffers for full Qwen4 vocab V = 248,320
    constexpr int V_full = 248320;
    constexpr int N_max = 16;

    std::mt19937 rng(20261213u);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::vector<float> h_x(static_cast<size_t>(N_max) * kK);
    for (float& v : h_x) v = ndist(rng);

    std::vector<uint8_t> h_wire;
    std::vector<int8_t> h_qp;
    std::vector<float> h_ep;
    make_s8k_weights(V_full, h_x.data(), N_max, 1337u, false, false, h_wire, h_qp, h_ep);

    uint8_t* d_wire = nullptr;
    int8_t* d_qp = nullptr;
    float *d_ep = nullptr, *d_x = nullptr, *d_logits = nullptr, *d_top_v = nullptr;
    int32_t *d_top_i = nullptr, *d_keep_ref = nullptr, *d_am_ref = nullptr, *d_keep_opt = nullptr, *d_am_opt = nullptr;
    ck(cudaMalloc(&d_wire, h_wire.size()), "malloc d_wire");
    ck(cudaMalloc(&d_qp, h_qp.size()), "malloc d_qp");
    ck(cudaMalloc(&d_ep, h_ep.size() * sizeof(float)), "malloc d_ep");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc d_x");
    ck(cudaMalloc(&d_logits, static_cast<size_t>(N_max) * V_full * sizeof(float)), "malloc d_logits");
    ck(cudaMalloc(&d_top_v, static_cast<size_t>(N_max) * kTopKMax * sizeof(float)), "malloc d_top_v");
    ck(cudaMalloc(&d_top_i, static_cast<size_t>(N_max) * kTopKMax * sizeof(int32_t)), "malloc d_top_i");
    ck(cudaMalloc(&d_keep_ref, sizeof(int32_t)), "malloc d_keep_ref");
    ck(cudaMalloc(&d_am_ref, N_max * sizeof(int32_t)), "malloc d_am_ref");
    ck(cudaMalloc(&d_keep_opt, sizeof(int32_t)), "malloc d_keep_opt");
    ck(cudaMalloc(&d_am_opt, N_max * sizeof(int32_t)), "malloc d_am_opt");

    ck(cudaMemcpy(d_wire, h_wire.data(), h_wire.size(), cudaMemcpyHostToDevice), "H2D wire");
    ck(cudaMemcpy(d_qp, h_qp.data(), h_qp.size(), cudaMemcpyHostToDevice), "H2D qp");
    ck(cudaMemcpy(d_ep, h_ep.data(), h_ep.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D ep");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    gpu::SpecGpuSamplerWs ws;
    gpu::BwVheadScratch sc;
    std::string err;
    if (!gpu::bw_vhead_scratch_alloc(sc, N_max, V_full, err, /*alloc_topk=*/true)) {
        std::fprintf(stderr, "FAIL scratch_alloc: %s\n", err.c_str());
        return 1;
    }

    // 2A. Wire S8_K bit-plane vs gemv_s8f (V = 248,320)
    gpu::BwVheadBitplane bp_wire;
    if (!gpu::bw_vhead_build(bp_wire, d_wire, nullptr, nullptr, V_full, kK, 0, 0, err) || !bp_wire.valid()) {
        std::fprintf(stderr, "FAIL bw_vhead_build(wire): %s\n", err.c_str());
        return 1;
    }
    const int test_ns[] = {1, 2, 4, 8, 12, 16};
    const int test_ks[] = {1, 20, 40, 64};
    for (int N : test_ns) {
        for (int K : test_ks) {
            check_case("wire_s8k", bp_wire, sc, d_wire, nullptr, nullptr, false,
                       d_x, V_full, N, K, d_logits, d_top_v, d_top_i, ws, d_keep_ref, d_am_ref, d_keep_opt, d_am_opt, st);
        }
    }
    std::printf("PASS [1/5] wire S8_K 0-ULP Top-K + sampler parity (V=%d, N={1,2,4,8,12,16}, K={1,20,40,64})\n", V_full);

    // 2B. Packed qp+ep bit-plane vs gemv_s8_split (V = 248,320)
    gpu::BwVheadBitplane bp_qp;
    if (!gpu::bw_vhead_build(bp_qp, nullptr, d_qp, d_ep, V_full, kK, 0, 0, err) || !bp_qp.valid()) {
        std::fprintf(stderr, "FAIL bw_vhead_build(qp): %s\n", err.c_str());
        return 1;
    }
    for (int N : {1, 4, 8, 16}) {
        for (int K : {20, 64}) {
            check_case("packed_qp", bp_qp, sc, nullptr, d_qp, d_ep, true,
                       d_x, V_full, N, K, d_logits, d_top_v, d_top_i, ws, d_keep_ref, d_am_ref, d_keep_opt, d_am_opt, st);
        }
    }
    std::printf("PASS [2/5] packed qp+ep 0-ULP Top-K + sampler parity (V=%d, N={1,4,8,16}, K={20,64})\n", V_full);

    // 3. CUDA Graph capture & replay test (N=8, K=20)
    {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
        gpu::bw_vhead_topk64(bp_wire, sc, d_x, 8, 20, d_top_v, d_top_i, st);
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, 0), "instantiate graph");
        ck(cudaGraphDestroy(g), "destroy graph");
        ck(cudaMemsetAsync(d_top_v, 0, 8 * kTopKMax * sizeof(float), st), "clear top_v");
        ck(cudaMemsetAsync(d_top_i, 0, 8 * kTopKMax * sizeof(int32_t), st), "clear top_i");
        ck(cudaGraphLaunch(ge, st), "launch graph");
        gpu::gemv_s8f(d_wire, V_full, kK, d_x, 8, d_logits, V_full, st);
        ck(cudaStreamSynchronize(st), "sync graph");
        std::vector<float> h_logits(static_cast<size_t>(8) * V_full);
        std::vector<float> h_tv(8 * kTopKMax), rv(20);
        std::vector<int32_t> h_ti(8 * kTopKMax), ri(20);
        ck(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H g logits");
        ck(cudaMemcpy(h_tv.data(), d_top_v, h_tv.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H g tv");
        ck(cudaMemcpy(h_ti.data(), d_top_i, h_ti.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H g ti");
        for (int t = 0; t < 8; ++t) {
            host_topk(h_logits.data() + static_cast<size_t>(t) * V_full, V_full, 20, rv.data(), ri.data());
            for (int k = 0; k < 20; ++k) {
                if (h_ti[t * kTopKMax + k] != ri[k] || f2u(h_tv[t * kTopKMax + k]) != f2u(rv[k])) {
                    std::fprintf(stderr, "FAIL [cuda_graph] mismatch tok=%d rank=%d\n", t, k);
                    return 1;
                }
            }
        }
        ck(cudaGraphExecDestroy(ge), "destroy graph exec");
        std::printf("PASS [3/5] CUDA Graph capture & replay 0-ULP parity (N=8, K=20)\n");
    }

    // 4. Adversarial exact-tie stress test (V = 4096, 48 identical high-scoring rows)
    {
        constexpr int V_tie = 4096;
        std::vector<uint8_t> w_tie;
        std::vector<int8_t> q_tie;
        std::vector<float> e_tie;
        make_s8k_weights(V_tie, h_x.data(), 4, 9999u, false, true, w_tie, q_tie, e_tie);
        ck(cudaMemcpy(d_wire, w_tie.data(), w_tie.size(), cudaMemcpyHostToDevice), "H2D tie");
        gpu::BwVheadBitplane bp_tie;
        if (!gpu::bw_vhead_build(bp_tie, d_wire, nullptr, nullptr, V_tie, kK, 0, 0, err) || !bp_tie.valid()) {
            std::fprintf(stderr, "FAIL bw_vhead_build(tie): %s\n", err.c_str());
            return 1;
        }
        check_case("exact_ties", bp_tie, sc, d_wire, nullptr, nullptr, false,
                   d_x, V_tie, 4, 20, d_logits, d_top_v, d_top_i, ws, d_keep_ref, d_am_ref, d_keep_opt, d_am_opt, st);
        check_case("exact_ties_k64", bp_tie, sc, d_wire, nullptr, nullptr, false,
                   d_x, V_tie, 4, 64, d_logits, d_top_v, d_top_i, ws, d_keep_ref, d_am_ref, d_keep_opt, d_am_opt, st);
        gpu::bw_vhead_release(bp_tie);
        std::printf("PASS [4/5] adversarial exact-tie tie-breaking (V=%d, 48 tied rows, K={20,64})\n", V_tie);
    }

    // 5. Adversarial flat/overflow fallback test (all-zero weights -> surv_cnt = V_full > kMaxSurv)
    {
        ck(cudaMemset(d_wire, 0, h_wire.size()), "zero wire");
        gpu::BwVheadBitplane bp_zero;
        if (!gpu::bw_vhead_build(bp_zero, d_wire, nullptr, nullptr, V_full, kK, 0, 0, err) || !bp_zero.valid()) {
            std::fprintf(stderr, "FAIL bw_vhead_build(zero): %s\n", err.c_str());
            return 1;
        }
        check_case("overflow_fallback", bp_zero, sc, d_wire, nullptr, nullptr, false,
                   d_x, V_full, 2, 20, d_logits, d_top_v, d_top_i, ws, d_keep_ref, d_am_ref, d_keep_opt, d_am_opt, st);
        gpu::bw_vhead_release(bp_zero);
        std::printf("PASS [5/5] adversarial overflow fallback (surv_cnt=%d > 65536 -> full-vocab exact)\n", V_full);
    }

    // Optional real microbenchmark (--bench): restores peaked realistic V=248,320 weights
    if (run_bench) {
        ck(cudaMemcpy(d_wire, h_wire.data(), h_wire.size(), cudaMemcpyHostToDevice), "H2D bench wire");
        std::printf("\n--- Microbenchmark (V=%d, K_in=%d, %s sm_%d%d, 50 warmup + 200 timed) ---\n",
                    V_full, kK, dp.name, dp.major, dp.minor);
        std::printf("%-4s %-4s | %-12s %-12s | %-8s | %-10s\n",
                    "N", "K", "Base(ms)", "Vhead(ms)", "Speedup", "Surv(%)");
        cudaEvent_t ev0, ev1;
        ck(cudaEventCreate(&ev0), "ev0");
        ck(cudaEventCreate(&ev1), "ev1");
        int win[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        double u_rand[32] = {};
        for (int j = 0; j < 32; ++j) u_rand[j] = 0.5;
        std::vector<int> seq_empty, scratch;
        std::vector<gpu::SpecPenEntry> pen_host;

        for (int N : {1, 4, 8, 16}) {
            for (int K : {20, 64}) {
                auto time_base = [&]() {
                    for (int it = 0; it < 50; ++it) {
                        gpu::gemv_s8f(d_wire, V_full, kK, d_x, N, d_logits, V_full, st);
                        gpu::spec_sample_window_gpu(ws, d_logits, V_full, N, win, 1.0f, K, 0.95f, 0.0f,
                                                    false, 1.0f, 0.0f, 0.0f, 0, -1, seq_empty, scratch, pen_host,
                                                    u_rand, d_keep_ref, d_am_ref, st);
                    }
                    ck(cudaEventRecord(ev0, st), "rec0");
                    for (int it = 0; it < 200; ++it) {
                        gpu::gemv_s8f(d_wire, V_full, kK, d_x, N, d_logits, V_full, st);
                        gpu::spec_sample_window_gpu(ws, d_logits, V_full, N, win, 1.0f, K, 0.95f, 0.0f,
                                                    false, 1.0f, 0.0f, 0.0f, 0, -1, seq_empty, scratch, pen_host,
                                                    u_rand, d_keep_ref, d_am_ref, st);
                    }
                    ck(cudaEventRecord(ev1, st), "rec1");
                    ck(cudaEventSynchronize(ev1), "sync1");
                    float ms = 0.0f;
                    ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                    return ms / 200.0f;
                };
                auto time_vhead = [&]() {
                    for (int it = 0; it < 50; ++it) {
                        gpu::bw_vhead_topk64(bp_wire, sc, d_x, N, K, d_top_v, d_top_i, st);
                        gpu::spec_sample_window_gpu_topk(ws, d_top_v, d_top_i, N, K, win, 1.0f, 0.95f, 0.0f,
                                                         u_rand, d_keep_opt, d_am_opt, st);
                    }
                    ck(cudaEventRecord(ev0, st), "rec0");
                    for (int it = 0; it < 200; ++it) {
                        gpu::bw_vhead_topk64(bp_wire, sc, d_x, N, K, d_top_v, d_top_i, st);
                        gpu::spec_sample_window_gpu_topk(ws, d_top_v, d_top_i, N, K, win, 1.0f, 0.95f, 0.0f,
                                                         u_rand, d_keep_opt, d_am_opt, st);
                    }
                    ck(cudaEventRecord(ev1, st), "rec1");
                    ck(cudaEventSynchronize(ev1), "sync1");
                    float ms = 0.0f;
                    ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                    return ms / 200.0f;
                };
                const float ms_base = time_base();
                const float ms_vh = time_vhead();
                int h_surv[16] = {};
                ck(cudaMemcpy(h_surv, sc.surv_cnt, static_cast<size_t>(N) * sizeof(int), cudaMemcpyDeviceToHost), "D2H surv");
                double mean_surv = 0.0;
                for (int t = 0; t < N; ++t) mean_surv += h_surv[t];
                mean_surv /= static_cast<double>(N);
                std::printf("%-4d %-4d | %-12.3f %-12.3f | %-7.2fx | %6.3f%% (%.0f)\n",
                            N, K, ms_base, ms_vh, ms_base / ms_vh, 100.0 * mean_surv / V_full, mean_surv);
            }
        }
        ck(cudaEventDestroy(ev0), "destroy ev0");
        ck(cudaEventDestroy(ev1), "destroy ev1");
    }

    gpu::bw_vhead_release(bp_qp);
    gpu::bw_vhead_release(bp_wire);
    gpu::bw_vhead_scratch_free(sc);
    ws.release();
    cudaFree(d_am_opt); cudaFree(d_keep_opt); cudaFree(d_am_ref); cudaFree(d_keep_ref);
    cudaFree(d_top_i); cudaFree(d_top_v); cudaFree(d_logits); cudaFree(d_x);
    cudaFree(d_ep); cudaFree(d_qp); cudaFree(d_wire);
    cudaStreamDestroy(st);
    return 0;
}
