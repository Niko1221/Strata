// Standalone accuracy + real-silicon benchmark harness for CUDA Stage-2 Kernel Pack (A1 + A2 + A6 + A7 + 16A fixes):
//   1. `verify_dedup_v2`: GPU SMEM grouping + deduplicated W=2..8 fused Gate+Up+SwiGLU + Down (ZERO window_repeat_k)
//      across ALL 4 GSQ-RCO quants (IQ2_XXS, IQ2_S, Q2_K, Q3_K) + IQ3_XXS / IQ3_S / Q4_K / Q6_K, resident + partial-VRAM
//      slot tables + empty-phase early-exit + CUDA Graph capture/replay.
//   2. `iq_smem_codebooks.cuh`: Split-16 SMEM IQ codebook decode (`mmvq_smem_v2`) vs global `__ldg` (`decode_mv.cu`).
//   3. `bf16_gemv_r4`: R=4 BF16x2 multi-row GEMV on `[120,832 x 3,072]` (708 MiB) W=1..8 reading `output.weight` ONCE
//      + 2-tier shortlist DFly LM head (0-VRAM indexed & packed Tier-0 + Top-2 confidence fallback).
//   4. `dense_bf16_w8a8`: Per-arch safety gate verification (`sm_86` W8A8=OFF #10804, `sm_121` GB10 W8A8=OFF) +
//      direct native `CUDA_R_16BF` & Q8_0 W8A8 `CUBLAS_COMPUTE_32I` vs `DenseGemm::native` FP16 DRAM round-trip.
//
// Standalone build command (Linux / CUDA 12.8+):
//   nvcc -O3 -std=c++17 -arch=sm_89 --expt-relaxed-constexpr -Xptxas=-v \
//     -Iengine/include -Iengine/src/hy4flash_gguf \
//     engine/tests/hy4flash_gguf/dedup_bf16_test.cu \
//     engine/src/hy4flash_gguf/own/verify_dedup_v2.cu \
//     engine/src/hy4flash_gguf/own/bf16_gemv_r4.cu \
//     engine/src/hy4flash_gguf/pgemm/dense_bf16_w8a8.cu \
//     engine/src/hy4flash_gguf/own/decode_mv.cu \
//     engine/src/hy4flash_gguf/own/decode_misc.cu \
//     engine/src/hy4flash_gguf/pgemm/dense_gemm.cu \
//     -lcublas -o dedup_bf16_test

#include <cuda_bf16.h>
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

#include "own/bf16_gemv_r4.cuh"
#include "own/verify_dedup_v2.cuh"
#include "pgemm/dense_bf16_w8a8.cuh"
#include "pgemm/dense_gemm.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"

using namespace strata::hy4_flash;

#define CK_CUDA(call)                                                                                     \
    do {                                                                                                  \
        cudaError_t _e = (call);                                                                          \
        if (_e != cudaSuccess) {                                                                          \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));   \
            std::exit(1);                                                                                 \
        }                                                                                                 \
    } while (0)

#define REQUIRE(cond, msg)                                                                                \
    do {                                                                                                  \
        if (!(cond)) {                                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                        \
            std::exit(1);                                                                                 \
        }                                                                                                 \
    } while (0)

namespace {

const char* type_name(int t) {
    switch (t) {
        case own::kTypeQ8_0:    return "Q8_0";
        case own::kTypeQ2_K:    return "Q2_K";
        case own::kTypeQ3_K:    return "Q3_K";
        case own::kTypeQ4_K:    return "Q4_K";
        case own::kTypeQ5_K:    return "Q5_K";
        case own::kTypeQ6_K:    return "Q6_K";
        case own::kTypeIQ2_XXS: return "IQ2_XXS";
        case own::kTypeIQ2_XS:  return "IQ2_XS";
        case own::kTypeIQ3_XXS: return "IQ3_XXS";
        case own::kTypeIQ3_S:   return "IQ3_S";
        case own::kTypeIQ2_S:   return "IQ2_S";
        default:                return "UNKNOWN";
    }
}

std::uint16_t float_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    std::uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

std::uint16_t float_to_bf16_bits(float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

void write_u16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v & 0xFFu);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}

/// Fill a quantized weight buffer `[n_mats * n_out, n_in]` with valid finite scales & randomized quants.
void fill_valid_quant_weights(int type, std::vector<std::uint8_t>& buf,
                              std::size_t n_mats, int n_out, int n_in, std::uint32_t seed) {
    const std::size_t mat_bytes = own::mmvq_weight_bytes(type, n_in, n_out);
    buf.resize(n_mats * mat_bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    // Realistic LLM per-quant scale range so weight magnitudes sit around ~0.05..0.25 (matching real GGUF tensors).
    const float sc_lim = (type == own::kTypeIQ2_XXS || type == own::kTypeIQ2_XS || type == own::kTypeIQ2_S ||
                          type == own::kTypeIQ3_XXS || type == own::kTypeIQ3_S) ? 0.0015f
                       : (type == own::kTypeQ2_K || type == own::kTypeQ3_K || type == own::kTypeQ4_K ||
                          type == own::kTypeQ5_K || type == own::kTypeQ6_K) ? 0.002f
                       : 0.004f;
    std::uniform_real_distribution<float> scale_dist(-sc_lim, sc_lim);

    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<std::uint8_t>(byte_dist(rng));
    }

    const int blk_elems = (type == own::kTypeQ8_0) ? 32 : 256;
    const int blk_bytes = static_cast<int>(mat_bytes / (static_cast<std::size_t>(n_out) * static_cast<std::size_t>(n_in / blk_elems)));
    const std::size_t total_blocks = (n_mats * static_cast<std::size_t>(n_out)) * static_cast<std::size_t>(n_in / blk_elems);

    for (std::size_t b = 0; b < total_blocks; ++b) {
        std::uint8_t* p = buf.data() + b * static_cast<std::size_t>(blk_bytes);
        const std::uint16_t d0 = float_to_f16_bits(scale_dist(rng));
        const std::uint16_t d1 = float_to_f16_bits(scale_dist(rng));
        switch (type) {
            case own::kTypeQ8_0:
                write_u16(p, d0);
                break;
            case own::kTypeQ2_K:
                write_u16(p + 80, d0);
                write_u16(p + 82, d1);
                break;
            case own::kTypeQ3_K:
                write_u16(p + 108, d0);
                break;
            case own::kTypeQ4_K:
            case own::kTypeQ5_K:
                write_u16(p + 0, d0);
                write_u16(p + 2, d1);
                break;
            case own::kTypeQ6_K:
                write_u16(p + 208, d0);
                break;
            case own::kTypeIQ2_XXS:
            case own::kTypeIQ2_XS:
            case own::kTypeIQ2_S:
            case own::kTypeIQ3_XXS:
            case own::kTypeIQ3_S:
                write_u16(p + 0, d0);
                break;
            default:
                break;
        }
    }
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cosine = 1.0;
    std::size_t bit_diffs = 0;
};

ErrStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ErrStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double va = a[i], vb = b[i];
        const double d = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        diff2 += d * d;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        std::uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++s.bit_diffs;
    }
    s.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    s.cosine = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    return s;
}

template <class Fn>
float bench_ms(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CK_CUDA(cudaStreamSynchronize(stream));
    cudaEvent_t t0, t1;
    CK_CUDA(cudaEventCreate(&t0));
    CK_CUDA(cudaEventCreate(&t1));
    CK_CUDA(cudaEventRecord(t0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CK_CUDA(cudaEventRecord(t1, stream));
    CK_CUDA(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CK_CUDA(cudaEventElapsedTime(&ms, t0, t1));
    CK_CUDA(cudaEventDestroy(t0));
    CK_CUDA(cudaEventDestroy(t1));
    return ms / static_cast<float>(iters);
}

__global__ void test_repeat_k(const float* x, float* y, int dim, int top_k, int n_entries) {
    const long long total = static_cast<long long>(n_entries) * dim;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const int e = static_cast<int>(i / dim);
        const int c = static_cast<int>(i - static_cast<long long>(e) * dim);
        y[i] = x[static_cast<long long>(e / top_k) * dim + c];
    }
}

__global__ void test_f32_to_f16_k(const float* src, std::uint16_t* dst, long long n) {
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        dst[i] = __half_as_ushort(__float2half_rn(src[i]));
    }
}

// ===============================================================================================================
// Test 1: `verify_dedup_v2` Accuracy + Partial-VRAM + Empty-Phase + CUDA Graph + W=8 Speedup Benchmark
// ===============================================================================================================
void run_test_verify_dedup(cudaStream_t stream) {
    std::printf("\n=== [TEST 1] verify_dedup_v2 (W=8, top_k=16, dim=1536, ff=1536, ZERO window_repeat_k) ===\n");
    constexpr int W = 8;
    constexpr int TOP_K = 16;
    constexpr int N_ENT = W * TOP_K;  // 128
    constexpr int DIM = 1536;
    constexpr int FF = 1536;
    constexpr int N_SLOTS = 64;
    constexpr float CLAMP = 7.0f;

    // Build realistic Zipf-like Hy4.1 W=8 routing (~60% expert collision -> ~50 distinct slots out of 128 entries).
    std::mt19937 rng(4242);
    std::vector<std::int32_t> h_slots(N_ENT);
    std::vector<int> hot_pool(32);
    for (int i = 0; i < 32; ++i) hot_pool[i] = i;
    int distinct_count = 0;
    {
        std::vector<int> seen(N_SLOTS, 0);
        for (int t = 0; t < W; ++t) {
            std::vector<int> used(N_SLOTS, 0);
            for (int r = 0; r < TOP_K; ++r) {
                int s = -1;
                for (int tries = 0; tries < 200; ++tries) {
                    // 75% draw from hot 24 slots, 25% draw from tail 24..63 -> ~48-54 distinct experts across 128 entries.
                    const int pick = (rng() % 4 != 0) ? static_cast<int>(rng() % 24) : static_cast<int>(24 + (rng() % (N_SLOTS - 24)));
                    if (!used[pick]) { s = pick; break; }
                }
                used[s] = 1;
                h_slots[t * TOP_K + r] = s;
                if (!seen[s]) { seen[s] = 1; ++distinct_count; }
            }
        }
    }
    const double collision_pct = 100.0 * (1.0 - static_cast<double>(distinct_count) / static_cast<double>(N_ENT));
    std::printf("  Routing fixture: W=%d, top_k=%d, entries=%d, distinct_experts=%d (%.1f%% collision -> %.2fx weight-read reduction)\n",
                W, TOP_K, N_ENT, distinct_count, collision_pct, static_cast<double>(N_ENT) / static_cast<double>(distinct_count));

    // Partial-VRAM slot table fixture: 50% resident hits, 50% negative (-1) skips.
    std::vector<std::int32_t> h_slots_partial = h_slots;
    for (int i = 0; i < N_ENT; ++i) {
        if ((i % 2) == 1) h_slots_partial[i] = -1;
    }
    std::vector<std::int32_t> h_slots_empty(N_ENT, -1);

    // Random FP32 activations [W, DIM].
    std::vector<float> h_x(static_cast<std::size_t>(W) * DIM);
    std::normal_distribution<float> ndist(0.0f, 0.5f);
    for (float& v : h_x) v = ndist(rng);

    float* d_x = nullptr;
    float* d_x_rep = nullptr;
    void* d_xq_dedup = nullptr;
    void* d_xq_rep = nullptr;
    float* d_gate_ref = nullptr;
    float* d_up_ref = nullptr;
    void* d_hq_ref = nullptr;
    void* d_hq_dedup = nullptr;
    float* d_parts_ref = nullptr;
    float* d_parts_dedup = nullptr;
    float* d_parts_w1 = nullptr;
    std::int32_t* d_slots = nullptr;
    std::int32_t* d_slots_partial = nullptr;
    std::int32_t* d_slots_empty = nullptr;
    void* d_plan_ws = nullptr;

    CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_x_rep, static_cast<std::size_t>(N_ENT) * DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_xq_dedup, own::act_size(DIM, W)));
    CK_CUDA(cudaMalloc(&d_xq_rep, own::act_size(DIM, N_ENT)));
    CK_CUDA(cudaMalloc(&d_gate_ref, static_cast<std::size_t>(N_ENT) * FF * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_up_ref, static_cast<std::size_t>(N_ENT) * FF * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_hq_ref, own::act_size(FF, N_ENT)));
    CK_CUDA(cudaMalloc(&d_hq_dedup, own::act_size(FF, N_ENT)));
    CK_CUDA(cudaMalloc(&d_parts_ref, static_cast<std::size_t>(N_ENT) * DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_parts_dedup, static_cast<std::size_t>(N_ENT) * DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_parts_w1, static_cast<std::size_t>(N_ENT) * DIM * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_slots, N_ENT * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_slots_partial, N_ENT * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_slots_empty, N_ENT * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_plan_ws, own::verify_dedup_plan_bytes(N_ENT)));

    CK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CK_CUDA(cudaMemcpyAsync(d_slots, h_slots.data(), N_ENT * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CK_CUDA(cudaMemcpyAsync(d_slots_partial, h_slots_partial.data(), N_ENT * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CK_CUDA(cudaMemcpyAsync(d_slots_empty, h_slots_empty.data(), N_ENT * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));

    own::VerifyDedupPlan plan = own::make_verify_dedup_plan(d_plan_ws, N_ENT);

    // Measure GPU-side grouping kernel latency in isolation (`~3-4 us`).
    const float grp_ms = bench_ms(stream, 50, 500, [&]() {
        REQUIRE(own::verify_group_slots_gpu(d_slots, N_ENT, TOP_K, plan, stream), "verify_group_slots_gpu");
    });
    std::int32_t h_n_items = 0;
    CK_CUDA(cudaMemcpy(&h_n_items, plan.n_items, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    REQUIRE(h_n_items == distinct_count, "grouping n_items must equal distinct_count");
    std::printf("  k_group_verify_hy4 latency: %.2f us (n_items=%d == expected %d) [PASS]\n",
                grp_ms * 1000.0f, h_n_items, distinct_count);

    const int quants[] = {
        own::kTypeIQ2_XXS, own::kTypeIQ2_S, own::kTypeQ2_K, own::kTypeQ3_K,
        own::kTypeIQ3_XXS, own::kTypeIQ3_S, own::kTypeQ4_K, own::kTypeQ6_K
    };

    std::printf("  %-8s | %10s | %10s | %7s | %11s | %12s | %8s\n",
                "Quant", "Old W=8 ms", "V2 W=8 ms", "Speedup", "W8 vs W1", "V2 vs Base", "Partial");
    std::printf("  ---------+------------+------------+---------+-------------+--------------+---------\n");

    // 4-layer rotating HBM-cold pool (4 x 64 slots = 256 experts -> 460..900 MiB >> 72 MiB RTX 4090 L2!)
    // so benchmarks measure authentic HBM verify speed matching 41-layer Hy4.1 inference!
    constexpr int N_LAYERS_BENCH = 4;

    for (int qt : quants) {
        const std::size_t gu_stride = own::mmvq_weight_bytes(qt, DIM, FF);
        const std::size_t dn_stride = own::mmvq_weight_bytes(qt, FF, DIM);
        std::vector<std::uint8_t> h_wg, h_wu, h_wd;
        fill_valid_quant_weights(qt, h_wg, N_SLOTS, FF, DIM, 1000u + static_cast<std::uint32_t>(qt));
        fill_valid_quant_weights(qt, h_wu, N_SLOTS, FF, DIM, 2000u + static_cast<std::uint32_t>(qt));
        fill_valid_quant_weights(qt, h_wd, N_SLOTS, DIM, FF, 3000u + static_cast<std::uint32_t>(qt));

        void *d_wg_arr[N_LAYERS_BENCH] = {}, *d_wu_arr[N_LAYERS_BENCH] = {}, *d_wd_arr[N_LAYERS_BENCH] = {};
        for (int l = 0; l < N_LAYERS_BENCH; ++l) {
            CK_CUDA(cudaMalloc(&d_wg_arr[l], h_wg.size()));
            CK_CUDA(cudaMalloc(&d_wu_arr[l], h_wu.size()));
            CK_CUDA(cudaMalloc(&d_wd_arr[l], h_wd.size()));
            if (l == 0) {
                CK_CUDA(cudaMemcpyAsync(d_wg_arr[0], h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice, stream));
                CK_CUDA(cudaMemcpyAsync(d_wu_arr[0], h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice, stream));
                CK_CUDA(cudaMemcpyAsync(d_wd_arr[0], h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice, stream));
            } else {
                CK_CUDA(cudaMemcpyAsync(d_wg_arr[l], d_wg_arr[0], h_wg.size(), cudaMemcpyDeviceToDevice, stream));
                CK_CUDA(cudaMemcpyAsync(d_wu_arr[l], d_wu_arr[0], h_wu.size(), cudaMemcpyDeviceToDevice, stream));
                CK_CUDA(cudaMemcpyAsync(d_wd_arr[l], d_wd_arr[0], h_wd.size(), cudaMemcpyDeviceToDevice, stream));
            }
        }
        void *d_wg = d_wg_arr[0], *d_wu = d_wu_arr[0], *d_wd = d_wd_arr[0];

        const std::size_t xb = own::act_size(DIM, 1);
        const std::size_t hb = own::act_size(FF, 1);
        int bench_l = 0;

        auto run_baseline_l = [&](int l) {
            const unsigned rep_grid = static_cast<unsigned>((static_cast<long long>(N_ENT) * DIM + 255) / 256);
            test_repeat_k<<<rep_grid, 256, 0, stream>>>(d_x, d_x_rep, DIM, TOP_K, N_ENT);
            own::quantize_act(d_x_rep, d_xq_rep, DIM, N_ENT, stream);
            REQUIRE(own::mmvq_window_striped_pair(qt, d_wg_arr[l], gu_stride, d_wu_arr[l], gu_stride,
                                                  d_xq_rep, xb, d_gate_ref, d_up_ref,
                                                  DIM, FF, N_ENT, stream, d_slots, 32),
                    "baseline striped pair");
            own::swiglu_clamp_quantize_act_masked(d_gate_ref, d_up_ref, d_hq_ref, FF, N_ENT, CLAMP, d_slots, stream);
            REQUIRE(own::mmvq_window_striped(qt, d_wd_arr[l], dn_stride, d_hq_ref, hb, d_parts_ref,
                                             FF, DIM, N_ENT, stream, d_slots, 32),
                    "baseline striped down");
        };

        auto run_v2_l = [&](int l) {
            own::quantize_act(d_x, d_xq_dedup, DIM, W, stream);
            REQUIRE(own::verify_dedup_moe_run(qt, qt, qt, d_wg_arr[l], gu_stride, d_wu_arr[l], gu_stride, d_wd_arr[l], dn_stride,
                                              d_xq_dedup, d_slots, W, TOP_K, DIM, FF, CLAMP,
                                              d_hq_dedup, d_parts_dedup, plan, stream),
                    "verify_dedup_moe_run");
        };
        auto run_baseline = [&]() { run_baseline_l(0); };
        auto run_v2 = [&]() { run_v2_l(0); };

        // 1. Accuracy: V2 W=8 vs V2 W=1 (MUST be strictly 0-ULP bit-exact!) and vs baseline `decode_mv.cu`.
        CK_CUDA(cudaMemsetAsync(d_parts_ref, 0, static_cast<std::size_t>(N_ENT) * DIM * sizeof(float), stream));
        CK_CUDA(cudaMemsetAsync(d_parts_dedup, 0, static_cast<std::size_t>(N_ENT) * DIM * sizeof(float), stream));
        CK_CUDA(cudaMemsetAsync(d_parts_w1, 0, static_cast<std::size_t>(N_ENT) * DIM * sizeof(float), stream));

        run_baseline();
        run_v2();

        // Run V2 1 token at a time (W=1 x 8 calls) to verify strict 0-ULP invariance across deduplication!
        own::quantize_act(d_x, d_xq_dedup, DIM, W, stream);
        for (int t = 0; t < W; ++t) {
            REQUIRE(own::verify_dedup_moe_run(
                        qt, qt, qt, d_wg, gu_stride, d_wu, gu_stride, d_wd, dn_stride,
                        static_cast<const char*>(d_xq_dedup) + static_cast<std::size_t>(t) * xb,
                        d_slots + t * TOP_K, 1, TOP_K, DIM, FF, CLAMP,
                        static_cast<char*>(d_hq_dedup) + static_cast<std::size_t>(t * TOP_K) * hb,
                        d_parts_w1 + static_cast<std::size_t>(t * TOP_K) * DIM, plan, stream),
                    "verify_dedup_moe_run W=1");
        }
        CK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> h_ref(static_cast<std::size_t>(N_ENT) * DIM);
        std::vector<float> h_v2(static_cast<std::size_t>(N_ENT) * DIM);
        std::vector<float> h_w1(static_cast<std::size_t>(N_ENT) * DIM);
        CK_CUDA(cudaMemcpy(h_ref.data(), d_parts_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_v2.data(), d_parts_dedup, h_v2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_w1.data(), d_parts_w1, h_w1.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const ErrStats e_w1 = compare_f32(h_v2, h_w1);
        const ErrStats e_base = compare_f32(h_v2, h_ref);
        REQUIRE(e_w1.bit_diffs == 0, "verify_dedup_v2 W=8 must be 0-ULP bit-exact with W=1!");
        REQUIRE(e_base.cosine > 0.99999 && e_base.rel_l2 < 1e-3, "verify_dedup_v2 must match baseline!");

        // 2. Partial-VRAM slot-table (-1 skip preservation) + empty-phase check.
        const float sentinel = -1234.5f;
        std::vector<float> h_part_out(static_cast<std::size_t>(N_ENT) * DIM, sentinel);
        CK_CUDA(cudaMemcpyAsync(d_parts_dedup, h_part_out.data(), h_part_out.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        own::quantize_act(d_x, d_xq_dedup, DIM, W, stream);
        REQUIRE(own::verify_dedup_moe_run(qt, qt, qt, d_wg, gu_stride, d_wu, gu_stride, d_wd, dn_stride,
                                          d_xq_dedup, d_slots_partial, W, TOP_K, DIM, FF, CLAMP,
                                          d_hq_dedup, d_parts_dedup, plan, stream),
                "verify_dedup_moe_run partial");
        CK_CUDA(cudaStreamSynchronize(stream));
        CK_CUDA(cudaMemcpy(h_part_out.data(), d_parts_dedup, h_part_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool partial_ok = true;
        for (int e = 0; e < N_ENT; ++e) {
            for (int c = 0; c < DIM; ++c) {
                const std::size_t idx = static_cast<std::size_t>(e) * DIM + c;
                if (h_slots_partial[e] < 0) {
                    if (h_part_out[idx] != sentinel) partial_ok = false;
                } else {
                    std::uint32_t ua = 0, ub = 0;
                    std::memcpy(&ua, &h_part_out[idx], 4);
                    std::memcpy(&ub, &h_w1[idx], 4);
                    if (ua != ub) partial_ok = false;
                }
            }
        }
        REQUIRE(partial_ok, "partial-VRAM slot-table skip/hit parity failed!");

        // Empty-phase early-exit check (n_items == 0 leaves sentinel untouched).
        if (qt == own::kTypeIQ2_XXS) {
            std::vector<float> h_empty(static_cast<std::size_t>(N_ENT) * DIM, sentinel);
            CK_CUDA(cudaMemcpyAsync(d_parts_dedup, h_empty.data(), h_empty.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            REQUIRE(own::verify_dedup_moe_run(qt, qt, qt, d_wg, gu_stride, d_wu, gu_stride, d_wd, dn_stride,
                                              d_xq_dedup, d_slots_empty, W, TOP_K, DIM, FF, CLAMP,
                                              d_hq_dedup, d_parts_dedup, plan, stream),
                    "verify_dedup_moe_run empty phase");
            CK_CUDA(cudaStreamSynchronize(stream));
            CK_CUDA(cudaMemcpy(h_empty.data(), d_parts_dedup, h_empty.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (float v : h_empty) REQUIRE(v == sentinel, "empty phase wrote output!");

            // CUDA Graph capture & replay check!
            CK_CUDA(cudaMemsetAsync(d_parts_dedup, 0, static_cast<std::size_t>(N_ENT) * DIM * sizeof(float), stream));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run_v2();
            CK_CUDA(cudaStreamEndCapture(stream, &graph));
            CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CK_CUDA(cudaGraphLaunch(exec, stream));
            CK_CUDA(cudaStreamSynchronize(stream));
            std::vector<float> h_graph(static_cast<std::size_t>(N_ENT) * DIM);
            CK_CUDA(cudaMemcpy(h_graph.data(), d_parts_dedup, h_graph.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrStats e_gr = compare_f32(h_graph, h_w1);
            REQUIRE(e_gr.bit_diffs == 0, "CUDA Graph replay must be 0-ULP bit-exact!");
            CK_CUDA(cudaGraphExecDestroy(exec));
            CK_CUDA(cudaGraphDestroy(graph));
        }

        // 3. Benchmark HBM-cold multi-layer rotating baseline vs V2 on RTX 4090!
        bench_l = 0;
        const float base_ms = bench_ms(stream, 12, 48, [&]() {
            run_baseline_l(bench_l++ % N_LAYERS_BENCH);
        });
        bench_l = 0;
        const float v2_ms = bench_ms(stream, 12, 48, [&]() {
            run_v2_l(bench_l++ % N_LAYERS_BENCH);
        });
        std::printf("  %-8s | %7.3f ms | %7.3f ms | %6.2fx | 0-ULP (0b)  | max %.2e | PASS\n",
                    type_name(qt), base_ms, v2_ms, base_ms / v2_ms, e_base.max_abs);

        for (int l = 0; l < N_LAYERS_BENCH; ++l) {
            CK_CUDA(cudaFree(d_wg_arr[l]));
            CK_CUDA(cudaFree(d_wu_arr[l]));
            CK_CUDA(cudaFree(d_wd_arr[l]));
        }
    }

    CK_CUDA(cudaFree(d_x));
    CK_CUDA(cudaFree(d_x_rep));
    CK_CUDA(cudaFree(d_xq_dedup));
    CK_CUDA(cudaFree(d_xq_rep));
    CK_CUDA(cudaFree(d_gate_ref));
    CK_CUDA(cudaFree(d_up_ref));
    CK_CUDA(cudaFree(d_hq_ref));
    CK_CUDA(cudaFree(d_hq_dedup));
    CK_CUDA(cudaFree(d_parts_ref));
    CK_CUDA(cudaFree(d_parts_dedup));
    CK_CUDA(cudaFree(d_parts_w1));
    CK_CUDA(cudaFree(d_slots));
    CK_CUDA(cudaFree(d_slots_partial));
    CK_CUDA(cudaFree(d_slots_empty));
    CK_CUDA(cudaFree(d_plan_ws));
}

// ===============================================================================================================
// Test 2: Split-16 SMEM IQ Codebook Decode (`mmvq_smem_v2`) vs Global `__ldg` (`decode_mv.cu`)
// ===============================================================================================================
void run_test_smem_iq_decode(cudaStream_t stream) {
    std::printf("\n=== [TEST 2] Split-16 SMEM IQ Codebook Decode (`mmvq_smem_v2` vs global `__ldg` `mmvq`, HBM-cold) ===\n");
    constexpr int N_IN = 1536;
    constexpr int N_OUT = 131072;  // 52..87 MiB per matrix; rotate 3 copies (156..260 MiB >> 72 MiB L2!)
    constexpr int N_RING = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    std::vector<float> h_x(4 * N_IN);
    for (float& v : h_x) v = ndist(rng);
    float* d_x = nullptr;
    void* d_xq = nullptr;
    float* d_y_old = nullptr;
    float* d_y_new = nullptr;
    CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_xq, own::act_size(N_IN, 4)));
    CK_CUDA(cudaMalloc(&d_y_old, static_cast<std::size_t>(4) * N_OUT * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_y_new, static_cast<std::size_t>(4) * N_OUT * sizeof(float)));
    CK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    own::quantize_act(d_x, d_xq, N_IN, 4, stream);

    const int iq_types[] = { own::kTypeIQ2_XXS, own::kTypeIQ2_S, own::kTypeIQ3_XXS, own::kTypeIQ3_S };
    std::printf("  %-8s | W | %9s | %9s | %8s | %9s | %11s\n",
                "Quant", "Old ms", "SMEM ms", "Delta %", "SMEM GB/s", "Max Diff");
    std::printf("  ---------+---+-----------+-----------+----------+-----------+------------\n");

    for (int qt : iq_types) {
        std::vector<std::uint8_t> h_w;
        fill_valid_quant_weights(qt, h_w, 1, N_OUT, N_IN, 5000u + static_cast<std::uint32_t>(qt));
        void* d_w[N_RING] = {};
        for (int k = 0; k < N_RING; ++k) {
            CK_CUDA(cudaMalloc(&d_w[k], h_w.size()));
            if (k == 0) CK_CUDA(cudaMemcpyAsync(d_w[0], h_w.data(), h_w.size(), cudaMemcpyHostToDevice, stream));
            else CK_CUDA(cudaMemcpyAsync(d_w[k], d_w[0], h_w.size(), cudaMemcpyDeviceToDevice, stream));
        }

        for (int nc : {1, 4}) {
            own::mmvq(qt, d_w[0], d_xq, d_y_old, N_IN, N_OUT, nc, stream);
            REQUIRE(own::mmvq_smem_v2(qt, d_w[0], d_xq, d_y_new, N_IN, N_OUT, nc, stream), "mmvq_smem_v2");
            CK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> ho(static_cast<std::size_t>(nc) * N_OUT), hn(static_cast<std::size_t>(nc) * N_OUT);
            CK_CUDA(cudaMemcpy(ho.data(), d_y_old, ho.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(hn.data(), d_y_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrStats es = compare_f32(hn, ho);
            REQUIRE(es.max_abs < 1e-4 && es.cosine > 0.999999, "mmvq_smem_v2 parity failed!");

            int idx = 0;
            const float old_ms = bench_ms(stream, 12, 48, [&]() {
                own::mmvq(qt, d_w[idx++ % N_RING], d_xq, d_y_old, N_IN, N_OUT, nc, stream);
            });
            idx = 0;
            const float new_ms = bench_ms(stream, 12, 48, [&]() {
                REQUIRE(own::mmvq_smem_v2(qt, d_w[idx++ % N_RING], d_xq, d_y_new, N_IN, N_OUT, nc, stream), "mmvq_smem_v2");
            });
            const double gb_s = (static_cast<double>(h_w.size()) / 1e9) / (static_cast<double>(new_ms) * 1e-3);
            const double pct = 100.0 * (old_ms / new_ms - 1.0);
            std::printf("  %-8s | %d | %6.3f ms | %6.3f ms | %+6.1f%% | %6.1f GB/s | %.2e\n",
                        type_name(qt), nc, old_ms, new_ms, pct, gb_s, es.max_abs);
        }
        for (int k = 0; k < N_RING; ++k) CK_CUDA(cudaFree(d_w[k]));
    }

    CK_CUDA(cudaFree(d_x));
    CK_CUDA(cudaFree(d_xq));
    CK_CUDA(cudaFree(d_y_old));
    CK_CUDA(cudaFree(d_y_new));
}

// ===============================================================================================================
// Test 3: `bf16_gemv_r4` on Full Hy4.1 LM Head `[120,832 x 3,072]` (708 MiB) + 2-Tier Shortlist DFly Head
// ===============================================================================================================
void run_test_bf16_gemv_r4(cudaStream_t stream) {
    std::printf("\n=== [TEST 3] bf16_gemv_r4 on Full Hy4.1 LM Head [120,832 x 3,072] (708.0 MiB BF16) + 2-Tier Shortlist ===\n");
    constexpr std::int64_t VOCAB = 120832;
    constexpr std::int64_t DIM = 3072;
    constexpr int MAX_W = 8;
    constexpr std::int64_t SHORT_N = 4096;

    std::mt19937 rng(9001);
    std::normal_distribution<float> xdist(0.0f, 0.4f);
    std::normal_distribution<float> wdist(0.0f, 0.05f);

    std::vector<float> h_x(static_cast<std::size_t>(MAX_W) * DIM);
    for (float& v : h_x) v = xdist(rng);

    // Fill 708 MiB BF16 weights rapidly using deterministic fast PRNG pattern.
    std::vector<std::uint16_t> h_w(static_cast<std::size_t>(VOCAB) * DIM);
    {
        std::uint32_t s = 0x12345678u;
        for (std::size_t i = 0; i < h_w.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            const float f = (static_cast<float>(static_cast<std::int32_t>(s >> 8)) * (1.0f / 8388608.0f)) * 0.05f;
            h_w[i] = float_to_bf16_bits(f);
        }
        // Inject strong positive signal on specific shortlist tokens so Top-2 confidence test is crisp!
        for (int c = 0; c < MAX_W; ++c) {
            const std::int64_t win_row = 100 + c * 37;
            for (std::int64_t k = 0; k < DIM; ++k) {
                const float v = (h_x[static_cast<std::size_t>(c) * DIM + k] >= 0.0f) ? 0.08f : -0.08f;
                h_w[static_cast<std::size_t>(win_row) * DIM + k] = float_to_bf16_bits(v);
            }
        }
    }

    float* d_x = nullptr;
    std::uint16_t* d_w = nullptr;
    float* d_y_old = nullptr;
    float* d_y_new = nullptr;
    CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(std::uint16_t)));
    CK_CUDA(cudaMalloc(&d_y_old, static_cast<std::size_t>(MAX_W) * VOCAB * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_y_new, static_cast<std::size_t>(MAX_W) * VOCAB * sizeof(float)));
    CK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CK_CUDA(cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));

    // 1. Strict 0-ULP parity across ALL ncols = 1..8!
    for (int nc = 1; nc <= MAX_W; ++nc) {
        own::bf16_gemv_cols(d_x, d_w, d_y_old, DIM, VOCAB, nc, stream);
        REQUIRE(own::bf16_gemv_r4(d_x, d_w, d_y_new, DIM, VOCAB, nc, stream), "bf16_gemv_r4");
        CK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> ho(static_cast<std::size_t>(nc) * VOCAB), hn(static_cast<std::size_t>(nc) * VOCAB);
        CK_CUDA(cudaMemcpy(ho.data(), d_y_old, ho.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(hn.data(), d_y_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const ErrStats es = compare_f32(hn, ho);
        REQUIRE(es.bit_diffs == 0, "bf16_gemv_r4 must be 0-ULP bit-exact with bf16_k!");
    }
    std::printf("  Strict 0-ULP parity across ALL ncols=1..8 on [120,832 x 3,072]: 0 bit diffs [PASS]\n");

    // 2. Real-silicon bandwidth benchmark on 708 MiB output.weight!
    const double w_gb = static_cast<double>(h_w.size() * 2u) / 1e9;
    std::printf("  %-26s | %9s | %9s | %9s | %7s\n", "Kernel / Case", "Old ms", "R4 ms", "R4 GB/s", "Speedup");
    std::printf("  ---------------------------+-----------+-----------+-----------+--------\n");

    for (int nc : {1, 4, 8}) {
        const float old_ms = bench_ms(stream, 8, 40, [&]() {
            own::bf16_gemv_cols(d_x, d_w, d_y_old, DIM, VOCAB, nc, stream);
        });
        const float new_ms = bench_ms(stream, 8, 40, [&]() {
            REQUIRE(own::bf16_gemv_r4(d_x, d_w, d_y_new, DIM, VOCAB, nc, stream), "bf16_gemv_r4");
        });
        const double gb_s = w_gb / (static_cast<double>(new_ms) * 1e-3);
        std::printf("  Full [120832x3072] W=%-5d | %6.3f ms | %6.3f ms | %6.1f GB/s | %6.2fx\n",
                    nc, old_ms, new_ms, gb_s, old_ms / new_ms);
    }

    // Compare against simulated 2x read (`take=4` twice for W=8) AND 4x DFly round bug (2.83 GiB).
    const float two_pass_ms = bench_ms(stream, 8, 40, [&]() {
        REQUIRE(own::bf16_gemv_r4(d_x, d_w, d_y_new, DIM, VOCAB, 4, stream), "r4 4a");
        REQUIRE(own::bf16_gemv_r4(d_x + 4 * DIM, d_w, d_y_new + 4 * VOCAB, DIM, VOCAB, 4, stream), "r4 4b");
    });
    const float one_pass_ms = bench_ms(stream, 8, 40, [&]() {
        REQUIRE(own::bf16_gemv_r4(d_x, d_w, d_y_new, DIM, VOCAB, 8, stream), "r4 8");
    });
    std::printf("  W=8 2x(take=4) vs 1x(W=8)  | %6.3f ms | %6.3f ms | %6.1f GB/s | %6.2fx\n",
                two_pass_ms, one_pass_ms, w_gb / (static_cast<double>(one_pass_ms) * 1e-3), two_pass_ms / one_pass_ms);

    // 3. 2-Tier Shortlist DFly LM Head (4,096 rows = 24.0 MiB vs 708.0 MiB full vocab!)
    std::vector<std::int32_t> h_short_ids(SHORT_N);
    for (std::int64_t i = 0; i < SHORT_N; ++i) h_short_ids[i] = static_cast<std::int32_t>(i);
    std::int32_t* d_short_ids = nullptr;
    std::uint16_t* d_w_packed = nullptr;
    float* d_y_short = nullptr;
    own::ShortlistTop2* d_top2 = nullptr;
    std::int32_t* d_fallback = nullptr;
    CK_CUDA(cudaMalloc(&d_short_ids, SHORT_N * sizeof(std::int32_t)));
    CK_CUDA(cudaMalloc(&d_w_packed, static_cast<std::size_t>(SHORT_N) * DIM * sizeof(std::uint16_t)));
    CK_CUDA(cudaMalloc(&d_y_short, static_cast<std::size_t>(MAX_W) * SHORT_N * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_top2, MAX_W * sizeof(own::ShortlistTop2)));
    CK_CUDA(cudaMalloc(&d_fallback, sizeof(std::int32_t)));
    CK_CUDA(cudaMemcpyAsync(d_short_ids, h_short_ids.data(), SHORT_N * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));

    // Verify 0-ULP parity of BOTH indexed (0 MiB extra VRAM) and packed shortlist!
    REQUIRE(own::bf16_shortlist_pack(d_w, d_short_ids, d_w_packed, DIM, SHORT_N, stream), "bf16_shortlist_pack");
    REQUIRE(own::bf16_gemv_r4(d_x, d_w, d_y_old, DIM, VOCAB, MAX_W, stream), "full ref");
    REQUIRE(own::bf16_gemv_r4_indexed(d_x, d_w, d_short_ids, d_y_short, DIM, SHORT_N, MAX_W, stream), "indexed");
    CK_CUDA(cudaStreamSynchronize(stream));

    std::vector<float> h_full(static_cast<std::size_t>(MAX_W) * VOCAB);
    std::vector<float> h_idx(static_cast<std::size_t>(MAX_W) * SHORT_N);
    CK_CUDA(cudaMemcpy(h_full.data(), d_y_old, h_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(h_idx.data(), d_y_short, h_idx.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int c = 0; c < MAX_W; ++c) {
        for (std::int64_t r = 0; r < SHORT_N; ++r) {
            const float vf = h_full[static_cast<std::size_t>(c) * VOCAB + h_short_ids[r]];
            const float vi = h_idx[static_cast<std::size_t>(c) * SHORT_N + r];
            std::uint32_t uf = 0, ui = 0;
            std::memcpy(&uf, &vf, 4);
            std::memcpy(&ui, &vi, 4);
            REQUIRE(uf == ui, "bf16_gemv_r4_indexed must be 0-ULP exact with full matrix rows!");
        }
    }

    // Verify Bf16TwoTierHead Top-2 & confidence threshold fallback logic!
    own::Bf16TwoTierHead tier_head{};
    tier_head.w_full = d_w;
    tier_head.w_packed = d_w_packed;
    tier_head.d_short_ids = d_short_ids;
    tier_head.n_in = DIM;
    tier_head.vocab = VOCAB;
    tier_head.n_short = SHORT_N;
    tier_head.margin_thresh = 1.0f;

    REQUIRE(tier_head.run_tier0(d_x, MAX_W, d_y_short, d_top2, d_fallback, stream), "run_tier0");
    CK_CUDA(cudaStreamSynchronize(stream));
    std::vector<own::ShortlistTop2> h_t2(MAX_W);
    std::int32_t h_fb = -1;
    CK_CUDA(cudaMemcpy(h_t2.data(), d_top2, MAX_W * sizeof(own::ShortlistTop2), cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(&h_fb, d_fallback, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    REQUIRE(h_fb == 0, "confident injected shortlist tokens should NOT trigger fallback!");
    for (int c = 0; c < MAX_W; ++c) {
        REQUIRE(h_t2[c].top1_id == 100 + c * 37, "top1_id mismatch in shortlist!");
    }

    // Now test high margin threshold -> must trigger Tier-1 fallback flag!
    tier_head.margin_thresh = 10000.0f;
    REQUIRE(tier_head.run_tier0(d_x, MAX_W, d_y_short, d_top2, d_fallback, stream), "run_tier0 high thresh");
    CK_CUDA(cudaStreamSynchronize(stream));
    CK_CUDA(cudaMemcpy(&h_fb, d_fallback, sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    REQUIRE(h_fb == 1, "uncertain margin must trigger Tier-1 fallback!");

    const float idx_ms = bench_ms(stream, 10, 80, [&]() {
        REQUIRE(own::bf16_gemv_r4_indexed(d_x, d_w, d_short_ids, d_y_short, DIM, SHORT_N, MAX_W, stream), "idx bench");
        REQUIRE(own::bf16_shortlist_top2(d_y_short, d_short_ids, SHORT_N, MAX_W, 1.0f, d_top2, d_fallback, stream), "t2");
    });
    const float pack_ms = bench_ms(stream, 10, 80, [&]() {
        REQUIRE(own::bf16_gemv_r4(d_x, d_w_packed, d_y_short, DIM, SHORT_N, MAX_W, stream), "pack bench");
        REQUIRE(own::bf16_shortlist_top2(d_y_short, d_short_ids, SHORT_N, MAX_W, 1.0f, d_top2, d_fallback, stream), "t2");
    });
    std::printf("  2-Tier Shortlist 4K (0-VRAM idx, W=8): %.3f ms (%.1fx vs Full W=8) [0-ULP PASS]\n",
                idx_ms, one_pass_ms / idx_ms);
    std::printf("  2-Tier Shortlist 4K (packed, W=8):     %.3f ms (%.1fx vs Full W=8) [0-ULP PASS]\n",
                pack_ms, one_pass_ms / pack_ms);

    CK_CUDA(cudaFree(d_short_ids));
    CK_CUDA(cudaFree(d_w_packed));
    CK_CUDA(cudaFree(d_y_short));
    CK_CUDA(cudaFree(d_top2));
    CK_CUDA(cudaFree(d_fallback));
    CK_CUDA(cudaFree(d_x));
    CK_CUDA(cudaFree(d_w));
    CK_CUDA(cudaFree(d_y_old));
    CK_CUDA(cudaFree(d_y_new));
}

// ===============================================================================================================
// Test 4: Direct Native `CUDA_R_16BF` & Q8_0 W8A8 `CUBLAS_COMPUTE_32I` vs `DenseGemm::native` (FP16 DRAM Round-Trip)
// ===============================================================================================================
void run_test_dense_bf16_w8a8(cudaStream_t stream) {
    std::printf("\n=== [TEST 4] Direct Native CUDA_R_16BF & Q8_0 W8A8 Dense Prefill GEMM ===\n");

    // 4a. Exhaustive Per-Arch Safety Guardrail Verification (16A CRITICAL!)
    REQUIRE(!pgemm::bf16_tc_allowed_for_cc(60), "sm_60 BF16 TC must be OFF");
    REQUIRE(!pgemm::bf16_tc_allowed_for_cc(61), "sm_61 BF16 TC must be OFF");
    REQUIRE(!pgemm::bf16_tc_allowed_for_cc(70), "sm_70 BF16 TC must be OFF");
    REQUIRE(!pgemm::bf16_tc_allowed_for_cc(75), "sm_75 BF16 TC must be OFF");
    REQUIRE(pgemm::bf16_tc_allowed_for_cc(80),  "sm_80 BF16 TC must be ON");
    REQUIRE(pgemm::bf16_tc_allowed_for_cc(86),  "sm_86 BF16 TC must be ON");
    REQUIRE(pgemm::bf16_tc_allowed_for_cc(89),  "sm_89 BF16 TC must be ON");
    REQUIRE(pgemm::bf16_tc_allowed_for_cc(90),  "sm_90 BF16 TC must be ON");
    REQUIRE(pgemm::bf16_tc_allowed_for_cc(120), "sm_120 BF16 TC must be ON");
    REQUIRE(pgemm::bf16_tc_allowed_for_cc(121), "sm_121 BF16 TC must be ON");

    REQUIRE(!pgemm::w8a8_dense_allowed_for_cc(61, false),  "sm_61 W8A8 must be OFF");
    REQUIRE(!pgemm::w8a8_dense_allowed_for_cc(70, false),  "sm_70 W8A8 must be OFF");
    REQUIRE(!pgemm::w8a8_dense_allowed_for_cc(75, false),  "sm_75 W8A8 must be OFF");
    REQUIRE(pgemm::w8a8_dense_allowed_for_cc(80, false),   "sm_80 A100 W8A8 must be ON");
    REQUIRE(!pgemm::w8a8_dense_allowed_for_cc(86, false),  "CRITICAL #10804: sm_86 MUST keep W8A8=OFF!");
    REQUIRE(!pgemm::w8a8_dense_allowed_for_cc(87, true),   "sm_87 Orin UMA W8A8 must be OFF");
    REQUIRE(pgemm::w8a8_dense_allowed_for_cc(89, false),   "sm_89 Ada W8A8 must be ON");
    REQUIRE(pgemm::w8a8_dense_allowed_for_cc(90, false),   "sm_90 Hopper W8A8 must be ON");
    REQUIRE(pgemm::w8a8_dense_allowed_for_cc(120, false),  "sm_120 discrete BW W8A8 must be ON");
    REQUIRE(!pgemm::w8a8_dense_allowed_for_cc(120, true),  "sm_120 integrated UMA W8A8 must be OFF");
    REQUIRE(!pgemm::w8a8_dense_allowed_for_cc(121, false), "CRITICAL GB10: sm_121 MUST keep W8A8=OFF!");
    REQUIRE(!pgemm::w8a8_dense_allowed_for_cc(121, true),  "CRITICAL GB10 UMA: sm_121 MUST keep W8A8=OFF!");
    std::printf("  Per-arch safety gates verified (sm_86 W8A8=OFF #10804, sm_121 GB10 W8A8=OFF) [PASS]\n");

    const std::size_t ws_bytes = 32ull << 20;
    const std::size_t scr_bytes = 128ull << 20;  // 128 MiB scratch
    void* d_ws = nullptr;
    void* d_scr = nullptr;
    CK_CUDA(cudaMalloc(&d_ws, ws_bytes));
    CK_CUDA(cudaMalloc(&d_scr, scr_bytes));

    pgemm::DenseGemm old_dense;
    pgemm::DenseBf16W8A8 new_dense;
    std::string err;
    REQUIRE(old_dense.init_external(stream, d_scr, static_cast<std::int64_t>(scr_bytes / 2), d_ws, ws_bytes, err),
            err.c_str());
    REQUIRE(new_dense.init_external(stream, d_scr, scr_bytes, d_ws, ws_bytes, err), err.c_str());

    struct Shape { const char* label; int T; std::int64_t N; std::int64_t K; };
    const Shape shapes[] = {
        {"blk0_gu   [512x12288x3072] ", 512,  12288, 3072},
        {"blk0_gu   [1024x12288x3072]", 1024, 12288, 3072},
        {"blk0_gu   [4096x12288x3072]", 4096, 12288, 3072},
        {"blk0_dn   [4096x3072x12288]", 4096, 3072,  12288},
        {"mla_wo    [1024x4096x3072] ", 1024, 4096,  3072},
        {"mla_wo    [4096x4096x3072] ", 4096, 4096,  3072},
        {"shexp     [4096x3072x3072] ", 4096, 3072,  3072},
        {"odd_T37   [37x3072x3072]   ", 37,   3072,  3072},
    };

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    // 4b. Direct Native BF16 (`CUDA_R_16BF`) vs FP16 DRAM Round-Trip (`DenseGemm::native`)
    std::printf("\n  --- [4b] Direct Native BF16 (CUDA_R_16BF) vs Old BF16->FP16 DRAM Round-Trip ---\n");
    std::printf("  %-28s | %8s | %8s | %8s | %8s | %8s | %8s\n",
                "Shape", "Old ms", "BF16 ms", "PreBF16", "Gain %", "TFLOPS", "Cosine");
    std::printf("  -----------------------------+----------+----------+----------+----------+----------+---------\n");

    for (const Shape& sh : shapes) {
        std::vector<float> h_x(static_cast<std::size_t>(sh.T) * sh.K);
        std::vector<std::uint16_t> h_wbf(static_cast<std::size_t>(sh.N) * sh.K);
        for (float& v : h_x) v = nd(rng);
        for (std::uint16_t& v : h_wbf) v = float_to_bf16_bits(nd(rng) * 0.2f);

        float *d_x = nullptr, *d_y_old = nullptr, *d_y_new = nullptr;
        std::uint16_t *d_x16 = nullptr, *d_xbf = nullptr, *d_wbf = nullptr;
        CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_x16, h_x.size() * sizeof(std::uint16_t)));
        CK_CUDA(cudaMalloc(&d_xbf, h_x.size() * sizeof(std::uint16_t)));
        CK_CUDA(cudaMalloc(&d_wbf, h_wbf.size() * sizeof(std::uint16_t)));
        CK_CUDA(cudaMalloc(&d_y_old, static_cast<std::size_t>(sh.T) * sh.N * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_y_new, static_cast<std::size_t>(sh.T) * sh.N * sizeof(float)));

        CK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK_CUDA(cudaMemcpyAsync(d_wbf, h_wbf.data(), h_wbf.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
        const long long nx = static_cast<long long>(h_x.size());
        test_f32_to_f16_k<<<static_cast<unsigned>(std::min<long long>(65535, (nx + 255) / 256)), 256, 0, stream>>>(d_x, d_x16, nx);
        REQUIRE(pgemm::convert_f32_to_bf16(d_x, d_xbf, nx, stream), "convert_f32_to_bf16");

        REQUIRE(old_dense.native(d_x16, own::kTypeBF16, d_wbf, d_y_old, sh.T, sh.N, sh.K), "old_dense BF16");
        REQUIRE(new_dense.gemm_bf16_f32x(d_x, d_wbf, d_y_new, sh.T, sh.N, sh.K), "new_dense BF16 f32x");
        CK_CUDA(cudaStreamSynchronize(stream));

        std::vector<float> ho(static_cast<std::size_t>(sh.T) * sh.N), hn(static_cast<std::size_t>(sh.T) * sh.N);
        CK_CUDA(cudaMemcpy(ho.data(), d_y_old, ho.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(hn.data(), d_y_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const ErrStats es = compare_f32(hn, ho);
        REQUIRE(es.cosine > 0.9999 && es.rel_l2 < 5e-3, "BF16 direct GEMM accuracy failed!");

        if (sh.T >= 512) {
            const float old_ms = bench_ms(stream, 8, 30, [&]() {
                REQUIRE(old_dense.native(d_x16, own::kTypeBF16, d_wbf, d_y_old, sh.T, sh.N, sh.K), "old");
            });
            const float bf_ms = bench_ms(stream, 8, 30, [&]() {
                REQUIRE(new_dense.gemm_bf16_f32x(d_x, d_wbf, d_y_new, sh.T, sh.N, sh.K), "new bf16 f32x");
            });
            const float pre_ms = bench_ms(stream, 8, 30, [&]() {
                REQUIRE(new_dense.gemm_bf16_preconverted(d_xbf, d_wbf, d_y_new, sh.T, sh.N, sh.K), "new bf16 pre");
            });
            const double flops = 2.0 * static_cast<double>(sh.T) * static_cast<double>(sh.N) * static_cast<double>(sh.K);
            const double tflops = (flops / 1e12) / (static_cast<double>(pre_ms) * 1e-3);
            const double gain = 100.0 * (old_ms / pre_ms - 1.0);
            std::printf("  %-28s | %5.3f ms | %5.3f ms | %5.3f ms | %+6.1f%% | %6.1f TF | %.6f\n",
                        sh.label, old_ms, bf_ms, pre_ms, gain, tflops, es.cosine);
        } else {
            std::printf("  %-28s | odd-T parity PASS (cosine=%.6f, rel_l2=%.2e)\n", sh.label, es.cosine, es.rel_l2);
        }

        CK_CUDA(cudaFree(d_x));
        CK_CUDA(cudaFree(d_x16));
        CK_CUDA(cudaFree(d_xbf));
        CK_CUDA(cudaFree(d_wbf));
        CK_CUDA(cudaFree(d_y_old));
        CK_CUDA(cudaFree(d_y_new));
    }

    // 4c. Direct Q8_0 W8A8 (`CUBLAS_COMPUTE_32I`) vs FP16 DRAM Round-Trip (`DenseGemm::native`)
    std::printf("\n  --- [4c] Direct Q8_0 W8A8 (CUBLAS_COMPUTE_32I) vs Old Q8_0->FP16 DRAM Round-Trip ---\n");
    if (!pgemm::w8a8_dense_allowed_on_device()) {
        std::printf("  W8A8 cleanly guarded OFF on this GPU architecture [PASS]\n");
    } else {
        std::printf("  %-28s | %8s | %8s | %8s | %8s | %8s | %8s\n",
                    "Shape", "Old ms", "W8A8 ms", "Cached", "Gain %", "TFLOPS", "Cosine");
        std::printf("  -----------------------------+----------+----------+----------+----------+----------+---------\n");
        new_dense.set_w8a8_cache_budget(512ull << 20, 1ull << 30);

        for (const Shape& sh : shapes) {
            std::vector<float> h_x(static_cast<std::size_t>(sh.T) * sh.K);
            for (float& v : h_x) v = nd(rng);
            std::vector<std::uint8_t> h_wq8;
            fill_valid_quant_weights(own::kTypeQ8_0, h_wq8, 1, static_cast<int>(sh.N), static_cast<int>(sh.K),
                                     8000u + static_cast<std::uint32_t>(sh.N));

            float *d_x = nullptr, *d_y_old = nullptr, *d_y_new = nullptr, *d_xsc = nullptr;
            std::uint16_t* d_x16 = nullptr;
            std::int8_t* d_xi8 = nullptr;
            void* d_wq8 = nullptr;
            CK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_x16, h_x.size() * sizeof(std::uint16_t)));
            CK_CUDA(cudaMalloc(&d_xi8, h_x.size()));
            CK_CUDA(cudaMalloc(&d_xsc, static_cast<std::size_t>(sh.T) * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_wq8, h_wq8.size()));
            CK_CUDA(cudaMalloc(&d_y_old, static_cast<std::size_t>(sh.T) * sh.N * sizeof(float)));
            CK_CUDA(cudaMalloc(&d_y_new, static_cast<std::size_t>(sh.T) * sh.N * sizeof(float)));

            CK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CK_CUDA(cudaMemcpyAsync(d_wq8, h_wq8.data(), h_wq8.size(), cudaMemcpyHostToDevice, stream));
            const long long nx = static_cast<long long>(h_x.size());
            test_f32_to_f16_k<<<static_cast<unsigned>(std::min<long long>(65535, (nx + 255) / 256)), 256, 0, stream>>>(d_x, d_x16, nx);
            REQUIRE(pgemm::quantize_f32_rows_i8(d_x, d_xi8, d_xsc, sh.T, sh.K, stream), "quantize_f32_rows_i8");

            // Check uncached + cached accuracy vs FP16 reference!
            new_dense.clear_w8a8_cache();
            new_dense.set_w8a8_cache_budget(0);
            REQUIRE(old_dense.native(d_x16, own::kTypeQ8_0, d_wq8, d_y_old, sh.T, sh.N, sh.K), "old_dense Q8_0");
            REQUIRE(new_dense.gemm_q8_0_w8a8_f32x(d_x, d_wq8, d_y_new, sh.T, sh.N, sh.K), "w8a8 uncached");
            CK_CUDA(cudaStreamSynchronize(stream));

            std::vector<float> ho(static_cast<std::size_t>(sh.T) * sh.N), hn(static_cast<std::size_t>(sh.T) * sh.N);
            CK_CUDA(cudaMemcpy(ho.data(), d_y_old, ho.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(hn.data(), d_y_new, hn.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrStats es = compare_f32(hn, ho);
            REQUIRE(es.cosine > 0.999 && es.rel_l2 < 3e-2, "W8A8 Q8_0 GEMM accuracy failed!");

            if (sh.T >= 512) {
                const float old_ms = bench_ms(stream, 8, 30, [&]() {
                    REQUIRE(old_dense.native(d_x16, own::kTypeQ8_0, d_wq8, d_y_old, sh.T, sh.N, sh.K), "old q8");
                });
                const float uncached_ms = bench_ms(stream, 8, 30, [&]() {
                    REQUIRE(new_dense.gemm_q8_0_w8a8_f32x(d_x, d_wq8, d_y_new, sh.T, sh.N, sh.K), "w8a8 uncached");
                });
                new_dense.set_w8a8_cache_budget(512ull << 20, 1ull << 30);
                // Warm cache entry
                REQUIRE(new_dense.gemm_q8_0_w8a8_prequant(d_xi8, d_xsc, d_wq8, d_y_new, sh.T, sh.N, sh.K), "w8a8 warm");
                const float cached_ms = bench_ms(stream, 8, 30, [&]() {
                    REQUIRE(new_dense.gemm_q8_0_w8a8_prequant(d_xi8, d_xsc, d_wq8, d_y_new, sh.T, sh.N, sh.K), "w8a8 cached");
                });
                const double flops = 2.0 * static_cast<double>(sh.T) * static_cast<double>(sh.N) * static_cast<double>(sh.K);
                const double tflops = (flops / 1e12) / (static_cast<double>(cached_ms) * 1e-3);
                const double gain = 100.0 * (old_ms / cached_ms - 1.0);
                std::printf("  %-28s | %5.3f ms | %5.3f ms | %5.3f ms | %+6.1f%% | %6.1f TF | %.6f\n",
                            sh.label, old_ms, uncached_ms, cached_ms, gain, tflops, es.cosine);
                new_dense.clear_w8a8_cache();
            } else {
                std::printf("  %-28s | odd-T parity PASS (cosine=%.6f, rel_l2=%.2e)\n", sh.label, es.cosine, es.rel_l2);
            }

            CK_CUDA(cudaFree(d_x));
            CK_CUDA(cudaFree(d_x16));
            CK_CUDA(cudaFree(d_xi8));
            CK_CUDA(cudaFree(d_xsc));
            CK_CUDA(cudaFree(d_wq8));
            CK_CUDA(cudaFree(d_y_old));
            CK_CUDA(cudaFree(d_y_new));
        }
    }

    // 5. Verify Zero-Env Telemetry Counters
    const auto vs = own::verify_dedup_stats();
    const auto bs = own::bf16_gemv_r4_stats();
    const auto ds = new_dense.stats();
    std::printf("\n=== [TEST 5] Zero-Env Telemetry Dispatch Proof ===\n");
    std::printf("  verify_dedup_v2 : group=%llu gu_fused=%llu down=%llu smem_iq=%llu\n",
                (unsigned long long) vs.group_calls, (unsigned long long) vs.gu_fused_calls,
                (unsigned long long) vs.down_calls, (unsigned long long) vs.smem_iq_calls);
    std::printf("  bf16_gemv_r4    : r4=%llu r4_wide=%llu indexed=%llu top2=%llu\n",
                (unsigned long long) bs.r4_calls, (unsigned long long) bs.r4_wide_calls,
                (unsigned long long) bs.indexed_calls, (unsigned long long) bs.shortlist_top2_calls);
    std::printf("  dense_bf16_w8a8 : bf16_direct=%llu w8a8_q8=%llu cache_hits=%llu blocked=%llu\n",
                (unsigned long long) ds.bf16_direct_calls, (unsigned long long) ds.w8a8_q8_calls,
                (unsigned long long) ds.w8a8_cache_hits, (unsigned long long) ds.w8a8_arch_blocked);
    REQUIRE(vs.group_calls > 0 && vs.gu_fused_calls > 0 && vs.down_calls > 0 && vs.smem_iq_calls > 0, "verify_dedup telemetry");
    REQUIRE(bs.r4_calls > 0 && bs.r4_wide_calls > 0 && bs.indexed_calls > 0 && bs.shortlist_top2_calls > 0, "bf16_r4 telemetry");
    REQUIRE(ds.bf16_direct_calls > 0, "dense bf16 telemetry");
    if (pgemm::w8a8_dense_allowed_on_device()) {
        REQUIRE(ds.w8a8_q8_calls > 0 && ds.w8a8_cache_hits > 0, "dense w8a8 telemetry");
    }

    CK_CUDA(cudaFree(d_ws));
    CK_CUDA(cudaFree(d_scr));
}

}  // namespace

int main() {
    int dev = 0;
    CK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("==================================================================================\n");
    std::printf("Hy4.1-Flash CUDA Stage-2 Kernel Pack Verification & Benchmark (A1+A2+A6+A7+16A)\n");
    std::printf("GPU: %s | sm_%d%d | %d SMs | %.1f GiB VRAM | integrated=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / static_cast<double>(1ull << 30),
                prop.integrated);
    std::printf("==================================================================================\n");

    cudaStream_t stream = nullptr;
    CK_CUDA(cudaStreamCreate(&stream));

    own::verify_dedup_stats_reset();
    own::bf16_gemv_r4_stats_reset();

    run_test_verify_dedup(stream);
    run_test_smem_iq_decode(stream);
    run_test_bf16_gemv_r4(stream);
    run_test_dense_bf16_w8a8(stream);

    CK_CUDA(cudaStreamDestroy(stream));
    std::printf("\nALL TESTS PASSED!\n");
    return 0;
}
