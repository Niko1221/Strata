// src/kernels/kv_manifold_parity.cpp - CUDA parity test for ManifoldKV (2-bit and 4-bit) KV cache + decode attention.
// Validates:
// 1. kv_append_manifold_step and kv_append_manifold (batch) bitwise against host reference for 2-bit and 4-bit.
// 2. kv_gather_manifold_step bitwise against host dequantizer for 2-bit and 4-bit.
// 3. Fused qsa_decode_attn_step and qsa_decode_attn_batch over manifold_4b (KV_MODE=4) and manifold_2b (KV_MODE=5)
//    against an exact FP32 CPU reference attention over the dequantized KV cache.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_manifold.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

void fwht256_host(float* x) {
    constexpr int n = 256;
    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < n; i += 2 * s) {
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
        }
    }
    for (int i = 0; i < n; ++i) x[i] *= (1.0f / 16.0f);
}

void test_bits(int bits, std::mt19937& rng) {
    std::printf("--- Testing ManifoldKV %d-bit ---\n", bits);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv;    // 2
    const int NH = (int) s.n_head;      // 24
    const int G = NH / H;               // 12
    const int D = (int) s.head_dim;     // 256
    const int P = (int) s.page_size;    // 4
    const int pages = 32;
    const int cells = pages * P;        // 128

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 3) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "table H2D");

    const size_t row_bytes = (size_t) k::kv_manifold_bytes_per_head(D, bits);
    const size_t pool_bytes = (size_t) pages * H * P * row_bytes;
    uint8_t* d_k = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v = dalloc<uint8_t>(pool_bytes);

    // Fill first 96 tokens via batch prompt append, next 24 via single-token step append
    const int n_batch = 96;
    const int n_step = 24;
    const int n_total = n_batch + n_step;
    std::vector<float> h_K((size_t) n_total * H * D), h_V((size_t) n_total * H * D);
    for (auto& x : h_K) x = nd(rng) * 1.5f;
    for (auto& x : h_V) x = nd(rng) * 1.5f;
    for (int t = 0; t < n_total; ++t) {
        for (int h = 0; h < H; ++h) {
            fwht256_host(h_K.data() + ((size_t) t * H + h) * D);
            fwht256_host(h_V.data() + ((size_t) t * H + h) * D);
        }
    }

    float* d_K = dalloc<float>(h_K.size());
    float* d_V = dalloc<float>(h_V.size());
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice), "K H2D");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice), "V H2D");

    k::kv_append_manifold(d_k, d_v, d_table, 0, n_batch, d_K, d_V, bits, s, nullptr);
    ck(cudaDeviceSynchronize(), "kv_append_manifold batch");

    int32_t* d_step = dalloc<int32_t>(k::kStepCount);
    for (int t = n_batch; t < n_total; ++t) {
        int32_t hstep[k::kStepCount] = {t, t + 1, 0, t + 1};
        ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "step H2D");
        k::kv_append_manifold_step(d_k, d_v, d_table, d_step, d_K + (size_t) t * H * D,
                                   d_V + (size_t) t * H * D, bits, s, nullptr);
    }
    ck(cudaDeviceSynchronize(), "kv_append_manifold_step");

    // 1. Compare GPU pool vs host reference (codes bitwise; scale within 1 ULP of fp16 due to FMA reduction order)
    std::vector<uint8_t> h_k_gpu(pool_bytes), h_v_gpu(pool_bytes);
    ck(cudaMemcpy(h_k_gpu.data(), d_k, pool_bytes, cudaMemcpyDeviceToHost), "k D2H");
    ck(cudaMemcpy(h_v_gpu.data(), d_v, pool_bytes, cudaMemcpyDeviceToHost), "v D2H");

    std::vector<float> ref_k_deq((size_t) n_total * H * D), ref_v_deq((size_t) n_total * H * D);
    long bad_blocks = 0;
    for (int t = 0; t < n_total; ++t) {
        for (int h = 0; h < H; ++h) {
            const long long page = (long long) table[t / P];
            const long long row = (page * H + h) * P + (t % P);
            const float* k_src = h_K.data() + ((size_t) t * H + h) * D;
            const float* v_src = h_V.data() + ((size_t) t * H + h) * D;
            float* k_deq = ref_k_deq.data() + ((size_t) t * H + h) * D;
            float* v_deq = ref_v_deq.data() + ((size_t) t * H + h) * D;

            if (bits == 2) {
                k::block_manifold_2b ref_kb{}, ref_vb{};
                k::quantize_block_manifold_2b_host(k_src, ref_kb, false);
                k::quantize_block_manifold_2b_host(v_src, ref_vb, true);
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_2b*>(h_k_gpu.data() + row * row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_2b*>(h_v_gpu.data() + row * row_bytes);
                if (std::abs((int) gpu_kb->d - (int) ref_kb.d) > 1 || std::memcmp(gpu_kb->qs, ref_kb.qs, 64) != 0)
                    ++bad_blocks;
                if (std::abs((int) gpu_vb->d - (int) ref_vb.d) > 1 || std::memcmp(gpu_vb->qs, ref_vb.qs, 64) != 0)
                    ++bad_blocks;
                k::dequantize_block_manifold_2b_host(*gpu_kb, k_deq);
                k::dequantize_block_manifold_2b_host(*gpu_vb, v_deq);
            } else {
                k::block_manifold_4b ref_kb{}, ref_vb{};
                k::quantize_block_manifold_4b_host(k_src, ref_kb, false);
                k::quantize_block_manifold_4b_host(v_src, ref_vb, true);
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_4b*>(h_k_gpu.data() + row * row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_4b*>(h_v_gpu.data() + row * row_bytes);
                if (std::abs((int) gpu_kb->d - (int) ref_kb.d) > 1 || std::memcmp(gpu_kb->qs, ref_kb.qs, 128) != 0)
                    ++bad_blocks;
                if (std::abs((int) gpu_vb->d - (int) ref_vb.d) > 1 || std::memcmp(gpu_vb->qs, ref_vb.qs, 128) != 0)
                    ++bad_blocks;
                k::dequantize_block_manifold_4b_host(*gpu_kb, k_deq);
                k::dequantize_block_manifold_4b_host(*gpu_vb, v_deq);
            }
        }
    }
    if (bad_blocks > 0) {
        std::fprintf(stderr, "FAIL [%db]: %ld blocks mismatched host quantizer\n", bits, bad_blocks);
        ++g_fail;
    } else {
        std::printf("  [1/3] append batch + step matched host quantizer (%d tokens x %d heads, OK)\n", n_total, H);
    }

    // 2. Verify kv_gather_manifold_step
    const int cap = 96;
    std::vector<int32_t> h_ids(cap);
    for (int i = 0; i < cap; ++i) h_ids[i] = (i * 5) % n_total;
    int32_t* d_ids = dalloc<int32_t>(cap);
    ck(cudaMemcpy(d_ids, h_ids.data(), cap * sizeof(int32_t), cudaMemcpyHostToDevice), "ids H2D");
    int32_t hstep[k::kStepCount] = {n_total - 1, n_total, 0, cap};
    ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "step H2D");

    uint16_t* d_ks = dalloc<uint16_t>((size_t) cap * H * D);
    uint16_t* d_vs = dalloc<uint16_t>((size_t) cap * H * D);
    k::kv_gather_manifold_step(d_k, d_v, d_table, d_ids, d_step, cap, bits, s, d_ks, d_vs, nullptr);
    ck(cudaDeviceSynchronize(), "kv_gather_manifold_step");

    std::vector<uint16_t> h_ks((size_t) cap * H * D), h_vs((size_t) cap * H * D);
    ck(cudaMemcpy(h_ks.data(), d_ks, h_ks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "ks D2H");
    ck(cudaMemcpy(h_vs.data(), d_vs, h_vs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "vs D2H");

    long gather_bad = 0;
    for (int i = 0; i < cap; ++i) {
        const int cell = h_ids[i];
        for (int h = 0; h < H; ++h) {
            for (int d = 0; d < D; ++d) {
                const size_t idx_s = ((size_t) i * H + h) * D + d;
                const size_t idx_r = ((size_t) cell * H + h) * D + d;
                if (h_ks[idx_s] != k::f16_from_f32(ref_k_deq[idx_r]) ||
                    h_vs[idx_s] != k::f16_from_f32(ref_v_deq[idx_r]))
                    ++gather_bad;
            }
        }
    }
    if (gather_bad > 0) {
        std::fprintf(stderr, "FAIL [%db]: kv_gather_manifold_step had %ld mismatches\n", bits, gather_bad);
        ++g_fail;
    } else {
        std::printf("  [2/3] kv_gather_manifold_step bitwise match (%d cells, OK)\n", cap);
    }

    // 3. Verify fused qsa_decode_attn_step & qsa_decode_attn_batch vs FP32 reference attention
    std::vector<float> h_q((size_t) NH * D);
    for (auto& x : h_q) x = nd(rng) * 0.5f;
    for (int h = 0; h < NH; ++h) fwht256_host(h_q.data() + (size_t) h * D);

    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "q H2D");
    const uint64_t scratch_n = k::qsa_decode_attn_scratch_floats(cap, s);
    float* d_scratch = dalloc<float>(scratch_n);
    float* d_attn = dalloc<float>((size_t) NH * D);

    k::QsaAttnPools pools{};
    pools.k_q4 = d_k;
    pools.v_q4 = d_v;
    pools.page_table = d_table;
    pools.manifold_bits = (uint8_t) bits;

    k::qsa_decode_attn_step(d_q, pools, d_ids, d_step, cap, s, d_scratch, d_attn, nullptr);
    ck(cudaDeviceSynchronize(), "qsa_decode_attn_step");
    std::vector<float> h_attn((size_t) NH * D);
    ck(cudaMemcpy(h_attn.data(), d_attn, h_attn.size() * sizeof(float), cudaMemcpyDeviceToHost), "attn D2H");

    // Reference FP32 attention in rotated domain over dequantized KV
    std::vector<float> ref_attn((size_t) NH * D, 0.0f);
    const float scale = 1.0f / std::sqrt((float) D);
    for (int qh = 0; qh < NH; ++qh) {
        const int kvh = qh / G;
        const float* qv = h_q.data() + (size_t) qh * D;
        std::vector<double> scores(cap);
        double mmax = -1e300;
        for (int i = 0; i < cap; ++i) {
            const int cell = h_ids[i];
            const float* kv = ref_k_deq.data() + ((size_t) cell * H + kvh) * D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += (double) qv[d] * kv[d];
            scores[i] = dot * scale;
            if (scores[i] > mmax) mmax = scores[i];
        }
        double denom = 0.0;
        for (int i = 0; i < cap; ++i) {
            scores[i] = std::exp(scores[i] - mmax);
            denom += scores[i];
        }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int i = 0; i < cap; ++i) {
                const int cell = h_ids[i];
                const float* vv = ref_v_deq.data() + ((size_t) cell * H + kvh) * D;
                acc += (scores[i] / denom) * vv[d];
            }
            ref_attn[(size_t) qh * D + d] = (float) acc;
        }
    }

    double max_attn_diff = 0.0;
    for (size_t i = 0; i < h_attn.size(); ++i) {
        max_attn_diff = std::max(max_attn_diff, (double) std::fabs(h_attn[i] - ref_attn[i]));
    }
    if (max_attn_diff > 1e-4) {
        std::fprintf(stderr, "FAIL [%db]: qsa_decode_attn_step max diff = %e\n", bits, max_attn_diff);
        ++g_fail;
    } else {
        std::printf("  [3/3] qsa_decode_attn_step parity vs FP32 ref (max diff = %e, OK)\n", max_attn_diff);
    }

    // Also verify qsa_decode_attn_batch (n_q = 1) matches qsa_decode_attn_step
    float* d_attn_b = dalloc<float>((size_t) NH * D);
    k::qsa_decode_attn_batch(d_q, pools, d_ids, d_step, cap, s, d_scratch, d_attn_b, 1, nullptr);
    ck(cudaDeviceSynchronize(), "qsa_decode_attn_batch");
    std::vector<float> h_attn_b((size_t) NH * D);
    ck(cudaMemcpy(h_attn_b.data(), d_attn_b, h_attn_b.size() * sizeof(float), cudaMemcpyDeviceToHost), "attn_b D2H");
    double max_b_diff = 0.0;
    for (size_t i = 0; i < h_attn.size(); ++i)
        max_b_diff = std::max(max_b_diff, (double) std::fabs(h_attn_b[i] - ref_attn[i]));
    if (max_b_diff > 1e-4) {
        std::fprintf(stderr, "FAIL [%db]: qsa_decode_attn_batch max diff = %e\n", bits, max_b_diff);
        ++g_fail;
    }

    cudaFree(d_table);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_step);
    cudaFree(d_ids);
    cudaFree(d_ks);
    cudaFree(d_vs);
    cudaFree(d_q);
    cudaFree(d_scratch);
    cudaFree(d_attn);
    cudaFree(d_attn_b);
}

}  // namespace

int main() {
    std::printf("=== Running kv_manifold_parity (CUDA) ===\n");
    std::mt19937 rng(42);
    test_bits(4, rng);
    test_bits(2, rng);
    if (g_fail > 0) {
        std::fprintf(stderr, "kv_manifold_parity FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("kv_manifold_parity PASSED\n");
    return 0;
}
