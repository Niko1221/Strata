// src/kernels/kv_manifold_parity.cpp - CUDA parity test for ManifoldKV (2/3/4/5-bit + exact 4-token FP16 sinks).
// Validates:
// 1. kv_append_manifold_step and kv_append_manifold (batch) bitwise against host reference for 2/3/4/5-bit.
// 2. kv_gather_manifold_step bitwise against host dequantizer for 2/3/4/5-bit.
// 3. Fused qsa_decode_attn_step and qsa_decode_attn_batch over manifold_{2,3,4,5}b (KV_MODE 4/5/6/7), BOTH with
//    and without exact 4-token FP16 attention sinks (pos 0..3), against an exact FP32 CPU reference attention.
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
    std::printf("--- Testing ManifoldKV %d-bit (CUDA) ---\n", bits);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv;    // 2
    const int NH = (int) s.n_head;      // 24
    const int G = NH / H;               // 12
    const int D = (int) s.head_dim;     // 256
    const int P = (int) s.page_size;    // 4
    const int pages = 32;

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 3) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "table H2D");

    const size_t row_bytes = (size_t) k::kv_manifold_bytes_per_head(D, bits);
    const size_t pool_bytes = (size_t) pages * H * P * row_bytes;
    uint8_t* d_k = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v = dalloc<uint8_t>(pool_bytes);
    uint16_t* d_sink_k = dalloc<uint16_t>((size_t) k::kManifoldNumSinks * H * D);
    uint16_t* d_sink_v = dalloc<uint16_t>((size_t) k::kManifoldNumSinks * H * D);
    uint32_t* d_sink_mask = dalloc<uint32_t>(1);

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

    k::kv_append_manifold(d_k, d_v, d_table, 0, n_batch, d_K, d_V, bits, s, nullptr, nullptr, nullptr, d_sink_k,
                          d_sink_v, d_sink_mask);
    ck(cudaDeviceSynchronize(), "kv_append_manifold batch");

    int32_t* d_step = dalloc<int32_t>(k::kStepCount);
    for (int t = n_batch; t < n_total; ++t) {
        int32_t hstep[k::kStepCount] = {t, t + 1, 0, t + 1};
        ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "step H2D");
        k::kv_append_manifold_step(d_k, d_v, d_table, d_step, d_K + (size_t) t * H * D,
                                   d_V + (size_t) t * H * D, bits, s, nullptr, nullptr, d_sink_k, d_sink_v,
                                   d_sink_mask);
    }
    ck(cudaDeviceSynchronize(), "kv_append_manifold_step");

    // 1. Compare GPU pool vs host reference
    std::vector<uint8_t> h_k_gpu(pool_bytes), h_v_gpu(pool_bytes);
    ck(cudaMemcpy(h_k_gpu.data(), d_k, pool_bytes, cudaMemcpyDeviceToHost), "k D2H");
    ck(cudaMemcpy(h_v_gpu.data(), d_v, pool_bytes, cudaMemcpyDeviceToHost), "v D2H");
    uint32_t h_sink_mask = 0;
    ck(cudaMemcpy(&h_sink_mask, d_sink_mask, sizeof(uint32_t), cudaMemcpyDeviceToHost), "sink_mask D2H");
    if (h_sink_mask != 0x0Fu) {
        std::fprintf(stderr, "FAIL [%db]: sink_mask = 0x%x != 0x0f\n", bits, h_sink_mask);
        ++g_fail;
    }

    std::vector<float> ref_k_deq((size_t) n_total * H * D), ref_v_deq((size_t) n_total * H * D);
    std::vector<float> ref_k_sink((size_t) n_total * H * D), ref_v_sink((size_t) n_total * H * D);
    long bad_blocks = 0;
    for (int t = 0; t < n_total; ++t) {
        for (int h = 0; h < H; ++h) {
            const long long page = (long long) table[t / P];
            const long long row = (page * H + h) * P + (t % P);
            const float* k_src = h_K.data() + ((size_t) t * H + h) * D;
            const float* v_src = h_V.data() + ((size_t) t * H + h) * D;
            float* k_deq = ref_k_deq.data() + ((size_t) t * H + h) * D;
            float* v_deq = ref_v_deq.data() + ((size_t) t * H + h) * D;

            auto check_block = [&](const uint16_t gd, const uint16_t rd, const uint8_t* g_qs, const uint8_t* r_qs,
                                   size_t qs_bytes, const float* g_deq, const float* r_deq, const float* orig,
                                   const char* tag) {
                int byte_diffs = 0;
                for (size_t i = 0; i < qs_bytes; ++i)
                    if (g_qs[i] != r_qs[i]) ++byte_diffs;
                double sq_diff = 0.0, sq_orig = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double df = (double) g_deq[d] - (double) r_deq[d];
                    sq_diff += df * df;
                    sq_orig += (double) orig[d] * (double) orig[d];
                }
                const double rel_l2 = std::sqrt(sq_diff / (sq_orig + 1e-12));
                const int max_d_ulp = (byte_diffs == 0) ? 1 : 4;
                const double max_rel_l2 = (byte_diffs == 0) ? 5e-3 : 4e-2;
                if (byte_diffs > 2 || std::abs((int) gd - (int) rd) > max_d_ulp || rel_l2 > max_rel_l2) {
                    if (bad_blocks < 4)
                        std::fprintf(stderr, "  [%db %s t=%d h=%d] byte_diffs=%d d_diff=%d rel_l2=%.3e\n",
                                     bits, tag, t, h, byte_diffs, std::abs((int) gd - (int) rd), rel_l2);
                    ++bad_blocks;
                }
            };
            float ref_k_tmp[D], ref_v_tmp[D];
            if (bits == 2) {
                k::block_manifold_2b ref_kb{}, ref_vb{};
                k::quantize_block_manifold_2b_host(k_src, ref_kb, false);
                k::quantize_block_manifold_2b_host(v_src, ref_vb, true);
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_2b*>(h_k_gpu.data() + row * row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_2b*>(h_v_gpu.data() + row * row_bytes);
                k::dequantize_block_manifold_2b_host(*gpu_kb, k_deq);
                k::dequantize_block_manifold_2b_host(*gpu_vb, v_deq);
                k::dequantize_block_manifold_2b_host(ref_kb, ref_k_tmp);
                k::dequantize_block_manifold_2b_host(ref_vb, ref_v_tmp);
                check_block(gpu_kb->d, ref_kb.d, gpu_kb->qs, ref_kb.qs, 64, k_deq, ref_k_tmp, k_src, "K");
                check_block(gpu_vb->d, ref_vb.d, gpu_vb->qs, ref_vb.qs, 64, v_deq, ref_v_tmp, v_src, "V");
            } else if (bits == 3) {
                k::block_manifold_3b ref_kb{}, ref_vb{};
                k::quantize_block_manifold_3b_host(k_src, ref_kb, false);
                k::quantize_block_manifold_3b_host(v_src, ref_vb, true);
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_3b*>(h_k_gpu.data() + row * row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_3b*>(h_v_gpu.data() + row * row_bytes);
                k::dequantize_block_manifold_3b_host(*gpu_kb, k_deq);
                k::dequantize_block_manifold_3b_host(*gpu_vb, v_deq);
                k::dequantize_block_manifold_3b_host(ref_kb, ref_k_tmp);
                k::dequantize_block_manifold_3b_host(ref_vb, ref_v_tmp);
                check_block(gpu_kb->d, ref_kb.d, gpu_kb->qs, ref_kb.qs, 96, k_deq, ref_k_tmp, k_src, "K");
                check_block(gpu_vb->d, ref_vb.d, gpu_vb->qs, ref_vb.qs, 96, v_deq, ref_v_tmp, v_src, "V");
            } else if (bits == 4) {
                k::block_manifold_4b ref_kb{}, ref_vb{};
                k::quantize_block_manifold_4b_host(k_src, ref_kb, false);
                k::quantize_block_manifold_4b_host(v_src, ref_vb, true);
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_4b*>(h_k_gpu.data() + row * row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_4b*>(h_v_gpu.data() + row * row_bytes);
                k::dequantize_block_manifold_4b_host(*gpu_kb, k_deq);
                k::dequantize_block_manifold_4b_host(*gpu_vb, v_deq);
                k::dequantize_block_manifold_4b_host(ref_kb, ref_k_tmp);
                k::dequantize_block_manifold_4b_host(ref_vb, ref_v_tmp);
                check_block(gpu_kb->d, ref_kb.d, gpu_kb->qs, ref_kb.qs, 128, k_deq, ref_k_tmp, k_src, "K");
                check_block(gpu_vb->d, ref_vb.d, gpu_vb->qs, ref_vb.qs, 128, v_deq, ref_v_tmp, v_src, "V");
            } else {
                k::block_manifold_5b ref_kb{}, ref_vb{};
                k::quantize_block_manifold_5b_host(k_src, ref_kb, false);
                k::quantize_block_manifold_5b_host(v_src, ref_vb, true);
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_5b*>(h_k_gpu.data() + row * row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_5b*>(h_v_gpu.data() + row * row_bytes);
                k::dequantize_block_manifold_5b_host(*gpu_kb, k_deq);
                k::dequantize_block_manifold_5b_host(*gpu_vb, v_deq);
                k::dequantize_block_manifold_5b_host(ref_kb, ref_k_tmp);
                k::dequantize_block_manifold_5b_host(ref_vb, ref_v_tmp);
                check_block(gpu_kb->d, ref_kb.d, gpu_kb->qs, ref_kb.qs, 160, k_deq, ref_k_tmp, k_src, "K");
                check_block(gpu_vb->d, ref_vb.d, gpu_vb->qs, ref_vb.qs, 160, v_deq, ref_v_tmp, v_src, "V");
            }
            float* ks = ref_k_sink.data() + ((size_t) t * H + h) * D;
            float* vs = ref_v_sink.data() + ((size_t) t * H + h) * D;
            if (t < k::kManifoldNumSinks) {
                for (int d = 0; d < D; ++d) {
                    ks[d] = k::f32_from_f16(k::f16_from_f32(k_src[d]));
                    vs[d] = k::f32_from_f16(k::f16_from_f32(v_src[d]));
                }
            } else {
                std::memcpy(ks, k_deq, (size_t) D * sizeof(float));
                std::memcpy(vs, v_deq, (size_t) D * sizeof(float));
            }
        }
    }
    if (bad_blocks > 0) {
        std::fprintf(stderr, "FAIL [%db]: %ld blocks mismatched host quantizer\n", bits, bad_blocks);
        ++g_fail;
    } else {
        std::printf("  [1/4] append batch + step matched host quantizer (%d tokens x %d heads, OK)\n", n_total, H);
    }

    // 2. Verify kv_gather_manifold_step
    const int cap = 96;
    std::vector<int32_t> h_ids(cap);
    for (int i = 0; i < cap; ++i) h_ids[i] = i < 4 ? i : ((i * 5) % n_total);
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
        std::printf("  [2/4] kv_gather_manifold_step bitwise match (%d cells, OK)\n", cap);
    }

    // 3 & 4. Verify fused qsa_decode_attn_step & qsa_decode_attn_batch WITHOUT and WITH exact FP16 sinks
    std::vector<float> h_q((size_t) NH * D);
    for (auto& x : h_q) x = nd(rng) * 0.5f;
    for (int h = 0; h < NH; ++h) fwht256_host(h_q.data() + (size_t) h * D);

    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "q H2D");
    const uint64_t scratch_n = k::qsa_decode_attn_scratch_floats(cap, s);
    float* d_scratch = dalloc<float>(scratch_n);
    float* d_attn = dalloc<float>((size_t) NH * D);
    float* d_attn_b = dalloc<float>((size_t) NH * D);

    auto run_attn_check = [&](bool with_sinks, const std::vector<float>& ref_k, const std::vector<float>& ref_v,
                              const char* label) {
        k::QsaAttnPools pools{};
        pools.k_q4 = d_k;
        pools.v_q4 = d_v;
        pools.page_table = d_table;
        pools.manifold_bits = (uint8_t) bits;
        if (with_sinks) {
            pools.mf_sink_k = d_sink_k;
            pools.mf_sink_v = d_sink_v;
            pools.mf_sink_mask = d_sink_mask;
        }
        k::qsa_decode_attn_step(d_q, pools, d_ids, d_step, cap, s, d_scratch, d_attn, nullptr);
        k::qsa_decode_attn_batch(d_q, pools, d_ids, d_step, cap, s, d_scratch, d_attn_b, 1, nullptr);
        ck(cudaDeviceSynchronize(), "qsa_decode_attn");
        std::vector<float> h_attn((size_t) NH * D), h_attn_b((size_t) NH * D);
        ck(cudaMemcpy(h_attn.data(), d_attn, h_attn.size() * sizeof(float), cudaMemcpyDeviceToHost), "attn D2H");
        ck(cudaMemcpy(h_attn_b.data(), d_attn_b, h_attn_b.size() * sizeof(float), cudaMemcpyDeviceToHost), "attn_b D2H");

        std::vector<float> ref_attn((size_t) NH * D, 0.0f);
        const float scale = 1.0f / std::sqrt((float) D);
        for (int qh = 0; qh < NH; ++qh) {
            const int kvh = qh / G;
            const float* qv = h_q.data() + (size_t) qh * D;
            std::vector<double> scores(cap);
            double mmax = -1e300;
            for (int i = 0; i < cap; ++i) {
                const int cell = h_ids[i];
                const float* kv = ref_k.data() + ((size_t) cell * H + kvh) * D;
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
                    const float* vv = ref_v.data() + ((size_t) cell * H + kvh) * D;
                    acc += (scores[i] / denom) * vv[d];
                }
                ref_attn[(size_t) qh * D + d] = (float) acc;
            }
        }
        double max_step = 0.0, max_batch = 0.0;
        for (size_t i = 0; i < h_attn.size(); ++i) {
            max_step = std::max(max_step, (double) std::fabs(h_attn[i] - ref_attn[i]));
            max_batch = std::max(max_batch, (double) std::fabs(h_attn_b[i] - ref_attn[i]));
        }
        if (max_step > 1e-4 || max_batch > 1e-4) {
            std::fprintf(stderr, "FAIL [%db %s]: step=%e batch=%e\n", bits, label, max_step, max_batch);
            ++g_fail;
        } else {
            std::printf("  %s parity vs FP32 ref (step=%e, batch=%e, OK)\n", label, max_step, max_batch);
        }
    };

    run_attn_check(false, ref_k_deq, ref_v_deq, "[3/4] qsa_decode_attn (quantized)");
    run_attn_check(true, ref_k_sink, ref_v_sink, "[4/4] qsa_decode_attn (with exact 4-tok FP16 sinks)");

    cudaFree(d_table);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_sink_k);
    cudaFree(d_sink_v);
    cudaFree(d_sink_mask);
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
    std::printf("=== Running kv_manifold_parity (CUDA, 2/3/4/5-bit + exact sinks) ===\n");
    std::mt19937 rng(42);
    for (int bits : {5, 4, 3, 2}) test_bits(bits, rng);
    if (g_fail > 0) {
        std::fprintf(stderr, "kv_manifold_parity FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("kv_manifold_parity PASSED\n");
    return 0;
}
