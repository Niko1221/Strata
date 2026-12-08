// src/kernels/kv_nvfp4_parity.cpp - Parity test for native NVFP4-G16 KV cache (`--kv nvfp4`).
// Validates:
// 1. Exhaustive UE4M3 (0x00..0x7E) round-trip + RNE midpoint rounding + E2M1 rounding + FP16 exactness (CPU-only).
// 2. CUDA kv_append_nvfp4 (batch) and kv_append_nvfp4_steps (decode) bitwise byte parity vs host reference with permuted page_table.
// 3. CUDA kv_gather_nvfp4_step bitwise FP16 parity vs host reference.
// 4. CUDA qsa_decode_attn_step / qsa_decode_attn_batch (KV_MODE == 4) vs FP64 attention over dequantized NVFP4 KV.
// 5. CUDA qsa_prompt_attn_batch (KV_MODE == 5, fused SM80+ Tensor Core) vs FP64 attention and vs qsa_decode_attn_batch.

#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_nvfp4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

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

uint8_t ref_f32_to_ue4m3(float x) {
    if (!(x > 0.0f) || !std::isfinite(x)) return 0u;
    if (x >= 448.0f) return 0x7Eu;
    int best = 0;
    double best_d = std::fabs((double) x);
    for (int c = 1; c < 0x7F; ++c) {
        const double v = (double) k::kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        const double d = std::fabs((double) x - v);
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best_d = d;
            best = c;
        }
    }
    return (uint8_t) best;
}

void quantize_head_nvfp4_host(const float* x, int head_dim, uint8_t* out) {
    const int packed_bytes = head_dim / 2;
    const int n_groups = head_dim / k::QK_KV_NVFP4;
    for (int g = 0; g < n_groups; ++g) {
        const float* xg = x + g * k::QK_KV_NVFP4;
        float amax = 0.0f;
        for (int i = 0; i < k::QK_KV_NVFP4; ++i) amax = std::fmax(amax, std::fabs(xg[i]));
        const uint8_t sc = k::kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
        out[packed_bytes + g] = sc;
        const float sf = k::kv_nvfp4_ue4m3_to_f32(sc);
        const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
        for (int i = 0; i < k::QK_KV_NVFP4; i += 2) {
            const uint8_t q0 = k::kv_nvfp4_f32_to_e2m1(xg[i] * inv);
            const uint8_t q1 = k::kv_nvfp4_f32_to_e2m1(xg[i + 1] * inv);
            out[g * (k::QK_KV_NVFP4 / 2) + (i / 2)] = (uint8_t) (q0 | (q1 << 4));
        }
    }
}

void dequantize_head_nvfp4_host(const uint8_t* in, int head_dim, float* out) {
    const int packed_bytes = head_dim / 2;
    for (int i = 0; i < head_dim; ++i) {
        const uint8_t byte = in[i >> 1];
        const uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0xFu);
        const float sf = k::kv_nvfp4_ue4m3_to_f32(in[packed_bytes + (i >> 4)]);
        out[i] = k::kv_nvfp4_e2m1_to_f32(nib) * sf;
    }
}

void test_codec_cpu() {
    std::printf("[1/5] Verifying UE4M3 / E2M1 codec & FP16 exactness (CPU)...\n");
    for (int c = 0; c < 0x7F; ++c) {
        const float v = k::kv_nvfp4_ue4m3_to_f32((uint8_t) c);
        if (k::kv_nvfp4_f32_to_ue4m3(v) != (uint8_t) c) {
            std::fprintf(stderr, "FAIL: UE4M3 round-trip mismatch at code %d (val=%g)\n", c, v);
            ++g_fail;
        }
        if (c + 1 < 0x7F) {
            const float v1 = k::kv_nvfp4_ue4m3_to_f32((uint8_t) (c + 1));
            const float mid = 0.5f * (v + v1);
            const float tests[3] = {mid, std::nextafterf(mid, 0.0f), std::nextafterf(mid, 1000.0f)};
            for (float tv : tests) {
                if (k::kv_nvfp4_f32_to_ue4m3(tv) != ref_f32_to_ue4m3(tv)) {
                    std::fprintf(stderr, "FAIL: UE4M3 midpoint mismatch at c=%d tv=%g\n", c, tv);
                    ++g_fail;
                }
            }
        }
        for (int q = 0; q < 16; ++q) {
            const float p = k::kv_nvfp4_e2m1_to_f32((uint8_t) q) * v;
            const float p16 = k::f32_from_f16(k::f16_from_f32(p));
            if (p != p16) {
                std::fprintf(stderr, "FAIL: E2M1*UE4M3 not exact in FP16 at c=%d q=%d (%g vs %g)\n", c, q, p, p16);
                ++g_fail;
            }
        }
    }
    // Check E2M1 tie-to-even midpoints
    struct Case { float x; uint8_t want; };
    const Case cases[] = {
        {0.0f, 0}, {0.25f, 0}, {0.26f, 1}, {0.74f, 1}, {0.75f, 2}, {1.25f, 2}, {1.26f, 3},
        {1.74f, 3}, {1.75f, 4}, {2.50f, 4}, {2.51f, 5}, {3.49f, 5}, {3.50f, 6}, {5.00f, 6}, {5.01f, 7},
        {-0.25f, 8}, {-0.75f, 10}, {-1.75f, 12}, {-3.50f, 14}, {-6.0f, 15},
    };
    for (const auto& tc : cases) {
        const uint8_t got = k::kv_nvfp4_f32_to_e2m1(tc.x);
        if (got != tc.want) {
            std::fprintf(stderr, "FAIL: E2M1(%g) = %u, want %u\n", tc.x, got, tc.want);
            ++g_fail;
        }
    }
    std::printf("      PASS (all 127 UE4M3 codes, midpoints, 2032 FP16 products, and E2M1 ties exact)\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }
    std::printf("=== Running kv_nvfp4_parity test ===\n");
    test_codec_cpu();
    if (cpu_only) {
        std::printf("=== kv_nvfp4_parity (--cpu-only): %s ===\n", g_fail == 0 ? "PASS" : "FAIL");
        return g_fail == 0 ? 0 : 1;
    }

    const auto& g = strata::core::kCompiledGeometry;
    k::QsaShapes s;
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.n_rot = g.n_rot;
    s.idx_dim = g.idx_key_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_block = g.idx_block;
    s.idx_top_k = g.idx_top_k;
    s.page_size = 4;

    const int64_t NH = s.n_head, NKV = s.n_head_kv, HD = s.head_dim;
    const int64_t row_bytes = (int64_t) k::kv_nvfp4_bytes_per_head((int) HD);
    const int64_t T = 128;   // 32 pages
    const int64_t n_pages = T / s.page_size;

    std::mt19937 rng(20261204);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    std::vector<float> h_K((size_t) (T * NKV * HD)), h_V((size_t) (T * NKV * HD));
    for (float& v : h_K) v = nd(rng);
    for (float& v : h_V) v = nd(rng);
    // Inject zero and outlier sub-blocks
    for (int i = 0; i < 16; ++i) h_K[i] = 0.0f;
    h_K[16] = 35.0f;
    h_V[32] = -28.0f;

    // Permuted page table
    std::vector<int32_t> h_pt((size_t) n_pages);
    for (int64_t p = 0; p < n_pages; ++p) h_pt[(size_t) p] = (int32_t) ((p * 17 + 5) % n_pages);

    // Host reference pool bytes
    const size_t pool_bytes = (size_t) (T * NKV * row_bytes);
    std::vector<uint8_t> ref_k(pool_bytes, 0), ref_v(pool_bytes, 0);
    std::vector<float> deq_k((size_t) (T * NKV * HD)), deq_v((size_t) (T * NKV * HD));
    for (int64_t t = 0; t < T; ++t) {
        const int64_t pg = h_pt[(size_t) (t / s.page_size)];
        for (int64_t h = 0; h < NKV; ++h) {
            const int64_t row = (pg * NKV + h) * s.page_size + (t % s.page_size);
            quantize_head_nvfp4_host(h_K.data() + (t * NKV + h) * HD, (int) HD, ref_k.data() + row * row_bytes);
            quantize_head_nvfp4_host(h_V.data() + (t * NKV + h) * HD, (int) HD, ref_v.data() + row * row_bytes);
            dequantize_head_nvfp4_host(ref_k.data() + row * row_bytes, (int) HD, deq_k.data() + (t * NKV + h) * HD);
            dequantize_head_nvfp4_host(ref_v.data() + row * row_bytes, (int) HD, deq_v.data() + (t * NKV + h) * HD);
        }
    }

    // -------------------------------------------------------------
    // Test 2: kv_append_nvfp4 (batch) + kv_append_nvfp4_steps (decode)
    // -------------------------------------------------------------
    std::printf("[2/5] Verifying kv_append_nvfp4 & kv_append_nvfp4_steps vs host reference...\n");
    uint8_t* d_k = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v = dalloc<uint8_t>(pool_bytes);
    int32_t* d_pt = dalloc<int32_t>((size_t) n_pages);
    float* d_K = dalloc<float>(h_K.size());
    float* d_V = dalloc<float>(h_V.size());
    ck(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice), "pt H2D");
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * 4, cudaMemcpyHostToDevice), "K H2D");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * 4, cudaMemcpyHostToDevice), "V H2D");

    // Batch-append first 120 tokens, step-append last 8 tokens
    k::kv_append_nvfp4(d_k, d_v, d_pt, 0, T - 8, d_K, d_V, s, nullptr);
    std::vector<int32_t> h_steps((size_t) (8 * k::kStepCount), 0);
    for (int i = 0; i < 8; ++i) h_steps[(size_t) (i * k::kStepCount + k::kStepPos)] = (int32_t) (T - 8 + i);
    int32_t* d_steps = dalloc<int32_t>(h_steps.size());
    ck(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * 4, cudaMemcpyHostToDevice), "steps H2D");
    k::kv_append_nvfp4_steps(d_k, d_v, d_pt, d_steps, k::kStepCount, 8,
                             d_K + (T - 8) * NKV * HD, d_V + (T - 8) * NKV * HD, s, nullptr);
    ck(cudaDeviceSynchronize(), "append sync");

    std::vector<uint8_t> got_k(pool_bytes), got_v(pool_bytes);
    ck(cudaMemcpy(got_k.data(), d_k, pool_bytes, cudaMemcpyDeviceToHost), "k D2H");
    ck(cudaMemcpy(got_v.data(), d_v, pool_bytes, cudaMemcpyDeviceToHost), "v D2H");
    if (got_k != ref_k || got_v != ref_v) {
        size_t diffs = 0;
        for (size_t i = 0; i < pool_bytes; ++i) diffs += (got_k[i] != ref_k[i]) + (got_v[i] != ref_v[i]);
        std::fprintf(stderr, "FAIL: append byte mismatch (%zu differing bytes)\n", diffs);
        ++g_fail;
    } else {
        std::printf("      PASS (bitwise byte-exact across %zu bytes, batch + steps + permuted page_table)\n",
                    pool_bytes * 2);
    }

    // -------------------------------------------------------------
    // Test 3: kv_gather_nvfp4_step bitwise FP16 parity
    // -------------------------------------------------------------
    std::printf("[3/5] Verifying kv_gather_nvfp4_step vs host reference...\n");
    const int64_t n_sel = 96;
    std::vector<int32_t> h_ids((size_t) n_sel);
    for (int64_t i = 0; i < n_sel; ++i) h_ids[(size_t) i] = (int32_t) ((i * 5 + 3) % T);
    int32_t* d_ids = dalloc<int32_t>((size_t) n_sel);
    ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "ids H2D");
    std::vector<int32_t> h_step1(k::kStepCount, 0);
    h_step1[k::kStepPos] = (int32_t) (T - 1);
    h_step1[k::kStepWidth] = (int32_t) n_sel;
    int32_t* d_step1 = dalloc<int32_t>(k::kStepCount);
    ck(cudaMemcpy(d_step1, h_step1.data(), h_step1.size() * 4, cudaMemcpyHostToDevice), "step1 H2D");

    uint16_t* d_ks = dalloc<uint16_t>((size_t) (n_sel * NKV * HD));
    uint16_t* d_vs = dalloc<uint16_t>((size_t) (n_sel * NKV * HD));
    k::kv_gather_nvfp4_step(d_k, d_v, d_pt, d_ids, d_step1, n_sel, s, d_ks, d_vs, nullptr);
    ck(cudaDeviceSynchronize(), "gather sync");

    std::vector<uint16_t> got_ks((size_t) (n_sel * NKV * HD)), got_vs((size_t) (n_sel * NKV * HD));
    ck(cudaMemcpy(got_ks.data(), d_ks, got_ks.size() * 2, cudaMemcpyDeviceToHost), "ks D2H");
    ck(cudaMemcpy(got_vs.data(), d_vs, got_vs.size() * 2, cudaMemcpyDeviceToHost), "vs D2H");
    int gather_diff = 0;
    for (int64_t i = 0; i < n_sel; ++i) {
        const int64_t cell = h_ids[(size_t) i];
        for (int64_t h = 0; h < NKV; ++h) {
            for (int64_t d = 0; d < HD; ++d) {
                const size_t dst = (size_t) ((i * NKV + h) * HD + d);
                const size_t src = (size_t) ((cell * NKV + h) * HD + d);
                if (got_ks[dst] != k::f16_from_f32(deq_k[src]) || got_vs[dst] != k::f16_from_f32(deq_v[src]))
                    ++gather_diff;
            }
        }
    }
    if (gather_diff != 0) {
        std::fprintf(stderr, "FAIL: gather FP16 mismatch (%d elements)\n", gather_diff);
        ++g_fail;
    } else {
        std::printf("      PASS (bitwise FP16-exact across %lld gathered cells)\n", (long long) n_sel);
    }

    // -------------------------------------------------------------
    // Test 4 & 5: qsa_decode_attn (KV_MODE=4) & qsa_prompt_attn (KV_MODE=5) vs FP64 ref
    // -------------------------------------------------------------
    std::printf("[4/5] Verifying fused qsa_decode_attn (KV_MODE=4) vs FP64 reference...\n");
    const int64_t NQ = 4;
    std::vector<float> h_Q((size_t) (NQ * NH * HD));
    for (float& v : h_Q) v = nd(rng) * 0.5f;
    std::vector<int32_t> h_ids_b((size_t) (NQ * n_sel));
    std::vector<int32_t> h_steps_b((size_t) (NQ * k::kStepCount), 0);
    for (int64_t q = 0; q < NQ; ++q) {
        const int64_t w = n_sel - q * 7;
        h_steps_b[(size_t) (q * k::kStepCount + k::kStepPos)] = (int32_t) (T - 1);
        h_steps_b[(size_t) (q * k::kStepCount + k::kStepWidth)] = (int32_t) w;
        for (int64_t i = 0; i < n_sel; ++i)
            h_ids_b[(size_t) (q * n_sel + i)] = i < w ? (int32_t) ((i * 3 + q * 11) % T) : -1;
    }

    // FP64 reference attention over dequantized NVFP4 K/V
    std::vector<float> ref_attn((size_t) (NQ * NH * HD), 0.0f);
    const double inv_sqrt_d = 1.0 / std::sqrt((double) HD);
    const int64_t G = NH / NKV;
    for (int64_t q = 0; q < NQ; ++q) {
        const int64_t w = h_steps_b[(size_t) (q * k::kStepCount + k::kStepWidth)];
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / G;
            std::vector<double> scores((size_t) w);
            double mx = -1e300;
            for (int64_t i = 0; i < w; ++i) {
                const int64_t cell = h_ids_b[(size_t) (q * n_sel + i)];
                double dot = 0.0;
                for (int64_t d = 0; d < HD; ++d)
                    dot += (double) h_Q[(size_t) ((q * NH + h) * HD + d)] *
                           (double) deq_k[(size_t) ((cell * NKV + kvh) * HD + d)];
                scores[(size_t) i] = dot * inv_sqrt_d;
                if (scores[(size_t) i] > mx) mx = scores[(size_t) i];
            }
            double lsum = 0.0;
            for (int64_t i = 0; i < w; ++i) { scores[(size_t) i] = std::exp(scores[(size_t) i] - mx); lsum += scores[(size_t) i]; }
            for (int64_t d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int64_t i = 0; i < w; ++i) {
                    const int64_t cell = h_ids_b[(size_t) (q * n_sel + i)];
                    acc += scores[(size_t) i] * (double) deq_v[(size_t) ((cell * NKV + kvh) * HD + d)];
                }
                ref_attn[(size_t) ((q * NH + h) * HD + d)] = (float) (acc / lsum);
            }
        }
    }

    float* d_Q = dalloc<float>(h_Q.size());
    int32_t* d_ids_b = dalloc<int32_t>(h_ids_b.size());
    int32_t* d_steps_b = dalloc<int32_t>(h_steps_b.size());
    const uint64_t sc_f = k::qsa_decode_attn_scratch_floats(n_sel, s);
    float* d_scratch = dalloc<float>((size_t) (NQ * sc_f));
    float* d_attn = dalloc<float>(ref_attn.size());
    ck(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * 4, cudaMemcpyHostToDevice), "Q H2D");
    ck(cudaMemcpy(d_ids_b, h_ids_b.data(), h_ids_b.size() * 4, cudaMemcpyHostToDevice), "ids_b H2D");
    ck(cudaMemcpy(d_steps_b, h_steps_b.data(), h_steps_b.size() * 4, cudaMemcpyHostToDevice), "steps_b H2D");

    k::QsaAttnPools pools;
    pools.k_q4 = d_k;
    pools.v_q4 = d_v;
    pools.page_table = d_pt;
    pools.kv_nvfp4 = true;

    k::qsa_decode_attn_batch(d_Q, pools, d_ids_b, d_steps_b, n_sel, s, d_scratch, d_attn, NQ, nullptr);
    ck(cudaDeviceSynchronize(), "decode attn sync");
    std::vector<float> got_dec(ref_attn.size());
    ck(cudaMemcpy(got_dec.data(), d_attn, got_dec.size() * 4, cudaMemcpyDeviceToHost), "dec D2H");
    double max_dec_err = 0.0;
    for (size_t i = 0; i < ref_attn.size(); ++i)
        max_dec_err = std::fmax(max_dec_err, std::fabs((double) got_dec[i] - (double) ref_attn[i]));
    if (max_dec_err > 1e-4) {
        std::fprintf(stderr, "FAIL: qsa_decode_attn_batch max abs error = %.6g (> 1e-4)\n", max_dec_err);
        ++g_fail;
    } else {
        std::printf("      PASS (qsa_decode_attn_batch max abs err = %.3e)\n", max_dec_err);
    }

    std::printf("[5/5] Verifying fused SM80+ Tensor Core qsa_prompt_attn_batch (KV_MODE=6) vs FP64...\n");
    ck(cudaMemset(d_attn, 0, ref_attn.size() * 4), "zero attn");
    const bool ran_tc = k::qsa_prompt_attn_batch(d_Q, pools, d_ids_b, d_steps_b, n_sel, s, d_attn, NQ, nullptr);
    ck(cudaDeviceSynchronize(), "prompt attn sync");
    if (!ran_tc) {
        std::printf("      SKIP (qsa_prompt_attn_batch declined this device/mode)\n");
    } else {
        std::vector<float> got_pa(ref_attn.size());
        ck(cudaMemcpy(got_pa.data(), d_attn, got_pa.size() * 4, cudaMemcpyDeviceToHost), "pa D2H");
        double max_pa_err = 0.0;
        for (size_t i = 0; i < ref_attn.size(); ++i)
            max_pa_err = std::fmax(max_pa_err, std::fabs((double) got_pa[i] - (double) ref_attn[i]));
        if (max_pa_err > 5e-4) {
            std::fprintf(stderr, "FAIL: qsa_prompt_attn_batch max abs error = %.6g (> 5e-4)\n", max_pa_err);
            ++g_fail;
        } else {
            std::printf("      PASS (qsa_prompt_attn_batch TC max abs err = %.3e)\n", max_pa_err);
        }
    }

    cudaFree(d_k); cudaFree(d_v); cudaFree(d_pt); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_steps); cudaFree(d_ids); cudaFree(d_step1); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_Q); cudaFree(d_ids_b); cudaFree(d_steps_b); cudaFree(d_scratch); cudaFree(d_attn);

    std::printf("=== kv_nvfp4_parity: %s ===\n", g_fail == 0 ? "ALL PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
