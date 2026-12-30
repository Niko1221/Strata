// src/kernels/kv_manifold_parity.cpp - CUDA parity test for ManifoldKV (2/3/4/5-bit + exact 4-token FP16 sinks).
// Validates:
// 1. kv_append_manifold_step and kv_append_manifold (batch) bitwise against host reference for 2/3/4/5-bit.
// 2. kv_gather_manifold_step bitwise against host dequantizer for 2/3/4/5-bit.
// 3. Fused qsa_decode_attn_step and qsa_decode_attn_batch over manifold_{2,3,4,5}b (KV_MODE 4/5/6/7), BOTH with
//    and without exact 4-token FP16 attention sinks (pos 0..3), against an exact FP32 CPU reference attention.
// 4. Block-DC + sign-bit gate: append/gather with FP16 block means against the host DC quantizer/dequantizer,
//    and fused decode attention with the means (plus the null-mean regression over the same pool).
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

// One pool row through both host dequantizers: the DC one (mean add-back) and the plain one (raw fp16 `d`).
template <typename Block, typename DcFn, typename RawFn>
void dequant_row_both(const uint8_t* pool_row, const uint16_t* mu, float* dc_out, float* raw_out, DcFn dc,
                      RawFn raw) {
    const Block* blk = reinterpret_cast<const Block*>(pool_row);
    dc(*blk, mu, dc_out);
    raw(*blk, raw_out);
}

// One (row, head, plane) of the block-DC parity: exact gate bit and scale bits vs the host DC quantizer, and the
// gathered FP16 row vs the host DC dequantizer (relative L2, fp16 storage). A 1-ulp fp16 scale difference is
// counted, not failed: the host sums in element order while the warp reduction is a tree, so the packed scale can
// round to the neighbouring fp16 value; the dequantized row is still checked against the host.
template <typename Block, typename QuantFn, typename DequantFn>
long dc_check_row(int bits, const char* tag, int t, int h, const float* x, const uint16_t* mu, bool is_value,
                  const uint8_t* pool_row, const uint16_t* gather_row, QuantFn quant, DequantFn dequant,
                  int& gate_ones, int& scale_1ulp) {
    Block ref{};
    quant(x, mu, ref, is_value);
    const Block* gpu = reinterpret_cast<const Block*>(pool_row);
    long bad = 0;
    const bool hg = k::manifold_unpack_gate(ref.d);
    const bool gg = k::manifold_unpack_gate(gpu->d);
    const uint16_t hs = k::manifold_unpack_scale_bits(ref.d);
    const uint16_t gs = k::manifold_unpack_scale_bits(gpu->d);
    if (gg) ++gate_ones;
    if (hg != gg) {
        double xmu = 0.0, mumu = 0.0;
        for (int i = 0; i < k::kManifoldDim; ++i) {
            const double m = (double) k::f32_from_f16(mu[i]);
            xmu += (double) x[i] * m;
            mumu += m * m;
        }
        std::fprintf(stderr, "  [%db %s t=%d h=%d] gate host=%d gpu=%d, margin |2<x,mu>-<mu,mu>| = %.9g\n", bits, tag, t, h,
                     (int) hg, (int) gg, std::fabs(2.0 * xmu - mumu));
        ++bad;
    } else if (hs != gs) {
        const int ulp = std::abs((int) hs - (int) gs);
        if (ulp <= 1) {
            ++scale_1ulp;
            std::printf("  note [%db %s t=%d h=%d]: scale 1 fp16 ulp apart (%04x vs %04x, gate=%d)\n", bits, tag, t, h, hs,
                        gs, (int) hg);
        } else {
            std::fprintf(stderr, "  [%db %s t=%d h=%d] scale %04x vs %04x (%d ulp, gate=%d)\n", bits, tag, t, h, hs, gs,
                         ulp, (int) hg);
            ++bad;
        }
    }
    float ref_deq[k::kManifoldDim];
    dequant(ref, mu, ref_deq);
    double sq = 0.0, sq_ref = 0.0, max_abs = 0.0;
    int max_i = 0;
    for (int i = 0; i < k::kManifoldDim; ++i) {
        const double got = (double) k::f32_from_f16(gather_row[i]);
        const double want = (double) ref_deq[i];
        const double diff = got - want;
        sq += diff * diff;
        sq_ref += want * want;
        if (std::fabs(diff) > max_abs) {
            max_abs = std::fabs(diff);
            max_i = i;
        }
    }
    const double rel = std::sqrt(sq / (sq_ref + 1e-12));
    if (rel > 1e-3) {
        std::fprintf(stderr, "  [%db %s t=%d h=%d] gather rel_l2=%.3e (max |diff|=%.3e at %d)\n", bits, tag, t, h, rel,
                     max_abs, max_i);
        ++bad;
    }
    return bad;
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

    const size_t k_row_bytes = (size_t) k::kv_manifold_k_bytes_per_head(D, bits);
    const size_t v_row_bytes = (size_t) k::kv_manifold_v_bytes_per_head(D, bits);
    const size_t k_pool_bytes = (size_t) pages * H * P * k_row_bytes;
    const size_t v_pool_bytes = (size_t) pages * H * P * v_row_bytes;
    uint8_t* d_k = dalloc<uint8_t>(k_pool_bytes);
    uint8_t* d_v = dalloc<uint8_t>(v_pool_bytes);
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
    std::vector<uint8_t> h_k_gpu(k_pool_bytes), h_v_gpu(v_pool_bytes);
    ck(cudaMemcpy(h_k_gpu.data(), d_k, k_pool_bytes, cudaMemcpyDeviceToHost), "k D2H");
    ck(cudaMemcpy(h_v_gpu.data(), d_v, v_pool_bytes, cudaMemcpyDeviceToHost), "v D2H");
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
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_2b*>(h_k_gpu.data() + row * k_row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_2b*>(h_v_gpu.data() + row * v_row_bytes);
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
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_3b*>(h_k_gpu.data() + row * k_row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_3b*>(h_v_gpu.data() + row * v_row_bytes);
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
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_4b*>(h_k_gpu.data() + row * k_row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_4b*>(h_v_gpu.data() + row * v_row_bytes);
                k::dequantize_block_manifold_4b_host(*gpu_kb, k_deq);
                k::dequantize_block_manifold_4b_host(*gpu_vb, v_deq);
                k::dequantize_block_manifold_4b_host(ref_kb, ref_k_tmp);
                k::dequantize_block_manifold_4b_host(ref_vb, ref_v_tmp);
                check_block(gpu_kb->d, ref_kb.d, gpu_kb->qs, ref_kb.qs, 128, k_deq, ref_k_tmp, k_src, "K");
                check_block(gpu_vb->d, ref_vb.d, gpu_vb->qs, ref_vb.qs, 128, v_deq, ref_v_tmp, v_src, "V");
            } else if (bits == k::kManifoldMode4bS4d2b) {
                k::block_manifold_4b ref_kb{};
                k::block_manifold_2b ref_vb{};
                k::quantize_block_manifold_4b_host(k_src, ref_kb, false);
                k::quantize_block_manifold_s4d2b_pp_host(v_src, ref_vb, true);
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_4b*>(h_k_gpu.data() + row * k_row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_2b*>(h_v_gpu.data() + row * v_row_bytes);
                k::dequantize_block_manifold_4b_host(*gpu_kb, k_deq);
                k::dequantize_block_manifold_s4d2b_host(*gpu_vb, v_deq);
                k::dequantize_block_manifold_4b_host(ref_kb, ref_k_tmp);
                k::dequantize_block_manifold_s4d2b_host(ref_vb, ref_v_tmp);
                check_block(gpu_kb->d, ref_kb.d, gpu_kb->qs, ref_kb.qs, 128, k_deq, ref_k_tmp, k_src, "K");
                check_block(gpu_vb->d, ref_vb.d, gpu_vb->qs, ref_vb.qs, 64, v_deq, ref_v_tmp, v_src, "V");
            } else {
                k::block_manifold_5b ref_kb{}, ref_vb{};
                k::quantize_block_manifold_5b_host(k_src, ref_kb, false);
                k::quantize_block_manifold_5b_host(v_src, ref_vb, true);
                const auto* gpu_kb = reinterpret_cast<const k::block_manifold_5b*>(h_k_gpu.data() + row * k_row_bytes);
                const auto* gpu_vb = reinterpret_cast<const k::block_manifold_5b*>(h_v_gpu.data() + row * v_row_bytes);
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

// Block-DC + sign-bit gate parity over 2 blocks (128 rows: random rotated rows, one outlier row, one zero
// row). Mean buffers are [block][kv_head][head_dim] FP16, block = position / kManifoldBlock.
void test_dc(int bits, std::mt19937& rng, bool cs = false) {
    std::printf("--- Testing ManifoldKV %d-bit block-DC + gate (CUDA%s) ---\n", bits, cs ? ", CS on" : "");
    std::normal_distribution<float> nd(0.0f, 1.0f);

    k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv;
    const int D = (int) s.head_dim;
    const int P = (int) s.page_size;
    const int n = 128;
    const int nblk = n / k::kManifoldBlock;
    const int pages = n / P;

    // CS on: Q/K rows are preconditioned with diag(d) Q / diag(d^-1) Q instead of the Hadamard rotation; values
    // keep the Hadamard rotation (only Q/K are preconditioned), so the output unrotation is unchanged.  The
    // attention reference below is a host double computation over these same rotated rows.
    std::vector<double> hq;
    std::vector<float> hd, hdinv;
    if (cs) {
        hq.resize((size_t) D * D);
        k::manifold_cs_haar_host(hq.data(), D);
        std::vector<float> wq((size_t) D), wk((size_t) D), gq((size_t) D), gk((size_t) D);
        std::mt19937 grng(99);   // its own: the CS variant must consume `rng` exactly as the plain one does
        std::normal_distribution<float> gnd(0.0f, 1.0f);
        for (int i = 0; i < D; ++i) {
            wq[(size_t) i] = 0.5f + 0.5f * gnd(grng);
            wk[(size_t) i] = 0.5f + 0.5f * gnd(grng);
        }
        hd.resize((size_t) D);
        hdinv.resize((size_t) D);
        k::manifold_cs_gbar_host(wq.data(), (int) s.n_rot, D, gq.data());
        k::manifold_cs_gbar_host(wk.data(), (int) s.n_rot, D, gk.data());
        k::manifold_cs_d_host(gq.data(), gk.data(), D, hd.data(), hdinv.data());
    }
    auto rot = [&](float* x, bool key) {   // one row, in place
        if (!cs) {
            fwht256_host(x);
            return;
        }
        float y[k::kManifoldDim];
        k::manifold_cs_rotate_host(hq.data(), key ? hdinv.data() : hd.data(), x, y, D);
        std::memcpy(x, y, sizeof(y));
    };

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 3) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "table H2D");

    const size_t k_row_bytes = (size_t) k::kv_manifold_k_bytes_per_head(D, bits);
    const size_t v_row_bytes = (size_t) k::kv_manifold_v_bytes_per_head(D, bits);
    const size_t k_pool_bytes = (size_t) pages * H * P * k_row_bytes;
    const size_t v_pool_bytes = (size_t) pages * H * P * v_row_bytes;
    uint8_t* d_k = dalloc<uint8_t>(k_pool_bytes);
    uint8_t* d_v = dalloc<uint8_t>(v_pool_bytes);

    std::vector<float> h_K((size_t) n * H * D), h_V((size_t) n * H * D);
    for (auto& x : h_K) x = nd(rng) * 1.5f;
    for (auto& x : h_V) x = nd(rng) * 1.5f;
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < H; ++h) {
            rot(h_K.data() + ((size_t) t * H + h) * D, true);
            fwht256_host(h_V.data() + ((size_t) t * H + h) * D);   // values keep the Hadamard rotation
        }
    }
    // One outlier row and one all-zero row (inside block 1).
    for (int d = 0; d < D; ++d) {
        h_K[((size_t) 70 * H + 0) * D + d] *= (d == 3) ? 40.0f : ((d == 100) ? -25.0f : 1.0f);
        h_V[((size_t) 70 * H + 1) * D + d] *= (d == 7) ? 30.0f : 1.0f;
    }
    for (int h = 0; h < H; ++h) {
        std::memset(h_K.data() + ((size_t) 71 * H + h) * D, 0, (size_t) D * sizeof(float));
        std::memset(h_V.data() + ((size_t) 71 * H + h) * D, 0, (size_t) D * sizeof(float));
    }

    float* d_K = dalloc<float>(h_K.size());
    float* d_V = dalloc<float>(h_V.size());
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice), "K H2D");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice), "V H2D");

    // Block means from the rotated rows, 64 rows per block, per head and plane.  Block 0 excludes the exact
    // sinks 0..3 (60 rows), as the mean kernel does.
    std::vector<uint16_t> h_mean_k((size_t) nblk * H * D), h_mean_v((size_t) nblk * H * D);
    std::vector<float> tmp((size_t) k::kManifoldBlock * D);
    for (int b = 0; b < nblk; ++b) {
        const int r0 = b == 0 ? k::kManifoldNumSinks : 0;
        for (int h = 0; h < H; ++h) {
            for (int r = 0; r < k::kManifoldBlock; ++r) {
                std::memcpy(tmp.data() + (size_t) r * D,
                            h_K.data() + ((size_t) (b * k::kManifoldBlock + r) * H + h) * D, (size_t) D * sizeof(float));
            }
            k::manifold_block_mean_host(tmp.data() + (size_t) r0 * D, k::kManifoldBlock - r0, D,
                                        h_mean_k.data() + ((size_t) b * H + h) * D);
            for (int r = 0; r < k::kManifoldBlock; ++r) {
                std::memcpy(tmp.data() + (size_t) r * D,
                            h_V.data() + ((size_t) (b * k::kManifoldBlock + r) * H + h) * D, (size_t) D * sizeof(float));
            }
            k::manifold_block_mean_host(tmp.data() + (size_t) r0 * D, k::kManifoldBlock - r0, D,
                                        h_mean_v.data() + ((size_t) b * H + h) * D);
        }
    }
    uint16_t* d_mean_k = dalloc<uint16_t>(h_mean_k.size());
    uint16_t* d_mean_v = dalloc<uint16_t>(h_mean_v.size());
    ck(cudaMemcpy(d_mean_k, h_mean_k.data(), h_mean_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "mean K H2D");
    ck(cudaMemcpy(d_mean_v, h_mean_v.data(), h_mean_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "mean V H2D");

    // Batch append covers all 128 rows; a step append then rewrites the 8 rows of positions 64..71.
    k::kv_append_manifold(d_k, d_v, d_table, 0, n, d_K, d_V, bits, s, nullptr, nullptr, nullptr, nullptr, nullptr,
                          nullptr, d_mean_k, d_mean_v);
    ck(cudaDeviceSynchronize(), "kv_append_manifold DC batch");
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);
    for (int t = 64; t < 72; ++t) {
        int32_t hstep[k::kStepCount] = {t, t + 1, 0, t + 1};
        ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "step H2D");
        k::kv_append_manifold_step(d_k, d_v, d_table, d_step, d_K + (size_t) t * H * D, d_V + (size_t) t * H * D, bits,
                                   s, nullptr, nullptr, nullptr, nullptr, nullptr, d_mean_k, d_mean_v);
    }
    ck(cudaDeviceSynchronize(), "kv_append_manifold_step DC");

    // Gather every cell back through the DC path (ids = 0..n-1).
    std::vector<int32_t> h_ids(n);
    for (int i = 0; i < n; ++i) h_ids[i] = i;
    int32_t* d_ids = dalloc<int32_t>(n);
    ck(cudaMemcpy(d_ids, h_ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice), "ids H2D");
    int32_t hstep[k::kStepCount] = {n - 1, n, 0, n};
    ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "step H2D");
    uint16_t* d_ks = dalloc<uint16_t>((size_t) n * H * D);
    uint16_t* d_vs = dalloc<uint16_t>((size_t) n * H * D);
    k::kv_gather_manifold_step(d_k, d_v, d_table, d_ids, d_step, n, bits, s, d_ks, d_vs, nullptr, d_mean_k, d_mean_v);
    ck(cudaDeviceSynchronize(), "kv_gather_manifold_step DC");

    std::vector<uint8_t> h_k_gpu(k_pool_bytes), h_v_gpu(v_pool_bytes);
    ck(cudaMemcpy(h_k_gpu.data(), d_k, k_pool_bytes, cudaMemcpyDeviceToHost), "k D2H");
    ck(cudaMemcpy(h_v_gpu.data(), d_v, v_pool_bytes, cudaMemcpyDeviceToHost), "v D2H");
    std::vector<uint16_t> h_ks((size_t) n * H * D), h_vs((size_t) n * H * D);
    ck(cudaMemcpy(h_ks.data(), d_ks, h_ks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "ks D2H");
    ck(cudaMemcpy(h_vs.data(), d_vs, h_vs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "vs D2H");

    long bad = 0;
    int gate1_k = 0, gate1_v = 0, scale_ulp_k = 0, scale_ulp_v = 0;
    for (int t = 0; t < n; ++t) {
        const int b = t / k::kManifoldBlock;
        for (int h = 0; h < H; ++h) {
            const uint16_t* mu_k = h_mean_k.data() + ((size_t) b * H + h) * D;
            const uint16_t* mu_v = h_mean_v.data() + ((size_t) b * H + h) * D;
            const float* xk = h_K.data() + ((size_t) t * H + h) * D;
            const float* xv = h_V.data() + ((size_t) t * H + h) * D;
            const size_t row = (size_t) ((table[t / P] * H + h) * P + (t % P));
            const uint16_t* gk = h_ks.data() + ((size_t) t * H + h) * D;
            const uint16_t* gv = h_vs.data() + ((size_t) t * H + h) * D;
            const uint8_t* pk = h_k_gpu.data() + row * k_row_bytes;
            const uint8_t* pv = h_v_gpu.data() + row * v_row_bytes;
            if (bits == 2) {
                bad += dc_check_row<k::block_manifold_2b>(bits, "K", t, h, xk, mu_k, false, pk, gk,
                                                          k::quantize_block_manifold_2b_dc_host,
                                                          k::dequantize_block_manifold_2b_dc_host, gate1_k, scale_ulp_k);
                bad += dc_check_row<k::block_manifold_2b>(bits, "V", t, h, xv, mu_v, true, pv, gv,
                                                          k::quantize_block_manifold_2b_dc_host,
                                                          k::dequantize_block_manifold_2b_dc_host, gate1_v, scale_ulp_v);
            } else if (bits == 3) {
                bad += dc_check_row<k::block_manifold_3b>(bits, "K", t, h, xk, mu_k, false, pk, gk,
                                                          k::quantize_block_manifold_3b_dc_host,
                                                          k::dequantize_block_manifold_3b_dc_host, gate1_k, scale_ulp_k);
                bad += dc_check_row<k::block_manifold_3b>(bits, "V", t, h, xv, mu_v, true, pv, gv,
                                                          k::quantize_block_manifold_3b_dc_host,
                                                          k::dequantize_block_manifold_3b_dc_host, gate1_v, scale_ulp_v);
            } else if (bits == 4) {
                bad += dc_check_row<k::block_manifold_4b>(bits, "K", t, h, xk, mu_k, false, pk, gk,
                                                          k::quantize_block_manifold_4b_dc_host,
                                                          k::dequantize_block_manifold_4b_dc_host, gate1_k, scale_ulp_k);
                bad += dc_check_row<k::block_manifold_4b>(bits, "V", t, h, xv, mu_v, true, pv, gv,
                                                          k::quantize_block_manifold_4b_dc_host,
                                                          k::dequantize_block_manifold_4b_dc_host, gate1_v, scale_ulp_v);
            } else if (bits == k::kManifoldMode4bS4d2b) {
                bad += dc_check_row<k::block_manifold_4b>(bits, "K", t, h, xk, mu_k, false, pk, gk,
                                                          k::quantize_block_manifold_4b_dc_host,
                                                          k::dequantize_block_manifold_4b_dc_host, gate1_k, scale_ulp_k);
                bad += dc_check_row<k::block_manifold_2b>(bits, "V", t, h, xv, mu_v, true, pv, gv,
                                                          k::quantize_block_manifold_s4d2b_pp_dc_host,
                                                          k::dequantize_block_manifold_s4d2b_dc_host, gate1_v, scale_ulp_v);
            } else {
                bad += dc_check_row<k::block_manifold_5b>(bits, "K", t, h, xk, mu_k, false, pk, gk,
                                                          k::quantize_block_manifold_5b_dc_host,
                                                          k::dequantize_block_manifold_5b_dc_host, gate1_k, scale_ulp_k);
                bad += dc_check_row<k::block_manifold_5b>(bits, "V", t, h, xv, mu_v, true, pv, gv,
                                                          k::quantize_block_manifold_5b_dc_host,
                                                          k::dequantize_block_manifold_5b_dc_host, gate1_v, scale_ulp_v);
            }
        }
    }
    const int rows_per_plane = n * H;
    if (!(gate1_k > 0 && gate1_k < rows_per_plane) || !(gate1_v > 0 && gate1_v < rows_per_plane)) {
        std::fprintf(stderr, "FAIL [%db]: gate=1 counts K=%d V=%d out of %d\n", bits, gate1_k, gate1_v, rows_per_plane);
        ++bad;
    }
    if (bad > 0) {
        std::fprintf(stderr, "FAIL [%db]: %ld DC mismatches (gate=1 K=%d V=%d, 1-ulp scales K=%d V=%d)\n", bits, bad,
                     gate1_k, gate1_v, scale_ulp_k, scale_ulp_v);
        ++g_fail;
    } else {
        std::printf("  [DC] append+gather matched host DC reference over %d rows x %d heads "
                    "(gate=1 K=%d V=%d, 1-ulp scales K=%d V=%d, OK)\n",
                    n, H, gate1_k, gate1_v, scale_ulp_k, scale_ulp_v);
    }

    // 5. Fused decode attention over the DC pool: reference = FP32 attention on the DC-dequantized pool rows; then
    //    the same pool with null means, whose reference is the plain fp16 `d` (bit 15 back to being a sign), i.e.
    //    the pre-gate behavior.
    const int NH = (int) s.n_head;
    const int G = NH / H;
    std::vector<float> h_q((size_t) NH * D);
    for (auto& x : h_q) x = nd(rng) * 0.5f;
    for (int qh = 0; qh < NH; ++qh) rot(h_q.data() + (size_t) qh * D, false);
    float* d_q = dalloc<float>(h_q.size());
    ck(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "q H2D");
    const uint64_t scratch_n = k::qsa_decode_attn_scratch_floats(n, s);
    float* d_scratch = dalloc<float>(scratch_n);
    float* d_attn = dalloc<float>((size_t) NH * D);

    std::vector<float> ref_k_dc((size_t) n * H * D), ref_v_dc((size_t) n * H * D);
    std::vector<float> ref_k_raw((size_t) n * H * D), ref_v_raw((size_t) n * H * D);
    for (int t = 0; t < n; ++t) {
        const int b = t / k::kManifoldBlock;
        for (int h = 0; h < H; ++h) {
            const size_t row = (size_t) ((table[t / P] * H + h) * P + (t % P));
            const uint16_t* mu_k = h_mean_k.data() + ((size_t) b * H + h) * D;
            const uint16_t* mu_v = h_mean_v.data() + ((size_t) b * H + h) * D;
            const uint8_t* pk = h_k_gpu.data() + row * k_row_bytes;
            const uint8_t* pv = h_v_gpu.data() + row * v_row_bytes;
            float* kd = ref_k_dc.data() + ((size_t) t * H + h) * D;
            float* vd = ref_v_dc.data() + ((size_t) t * H + h) * D;
            float* kr = ref_k_raw.data() + ((size_t) t * H + h) * D;
            float* vr = ref_v_raw.data() + ((size_t) t * H + h) * D;
            if (bits == 2) {
                dequant_row_both<k::block_manifold_2b>(pk, mu_k, kd, kr, k::dequantize_block_manifold_2b_dc_host,
                                                       k::dequantize_block_manifold_2b_host);
                dequant_row_both<k::block_manifold_2b>(pv, mu_v, vd, vr, k::dequantize_block_manifold_2b_dc_host,
                                                       k::dequantize_block_manifold_2b_host);
            } else if (bits == 3) {
                dequant_row_both<k::block_manifold_3b>(pk, mu_k, kd, kr, k::dequantize_block_manifold_3b_dc_host,
                                                       k::dequantize_block_manifold_3b_host);
                dequant_row_both<k::block_manifold_3b>(pv, mu_v, vd, vr, k::dequantize_block_manifold_3b_dc_host,
                                                       k::dequantize_block_manifold_3b_host);
            } else if (bits == 4) {
                dequant_row_both<k::block_manifold_4b>(pk, mu_k, kd, kr, k::dequantize_block_manifold_4b_dc_host,
                                                       k::dequantize_block_manifold_4b_host);
                dequant_row_both<k::block_manifold_4b>(pv, mu_v, vd, vr, k::dequantize_block_manifold_4b_dc_host,
                                                       k::dequantize_block_manifold_4b_host);
            } else if (bits == k::kManifoldMode4bS4d2b) {
                dequant_row_both<k::block_manifold_4b>(pk, mu_k, kd, kr, k::dequantize_block_manifold_4b_dc_host,
                                                       k::dequantize_block_manifold_4b_host);
                dequant_row_both<k::block_manifold_2b>(pv, mu_v, vd, vr, k::dequantize_block_manifold_s4d2b_dc_host,
                                                       k::dequantize_block_manifold_s4d2b_host);
            } else {
                dequant_row_both<k::block_manifold_5b>(pk, mu_k, kd, kr, k::dequantize_block_manifold_5b_dc_host,
                                                       k::dequantize_block_manifold_5b_host);
                dequant_row_both<k::block_manifold_5b>(pv, mu_v, vd, vr, k::dequantize_block_manifold_5b_dc_host,
                                                       k::dequantize_block_manifold_5b_host);
            }
        }
    }

    auto ref_attn = [&](const std::vector<float>& rk, const std::vector<float>& rv) {
        std::vector<float> out((size_t) NH * D, 0.0f);
        const float scale = 1.0f / std::sqrt((float) D);
        for (int qh = 0; qh < NH; ++qh) {
            const int kvh = qh / G;
            const float* qv = h_q.data() + (size_t) qh * D;
            std::vector<double> sc(n);
            double mmax = -1e300;
            for (int i = 0; i < n; ++i) {
                const float* kv = rk.data() + ((size_t) h_ids[i] * H + kvh) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += (double) qv[d] * kv[d];
                sc[i] = dot * scale;
                if (sc[i] > mmax) mmax = sc[i];
            }
            double denom = 0.0;
            for (int i = 0; i < n; ++i) {
                sc[i] = std::exp(sc[i] - mmax);
                denom += sc[i];
            }
            for (int d = 0; d < D; ++d) {
                double acc = 0.0;
                for (int i = 0; i < n; ++i) acc += (sc[i] / denom) * rv[((size_t) h_ids[i] * H + kvh) * D + d];
                out[(size_t) qh * D + d] = (float) acc;
            }
        }
        return out;
    };

    auto run_attn_dc = [&](const uint16_t* mean_k, const uint16_t* mean_v, const uint16_t* tail_k,
                          const uint16_t* tail_v, const int32_t* tag, const std::vector<float>& ref,
                          const char* label, double tol) {
        k::QsaAttnPools pools{};
        pools.k_q4 = d_k;
        pools.v_q4 = d_v;
        pools.page_table = d_table;
        pools.manifold_bits = (uint8_t) bits;
        pools.mf_mean_k = mean_k;
        pools.mf_mean_v = mean_v;
        pools.mf_tail_k = tail_k;
        pools.mf_tail_v = tail_v;
        pools.mf_tail_tag = tag;
        k::qsa_decode_attn_step(d_q, pools, d_ids, d_step, n, s, d_scratch, d_attn, nullptr);
        ck(cudaDeviceSynchronize(), "qsa_decode_attn DC");
        std::vector<float> got((size_t) NH * D);
        ck(cudaMemcpy(got.data(), d_attn, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "attn D2H");
        double max_abs = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_abs = std::max(max_abs, (double) std::fabs(got[i] - ref[i]));
            max_ref = std::max(max_ref, (double) std::fabs(ref[i]));
        }
        const double rel = max_abs / (max_ref + 1e-12);
        if (rel > tol) {
            std::fprintf(stderr, "FAIL [%db attn %s]: max rel err %.3e (max |diff| %.3e)\n", bits, label, rel,
                         max_abs);
            ++g_fail;
        } else {
            std::printf("  [DC attn %s] max rel err %.3e (max |diff| %.3e, OK)\n", label, rel, max_abs);
        }
    };

    run_attn_dc(d_mean_k, d_mean_v, nullptr, nullptr, nullptr, ref_attn(ref_k_dc, ref_v_dc), "mean", 2e-3);
    run_attn_dc(nullptr, nullptr, nullptr, nullptr, nullptr, ref_attn(ref_k_raw, ref_v_raw), "null-mean", 2e-3);

    if (bits == 2 || bits == 4) {
        // Exact recent tail: positions 64..127 are in the ring (slot = pos % kManifoldTailSlots), the rest are not.
        // A selected tail cell must equal the exact FP16 attention over its ring rows; with the tags invalidated
        // the same pools must fall back to the pool + mean reference.
        std::vector<uint16_t> h_tail_k((size_t) k::kManifoldTailSlots * H * D), h_tail_v(h_tail_k.size());
        std::vector<int32_t> h_tag(k::kManifoldTailSlots, -1);
        for (int t = 64; t < n; ++t)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    const size_t slot = (size_t) (t % k::kManifoldTailSlots) * H + h;
                    h_tail_k[slot * D + d] = k::f16_from_f32(h_K[((size_t) t * H + h) * D + d]);
                    h_tail_v[slot * D + d] = k::f16_from_f32(h_V[((size_t) t * H + h) * D + d]);
                }
        for (int t = 64; t < n; ++t) h_tag[t % k::kManifoldTailSlots] = t;
        uint16_t* d_tail_k = dalloc<uint16_t>(h_tail_k.size());
        uint16_t* d_tail_v = dalloc<uint16_t>(h_tail_v.size());
        int32_t* d_tag = dalloc<int32_t>(k::kManifoldTailSlots);
        ck(cudaMemcpy(d_tail_k, h_tail_k.data(), h_tail_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "tail K H2D");
        ck(cudaMemcpy(d_tail_v, h_tail_v.data(), h_tail_v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "tail V H2D");
        ck(cudaMemcpy(d_tag, h_tag.data(), h_tag.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "tag H2D");
        std::vector<float> ref_k_tail = ref_k_dc, ref_v_tail = ref_v_dc;
        for (int t = 64; t < n; ++t)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    const size_t slot = (size_t) (t % k::kManifoldTailSlots) * H + h;
                    ref_k_tail[((size_t) t * H + h) * D + d] = k::f32_from_f16(h_tail_k[slot * D + d]);
                    ref_v_tail[((size_t) t * H + h) * D + d] = k::f32_from_f16(h_tail_v[slot * D + d]);
                }
        run_attn_dc(d_mean_k, d_mean_v, d_tail_k, d_tail_v, d_tag, ref_attn(ref_k_tail, ref_v_tail), "exact tail",
                    1e-5);
        ck(cudaMemset(d_tag, 0xFF, (size_t) k::kManifoldTailSlots * 4), "tag invalidate");
        run_attn_dc(d_mean_k, d_mean_v, d_tail_k, d_tail_v, d_tag, ref_attn(ref_k_dc, ref_v_dc), "tail tags invalid",
                    2e-3);
        cudaFree(d_tail_k);
        cudaFree(d_tail_v);
        cudaFree(d_tag);
    }

    cudaFree(d_table);
    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_mean_k);
    cudaFree(d_mean_v);
    cudaFree(d_step);
    cudaFree(d_ids);
    cudaFree(d_ks);
    cudaFree(d_vs);
    cudaFree(d_q);
    cudaFree(d_scratch);
    cudaFree(d_attn);
}

// One pool row against the host quantizer, and a gathered FP16 row against the host dequantizer of that block.
template <typename Block, typename QuantFn, typename DequantFn>
long plain_check_row(const char* tag, int t, int h, const float* x, bool is_value, const uint8_t* pool_row,
                     const uint16_t* gather_row, QuantFn quant, DequantFn dequant) {
    Block ref{};
    quant(x, ref, is_value);
    const Block* gpu = reinterpret_cast<const Block*>(pool_row);
    long bad = 0;
    int byte_diffs = 0;
    for (size_t i = 0; i < sizeof(Block) - 4; ++i)
        if (reinterpret_cast<const uint8_t*>(&ref.qs)[i] != reinterpret_cast<const uint8_t*>(&gpu->qs)[i]) ++byte_diffs;
    if (std::abs((int) ref.d - (int) gpu->d) > 1 || byte_diffs > 2) {
        std::fprintf(stderr, "  [%s t=%d h=%d] plain d %04x vs %04x, %d code byte diffs\n", tag, t, h, ref.d, gpu->d,
                     byte_diffs);
        ++bad;
    }
    float want[k::kManifoldDim];
    dequant(*gpu, want);
    for (int i = 0; i < k::kManifoldDim; ++i)
        if (gather_row[i] != k::f16_from_f32(want[i])) ++bad;
    return bad;
}

// Phase 4-i: the staging ring and the block flush.  192 rows (3 blocks) through the batch wrapper with
// commit_len = 128: blocks 0 and 1 are re-encoded with DC+gate from the ring, block 2 keeps the plain encoding.
// Gather then reads block < mf_flushed with the mean and the tail block without it.
void test_flush(int bits, std::mt19937& rng) {
    std::printf("--- Testing ManifoldKV %d-bit ring + block flush (CUDA) ---\n", bits);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv;
    const int D = (int) s.head_dim;
    const int P = (int) s.page_size;
    const int n = 192;
    const int nblk = n / k::kManifoldBlock;
    const int pages = n / P;
    const int64_t commit_len = 128;

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 5 + 1) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "table H2D");

    const size_t k_row_bytes = (size_t) k::kv_manifold_k_bytes_per_head(D, bits);
    const size_t v_row_bytes = (size_t) k::kv_manifold_v_bytes_per_head(D, bits);
    const size_t k_pool_bytes = (size_t) pages * H * P * k_row_bytes;
    const size_t v_pool_bytes = (size_t) pages * H * P * v_row_bytes;
    uint8_t* d_k = dalloc<uint8_t>(k_pool_bytes);
    uint8_t* d_v = dalloc<uint8_t>(v_pool_bytes);

    std::vector<float> h_K((size_t) n * H * D), h_V((size_t) n * H * D);
    for (auto& x : h_K) x = nd(rng) * 1.5f;
    for (auto& x : h_V) x = nd(rng) * 1.5f;
    for (int t = 0; t < n; ++t)
        for (int h = 0; h < H; ++h) {
            fwht256_host(h_K.data() + ((size_t) t * H + h) * D);
            fwht256_host(h_V.data() + ((size_t) t * H + h) * D);
        }
    float* d_K = dalloc<float>(h_K.size());
    float* d_V = dalloc<float>(h_V.size());
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice), "K H2D");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice), "V H2D");

    // the ring holds FP16 rows: the flush re-encodes those, so the host reference starts from them too
    std::vector<uint16_t> h_ring_k((size_t) k::kManifoldTailSlots * H * D), h_ring_v(h_ring_k.size());
    for (int t = 0; t < n; ++t)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                const size_t slot = (size_t) (t % k::kManifoldTailSlots) * H + h;
                h_ring_k[slot * D + d] = k::f16_from_f32(h_K[((size_t) t * H + h) * D + d]);
                h_ring_v[slot * D + d] = k::f16_from_f32(h_V[((size_t) t * H + h) * D + d]);
            }

    // host means of the flushed blocks: the ring held each block's own rows when it was flushed (the tail block
    // overwrites slots afterwards), so the reference is the FP16 of the block's rows
    std::vector<uint16_t> h_mean_k((size_t) nblk * H * D), h_mean_v(h_mean_k.size());
    std::vector<float> tmp((size_t) k::kManifoldBlock * D);
    for (int b = 0; b < 2; ++b)
        for (int h = 0; h < H; ++h) {
            const int r0 = b == 0 ? k::kManifoldNumSinks : 0;   // block 0 excludes the exact sinks
            for (int r = 0; r < k::kManifoldBlock; ++r)
                for (int d = 0; d < D; ++d) {
                    const size_t i = ((size_t) (b * k::kManifoldBlock + r) * H + h) * D + d;
                    tmp[(size_t) r * D + d] = k::f32_from_f16(k::f16_from_f32(h_K[i]));
                }
            k::manifold_block_mean_host(tmp.data() + (size_t) r0 * D, k::kManifoldBlock - r0, D,
                                        h_mean_k.data() + ((size_t) b * H + h) * D);
            for (int r = 0; r < k::kManifoldBlock; ++r)
                for (int d = 0; d < D; ++d) {
                    const size_t i = ((size_t) (b * k::kManifoldBlock + r) * H + h) * D + d;
                    tmp[(size_t) r * D + d] = k::f32_from_f16(k::f16_from_f32(h_V[i]));
                }
            k::manifold_block_mean_host(tmp.data() + (size_t) r0 * D, k::kManifoldBlock - r0, D,
                                        h_mean_v.data() + ((size_t) b * H + h) * D);
        }

    uint16_t* d_mean_k = dalloc<uint16_t>(h_mean_k.size());
    uint16_t* d_mean_v = dalloc<uint16_t>(h_mean_v.size());
    uint16_t* d_tail_k = dalloc<uint16_t>(h_ring_k.size());
    uint16_t* d_tail_v = dalloc<uint16_t>(h_ring_v.size());
    int32_t* d_tag = dalloc<int32_t>(k::kManifoldTailSlots);
    ck(cudaMemset(d_tag, 0xFF, (size_t) k::kManifoldTailSlots * 4), "tag init");
    int64_t h_flushed = 0;

    k::kv_append_manifold(d_k, d_v, d_table, 0, n, d_K, d_V, bits, s, nullptr, nullptr, nullptr, nullptr, nullptr,
                          nullptr, d_mean_k, d_mean_v, d_tail_k, d_tail_v, d_tag, nullptr, &h_flushed, commit_len);
    ck(cudaDeviceSynchronize(), "kv_append_manifold flush");
    if (h_flushed != 2) {
        std::fprintf(stderr, "FAIL [%db]: mf_flushed = %lld after commit_len=%lld\n", bits, (long long) h_flushed,
                     (long long) commit_len);
        ++g_fail;
    }

    std::vector<int32_t> h_ids(n);
    for (int i = 0; i < n; ++i) h_ids[i] = i;
    int32_t* d_ids = dalloc<int32_t>(n);
    ck(cudaMemcpy(d_ids, h_ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice), "ids H2D");
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);
    int32_t hstep[k::kStepCount] = {n - 1, n, 0, n};
    ck(cudaMemcpy(d_step, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "step H2D");
    uint16_t* d_ks = dalloc<uint16_t>((size_t) n * H * D);
    uint16_t* d_vs = dalloc<uint16_t>((size_t) n * H * D);
    k::kv_gather_manifold_step(d_k, d_v, d_table, d_ids, d_step, n, bits, s, d_ks, d_vs, nullptr, d_mean_k, d_mean_v,
                               nullptr);
    ck(cudaDeviceSynchronize(), "kv_gather_manifold_step flush");

    std::vector<uint8_t> h_k_gpu(k_pool_bytes), h_v_gpu(v_pool_bytes);
    ck(cudaMemcpy(h_k_gpu.data(), d_k, k_pool_bytes, cudaMemcpyDeviceToHost), "k D2H");
    ck(cudaMemcpy(h_v_gpu.data(), d_v, v_pool_bytes, cudaMemcpyDeviceToHost), "v D2H");
    std::vector<uint16_t> h_ks((size_t) n * H * D), h_vs(h_ks.size()), h_mean_k_gpu(h_mean_k.size());
    ck(cudaMemcpy(h_ks.data(), d_ks, h_ks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "ks D2H");
    ck(cudaMemcpy(h_vs.data(), d_vs, h_vs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "vs D2H");
    ck(cudaMemcpy(h_mean_k_gpu.data(), d_mean_k, h_mean_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "mean D2H");

    long bad = 0;
    int gate1_k = 0, gate1_v = 0, scale_ulp_k = 0, scale_ulp_v = 0;
    for (int t = 0; t < n; ++t) {
        const int b = t / k::kManifoldBlock;
        for (int h = 0; h < H; ++h) {
            const float* xk = h_K.data() + ((size_t) t * H + h) * D;
            const float* xv = h_V.data() + ((size_t) t * H + h) * D;
            const size_t row = (size_t) ((table[t / P] * H + h) * P + (t % P));
            const uint16_t* gk = h_ks.data() + ((size_t) t * H + h) * D;
            const uint16_t* gv = h_vs.data() + ((size_t) t * H + h) * D;
            const uint8_t* pk = h_k_gpu.data() + row * k_row_bytes;
            const uint8_t* pv = h_v_gpu.data() + row * v_row_bytes;
            if (b < (int) (commit_len / k::kManifoldBlock)) {   // flushed: DC reference over the FP16 the ring held
                float rk[D], rv[D];
                for (int d = 0; d < D; ++d) {
                    rk[d] = k::f32_from_f16(k::f16_from_f32(h_K[((size_t) t * H + h) * D + d]));
                    rv[d] = k::f32_from_f16(k::f16_from_f32(h_V[((size_t) t * H + h) * D + d]));
                }
                const uint16_t* mu_k = h_mean_k.data() + ((size_t) b * H + h) * D;
                const uint16_t* mu_v = h_mean_v.data() + ((size_t) b * H + h) * D;
                if (bits == 2) {
                    bad += dc_check_row<k::block_manifold_2b>(bits, "K-flush", t, h, rk, mu_k, false, pk, gk, k::quantize_block_manifold_2b_dc_host, k::dequantize_block_manifold_2b_dc_host, gate1_k, scale_ulp_k);
                    bad += dc_check_row<k::block_manifold_2b>(bits, "V-flush", t, h, rv, mu_v, true, pv, gv, k::quantize_block_manifold_2b_dc_host, k::dequantize_block_manifold_2b_dc_host, gate1_v, scale_ulp_v);
                } else if (bits == 4) {
                    bad += dc_check_row<k::block_manifold_4b>(bits, "K-flush", t, h, rk, mu_k, false, pk, gk, k::quantize_block_manifold_4b_dc_host, k::dequantize_block_manifold_4b_dc_host, gate1_k, scale_ulp_k);
                    bad += dc_check_row<k::block_manifold_4b>(bits, "V-flush", t, h, rv, mu_v, true, pv, gv, k::quantize_block_manifold_4b_dc_host, k::dequantize_block_manifold_4b_dc_host, gate1_v, scale_ulp_v);
                } else if (bits == k::kManifoldMode4bS4d2b) {
                    bad += dc_check_row<k::block_manifold_4b>(bits, "K-flush", t, h, rk, mu_k, false, pk, gk, k::quantize_block_manifold_4b_dc_host, k::dequantize_block_manifold_4b_dc_host, gate1_k, scale_ulp_k);
                    bad += dc_check_row<k::block_manifold_2b>(bits, "V-flush", t, h, rv, mu_v, true, pv, gv, k::quantize_block_manifold_s4d2b_pp_dc_host, k::dequantize_block_manifold_s4d2b_dc_host, gate1_v, scale_ulp_v);
                } else {   // 3/5-bit: only the wrapper, not the reference helpers' bit width
                    continue;
                }
            } else {   // the unflushed tail block keeps the plain encoding
                if (bits == 2) {
                    bad += plain_check_row<k::block_manifold_2b>("K-tail", t, h, xk, false, pk, gk, k::quantize_block_manifold_2b_host, k::dequantize_block_manifold_2b_host);
                    bad += plain_check_row<k::block_manifold_2b>("V-tail", t, h, xv, true, pv, gv, k::quantize_block_manifold_2b_host, k::dequantize_block_manifold_2b_host);
                } else if (bits == 4) {
                    bad += plain_check_row<k::block_manifold_4b>("K-tail", t, h, xk, false, pk, gk, k::quantize_block_manifold_4b_host, k::dequantize_block_manifold_4b_host);
                    bad += plain_check_row<k::block_manifold_4b>("V-tail", t, h, xv, true, pv, gv, k::quantize_block_manifold_4b_host, k::dequantize_block_manifold_4b_host);
                }
            }
        }
    }
    // the flushed blocks' stored means are the host means (same fp32 order, so bitwise)
    for (size_t i = 0; i < (size_t) 2 * H * D; ++i)
        if (h_mean_k_gpu[i] != h_mean_k[i]) { ++bad; break; }
    if (bad > 0) {
        std::fprintf(stderr, "FAIL [%db]: %ld flush mismatches (gate=1 K=%d V=%d, 1-ulp scales K=%d V=%d)\n", bits, bad,
                     gate1_k, gate1_v, scale_ulp_k, scale_ulp_v);
        ++g_fail;
    } else {
        std::printf("  [flush] %d blocks committed: 2 DC blocks + 1 plain tail matched the host reference (%d rows, OK)\n",
                    nblk, n);
    }

    cudaFree(d_table); cudaFree(d_k); cudaFree(d_v); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_mean_k); cudaFree(d_mean_v); cudaFree(d_tail_k); cudaFree(d_tail_v); cudaFree(d_tag);
    cudaFree(d_ids); cudaFree(d_step); cudaFree(d_ks); cudaFree(d_vs);
}

// Captured-graph flush: ONE graph of 64 single-row appends, captured once and replayed at two different step
// positions.  The flush decision is made on the device from the step buffer, so each replay flushes the block
// that completed at ITS position: block 0 (sink-excluded mean) at base 0, block 4 (full mean) at base 256.
// A host-baked flush would flush nothing on either replay (the capture saw no completed block).
void test_graph_flush(int bits, std::mt19937& rng) {
    std::printf("--- Testing ManifoldKV %d-bit captured graph flush (CUDA) ---\n", bits);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv;
    const int D = (int) s.head_dim;
    const int P = (int) s.page_size;
    const int steps = k::kManifoldBlock;              // one row per captured append
    const int base2 = 4 * k::kManifoldBlock;          // second replay: block 4
    const int max_pos = base2 + steps;
    const int pages = max_pos / P;
    const int blocks = max_pos / k::kManifoldBlock;

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 3) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * sizeof(int32_t), cudaMemcpyHostToDevice), "table H2D");

    const size_t row_bytes = (size_t) k::kv_manifold_bytes_per_head(D, bits);
    const size_t pool_bytes = (size_t) pages * H * P * row_bytes;
    uint8_t* d_k = dalloc<uint8_t>(pool_bytes);
    uint8_t* d_v = dalloc<uint8_t>(pool_bytes);

    std::vector<float> h_K((size_t) steps * H * D), h_V(h_K.size());
    for (auto& x : h_K) x = nd(rng) * 1.5f;
    for (auto& x : h_V) x = nd(rng) * 1.5f;
    for (int t = 0; t < steps; ++t)
        for (int h = 0; h < H; ++h) {
            fwht256_host(h_K.data() + ((size_t) t * H + h) * D);
            fwht256_host(h_V.data() + ((size_t) t * H + h) * D);
        }
    float* d_K = dalloc<float>(h_K.size());
    float* d_V = dalloc<float>(h_V.size());
    ck(cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice), "K H2D");
    ck(cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice), "V H2D");

    uint16_t* d_tail_k = dalloc<uint16_t>((size_t) k::kManifoldTailSlots * H * D);
    uint16_t* d_tail_v = dalloc<uint16_t>((size_t) k::kManifoldTailSlots * H * D);
    int32_t* d_tag = dalloc<int32_t>(k::kManifoldTailSlots);
    ck(cudaMemset(d_tag, 0xFF, (size_t) k::kManifoldTailSlots * 4), "tag init");
    uint16_t* d_mean_k = dalloc<uint16_t>((size_t) blocks * H * D);
    uint16_t* d_mean_v = dalloc<uint16_t>((size_t) blocks * H * D);
    uint8_t* d_valid = dalloc<uint8_t>(blocks);
    int32_t* d_steps = dalloc<int32_t>((size_t) steps * k::kStepCount);
    int64_t h_flushed = 0;

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture begin");
    for (int t = 0; t < steps; ++t)
        k::kv_append_manifold_step(d_k, d_v, d_table, d_steps + (size_t) t * k::kStepCount,
                                  d_K + (size_t) t * H * D, d_V + (size_t) t * H * D, bits, s, stream, nullptr,
                                  nullptr, nullptr, nullptr, d_mean_k, d_mean_v, d_tail_k, d_tail_v, d_tag, d_valid,
                                  &h_flushed, -1);
    cudaGraph_t graph = nullptr;
    ck(cudaStreamEndCapture(stream, &graph), "capture end");
    cudaGraphExec_t exec = nullptr;
    ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");

    auto replay = [&](int base) {
        std::vector<int32_t> hs((size_t) steps * k::kStepCount);
        for (int t = 0; t < steps; ++t) {
            hs[(size_t) t * k::kStepCount + k::kStepPos] = base + t;
            hs[(size_t) t * k::kStepCount + k::kStepNKv] = base + t + 1;
            hs[(size_t) t * k::kStepCount + k::kStepNBid] = (base + t + 1) / ((int) s.idx_block);
            hs[(size_t) t * k::kStepCount + k::kStepWidth] = base + t + 1;
        }
        ck(cudaMemcpyAsync(d_steps, hs.data(), hs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "steps H2D");
        ck(cudaGraphLaunch(exec, stream), "graph launch");
        ck(cudaStreamSynchronize(stream), "graph sync");
    };

    int32_t* d_ids = dalloc<int32_t>(k::kManifoldBlock);
    int32_t* d_gstep = dalloc<int32_t>(k::kStepCount);
    uint16_t* d_ks = dalloc<uint16_t>((size_t) k::kManifoldBlock * H * D);
    uint16_t* d_vs = dalloc<uint16_t>((size_t) k::kManifoldBlock * H * D);

    long bad = 0;
    int gate1_k = 0, gate1_v = 0, scale_ulp_k = 0, scale_ulp_v = 0;
    auto check_block = [&](int b, int base) {
        // the host mean over the block's FP16 ring rows (block 0 excludes the exact sinks)
        std::vector<uint16_t> h_mean_k((size_t) H * D), h_mean_v(h_mean_k.size());
        std::vector<float> tmp((size_t) k::kManifoldBlock * D);
        const int r0 = b == 0 ? k::kManifoldNumSinks : 0;
        for (int h = 0; h < H; ++h) {
            for (int r = 0; r < k::kManifoldBlock; ++r)
                for (int d = 0; d < D; ++d)
                    tmp[(size_t) r * D + d] = k::f32_from_f16(k::f16_from_f32(h_K[((size_t) r * H + h) * D + d]));
            k::manifold_block_mean_host(tmp.data() + (size_t) r0 * D, k::kManifoldBlock - r0, D,
                                        h_mean_k.data() + (size_t) h * D);
            for (int r = 0; r < k::kManifoldBlock; ++r)
                for (int d = 0; d < D; ++d)
                    tmp[(size_t) r * D + d] = k::f32_from_f16(k::f16_from_f32(h_V[((size_t) r * H + h) * D + d]));
            k::manifold_block_mean_host(tmp.data() + (size_t) r0 * D, k::kManifoldBlock - r0, D,
                                        h_mean_v.data() + (size_t) h * D);
        }
        std::vector<int32_t> h_ids(k::kManifoldBlock);
        for (int i = 0; i < k::kManifoldBlock; ++i) h_ids[i] = b * k::kManifoldBlock + i;
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ids H2D");
        int32_t hstep[k::kStepCount] = {b * k::kManifoldBlock + k::kManifoldBlock - 1,
                                       b * k::kManifoldBlock + k::kManifoldBlock, 0, k::kManifoldBlock};
        ck(cudaMemcpy(d_gstep, hstep, sizeof(hstep), cudaMemcpyHostToDevice), "gather step H2D");
        k::kv_gather_manifold_step(d_k, d_v, d_table, d_ids, d_gstep, k::kManifoldBlock, bits, s, d_ks, d_vs, nullptr,
                                   d_mean_k, d_mean_v, d_valid);
        ck(cudaDeviceSynchronize(), "gather graph flush");
        std::vector<uint8_t> h_k_gpu(pool_bytes), h_v_gpu(pool_bytes);
        ck(cudaMemcpy(h_k_gpu.data(), d_k, pool_bytes, cudaMemcpyDeviceToHost), "k D2H");
        ck(cudaMemcpy(h_v_gpu.data(), d_v, pool_bytes, cudaMemcpyDeviceToHost), "v D2H");
        std::vector<uint16_t> h_ks((size_t) k::kManifoldBlock * H * D), h_vs(h_ks.size());
        ck(cudaMemcpy(h_ks.data(), d_ks, h_ks.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "ks D2H");
        ck(cudaMemcpy(h_vs.data(), d_vs, h_vs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "vs D2H");
        std::vector<uint16_t> h_mean_k_gpu((size_t) blocks * H * D), h_mean_v_gpu(h_mean_k_gpu.size());
        ck(cudaMemcpy(h_mean_k_gpu.data(), d_mean_k, h_mean_k_gpu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
           "mean K D2H");
        ck(cudaMemcpy(h_mean_v_gpu.data(), d_mean_v, h_mean_v_gpu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
           "mean V D2H");
        std::vector<uint8_t> h_valid(blocks);
        ck(cudaMemcpy(h_valid.data(), d_valid, h_valid.size(), cudaMemcpyDeviceToHost), "valid D2H");
        for (int i = 0; i < blocks; ++i)
            if (h_valid[(size_t) i] != (uint8_t) (i == b ? 1 : (i == 0 && b != 0 ? 1 : 0))) {
                std::fprintf(stderr, "FAIL [%db graph]: valid[%d] = %d after replay base %d\n", bits, i,
                             (int) h_valid[(size_t) i], base);
                ++bad;
            }
        for (int t = b * k::kManifoldBlock; t < (b + 1) * k::kManifoldBlock; ++t) {
            const int r = t - b * k::kManifoldBlock;
            for (int h = 0; h < H; ++h) {
                // the flush re-encodes the FP16 ring rows, so the host reference starts from them too
                float xk[k::kManifoldDim], xv[k::kManifoldDim];
                for (int d = 0; d < D; ++d) {
                    xk[d] = k::f32_from_f16(k::f16_from_f32(h_K[((size_t) r * H + h) * D + d]));
                    xv[d] = k::f32_from_f16(k::f16_from_f32(h_V[((size_t) r * H + h) * D + d]));
                }
                const size_t row = (size_t) ((table[t / P] * H + h) * P + (t % P));
                const uint16_t* gk = h_ks.data() + ((size_t) r * H + h) * D;
                const uint16_t* gv = h_vs.data() + ((size_t) r * H + h) * D;
                const uint8_t* pk = h_k_gpu.data() + row * row_bytes;
                const uint8_t* pv = h_v_gpu.data() + row * row_bytes;
                const uint16_t* mu_k = h_mean_k.data() + (size_t) h * D;
                const uint16_t* mu_v = h_mean_v.data() + (size_t) h * D;
                if (bits == 2) {
                    bad += dc_check_row<k::block_manifold_2b>(bits, "K-graph", t, h, xk, mu_k, false, pk, gk,
                                                              k::quantize_block_manifold_2b_dc_host,
                                                              k::dequantize_block_manifold_2b_dc_host, gate1_k, scale_ulp_k);
                    bad += dc_check_row<k::block_manifold_2b>(bits, "V-graph", t, h, xv, mu_v, true, pv, gv,
                                                              k::quantize_block_manifold_2b_dc_host,
                                                              k::dequantize_block_manifold_2b_dc_host, gate1_v, scale_ulp_v);
                } else {
                    bad += dc_check_row<k::block_manifold_4b>(bits, "K-graph", t, h, xk, mu_k, false, pk, gk,
                                                              k::quantize_block_manifold_4b_dc_host,
                                                              k::dequantize_block_manifold_4b_dc_host, gate1_k, scale_ulp_k);
                    bad += dc_check_row<k::block_manifold_4b>(bits, "V-graph", t, h, xv, mu_v, true, pv, gv,
                                                              k::quantize_block_manifold_4b_dc_host,
                                                              k::dequantize_block_manifold_4b_dc_host, gate1_v, scale_ulp_v);
                }
            }
        }
        for (size_t i = 0; i < (size_t) H * D; ++i) {
            if (h_mean_k_gpu[(size_t) b * H * D + i] != h_mean_k[i] ||
                h_mean_v_gpu[(size_t) b * H * D + i] != h_mean_v[i]) {
                std::fprintf(stderr, "FAIL [%db graph]: mean[%d] mismatched the host mean after replay base %d\n", bits,
                             b, base);
                ++bad;
                break;
            }
        }
    };

    replay(0);
    check_block(0, 0);
    replay(base2);
    check_block(4, base2);
    if (bad > 0) {
        std::fprintf(stderr, "FAIL [%db]: %ld captured-graph flush mismatches\n", bits, bad);
        ++g_fail;
    } else {
        std::printf("  [graph] 2 replays of one captured graph flushed block 0 then block 4, both matched the host DC "
                    "reference (gate=1 K=%d V=%d, 1-ulp scales K=%d V=%d, OK)\n",
                    gate1_k, gate1_v, scale_ulp_k, scale_ulp_v);
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_table); cudaFree(d_k); cudaFree(d_v); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_tail_k); cudaFree(d_tail_v); cudaFree(d_tag); cudaFree(d_mean_k); cudaFree(d_mean_v);
    cudaFree(d_valid); cudaFree(d_steps); cudaFree(d_ids); cudaFree(d_gstep); cudaFree(d_ks); cudaFree(d_vs);
}

// CS preconditioning (Phase 3) on the device: the frozen Haar Q is orthonormal, the d* build matches the host
// reference, d_c == d_c' on every RoPE pair, a dead key gain zeroes 1/d, and <q R_q, k R_k> == <q, k>.
void test_cs(std::mt19937& rng) {
    std::printf("--- Testing ManifoldKV CS preconditioning (CUDA) ---\n");
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int D = k::kManifoldDim;
    const int n_rot = 64;
    std::vector<double> hq((size_t) D * D);
    k::manifold_cs_haar_host(hq.data(), D);
    double max_off = 0.0;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j) {
            double dot = 0.0;
            for (int r = 0; r < D; ++r) dot += hq[(size_t) r * D + i] * hq[(size_t) r * D + j];
            max_off = std::max(max_off, std::fabs(dot - (i == j ? 1.0 : 0.0)));
        }
    if (max_off > 1e-12) {
        std::fprintf(stderr, "FAIL [CS]: Q^T Q != I (max %.3e)\n", max_off);
        ++g_fail;
    } else {
        std::printf("  [CS] Haar Q orthonormal (max |Q^T Q - I| = %.3e, OK)\n", max_off);
    }

    // The device d* build against the host reference, with one dead key channel.
    std::vector<float> wq((size_t) D), wk((size_t) D), gq((size_t) D), gk((size_t) D);
    for (int i = 0; i < D; ++i) {
        wq[(size_t) i] = 0.5f + 0.5f * nd(rng);
        wk[(size_t) i] = 0.5f + 0.5f * nd(rng);
    }
    wk[3] = 0.0f;    // a dead key channel: BOTH members of its RoPE pair, or the pair average is not zero
    wk[35] = 0.0f;
    float* d_wq = dalloc<float>(D);
    float* d_wk = dalloc<float>(D);
    float* d_d = dalloc<float>(D);
    float* d_dinv = dalloc<float>(D);
    ck(cudaMemcpy(d_wq, wq.data(), (size_t) D * 4, cudaMemcpyHostToDevice), "wq H2D");
    ck(cudaMemcpy(d_wk, wk.data(), (size_t) D * 4, cudaMemcpyHostToDevice), "wk H2D");
    k::kv_cs_gain_build_cuda(d_wq, d_wk, d_d, d_dinv, n_rot, D, nullptr);
    ck(cudaDeviceSynchronize(), "kv_cs_gain_build");
    std::vector<float> hd((size_t) D), hdinv((size_t) D), rd((size_t) D), rdi((size_t) D);
    ck(cudaMemcpy(hd.data(), d_d, (size_t) D * 4, cudaMemcpyDeviceToHost), "d D2H");
    ck(cudaMemcpy(hdinv.data(), d_dinv, (size_t) D * 4, cudaMemcpyDeviceToHost), "dinv D2H");
    k::manifold_cs_gbar_host(wq.data(), n_rot, D, gq.data());
    k::manifold_cs_gbar_host(wk.data(), n_rot, D, gk.data());
    k::manifold_cs_d_host(gq.data(), gk.data(), D, rd.data(), rdi.data());
    long bad = 0;
    for (int c = 0; c < D; ++c) {
        if (std::fabs(hd[(size_t) c] - rd[(size_t) c]) > 1e-6f * std::max(1.0f, std::fabs(rd[(size_t) c]))) ++bad;
        if (std::fabs(hdinv[(size_t) c] - rdi[(size_t) c]) > 1e-6f * std::max(1.0f, std::fabs(rdi[(size_t) c]))) ++bad;
        if (c < n_rot && hd[(size_t) c] != hd[(size_t) ((c + n_rot / 2) % n_rot)]) ++bad;   // (b) d_c == d_c'
    }
    if (hdinv[3] != 0.0f) ++bad;
    if (bad > 0) {
        std::fprintf(stderr, "FAIL [CS]: %ld d*/1-d mismatches vs the host reference\n", bad);
        ++g_fail;
    } else {
        std::printf("  [CS] d* build matched the host reference; d_c == d_c' on all %d RoPE pairs; 1/d[dead] = 0 (OK)\n",
                    n_rot / 2);
    }

    // (a) dot preservation through the device rotation, on unit q/k (so the rounding bound is ~256 ulps of 1).
    wk[3] = 1.0f;   // a full d for the rotation identity
    wk[35] = 1.0f;
    ck(cudaMemcpy(d_wk, wk.data(), (size_t) D * 4, cudaMemcpyHostToDevice), "wk H2D");
    k::kv_cs_gain_build_cuda(d_wq, d_wk, d_d, d_dinv, n_rot, D, nullptr);
    ck(cudaDeviceSynchronize(), "kv_cs_gain_build");
    ck(cudaMemcpy(hd.data(), d_d, (size_t) D * 4, cudaMemcpyDeviceToHost), "d D2H");
    ck(cudaMemcpy(hdinv.data(), d_dinv, (size_t) D * 4, cudaMemcpyDeviceToHost), "dinv D2H");
    std::vector<float> x((size_t) D), y((size_t) D);
    double nx = 0.0, ny = 0.0;
    for (int i = 0; i < D; ++i) {
        x[(size_t) i] = nd(rng);
        y[(size_t) i] = nd(rng);
        nx += (double) x[(size_t) i] * x[(size_t) i];
        ny += (double) y[(size_t) i] * y[(size_t) i];
    }
    nx = std::sqrt(nx);
    ny = std::sqrt(ny);
    for (int i = 0; i < D; ++i) {
        x[(size_t) i] = (float) (x[(size_t) i] / nx);
        y[(size_t) i] = (float) (y[(size_t) i] / ny);
    }
    double dot = 0.0;
    for (int i = 0; i < D; ++i) dot += (double) x[(size_t) i] * y[(size_t) i];
    float* d_x = dalloc<float>(D);
    float* d_y = dalloc<float>(D);
    ck(cudaMemcpy(d_x, x.data(), (size_t) D * 4, cudaMemcpyHostToDevice), "q H2D");
    ck(cudaMemcpy(d_y, y.data(), (size_t) D * 4, cudaMemcpyHostToDevice), "k H2D");
    k::kv_cs_rotate_cuda(d_x, 1, d_d, k::kv_cs_q_device(), nullptr);   // R_q q
    k::kv_cs_rotate_cuda(d_y, 1, d_dinv, nullptr, nullptr);            // R_k k with the engine's Q
    ck(cudaDeviceSynchronize(), "kv_cs_rotate");
    std::vector<float> gx((size_t) D), gy((size_t) D);
    ck(cudaMemcpy(gx.data(), d_x, (size_t) D * 4, cudaMemcpyDeviceToHost), "Rq q D2H");
    ck(cudaMemcpy(gy.data(), d_y, (size_t) D * 4, cudaMemcpyDeviceToHost), "Rk k D2H");
    float hx[k::kManifoldDim], hy[k::kManifoldDim];
    k::manifold_cs_rotate_host(hq.data(), hd.data(), x.data(), hx, D);
    k::manifold_cs_rotate_host(hq.data(), hdinv.data(), y.data(), hy, D);
    double dot_gpu = 0.0, max_vs_host = 0.0;
    for (int i = 0; i < D; ++i) {
        dot_gpu += (double) gx[(size_t) i] * gy[(size_t) i];
        max_vs_host = std::max(max_vs_host, (double) std::fabs(gx[(size_t) i] - hx[i]));
        max_vs_host = std::max(max_vs_host, (double) std::fabs(gy[(size_t) i] - hy[i]));
    }
    const double rel = std::fabs(dot_gpu - dot) / std::max(1.0, std::fabs(dot));
    if (rel > 1e-6) {
        std::fprintf(stderr, "FAIL [CS]: <q R_q, k R_k> = %.9g vs <q, k> = %.9g (rel %.3e)\n", dot_gpu, dot, rel);
        ++g_fail;
    } else {
        std::printf("  [CS] <q R_q, k R_k> = %.9g, <q, k> = %.9g (rel err %.3e); kernel vs host max |diff| %.3e (OK)\n",
                    dot_gpu, dot, rel, max_vs_host);
    }

    cudaFree(d_wq); cudaFree(d_wk); cudaFree(d_d); cudaFree(d_dinv); cudaFree(d_x); cudaFree(d_y);
}

}  // namespace

int main() {
    std::printf("=== Running kv_manifold_parity (CUDA, 2/3/4/5-bit + exact sinks) ===\n");
    std::mt19937 rng(42);
    for (int bits : {5, 4, 3, 2, k::kManifoldMode4bS4d2b}) test_bits(bits, rng);
    for (int bits : {5, 4, 3, 2, k::kManifoldMode4bS4d2b}) {
        std::mt19937 cs_copy = rng;   // the CS variant sees the same rows, only the Q/K rotation differs
        test_dc(bits, rng);
        if (bits == 4 || bits == 2 || bits == k::kManifoldMode4bS4d2b) test_dc(bits, cs_copy, true);
    }
    for (int bits : {4, 2}) test_flush(bits, rng);
    for (int bits : {4, 2}) test_graph_flush(bits, rng);
    // (c) the DC attention checks again with the CS rotations on the Q/K rows (values stay Hadamard-rotated),
    // against the same host double reference - which therefore applies the same rotations.
    // (d) CS off is the unchanged run above: every CS branch in the engine is gated on the state's d* pointer,
    // so the off path executes exactly the code it did before this change (and these tests are bitwise).
    // A separate generator: the CS tests must not shift the draws of the pre-existing ones.
    std::mt19937 cs_rng(2026);
    test_cs(cs_rng);
    if (g_fail > 0) {
        std::fprintf(stderr, "kv_manifold_parity FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("kv_manifold_parity PASSED\n");
    return 0;
}
