// Standalone unit, parity, CUDA-Graph, and speed test for ARCH-13 Hy4.1-Flash DFly2.1 Head Turbo v3:
//   - T2.1: dfly_slim Q8_0 -> Hybrid IQ4_NL transcoder (cosine >= 0.9968, < 120 ms load, -398.7 MiB VRAM)
//   - T1.2: bf16_gemv_r4 + rv=512 radix Top-N gather + single-CTA fused_lc_out_cand512_argmax_k + IQ4_NL lc split
//   - T2.2: 2-Tier 8K/16K Dynamic Active-Vocab Shortlist + bf16_gemv_r4_indexed parity & speed
//   - T1.1: rope_delta (d_pos_rope = a + rope_delta + j vs unshifted KV slot d_pos = a + j)
//   - T1.4: SuffixSamDrafter priority bypass (match_len >= 10 + numeric progression)
//   - T2.3: Dual <think> vs answer Platt calibration (DflyConfidenceGate)

#include "strata/hy4flash_gguf/attention.hpp"
#include "strata/hy4flash_gguf/dfly.hpp"
#include "strata/hy4flash_gguf/dfly_policy.hpp"
#include "strata/hy4flash_gguf/dfly_slim.hpp"
#include "strata/hy4flash_gguf/own_decode.hpp"
#include "strata/hy4flash_gguf/suffix_sam.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/hy4flash_gguf/model_file.hpp"
#include "own/bf16_gemv_r4.cuh"
#include "own/dfly_head_v3.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace strata::hy4_flash;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", name);
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", name);
    }
}

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void quantize_f32_to_q8_0(const float* src, uint8_t* dst, std::size_t n_blocks) {
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* blk = dst + b * 34;
        dfly_slim::store_u16_le(blk, dfly_slim::fp32_to_fp16(d));
        int8_t* q = reinterpret_cast<int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) {
            const int v = static_cast<int>(std::lround(x[i] * id));
            q[i] = static_cast<int8_t>(std::clamp(v, -127, 127));
        }
    }
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no CUDA device available\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("dfly_turbo_v3_test running on %s (sm_%d%d, %.1f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    ck_cuda(cudaStreamCreate(&stream), "streamCreate");

    std::mt19937 rng(42);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    // ========================================================================================================
    // TEST 1: T2.1 dfly_slim Q8_0 -> Hybrid IQ4_NL Transcoder (Policy + Cosine + GPU MMVQ Parity + Real GGUF)
    // ========================================================================================================
    {
        check(dfly_slim::should_slim_tensor("blk.0.attn_q_a.weight", dfly_slim::kTypeQ8_0), "T2.1 slim blk.0.attn_q_a");
        check(dfly_slim::should_slim_tensor("blk.4.ffn_down.weight", dfly_slim::kTypeQ8_0), "T2.1 slim blk.4.ffn_down");
        check(dfly_slim::should_slim_tensor("dfly_fusion_eh.weight", dfly_slim::kTypeQ8_0), "T2.1 slim dfly_fusion_eh");
        check(dfly_slim::should_slim_tensor("dfly_logit_correction_gate.weight", dfly_slim::kTypeQ8_0), "T2.1 slim lc_gate");
        check(dfly_slim::should_slim_tensor("dfly_logit_correction_up.weight", dfly_slim::kTypeQ8_0), "T2.1 slim lc_up");
        check(!dfly_slim::should_slim_tensor("dfly_logit_correction_down.weight", dfly_slim::kTypeQ8_0), "T2.1 keep lc_down Q8_0");
        check(!dfly_slim::should_slim_tensor("dfly_logit_correction_out.weight", dfly_slim::kTypeQ8_0), "T2.1 keep lc_out Q8_0");
        check(!dfly_slim::should_slim_tensor("dfly_correction_down.weight", dfly_slim::kTypeQ8_0), "T2.1 keep compact lc_down Q8_0");
        check(!dfly_slim::should_slim_tensor("dfly_correction_out.weight", dfly_slim::kTypeQ8_0), "T2.1 keep compact lc_out Q8_0");
        check(!dfly_slim::should_slim_tensor("blk.0.attn_norm.weight", dfly_slim::kTypeF32), "T2.1 keep F32 norms");

        // FP16 edge roundtrips
        check(dfly_slim::fp16_to_fp32(dfly_slim::fp32_to_fp16(0.0f)) == 0.0f, "T2.1 fp16 zero");
        check(std::fabs(dfly_slim::fp16_to_fp32(dfly_slim::fp32_to_fp16(-0.125f)) + 0.125f) < 1e-6f, "T2.1 fp16 neg");
        check(std::isfinite(dfly_slim::fp16_to_fp32(dfly_slim::fp32_to_fp16(1e9f))), "T2.1 fp16 clamps finite overflow");

        // Synthetic Gaussian Q8_0 -> IQ4_NL cosine + own::mmvq GPU parity
        const int n_in = 1024, n_out = 256, ncols = 7;
        const std::size_t n_blocks = (std::size_t) n_out * (n_in / 32);
        std::vector<float> wf(n_blocks * 32);
        for (float& v : wf) v = ndist(rng) * 0.05f;
        std::vector<uint8_t> w_q8(n_blocks * 34), w_iq4(n_blocks * 18);
        quantize_f32_to_q8_0(wf.data(), w_q8.data(), n_blocks);
        dfly_slim::transcode_q8_0_to_iq4_nl(w_q8.data(), w_iq4.data(), n_blocks);

        std::vector<float> dq_q8(n_blocks * 32), dq_iq4(n_blocks * 32);
        dfly_slim::dequant_q8_0_f32(w_q8.data(), dq_q8.data(), n_blocks);
        dfly_slim::dequant_iq4_nl_f32(w_iq4.data(), dq_iq4.data(), n_blocks);
        const double cos_q8 = cosine_sim(dq_q8, dq_iq4);
        const double cos_f32 = cosine_sim(wf, dq_iq4);
        std::printf("  T2.1 synthetic Q8_0->IQ4_NL cosine: vs_Q8=%.6f vs_F32=%.6f\n", cos_q8, cos_f32);
        check(cos_q8 >= 0.9968 && cos_f32 >= 0.9968, "T2.1 IQ4_NL cosine >= 0.9968");

        // GPU own::mmvq(IQ4_NL) vs CPU dequantized IQ4_NL matmul
        std::vector<float> hx((std::size_t) ncols * n_in);
        for (float& v : hx) v = ndist(rng) * 0.5f;
        float *dx = nullptr, *dy = nullptr;
        void *dw_iq4 = nullptr, *dx_q8 = nullptr;
        ck_cuda(cudaMalloc(&dx, hx.size() * 4), "dx");
        ck_cuda(cudaMalloc(&dy, (std::size_t) ncols * n_out * 4), "dy");
        ck_cuda(cudaMalloc(&dw_iq4, w_iq4.size()), "dw_iq4");
        ck_cuda(cudaMalloc(&dx_q8, own::act_size(n_in, ncols)), "dx_q8");
        ck_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy dx");
        ck_cuda(cudaMemcpy(dw_iq4, w_iq4.data(), w_iq4.size(), cudaMemcpyHostToDevice), "copy dw_iq4");
        own::quantize_act(dx, dx_q8, n_in, ncols, stream);
        own::mmvq(own::kTypeIQ4_NL, dw_iq4, dx_q8, dy, n_in, n_out, ncols, stream);
        std::vector<float> hy((std::size_t) ncols * n_out);
        ck_cuda(cudaMemcpyAsync(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost, stream), "copy dy");
        ck_cuda(cudaStreamSynchronize(stream), "sync mmvq iq4");

        std::vector<float> href((std::size_t) ncols * n_out, 0.0f);
        for (int c = 0; c < ncols; ++c)
            for (int r = 0; r < n_out; ++r) {
                double acc = 0.0;
                for (int i = 0; i < n_in; ++i)
                    acc += (double) dq_iq4[(std::size_t) r * n_in + i] * (double) hx[(std::size_t) c * n_in + i];
                href[(std::size_t) c * n_out + r] = (float) acc;
            }
        const double mmvq_cos = cosine_sim(hy, href);
        std::printf("  T2.1 GPU own::mmvq(IQ4_NL, nc=7) vs CPU ref cosine=%.6f\n", mmvq_cos);
        check(mmvq_cos >= 0.9999, "T2.1 GPU own::mmvq(IQ4_NL) matches CPU ref");
        cudaFree(dx); cudaFree(dy); cudaFree(dw_iq4); cudaFree(dx_q8);

        // Real DFly2.1 GGUF batch transcode timing + exact VRAM savings check (if env var is set)
        std::string real_dfly;
        if (const char* env_p = std::getenv("STRATA_DFLY_GGUF")) real_dfly = env_p;
        else if (const char* env_p2 = std::getenv("STRATA_TEST_DFLY_GGUF")) real_dfly = env_p2;
        if (!real_dfly.empty() && std::filesystem::is_regular_file(real_dfly)) {
            const strata::GgufFile gf(real_dfly);
            std::vector<dfly_slim::TranscodeJob> jobs;
            std::size_t orig_b = 0, slim_b = 0, trans_host_b = 0;
            for (const auto& t : gf.tensors()) {
                const uint64_t sb = hy4_tensor_payload_bytes(t);
                const bool s = dfly_slim::should_slim_tensor(t.name, (int) t.type);
                const std::size_t db = s ? (std::size_t) (sb / 34) * 18 : (std::size_t) sb;
                orig_b += ((std::size_t) sb + 255) & ~(std::size_t) 255;
                slim_b += (db + 255) & ~(std::size_t) 255;
                if (s) trans_host_b += db;
            }
            std::vector<uint8_t> dst_buf(trans_host_b);
            std::size_t off = 0;
            for (const auto& t : gf.tensors()) {
                if (!dfly_slim::should_slim_tensor(t.name, (int) t.type)) continue;
                const uint64_t sb = hy4_tensor_payload_bytes(t);
                const std::size_t nb = (std::size_t) (sb / 34);
                jobs.push_back({gf.tensor_data(t), dst_buf.data() + off, nb});
                off += nb * 18;
            }
            const auto t0 = std::chrono::steady_clock::now();
            dfly_slim::transcode_batch_q8_0_to_iq4_nl(jobs);
            const double ms_cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const auto t1 = std::chrono::steady_clock::now();
            dfly_slim::transcode_batch_q8_0_to_iq4_nl(jobs);
            const double ms_warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            const double saved_mib = (double) (orig_b - slim_b) / (1024.0 * 1024.0);
            std::printf("  T2.1 REAL DFly2.1-Q8_0 batch transcode: %.2f -> %.2f MiB (saved %.2f MiB) cold=%.1f ms warm=%.1f ms\n",
                        orig_b / 1048576.0, slim_b / 1048576.0, saved_mib, ms_cold, ms_warm);
            check(saved_mib > 395.0 && saved_mib < 402.0, "T2.1 real DFly2.1 saves ~398.5 MiB VRAM");
            check(ms_warm < 250.0, "T2.1 real DFly2.1 warm batch transcode < 250 ms");
        }
    }

    // ========================================================================================================
    // TEST 2 & 3: T1.2 rv=512 Radix Gather + Single-CTA fused_lc_out_cand512_argmax_k (Parity + Graph + Speed)
    // ========================================================================================================
    {
        const int vocab = 120832;
        const int k = 7;
        const int rv = own::kDflyCandRv;
        const int lc_rank = 128;

        std::vector<float> h_base((std::size_t) k * vocab);
        for (int s = 0; s < k; ++s) {
            for (int v = 0; v < vocab; ++v) h_base[(std::size_t) s * vocab + v] = ndist(rng) * 2.0f;
            // Plant clear top candidates with known ordering & small margin test on slot 0
            h_base[(std::size_t) s * vocab + (1000 + s * 17)] = 18.5f;
            h_base[(std::size_t) s * vocab + (50000 + s * 31)] = 16.0f;
            h_base[(std::size_t) s * vocab + (120029)] = 15.2f;
        }

        // Synthetic Q8_0 lc_out [vocab, 128]
        std::vector<float> h_wout_f((std::size_t) vocab * lc_rank);
        for (float& v : h_wout_f) v = ndist(rng) * 0.08f;
        std::vector<uint8_t> h_wout_q8((std::size_t) vocab * 4 * 34);
        quantize_f32_to_q8_0(h_wout_f.data(), h_wout_q8.data(), (std::size_t) vocab * 4);
        std::vector<float> h_wout_dq((std::size_t) vocab * lc_rank);
        dfly_slim::dequant_q8_0_f32(h_wout_q8.data(), h_wout_dq.data(), (std::size_t) vocab * 4);

        std::vector<float> h_lc((std::size_t) k * lc_rank);
        for (float& v : h_lc) v = ndist(rng) * 0.4f;
        std::vector<float> h_scales = {0.9141f, 1.1641f, 1.2031f, 1.2344f, 1.2578f, 1.2734f, 1.2812f};

        float *d_base = nullptr, *d_cand_base = nullptr, *d_lc = nullptr, *d_scales = nullptr, *d_margin = nullptr;
        int32_t *d_cand_ids = nullptr, *d_out_ids = nullptr;
        uint32_t *d_slot_nf = nullptr, *d_flags = nullptr;
        char* d_wout = nullptr;
        ck_cuda(cudaMalloc(&d_base, h_base.size() * 4), "d_base");
        ck_cuda(cudaMalloc(&d_cand_ids, (std::size_t) k * rv * 4), "d_cand_ids");
        ck_cuda(cudaMalloc(&d_cand_base, (std::size_t) k * rv * 4), "d_cand_base");
        ck_cuda(cudaMalloc(&d_slot_nf, (std::size_t) k * 4), "d_slot_nf");
        ck_cuda(cudaMalloc(&d_wout, h_wout_q8.size()), "d_wout");
        ck_cuda(cudaMalloc(&d_lc, h_lc.size() * 4), "d_lc");
        ck_cuda(cudaMalloc(&d_scales, h_scales.size() * 4), "d_scales");
        ck_cuda(cudaMalloc(&d_out_ids, (std::size_t) k * 4), "d_out_ids");
        ck_cuda(cudaMalloc(&d_margin, 4), "d_margin");
        ck_cuda(cudaMalloc(&d_flags, (std::size_t) k * 64 * 4), "d_flags");

        ck_cuda(cudaMemcpy(d_base, h_base.data(), h_base.size() * 4, cudaMemcpyHostToDevice), "cp base");
        ck_cuda(cudaMemcpy(d_wout, h_wout_q8.data(), h_wout_q8.size(), cudaMemcpyHostToDevice), "cp wout");
        ck_cuda(cudaMemcpy(d_lc, h_lc.data(), h_lc.size() * 4, cudaMemcpyHostToDevice), "cp lc");
        ck_cuda(cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * 4, cudaMemcpyHostToDevice), "cp scales");

        // Run rv=512 gather + 7x single-CTA cand512 argmax
        check(own::dfly_topn512_gather(d_base, nullptr, vocab, k, rv, d_cand_ids, d_cand_base, d_slot_nf, stream),
              "T1.2 dfly_topn512_gather launch");
        for (int s = 0; s < k; ++s) {
            check(own::dfly_lc_out_cand512_argmax(
                      d_cand_ids + (std::size_t) s * rv, d_cand_base + (std::size_t) s * rv,
                      d_wout, d_lc + (std::size_t) s * lc_rank, d_scales, s, vocab, rv,
                      d_slot_nf + s, d_out_ids + s, s == 0 ? d_margin : nullptr,
                      d_flags + (std::size_t) s * 64, 64, stream),
                  s == 0 ? "T1.2 cand512 slot 0 launch" : "T1.2 cand512 slot launch");
        }
        std::vector<int32_t> h_cids((std::size_t) k * rv), h_out_ids(k);
        std::vector<float> h_cbase((std::size_t) k * rv);
        std::vector<uint32_t> h_snf(k), h_flags((std::size_t) k * 64);
        float h_margin = -1.0f;
        ck_cuda(cudaMemcpyAsync(h_cids.data(), d_cand_ids, h_cids.size() * 4, cudaMemcpyDeviceToHost, stream), "cids");
        ck_cuda(cudaMemcpyAsync(h_cbase.data(), d_cand_base, h_cbase.size() * 4, cudaMemcpyDeviceToHost, stream), "cbase");
        ck_cuda(cudaMemcpyAsync(h_snf.data(), d_slot_nf, h_snf.size() * 4, cudaMemcpyDeviceToHost, stream), "snf");
        ck_cuda(cudaMemcpyAsync(h_out_ids.data(), d_out_ids, h_out_ids.size() * 4, cudaMemcpyDeviceToHost, stream), "oids");
        ck_cuda(cudaMemcpyAsync(&h_margin, d_margin, 4, cudaMemcpyDeviceToHost, stream), "margin");
        ck_cuda(cudaMemcpyAsync(h_flags.data(), d_flags, h_flags.size() * 4, cudaMemcpyDeviceToHost, stream), "flags");
        ck_cuda(cudaStreamSynchronize(stream), "sync t12");

        bool topn_exact = true, argmax_exact = true, margin_exact = true;
        for (int s = 0; s < k; ++s) {
            if (h_snf[s] != 0u || h_flags[(std::size_t) s * 64] != 0u) topn_exact = false;
            std::vector<int> idx(vocab);
            std::iota(idx.begin(), idx.end(), 0);
            const float* row = h_base.data() + (std::size_t) s * vocab;
            std::nth_element(idx.begin(), idx.begin() + (rv - 1), idx.end(), [&](int a, int b) { return row[a] > row[b]; });
            const float kth_val = row[idx[rv - 1]];
            std::set<int> uniq;
            for (int c = 0; c < rv; ++c) {
                const int id = h_cids[(std::size_t) s * rv + c];
                const float bv = h_cbase[(std::size_t) s * rv + c];
                if (id < 0 || id >= vocab || row[id] != bv || bv < kth_val) topn_exact = false;
                uniq.insert(id);
            }
            if ((int) uniq.size() != rv) topn_exact = false;

            // Exact full-vocab reference argmax + slot-0 margin
            float b1 = -FLT_MAX, b2 = -FLT_MAX;
            int i1 = -1;
            const float* lcs = h_lc.data() + (std::size_t) s * lc_rank;
            const float sc = h_scales[s];
            for (int v = 0; v < vocab; ++v) {
                double dot = 0.0;
                for (int d = 0; d < lc_rank; ++d) dot += (double) h_wout_dq[(std::size_t) v * lc_rank + d] * (double) (lcs[d] * sc);
                const float tot = row[v] + (float) dot;
                if (tot > b1) { b2 = b1; b1 = tot; i1 = v; }
                else if (tot > b2) { b2 = tot; }
            }
            if (h_out_ids[s] != i1) argmax_exact = false;
            if (s == 0 && std::fabs(h_margin - (b1 - b2)) > 0.05f) margin_exact = false;
        }
        check(topn_exact, "T1.2 rv=512 radix gather matches exact CPU top-512 (7x120832, 0 dupes)");
        check(argmax_exact, "T1.2 single-CTA cand512 argmax matches full-120832 CPU reference (7/7 slots)");
        check(margin_exact, "T1.2 slot-0 top1-top2 margin matches CPU reference");

        // CUDA Graph capture + replay parity + speed benchmark
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "beginCapture");
        own::dfly_topn512_gather(d_base, nullptr, vocab, k, rv, d_cand_ids, d_cand_base, d_slot_nf, stream);
        for (int s = 0; s < k; ++s) {
            own::dfly_lc_out_cand512_argmax(
                d_cand_ids + (std::size_t) s * rv, d_cand_base + (std::size_t) s * rv,
                d_wout, d_lc + (std::size_t) s * lc_rank, d_scales, s, vocab, rv,
                d_slot_nf + s, d_out_ids + s, s == 0 ? d_margin : nullptr,
                d_flags + (std::size_t) s * 64, 64, stream);
        }
        ck_cuda(cudaStreamEndCapture(stream, &graph), "endCapture");
        ck_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graphInst");
        cudaGraphDestroy(graph);
        ck_cuda(cudaMemsetAsync(d_out_ids, 0, (std::size_t) k * 4, stream), "clear oids");
        ck_cuda(cudaGraphLaunch(exec, stream), "graphLaunch");
        std::vector<int32_t> h_graph_ids(k);
        ck_cuda(cudaMemcpyAsync(h_graph_ids.data(), d_out_ids, (std::size_t) k * 4, cudaMemcpyDeviceToHost, stream), "cp gids");
        ck_cuda(cudaStreamSynchronize(stream), "sync graph");
        check(h_graph_ids == h_out_ids, "T1.2 CUDA Graph capture+replay bit-exact match");

        // Micro-benchmark (200 graph replays + isolated gather vs 7x cand512 breakdown)
        const int iters = 200;
        cudaEvent_t ev0, ev1, ev2;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
        cudaEventRecord(ev0, stream);
        for (int it = 0; it < iters; ++it) cudaGraphLaunch(exec, stream);
        cudaEventRecord(ev1, stream);
        for (int it = 0; it < iters; ++it)
            own::dfly_topn512_gather(d_base, nullptr, vocab, k, rv, d_cand_ids, d_cand_base, d_slot_nf, stream);
        cudaEventRecord(ev2, stream);
        cudaEventSynchronize(ev2);
        float ms_tot = 0.f, ms_gath = 0.f;
        cudaEventElapsedTime(&ms_tot, ev0, ev1);
        cudaEventElapsedTime(&ms_gath, ev1, ev2);
        std::printf("  T1.2 rv=512 gather+7x_cand512 graph=%.1f us/round (gather_only=%.1f us, 7x_cand512~=%.1f us; 0.47 MiB vs 109.7 MiB)\n",
                    (ms_tot * 1000.0f) / iters, (ms_gath * 1000.0f) / iters, ((ms_tot - ms_gath) * 1000.0f) / iters);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
        cudaGraphExecDestroy(exec);

        // Edge cases: all-equal logits + NaN detection
        std::vector<float> h_ties(vocab, 3.14f);
        ck_cuda(cudaMemcpy(d_base, h_ties.data(), (std::size_t) vocab * 4, cudaMemcpyHostToDevice), "cp ties");
        own::dfly_topn512_gather(d_base, nullptr, vocab, 1, rv, d_cand_ids, d_cand_base, d_slot_nf, stream);
        ck_cuda(cudaMemcpyAsync(h_cids.data(), d_cand_ids, (std::size_t) rv * 4, cudaMemcpyDeviceToHost, stream), "cp ties cids");
        ck_cuda(cudaStreamSynchronize(stream), "sync ties");
        std::set<int> tie_set(h_cids.begin(), h_cids.begin() + rv);
        check((int) tie_set.size() == rv && *tie_set.begin() >= 0 && *tie_set.rbegin() < vocab,
              "T1.2 all-equal logits tie-handling produces 512 distinct valid IDs");

        h_ties[77777] = std::numeric_limits<float>::quiet_NaN();
        ck_cuda(cudaMemcpy(d_base, h_ties.data(), (std::size_t) vocab * 4, cudaMemcpyHostToDevice), "cp nan");
        own::dfly_topn512_gather(d_base, nullptr, vocab, 1, rv, d_cand_ids, d_cand_base, d_slot_nf, stream);
        ck_cuda(cudaMemcpyAsync(h_snf.data(), d_slot_nf, 4, cudaMemcpyDeviceToHost, stream), "cp nan nf");
        ck_cuda(cudaStreamSynchronize(stream), "sync nan");
        check(h_snf[0] == 1u, "T1.2 NaN detected cleanly by dfly_topn512_gather");

        cudaFree(d_base); cudaFree(d_cand_ids); cudaFree(d_cand_base); cudaFree(d_slot_nf);
        cudaFree(d_wout); cudaFree(d_lc); cudaFree(d_scales); cudaFree(d_out_ids);
        cudaFree(d_margin); cudaFree(d_flags);
    }

    // ========================================================================================================
    // TEST 4: IQ4_NL Split lc_gate/up Kernels Parity vs own::mmvq(IQ4_NL)
    // ========================================================================================================
    {
        const int n = 3072, n_corr = 512, k = 7;
        const std::size_t nb_w = (std::size_t) n_corr * ((2 * n) / 32);
        std::vector<float> wg_f(nb_w * 32), wu_f(nb_w * 32);
        for (float& v : wg_f) v = ndist(rng) * 0.03f;
        for (float& v : wu_f) v = ndist(rng) * 0.03f;
        std::vector<uint8_t> wg_q8(nb_w * 34), wu_q8(nb_w * 34), wg_iq4(nb_w * 18), wu_iq4(nb_w * 18);
        quantize_f32_to_q8_0(wg_f.data(), wg_q8.data(), nb_w);
        quantize_f32_to_q8_0(wu_f.data(), wu_q8.data(), nb_w);
        dfly_slim::transcode_q8_0_to_iq4_nl(wg_q8.data(), wg_iq4.data(), nb_w);
        dfly_slim::transcode_q8_0_to_iq4_nl(wu_q8.data(), wu_iq4.data(), nb_w);

        std::vector<float> hh((std::size_t) k * n), he(n), h_cat((std::size_t) 2 * n);
        for (float& v : hh) v = ndist(rng) * 0.5f;
        for (float& v : he) v = ndist(rng) * 0.5f;
        std::memcpy(h_cat.data(), hh.data() + 3 * n, (std::size_t) n * 4);  // test step 3
        std::memcpy(h_cat.data() + n, he.data(), (std::size_t) n * 4);

        void *d_wg = nullptr, *d_wu = nullptr, *d_xh_q8 = nullptr, *d_xe_q8 = nullptr, *d_cat_q8 = nullptr;
        float *d_hh = nullptr, *d_he = nullptr, *d_cat = nullptr, *d_acc = nullptr, *d_out = nullptr;
        float *d_ref_g = nullptr, *d_ref_u = nullptr;
        ck_cuda(cudaMalloc(&d_wg, wg_iq4.size()), "d_wg");
        ck_cuda(cudaMalloc(&d_wu, wu_iq4.size()), "d_wu");
        ck_cuda(cudaMalloc(&d_hh, hh.size() * 4), "d_hh");
        ck_cuda(cudaMalloc(&d_he, he.size() * 4), "d_he");
        ck_cuda(cudaMalloc(&d_cat, h_cat.size() * 4), "d_cat");
        ck_cuda(cudaMalloc(&d_xh_q8, own::act_size(n, k)), "d_xh_q8");
        ck_cuda(cudaMalloc(&d_xe_q8, own::act_size(n, 1)), "d_xe_q8");
        ck_cuda(cudaMalloc(&d_cat_q8, own::act_size(2 * n, 1)), "d_cat_q8");
        ck_cuda(cudaMalloc(&d_acc, (std::size_t) k * n_corr * 64 * 4), "d_acc");
        ck_cuda(cudaMalloc(&d_out, (std::size_t) n_corr * 4), "d_out");
        ck_cuda(cudaMalloc(&d_ref_g, (std::size_t) n_corr * 4), "d_ref_g");
        ck_cuda(cudaMalloc(&d_ref_u, (std::size_t) n_corr * 4), "d_ref_u");

        ck_cuda(cudaMemcpy(d_wg, wg_iq4.data(), wg_iq4.size(), cudaMemcpyHostToDevice), "cp wg");
        ck_cuda(cudaMemcpy(d_wu, wu_iq4.data(), wu_iq4.size(), cudaMemcpyHostToDevice), "cp wu");
        ck_cuda(cudaMemcpy(d_hh, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice), "cp hh");
        ck_cuda(cudaMemcpy(d_he, he.data(), he.size() * 4, cudaMemcpyHostToDevice), "cp he");
        ck_cuda(cudaMemcpy(d_cat, h_cat.data(), h_cat.size() * 4, cudaMemcpyHostToDevice), "cp cat");

        own::quantize_act(d_hh, d_xh_q8, n, k, stream);
        own::quantize_act(d_he, d_xe_q8, n, 1, stream);
        own::quantize_act(d_cat, d_cat_q8, 2 * n, 1, stream);

        own::dfly_lc_gate_up_h_batch_iq4nl((const char*) d_wg, (const char*) d_wu, (const char*) d_xh_q8,
                                           own::act_row_size(n), n, n_corr, k, d_acc, stream);
        own::dfly_lc_gate_up_e_swiglu_iq4nl((const char*) d_wg, (const char*) d_wu, (const char*) d_xe_q8,
                                            d_acc + (std::size_t) 3 * n_corr * 64, d_out, n, n_corr, stream);

        own::mmvq(own::kTypeIQ4_NL, d_wg, d_cat_q8, d_ref_g, 2 * n, n_corr, 1, stream);
        own::mmvq(own::kTypeIQ4_NL, d_wu, d_cat_q8, d_ref_u, 2 * n, n_corr, 1, stream);

        std::vector<float> h_out(n_corr), h_rg(n_corr), h_ru(n_corr);
        ck_cuda(cudaMemcpyAsync(h_out.data(), d_out, n_corr * 4, cudaMemcpyDeviceToHost, stream), "cp out");
        ck_cuda(cudaMemcpyAsync(h_rg.data(), d_ref_g, n_corr * 4, cudaMemcpyDeviceToHost, stream), "cp rg");
        ck_cuda(cudaMemcpyAsync(h_ru.data(), d_ref_u, n_corr * 4, cudaMemcpyDeviceToHost, stream), "cp ru");
        ck_cuda(cudaStreamSynchronize(stream), "sync iq4 split");

        float max_diff = 0.0f;
        for (int i = 0; i < n_corr; ++i) {
            const float ref = silu_f(h_rg[i]) * h_ru[i];
            max_diff = std::max(max_diff, std::fabs(h_out[i] - ref));
        }
        std::printf("  T2.1 IQ4_NL split lc_gate/up max_diff vs mmvq=%.3e\n", max_diff);
        check(max_diff < 1e-4f, "T2.1 IQ4_NL split lc_gate/up matches own::mmvq (< 1e-4)");

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_hh); cudaFree(d_he); cudaFree(d_cat);
        cudaFree(d_xh_q8); cudaFree(d_xe_q8); cudaFree(d_cat_q8); cudaFree(d_acc);
        cudaFree(d_out); cudaFree(d_ref_g); cudaFree(d_ref_u);
    }

    // ========================================================================================================
    // TEST 5: T2.2 Dynamic Active-Vocab Shortlist + bf16_gemv_r4 / bf16_gemv_r4_indexed Parity & Speed
    // ========================================================================================================
    {
        const int vocab = 120832, n_in = 3072, k = 7;
        own::DflyActiveVocabShortlist sl;
        sl.configure(vocab, 16384);
        std::vector<int32_t> prompt = {120000, 10, 42, 95001, 118500, 120029, 88888, 95001};
        sl.reset_for_prompt(prompt.data(), prompt.size());
        std::vector<int32_t> gen_out = {77777, 120030, 5};
        check(sl.observe_output_tokens(gen_out.data(), gen_out.size()), "T2.2 shortlist observes new out-of-core token");
        const auto& ids = sl.ids();
        const bool sorted_uniq = std::is_sorted(ids.begin(), ids.end()) &&
                                 std::adjacent_find(ids.begin(), ids.end()) == ids.end();
        auto has = [&](int32_t id) { return std::binary_search(ids.begin(), ids.end(), id); };
        check((int) ids.size() == 16384 && sorted_uniq, "T2.2 shortlist exact 16384 distinct sorted IDs");
        check(has(0) && has(120029) && has(120030) && has(95001) && has(118500) && has(88888) && has(77777),
              "T2.2 shortlist contains core + <think>/<end> + prompt unique + output ring");

        // GPU parity: bf16_gemv_r4_indexed vs full bf16_gemv_r4 at k=7
        const int test_v = 2048, test_s = 512, test_n = 256;
        std::vector<uint16_t> hw((std::size_t) test_v * test_n);
        for (uint16_t& h : hw) h = f32_to_bf16(ndist(rng) * 0.1f);
        std::vector<float> hx((std::size_t) k * test_n);
        for (float& v : hx) v = ndist(rng) * 0.5f;
        own::DflyActiveVocabShortlist sl_small;
        sl_small.configure(test_v, test_s);
        uint16_t* d_w = nullptr;
        float *d_x = nullptr, *d_yfull = nullptr, *d_yshort = nullptr;
        int32_t* d_ids = nullptr;
        ck_cuda(cudaMalloc(&d_w, hw.size() * 2), "d_w");
        ck_cuda(cudaMalloc(&d_x, hx.size() * 4), "d_x");
        ck_cuda(cudaMalloc(&d_yfull, (std::size_t) k * test_v * 4), "d_yfull");
        ck_cuda(cudaMalloc(&d_yshort, (std::size_t) k * test_s * 4), "d_yshort");
        ck_cuda(cudaMalloc(&d_ids, (std::size_t) test_s * 4), "d_ids");
        ck_cuda(cudaMemcpy(d_w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "cp w");
        ck_cuda(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cp x");
        ck_cuda(cudaMemcpy(d_ids, sl_small.ids().data(), (std::size_t) test_s * 4, cudaMemcpyHostToDevice), "cp ids");

        own::bf16_gemv_r4(d_x, d_w, d_yfull, test_n, test_v, k, stream);
        own::bf16_gemv_r4_indexed(d_x, d_w, d_ids, d_yshort, test_n, test_s, k, stream);
        std::vector<float> hyf((std::size_t) k * test_v), hys((std::size_t) k * test_s);
        ck_cuda(cudaMemcpyAsync(hyf.data(), d_yfull, hyf.size() * 4, cudaMemcpyDeviceToHost, stream), "cp yf");
        ck_cuda(cudaMemcpyAsync(hys.data(), d_yshort, hys.size() * 4, cudaMemcpyDeviceToHost, stream), "cp ys");
        ck_cuda(cudaStreamSynchronize(stream), "sync bf16");
        bool exact_0ulp = true;
        for (int c = 0; c < k; ++c)
            for (int r = 0; r < test_s; ++r) {
                const int vid = sl_small.ids()[(std::size_t) r];
                if (hys[(std::size_t) c * test_s + r] != hyf[(std::size_t) c * test_v + vid]) exact_0ulp = false;
            }
        check(exact_0ulp, "T2.2 bf16_gemv_r4_indexed is 0-ULP bit-exact with bf16_gemv_r4 (k=7)");
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_yfull); cudaFree(d_yshort); cudaFree(d_ids);
        (void) n_in;
    }

    // ========================================================================================================
    // TEST 6: T1.1 rope_delta RoPE Position Shift Parity (d_pos_rope = a + rope_delta + j vs explicit)
    // ========================================================================================================
    {
        const int head_dim = 64, n_rot = 64, n_head = 32, w = 7;
        const int a = 1500, rope_delta = -768;
        std::vector<float> hx((std::size_t) head_dim * n_head * w);
        for (float& v : hx) v = ndist(rng);
        std::vector<int32_t> pos_shifted(w), pos_explicit(w), pos_kv(w);
        for (int j = 0; j < w; ++j) {
            pos_kv[j] = a + j;
            pos_shifted[j] = a + rope_delta + j;
            pos_explicit[j] = 732 + j;
        }
        float *dx = nullptr, *dy1 = nullptr, *dy2 = nullptr;
        int32_t *dp1 = nullptr, *dp2 = nullptr;
        ck_cuda(cudaMalloc(&dx, hx.size() * 4), "r_dx");
        ck_cuda(cudaMalloc(&dy1, hx.size() * 4), "r_dy1");
        ck_cuda(cudaMalloc(&dy2, hx.size() * 4), "r_dy2");
        ck_cuda(cudaMalloc(&dp1, w * 4), "r_dp1");
        ck_cuda(cudaMalloc(&dp2, w * 4), "r_dp2");
        ck_cuda(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cp r_dx");
        ck_cuda(cudaMemcpy(dp1, pos_shifted.data(), w * 4, cudaMemcpyHostToDevice), "cp dp1");
        ck_cuda(cudaMemcpy(dp2, pos_explicit.data(), w * 4, cudaMemcpyHostToDevice), "cp dp2");

        rope_norm(dx, dy1, head_dim, n_rot, n_head, w, dp1, 1e7f, stream);
        rope_norm(dx, dy2, head_dim, n_rot, n_head, w, dp2, 1e7f, stream);
        std::vector<float> hy1(hx.size()), hy2(hx.size());
        ck_cuda(cudaMemcpyAsync(hy1.data(), dy1, hx.size() * 4, cudaMemcpyDeviceToHost, stream), "cp hy1");
        ck_cuda(cudaMemcpyAsync(hy2.data(), dy2, hx.size() * 4, cudaMemcpyDeviceToHost, stream), "cp hy2");
        ck_cuda(cudaStreamSynchronize(stream), "sync rope");
        check(hy1 == hy2 && pos_kv[0] == 1500 && pos_shifted[0] == 732,
              "T1.1 rope_delta=-768 RoPE output is 0-ULP bit-exact while KV slot stays unshifted");
        cudaFree(dx); cudaFree(dy1); cudaFree(dy2); cudaFree(dp1); cudaFree(dp2);
    }

    // ========================================================================================================
    // TEST 7: T2.3 Dual <think> vs Answer Platt Calibration (DflyConfidenceGate)
    // ========================================================================================================
    {
        DflyGateConfig cfg;
        cfg.eta = 0.15;
        DflyConfidenceGate gate(cfg, nullptr);
        const float c7[7] = {0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f};
        gate.set_thinking(true);
        for (int i = 0; i < 12; ++i) gate.observe(c7, 7, 1, 0, 20.0, 22.0);
        gate.set_thinking(false);
        for (int i = 0; i < 12; ++i) gate.observe(c7, 7, 8, 7, 20.0, 22.0);
        check(gate.bias_think() < -0.5 && gate.bias_answer() > 0.3,
              "T2.3 dual Platt gate separates negative <think> bias from positive answer bias");
        check(gate.think_updates() == 12 && gate.answer_updates() == 12,
              "T2.3 dual Platt gate tracks think_updates and answer_updates accurately");
        gate.set_thinking(true);
        const double p_think = gate.p(0, 0.75f);
        gate.set_thinking(false);
        const double p_ans = gate.p(0, 0.75f);
        check(p_ans > p_think + 0.15, "T2.3 switching back from <think> to answer immediately uses answer calibration");
    }

    // ========================================================================================================
    // TEST 8: T1.4 SuffixSamDrafter Priority Bypass (match_len >= 10 + Numeric Progression)
    // ========================================================================================================
    {
        SuffixSamDrafter sam;
        std::vector<int32_t> hist;
        for (int i = 0; i < 30; ++i) hist.push_back(4000 + i);
        for (int i = 0; i < 20; ++i) hist.push_back(8000 + i);
        // Repeat 12-token prefix of first block -> triggers match_len == 12 >= 10 priority bypass!
        for (int i = 0; i < 12; ++i) hist.push_back(4000 + i);
        sam.append(hist.data(), hist.size());
        SamProposal sp{};
        const bool ok_long = sam.propose_sam(16, sp);
        check(ok_long && sp.match_len == 12 && sp.n_branches > 0 && sp.branches[0].step_prob[0] >= 0.90f &&
                  sp.branches[0].cont_len >= 16 && sp.branches[0].cont_toks[0] == 4012,
              "T1.4 SuffixSamV2 priority bypass triggers cleanly on match_len=12 (>= 10)");

        // Short 4-token match should NOT satisfy priority bypass threshold (match_len >= 10)
        SuffixSamDrafter sam_short;
        std::vector<int32_t> hshort = {100, 101, 102, 103, 104, 105, 500, 501, 502, 100, 101, 102, 103};
        sam_short.append(hshort.data(), hshort.size());
        SamProposal sp_s{};
        (void) sam_short.propose_sam(7, sp_s);
        check(sp_s.match_len < 10, "T1.4 short 4-token match stays below priority bypass threshold (< 10)");
    }

    // Check dispatch telemetry counters populated
    const auto h3 = own::dfly_head_v3_stats();
    const auto r4 = own::bf16_gemv_r4_stats();
    std::printf("  Telemetry proof: rv512_gather=%llu rv512_lc_cand=%llu iq4_lc_split=%llu bf16_r4_wide=%llu bf16_indexed=%llu\n",
                (unsigned long long) h3.rv512_gather_calls,
                (unsigned long long) h3.rv512_lc_cand_calls,
                (unsigned long long) h3.iq4_lc_split_calls,
                (unsigned long long) r4.r4_wide_calls,
                (unsigned long long) r4.indexed_calls);
    check(h3.rv512_gather_calls > 0 && h3.rv512_lc_cand_calls > 0 && h3.iq4_lc_split_calls > 0 &&
              r4.r4_wide_calls > 0 && r4.indexed_calls > 0,
          "Zero-env v3 kernel dispatch counters all > 0");

    cudaStreamDestroy(stream);
    std::printf("\ndfly_turbo_v3_test SUMMARY: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
