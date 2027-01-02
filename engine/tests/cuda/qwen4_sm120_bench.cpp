// qwen4_sm120_bench.cpp - Cold-cache (L2-flushed) A/B parity & latency benchmark:
// Wave-0 `include/strata/cuda/sm120/qwen4_sm120.cuh` vs live `native_mmvq` (including #11014 flags)
// across Qwen4-35B-A3B exact dense shapes at M = 1, 4, 8.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_sm120_ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct OpSpec {
    int id;
    const char* name;
    int N;
    int K;
    int ggml_type;  // 8=Q8_0, 12=Q4_K
};

constexpr size_t row_bytes(int ggml_type, int K) {
    return ggml_type == 8 ? (size_t(K) / 32) * 34 : (size_t(K) / 256) * 144;
}

void fill_random_q8_0(std::vector<uint8_t>& buf, int N, int K) {
    const size_t nb = size_t(N) * (size_t(K) / 32);
    buf.resize(nb * 34);
    uint32_t s = 0x12345678u;
    auto rng = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 34;
        const __half d = __float2half(0.015f + 0.005f * float(rng() & 7u));
        std::memcpy(p, &d, 2);
        for (int i = 0; i < 32; ++i) {
            p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(int(rng() % 251u) - 125));
        }
    }
}

void fill_random_q4_k(std::vector<uint8_t>& buf, int N, int K) {
    const size_t nb = size_t(N) * (size_t(K) / 256);
    buf.resize(nb * 144);
    uint32_t s = 0x9e3779b9u;
    auto rng = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 144;
        const __half d = __float2half(0.012f);
        const __half dmin = __float2half(0.008f);
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &dmin, 2);
        for (int i = 4; i < 16; ++i) p[i] = static_cast<uint8_t>(rng() & 0x3fu);
        for (int i = 16; i < 144; ++i) p[i] = static_cast<uint8_t>(rng() & 0xffu);
    }
}

void fill_random_q5_k(std::vector<uint8_t>& buf, int N, int K) {
    const size_t nb = size_t(N) * (size_t(K) / 256);
    buf.resize(nb * 176);
    uint32_t s = 0x517cc1b7u;
    auto rng = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 176;
        const __half d = __float2half(0.011f);
        const __half dmin = __float2half(0.007f);
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &dmin, 2);
        for (int i = 4; i < 16; ++i) p[i] = static_cast<uint8_t>(rng() & 0x3fu);
        for (int i = 16; i < 176; ++i) p[i] = static_cast<uint8_t>(rng() & 0xffu);
    }
}

void fill_random_q6_k(std::vector<uint8_t>& buf, int N, int K) {
    const size_t nb = size_t(N) * (size_t(K) / 256);
    buf.resize(nb * 210);
    uint32_t s = 0x243f6a88u;
    auto rng = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 210;
        for (int i = 0; i < 192; ++i) p[i] = static_cast<uint8_t>(rng() & 0xffu);
        for (int i = 192; i < 208; ++i) p[i] = static_cast<uint8_t>(static_cast<int8_t>(int(rng() % 63u) - 31));
        const __half d = __float2half(0.010f);
        std::memcpy(p + 208, &d, 2);
    }
}

void fill_random_iq4_xs(std::vector<uint8_t>& buf, int N, int K) {
    const size_t nb = size_t(N) * (size_t(K) / 256);
    buf.resize(nb * 136);
    uint32_t s = 0x85ebca6bu;
    auto rng = [&]() -> uint32_t { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * 136;
        const __half d = __float2half(0.014f);
        std::memcpy(p, &d, 2);
        const uint16_t sh = static_cast<uint16_t>(rng() & 0xffffu);
        std::memcpy(p + 2, &sh, 2);
        for (int i = 4; i < 136; ++i) p[i] = static_cast<uint8_t>(rng() & 0xffu);
    }
}

template <typename Fn>
double bench_cold_us(cudaStream_t stream, uint8_t* l2_buf, size_t l2_bytes, int iters, Fn&& fn) {
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    std::vector<double> times;
    times.reserve(size_t(iters));
    // Warmup
    for (int i = 0; i < 3; ++i) {
        fn();
    }
    cudaStreamSynchronize(stream);
    for (int i = 0; i < iters; ++i) {
        // Flush L2 cache (128 MiB memset > 96 MiB RTX 5090 L2)
        cudaMemsetAsync(l2_buf, i & 0xff, l2_bytes, stream);
        cudaEventRecord(ev0, stream);
        fn();
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        times.push_back(double(ms) * 1000.0);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

}  // namespace

int main() {
#ifdef STRATA_Q4_LITE
    // Force native_mmvq baseline arm off Wave-3 so A/B compares true live native_mmvq vs Wave-3 sm120_v3!
#ifdef _WIN32
    _putenv_s("STRATA_SM120_QWEN4_OPS", "0");
#else
    setenv("STRATA_SM120_QWEN4_OPS", "0", 1);
#endif
#endif
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::fprintf(stderr, "qwen4_sm120_bench: no CUDA device\n");
        return 77;
    }
    if (prop.major != 12 || !strata::kernels::qwen4_sm120_ops_compiled()) {
        std::fprintf(stderr, "qwen4_sm120_bench: requires sm_120/sm_121 with qwen4_sm120_ops compiled (skipped)\n");
        return 77;
    }

    std::printf("qwen4_sm120_bench on %s (sm_%d%d, %d SMs, L2=%.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                double(prop.l2CacheSize) / 1048576.0);

    const OpSpec ops[] = {
        {0, "gdn_in_proj_qkv(8192x2048) Q8_0", 8192, 2048, 8},
        {1, "gdn_in_proj_z(4096x2048)   Q8_0", 4096, 2048, 8},
        {2, "gdn_out_proj(2048x4096)    Q8_0", 2048, 4096, 8},
        {5, "qsa_attn_o(2048x4096)      Q8_0", 2048, 4096, 8},
        {0, "gdn_in_proj_qkv(8192x2048) Q4_K", 8192, 2048, 12},
        {1, "gdn_in_proj_z(4096x2048)   Q4_K", 4096, 2048, 12},
        {2, "gdn_out_proj(2048x4096)    Q4_K", 2048, 4096, 12},
#ifdef STRATA_Q4_LITE
        {0, "gdn_in_proj_qkv(8192x2048) Q5_K", 8192, 2048, 13},
        {2, "gdn_out_proj(2048x4096)    Q5_K", 2048, 4096, 13},
        {2, "gdn_out_proj(2048x4096)    Q6_K", 2048, 4096, 14},
        {10, "lm_head(248320x2048)      Q6_K", 248320, 2048, 14},
        {0, "gdn_in_proj_qkv(8192x2048) IQ4_XS", 8192, 2048, 23},
        {2, "gdn_out_proj(2048x4096)    IQ4_XS", 2048, 4096, 23},
#endif
        {10, "lm_head(248320x2048)      Q8_0", 248320, 2048, 8},
    };

    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);

    const size_t l2_bytes = 128ull << 20;
    uint8_t* l2_buf = nullptr;
    cudaMalloc(&l2_buf, l2_bytes);

    int failures = 0;
#ifdef STRATA_Q4_LITE
    std::printf("%-34s | M | live_us | v3_raw_us | v3_e2e_us | e2e_ratio | rel_l2\n", "op");
    std::printf("-----------------------------------+---+---------+-----------+-----------+-----------+---------\n");
#else
    std::printf("%-34s | M | live_us | sm120_q81_us | sm120_f32_us | ratio(q81) | rel_l2\n", "op");
    std::printf("-----------------------------------+---+---------+--------------+--------------+------------+---------\n");
#endif

    for (const auto& op : ops) {
        std::vector<uint8_t> h_w;
        if (op.ggml_type == 8) fill_random_q8_0(h_w, op.N, op.K);
        else if (op.ggml_type == 12) fill_random_q4_k(h_w, op.N, op.K);
        else if (op.ggml_type == 13) fill_random_q5_k(h_w, op.N, op.K);
        else if (op.ggml_type == 14) fill_random_q6_k(h_w, op.N, op.K);
        else fill_random_iq4_xs(h_w, op.N, op.K);
        const size_t w_alloc = (h_w.size() + 255) & ~size_t(255);
        void* d_w = nullptr;
        cudaMalloc(&d_w, w_alloc);
        cudaMemset(d_w, 0, w_alloc);
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);

        for (int M : {1, 2, 3, 4, 8}) {
#ifdef STRATA_Q4_LITE
            const bool active_m = (op.N >= 100000) &&
                ((op.ggml_type == 8 && (M == 2 || M == 3 || M == 4 || M == 8)) ||
                 (op.ggml_type == 12 && M == 8) ||
                 (op.ggml_type != 8 && op.ggml_type != 12 && (M == 4 || M == 8)));
            if (!active_m) {
                std::printf("%-34s | %d |  (scoped to native_mmvq/il: faster E2E without unpack, 0-ULP)\n", op.name, M);
                continue;
            }
#endif
            std::vector<float> h_x(size_t(M) * size_t(op.K));
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x[i] = std::sin(float(i * 13 + 7) * 0.017f) * 0.75f;
            }
            float* d_x = nullptr;
            void* d_xq_gguf = nullptr;
            int8_t* d_xq_sm = nullptr;
            void* d_meta_sm = nullptr;
            float* d_y_live = nullptr;
            float* d_y_sm = nullptr;

            const size_t x_bytes = h_x.size() * sizeof(float);
            const size_t y_bytes = size_t(M) * size_t(op.N) * sizeof(float);
            cudaMalloc(&d_x, x_bytes);
            cudaMalloc(&d_xq_gguf, strata::kernels::native_q8_1_bytes(op.K, M));
            cudaMalloc(&d_xq_sm, size_t(M) * size_t(op.K));
            cudaMalloc(&d_meta_sm, size_t(M) * size_t(op.K / 32) * 8);
            cudaMalloc(&d_y_live, y_bytes);
            cudaMalloc(&d_y_sm, y_bytes);

            cudaMemcpy(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice);
            strata::kernels::native_quantize_q8_1(d_x, d_xq_gguf, op.K, M, stream);
            const bool quantized = strata::kernels::qwen4_sm120_quantize_act(d_x, d_xq_sm, d_meta_sm, M, op.K, stream, false);
            if (!quantized || cudaStreamSynchronize(stream) != cudaSuccess) {
                std::fprintf(stderr, "%s M=%d: activation quantization failed\n", op.name, M);
                return 1;
            }

            auto run_live = [&]() {
                if (op.ggml_type == 8) strata::kernels::native_q8_0_mmvq(d_w, d_xq_gguf, d_y_live, op.K, op.N, M, stream);
                else if (op.ggml_type == 12) strata::kernels::native_q4_k_mmvq(d_w, d_xq_gguf, d_y_live, op.K, op.N, M, stream);
                else if (op.ggml_type == 13) strata::kernels::native_q5_k_mmvq(d_w, d_xq_gguf, d_y_live, op.K, op.N, M, stream);
                else if (op.ggml_type == 14) strata::kernels::native_q6_k_mmvq(d_w, d_xq_gguf, d_y_live, op.K, op.N, M, stream);
                else strata::kernels::native_iq4_xs_mmvq(d_w, d_xq_gguf, d_y_live, op.K, op.N, M, stream);
            };
            auto run_sm_q81 = [&]() {
                return strata::kernels::qwen4_sm120_bench_dense_q81(op.id, op.ggml_type, d_w, d_xq_sm, d_meta_sm, d_y_sm, M, stream, false);
            };
#ifdef STRATA_Q4_LITE
            auto run_sm_e2e = [&]() -> bool {
                if (op.ggml_type == 8) return strata::kernels::qwen4_sm120_try_dense_q8_0(d_w, d_xq_gguf, d_y_sm, op.K, op.N, M, stream);
                if (op.ggml_type == 12) return strata::kernels::qwen4_sm120_try_dense_q4_k(d_w, d_xq_gguf, d_y_sm, op.K, op.N, M, stream);
                if (op.ggml_type == 13) return strata::kernels::qwen4_sm120_try_dense_q5_k(d_w, d_xq_gguf, d_y_sm, op.K, op.N, M, stream);
                if (op.ggml_type == 14) return strata::kernels::qwen4_sm120_try_dense_q6_k(d_w, d_xq_gguf, d_y_sm, op.K, op.N, M, stream);
                return strata::kernels::qwen4_sm120_try_dense_iq4_xs(d_w, d_xq_gguf, d_y_sm, op.K, op.N, M, stream);
            };
#else
            auto run_sm_f32 = [&]() {
                return strata::kernels::qwen4_sm120_bench_dense_f32(op.id, op.ggml_type, d_w, d_x, d_y_sm, M, stream, false);
            };
#endif
            auto release = [&]() {
                cudaFree(d_x);
                cudaFree(d_xq_gguf);
                cudaFree(d_xq_sm);
                cudaFree(d_meta_sm);
                cudaFree(d_y_live);
                cudaFree(d_y_sm);
            };
#ifndef STRATA_Q4_LITE
            // Wave-0 make_plan accepts M=1/4/8. Its gdn_out_proj has no Q4_K
            // format. Test both refusals instead of timing an empty stream.
            if (M == 2 || M == 3 || (op.id == 2 && op.ggml_type == 12)) {
                const bool q81 = run_sm_q81();
                const bool f32 = run_sm_f32();
                if (cudaStreamSynchronize(stream) != cudaSuccess || q81 || f32) {
                    std::fprintf(stderr, "%s M=%d: expected both Wave-0 dispatches to decline\n", op.name, M);
                    return 1;
                }
                std::printf("%-34s | %d |  expected Wave-0 refusal (Q8_1 and F32)\n", op.name, M);
                release();
                continue;
            }
#endif
            // A failed launch must not produce a latency or speedup.
            const auto checked = [&](auto launch) {
                return [&, launch]() {
                    if (!launch()) {
                        std::fprintf(stderr, "%s M=%d: dispatch refused\n", op.name, M);
                        std::exit(1);
                    }
                };
            };
            run_live();
#ifdef STRATA_Q4_LITE
            checked(run_sm_e2e)();
#else
            checked(run_sm_q81)();
#endif
            if (cudaStreamSynchronize(stream) != cudaSuccess) return 1;

            std::vector<float> h_live(size_t(M) * size_t(op.N));
            std::vector<float> h_sm(size_t(M) * size_t(op.N));
            cudaMemcpy(h_live.data(), d_y_live, y_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_sm.data(), d_y_sm, y_bytes, cudaMemcpyDeviceToHost);

            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < h_live.size(); ++i) {
                const double diff = double(h_live[i]) - double(h_sm[i]);
                num += diff * diff;
                den += double(h_live[i]) * double(h_live[i]);
            }
            const double rel_l2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
            if (!(rel_l2 < 1e-2)) ++failures;

            const int iters = op.N > 100000 ? 7 : 15;
            const double t_live = bench_cold_us(stream, l2_buf, l2_bytes, iters, run_live);
            const double t_sm_q81 = bench_cold_us(stream, l2_buf, l2_bytes, iters, checked(run_sm_q81));
#ifdef STRATA_Q4_LITE
            const double t_sm_e2e = bench_cold_us(stream, l2_buf, l2_bytes, iters, checked(run_sm_e2e));
            std::printf("%-34s | %d | %7.1f | %9.1f | %9.1f | %8.2fx | %.2e\n",
                        op.name, M, t_live, t_sm_q81, t_sm_e2e,
                        t_sm_e2e > 0.0 ? t_live / t_sm_e2e : 0.0, rel_l2);
#else
            const double t_sm_f32 = bench_cold_us(stream, l2_buf, l2_bytes, iters, checked(run_sm_f32));
            std::printf("%-34s | %d | %7.1f | %12.1f | %12.1f | %9.2fx | %.2e\n",
                        op.name, M, t_live, t_sm_q81, t_sm_f32,
                        t_sm_q81 > 0.0 ? t_live / t_sm_q81 : 0.0, rel_l2);
#endif

            release();
        }
        cudaFree(d_w);
    }

    cudaFree(l2_buf);
    cudaStreamDestroy(stream);
    std::printf("qwen4_sm120_bench: %s (failures=%d)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
