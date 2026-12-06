// src/prefill/dense_q8_tc_test.cu - Parity + TFLOPS microbenchmark for planar Q8_0 INT8 Tensor Core dense prefill.
#include "strata/prefill/dense_q8_tc.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"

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

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dense_q8_tc_test: %s failed: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void make_q8_0_weights(std::vector<uint8_t>& out, int64_t N, int64_t K, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 0.25f);
    const int64_t nb = (N * K) / 32;
    out.resize((size_t) nb * 34u);
    for (int64_t b = 0; b < nb; ++b) {
        float vals[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            vals[i] = nd(rng);
            amax = std::max(amax, std::fabs(vals[i]));
        }
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t* dst = out.data() + (size_t) b * 34u;
        const uint16_t dh = __half_as_ushort(__float2half_rn(d));
        std::memcpy(dst, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lrintf(vals[i] * id);
            q = std::max(-127, std::min(127, q));
            dst[2 + i] = (uint8_t) (int8_t) q;
        }
    }
}

struct Case {
    const char* name;
    int64_t T, N, K, ldy;
    float beta;
};

void run_parity_case(const Case& c, strata::prefill::Gemm& gemm, cudaStream_t s, std::mt19937& rng) {
    std::vector<uint8_t> h_w;
    make_q8_0_weights(h_w, c.N, c.K, rng);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> h_x((size_t) c.T * (size_t) c.K);
    for (uint16_t& v : h_x) v = __half_as_ushort(__float2half_rn(nd(rng)));
    std::vector<float> h_init((size_t) c.T * (size_t) c.ldy, 0.0f);
    if (c.beta != 0.0f) {
        for (float& v : h_init) v = nd(rng);
    }

    void* d_w = nullptr;
    uint16_t* d_x = nullptr;
    float *d_ref = nullptr, *d_got = nullptr, *d_got2 = nullptr;
    const size_t y_bytes = (size_t) c.T * (size_t) c.ldy * sizeof(float);
    ck(cudaMalloc(&d_w, h_w.size()), "malloc w");
    ck(cudaMalloc(&d_x, h_x.size() * 2u), "malloc x");
    ck(cudaMalloc(&d_ref, y_bytes), "malloc ref");
    ck(cudaMalloc(&d_got, y_bytes), "malloc got");
    ck(cudaMalloc(&d_got2, y_bytes), "malloc got2");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice), "H2D x");
    ck(cudaMemcpy(d_ref, h_init.data(), y_bytes, cudaMemcpyHostToDevice), "H2D init ref");
    ck(cudaMemcpy(d_got, h_init.data(), y_bytes, cudaMemcpyHostToDevice), "H2D init got");
    ck(cudaMemcpy(d_got2, h_init.data(), y_bytes, cudaMemcpyHostToDevice), "H2D init got2");

    // True FP16 cuBLAS reference (dequant_f16 + Gemm::f16)
    strata::kernels::dequant_f16(8, d_w, 0, c.N, c.K, gemm.scratch(), s);
    gemm.f16(d_x, gemm.scratch(), d_ref, c.T, c.N, c.K, c.ldy, c.beta);

    strata::prefill::dense_q8_tc::State st;
    if (!strata::prefill::dense_q8_tc::gemm_f16_q8_0_direct(st, d_x, d_w, d_got, c.T, c.N, c.K, c.ldy, c.beta, s)) {
        std::fprintf(stderr, "FAIL %s: gemm_f16_q8_0_direct returned false\n", c.name);
        std::exit(1);
    }

    // Verify cached-X reuse produces 0-ULP bitwise identical output
    st.set_reuse(true);
    if (!strata::prefill::dense_q8_tc::gemm_f16_q8_0_direct(st, d_x, d_w, d_got2, c.T, c.N, c.K, c.ldy, c.beta, s)) {
        std::fprintf(stderr, "FAIL %s: reuse pass 1 returned false\n", c.name);
        std::exit(1);
    }
    ck(cudaMemcpyAsync(d_got2, h_init.data(), y_bytes, cudaMemcpyHostToDevice, s), "reset got2");
    if (!strata::prefill::dense_q8_tc::gemm_f16_q8_0_direct(st, d_x, d_w, d_got2, c.T, c.N, c.K, c.ldy, c.beta, s)) {
        std::fprintf(stderr, "FAIL %s: reuse pass 2 returned false\n", c.name);
        std::exit(1);
    }
    st.set_reuse(false);
    ck(cudaStreamSynchronize(s), "sync");

    std::vector<float> h_ref((size_t) c.T * (size_t) c.ldy);
    std::vector<float> h_got((size_t) c.T * (size_t) c.ldy);
    std::vector<float> h_got2((size_t) c.T * (size_t) c.ldy);
    ck(cudaMemcpy(h_ref.data(), d_ref, y_bytes, cudaMemcpyDeviceToHost), "D2H ref");
    ck(cudaMemcpy(h_got.data(), d_got, y_bytes, cudaMemcpyDeviceToHost), "D2H got");
    ck(cudaMemcpy(h_got2.data(), d_got2, y_bytes, cudaMemcpyDeviceToHost), "D2H got2");

    if (std::memcmp(h_got.data(), h_got2.data(), y_bytes) != 0) {
        std::fprintf(stderr, "FAIL %s: cached-X reuse differs from uncached\n", c.name);
        std::exit(1);
    }

    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (int64_t t = 0; t < c.T; ++t) {
        for (int64_t n = 0; n < c.N; ++n) {
            const size_t idx = (size_t) t * (size_t) c.ldy + (size_t) n;
            const double df = (double) h_got[idx] - (double) h_ref[idx];
            num += df * df;
            den += (double) h_ref[idx] * (double) h_ref[idx];
            max_abs = std::max(max_abs, std::fabs(df));
        }
        for (int64_t n = c.N; n < c.ldy; ++n) {
            const size_t idx = (size_t) t * (size_t) c.ldy + (size_t) n;
            if (h_got[idx] != h_init[idx]) {
                std::fprintf(stderr, "FAIL %s: overwrote ldy padding at t=%lld n=%lld\n",
                             c.name, (long long) t, (long long) n);
                std::exit(1);
            }
        }
    }
    const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
    std::printf("PASS %-18s T=%-4lld N=%-4lld K=%-4lld ldy=%-4lld beta=%.1f  rel_rms=%.6f  max_abs=%.5f  reuse=BITEXACT\n",
                c.name, (long long) c.T, (long long) c.N, (long long) c.K, (long long) c.ldy, c.beta, rel_rms, max_abs);
    if (!std::isfinite(rel_rms) || rel_rms > 0.006) {
        std::fprintf(stderr, "FAIL %s: rel_rms %.6f > 0.006\n", c.name, rel_rms);
        std::exit(1);
    }

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_ref); cudaFree(d_got); cudaFree(d_got2);
}

void run_bench(const Case& c, strata::prefill::Gemm& gemm, cudaStream_t s, std::mt19937& rng) {
    std::vector<uint8_t> h_w;
    make_q8_0_weights(h_w, c.N, c.K, rng);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> h_x((size_t) c.T * (size_t) c.K);
    for (uint16_t& v : h_x) v = __half_as_ushort(__float2half_rn(nd(rng)));

    void* d_w = nullptr;
    uint16_t* d_x = nullptr;
    float* d_y = nullptr;
    ck(cudaMalloc(&d_w, h_w.size()), "bm w");
    ck(cudaMalloc(&d_x, h_x.size() * 2u), "bm x");
    ck(cudaMalloc(&d_y, (size_t) c.T * (size_t) c.N * sizeof(float)), "bm y");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "bm H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice), "bm H2D x");

    strata::prefill::dense_q8_tc::State st;
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    constexpr int kWarm = 5, kIter = 25;
    const double flops = 2.0 * (double) c.T * (double) c.N * (double) c.K;

    auto time_fn = [&](auto&& fn) -> float {
        for (int i = 0; i < kWarm; ++i) fn();
        ck(cudaEventRecord(e0, s), "r0");
        for (int i = 0; i < kIter; ++i) fn();
        ck(cudaEventRecord(e1, s), "r1");
        ck(cudaEventSynchronize(e1), "s1");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "el");
        return ms / (float) kIter;
    };

    const float ms_ref = time_fn([&] {
        strata::kernels::dequant_f16(8, d_w, 0, c.N, c.K, gemm.scratch(), s);
        gemm.f16(d_x, gemm.scratch(), d_y, c.T, c.N, c.K, c.N, 0.0f);
    });
    const float ms_cublas_only = time_fn([&] {
        gemm.f16(d_x, gemm.scratch(), d_y, c.T, c.N, c.K, c.N, 0.0f);
    });
    st.set_reuse(false);
    const float ms_q8_cold = time_fn([&] {
        strata::prefill::dense_q8_tc::gemm_f16_q8_0_direct(st, d_x, d_w, d_y, c.T, c.N, c.K, c.N, 0.0f, s);
    });
    st.set_reuse(true);
    const float ms_q8_hit = time_fn([&] {
        strata::prefill::dense_q8_tc::gemm_f16_q8_0_direct(st, d_x, d_w, d_y, c.T, c.N, c.K, c.N, 0.0f, s);
    });
    st.set_reuse(false);

    const double tf_ref = flops / (ms_ref * 1e9);
    const double tf_cb  = flops / (ms_cublas_only * 1e9);
    const double tf_c   = flops / (ms_q8_cold * 1e9);
    const double tf_h   = flops / (ms_q8_hit * 1e9);
    std::printf("BENCH %-14s T=%-4lld N=%-4lld K=%-4lld | deq+f16: %6.3f ms (%5.1f TF) | f16: %6.3f ms (%5.1f TF) | "
                "q8_cold: %6.3f ms (%5.1f TF, %.2fx) | q8_hit: %6.3f ms (%5.1f TF, %.2fx)\n",
                c.name, (long long) c.T, (long long) c.N, (long long) c.K,
                ms_ref, tf_ref, ms_cublas_only, tf_cb,
                ms_q8_cold, tf_c, ms_ref / ms_q8_cold,
                ms_q8_hit, tf_h, ms_ref / ms_q8_hit);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) return 77;
    if (!strata::prefill::dense_q8_tc::available()) {
        std::printf("dense_q8_tc_test: kernel not available on this device (skipping)\n");
        return 77;
    }

    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(s, 8192LL * 4096LL, err)) {
        std::fprintf(stderr, "Gemm::init failed: %s\n", err.c_str());
        return 1;
    }

    std::mt19937 rng(42);
    const Case parity_cases[] = {
        {"small_512",     256,  512,  512,  512, 0.0f},
        {"tail_ldy_b0",   300,  260,  576,  288, 0.0f},
        {"tail_ldy_b1",   300,  260,  576,  288, 1.0f},
        {"attn_kv_shgu",  512,  512, 2048,  512, 0.0f},
        {"sh_down",       512, 2048,  512, 2048, 0.0f},
        {"attn_gate",    1024, 4096, 2048, 4096, 0.0f},
        {"attn_qkv",     1024, 8192, 2048, 8192, 0.0f},
        {"ssm_qsa_out",  1024, 2048, 4096, 2048, 0.0f},
    };
    for (const Case& c : parity_cases) run_parity_case(c, gemm, s, rng);

    if (bench) {
        const Case bench_cases[] = {
            {"attn_qkv",    4096, 8192, 2048, 8192, 0.0f},
            {"attn_gate",   4096, 4096, 2048, 4096, 0.0f},
            {"ssm_out",     4096, 2048, 4096, 2048, 0.0f},
            {"attn_kv",     4096,  512, 2048,  512, 0.0f},
            {"sh_down",     4096, 2048,  512, 2048, 0.0f},
        };
        for (const Case& c : bench_cases) run_bench(c, gemm, s, rng);
    }

    cudaStreamDestroy(s);
    std::printf("dense_q8_tc_test: ALL PASS\n");
    return 0;
}
