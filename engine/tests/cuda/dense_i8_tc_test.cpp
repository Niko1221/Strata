// tests/cuda/dense_i8_tc_test.cpp - Parity & throughput test for clean-room MIT INT8 TC dense GEMM (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Validates dense_i8_tc_mmvq (T = 1, 4, 8, 16) against native_mmvq AND dense_i8_tc_prefill (T = 64, 512, 2048)
// against dequant_f16 + FP16 cuBLAS across Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23).
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dense_i8_tc_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fill_weights(int ggml_type, int n_in, int n_out, std::vector<uint8_t>& buf, std::mt19937& rng) {
    buf.resize(strata::kernels::iq_row_bytes(ggml_type, n_in) * (size_t) n_out);
    if (ggml_type == 8) {
        const int nb = n_in / 32;
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + ((size_t) r * nb + b) * 34u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.005f + 0.01f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
            }
        }
    } else if (ggml_type == 10) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 84u;
                for (int j = 0; j < 80; ++j) p[j] = (uint8_t) (rng() & 0xffu);
                const half2 dm = __floats2half2_rn(0.005f + 0.006f * ((float) (rng() & 255) / 255.0f),
                                                   0.003f + 0.005f * ((float) (rng() & 255) / 255.0f));
                std::memcpy(p + 80, &dm, 4);
            }
        }
    } else if (ggml_type == 11) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 110u;
                for (int j = 0; j < 108; ++j) p[j] = (uint8_t) (rng() & 0xffu);
                const uint16_t d = __half_as_ushort(__float2half_rn(0.003f + 0.005f * ((float) (rng() & 255) / 255.0f)));
                p[108] = (uint8_t) (d & 0xffu); p[109] = (uint8_t) (d >> 8);
            }
        }
    } else if (ggml_type == 12) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 144u;
                const half2 dm = __floats2half2_rn(0.004f + 0.006f * ((float) (rng() & 255) / 255.0f),
                                                   0.003f + 0.005f * ((float) (rng() & 255) / 255.0f));
                std::memcpy(p, &dm, 4);
                for (int j = 4; j < 144; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 13) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 176u;
                const half2 dm = __floats2half2_rn(0.003f + 0.004f * ((float) (rng() & 255) / 255.0f),
                                                   0.002f + 0.004f * ((float) (rng() & 255) / 255.0f));
                std::memcpy(p, &dm, 4);
                for (int j = 4; j < 176; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 14) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 210u;
                for (int j = 0; j < 192; ++j) p[j] = (uint8_t) (rng() & 0xffu);
                for (int s = 0; s < 16; ++s) p[192 + s] = (uint8_t) (int8_t) ((int) (rng() % 63) - 31);
                const uint16_t d = __half_as_ushort(__float2half_rn(0.003f + 0.006f * ((float) (rng() & 255) / 255.0f)));
                p[208] = (uint8_t) (d & 0xffu); p[209] = (uint8_t) (d >> 8);
            }
        }
    } else if (ggml_type == 18) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 98u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.002f + 0.003f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 2; j < 98; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 20) {
        const int nb = n_in / 32;
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + ((size_t) r * nb + b) * 18u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.003f + 0.004f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 2; j < 18; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 21) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 110u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.002f + 0.003f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 2; j < 110; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 23) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 136u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.001f + 0.002f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 2; j < 136; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    }
}

void run_ref_mmvq(int ggml_type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (ggml_type == 10 || ggml_type == 20) {
        strata::kernels::iq_mmvq(ggml_type, w, xq, y, n_in, n_out, ncols, s);
    } else {
        strata::kernels::native_mmvq(ggml_type, w, xq, y, n_in, n_out, ncols, s);
    }
}

void test_decode_type(int ggml_type, const char* name, int n_in, int n_out, bool bench, cudaStream_t s) {
    std::mt19937 rng(9000u + (unsigned) ggml_type);
    std::vector<uint8_t> h_w;
    fill_weights(ggml_type, n_in, n_out, h_w, rng);
    std::vector<float> h_x((size_t) 16 * (size_t) n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : h_x) v = nd(rng);

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
    ck(cudaMalloc(&d_w, h_w.size()), "malloc w");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, 2u * strata::kernels::native_q8_1_bytes(n_in, 8)), "malloc xq");
    ck(cudaMalloc(&d_ref, (size_t) 16 * (size_t) n_out * sizeof(float)), "malloc ref");
    ck(cudaMalloc(&d_got, (size_t) 16 * (size_t) n_out * sizeof(float)), "malloc got");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    for (int T : {1, 4, 8, 16}) {
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = std::min(8, T - t0);
            strata::kernels::native_quantize_q8_1(
                d_x + (size_t) t0 * n_in,
                reinterpret_cast<uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                n_in, nt, s);
        }
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int nt = std::min(4, T - t0);
            run_ref_mmvq(
                ggml_type, d_w,
                reinterpret_cast<const uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                d_ref + (size_t) t0 * n_out, n_in, n_out, nt, s);
        }
        if (!strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s)) {
            std::fprintf(stderr, "dense_i8_tc_mmvq returned false for %s T=%d\n", name, T);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> h_ref((size_t) T * n_out), h_got((size_t) T * n_out);
        ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ref");
        ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H got");

        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            const double df = (double) h_got[i] - (double) h_ref[i];
            num += df * df;
            den += (double) h_ref[i] * (double) h_ref[i];
        }
        const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
        // IQ3_XXS / IQ3_S decode dot uses integer division truncation ((ls*sum + sum/2)/2) while TC uses exact float scale -> ~2e-3 diff.
        const double tol = (ggml_type == 18 || ggml_type == 21) ? 5e-3 : 1e-4;
        if (!std::isfinite(rel_rms) || rel_rms > tol) {
            std::fprintf(stderr, "FAIL decode %s %dx%d T=%d: rel_rms=%.6e (tol %.1e)\n", name, n_out, n_in, T, rel_rms, tol);
            std::exit(1);
        }

        if (bench && (T == 4 || T == 8 || T == 16)) {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
            constexpr int NITER = 30;
            for (int i = 0; i < 5; ++i)
                for (int t0 = 0; t0 < T; t0 += 4)
                    run_ref_mmvq(ggml_type, d_w,
                        reinterpret_cast<const uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                        d_ref + (size_t) t0 * n_out, n_in, n_out, std::min(4, T - t0), s);
            ck(cudaEventRecord(e0, s), "r0");
            for (int i = 0; i < NITER; ++i)
                for (int t0 = 0; t0 < T; t0 += 4)
                    run_ref_mmvq(ggml_type, d_w,
                        reinterpret_cast<const uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                        d_ref + (size_t) t0 * n_out, n_in, n_out, std::min(4, T - t0), s);
            ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
            float ms_ref = 0.0f; ck(cudaEventElapsedTime(&ms_ref, e0, e1), "el"); ms_ref /= NITER;

            for (int i = 0; i < 5; ++i) strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s);
            ck(cudaEventRecord(e0, s), "r0");
            for (int i = 0; i < NITER; ++i) strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s);
            ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
            float ms_tc = 0.0f; ck(cudaEventElapsedTime(&ms_tc, e0, e1), "el"); ms_tc /= NITER;

            std::printf("  DECODE %-6s %dx%d T=%2d: rel_rms=%.2e | mmvq=%.3f ms  i8_tc=%.3f ms  speedup=%.2fx\n",
                        name, n_out, n_in, T, rel_rms, ms_ref, ms_tc, ms_ref / ms_tc);
            ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
        } else {
            std::printf("  DECODE %-6s %dx%d T=%2d: rel_rms=%.2e OK\n", name, n_out, n_in, T, rel_rms);
        }
    }

    ck(cudaFree(d_w), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_xq), "f");
    ck(cudaFree(d_ref), "f"); ck(cudaFree(d_got), "f");
}

void test_prefill_type(int ggml_type, const char* name, int K, int N, int T, bool bench, cudaStream_t s) {
    std::mt19937 rng(19000u + (unsigned) ggml_type + (unsigned) T);
    std::vector<uint8_t> h_w;
    fill_weights(ggml_type, K, N, h_w, rng);
    std::vector<uint16_t> h_x((size_t) T * K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint16_t& v : h_x) v = __half_as_ushort(__float2half_rn(nd(rng)));

    void *d_w = nullptr, *d_scratch = nullptr;
    uint16_t* d_x = nullptr;
    float *d_ref = nullptr, *d_got = nullptr;
    const size_t sc_bytes = std::max<size_t>((size_t) N * K * 2u, strata::kernels::dense_i8_tc_prefill_scratch_bytes(T, K));
    ck(cudaMalloc(&d_w, h_w.size()), "mw");
    ck(cudaMalloc(&d_x, h_x.size() * 2u), "mx");
    ck(cudaMalloc(&d_scratch, sc_bytes), "ms");
    ck(cudaMalloc(&d_ref, (size_t) T * N * sizeof(float)), "mr");
    ck(cudaMalloc(&d_got, (size_t) T * N * sizeof(float)), "mg");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice), "H2D x");

    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(s, (int64_t) N * K, err)) {
        std::fprintf(stderr, "Gemm::init failed: %s\n", err.c_str());
        std::exit(1);
    }
    auto run_ref_prefill = [&]() {
        if (ggml_type == 10 || ggml_type == 11) {
            strata::kernels::iq_dequant_f16(ggml_type, d_w, (int64_t) N * K, gemm.scratch(), s);
            gemm.f16(d_x, gemm.scratch(), d_ref, T, N, K, N, 0.0f);
        } else {
            gemm.native(d_x, ggml_type, d_w, d_ref, T, N, K, N, 0.0f);
        }
    };
    run_ref_prefill();
    if (!strata::kernels::dense_i8_tc_prefill(d_x, ggml_type, d_w, d_got, T, N, K, N, 0.0f, d_scratch, sc_bytes, s)) {
        std::fprintf(stderr, "dense_i8_tc_prefill returned false for %s\n", name);
        std::exit(1);
    }
    ck(cudaStreamSynchronize(s), "sync");

    std::vector<float> h_ref((size_t) T * N), h_got((size_t) T * N);
    ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H r");
    ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H g");

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const double df = (double) h_got[i] - (double) h_ref[i];
        num += df * df;
        den += (double) h_ref[i] * (double) h_ref[i];
    }
    const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
    if (!std::isfinite(rel_rms) || rel_rms > 0.015) {
        std::fprintf(stderr, "FAIL prefill %s %dx%d T=%d: rel_rms=%.6f\n", name, N, K, T, rel_rms);
        std::exit(1);
    }

    if (bench) {
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
        constexpr int NITER = 15;
        for (int i = 0; i < 3; ++i) run_ref_prefill();
        ck(cudaEventRecord(e0, s), "r0");
        for (int i = 0; i < NITER; ++i) run_ref_prefill();
        ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
        float ms_ref = 0.0f; ck(cudaEventElapsedTime(&ms_ref, e0, e1), "el"); ms_ref /= NITER;

        for (int i = 0; i < 3; ++i)
            strata::kernels::dense_i8_tc_prefill(d_x, ggml_type, d_w, d_got, T, N, K, N, 0.0f, d_scratch, sc_bytes, s);
        ck(cudaEventRecord(e0, s), "r0");
        for (int i = 0; i < NITER; ++i)
            strata::kernels::dense_i8_tc_prefill(d_x, ggml_type, d_w, d_got, T, N, K, N, 0.0f, d_scratch, sc_bytes, s);
        ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
        float ms_tc = 0.0f; ck(cudaEventElapsedTime(&ms_tc, e0, e1), "el"); ms_tc /= NITER;

        std::printf("  PREFILL %-6s %dx%d T=%4d: rel_rms=%.4f | deq+cublas=%.3f ms  i8_tc=%.3f ms  speedup=%.2fx\n",
                    name, N, K, T, rel_rms, ms_ref, ms_tc, ms_ref / ms_tc);
        ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
    } else {
        std::printf("  PREFILL %-6s %dx%d T=%4d: rel_rms=%.4f OK\n", name, N, K, T, rel_rms);
    }

    ck(cudaFree(d_w), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_scratch), "f");
    ck(cudaFree(d_ref), "f"); ck(cudaFree(d_got), "f");
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0 || !strata::kernels::dense_i8_tc_supported()) {
        std::printf("dense_i8_tc_test: sm_80+ CUDA GPU required (skipped)\n");
        return 77;
    }
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");

    const std::pair<int, const char*> types[] = {
        {8, "Q8_0"}, {10, "Q2_K"}, {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"},
        {14, "Q6_K"}, {18, "IQ3_XXS"}, {20, "IQ4_NL"}, {21, "IQ3_S"}, {23, "IQ4_XS"}
    };
    for (auto [ty, nm] : types) {
        test_decode_type(ty, nm, 2560, 8192, bench, s);
    }
    // Verify Q8_0 cp.async + PDL kernel across Qwen4 shapes & T=1..64 against unaligned q8_smem fallback
    {
        auto test_q8_cpasync = [&](int n_in, int n_out) {
            std::mt19937 rng(7838u + (unsigned) n_in * 7u + (unsigned) n_out);
            std::vector<uint8_t> h_w;
            fill_weights(8, n_in, n_out, h_w, rng);
            std::vector<float> h_x((size_t) 64 * (size_t) n_in);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float& v : h_x) v = nd(rng);
            const size_t xbytes = strata::kernels::native_q8_1_bytes(n_in, 64);
            uint8_t *d_w = nullptr, *d_xq = nullptr, *d_xq_unaligned = nullptr;
            float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
            ck(cudaMalloc(&d_w, h_w.size()), "malloc w");
            ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
            ck(cudaMalloc(&d_xq, xbytes), "malloc xq");
            ck(cudaMalloc(&d_xq_unaligned, xbytes + 4), "malloc xq unaligned");
            ck(cudaMalloc(&d_ref, (size_t) 64 * (size_t) n_out * sizeof(float)), "malloc ref");
            ck(cudaMalloc(&d_got, (size_t) 64 * (size_t) n_out * sizeof(float)), "malloc got");
            ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "H2D w");
            ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");
            for (int t0 = 0; t0 < 64; t0 += 8) {
                strata::kernels::native_quantize_q8_1(
                    d_x + (size_t) t0 * n_in,
                    d_xq + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                    n_in, 8, s);
            }
            ck(cudaMemcpyAsync(d_xq_unaligned + 4, d_xq, xbytes, cudaMemcpyDeviceToDevice, s), "copy unaligned");
            for (int T : {1, 3, 4, 8, 9, 16, 24, 32, 48, 64}) {
                if (!strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq, d_got, n_in, n_out, T, s) ||
                    !strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq_unaligned + 4, d_ref, n_in, n_out, T, s)) {
                    std::fprintf(stderr, "FAIL q8 cpasync launch %dx%d T=%d\n", n_out, n_in, T);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(s), "sync q8 cpasync");
                std::vector<float> h_ref((size_t) T * n_out), h_got((size_t) T * n_out);
                ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ref");
                ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H got");
                // 0-ULP bitwise identity across ALL T=1..64 (including T>32 n_out>=4096 via KW=2,TW=4,NTILES=2!)
                if (std::memcmp(h_ref.data(), h_got.data(), h_ref.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL q8 cpasync 0-ULP bitwise %dx%d T=%d\n", n_out, n_in, T);
                    std::exit(1);
                }
                if (bench && (T == 4 || T == 8 || T == 16 || T == 32 || T == 64)) {
                    cudaEvent_t e0, e1;
                    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
                    constexpr int NITER = 60;
                    for (int i = 0; i < 10; ++i) strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq_unaligned + 4, d_ref, n_in, n_out, T, s);
                    ck(cudaEventRecord(e0, s), "r0");
                    for (int i = 0; i < NITER; ++i) strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq_unaligned + 4, d_ref, n_in, n_out, T, s);
                    ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
                    float ms_old = 0.0f; ck(cudaEventElapsedTime(&ms_old, e0, e1), "el"); ms_old /= NITER;

                    for (int i = 0; i < 10; ++i) strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq, d_got, n_in, n_out, T, s);
                    ck(cudaEventRecord(e0, s), "r0");
                    for (int i = 0; i < NITER; ++i) strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq, d_got, n_in, n_out, T, s);
                    ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
                    float ms_new = 0.0f; ck(cudaEventElapsedTime(&ms_new, e0, e1), "el"); ms_new /= NITER;

                    const double gb = (double) h_w.size() / 1e9;
                    std::printf("  Q8_CPASYNC %5dx%-4d T=%2d: smem=%.3f ms (%.0f GB/s)  cpasync=%.3f ms (%.0f GB/s)  speedup=%.2fx\n",
                                n_out, n_in, T, ms_old, gb / (ms_old * 1e-3), ms_new, gb / (ms_new * 1e-3), ms_old / ms_new);
                    ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
                }
            }
            ck(cudaFree(d_w), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_xq), "f");
            ck(cudaFree(d_xq_unaligned), "f"); ck(cudaFree(d_ref), "f"); ck(cudaFree(d_got), "f");
            std::printf("  Q8_CPASYNC %5dx%-4d T=1..64 parity OK\n", n_out, n_in);
        };
        test_q8_cpasync(2048, 10240);
        test_q8_cpasync(2048, 6144);
        test_q8_cpasync(2048, 2048);
        test_q8_cpasync(4096, 2048);
        test_q8_cpasync(2048, 512);
        test_q8_cpasync(512, 2048);
        test_q8_cpasync(2048, 33);

        // CUDA-Graph + PDL multi-layer chain parity (reuses d_xq/d_y across 16 back-to-back Q8_0 layers & SwiGLU!)
        for (int T : {8, 16, 32, 48, 64}) {
            std::mt19937 rng(99100u + (unsigned) T);
            std::vector<uint8_t> hw_gu, hw_up, hw_dn, hw_qkv;
            fill_weights(8, 2048, 512, hw_gu, rng);
            fill_weights(8, 2048, 512, hw_up, rng);
            fill_weights(8, 512, 2048, hw_dn, rng);
            fill_weights(8, 2048, 6144, hw_qkv, rng);
            std::vector<float> hx((size_t) T * 2048);
            std::normal_distribution<float> nd(0.0f, 0.25f);
            for (float& v : hx) v = nd(rng);

            uint8_t *dw_gu = nullptr, *dw_up = nullptr, *dw_dn = nullptr, *dw_qkv = nullptr;
            uint8_t *dxq = nullptr, *dxq_u = nullptr;
            float *dx = nullptr, *dg = nullptr, *du = nullptr, *dy_ref = nullptr, *dy_got = nullptr, *dqkv = nullptr;
            const size_t xqb = strata::kernels::native_q8_1_bytes(2048, T);
            ck(cudaMalloc(&dw_gu, hw_gu.size()), "m"); ck(cudaMalloc(&dw_up, hw_up.size()), "m");
            ck(cudaMalloc(&dw_dn, hw_dn.size()), "m"); ck(cudaMalloc(&dw_qkv, hw_qkv.size()), "m");
            ck(cudaMalloc(&dxq, xqb), "m"); ck(cudaMalloc(&dxq_u, xqb + 4), "m");
            ck(cudaMalloc(&dx, hx.size() * 4), "m");
            ck(cudaMalloc(&dg, (size_t) T * 512 * 4), "m");
            ck(cudaMalloc(&du, (size_t) T * 512 * 4), "m");
            ck(cudaMalloc(&dy_ref, (size_t) T * 2048 * 4), "m");
            ck(cudaMalloc(&dy_got, (size_t) T * 2048 * 4), "m");
            ck(cudaMalloc(&dqkv, (size_t) T * 6144 * 4), "m");
            ck(cudaMemcpy(dw_gu, hw_gu.data(), hw_gu.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(dw_up, hw_up.data(), hw_up.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(dw_dn, hw_dn.data(), hw_dn.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(dw_qkv, hw_qkv.data(), hw_qkv.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cp");

            auto run_chain = [&](uint8_t* qbuf, float* out_y, bool use_graph) {
                auto rec = [&]() {
                    strata::kernels::native_quantize_q8_1(dx, qbuf, 2048, T, s);
                    for (int rep = 0; rep < 8; ++rep) {
                        strata::kernels::dense_i8_tc_mmvq(8, dw_qkv, qbuf, dqkv, 2048, 6144, T, s);
                        strata::kernels::dense_i8_tc_mmvq(8, dw_gu, qbuf, dg, 2048, 512, T, s);
                        strata::kernels::dense_i8_tc_mmvq(8, dw_up, qbuf, du, 2048, 512, T, s);
                        strata::kernels::native_swiglu_quantize_q8_1(dg, du, qbuf, 512, T, s);
                        strata::kernels::dense_i8_tc_mmvq(8, dw_dn, qbuf, out_y, 512, 2048, T, s);
                        if (rep + 1 < 8) strata::kernels::native_quantize_q8_1(out_y, qbuf, 2048, T, s);
                    }
                };
                if (!use_graph) {
                    rec();
                    ck(cudaStreamSynchronize(s), "sync ref chain");
                } else {
                    const bool prev_pdl = strata::kernels::pdl_scope();
                    strata::kernels::pdl_scope() = true;
                    cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "beg");
                    rec();
                    ck(cudaStreamEndCapture(s, &gr), "end");
                    strata::kernels::pdl_scope() = prev_pdl;
                    ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "inst");
                    for (int r = 0; r < 5; ++r) ck(cudaGraphLaunch(ex, s), "launch");
                    ck(cudaStreamSynchronize(s), "sync graph chain");
                    cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);
                }
            };
            run_chain(dxq_u + 4, dy_ref, false);
            run_chain(dxq, dy_got, true);
            std::vector<float> href((size_t) T * 2048), hgot((size_t) T * 2048);
            ck(cudaMemcpy(href.data(), dy_ref, href.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(hgot.data(), dy_got, hgot.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            if (std::memcmp(href.data(), hgot.data(), href.size() * 4) != 0) {
                std::fprintf(stderr, "FAIL q8 cpasync PDL-graph chain T=%d\n", T);
                std::exit(1);
            }
            cudaFree(dw_gu); cudaFree(dw_up); cudaFree(dw_dn); cudaFree(dw_qkv);
            cudaFree(dxq); cudaFree(dxq_u); cudaFree(dx); cudaFree(dg);
            cudaFree(du); cudaFree(dy_ref); cudaFree(dy_got); cudaFree(dqkv);
        }
        std::printf("  Q8_CPASYNC 8-layer PDL+Graph chain T={8,16,32,48,64} 0-ULP parity OK\n");
    }
    for (auto [ty, nm] : types) {
        test_prefill_type(ty, nm, 2560, 8192, bench ? 2048 : 131, bench, s);
    }
    ck(cudaStreamDestroy(s), "destroy");
    std::printf("dense_i8_tc_test: ok\n");
    return 0;
}
