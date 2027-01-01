// tests/cuda/dense_i8_tc_test.cpp - Parity & throughput test for clean-room MIT INT8 TC dense GEMM (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Validates dense_i8_tc_mmvq (T = 1, 4, 8, 16) against native_mmvq AND dense_i8_tc_prefill (T = 64, 512, 2048)
// against dequant_f16 + FP16 cuBLAS across Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23).
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/emulate.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/core/nv8211.hpp"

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

// Register one weight at a time as in-place. No kernel may launch for this group.
// The bytes stay intact so the subsequent parity test can reuse the same buffers.
template<class Launch>
void check_inplace_rejected(int k, const strata::kernels::DenseI8TcQ8Out* outs, int count, Launch launch) {
    for (int i = 0; i < count; ++i) {
        const auto& out = outs[i];
        strata::kernels::native_q8_0_packed_register(out.weights, out.weights, k, out.n_out);
        const bool ran = launch();
        strata::kernels::native_q8_0_packed_unregister(out.weights);
        if (ran) {
            std::fprintf(stderr, "FAIL fused Q8 accepted in-place output %d of %d\n", i, count);
            std::exit(1);
        }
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

// Independent explicit format dequantization -> FP16 cuBLAS reference (NEVER calls Gemm::native,
// preventing self-comparison once Gemm::native dispatches dense_i8_tc_prefill).
void run_independent_prefill_ref(strata::prefill::Gemm& gemm, int ggml_type, const void* d_w,
                                 const uint16_t* d_x, float* d_y, int64_t T, int64_t N, int64_t K,
                                 int64_t ldy, float beta, cudaStream_t s) {
    if (ggml_type == 10 || ggml_type == 11 || ggml_type == 18 || ggml_type == 21) {
        strata::kernels::iq_dequant_f16(ggml_type, d_w, N * K, gemm.scratch(), s);
    } else {
        strata::kernels::dequant_f16(ggml_type, d_w, 0, N, K, gemm.scratch(), s);
    }
    gemm.f16(d_x, gemm.scratch(), d_y, T, N, K, ldy, beta);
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
        run_independent_prefill_ref(gemm, ggml_type, d_w, d_x, d_ref, T, N, K, N, 0.0f, s);
    };
    run_ref_prefill();
    const auto st = strata::kernels::dense_i8_tc_prefill_ex(d_x, ggml_type, d_w, d_got, T, N, K, N, 0.0f, d_scratch, sc_bytes, s);
    if (st != strata::kernels::DenseI8PrefillStatus::Submitted) {
        std::fprintf(stderr, "dense_i8_tc_prefill_ex returned status=%d for %s\n", (int) st, name);
        std::exit(1);
    }
    ck(cudaStreamSynchronize(s), "sync");

    std::vector<float> h_ref((size_t) T * N), h_got((size_t) T * N);
    ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H r");
    ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H g");

    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const double df = (double) h_got[i] - (double) h_ref[i];
        num += df * df;
        den += (double) h_ref[i] * (double) h_ref[i];
        max_abs = std::max(max_abs, std::fabs(df));
    }
    const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
    if (!std::isfinite(rel_rms) || rel_rms > 0.015 || (den == 0.0 && max_abs > 1e-5)) {
        std::fprintf(stderr, "FAIL prefill %s %dx%d T=%d: rel_rms=%.6f max_abs=%.6e\n", name, N, K, T, rel_rms, max_abs);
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

#if defined(STRATA_Q4_LITE)
// For each peak from 0 to 127 units of 2^-24, cover every signed magnitude
// up to that peak. Each 32-element block has a +/- peak pair and zero sum.
void test_prefill_tiny_q8(cudaStream_t s) {
    constexpr int T = 128, K = 512, blocks = K / 32;
    std::vector<uint16_t> input(T * K);
    for (int peak = 0; peak < T; ++peak) {
        for (int b = 0; b < blocks; ++b) {
            auto* x = input.data() + peak * K + 32 * b;
            for (int j = 0; j < 16; ++j) {
                const int magnitude = j == 0 ? peak : (15 * b + j - 1) % (peak + 1);
                x[2 * j] = uint16_t(magnitude);
                x[2 * j + 1] = uint16_t(0x8000 | magnitude);
            }
        }
    }
    const size_t bytes = strata::kernels::dense_i8_tc_prefill_scratch_bytes(T, K);
    std::vector<uint8_t> result(bytes);
    uint16_t* dx = nullptr;
    void* dq = nullptr;
    ck(cudaMalloc(&dx, input.size() * 2), "tiny FP16");
    ck(cudaMalloc(&dq, bytes), "tiny Q8_1");
    ck(cudaMemcpyAsync(dx, input.data(), input.size() * 2, cudaMemcpyHostToDevice, s), "tiny upload");
    const auto rc = strata::kernels::dense_i8_tc_prefill_quantize_x(dx, T, K, dq, bytes, s);
    if (rc != strata::kernels::DenseI8PrefillStatus::Submitted || bytes != T * blocks * 36u) {
        std::fprintf(stderr, "FAIL tiny Q8_1 quantization or block size\n");
        std::exit(1);
    }
    ck(cudaMemcpyAsync(result.data(), dq, bytes, cudaMemcpyDeviceToHost, s), "tiny download");
    ck(cudaStreamSynchronize(s), "tiny sync");
    cudaFree(dx);
    cudaFree(dq);
    int bad = 0, lost = 0;
    for (int i = 0; i < T * blocks; ++i) {
        const auto* q = result.data() + 36 * i;
        const int scale = q[0] | (q[1] << 8);
        if (i >= blocks && scale == 0) ++lost;
        if (scale != (i >= blocks ? 1 : 0) || q[2] != 0 || (q[3] & 0x7f) != 0) ++bad;
        for (int j = 0; j < 32; ++j) {
            const auto h = input[i * 32 + j];
            const int expected = (h & 0x8000) ? -(h & 0x3ff) : (h & 0x3ff);
            if (int8_t(q[4 + j]) != expected) ++bad;
        }
    }
    std::printf("tiny Q8_1: %d nonzero blocks with zero scale, %d mismatched fields\n", lost, bad);
    if (bad) std::exit(1);
}
#endif

void test_prefill_qwen4_and_edges(bool bench, cudaStream_t s) {
    using strata::kernels::DenseI8PrefillStatus;
    struct Shape { const char* tag; int K; int N; int ggml_type; };
    const Shape shapes[] = {
        {"q4_qkv_q8",   2048, 8192, 8},
        {"q4_gate_q8",  2048, 4096, 8},
        {"q4_out_q8",   4096, 2048, 8},
        {"q4_kv_q8",    2048,  512, 8},
        {"q4_shdn_q8",   512, 2048, 8},
        {"q4_qkv_q4k",  2048, 8192, 12},
        {"q4_gate_q5k", 2048, 4096, 13},
        {"q4_gate_q2k", 2048, 4096, 10},
        {"q4_gate_iq3s",2048, 4096, 21},
        {"q4_kv_iq3",   2048,  512, 18},
        {"q4_kv_iq4nl", 2048,  512, 20},
        {"q4_kv_iq4xs", 2048,  512, 23},
        {"q4_out_q6k",  4096, 2048, 14},
        {"q4_head_q6k", 2048, 32768, 14},
    };
    const int test_Ts[] = {1, 7, 63, 64, 65, 127, 128, 129, 131};
    constexpr float kCanary = -918273.25f;

    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(s, (int64_t) 32768 * 2048, err)) {
        std::fprintf(stderr, "Gemm::init edge failed: %s\n", err.c_str());
        std::exit(1);
    }

    for (const auto& sc : shapes) {
        std::mt19937 rng(42001u + (unsigned) sc.N * 13u + (unsigned) sc.K * 7u + (unsigned) sc.ggml_type);
        std::vector<uint8_t> h_w;
        fill_weights(sc.ggml_type, sc.K, sc.N, h_w, rng);
        const int maxT = bench ? 4096 : 131;
        std::vector<uint16_t> h_x((size_t) maxT * sc.K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (uint16_t& v : h_x) v = __half_as_ushort(__float2half_rn(nd(rng)));

        const int ldy = sc.N + 37;
        const int guard_rows = 2;
        const size_t y_elems = (size_t) (maxT + guard_rows) * (size_t) ldy;
        const size_t sc_bytes = strata::kernels::dense_i8_tc_prefill_scratch_bytes(maxT, sc.K);
        void *d_w = nullptr, *d_sc = nullptr;
        uint16_t* d_x = nullptr;
        float *d_ref = nullptr, *d_got = nullptr, *d_got2 = nullptr;
        ck(cudaMalloc(&d_w, h_w.size()), "ew");
        ck(cudaMalloc(&d_x, h_x.size() * 2u), "ex");
        ck(cudaMalloc(&d_sc, sc_bytes), "esc");
        ck(cudaMalloc(&d_ref, y_elems * sizeof(float)), "eref");
        ck(cudaMalloc(&d_got, y_elems * sizeof(float)), "egot");
        ck(cudaMalloc(&d_got2, y_elems * sizeof(float)), "egot2");
        ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "eH2Dw");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice), "eH2Dx");

        // 1. Undersized scratch must return Unsupported without modifying Y or raising sticky CUDA error.
        {
            const size_t need = strata::kernels::dense_i8_tc_prefill_scratch_bytes(65, sc.K);
            std::vector<float> h_init((size_t) 65 * sc.N, kCanary);
            ck(cudaMemcpy(d_got, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice), "eH2Dcan");
            const auto st_small = strata::kernels::dense_i8_tc_prefill_ex(
                d_x, sc.ggml_type, d_w, d_got, 65, sc.N, sc.K, sc.N, 0.0f, d_sc, need - 1, s);
            if (st_small != DenseI8PrefillStatus::Unsupported || cudaGetLastError() != cudaSuccess) {
                std::fprintf(stderr, "FAIL undersized scratch check on %s (st=%d)\n", sc.tag, (int) st_small);
                std::exit(1);
            }
            const auto st_bad_ldy = strata::kernels::dense_i8_tc_prefill_ex(
                d_x, sc.ggml_type, d_w, d_got, 65, sc.N, sc.K, sc.N - 1, 0.0f, d_sc, need, s);
            if (st_bad_ldy != DenseI8PrefillStatus::Unsupported || cudaGetLastError() != cudaSuccess) {
                std::fprintf(stderr, "FAIL bad ldy check on %s (st=%d)\n", sc.tag, (int) st_bad_ldy);
                std::exit(1);
            }
        }

        // 2. Odd T, tile boundaries, strided ldy with canaries, beta=0 and beta=-0.375, and shared-Q8 reuse parity.
        const std::vector<int> ts_run = (sc.N > 16384) ? std::vector<int>{1, 17, 65} : std::vector<int>(std::begin(test_Ts), std::end(test_Ts));
        for (int T : ts_run) {
            for (float beta : {0.0f, -0.375f}) {
                const size_t total_y = (size_t) (T + guard_rows) * (size_t) ldy;
                std::vector<float> h_init(total_y, kCanary);
                for (int t = 0; t < T; ++t)
                    for (int n = 0; n < sc.N; ++n)
                        h_init[(size_t) t * ldy + n] = (beta == 0.0f) ? kCanary : (0.25f * (float) ((t * 17 + n) % 13 - 6));
                ck(cudaMemcpy(d_ref, h_init.data(), total_y * sizeof(float), cudaMemcpyHostToDevice), "eH2Dr");
                ck(cudaMemcpy(d_got, h_init.data(), total_y * sizeof(float), cudaMemcpyHostToDevice), "eH2Dg");
                ck(cudaMemcpy(d_got2, h_init.data(), total_y * sizeof(float), cudaMemcpyHostToDevice), "eH2Dg2");

                run_independent_prefill_ref(gemm, sc.ggml_type, d_w, d_x, d_ref, T, sc.N, sc.K, ldy, beta, s);
                const auto st1 = strata::kernels::dense_i8_tc_prefill_ex(
                    d_x, sc.ggml_type, d_w, d_got, T, sc.N, sc.K, ldy, beta, d_sc, sc_bytes, s);
                if (st1 != DenseI8PrefillStatus::Submitted) {
                    std::fprintf(stderr, "FAIL %s T=%d beta=%.3f st1=%d\n", sc.tag, T, beta, (int) st1);
                    std::exit(1);
                }
                const auto stq = strata::kernels::dense_i8_tc_prefill_quantize_x(d_x, T, sc.K, d_sc, sc_bytes, s);
                const auto st2 = strata::kernels::dense_i8_tc_prefill_from_q8(d_sc, sc.ggml_type, d_w, d_got2, T, sc.N, sc.K, ldy, beta, s);
                if (stq != DenseI8PrefillStatus::Submitted || st2 != DenseI8PrefillStatus::Submitted) {
                    std::fprintf(stderr, "FAIL %s T=%d split quant+gemm stq=%d st2=%d\n", sc.tag, T, (int) stq, (int) st2);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(s), "esync");

                std::vector<float> hr(total_y), hg(total_y), hg2(total_y);
                ck(cudaMemcpy(hr.data(), d_ref, total_y * sizeof(float), cudaMemcpyDeviceToHost), "eD2Hr");
                ck(cudaMemcpy(hg.data(), d_got, total_y * sizeof(float), cudaMemcpyDeviceToHost), "eD2Hg");
                ck(cudaMemcpy(hg2.data(), d_got2, total_y * sizeof(float), cudaMemcpyDeviceToHost), "eD2Hg2");

                if (std::memcmp(hg.data(), hg2.data(), total_y * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL %s T=%d split Q8_1 reuse not 0-ULP identical\n", sc.tag, T);
                    std::exit(1);
                }
                double num = 0.0, den = 0.0;
                for (int t = 0; t < T; ++t) {
                    for (int n = 0; n < sc.N; ++n) {
                        const size_t idx = (size_t) t * ldy + n;
                        const double df = (double) hg[idx] - (double) hr[idx];
                        num += df * df;
                        den += (double) hr[idx] * (double) hr[idx];
                    }
                    for (int n = sc.N; n < ldy; ++n) {
                        if (hg[(size_t) t * ldy + n] != kCanary) {
                            std::fprintf(stderr, "FAIL %s T=%d row %d pad canary[%d] corrupted\n", sc.tag, T, t, n);
                            std::exit(1);
                        }
                    }
                }
                for (int t = T; t < T + guard_rows; ++t) {
                    for (int n = 0; n < ldy; ++n) {
                        if (hg[(size_t) t * ldy + n] != kCanary) {
                            std::fprintf(stderr, "FAIL %s T=%d trailing guard row %d col %d corrupted\n", sc.tag, T, t, n);
                            std::exit(1);
                        }
                    }
                }
                const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
                if (!std::isfinite(rel_rms) || rel_rms > 0.015) {
                    std::fprintf(stderr, "FAIL %s %dx%d T=%d beta=%.3f rel_rms=%.6f\n", sc.tag, sc.N, sc.K, T, beta, rel_rms);
                    std::exit(1);
                }
            }
        }

        // 3. Zero inputs + large FP16 inputs + padded X (ldx > K) on Q8_0 2048x8192
        if (sc.ggml_type == 8 && sc.K == 2048 && sc.N == 8192) {
            constexpr int Te = 71;
            // Zero X -> absolute error bound
            ck(cudaMemsetAsync(d_x, 0, (size_t) Te * sc.K * 2u, s), "ezx");
            const auto stz = strata::kernels::dense_i8_tc_prefill_ex(
                d_x, sc.ggml_type, d_w, d_got, Te, sc.N, sc.K, sc.N, 0.0f, d_sc, sc_bytes, s);
            ck(cudaStreamSynchronize(s), "ezsync");
            std::vector<float> hz((size_t) Te * sc.N);
            ck(cudaMemcpy(hz.data(), d_got, hz.size() * sizeof(float), cudaMemcpyDeviceToHost), "ezD2H");
            float max_z = 0.0f;
            for (float v : hz) max_z = std::max(max_z, std::fabs(v));
            if (stz != DenseI8PrefillStatus::Submitted || !std::isfinite(max_z) || max_z > 1e-6f) {
                std::fprintf(stderr, "FAIL zero-input abs error max_z=%.6e\n", max_z);
                std::exit(1);
            }
            // Large FP16 values (+/- 500)
            std::vector<uint16_t> h_big((size_t) Te * sc.K);
            for (size_t i = 0; i < h_big.size(); ++i)
                h_big[i] = __half_as_ushort(__float2half_rn(((i * 31u + 7u) & 1u) ? 500.0f : -500.0f));
            ck(cudaMemcpy(d_x, h_big.data(), h_big.size() * 2u, cudaMemcpyHostToDevice), "ebH2D");
            run_independent_prefill_ref(gemm, sc.ggml_type, d_w, d_x, d_ref, Te, sc.N, sc.K, sc.N, 0.0f, s);
            const auto stb = strata::kernels::dense_i8_tc_prefill_ex(
                d_x, sc.ggml_type, d_w, d_got, Te, sc.N, sc.K, sc.N, 0.0f, d_sc, sc_bytes, s);
            ck(cudaStreamSynchronize(s), "ebsync");
            std::vector<float> hbr(hz.size()), hbg(hz.size());
            ck(cudaMemcpy(hbr.data(), d_ref, hbr.size() * sizeof(float), cudaMemcpyDeviceToHost), "ebD2Hr");
            ck(cudaMemcpy(hbg.data(), d_got, hbg.size() * sizeof(float), cudaMemcpyDeviceToHost), "ebD2Hg");
            double bnum = 0.0, bden = 0.0;
            for (size_t i = 0; i < hbr.size(); ++i) {
                if (!std::isfinite(hbg[i])) { std::fprintf(stderr, "FAIL large-input non-finite\n"); std::exit(1); }
                const double df = (double) hbg[i] - (double) hbr[i];
                bnum += df * df; bden += (double) hbr[i] * (double) hbr[i];
            }
            const double brel = bden > 0.0 ? std::sqrt(bnum / bden) : 0.0;
            if (stb != DenseI8PrefillStatus::Submitted || brel > 0.015) {
                std::fprintf(stderr, "FAIL large-input rel_rms=%.6f\n", brel);
                std::exit(1);
            }
            // Padded X (ldx = K + 64) through Gemm::native vs explicit reference
            const int ldx = sc.K + 64;
            std::vector<uint16_t> h_xp((size_t) Te * ldx, __half_as_ushort(__float2half_rn(123.0f)));
            for (int t = 0; t < Te; ++t)
                std::memcpy(h_xp.data() + (size_t) t * ldx, h_x.data() + (size_t) t * sc.K, (size_t) sc.K * 2u);
            uint16_t* d_xp = nullptr;
            ck(cudaMalloc(&d_xp, h_xp.size() * 2u), "exp");
            ck(cudaMemcpy(d_xp, h_xp.data(), h_xp.size() * 2u, cudaMemcpyHostToDevice), "expH2D");
            ck(cudaMemcpy(d_x, h_x.data(), (size_t) Te * sc.K * 2u, cudaMemcpyHostToDevice), "exRestore");
            run_independent_prefill_ref(gemm, sc.ggml_type, d_w, d_x, d_ref, Te, sc.N, sc.K, sc.N, 0.0f, s);
            gemm.native(d_xp, sc.ggml_type, d_w, d_got, Te, sc.N, sc.K, sc.N, 0.0f, ldx);
            ck(cudaStreamSynchronize(s), "expsync");
            ck(cudaMemcpy(hbr.data(), d_ref, hbr.size() * sizeof(float), cudaMemcpyDeviceToHost), "expD2Hr");
            ck(cudaMemcpy(hbg.data(), d_got, hbg.size() * sizeof(float), cudaMemcpyDeviceToHost), "expD2Hg");
            double pnum = 0.0, pden = 0.0;
            for (size_t i = 0; i < hbr.size(); ++i) {
                const double df = (double) hbg[i] - (double) hbr[i];
                pnum += df * df; pden += (double) hbr[i] * (double) hbr[i];
            }
            const double prel = pden > 0.0 ? std::sqrt(pnum / pden) : 0.0;
            if (!std::isfinite(prel) || prel > 0.015) {
                std::fprintf(stderr, "FAIL padded-X Gemm::native rel_rms=%.6f\n", prel);
                std::exit(1);
            }
            ck(cudaFree(d_xp), "fexp");
        }

        if (bench && sc.N <= 8192) {
            for (int T : {512, 4096}) {
                cudaEvent_t e0, e1;
                ck(cudaEventCreate(&e0), "be0"); ck(cudaEventCreate(&e1), "be1");
                constexpr int NITER = 15;
                for (int i = 0; i < 3; ++i)
                    run_independent_prefill_ref(gemm, sc.ggml_type, d_w, d_x, d_ref, T, sc.N, sc.K, sc.N, 0.0f, s);
                ck(cudaEventRecord(e0, s), "br0");
                for (int i = 0; i < NITER; ++i)
                    run_independent_prefill_ref(gemm, sc.ggml_type, d_w, d_x, d_ref, T, sc.N, sc.K, sc.N, 0.0f, s);
                ck(cudaEventRecord(e1, s), "br1"); ck(cudaEventSynchronize(e1), "bs1");
                float ms_ref = 0.0f; ck(cudaEventElapsedTime(&ms_ref, e0, e1), "bel"); ms_ref /= NITER;

                for (int i = 0; i < 3; ++i)
                    strata::kernels::dense_i8_tc_prefill_ex(d_x, sc.ggml_type, d_w, d_got, T, sc.N, sc.K, sc.N, 0.0f, d_sc, sc_bytes, s);
                ck(cudaEventRecord(e0, s), "br0");
                for (int i = 0; i < NITER; ++i)
                    strata::kernels::dense_i8_tc_prefill_ex(d_x, sc.ggml_type, d_w, d_got, T, sc.N, sc.K, sc.N, 0.0f, d_sc, sc_bytes, s);
                ck(cudaEventRecord(e1, s), "br1"); ck(cudaEventSynchronize(e1), "bs1");
                float ms_tc = 0.0f; ck(cudaEventElapsedTime(&ms_tc, e0, e1), "bel"); ms_tc /= NITER;

                strata::kernels::dense_i8_tc_prefill_quantize_x(d_x, T, sc.K, d_sc, sc_bytes, s);
                ck(cudaEventRecord(e0, s), "br0");
                for (int i = 0; i < NITER; ++i)
                    strata::kernels::dense_i8_tc_prefill_from_q8(d_sc, sc.ggml_type, d_w, d_got, T, sc.N, sc.K, sc.N, 0.0f, s);
                ck(cudaEventRecord(e1, s), "br1"); ck(cudaEventSynchronize(e1), "bs1");
                float ms_q8 = 0.0f; ck(cudaEventElapsedTime(&ms_q8, e0, e1), "bel"); ms_q8 /= NITER;

                std::printf("  QWEN4_PF %-12s %5dx%-4d T=%4d: deq+f16=%.3f ms | i8_tc=%.3f ms (%.2fx) | from_q8=%.3f ms (%.2fx)\n",
                            sc.tag, sc.N, sc.K, T, ms_ref, ms_tc, ms_ref / ms_tc, ms_q8, ms_ref / ms_q8);
                ck(cudaEventDestroy(e0), "bd0"); ck(cudaEventDestroy(e1), "bd1");
            }
        }

        ck(cudaFree(d_w), "fw"); ck(cudaFree(d_x), "fx"); ck(cudaFree(d_sc), "fsc");
        ck(cudaFree(d_ref), "fr"); ck(cudaFree(d_got), "fg"); ck(cudaFree(d_got2), "fg2");
    }
    std::printf("  QWEN4_PF shapes, odd T, canaries, beta, zero/large X, padded X, scratch guard & split Q8_1 OK\n");
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0 || !strata::kernels::dense_i8_tc_supported()) {
        std::printf("dense_i8_tc_test: sm_80+ CUDA GPU required (skipped)\n");
        return 77;
    }
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const bool bench_l2act = argc > 1 && std::strcmp(argv[1], "--bench-l2act") == 0;
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");

#if defined(STRATA_Q4_LITE)
    if (argc > 1 && std::strcmp(argv[1], "--tiny-q8") == 0) {
        test_prefill_tiny_q8(s);
        ck(cudaStreamDestroy(s), "destroy");
        return 0;
    }
#endif

    if (argc > 1 && std::strcmp(argv[1], "--exact-cuda") == 0) {
        const bool do_bench = argc > 2 && std::strcmp(argv[2], "--bench") == 0;
        auto check_exact = [&](int ggml_type, const char* tag, int n_in, int n_out, const std::vector<int>& ts) {
            std::mt19937 rng(42001u + (unsigned) ggml_type * 131u + (unsigned) n_in * 7u + (unsigned) n_out);
            std::vector<uint8_t> h_w;
            fill_weights(ggml_type, n_in, n_out, h_w, rng);
            std::vector<float> h_x((size_t) 128 * (size_t) n_in);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float& v : h_x) v = nd(rng);
            const size_t x_row_b = strata::kernels::native_q8_1_bytes(n_in, 1);
            uint8_t *d_w = nullptr, *d_xq = nullptr;
            float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
            ck(cudaMalloc(&d_w, h_w.size()), "ex w");
            ck(cudaMalloc(&d_x, h_x.size() * 4u), "ex x");
            ck(cudaMalloc(&d_xq, 128u * x_row_b), "ex xq");
            ck(cudaMalloc(&d_ref, (size_t) 128 * (size_t) n_out * 4u), "ex ref");
            ck(cudaMalloc(&d_got, (size_t) 128 * (size_t) n_out * 4u), "ex got");
            ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "ex H2D w");
            ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice), "ex H2D x");
            for (int t0 = 0; t0 < 128; t0 += 8) {
                strata::kernels::native_quantize_q8_1(d_x + (size_t) t0 * n_in, d_xq + (size_t) t0 * x_row_b, n_in, 8, s);
            }
            // Reference: T=1 native_mmvq per token (exact scalar DP4A baseline!)
            for (int t = 0; t < 128; ++t) {
                if (ggml_type == 8)
                    strata::kernels::native_q8_0_mmvq(d_w, d_xq + (size_t) t * x_row_b, d_ref + (size_t) t * n_out, n_in, n_out, 1, s);
                else
                    strata::kernels::native_q6_k_mmvq(d_w, d_xq + (size_t) t * x_row_b, d_ref + (size_t) t * n_out, n_in, n_out, 1, s);
            }
            ck(cudaStreamSynchronize(s), "ex ref sync");
            std::vector<float> h_ref((size_t) 128 * (size_t) n_out);
            ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 4u, cudaMemcpyDeviceToHost), "ex D2H ref");

            for (int T : ts) {
                ck(cudaMemsetAsync(d_got, 0xff, (size_t) T * (size_t) n_out * 4u, s), "ex poison");
                if (!strata::kernels::dense_i8_tc_mmvq_exact_cuda(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s)) {
                    std::fprintf(stderr, "FAIL exact_cuda launch %s %dx%d T=%d\n", tag, n_out, n_in, T);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(s), "ex sync");
                std::vector<float> h_got((size_t) T * (size_t) n_out);
                ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * 4u, cudaMemcpyDeviceToHost), "ex D2H got");
                uint32_t max_ulp = 0;
                size_t first_bad = 0;
                for (size_t i = 0; i < h_got.size(); ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &h_ref[i], 4);
                    std::memcpy(&b, &h_got[i], 4);
                    if (a != b) {
                        const int32_t ia = (a & 0x80000000u) ? -(int32_t) (a & 0x7fffffffu) : (int32_t) a;
                        const int32_t ib = (b & 0x80000000u) ? -(int32_t) (b & 0x7fffffffu) : (int32_t) b;
                        const uint32_t u = (uint32_t) std::abs(ia - ib);
                        if (u > max_ulp) { max_ulp = u; first_bad = i; }
                    }
                }
                if (max_ulp != 0) {
                    std::fprintf(stderr, "FAIL EXACT_0ULP %s %dx%d T=%d: max_ulp=%u at idx=%zu (ref=%.8g got=%.8g)\n",
                                 tag, n_out, n_in, T, max_ulp, first_bad, h_ref[first_bad], h_got[first_bad]);
                    std::exit(1);
                }
                if (do_bench && (T == 8 || T == 16 || T == 32 || T == 64 || T == 128)) {
                    cudaEvent_t e0, e1;
                    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
                    constexpr int NI = 20;
                    auto run_dp4a = [&]() {
                        for (int t0 = 0; t0 < T; t0 += 8) {
                            const int nt = std::min(8, T - t0);
                            if (ggml_type == 8)
                                strata::kernels::native_q8_0_mmvq(d_w, d_xq + (size_t) t0 * x_row_b, d_ref + (size_t) t0 * n_out, n_in, n_out, nt, s);
                            else
                                strata::kernels::native_q6_k_mmvq(d_w, d_xq + (size_t) t0 * x_row_b, d_ref + (size_t) t0 * n_out, n_in, n_out, nt, s);
                        }
                    };
                    for (int i = 0; i < 3; ++i) run_dp4a();
                    ck(cudaEventRecord(e0, s), "r0");
                    for (int i = 0; i < NI; ++i) run_dp4a();
                    ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
                    float ms_ref = 0.f; ck(cudaEventElapsedTime(&ms_ref, e0, e1), "el"); ms_ref /= NI;

                    for (int i = 0; i < 3; ++i) strata::kernels::dense_i8_tc_mmvq_exact_cuda(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s);
                    ck(cudaEventRecord(e0, s), "r0");
                    for (int i = 0; i < NI; ++i) strata::kernels::dense_i8_tc_mmvq_exact_cuda(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s);
                    ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
                    float ms_ex = 0.f; ck(cudaEventElapsedTime(&ms_ex, e0, e1), "el"); ms_ex /= NI;

                    const double gb = (double) h_w.size() / 1e9;
                    std::printf("  EXACT_0ULP %-6s %6dx%-4d T=%3d: 0-ULP | dp4a=%.3f ms  exact_tc=%.3f ms (%.0f GB/s)  speedup=%.2fx\n",
                                tag, n_out, n_in, T, ms_ref, ms_ex, gb / (ms_ex * 1e-3), ms_ref / ms_ex);
                    ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
                } else {
                    std::printf("  EXACT_0ULP %-6s %6dx%-4d T=%3d: max_ulp=0 OK\n", tag, n_out, n_in, T);
                }
            }
            ck(cudaFree(d_w), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_xq), "f");
            ck(cudaFree(d_ref), "f"); ck(cudaFree(d_got), "f");
        };
        check_exact(8,  "Q8_0",  512,   2048, {1, 8, 16, 32, 64, 128});
        check_exact(8,  "Q8_0", 2048,   4097, {1, 8, 16, 32, 64, 128});
        check_exact(8,  "Q8_0", 2048,   8192, {1, 8, 16, 32, 64, 128});
        check_exact(8,  "Q8_0", 4096,   2048, {1, 8, 16, 32, 64, 128});
        check_exact(14, "Q6_K", 2048,   4097, {1, 8, 16, 32, 64, 128});
        check_exact(14, "Q6_K", 2048, 248320, {8, 16, 32, 64, 128});
        ck(cudaStreamDestroy(s), "destroy");
        std::printf("dense_i8_tc_test --exact-cuda: ok\n");
        return 0;
    }

    if (argc > 1 && std::strcmp(argv[1], "--inplace-q8") == 0) {
        using namespace strata::kernels;
        constexpr int K = 2048, N = 4096, T = 8;
        if (!native_q8_0_inplace_enabled() || !native_q8_0_inplace_eligible(K, N) || !dense_i8_tc_decode_enabled())
            return 77;
        std::mt19937 rng(529);
        std::vector<uint8_t> blocks;
        fill_weights(8, K, N, blocks, rng);
        std::vector<uint8_t> packed(blocks.size());
        native_q8_0_pack_host(blocks.data(), packed.data(), K, N);
        std::vector<float> x(T * K), ref(T * N), got(T * N);
        for (float& v : x) v = (int(rng() % 251) - 125) / 128.f;
        void *dw = nullptr, *dxq = nullptr;
        float *dx = nullptr, *dy = nullptr;
        ck(cudaMalloc(&dw, packed.size()), "weights");
        ck(cudaMalloc(&dx, x.size() * sizeof(float)), "inputs");
        ck(cudaMalloc(&dxq, native_q8_1_bytes(K, T)), "quantized inputs");
        ck(cudaMalloc(&dy, got.size() * sizeof(float)), "output");
        ck(cudaMemcpy(dw, packed.data(), packed.size(), cudaMemcpyHostToDevice), "packed H2D");
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "input H2D");
        native_q8_0_packed_register(dw, dw, K, N);
        native_quantize_q8_1(dx, dxq, K, T, s);
        // With the GGUF blocks gone, dispatch must select the same reader as direct packed MMVQ.
        native_q8_0_mmvq(dw, dxq, dy, K, N, T, s);
        ck(cudaMemcpyAsync(ref.data(), dy, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "ref D2H");
        ck(cudaMemsetAsync(dy, 0xff, got.size() * sizeof(float), s), "poison output");
        native_mmvq(8, dw, dxq, dy, K, N, T, s);
        ck(cudaMemcpyAsync(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "got D2H");
        ck(cudaStreamSynchronize(s), "sync");
        native_q8_0_packed_unregister(dw);
        ck(cudaFree(dw), "weights"); ck(cudaFree(dx), "inputs");
        ck(cudaFree(dxq), "quantized inputs"); ck(cudaFree(dy), "output");
        ck(cudaStreamDestroy(s), "stream");
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(ref[i]) || ref[i] != got[i]) {
                std::fprintf(stderr, "in-place Q8[%zu]: expected %g, got %g\n", i, ref[i], got[i]);
                return 1;
            }
        }
        std::printf("in-place Q8: %zu packed outputs matched\n", got.size());
        return 0;
    }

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
            const size_t xbytes = 64u * strata::kernels::native_q8_1_bytes(n_in, 1);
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
        test_q8_cpasync(2048, 8192);
        test_q8_cpasync(2048, 6144);
        test_q8_cpasync(2048, 4097);
        test_q8_cpasync(2048, 4096);
        test_q8_cpasync(2048, 2048);
        test_q8_cpasync(4096, 2048);
        test_q8_cpasync(2048, 512);
        test_q8_cpasync(512, 2048);
        test_q8_cpasync(2048, 33);

#if STRATA_VERIFY_MAX_T > 8
        // Verify 0-ULP bitwise exactness + CUDA-Graph/PDL determinism of dense_i8_tc_q8_multi_mmvq (2-out & 3-out, sm_80+)
        {
            int m_dev = 0, m_mj = 0, m_mn = 0;
            const bool m_sm80 = cudaGetDevice(&m_dev) == cudaSuccess &&
                                cudaDeviceGetAttribute(&m_mj, cudaDevAttrComputeCapabilityMajor, m_dev) == cudaSuccess &&
                                cudaDeviceGetAttribute(&m_mn, cudaDevAttrComputeCapabilityMinor, m_dev) == cudaSuccess &&
                                strata::cc_of(m_mj, m_mn) >= 80;
            const char* e_cp = std::getenv("STRATA_DENSE_I8_TC_CPASYNC");
            const char* e_sm = std::getenv("STRATA_Q8_SMEM");
            const char* e_l2 = std::getenv("STRATA_DENSE_I8_TC_L2ACT");
            const char* e_mt = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
            const bool env_off = !strata::kernels::dense_i8_tc_decode_enabled() ||
                                 (e_cp != nullptr && e_cp[0] != '\0' && std::atoi(e_cp) <= 0) ||
                                 (e_sm != nullptr && e_sm[0] == '0') ||
                                 (e_l2 != nullptr && ((e_l2[0] == '1' && !e_l2[1]) || std::strcmp(e_l2, "auto") == 0)) ||
                                 (e_mt != nullptr && e_mt[0] != '\0' && std::atoi(e_mt) > 17);
            bool run_multi = m_sm80 && !env_off;
            if (!run_multi) {
                std::printf("  Q8_MULTI skipped (sm80=%d env_off=%d)\n", (int) m_sm80, (int) env_off);
            } else {
                // Probe 1 minimal call so a non-sm_80 fatbin (e.g. 75-real on sm_86+) skips cleanly without exit(1).
                void *pw0 = nullptr, *pw1 = nullptr, *pxq = nullptr;
                float *py0 = nullptr, *py1 = nullptr;
                ck(cudaMalloc(&pw0, 256u * (256u / 32u) * 34u), "mpw0");
                ck(cudaMalloc(&pw1, 256u * (256u / 32u) * 34u), "mpw1");
                ck(cudaMalloc(&pxq, 32u * strata::kernels::native_q8_1_bytes(256, 1)), "mpxq");
                ck(cudaMalloc(&py0, 32u * 256u * 4u), "mpy0");
                ck(cudaMalloc(&py1, 32u * 256u * 4u), "mpy1");
                ck(cudaMemsetAsync(pw0, 0, 256u * (256u / 32u) * 34u, s), "mzpw0");
                ck(cudaMemsetAsync(pw1, 0, 256u * (256u / 32u) * 34u, s), "mzpw1");
                ck(cudaMemsetAsync(pxq, 0, 32u * strata::kernels::native_q8_1_bytes(256, 1), s), "mzpxq");
                run_multi = strata::kernels::dense_i8_tc_q8_multi_mmvq(8, pxq, 256, 32, pw0, py0, 256, pw1, py1, 256, nullptr, nullptr, 0, s);
                const char* fuse = std::getenv("STRATA_DENSE_I8_TC_FUSE");
                if (fuse && fuse[0] == '0' && run_multi) {
                    std::fprintf(stderr, "FAIL FUSE=0 accepted wide Q8 fusion\n"); std::exit(1);
                }
                ck(cudaStreamSynchronize(s), "mpsync");
                cudaFree(pw0); cudaFree(pw1); cudaFree(pxq); cudaFree(py0); cudaFree(py1);
                if (!run_multi) {
                    std::printf("  Q8_MULTI skipped (fusion disabled or no sm_80+ cp.async binary in fatbin)\n");
                }
            }
            if (run_multi) {
            auto test_q8_multi = [&](const char* tag, int n_in, int n0, int n1, int n2, const std::vector<int>& ts) {
                std::mt19937 rng(8709u + (unsigned) n0 * 3u + (unsigned) n1 * 7u + (unsigned) n2 * 11u);
                std::vector<uint8_t> hw0, hw1, hw2;
                fill_weights(8, n_in, n0, hw0, rng);
                fill_weights(8, n_in, n1, hw1, rng);
                if (n2 > 0) fill_weights(8, n_in, n2, hw2, rng);
                std::vector<float> hx((size_t) 64 * (size_t) n_in);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (float& v : hx) v = nd(rng);
                const size_t xbytes = 64u * strata::kernels::native_q8_1_bytes(n_in, 1);
                uint8_t *dw0 = nullptr, *dw1 = nullptr, *dw2 = nullptr, *dxq = nullptr;
                float *dx = nullptr, *dr0 = nullptr, *dr1 = nullptr, *dr2 = nullptr;
                float *dg0 = nullptr, *dg1 = nullptr, *dg2 = nullptr, *dgr0 = nullptr, *dgr1 = nullptr, *dgr2 = nullptr;
                ck(cudaMalloc(&dw0, hw0.size()), "mw0"); ck(cudaMalloc(&dw1, hw1.size()), "mw1");
                if (n2 > 0) ck(cudaMalloc(&dw2, hw2.size()), "mw2");
                ck(cudaMalloc(&dx, hx.size() * 4), "mx"); ck(cudaMalloc(&dxq, xbytes), "mxq");
                ck(cudaMalloc(&dr0, (size_t) 64 * n0 * 4), "mr0"); ck(cudaMalloc(&dg0, (size_t) 64 * n0 * 4), "mg0"); ck(cudaMalloc(&dgr0, (size_t) 64 * n0 * 4), "mgr0");
                ck(cudaMalloc(&dr1, (size_t) 64 * n1 * 4), "mr1"); ck(cudaMalloc(&dg1, (size_t) 64 * n1 * 4), "mg1"); ck(cudaMalloc(&dgr1, (size_t) 64 * n1 * 4), "mgr1");
                if (n2 > 0) {
                    ck(cudaMalloc(&dr2, (size_t) 64 * n2 * 4), "mr2"); ck(cudaMalloc(&dg2, (size_t) 64 * n2 * 4), "mg2"); ck(cudaMalloc(&dgr2, (size_t) 64 * n2 * 4), "mgr2");
                }
                ck(cudaMemcpy(dw0, hw0.data(), hw0.size(), cudaMemcpyHostToDevice), "cpw0");
                ck(cudaMemcpy(dw1, hw1.data(), hw1.size(), cudaMemcpyHostToDevice), "cpw1");
                if (n2 > 0) ck(cudaMemcpy(dw2, hw2.data(), hw2.size(), cudaMemcpyHostToDevice), "cpw2");
                ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cpx");
                for (int t0 = 0; t0 < 64; t0 += 8)
                    strata::kernels::native_quantize_q8_1(
                        dx + (size_t) t0 * n_in, dxq + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1), n_in, 8, s);

                if (n0 >= 2048 && n1 >= 2048 && (!n2 || n2 >= 2048)) {
                    const strata::kernels::DenseI8TcQ8Out outs[] = {{dw0, dg0, n0}, {dw1, dg1, n1}, {dw2, dg2, n2}};
                    check_inplace_rejected(n_in, outs, n2 ? 3 : 2, [&] {
                        return strata::kernels::dense_i8_tc_q8_multi_mmvq(
                            8, dxq, n_in, 32, dw0, dg0, n0, dw1, dg1, n1, dw2, dg2, n2, s);
                    });
                }

                // Verify invalid args cleanly return false
                if (strata::kernels::dense_i8_tc_q8_multi_mmvq(12, dxq, n_in, 64, dw0, dg0, n0, dw1, dg1, n1, nullptr, nullptr, 0, s) ||
                    strata::kernels::dense_i8_tc_q8_multi_mmvq(8, dxq, n_in, 16, dw0, dg0, n0, dw1, dg1, n1, nullptr, nullptr, 0, s) ||
                    strata::kernels::dense_i8_tc_q8_multi_mmvq(8, dxq, n_in, 65, dw0, dg0, n0, dw1, dg1, n1, nullptr, nullptr, 0, s) ||
                    strata::kernels::dense_i8_tc_q8_multi_mmvq(8, dxq, n_in, 64, dw0 + 4, dg0, n0, dw1, dg1, n1, nullptr, nullptr, 0, s)) {
                    std::fprintf(stderr, "FAIL q8_multi guard accepted invalid args (%s)\n", tag); std::exit(1);
                }

                for (int T : ts) {
                    if (!strata::kernels::dense_i8_tc_mmvq(8, dw0, dxq, dr0, n_in, n0, T, s) ||
                        !strata::kernels::dense_i8_tc_mmvq(8, dw1, dxq, dr1, n_in, n1, T, s) ||
                        (n2 > 0 && !strata::kernels::dense_i8_tc_mmvq(8, dw2, dxq, dr2, n_in, n2, T, s))) {
                        std::fprintf(stderr, "FAIL q8_multi ref %s T=%d\n", tag, T); std::exit(1);
                    }
                    if (!strata::kernels::dense_i8_tc_q8_multi_mmvq(8, dxq, n_in, T, dw0, dg0, n0, dw1, dg1, n1, dw2, dg2, n2, s)) {
                        std::fprintf(stderr, "FAIL q8_multi launch %s T=%d\n", tag, T); std::exit(1);
                    }
                    ck(cudaStreamSynchronize(s), "msync");

                    // CUDA Graph + PDL determinism check
                    const bool prev_pdl = strata::kernels::pdl_scope();
                    strata::kernels::pdl_scope() = true;
                    cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "mbeg");
                    strata::kernels::dense_i8_tc_q8_multi_mmvq(8, dxq, n_in, T, dw0, dgr0, n0, dw1, dgr1, n1, dw2, dgr2, n2, s);
                    ck(cudaStreamEndCapture(s, &gr), "mend");
                    strata::kernels::pdl_scope() = prev_pdl;
                    ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "minst");
                    for (int r = 0; r < 3; ++r) ck(cudaGraphLaunch(ex, s), "mlaunch");
                    ck(cudaStreamSynchronize(s), "mgsync");
                    ck(cudaGraphExecDestroy(ex), "mdex"); ck(cudaGraphDestroy(gr), "mdgr");

                    auto chk = [&](const char* part, const float* d_ref, const float* d_got, const float* d_gr, int nrows) {
                        std::vector<float> hr((size_t) T * nrows), hg((size_t) T * nrows), hgr((size_t) T * nrows);
                        ck(cudaMemcpy(hr.data(), d_ref, hr.size() * 4, cudaMemcpyDeviceToHost), "cphr");
                        ck(cudaMemcpy(hg.data(), d_got, hg.size() * 4, cudaMemcpyDeviceToHost), "cphg");
                        ck(cudaMemcpy(hgr.data(), d_gr, hgr.size() * 4, cudaMemcpyDeviceToHost), "cphgr");
                        if (std::memcmp(hr.data(), hg.data(), hr.size() * 4) != 0 ||
                            std::memcmp(hr.data(), hgr.data(), hr.size() * 4) != 0) {
                            std::fprintf(stderr, "FAIL q8_multi 0-ULP %s/%s T=%d\n", tag, part, T); std::exit(1);
                        }
                    };
                    chk("y0", dr0, dg0, dgr0, n0);
                    chk("y1", dr1, dg1, dgr1, n1);
                    if (n2 > 0) chk("y2", dr2, dg2, dgr2, n2);
                }
                cudaFree(dw0); cudaFree(dw1); if (dw2) cudaFree(dw2);
                cudaFree(dx); cudaFree(dxq);
                cudaFree(dr0); cudaFree(dg0); cudaFree(dgr0);
                cudaFree(dr1); cudaFree(dg1); cudaFree(dgr1);
                if (dr2) { cudaFree(dr2); cudaFree(dg2); cudaFree(dgr2); }
                std::printf("  Q8_MULTI %-14s (%d+%d+%d) 0-ULP & graph/PDL OK\n", tag, n0, n1, n2);
            };
            test_q8_multi("gdn_pair",     2048, 8192, 4096,    0, {17, 24, 32, 33, 48, 64});
            test_q8_multi("odd_pair",     2048, 4097, 4129,    0, {24, 32, 48, 64});
            test_q8_multi("qsa_t32",      2048, 8192,  512,  512, {17, 24, 32});
            test_q8_multi("triple_large", 2048, 4096, 4096, 4096, {32, 48, 64});
            // Verify non-0-ULP QSA 3-out (n_out < 4096 at T=48,64): blocked when !nv8211_current(), accurate + graph-deterministic when enabled.
            {
                const int n_in = 2048, n0 = 8192, n1 = 512, n2 = 512;
                std::mt19937 rng(87099u);
                std::vector<uint8_t> hw0, hw1, hw2;
                fill_weights(8, n_in, n0, hw0, rng);
                fill_weights(8, n_in, n1, hw1, rng);
                fill_weights(8, n_in, n2, hw2, rng);
                std::vector<float> hx((size_t) 64 * (size_t) n_in);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (float& v : hx) v = nd(rng);
                const size_t xbytes = 64u * strata::kernels::native_q8_1_bytes(n_in, 1);
                uint8_t *dw0 = nullptr, *dw1 = nullptr, *dw2 = nullptr, *dxq = nullptr;
                float *dx = nullptr, *dr0 = nullptr, *dr1 = nullptr, *dr2 = nullptr;
                float *dg0 = nullptr, *dg1 = nullptr, *dg2 = nullptr, *dgr0 = nullptr, *dgr1 = nullptr, *dgr2 = nullptr;
                ck(cudaMalloc(&dw0, hw0.size()), "qmw0"); ck(cudaMalloc(&dw1, hw1.size()), "qmw1"); ck(cudaMalloc(&dw2, hw2.size()), "qmw2");
                ck(cudaMalloc(&dx, hx.size() * 4), "qmx"); ck(cudaMalloc(&dxq, xbytes), "qmxq");
                ck(cudaMalloc(&dr0, (size_t) 64 * n0 * 4), "qmr0"); ck(cudaMalloc(&dg0, (size_t) 64 * n0 * 4), "qmg0"); ck(cudaMalloc(&dgr0, (size_t) 64 * n0 * 4), "qmgr0");
                ck(cudaMalloc(&dr1, (size_t) 64 * n1 * 4), "qmr1"); ck(cudaMalloc(&dg1, (size_t) 64 * n1 * 4), "qmg1"); ck(cudaMalloc(&dgr1, (size_t) 64 * n1 * 4), "qmgr1");
                ck(cudaMalloc(&dr2, (size_t) 64 * n2 * 4), "qmr2"); ck(cudaMalloc(&dg2, (size_t) 64 * n2 * 4), "qmg2"); ck(cudaMalloc(&dgr2, (size_t) 64 * n2 * 4), "qmgr2");
                ck(cudaMemcpy(dw0, hw0.data(), hw0.size(), cudaMemcpyHostToDevice), "qcpw0");
                ck(cudaMemcpy(dw1, hw1.data(), hw1.size(), cudaMemcpyHostToDevice), "qcpw1");
                ck(cudaMemcpy(dw2, hw2.data(), hw2.size(), cudaMemcpyHostToDevice), "qcpw2");
                ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "qcpx");
                for (int t0 = 0; t0 < 64; t0 += 8)
                    strata::kernels::native_quantize_q8_1(
                        dx + (size_t) t0 * n_in, dxq + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1), n_in, 8, s);
                const bool nv_on = strata::nv8211_current();
                for (int T : {48, 64}) {
                    const bool ran = strata::kernels::dense_i8_tc_q8_multi_mmvq(8, dxq, n_in, T, dw0, dg0, n0, dw1, dg1, n1, dw2, dg2, n2, s);
                    if (!nv_on) {
                        if (ran) { std::fprintf(stderr, "FAIL qsa_t64 ran without nv8211 at T=%d\n", T); std::exit(1); }
                        continue;
                    }
                    if (!ran ||
                        !strata::kernels::dense_i8_tc_mmvq(8, dw0, dxq, dr0, n_in, n0, T, s) ||
                        !strata::kernels::dense_i8_tc_mmvq(8, dw1, dxq, dr1, n_in, n1, T, s) ||
                        !strata::kernels::dense_i8_tc_mmvq(8, dw2, dxq, dr2, n_in, n2, T, s)) {
                        std::fprintf(stderr, "FAIL qsa_t64 launch/ref T=%d\n", T); std::exit(1);
                    }
                    ck(cudaStreamSynchronize(s), "qmsync");
                    const bool prev_pdl = strata::kernels::pdl_scope();
                    strata::kernels::pdl_scope() = true;
                    cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "qmbeg");
                    strata::kernels::dense_i8_tc_q8_multi_mmvq(8, dxq, n_in, T, dw0, dgr0, n0, dw1, dgr1, n1, dw2, dgr2, n2, s);
                    ck(cudaStreamEndCapture(s, &gr), "qmend");
                    strata::kernels::pdl_scope() = prev_pdl;
                    ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "qminst");
                    for (int r = 0; r < 3; ++r) ck(cudaGraphLaunch(ex, s), "qmlaunch");
                    ck(cudaStreamSynchronize(s), "qmgsync");
                    ck(cudaGraphExecDestroy(ex), "qmdex"); ck(cudaGraphDestroy(gr), "qmdgr");
                    auto chk_qsa = [&](const char* part, const float* d_ref, const float* d_got, const float* d_gr, int nrows, bool exact) {
                        std::vector<float> hr((size_t) T * nrows), hg((size_t) T * nrows), hgr((size_t) T * nrows);
                        ck(cudaMemcpy(hr.data(), d_ref, hr.size() * 4, cudaMemcpyDeviceToHost), "qcphr");
                        ck(cudaMemcpy(hg.data(), d_got, hg.size() * 4, cudaMemcpyDeviceToHost), "qcphg");
                        ck(cudaMemcpy(hgr.data(), d_gr, hgr.size() * 4, cudaMemcpyDeviceToHost), "qcphgr");
                        if (std::memcmp(hg.data(), hgr.data(), hg.size() * 4) != 0) {
                            std::fprintf(stderr, "FAIL qsa_t64 graph determinism %s T=%d\n", part, T); std::exit(1);
                        }
                        if (exact) {
                            if (std::memcmp(hr.data(), hg.data(), hr.size() * 4) != 0) {
                                std::fprintf(stderr, "FAIL qsa_t64 0-ULP %s T=%d\n", part, T); std::exit(1);
                            }
                        } else {
                            float ma = 0.0f;
                            for (size_t i = 0; i < hr.size(); ++i) ma = std::max(ma, std::fabs(hr[i] - hg[i]));
                            if (!std::isfinite(ma) || ma > 1e-4f) {
                                std::fprintf(stderr, "FAIL qsa_t64 tol %s T=%d max_abs=%.3e\n", part, T, ma); std::exit(1);
                            }
                        }
                    };
                    chk_qsa("y0", dr0, dg0, dgr0, n0, true);
                    chk_qsa("y1", dr1, dg1, dgr1, n1, false);
                    chk_qsa("y2", dr2, dg2, dgr2, n2, false);
                }
                cudaFree(dw0); cudaFree(dw1); cudaFree(dw2); cudaFree(dx); cudaFree(dxq);
                cudaFree(dr0); cudaFree(dg0); cudaFree(dgr0);
                cudaFree(dr1); cudaFree(dg1); cudaFree(dgr1);
                cudaFree(dr2); cudaFree(dg2); cudaFree(dgr2);
                std::printf("  Q8_MULTI qsa_t64        (8192+512+512) nv8211=%d OK\n", (int) nv_on);
            }
            }
        }
#endif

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
            const size_t xqb = (size_t) T * strata::kernels::native_q8_1_bytes(2048, 1);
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
                auto q8_chunked = [&](const float* src, uint8_t* dst, int n_in) {
                    const size_t row_b = strata::kernels::native_q8_1_bytes(n_in, 1);
                    for (int t0 = 0; t0 < T; t0 += 8)
                        strata::kernels::native_quantize_q8_1(src + (size_t) t0 * n_in, dst + (size_t) t0 * row_b, n_in, std::min(8, T - t0), s);
                };
                auto swiglu_q8_chunked = [&](const float* g, const float* u, uint8_t* dst, int n_in) {
                    const size_t row_b = strata::kernels::native_q8_1_bytes(n_in, 1);
                    for (int t0 = 0; t0 < T; t0 += 8)
                        strata::kernels::native_swiglu_quantize_q8_1(g + (size_t) t0 * n_in, u + (size_t) t0 * n_in, dst + (size_t) t0 * row_b, n_in, std::min(8, T - t0), s);
                };
                auto rec = [&]() {
                    q8_chunked(dx, qbuf, 2048);
                    for (int rep = 0; rep < 8; ++rep) {
                        strata::kernels::dense_i8_tc_mmvq(8, dw_qkv, qbuf, dqkv, 2048, 6144, T, s);
                        strata::kernels::dense_i8_tc_mmvq(8, dw_gu, qbuf, dg, 2048, 512, T, s);
                        strata::kernels::dense_i8_tc_mmvq(8, dw_up, qbuf, du, 2048, 512, T, s);
                        swiglu_q8_chunked(dg, du, qbuf, 512);
                        strata::kernels::dense_i8_tc_mmvq(8, dw_dn, qbuf, out_y, 512, 2048, T, s);
                        if (rep + 1 < 8) q8_chunked(out_y, qbuf, 2048);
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
    // Shared-input Q8 parity and fallback checks, including registry-eligible shapes at K=1536.
    if (!bench_l2act && strata::kernels::dense_i8_tc_supported()) {
        std::mt19937 rng(86841u);
        std::normal_distribution<float> nd(0.0f, 0.25f);
        const int ks[] = {512, 2048, 2560, 1536};
        const int ts[] = {1, 5, 8};
        const int nouts_2[] = {2048, 1024};
        const int nouts_3[] = {2048, 512, 512};
        int bitwise_checks = 0;
        for (int n_in : ks) {
            std::vector<float> hx((size_t) 8 * (size_t) n_in);
            for (float& v : hx) v = nd(rng);
            const size_t xqb = strata::kernels::native_q8_1_bytes(n_in, 8);
            float* dx = nullptr;
            uint8_t* dxq = nullptr;
            ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "multi malloc x");
            ck(cudaMalloc(&dxq, xqb + 16), "multi malloc xq");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "multi h2d x");
            strata::kernels::native_quantize_q8_1(dx, dxq, n_in, 8, s);
            ck(cudaStreamSynchronize(s), "multi quant sync");

            for (int n_outs : {2, 3}) {
                const int registry_shape[] = {2048, 2048, 2048};
                const int* nouts = n_in == 1536 ? registry_shape : (n_outs == 2 ? nouts_2 : nouts_3);
                uint8_t* dw[3] = {};
                float* dy_ref[3] = {};
                float* dy_got[3] = {};
                for (int o = 0; o < n_outs; ++o) {
                    std::vector<uint8_t> hw;
                    fill_weights(8, n_in, nouts[o], hw, rng);
                    ck(cudaMalloc(&dw[o], hw.size() + 16), "multi malloc w");
                    ck(cudaMemcpy(dw[o], hw.data(), hw.size(), cudaMemcpyHostToDevice), "multi h2d w");
                    ck(cudaMalloc(&dy_ref[o], (size_t) 8 * (size_t) nouts[o] * sizeof(float)), "multi malloc ref");
                    ck(cudaMalloc(&dy_got[o], (size_t) 8 * (size_t) nouts[o] * sizeof(float)), "multi malloc got");
                }
                strata::kernels::DenseI8TcQ8Out outs[3] = {};
                for (int o = 0; o < n_outs; ++o) outs[o] = {dw[o], dy_got[o], nouts[o]};

                if (n_in == 1536) {
                    check_inplace_rejected(n_in, outs, n_outs, [&] {
                        return strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, n_in, 8, outs, n_outs, s);
                    });
                }
                const char* fuse = std::getenv("STRATA_DENSE_I8_TC_FUSE");
                const char* k512 = std::getenv("STRATA_DENSE_I8_TC_K512");
                for (int T : ts) {
                    if ((fuse && fuse[0] == '0') || (k512 && k512[0] == '0')) {
                        if (strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, n_in, T, outs, n_outs, s)) {
                            std::fprintf(stderr, "FAIL FUSE=0 or K512=0 accepted small Q8 fusion\n"); std::exit(1);
                        }
                        continue;
                    }
                    for (int o = 0; o < n_outs; ++o) {
                        if (!strata::kernels::dense_i8_tc_mmvq(8, dw[o], dxq, dy_ref[o], n_in, nouts[o], T, s)) {
                            std::fprintf(stderr, "FAIL multi ref launch K=%d T=%d o=%d\n", n_in, T, o);
                            std::exit(1);
                        }
                    }
                    if (!strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, n_in, T, outs, n_outs, s)) {
                        std::fprintf(stderr, "FAIL dense_i8_tc_q8_multi_mmvq launch K=%d T=%d n_outs=%d\n", n_in, T, n_outs);
                        std::exit(1);
                    }
                    ck(cudaStreamSynchronize(s), "multi sync");
                    for (int o = 0; o < n_outs; ++o) {
                        const size_t n = (size_t) T * (size_t) nouts[o];
                        std::vector<float> href(n), hgot(n);
                        ck(cudaMemcpy(href.data(), dy_ref[o], n * sizeof(float), cudaMemcpyDeviceToHost), "multi d2h ref");
                        ck(cudaMemcpy(hgot.data(), dy_got[o], n * sizeof(float), cudaMemcpyDeviceToHost), "multi d2h got");
                        if (std::memcmp(href.data(), hgot.data(), n * sizeof(float)) != 0) {
                            std::fprintf(stderr, "FAIL dense_i8_tc_q8_multi_mmvq 0-ULP bitwise K=%d T=%d n_outs=%d o=%d\n",
                                         n_in, T, n_outs, o);
                            std::exit(1);
                        }
                        ++bitwise_checks;
                    }
                }

                // Fallback guard checks (run once on K=2048, n_outs=2)
                if (n_in == 2048 && n_outs == 2) {
                    strata::kernels::DenseI8TcQ8Out bad_nout[2] = {{dw[0], dy_got[0], 24}, {dw[1], dy_got[1], nouts[1]}};
                    strata::kernels::DenseI8TcQ8Out bad_align[2] = {{dw[0] + 4, dy_got[0], nouts[0]}, {dw[1], dy_got[1], nouts[1]}};
                    strata::kernels::DenseI8TcQ8Out four_outs[4] = {outs[0], outs[1], outs[0], outs[1]};
                    if (strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, n_in, 1, outs, 1, s) ||
                        strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, n_in, 1, four_outs, 4, s) ||
                        strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, n_in, 9, outs, 2, s) ||
                        strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, 256, 1, outs, 2, s) ||
                        strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, n_in, 1, bad_nout, 2, s) ||
                        strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq + 4, n_in, 1, outs, 2, s) ||
                        strata::kernels::dense_i8_tc_q8_multi_mmvq(dxq, n_in, 1, bad_align, 2, s)) {
                        std::fprintf(stderr, "FAIL dense_i8_tc_q8_multi_mmvq fallback guard accepted invalid input\n");
                        std::exit(1);
                    }
                }
                for (int o = 0; o < n_outs; ++o) { cudaFree(dw[o]); cudaFree(dy_ref[o]); cudaFree(dy_got[o]); }
            }
            cudaFree(dx); cudaFree(dxq);
        }
        std::printf("  Q8_MULTI_MMVQ K={512,2048,2560,1536} T={1,5,8} n_outs={2,3} (%d bitwise + fallback checks) OK\n",
                    bitwise_checks);
    }
    // Q6_K cp.async edge, +2B weight alignment, +2B xq fallback, beta/ldy prefill, CUDA Graph, and real-shape tests (sm_80+).
    {
        int q6_dev = 0, q6_mj = 0, q6_mn = 0;
        const bool q6_sm80 = cudaGetDevice(&q6_dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&q6_mj, cudaDevAttrComputeCapabilityMajor, q6_dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&q6_mn, cudaDevAttrComputeCapabilityMinor, q6_dev) == cudaSuccess &&
                             strata::cc_of(q6_mj, q6_mn) >= 80;
        if (q6_sm80) {
        std::mt19937 rng(14140u);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        struct EdgeCase { int n_in; int n_out; int T; int w_off; int xq_off; };
        const EdgeCase edges[] = {
            {256, 1, 1, 0, 0},
            {256, 1, 1, 2, 0},       // head addr < w_lo AND tail addr+16 > w_hi on single superblock!
            {256, 15, 7, 2, 0},
            {256, 17, 8, 2, 0},
            {512, 63, 16, 2, 0},
            {512, 65, 24, 2, 0},
            {2560, 129, 32, 2, 0},
            {2560, 257, 48, 2, 0},
            {2560, 257, 64, 0, 4},   // 4B-aligned (non-16B) xq path
            {2560, 4111, 64, 2, 4},   // bm64 BM=64 BN=64 partial tail + unaligned +2B weight + 4B xq!
            {2560, 4097, 47, 2, 4},   // bm64 N%16==1 warp-uniform tail + partial T=47 + +2B weight + 4B xq!
            {2560, 16385, 29, 2, 4},  // wide<4,1> N%16==1 warp-uniform tail + partial T=29 + +2B weight + 4B xq!
        };
        for (const auto& ec : edges) {
            std::vector<uint8_t> hw;
            fill_weights(14, ec.n_in, ec.n_out, hw, rng);
            std::vector<float> hx((size_t) ec.T * (size_t) ec.n_in);
            for (float& v : hx) v = nd(rng);
            uint8_t *dw_ref = nullptr, *dw_raw = nullptr, *dxq_raw = nullptr;
            float *dx = nullptr, *dy_ref = nullptr, *dy_got = nullptr;
            const size_t xqb = (size_t) ec.T * strata::kernels::native_q8_1_bytes(ec.n_in, 1);
            ck(cudaMalloc(&dw_ref, hw.size()), "m wr");
            ck(cudaMalloc(&dw_raw, hw.size() + 16), "m w");
            ck(cudaMalloc(&dxq_raw, xqb + 16), "m xq");
            ck(cudaMalloc(&dx, hx.size() * 4), "m x");
            ck(cudaMalloc(&dy_ref, (size_t) ec.T * (size_t) ec.n_out * 4), "m ref");
            ck(cudaMalloc(&dy_got, (size_t) ec.T * (size_t) ec.n_out * 4), "m got");
            ck(cudaMemcpy(dw_ref, hw.data(), hw.size(), cudaMemcpyHostToDevice), "cp wr");
            ck(cudaMemset(dw_raw, 0xA5, hw.size() + 16), "ms w");
            ck(cudaMemcpy(dw_raw + ec.w_off, hw.data(), hw.size(), cudaMemcpyHostToDevice), "cp w");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cp x");
            for (int t0 = 0; t0 < ec.T; t0 += 8) {
                const int nt = std::min(8, ec.T - t0);
                strata::kernels::native_quantize_q8_1(
                    dx + (size_t) t0 * ec.n_in,
                    dxq_raw + ec.xq_off + (size_t) t0 * strata::kernels::native_q8_1_bytes(ec.n_in, 1),
                    ec.n_in, nt, s);
            }
            for (int t0 = 0; t0 < ec.T; t0 += 4) {
                const int nt = std::min(4, ec.T - t0);
                run_ref_mmvq(14, dw_ref,
                             dxq_raw + ec.xq_off + (size_t) t0 * strata::kernels::native_q8_1_bytes(ec.n_in, 1),
                             dy_ref + (size_t) t0 * ec.n_out, ec.n_in, ec.n_out, nt, s);
            }
            if (!strata::kernels::dense_i8_tc_mmvq(14, dw_raw + ec.w_off, dxq_raw + ec.xq_off,
                                                   dy_got, ec.n_in, ec.n_out, ec.T, s)) {
                std::fprintf(stderr, "FAIL Q6_K edge %dx%d T=%d w_off=%d xq_off=%d returned false\n",
                             ec.n_out, ec.n_in, ec.T, ec.w_off, ec.xq_off);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(s), "sync q6k edge");
            std::vector<float> href((size_t) ec.T * ec.n_out), hgot((size_t) ec.T * ec.n_out);
            ck(cudaMemcpy(href.data(), dy_ref, href.size() * 4, cudaMemcpyDeviceToHost), "d2h r");
            ck(cudaMemcpy(hgot.data(), dy_got, hgot.size() * 4, cudaMemcpyDeviceToHost), "d2h g");
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < href.size(); ++i) {
                const double df = (double) hgot[i] - (double) href[i];
                num += df * df;
                den += (double) href[i] * (double) href[i];
            }
            const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
            if (!std::isfinite(rel_rms) || rel_rms > 1e-4) {
                std::fprintf(stderr, "FAIL Q6_K edge %dx%d T=%d w_off=%d xq_off=%d rel_rms=%.6e\n",
                             ec.n_out, ec.n_in, ec.T, ec.w_off, ec.xq_off, rel_rms);
                std::exit(1);
            }
            cudaFree(dw_ref); cudaFree(dw_raw); cudaFree(dxq_raw); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_got);
        }

        // Prefill non-zero beta=0.75 + padded ldy=N+37 + CUDA Graph 5x determinism check.
        {
            const int K = 2560, N = 4111, ldy = N + 37, T = 131;
            std::vector<uint8_t> hw;
            fill_weights(14, K, N, hw, rng);
            std::vector<uint16_t> hx((size_t) T * K);
            for (uint16_t& h : hx) h = __half_as_ushort(__float2half_rn(nd(rng)));
            std::vector<float> hy0((size_t) T * ldy);
            for (float& v : hy0) v = nd(rng);
            uint8_t* dw = nullptr; uint16_t* dx = nullptr; float *dy_a = nullptr, *dy_b = nullptr;
            void* dsc = nullptr;
            const size_t scb = strata::kernels::dense_i8_tc_prefill_scratch_bytes(T, K);
            ck(cudaMalloc(&dw, hw.size()), "m"); ck(cudaMalloc(&dx, hx.size() * 2), "m");
            ck(cudaMalloc(&dy_a, hy0.size() * 4), "m"); ck(cudaMalloc(&dy_b, hy0.size() * 4), "m");
            ck(cudaMalloc(&dsc, scb), "m");
            ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(dy_a, hy0.data(), hy0.size() * 4, cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(dy_b, hy0.data(), hy0.size() * 4, cudaMemcpyHostToDevice), "cp");
            // Reference: beta=0 then host combine 0.75 * hy0 + y_zero
            if (!strata::kernels::dense_i8_tc_prefill(dx, 14, dw, dy_a, T, N, K, ldy, 0.0f, dsc, scb, s) ||
                !strata::kernels::dense_i8_tc_prefill(dx, 14, dw, dy_b, T, N, K, ldy, 0.75f, dsc, scb, s)) {
                std::fprintf(stderr, "FAIL Q6_K prefill beta/ldy returned false\n");
                std::exit(1);
            }
            ck(cudaStreamSynchronize(s), "sync pf beta");
            std::vector<float> ha(hy0.size()), hb(hy0.size());
            ck(cudaMemcpy(ha.data(), dy_a, ha.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            ck(cudaMemcpy(hb.data(), dy_b, hb.size() * 4, cudaMemcpyDeviceToHost), "d2h");
            double max_err = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < ldy; ++r) {
                    const size_t idx = (size_t) t * ldy + r;
                    const float expv = (r < N) ? std::fma(0.75f, hy0[idx], ha[idx]) : hy0[idx];
                    max_err = std::max(max_err, std::fabs((double) hb[idx] - (double) expv));
                }
            }
            if (!std::isfinite(max_err) || max_err > 1e-4) {
                std::fprintf(stderr, "FAIL Q6_K prefill beta/ldy max_err=%.6e\n", max_err);
                std::exit(1);
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy_a); cudaFree(dy_b); cudaFree(dsc);
        }

        // Real Qwen3-Next Q6_K shapes (parity + CUDA Graph 5x determinism + optional --bench).
        struct ShapeCase { const char* tag; int n_in; int n_out; };
        const ShapeCase shapes[] = {
            {"attn_qkv",    2560, 10240},
            {"attn_gate",   2560, 6144},
            {"attn_output", 6144, 2560},
            {"lm_head",     2560, bench ? 248320 : 33024},
        };
        for (const auto& sc : shapes) {
            std::vector<uint8_t> hw;
            fill_weights(14, sc.n_in, sc.n_out, hw, rng);
            std::vector<float> hx((size_t) 64 * (size_t) sc.n_in);
            for (float& v : hx) v = nd(rng);
            uint8_t *dw = nullptr, *dxq = nullptr;
            float *dx = nullptr, *dy0 = nullptr, *dy1 = nullptr;
            const size_t xqb = 64u * strata::kernels::native_q8_1_bytes(sc.n_in, 1);
            ck(cudaMalloc(&dw, hw.size()), "m");
            ck(cudaMalloc(&dxq, xqb), "m");
            ck(cudaMalloc(&dx, hx.size() * 4), "m");
            ck(cudaMalloc(&dy0, (size_t) 64 * (size_t) sc.n_out * 4), "m");
            ck(cudaMalloc(&dy1, (size_t) 64 * (size_t) sc.n_out * 4), "m");
            ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "cp");
            ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cp");
            for (int t0 = 0; t0 < 64; t0 += 8) {
                strata::kernels::native_quantize_q8_1(
                    dx + (size_t) t0 * sc.n_in,
                    dxq + (size_t) t0 * strata::kernels::native_q8_1_bytes(sc.n_in, 1),
                    sc.n_in, 8, s);
            }
            for (int T : {8, 16, 32, 64}) {
                // Eager run vs 5x CUDA Graph replay -> 0-ULP bitwise determinism!
                if (!strata::kernels::dense_i8_tc_mmvq(14, dw, dxq, dy0, sc.n_in, sc.n_out, T, s)) {
                    std::fprintf(stderr, "FAIL Q6_K %s T=%d returned false\n", sc.tag, T);
                    std::exit(1);
                }
                ck(cudaStreamSynchronize(s), "sync eager");
                cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "beg");
                strata::kernels::dense_i8_tc_mmvq(14, dw, dxq, dy1, sc.n_in, sc.n_out, T, s);
                ck(cudaStreamEndCapture(s, &gr), "end");
                ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "inst");
                for (int r = 0; r < 5; ++r) ck(cudaGraphLaunch(ex, s), "launch");
                ck(cudaStreamSynchronize(s), "sync graph");
                cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);

                std::vector<float> h0((size_t) T * sc.n_out), h1((size_t) T * sc.n_out);
                ck(cudaMemcpy(h0.data(), dy0, h0.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                ck(cudaMemcpy(h1.data(), dy1, h1.size() * 4, cudaMemcpyDeviceToHost), "d2h");
                if (std::memcmp(h0.data(), h1.data(), h0.size() * 4) != 0) {
                    std::fprintf(stderr, "FAIL Q6_K %s T=%d graph determinism mismatch\n", sc.tag, T);
                    std::exit(1);
                }
                // Check against reference on first 4 tokens for fast verification (all T on small shapes).
                const int nchk = (sc.n_out > 16384) ? 4 : T;
                for (int t0 = 0; t0 < nchk; t0 += 4) {
                    const int nt = std::min(4, nchk - t0);
                    run_ref_mmvq(14, dw,
                                 dxq + (size_t) t0 * strata::kernels::native_q8_1_bytes(sc.n_in, 1),
                                 dy1 + (size_t) t0 * sc.n_out, sc.n_in, sc.n_out, nt, s);
                }
                ck(cudaStreamSynchronize(s), "sync ref");
                std::vector<float> href((size_t) nchk * sc.n_out);
                ck(cudaMemcpy(href.data(), dy1, href.size() * 4, cudaMemcpyDeviceToHost), "d2h ref");
                double num = 0.0, den = 0.0;
                for (size_t i = 0; i < href.size(); ++i) {
                    const double df = (double) h0[i] - (double) href[i];
                    num += df * df; den += (double) href[i] * (double) href[i];
                }
                const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
                if (!std::isfinite(rel_rms) || rel_rms > 1e-4) {
                    std::fprintf(stderr, "FAIL Q6_K %s %dx%d T=%d rel_rms=%.6e\n",
                                 sc.tag, sc.n_out, sc.n_in, T, rel_rms);
                    std::exit(1);
                }
                if (bench) {
                    cudaEvent_t e0, e1;
                    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
                    for (int i = 0; i < 5; ++i) strata::kernels::dense_i8_tc_mmvq(14, dw, dxq, dy0, sc.n_in, sc.n_out, T, s);
                    ck(cudaEventRecord(e0, s), "r0");
                    constexpr int NITER = 30;
                    for (int i = 0; i < NITER; ++i) strata::kernels::dense_i8_tc_mmvq(14, dw, dxq, dy0, sc.n_in, sc.n_out, T, s);
                    ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
                    float ms = 0.0f; ck(cudaEventElapsedTime(&ms, e0, e1), "el"); ms /= NITER;
                    const double gb_s = (double) hw.size() / (ms * 1e6);
                    std::printf("  Q6K_SHAPE %-11s %6dx%-4d T=%2d: rel_rms=%.2e | %.3f ms (%.0f GB/s)\n",
                                sc.tag, sc.n_out, sc.n_in, T, rel_rms, ms, gb_s);
                    cudaEventDestroy(e0); cudaEventDestroy(e1);
                }
            }
            cudaFree(dw); cudaFree(dxq); cudaFree(dx); cudaFree(dy0); cudaFree(dy1);
        }
        std::printf("  Q6K_CPASYNC edges (+2B weight, +4B xq), beta/ldy prefill, 5x graph det & shapes OK\n");
        }
    }
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 32)
    // Verify opt-in STRATA_DENSE_I8_TC_L2ACT=1/auto on Qwen4 Q8_0 shapes at T=33,48,64.
    {
        int dev = 0, mj = 0, mn = 0;
        const bool dev_ok = cudaGetDevice(&dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (dev_ok && strata::cc_of(mj, mn) >= 80) {
            auto set_l2act = [](const char* val) {
#ifdef _WIN32
                _putenv_s("STRATA_DENSE_I8_TC_L2ACT", val ? val : "");
#else
                if (val && *val) setenv("STRATA_DENSE_I8_TC_L2ACT", val, 1);
                else unsetenv("STRATA_DENSE_I8_TC_L2ACT");
#endif
            };
            const char* prev_env = std::getenv("STRATA_DENSE_I8_TC_L2ACT");
            const std::string saved_env = prev_env ? prev_env : "";
            struct EnvRestore {
                decltype(set_l2act)& fn; const std::string& val;
                ~EnvRestore() { fn(val.empty() ? nullptr : val.c_str()); }
            } restore{set_l2act, saved_env};
            struct L2Shape { const char* tag; int n_in; int n_out; };
            const L2Shape l2_shapes[] = {
                {"out_proj", 4096, 2048}, {"qkv_gdn", 2048, 8192}, {"qsa_q", 2048, 4096},
            };
            for (const auto& sc : l2_shapes) {
                std::mt19937 rng(9120u + (unsigned) sc.n_in * 3u + (unsigned) sc.n_out);
                std::vector<uint8_t> h_w;
                fill_weights(8, sc.n_in, sc.n_out, h_w, rng);
                std::vector<float> h_x((size_t) 64 * (size_t) sc.n_in);
                std::normal_distribution<float> nd(0.0f, 1.0f);
                for (float& v : h_x) v = nd(rng);
                const size_t xbytes = 64u * strata::kernels::native_q8_1_bytes(sc.n_in, 1);
                uint8_t *d_w = nullptr, *d_xq = nullptr;
                float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr, *d_gr = nullptr;
                ck(cudaMalloc(&d_w, h_w.size()), "l2act w");
                ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "l2act x");
                ck(cudaMalloc(&d_xq, xbytes), "l2act xq");
                ck(cudaMalloc(&d_ref, (size_t) 64 * (size_t) sc.n_out * sizeof(float)), "l2act ref");
                ck(cudaMalloc(&d_got, (size_t) 64 * (size_t) sc.n_out * sizeof(float)), "l2act got");
                ck(cudaMalloc(&d_gr, (size_t) 64 * (size_t) sc.n_out * sizeof(float)), "l2act gr");
                ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "l2act H2D w");
                ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "l2act H2D x");
                for (int t0 = 0; t0 < 64; t0 += 8)
                    strata::kernels::native_quantize_q8_1(
                        d_x + (size_t) t0 * sc.n_in,
                        d_xq + (size_t) t0 * strata::kernels::native_q8_1_bytes(sc.n_in, 1), sc.n_in, 8, s);
                for (int T : {33, 48, 64}) {
                    set_l2act("0");
                    if (!strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq, d_ref, sc.n_in, sc.n_out, T, s)) {
                        std::fprintf(stderr, "FAIL l2act=0 launch %s T=%d\n", sc.tag, T); std::exit(1);
                    }
                    set_l2act("1");
                    if (!strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq, d_got, sc.n_in, sc.n_out, T, s)) {
                        std::fprintf(stderr, "FAIL l2act=1 launch %s T=%d\n", sc.tag, T); std::exit(1);
                    }
                    ck(cudaStreamSynchronize(s), "l2act sync");
                    cudaGraph_t gr = nullptr; cudaGraphExec_t ex = nullptr;
                    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "l2act beg");
                    strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq, d_gr, sc.n_in, sc.n_out, T, s);
                    ck(cudaStreamEndCapture(s, &gr), "l2act end");
                    ck(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0), "l2act inst");
                    for (int r = 0; r < 5; ++r) ck(cudaGraphLaunch(ex, s), "l2act launch");
                    ck(cudaStreamSynchronize(s), "l2act gr sync");
                    std::vector<float> h_ref((size_t) T * sc.n_out), h_got((size_t) T * sc.n_out), h_gr((size_t) T * sc.n_out);
                    ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost), "l2act d2h ref");
                    ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * 4, cudaMemcpyDeviceToHost), "l2act d2h got");
                    ck(cudaMemcpy(h_gr.data(), d_gr, h_gr.size() * 4, cudaMemcpyDeviceToHost), "l2act d2h gr");
                    if (std::memcmp(h_got.data(), h_gr.data(), h_got.size() * 4) != 0) {
                        std::fprintf(stderr, "FAIL l2act %s T=%d graph determinism mismatch\n", sc.tag, T); std::exit(1);
                    }
                    double num = 0.0, den = 0.0;
                    for (size_t i = 0; i < h_ref.size(); ++i) {
                        const double df = (double) h_got[i] - (double) h_ref[i];
                        num += df * df; den += (double) h_ref[i] * (double) h_ref[i];
                    }
                    const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
                    if (!std::isfinite(rel) || rel > 1e-5) {
                        std::fprintf(stderr, "FAIL l2act %s T=%d rel_rms=%.3e\n", sc.tag, T, rel); std::exit(1);
                    }
                    if ((bench || bench_l2act) && (T == 48 || T == 64)) {
                        cudaGraph_t gr0 = nullptr; cudaGraphExec_t ex0 = nullptr;
                        set_l2act("0");
                        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "l2act0 beg");
                        strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq, d_ref, sc.n_in, sc.n_out, T, s);
                        ck(cudaStreamEndCapture(s, &gr0), "l2act0 end");
                        ck(cudaGraphInstantiate(&ex0, gr0, nullptr, nullptr, 0), "l2act0 inst");
                        cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
                        constexpr int NITER = 60;
                        for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(ex0, s), "w0");
                        ck(cudaEventRecord(e0, s), "r0");
                        for (int i = 0; i < NITER; ++i) ck(cudaGraphLaunch(ex0, s), "b0");
                        ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
                        float ms0 = 0.0f; ck(cudaEventElapsedTime(&ms0, e0, e1), "el0"); ms0 /= NITER;
                        for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(ex, s), "w1");
                        ck(cudaEventRecord(e0, s), "r0");
                        for (int i = 0; i < NITER; ++i) ck(cudaGraphLaunch(ex, s), "b1");
                        ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
                        float ms1 = 0.0f; ck(cudaEventElapsedTime(&ms1, e0, e1), "el1"); ms1 /= NITER;
                        std::printf("  Q8_L2ACT %-8s %5dx%-4d T=%2d: rel=%.2e | cpasync=%.3f ms  l2act=%.3f ms  speedup=%.2fx\n",
                                    sc.tag, sc.n_out, sc.n_in, T, rel, ms0, ms1, ms0 / ms1);
                        cudaEventDestroy(e0); cudaEventDestroy(e1);
                        cudaGraphExecDestroy(ex0); cudaGraphDestroy(gr0);
                    }
                    cudaGraphExecDestroy(ex); cudaGraphDestroy(gr);
                }
                set_l2act("auto");
                if (!strata::kernels::dense_i8_tc_mmvq(8, d_w, d_xq, d_got, sc.n_in, sc.n_out, 64, s)) {
                    std::fprintf(stderr, "FAIL l2act=auto launch %s\n", sc.tag); std::exit(1);
                }
                ck(cudaStreamSynchronize(s), "l2act auto sync");
                cudaFree(d_w); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_ref); cudaFree(d_got); cudaFree(d_gr);
            }
            std::printf("  Q8_L2ACT (STRATA_DENSE_I8_TC_L2ACT=1/auto) T=33,48,64 parity & graph det OK\n");
        }
    }
#endif
    if (!bench_l2act) {
        for (auto [ty, nm] : types) {
            test_prefill_type(ty, nm, 2560, 8192, bench ? 2048 : 131, bench, s);
        }
#if defined(STRATA_Q4_LITE)
        test_prefill_tiny_q8(s);
#endif
        test_prefill_qwen4_and_edges(bench, s);
    }
    ck(cudaStreamDestroy(s), "destroy");
    std::printf("dense_i8_tc_test: ok\n");
    return 0;
}
