// src/kernels/gdn_chunk_parity.cpp - v100/gdn-chunk: the chunked GDN prompt recurrence vs the token recurrence
// and a host reference (GPU, synthetic, no model).
//
// The chunked path (src/prefill/gdn_chunk.cu) computes the SAME recurrence in a different summation order:
// a 64-token chunk becomes one triangular solve and a batch of matmuls instead of 64 sequential rank-1 steps.
// That is FP32-level, NOT bit-exact - the precedent is qsa_prompt_attn.hpp.  So this test does not ask for
// equality; it measures the error of both GPU paths against a double-precision transcription of the same
// recurrence (`ref/gdn.py`'s, as re-pinned by gdn_parity) and asserts bounds:
//
//   1. the recurrence vs the host reference: the FP32 floor of the old path,
//   2. the chunked path vs the host reference: the number that matters for the model,
//   3. chunked vs recurrence directly: the observable switch STRATA_GDN_CHUNK flips.
//
// Both GPU paths go through the REAL dispatch (`gdn_recurrence`), A/B'd with the env switch, so the tail
// (< 64 tokens) and the output norm are part of what is compared - the recurrence kernels' raw FP32 output for
// the kernel comparisons (0.1.38's gdn_out_norm_kernel leaves it in place and writes only the FP16 copy), and
// the norm's FP16 output once against the host reference's normalized values.
#include "strata/prefill/gdn_chunk.hpp"
#include "strata/prefill/kernels.hpp"

#include "strata/core/geometry.hpp"
#include "../backends/cuda/schedule_scope.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)   // MSVC has no setenv / unsetenv
#define setenv(k, v, o) _putenv_s((k), (v))
#define unsetenv(k) _putenv_s((k), "")
#endif

namespace {

// the kernels take their shape from the COMPILED geometry (as gdn_chunk.cu does, via the same constants) -
// the test allocates and indexes with those numbers too, so it runs on any -DSTRATA_GEOMETRY build
// (flash_next: the V100 numbers this test was written with; q4_lite: 32 v-heads, C = 8192; ...).  The old
// hardcoded S=128/HK=16/HV=48/C=10240 made every GPU path disagree with the host reference by the same
// large margin on a differently-shaped build - the failure mode is "all GPU rows identical, ref rows off",
// which is how a shape mismatch announces itself here.
constexpr int S = (int) strata::core::kCompiledGeometry.ssm_state_size,
              HK = (int) strata::core::kCompiledGeometry.ssm_k_heads,
              HV = (int) strata::core::kCompiledGeometry.ssm_v_heads,
              C = (int) strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int CH = 64;   // the chunked path's chunk length, as gdn_chunk.cu

// #8467: the kkt kernel's two tile layouts, as a host mirror of gdn_chunk.cu's arithmetic.  The padded
// layout spreads shared banks with a +1-column row pad; the no-pad layout (HIP's, now also the
// small-opt-in devices') spreads them by XOR-ing the low 5 column bits with the row instead.  What makes
// the swizzle safe is that it is a PERMUTATION inside each row: the kkt dot loops walk i over a row's S
// columns for a fixed (t, s) pair, so any per-row bijection re-pairs nothing - this check pins it.
template <bool NOPAD>
int kkt_index(int row, int col) {
    const int sp = NOPAD ? S : (S + 1);
    return row * sp + (NOPAD ? (col ^ (row & 31)) : col);
}

template <bool NOPAD>
bool kkt_layout_is_row_bijection() {
    const int sp = NOPAD ? S : (S + 1);
    std::vector<char> seen((size_t) CH * sp, 0);
    for (int row = 0; row < CH; ++row) {
        for (int col = 0; col < S; ++col) {
            const int idx = kkt_index<NOPAD>(row, col);
            if (idx < row * sp || idx >= row * sp + S) return false;   // lands inside the row's S slots
            if (seen[idx]) return false;                               // ...and hits each slot once
            seen[idx] = 1;
        }
    }
    return true;
}

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// the FP16 store's value back as FP32, for the one normalized-output comparison
float half_to_float(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}

// deterministic LCG - the same inputs on every machine and every run
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    float uni() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (float) ((s >> 40) * (1.0 / 16777216.0));
    }
};

/// The GDN chunk as a double-precision transcription of the recurrence in strata/kernels/gdn.hpp: the state
/// (S, h_v, S) f32 layout, decay BEFORE the rank-1 update, modulo head pairing.  `yraw_out` is the raw output
/// the recurrence kernels leave for gdn_out_norm_kernel; `y_out` is the norm's value, formed exactly as
/// gdn_out_norm_kernel forms it (sqrt(S) in the oc scale, +eps on the SCALED squared norm).
void ref_full(const std::vector<float>& st0, const std::vector<float>& h, const std::vector<float>& gate,
              const std::vector<float>& beta, const std::vector<float>& z, const std::vector<float>& gamma,
              float eps, int64_t T, std::vector<float>& yraw_out, std::vector<float>& y_out,
              std::vector<float>& st_out) {
    std::vector<double> st((size_t) S * HV * S);
    for (size_t i = 0; i < st.size(); ++i) st[i] = (double) st0[i];
    y_out.assign((size_t) T * HV * S, 0.0f);
    yraw_out.assign((size_t) T * HV * S, 0.0f);
    std::vector<double> o(S);
    for (int64_t t = 0; t < T; ++t) {
        for (int hh = 0; hh < HV; ++hh) {
            const int qh = hh % HK;
            const double dec = std::exp((double) gate[(size_t) t * HV + hh]);
            const double b = (double) beta[(size_t) t * HV + hh];
            for (int j = 0; j < S; ++j) {
                double sk = 0.0;
                for (int i = 0; i < S; ++i) sk += st[((size_t) i * HV + hh) * S + j] * (double) h[(size_t) t * C + HK * S + qh * S + i];
                const double d = ((double) h[(size_t) t * C + 2 * HK * S + hh * S + j] - dec * sk) * b;
                for (int i = 0; i < S; ++i) {
                    double& w = st[((size_t) i * HV + hh) * S + j];
                    w = dec * w + (double) h[(size_t) t * C + HK * S + qh * S + i] * d;
                }
                double dot = 0.0;
                for (int i = 0; i < S; ++i) dot += st[((size_t) i * HV + hh) * S + j] * (double) h[(size_t) t * C + qh * S + i];
                o[j] = dot / std::sqrt((double) S);  // the oc scale of gdn_rec_cols_kernel
            }
            double ss = 0.0;
            for (int j = 0; j < S; ++j) ss += o[j] * o[j];
            const double rs = 1.0 / std::sqrt(ss / (double) S + (double) eps);
            for (int j = 0; j < S; ++j) {
                yraw_out[((size_t) t * HV + hh) * S + j] = (float) o[j];
                const double sig = 1.0 / (1.0 + std::exp(-(double) z[(size_t) t * HV * S + hh * S + j]));
                y_out[((size_t) t * HV + hh) * S + j] = (float) (o[j] * rs * (double) gamma[j] * sig);
            }
        }
    }
    st_out.resize(st.size());
    for (size_t i = 0; i < st.size(); ++i) st_out[i] = (float) st[i];
}

struct Err {
    float abs_ = 0, rel_ = 0;
    void see(float a, float b) {
        const float d = std::fabs(a - b);
        const float m = std::fabs(b);
        // a NaN or inf anywhere is a hard error: an unordered comparison would otherwise leave the max at 0
        if (!std::isfinite(a) || !std::isfinite(b)) {
            abs_ = rel_ = std::numeric_limits<float>::infinity();
            return;
        }
        if (d > abs_) abs_ = d;
        const float r = d / (m + 1e-4f);
        if (r > rel_) rel_ = r;
    }
};

int failures = 0;

void expect(const char* what, const Err& e, float bound_abs, float bound_rel) {
    const bool ok = e.rel_ <= bound_rel && e.abs_ <= bound_abs;
    std::printf("  %-38s max abs %.3e  max rel %.3e  (bounds abs %.1e rel %.1e) %s\n", what, e.abs_, e.rel_,
                bound_abs, bound_rel, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

void run_case(int64_t T, uint64_t seed) {
    std::printf("T = %lld%s\n", (long long) T, (T % 64) ? "  (tail: T % 64 != 0)" : "");
    Rng rng(seed);
    std::vector<float> h((size_t) T * C), gate((size_t) T * HV), beta((size_t) T * HV), z((size_t) T * HV * S),
        gamma(S), st0((size_t) S * HV * S);
    for (int64_t t = 0; t < T; ++t) {
        for (int qh = 0; qh < HK; ++qh) {  // q and k: L2-normalised rows, as gdn_conv leaves them
            for (int part = 0; part < 2; ++part) {
                double ss = 0;
                float row[S];
                for (int i = 0; i < S; ++i) {
                    row[i] = rng.uni() - 0.5f;
                    ss += (double) row[i] * row[i];
                }
                const float nrm = (float) (1.0 / std::sqrt(ss + 1e-5));
                for (int i = 0; i < S; ++i) h[(size_t) t * C + (part ? HK * S : 0) + qh * S + i] = row[i] * nrm;
            }
        }
        for (int hh = 0; hh < HV; ++hh) {
            for (int j = 0; j < S; ++j)  // v: O(1) rows
                h[(size_t) t * C + 2 * HK * S + hh * S + j] = rng.uni() - 0.5f;
            gate[(size_t) t * HV + hh] = -0.02f - 0.3f * rng.uni();
            beta[(size_t) t * HV + hh] = 1.0f / (1.0f + std::exp(-(4.0f * rng.uni() - 2.0f)));
            for (int j = 0; j < S; ++j) z[((size_t) t * HV + hh) * S + j] = 2.0f * rng.uni() - 1.0f;
        }
    }
    for (int j = 0; j < S; ++j) gamma[j] = 0.5f + 2.0f * rng.uni();
    for (size_t i = 0; i < st0.size(); ++i) st0[i] = 0.1f * (rng.uni() - 0.5f);
    const float eps = 1e-5f;

    std::vector<float> y_ref, yraw_ref, st_ref;
    ref_full(st0, h, gate, beta, z, gamma, eps, T, yraw_ref, y_ref, st_ref);

    float *d_st = nullptr, *d_h = nullptr, *d_g = nullptr, *d_b = nullptr, *d_z = nullptr, *d_ga = nullptr,
          *d_y = nullptr, *d_st0 = nullptr;
    uint16_t* d_y16 = nullptr;
    check(cudaMalloc(&d_st, st0.size() * 4), "malloc");
    check(cudaMalloc(&d_st0, st0.size() * 4), "malloc");
    check(cudaMalloc(&d_h, h.size() * 4), "malloc");
    check(cudaMalloc(&d_g, gate.size() * 4), "malloc");
    check(cudaMalloc(&d_b, beta.size() * 4), "malloc");
    check(cudaMalloc(&d_z, z.size() * 4), "malloc");
    check(cudaMalloc(&d_ga, gamma.size() * 4), "malloc");
    check(cudaMalloc(&d_y, y_ref.size() * 4), "malloc");
    check(cudaMalloc(&d_y16, y_ref.size() * 2), "malloc");
    check(cudaMemcpy(d_st0, st0.data(), st0.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(d_h, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(d_g, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(d_b, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(d_z, z.data(), z.size() * 4, cudaMemcpyHostToDevice), "H2D");
    check(cudaMemcpy(d_ga, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice), "H2D");

    std::vector<float> y_gpu(y_ref.size()), st_gpu(st0.size());
    std::vector<float> y_rec(y_ref.size()), st_rec(st0.size()), y_warp(y_ref.size()), st_warp(st0.size()),
        y_fast(y_ref.size()), st_fast(st0.size()), y_fma(y_ref.size()), st_fma(st0.size());
    auto run = [&](const char* chunk, const char* warp, std::vector<float>& y, std::vector<float>& st,
                   std::vector<float>* y16f = nullptr) {
        setenv("STRATA_GDN_CHUNK", chunk, 1);
        setenv("STRATA_GDN_REC_WARP", warp, 1);
        check(cudaMemcpy(d_st, d_st0, st0.size() * 4, cudaMemcpyDeviceToDevice), "D2D");
        strata::prefill::gdn_recurrence(d_st, d_h, d_g, d_b, d_z, d_ga, eps, d_y, d_y16, T, nullptr);
        check(cudaDeviceSynchronize(), "sync");
        check(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost), "D2H");
        check(cudaMemcpy(st.data(), d_st, st.size() * 4, cudaMemcpyDeviceToHost), "D2H");
        if (y16f != nullptr) {
            std::vector<uint16_t> h16(y.size());
            check(cudaMemcpy(h16.data(), d_y16, h16.size() * 2, cudaMemcpyDeviceToHost), "D2H");
            y16f->resize(y.size());
            for (size_t i = 0; i < y.size(); ++i) (*y16f)[i] = half_to_float(h16[i]);
        }
    };
    std::vector<float> y16_rec;
    run("0", "0", y_rec, st_rec, &y16_rec);  // the old pipelined recurrence (+ the norm's FP16 output)
    run("0", "1", y_warp, st_warp);  // the sync-free warp recurrence - must be BIT-EXACT vs the above
    run("0", "2", y_fast, st_fast);  // the chain-split recurrence (the V100 default)
    run("1", "0", y_gpu, st_gpu);    // the chunked path's wmma variant
    run("2", "0", y_fma, st_fma);    // the chunked path's FP32 FMA variant

    size_t bits = 0;
    for (size_t i = 0; i < y_ref.size(); ++i)
        if (std::memcmp(&y_rec[i], &y_warp[i], 4) != 0) ++bits;
    for (size_t i = 0; i < st_ref.size(); ++i)
        if (std::memcmp(&st_rec[i], &st_warp[i], 4) != 0) ++bits;
    std::printf("  %-38s %s\n", "warp recurrence vs pipelined (bits)", bits ? "FAIL" : "bit-exact");
    if (bits) ++failures;

    Err e_yr, e_y, e_yf, e_ym, e_yc, e_yn, e_sr, e_s, e_sf, e_sm, e_sc;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        e_yr.see(y_rec[i], yraw_ref[i]);
        e_yf.see(y_fast[i], yraw_ref[i]);
        e_ym.see(y_fma[i], yraw_ref[i]);
        e_y.see(y_gpu[i], yraw_ref[i]);
        e_yc.see(y_gpu[i], y_rec[i]);
        e_yn.see(y16_rec[i], y_ref[i]);
    }
    for (size_t i = 0; i < st_ref.size(); ++i) {
        e_sr.see(st_rec[i], st_ref[i]);
        e_sf.see(st_fast[i], st_ref[i]);
        e_sm.see(st_fma[i], st_ref[i]);
        e_s.see(st_gpu[i], st_ref[i]);
        e_sc.see(st_gpu[i], st_rec[i]);
    }
    // The bounds are the measured errors of this build on the V100 with ~3x margin (rel uses a 1e-4 floor on
    // the reference magnitude).  The recurrence is the FP32 floor; the FMA chunked path reorders the sums
    // (FP32-level, not bit-exact - qsa_prompt_attn.hpp's precedent); the wmma chunked path additionally
    // stages q/k/v and the state through FP16 (the reference's "f32 -> f16 暂存"), which is the error level
    // llama.cpp-v100's FlashQLA sm70 path ships with.  The y rows compared here are the recurrence kernels'
    // raw output (0.1.38's norm keeps its FP32 store out); the last line reads the norm's FP16 copy instead.
    expect("recurrence vs host ref (y)", e_yr, 5e-6f, 1e-2f);
    expect("chain-split recurrence (y)", e_yf, 1e-5f, 2e-2f);
    expect("chunked FMA vs host ref (y)", e_ym, 1e-5f, 2e-2f);
    expect("chunked wmma vs host ref (y)", e_y, 6e-3f, 5e1f);
    expect("chunked wmma vs recurrence (y)", e_yc, 6e-3f, 5e1f);
    expect("output norm (FP16) vs host ref (y)", e_yn, 8e-3f, 5e-2f);
    expect("recurrence vs host ref (state)", e_sr, 1e-7f, 5e-4f);
    expect("chain-split recurrence (state)", e_sf, 5e-7f, 2e-3f);
    expect("chunked FMA vs host ref (state)", e_sm, 5e-7f, 2e-3f);
    expect("chunked wmma vs host ref (state)", e_s, 3e-4f, 2e0f);
    expect("chunked wmma vs recurrence (state)", e_sc, 3e-4f, 2e0f);

    cudaFree(d_st); cudaFree(d_st0); cudaFree(d_h); cudaFree(d_g); cudaFree(d_b); cudaFree(d_z);
    cudaFree(d_ga); cudaFree(d_y); cudaFree(d_y16);
}

// Verify gdn_double_stage (range_values + gdn_tc_prep_fused_qk_kernel<3>/conv_prep<3> + gdn_scan_double<4,3> +
// gdn_out_norm_warp4_kernel + gdn_conv_hist_kernel) against gdn_inline (only_values + conv_prep<3> +
// gdn_tc_scan_8c_kernel<4,3> + gdn_out_norm_kernel + gdn_conv_hist_kernel) across T in {2048, 4096, 8192, 16384}.
// Track A (STRATA_PF_GDN_DOUBLE_NP=3 / unset) requires bitwise memcmp == 0; Track C (NP=2) requires bitwise hist
// and bounded FP accuracy with zero NaN/Inf.
struct EnvGuard {
    std::string key;
    bool had = false;
    std::string prev;
    explicit EnvGuard(const char* k, const char* val = nullptr) : key(k) {
        const char* cur = std::getenv(k);
        if (cur != nullptr) { had = true; prev = cur; }
        if (val != nullptr) setenv(k, val, 1);
    }
    ~EnvGuard() {
        if (had) setenv(key.c_str(), prev.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

void run_double_stage_parity() {
    if constexpr (C != 8192 || HV != 32 || S != 128) {
        std::printf("\ngdn_double_stage parity: skipped (compiled geometry C=%d HV=%d S=%d != q4_lite 8192/32/128)\n",
                    C, HV, S);
        return;
    }
    int dev = 0, major = 0, minor = 0, smem = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (major != 12 || minor != 0 || smem < 100464) {
        std::printf("\ngdn_double_stage parity: skipped (requires sm_120 with >= 100464 B opt-in SMEM, got sm_%d%d smem=%d)\n",
                    major, minor, smem);
        return;
    }
    if (std::getenv("STRATA_GDN_CONV_SERIAL") || std::getenv("STRATA_GDN_REC_HEADS")) {
        std::printf("\ngdn_double_stage parity: skipped (STRATA_GDN_CONV_SERIAL / STRATA_GDN_REC_HEADS set)\n");
        return;
    }
    if (!std::getenv("STRATA_GDN_TC")) setenv("STRATA_GDN_TC", "1", 1);
    if (!std::getenv("STRATA_GDN_CONVL2")) setenv("STRATA_GDN_CONVL2", "2", 1);

    EnvGuard g_pipe("STRATA_GDN_GSB512_PIPE", "0");
    auto restore_pipe_env = []() {};

    const char* ds_np_e = std::getenv("STRATA_PF_GDN_DOUBLE_NP");
    const int ds_np = (ds_np_e && ds_np_e[0]) ? std::atoi(ds_np_e) : 3;
    const char* conv_prep_e = std::getenv("STRATA_GDN_DOUBLE_CONV_PREP");
    const bool conv_prep_on = conv_prep_e && std::atoi(conv_prep_e) != 0;
    std::printf("\ngdn_double_stage parity (sm_120, q4_lite, double_np=%d, conv_prep=%d)\n",
                ds_np, (int) conv_prep_on);

    constexpr int64_t MAX_T = 16384;
    constexpr int64_t ZV = (int64_t) HV * S;
    constexpr int64_t PAD_STRIDE = ZV + 64;
    const size_t state_n = (size_t) S * HV * S;
    const size_t hist_n = (size_t) C * 3;
    const size_t qkv_n = (size_t) MAX_T * C;
    const size_t z_n = (size_t) MAX_T * ZV;
    const size_t gb_n = (size_t) MAX_T * HV;

    Rng rng(20261223ULL);
    std::vector<float> h_qkv(qkv_n), h_cw((size_t) C * 4), h_gate(gb_n), h_beta(gb_n), h_z(z_n),
        h_gamma(S), h_state0(state_n), h_hist0(hist_n);
    for (size_t i = 0; i < qkv_n; ++i) h_qkv[i] = 0.5f * (rng.uni() - 0.5f);
    for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = 0.25f * (rng.uni() - 0.5f);
    for (size_t i = 0; i < gb_n; ++i) {
        h_gate[i] = -0.02f - 0.30f * rng.uni();
        h_beta[i] = 1.0f / (1.0f + std::exp(-(4.0f * rng.uni() - 2.0f)));
    }
    for (size_t i = 0; i < z_n; ++i) h_z[i] = 2.0f * rng.uni() - 1.0f;
    for (int j = 0; j < S; ++j) h_gamma[j] = 0.5f + 1.5f * rng.uni();
    for (size_t i = 0; i < state_n; ++i) h_state0[i] = 0.1f * (rng.uni() - 0.5f);
    for (size_t i = 0; i < hist_n; ++i) h_hist0[i] = 0.5f * (rng.uni() - 0.5f);

    float *d_qkv = nullptr, *d_cw = nullptr, *d_hbuf = nullptr, *d_gate = nullptr, *d_beta = nullptr,
          *d_z = nullptr, *d_gamma = nullptr, *d_state_ref = nullptr, *d_state_ds = nullptr,
          *d_hist_ref = nullptr, *d_hist_ds = nullptr, *d_y_ref = nullptr, *d_y_ds = nullptr;
    uint16_t *d_y16_ref = nullptr, *d_y16_ds = nullptr;
    check(cudaMalloc(&d_qkv, qkv_n * sizeof(float)), "ds qkv");
    check(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)), "ds cw");
    check(cudaMalloc(&d_hbuf, qkv_n * sizeof(float)), "ds hbuf");
    check(cudaMalloc(&d_gate, gb_n * sizeof(float)), "ds gate");
    check(cudaMalloc(&d_beta, gb_n * sizeof(float)), "ds beta");
    check(cudaMalloc(&d_z, z_n * sizeof(float)), "ds z");
    check(cudaMalloc(&d_gamma, (size_t) S * sizeof(float)), "ds gamma");
    check(cudaMalloc(&d_state_ref, state_n * sizeof(float)), "ds st_ref");
    check(cudaMalloc(&d_state_ds, state_n * sizeof(float)), "ds st_ds");
    check(cudaMalloc(&d_hist_ref, hist_n * sizeof(float)), "ds hist_ref");
    check(cudaMalloc(&d_hist_ds, hist_n * sizeof(float)), "ds hist_ds");
    check(cudaMalloc(&d_y_ref, z_n * sizeof(float)), "ds y_ref");
    check(cudaMalloc(&d_y_ds, z_n * sizeof(float)), "ds y_ds");
    check(cudaMalloc(&d_y16_ref, (size_t) MAX_T * PAD_STRIDE * sizeof(uint16_t)), "ds y16_ref");
    check(cudaMalloc(&d_y16_ds, (size_t) MAX_T * PAD_STRIDE * sizeof(uint16_t)), "ds y16_ds");

    check(cudaMemcpy(d_qkv, h_qkv.data(), qkv_n * sizeof(float), cudaMemcpyHostToDevice), "ds up qkv");
    check(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice), "ds up cw");
    check(cudaMemcpy(d_gate, h_gate.data(), gb_n * sizeof(float), cudaMemcpyHostToDevice), "ds up gate");
    check(cudaMemcpy(d_beta, h_beta.data(), gb_n * sizeof(float), cudaMemcpyHostToDevice), "ds up beta");
    check(cudaMemcpy(d_z, h_z.data(), z_n * sizeof(float), cudaMemcpyHostToDevice), "ds up z");
    check(cudaMemcpy(d_gamma, h_gamma.data(), (size_t) S * sizeof(float), cudaMemcpyHostToDevice), "ds up gamma");

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "ds stream");
    constexpr float eps = 1e-6f;

    struct Case { int64_t T; int64_t ld16; };
    const Case cases[] = {
        {2048, 0},
        {2048, PAD_STRIDE},
        {4096, 0},
        {8192, 0},
        {16384, 0},
    };
    for (const Case& tc : cases) {
        const int64_t T = tc.T;
        const int64_t stride = tc.ld16 > 0 ? tc.ld16 : ZV;
        const int64_t last_t = ((T - 1) % 2048) + 1;
        const int64_t last_off = T - last_t;
        const size_t y16_elems = (size_t) T * (size_t) stride;
        const size_t last_y_elems = (size_t) last_t * (size_t) ZV;

        bool out_bf16_ref = true, out_bf16_ds = true;
        bool ok_ref = false, ok_ds = false;
        {
            strata::cuda_provider::ScheduleScope inline_scope({false, false, false, true, false});
            check(cudaMemcpyAsync(d_state_ref, h_state0.data(), state_n * sizeof(float), cudaMemcpyHostToDevice, stream), "ds r st");
            check(cudaMemcpyAsync(d_hist_ref, h_hist0.data(), hist_n * sizeof(float), cudaMemcpyHostToDevice, stream), "ds r hist");
            check(cudaMemsetAsync(d_hbuf, 0x5a, (size_t) T * C * sizeof(float), stream), "ds r ph");
            check(cudaMemsetAsync(d_y_ref, 0x5a, (size_t) T * ZV * sizeof(float), stream), "ds r py");
            check(cudaMemsetAsync(d_y16_ref, 0x5a, y16_elems * sizeof(uint16_t), stream), "ds r py16");
            ok_ref = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_ref, d_qkv, d_cw, d_hbuf, d_state_ref, d_gate, d_beta, d_z, d_gamma,
                eps, eps, d_y_ref, d_y16_ref, T, stream, tc.ld16, &out_bf16_ref);
        }
        {
            strata::cuda_provider::ScheduleScope ds_scope({false, true, true, true, true});
            check(cudaMemcpyAsync(d_state_ds, h_state0.data(), state_n * sizeof(float), cudaMemcpyHostToDevice, stream), "ds d st");
            check(cudaMemcpyAsync(d_hist_ds, h_hist0.data(), hist_n * sizeof(float), cudaMemcpyHostToDevice, stream), "ds d hist");
            check(cudaMemsetAsync(d_hbuf, 0x5a, (size_t) T * C * sizeof(float), stream), "ds d ph");
            check(cudaMemsetAsync(d_y_ds, 0x5a, (size_t) T * ZV * sizeof(float), stream), "ds d py");
            check(cudaMemsetAsync(d_y16_ds, 0x5a, y16_elems * sizeof(uint16_t), stream), "ds d py16");
            ok_ds = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_ds, d_qkv, d_cw, d_hbuf, d_state_ds, d_gate, d_beta, d_z, d_gamma,
                eps, eps, d_y_ds, d_y16_ds, T, stream, tc.ld16, &out_bf16_ds);
        }
        check(cudaStreamSynchronize(stream), "ds sync");

        if (!ok_ref || !ok_ds || out_bf16_ref || out_bf16_ds) {
            std::printf("  T=%5lld ld16=%4lld: gdn_conv_recurrence_fused dispatch failed (ok_ref=%d ok_ds=%d bf16=%d/%d)\n",
                        (long long) T, (long long) tc.ld16, (int) ok_ref, (int) ok_ds,
                        (int) out_bf16_ref, (int) out_bf16_ds);
            ++failures;
            continue;
        }

        std::vector<float> st_ref(state_n), st_ds(state_n), hi_ref(hist_n), hi_ds(hist_n),
            y_ref(last_y_elems), y_ds(last_y_elems);
        std::vector<uint16_t> y16_ref(y16_elems), y16_ds(y16_elems);
        check(cudaMemcpy(st_ref.data(), d_state_ref, state_n * sizeof(float), cudaMemcpyDeviceToHost), "ds h st_r");
        check(cudaMemcpy(st_ds.data(), d_state_ds, state_n * sizeof(float), cudaMemcpyDeviceToHost), "ds h st_d");
        check(cudaMemcpy(hi_ref.data(), d_hist_ref, hist_n * sizeof(float), cudaMemcpyDeviceToHost), "ds h hi_r");
        check(cudaMemcpy(hi_ds.data(), d_hist_ds, hist_n * sizeof(float), cudaMemcpyDeviceToHost), "ds h hi_d");
        check(cudaMemcpy(y_ref.data(), d_y_ref + (size_t) last_off * ZV, last_y_elems * sizeof(float), cudaMemcpyDeviceToHost), "ds h y_r");
        check(cudaMemcpy(y_ds.data(), d_y_ds, last_y_elems * sizeof(float), cudaMemcpyDeviceToHost), "ds h y_d");
        check(cudaMemcpy(y16_ref.data(), d_y16_ref, y16_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "ds h y16_r");
        check(cudaMemcpy(y16_ds.data(), d_y16_ds, y16_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "ds h y16_d");

        const bool hist_eq = (std::memcmp(hi_ref.data(), hi_ds.data(), hist_n * sizeof(float)) == 0);
        bool pad_ok = true;
        if (stride > ZV) {
            for (int64_t t = 0; t < T && pad_ok; ++t) {
                for (int64_t c = ZV; c < stride; ++c) {
                    if (y16_ds[(size_t) t * stride + c] != 0x5a5au) { pad_ok = false; break; }
                }
            }
        }

        if (ds_np == 3) {
            const bool st_eq = (std::memcmp(st_ref.data(), st_ds.data(), state_n * sizeof(float)) == 0);
            const bool y_eq = (std::memcmp(y_ref.data(), y_ds.data(), last_y_elems * sizeof(float)) == 0);
            bool y16_eq = true;
            for (int64_t t = 0; t < T && y16_eq; ++t) {
                if (std::memcmp(&y16_ref[(size_t) t * stride], &y16_ds[(size_t) t * stride], (size_t) ZV * sizeof(uint16_t)) != 0) {
                    y16_eq = false;
                }
            }
            const bool ok = hist_eq && st_eq && y_eq && y16_eq && pad_ok;
            std::printf("  T=%5lld ld16=%4lld double_stage vs inline_tc: %s (hist=%d state=%d y_slice=%d y16=%d pad=%d)\n",
                        (long long) T, (long long) tc.ld16, ok ? "bit-exact" : "FAIL",
                        (int) hist_eq, (int) st_eq, (int) y_eq, (int) y16_eq, (int) pad_ok);
            if (!ok) ++failures;
        } else {
            Err e_st, e_y, e_y16;
            for (size_t i = 0; i < state_n; ++i) e_st.see(st_ds[i], st_ref[i]);
            for (size_t i = 0; i < last_y_elems; ++i) e_y.see(y_ds[i], y_ref[i]);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t c = 0; c < ZV; ++c) {
                    const size_t idx = (size_t) t * stride + c;
                    e_y16.see(half_to_float(y16_ds[idx]), half_to_float(y16_ref[idx]));
                }
            }
            const bool b_ok = hist_eq && pad_ok &&
                              e_st.abs_ <= 5e-3f && e_st.rel_ <= 5e-2f &&
                              e_y.abs_ <= 2e-2f && e_y.rel_ <= 1e-1f &&
                              e_y16.abs_ <= 2e-2f && e_y16.rel_ <= 1e-1f;
            std::printf("  T=%5lld ld16=%4lld double_stage NP=%d vs NP=3: %s (hist=%d pad=%d st=%.2e/%.2e y=%.2e/%.2e y16=%.2e/%.2e)\n",
                        (long long) T, (long long) tc.ld16, ds_np, b_ok ? "ok" : "FAIL",
                        (int) hist_eq, (int) pad_ok, e_st.abs_, e_st.rel_, e_y.abs_, e_y.rel_, e_y16.abs_, e_y16.rel_);
            if (!b_ok) ++failures;
        }
    }

    cudaStreamDestroy(stream);
    cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_hbuf); cudaFree(d_gate); cudaFree(d_beta);
    cudaFree(d_z); cudaFree(d_gamma); cudaFree(d_state_ref); cudaFree(d_state_ds);
    cudaFree(d_hist_ref); cudaFree(d_hist_ds); cudaFree(d_y_ref); cudaFree(d_y_ds);
    cudaFree(d_y16_ref); cudaFree(d_y16_ds);
    restore_pipe_env();
}

// Verify STRATA_GDN_GSB512_PIPE=1 (2-stream GSB_TILE=512 L2-resident double-buffered pipeline:
// range_values_ring + conv_prep_sw + gdn_scan_double<4,NP,true,true> + gdn_out_norm_warp4_kernel)
// against baseline gdn_double_stage (STRATA_GDN_GSB512_PIPE=0) across T in {2048, 2500, 4096, 8192, 16384}
// with both compact and padded ld16 strides. Must be 0-ULP bit-exact (memcmp == 0) on hist, state, and y16.
void run_gsb512_pipe_parity() {
    if constexpr (C != 8192 || HV != 32 || S != 128) {
        std::printf("\ngdn_gsb512_pipe parity: skipped (compiled geometry C=%d HV=%d S=%d != q4_lite 8192/32/128)\n",
                    C, HV, S);
        return;
    }
    int dev = 0, major = 0, minor = 0, smem = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    if (major != 12 || minor != 0 || smem < 100464) {
        std::printf("\ngdn_gsb512_pipe parity: skipped (requires sm_120 with >= 100464 B opt-in SMEM, got sm_%d%d smem=%d)\n",
                    major, minor, smem);
        return;
    }
    if (std::getenv("STRATA_GDN_CONV_SERIAL") || std::getenv("STRATA_GDN_REC_HEADS")) {
        std::printf("\ngdn_gsb512_pipe parity: skipped (STRATA_GDN_CONV_SERIAL / STRATA_GDN_REC_HEADS set)\n");
        return;
    }
    if (!std::getenv("STRATA_GDN_TC")) setenv("STRATA_GDN_TC", "1", 1);
    if (!std::getenv("STRATA_GDN_CONVL2")) setenv("STRATA_GDN_CONVL2", "2", 1);

    const char* ds_np_e = std::getenv("STRATA_PF_GDN_DOUBLE_NP");
    const int ds_np = (ds_np_e && ds_np_e[0]) ? std::atoi(ds_np_e) : 3;
    std::printf("\ngdn_gsb512_pipe parity (sm_120, q4_lite, double_np=%d, 0-ULP bit-exact vs baseline gdn_double_stage)\n",
                ds_np);

    EnvGuard g_pipe("STRATA_GDN_GSB512_PIPE", "0");

    constexpr int64_t MAX_T = 16384;
    constexpr int64_t ZV = (int64_t) HV * S;
    constexpr int64_t PAD_STRIDE = ZV + 64;
    const size_t state_n = (size_t) S * HV * S;
    const size_t hist_n = (size_t) C * 3;
    const size_t qkv_n = (size_t) MAX_T * C;
    const size_t z_n = (size_t) MAX_T * ZV;
    const size_t gb_n = (size_t) MAX_T * HV;

    Rng rng(20261224ULL);
    std::vector<float> h_qkv(qkv_n), h_cw((size_t) C * 4), h_gate(gb_n), h_beta(gb_n), h_z(z_n),
        h_gamma(S), h_state0(state_n), h_hist0(hist_n);
    for (size_t i = 0; i < qkv_n; ++i) h_qkv[i] = 0.5f * (rng.uni() - 0.5f);
    for (size_t i = 0; i < h_cw.size(); ++i) h_cw[i] = 0.25f * (rng.uni() - 0.5f);
    for (size_t i = 0; i < gb_n; ++i) {
        h_gate[i] = -0.02f - 0.30f * rng.uni();
        h_beta[i] = 1.0f / (1.0f + std::exp(-(4.0f * rng.uni() - 2.0f)));
    }
    for (size_t i = 0; i < z_n; ++i) h_z[i] = 2.0f * rng.uni() - 1.0f;
    for (int j = 0; j < S; ++j) h_gamma[j] = 0.5f + 1.5f * rng.uni();
    for (size_t i = 0; i < state_n; ++i) h_state0[i] = 0.1f * (rng.uni() - 0.5f);
    for (size_t i = 0; i < hist_n; ++i) h_hist0[i] = 0.5f * (rng.uni() - 0.5f);

    float *d_qkv = nullptr, *d_cw = nullptr, *d_hbuf = nullptr, *d_gate = nullptr, *d_beta = nullptr,
          *d_z = nullptr, *d_gamma = nullptr, *d_state_base = nullptr, *d_state_pipe = nullptr,
          *d_hist_base = nullptr, *d_hist_pipe = nullptr, *d_y_base = nullptr, *d_y_pipe = nullptr;
    uint16_t *d_y16_base = nullptr, *d_y16_pipe = nullptr;
    check(cudaMalloc(&d_qkv, qkv_n * sizeof(float)), "p512 qkv");
    check(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)), "p512 cw");
    check(cudaMalloc(&d_hbuf, qkv_n * sizeof(float)), "p512 hbuf");
    check(cudaMalloc(&d_gate, gb_n * sizeof(float)), "p512 gate");
    check(cudaMalloc(&d_beta, gb_n * sizeof(float)), "p512 beta");
    check(cudaMalloc(&d_z, z_n * sizeof(float)), "p512 z");
    check(cudaMalloc(&d_gamma, (size_t) S * sizeof(float)), "p512 gamma");
    check(cudaMalloc(&d_state_base, state_n * sizeof(float)), "p512 st_base");
    check(cudaMalloc(&d_state_pipe, state_n * sizeof(float)), "p512 st_pipe");
    check(cudaMalloc(&d_hist_base, hist_n * sizeof(float)), "p512 hist_base");
    check(cudaMalloc(&d_hist_pipe, hist_n * sizeof(float)), "p512 hist_pipe");
    check(cudaMalloc(&d_y_base, (size_t) 2048 * ZV * sizeof(float)), "p512 y_base");
    check(cudaMalloc(&d_y_pipe, (size_t) 2048 * ZV * sizeof(float)), "p512 y_pipe");
    check(cudaMalloc(&d_y16_base, (size_t) MAX_T * PAD_STRIDE * sizeof(uint16_t)), "p512 y16_base");
    check(cudaMalloc(&d_y16_pipe, (size_t) MAX_T * PAD_STRIDE * sizeof(uint16_t)), "p512 y16_pipe");

    check(cudaMemcpy(d_qkv, h_qkv.data(), qkv_n * sizeof(float), cudaMemcpyHostToDevice), "p512 up qkv");
    check(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice), "p512 up cw");
    check(cudaMemcpy(d_gate, h_gate.data(), gb_n * sizeof(float), cudaMemcpyHostToDevice), "p512 up gate");
    check(cudaMemcpy(d_beta, h_beta.data(), gb_n * sizeof(float), cudaMemcpyHostToDevice), "p512 up beta");
    check(cudaMemcpy(d_z, h_z.data(), z_n * sizeof(float), cudaMemcpyHostToDevice), "p512 up z");
    check(cudaMemcpy(d_gamma, h_gamma.data(), (size_t) S * sizeof(float), cudaMemcpyHostToDevice), "p512 up gamma");

    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream), "p512 stream");
    constexpr float eps = 1e-6f;

    struct Case { int64_t T; int64_t ld16; };
    const Case cases[] = {
        {2048, 0},
        {2048, PAD_STRIDE},
        {2500, 0},          // non-multiple-of-512 tile tail + non-multiple-of-32 chunk tail (452 % 32 == 4)
        {4096, 0},
        {8192, 0},
        {16384, 0},
        {16384, PAD_STRIDE},
    };
    for (const Case& tc : cases) {
        const int64_t T = tc.T;
        const int64_t stride = tc.ld16 > 0 ? tc.ld16 : ZV;
        const size_t y16_elems = (size_t) T * (size_t) stride;
        bool out_bf16_base = true, out_bf16_pipe = true;
        bool ok_base = false, ok_pipe = false;
        {
            strata::cuda_provider::ScheduleScope ds_scope({false, true, true, true, true});
            setenv("STRATA_GDN_GSB512_PIPE", "0", 1);
            check(cudaMemcpyAsync(d_state_base, h_state0.data(), state_n * sizeof(float), cudaMemcpyHostToDevice, stream), "p512 b st");
            check(cudaMemcpyAsync(d_hist_base, h_hist0.data(), hist_n * sizeof(float), cudaMemcpyHostToDevice, stream), "p512 b hist");
            check(cudaMemsetAsync(d_hbuf, 0x5a, (size_t) T * C * sizeof(float), stream), "p512 b ph");
            check(cudaMemsetAsync(d_y_base, 0x5a, (size_t) 2048 * ZV * sizeof(float), stream), "p512 b py");
            check(cudaMemsetAsync(d_y16_base, 0x5a, y16_elems * sizeof(uint16_t), stream), "p512 b py16");
            ok_base = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_base, d_qkv, d_cw, d_hbuf, d_state_base, d_gate, d_beta, d_z, d_gamma,
                eps, eps, d_y_base, d_y16_base, T, stream, tc.ld16, &out_bf16_base);

            setenv("STRATA_GDN_GSB512_PIPE", "1", 1);
            check(cudaMemcpyAsync(d_state_pipe, h_state0.data(), state_n * sizeof(float), cudaMemcpyHostToDevice, stream), "p512 p st");
            check(cudaMemcpyAsync(d_hist_pipe, h_hist0.data(), hist_n * sizeof(float), cudaMemcpyHostToDevice, stream), "p512 p hist");
            check(cudaMemsetAsync(d_hbuf, 0x5a, (size_t) T * C * sizeof(float), stream), "p512 p ph");
            check(cudaMemsetAsync(d_y_pipe, 0x5a, (size_t) 2048 * ZV * sizeof(float), stream), "p512 p py");
            check(cudaMemsetAsync(d_y16_pipe, 0x5a, y16_elems * sizeof(uint16_t), stream), "p512 p py16");
            ok_pipe = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_pipe, d_qkv, d_cw, d_hbuf, d_state_pipe, d_gate, d_beta, d_z, d_gamma,
                eps, eps, d_y_pipe, d_y16_pipe, T, stream, tc.ld16, &out_bf16_pipe);
        }
        check(cudaStreamSynchronize(stream), "p512 sync");

        if (!ok_base || !ok_pipe || out_bf16_base || out_bf16_pipe) {
            std::printf("  T=%5lld ld16=%4lld: gsb512_pipe dispatch failed (ok_base=%d ok_pipe=%d bf16=%d/%d)\n",
                        (long long) T, (long long) tc.ld16, (int) ok_base, (int) ok_pipe,
                        (int) out_bf16_base, (int) out_bf16_pipe);
            ++failures;
            continue;
        }

        std::vector<float> st_base(state_n), st_pipe(state_n), hi_base(hist_n), hi_pipe(hist_n);
        std::vector<uint16_t> y16_base(y16_elems), y16_pipe(y16_elems);
        check(cudaMemcpy(st_base.data(), d_state_base, state_n * sizeof(float), cudaMemcpyDeviceToHost), "p512 h st_b");
        check(cudaMemcpy(st_pipe.data(), d_state_pipe, state_n * sizeof(float), cudaMemcpyDeviceToHost), "p512 h st_p");
        check(cudaMemcpy(hi_base.data(), d_hist_base, hist_n * sizeof(float), cudaMemcpyDeviceToHost), "p512 h hi_b");
        check(cudaMemcpy(hi_pipe.data(), d_hist_pipe, hist_n * sizeof(float), cudaMemcpyDeviceToHost), "p512 h hi_p");
        check(cudaMemcpy(y16_base.data(), d_y16_base, y16_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "p512 h y16_b");
        check(cudaMemcpy(y16_pipe.data(), d_y16_pipe, y16_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "p512 h y16_p");

        const bool hist_eq = (std::memcmp(hi_base.data(), hi_pipe.data(), hist_n * sizeof(float)) == 0);
        const bool st_eq = (std::memcmp(st_base.data(), st_pipe.data(), state_n * sizeof(float)) == 0);
        bool y16_eq = true;
        bool pad_ok = true;
        for (int64_t t = 0; t < T; ++t) {
            if (y16_eq &&
                std::memcmp(&y16_base[(size_t) t * stride], &y16_pipe[(size_t) t * stride], (size_t) ZV * sizeof(uint16_t)) != 0) {
                y16_eq = false;
            }
            if (pad_ok && stride > ZV) {
                for (int64_t c = ZV; c < stride; ++c) {
                    if (y16_pipe[(size_t) t * stride + c] != 0x5a5au) { pad_ok = false; break; }
                }
            }
        }
        const bool ok = hist_eq && st_eq && y16_eq && pad_ok;
        std::printf("  T=%5lld ld16=%4lld gsb512_pipe vs gdn_double_stage: %s (hist=%d state=%d y16=%d pad=%d)\n",
                    (long long) T, (long long) tc.ld16, ok ? "0-ULP bit-exact" : "FAIL",
                    (int) hist_eq, (int) st_eq, (int) y16_eq, (int) pad_ok);
        if (!ok) ++failures;
    }

    cudaStreamDestroy(stream);
    cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_hbuf); cudaFree(d_gate); cudaFree(d_beta);
    cudaFree(d_z); cudaFree(d_gamma); cudaFree(d_state_base); cudaFree(d_state_pipe);
    cudaFree(d_hist_base); cudaFree(d_hist_pipe); cudaFree(d_y_base); cudaFree(d_y_pipe);
    cudaFree(d_y16_base); cudaFree(d_y16_pipe);
}

// Verify STRATA_PF_HC_WRITE_V8=1 (256t x 8-contiguous r16_live + dm16 + xnfp8 + inject) vs baseline (0)
// on q4_lite (N=2048, HC=4, D=8192, KU=8): R16/rs/xn/sf 0-ULP bit-exact, inj_out rel_norm <= 1e-6 (abs <= 5e-6).
void run_hc_write_v8_parity() {
    constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
    constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
    constexpr int D = N * HC;
    constexpr int KU = (int) strata::core::kCompiledGeometry.n_expert_used;
    if constexpr (N != 2048 || HC != 4) {
        std::printf("\nhc_write_v8 parity: skipped (compiled geometry N=%d HC=%d != q4_lite 2048/4)\n", N, HC);
        return;
    }
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    const bool has_fp8 = (major > 8) || (major == 8 && minor >= 9);
    std::printf("\nhc_write_v8 parity (sm_%d%d, N=%d HC=%d KU=%d, 0-ULP R16/rs/xn/sf, inj rel_norm <= 1e-6 abs <= 5e-6 vs baseline r16_tok)\n",
                major, minor, N, HC, KU);

    EnvGuard g_v8("STRATA_PF_HC_WRITE_V8", "0");

    constexpr int64_t MAX_T = 2048;
    constexpr int64_t MAX_T_PAD = (MAX_T + 127) & ~127ll;
    constexpr int64_t KB_PAD = ((D / 32) + 3) & ~3;
    const size_t r16_n = (size_t) MAX_T * D;
    const size_t bo_n = (size_t) MAX_T * N;
    const size_t dm_n = (size_t) MAX_T * KU * N;
    const size_t inj_n = (size_t) MAX_T * HC;
    const size_t wnorm_n = (size_t) D;
    const size_t winj_n = (size_t) HC * D;
    const size_t fp8_n = (size_t) MAX_T_PAD * D;
    const size_t sf_n = (size_t) MAX_T_PAD * KB_PAD;

    Rng rng(20261226ULL);
    auto f32_to_bf16 = [](float f) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        return (uint16_t) (u >> 16);
    };
    auto f32_to_f16 = [](float f) -> uint16_t {
        return __half_as_ushort(__float2half_rn(f));
    };

    std::vector<uint16_t> h_r16_0(r16_n), h_dm16(dm_n), h_winj(winj_n);
    std::vector<float> h_bo(bo_n), h_shared(bo_n), h_sg(MAX_T), h_w((size_t) MAX_T * KU), h_inj(inj_n), h_wnorm(wnorm_n);
    std::vector<int32_t> h_slot((size_t) MAX_T * KU);
    for (size_t i = 0; i < r16_n; ++i) h_r16_0[i] = f32_to_f16(0.25f * (rng.uni() - 0.5f));
    for (size_t i = 0; i < dm_n; ++i) h_dm16[i] = f32_to_f16(0.5f * (rng.uni() - 0.5f));
    for (size_t i = 0; i < bo_n; ++i) {
        h_bo[i] = 0.5f * (rng.uni() - 0.5f);
        h_shared[i] = 0.5f * (rng.uni() - 0.5f);
    }
    for (int64_t t = 0; t < MAX_T; ++t) {
        h_sg[t] = 2.0f * rng.uni() - 1.0f;
        for (int k = 0; k < KU; ++k) {
            h_slot[(size_t) t * KU + k] = (int32_t) ((t * KU + k) % (MAX_T * KU));
            h_w[(size_t) t * KU + k] = 0.1f + 0.2f * rng.uni();
        }
    }
    for (size_t i = 0; i < inj_n; ++i) h_inj[i] = 2.0f * rng.uni() - 1.0f;
    for (size_t i = 0; i < wnorm_n; ++i) h_wnorm[i] = 0.5f + 1.5f * rng.uni();
    for (size_t i = 0; i < winj_n; ++i) h_winj[i] = f32_to_bf16(0.05f * (rng.uni() - 0.5f));

    uint16_t *d_r16_b = nullptr, *d_r16_c = nullptr, *d_dm16 = nullptr, *d_winj = nullptr,
             *d_xn16_b = nullptr, *d_xn16_c = nullptr;
    float *d_bo = nullptr, *d_shared = nullptr, *d_sg = nullptr, *d_w = nullptr, *d_inj = nullptr,
          *d_wnorm = nullptr, *d_rs_b = nullptr, *d_rs_c = nullptr, *d_injo_b = nullptr, *d_injo_c = nullptr;
    int32_t* d_slot = nullptr;
    uint8_t *d_fp8_b = nullptr, *d_fp8_c = nullptr, *d_sf_b = nullptr, *d_sf_c = nullptr;

    check(cudaMalloc(&d_r16_b, r16_n * sizeof(uint16_t)), "v8 r16b");
    check(cudaMalloc(&d_r16_c, r16_n * sizeof(uint16_t)), "v8 r16c");
    check(cudaMalloc(&d_dm16, dm_n * sizeof(uint16_t)), "v8 dm16");
    check(cudaMalloc(&d_winj, winj_n * sizeof(uint16_t)), "v8 winj");
    check(cudaMalloc(&d_xn16_b, r16_n * sizeof(uint16_t)), "v8 xn16b");
    check(cudaMalloc(&d_xn16_c, r16_n * sizeof(uint16_t)), "v8 xn16c");
    check(cudaMalloc(&d_bo, bo_n * sizeof(float)), "v8 bo");
    check(cudaMalloc(&d_shared, bo_n * sizeof(float)), "v8 sh");
    check(cudaMalloc(&d_sg, MAX_T * sizeof(float)), "v8 sg");
    check(cudaMalloc(&d_w, (size_t) MAX_T * KU * sizeof(float)), "v8 w");
    check(cudaMalloc(&d_slot, (size_t) MAX_T * KU * sizeof(int32_t)), "v8 slot");
    check(cudaMalloc(&d_inj, inj_n * sizeof(float)), "v8 inj");
    check(cudaMalloc(&d_wnorm, wnorm_n * sizeof(float)), "v8 wn");
    check(cudaMalloc(&d_rs_b, inj_n * sizeof(float)), "v8 rsb");
    check(cudaMalloc(&d_rs_c, inj_n * sizeof(float)), "v8 rsc");
    check(cudaMalloc(&d_injo_b, inj_n * sizeof(float)), "v8 iob");
    check(cudaMalloc(&d_injo_c, inj_n * sizeof(float)), "v8 ioc");
    check(cudaMalloc(&d_fp8_b, fp8_n), "v8 fp8b");
    check(cudaMalloc(&d_fp8_c, fp8_n), "v8 fp8c");
    check(cudaMalloc(&d_sf_b, sf_n), "v8 sfb");
    check(cudaMalloc(&d_sf_c, sf_n), "v8 sfc");

    check(cudaMemcpy(d_dm16, h_dm16.data(), dm_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "v8 up dm16");
    check(cudaMemcpy(d_winj, h_winj.data(), winj_n * sizeof(uint16_t), cudaMemcpyHostToDevice), "v8 up winj");
    check(cudaMemcpy(d_bo, h_bo.data(), bo_n * sizeof(float), cudaMemcpyHostToDevice), "v8 up bo");
    check(cudaMemcpy(d_shared, h_shared.data(), bo_n * sizeof(float), cudaMemcpyHostToDevice), "v8 up sh");
    check(cudaMemcpy(d_sg, h_sg.data(), MAX_T * sizeof(float), cudaMemcpyHostToDevice), "v8 up sg");
    check(cudaMemcpy(d_w, h_w.data(), (size_t) MAX_T * KU * sizeof(float), cudaMemcpyHostToDevice), "v8 up w");
    check(cudaMemcpy(d_slot, h_slot.data(), (size_t) MAX_T * KU * sizeof(int32_t), cudaMemcpyHostToDevice), "v8 up slot");
    check(cudaMemcpy(d_inj, h_inj.data(), inj_n * sizeof(float), cudaMemcpyHostToDevice), "v8 up inj");
    check(cudaMemcpy(d_wnorm, h_wnorm.data(), wnorm_n * sizeof(float), cudaMemcpyHostToDevice), "v8 up wn");

    const int64_t ts[] = {64, 513, 2048};
    constexpr float eps = 1e-6f;
    for (int64_t T : ts) {
        const size_t r_el = (size_t) T * D;
        const size_t i_el = (size_t) T * HC;
        const size_t tp = (size_t) ((T + 127) & ~127ll);
        auto check_mode = [&](const char* label, bool combine, bool xnfp8) {
            if (xnfp8 && !has_fp8) return;
            check(cudaMemcpy(d_r16_b, h_r16_0.data(), r_el * sizeof(uint16_t), cudaMemcpyHostToDevice), "v8 cp rb");
            check(cudaMemcpy(d_r16_c, h_r16_0.data(), r_el * sizeof(uint16_t), cudaMemcpyHostToDevice), "v8 cp rc");
            check(cudaMemset(d_fp8_b, 0x5a, tp * D), "v8 z fp8b");
            check(cudaMemset(d_fp8_c, 0x5a, tp * D), "v8 z fp8c");
            check(cudaMemset(d_sf_b, 0x5a, tp * KB_PAD), "v8 z sfb");
            check(cudaMemset(d_sf_c, 0x5a, tp * KB_PAD), "v8 z sfc");
            bool ok_b = false, ok_c = false;
            setenv("STRATA_PF_HC_WRITE_V8", "0", 1);
            if (combine && xnfp8)
                ok_b = strata::prefill::gr_combine_f16_write_norm_rs_r16_inject_xnfp8(
                    d_r16_b, d_dm16, d_slot, d_w, d_shared, d_sg, d_inj, HC, d_wnorm, d_winj, eps, d_rs_b, d_fp8_b, d_sf_b, d_injo_b, T, nullptr);
            else if (!combine && xnfp8)
                ok_b = strata::prefill::gr_write_norm_rs_r16_inject_xnfp8(
                    d_r16_b, d_bo, d_inj, HC, d_wnorm, d_winj, eps, d_rs_b, d_fp8_b, d_sf_b, d_injo_b, T, nullptr);
            else if (combine && !xnfp8)
                ok_b = strata::prefill::gr_combine_f16_write_norm_rs_r16_inject(
                    d_r16_b, d_dm16, d_slot, d_w, d_shared, d_sg, d_inj, HC, d_wnorm, d_winj, eps, d_rs_b, d_xn16_b, d_injo_b, T, nullptr);
            else
                ok_b = strata::prefill::gr_write_norm_rs_r16_inject(
                    d_r16_b, d_bo, d_inj, HC, d_wnorm, d_winj, eps, d_rs_b, d_xn16_b, d_injo_b, T, nullptr);
            setenv("STRATA_PF_HC_WRITE_V8", "1", 1);
            if (combine && xnfp8)
                ok_c = strata::prefill::gr_combine_f16_write_norm_rs_r16_inject_xnfp8(
                    d_r16_c, d_dm16, d_slot, d_w, d_shared, d_sg, d_inj, HC, d_wnorm, d_winj, eps, d_rs_c, d_fp8_c, d_sf_c, d_injo_c, T, nullptr);
            else if (!combine && xnfp8)
                ok_c = strata::prefill::gr_write_norm_rs_r16_inject_xnfp8(
                    d_r16_c, d_bo, d_inj, HC, d_wnorm, d_winj, eps, d_rs_c, d_fp8_c, d_sf_c, d_injo_c, T, nullptr);
            else if (combine && !xnfp8)
                ok_c = strata::prefill::gr_combine_f16_write_norm_rs_r16_inject(
                    d_r16_c, d_dm16, d_slot, d_w, d_shared, d_sg, d_inj, HC, d_wnorm, d_winj, eps, d_rs_c, d_xn16_c, d_injo_c, T, nullptr);
            else
                ok_c = strata::prefill::gr_write_norm_rs_r16_inject(
                    d_r16_c, d_bo, d_inj, HC, d_wnorm, d_winj, eps, d_rs_c, d_xn16_c, d_injo_c, T, nullptr);
            check(cudaDeviceSynchronize(), "v8 sync");
            if (!ok_b || !ok_c) {
                std::printf("  T=%4lld %-20s: dispatch failed (ok_b=%d ok_c=%d)\n", (long long) T, label, (int) ok_b, (int) ok_c);
                ++failures;
                return;
            }
            std::vector<uint16_t> rb(r_el), rc(r_el);
            std::vector<float> rsb(i_el), rsc(i_el), iob(i_el), ioc(i_el);
            check(cudaMemcpy(rb.data(), d_r16_b, r_el * sizeof(uint16_t), cudaMemcpyDeviceToHost), "v8 h rb");
            check(cudaMemcpy(rc.data(), d_r16_c, r_el * sizeof(uint16_t), cudaMemcpyDeviceToHost), "v8 h rc");
            check(cudaMemcpy(rsb.data(), d_rs_b, i_el * sizeof(float), cudaMemcpyDeviceToHost), "v8 h rsb");
            check(cudaMemcpy(rsc.data(), d_rs_c, i_el * sizeof(float), cudaMemcpyDeviceToHost), "v8 h rsc");
            check(cudaMemcpy(iob.data(), d_injo_b, i_el * sizeof(float), cudaMemcpyDeviceToHost), "v8 h iob");
            check(cudaMemcpy(ioc.data(), d_injo_c, i_el * sizeof(float), cudaMemcpyDeviceToHost), "v8 h ioc");

            const bool r16_eq = (std::memcmp(rb.data(), rc.data(), r_el * sizeof(uint16_t)) == 0);
            const bool rs_eq = (std::memcmp(rsb.data(), rsc.data(), i_el * sizeof(float)) == 0);
            Err e_rs, e_inj;
            float inj_max_ref = 0.0f;
            for (size_t i = 0; i < i_el; ++i) {
                e_rs.see(rsc[i], rsb[i]);
                e_inj.see(ioc[i], iob[i]);
                const float m = std::fabs(iob[i]);
                if (m > inj_max_ref) inj_max_ref = m;
            }
            const float inj_rel_norm = std::isfinite(e_inj.abs_)
                ? (e_inj.abs_ / (inj_max_ref + 1e-4f))
                : std::numeric_limits<float>::infinity();
            size_t aux_diff = 0;
            bool sf_eq = true;
            if (xnfp8) {
                std::vector<uint8_t> fb(tp * D), fc(tp * D), sb(tp * KB_PAD), sc(tp * KB_PAD);
                check(cudaMemcpy(fb.data(), d_fp8_b, tp * D, cudaMemcpyDeviceToHost), "v8 h fb");
                check(cudaMemcpy(fc.data(), d_fp8_c, tp * D, cudaMemcpyDeviceToHost), "v8 h fc");
                check(cudaMemcpy(sb.data(), d_sf_b, tp * KB_PAD, cudaMemcpyDeviceToHost), "v8 h sb");
                check(cudaMemcpy(sc.data(), d_sf_c, tp * KB_PAD, cudaMemcpyDeviceToHost), "v8 h sc");
                for (size_t i = 0; i < tp * D; ++i) aux_diff += (fb[i] != fc[i]);
                sf_eq = (std::memcmp(sb.data(), sc.data(), tp * KB_PAD) == 0);
            } else {
                std::vector<uint16_t> xb(r_el), xc(r_el);
                check(cudaMemcpy(xb.data(), d_xn16_b, r_el * sizeof(uint16_t), cudaMemcpyDeviceToHost), "v8 h xb");
                check(cudaMemcpy(xc.data(), d_xn16_c, r_el * sizeof(uint16_t), cudaMemcpyDeviceToHost), "v8 h xc");
                for (size_t i = 0; i < r_el; ++i) aux_diff += (xb[i] != xc[i]);
            }
            const bool ok = r16_eq && rs_eq && sf_eq && aux_diff == 0 &&
                            e_rs.rel_ <= 1e-6f && inj_rel_norm <= 1e-6f && e_inj.abs_ <= 5e-6f;
            std::printf("  T=%4lld %-20s: %s (R16=%d rs=%d sf=%d rs_rel=%.2e inj_abs=%.2e inj_rel=%.2e aux_diff=%zu)\n",
                        (long long) T, label, ok ? "ok" : "FAIL",
                        (int) r16_eq, (int) rs_eq, (int) sf_eq, e_rs.rel_, e_inj.abs_, inj_rel_norm, aux_diff);
            if (!ok) ++failures;
        };
        check_mode("dm16+inj+xnfp8", true,  true);
        check_mode("bo+inj+xnfp8",   false, true);
        check_mode("dm16+inj+xn16",  true,  false);
        check_mode("bo+inj+xn16",    false, false);
    }

    cudaFree(d_r16_b); cudaFree(d_r16_c); cudaFree(d_dm16); cudaFree(d_winj);
    cudaFree(d_xn16_b); cudaFree(d_xn16_c); cudaFree(d_bo); cudaFree(d_shared);
    cudaFree(d_sg); cudaFree(d_w); cudaFree(d_slot); cudaFree(d_inj); cudaFree(d_wnorm);
    cudaFree(d_rs_b); cudaFree(d_rs_c); cudaFree(d_injo_b); cudaFree(d_injo_c);
    cudaFree(d_fp8_b); cudaFree(d_fp8_c); cudaFree(d_sf_b); cudaFree(d_sf_c);
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--selftest") == 0) selftest = true;
        else { std::fprintf(stderr, "usage: gdn_chunk_parity [--selftest]\n"); return 2; }
    }
    // #8467: the swizzle must be a per-row bijection for BOTH layouts, or the kkt dot products would
    // silently pair the wrong columns (the no-pad layout's bank spread comes entirely from the XOR).
    if (!kkt_layout_is_row_bijection<false>() || !kkt_layout_is_row_bijection<true>()) {
        std::fprintf(stderr, "gdn_chunk_parity: kkt tile layout arithmetic is not a per-row bijection\n");
        return 1;
    }
    std::printf("gdn_chunk_parity: kkt tile layouts are per-row bijections (padded + no-pad XOR)\n");
    {
        // the padded kkt tile needs 2*64*129 floats (66,048 B); the no-pad XOR tile needs exactly
        // 2*64*128 (65,536 B).  The engine dispatch now picks per device (gdn_chunk.cu), so the test only
        // skips when even the no-pad tile does not opt in (Pascal: 48 KB - the engine never selects the
        // chunked path there either).  Say which layout this card takes, so the numbers are attributable.
        int dev = 0, smem = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (smem < 2 * 64 * S * 4) {
            std::printf("gdn_chunk_parity: the card's shared-memory opt-in (%d B) is below even the no-pad kkt tile's need, skipped\n", smem);
            return 77;
        }
        std::printf("gdn_chunk_parity: opt-in %d B -> the FMA chunk runs the %s tile layout\n", smem,
                    smem >= 2 * 64 * (S + 1) * 4 ? "padded" : "no-pad XOR");
    }
    if (!strata::prefill::gdn_chunk_available())
        std::printf("note: not a V100 (cc 7.0) - the parity still runs; the engine dispatch keeps the recurrence\n");
    if (!std::getenv("STRATA_EXP_MODE")) setenv("STRATA_EXP_MODE", "8", 0);
    if (!std::getenv("STRATA_GDN_TC_TILES")) setenv("STRATA_GDN_TC_TILES", "4", 0);
    if (!std::getenv("STRATA_GDN_FUSE_QK")) setenv("STRATA_GDN_FUSE_QK", "1", 0);
    run_case(64, 1);
    run_case(128, 2);
    run_case(200, 3);  // tail: T % 64 = 8
    run_case(320, 4);
    run_double_stage_parity();
    run_gsb512_pipe_parity();
    run_hc_write_v8_parity();
    std::printf("\ngdn_chunk: %d failures\n", failures);
    if (selftest && failures == 0) std::printf("gdn_chunk_parity OK\n");
    return failures ? 1 : 0;
}
