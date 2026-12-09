// src/prefill/lm_kernels_parity.cu - the two kernels of the layer-major prompt path (STRATA_PREFILL_LAYER_MAJOR=1,
// #3976 / #1670) against a host reference, on synthetic data of the model's width (N = 2560): no model, a few MiB.
//   moe_shared_init   acc[t, :] = shared[t, :] * sigmoid(sg[t])      (the device sigmoid is __expf: within 1e-5 relative)
//   moe_scatter_add   acc[u_tok[u], :] += sum_{j in [u_off[u], u_off[u+1])} u_w[j] * Dm[u_rows[j], :], in that j order,
//                     one block per token and no atomics: the same bits as the host's fmaf chain, and the same bits on a
//                     second launch (deterministic)
// Exit 0 pass, 1 fail, 77 no CUDA device (ctest SKIP_RETURN_CODE).
#include "strata/prefill/kernels.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;
constexpr int HC = strata::core::kCompiledGeometry.hc;
constexpr int D = N * HC;
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;

uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf16_to_f32_host(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (!ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc")) std::exit(1);
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    if (!h.empty() && !ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload")) std::exit(1);
}

int fails = 0;

void check_shared_init(int64_t T, std::mt19937& g) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> shared((size_t) T * N), sg((size_t) T), ref((size_t) T * N), got((size_t) T * N);
    for (auto& x : shared) x = nd(g);
    for (auto& x : sg) x = nd(g) * 3.0f;
    for (int64_t t = 0; t < T; ++t)
        for (int d = 0; d < N; ++d)
            ref[(size_t) t * N + d] = shared[(size_t) t * N + d] * (1.0f / (1.0f + std::exp(-sg[(size_t) t])));
    float *d_sh = dalloc<float>(shared.size()), *d_sg = dalloc<float>(sg.size()), *d_acc = dalloc<float>(shared.size());
    up(d_sh, shared);
    up(d_sg, sg);
    cudaMemset(d_acc, 0xff, shared.size() * 4);
    strata::prefill::moe_shared_init(d_sh, d_sg, d_acc, T, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    ck(cudaMemcpy(got.data(), d_acc, got.size() * 4, cudaMemcpyDeviceToHost), "download");
    double worst = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double scale = std::fabs(ref[i]) + 1e-6;
        worst = std::fmax(worst, std::fabs((double) got[i] - ref[i]) / scale);
    }
    const bool ok = worst < 1e-5;
    std::printf("moe_shared_init T=%lld: worst relative error %.2e %s\n", (long long) T, worst, ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
    cudaFree(d_sh);
    cudaFree(d_sg);
    cudaFree(d_acc);
}

// rows: how many expert rows the group has; tokens: how many super-chunk tokens exist; each row belongs to a token, a token
// may own several rows of the group (an entry's rows are in token order, a token has up to 8 routed experts)
void check_scatter(int64_t tokens, int64_t rows, int max_per_tok, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, (int) tokens - 1);
    // assign rows to tokens, at most max_per_tok per token
    std::vector<int> per((size_t) tokens, 0);
    std::vector<int32_t> row_tok;
    while ((int64_t) row_tok.size() < rows) {
        const int t = pick(g);
        if (per[(size_t) t] >= max_per_tok) continue;
        ++per[(size_t) t];
        row_tok.push_back(t);
    }
    // the CSR the engine builds: unique tokens in order of first appearance, each token's rows in row order
    std::vector<int32_t> u_tok, u_off, u_rows(rows);
    std::vector<int> slot((size_t) tokens, -1);
    for (int32_t r = 0; r < (int32_t) rows; ++r) {
        const int t = row_tok[(size_t) r];
        if (slot[(size_t) t] < 0) { slot[(size_t) t] = (int) u_tok.size(); u_tok.push_back(t); u_off.push_back(0); }
        ++u_off[(size_t) slot[(size_t) t]];
    }
    const int64_t nu = (int64_t) u_tok.size();
    std::vector<int32_t> fillp((size_t) nu);
    int32_t acc_n = 0;
    for (int64_t i = 0; i < nu; ++i) { const int32_t c = u_off[(size_t) i]; u_off[(size_t) i] = acc_n; fillp[(size_t) i] = acc_n; acc_n += c; }
    u_off.push_back((int32_t) rows);
    std::vector<float> u_w(rows);
    std::vector<float> w_row((size_t) rows);
    for (auto& x : w_row) x = std::fabs(nd(g)) * 0.2f;
    for (int32_t r = 0; r < (int32_t) rows; ++r) {
        const int32_t p = fillp[(size_t) slot[(size_t) row_tok[(size_t) r]]]++;
        u_rows[(size_t) p] = r;
        u_w[(size_t) p] = w_row[(size_t) r];
    }
    std::vector<float> Dm((size_t) rows * N), acc0((size_t) tokens * N);
    for (auto& x : Dm) x = nd(g);
    for (auto& x : acc0) x = nd(g);
    // host reference, the kernel's order: s = fma chain over the token's rows, then acc += s
    std::vector<float> ref = acc0;
    for (int64_t u = 0; u < nu; ++u)
        for (int d = 0; d < N; ++d) {
            float s = 0.0f;
            for (int32_t j = u_off[(size_t) u]; j < u_off[(size_t) u + 1]; ++j)
                s = std::fma(u_w[(size_t) j], Dm[(size_t) u_rows[(size_t) j] * N + d], s);
            ref[(size_t) u_tok[(size_t) u] * N + d] += s;
        }
    float *d_Dm = dalloc<float>(Dm.size()), *d_acc = dalloc<float>(acc0.size()), *d_w = dalloc<float>(u_w.size());
    int32_t *d_ut = dalloc<int32_t>(u_tok.size()), *d_uo = dalloc<int32_t>(u_off.size()), *d_ur = dalloc<int32_t>(u_rows.size());
    up(d_Dm, Dm);
    up(d_w, u_w);
    up(d_ut, u_tok);
    up(d_uo, u_off);
    up(d_ur, u_rows);
    std::vector<float> got1(acc0.size()), got2(acc0.size());
    for (int run = 0; run < 2; ++run) {
        up(d_acc, acc0);
        strata::prefill::moe_scatter_add(d_Dm, d_ut, d_uo, d_ur, d_w, nu, d_acc, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy((run ? got2 : got1).data(), d_acc, acc0.size() * 4, cudaMemcpyDeviceToHost), "download");
    }
    size_t diff = 0, diff_runs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        diff += std::memcmp(&ref[i], &got1[i], 4) != 0;
        diff_runs += std::memcmp(&got1[i], &got2[i], 4) != 0;
    }
    const bool ok = diff == 0 && diff_runs == 0;
    std::printf("moe_scatter_add tokens=%lld rows=%lld (<= %d per token, %lld tokens in the group): %zu values differ from the host "
                "chain, %zu differ between two launches %s\n", (long long) tokens, (long long) rows, max_per_tok, (long long) nu,
                diff, diff_runs, ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
    cudaFree(d_Dm);
    cudaFree(d_acc);
    cudaFree(d_w);
    cudaFree(d_ut);
    cudaFree(d_uo);
    cudaFree(d_ur);
}

#if !defined(__HIPCC__)
void check_write_tok(int64_t T, int64_t ldx, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> R0((size_t) T * D), bo((size_t) T * N), inj((size_t) T * HC), wn((size_t) D);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (auto& x : R0) x = nd(g);
    for (auto& x : bo) x = nd(g) * 0.5f;
    for (auto& x : inj) x = nd(g) * 2.0f;
    for (auto& x : wn) x = 0.5f + 0.25f * nd(g);
    for (auto& x : wi) x = f32_to_bf16_host(nd(g) * 0.2f);
    const float eps = 1e-6f;

    float *d_Rref = dalloc<float>(R0.size()), *d_R1 = dalloc<float>(R0.size()), *d_R2 = dalloc<float>(R0.size());
    float *d_bo = dalloc<float>(bo.size()), *d_inj = dalloc<float>(inj.size()), *d_wn = dalloc<float>(wn.size());
    uint16_t* d_wi = dalloc<uint16_t>(wi.size());
    float *d_rs_ref = dalloc<float>((size_t) T * HC), *d_rs1 = dalloc<float>((size_t) T * HC), *d_rs2 = dalloc<float>((size_t) T * HC);
    uint16_t *d_x_ref = dalloc<uint16_t>((size_t) T * ldx), *d_x1 = dalloc<uint16_t>((size_t) T * ldx), *d_x2 = dalloc<uint16_t>((size_t) T * ldx);
    float *d_in1 = dalloc<float>((size_t) T * HC), *d_in2 = dalloc<float>((size_t) T * HC);

    up(d_Rref, R0); up(d_R1, R0); up(d_R2, R0);
    up(d_bo, bo); up(d_inj, inj); up(d_wn, wn); up(d_wi, wi);
    cudaMemset(d_x_ref, 0, (size_t) T * ldx * 2);
    cudaMemset(d_x1, 0, (size_t) T * ldx * 2);
    cudaMemset(d_x2, 0, (size_t) T * ldx * 2);

    // Reference: separate gr_write + gr_norm_rs
    strata::prefill::gr_write(d_Rref, d_bo, d_inj, HC, T, nullptr);
    strata::prefill::gr_norm_rs(d_Rref, d_wn, eps, d_rs_ref, d_x_ref, T, nullptr, nullptr, ldx, false);
    // 1-block tok via gr_write_norm_rs
    strata::prefill::gr_write_norm_rs(d_R1, d_bo, d_inj, HC, d_wn, eps, d_rs1, d_x1, T, nullptr, nullptr, ldx, false);
    // 1-block tok + inject (run twice for determinism)
    const bool ok_i1 = strata::prefill::gr_write_norm_rs_inject(
        d_R2, d_bo, d_inj, HC, d_wn, d_wi, eps, d_rs2, d_x2, d_in1, T, nullptr, nullptr, ldx, false);
    std::vector<float> R_ref(R0.size()), R1(R0.size()), R2(R0.size());
    std::vector<float> rs_ref((size_t) T * HC), rs1((size_t) T * HC), rs2((size_t) T * HC);
    std::vector<uint16_t> x_ref((size_t) T * ldx), x1((size_t) T * ldx), x2((size_t) T * ldx);
    std::vector<float> in1((size_t) T * HC), in2((size_t) T * HC);
    ck(cudaDeviceSynchronize(), "write_tok sync1");
    ck(cudaMemcpy(R_ref.data(), d_Rref, R0.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(R1.data(), d_R1, R0.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(R2.data(), d_R2, R0.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(rs_ref.data(), d_rs_ref, rs_ref.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(rs1.data(), d_rs1, rs1.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(rs2.data(), d_rs2, rs2.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(x_ref.data(), d_x_ref, x_ref.size() * 2, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(x1.data(), d_x1, x1.size() * 2, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(x2.data(), d_x2, x2.size() * 2, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(in1.data(), d_in1, in1.size() * 4, cudaMemcpyDeviceToHost), "dl");

    up(d_R2, R0);
    const bool ok_i2 = strata::prefill::gr_write_norm_rs_inject(
        d_R2, d_bo, d_inj, HC, d_wn, d_wi, eps, d_rs2, d_x2, d_in2, T, nullptr, nullptr, ldx, false);
    ck(cudaDeviceSynchronize(), "write_tok sync2");
    ck(cudaMemcpy(in2.data(), d_in2, in2.size() * 4, cudaMemcpyDeviceToHost), "dl");

    const bool bit_tok = std::memcmp(R_ref.data(), R1.data(), R0.size() * 4) == 0 &&
                         std::memcmp(rs_ref.data(), rs1.data(), rs_ref.size() * 4) == 0 &&
                         std::memcmp(x_ref.data(), x1.data(), x_ref.size() * 2) == 0;
    const bool bit_inj = ok_i1 && ok_i2 &&
                         std::memcmp(R_ref.data(), R2.data(), R0.size() * 4) == 0 &&
                         std::memcmp(rs_ref.data(), rs2.data(), rs_ref.size() * 4) == 0 &&
                         std::memcmp(x_ref.data(), x2.data(), x_ref.size() * 2) == 0 &&
                         std::memcmp(in1.data(), in2.data(), in1.size() * 4) == 0;
    double max_err = 0.0, max_val = 0.0;
    const int64_t check_T = T;
    for (int64_t t = 0; t < check_T; ++t) {
        for (int j = 0; j < HC; ++j) {
            double acc = 0.0;
            for (int k = 0; k < D; ++k)
                acc += (double) bf16_to_f32_host(x_ref[(size_t) t * ldx + k]) * (double) bf16_to_f32_host(wi[(size_t) j * D + k]);
            max_err = std::max(max_err, std::fabs((double) in1[(size_t) t * HC + j] - acc));
            max_val = std::max(max_val, std::fabs(acc));
        }
    }
    const double rel = max_err / std::max(max_val, 1e-30);
    const bool ok = bit_tok && bit_inj && rel < 1e-5;
    std::printf("gr_write_tok+inj T=%-5lld ldx=%-5lld: bit_tok=%d bit_inj=%d inj_rel=%.2e %s\n",
                (long long) T, (long long) ldx, (int) bit_tok, (int) bit_inj, rel, ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;

    cudaFree(d_Rref); cudaFree(d_R1); cudaFree(d_R2); cudaFree(d_bo); cudaFree(d_inj); cudaFree(d_wn); cudaFree(d_wi);
    cudaFree(d_rs_ref); cudaFree(d_rs1); cudaFree(d_rs2); cudaFree(d_x_ref); cudaFree(d_x1); cudaFree(d_x2);
    cudaFree(d_in1); cudaFree(d_in2);
}

void check_combine_write(int64_t T, int64_t ldx, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int64_t rows = T * KU;
    std::vector<float> Dm_f32((size_t) rows * N);
    for (size_t i = 0; i < Dm_f32.size(); ++i) Dm_f32[i] = nd(g) * 0.5f;
    std::vector<int32_t> slot((size_t) rows);
    for (int64_t i = 0; i < rows; ++i) slot[(size_t) i] = (int32_t) i;
    std::shuffle(slot.begin(), slot.end(), g);
    std::vector<float> mw((size_t) rows), shared((size_t) T * N), sg((size_t) T);
    std::vector<float> R0((size_t) T * D), inj((size_t) T * HC), wn((size_t) D);
    std::vector<uint16_t> wi((size_t) HC * D);
    for (auto& x : mw) x = std::fabs(nd(g)) * 0.2f;
    for (auto& x : shared) x = nd(g) * 0.5f;
    for (auto& x : sg) x = nd(g) * 2.0f;
    for (auto& x : R0) x = nd(g);
    for (auto& x : inj) x = nd(g) * 2.0f;
    for (auto& x : wn) x = 0.5f + 0.25f * nd(g);
    for (auto& x : wi) x = f32_to_bf16_host(nd(g) * 0.2f);
    const float eps = 1e-6f;

    float *d_Dm32 = dalloc<float>(Dm_f32.size()), *d_mw = dalloc<float>(mw.size());
    int32_t* d_slot = dalloc<int32_t>(slot.size());
    float *d_sh = dalloc<float>(shared.size()), *d_sg = dalloc<float>(sg.size());
    float *d_bo_ref = dalloc<float>(shared.size());
    float *d_Rref = dalloc<float>(R0.size()), *d_R1 = dalloc<float>(R0.size()), *d_R2 = dalloc<float>(R0.size());
    float *d_inj = dalloc<float>(inj.size()), *d_wn = dalloc<float>(wn.size());
    uint16_t* d_wi = dalloc<uint16_t>(wi.size());
    float *d_rs_ref = dalloc<float>((size_t) T * HC), *d_rs1 = dalloc<float>((size_t) T * HC), *d_rs2 = dalloc<float>((size_t) T * HC);
    uint16_t *d_x_ref = dalloc<uint16_t>((size_t) T * ldx), *d_x1 = dalloc<uint16_t>((size_t) T * ldx), *d_x2 = dalloc<uint16_t>((size_t) T * ldx);
    float *d_in1 = dalloc<float>((size_t) T * HC), *d_in2 = dalloc<float>((size_t) T * HC);

    up(d_Dm32, Dm_f32);
    up(d_slot, slot); up(d_mw, mw); up(d_sh, shared); up(d_sg, sg);
    up(d_Rref, R0); up(d_R1, R0); up(d_R2, R0);
    up(d_inj, inj); up(d_wn, wn); up(d_wi, wi);
    cudaMemset(d_x_ref, 0, (size_t) T * ldx * 2);
    cudaMemset(d_x1, 0, (size_t) T * ldx * 2);
    cudaMemset(d_x2, 0, (size_t) T * ldx * 2);

    strata::prefill::moe_combine(d_Dm32, d_slot, d_mw, d_sh, d_sg, d_bo_ref, T, nullptr);
    strata::prefill::gr_write(d_Rref, d_bo_ref, d_inj, HC, T, nullptr);
    strata::prefill::gr_norm_rs(d_Rref, d_wn, eps, d_rs_ref, d_x_ref, T, nullptr, nullptr, ldx, false);

    const bool ok1 = strata::prefill::gr_combine_f32_write_norm_rs(
        d_R1, d_Dm32, d_slot, d_mw, d_sh, d_sg, d_inj, HC, d_wn, eps, d_rs1, d_x1, T, nullptr, nullptr, ldx, false);
    const bool ok2 = strata::prefill::gr_combine_f32_write_norm_rs_inject(
        d_R2, d_Dm32, d_slot, d_mw, d_sh, d_sg, d_inj, HC, d_wn, d_wi, eps, d_rs2, d_x2, d_in1, T, nullptr, nullptr, ldx, false);
    ck(cudaDeviceSynchronize(), "combine_write sync1");

    std::vector<float> R_ref(R0.size()), R1(R0.size()), R2(R0.size());
    std::vector<float> rs_ref((size_t) T * HC), rs1((size_t) T * HC), rs2((size_t) T * HC);
    std::vector<uint16_t> x_ref((size_t) T * ldx), x1((size_t) T * ldx), x2((size_t) T * ldx);
    std::vector<float> in1((size_t) T * HC), in2((size_t) T * HC);
    ck(cudaMemcpy(R_ref.data(), d_Rref, R0.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(R1.data(), d_R1, R0.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(R2.data(), d_R2, R0.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(rs_ref.data(), d_rs_ref, rs_ref.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(rs1.data(), d_rs1, rs1.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(rs2.data(), d_rs2, rs2.size() * 4, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(x_ref.data(), d_x_ref, x_ref.size() * 2, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(x1.data(), d_x1, x1.size() * 2, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(x2.data(), d_x2, x2.size() * 2, cudaMemcpyDeviceToHost), "dl");
    ck(cudaMemcpy(in1.data(), d_in1, in1.size() * 4, cudaMemcpyDeviceToHost), "dl");

    up(d_R2, R0);
    const bool ok3 = strata::prefill::gr_combine_f32_write_norm_rs_inject(
        d_R2, d_Dm32, d_slot, d_mw, d_sh, d_sg, d_inj, HC, d_wn, d_wi, eps, d_rs2, d_x2, d_in2, T, nullptr, nullptr, ldx, false);
    ck(cudaDeviceSynchronize(), "combine_write sync2");
    ck(cudaMemcpy(in2.data(), d_in2, in2.size() * 4, cudaMemcpyDeviceToHost), "dl");

    const bool bit1 = ok1 &&
                      std::memcmp(R_ref.data(), R1.data(), R0.size() * 4) == 0 &&
                      std::memcmp(rs_ref.data(), rs1.data(), rs_ref.size() * 4) == 0 &&
                      std::memcmp(x_ref.data(), x1.data(), x_ref.size() * 2) == 0;
    const bool bit2 = ok2 && ok3 &&
                      std::memcmp(R_ref.data(), R2.data(), R0.size() * 4) == 0 &&
                      std::memcmp(rs_ref.data(), rs2.data(), rs_ref.size() * 4) == 0 &&
                      std::memcmp(x_ref.data(), x2.data(), x_ref.size() * 2) == 0 &&
                      std::memcmp(in1.data(), in2.data(), in1.size() * 4) == 0;
    double max_err = 0.0, max_val = 0.0;
    for (int64_t t = 0; t < T; ++t) {
        for (int j = 0; j < HC; ++j) {
            double acc = 0.0;
            for (int k = 0; k < D; ++k)
                acc += (double) bf16_to_f32_host(x_ref[(size_t) t * ldx + k]) * (double) bf16_to_f32_host(wi[(size_t) j * D + k]);
            max_err = std::max(max_err, std::fabs((double) in1[(size_t) t * HC + j] - acc));
            max_val = std::max(max_val, std::fabs(acc));
        }
    }
    const double rel = max_err / std::max(max_val, 1e-30);
    const bool ok = bit1 && bit2 && rel < 1e-5;
    std::printf("gr_combine_write[f32 ] T=%-5lld ldx=%-5lld: bit=%d bit_inj=%d inj_rel=%.2e %s\n",
                (long long) T, (long long) ldx, (int) bit1, (int) bit2, rel, ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;

    cudaFree(d_Dm32); cudaFree(d_mw); cudaFree(d_slot); cudaFree(d_sh); cudaFree(d_sg);
    cudaFree(d_bo_ref); cudaFree(d_Rref); cudaFree(d_R1); cudaFree(d_R2); cudaFree(d_inj);
    cudaFree(d_wn); cudaFree(d_wi); cudaFree(d_rs_ref); cudaFree(d_rs1); cudaFree(d_rs2);
    cudaFree(d_x_ref); cudaFree(d_x1); cudaFree(d_x2); cudaFree(d_in1); cudaFree(d_in2);
}

void bench_combine_write(int64_t T) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto med = [&](auto fn) {
        std::vector<float> ts;
        for (int i = 0; i < 23; ++i) {
            cudaEventRecord(e0); fn(); cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
            if (i >= 3) ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };
    const int64_t rows = T * KU;
    const int64_t ldx = D + 64;
    std::vector<int32_t> slot((size_t) rows);
    for (int64_t i = 0; i < rows; ++i) slot[(size_t) i] = (int32_t) i;
    std::mt19937 g(42);
    std::shuffle(slot.begin(), slot.end(), g);
    float *d_Dm = dalloc<float>((size_t) rows * N);
    int32_t* d_slot = dalloc<int32_t>((size_t) rows);
    float *d_mw = dalloc<float>((size_t) rows), *d_sh = dalloc<float>((size_t) T * N), *d_sg = dalloc<float>((size_t) T);
    float *d_bo = dalloc<float>((size_t) T * N), *d_R = dalloc<float>((size_t) T * D);
    float *d_inj = dalloc<float>((size_t) T * HC), *d_in_out = dalloc<float>((size_t) T * HC);
    float *d_wn = dalloc<float>((size_t) D), *d_rs = dalloc<float>((size_t) T * HC);
    uint16_t *d_wi = dalloc<uint16_t>((size_t) HC * D), *d_x = dalloc<uint16_t>((size_t) T * ldx);
    up(d_slot, slot);
    cudaMemset(d_Dm, 0, (size_t) rows * N * 4);
    cudaMemset(d_mw, 0, (size_t) rows * 4);
    cudaMemset(d_sh, 0, (size_t) T * N * 4);
    cudaMemset(d_sg, 0, (size_t) T * 4);
    cudaMemset(d_bo, 0, (size_t) T * N * 4);
    cudaMemset(d_R, 0, (size_t) T * D * 4);
    cudaMemset(d_inj, 0, (size_t) T * HC * 4);
    cudaMemset(d_wn, 0, (size_t) D * 4);
    cudaMemset(d_wi, 0, (size_t) HC * D * 2);

    const float t_unfused = med([&] {
        strata::prefill::moe_combine(d_Dm, d_slot, d_mw, d_sh, d_sg, d_bo, T, nullptr);
        strata::prefill::gr_write_norm_rs(d_R, d_bo, d_inj, HC, d_wn, 1e-6f, d_rs, d_x, T, nullptr, nullptr, ldx, false);
    });
    const float t_f32 = med([&] {
        strata::prefill::gr_combine_f32_write_norm_rs(d_R, d_Dm, d_slot, d_mw, d_sh, d_sg, d_inj, HC, d_wn, 1e-6f, d_rs, d_x, T, nullptr, nullptr, ldx, false);
    });
    const float t_f32_inj = med([&] {
        strata::prefill::gr_combine_f32_write_norm_rs_inject(d_R, d_Dm, d_slot, d_mw, d_sh, d_sg, d_inj, HC, d_wn, d_wi, 1e-6f, d_rs, d_x, d_in_out, T, nullptr, nullptr, ldx, false);
    });
    const float t_attn = med([&] {
        strata::prefill::gr_write_norm_rs(d_R, d_bo, d_inj, HC, d_wn, 1e-6f, d_rs, d_x, T, nullptr, nullptr, ldx, false);
    });
    const float t_attn_inj = med([&] {
        strata::prefill::gr_write_norm_rs_inject(d_R, d_bo, d_inj, HC, d_wn, d_wi, 1e-6f, d_rs, d_x, d_in_out, T, nullptr, nullptr, ldx, false);
    });
    std::printf("  T=%-6lld combine+write: unfused %.3f / f32 %.3f (%.2fx) / f32+inj %.3f (%.2fx) | attn_write: tok %.3f / +inj %.3f ms\n",
                (long long) T, t_unfused, t_f32, t_unfused / t_f32, t_f32_inj, t_unfused / t_f32_inj, t_attn, t_attn_inj);
    cudaFree(d_Dm); cudaFree(d_slot); cudaFree(d_mw); cudaFree(d_sh); cudaFree(d_sg);
    cudaFree(d_bo); cudaFree(d_R); cudaFree(d_inj); cudaFree(d_in_out); cudaFree(d_wn); cudaFree(d_rs);
    cudaFree(d_wi); cudaFree(d_x);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") do_bench = true;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    std::mt19937 g(7);
    check_shared_init(1, g);
    check_shared_init(512, g);
    check_shared_init(2049, g);
    check_scatter(512, 1, 8, 1);        // one row
    check_scatter(512, 700, 8, 2);      // a group inside one sub-chunk
    check_scatter(4096, 5000, 8, 3);    // several sub-chunks of a super-chunk
    check_scatter(8192, 8192, 1, 4);    // every token once
    check_scatter(300, 2400, 8, 5);     // every token at its limit
#if !defined(__HIPCC__)
    check_write_tok(64, D, 11);
    check_write_tok(513, D, 12);
    check_write_tok(513, D + 64, 13);
    check_write_tok(2048, D + 64, 14);
    check_combine_write(64, D, 21);
    check_combine_write(513, D + 64, 22);
    check_combine_write(2048, D + 64, 23);
    if (do_bench) {
        std::printf("--bench: K9-C2 fused MoE combine + HC write + inject (medians of 20 runs)\n");
        for (const int64_t T : {2048, 8192, 16384}) bench_combine_write(T);
    }
#endif
    std::printf(fails == 0 ? "PASS\n" : "FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}
