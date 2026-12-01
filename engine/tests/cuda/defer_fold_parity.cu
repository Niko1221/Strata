// tests/cuda/defer_fold_parity.cu - pancake STRATA_VERIFY_DEFER_CPU: the late fold of a layer's CPU expert rows (kernels::defer_add_rows,
// with copy_rows_from_mapped and fill_zero as record_window uses them) against a host reference, and deferred against not deferred.
// Synthetic data, no model.  Exit 0 pass, 1 fail, 77 no CUDA device.
//
//   A. kernel vs host reference (core/defer_fold.hpp fold_token): the same fma sequence, so the two differ only by __expf vs std::exp
//      in the pending write's coefficient (a few ulp).  Bound: |gpu - ref| <= 1e-5 + 4e-6 * |ref|.
//   B. deferred vs not deferred.  Not deferred: the layer's combine sums shared + every routed row, the pending write adds it once:
//      R + gw * (shared + sum_all w_j * row_j) (double precision here).  Deferred: the combine sums shared + the GPU's rows (the CPU rows
//      are zeros: fill_zero), its pending write goes first (float, as the next layer's read applies it), then the late fold adds the CPU
//      rows (copy_rows_from_mapped zeroes the GPU rows, defer_add_rows).  The two are the same sum in another order: bound
//      |deferred - exact| <= 1e-5 * (1 + |exact|) over rows of magnitude up to ~8 (float accumulation of 10 products, two roundings).
//   C. copy_rows_from_mapped leaves no stale value of a GPU row in the fold: the mapped buffer holds NaN where the host never wrote.
//   D. the finite check (STRATA_VERIFY_DEFER_CHECK): clean data leaves the record empty; a NaN row value, a NaN weight and an Inf
//      residual are each recorded with the right layer, kind, token, entry or stream, column.
//   E. fill_zero writes +0.0 over NaN.
#include "strata/core/defer_fold.hpp"
#include "strata/core/defer_rank.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace df = strata::core::defer_fold;
using strata::kernels::copy_rows_from_mapped;
using strata::kernels::defer_add_rows;
using strata::kernels::fill_zero;

namespace {

bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

template <typename T> T* dmalloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, n * sizeof(T)) != cudaSuccess) return nullptr;
    return p;
}
template <typename T> bool up(T* d, const std::vector<T>& h) {
    return ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
template <typename T> bool down(std::vector<T>& h, const T* d) {
    return ck(cudaMemcpy(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost), "download");
}

constexpr int N = 2560, K = 10, HC = 4, T = 6;

int g_fail = 0;
void expect(bool c, const char* what) {
    if (!c) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("defer_fold_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(222);
    std::uniform_real_distribution<float> val(-2.0f, 2.0f), wgt(0.0f, 0.25f), inj(-3.0f, 3.0f), res(-4.0f, 4.0f);
    std::vector<float> parts((size_t) T * K * N), w((size_t) T * K), inject((size_t) T * HC), R0((size_t) T * HC * N), shared((size_t) T * N);
    for (auto& v : parts) v = val(rng);
    for (auto& v : w) v = wgt(rng);
    for (auto& v : inject) v = inj(rng);
    for (auto& v : R0) v = res(rng);
    for (auto& v : shared) v = val(rng);

    float *d_parts = dmalloc<float>(parts.size()), *d_w = dmalloc<float>(w.size()), *d_inj = dmalloc<float>(inject.size()),
          *d_R = dmalloc<float>(R0.size()), *d_def = dmalloc<float>(parts.size()), *d_ym = dmalloc<float>(parts.size());
    int32_t* d_fin = dmalloc<int32_t>(df::kFinWords);
    int32_t *d_hit_rows = dmalloc<int32_t>((size_t) T * K + 1), *d_hit_count = dmalloc<int32_t>(1);
    if (!d_parts || !d_w || !d_inj || !d_R || !d_def || !d_ym || !d_fin || !d_hit_rows || !d_hit_count) {
        std::printf("FAIL: allocation\n");
        return 1;
    }
    bool ok = up(d_parts, parts) && up(d_w, w) && up(d_inj, inject);

    // ---- A: kernel against the host reference
    {
        std::vector<float> ref = R0, got(R0.size());
        for (int t = 0; t < T; ++t)
            df::fold_token(&parts[(size_t) t * K * N], &w[(size_t) t * K], &inject[(size_t) t * HC], &ref[(size_t) t * HC * N], N, K, HC);
        ok = ok && up(d_R, R0);
        defer_add_rows(d_parts, d_w, d_inj, d_R, N, K, HC, T, nullptr, 0, nullptr);
        ok = ok && ck(cudaDeviceSynchronize(), "A sync") && down(got, d_R);
        double worst = 0.0;
        bool within = true;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = std::fabs((double) got[i] - (double) ref[i]);
            const double lim = 1e-5 + 4e-6 * std::fabs((double) ref[i]);
            if (d > worst) worst = d;
            if (!(d <= lim)) within = false;
        }
        std::printf("A: kernel vs host reference, max abs diff %.3g (bound 1e-5 + 4e-6 |ref|)\n", worst);
        expect(within, "A: kernel within the bound of the host reference");
    }

    // ---- B: deferred against not deferred, with a plan that gives some entries to the GPU (hit rows) and the rest to the CPU
    {
        // entries i = t*K + j; every third entry of each token is a GPU row (the pool leaves its mapped row unwritten: NaN here, C below)
        std::vector<int32_t> hit_rows;
        std::vector<char> is_gpu((size_t) T * K, 0);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < K; ++j)
                if (j % 3 == 1) { hit_rows.push_back(t * K + j); is_gpu[(size_t) t * K + j] = 1; }
        std::vector<float> ym = parts;   // what the pool wrote: the CPU entries' rows; the GPU entries' rows stay unwritten (NaN)
        const float nan = std::nanf("");
        for (size_t e = 0; e < is_gpu.size(); ++e)
            if (is_gpu[e]) for (int d = 0; d < N; ++d) ym[e * N + d] = nan;
        const int32_t count = (int32_t) hit_rows.size();
        std::vector<int32_t> hr = hit_rows;
        hr.resize((size_t) T * K + 1, 0);
        ok = ok && up(d_ym, ym) && up(d_hit_rows, hr) &&
             ck(cudaMemcpy(d_hit_count, &count, 4, cudaMemcpyHostToDevice), "count");

        // exact: R + gw * (shared + sum_all w_j * row_j), double
        std::vector<double> exact(R0.size());
        std::vector<float> R_def = R0;
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < N; ++d) {
                double s_all = (double) shared[(size_t) t * N + d];
                float s_gpu = shared[(size_t) t * N + d];   // the deferred layer's combine: shared + the GPU's rows, float
                for (int j = 0; j < K; ++j) {
                    const double term = (double) w[(size_t) t * K + j] * (double) parts[((size_t) t * K + j) * N + d];
                    s_all += term;
                    if (is_gpu[(size_t) t * K + j]) s_gpu = std::fma(parts[((size_t) t * K + j) * N + d], w[(size_t) t * K + j], s_gpu);
                }
                for (int c = 0; c < HC; ++c) {
                    const size_t idx = ((size_t) t * HC + c) * N + d;
                    const double gw = 2.0 / (1.0 + std::exp(-(double) inject[(size_t) t * HC + c] / HC));
                    exact[idx] = (double) R0[idx] + gw * s_all;
                    R_def[idx] = std::fma(s_gpu, df::write_coef(inject[(size_t) t * HC + c], HC), R0[idx]);   // the pending write, first
                }
            }
        }
        // the late fold on the card: stale-proof copy of the CPU rows, then the add on top of R_def
        ok = ok && up(d_R, R_def);
        copy_rows_from_mapped(d_def, d_ym, (int64_t) T * K, N, d_hit_rows, d_hit_count, nullptr);
        defer_add_rows(d_def, d_w, d_inj, d_R, N, K, HC, T, nullptr, 0, nullptr);
        std::vector<float> got(R0.size());
        ok = ok && ck(cudaDeviceSynchronize(), "B sync") && down(got, d_R);
        double worst = 0.0, worst_rel = 0.0;
        bool within = true, finite = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) finite = false;
            const double d = std::fabs((double) got[i] - exact[i]);
            const double lim = 1e-5 * (1.0 + std::fabs(exact[i]));
            if (d > worst) worst = d;
            if (d / (1.0 + std::fabs(exact[i])) > worst_rel) worst_rel = d / (1.0 + std::fabs(exact[i]));
            if (!(d <= lim)) within = false;
        }
        std::printf("B: deferred vs exact (not deferred), max abs diff %.3g, max diff/(1+|exact|) %.3g (bound 1e-5)\n", worst, worst_rel);
        expect(finite, "B/C: no non-finite value in the folded residual (the GPU rows' stale NaN never reaches the fold)");
        expect(within, "B: deferred within the bound of not deferred");
    }

    // ---- D: the finite check
    {
        std::vector<int32_t> rec(df::kFinWords, 0), zero(df::kFinWords, 0);
        // D1: clean data, the record stays empty
        ok = ok && up(d_fin, zero) && up(d_R, R0);
        defer_add_rows(d_parts, d_w, d_inj, d_R, N, K, HC, T, d_fin, 7, nullptr);
        ok = ok && ck(cudaDeviceSynchronize(), "D1 sync") && down(rec, d_fin);
        expect(!df::fin_found(rec.data()), "D1: clean data leaves the record empty");
        // D2: a NaN CPU row value at token 3, entry 5, column 1234
        std::vector<float> bad = parts;
        bad[((size_t) 3 * K + 5) * N + 1234] = std::nanf("");
        ok = ok && up(d_def, bad) && up(d_fin, zero) && up(d_R, R0);
        defer_add_rows(d_def, d_w, d_inj, d_R, N, K, HC, T, d_fin, 7, nullptr);
        ok = ok && ck(cudaDeviceSynchronize(), "D2 sync") && down(rec, d_fin);
        expect(df::fin_found(rec.data()) && rec[df::kFinLayer] == 7 && rec[df::kFinKind] == df::kFinRows &&
                   rec[df::kFinToken] == 3 && rec[df::kFinIndex] == 5 && rec[df::kFinColumn] == 1234 && std::isnan(df::fin_value(rec.data())),
               "D2: a NaN row value is recorded (layer 7, rows, token 3, entry 5, column 1234)");
        // D3: a NaN routing weight at token 2, entry 8
        std::vector<float> badw = w;
        badw[(size_t) 2 * K + 8] = std::nanf("");
        ok = ok && up(d_w, badw) && up(d_fin, zero) && up(d_R, R0);
        defer_add_rows(d_parts, d_w, d_inj, d_R, N, K, HC, T, d_fin, 9, nullptr);
        ok = ok && ck(cudaDeviceSynchronize(), "D3 sync") && down(rec, d_fin);
        expect(df::fin_found(rec.data()) && rec[df::kFinLayer] == 9 && (rec[df::kFinKind] == df::kFinWeights || rec[df::kFinKind] == df::kFinResidual) &&
                   rec[df::kFinToken] == 2,
               "D3: a NaN routing weight is recorded for token 2 (as the weight, or as the residual it poisons)");
        // D4: finite rows and weights, an infinite residual in token 1, stream 2, column 99
        std::vector<float> infR = R0;
        infR[((size_t) 1 * HC + 2) * N + 99] = INFINITY;
        ok = ok && up(d_w, w) && up(d_fin, zero) && up(d_R, infR);
        defer_add_rows(d_parts, d_w, d_inj, d_R, N, K, HC, T, d_fin, 4, nullptr);
        ok = ok && ck(cudaDeviceSynchronize(), "D4 sync") && down(rec, d_fin);
        expect(df::fin_found(rec.data()) && rec[df::kFinLayer] == 4 && rec[df::kFinKind] == df::kFinResidual && rec[df::kFinToken] == 1 &&
                   rec[df::kFinIndex] == 2 && rec[df::kFinColumn] == 99 && std::isinf(df::fin_value(rec.data())),
               "D4: an infinite residual is recorded (layer 4, residual, token 1, stream 2, column 99)");
        std::printf("D: finite check records NaN row, NaN weight, Inf residual; clean data leaves it empty\n");
    }

    // ---- E: fill_zero
    {
        std::vector<float> nanv((size_t) T * K * N, std::nanf("")), z(nanv.size(), 1.0f);
        ok = ok && up(d_def, nanv);
        fill_zero(d_def, (long long) nanv.size(), nullptr);
        ok = ok && ck(cudaDeviceSynchronize(), "E sync") && down(z, d_def);
        bool zeros = true;
        for (float v : z) if (std::memcmp(&v, "\0\0\0\0", 4) != 0) { zeros = false; break; }
        expect(zeros, "E: fill_zero writes +0.0 over NaN");
        std::printf("E: fill_zero\n");
    }

    // ---- F: copy_rows_by_weight (the split of STRATA_VERIFY_DEFER_CPU_BELOW / _TOP) against the host rule defer_heavy_entry, with tied weights
    {
        std::vector<float> ww((size_t) T * K);
        for (auto& v : ww) v = 0.02f * (float) (rng() % 12);   // a coarse grid: ties are common
        std::vector<int32_t> hr(1, 0);
        const int32_t zero_count = 0;
        float *d_ww = dmalloc<float>(ww.size());
        bool okf = d_ww != nullptr && up(d_ww, ww) && up(d_ym, parts) && up(d_hit_rows, hr) &&
                   ck(cudaMemcpy(d_hit_count, &zero_count, 4, cudaMemcpyHostToDevice), "count0");
        for (int top : {0, 2}) {
            for (int take_heavy = 0; take_heavy <= 1; ++take_heavy) {
                std::vector<float> got(parts.size());
                strata::kernels::copy_rows_by_weight(d_def, d_ym, (int64_t) T * K, N, d_hit_rows, d_hit_count, d_ww, 0.1f, take_heavy != 0, nullptr,
                                                     K, top);
                okf = okf && ck(cudaDeviceSynchronize(), "F sync") && down(got, d_def);
                bool good = okf;
                for (int e = 0; good && e < T * K; ++e) {
                    const bool h = strata::core::defer_heavy_entry(ww.data(), e, K, 0.1f, top);
                    const bool copied = h == (take_heavy != 0);
                    for (int d = 0; d < N; ++d)
                        if (got[(size_t) e * N + d] != (copied ? parts[(size_t) e * N + d] : 0.0f)) { good = false; break; }
                }
                char what[96];
                std::snprintf(what, sizeof what, "F: copy_rows_by_weight top=%d take_heavy=%d equals the host rule", top, take_heavy);
                expect(good, what);
            }
        }
        std::printf("F: copy_rows_by_weight against defer_heavy_entry (top 0 and 2, tied weights)\n");
        cudaFree(d_ww);
    }

    cudaFree(d_parts); cudaFree(d_w); cudaFree(d_inj); cudaFree(d_R); cudaFree(d_def); cudaFree(d_ym); cudaFree(d_fin);
    cudaFree(d_hit_rows); cudaFree(d_hit_count);
    if (!ok) { std::printf("defer_fold_parity: a CUDA call failed\n"); return 1; }
    if (g_fail != 0) { std::printf("defer_fold_parity: %d check(s) FAILED\n", g_fail); return 1; }
    std::printf("defer_fold_parity: PASS\n");
    return 0;
}
