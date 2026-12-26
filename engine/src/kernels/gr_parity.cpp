// src/kernels/gr_parity.cpp - P2.S2's test for the gated residual / hyper-connection.
//
// `ref/gr.py` opens by listing the details "a prose reading gets wrong", and every one of them is a reading
// that has the RIGHT SHAPES and produces a PLAUSIBLE number.  So each is computed here the wrong way round and
// required to differ materially BEFORE the kernel is judged against the right one.  A test that only does the
// second half passes against either reading:
//
//   1. PER-STREAM RMSNorm.  The source comment reads ambiguously; the code reduces over ne[0] = n_embd, i.e.
//      one RMS per stream.  The rival reading is one RMS over the whole hc*n_embd stack.
//   2. `/ hc` INSIDE the silu: `lo = silu(proj / hc)`.  Moving it outside is a one-line change that keeps
//      every shape.
//   3. SiLU on `lo` and SIGMOID on the gate, a few lines apart in the same function.  Swapping them is the
//      obvious slip, and both are monotone saturating functions so the magnitudes stay comparable.
//   4. `mean` over the stream axis, not `sum`.  A factor of hc = 4, which is exactly the kind of error that
//      looks like a scale problem rather than a structural one.
//   5. ACTIVATION PRECISION. The historical BF16-rounded CPU contract and the pinned CUDA single-token
//      FP32-activation contract must be distinguishable. Both are tested against explicit references;
//      neither is selected merely because the weight is BF16. The scalar fixture isolates xn and lo
//      rounding from reduction order, and graph replay must preserve the precision chosen at capture.
//   6. `gr_write`'s `2*sigmoid`, which centres the gate on 1 so a ZERO injection is a plain residual add.
//      Asserted as a property, not as a value, because that is what the source comment claims.
#include "strata/core/geometry.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/core/emulate.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
#include "strata/kernels/pdl.hpp"
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include "strata/core/r9700_q4.hpp"
#endif

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// The same rule the kernel uses, on the host - `ref/quant.py::bf16`.
float to_bf16(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    float o;
    std::memcpy(&o, &i, 4);
    return o;
}

uint16_t bf16_bits(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    return (uint16_t) (i >> 16);
}

struct Opts {
    bool per_stream_norm = true;   ///< false: one RMS over the whole stack (WRONG)
    bool scale_inside_silu = true; ///< false: silu(proj)/hc instead of silu(proj/hc) (WRONG)
    bool sigmoid_on_gate = true;   ///< false: silu on the gate and sigmoid on lo (WRONG)
    bool mean_over_streams = true; ///< false: sum over streams instead of mean (WRONG)
    bool round_activation = true;  ///< false: pinned CUDA single-token BF16 MMVF contract
};

/// `ref/gr.py::gr_read`, transcribed with switches for the rival readings.
void reference(const std::vector<float>& R, const std::vector<float>& w_norm,
               const std::vector<float>& w_down, const std::vector<float>& w_up,
               const std::vector<float>& w_inject, float eps, long long n_embd, long long hc, long long hc_lr,
               const Opts& o, std::vector<float>& mixed, std::vector<float>& inject) {
    const long long hc_dim = hc * n_embd;
    std::vector<float> xn((size_t) hc_dim);
    if (o.per_stream_norm) {
        for (long long c = 0; c < hc; ++c) {
            double ms = 0;
            for (long long d = 0; d < n_embd; ++d) ms += (double) R[(size_t) (c * n_embd + d)] * R[(size_t) (c * n_embd + d)];
            ms /= (double) n_embd;
            const float rs = (float) (1.0 / std::sqrt(ms + (double) eps));
            for (long long d = 0; d < n_embd; ++d) {
                const size_t i = (size_t) (c * n_embd + d);
                xn[i] = R[i] * rs * w_norm[i];
            }
        }
    } else {
        double ms = 0;
        for (long long i = 0; i < hc_dim; ++i) ms += (double) R[(size_t) i] * R[(size_t) i];
        ms /= (double) hc_dim;
        const float rs = (float) (1.0 / std::sqrt(ms + (double) eps));
        for (long long i = 0; i < hc_dim; ++i) xn[(size_t) i] = R[(size_t) i] * rs * w_norm[(size_t) i];
    }

    std::vector<float> act((size_t) hc_dim);
    for (long long i = 0; i < hc_dim; ++i) act[(size_t) i] = o.round_activation ? to_bf16(xn[(size_t) i]) : xn[(size_t) i];

    // lo
    std::vector<float> lo((size_t) hc_lr);
    for (long long k = 0; k < hc_lr; ++k) {
        double a = 0;
        for (long long i = 0; i < hc_dim; ++i) a += (double) act[(size_t) i] * (double) w_down[(size_t) (k * hc_dim + i)];
        const float p = (float) a;
        if (o.sigmoid_on_gate) lo[(size_t) k] = o.scale_inside_silu ? (p / (float) hc) / (1.0f + std::exp(-(p / (float) hc)))
                                                                  : (p / (1.0f + std::exp(-p))) / (float) hc;
        else                   lo[(size_t) k] = o.scale_inside_silu ? 1.0f / (1.0f + std::exp(-(p / (float) hc)))
                                                                    : (1.0f / (1.0f + std::exp(-p))) / (float) hc;
    }
    std::vector<float> lq((size_t) hc_lr);
    for (long long k = 0; k < hc_lr; ++k)
        lq[(size_t) k] = o.round_activation ? to_bf16(lo[(size_t) k]) : lo[(size_t) k];

    // gate and the gated mean
    mixed.assign((size_t) n_embd, 0.0f);
    for (long long d = 0; d < n_embd; ++d) {
        float m = 0.0f;
        for (long long c = 0; c < hc; ++c) {
            const long long i = c * n_embd + d;
            double a = 0;
            for (long long k = 0; k < hc_lr; ++k) a += (double) lq[(size_t) k] * (double) w_up[(size_t) (i * hc_lr + k)];
            const float g = (float) a;
            const float s = o.sigmoid_on_gate ? 1.0f / (1.0f + std::exp(-g)) : g / (1.0f + std::exp(-g));
            m += xn[(size_t) i] * s;
        }
        mixed[(size_t) d] = o.mean_over_streams ? m / (float) hc : m;
    }

    inject.assign((size_t) hc, 0.0f);
    for (long long c = 0; c < hc; ++c) {
        double a = 0;
        for (long long i = 0; i < hc_dim; ++i) a += (double) act[(size_t) i] * (double) w_inject[(size_t) (c * hc_dim + i)];
        inject[(size_t) c] = (float) a;
    }
}

/// Normalised L1 difference.  `mag_out` returns the mean |a|, for reporting.
double rel_diff(const std::vector<float>& a, const std::vector<float>& b, double* mag_out = nullptr) {
    double d = 0, mag = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        mag += std::fabs((double) a[i]);
    }
    if (mag_out) *mag_out = mag / (double) (a.empty() ? 1 : a.size());
    return d / (mag > 1e-30 ? mag : 1e-30);
}

/// Relative error against the magnitude of the TERMS, not of the result.
///
/// `R + block_out * w` cancels wherever block_out*w is close to -R, and a plain |want-got|/|want| then
/// reports the CONDITION NUMBER instead of the arithmetic.  This is the same metric mistake the project has
/// now made four times: rounds 169 (Q4_K), 189 (RoPE), 194 (shared_expert) and this one.  For a sum, the
/// denominator is the sum of the term magnitudes.
double rel_terms(double want, double got, double term_a, double term_b) {
    const double den = std::fabs(term_a) + std::fabs(term_b);
    return std::fabs(want - got) / (den > 1e-30 ? den : 1e-30);
}

const char* activation_mode_name(int mode) {
    return mode == 2 ? "native pinned GR" : (mode == 1 ? "FP32" : "BF16");
}
void select_activation_mode(int mode) {
    strata::kernels::gr_set_native_mmvf(mode == 2);
    // In mode 2 the precision-only switch is deliberately false: native MMVF must imply FP32 by itself.
    strata::kernels::gr_set_fp32_activations(mode == 1);
}

// A diagonal GR fixture makes activation precision observable without summation-order ambiguity.
// Two-wide matrices satisfy native MMVF's pair ABI, while each nonzero dot has only one nonzero product.
// At R=1 and eps=0, xn=gamma exactly; any rounding in xn or lo comes from the selected activation contract.
int scalar_activation_contract() {
    using namespace strata::kernels;
    const GrShapes sh{2, 1, 2};
    float *d_R = nullptr, *d_norm = nullptr, *d_mixed = nullptr, *d_inject = nullptr;
    uint16_t* d_weights = nullptr;
    void* d_scratch = nullptr;
    check(cudaMalloc(&d_R, 2 * sizeof(float)), "scalar R");
    check(cudaMalloc(&d_norm, 2 * sizeof(float)), "scalar norm");
    check(cudaMalloc(&d_mixed, 2 * sizeof(float)), "scalar mixed");
    check(cudaMalloc(&d_inject, sizeof(float)), "scalar inject");
    check(cudaMalloc(&d_weights, 10 * sizeof(uint16_t)), "scalar weights");
    check(cudaMalloc(&d_scratch, gr_workspace_bytes(sh)), "scalar scratch");
    GrWorkspace ws;
    gr_workspace_init(sh, d_scratch, ws);
    const float ones[] = {1.0f, 1.0f};
    const uint16_t weights[] = {
        bf16_bits(0.5f), 0, 0, 0,             // down: lo[0]=silu(xn[0]/2), lo[1]=0
        bf16_bits(1.5f), 0, bf16_bits(1.5f), 0, // both gate rows consume lo[0]
        bf16_bits(2.0f), 0                     // injection: 2*xn[0]
    };
    check(cudaMemcpy(d_R, ones, sizeof(ones), cudaMemcpyHostToDevice), "scalar upload R");
    check(cudaMemcpy(d_weights, weights, sizeof(weights), cudaMemcpyHostToDevice), "scalar upload weights");
    // the uploads run on the legacy stream from pageable memory, which the non-blocking `stream` does not wait for
    check(cudaDeviceSynchronize(), "scalar setup");
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "scalar stream");
    int bad = 0;
    for (float gamma : {1.0f, 1.00390625f}) {
        const float gammas[] = {gamma, gamma};
        check(cudaMemcpy(d_norm, gammas, sizeof(gammas), cudaMemcpyHostToDevice), "scalar upload norm");
        check(cudaDeviceSynchronize(), "scalar norm sync");
        float mixed_by_mode[3][2] = {}, inject_by_mode[3] = {};
        for (int mode = 0; mode < 3; ++mode) {
            select_activation_mode(mode);
            gr_read(d_R, d_norm, d_weights, d_weights + 4, d_weights + 8, 0.0f,
                    sh, ws, d_mixed, d_inject, stream);
            check(cudaStreamSynchronize(stream), "scalar warmup");
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "scalar capture begin");
            gr_read(d_R, d_norm, d_weights, d_weights + 4, d_weights + 8, 0.0f,
                    sh, ws, d_mixed, d_inject, stream);
            check(cudaStreamEndCapture(stream, &graph), "scalar capture end");
            check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "scalar instantiate");
            // Changing both host options after capture cannot change the graph's selected kernels.
            select_activation_mode((mode + 1) % 3);
            // Warmup results must not make a missing/no-op captured launch pass.
            // Poison the outputs and intermediate workspace before replay.
            check(cudaMemsetAsync(d_mixed, 0xa5, 2 * sizeof(float), stream), "scalar poison mixed");
            check(cudaMemsetAsync(d_inject, 0xa5, sizeof(float), stream), "scalar poison inject");
            check(cudaMemsetAsync(d_scratch, 0xa5, ws.bytes, stream), "scalar poison workspace");
            check(cudaGraphLaunch(executable, stream), "scalar replay");
            check(cudaStreamSynchronize(stream), "scalar replay sync");
            check(cudaMemcpy(mixed_by_mode[mode], d_mixed, 2 * sizeof(float), cudaMemcpyDeviceToHost), "scalar mixed copy");
            check(cudaMemcpy(&inject_by_mode[mode], d_inject, sizeof(float), cudaMemcpyDeviceToHost), "scalar inject copy");
            const float activation = mode ? gamma : to_bf16(gamma);
            const float projection = activation * 0.5f;
            const float lo = projection / (1.0f + std::exp(-projection));
            const float gate = (mode ? lo : to_bf16(lo)) * 1.5f;
            const float expected_mixed = gamma / (1.0f + std::exp(-gate));
            const float expected_inject = activation * 2.0f;
            // Each mode has its own activation contract and bounded scalar-formula
            // check. Native fast exp/div need not match ordinary FP32 postops bit
            // for bit: native_gr_postops_parity establishes that arithmetic with
            // actual pinned CUDA graphs. The nonzero projection/injection here
            // has only one exactly representable product and remains exact.
            const bool ok = std::fabs(mixed_by_mode[mode][0] - expected_mixed) <= 2e-7f &&
                            mixed_by_mode[mode][0] == mixed_by_mode[mode][1] &&
                            inject_by_mode[mode] == expected_inject;
            std::printf("  scalar gamma %.8f %s activation/capture %s (mixed %.9f, ref %.9f)\n",
                        gamma, activation_mode_name(mode), ok ? "pass" : "FAIL",
                        mixed_by_mode[mode][0], expected_mixed);
            if (!ok) ++bad;
            check(cudaGraphExecDestroy(executable), "scalar graph exec destroy");
            check(cudaGraphDestroy(graph), "scalar graph destroy");

            const float sentinel = -73.25f;
            check(cudaMemcpy(d_inject, &sentinel, sizeof(float), cudaMemcpyHostToDevice), "scalar sentinel");
            check(cudaDeviceSynchronize(), "scalar sentinel sync");   // a late sentinel would hide a write to d_inject
            select_activation_mode(mode);
            gr_read(d_R, d_norm, d_weights, d_weights + 4, nullptr, 0.0f,
                    sh, ws, d_mixed, d_inject, stream);
            check(cudaStreamSynchronize(stream), "scalar final mixer sync");
            float final_mixed[2] = {}, untouched = 0.0f;
            check(cudaMemcpy(final_mixed, d_mixed, sizeof(final_mixed), cudaMemcpyDeviceToHost), "scalar final mixed");
            check(cudaMemcpy(&untouched, d_inject, sizeof(float), cudaMemcpyDeviceToHost), "scalar sentinel copy");
            const bool final_ok = std::memcmp(final_mixed, mixed_by_mode[mode], sizeof(final_mixed)) == 0 && untouched == sentinel;
            std::printf("  scalar final mixer %s %s\n", activation_mode_name(mode), final_ok ? "pass" : "FAIL");
            if (!final_ok) ++bad;
        }
        if (std::fabs(mixed_by_mode[1][0] - mixed_by_mode[0][0]) <= 1e-5f ||
            (gamma != 1.0f && inject_by_mode[0] == inject_by_mode[1])) {
            std::printf("  scalar precision fixture is not observable\n");
            ++bad;
        }
        if (inject_by_mode[1] != inject_by_mode[2]) {
            std::printf("  native MMVF changed the exact scalar FP32 injection projection\n");
            ++bad;
        }
    }
    select_activation_mode(0);
    check(cudaStreamDestroy(stream), "scalar stream destroy");
    cudaFree(d_R); cudaFree(d_norm); cudaFree(d_mixed); cudaFree(d_inject);
    cudaFree(d_weights); cudaFree(d_scratch);
    return bad;
}

bool g_gr_bench = false;

int fused_multi_lds_parity(const float* d_norm, const uint16_t* d_down, const uint16_t* d_up,
                           const uint16_t* d_inject, float eps) {
    using namespace strata::kernels;
    constexpr int N = (int) strata::core::kCompiledGeometry.n_embd, HC = (int) strata::core::kCompiledGeometry.hc,
                  LR = (int) strata::core::kCompiledGeometry.hc_lr, D = N * HC, T = kFusedGrMaxT;
    std::mt19937 rng(0x6f8a);
    std::normal_distribution<float> normal(0.0f, 0.3f);
    std::vector<float> r((size_t) T * D), bo((size_t) T * N), inj((size_t) T * HC);
    for (auto& x : r) x = normal(rng);
    for (auto& x : bo) x = normal(rng);
    for (auto& x : inj) x = normal(rng);

    float *d_r = nullptr, *d_r_out = nullptr, *d_bo = nullptr, *d_inj = nullptr;
    float *d_lo = nullptr, *d_rs = nullptr, *d_inj_out = nullptr, *d_mixed = nullptr, *d_xn = nullptr;
    check(cudaMalloc(&d_r, r.size() * sizeof(float)), "multi R");
    check(cudaMalloc(&d_r_out, r.size() * sizeof(float)), "multi R_out");
    check(cudaMalloc(&d_bo, bo.size() * sizeof(float)), "multi bo");
    check(cudaMalloc(&d_inj, inj.size() * sizeof(float)), "multi inj");
    check(cudaMalloc(&d_lo, (size_t) T * LR * sizeof(float)), "multi lo");
    check(cudaMalloc(&d_rs, (size_t) T * HC * sizeof(float)), "multi rs");
    check(cudaMalloc(&d_inj_out, (size_t) T * HC * sizeof(float)), "multi injection");
    check(cudaMalloc(&d_mixed, (size_t) T * N * sizeof(float)), "multi mixed");
    check(cudaMalloc(&d_xn, (size_t) T * D * sizeof(float)), "multi xn");
    check(cudaMemcpy(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice), "multi copy R");
    check(cudaMemcpy(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice), "multi copy bo");
    check(cudaMemcpy(d_inj, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice), "multi copy inj");

    std::vector<FusedGrArgs> args(T);
    for (int t = 0; t < T; ++t) {
        auto& a = args[t];
        a.R = d_r + (size_t) t * D;
        a.R_out = d_r_out + (size_t) t * D;
        a.apply = true;
        a.bo_prev = d_bo + (size_t) t * N;
        a.inj_prev = d_inj + (size_t) t * HC;
        a.w_norm = d_norm;
        a.w_down = d_down;
        a.w_up = d_up;
        a.w_inject = d_inject;
        a.eps = eps;
        a.lo = d_lo + (size_t) t * LR;
        a.rs = d_rs + (size_t) t * HC;
        a.inject_out = d_inj_out + (size_t) t * HC;
        a.mixed = d_mixed + (size_t) t * N;
    }

    struct Snapshot {
        std::vector<float> r_out, lo, rs, inject, mixed;
    };
    auto snapshot = [&]() {
        Snapshot s;
        s.r_out.resize((size_t) T * D);
        s.lo.resize((size_t) T * LR);
        s.rs.resize((size_t) T * HC);
        s.inject.resize((size_t) T * HC);
        s.mixed.resize((size_t) T * N);
        check(cudaMemcpy(s.r_out.data(), d_r_out, s.r_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "multi read R_out");
        check(cudaMemcpy(s.lo.data(), d_lo, s.lo.size() * sizeof(float), cudaMemcpyDeviceToHost), "multi read lo");
        check(cudaMemcpy(s.rs.data(), d_rs, s.rs.size() * sizeof(float), cudaMemcpyDeviceToHost), "multi read rs");
        check(cudaMemcpy(s.inject.data(), d_inj_out, s.inject.size() * sizeof(float), cudaMemcpyDeviceToHost), "multi read inject");
        check(cudaMemcpy(s.mixed.data(), d_mixed, s.mixed.size() * sizeof(float), cudaMemcpyDeviceToHost), "multi read mixed");
        return s;
    };
    // the split read (STRATA_GR_V3=1) sums in another order than the single-token kernel: equal within float
    // rounding, not to the bit, so it is compared with a relative tolerance; the default kernels bit for bit
    static const bool v3 = [] { const char* v = std::getenv("STRATA_GR_V3"); return v != nullptr && std::atoi(v) != 0; }();
    const char* bfe = std::getenv("STRATA_HC_BF16TC");
    const bool bf16tc = (bfe != nullptr && bfe[0] != '\0' && std::atoi(bfe) != 0);
    auto close_tol = [](const std::vector<float>& x, const std::vector<float>& y, double rtol) {
        double worst = 0.0, mag = 1e-30;
        for (size_t i = 0; i < x.size(); ++i) {
            worst = std::max(worst, (double) std::fabs(x[i] - y[i]));
            mag = std::max(mag, (double) std::fabs(y[i]));
        }
        if (worst > rtol * mag)
            std::printf("    tolerance: worst %.3e of max |ref| %.3e (rel %.3e, rtol %.3e), n %zu\n",
                        worst, mag, worst / mag, rtol, x.size());
        return worst <= rtol * mag;
    };
    auto close = [&](const std::vector<float>& x, const std::vector<float>& y) { return close_tol(x, y, 2e-6); };
    auto same_exact = [](const Snapshot& a, const Snapshot& b) {
        return std::memcmp(a.r_out.data(), b.r_out.data(), a.r_out.size() * sizeof(float)) == 0 &&
               std::memcmp(a.lo.data(), b.lo.data(), a.lo.size() * sizeof(float)) == 0 &&
               std::memcmp(a.rs.data(), b.rs.data(), a.rs.size() * sizeof(float)) == 0 &&
               std::memcmp(a.inject.data(), b.inject.data(), a.inject.size() * sizeof(float)) == 0 &&
               std::memcmp(a.mixed.data(), b.mixed.data(), a.mixed.size() * sizeof(float)) == 0;
    };
    auto same = [&](const Snapshot& a, const Snapshot& b) {
        if (v3)   // `lo` is the default kernels' workspace between down and up; the split read keeps it in shared memory
            return close(a.r_out, b.r_out) && close(a.rs, b.rs) && close(a.inject, b.inject) && close(a.mixed, b.mixed);
        // STRATA_HC_BF16TC=1 rounds xn (inject) and lo (mixed) to BF16 (1 ULP = 7.8e-3) vs FP32 single-token ref.
        if (bf16tc)
            return close_tol(a.r_out, b.r_out, 2e-4) && close_tol(a.rs, b.rs, 2e-4) &&
                   close_tol(a.inject, b.inject, 5e-3) && close_tol(a.mixed, b.mixed, 1e-2);
        return same_exact(a, b);
    };

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "multi stream");
    // the uploads above (and the caller's weights) run on the legacy stream, which the non-blocking `stream` does not wait for
    check(cudaDeviceSynchronize(), "multi setup");
    // Max T forces the HIP kernel's full dynamic-LDS request: 8 * 1280 * sizeof(float) = 40 KiB.
    fused_gr_read_multi(args.data(), T, d_xn, stream);
    check(cudaStreamSynchronize(stream), "multi max-T sync");
    const Snapshot multi = snapshot();
    for (int t = 0; t < T; ++t) fused_gr_read(args[t], stream);
    check(cudaStreamSynchronize(stream), "single reference sync");
    const Snapshot single = snapshot();
    int bad = 0;
    if (!same(multi, single)) {
        std::printf("  fused GR multi max-T differs from single-token calls\n");
        ++bad;
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "multi graph begin");
    fused_gr_read_multi(args.data(), T, d_xn, stream);
    check(cudaStreamEndCapture(stream, &graph), "multi graph end");
    check(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "multi graph instantiate");
    check(cudaGraphLaunch(graph_exec, stream), "multi graph initial replay");
    check(cudaStreamSynchronize(stream), "multi graph initial sync");
    const Snapshot captured = snapshot();
    if (!(bf16tc ? same_exact(multi, captured) : same(multi, captured))) {
        std::printf("  fused GR multi captured graph differs from direct max-T call\n");
        ++bad;
    }

    // Reuse the same captured pointers with new payloads; then independently run the single-token path again.
    for (size_t i = 0; i < r.size(); ++i) r[i] = -0.7f * r[i] + 0.001f * (float) (i % 17);
    for (size_t i = 0; i < bo.size(); ++i) bo[i] = -0.4f * bo[i] + 0.02f;
    for (size_t i = 0; i < inj.size(); ++i) inj[i] += 0.3f;
    check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "multi replay R");
    check(cudaMemcpyAsync(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "multi replay bo");
    check(cudaMemcpyAsync(d_inj, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "multi replay inj");
    check(cudaGraphLaunch(graph_exec, stream), "multi graph changed replay");
    check(cudaStreamSynchronize(stream), "multi graph changed sync");
    const Snapshot replay = snapshot();
    if (std::memcmp(multi.mixed.data(), replay.mixed.data(), multi.mixed.size() * sizeof(float)) == 0) {
        std::printf("  fused GR graph replay ignored changed inputs\n");
        ++bad;
    }
    for (int t = 0; t < T; ++t) fused_gr_read(args[t], stream);
    check(cudaStreamSynchronize(stream), "changed single reference sync");
    if (!same(replay, snapshot())) {
        std::printf("  fused GR changed graph replay differs from single-token calls\n");
        ++bad;
    }


    // S26 STRATA_QFUSE: the read's own q8_1 image of `mixed` must be the bytes native_quantize_q8_1 writes from it -
    // for every T (1..8), directly and through a captured graph replayed twice (the group counters must reset)
    {
        uint8_t *d_q = nullptr, *d_ref = nullptr;
        unsigned* d_cnt = nullptr;
        const size_t qbytes = (size_t) T * (N / 32) * 36;
        check(cudaMalloc(&d_q, qbytes), "qfuse q8");
        check(cudaMalloc(&d_ref, qbytes), "qfuse ref");
        check(cudaMalloc(&d_cnt, (N / 32) * sizeof(unsigned)), "qfuse counters");
        check(cudaMemset(d_cnt, 0, (N / 32) * sizeof(unsigned)), "qfuse counters zero");
        int qbad = 0;
        std::vector<uint8_t> hq(qbytes), hr(qbytes);
        for (int tt = 1; tt <= T && !qbad; ++tt) {
            std::vector<FusedGrArgs> qa(args.begin(), args.begin() + tt);
            for (int t = 0; t < tt; ++t) { qa[t].q8_mixed = d_q + (size_t) t * (N / 32) * 36; qa[t].q8_cnt = d_cnt; }
            for (int rep = 0; rep < 3 && !qbad; ++rep) {
                check(cudaMemsetAsync(d_q, 0x5a, qbytes, stream), "qfuse poison");
                bool wrote = false;
                cudaGraph_t qg = nullptr;
                cudaGraphExec_t qx = nullptr;
                if (rep == 0) {
                    wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                } else {   // a captured read, replayed (twice: rep 1 and 2 use fresh captures, each replayed twice)
                    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "qfuse begin");
                    wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                    check(cudaStreamEndCapture(stream, &qg), "qfuse end");
                    check(cudaGraphInstantiate(&qx, qg, nullptr, nullptr, 0), "qfuse instantiate");
                    check(cudaGraphLaunch(qx, stream), "qfuse replay 1");
                    check(cudaMemsetAsync(d_q, 0x5a, qbytes, stream), "qfuse poison 2");
                    check(cudaGraphLaunch(qx, stream), "qfuse replay 2");
                }
                strata::kernels::native_quantize_q8_1(d_mixed, d_ref, N, tt, stream);
                check(cudaStreamSynchronize(stream), "qfuse sync");
                if (qx) { cudaGraphExecDestroy(qx); cudaGraphDestroy(qg); }
                if (v3) { std::printf("  QFUSE: the v3 read writes no q8_1 (%s)\n", wrote ? "WRONG: it says it did" : "ok"); qbad += wrote; break; }
                check(cudaMemcpy(hq.data(), d_q, (size_t) tt * (N / 32) * 36, cudaMemcpyDeviceToHost), "qfuse read");
                check(cudaMemcpy(hr.data(), d_ref, (size_t) tt * (N / 32) * 36, cudaMemcpyDeviceToHost), "qfuse ref read");
                if (!wrote || std::memcmp(hq.data(), hr.data(), (size_t) tt * (N / 32) * 36) != 0) {
                    std::printf("  QFUSE: T=%d rep %d: %s\n", tt, rep, wrote ? "q8_1 bytes differ" : "not written");
                    ++qbad;
                }
            }
        }
        std::printf("  fused GR read + q8_1 (STRATA_QFUSE), T 1..8, direct and graph replays: %s\n", qbad ? "FAIL" : "pass");
        bad += qbad;

        // D1: STRATA_HC_Q8=1 (q8_down, q8_up, and q8_inject with w_inject == nullptr) + STRATA_TSUM=0 vs 1 bitwise parity
        // (PR #3225). Note: launch_q8_t (fused_gr.cu) reads STRATA_TSUM once per process and T, so in one gr_parity run both
        // halves of the STRATA_TSUM pair take the setting of the first read; what this block checks is the Q8_0 read and
        // q8_inject against the q8_1 reference and against w_inject, for T 1..8.
        uint8_t *d_qd = nullptr, *d_qu = nullptr, *d_qi = nullptr;
        check(cudaMalloc(&d_qd, (size_t) (LR * D / 32) * 34), "q8_down alloc");
        check(cudaMalloc(&d_qu, (size_t) (D * LR / 32) * 34), "q8_up alloc");
        check(cudaMalloc(&d_qi, (size_t) (HC * D / 32) * 34), "q8_inject alloc");
        fused_gr_quantize_q8_0(d_down, d_qd, LR * D / 32, stream);
        fused_gr_quantize_q8_0(d_up, d_qu, D * LR / 32, stream);
        fused_gr_quantize_q8_0(d_inject, d_qi, HC * D / 32, stream);
        int q8_bad = 0;
        const char* prev_ts = std::getenv("STRATA_TSUM");
        const std::string saved_ts = prev_ts ? prev_ts : "";
        auto set_ts = [](const char* val) {
#if defined(_WIN32)
            _putenv_s("STRATA_TSUM", val ? val : "");
#else
            if (val) setenv("STRATA_TSUM", val, 1);
            else unsetenv("STRATA_TSUM");
#endif
        };
        std::vector<float> inj_bf16_rows;   // qinj 0 (w_inject, BF16 rows): the reference for the q8_inject rows
        double inj_worst = 0.0;
        for (int tt = 1; tt <= T && !q8_bad; ++tt) {
            for (int qinj = 0; qinj < 2 && !q8_bad; ++qinj) {
                Snapshot snap_ts[2];
                std::vector<uint8_t> qimg_ts[2];
                for (int ts = 0; ts < 2; ++ts) {
                    set_ts(ts ? "1" : "0");
                    check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "q8 R");
                    check(cudaMemsetAsync(d_inj_out, 0x5a, (size_t) T * HC * sizeof(float), stream), "q8 inj poison");
                    check(cudaMemsetAsync(d_q, 0x5a, qbytes, stream), "q8 qimg poison");
                    std::vector<FusedGrArgs> qa(args.begin(), args.begin() + tt);
                    for (int t = 0; t < tt; ++t) {
                        qa[t].q8_down = d_qd;
                        qa[t].q8_up = d_qu;
                        qa[t].w_inject = qinj ? nullptr : d_inject;
                        qa[t].q8_inject = qinj ? d_qi : nullptr;
                        qa[t].q8_mixed = d_q + (size_t) t * (N / 32) * 36;
                        qa[t].q8_cnt = d_cnt;
                    }
                    const bool wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                    strata::kernels::native_quantize_q8_1(d_mixed, d_ref, N, tt, stream);
                    check(cudaStreamSynchronize(stream), "q8 sync");
                    snap_ts[ts] = snapshot();
                    qimg_ts[ts].resize((size_t) tt * (N / 32) * 36);
                    check(cudaMemcpy(qimg_ts[ts].data(), d_q, qimg_ts[ts].size(), cudaMemcpyDeviceToHost), "q8 qimg read");
                    check(cudaMemcpy(hr.data(), d_ref, qimg_ts[ts].size(), cudaMemcpyDeviceToHost), "q8 qref read");
                    if (!wrote || std::memcmp(qimg_ts[ts].data(), hr.data(), qimg_ts[ts].size()) != 0) ++q8_bad;
                    for (int i = 0; i < tt * HC; ++i)
                        if (!std::isfinite(snap_ts[ts].inject[i])) ++q8_bad;
                }
                if (std::memcmp(snap_ts[0].r_out.data(), snap_ts[1].r_out.data(), (size_t) tt * D * 4) != 0 ||
                    std::memcmp(snap_ts[0].rs.data(), snap_ts[1].rs.data(), (size_t) tt * HC * 4) != 0 ||
                    std::memcmp(snap_ts[0].inject.data(), snap_ts[1].inject.data(), (size_t) tt * HC * 4) != 0 ||
                    std::memcmp(snap_ts[0].mixed.data(), snap_ts[1].mixed.data(), (size_t) tt * N * 4) != 0 ||
                    std::memcmp(qimg_ts[0].data(), qimg_ts[1].data(), qimg_ts[0].size()) != 0) {
                    ++q8_bad;
                }
                // q8_inject with w_inject == nullptr must still write the inject rows: the 0x5a poison is a finite
                // float, so only a comparison with the BF16 rows' result shows rows that were skipped
                if (qinj == 0) {
                    inj_bf16_rows = snap_ts[0].inject;
                } else {
                    double se = 0.0, sr = 0.0;
                    for (int i = 0; i < tt * HC; ++i) {
                        const double d = (double) snap_ts[0].inject[i] - (double) inj_bf16_rows[i];
                        se += d * d;
                        sr += (double) inj_bf16_rows[i] * (double) inj_bf16_rows[i];
                    }
                    const double rel = sr > 0.0 ? std::sqrt(se / sr) : std::sqrt(se);
                    inj_worst = std::isfinite(rel) ? std::max(inj_worst, rel) : rel;
                    if (!(se <= 4e-4 * sr)) {   // relative RMS above 2e-2 (Q8_0 rounding of the inject rows stays far below)
                        std::printf("  Q8_0 q8_inject: T=%d inject rows off the BF16 rows' result (rel rms %.3e)\n", tt, rel);
                        ++q8_bad;
                    }
                }
            }
        }
        std::printf("  fused GR Q8_0 q8_inject rows vs the BF16 rows' result: worst rel rms %.3e (limit 2e-2)\n", inj_worst);
        set_ts(prev_ts ? saved_ts.c_str() : nullptr);
        std::printf("  fused GR Q8_0 multi (STRATA_HC_Q8 + q8_inject + STRATA_TSUM), T 1..8: %s\n", q8_bad ? "FAIL" : "pass");
        bad += q8_bad;

        // PDL + CUDA Graph replay + DSM cluster Q8_1 + 0-ULP bitwise parity vs STRATA_HC_Q8_FAST=0 (T=1..8) + --bench
        {
            int q8g_bad = 0;
            const char* prev_fast = std::getenv("STRATA_HC_Q8_FAST");
            const std::string saved_fast = prev_fast ? prev_fast : "";
            auto set_fast = [](const char* val) {
#if defined(_WIN32)
                _putenv_s("STRATA_HC_Q8_FAST", val ? val : "");
#else
                if (val) setenv("STRATA_HC_Q8_FAST", val, 1);
                else unsetenv("STRATA_HC_Q8_FAST");
#endif
            };
            // Verify STRATA_HC_Q8_FAST=1 and =2 match =0 BIT-FOR-BIT across T=1..8 (both q8_inject=0 and 1)!
            for (int tt = 1; tt <= T; ++tt) {
                for (int qinj = 0; qinj < 2; ++qinj) {
                    Snapshot s_ref;
                    std::vector<uint8_t> q_ref((size_t) tt * (N / 32) * 36);
                    for (int fm : {0, 1, 2}) {
                        char fbuf[4];
                        std::snprintf(fbuf, sizeof(fbuf), "%d", fm);
                        set_fast(fbuf);
                        std::vector<FusedGrArgs> qa(args.begin(), args.begin() + tt);
                        for (int t = 0; t < tt; ++t) {
                            qa[t].q8_down = d_qd;
                            qa[t].q8_up = d_qu;
                            qa[t].w_inject = qinj ? nullptr : d_inject;
                            qa[t].q8_inject = qinj ? d_qi : nullptr;
                            qa[t].q8_mixed = d_q + (size_t) t * (N / 32) * 36;
                            qa[t].q8_cnt = d_cnt;
                        }
                        check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "fR");
                        check(cudaMemsetAsync(d_q, 0x5a, qbytes, stream), "fq");
                        const bool wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                        check(cudaStreamSynchronize(stream), "fsync");
                        Snapshot sc = snapshot();
                        std::vector<uint8_t> qc((size_t) tt * (N / 32) * 36);
                        check(cudaMemcpy(qc.data(), d_q, qc.size(), cudaMemcpyDeviceToHost), "fqrd");
                        if (!wrote) { ++q8g_bad; break; }
                        if (fm == 0) {
                            s_ref = std::move(sc);
                            q_ref = std::move(qc);
                        } else {
                            auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b, size_t n) {
                                float md = 0.0f;
                                for (size_t i = 0; i < n; ++i) md = std::max(md, std::fabs(a[i] - b[i]));
                                return md;
                            };
                            const bool bit_ok =
                                std::memcmp(sc.r_out.data(), s_ref.r_out.data(), (size_t) tt * D * 4) == 0 &&
                                std::memcmp(sc.rs.data(), s_ref.rs.data(), (size_t) tt * HC * 4) == 0 &&
                                std::memcmp(sc.inject.data(), s_ref.inject.data(), (size_t) tt * HC * 4) == 0 &&
                                std::memcmp(sc.mixed.data(), s_ref.mixed.data(), (size_t) tt * N * 4) == 0 &&
                                std::memcmp(qc.data(), q_ref.data(), qc.size()) == 0;
                            if (!bit_ok) {
                                std::printf("    *** FAST=%d vs FAST=0 T=%d qinj=%d DIFFER: r_out=%.3e rs=%.3e inj=%.3e mix=%.3e q8=%d ***\n",
                                            fm, tt, qinj,
                                            max_diff(sc.r_out, s_ref.r_out, (size_t) tt * D),
                                            max_diff(sc.rs, s_ref.rs, (size_t) tt * HC),
                                            max_diff(sc.inject, s_ref.inject, (size_t) tt * HC),
                                            max_diff(sc.mixed, s_ref.mixed, (size_t) tt * N),
                                            std::memcmp(qc.data(), q_ref.data(), qc.size()) != 0);
                                ++q8g_bad;
                            }
                        }
                    }
                }
            }
            set_fast(prev_fast ? saved_fast.c_str() : nullptr);
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
            const bool prev_pdl = strata::kernels::pdl_scope();
            strata::kernels::pdl_scope() = true;
#endif
            for (int tt = 1; tt <= T && !q8g_bad; ++tt) {
                std::vector<FusedGrArgs> qa(args.begin(), args.begin() + tt);
                for (int t = 0; t < tt; ++t) {
                    qa[t].q8_down = d_qd;
                    qa[t].q8_up = d_qu;
                    qa[t].w_inject = d_inject;
                    qa[t].q8_inject = nullptr;
                    qa[t].q8_mixed = d_q + (size_t) t * (N / 32) * 36;
                    qa[t].q8_cnt = d_cnt;
                }
                cudaGraph_t qg = nullptr;
                cudaGraphExec_t qx = nullptr;
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "q8g begin");
                const bool wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                check(cudaStreamEndCapture(stream, &qg), "q8g end");
                check(cudaGraphInstantiate(&qx, qg, nullptr, nullptr, 0), "q8g inst");

                Snapshot srep[2];
                std::vector<uint8_t> qrep[2];
                for (int rep = 0; rep < 2; ++rep) {
                    check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "q8g R");
                    check(cudaMemsetAsync(d_q, 0x5a, qbytes, stream), "q8g poison");
                    check(cudaGraphLaunch(qx, stream), "q8g replay");
                    strata::kernels::native_quantize_q8_1(d_mixed, d_ref, N, tt, stream);
                    check(cudaStreamSynchronize(stream), "q8g sync");
                    srep[rep] = snapshot();
                    qrep[rep].resize((size_t) tt * (N / 32) * 36);
                    check(cudaMemcpy(qrep[rep].data(), d_q, qrep[rep].size(), cudaMemcpyDeviceToHost), "q8g qread");
                    check(cudaMemcpy(hr.data(), d_ref, qrep[rep].size(), cudaMemcpyDeviceToHost), "q8g qref");
                    if (!wrote || std::memcmp(qrep[rep].data(), hr.data(), qrep[rep].size()) != 0) ++q8g_bad;
                }
                if (std::memcmp(srep[0].r_out.data(), srep[1].r_out.data(), (size_t) tt * D * 4) != 0 ||
                    std::memcmp(srep[0].rs.data(), srep[1].rs.data(), (size_t) tt * HC * 4) != 0 ||
                    std::memcmp(srep[0].inject.data(), srep[1].inject.data(), (size_t) tt * HC * 4) != 0 ||
                    std::memcmp(srep[0].mixed.data(), srep[1].mixed.data(), (size_t) tt * N * 4) != 0 ||
                    std::memcmp(qrep[0].data(), qrep[1].data(), qrep[0].size()) != 0) {
                    ++q8g_bad;
                }
                if (g_gr_bench && (tt == 1 || tt == 2 || tt == 4 || tt == 8)) {
                    for (int i = 0; i < 40; ++i) check(cudaGraphLaunch(qx, stream), "q8b warm");
                    check(cudaStreamSynchronize(stream), "q8b wsync");
                    cudaEvent_t ea, eb;
                    check(cudaEventCreate(&ea), "q8b ea");
                    check(cudaEventCreate(&eb), "q8b eb");
                    check(cudaEventRecord(ea, stream), "q8b ra");
                    for (int i = 0; i < 200; ++i) check(cudaGraphLaunch(qx, stream), "q8b run");
                    check(cudaEventRecord(eb, stream), "q8b rb");
                    check(cudaEventSynchronize(eb), "q8b sb");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, ea, eb), "q8b el");
                    check(cudaEventDestroy(ea), "q8b da");
                    check(cudaEventDestroy(eb), "q8b db");
                    const double us = (double) ms * 1000.0 / 200.0;
                    std::printf("  [bench] fused_gr Q8_0+qfuse+PDL graph T=%d: %.2f us/call (80L = %.3f ms)\n",
                                tt, us, us * 80.0 / 1000.0);
                }
                check(cudaGraphExecDestroy(qx), "q8g xdest");
                check(cudaGraphDestroy(qg), "q8g gdest");
            }
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
            strata::kernels::pdl_scope() = prev_pdl;
#endif
            std::printf("  fused GR Q8_0 multi PDL+graph replay+DSM q8_1, T 1..8: %s\n", q8g_bad ? "FAIL" : "pass");
            bad += q8g_bad;
        }
        // N2.3: Default AoS path (STRATA_HC_SOA128=0, STRATA_HC_Q8_FAST=0) on BOTH CUDA and HIP:
        // the T=1 serial read must be bit-identical to token 0 of every T=2..8 window AND every wider window
        // (9, 12, 16, kFusedGrWideT when compiled wider than 8). Each token of a window is computed independently,
        // so any per-field diff here is contraction drift between the T=1 instantiation and wider instantiations
        // in one process (CUDA 13.2/13.3 flipped only T=1 by an ulp in rs). Also emits deterministic rounding-order
        // metadata and 64-bit FNV-1a hashes of the T=1 result for cross-run/cross-toolchain audit, and verifies
        // R9700 fast-WMMA tolerance/consistency when active on HIP.
        {
            int t1_bad = 0;
            const char* prev_soa_x = std::getenv("STRATA_HC_SOA128");
            const std::string saved_soa_x = prev_soa_x ? prev_soa_x : "";
            const char* prev_fast_x = std::getenv("STRATA_HC_Q8_FAST");
            const std::string saved_fast_x = prev_fast_x ? prev_fast_x : "";
            const char* wide_env_x = std::getenv("STRATA_HC_WIDE");
            // On HIP there is no INT8-TC wide path, so exact AoS runs for all widths up to kFusedGrWideT.
            // On CUDA, wide widths (> 8) use exact AoS only when STRATA_HC_WIDE=0 (otherwise K11-A INT8-TC runs
            // and is verified separately by fused_wide_hc_parity; never mutate STRATA_HC_WIDE here because
            // hc_wide_enabled() in fused_gr.cu caches it once per process).
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            const bool test_wide_aos = true;
#else
            const bool test_wide_aos = (wide_env_x != nullptr && wide_env_x[0] == '0');
#endif
            auto set_soa_x = [](const char* val) {
#if defined(_WIN32)
                _putenv_s("STRATA_HC_SOA128", val ? val : "");
#else
                if (val) setenv("STRATA_HC_SOA128", val, 1);
                else unsetenv("STRATA_HC_SOA128");
#endif
            };
            auto set_fast_x = [](const char* val) {
#if defined(_WIN32)
                _putenv_s("STRATA_HC_Q8_FAST", val ? val : "");
#else
                if (val) setenv("STRATA_HC_Q8_FAST", val, 1);
                else unsetenv("STRATA_HC_Q8_FAST");
#endif
            };
            set_soa_x("0");
            set_fast_x("0");
            const size_t q1_bytes = (size_t) (N / 32) * 36;   // one token's q8_1 image
            auto max_diff_x = [](const std::vector<float>& a, const std::vector<float>& b, size_t n) {
                float md = 0.0f;
                for (size_t i = 0; i < n; ++i) md = (std::max)(md, std::fabs(a[i] - b[i]));
                return md;
            };
            auto fnv1a_bytes = [](uint64_t h, const void* p, size_t nb) -> uint64_t {
                const uint8_t* b = static_cast<const uint8_t*>(p);
                for (size_t i = 0; i < nb; ++i) { h ^= (uint64_t) b[i]; h *= 1099511628211ull; }
                return h;
            };
            auto hash_t0 = [&](const Snapshot& s, const std::vector<uint8_t>& q) -> uint64_t {
                uint64_t h = 14695981039346656037ull;
                h = fnv1a_bytes(h, s.r_out.data(), (size_t) D * sizeof(float));
                h = fnv1a_bytes(h, s.rs.data(), (size_t) HC * sizeof(float));
                h = fnv1a_bytes(h, s.inject.data(), (size_t) HC * sizeof(float));
                h = fnv1a_bytes(h, s.mixed.data(), (size_t) N * sizeof(float));
                h = fnv1a_bytes(h, q.data(), q1_bytes);
                return h;
            };
            // Build widths: 2..T (2..8), plus wide widths (9, 12, 16, kFusedGrWideT) when exact AoS covers wide T.
            std::vector<int> test_widths;
            for (int tt = 2; tt <= T; ++tt) test_widths.push_back(tt);
            int max_tw = T;
            if constexpr (strata::kernels::kFusedGrWideT > T) {
                if (test_wide_aos) {
                    const int wide_cands[] = {9, 12, 16, strata::kernels::kFusedGrWideT};
                    for (int w : wide_cands) {
                        if (w > T && w <= strata::kernels::kFusedGrWideT &&
                            std::find(test_widths.begin(), test_widths.end(), w) == test_widths.end()) {
                            test_widths.push_back(w);
                            if (w > max_tw) max_tw = w;
                        }
                    }
                }
            }
            // Dedicated scratch for wide widths (> T) so token 0 uses identical inputs as T=1..8.
            float *dw_r = nullptr, *dw_bo = nullptr, *dw_inj = nullptr, *dw_lo = nullptr, *dw_rs = nullptr, *dw_inj_out = nullptr, *dw_mixed = nullptr, *dw_xn = nullptr;
            uint8_t* dw_q = nullptr;
            std::vector<float> hw_r, hw_bo, hw_inj;
            if (max_tw > T) {
                hw_r.resize((size_t) max_tw * D);
                hw_bo.resize((size_t) max_tw * N);
                hw_inj.resize((size_t) max_tw * HC);
                for (int t = 0; t < max_tw; ++t) {
                    const int src_t = t % T;
                    std::memcpy(hw_r.data() + (size_t) t * D, r.data() + (size_t) src_t * D, (size_t) D * sizeof(float));
                    std::memcpy(hw_bo.data() + (size_t) t * N, bo.data() + (size_t) src_t * N, (size_t) N * sizeof(float));
                    std::memcpy(hw_inj.data() + (size_t) t * HC, inj.data() + (size_t) src_t * HC, (size_t) HC * sizeof(float));
                }
                check(cudaMalloc(&dw_r, hw_r.size() * sizeof(float)), "n23 dw_r");
                check(cudaMalloc(&dw_bo, hw_bo.size() * sizeof(float)), "n23 dw_bo");
                check(cudaMalloc(&dw_inj, hw_inj.size() * sizeof(float)), "n23 dw_inj");
                check(cudaMalloc(&dw_lo, (size_t) max_tw * LR * sizeof(float)), "n23 dw_lo");
                check(cudaMalloc(&dw_rs, (size_t) max_tw * HC * sizeof(float)), "n23 dw_rs");
                check(cudaMalloc(&dw_inj_out, (size_t) max_tw * HC * sizeof(float)), "n23 dw_inj_out");
                check(cudaMalloc(&dw_mixed, (size_t) max_tw * N * sizeof(float)), "n23 dw_mixed");
                check(cudaMalloc(&dw_xn, (size_t) max_tw * D * sizeof(float)), "n23 dw_xn");
                check(cudaMalloc(&dw_q, (size_t) max_tw * q1_bytes), "n23 dw_q");
                check(cudaMemcpy(dw_bo, hw_bo.data(), hw_bo.size() * sizeof(float), cudaMemcpyHostToDevice), "n23 bo");
                check(cudaMemcpy(dw_inj, hw_inj.data(), hw_inj.size() * sizeof(float), cudaMemcpyHostToDevice), "n23 inj");
            }
            auto run_read_x = [&](int tt, int qinj) {
                if (tt <= T) {
                    std::vector<FusedGrArgs> qa(args.begin(), args.begin() + tt);
                    for (int t = 0; t < tt; ++t) {
                        qa[t].q8_down = d_qd;
                        qa[t].q8_up = d_qu;
                        qa[t].w_inject = qinj ? nullptr : d_inject;
                        qa[t].q8_inject = qinj ? d_qi : nullptr;
                        qa[t].q8_mixed = d_q + (size_t) t * q1_bytes;
                        qa[t].q8_cnt = d_cnt;
                    }
                    check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "t1 R");
                    check(cudaMemsetAsync(d_q, 0x5a, qbytes, stream), "t1 q poison");
                    const bool wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                    check(cudaStreamSynchronize(stream), "t1 sync");
                    Snapshot s = snapshot();
                    std::vector<uint8_t> q((size_t) tt * q1_bytes);
                    check(cudaMemcpy(q.data(), d_q, q.size(), cudaMemcpyDeviceToHost), "t1 q read");
                    if (!wrote) {
                        std::printf("    *** AoS default read did not write at T=%d qinj=%d ***\n", tt, qinj);
                        ++t1_bad;
                    }
                    return std::make_pair(std::move(s), std::move(q));
                }
                std::vector<FusedGrArgs> qa((size_t) tt);
                for (int t = 0; t < tt; ++t) {
                    qa[(size_t) t] = args[0];
                    qa[(size_t) t].R = dw_r + (size_t) t * D;
                    qa[(size_t) t].R_out = dw_r + (size_t) t * D;
                    qa[(size_t) t].bo_prev = dw_bo + (size_t) t * N;
                    qa[(size_t) t].inj_prev = dw_inj + (size_t) t * HC;
                    qa[(size_t) t].lo = dw_lo + (size_t) t * LR;
                    qa[(size_t) t].rs = dw_rs + (size_t) t * HC;
                    qa[(size_t) t].inject_out = dw_inj_out + (size_t) t * HC;
                    qa[(size_t) t].mixed = dw_mixed + (size_t) t * N;
                    qa[(size_t) t].q8_down = d_qd;
                    qa[(size_t) t].q8_up = d_qu;
                    qa[(size_t) t].w_inject = qinj ? nullptr : d_inject;
                    qa[(size_t) t].q8_inject = qinj ? d_qi : nullptr;
                    qa[(size_t) t].q8_mixed = dw_q + (size_t) t * q1_bytes;
                    qa[(size_t) t].q8_cnt = d_cnt;
                }
                check(cudaMemcpyAsync(dw_r, hw_r.data(), (size_t) tt * D * sizeof(float), cudaMemcpyHostToDevice, stream), "t1w R");
                check(cudaMemsetAsync(dw_q, 0x5a, (size_t) tt * q1_bytes, stream), "t1w q poison");
                const bool wrote = fused_gr_read_multi(qa.data(), tt, dw_xn, stream);
                check(cudaStreamSynchronize(stream), "t1w sync");
                Snapshot s;
                s.r_out.resize((size_t) D);
                s.rs.resize((size_t) HC);
                s.inject.resize((size_t) HC);
                s.mixed.resize((size_t) N);
                check(cudaMemcpy(s.r_out.data(), dw_r, (size_t) D * sizeof(float), cudaMemcpyDeviceToHost), "t1w r_out");
                check(cudaMemcpy(s.rs.data(), dw_rs, (size_t) HC * sizeof(float), cudaMemcpyDeviceToHost), "t1w rs");
                check(cudaMemcpy(s.inject.data(), dw_inj_out, (size_t) HC * sizeof(float), cudaMemcpyDeviceToHost), "t1w inj");
                check(cudaMemcpy(s.mixed.data(), dw_mixed, (size_t) N * sizeof(float), cudaMemcpyDeviceToHost), "t1w mix");
                std::vector<uint8_t> q(q1_bytes);
                check(cudaMemcpy(q.data(), dw_q, q1_bytes, cudaMemcpyDeviceToHost), "t1w q read");
                if (!wrote) {
                    std::printf("    *** AoS default wide read did not write at T=%d qinj=%d ***\n", tt, qinj);
                    ++t1_bad;
                }
                return std::make_pair(std::move(s), std::move(q));
            };
            uint64_t t1_hash[2] = {0, 0};
            for (int qinj = 0; qinj < 2; ++qinj) {
                auto base = run_read_x(1, qinj);
                t1_hash[qinj] = hash_t0(base.first, base.second);
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                const bool r97_wmma_qinj = (qinj == 1) &&
                                           (strata::core::r9700_q4_hc_wmma() || strata::core::r9700_q4_hc_fp16x2());
                const int r97_wmma_min_t = strata::core::r9700_q4_dense_wmma_min_t();
#else
                const bool r97_wmma_qinj = false;
                const int r97_wmma_min_t = 999999;
#endif
                bool have_wmma_base = false;
                std::vector<float> wb_ro, wb_rs, wb_io, wb_mx;
                std::vector<uint8_t> wb_q;
                auto check_tok0 = [&](int tt, const std::vector<float>& ro, const std::vector<float>& rs_v,
                                      const std::vector<float>& io, const std::vector<float>& mx,
                                      const std::vector<uint8_t>& qv, const char* tag) {
                    if (r97_wmma_qinj && tt >= r97_wmma_min_t) {
                        if (!have_wmma_base) {
                            const float md_ro = max_diff_x(base.first.r_out, ro, (size_t) D);
                            const float md_rs = max_diff_x(base.first.rs, rs_v, (size_t) HC);
                            const float md_io = max_diff_x(base.first.inject, io, (size_t) HC);
                            const float md_mx = max_diff_x(base.first.mixed, mx, (size_t) N);
                            if (md_ro != 0.0f || md_rs > 1e-4f || md_io > 5e-2f || md_mx > 5e-2f) {
                                std::printf("    *** R9700 fast WMMA %s T=%d qinj=%d exceeds tol vs T=1: r_out=%.3e rs=%.3e inj=%.3e mix=%.3e ***\n",
                                            tag, tt, qinj, md_ro, md_rs, md_io, md_mx);
                                ++t1_bad;
                            }
                            wb_ro.assign(ro.begin(), ro.begin() + D);
                            wb_rs.assign(rs_v.begin(), rs_v.begin() + HC);
                            wb_io.assign(io.begin(), io.begin() + HC);
                            wb_mx.assign(mx.begin(), mx.begin() + N);
                            wb_q.assign(qv.begin(), qv.begin() + q1_bytes);
                            have_wmma_base = true;
                        } else {
                            const bool d_ro = std::memcmp(wb_ro.data(), ro.data(), (size_t) D * 4) != 0;
                            const bool d_rs = std::memcmp(wb_rs.data(), rs_v.data(), (size_t) HC * 4) != 0;
                            const bool d_inj = std::memcmp(wb_io.data(), io.data(), (size_t) HC * 4) != 0;
                            const bool d_mx = std::memcmp(wb_mx.data(), mx.data(), (size_t) N * 4) != 0;
                            const bool d_qimg = std::memcmp(wb_q.data(), qv.data(), q1_bytes) != 0;
                            if (d_ro || d_rs || d_inj || d_mx || d_qimg) {
                                std::printf("    *** R9700 fast WMMA %s T=%d qinj=%d token 0 DIFFER vs T=%d: r_out=%.3e rs=%.3e inj=%.3e mix=%.3e q8=%d ***\n",
                                            tag, tt, qinj, r97_wmma_min_t,
                                            max_diff_x(wb_ro, ro, (size_t) D), max_diff_x(wb_rs, rs_v, (size_t) HC),
                                            max_diff_x(wb_io, io, (size_t) HC), max_diff_x(wb_mx, mx, (size_t) N),
                                            (int) d_qimg);
                                ++t1_bad;
                            }
                        }
                        return;
                    }
                    const bool d_ro = std::memcmp(base.first.r_out.data(), ro.data(), (size_t) D * 4) != 0;
                    const bool d_rs = std::memcmp(base.first.rs.data(), rs_v.data(), (size_t) HC * 4) != 0;
                    const bool d_inj = std::memcmp(base.first.inject.data(), io.data(), (size_t) HC * 4) != 0;
                    const bool d_mx = std::memcmp(base.first.mixed.data(), mx.data(), (size_t) N * 4) != 0;
                    const bool d_qimg = std::memcmp(base.second.data(), qv.data(), q1_bytes) != 0;
                    if (d_ro || d_rs || d_inj || d_mx || d_qimg) {
                        std::printf("    *** AoS default %s T=1 vs T=%d qinj=%d token 0 DIFFER: r_out=%.3e rs=%.3e inj=%.3e mix=%.3e q8=%d ***\n",
                                    tag, tt, qinj,
                                    max_diff_x(base.first.r_out, ro, (size_t) D),
                                    max_diff_x(base.first.rs, rs_v, (size_t) HC),
                                    max_diff_x(base.first.inject, io, (size_t) HC),
                                    max_diff_x(base.first.mixed, mx, (size_t) N),
                                    (int) d_qimg);
                        ++t1_bad;
                    }
                };
                for (int tt : test_widths) {
                    auto win = run_read_x(tt, qinj);
                    check_tok0(tt, win.first.r_out, win.first.rs, win.first.inject, win.first.mixed, win.second,
                               tt <= T ? "narrow" : "wide");
                }
            }
            if (max_tw > T) {
                cudaFree(dw_r); cudaFree(dw_bo); cudaFree(dw_inj); cudaFree(dw_lo); cudaFree(dw_rs);
                cudaFree(dw_inj_out); cudaFree(dw_mixed); cudaFree(dw_xn); cudaFree(dw_q);
            }
            set_soa_x(prev_soa_x ? saved_soa_x.c_str() : nullptr);
            set_fast_x(prev_fast_x ? saved_fast_x.c_str() : nullptr);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
            const char* backend_tag = "HIP";
#else
            const char* backend_tag = "CUDA";
#endif
#if defined(STRATA_Q4_OPT)
            const char* opt_tag = "q4_opt=1";
#else
            const char* opt_tag = "q4_opt=0";
#endif
            std::printf("  fused GR AoS default T=1 vs T=2..%d (N2.3 %s %s order=AoS-serial-t0, fnv1a qinj0=0x%016llx qinj1=0x%016llx): %s\n",
                        max_tw, backend_tag, opt_tag,
                        (unsigned long long) t1_hash[0], (unsigned long long) t1_hash[1],
                        t1_bad ? "FAIL" : "pass");
            bad += t1_bad;
        }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
        // Opt-in STRATA_HC_SOA128=1 parity:
        //   1. fused_gr_dequant_q8_0 bijection (0-ULP vs AoS for both q8_down and q8_up)
        //   2. T=1..8 decode/verify 0-ULP parity (r_out, rs, inject, mixed, q8_mixed) vs AoS
        //   3. T=16 with the opt-in requested must preserve the default wide dispatch and results.
        if constexpr (N == 2048 && HC == 4 && LR == 256) {
            int soa_bad = 0;
            const char* prev_soa = std::getenv("STRATA_HC_SOA128");
            const std::string saved_soa = prev_soa ? prev_soa : "";
            auto set_soa = [](const char* val) {
#if defined(_WIN32)
                _putenv_s("STRATA_HC_SOA128", val ? val : "");
#else
                if (val) setenv("STRATA_HC_SOA128", val, 1);
                else unsetenv("STRATA_HC_SOA128");
#endif
            };
            const size_t qd_bytes = (size_t) (LR * D / 32) * 34;
            const size_t qu_bytes = (size_t) (D * LR / 32) * 34;
            uint8_t *d_qd_soa = nullptr, *d_qu_soa = nullptr;
            check(cudaMalloc(&d_qd_soa, qd_bytes), "soa qd");
            check(cudaMalloc(&d_qu_soa, qu_bytes), "soa qu");
            check(cudaMemcpyAsync(d_qd_soa, d_qd, qd_bytes, cudaMemcpyDeviceToDevice, stream), "soa qd copy");
            check(cudaMemcpyAsync(d_qu_soa, d_qu, qu_bytes, cudaMemcpyDeviceToDevice, stream), "soa qu copy");

            set_soa("1");
            const bool use_soa = fused_gr_hc_soa128_enabled();
            const char* wide_env = std::getenv("STRATA_HC_WIDE");
            const bool wide = kFusedGrWideT > kFusedGrMaxT && (!wide_env || !*wide_env || std::atoi(wide_env) != 0)
                              && dense_i8_tc_supported() && dense_i8_tc_type_ok(8);
            if (wide && use_soa) {
                std::printf("    *** STRATA_HC_SOA128 would replace wide AoS with slices ***\n");
                ++soa_bad;
            } else if (use_soa && (!fused_gr_hc_soa128_repack_inplace(d_qd_soa, D, LR, false, stream) ||
                                   !fused_gr_hc_soa128_repack_inplace(d_qu_soa, LR, D, true, stream))) {
                ++soa_bad;
            } else {
                if (use_soa) {
                    // 1. Dequant bijection check (AoS vs SoA128 for both q8_down and q8_up)
                    const int64_t nb_d = (int64_t) LR * D / 32;
                    const int64_t nb_u = (int64_t) D * LR / 32;
                    const size_t max_bf16 = (size_t) (std::max)(nb_d, nb_u) * 32 * sizeof(uint16_t);
                    uint16_t *d_bf_aos = nullptr, *d_bf_soa = nullptr;
                    check(cudaMalloc(&d_bf_aos, max_bf16), "soa bf aos");
                    check(cudaMalloc(&d_bf_soa, max_bf16), "soa bf soa");
                    std::vector<uint16_t> h_aos(max_bf16 / 2), h_soa(max_bf16 / 2);
                    for (int which = 0; which < 2; ++which) {
                        const int64_t nb = which == 0 ? nb_d : nb_u;
                        const size_t bytes = (size_t) nb * 32 * sizeof(uint16_t);
                        fused_gr_dequant_q8_0(which == 0 ? d_qd : d_qu, d_bf_aos, nb, stream);
                        fused_gr_dequant_q8_0(which == 0 ? d_qd_soa : d_qu_soa, d_bf_soa, nb, stream);
                        check(cudaStreamSynchronize(stream), "soa deq sync");
                        check(cudaMemcpy(h_aos.data(), d_bf_aos, bytes, cudaMemcpyDeviceToHost), "soa deq aos");
                        check(cudaMemcpy(h_soa.data(), d_bf_soa, bytes, cudaMemcpyDeviceToHost), "soa deq soa");
                        if (std::memcmp(h_aos.data(), h_soa.data(), bytes) != 0) {
                            std::printf("    *** STRATA_HC_SOA128 dequant %s DIFFER ***\n", which == 0 ? "down" : "up");
                            ++soa_bad;
                        }
                    }
                    cudaFree(d_bf_aos); cudaFree(d_bf_soa);

                    // 2. T=1..8 0-ULP decode/verify parity vs AoS (both w_inject and q8_inject).
                    //    Every T and qinj runs to completion (no early exit) and every field is reported, so one
                    //    width cannot hide the others.
                    for (int tt = 1; tt <= T; ++tt) {
                        for (int qinj = 0; qinj < 2; ++qinj) {
                            Snapshot s_aos, s_soa;
                            std::vector<uint8_t> q_aos((size_t) tt * (N / 32) * 36);
                            std::vector<uint8_t> q_soa(q_aos.size());
                            for (int mode = 0; mode < 2; ++mode) {
                                set_soa(mode == 0 ? "0" : "1");
                                std::vector<FusedGrArgs> qa(args.begin(), args.begin() + tt);
                                for (int t = 0; t < tt; ++t) {
                                    qa[t].q8_down = mode == 0 ? d_qd : d_qd_soa;
                                    qa[t].q8_up = mode == 0 ? d_qu : d_qu_soa;
                                    qa[t].w_inject = qinj ? nullptr : d_inject;
                                    qa[t].q8_inject = qinj ? d_qi : nullptr;
                                    qa[t].q8_mixed = d_q + (size_t) t * (N / 32) * 36;
                                    qa[t].q8_cnt = d_cnt;
                                }
                                check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "soa R");
                                check(cudaMemsetAsync(d_q, 0x5a, qbytes, stream), "soa q");
                                const bool wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                                check(cudaStreamSynchronize(stream), "soa sync");
                                if (!wrote) { ++soa_bad; break; }
                                if (mode == 0) {
                                    s_aos = snapshot();
                                    check(cudaMemcpy(q_aos.data(), d_q, q_aos.size(), cudaMemcpyDeviceToHost), "soa qaos");
                                } else {
                                    s_soa = snapshot();
                                    check(cudaMemcpy(q_soa.data(), d_q, q_soa.size(), cudaMemcpyDeviceToHost), "soa qsoa");
                                }
                            }
                            // compare only when both modes produced snapshots (!wrote breaks with empty vectors);
                            // soa_bad stays counted so every T and qinj still reports its own diff
                            if (!s_aos.rs.empty() && !s_soa.rs.empty() &&
                                (std::memcmp(s_soa.r_out.data(), s_aos.r_out.data(), (size_t) tt * D * 4) != 0 ||
                                 std::memcmp(s_soa.rs.data(), s_aos.rs.data(), (size_t) tt * HC * 4) != 0 ||
                                 std::memcmp(s_soa.inject.data(), s_aos.inject.data(), (size_t) tt * HC * 4) != 0 ||
                                 std::memcmp(s_soa.mixed.data(), s_aos.mixed.data(), (size_t) tt * N * 4) != 0 ||
                                 std::memcmp(q_soa.data(), q_aos.data(), q_aos.size()) != 0)) {
                                auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b, size_t n) {
                                    float md = 0.0f;
                                    for (size_t i = 0; i < n; ++i) md = (std::max)(md, std::fabs(a[i] - b[i]));
                                    return md;
                                };
                                std::printf("    *** STRATA_HC_SOA128 vs AoS T=%d qinj=%d DIFFER: r_out=%.3e rs=%.3e inj=%.3e mix=%.3e q8=%d ***\n",
                                            tt, qinj,
                                            max_diff(s_soa.r_out, s_aos.r_out, (size_t) tt * D),
                                            max_diff(s_soa.rs, s_aos.rs, (size_t) tt * HC),
                                            max_diff(s_soa.inject, s_aos.inject, (size_t) tt * HC),
                                            max_diff(s_soa.mixed, s_aos.mixed, (size_t) tt * N),
                                            std::memcmp(q_soa.data(), q_aos.data(), q_aos.size()) != 0);
                                ++soa_bad;
                            }
                        }
                    }
                }
                // 3. Use the same contiguous window in both modes, including when HC_WIDE=0 forces slices.
                if constexpr (kFusedGrWideT > kFusedGrMaxT) {
                    if (wide || use_soa) {
                        constexpr int TW = kFusedGrWideT < 16 ? kFusedGrWideT : 16;
                        const size_t w_qbytes = (size_t) TW * (N / 32) * 36;
                        std::vector<float> wr((size_t) TW * D), wbo((size_t) TW * N), winj((size_t) TW * HC);
                        for (int t = 0; t < TW; ++t) {
                            const int src_t = t % T;
                            std::copy(r.begin() + (size_t) src_t * D, r.begin() + (size_t) (src_t + 1) * D, wr.begin() + (size_t) t * D);
                            std::copy(bo.begin() + (size_t) src_t * N, bo.begin() + (size_t) (src_t + 1) * N, wbo.begin() + (size_t) t * N);
                            std::copy(inj.begin() + (size_t) src_t * HC, inj.begin() + (size_t) (src_t + 1) * HC, winj.begin() + (size_t) t * HC);
                        }
                        float *wd_r = nullptr, *wd_ro = nullptr, *wd_bo = nullptr, *wd_in = nullptr;
                        float *wd_lo = nullptr, *wd_rs = nullptr, *wd_io = nullptr, *wd_mx = nullptr, *wd_xn = nullptr;
                        uint8_t* wd_q = nullptr;
                        check(cudaMalloc(&wd_r, wr.size() * sizeof(float)), "soaw R");
                        check(cudaMalloc(&wd_ro, wr.size() * sizeof(float)), "soaw Ro");
                        check(cudaMalloc(&wd_bo, wbo.size() * sizeof(float)), "soaw bo");
                        check(cudaMalloc(&wd_in, winj.size() * sizeof(float)), "soaw in");
                        check(cudaMalloc(&wd_lo, (size_t) TW * LR * sizeof(float)), "soaw lo");
                        check(cudaMalloc(&wd_rs, (size_t) TW * HC * sizeof(float)), "soaw rs");
                        check(cudaMalloc(&wd_io, (size_t) TW * HC * sizeof(float)), "soaw io");
                        check(cudaMalloc(&wd_mx, (size_t) TW * N * sizeof(float)), "soaw mx");
                        check(cudaMalloc(&wd_xn, (size_t) TW * D * sizeof(float)), "soaw xn");
                        check(cudaMalloc(&wd_q, w_qbytes), "soaw q");
                        check(cudaMemcpyAsync(wd_bo, wbo.data(), wbo.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "soaw bo cp");
                        check(cudaMemcpyAsync(wd_in, winj.data(), winj.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "soaw in cp");

                        std::vector<FusedGrArgs> wa(TW);
                        for (int t = 0; t < TW; ++t) {
                            wa[t].R = wd_r + (size_t) t * D;
                            wa[t].R_out = wd_ro + (size_t) t * D;
                            wa[t].apply = true;
                            wa[t].bo_prev = wd_bo + (size_t) t * N;
                            wa[t].inj_prev = wd_in + (size_t) t * HC;
                            wa[t].w_norm = d_norm;
                            wa[t].w_down = d_down;
                            wa[t].w_up = d_up;
                            wa[t].w_inject = d_inject;
                            wa[t].eps = eps;
                            wa[t].lo = wd_lo + (size_t) t * LR;
                            wa[t].rs = wd_rs + (size_t) t * HC;
                            wa[t].inject_out = wd_io + (size_t) t * HC;
                            wa[t].mixed = wd_mx + (size_t) t * N;
                            wa[t].q8_mixed = wd_q + (size_t) t * (N / 32) * 36;
                            wa[t].q8_cnt = d_cnt;
                        }
                        std::vector<float> ref_mx((size_t) TW * N), soa_mx((size_t) TW * N);
                        std::vector<float> ref_rs((size_t) TW * HC), soa_rs((size_t) TW * HC);
                        std::vector<uint8_t> ref_q(w_qbytes), soa_q(w_qbytes);

                        // Wide writes all normalized activations. Slices use only a prefix of each scratch region.
                        float* tail = wd_xn + (size_t) TW * D - 1;
                        float ref_tail, soa_tail;
                        check(cudaMemsetAsync(tail, 0xff, sizeof(float), stream), "soaw poison ref");
                        set_soa("0");
                        for (int t = 0; t < TW; ++t) { wa[t].q8_down = d_qd; wa[t].q8_up = d_qu; }
                        check(cudaMemcpyAsync(wd_r, wr.data(), wr.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "soaw R ref");
                        check(cudaMemsetAsync(wd_q, 0x5a, w_qbytes, stream), "soaw q ref");
                        const bool w_ref = fused_gr_read_multi(wa.data(), TW, wd_xn, stream);
                        check(cudaMemcpyAsync(&ref_tail, tail, sizeof(float), cudaMemcpyDeviceToHost, stream), "soaw ref tail");
                        check(cudaStreamSynchronize(stream), "soaw ref sync");
                        check(cudaMemcpy(ref_mx.data(), wd_mx, ref_mx.size() * sizeof(float), cudaMemcpyDeviceToHost), "soaw rmx");
                        check(cudaMemcpy(ref_rs.data(), wd_rs, ref_rs.size() * sizeof(float), cudaMemcpyDeviceToHost), "soaw rrs");
                        check(cudaMemcpy(ref_q.data(), wd_q, w_qbytes, cudaMemcpyDeviceToHost), "soaw rq");

                        check(cudaMemsetAsync(tail, 0xff, sizeof(float), stream), "soaw poison opt");
                        set_soa("1");
                        for (int t = 0; t < TW; ++t) { wa[t].q8_down = d_qd_soa; wa[t].q8_up = d_qu_soa; }
                        check(cudaMemcpyAsync(wd_r, wr.data(), wr.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "soaw R soa");
                        check(cudaMemsetAsync(wd_q, 0xa5, w_qbytes, stream), "soaw q soa");
                        check(cudaMemsetAsync(wd_mx, 0xff, (size_t) TW * N * sizeof(float), stream), "soaw poison mixed");
                        check(cudaMemsetAsync(wd_rs, 0xff, (size_t) TW * HC * sizeof(float), stream), "soaw poison rs");
                        const bool w_soa = fused_gr_read_multi(wa.data(), TW, wd_xn, stream);
                        check(cudaMemcpyAsync(&soa_tail, tail, sizeof(float), cudaMemcpyDeviceToHost, stream), "soaw opt tail");
                        check(cudaStreamSynchronize(stream), "soaw soa sync");
                        check(cudaMemcpy(soa_mx.data(), wd_mx, soa_mx.size() * sizeof(float), cudaMemcpyDeviceToHost), "soaw smx");
                        check(cudaMemcpy(soa_rs.data(), wd_rs, soa_rs.size() * sizeof(float), cudaMemcpyDeviceToHost), "soaw srs");
                        check(cudaMemcpy(soa_q.data(), wd_q, w_qbytes, cudaMemcpyDeviceToHost), "soaw sq");

                        bool finite_ok = !wide || (std::isfinite(ref_tail) && std::isfinite(soa_tail));
                        for (float v : soa_mx) if (!std::isfinite(v)) { finite_ok = false; break; }
                        for (float v : soa_rs) if (!std::isfinite(v)) { finite_ok = false; break; }
                        if (!w_ref || !w_soa || !finite_ok ||
                            std::memcmp(soa_mx.data(), ref_mx.data(), ref_mx.size() * sizeof(float)) != 0 ||
                            std::memcmp(soa_rs.data(), ref_rs.data(), ref_rs.size() * sizeof(float)) != 0 ||
                            std::memcmp(soa_q.data(), ref_q.data(), w_qbytes) != 0) {
                            std::printf("    *** STRATA_HC_SOA128 T=%d DIFFER (wide=%d finite=%d) ***\n", TW, wide, finite_ok);
                            ++soa_bad;
                        }
                        cudaFree(wd_r); cudaFree(wd_ro); cudaFree(wd_bo); cudaFree(wd_in);
                        cudaFree(wd_lo); cudaFree(wd_rs); cudaFree(wd_io); cudaFree(wd_mx);
                        cudaFree(wd_xn); cudaFree(wd_q);
                    }
                }
            }
            fused_gr_hc_soa128_unregister(d_qd_soa);
            fused_gr_hc_soa128_unregister(d_qu_soa);
            set_soa(prev_soa ? saved_soa.c_str() : nullptr);
            cudaFree(d_qd_soa); cudaFree(d_qu_soa);
            std::printf("  fused GR STRATA_HC_SOA128 (%s): %s\n", wide ? "wide AoS retained" : "repack",
                        soa_bad ? "FAIL" : use_soa || wide ? "pass" : "skipped");
            bad += soa_bad;
        }
#endif
        cudaFree(d_qd); cudaFree(d_qu); cudaFree(d_qi);
#if (defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)) && !defined(STRATA_HIP_GFX906)
        // Counter-free q8_mixed path (q8_cnt == nullptr, used by MTP when STRATA_QFUSE_HC_LOCAL=1 on wave32 HIP where
        // STRATA_GR_FAST_BUILD == 0): must return true and write identical q8_1 bytes across T=1..8 and graph replays,
        // and must return false without writing when STRATA_QFUSE_HC_LOCAL=0 and q8_cnt == nullptr.
        if (!v3) {
            int cf_bad = 0;
            const char* prev_loc = std::getenv("STRATA_QFUSE_HC_LOCAL");
            const std::string saved_loc = prev_loc ? prev_loc : "";
#if defined(_WIN32)
            _putenv_s("STRATA_QFUSE_HC_LOCAL", "1");
#else
            setenv("STRATA_QFUSE_HC_LOCAL", "1", 1);
#endif
            for (int tt = 1; tt <= T && !cf_bad; ++tt) {
                std::vector<FusedGrArgs> qa(args.begin(), args.begin() + tt);
                for (int t = 0; t < tt; ++t) { qa[t].q8_mixed = d_q + (size_t) t * (N / 32) * 36; qa[t].q8_cnt = nullptr; }
                for (int rep = 0; rep < 2 && !cf_bad; ++rep) {
                    check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "cf R");
                    check(cudaMemsetAsync(d_q, 0xff, qbytes, stream), "cf poison");
                    bool wrote = false;
                    cudaGraph_t qg = nullptr;
                    cudaGraphExec_t qx = nullptr;
                    if (rep == 0) {
                        wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                    } else {
                        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cf begin");
                        wrote = fused_gr_read_multi(qa.data(), tt, d_xn, stream);
                        check(cudaStreamEndCapture(stream, &qg), "cf end");
                        check(cudaGraphInstantiate(&qx, qg, nullptr, nullptr, 0), "cf inst");
                        check(cudaGraphLaunch(qx, stream), "cf replay 1");
                        check(cudaMemsetAsync(d_q, 0x5a, qbytes, stream), "cf poison 2");
                        check(cudaMemcpyAsync(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "cf R2");
                        check(cudaGraphLaunch(qx, stream), "cf replay 2");
                    }
                    strata::kernels::native_quantize_q8_1(d_mixed, d_ref, N, tt, stream);
                    check(cudaStreamSynchronize(stream), "cf sync");
                    if (qx) { cudaGraphExecDestroy(qx); cudaGraphDestroy(qg); }
                    check(cudaMemcpy(hq.data(), d_q, (size_t) tt * (N / 32) * 36, cudaMemcpyDeviceToHost), "cf read");
                    check(cudaMemcpy(hr.data(), d_ref, (size_t) tt * (N / 32) * 36, cudaMemcpyDeviceToHost), "cf ref");
                    if (!wrote || std::memcmp(hq.data(), hr.data(), (size_t) tt * (N / 32) * 36) != 0) ++cf_bad;
                }
            }
#if defined(_WIN32)
            _putenv_s("STRATA_QFUSE_HC_LOCAL", "0");
#else
            setenv("STRATA_QFUSE_HC_LOCAL", "0", 1);
#endif
            {
                std::vector<FusedGrArgs> qa(args.begin(), args.begin() + 2);
                for (int t = 0; t < 2; ++t) { qa[t].q8_mixed = d_q + (size_t) t * (N / 32) * 36; qa[t].q8_cnt = nullptr; }
                check(cudaMemsetAsync(d_q, 0xa5, qbytes, stream), "cf off poison");
                const bool wrote = fused_gr_read_multi(qa.data(), 2, d_xn, stream);
                check(cudaStreamSynchronize(stream), "cf off sync");
                check(cudaMemcpy(hq.data(), d_q, (size_t) 2 * (N / 32) * 36, cudaMemcpyDeviceToHost), "cf off read");
                bool untouched = true;
                for (size_t i = 0; i < (size_t) 2 * (N / 32) * 36; ++i) untouched = untouched && (hq[i] == 0xa5);
                if (wrote || !untouched) ++cf_bad;
            }
#if defined(_WIN32)
            _putenv_s("STRATA_QFUSE_HC_LOCAL", prev_loc ? saved_loc.c_str() : "");
#else
            if (prev_loc) setenv("STRATA_QFUSE_HC_LOCAL", saved_loc.c_str(), 1);
            else unsetenv("STRATA_QFUSE_HC_LOCAL");
#endif
            std::printf("  fused GR counter-free q8_1 (q8_cnt == nullptr), T 1..8, direct/graph + LOCAL=0 guard: %s\n",
                        cf_bad ? "FAIL" : "pass");
            bad += cf_bad;
        }
#endif
        cudaFree(d_q); cudaFree(d_ref); cudaFree(d_cnt);
    }

    // #3948: STRATA_QFUSE in a verify window of TWO GROUPS (verify.cpp gr_read_group with G = 2): the window's tokens are
    // read in two calls one after the other, the same group counters, each call with its own tokens' destinations - the
    // attention half's xq_ is indexed from the group's first token, the expert half's nat_xq_ by the window's token.
    // Fresh random inputs every repetition, 200 repetitions for each T = 2..8 (a race that fires one launch in a hundred
    // shows), direct and as a graph replay. After every repetition: both groups' q8_1 bytes equal what
    // native_quantize_q8_1 makes of `mixed`, nothing outside the written ranges changed, and the counters are back at zero.
    if (!v3) {
        // (STRATA_GRP_REPS=N more repetitions, STRATA_GRP_KEEP_GOING=1 counts every failure instead of stopping at the first: to measure a rare one)
        const int REPS = std::getenv("STRATA_GRP_REPS") ? std::max(1, std::atoi(std::getenv("STRATA_GRP_REPS"))) : 200;
        const bool keep_going = std::getenv("STRATA_GRP_KEEP_GOING") != nullptr;
        const size_t B = (size_t) (N / 32) * 36;   // one token's q8_1 image
        uint8_t *d_qa = nullptr, *d_qb = nullptr, *d_qabs = nullptr, *d_ref2 = nullptr;
        unsigned* d_cnt2 = nullptr;
        check(cudaMalloc(&d_qa, (size_t) T * B), "qfuse2 qa");
        check(cudaMalloc(&d_qb, (size_t) T * B), "qfuse2 qb");
        check(cudaMalloc(&d_qabs, (size_t) T * B), "qfuse2 qabs");
        check(cudaMalloc(&d_ref2, (size_t) T * B), "qfuse2 ref");
        check(cudaMalloc(&d_cnt2, (N / 32) * sizeof(unsigned)), "qfuse2 counters");
        check(cudaMemset(d_cnt2, 0, (N / 32) * sizeof(unsigned)), "qfuse2 counters zero");
        std::mt19937 prng(0x3948u);
        std::normal_distribution<float> pn(0.0f, 0.3f);
        std::vector<uint8_t> g_all((size_t) T * B), g_ref((size_t) T * B), g_a((size_t) T * B), g_b((size_t) T * B);
        std::vector<unsigned> h_cnt(N / 32);
        int g2bad = 0;
        long runs = 0;
        for (int tt = 2; tt <= T && (!g2bad || keep_going); ++tt) {
            const int h = (tt + 1) / 2;   // verify.cpp: tb_/te_ = {0, (T + 1) / 2}, {(T + 1) / 2, T}
            std::vector<FusedGrArgs> rel1(args.begin(), args.begin() + h), rel2(args.begin() + h, args.begin() + tt);
            std::vector<FusedGrArgs> abs1 = rel1, abs2 = rel2;
            for (int t = 0; t < h; ++t) {
                rel1[t].q8_mixed = d_qa + (size_t) t * B;     rel1[t].q8_cnt = d_cnt2;
                abs1[t].q8_mixed = d_qabs + (size_t) t * B;   abs1[t].q8_cnt = d_cnt2;
            }
            for (int t = h; t < tt; ++t) {
                rel2[t - h].q8_mixed = d_qb + (size_t) (t - h) * B;   rel2[t - h].q8_cnt = d_cnt2;
                abs2[t - h].q8_mixed = d_qabs + (size_t) t * B;       abs2[t - h].q8_cnt = d_cnt2;
            }
            cudaGraph_t gg = nullptr;
            cudaGraphExec_t gx = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "qfuse2 begin");
            const bool w1 = fused_gr_read_multi(rel1.data(), h, d_xn, stream);
            const bool w2 = fused_gr_read_multi(rel2.data(), tt - h, d_xn + (size_t) h * D, stream);
            check(cudaStreamEndCapture(stream, &gg), "qfuse2 end");
            check(cudaGraphInstantiate(&gx, gg, nullptr, nullptr, 0), "qfuse2 instantiate");
            if (!w1 || !w2) { std::printf("  QFUSE two groups: T=%d: a group did not write its q8_1\n", tt); ++g2bad; }
            for (int rep = 0; rep < REPS && (!g2bad || keep_going); ++rep) {
                for (auto& x : r) x = pn(prng);
                for (auto& x : bo) x = pn(prng);
                for (auto& x : inj) x = pn(prng);
                check(cudaMemcpy(d_r, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice), "qfuse2 R");
                check(cudaMemcpy(d_bo, bo.data(), bo.size() * sizeof(float), cudaMemcpyHostToDevice), "qfuse2 bo");
                check(cudaMemcpy(d_inj, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice), "qfuse2 inj");
                check(cudaMemsetAsync(d_qa, 0x5a, (size_t) T * B, stream), "qfuse2 poison a");
                check(cudaMemsetAsync(d_qb, 0x5a, (size_t) T * B, stream), "qfuse2 poison b");
                check(cudaMemsetAsync(d_qabs, 0x5a, (size_t) T * B, stream), "qfuse2 poison abs");
                const int mode = rep % 3;   // 0: group-relative, direct; 1: window-indexed, direct; 2: group-relative, graph replay
                if (mode == 0) {
                    fused_gr_read_multi(rel1.data(), h, d_xn, stream);
                    fused_gr_read_multi(rel2.data(), tt - h, d_xn + (size_t) h * D, stream);
                } else if (mode == 1) {
                    fused_gr_read_multi(abs1.data(), h, d_xn, stream);
                    fused_gr_read_multi(abs2.data(), tt - h, d_xn + (size_t) h * D, stream);
                } else {
                    check(cudaGraphLaunch(gx, stream), "qfuse2 replay");
                }
                strata::kernels::native_quantize_q8_1(d_mixed, d_ref2, N, tt, stream);
                check(cudaStreamSynchronize(stream), "qfuse2 sync");
                ++runs;
                check(cudaMemcpy(g_ref.data(), d_ref2, (size_t) tt * B, cudaMemcpyDeviceToHost), "qfuse2 read ref");
                check(cudaMemcpy(h_cnt.data(), d_cnt2, h_cnt.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "qfuse2 read counters");
                for (size_t i = 0; i < h_cnt.size(); ++i)
                    if (h_cnt[i] != 0) {
                        std::printf("  QFUSE two groups: T=%d rep %d: counter %zu left at %u\n", tt, rep, i, h_cnt[i]);
                        ++g2bad;
                        break;
                    }
                if (mode == 1) {
                    check(cudaMemcpy(g_all.data(), d_qabs, (size_t) T * B, cudaMemcpyDeviceToHost), "qfuse2 read abs");
                    if (std::memcmp(g_all.data(), g_ref.data(), (size_t) tt * B) != 0) {
                        for (int t = 0; t < tt; ++t)
                            if (std::memcmp(g_all.data() + (size_t) t * B, g_ref.data() + (size_t) t * B, B) != 0) {
                                std::printf("  QFUSE two groups (window-indexed): T=%d rep %d: token %d (group %d) differs\n", tt, rep, t, t < h ? 0 : 1);
                                int nd = 0;   // where: block = 32 columns, bytes 0-3 the (scale, sum) pair, 4-35 the codes
                                for (size_t o = 0; o < B && nd < 6; ++o)
                                    if (g_all[(size_t) t * B + o] != g_ref[(size_t) t * B + o]) {
                                        std::printf("    block %zu byte %zu (%s): got 0x%02x, separate quantise 0x%02x\n", o / 36, o % 36,
                                                    o % 36 < 4 ? "scale/sum" : "code", g_all[(size_t) t * B + o], g_ref[(size_t) t * B + o]);
                                        ++nd;
                                    }
                                break;
                            }
                        ++g2bad;
                    }
                    for (size_t i = (size_t) tt * B; i < (size_t) T * B; ++i)
                        if (g_all[i] != 0x5a) { std::printf("  QFUSE two groups: T=%d rep %d: wrote past the window at byte %zu\n", tt, rep, i); ++g2bad; break; }
                } else {
                    check(cudaMemcpy(g_a.data(), d_qa, (size_t) T * B, cudaMemcpyDeviceToHost), "qfuse2 read a");
                    check(cudaMemcpy(g_b.data(), d_qb, (size_t) T * B, cudaMemcpyDeviceToHost), "qfuse2 read b");
                    if (std::memcmp(g_a.data(), g_ref.data(), (size_t) h * B) != 0) {
                        std::printf("  QFUSE two groups (group-relative, %s): T=%d rep %d: group 0 differs\n", mode == 2 ? "graph" : "direct", tt, rep);
                        for (size_t o = 0, nd = 0; o < (size_t) h * B && nd < 6; ++o)
                            if (g_a[o] != g_ref[o]) {
                                std::printf("    token %zu block %zu byte %zu (%s): got 0x%02x, separate quantise 0x%02x\n", o / B, (o % B) / 36,
                                            o % 36, o % 36 < 4 ? "scale/sum" : "code", g_a[o], g_ref[o]);
                                ++nd;
                            }
                        ++g2bad;
                    }
                    if (std::memcmp(g_b.data(), g_ref.data() + (size_t) h * B, (size_t) (tt - h) * B) != 0) {
                        std::printf("  QFUSE two groups (group-relative, %s): T=%d rep %d: group 1 differs\n", mode == 2 ? "graph" : "direct", tt, rep);
                        ++g2bad;
                    }
                    for (size_t i = (size_t) h * B; i < (size_t) T * B; ++i)
                        if (g_a[i] != 0x5a) { std::printf("  QFUSE two groups: T=%d rep %d: group 0 wrote past its tokens at byte %zu\n", tt, rep, i); ++g2bad; break; }
                    for (size_t i = (size_t) (tt - h) * B; i < (size_t) T * B; ++i)
                        if (g_b[i] != 0x5a) { std::printf("  QFUSE two groups: T=%d rep %d: group 1 wrote past its tokens at byte %zu\n", tt, rep, i); ++g2bad; break; }
                }
            }
            cudaGraphExecDestroy(gx);
            cudaGraphDestroy(gg);
        }
        // the inputs the rest of the test (and its caller) expect again
        check(cudaDeviceSynchronize(), "qfuse2 done");
        std::printf("  fused GR read + q8_1 (STRATA_QFUSE), a window of two groups, T 2..8, %ld runs (%d random inputs each T), "
                    "group-relative and window-indexed, direct and graph: %s\n", runs, REPS, g2bad ? "FAIL" : "pass");
        bad += g2bad;
        cudaFree(d_qa); cudaFree(d_qb); cudaFree(d_qabs); cudaFree(d_ref2); cudaFree(d_cnt2);
    }
    std::printf("  fused GR multi max-T=8 LDS launch and changing graph replay %s\n",
                bad == 0 ? "pass" : "FAIL");
    check(cudaGraphExecDestroy(graph_exec), "multi graph exec destroy");
    check(cudaGraphDestroy(graph), "multi graph destroy");
    check(cudaStreamDestroy(stream), "multi stream destroy");
    check(cudaFree(d_xn), "free multi xn");
    check(cudaFree(d_mixed), "free multi mixed");
    check(cudaFree(d_inj_out), "free multi injection");
    check(cudaFree(d_rs), "free multi rs");
    check(cudaFree(d_lo), "free multi lo");
    check(cudaFree(d_inj), "free multi inj");
    check(cudaFree(d_bo), "free multi bo");
    check(cudaFree(d_r_out), "free multi R_out");
    check(cudaFree(d_r), "free multi R");
    return bad;
}

#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && (STRATA_VERIFY_MAX_T >= 16)
int fused_wide_hc_parity(const float* d_norm, const uint16_t* d_down, const uint16_t* d_up,
                         const uint16_t* d_inject, float eps) {
    using namespace strata::kernels;
    constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
    constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
    constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
    constexpr int D = HC * N;
    constexpr int MAX_W = 64;
    if constexpr (LR != 256 || HC != 4 || (N % 256) != 0) {
        (void) d_norm; (void) d_down; (void) d_up; (void) d_inject; (void) eps;
        return 0;
    } else {
        int dev = 0, cc_maj = 0;
        check(cudaGetDevice(&dev), "wide get dev");
        check(cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev), "wide cc");
        cc_maj = strata::cc_major_of(cc_maj);
        if (cc_maj < 8) {
            std::printf("  fused GR wide-64 K11-A (STRATA_HC_WIDE_FUSED): skipped (cc %d < 8)\n", cc_maj);
            return 0;
        }
        const char* wide_env = std::getenv("STRATA_HC_WIDE");
        if (wide_env != nullptr && wide_env[0] == '0') {
            std::printf("  fused GR wide-64 K11-A (STRATA_HC_WIDE_FUSED): skipped (STRATA_HC_WIDE=0)\n");
            return 0;
        }

        const char* prev_fused = std::getenv("STRATA_HC_WIDE_FUSED");
        const std::string saved_fused = prev_fused ? prev_fused : "";
        auto set_fused = [](const char* val) {
#if defined(_WIN32)
            _putenv_s("STRATA_HC_WIDE_FUSED", val ? val : "");
#else
            if (val) setenv("STRATA_HC_WIDE_FUSED", val, 1);
            else unsetenv("STRATA_HC_WIDE_FUSED");
#endif
        };

        std::mt19937 rng(20261206);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::vector<float> h_r((size_t) MAX_W * D);
        std::vector<float> h_bo((size_t) MAX_W * N);
        std::vector<float> h_inj_prev((size_t) MAX_W * HC);
        for (int t = 0; t < MAX_W; ++t) {
            for (int c = 0; c < HC; ++c) {
                const float scale = std::pow(4.0f, (float) c);
                for (int d = 0; d < N; ++d) h_r[((size_t) t * HC + c) * N + d] = gauss(rng) * scale;
                h_inj_prev[(size_t) t * HC + c] = gauss(rng) * 1.5f;
            }
            for (int d = 0; d < N; ++d) h_bo[(size_t) t * N + d] = gauss(rng) * 0.5f;
        }

        cudaStream_t stream = nullptr;
        check(cudaStreamCreate(&stream), "wide stream");
        uint8_t *d_qd = nullptr, *d_qu = nullptr, *d_qi = nullptr;
        check(cudaMalloc(&d_qd, (size_t) (LR * D / 32) * 34), "wide qd");
        check(cudaMalloc(&d_qu, (size_t) (D * LR / 32) * 34), "wide qu");
        check(cudaMalloc(&d_qi, (size_t) (HC * D / 32) * 34), "wide qi");
        fused_gr_quantize_q8_0(d_down, d_qd, (int64_t) LR * D / 32, stream);
        fused_gr_quantize_q8_0(d_up, d_qu, (int64_t) D * LR / 32, stream);
        fused_gr_quantize_q8_0(d_inject, d_qi, (int64_t) HC * D / 32, stream);

        const size_t qrow = (size_t) (N / 32) * 36u;
        const size_t qbytes = (size_t) MAX_W * qrow;
        float *d_r = nullptr, *d_r_out = nullptr, *d_bo = nullptr, *d_inj_prev = nullptr;
        float *d_lo = nullptr, *d_rs = nullptr, *d_inj_out = nullptr, *d_mixed = nullptr, *d_xn = nullptr;
        uint8_t *d_q = nullptr, *d_qref = nullptr;
        check(cudaMalloc(&d_r, h_r.size() * sizeof(float)), "wide R");
        check(cudaMalloc(&d_r_out, h_r.size() * sizeof(float)), "wide R_out");
        check(cudaMalloc(&d_bo, h_bo.size() * sizeof(float)), "wide bo");
        check(cudaMalloc(&d_inj_prev, h_inj_prev.size() * sizeof(float)), "wide inj_prev");
        check(cudaMalloc(&d_lo, (size_t) MAX_W * LR * sizeof(float)), "wide lo");
        check(cudaMalloc(&d_rs, (size_t) MAX_W * HC * sizeof(float)), "wide rs");
        check(cudaMalloc(&d_inj_out, (size_t) MAX_W * HC * sizeof(float)), "wide inj_out");
        check(cudaMalloc(&d_mixed, (size_t) MAX_W * N * sizeof(float)), "wide mixed");
        check(cudaMalloc(&d_xn, (size_t) MAX_W * D * sizeof(float)), "wide xn");
        check(cudaMalloc(&d_q, qbytes), "wide q");
        check(cudaMalloc(&d_qref, qbytes), "wide qref");
        check(cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "wide cbo");
        check(cudaMemcpyAsync(d_inj_prev, h_inj_prev.data(), h_inj_prev.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "wide cinj");

        struct WideSnap {
            std::vector<float> r_out, rs, lo, inj, mixed;
            std::vector<uint8_t> q8;
        };
        auto build_args = [&](int tt, bool apply, bool has_inj, bool qinj, bool want_q8) {
            std::vector<FusedGrArgs> a((size_t) tt);
            for (int t = 0; t < tt; ++t) {
                a[t].R = d_r + (size_t) t * D;
                a[t].R_out = d_r_out + (size_t) t * D;
                a[t].apply = apply;
                a[t].bo_prev = d_bo + (size_t) t * N;
                a[t].inj_prev = d_inj_prev + (size_t) t * HC;
                a[t].w_norm = d_norm;
                a[t].w_down = d_down;
                a[t].w_up = d_up;
                a[t].w_inject = (has_inj && !qinj) ? d_inject : nullptr;
                a[t].q8_down = d_qd;
                a[t].q8_up = d_qu;
                a[t].q8_inject = (has_inj && qinj) ? d_qi : nullptr;
                a[t].eps = eps;
                a[t].lo = d_lo + (size_t) t * LR;
                a[t].rs = d_rs + (size_t) t * HC;
                a[t].inject_out = has_inj ? (d_inj_out + (size_t) t * HC) : nullptr;
                a[t].mixed = d_mixed + (size_t) t * N;
                a[t].q8_mixed = want_q8 ? (d_q + (size_t) t * qrow) : nullptr;
                a[t].q8_cnt = nullptr;
            }
            return a;
        };
        auto capture_snap = [&](int tt, bool has_inj, bool want_q8) {
            WideSnap s;
            s.r_out.resize((size_t) tt * D);
            s.rs.resize((size_t) tt * HC);
            s.lo.resize((size_t) tt * LR);
            s.mixed.resize((size_t) tt * N);
            check(cudaMemcpy(s.r_out.data(), d_r_out, s.r_out.size() * 4, cudaMemcpyDeviceToHost), "w rd r_out");
            check(cudaMemcpy(s.rs.data(), d_rs, s.rs.size() * 4, cudaMemcpyDeviceToHost), "w rd rs");
            check(cudaMemcpy(s.lo.data(), d_lo, s.lo.size() * 4, cudaMemcpyDeviceToHost), "w rd lo");
            check(cudaMemcpy(s.mixed.data(), d_mixed, s.mixed.size() * 4, cudaMemcpyDeviceToHost), "w rd mixed");
            if (has_inj) {
                s.inj.resize((size_t) tt * HC);
                check(cudaMemcpy(s.inj.data(), d_inj_out, s.inj.size() * 4, cudaMemcpyDeviceToHost), "w rd inj");
            }
            if (want_q8) {
                s.q8.resize((size_t) tt * qrow);
                check(cudaMemcpy(s.q8.data(), d_q, s.q8.size(), cudaMemcpyDeviceToHost), "w rd q8");
            }
            return s;
        };
        auto max_abs = [](const std::vector<float>& a, const std::vector<float>& b) {
            float md = 0.0f;
            for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
            return md;
        };

        const bool prev_pdl = strata::kernels::pdl_scope();
        strata::kernels::pdl_scope() = true;
        int wbad = 0;
        double worst_mix_rel = 0.0, worst_inj_rel = 0.0;
        int mix_exact_cnt = 0, mix_total_cnt = 0;

        const int ts_list[] = {12, 16, 24, 32, 48, 64};
        for (int tt : ts_list) {
            for (int qinj = 0; qinj < 2; ++qinj) {
                auto a = build_args(tt, true, true, qinj != 0, true);
                set_fused("0");
                check(cudaMemcpyAsync(d_r, h_r.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, stream), "w R0");
                check(cudaMemsetAsync(d_r_out, 0x5a, (size_t) tt * D * 4, stream), "w p0");
                check(cudaMemsetAsync(d_q, 0x5a, (size_t) tt * qrow, stream), "w pq0");
                const bool w0 = fused_gr_read_multi(a.data(), tt, d_xn, stream);
                check(cudaStreamSynchronize(stream), "w s0");
                if (!w0) { ++wbad; continue; }
                const WideSnap s0 = capture_snap(tt, true, true);

                const int modes_n = (tt <= 32) ? 2 : 1;
                for (int mi = 0; mi < modes_n; ++mi) {
                    const int fm = (mi == 0) ? 1 : 2;
                    set_fused(fm == 1 ? "1" : "2");
                    check(cudaMemcpyAsync(d_r, h_r.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, stream), "w R1");
                    check(cudaMemsetAsync(d_r_out, 0x5a, (size_t) tt * D * 4, stream), "w p1");
                    check(cudaMemsetAsync(d_q, 0x5a, (size_t) tt * qrow, stream), "w pq1");
                    const bool w1 = fused_gr_read_multi(a.data(), tt, d_xn, stream);
                    strata::kernels::native_quantize_q8_1(d_mixed, d_qref, N, tt, stream);
                    check(cudaStreamSynchronize(stream), "w s1");
                    const WideSnap s1 = capture_snap(tt, true, true);
                    std::vector<uint8_t> hqref((size_t) tt * qrow);
                    check(cudaMemcpy(hqref.data(), d_qref, hqref.size(), cudaMemcpyDeviceToHost), "w qref");

                    const bool r_exact = std::memcmp(s1.r_out.data(), s0.r_out.data(), s0.r_out.size() * 4) == 0;
                    const bool rs_exact = std::memcmp(s1.rs.data(), s0.rs.data(), s0.rs.size() * 4) == 0;
                    const bool lo_exact = std::memcmp(s1.lo.data(), s0.lo.data(), s0.lo.size() * 4) == 0;
                    const bool q8_exact = w1 && std::memcmp(s1.q8.data(), hqref.data(), hqref.size()) == 0;
                    const double mix_rel = rel_diff(s0.mixed, s1.mixed);
                    const float mix_abs = max_abs(s0.mixed, s1.mixed);
                    const double inj_rel = rel_diff(s0.inj, s1.inj);
                    const float inj_abs = max_abs(s0.inj, s1.inj);
                    worst_mix_rel = std::max(worst_mix_rel, mix_rel);
                    worst_inj_rel = std::max(worst_inj_rel, inj_rel);
                    ++mix_total_cnt;
                    if (std::memcmp(s1.mixed.data(), s0.mixed.data(), s0.mixed.size() * 4) == 0) ++mix_exact_cnt;

                    const bool ok = r_exact && rs_exact && lo_exact && q8_exact &&
                                    mix_rel <= 1e-5 && mix_abs <= 1e-4f &&
                                    inj_rel <= 1e-5 && inj_abs <= 1e-4f;
                    if (!ok) {
                        std::printf("    *** WIDE FUSED=%d T=%d qinj=%d FAIL: r=%d rs=%d lo=%d q8=%d mix(rel=%.3e abs=%.3e) inj(rel=%.3e abs=%.3e) ***\n",
                                    fm, tt, qinj, (int) r_exact, (int) rs_exact, (int) lo_exact, (int) q8_exact,
                                    mix_rel, mix_abs, inj_rel, inj_abs);
                        ++wbad;
                    }
                }
            }
        }

        // Edge cases: apply=false, has_inj=false, want_q8=false at T=16 and T=64
        for (int tt : {16, 64}) {
            for (int ec = 0; ec < 3; ++ec) {
                const bool apply = (ec != 0);
                const bool has_inj = (ec != 1);
                const bool want_q8 = (ec != 2);
                auto a = build_args(tt, apply, has_inj, false, want_q8);
                set_fused("0");
                check(cudaMemcpyAsync(d_r, h_r.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, stream), "we R0");
                check(cudaMemsetAsync(d_r_out, 0x3c, (size_t) tt * D * 4, stream), "we p0");
                const bool w0 = fused_gr_read_multi(a.data(), tt, d_xn, stream);
                check(cudaStreamSynchronize(stream), "we s0");
                const WideSnap s0 = capture_snap(tt, has_inj, want_q8);

                set_fused("1");
                check(cudaMemcpyAsync(d_r, h_r.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, stream), "we R1");
                check(cudaMemsetAsync(d_r_out, 0x3c, (size_t) tt * D * 4, stream), "we p1");
                const bool w1 = fused_gr_read_multi(a.data(), tt, d_xn, stream);
                check(cudaStreamSynchronize(stream), "we s1");
                const WideSnap s1 = capture_snap(tt, has_inj, want_q8);

                const bool ok = (w0 == want_q8) && (w1 == want_q8) &&
                                std::memcmp(s1.r_out.data(), s0.r_out.data(), s0.r_out.size() * 4) == 0 &&
                                std::memcmp(s1.rs.data(), s0.rs.data(), s0.rs.size() * 4) == 0 &&
                                std::memcmp(s1.lo.data(), s0.lo.data(), s0.lo.size() * 4) == 0 &&
                                rel_diff(s0.mixed, s1.mixed) <= 1e-5 &&
                                (!has_inj || rel_diff(s0.inj, s1.inj) <= 1e-5);
                if (!ok) {
                    std::printf("    *** WIDE EDGE ec=%d T=%d FAIL (w0=%d w1=%d mix_rel=%.3e) ***\n",
                                ec, tt, (int) w0, (int) w1, rel_diff(s0.mixed, s1.mixed));
                    ++wbad;
                }
            }
        }

        // CUDA-Graph PDL capture + 2x replay bitwise determinism + --bench (STRATA_HC_WIDE_FUSED=0 vs 1 vs 2)
        for (int tt : ts_list) {
            auto a = build_args(tt, true, true, false, true);
            set_fused("1");
            // Eager reference (also ensures WideGrScratch is allocated outside capture)
            check(cudaMemcpyAsync(d_r, h_r.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, stream), "wg Re");
            check(cudaMemsetAsync(d_r_out, 0x5a, (size_t) tt * D * 4, stream), "wg pe");
            check(cudaMemsetAsync(d_q, 0x5a, (size_t) tt * qrow, stream), "wg pqe");
            const bool we = fused_gr_read_multi(a.data(), tt, d_xn, stream);
            check(cudaStreamSynchronize(stream), "wg se");
            const WideSnap se = capture_snap(tt, true, true);

            cudaGraph_t wg = nullptr;
            cudaGraphExec_t wx = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "wg begin");
            const bool wg_w = fused_gr_read_multi(a.data(), tt, d_xn, stream);
            check(cudaStreamEndCapture(stream, &wg), "wg end");
            check(cudaGraphInstantiate(&wx, wg, nullptr, nullptr, 0), "wg inst");

            WideSnap srep[2];
            for (int rep = 0; rep < 2; ++rep) {
                check(cudaMemcpyAsync(d_r, h_r.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, stream), "wg Rr");
                check(cudaMemsetAsync(d_r_out, 0x5a, (size_t) tt * D * 4, stream), "wg pr");
                check(cudaMemsetAsync(d_q, 0x5a, (size_t) tt * qrow, stream), "wg pqr");
                check(cudaGraphLaunch(wx, stream), "wg replay");
                check(cudaStreamSynchronize(stream), "wg sr");
                srep[rep] = capture_snap(tt, true, true);
            }
            const bool g_ok = we && wg_w &&
                std::memcmp(srep[0].r_out.data(), se.r_out.data(), se.r_out.size() * 4) == 0 &&
                std::memcmp(srep[0].rs.data(), se.rs.data(), se.rs.size() * 4) == 0 &&
                std::memcmp(srep[0].lo.data(), se.lo.data(), se.lo.size() * 4) == 0 &&
                std::memcmp(srep[0].inj.data(), se.inj.data(), se.inj.size() * 4) == 0 &&
                std::memcmp(srep[0].mixed.data(), se.mixed.data(), se.mixed.size() * 4) == 0 &&
                std::memcmp(srep[0].q8.data(), se.q8.data(), se.q8.size()) == 0 &&
                std::memcmp(srep[1].r_out.data(), srep[0].r_out.data(), se.r_out.size() * 4) == 0 &&
                std::memcmp(srep[1].inj.data(), srep[0].inj.data(), se.inj.size() * 4) == 0 &&
                std::memcmp(srep[1].mixed.data(), srep[0].mixed.data(), se.mixed.size() * 4) == 0 &&
                std::memcmp(srep[1].q8.data(), srep[0].q8.data(), se.q8.size()) == 0;
            if (!g_ok) {
                std::printf("    *** WIDE GRAPH T=%d DETERMINISM FAIL ***\n", tt);
                ++wbad;
            }
            check(cudaGraphExecDestroy(wx), "wg xdest");
            check(cudaGraphDestroy(wg), "wg gdest");

            if (g_gr_bench) {
                auto time_mode = [&](const char* mstr) {
                    set_fused(mstr);
                    cudaGraph_t bg = nullptr;
                    cudaGraphExec_t bx = nullptr;
                    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "wb begin");
                    (void) fused_gr_read_multi(a.data(), tt, d_xn, stream);
                    check(cudaStreamEndCapture(stream, &bg), "wb end");
                    check(cudaGraphInstantiate(&bx, bg, nullptr, nullptr, 0), "wb inst");
                    for (int i = 0; i < 30; ++i) check(cudaGraphLaunch(bx, stream), "wb warm");
                    check(cudaStreamSynchronize(stream), "wb wsync");
                    cudaEvent_t ea, eb;
                    check(cudaEventCreate(&ea), "wb ea");
                    check(cudaEventCreate(&eb), "wb eb");
                    check(cudaEventRecord(ea, stream), "wb ra");
                    for (int i = 0; i < 100; ++i) check(cudaGraphLaunch(bx, stream), "wb run");
                    check(cudaEventRecord(eb, stream), "wb rb");
                    check(cudaEventSynchronize(eb), "wb sb");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, ea, eb), "wb el");
                    check(cudaEventDestroy(ea), "wb da");
                    check(cudaEventDestroy(eb), "wb db");
                    check(cudaGraphExecDestroy(bx), "wb xdest");
                    check(cudaGraphDestroy(bg), "wb gdest");
                    return (double) ms * 1000.0 / 100.0;
                };
                const double us0 = time_mode("0");
                const double us1 = time_mode("1");
                if (tt <= 32) {
                    const double us2 = time_mode("2");
                    std::printf("  [bench] wide_hc T=%2d (80L): base=%.3f ms (%.2f us) | fused1=%.3f ms (%.2f us, %+.3f ms / %+.1f%%) | fused2=%.3f ms (%.2f us, %+.3f ms / %+.1f%%)\n",
                                tt, us0 * 0.08, us0, us1 * 0.08, us1, (us1 - us0) * 0.08, (us1 - us0) * 100.0 / us0,
                                us2 * 0.08, us2, (us2 - us0) * 0.08, (us2 - us0) * 100.0 / us0);
                } else {
                    std::printf("  [bench] wide_hc T=%2d (80L): base=%.3f ms (%.2f us) | fused1=%.3f ms (%.2f us, %+.3f ms / %+.1f%%)\n",
                                tt, us0 * 0.08, us0, us1 * 0.08, us1, (us1 - us0) * 0.08, (us1 - us0) * 100.0 / us0);
                }
            }
        }

        strata::kernels::pdl_scope() = prev_pdl;
        set_fused(prev_fused ? saved_fused.c_str() : nullptr);
        std::printf("  fused GR wide-64 K11-A (T=12..64, BF16+Q8 inj, edges, PDL graph replay, mix_exact=%d/%d, worst mix=%.2e inj=%.2e): %s\n",
                    mix_exact_cnt, mix_total_cnt, worst_mix_rel, worst_inj_rel, wbad ? "FAIL" : "pass");

        cudaFree(d_qd); cudaFree(d_qu); cudaFree(d_qi);
        cudaFree(d_r); cudaFree(d_r_out); cudaFree(d_bo); cudaFree(d_inj_prev);
        cudaFree(d_lo); cudaFree(d_rs); cudaFree(d_inj_out); cudaFree(d_mixed); cudaFree(d_xn);
        cudaFree(d_q); cudaFree(d_qref);
        cudaStreamDestroy(stream);
        return wbad;
    }
}
#endif

}  // namespace

int main(int argc, char** argv) {
    // this test compares the default kernels bit for bit; the split read (a default on a 12.0 card since 0.2.7) is STRATA_GR_V3=1 below
#if defined(_WIN32)
    if (std::getenv("STRATA_GR_V3") == nullptr) _putenv_s("STRATA_GR_V3", "0");
#else
    if (std::getenv("STRATA_GR_V3") == nullptr) setenv("STRATA_GR_V3", "0", 1);
#endif
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else if (std::string(argv[i]) == "--bench") g_gr_bench = true;
        else { std::fprintf(stderr, "usage: gr_parity [--selftest] [--bench]\n"); return 2; }
    }

    const long long n_embd = 256, hc = 4, hc_lr = 32;
    const long long hc_dim = hc * n_embd;
    const float eps = 1e-6f;
    std::mt19937 rng(1234);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // Weights are BF16-VALUED f32, which is what the pack holds for a BF16 source type.  Generating plain f32
    // weights would make the kernel (which stores 16 bits) differ from the reference by the rounding itself,
    // and the test would then be measuring the fixture.
    auto bf16_weight = [&](size_t n, float sigma) {
        std::vector<float> v(n);
        for (auto& x : v) x = to_bf16(gauss(rng) * sigma);
        return v;
    };
    std::vector<float> R((size_t) hc_dim);
    for (auto& x : R) x = gauss(rng);
    // STREAM SCALES 1, 4, 16, 64.  Without them trap 1 is only ~5% observable, because four streams of i.i.d.
    // normal noise have nearly the same RMS by accident - so a whole-stack RMS and a per-stream RMS agree to
    // within the noise, and the fixture would be asserting a distinction it cannot see.  Giving the streams
    // different magnitudes is what makes "per-stream" a claim with content.
    for (long long c = 0; c < hc; ++c)
        for (long long d = 0; d < n_embd; ++d) R[(size_t) (c * n_embd + d)] *= std::pow(4.0f, (float) c);
    // gamma stored as (1 + w), so values near 1 - a reader expecting a plain scale is the one this catches
    std::vector<float> w_norm((size_t) hc_dim);
    for (auto& x : w_norm) x = 1.0f + 0.1f * gauss(rng);
    std::vector<float> w_down = bf16_weight((size_t) (hc_lr * hc_dim), 0.2f);
    std::vector<float> w_up = bf16_weight((size_t) (hc_dim * hc_lr), 0.2f);
    std::vector<float> w_inject = bf16_weight((size_t) (hc * hc_dim), 0.05f);

    // NO PERMUTATION: the kernel takes both matrices exactly as the manifest (and `ref/gr.py`) store them.
    // `w_down` is (hc_lr, hc_dim) row-major and `w_up` is (hc_dim, hc_lr) row-major, so the bit-copy below is
    // the whole conversion.  An earlier version of this kernel wanted both TRANSPOSED - the test built them
    // that way and asserted the orientation observable - and that is gone because the warp-per-row mapping
    // makes it unnecessary.  What replaces it is the general orientation trap further down: a weight array
    // read with the wrong index expression must still produce a visibly different answer.
    std::vector<uint16_t> q_down(w_down.size()), q_up(w_up.size()), q_inject(w_inject.size());
    for (size_t i = 0; i < w_down.size(); ++i) q_down[i] = bf16_bits(w_down[i]);
    for (size_t i = 0; i < w_up.size(); ++i) q_up[i] = bf16_bits(w_up[i]);
    for (size_t i = 0; i < w_inject.size(); ++i) q_inject[i] = bf16_bits(w_inject[i]);

    // ---- device side
    float *d_R = nullptr, *d_norm = nullptr, *d_mixed = nullptr, *d_inject = nullptr;
    uint16_t *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    check(cudaMalloc(&d_R, R.size() * sizeof(float)), "m R");
    check(cudaMalloc(&d_norm, w_norm.size() * sizeof(float)), "m norm");
    check(cudaMalloc(&d_down, q_down.size() * sizeof(uint16_t)), "m down");
    check(cudaMalloc(&d_up, q_up.size() * sizeof(uint16_t)), "m up");
    check(cudaMalloc(&d_inj, q_inject.size() * sizeof(uint16_t)), "m inj");
    check(cudaMalloc(&d_mixed, (size_t) n_embd * sizeof(float)), "m mixed");
    check(cudaMalloc(&d_inject, (size_t) hc * sizeof(float)), "m inject");
    check(cudaMemcpy(d_R, R.data(), R.size() * sizeof(float), cudaMemcpyHostToDevice), "c R");
    check(cudaMemcpy(d_norm, w_norm.data(), w_norm.size() * sizeof(float), cudaMemcpyHostToDevice), "c norm");
    check(cudaMemcpy(d_down, q_down.data(), q_down.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "c down");
    check(cudaMemcpy(d_up, q_up.data(), q_up.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "c up");
    check(cudaMemcpy(d_inj, q_inject.data(), q_inject.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "c inj");

    const strata::kernels::GrShapes sh{n_embd, hc, hc_lr};
    // DEVICE memory: the workspace is written by the kernel.
    void* d_ws_raw = nullptr;
    check(cudaMalloc(&d_ws_raw, strata::kernels::gr_workspace_bytes(sh)), "m ws");
    strata::kernels::GrWorkspace ws;
    strata::kernels::gr_workspace_init(sh, d_ws_raw, ws);
    strata::kernels::gr_read(d_R, d_norm, d_down, d_up, d_inj, eps, sh, ws, d_mixed, d_inject, nullptr);
    std::vector<float> got_mixed((size_t) n_embd), got_inject((size_t) hc);
    check(cudaMemcpy(got_mixed.data(), d_mixed, got_mixed.size() * sizeof(float), cudaMemcpyDeviceToHost), "c mixed");
    check(cudaMemcpy(got_inject.data(), d_inject, got_inject.size() * sizeof(float), cudaMemcpyDeviceToHost), "c inject");

    int bad = 0;

    // ---- the traps, asserted OBSERVABLE before the kernel is judged against the right reading
    Opts right;
    std::vector<float> want_mixed, want_inject;
    reference(R, w_norm, w_down, w_up, w_inject, eps, n_embd, hc, hc_lr, right, want_mixed, want_inject);

    struct Trap { const char* name; Opts o; double floor; };
    const Trap traps[] = {
        {"per-stream RMSNorm vs whole-stack", {false, true, true, true, true}, 0.05},
        {"/hc inside the silu vs outside", {true, false, true, true, true}, 0.05},
        {"SiLU on lo / sigmoid on gate, swapped", {true, true, false, true, true}, 0.05},
        {"mean over streams vs sum", {true, true, true, false, true}, 0.50},
        {"BF16 vs FP32 activation contracts", {true, true, true, true, false}, 1e-4},
    };
    for (const Trap& t : traps) {
        std::vector<float> m, i;
        reference(R, w_norm, w_down, w_up, w_inject, eps, n_embd, hc, hc_lr, t.o, m, i);
        const double rel = rel_diff(want_mixed, m);
        const bool observable = rel > t.floor;
        std::printf("  %-40s %-4s (%.4f%% apart, floor %.3f%%)\n", t.name, observable ? "yes" : "*** NO ***",
                    rel * 100, t.floor * 100);
        if (!observable) {
            std::printf("      *** the fixture cannot see this trap, so passing proves nothing about it ***\n");
            ++bad;
        }
    }

    // ---- the kernel against the correct reference
    double mag = 0;
    const double rel_mixed = rel_diff(want_mixed, got_mixed, &mag);
    std::printf("\n  %-40s worst %.3e (mean |ref| %.4f)\n", "mixed vs reference", rel_mixed, mag);

    // The tolerance is set by SUMMATION ORDER, not by the structure: both sides round the activation to bf16
    // and both weights are bf16-valued, so every product is exact in f32 and only the order differs.  A
    // structural error is several orders of magnitude larger - the trap floors above say so.
    if (!(rel_mixed <= 1e-4)) {
        std::printf("    *** over 1e-4, which summation order does not explain - look for a structural bug ***\n");
        ++bad;
    }

    const double rel_inject = rel_diff(want_inject, got_inject);
    std::printf("  %-40s rel %.3e\n", "inject vs reference", rel_inject);
    if (!(rel_inject <= 1e-4)) {
        // Say WHICH elements and by how much: a whole-array L1 hides whether this is one stream wrong (an
        // indexing bug) or all of them slightly wrong (a precision bug), and those need different responses.
        std::printf("    want:");
        for (long long c = 0; c < hc; ++c) std::printf(" %12.6f", (double) want_inject[(size_t) c]);
        std::printf("\n    got :");
        for (long long c = 0; c < hc; ++c) std::printf(" %12.6f", (double) got_inject[(size_t) c]);
        std::printf("\n");
        ++bad;
    }

    // Same geometry and weights with the CUDA single-token activation contract.  The scalar fixture
    // below is the independent precision check; this case exercises multi-stream reductions and indexing.
    {
        Opts fp32;
        fp32.round_activation = false;
        std::vector<float> wm, wi, gm((size_t) n_embd), gi((size_t) hc);
        reference(R, w_norm, w_down, w_up, w_inject, eps, n_embd, hc, hc_lr, fp32, wm, wi);
        strata::kernels::gr_set_fp32_activations(true);
        strata::kernels::gr_read(d_R, d_norm, d_down, d_up, d_inj, eps, sh, ws, d_mixed, d_inject, nullptr);
        check(cudaMemcpy(gm.data(), d_mixed, gm.size() * sizeof(float), cudaMemcpyDeviceToHost), "FP32 mixed");
        check(cudaMemcpy(gi.data(), d_inject, gi.size() * sizeof(float), cudaMemcpyDeviceToHost), "FP32 inject");
        strata::kernels::gr_set_fp32_activations(false);
        const double rm = rel_diff(wm, gm), ri = rel_diff(wi, gi);
        const bool ok = rm <= 1e-4 && ri <= 1e-4;
        std::printf("  FP32 activations vs reference: %s (mixed %.3e, inject %.3e)\n",
                    ok ? "pass" : "FAIL", rm, ri);
        if (!ok) ++bad;
        strata::kernels::gr_read(d_R, d_norm, d_down, d_up, d_inj, eps, sh, ws, d_mixed, d_inject, nullptr);
        check(cudaMemcpy(gm.data(), d_mixed, gm.size() * sizeof(float), cudaMemcpyDeviceToHost), "restored mixed");
        check(cudaMemcpy(gi.data(), d_inject, gi.size() * sizeof(float), cudaMemcpyDeviceToHost), "restored inject");
        const bool restored = std::memcmp(gm.data(), got_mixed.data(), gm.size() * sizeof(float)) == 0 &&
                              std::memcmp(gi.data(), got_inject.data(), gi.size() * sizeof(float)) == 0;
        std::printf("  restoring default activation contract: %s\n", restored ? "byte-identical" : "FAIL");
        if (!restored) ++bad;
    }

    // ---- THE WEIGHT ORIENTATION MUST BE OBSERVABLE.  The kernel now takes both matrices exactly as the
    // manifest stores them, so there is no permutation for a loader to forget - but the INDEX EXPRESSIONS
    // inside the kernel are still a place to be wrong, and a wrong one gives right-shaped, wrong-valued
    // output.  Feed transposed copies through the same code path and require the answer to differ.
    {
        uint16_t *d_down_bad = nullptr, *d_up_bad = nullptr;
        check(cudaMalloc(&d_down_bad, q_down.size() * sizeof(uint16_t)), "m down_bad");
        check(cudaMalloc(&d_up_bad, q_up.size() * sizeof(uint16_t)), "m up_bad");
        std::vector<uint16_t> tr_down(q_down.size()), tr_up(q_up.size());
        for (long long k = 0; k < hc_lr; ++k)
            for (long long i = 0; i < hc_dim; ++i)
                tr_down[(size_t) (i * hc_lr + k)] = q_down[(size_t) (k * hc_dim + i)];
        for (long long i = 0; i < hc_dim; ++i)
            for (long long k = 0; k < hc_lr; ++k)
                tr_up[(size_t) (k * hc_dim + i)] = q_up[(size_t) (i * hc_lr + k)];
        check(cudaMemcpy(d_down_bad, tr_down.data(), tr_down.size() * 2, cudaMemcpyHostToDevice), "cb d");
        check(cudaMemcpy(d_up_bad, tr_up.data(), tr_up.size() * 2, cudaMemcpyHostToDevice), "cb u");
        std::vector<float> bad_mixed((size_t) n_embd);
        float* d_bad = nullptr;
        check(cudaMalloc(&d_bad, bad_mixed.size() * sizeof(float)), "m bad");
        strata::kernels::gr_read(d_R, d_norm, d_down_bad, d_up_bad, d_inj, eps, sh, ws, d_bad, d_inject,
                                 nullptr);
        check(cudaMemcpy(bad_mixed.data(), d_bad, bad_mixed.size() * sizeof(float), cudaMemcpyDeviceToHost), "cb b");
        const double rel = rel_diff(want_mixed, bad_mixed);
        const bool visible = rel > 0.05;
        std::printf("  %-40s %s (%.1f%% apart)\n", "weight orientation is observable",
                    visible ? "yes" : "*** NO ***", rel * 100);
        if (!visible) ++bad;
        cudaFree(d_down_bad); cudaFree(d_up_bad); cudaFree(d_bad);
    }

    // ---- the FINAL mixer passes w_inject = nullptr, and then nothing may be written
    float sentinel = -12345.0f;
    check(cudaMemcpy(d_inject, &sentinel, sizeof(float), cudaMemcpyHostToDevice), "c sentinel");
    strata::kernels::gr_read(d_R, d_norm, d_down, d_up, nullptr, eps, sh, ws, d_mixed, d_inject, nullptr);
    float after = 0.0f;
    check(cudaMemcpy(&after, d_inject, sizeof(float), cudaMemcpyDeviceToHost), "c after");
    const bool untouched = (after == sentinel);
    std::printf("  %-40s %s\n", "null w_inject writes nothing", untouched ? "yes" : "*** NO ***");
    if (!untouched) ++bad;

    // ---- gr_write: the `2*sigmoid` centring, asserted as the PROPERTY the source comment claims
    std::vector<float> block_out((size_t) n_embd);
    for (auto& x : block_out) x = gauss(rng);
    std::vector<float> zero_inj((size_t) hc, 0.0f);
    float *d_Rw = nullptr, *d_bo = nullptr, *d_zi = nullptr, *d_outw = nullptr;
    check(cudaMalloc(&d_Rw, R.size() * sizeof(float)), "m Rw");
    check(cudaMalloc(&d_bo, block_out.size() * sizeof(float)), "m bo");
    check(cudaMalloc(&d_zi, zero_inj.size() * sizeof(float)), "m zi");
    check(cudaMalloc(&d_outw, R.size() * sizeof(float)), "m outw");
    check(cudaMemcpy(d_Rw, R.data(), R.size() * sizeof(float), cudaMemcpyHostToDevice), "c Rw");
    check(cudaMemcpy(d_bo, block_out.data(), block_out.size() * sizeof(float), cudaMemcpyHostToDevice), "c bo");
    check(cudaMemcpy(d_zi, zero_inj.data(), zero_inj.size() * sizeof(float), cudaMemcpyHostToDevice), "c zi");

    strata::kernels::gr_write(d_Rw, d_bo, d_zi, sh, d_outw, nullptr);
    std::vector<float> got_write((size_t) hc_dim);
    check(cudaMemcpy(got_write.data(), d_outw, got_write.size() * sizeof(float), cudaMemcpyDeviceToHost), "c outw");

    double worst_plain = 0;
    for (long long c = 0; c < hc; ++c)
        for (long long d = 0; d < n_embd; ++d) {
            const size_t i = (size_t) (c * n_embd + d);
            const double want = (double) R[i] + (double) block_out[(size_t) d];
            worst_plain = std::fmax(worst_plain, rel_terms(want, (double) got_write[i], (double) R[i],
                                                           (double) block_out[(size_t) d]));
        }
    const bool plain = worst_plain < 1e-6;
    std::printf("  %-40s %s (worst rel %.3e)\n", "zero injection -> plain residual add",
                plain ? "yes" : "*** NO ***", worst_plain);
    if (!plain) ++bad;

    // the rival reading: sigmoid without the 2 halves the update, and must be visible.
    //
    // The comparison is on the DELTA `out - R`, not on `out`.  The claim is about the gate WEIGHT, and `R`
    // now reaches 64 in the last stream, so measuring `R + block_out*w` against the wrong reading dilutes a
    // 100% error in `w` down to 2.27% - which is how this check first passed as "not observable" while being
    // perfectly observable.  Measure the quantity the claim is about.
    {
        std::vector<float> got_delta((size_t) hc_dim), want_delta((size_t) hc_dim), wrong_delta((size_t) hc_dim);
        for (long long c = 0; c < hc; ++c)
            for (long long d = 0; d < n_embd; ++d) {
                const size_t i = (size_t) (c * n_embd + d);
                got_delta[i] = (float) ((double) got_write[i] - (double) R[i]);
                want_delta[i] = block_out[(size_t) d];        // 2*sigmoid(0) = 1.0
                wrong_delta[i] = block_out[(size_t) d] * 0.5f; // 1*sigmoid(0) = 0.5
            }
        const double rel = rel_diff(want_delta, wrong_delta);
        const double rel_got = rel_diff(want_delta, got_delta);
        const bool visible = rel > 0.05 && rel_got < 0.05;
        std::printf("  %-40s %s (readings %.0f%% apart, kernel within %.2e)\n",
                    "1*sigmoid vs 2*sigmoid is observable", visible ? "yes" : "*** NO ***", rel * 100, rel_got);
        if (!visible) ++bad;
    }

    // a non-zero injection: every stream receives the SAME block output, differing only by weight
    std::vector<float> inj((size_t) hc);
    for (auto& x : inj) x = gauss(rng) * 3.0f;
    check(cudaMemcpy(d_zi, inj.data(), inj.size() * sizeof(float), cudaMemcpyHostToDevice), "c inj2");
    strata::kernels::gr_write(d_Rw, d_bo, d_zi, sh, d_outw, nullptr);
    check(cudaMemcpy(got_write.data(), d_outw, got_write.size() * sizeof(float), cudaMemcpyDeviceToHost), "c outw2");
    double worst_stream = 0;
    for (long long c = 0; c < hc; ++c) {
        const double w = 2.0 / (1.0 + std::exp(-(double) inj[(size_t) c] / (double) hc));
        for (long long d = 0; d < n_embd; ++d) {
            const size_t i = (size_t) (c * n_embd + d);
            const double want = (double) R[i] + (double) block_out[(size_t) d] * w;
            worst_stream = std::fmax(worst_stream, rel_terms(want, (double) got_write[i], (double) R[i],
                                                             (double) block_out[(size_t) d] * w));
        }
    }
    const bool streams_ok = worst_stream < 1e-6;
    std::printf("  %-40s %s (worst rel %.3e)\n", "every stream adds the same block output",
                streams_ok ? "yes" : "*** NO ***", worst_stream);
    if (!streams_ok) ++bad;

    // ---- THE REAL DIMENSIONS. Exercise all activation/projection variants at n_embd=2560, hc=4, hc_lr=320.
    // Workspace sizing and every full weight row must agree with the model geometry.
    {
        const long long rn = strata::core::kCompiledGeometry.n_embd, rhc = strata::core::kCompiledGeometry.hc,
                        rlr = strata::core::kCompiledGeometry.hc_lr, rdim = rhc * rn;
        std::mt19937 rrng(99);
        std::normal_distribution<float> rg(0.0f, 1.0f);
        auto rbf16 = [&](size_t n, float sigma) {
            std::vector<float> v(n);
            for (auto& x : v) x = to_bf16(rg(rrng) * sigma);
            return v;
        };
        std::vector<float> rR((size_t) rdim);
        for (auto& x : rR) x = rg(rrng);
        for (long long c = 0; c < rhc; ++c)
            for (long long d = 0; d < rn; ++d) rR[(size_t) (c * rn + d)] *= std::pow(4.0f, (float) c);
        std::vector<float> rnorm((size_t) rdim);
        for (auto& x : rnorm) x = 1.0f + 0.1f * rg(rrng);
        std::vector<float> rdown = rbf16((size_t) (rlr * rdim), 0.2f);
        std::vector<float> rup = rbf16((size_t) (rdim * rlr), 0.2f);
        std::vector<float> rinj = rbf16((size_t) (rhc * rdim), 0.05f);

        std::vector<uint16_t> qd(rdown.size()), qu(rup.size()), qi(rinj.size());
        for (size_t i = 0; i < rdown.size(); ++i) qd[i] = bf16_bits(rdown[i]);
        for (size_t i = 0; i < rup.size(); ++i) qu[i] = bf16_bits(rup[i]);
        for (size_t i = 0; i < rinj.size(); ++i) qi[i] = bf16_bits(rinj[i]);

        float *dR = nullptr, *dN = nullptr, *dM = nullptr, *dI = nullptr;
        uint16_t *dD = nullptr, *dU = nullptr, *dJ = nullptr;
        check(cudaMalloc(&dR, rR.size() * 4), "rR");
        check(cudaMalloc(&dN, rnorm.size() * 4), "rN");
        check(cudaMalloc(&dD, qd.size() * 2), "rD");
        check(cudaMalloc(&dU, qu.size() * 2), "rU");
        check(cudaMalloc(&dJ, qi.size() * 2), "rJ");
        check(cudaMalloc(&dM, (size_t) rn * 4), "rM");
        check(cudaMalloc(&dI, (size_t) rhc * 4), "rI");
        check(cudaMemcpy(dR, rR.data(), rR.size() * 4, cudaMemcpyHostToDevice), "crR");
        check(cudaMemcpy(dN, rnorm.data(), rnorm.size() * 4, cudaMemcpyHostToDevice), "crN");
        check(cudaMemcpy(dD, qd.data(), qd.size() * 2, cudaMemcpyHostToDevice), "crD");
        check(cudaMemcpy(dU, qu.data(), qu.size() * 2, cudaMemcpyHostToDevice), "crU");
        check(cudaMemcpy(dJ, qi.data(), qi.size() * 2, cudaMemcpyHostToDevice), "crJ");

        const strata::kernels::GrShapes rsh{rn, rhc, rlr};
        void* rws_raw = nullptr;
        check(cudaMalloc(&rws_raw, strata::kernels::gr_workspace_bytes(rsh)), "m rws");
        strata::kernels::GrWorkspace rws;
        strata::kernels::gr_workspace_init(rsh, rws_raw, rws);
        for (int mode = 0; mode < 3; ++mode) {
            select_activation_mode(mode);
            strata::kernels::gr_read(dR, dN, dD, dU, dJ, eps, rsh, rws, dM, dI, nullptr);
            std::vector<float> gm((size_t) rn), gi((size_t) rhc);
            check(cudaMemcpy(gm.data(), dM, gm.size() * 4, cudaMemcpyDeviceToHost), "cgm");
            check(cudaMemcpy(gi.data(), dI, gi.size() * 4, cudaMemcpyDeviceToHost), "cgi");

            Opts precision;
            precision.round_activation = mode == 0;
            std::vector<float> wm, wi;
            reference(rR, rnorm, rdown, rup, rinj, eps, rn, rhc, rlr, precision, wm, wi);
            const double rm = rel_diff(wm, gm), ri = rel_diff(wi, gi);
            const bool ok = rm <= 1e-4 && ri <= 1e-4;
            std::printf("\n  real dims 2560/4/320 %s %s (mixed %.3e, inject %.3e)\n",
                        activation_mode_name(mode), ok ? "pass" : "*** FAIL ***", rm, ri);
            if (!ok) ++bad;
        }
        bad += fused_multi_lds_parity(dN, dD, dU, dJ, eps);
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && (STRATA_VERIFY_MAX_T >= 16)
        bad += fused_wide_hc_parity(dN, dD, dU, dJ, eps);
        {
            const char* bfe = std::getenv("STRATA_HC_BF16TC");
            if (bfe != nullptr && bfe[0] != '\0' && std::atoi(bfe) != 0) {
                // Compare single-pass wide BF16 TC HC (T = 9, 12, 16, 17, 24) against T <= 8 slices.
                constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
                constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
                constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
                constexpr int D = HC * N;
                constexpr int MAX_BT = strata::kernels::kFusedGrWideT < 32 ? strata::kernels::kFusedGrWideT : 32;
                const char* ng4_e = std::getenv("STRATA_HC_BF16TC_NG4");
                const char* pdl_e = std::getenv("STRATA_HC_BF16TC_PDL");
                const bool bf_active = strata::kernels::fused_gr_bf16tc_wide_active();
                std::printf("  fused GR BF16TC wide config: active=%d wide_max=%d NG4=%s PDL=%s\n",
                            (int) bf_active, strata::kernels::kFusedGrWideT,
                            (ng4_e && ng4_e[0]) ? ng4_e : "unset",
                            (pdl_e && pdl_e[0]) ? pdl_e : "unset");
                if (bf_active && MAX_BT >= 9) {
                    const size_t qrow_b = strata::kernels::native_q8_1_bytes(N, 1);
                    float *b_r = nullptr, *b_bo = nullptr, *b_ip = nullptr, *b_xn = nullptr, *b_lo = nullptr, *b_rs = nullptr, *b_inj = nullptr, *b_mix = nullptr;
                    uint8_t* b_q = nullptr;
                    unsigned* b_cnt = nullptr;
                    check(cudaMalloc(&b_r, (size_t) MAX_BT * D * 4), "bftc r");
                    check(cudaMalloc(&b_bo, (size_t) MAX_BT * N * 4), "bftc bo");
                    check(cudaMalloc(&b_ip, (size_t) MAX_BT * HC * 4), "bftc ip");
                    check(cudaMalloc(&b_xn, (size_t) MAX_BT * D * 4), "bftc xn");
                    check(cudaMalloc(&b_lo, (size_t) MAX_BT * LR * 4), "bftc lo");
                    check(cudaMalloc(&b_rs, (size_t) MAX_BT * HC * 4), "bftc rs");
                    check(cudaMalloc(&b_inj, (size_t) MAX_BT * HC * 4), "bftc inj");
                    check(cudaMalloc(&b_mix, (size_t) MAX_BT * N * 4), "bftc mix");
                    check(cudaMalloc(&b_q, (size_t) MAX_BT * qrow_b), "bftc q");
                    check(cudaMalloc(&b_cnt, (size_t) (N / 32) * sizeof(unsigned)), "bftc cnt");
                    // Fill distinct deterministic inputs per token from host.
                    std::mt19937 brng(9090u);
                    std::normal_distribution<float> bnd(0.0f, 0.5f);
                    std::vector<float> hr((size_t) MAX_BT * D), hbo((size_t) MAX_BT * N), hip((size_t) MAX_BT * HC);
                    for (auto& v : hr) v = bnd(brng);
                    for (auto& v : hbo) v = bnd(brng);
                    for (auto& v : hip) v = bnd(brng);
                    check(cudaMemcpy(b_bo, hbo.data(), hbo.size() * 4, cudaMemcpyHostToDevice), "bftc hbo");
                    check(cudaMemcpy(b_ip, hip.data(), hip.size() * 4, cudaMemcpyHostToDevice), "bftc hip");
                    cudaStream_t bst = nullptr;
                    check(cudaStreamCreate(&bst), "bftc stream");
                    int bf_bad = 0;

                    auto make_ba = [&](int tt, bool apply, bool has_inj, bool want_q8, unsigned* cnt) {
                        std::vector<strata::kernels::FusedGrArgs> ba((size_t) tt);
                        for (int k = 0; k < tt; ++k) {
                            ba[(size_t) k].R = b_r + (size_t) k * D;
                            ba[(size_t) k].R_out = b_r + (size_t) k * D;
                            ba[(size_t) k].apply = apply;
                            ba[(size_t) k].bo_prev = b_bo + (size_t) k * N;
                            ba[(size_t) k].inj_prev = b_ip + (size_t) k * HC;
                            ba[(size_t) k].w_norm = dN;
                            ba[(size_t) k].w_down = dD;
                            ba[(size_t) k].w_up = dU;
                            ba[(size_t) k].w_inject = has_inj ? dJ : nullptr;
                            ba[(size_t) k].eps = eps;
                            ba[(size_t) k].lo = b_lo + (size_t) k * LR;
                            ba[(size_t) k].rs = b_rs + (size_t) k * HC;
                            ba[(size_t) k].inject_out = has_inj ? (b_inj + (size_t) k * HC) : nullptr;
                            ba[(size_t) k].mixed = b_mix + (size_t) k * N;
                            ba[(size_t) k].q8_mixed = want_q8 ? (b_q + (size_t) k * qrow_b) : nullptr;
                            ba[(size_t) k].q8_cnt = cnt;
                        }
                        return ba;
                    };
                    struct BfSnap {
                        std::vector<float> r_out, rs, lo, inj, mix;
                        std::vector<uint8_t> q8;
                    };
                    auto read_bf = [&](int tt, bool has_inj, bool want_q8) {
                        BfSnap s;
                        s.r_out.resize((size_t) tt * D);
                        s.rs.resize((size_t) tt * HC);
                        s.lo.resize((size_t) tt * LR);
                        s.mix.resize((size_t) tt * N);
                        check(cudaMemcpy(s.r_out.data(), b_r, s.r_out.size() * 4, cudaMemcpyDeviceToHost), "bftc rd r");
                        check(cudaMemcpy(s.rs.data(), b_rs, s.rs.size() * 4, cudaMemcpyDeviceToHost), "bftc rd rs");
                        check(cudaMemcpy(s.lo.data(), b_lo, s.lo.size() * 4, cudaMemcpyDeviceToHost), "bftc rd lo");
                        check(cudaMemcpy(s.mix.data(), b_mix, s.mix.size() * 4, cudaMemcpyDeviceToHost), "bftc rd m");
                        if (has_inj) {
                            s.inj.resize((size_t) tt * HC);
                            check(cudaMemcpy(s.inj.data(), b_inj, s.inj.size() * 4, cudaMemcpyDeviceToHost), "bftc rd i");
                        }
                        if (want_q8) {
                            s.q8.resize((size_t) tt * qrow_b);
                            check(cudaMemcpy(s.q8.data(), b_q, s.q8.size(), cudaMemcpyDeviceToHost), "bftc rd q");
                        }
                        return s;
                    };
                    auto all_finite = [](const std::vector<float>& v) {
                        for (float x : v) if (!std::isfinite(x)) return false;
                        return true;
                    };

                    for (int tt : {9, 12, 16, 17, 24, 25, 29, 32}) {
                        if (tt > MAX_BT) {
                            std::printf("  fused GR BF16TC wide T=%2d: skipped (kFusedGrWideT=%d)\n", tt, strata::kernels::kFusedGrWideT);
                            continue;
                        }
                        auto ba = make_ba(tt, true, true, true, b_cnt);
                        // Reference: 8-row slices
                        check(cudaMemcpy(b_r, hr.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice), "bftc ref r");
                        check(cudaMemsetAsync(b_lo, 0x5a, (size_t) tt * LR * 4, bst), "bftc ref plo");
                        check(cudaMemsetAsync(b_rs, 0x5a, (size_t) tt * HC * 4, bst), "bftc ref prs");
                        check(cudaMemsetAsync(b_inj, 0x5a, (size_t) tt * HC * 4, bst), "bftc ref pi");
                        check(cudaMemsetAsync(b_mix, 0x5a, (size_t) tt * N * 4, bst), "bftc ref pm");
                        check(cudaMemsetAsync(b_q, 0x5a, (size_t) tt * qrow_b, bst), "bftc ref pq");
                        check(cudaMemsetAsync(b_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), bst), "bftc cnt0");
                        for (int c0 = 0; c0 < tt; c0 += 8) {
                            const int ct = std::min(8, tt - c0);
                            strata::kernels::fused_gr_read_multi(ba.data() + c0, ct, b_xn + (size_t) c0 * D, bst);
                        }
                        check(cudaStreamSynchronize(bst), "bftc ref sync");
                        const BfSnap ref_s = read_bf(tt, true, true);

                        // Candidate: single-pass wide BF16 TC (NG=2/3/4)
                        check(cudaMemcpy(b_r, hr.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice), "bftc cand r");
                        check(cudaMemsetAsync(b_lo, 0x5a, (size_t) tt * LR * 4, bst), "bftc cand plo");
                        check(cudaMemsetAsync(b_rs, 0x5a, (size_t) tt * HC * 4, bst), "bftc cand prs");
                        check(cudaMemsetAsync(b_inj, 0x5a, (size_t) tt * HC * 4, bst), "bftc cand pi");
                        check(cudaMemsetAsync(b_mix, 0x5a, (size_t) tt * N * 4, bst), "bftc cand pm");
                        check(cudaMemsetAsync(b_q, 0x5a, (size_t) tt * qrow_b, bst), "bftc cand pq");
                        check(cudaMemsetAsync(b_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), bst), "bftc cnt1");
                        const bool wrote_q8 = strata::kernels::fused_gr_read_multi(ba.data(), tt, b_xn, bst);
                        check(cudaStreamSynchronize(bst), "bftc cand sync");
                        const BfSnap got_s = read_bf(tt, true, true);

                        const double rr = rel_diff(ref_s.r_out, got_s.r_out);
                        const double rrs = rel_diff(ref_s.rs, got_s.rs);
                        const double rlo = rel_diff(ref_s.lo, got_s.lo);
                        const double rm = rel_diff(ref_s.mix, got_s.mix);
                        const double ri = rel_diff(ref_s.inj, got_s.inj);
                        const bool q_ok = std::memcmp(ref_s.q8.data(), got_s.q8.data(), ref_s.q8.size()) == 0;
                        const bool fin = all_finite(got_s.r_out) && all_finite(got_s.rs) && all_finite(got_s.lo) &&
                                         all_finite(got_s.mix) && all_finite(got_s.inj);
                        const bool bit0 = (std::memcmp(ref_s.mix.data(), got_s.mix.data(), ref_s.mix.size() * 4) == 0) &&
                                          (std::memcmp(ref_s.r_out.data(), got_s.r_out.data(), ref_s.r_out.size() * 4) == 0);
                        const bool ok = wrote_q8 && fin && q_ok &&
                                        rr < 1e-5 && rrs < 1e-5 && rlo < 1e-5 && rm < 1e-5 && ri < 1e-5;
                        std::printf("  fused GR BF16TC wide T=%2d: %s  mix=%.2e inj=%.2e r=%.2e rs=%.2e lo=%.2e q8=%d bit0=%d wrote_q8=%d\n",
                                    tt, ok ? "pass" : "*** FAIL ***", rm, ri, rr, rrs, rlo, (int) q_ok, (int) bit0, (int) wrote_q8);
                        if (!ok) ++bf_bad;
                    }

                    // Edge cases at max wide T (32 when kFusedGrWideT>=32, else 16): apply=false, w_inject=nullptr, q8_mixed=nullptr
                    {
                        const int et = (MAX_BT >= 32) ? 32 : 16;
                        for (int ec = 0; ec < 3; ++ec) {
                            const bool apply = (ec != 0);
                            const bool has_inj = (ec != 1);
                            const bool want_q8 = (ec != 2);
                            auto ea = make_ba(et, apply, has_inj, want_q8, b_cnt);

                            check(cudaMemcpy(b_r, hr.data(), (size_t) et * D * 4, cudaMemcpyHostToDevice), "bftc e ref r");
                            check(cudaMemsetAsync(b_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), bst), "bftc e cnt0");
                            for (int c0 = 0; c0 < et; c0 += 8) {
                                const int ct = std::min(8, et - c0);
                                strata::kernels::fused_gr_read_multi(ea.data() + c0, ct, b_xn + (size_t) c0 * D, bst);
                            }
                            check(cudaStreamSynchronize(bst), "bftc e ref sync");
                            const BfSnap er = read_bf(et, has_inj, want_q8);

                            check(cudaMemcpy(b_r, hr.data(), (size_t) et * D * 4, cudaMemcpyHostToDevice), "bftc e cand r");
                            if (!has_inj) {
                                std::vector<float> inj_sent((size_t) et * HC, -73.25f);
                                check(cudaMemcpy(b_inj, inj_sent.data(), inj_sent.size() * 4, cudaMemcpyHostToDevice), "bftc e inj sent");
                            }
                            check(cudaMemsetAsync(b_lo, 0x5a, (size_t) et * LR * 4, bst), "bftc e plo");
                            check(cudaMemsetAsync(b_rs, 0x5a, (size_t) et * HC * 4, bst), "bftc e prs");
                            check(cudaMemsetAsync(b_mix, 0x5a, (size_t) et * N * 4, bst), "bftc e pm");
                            check(cudaMemsetAsync(b_q, 0x5a, (size_t) et * qrow_b, bst), "bftc e pq");
                            check(cudaMemsetAsync(b_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), bst), "bftc e cnt1");
                            const bool ew = strata::kernels::fused_gr_read_multi(ea.data(), et, b_xn, bst);
                            check(cudaStreamSynchronize(bst), "bftc e cand sync");
                            const BfSnap eg = read_bf(et, true, want_q8);

                            bool edge_ok = (ew == want_q8) && all_finite(eg.mix) &&
                                           rel_diff(er.mix, eg.mix) < 1e-5 &&
                                           rel_diff(er.rs, eg.rs) < 1e-5 &&
                                           rel_diff(er.lo, eg.lo) < 1e-5 &&
                                           rel_diff(er.r_out, eg.r_out) < 1e-5;
                            if (!apply) {
                                edge_ok = edge_ok && std::memcmp(eg.r_out.data(), hr.data(), eg.r_out.size() * 4) == 0;
                            }
                            if (!has_inj) {
                                for (float v : eg.inj) if (v != -73.25f) { edge_ok = false; break; }
                            } else {
                                edge_ok = edge_ok && rel_diff(er.inj, eg.inj) < 1e-5;
                            }
                            if (want_q8) {
                                edge_ok = edge_ok && std::memcmp(er.q8.data(), eg.q8.data(), er.q8.size()) == 0;
                            }
                            std::printf("  fused GR BF16TC wide T=%2d edge(apply=%d inj=%d q8=%d): %s\n",
                                        et, (int) apply, (int) has_inj, (int) want_q8, edge_ok ? "pass" : "*** FAIL ***");
                            if (!edge_ok) ++bf_bad;
                        }
                    }

                    // CUDA-Graph capture + 2x replay (with PDL scope enabled & mutated inputs on replay 2)
                    {
                        const bool prev_pdl = strata::kernels::pdl_scope();
                        strata::kernels::pdl_scope() = true;
                        std::vector<float> hr2((size_t) MAX_BT * D);
                        for (size_t i = 0; i < hr2.size(); ++i) hr2[i] = -0.6f * hr[i] + 0.05f;
                        for (int tt : {16, 24, 25, 29, 32}) {
                            if (tt > MAX_BT) continue;
                            auto ga = make_ba(tt, true, true, true, b_cnt);
                            cudaGraph_t bg = nullptr;
                            cudaGraphExec_t bx = nullptr;
                            check(cudaStreamBeginCapture(bst, cudaStreamCaptureModeThreadLocal), "bftc g begin");
                            const bool gw = strata::kernels::fused_gr_read_multi(ga.data(), tt, b_xn, bst);
                            check(cudaStreamEndCapture(bst, &bg), "bftc g end");
                            check(cudaGraphInstantiate(&bx, bg, nullptr, nullptr, 0), "bftc g inst");

                            // Replay 1 (hr)
                            check(cudaMemcpyAsync(b_r, hr.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, bst), "bftc g r1");
                            check(cudaMemsetAsync(b_mix, 0x5a, (size_t) tt * N * 4, bst), "bftc g pm1");
                            check(cudaMemsetAsync(b_q, 0x5a, (size_t) tt * qrow_b, bst), "bftc g pq1");
                            check(cudaMemsetAsync(b_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), bst), "bftc g c1");
                            check(cudaGraphLaunch(bx, bst), "bftc g l1");
                            check(cudaStreamSynchronize(bst), "bftc g s1");
                            const BfSnap g1 = read_bf(tt, true, true);

                            // Replay 2 (mutated hr2) vs fresh 8-slice reference on hr2
                            check(cudaMemcpyAsync(b_r, hr2.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, bst), "bftc g r2");
                            check(cudaMemsetAsync(b_mix, 0x5a, (size_t) tt * N * 4, bst), "bftc g pm2");
                            check(cudaMemsetAsync(b_q, 0x5a, (size_t) tt * qrow_b, bst), "bftc g pq2");
                            check(cudaMemsetAsync(b_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), bst), "bftc g c2");
                            check(cudaGraphLaunch(bx, bst), "bftc g l2");
                            check(cudaStreamSynchronize(bst), "bftc g s2");
                            const BfSnap g2 = read_bf(tt, true, true);

                            check(cudaMemcpyAsync(b_r, hr2.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, bst), "bftc g rr2");
                            check(cudaMemsetAsync(b_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), bst), "bftc g rc2");
                            for (int c0 = 0; c0 < tt; c0 += 8) {
                                const int ct = std::min(8, tt - c0);
                                strata::kernels::fused_gr_read_multi(ga.data() + c0, ct, b_xn + (size_t) c0 * D, bst);
                            }
                            check(cudaStreamSynchronize(bst), "bftc g rs2");
                            const BfSnap ref2 = read_bf(tt, true, true);

                            const bool changed = std::memcmp(g1.mix.data(), g2.mix.data(), g1.mix.size() * 4) != 0;
                            const bool g_ok = gw && changed &&
                                              rel_diff(ref2.mix, g2.mix) < 1e-5 &&
                                              rel_diff(ref2.inj, g2.inj) < 1e-5 &&
                                              rel_diff(ref2.r_out, g2.r_out) < 1e-5 &&
                                              rel_diff(ref2.rs, g2.rs) < 1e-5 &&
                                              rel_diff(ref2.lo, g2.lo) < 1e-5 &&
                                              std::memcmp(ref2.q8.data(), g2.q8.data(), ref2.q8.size()) == 0;
                            std::printf("  fused GR BF16TC wide graph+PDL T=%2d: %s (changed=%d)\n",
                                        tt, g_ok ? "pass" : "*** FAIL ***", (int) changed);
                            if (!g_ok) ++bf_bad;
                            cudaGraphExecDestroy(bx);
                            cudaGraphDestroy(bg);
                        }
                        strata::kernels::pdl_scope() = prev_pdl;
                    }

                    // Negative check: q8_mixed != nullptr with q8_cnt == nullptr must return false without crashing.
                    for (int nt : {16, 32}) {
                        if (nt > MAX_BT) continue;
                        auto na = make_ba(nt, true, true, true, nullptr);
                        check(cudaMemcpy(b_r, hr.data(), (size_t) nt * D * 4, cudaMemcpyHostToDevice), "bftc neg r");
                        const bool neg_wrote = strata::kernels::fused_gr_read_multi(na.data(), nt, b_xn, bst);
                        check(cudaStreamSynchronize(bst), "bftc neg sync");
                        const bool neg_ok = !neg_wrote;
                        std::printf("  fused GR BF16TC wide T=%2d null q8_cnt: %s  wrote_q8=%d\n",
                                    nt, neg_ok ? "pass" : "*** FAIL ***", (int) neg_wrote);
                        if (!neg_ok) ++bf_bad;
                    }
                    bad += bf_bad;
                    cudaStreamDestroy(bst);
                    cudaFree(b_r); cudaFree(b_bo); cudaFree(b_ip); cudaFree(b_xn); cudaFree(b_lo);
                    cudaFree(b_rs); cudaFree(b_inj); cudaFree(b_mix); cudaFree(b_q); cudaFree(b_cnt);
                }
            }
        }
#endif
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
        {
            const char* bfe = std::getenv("STRATA_HC_BF16TC");
            if (bfe != nullptr && bfe[0] != '\0' && std::atoi(bfe) != 0 &&
                strata::kernels::fused_gr_bf16tc_wide_active()) {
                // Strict 0-ULP (memcmp == 0) parity for STRATA_HC_BF16TC_FUSE_RED=1 (2-kernel fused epilogue)
                // against STRATA_HC_BF16TC_FUSE_RED=0 (3-kernel baseline) across T=1..8, wide T=9..32,
                // edge cases (apply=0, w_inject=nullptr, q8_mixed=nullptr), and 3x CUDA-Graph replays.
                struct ScopedFuseRedEnv {
                    std::string prev;
                    bool had = false;
                    ScopedFuseRedEnv() {
                        if (const char* v = std::getenv("STRATA_HC_BF16TC_FUSE_RED")) {
                            had = true;
                            prev = v;
                        }
                    }
                    static void set(const char* val) {
#if defined(_WIN32)
                        _putenv_s("STRATA_HC_BF16TC_FUSE_RED", val ? val : "");
#else
                        if (val) setenv("STRATA_HC_BF16TC_FUSE_RED", val, 1);
                        else unsetenv("STRATA_HC_BF16TC_FUSE_RED");
#endif
                    }
                    ~ScopedFuseRedEnv() { set(had ? prev.c_str() : nullptr); }
                } env_guard;

                constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
                constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
                constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
                constexpr int D = HC * N;
                const char* ng4_e = std::getenv("STRATA_HC_BF16TC_NG4");
                const bool ng4_on = ng4_e != nullptr && ng4_e[0] != '\0' && std::atoi(ng4_e) != 0;
                const int max_t_fr = (strata::kernels::kFusedGrWideT >= 32 && ng4_on)
                    ? 32
                    : (strata::kernels::kFusedGrWideT >= 24 ? 24 : strata::kernels::kFusedGrWideT);
                const size_t qrow_b = strata::kernels::native_q8_1_bytes(N, 1);

                float *fr_r = nullptr, *fr_bo = nullptr, *fr_ip = nullptr, *fr_xn = nullptr;
                float *fr_lo = nullptr, *fr_rs = nullptr, *fr_inj = nullptr, *fr_mix = nullptr;
                uint8_t* fr_q = nullptr;
                unsigned* fr_cnt = nullptr;
                check(cudaMalloc(&fr_r, (size_t) max_t_fr * D * 4), "bftc_fr r");
                check(cudaMalloc(&fr_bo, (size_t) max_t_fr * N * 4), "bftc_fr bo");
                check(cudaMalloc(&fr_ip, (size_t) max_t_fr * HC * 4), "bftc_fr ip");
                check(cudaMalloc(&fr_xn, (size_t) max_t_fr * D * 4), "bftc_fr xn");
                check(cudaMalloc(&fr_lo, (size_t) max_t_fr * LR * 4), "bftc_fr lo");
                check(cudaMalloc(&fr_rs, (size_t) max_t_fr * HC * 4), "bftc_fr rs");
                check(cudaMalloc(&fr_inj, (size_t) max_t_fr * HC * 4), "bftc_fr inj");
                check(cudaMalloc(&fr_mix, (size_t) max_t_fr * N * 4), "bftc_fr mix");
                check(cudaMalloc(&fr_q, (size_t) max_t_fr * qrow_b), "bftc_fr q");
                check(cudaMalloc(&fr_cnt, (size_t) (N / 32) * sizeof(unsigned)), "bftc_fr cnt");

                std::mt19937 fr_rng(42424u);
                std::normal_distribution<float> fr_nd(0.0f, 0.5f);
                std::vector<float> hr0((size_t) max_t_fr * D), hr1((size_t) max_t_fr * D), hr2((size_t) max_t_fr * D);
                std::vector<float> hbo((size_t) max_t_fr * N), hip((size_t) max_t_fr * HC);
                for (size_t i = 0; i < hr0.size(); ++i) {
                    hr0[i] = fr_nd(fr_rng);
                    hr1[i] = -0.7f * hr0[i] + 0.13f;
                    hr2[i] = 0.45f * hr0[i] - 0.21f;
                }
                for (auto& v : hbo) v = fr_nd(fr_rng);
                for (auto& v : hip) v = fr_nd(fr_rng);
                check(cudaMemcpy(fr_bo, hbo.data(), hbo.size() * 4, cudaMemcpyHostToDevice), "bftc_fr hbo");
                check(cudaMemcpy(fr_ip, hip.data(), hip.size() * 4, cudaMemcpyHostToDevice), "bftc_fr hip");

                cudaStream_t fr_st = nullptr;
                check(cudaStreamCreate(&fr_st), "bftc_fr stream");

                auto make_fa = [&](int tt, bool apply, bool has_inj, bool want_q8) {
                    std::vector<strata::kernels::FusedGrArgs> fa((size_t) tt);
                    for (int k = 0; k < tt; ++k) {
                        fa[(size_t) k].R = fr_r + (size_t) k * D;
                        fa[(size_t) k].R_out = fr_r + (size_t) k * D;
                        fa[(size_t) k].apply = apply;
                        fa[(size_t) k].bo_prev = fr_bo + (size_t) k * N;
                        fa[(size_t) k].inj_prev = fr_ip + (size_t) k * HC;
                        fa[(size_t) k].w_norm = dN;
                        fa[(size_t) k].w_down = dD;
                        fa[(size_t) k].w_up = dU;
                        fa[(size_t) k].w_inject = has_inj ? dJ : nullptr;
                        fa[(size_t) k].eps = eps;
                        fa[(size_t) k].lo = fr_lo + (size_t) k * LR;
                        fa[(size_t) k].rs = fr_rs + (size_t) k * HC;
                        fa[(size_t) k].inject_out = has_inj ? (fr_inj + (size_t) k * HC) : nullptr;
                        fa[(size_t) k].mixed = fr_mix + (size_t) k * N;
                        fa[(size_t) k].q8_mixed = want_q8 ? (fr_q + (size_t) k * qrow_b) : nullptr;
                        fa[(size_t) k].q8_cnt = fr_cnt;
                    }
                    return fa;
                };
                struct FrSnap {
                    std::vector<float> r_out, rs, lo, inj, mix;
                    std::vector<uint8_t> q8;
                    bool wrote_q8 = false;
                };
                auto run_once = [&](const char* flag_val, int tt, const std::vector<float>& hr_in,
                                    bool apply, bool has_inj, bool want_q8, int poison_byte) {
                    ScopedFuseRedEnv::set(flag_val);
                    auto fa = make_fa(tt, apply, has_inj, want_q8);
                    check(cudaMemcpyAsync(fr_r, hr_in.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, fr_st), "bftc_fr r");
                    check(cudaMemsetAsync(fr_xn, poison_byte, (size_t) tt * D * 4, fr_st), "bftc_fr xn");
                    check(cudaMemsetAsync(fr_lo, poison_byte, (size_t) tt * LR * 4, fr_st), "bftc_fr lo");
                    check(cudaMemsetAsync(fr_rs, poison_byte, (size_t) tt * HC * 4, fr_st), "bftc_fr rs");
                    if (!has_inj) {
                        std::vector<float> sent((size_t) tt * HC, -73.25f);
                        check(cudaMemcpyAsync(fr_inj, sent.data(), sent.size() * 4, cudaMemcpyHostToDevice, fr_st), "bftc_fr isent");
                    } else {
                        check(cudaMemsetAsync(fr_inj, poison_byte, (size_t) tt * HC * 4, fr_st), "bftc_fr inj");
                    }
                    check(cudaMemsetAsync(fr_mix, poison_byte, (size_t) tt * N * 4, fr_st), "bftc_fr mix");
                    check(cudaMemsetAsync(fr_q, poison_byte, (size_t) tt * qrow_b, fr_st), "bftc_fr q");
                    check(cudaMemsetAsync(fr_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), fr_st), "bftc_fr cnt");
                    FrSnap s;
                    s.wrote_q8 = strata::kernels::fused_gr_read_multi(fa.data(), tt, fr_xn, fr_st);
                    check(cudaStreamSynchronize(fr_st), "bftc_fr sync");
                    s.r_out.resize((size_t) tt * D);
                    s.rs.resize((size_t) tt * HC);
                    s.lo.resize((size_t) tt * LR);
                    s.inj.resize((size_t) tt * HC);
                    s.mix.resize((size_t) tt * N);
                    s.q8.resize((size_t) tt * qrow_b);
                    check(cudaMemcpy(s.r_out.data(), fr_r, s.r_out.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr rd r");
                    check(cudaMemcpy(s.rs.data(), fr_rs, s.rs.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr rd rs");
                    check(cudaMemcpy(s.lo.data(), fr_lo, s.lo.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr rd lo");
                    check(cudaMemcpy(s.inj.data(), fr_inj, s.inj.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr rd inj");
                    check(cudaMemcpy(s.mix.data(), fr_mix, s.mix.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr rd mix");
                    check(cudaMemcpy(s.q8.data(), fr_q, s.q8.size(), cudaMemcpyDeviceToHost), "bftc_fr rd q");
                    return s;
                };
                auto snap_bit_eq = [](const FrSnap& a, const FrSnap& b, bool has_inj, bool want_q8) {
                    auto fin = [](const std::vector<float>& v) {
                        for (float x : v) if (!std::isfinite(x)) return false;
                        return true;
                    };
                    bool ok = (a.wrote_q8 == b.wrote_q8) && fin(b.r_out) && fin(b.rs) && fin(b.lo) && fin(b.mix) &&
                              std::memcmp(a.r_out.data(), b.r_out.data(), a.r_out.size() * 4) == 0 &&
                              std::memcmp(a.rs.data(), b.rs.data(), a.rs.size() * 4) == 0 &&
                              std::memcmp(a.lo.data(), b.lo.data(), a.lo.size() * 4) == 0 &&
                              std::memcmp(a.mix.data(), b.mix.data(), a.mix.size() * 4) == 0;
                    if (has_inj) ok = ok && fin(b.inj) && std::memcmp(a.inj.data(), b.inj.data(), a.inj.size() * 4) == 0;
                    if (want_q8) ok = ok && std::memcmp(a.q8.data(), b.q8.data(), a.q8.size()) == 0;
                    return ok;
                };

                int fr_bad = 0;
                const int test_ts[] = {1, 2, 4, 7, 8, 9, 12, 16, 17, 24, 25, 29, 32};
                for (int tt : test_ts) {
                    if (tt > max_t_fr) continue;
                    const FrSnap ref = run_once("0", tt, hr0, true, true, true, 0x5a);
                    const FrSnap got = run_once("1", tt, hr0, true, true, true, 0xa5);
                    const bool ok = ref.wrote_q8 && snap_bit_eq(ref, got, true, true);
                    std::printf("  fused GR BF16TC_FUSE_RED 0-ULP T=%2d: %s  mix=%.2e lo=%.2e rs=%.2e inj=%.2e\n",
                                tt, ok ? "pass" : "*** FAIL ***",
                                rel_diff(ref.mix, got.mix), rel_diff(ref.lo, got.lo),
                                rel_diff(ref.rs, got.rs), rel_diff(ref.inj, got.inj));
                    if (!ok) ++fr_bad;
                }

                // Edge cases: apply=false, w_inject=nullptr, q8_mixed=nullptr at T=8 and max wide T.
                std::vector<int> edge_ts = {8};
                if (max_t_fr >= 16) edge_ts.push_back(max_t_fr);
                for (int et : edge_ts) {
                    for (int ec = 0; ec < 3; ++ec) {
                        const bool apply = (ec != 0);
                        const bool has_inj = (ec != 1);
                        const bool want_q8 = (ec != 2);
                        const FrSnap ref = run_once("0", et, hr0, apply, has_inj, want_q8, 0x5a);
                        const FrSnap got = run_once("1", et, hr0, apply, has_inj, want_q8, 0xa5);
                        bool ok = (got.wrote_q8 == want_q8) && snap_bit_eq(ref, got, has_inj, want_q8);
                        if (!apply) ok = ok && std::memcmp(got.r_out.data(), hr0.data(), got.r_out.size() * 4) == 0;
                        if (!has_inj) {
                            for (float v : got.inj) if (v != -73.25f) { ok = false; break; }
                        }
                        std::printf("  fused GR BF16TC_FUSE_RED edge T=%2d(apply=%d inj=%d q8=%d): %s\n",
                                    et, (int) apply, (int) has_inj, (int) want_q8, ok ? "pass" : "*** FAIL ***");
                        if (!ok) ++fr_bad;
                    }
                }

                // CUDA-Graph capture + 3x replay with mutated inputs & PDL scope (verifies atomic counter reset + __ldcg coherence).
                {
                    const bool prev_pdl = strata::kernels::pdl_scope();
                    strata::kernels::pdl_scope() = true;
                    const std::vector<float>* inputs[3] = {&hr0, &hr1, &hr2};
                    std::vector<int> g_ts = {8};
                    if (max_t_fr >= 16) g_ts.push_back(16);
                    if (max_t_fr >= 32) g_ts.push_back(32);
                    for (int gt : g_ts) {
                        // Warm up outside capture so done_cnt & optional NG4 dynamic SMEM are initialized.
                        (void) run_once("1", gt, hr0, true, true, true, 0x3c);
                        ScopedFuseRedEnv::set("1");
                        auto ga = make_fa(gt, true, true, true);
                        cudaGraph_t gg = nullptr;
                        cudaGraphExec_t gx = nullptr;
                        check(cudaStreamBeginCapture(fr_st, cudaStreamCaptureModeThreadLocal), "bftc_fr g begin");
                        const bool gw = strata::kernels::fused_gr_read_multi(ga.data(), gt, fr_xn, fr_st);
                        check(cudaStreamEndCapture(fr_st, &gg), "bftc_fr g end");
                        check(cudaGraphInstantiate(&gx, gg, nullptr, nullptr, 0), "bftc_fr g inst");

                        bool g_ok = gw;
                        FrSnap prev_g;
                        for (int rep = 0; rep < 3; ++rep) {
                            const auto& in_r = *inputs[rep];
                            check(cudaMemcpyAsync(fr_r, in_r.data(), (size_t) gt * D * 4, cudaMemcpyHostToDevice, fr_st), "bftc_fr g r");
                            check(cudaMemsetAsync(fr_xn, 0x5a + rep, (size_t) gt * D * 4, fr_st), "bftc_fr g xn");
                            check(cudaMemsetAsync(fr_lo, 0x5a + rep, (size_t) gt * LR * 4, fr_st), "bftc_fr g lo");
                            check(cudaMemsetAsync(fr_rs, 0x5a + rep, (size_t) gt * HC * 4, fr_st), "bftc_fr g rs");
                            check(cudaMemsetAsync(fr_inj, 0x5a + rep, (size_t) gt * HC * 4, fr_st), "bftc_fr g inj");
                            check(cudaMemsetAsync(fr_mix, 0x5a + rep, (size_t) gt * N * 4, fr_st), "bftc_fr g mix");
                            check(cudaMemsetAsync(fr_q, 0x5a + rep, (size_t) gt * qrow_b, fr_st), "bftc_fr g q");
                            check(cudaMemsetAsync(fr_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), fr_st), "bftc_fr g cnt");
                            check(cudaGraphLaunch(gx, fr_st), "bftc_fr g launch");
                            check(cudaStreamSynchronize(fr_st), "bftc_fr g sync");
                            FrSnap got;
                            got.wrote_q8 = gw;
                            got.r_out.resize((size_t) gt * D);
                            got.rs.resize((size_t) gt * HC);
                            got.lo.resize((size_t) gt * LR);
                            got.inj.resize((size_t) gt * HC);
                            got.mix.resize((size_t) gt * N);
                            got.q8.resize((size_t) gt * qrow_b);
                            check(cudaMemcpy(got.r_out.data(), fr_r, got.r_out.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr g rd r");
                            check(cudaMemcpy(got.rs.data(), fr_rs, got.rs.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr g rd rs");
                            check(cudaMemcpy(got.lo.data(), fr_lo, got.lo.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr g rd lo");
                            check(cudaMemcpy(got.inj.data(), fr_inj, got.inj.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr g rd inj");
                            check(cudaMemcpy(got.mix.data(), fr_mix, got.mix.size() * 4, cudaMemcpyDeviceToHost), "bftc_fr g rd mix");
                            check(cudaMemcpy(got.q8.data(), fr_q, got.q8.size(), cudaMemcpyDeviceToHost), "bftc_fr g rd q");

                            const FrSnap ref = run_once("0", gt, in_r, true, true, true, 0xa5);
                            g_ok = g_ok && snap_bit_eq(ref, got, true, true);
                            if (rep > 0) {
                                g_ok = g_ok && (std::memcmp(prev_g.mix.data(), got.mix.data(), got.mix.size() * 4) != 0);
                            }
                            prev_g = std::move(got);
                        }
                        std::printf("  fused GR BF16TC_FUSE_RED graph+PDL 3x replay 0-ULP T=%2d: %s\n",
                                    gt, g_ok ? "pass" : "*** FAIL ***");
                        if (!g_ok) ++fr_bad;
                        cudaGraphExecDestroy(gx);
                        cudaGraphDestroy(gg);
                    }
                    strata::kernels::pdl_scope() = prev_pdl;
                }

                bad += fr_bad;
                cudaStreamDestroy(fr_st);
                cudaFree(fr_r); cudaFree(fr_bo); cudaFree(fr_ip); cudaFree(fr_xn);
                cudaFree(fr_lo); cudaFree(fr_rs); cudaFree(fr_inj); cudaFree(fr_mix);
                cudaFree(fr_q); cudaFree(fr_cnt);
            }
        }
#endif
        select_activation_mode(0);
        cudaFree(rws_raw);
        cudaFree(dR); cudaFree(dN); cudaFree(dD); cudaFree(dU); cudaFree(dJ); cudaFree(dM); cudaFree(dI);
    }

    bad += scalar_activation_contract();
    std::printf("\ngr_read/gr_write: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("gr_parity OK\n");
    return 0;
}
