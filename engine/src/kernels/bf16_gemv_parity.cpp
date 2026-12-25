// src/kernels/bf16_gemv_parity.cpp - P2.S5's test for the BF16 GEMV.
//
// THREE THINGS ARE CHECKED, and the third is the one the engine's correctness rests on:
//
//   1. both kernels against a host reference that reads the SAME bf16 bits - so what is under test is the
//      reduction, not the conversion, and the tolerance is set by summation order and nothing else;
//   2. the naive and the split kernel agree with each other, because the naive one is the reference the
//      split one exists to be checked against and a disagreement there means one of them is wrong;
//   3. **THE ACTIVATION CONTRACT IS OBSERVABLE.**  A BF16 weight sees a BF16 activation; feeding it fp16 or
//      f32 instead is a 2^-9 = 1.95e-03 relative change, which is above any 1e-3 tolerance.  An fp16
//      activation is the rival reading, computed and required to differ, because it is what the engine did
//      before `docs/activation-contract.md` settled the question and it produces perfectly plausible output.
#include "strata/kernels/bf16_bits.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/q4_opt.hpp"
#endif
#include "strata/core/emulate.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/window_limits.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"
#endif
#include <algorithm>
#include <map>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using strata::kernels::bf16_from_f32;
using strata::kernels::f32_from_bf16;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

/// The host reference, in DOUBLE, over the same bf16 bits.
void reference(const std::vector<uint16_t>& x, const std::vector<uint16_t>& w, long long n_in, long long n_out,
               std::vector<float>& y) {
    y.assign((size_t) n_out, 0.0f);
    for (long long o = 0; o < n_out; ++o) {
        double acc = 0;
        for (long long i = 0; i < n_in; ++i)
            acc += (double) f32_from_bf16(x[(size_t) i]) * (double) f32_from_bf16(w[(size_t) (o * n_in + i)]);
        y[(size_t) o] = (float) acc;
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else if (std::string(argv[i]) == "--bench") bench = true;
        else { std::fprintf(stderr, "usage: bf16_gemv_parity [--selftest] [--bench]\n"); return 2; }
    }
    (void) bench;
    int bad = 0;

    // THE REAL SHAPES, because a kernel that only works on a square toy is not a kernel this engine can use.
    // `ssm_alpha` is [2560, 48] - a wide reduction and 48 outputs - and `indexer.k_proj` is [2560, 128].
    struct Shape { long long n_in, n_out; const char* what; };
    const Shape shapes[] = {
        {2560, 48, "ssm_alpha.weight  [2560, 48]"},
        {2560, 128, "indexer.k_proj   [2560, 128]"},
        {2560, 512, "indexer.q_proj   [2560, 512]"},
        {2560, 2560, "ple_value        [2560, 2560]"},
    };

    for (const Shape& s : shapes) {
        std::mt19937 rng(4242);
        std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> fx((size_t) s.n_in), fw((size_t) (s.n_in * s.n_out));
        for (auto& v : fx) v = g(rng);
        // a realistic weight scale: these are projections, not embeddings
        for (auto& v : fw) v = g(rng) * 0.05f;

        // THE ACTIVATION IS ROUNDED TO BF16 FIRST, which is the contract, and the WEIGHT is already bf16 in
        // the pack - the loaded bytes ARE the high 16 bits of an f32.
        std::vector<uint16_t> x((size_t) s.n_in), w((size_t) (s.n_in * s.n_out));
        for (size_t i = 0; i < fx.size(); ++i) x[i] = bf16_from_f32(fx[i]);
        for (size_t i = 0; i < fw.size(); ++i) w[i] = bf16_from_f32(fw[i]);

        std::vector<float> want;
        reference(x, w, s.n_in, s.n_out, want);

        uint16_t *d_x = nullptr, *d_w = nullptr;
        float *d_y = nullptr;
        check(cudaMalloc(&d_x, x.size() * 2), "x");
        check(cudaMalloc(&d_w, w.size() * 2), "w");
        check(cudaMalloc(&d_y, (size_t) s.n_out * 4), "y");
        check(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "cx");
        check(cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "cw");

        std::vector<float> naive((size_t) s.n_out), warp((size_t) s.n_out), split((size_t) s.n_out);
        strata::kernels::bf16_gemv(d_x, d_w, d_y, s.n_in, s.n_out, nullptr);
        check(cudaMemcpy(naive.data(), d_y, naive.size() * 4, cudaMemcpyDeviceToHost), "cy1");
        strata::kernels::bf16_gemv_split(d_x, d_w, d_y, s.n_in, s.n_out, 32, nullptr);
        check(cudaMemcpy(warp.data(), d_y, warp.size() * 4, cudaMemcpyDeviceToHost), "cy2");
        strata::kernels::bf16_gemv_split(d_x, d_w, d_y, s.n_in, s.n_out, 256, nullptr);
        check(cudaMemcpy(split.data(), d_y, split.size() * 4, cudaMemcpyDeviceToHost), "cy3");

        const double rn = rel_l1(want, naive), rw = rel_l1(want, warp), rs = rel_l1(want, split);
        std::printf("  %-34s naive %.2e  warp %.2e  split256 %.2e\n", s.what, rn, rw, rs);
        // The products are EXACT - both sides are bf16-valued, so f32 represents each product exactly - and
        // the only difference is the order the 2560 terms are added.  A tight bound is therefore meaningful.
        if (!(rn <= 1e-5 && rw <= 1e-5 && rs <= 1e-5)) { std::printf("    *** over 1e-5 ***\n"); ++bad; }

        // ---- 3. THE ACTIVATION CONTRACT.  The rival: an fp16 activation instead of bf16, which is what the
        // engine did before the contract was settled.  It must be observable, or check 1 above would pass
        // against either and the contract would be untested.
        {
            std::vector<float> fp16_as_f32((size_t) s.n_in);
            std::vector<uint16_t> x16((size_t) s.n_in);
            for (size_t i = 0; i < fx.size(); ++i) {
                x16[i] = strata::kernels::f16_from_f32(fx[i]);
                fp16_as_f32[i] = strata::kernels::f32_from_f16(x16[i]);
            }
            // Round the fp16 value to bf16 - i.e. give the kernel a bf16 activation whose VALUES came through
            // fp16.  That is the whole difference between the two contracts at this call site.
            for (size_t i = 0; i < fp16_as_f32.size(); ++i) x[i] = bf16_from_f32(fp16_as_f32[i]);
            check(cudaMemcpy(d_x, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "cx2");
            std::vector<float> rival((size_t) s.n_out);
            strata::kernels::bf16_gemv(d_x, d_w, d_y, s.n_in, s.n_out, nullptr);
            check(cudaMemcpy(rival.data(), d_y, rival.size() * 4, cudaMemcpyDeviceToHost), "cy4");
            const double r = rel_l1(want, rival);
            const bool visible = r > 1e-4;
            std::printf("      %-30s %s (%.4f%% apart)\n", "bf16 vs fp16 activation",
                        visible ? "yes" : "*** NO ***", r * 100);
            if (!visible) ++bad;
        }
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_y);
    }

#ifdef STRATA_Q4_OPT
    // Bitwise check of the q4_lite aux router GEMV (bf16_gemv_fp32_mmvf_multi_aux across n_tok = 1..8)
    {
        const char* rows_env = std::getenv("STRATA_MMVF_ROWS");
        if (strata::core::q4_opt_enabled() && !(rows_env && rows_env[0] == '1')) {
            cudaStream_t st = nullptr;
            check(cudaStreamCreate(&st), "aux stream");
            struct AuxCase { int ni, no, max_nt; };
            const AuxCase cases[] = {{2048, 256, 8}, {1024, 256, 8}, {256, 64, 1}, {64, 64, 1}};
            size_t aux_bad = 0;
            for (const AuxCase& ac : cases) {
                const int ni = ac.ni, no = ac.no;
                for (int nt = 1; nt <= ac.max_nt; ++nt) {
                    for (int pad : {0, 2}) {
                        if (ac.max_nt == 1 && pad != 0) continue;
                        const int ldx = ni + pad, ldy = no + pad + 1;
                        std::mt19937 arng(777u + (unsigned) ni * 3u + (unsigned) nt * 19u + (unsigned) pad * 37u);
                    std::uniform_real_distribution<float> ad(-1.f, 1.f);
                    std::vector<float> hx((size_t) nt * ldx);
                    std::vector<uint16_t> hw((size_t) (no + 1) * ni);
                    for (auto& v : hx) v = ad(arng);
                    for (auto& v : hw) {
                        const float f = ad(arng) * 0.25f;
                        uint32_t u; std::memcpy(&u, &f, 4);
                        v = (uint16_t) (u >> 16);
                    }
                    float *dx = nullptr, *dref = nullptr, *dgot = nullptr, *daref = nullptr, *daux = nullptr;
                    uint16_t* dw = nullptr;
                    check(cudaMalloc(&dx, hx.size() * 4), "aux dx");
                    check(cudaMalloc(&dw, hw.size() * 2), "aux dw");
                    check(cudaMalloc(&dref, (size_t) nt * ldy * 4), "aux ref");
                    check(cudaMalloc(&dgot, (size_t) nt * ldy * 4), "aux got");
                    check(cudaMalloc(&daref, (size_t) nt * 3 * 4), "aux aref");
                    check(cudaMalloc(&daux, (size_t) nt * 3 * 4), "aux gota");
                    check(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "aux cx");
                    check(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "aux cw");
                    check(cudaMemset(dref, 0xff, (size_t) nt * ldy * 4), "aux z1");
                    check(cudaMemset(dgot, 0xff, (size_t) nt * ldy * 4), "aux z2");
                    check(cudaMemset(daref, 0xff, (size_t) nt * 12), "aux z3");
                    check(cudaMemset(daux, 0xff, (size_t) nt * 12), "aux z4");
                    for (int t = 0; t < nt; ++t) {
                        strata::kernels::bf16_gemv_fp32_mmvf(dx + (size_t) t * ldx, dw, dref + (size_t) t * ldy, ni, no, st);
                        strata::kernels::bf16_gemv_fp32_mmvf(dx + (size_t) t * ldx, dw + (size_t) no * ni, daref + t * 3, ni, 1, st);
                    }
                    const bool used = strata::kernels::bf16_gemv_fp32_mmvf_multi_aux(
                        dx, ldx, dw, dgot, ldy, ni, no, nt, dw + (size_t) no * ni, daux, 3, st);
                    check(cudaStreamSynchronize(st), "aux sync");
                    if (!used) {
                        std::printf("  aux router T=%d pad=%d: NOT FUSED\n", nt, pad);
                        ++aux_bad;
                    } else {
                        std::vector<uint32_t> hr((size_t) nt * ldy), hg(hr.size()), har((size_t) nt * 3), hag(har.size());
                        check(cudaMemcpy(hr.data(), dref, hr.size() * 4, cudaMemcpyDeviceToHost), "aux rr");
                        check(cudaMemcpy(hg.data(), dgot, hg.size() * 4, cudaMemcpyDeviceToHost), "aux rg");
                        check(cudaMemcpy(har.data(), daref, har.size() * 4, cudaMemcpyDeviceToHost), "aux rar");
                        check(cudaMemcpy(hag.data(), daux, hag.size() * 4, cudaMemcpyDeviceToHost), "aux rag");
                        for (size_t i = 0; i < hr.size(); ++i) if (hr[i] != hg[i]) ++aux_bad;
                        for (size_t i = 0; i < har.size(); ++i) if (har[i] != hag[i]) ++aux_bad;
                    }
                        cudaFree(dx); cudaFree(dw); cudaFree(dref); cudaFree(dgot); cudaFree(daref); cudaFree(daux);
                    }
                }
            }
            cudaStreamDestroy(st);
            std::printf("  %-34s %s (%zu diff)\n", "q4_opt multi_aux bitwise", aux_bad ? "*** FAIL ***" : "ok", aux_bad);
            if (aux_bad) ++bad;
        }
    }
#endif

// DSM clusters are CUDA-only; a .cpp built for HIP defines STRATA_USE_HIP, not __HIPCC__
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && (STRATA_VERIFY_MAX_T >= 16)
    {
        auto set_env_var = [](const char* k, const char* v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1); else unsetenv(k);
#endif
        };
        const char* orig_ks_p = std::getenv("STRATA_BF16_TC_KS");
        const std::string orig_ks = orig_ks_p ? std::string(orig_ks_p) : std::string();
        const bool had_ks = orig_ks_p != nullptr;

        auto bf16_rn = [](float f) -> float {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
            float out;
            std::memcpy(&out, &r, 4);
            return out;
        };

        // (A) Wide-64 K8-A DSM-Cluster Split-K parity (KS=4, KS=8) + 2-stream concurrent CUDA-Graph stress + determinism
        // DSM cluster split-K requires sm_90+ (on <sm_90, STRATA_BF16_TC_KS falls back to legacy atomicAdd or scalar FP32).
        int dsm_dev = 0, dsm_cc_maj = 0;
        check(cudaGetDevice(&dsm_dev), "dsm dev");
        check(cudaDeviceGetAttribute(&dsm_cc_maj, cudaDevAttrComputeCapabilityMajor, dsm_dev), "dsm cc");
        dsm_cc_maj = strata::cc_major_of(dsm_cc_maj);
        cudaStream_t st1 = nullptr, st2 = nullptr;
        check(cudaStreamCreate(&st1), "dsm st1");
        check(cudaStreamCreate(&st2), "dsm st2");
        if (dsm_cc_maj < 9) {
            std::printf("  %-34s SKIP (requires sm_90+, got sm_%d0)\n", "wide64 bf16_tc_dsm_ks+graph", dsm_cc_maj);
        } else {
        struct WideShape { int ni, no; };
        const WideShape wshapes[] = {{2048, 256}, {2048, 512}, {2048, 128}, {8192, 256}};
        const int wts[] = {9, 16, 17, 24, 32, 33, 48, 64};
        const char* ks_modes[] = {"4", "8"};
        int dsm_bad = 0;

        for (const char* km : ks_modes) {
            set_env_var("STRATA_BF16_TC_KS", km);
            for (const auto sh : wshapes) {
                const int ni = sh.ni, no = sh.no;
                std::mt19937 rng(12345u + (unsigned) ni + (unsigned) no * 7u);
                std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
                std::vector<uint16_t> hw((size_t) no * ni);
                std::vector<float> hwf((size_t) no * ni);
                for (size_t i = 0; i < hw.size(); ++i) {
                    const float f = bf16_rn(dist(rng));
                    uint32_t u; std::memcpy(&u, &f, 4);
                    hw[i] = (uint16_t) (u >> 16);
                    hwf[i] = f;
                }
                uint16_t* dw = nullptr;
                check(cudaMalloc(&dw, hw.size() * 2), "dsm dw");
                check(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "dsm cw");
                for (int nt : wts) {
                    const int ldx = ni + 8, ldy = no + 7;
                    std::vector<float> hx((size_t) nt * ldx, 0.f);
                    for (int t = 0; t < nt; ++t)
                        for (int k = 0; k < ni; ++k) hx[(size_t) t * ldx + k] = dist(rng);
                    float *dx = nullptr, *dy1 = nullptr, *dy2 = nullptr;
                    check(cudaMalloc(&dx, hx.size() * 4), "dsm dx");
                    check(cudaMalloc(&dy1, (size_t) nt * ldy * 4), "dsm dy1");
                    check(cudaMalloc(&dy2, (size_t) nt * ldy * 4), "dsm dy2");
                    check(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "dsm cx");
                    check(cudaMemset(dy1, 0x5a, (size_t) nt * ldy * 4), "dsm z1");
                    check(cudaMemset(dy2, 0xa5, (size_t) nt * ldy * 4), "dsm z2");
                    strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, ldx, dw, dy1, ldy, ni, no, nt, st1);
                    strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, ldx, dw, dy2, ldy, ni, no, nt, st1);
                    check(cudaStreamSynchronize(st1), "dsm sync");
                    std::vector<float> hy1((size_t) nt * ldy), hy2((size_t) nt * ldy);
                    check(cudaMemcpy(hy1.data(), dy1, hy1.size() * 4, cudaMemcpyDeviceToHost), "dsm ry1");
                    check(cudaMemcpy(hy2.data(), dy2, hy2.size() * 4, cudaMemcpyDeviceToHost), "dsm ry2");
                    // Bitwise determinism between run 1 & run 2
                    for (int t = 0; t < nt; ++t) {
                        for (int c = 0; c < no; ++c) {
                            const size_t idx = (size_t) t * ldy + c;
                            uint32_t u1, u2;
                            std::memcpy(&u1, &hy1[idx], 4); std::memcpy(&u2, &hy2[idx], 4);
                            if (u1 != u2) { ++dsm_bad; break; }
                        }
                    }
                    // Exact BF16-rounded FP64 reference check on sample tokens (0, nt/2, nt-1)
                    const int check_ts[3] = {0, nt / 2, nt - 1};
                    for (int ci = 0; ci < 3; ++ci) {
                        const int t = check_ts[ci];
                        for (int c = 0; c < no; c += 17) {
                            double ref = 0.0;
                            for (int k = 0; k < ni; ++k)
                                ref += (double) bf16_rn(hx[(size_t) t * ldx + k]) * (double) hwf[(size_t) c * ni + k];
                            const float got = hy1[(size_t) t * ldy + c];
                            const double err = std::fabs((double) got - ref);
                            const double tol = 2e-4 * std::fabs(ref) + 1e-3;
                            if (!std::isfinite(got) || err > tol) {
                                std::fprintf(stderr, "DSM FAIL ks=%s %dx%d T=%d (%d,%d): got=%.6g ref=%.6g err=%.3g\n",
                                             km, ni, no, nt, t, c, got, ref, err);
                                ++dsm_bad;
                            }
                        }
                    }
                    cudaFree(dx); cudaFree(dy1); cudaFree(dy2);
                }
                cudaFree(dw);
            }
        }

        // Concurrent 2-stream CUDA-Graph stress test (reproduces side_ + cs concurrent BF16 GEMMs that broke static BSS!)
        set_env_var("STRATA_BF16_TC_KS", "8");
        {
            constexpr int nt = 64, ni = 2048, no1 = 256, no2 = 512;
            std::mt19937 rng(998877u);
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            std::vector<float> hx1((size_t) nt * ni), hx2((size_t) nt * ni);
            std::vector<uint16_t> hw1((size_t) no1 * ni), hw2((size_t) no2 * ni);
            for (auto& v : hx1) v = dist(rng);
            for (auto& v : hx2) v = dist(rng);
            for (auto& v : hw1) { float f = bf16_rn(dist(rng)); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)(u >> 16); }
            for (auto& v : hw2) { float f = bf16_rn(dist(rng)); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)(u >> 16); }
            float *dx1 = nullptr, *dx2 = nullptr, *dy1 = nullptr, *dy2 = nullptr, *dr1 = nullptr, *dr2 = nullptr;
            uint16_t *dw1 = nullptr, *dw2 = nullptr;
            check(cudaMalloc(&dx1, hx1.size() * 4), "cg dx1"); check(cudaMalloc(&dx2, hx2.size() * 4), "cg dx2");
            check(cudaMalloc(&dw1, hw1.size() * 2), "cg dw1"); check(cudaMalloc(&dw2, hw2.size() * 2), "cg dw2");
            check(cudaMalloc(&dy1, (size_t) nt * no1 * 4), "cg dy1"); check(cudaMalloc(&dy2, (size_t) nt * no2 * 4), "cg dy2");
            check(cudaMalloc(&dr1, (size_t) nt * no1 * 4), "cg dr1"); check(cudaMalloc(&dr2, (size_t) nt * no2 * 4), "cg dr2");
            check(cudaMemcpy(dx1, hx1.data(), hx1.size() * 4, cudaMemcpyHostToDevice), "cg cx1");
            check(cudaMemcpy(dx2, hx2.data(), hx2.size() * 4, cudaMemcpyHostToDevice), "cg cx2");
            check(cudaMemcpy(dw1, hw1.data(), hw1.size() * 2, cudaMemcpyHostToDevice), "cg cw1");
            check(cudaMemcpy(dw2, hw2.data(), hw2.size() * 2, cudaMemcpyHostToDevice), "cg cw2");

            // Reference: sequential on st1
            strata::kernels::bf16_gemv_fp32_mmvf_multi(dx1, ni, dw1, dr1, no1, ni, no1, nt, st1);
            strata::kernels::bf16_gemv_fp32_mmvf_multi(dx2, ni, dw2, dr2, no2, ni, no2, nt, st1);
            check(cudaStreamSynchronize(st1), "cg ref sync");

            // Capture concurrent fork-join CUDA Graph on st1 + st2
            cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
            check(cudaEventCreate(&ev_fork), "ev_fork"); check(cudaEventCreate(&ev_join), "ev_join");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(st1, cudaStreamCaptureModeThreadLocal), "cg begin");
            check(cudaEventRecord(ev_fork, st1), "cg fork");
            check(cudaStreamWaitEvent(st2, ev_fork, 0), "cg wait");
            strata::kernels::bf16_gemv_fp32_mmvf_multi(dx1, ni, dw1, dy1, no1, ni, no1, nt, st1);
            strata::kernels::bf16_gemv_fp32_mmvf_multi(dx2, ni, dw2, dy2, no2, ni, no2, nt, st2);
            check(cudaEventRecord(ev_join, st2), "cg join rec");
            check(cudaStreamWaitEvent(st1, ev_join, 0), "cg join wait");
            check(cudaStreamEndCapture(st1, &graph), "cg end");
            check(cudaGraphInstantiate(&exec, graph, 0), "cg inst");
            cudaGraphDestroy(graph);

            for (int rep = 0; rep < 10; ++rep) {
                check(cudaMemsetAsync(dy1, 0, (size_t) nt * no1 * 4, st1), "cg clr1");
                check(cudaMemsetAsync(dy2, 0, (size_t) nt * no2 * 4, st1), "cg clr2");
                check(cudaGraphLaunch(exec, st1), "cg launch");
            }
            check(cudaStreamSynchronize(st1), "cg sync");
            std::vector<uint32_t> hr1((size_t) nt * no1), hy1((size_t) nt * no1), hr2((size_t) nt * no2), hy2((size_t) nt * no2);
            check(cudaMemcpy(hr1.data(), dr1, hr1.size() * 4, cudaMemcpyDeviceToHost), "cg rr1");
            check(cudaMemcpy(hy1.data(), dy1, hy1.size() * 4, cudaMemcpyDeviceToHost), "cg ry1");
            check(cudaMemcpy(hr2.data(), dr2, hr2.size() * 4, cudaMemcpyDeviceToHost), "cg rr2");
            check(cudaMemcpy(hy2.data(), dy2, hy2.size() * 4, cudaMemcpyDeviceToHost), "cg ry2");
            if (hr1 != hy1 || hr2 != hy2) {
                std::fprintf(stderr, "DSM CONCURRENT GRAPH MISMATCH!\n");
                ++dsm_bad;
            }
            cudaGraphExecDestroy(exec);
            cudaEventDestroy(ev_fork); cudaEventDestroy(ev_join);
            cudaFree(dx1); cudaFree(dx2); cudaFree(dw1); cudaFree(dw2);
            cudaFree(dy1); cudaFree(dy2); cudaFree(dr1); cudaFree(dr2);
        }
        std::printf("  %-34s %s (%d diff)\n", "wide64 bf16_tc_dsm_ks+graph", dsm_bad ? "*** FAIL ***" : "ok", dsm_bad);
        if (dsm_bad) ++bad;
        }

#ifdef STRATA_Q4_OPT
        // (B) Wide-64 route_and_plan_256x8 LPT exact parity vs native_router_topk_logits + resident_plan
        if (strata::kernels::route_and_plan_256x8_supported()) {
            int rp_bad = 0;
            const int rts[] = {9, 15, 16, 17, 24, 32, 33, 48, 63, 64};
            constexpr int NE = 256, K = 8;
            constexpr long long capx = 64LL * K;
            const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            const size_t plan_i32 = (size_t) (ptr_off + 4 * capx + capx + 16);
            std::vector<int32_t> hres(NE);
            for (int e = 0; e < NE; ++e) hres[e] = (e * 13 + 7) % NE;   // bijective permutation
            int32_t* dres = nullptr;
            check(cudaMalloc(&dres, NE * sizeof(int32_t)), "rp dres");
            check(cudaMemcpy(dres, hres.data(), NE * sizeof(int32_t), cudaMemcpyHostToDevice), "rp cres");
            const uint8_t* fake_base = reinterpret_cast<const uint8_t*>(0x10000000ULL);
            const long long fake_blob = 4096LL;

            for (int nt : rts) {
                for (int mode = 0; mode < 3; ++mode) {
                    std::mt19937 rng(4242u + (unsigned) nt * 31u + (unsigned) mode * 97u);
                    std::normal_distribution<float> nd(0.f, 2.f);
                    std::vector<float> hlog((size_t) nt * NE);
                    for (int t = 0; t < nt; ++t) {
                        for (int e = 0; e < NE; ++e) {
                            if (mode == 1) hlog[(size_t) t * NE + e] = (e < 8) ? (10.f - 0.1f * (float) e) : -5.f;  // all cnt==nt (tests cnt==64 -> bin 0!)
                            else if (mode == 2) hlog[(size_t) t * NE + e] = ((e == (t * 8 + (e & 7)) % NE) ? 10.f : -5.f);  // spread cnt==1..2 (tests bin 63!)
                            else hlog[(size_t) t * NE + e] = nd(rng) + ((e % 16 == 0) ? 2.5f : 0.f);
                        }
                    }
                    float *dlog = nullptr, *dw_ref = nullptr, *dw_got = nullptr;
                    int32_t *di_ref = nullptr, *di_got = nullptr, *dp_ref = nullptr, *dp_got = nullptr;
                    uint32_t* dperr = nullptr;
                    check(cudaMalloc(&dlog, hlog.size() * 4), "rp dlog");
                    check(cudaMalloc(&di_ref, (size_t) nt * K * 4), "rp dir");
                    check(cudaMalloc(&di_got, (size_t) nt * K * 4), "rp dig");
                    check(cudaMalloc(&dw_ref, (size_t) nt * K * 4), "rp dwr");
                    check(cudaMalloc(&dw_got, (size_t) nt * K * 4), "rp dwg");
                    check(cudaMalloc(&dp_ref, plan_i32 * 4), "rp dpr");
                    check(cudaMalloc(&dp_got, plan_i32 * 4), "rp dpg");
                    check(cudaMalloc(&dperr, 4), "rp err");
                    check(cudaMemcpy(dlog, hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice), "rp clog");
                    check(cudaMemset(dp_ref, 0xcd, plan_i32 * 4), "rp zr");
                    check(cudaMemset(dp_got, 0xcd, plan_i32 * 4), "rp zg");
                    check(cudaMemset(dperr, 0, 4), "rp ze");

                    strata::kernels::native_router_topk_logits(dlog, di_ref, dw_ref, nt, st1);
                    strata::kernels::resident_plan(di_ref, nt * K, K, dres, NE, fake_base, nullptr, fake_blob, dp_ref, capx, nullptr, 0, st1, dperr);
                    strata::kernels::route_and_plan_256x8(dlog, di_got, dw_got, nt, dres, fake_base, nullptr, fake_blob, dp_got, capx, st1, dperr);
                    check(cudaStreamSynchronize(st1), "rp sync");

                    // Also run route_and_plan_256x8(n_tok=1) per token to verify 0-ULP bit-exact ids & weights
                    // against the existing IEEE topk_256x8_warp (native_router.cu is compiled with --use_fast_math).
                    int32_t* di_t1 = nullptr; float* dw_t1 = nullptr; int32_t* dp_t1 = nullptr;
                    check(cudaMalloc(&di_t1, (size_t) nt * K * 4), "rp dit1");
                    check(cudaMalloc(&dw_t1, (size_t) nt * K * 4), "rp dwt1");
                    check(cudaMalloc(&dp_t1, plan_i32 * 4), "rp dpt1");
                    for (int t = 0; t < nt; ++t) {
                        strata::kernels::route_and_plan_256x8(
                            dlog + (size_t) t * NE, di_t1 + (size_t) t * K, dw_t1 + (size_t) t * K,
                            1, dres, fake_base, nullptr, fake_blob, dp_t1, capx, st1, dperr);
                    }
                    check(cudaStreamSynchronize(st1), "rp t1 sync");

                    std::vector<int32_t> hir((size_t) nt * K), hig((size_t) nt * K), hit1((size_t) nt * K);
                    std::vector<float> hwr((size_t) nt * K), hwg((size_t) nt * K);
                    std::vector<uint32_t> hwg_u((size_t) nt * K), hwt1_u((size_t) nt * K);
                    std::vector<int32_t> hpr(plan_i32), hpg(plan_i32);
                    uint32_t perr = 0;
                    check(cudaMemcpy(hir.data(), di_ref, hir.size() * 4, cudaMemcpyDeviceToHost), "rp rir");
                    check(cudaMemcpy(hig.data(), di_got, hig.size() * 4, cudaMemcpyDeviceToHost), "rp rig");
                    check(cudaMemcpy(hit1.data(), di_t1, hit1.size() * 4, cudaMemcpyDeviceToHost), "rp rit1");
                    check(cudaMemcpy(hwr.data(), dw_ref, hwr.size() * 4, cudaMemcpyDeviceToHost), "rp rwr");
                    check(cudaMemcpy(hwg.data(), dw_got, hwg.size() * 4, cudaMemcpyDeviceToHost), "rp rwg");
                    check(cudaMemcpy(hwg_u.data(), dw_got, hwg_u.size() * 4, cudaMemcpyDeviceToHost), "rp rwgu");
                    check(cudaMemcpy(hwt1_u.data(), dw_t1, hwt1_u.size() * 4, cudaMemcpyDeviceToHost), "rp rwt1u");
                    check(cudaMemcpy(hpr.data(), dp_ref, plan_i32 * 4, cudaMemcpyDeviceToHost), "rp rpr");
                    check(cudaMemcpy(hpg.data(), dp_got, plan_i32 * 4, cudaMemcpyDeviceToHost), "rp rpg");
                    check(cudaMemcpy(&perr, dperr, 4, cudaMemcpyDeviceToHost), "rp rpe");
                    cudaFree(di_t1); cudaFree(dw_t1); cudaFree(dp_t1);

                    float max_wdiff = 0.f;
                    for (size_t i = 0; i < hwr.size(); ++i)
                        max_wdiff = std::max(max_wdiff, std::fabs(hwr[i] - hwg[i]));

                    if (perr != 0 || hir != hig || hit1 != hig || hwg_u != hwt1_u || max_wdiff > 1e-5f) {
                        std::fprintf(stderr, "RP FAIL ids/weights/err T=%d mode=%d perr=%u id_ref=%d id_t1=%d w_t1=%d max_wdiff=%.3e\n",
                                     nt, mode, perr, (int)(hir != hig), (int)(hit1 != hig), (int)(hwg_u != hwt1_u), max_wdiff);
                        ++rp_bad;
                    } else {
                        const int n_ent = nt * K;
                        const int ng_r = hpr[0], ng_g = hpg[0];
                        if (ng_r != ng_g || hpg[1] != n_ent || hpg[2] != 0 || hpg[4 + ng_g] != n_ent || hpg[ptr_off + 4 * capx] != n_ent) {
                            std::fprintf(stderr, "RP FAIL hdr T=%d mode=%d: ng=%d/%d ent=%d/%d\n", nt, mode, ng_r, ng_g, hpg[1], n_ent);
                            ++rp_bad;
                        } else {
                            auto extract = [&](const std::vector<int32_t>& pl, bool check_lpt) {
                                std::map<unsigned long long, std::vector<std::pair<int, int>>> m;
                                const int ng = pl[0];
                                const int32_t* st = pl.data() + 4;
                                const int32_t* dst = st + capx + 1;
                                const int32_t* tok = dst + capx;
                                const unsigned long long* ptr = reinterpret_cast<const unsigned long long*>(pl.data() + ptr_off);
                                int prev_cnt = 1000000;
                                for (int g = 0; g < ng; ++g) {
                                    const int e0 = st[g], e1 = st[g + 1];
                                    const int cnt = e1 - e0;
                                    if (cnt <= 0 || (check_lpt && cnt > prev_cnt)) ++rp_bad;
                                    prev_cnt = cnt;
                                    auto& vec = m[ptr[g]];
                                    for (int e = e0; e < e1; ++e) vec.push_back({dst[e], tok[e]});
                                    std::sort(vec.begin(), vec.end());
                                }
                                return m;
                            };
                            const auto mr = extract(hpr, false);
                            const auto mg = extract(hpg, true);
                            if (mr != mg) {
                                std::fprintf(stderr, "RP FAIL multiset T=%d mode=%d\n", nt, mode);
                                ++rp_bad;
                            }
                        }
                    }
                    cudaFree(dlog); cudaFree(di_ref); cudaFree(di_got); cudaFree(dw_ref); cudaFree(dw_got);
                    cudaFree(dp_ref); cudaFree(dp_got); cudaFree(dperr);
                }
            }
            // Error-path check (non-resident expert -> counts={0,0,0}, plan_err=1)
            {
                hres[0] = -1;
                check(cudaMemcpy(dres, hres.data(), NE * sizeof(int32_t), cudaMemcpyHostToDevice), "rp err cres");
                constexpr int nt = 16;
                std::vector<float> hlog((size_t) nt * NE, -1.f);
                hlog[0] = 10.f;
                float *dlog = nullptr, *dwg = nullptr; int32_t *dig = nullptr, *dpg = nullptr; uint32_t* dperr = nullptr;
                check(cudaMalloc(&dlog, hlog.size() * 4), "rpe dlog");
                check(cudaMalloc(&dig, nt * K * 4), "rpe dig"); check(cudaMalloc(&dwg, nt * K * 4), "rpe dwg");
                check(cudaMalloc(&dpg, plan_i32 * 4), "rpe dpg"); check(cudaMalloc(&dperr, 4), "rpe err");
                check(cudaMemcpy(dlog, hlog.data(), hlog.size() * 4, cudaMemcpyHostToDevice), "rpe clog");
                check(cudaMemset(dperr, 0, 4), "rpe ze");
                strata::kernels::route_and_plan_256x8(dlog, dig, dwg, nt, dres, fake_base, nullptr, fake_blob, dpg, capx, st1, dperr);
                check(cudaStreamSynchronize(st1), "rpe sync");
                int32_t hdr[3] = {-1, -1, -1}; uint32_t perr = 0;
                check(cudaMemcpy(hdr, dpg, 12, cudaMemcpyDeviceToHost), "rpe rh");
                check(cudaMemcpy(&perr, dperr, 4, cudaMemcpyDeviceToHost), "rpe re");
                if (perr != 1 || hdr[0] != 0 || hdr[1] != 0 || hdr[2] != 0) ++rp_bad;
                cudaFree(dlog); cudaFree(dig); cudaFree(dwg); cudaFree(dpg); cudaFree(dperr);
            }
            cudaFree(dres);
            std::printf("  %-34s %s (%d diff)\n", "wide64 route_and_plan_256x8 LPT", rp_bad ? "*** FAIL ***" : "ok", rp_bad);
            if (rp_bad) ++bad;
        }
#endif

        // (C) Optional --bench: 40L router 2048->256 & 10L q_idx 2048->512 across KS={0,4,8}
        if (bench) {
            std::printf("\n=== Wide-64 BF16 TC DSM Split-K Microbench (40L router 2048->256) ===\n");
            constexpr int L = 40, ni = 2048, no = 256;
            float *dx = nullptr, *dy = nullptr;
            uint16_t* dw = nullptr;
            check(cudaMalloc(&dx, (size_t) 64 * ni * 4), "b dx");
            check(cudaMalloc(&dy, (size_t) 64 * no * 4), "b dy");
            check(cudaMalloc(&dw, (size_t) L * no * ni * 2), "b dw");
            check(cudaMemset(dx, 0, (size_t) 64 * ni * 4), "b zx");
            check(cudaMemset(dw, 0, (size_t) L * no * ni * 2), "b zw");
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            check(cudaEventCreate(&e0), "b e0"); check(cudaEventCreate(&e1), "b e1");
            for (int nt : {16, 32, 64}) {
                std::printf("  T=%2d:", nt);
                for (const char* km : {"0", "4", "8"}) {
                    set_env_var("STRATA_BF16_TC_KS", km);
                    for (int w = 0; w < 3; ++w)
                        for (int l = 0; l < L; ++l)
                            strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, ni, dw + (size_t) l * no * ni, dy, no, ni, no, nt, st1);
                    check(cudaStreamSynchronize(st1), "b warm");
                    constexpr int ITERS = 20;
                    check(cudaEventRecord(e0, st1), "b r0");
                    for (int it = 0; it < ITERS; ++it)
                        for (int l = 0; l < L; ++l)
                            strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, ni, dw + (size_t) l * no * ni, dy, no, ni, no, nt, st1);
                    check(cudaEventRecord(e1, st1), "b r1");
                    check(cudaEventSynchronize(e1), "b sync");
                    float ms = 0.f;
                    check(cudaEventElapsedTime(&ms, e0, e1), "b el");
                    std::printf("  KS=%s %.3f ms", km, ms / ITERS);
                }
                std::printf("\n");
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            cudaFree(dx); cudaFree(dy); cudaFree(dw);
        }

        cudaStreamDestroy(st1);
        cudaStreamDestroy(st2);
        if (had_ks) set_env_var("STRATA_BF16_TC_KS", orig_ks.c_str());
        else set_env_var("STRATA_BF16_TC_KS", nullptr);
    }
#endif

    std::printf("\nbf16_gemv: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("bf16_gemv_parity OK\n");
    return 0;
}
