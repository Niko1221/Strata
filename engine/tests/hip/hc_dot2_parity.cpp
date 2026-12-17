// tests/hip/hc_dot2_parity.cpp - STRATA_HC_DOWN_DOT2 / STRATA_HC_UPMIX_DOT2 / STRATA_HC_INJ_DOT2 (src/prefill/hc_dot2.cu) against the default FP16
// prompt path they replace on gfx103x (Gemm::bf16 with set_f16_io: the BF16 weight converted to FP16, rocBLAS FP16 in / FP16 out,
// widened; then gr_silu and gr_mix_r), on one layer's real hyper-connection matrices.
//
//     hip_hc_dot2_parity <model.gguf> [--layer L] [--T tokens]... [--reps N]
//     (or STRATA_HC_DOT2_GGUF=<model.gguf>; neither: exit 77)
//
// The layer's hc_attn_* and hc_ffn_* norm / down / up / inject tensors (dequantised by ggml, rounded to BF16 as the resident rows are);
// the residual R is the file's token_embd rows of a skewed id stream, per stream scaled (0.5 .. 2) with noise of 0.3 of the row's RMS
// added, so the four streams differ.  The geometry must be the compiled one (n_embd, hc, hc_lr), else exit 77.  Default T: 8192, 1000
// (a tail tile) and 37.
//
// Per half and T, each new kernel and each design against the default:
//   * down: lo16 (FP16 bits) - the share that differ, the largest difference in FP16 ulps, the relative L2; and both against an FP64
//     oracle (the same FP16 xn16 and weights, silu in double);
//   * upmix (fed the default's lo16): mixed, mixed16, mixed_h - the share that differ and the relative L2; both against FP64;
//   * inject: the share that differ, the largest ulp difference, the relative L2; both against FP64;
//   * the new down feeding the new upmix (the chain as the engine would run it) against the default chain;
//   * every new kernel run twice gives the same bits.
// Fails when: a rerun differs; a relative L2 against the default is above 2e-3 (lo16, inject: one FP16 ulp is 4.9e-4 relative) or
// 1e-3 (mixed); the largest difference of a value is above 2e-3 of the largest |value| (lo16, inject: two FP16 ulps there; a sum
// with cancellation or a silu near 0 can be many FP16 ordinals apart while the difference stays at the rounding of the FP32 sum);
// or a new kernel is farther from FP64 than 1.5x the default + 1e-6.  Exit 0 passed, 1 failed, 2 setup error, 77 skipped.  It also prints each kernel's time on the card (best of --reps,
// default 5): a microbenchmark of this test's buffers, not a measurement of the engine.
#include <hip/hip_runtime.h>

#include "ggml.h"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/hc_dot2.hpp"
#include "strata/prefill/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define HCHECK(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); } } while (0)

namespace sp = strata::prefill;
constexpr const auto& G = strata::core::kCompiledGeometry;
constexpr int N = (int) G.n_embd, HC = (int) G.hc, LR = (int) G.hc_lr, D = N * HC;
constexpr float kEps = 1e-6f;

int g_fail = 0;
void expect(bool ok, const std::string& what, double v, double lim) {
    if (!ok) { ++g_fail; std::printf("  FAIL %s: %.3e (limit %.3e)\n", what.c_str(), v, lim); }
}

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    HCHECK(hipMalloc(&p, (n ? n : 1) * sizeof(T)));
    HCHECK(hipMemset(p, 0, (n ? n : 1) * sizeof(T)));
    return p;
}
template <typename T> T* dup(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    HCHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    HCHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

struct GeometryMismatch : std::runtime_error { using std::runtime_error::runtime_error; };
std::vector<float> to_float(const strata::GgufFile& g, const strata::TensorInfo& t, int64_t row0, int64_t rows) {
    const int64_t k = (int64_t) t.shape[0];
    const auto* tr = ggml_get_type_traits((ggml_type) t.type);
    if (t.type == GGML_TYPE_F32) {
        std::vector<float> out((size_t) rows * k);
        std::memcpy(out.data(), g.tensor_data(t) + (size_t) row0 * k * 4, out.size() * 4);
        return out;
    }
    if (tr == nullptr || tr->to_float == nullptr) throw std::runtime_error(t.name + ": no to_float for its type");
    const size_t rb = ggml_row_size((ggml_type) t.type, k);
    std::vector<float> out((size_t) rows * k);
    for (int64_t r = 0; r < rows; ++r) tr->to_float(g.tensor_data(t) + (size_t) (row0 + r) * rb, out.data() + (size_t) r * k, k);
    return out;
}
const strata::TensorInfo& need(const strata::GgufFile& g, const std::string& name, int64_t d0, int64_t d1) {
    const strata::TensorInfo* t = g.find(name);
    if (t == nullptr) throw GeometryMismatch("no tensor " + name);
    if ((int64_t) t->shape[0] != d0 || (d1 > 0 && (t->shape.size() < 2 || (int64_t) t->shape[1] != d1)))
        throw GeometryMismatch(name + " is not the compiled shape");
    return *t;
}

uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf2f(uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; }
float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else { int ee = -1; uint32_t mm = m; do { mm <<= 1; ++ee; } while (!(mm & 1024)); u = s | ((uint32_t) (112 - ee) << 23) | ((mm & 1023) << 13); }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// FP16 bits -> a monotone integer (ulp distance = difference)
int32_t h_ord(uint16_t h) { return (h & 0x8000) ? -(int32_t) (h & 0x7fff) : (int32_t) h; }
int32_t f_ord16(float f) {   // an FP16-representable float's ordinal (the inject values are FP32 copies of FP16 numbers)
    _Float16 x = (_Float16) f;
    uint16_t h;
    std::memcpy(&h, &x, 2);
    return h_ord(h);
}

struct Acc {
    double d = 0, r = 0;
    void add(double a, double b) { d += (a - b) * (a - b); r += b * b; }
    double rel() const { return r > 0 ? std::sqrt(d / r) : std::sqrt(d); }
};

std::vector<int32_t> token_stream(int64_t T, int64_t vocab) {
    std::mt19937 rng(20261209);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<int32_t> ids;
    while ((int64_t) ids.size() < T) {
        if (ids.size() > 64 && u(rng) < 0.05) {   // a copied span
            const size_t from = (size_t) (u(rng) * (ids.size() - 32)), len = 8 + (size_t) (u(rng) * 24);
            for (size_t i = 0; i < len && (int64_t) ids.size() < T; ++i) ids.push_back(ids[from + i]);
        } else {
            ids.push_back((int32_t) std::min<int64_t>(vocab - 1, (int64_t) (std::pow(u(rng), 3.0) * vocab)));
        }
    }
    return ids;
}

float best_ms(hipStream_t s, int reps, const std::function<void()>& f) {
    hipEvent_t a, b;
    HCHECK(hipEventCreate(&a));
    HCHECK(hipEventCreate(&b));
    f();   // warm
    float best = 1e30f;
    for (int r = 0; r < reps; ++r) {
        HCHECK(hipEventRecord(a, s));
        f();
        HCHECK(hipEventRecord(b, s));
        HCHECK(hipEventSynchronize(b));
        float ms = 0;
        HCHECK(hipEventElapsedTime(&ms, a, b));
        best = std::min(best, ms);
    }
    HCHECK(hipEventDestroy(a));
    HCHECK(hipEventDestroy(b));
    return best;
}

struct Half {
    std::string pre;
    std::vector<float> wn;                       // [D]
    std::vector<uint16_t> wd, wu, wi;            // BF16 [LR][D], [D][LR], [HC][D]
};

void run_case(const strata::GgufFile& g, const Half& h, const std::vector<float>& emb, int64_t T, int reps, hipStream_t s) {
    std::printf("\n%s T %lld\n", h.pre.c_str(), (long long) T);
    // R: four scaled, noisy copies of each embedding row
    std::vector<float> R((size_t) T * D);
    std::mt19937 rng(7 + (unsigned) T);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> us(0.5f, 2.0f);
    for (int64_t t = 0; t < T; ++t) {
        const float* e = emb.data() + (size_t) t * N;
        double ss = 0;
        for (int d = 0; d < N; ++d) ss += (double) e[d] * e[d];
        const float rms = (float) std::sqrt(ss / N) + 1e-6f;
        for (int c = 0; c < HC; ++c) {
            const float sc = us(rng);
            for (int d = 0; d < N; ++d) R[(size_t) t * D + (size_t) c * N + d] = e[d] * sc + 0.3f * rms * nd(rng);
        }
    }
    float* dR = dup(R);
    float* dwn = dup(h.wn);
    uint16_t *dwd = dup(h.wd), *dwu = dup(h.wu), *dwi = dup(h.wi);
    float* rs = dalloc<float>((size_t) T * HC);
    uint16_t* xn16 = dalloc<uint16_t>((size_t) T * D);
    sp::set_act_f16(true);
    sp::gr_norm_rs(dR, dwn, kEps, rs, xn16, T, s);

    // the default path
    std::string err;
    sp::Gemm gemm;
    if (!gemm.init(s, (int64_t) LR * D, err)) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(2); }
    gemm.set_f16_io(true);
    float* lo = dalloc<float>((size_t) T * LR);
    uint16_t* lo16_ref = dalloc<uint16_t>((size_t) T * LR);
    float* gated = dalloc<float>((size_t) T * D);
    float* mixed_ref = dalloc<float>((size_t) T * N);
    uint16_t *mixed16_ref = dalloc<uint16_t>((size_t) T * N), *mixedh_ref = dalloc<uint16_t>((size_t) T * N);
    float* inj_ref = dalloc<float>((size_t) T * HC);
    auto ref_down = [&] { gemm.bf16(xn16, dwd, lo, T, LR, D); sp::gr_silu(lo, lo16_ref, T, s); };
    auto ref_up = [&] { gemm.bf16(lo16_ref, dwu, gated, T, D, LR); };
    auto ref_mix = [&] { sp::gr_mix_r(dR, rs, dwn, gated, mixed_ref, mixed16_ref, T, s, mixedh_ref); };
    auto ref_inj = [&] { gemm.bf16(xn16, dwi, inj_ref, T, HC, D); };
    ref_down(); ref_up(); ref_mix(); ref_inj();
    HCHECK(hipStreamSynchronize(s));
    const auto h_xn16 = down(xn16, (size_t) T * D);
    const auto h_lo16r = down(lo16_ref, (size_t) T * LR);
    const auto h_mixr = down(mixed_ref, (size_t) T * N);
    const auto h_mix16r = down(mixed16_ref, (size_t) T * N);
    const auto h_mixhr = down(mixedh_ref, (size_t) T * N);
    const auto h_injr = down(inj_ref, (size_t) T * HC);
    const auto h_rs = down(rs, (size_t) T * HC);

    // the FP16 weights as the kernels and rocBLAS see them
    uint16_t* w16 = dalloc<uint16_t>((size_t) LR * D);
    auto wh = [](const std::vector<uint16_t>& w) {
        std::vector<float> f(w.size());
        for (size_t i = 0; i < w.size(); ++i) { const float x = bf2f(w[i]); f[i] = (float) (_Float16) std::max(-65504.0f, std::min(65504.0f, x)); }
        return f;
    };
    const auto fwd = wh(h.wd), fwu = wh(h.wu), fwi = wh(h.wi);
    // a sample of tokens for the FP64 oracles (all of them up to 1024)
    std::vector<int64_t> ts;
    for (int64_t t = 0; t < T; t += std::max<int64_t>(1, T / 256)) ts.push_back(t);
    std::vector<double> lo_or(ts.size() * (size_t) LR);   // FP64 silu(xn16 . w_down / 4) on the sample
    for (size_t si = 0; si < ts.size(); ++si)
        for (int r = 0; r < LR; ++r) {
            double acc = 0;
            for (int k = 0; k < D; ++k) acc += (double) h2f(h_xn16[(size_t) ts[si] * D + k]) * fwd[(size_t) r * D + k];
            const double x = acc / HC;
            lo_or[si * LR + r] = x / (1.0 + std::exp(-x));
        }

    // ---------------- down
    uint16_t* lo16 = dalloc<uint16_t>((size_t) T * LR);
    uint16_t* lo16b = dalloc<uint16_t>((size_t) T * LR);
    const float t_ref_down = best_ms(s, reps, ref_down);
    std::printf("  down: default (rocBLAS + widen + gr_silu) %.3f ms\n", t_ref_down);
    for (int design = 1; design <= 3; ++design) {
        auto f = [&] {
            if (!sp::hc_dot2_w16(dwd, w16, (int64_t) LR * D, s) || !sp::hc_dot2_down_silu(xn16, D, w16, lo16, T, LR, D, design, s)) {
                std::fprintf(stderr, "down design %d refused\n", design); std::exit(2);
            }
        };
        f();
        HCHECK(hipStreamSynchronize(s));
        const auto a = down(lo16, (size_t) T * LR);
        HCHECK(hipMemset(lo16b, 0, (size_t) T * LR * 2));
        if (!sp::hc_dot2_down_silu(xn16, D, w16, lo16b, T, LR, D, design, s)) std::exit(2);
        HCHECK(hipStreamSynchronize(s));
        const auto b = down(lo16b, (size_t) T * LR);
        expect(a == b, "down design " + std::to_string(design) + " rerun", a == b ? 0 : 1, 0);
        size_t ndiff = 0; int maxu = 0; double maxd = 0; Acc vs_ref, new_or, ref_or;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i] != h_lo16r[i]) ++ndiff;
            maxu = std::max(maxu, std::abs(h_ord(a[i]) - h_ord(h_lo16r[i])));
            maxd = std::max(maxd, (double) std::fabs(h2f(a[i]) - h2f(h_lo16r[i])));
            vs_ref.add(h2f(a[i]), h2f(h_lo16r[i]));
        }
        double mref = 0;
        for (uint16_t v : h_lo16r) mref = std::max(mref, (double) std::fabs(h2f(v)));
        const double maxr = maxd / std::max(mref, 1e-30);
        for (size_t si = 0; si < ts.size(); ++si)
            for (int r = 0; r < LR; ++r) {
                new_or.add(h2f(a[(size_t) ts[si] * LR + r]), lo_or[si * LR + r]);
                ref_or.add(h2f(h_lo16r[(size_t) ts[si] * LR + r]), lo_or[si * LR + r]);
            }
        const float tm = best_ms(s, reps, f);
        std::printf("  down design %d: %.3f ms; lo16 vs default: %.4f%% differ (max %d FP16 ordinals apart), max |diff| / max |default| %.3e, rel L2 %.3e; "
                    "vs FP64: new %.3e default %.3e\n", design, tm, 100.0 * ndiff / a.size(), maxu, maxr, vs_ref.rel(), new_or.rel(),
                    ref_or.rel());
        expect(vs_ref.rel() <= 2e-3, "down design " + std::to_string(design) + " rel L2", vs_ref.rel(), 2e-3);
        expect(maxr <= 2e-3, "down design " + std::to_string(design) + " max |diff| / max |default|", maxr, 2e-3);
        expect(new_or.rel() <= 1.5 * ref_or.rel() + 1e-6, "down design " + std::to_string(design) + " vs FP64", new_or.rel(),
               1.5 * ref_or.rel() + 1e-6);
    }

    // ---------------- upmix (on the default's lo16)
    float* mixed = dalloc<float>((size_t) T * N);
    uint16_t *mixed16 = dalloc<uint16_t>((size_t) T * N), *mixedh = dalloc<uint16_t>((size_t) T * N);
    const float t_ref_up = best_ms(s, reps, ref_up), t_ref_mix = best_ms(s, reps, ref_mix);
    std::printf("  up + mix: default (rocBLAS + widen) %.3f ms + gr_mix_r %.3f ms\n", t_ref_up, t_ref_mix);
    // FP64 oracle of mixed on the sample tokens, from the default's lo16
    std::vector<double> mix_or(ts.size() * (size_t) N);
    for (size_t si = 0; si < ts.size(); ++si) {
        const int64_t t = ts[si];
        for (int d = 0; d < N; ++d) {
            double sum = 0;
            for (int c = 0; c < HC; ++c) {
                const size_t row = (size_t) c * N + d;
                double gsum = 0;
                for (int k = 0; k < LR; ++k) gsum += (double) h2f(h_lo16r[(size_t) t * LR + k]) * fwu[row * LR + k];
                const double x = (double) R[(size_t) t * D + row] * h_rs[(size_t) t * HC + c] * h.wn[row];
                sum += x / (1.0 + std::exp(-gsum));
            }
            mix_or[si * N + d] = sum / HC;
        }
    }
    for (int design = 1; design <= 3; ++design) {
        auto f = [&] {
            if (!sp::hc_dot2_w16(dwu, w16, (int64_t) LR * D, s) ||
                !sp::hc_dot2_upmix(lo16_ref, w16, dR, rs, dwn, mixed, mixed16, mixedh, T, N, LR, design, s)) {
                std::fprintf(stderr, "upmix design %d refused\n", design); std::exit(2);
            }
        };
        f();
        HCHECK(hipStreamSynchronize(s));
        const auto a = down(mixed, (size_t) T * N);
        const auto a16 = down(mixed16, (size_t) T * N), ah = down(mixedh, (size_t) T * N);
        f();
        HCHECK(hipStreamSynchronize(s));
        const auto b = down(mixed, (size_t) T * N);
        expect(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "upmix design " + std::to_string(design) + " rerun", 1, 0);
        size_t nd32 = 0, nd16 = 0, ndh = 0; Acc vs_ref, new_or, ref_or;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &h_mixr[i], 4) != 0) ++nd32;
            if (a16[i] != h_mix16r[i]) ++nd16;
            if (ah[i] != h_mixhr[i]) ++ndh;
            vs_ref.add(a[i], h_mixr[i]);
        }
        for (size_t si = 0; si < ts.size(); ++si)
            for (int d = 0; d < N; ++d) {
                new_or.add(a[(size_t) ts[si] * N + d], mix_or[si * N + d]);
                ref_or.add(h_mixr[(size_t) ts[si] * N + d], mix_or[si * N + d]);
            }
        const float tm = best_ms(s, reps, f);
        std::printf("  upmix design %d: %.3f ms; mixed vs default: %.3f%% differ (FP16 images %.3f%% / %.3f%%), rel L2 %.3e; vs FP64: new %.3e "
                    "default %.3e\n", design, tm, 100.0 * nd32 / a.size(), 100.0 * nd16 / a.size(), 100.0 * ndh / a.size(), vs_ref.rel(),
                    new_or.rel(), ref_or.rel());
        expect(vs_ref.rel() <= 1e-3, "upmix design " + std::to_string(design) + " rel L2", vs_ref.rel(), 1e-3);
        expect(new_or.rel() <= 1.5 * ref_or.rel() + 1e-6, "upmix design " + std::to_string(design) + " vs FP64", new_or.rel(),
               1.5 * ref_or.rel() + 1e-6);
    }

    // ---------------- inject
    float* inj = dalloc<float>((size_t) T * HC);
    {
        const float t_ref = best_ms(s, reps, ref_inj);
        auto f = [&] {
            if (!sp::hc_dot2_w16(dwi, w16, (int64_t) HC * D, s) || !sp::hc_dot2_inject(xn16, D, w16, inj, T, D, s)) {
                std::fprintf(stderr, "inject refused\n"); std::exit(2);
            }
        };
        f();
        HCHECK(hipStreamSynchronize(s));
        const auto a = down(inj, (size_t) T * HC);
        f();
        HCHECK(hipStreamSynchronize(s));
        const auto b = down(inj, (size_t) T * HC);
        expect(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "inject rerun", 1, 0);
        size_t ndiff = 0; int maxu = 0; double maxd = 0; Acc vs_ref, new_or, ref_or;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &h_injr[i], 4) != 0) ++ndiff;
            maxu = std::max(maxu, std::abs(f_ord16(a[i]) - f_ord16(h_injr[i])));
            maxd = std::max(maxd, (double) std::fabs(a[i] - h_injr[i]));
            vs_ref.add(a[i], h_injr[i]);
        }
        double mref = 0;
        for (float v : h_injr) mref = std::max(mref, (double) std::fabs(v));
        const double maxr = maxd / std::max(mref, 1e-30);
        for (int64_t t = 0; t < T; ++t)
            for (int c = 0; c < HC; ++c) {
                double acc = 0;
                for (int k = 0; k < D; ++k) acc += (double) h2f(h_xn16[(size_t) t * D + k]) * fwi[(size_t) c * D + k];
                new_or.add(a[(size_t) t * HC + c], acc);
                ref_or.add(h_injr[(size_t) t * HC + c], acc);
            }
        const float tm = best_ms(s, reps, f);
        std::printf("  inject: default %.3f ms, new %.3f ms; vs default: %.3f%% differ (max %d FP16 ordinals apart), max |diff| / max |default| %.3e, "
                    "rel L2 %.3e; vs FP64: new %.3e default %.3e\n", t_ref, tm, 100.0 * ndiff / a.size(), maxu, maxr, vs_ref.rel(),
                    new_or.rel(), ref_or.rel());
        expect(vs_ref.rel() <= 2e-3, "inject rel L2", vs_ref.rel(), 2e-3);
        expect(maxr <= 2e-3, "inject max |diff| / max |default|", maxr, 2e-3);
        expect(new_or.rel() <= 1.5 * ref_or.rel() + 1e-6, "inject vs FP64", new_or.rel(), 1.5 * ref_or.rel() + 1e-6);
    }

    // ---------------- the chain: new down (design 1) -> new upmix (design 1) against the default chain
    {
        if (!sp::hc_dot2_w16(dwd, w16, (int64_t) LR * D, s) || !sp::hc_dot2_down_silu(xn16, D, w16, lo16, T, LR, D, 1, s) ||
            !sp::hc_dot2_w16(dwu, w16, (int64_t) LR * D, s) ||
            !sp::hc_dot2_upmix(lo16, w16, dR, rs, dwn, mixed, mixed16, mixedh, T, N, LR, 1, s)) std::exit(2);
        HCHECK(hipStreamSynchronize(s));
        const auto a = down(mixed, (size_t) T * N);
        Acc vs_ref, new_or, ref_or;
        for (size_t i = 0; i < a.size(); ++i) vs_ref.add(a[i], h_mixr[i]);
        std::printf("  chain (down 1 -> upmix 1): mixed vs default chain rel L2 %.3e\n", vs_ref.rel());
        expect(vs_ref.rel() <= 2e-3, "chain rel L2", vs_ref.rel(), 2e-3);
    }

    // ---------------- the read as the engine runs it, back to back (each op's inputs as the one before left them in the caches)
    {
        auto seq_ref = [&] { ref_down(); ref_up(); ref_mix(); ref_inj(); };
        auto seq_new = [&] {
            if (!sp::hc_dot2_w16(dwd, w16, (int64_t) LR * D, s) || !sp::hc_dot2_down_silu(xn16, D, w16, lo16, T, LR, D, 1, s) ||
                !sp::hc_dot2_w16(dwu, w16, (int64_t) LR * D, s) ||
                !sp::hc_dot2_upmix(lo16, w16, dR, rs, dwn, mixed, mixed16, mixedh, T, N, LR, 1, s) ||
                !sp::hc_dot2_w16(dwi, w16, (int64_t) HC * D, s) || !sp::hc_dot2_inject(xn16, D, w16, inj, T, D, s)) std::exit(2);
        };
        auto seq_mix = [&] {   // down default, upmix and inject new
            ref_down();
            if (!sp::hc_dot2_w16(dwu, w16, (int64_t) LR * D, s) ||
                !sp::hc_dot2_upmix(lo16_ref, w16, dR, rs, dwn, mixed, mixed16, mixedh, T, N, LR, 1, s) ||
                !sp::hc_dot2_w16(dwi, w16, (int64_t) HC * D, s) || !sp::hc_dot2_inject(xn16, D, w16, inj, T, D, s)) std::exit(2);
        };
        std::printf("  sequence down -> up -> mix -> inject: default %.3f ms; all three new %.3f ms; default down + new upmix + new inject %.3f ms\n",
                    best_ms(s, reps, seq_ref), best_ms(s, reps, seq_new), best_ms(s, reps, seq_mix));
    }

    for (void* p : {(void*) dR, (void*) dwn, (void*) dwd, (void*) dwu, (void*) dwi, (void*) rs, (void*) xn16, (void*) lo, (void*) lo16_ref,
                    (void*) gated, (void*) mixed_ref, (void*) mixed16_ref, (void*) mixedh_ref, (void*) inj_ref, (void*) w16, (void*) lo16,
                    (void*) lo16b, (void*) mixed, (void*) mixed16, (void*) mixedh, (void*) inj})
        HCHECK(hipFree(p));
}

}  // namespace

int main(int argc, char** argv) {
    std::string path;
    int layer = 1, reps = 5;
    std::vector<int64_t> Ts;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--layer" && i + 1 < argc) layer = std::atoi(argv[++i]);
        else if (a == "--T" && i + 1 < argc) Ts.push_back(std::atoll(argv[++i]));
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else path = a;
    }
    if (path.empty()) { const char* e = std::getenv("STRATA_HC_DOT2_GGUF"); if (e) path = e; }
    if (path.empty()) { std::printf("hip_hc_dot2_parity: no GGUF (argument or STRATA_HC_DOT2_GGUF): skipped\n"); return 77; }
    if (Ts.empty()) Ts = {8192, 1000, 37};
    int dev = 0;
    hipDeviceProp_t p;
    HCHECK(hipGetDevice(&dev));
    HCHECK(hipGetDeviceProperties(&p, dev));
    if (!sp::hc_dot2_device_ok()) { std::printf("hip_hc_dot2_parity: device %d is %s, not gfx103x: skipped\n", dev, p.gcnArchName); return 77; }
    try {
        strata::GgufFile g(path);
        const int64_t Tmax = *std::max_element(Ts.begin(), Ts.end());
        const strata::TensorInfo& te = need(g, "token_embd.weight", N, 0);
        const auto ids = token_stream(Tmax, (int64_t) te.shape[1]);
        std::vector<float> emb((size_t) Tmax * N);
        for (int64_t t = 0; t < Tmax; ++t) {
            const auto row = to_float(g, te, ids[(size_t) t], 1);
            std::memcpy(emb.data() + (size_t) t * N, row.data(), (size_t) N * 4);
        }
        hipStream_t s;
        HCHECK(hipStreamCreate(&s));
        std::printf("hip_hc_dot2_parity: %s, layer %d, device %d %s, n_embd %d hc %d hc_lr %d\n", path.c_str(), layer, dev, p.gcnArchName, N, HC, LR);
        for (const char* pre : {"hc_attn_", "hc_ffn_"}) {
            Half h;
            const std::string b = "blk." + std::to_string(layer) + "." + pre;
            h.pre = b;
            h.wn = to_float(g, need(g, b + "norm.weight", D, 0), 0, 1);
            auto bf = [&](const std::string& n, int64_t d0, int64_t d1) {
                const auto f = to_float(g, need(g, n, d0, d1), 0, d1);
                std::vector<uint16_t> o(f.size());
                for (size_t i = 0; i < f.size(); ++i) o[i] = bf16_rne(f[i]);
                return o;
            };
            h.wd = bf(b + "down.weight", D, LR);
            h.wu = bf(b + "up.weight", LR, D);
            h.wi = bf(b + "inject.weight", D, HC);
            for (int64_t T : Ts) run_case(g, h, emb, T, reps, s);
        }
    } catch (const GeometryMismatch& e) {
        std::printf("hip_hc_dot2_parity: %s: skipped (another geometry)\n", e.what());
        return 77;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hip_hc_dot2_parity: %s\n", e.what());
        return 2;
    }
    std::printf("\n%s (%d failures)\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
