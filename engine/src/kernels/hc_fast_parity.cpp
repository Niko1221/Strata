// src/kernels/hc_fast_parity.cpp - the STRATA_HC_FAST=1 hyper-connection read (gr_down_hcf_kernel / gr_up_hcf_kernel
// after the variant's norm) against the default read of this card, bit for bit.
//
// Real geometry (n_embd 2560, hc 4, hc_lr 320), every T = 1..kFusedGrWideT (9+ tokens: the read in slices of 8), with and
// without the pending write, with and without the inject rows (the final mixer has none), with and without the STRATA_QFUSE
// q8_1 image of `mixed`, on random inputs and on edge inputs: zeros, huge values (sums of squares that overflow), denormal
// activations and weights, NaN / Inf in R, the bf16 extremes.  Every output (R written in place, xn, lo, rs, inject,
// mixed, the q8_1 image) must have the same bits as the default read's.  The read is compared under the staged variant
// (this card's default after fused_gr_check) and under the plain one; it is also run twice (the same bits).
// `--check`: also runs fused_gr_check with STRATA_HC_FAST=1 and requires it to accept the read on this card.
// GPU, synthetic, no model.  On HIP the read is not built (fused_gr_set_hc_fast does nothing): both arms are the default.
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)   // MSVC has no setenv
#define setenv(k, v, o) _putenv_s((k), (v))
#endif

namespace k = strata::kernels;

namespace {
// up to 16 tokens: a build with STRATA_VERIFY_MAX_T 16 reads 9-16 in slices of kFusedGrMaxT (fused_gr_read_multi); in a
// narrower build the test reads such a window in those slices itself
constexpr int N = 2560, HC = 4, D = N * HC, LR = 320, TW = 16, TS = k::kFusedGrMaxT;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN stays NaN
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
template <typename T>
T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return (T*) p;
}
template <typename T>
void put(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
}

struct Inputs {
    std::vector<float> R, bo, ip, wn;
    std::vector<uint16_t> wd, wu, wi;
};
// kind: 0 random, 1 zeros, 2 huge, 3 denormals, 4 NaN / Inf in R, 5 bf16 extremes in the weights
Inputs make(int kind, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    Inputs in;
    in.R.resize((size_t) TW * D); in.bo.resize((size_t) TW * N); in.ip.resize((size_t) TW * HC); in.wn.resize(D);
    in.wd.resize((size_t) LR * D); in.wu.resize((size_t) D * LR); in.wi.resize((size_t) HC * D);
    for (auto& x : in.R) x = nd(rng);
    for (auto& x : in.bo) x = 0.5f * nd(rng);
    for (auto& x : in.ip) x = 2.0f * nd(rng);
    for (auto& x : in.wn) x = 1.0f + 0.1f * nd(rng);
    for (auto& x : in.wd) x = bf16(0.02f * nd(rng));
    for (auto& x : in.wu) x = bf16(0.05f * nd(rng));
    for (auto& x : in.wi) x = bf16(0.02f * nd(rng));
    const float dn = std::numeric_limits<float>::denorm_min();
    switch (kind) {
        case 1:
            for (auto& x : in.R) x = 0.0f;
            for (auto& x : in.bo) x = 0.0f;
            for (size_t i = 0; i < in.R.size(); i += 7) in.R[i] = -0.0f;
            break;
        case 2:   // squares of 1e19..1e21 overflow the sums: rs 0, xn 0 / NaN
            for (size_t i = 0; i < in.R.size(); ++i) in.R[i] = (i % 3 == 0 ? 1e20f : 1.0f) * in.R[i];
            for (auto& x : in.bo) x *= 1e19f;
            break;
        case 3:   // denormal activations and weights (bf16 denormals: exponent 0)
            for (size_t i = 0; i < in.R.size(); ++i) if (i % 2) in.R[i] = dn * (float) (1 + (i % 1000));
            for (size_t i = 0; i < in.wd.size(); i += 3) in.wd[i] = (uint16_t) (1 + (i % 127)) | (uint16_t) ((i & 8) << 12);
            for (size_t i = 0; i < in.wu.size(); i += 3) in.wu[i] = (uint16_t) (1 + (i % 127));
            for (auto& x : in.ip) x *= 1e-38f;
            break;
        case 4:   // NaN and Inf in R and the pending block output
            for (size_t i = 0; i < in.R.size(); i += 4099) in.R[i] = std::numeric_limits<float>::quiet_NaN();
            for (size_t i = 17; i < in.R.size(); i += 5003) in.R[i] = (i & 1) ? INFINITY : -INFINITY;
            for (size_t i = 5; i < in.bo.size(); i += 3001) in.bo[i] = INFINITY;
            break;
        case 5:   // the largest finite bf16 and +-Inf / NaN in some weight rows
            for (size_t i = 0; i < in.wd.size(); i += 101) in.wd[i] = (i & 1) ? 0x7f7f : 0xff7f;
            for (size_t i = 0; i < in.wu.size(); i += 97) in.wu[i] = (i & 1) ? 0x7f80 : 0x7fc0;
            for (size_t i = 0; i < in.wi.size(); i += 89) in.wi[i] = 0xff80;
            break;
        default: break;
    }
    return in;
}
const char* kind_name(int kind) {
    static const char* const n[] = {"random", "zeros", "huge", "denormals", "NaN/Inf in R", "bf16 extremes"};
    return n[kind];
}
}  // namespace

int main(int argc, char** argv) {
    const bool check = argc > 1 && std::strcmp(argv[1], "--check") == 0;
    setenv("STRATA_GR_V3", "0", 1);    // the contract here is the default read (a 12.0 card defaults to the v3 read)
    // device buffers: inputs, and two output sets (default, fast)
    float *dR0 = dev<float>((size_t) TW * D), *dbo = dev<float>((size_t) TW * N), *dip = dev<float>((size_t) TW * HC);
    float* dwn = dev<float>(D);
    uint16_t *dwd = dev<uint16_t>((size_t) LR * D), *dwu = dev<uint16_t>((size_t) D * LR), *dwi = dev<uint16_t>((size_t) HC * D);
    struct Out { float *R, *xn, *lo, *rs, *inj, *mixed; uint8_t* q8; unsigned* cnt; } o[2];
    const size_t q8b = (size_t) TW * (N / 32) * 36;
    for (auto& x : o) {
        x.R = dev<float>((size_t) TW * D); x.xn = dev<float>((size_t) TW * D); x.lo = dev<float>((size_t) TW * LR);
        x.rs = dev<float>((size_t) TW * HC); x.inj = dev<float>((size_t) TW * HC); x.mixed = dev<float>((size_t) TW * N);
        x.q8 = dev<uint8_t>(q8b); x.cnt = dev<unsigned>(N / 32);
        ck(cudaMemset(x.cnt, 0, (N / 32) * sizeof(unsigned)), "memset");
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    int fails = 0, cases = 0;
    std::vector<uint8_t> h0, h1;
    auto read_back = [&](const Out& x, int T, bool q, std::vector<uint8_t>& h) {
        const size_t parts[6] = {(size_t) T * D * 4, (size_t) T * D * 4, (size_t) T * LR * 4, (size_t) T * HC * 4, (size_t) T * HC * 4, (size_t) T * N * 4};
        const void* src[6] = {x.R, x.xn, x.lo, x.rs, x.inj, x.mixed};
        size_t tot = 0;
        for (size_t p : parts) tot += p;
        h.assign(tot + (q ? (size_t) T * (N / 32) * 36 : 0), 0);
        size_t off = 0;
        for (int i = 0; i < 6; ++i) { ck(cudaMemcpy(h.data() + off, src[i], parts[i], cudaMemcpyDeviceToHost), "d2h"); off += parts[i]; }
        if (q) ck(cudaMemcpy(h.data() + off, x.q8, (size_t) T * (N / 32) * 36, cudaMemcpyDeviceToHost), "d2h q8");
    };
    auto where = [&](size_t byte, int T) {
        static const char* const nm[7] = {"R", "xn", "lo", "rs", "inject", "mixed", "q8_1 image"};
        const size_t parts[6] = {(size_t) T * D * 4, (size_t) T * D * 4, (size_t) T * LR * 4, (size_t) T * HC * 4, (size_t) T * HC * 4, (size_t) T * N * 4};
        int i = 0;
        while (i < 6 && byte >= parts[i]) { byte -= parts[i]; ++i; }
        return std::string(nm[i]) + " byte " + std::to_string(byte);
    };
    const char* variants[2] = {"2", "0"};   // staged (this card's default), plain
    for (int vi = 0; vi < 2; ++vi) {
        // before fused_gr_check has run on the card, every read takes its variant from STRATA_HC_SPLIT (2 staged, 0 plain)
        setenv("STRATA_HC_SPLIT", variants[vi], 1);
        for (int kind = 0; kind < 6; ++kind) {
            const Inputs in = make(kind, 1000u + (unsigned) kind);
            put(dbo, in.bo); put(dip, in.ip); put(dwn, in.wn); put(dwd, in.wd); put(dwu, in.wu); put(dwi, in.wi);
            for (int T = 1; T <= TW; ++T)
                for (int apply = 0; apply < 2; ++apply)
                    for (int inject = 0; inject < 2; ++inject)
                        for (int q = 0; q < 2; ++q) {
                            // arms: 0 default, 1 STRATA_HC_FAST=1, 2 the same again; arm 0's bytes stay in h0, each later
                            // arm is read into h1 and compared with them
                            for (int f = 0; f < 3; ++f) {
                                Out& x = o[f == 0 ? 0 : 1];
                                put(x.R, in.R);   // R is written in place
                                ck(cudaMemset(x.xn, 0xff, (size_t) TW * D * 4), "memset");
                                ck(cudaMemset(x.lo, 0xff, (size_t) TW * LR * 4), "memset");
                                ck(cudaMemset(x.rs, 0xff, (size_t) TW * HC * 4), "memset");
                                ck(cudaMemset(x.inj, 0xff, (size_t) TW * HC * 4), "memset");
                                ck(cudaMemset(x.mixed, 0xff, (size_t) TW * N * 4), "memset");
                                ck(cudaMemset(x.q8, 0xff, q8b), "memset");
                                k::FusedGrArgs a[TW];
                                for (int t = 0; t < T; ++t) {
                                    k::FusedGrArgs& y = a[t];
                                    y.R = x.R + (size_t) t * D; y.R_out = x.R + (size_t) t * D; y.apply = apply != 0;
                                    y.bo_prev = dbo + (size_t) t * N; y.inj_prev = dip + (size_t) t * HC;
                                    y.w_norm = dwn; y.w_down = dwd; y.w_up = dwu; y.w_inject = inject ? dwi : nullptr;
                                    y.eps = 1e-6f;
                                    y.lo = x.lo + (size_t) t * LR; y.rs = x.rs + (size_t) t * HC;
                                    y.inject_out = x.inj + (size_t) t * HC; y.mixed = x.mixed + (size_t) t * N;
                                    if (q) { y.q8_mixed = x.q8 + (size_t) t * (N / 32) * 36; y.q8_cnt = x.cnt; }
                                }
                                k::fused_gr_set_hc_fast(f == 0 ? 0 : 1);
                                if (T <= k::kFusedGrWideT) {
                                    k::fused_gr_read_multi(a, T, x.xn, s);
                                } else {   // the wide read's slices: each slice's first token carries the q8_1 counters
                                    for (int c0 = 0; c0 < T; c0 += TS) {
                                        const int ct = T - c0 < TS ? T - c0 : TS;
                                        k::FusedGrArgs sl[TS];
                                        for (int i = 0; i < ct; ++i) sl[i] = a[c0 + i];
                                        sl[0].q8_cnt = a[0].q8_cnt;
                                        k::fused_gr_read_multi(sl, ct, x.xn + (size_t) c0 * D, s);
                                    }
                                }
                                ck(cudaStreamSynchronize(s), "read");
                                ck(cudaGetLastError(), "read");
                                if (f >= 1) read_back(o[1], T, q, h1);
                                else read_back(o[0], T, q, h0);
                                if (f >= 1) {
                                    ++cases;
                                    if (h0.size() != h1.size() || std::memcmp(h0.data(), h1.data(), h0.size()) != 0) {
                                        size_t b = 0;
                                        while (b < h0.size() && h0[b] == h1[b]) ++b;
                                        std::printf("DIFFERS: %s, variant %s, T %d, apply %d, inject %d, qfuse %d, %s: %s\n",
                                                    f == 1 ? "fast vs default" : "fast again vs default",
                                                    variants[vi][0] == '2' ? "staged" : "plain",
                                                    T, apply, inject, q, kind_name(kind), where(b, T).c_str());
                                        if (++fails > 20) { std::printf("hc_fast_parity: too many differences\n"); return 1; }
                                    }
                                }
                            }
                        }
            std::printf("%-6s %-14s T 1-%d, apply / inject / qfuse on and off: %s\n", variants[vi][0] == '2' ? "staged" : "plain",
                        kind_name(kind), TW, fails ? "differences above" : "bitwise equal");
        }
    }
    k::fused_gr_set_hc_fast(-1);
    if (check) {   // fused_gr_check with the read asked for: it compares it on the card and prints its verdict
        setenv("STRATA_HC_SPLIT", "2", 1);
        k::fused_gr_set_hc_fast(1);
        std::fflush(stdout);
        k::fused_gr_check();
        std::fflush(stderr);
        k::fused_gr_set_hc_fast(-1);
    }
    std::printf("hc_fast_parity: %d cases compared, %d differing\n", cases, fails);
    return fails ? 1 : 0;
}
