// src/kernels/rdna_wave_parity.cpp - STRATA_RDNA_MMVQ_WAVE=3 (native_mmvq.cu: the wave32 one-wave-per-row kernel that plays the
// generic layout's four warps in registers) against the generic exact layout, BITWISE, and which kernel serves each call.
//
//     build/rdna_wave_parity          (ctest: rdna_wave_parity, rdna_wave_parity_tsum, rdna_wave_parity_rdna)
//
// WHAT IT COMPARES.  The same weights and the same Q8_1 bytes through native_mmvq, with native_mmvq_set_rdna_wave(0) (the
// generic kernels: the reference) and (3); every format the wave kernel is built for (Q4_0, Q5_0, Q8_0, IQ4_NL through
// small_mmvq; Q2_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS), three shapes (n_out not a multiple of the 8 rows a block takes; one
// shape outside small_mmvq's gfx1100 shape screen) and every column count 1..16.  Every output must be bit for bit the
// reference's and finite (the outputs start as NaN, so a row never written fails).
//
// WHICH KERNEL RAN (the wave kernel is meant to be bitwise the reference, so equality alone cannot show it ran).  Past
// 4 columns native_mmvq_set_multi_exact(false) gives the generic kernels another layout (llama.cpp's table: 2 warps,
// another summation order), while the wave kernel ignores the flag.  So with multi_exact off:
//   * where the wave kernel should take the call, its output must STILL be the exact reference (proof that it ran), and
//     the same call with the wave off must differ somewhere (the control's power; a format whose control never sees a
//     difference fails: its proof would be vacuous);
//   * where small_mmvq's screen keeps the generic layout, the output with the wave on must be the generic non-exact one;
//   * where upstream's RDNA kernels take the call (rdna_mmvq.cu, ctest rdna_wave_parity_rdna: STRATA_RDNA_Q6K=1), the
//     wave on or off changes nothing (Q6_K, IQ4_XS: every column count; Q4_K / Q5_K: 4..16; Q8_0: the WMMA kernel at
//     8..16 where this card has it, else the wave kernel).
// The generic exact multi-column reduction is STRATA_TSUM's on gfx11 by default (gfx11_extra.hpp); ctest runs both
// (STRATA_TSUM=0 and =1, both meant bitwise the plain warp_sum).
//
// Exit 77 (skip): no device, a wave64 device, or a build without the RDNA wave kernel (CUDA, gfx906).  GPU, synthetic,
// no model.
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)   // MSVC has no setenv / unsetenv
#define unsetenv(k) _putenv_s((k), "")
#endif

namespace strata::kernels {
bool rdna_q6k_enabled();   // rdna_mmvq.cu (declared there and in native_mmvq.cu, not in a header)
}

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct Fmt {
    int type;
    const char* name;
    int block_elems, block_bytes;
    int scale_at[2];   // byte offsets of the block's fp16 scales (native_mmvq.cu's block structs); -1 = none
    bool small;        // a 32-value format (small_mmvq's shape screen applies)
};
constexpr Fmt kFmts[] = {
    {2, "Q4_0", 32, 18, {0, -1}, true},
    {6, "Q5_0", 32, 22, {0, -1}, true},
    {8, "Q8_0", 32, 34, {0, -1}, true},
    {20, "IQ4_NL", 32, 18, {0, -1}, true},
    {42, "Q2_0", 64, 18, {0, -1}, false},
    {11, "Q3_K", 256, 110, {108, -1}, false},
    {12, "Q4_K", 256, 144, {0, 2}, false},
    {13, "Q5_K", 256, 176, {0, 2}, false},
    {14, "Q6_K", 256, 210, {208, -1}, false},
    {23, "IQ4_XS", 256, 136, {0, -1}, false},
};
struct Shape { int n_in, n_out; };
// 1024 x 1000: inside the screen (n_in <= 1024), n_out % 8 != 0; 2560 x 1024: inside (n_in <= 2560, n_out >= 1024), long enough
// rows for the control's power; 4096 x 257: outside the screen for the 32-value formats
constexpr Shape kShapes[] = {{1024, 1000}, {2560, 1024}, {4096, 257}};
constexpr int kMaxCols = 16;

// a normal fp16 in +-[2^-10, 2^-5) (mmvq_multi_parity's rule: random bytes there would give inf / NaN outputs)
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

bool screen_ok(const Fmt& f, const Shape& s) { return !f.small || s.n_in <= 1024 || (s.n_in <= 2560 && s.n_out >= 1024); }
// 2 = upstream's RDNA kernel takes the call; 1 = it may (Q8_0 WMMA: only where this card has it); 0 = it does not
int rdna_takes(bool rdna, const Fmt& f, int T) {
    if (!rdna || T > 16) return 0;
    if (f.type == 14 || f.type == 23) return 2;
    if (f.type == 12 || f.type == 13) return T >= 4 ? 2 : 0;   // STRATA_RDNA_KQ_ALL is unset below
    if (f.type == 8) return T >= 8 ? 1 : 0;
    return 0;
}

void run(const Fmt& f, const Shape& s, int T, int wave, bool exact, const void* dw, const void* dq, float* dy, cudaStream_t st,
         std::vector<uint32_t>& out) {
    k::native_mmvq_set_rdna_wave(wave);
    k::native_mmvq_set_multi_exact(exact);
    const size_t ny = (size_t) T * s.n_out;
    ck(cudaMemset(dy, 0xff, ny * 4), "memset y");   // NaN: an output never written fails
    k::native_mmvq(f.type, dw, dq, dy, s.n_in, s.n_out, T, st);
    ck(cudaGetLastError(), "launch");
    ck(cudaStreamSynchronize(st), "mmvq");
    out.resize(ny);
    ck(cudaMemcpy(out.data(), dy, ny * 4, cudaMemcpyDeviceToHost), "d2h y");
}

long long ndiff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    long long n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += a[i] != b[i];
    return n;
}
long long nnonfinite(const std::vector<uint32_t>& a) {
    long long n = 0;
    for (uint32_t u : a) n += (u & 0x7f800000u) == 0x7f800000u;
    return n;
}

}  // namespace

int main() {
    unsetenv("STRATA_RDNA_KQ_ALL");      // rdna_kq_mmvq2 reads it on every call: keep Q4_K / Q5_K below 4 columns off the RDNA kernel
    unsetenv("STRATA_B6_MMVQ_ROWS");     // the reference is the default exact layout (B6 is bitwise it too, but not under test)
    unsetenv("STRATA_NO_MMVQ_ROWS2");
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
    if (prop.warpSize != 32) {
        std::printf("SKIP: wave%d device (the RDNA wave kernel is wave32)\n", prop.warpSize);
        return 77;
    }
    k::native_mmvq_set_rdna_wave(3);
    if (k::native_mmvq_rdna_wave() != 3) {
        std::printf("SKIP: the RDNA wave kernel is not built here (CUDA or gfx906 build)\n");
        return 77;
    }
    const bool rdna = k::rdna_q6k_enabled();
    std::printf("upstream RDNA decode kernels (STRATA_RDNA_Q6K / STRATA_HIP_FAST_DEC): %s\n", rdna ? "ON" : "off");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    std::mt19937 rng(1931u);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0, cases = 0;
    struct Power { long long control = 0; int proofs = 0; };
    std::vector<Power> power(sizeof(kFmts) / sizeof(kFmts[0]));
    std::vector<uint32_t> A, B, C, D;
    for (const Shape& s : kShapes) {
        const size_t qcol = k::native_q8_1_bytes(s.n_in, 1);
        std::vector<float> x((size_t) kMaxCols * s.n_in);
        for (auto& v : x) v = nd(rng);
        float* dx = nullptr;
        void* dq = nullptr;
        float* dy = nullptr;
        ck(cudaMalloc((void**) &dx, x.size() * 4), "malloc x");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "h2d x");
        ck(cudaMalloc(&dq, qcol * kMaxCols), "malloc q");
        ck(cudaMalloc((void**) &dy, (size_t) kMaxCols * s.n_out * 4), "malloc y");
        for (int c0 = 0; c0 < kMaxCols; c0 += 8)   // one quantization shared by every path; 8 columns a call fits any build
            k::native_quantize_q8_1(dx + (size_t) c0 * s.n_in, (uint8_t*) dq + qcol * (size_t) c0, s.n_in, std::min(8, kMaxCols - c0), st);
        ck(cudaStreamSynchronize(st), "quantize");
        for (size_t fi = 0; fi < sizeof(kFmts) / sizeof(kFmts[0]); ++fi) {
            const Fmt& f = kFmts[fi];
            if (s.n_in % f.block_elems != 0) continue;
            const size_t wbytes = k::native_mmvq_weight_bytes(f.type, s.n_in, s.n_out);
            const size_t nblocks = (size_t) s.n_out * (size_t) (s.n_in / f.block_elems);
            if (nblocks * (size_t) f.block_bytes != wbytes) {
                std::printf("%s: %zu blocks of %d bytes are not the %zu weight bytes native_mmvq expects  FAIL\n", f.name, nblocks,
                            f.block_bytes, wbytes);
                ++bad;
                continue;
            }
            std::vector<uint8_t> w(wbytes);
            for (auto& b : w) b = (uint8_t) (rng() & 0xff);
            for (size_t blk = 0; blk < nblocks; ++blk)
                for (int at : f.scale_at)
                    if (at >= 0) {
                        const uint16_t h = sane_half(rng);
                        std::memcpy(&w[blk * (size_t) f.block_bytes + (size_t) at], &h, 2);
                    }
            void* dw = nullptr;
            ck(cudaMalloc(&dw, wbytes), "malloc w");
            ck(cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice), "h2d w");
            for (int T = 1; T <= kMaxCols; ++T) {
                ++cases;
                try {
                    run(f, s, T, 0, true, dw, dq, dy, st, A);   // the reference: generic exact layout (or the RDNA kernel)
                    run(f, s, T, 3, true, dw, dq, dy, st, B);   // the wave kernel where it takes the call
                } catch (const std::exception& e) {
                    std::printf("%-6s %4dx%-4d T=%2d: %s  FAIL\n", f.name, s.n_in, s.n_out, T, e.what());
                    ++bad;
                    continue;
                }
                const long long nf = nnonfinite(A) + nnonfinite(B), diff = ndiff(A, B);
                const int rt = rdna_takes(rdna, f, T);
                const bool wave_takes = screen_ok(f, s) && rt == 0;
                bool ok = nf == 0 && diff == 0;
                const char* who = rt == 2 ? "rdna" : rt == 1 ? "rdna-wmma or wave" : wave_takes ? "wave" : "generic (screen)";
                const char* proof = "";
                if (T > 4) {   // which kernel ran: the generic kernels switch layout with multi_exact off, the wave kernel does not
                    try {
                        run(f, s, T, 0, false, dw, dq, dy, st, C);
                        run(f, s, T, 3, false, dw, dq, dy, st, D);
                    } catch (const std::exception& e) {
                        std::printf("%-6s %4dx%-4d T=%2d (multi_exact off): %s  FAIL\n", f.name, s.n_in, s.n_out, T, e.what());
                        ++bad;
                        continue;
                    }
                    const long long ctl = ndiff(C, A);
                    if (rt == 2) {
                        ok = ok && ndiff(D, A) == 0;   // the RDNA kernel served both: the wave did not get in its way
                        proof = ndiff(D, A) == 0 ? ", rdna served it (wave on = off)" : ", wave changed an RDNA call";
                    } else if (rt == 1) {
                        const bool okd = ndiff(D, A) == 0 || (!screen_ok(f, s) && ndiff(D, C) == 0);
                        ok = ok && okd;
                        proof = okd ? ", rdna-wmma or the wave served it" : ", unexpected kernel";
                    } else if (wave_takes) {
                        power[fi].control += ctl;
                        if (ctl > 0) ++power[fi].proofs;
                        ok = ok && ndiff(D, A) == 0;
                        proof = ndiff(D, A) != 0 ? ", the wave kernel did NOT serve it (multi_exact off changed it)"
                                : ctl > 0         ? ", wave kernel proven (control differs)"
                                                  : ", control has no power here";
                    } else {
                        ok = ok && ndiff(D, C) == 0;   // the screen kept the generic layout: multi_exact off applies with the wave on too
                        proof = ndiff(D, C) == 0 ? ", screen kept the generic layout" : ", the screen did not keep the generic layout";
                    }
                }
                if (!ok || T == 1 || T == 5 || T == kMaxCols)
                    std::printf("%-6s %4dx%-4d T=%2d [%s]: %lld bits differ, %lld non-finite%s  %s\n", f.name, s.n_in, s.n_out, T, who,
                                diff, nf, proof, ok ? "ok" : "FAIL");
                if (!ok) ++bad;
            }
            ck(cudaFree(dw), "free w");
        }
        ck(cudaFree(dx), "free x");
        ck(cudaFree(dq), "free q");
        ck(cudaFree(dy), "free y");
    }
    // a format the wave kernel should serve past 4 columns whose control never saw a difference: its proof is vacuous
    int vacuous = 0;
    for (size_t fi = 0; fi < sizeof(kFmts) / sizeof(kFmts[0]); ++fi) {
        const Fmt& f = kFmts[fi];
        bool should = false;
        for (const Shape& s : kShapes)
            for (int T = 5; T <= kMaxCols; ++T) should = should || (screen_ok(f, s) && rdna_takes(rdna, f, T) == 0 && s.n_in % f.block_elems == 0);
        if (should && power[fi].proofs == 0) {
            std::printf("%s: the control never differed, so nothing shows that the wave kernel served it  FAIL\n", f.name);
            ++vacuous;
        } else if (should) {
            std::printf("%s: wave kernel proven on %d (shape, T) cases\n", f.name, power[fi].proofs);
        }
    }
    k::native_mmvq_set_rdna_wave(0);
    k::native_mmvq_set_multi_exact(true);
    ck(cudaStreamDestroy(st), "stream destroy");
    std::printf("%s: %d of %d cases bitwise equal to the generic exact layout (STRATA_RDNA_MMVQ_WAVE=3)%s\n",
                bad || vacuous ? "FAIL" : "PASS", cases - bad, cases, vacuous ? ", with vacuous proofs" : "");
    return bad || vacuous ? 1 : 0;
}
