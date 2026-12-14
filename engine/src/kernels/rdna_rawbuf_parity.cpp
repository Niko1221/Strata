// src/kernels/rdna_rawbuf_parity.cpp - STRATA_HIP_RAW_BUFFER_WEIGHTS : the RDNA dense decode GEMVs of rdna_mmvq.cu
// (Q6_K, Q4_K, Q5_K, IQ4_XS, IQ3_S; one-matrix and two-matrix launches) read their weights with raw buffer loads in mode 1 and with
// raw buffer loads + slc in mode 2.  The claim is EXACT: every output bit equals the pointer kernels' (mode 0), because the kernels do the same
// arithmetic on the same bytes in the same order; only the instruction that loads the bytes changes.  This test says so on the real device:
//   * mode 0 (pointer kernels) is run first and must be finite and not all zero (a dead reference would make zeros == zeros);
//   * mode 1 and mode 2 outputs must be bitwise mode 0's for every type, three shapes, every column count 1..8, one- and two-matrix;
//   * a wrong buffer-descriptor word (the gfx11 word 3 is unverified until this runs) shows as zeros or a fault here, not in a model.
// The mode is forced by rdna_rawbuf_test_override (the environment variable is not needed).  Exit 77 (skip): no device, wave64, not gfx11,
// or the RDNA kernels are not built (CUDA, gfx906).  GPU, synthetic, no model.  Host-only compile check on the PC; the run is box-only.
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if defined(_WIN32)
#define setenv(k, v, o) _putenv_s((k), (v))
#endif

namespace strata::kernels {   // rdna_mmvq.cu
bool rdna_q6k_enabled();
void rdna_rawbuf_test_override(int mode);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream, const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream, const void* w2, float* y2,
                   int n_out2);
}  // namespace strata::kernels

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
    int bytes;       // per 256-value block
    int d_off[2];    // fp16 fields to make normal (-1: none)
};
constexpr Fmt kFmts[] = {
    {14, "Q6_K", 210, {208, -1}}, {12, "Q4_K", 144, {0, 2}}, {13, "Q5_K", 176, {0, 2}}, {23, "IQ4_XS", 136, {0, -1}}, {21, "IQ3_S", 110, {0, -1}},
};
struct Shape { int n_in, n_out; };
constexpr Shape kShapes[] = {{2560, 1000}, {4096, 257}, {256, 8}};
constexpr int kOut2 = 512;   // the second matrix of the two-matrix launches (a multiple of 8, as the launch requires)

uint16_t sane_half(std::mt19937& rng) {   // a normal fp16 in +-[2^-10, 2^-5)
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}
std::vector<uint8_t> random_weights(std::mt19937& rng, const Fmt& f, int n_in, int n_out) {
    const size_t nb = (size_t) n_out * (n_in / 256);
    std::vector<uint8_t> w(nb * f.bytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (size_t blk = 0; blk < nb; ++blk)
        for (int off : f.d_off)
            if (off >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(w.data() + blk * f.bytes + off, &h, 2);
            }
    return w;
}
// q8_1 activations: block = half2 ds (d, s) + int8 qs[32] = 36 bytes
std::vector<uint8_t> random_q81(std::mt19937& rng, int n_in, int ncols) {
    const size_t nb = (size_t) ncols * (n_in / 32);
    std::vector<uint8_t> q(nb * 36);
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = q.data() + b * 36;
        const uint16_t d = sane_half(rng), s = sane_half(rng);
        std::memcpy(p, &d, 2);
        std::memcpy(p + 2, &s, 2);
        for (int j = 0; j < 32; ++j) p[4 + j] = (uint8_t) (rng() & 0xff);
    }
    return q;
}
bool finite_nonzero(const std::vector<float>& y) {
    bool nz = false;
    for (float v : y) {
        if (!(v == v) || v > 1e30f || v < -1e30f) return false;
        nz = nz || v != 0.0f;
    }
    return nz;
}

// --time: the kernels' time per launch in each mode on a weight set far outside the Infinity Cache (8 copies of a 16384-row matrix rotate), n = 1 and 4
// columns.  Prints microseconds, GB/s of weight bytes and the mode-1 / mode-2 speed against mode 0; the kill line of spec 1902 is "under 3% on the
// far rows: the engine screen is not run".  Bits are not checked here (the parity run above does that).
int time_main(cudaStream_t st) {
    constexpr int kCopies = 8, kRows = 16384, kN = 2048, kIters = 200;
    std::mt19937 rng(99);
    std::printf("%-7s %3s %8s %8s %8s %9s %9s   (us per launch, weights 8 copies rotating)\n", "type", "nc", "mode0", "mode1", "mode2", "m1 speed", "m2 speed");
    for (const Fmt& f : kFmts) {
        const size_t wbytes = (size_t) kRows * (kN / 256) * f.bytes;
        const auto w = random_weights(rng, f, kN, kRows);
        char* dw = nullptr;   // EXACT size on purpose (210 MiB for Q6_K = a 2 MiB multiple): the last row of the last copy ends where the allocation ends, so a
                              // load past the last row is a fault here (the first raw-buffer kernels read 2 bytes past it: the 2026-12-06 crash)
        ck(cudaMalloc((void**) &dw, wbytes * kCopies), "malloc w");
        for (int c = 0; c < kCopies; ++c) ck(cudaMemcpy(dw + (size_t) c * wbytes, w.data(), wbytes, cudaMemcpyHostToDevice), "h2d w");
        const auto q = random_q81(rng, kN, 4);
        void* dq = nullptr;
        float* dy = nullptr;
        ck(cudaMalloc(&dq, q.size()), "malloc q");
        ck(cudaMalloc((void**) &dy, (size_t) 4 * kRows * 4), "malloc y");
        ck(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice), "h2d q");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "ev");
        ck(cudaEventCreate(&e1), "ev");
        for (int nc : {1, 4}) {
            float us[3] = {0, 0, 0};
            bool ok = true;
            for (int mode = 0; mode <= 2; ++mode) {
                k::rdna_rawbuf_test_override(mode);
                auto launch = [&](int c) {
                    const void* wp = dw + (size_t) (c % kCopies) * wbytes;
                    return f.type == 14 ? k::rdna_q6k_mmvq2(wp, dq, dy, kN, kRows, nc, st, nullptr, nullptr, 0)
                                        : k::rdna_kq_mmvq2(f.type, wp, dq, dy, kN, kRows, nc, st, nullptr, nullptr, 0);
                };
                char what[96];   // a fault names the launch that raised it: type, columns, mode, phase
                std::snprintf(what, sizeof what, "sync %s nc=%d mode=%d warm-up", f.name, nc, mode);
                for (int c = 0; c < 16; ++c) ok = launch(c) && ok;   // warm up
                ck(cudaGetLastError(), what);
                ck(cudaStreamSynchronize(st), what);
                ck(cudaEventRecord(e0, st), "rec");
                for (int c = 0; c < kIters; ++c) launch(c);
                ck(cudaEventRecord(e1, st), "rec");
                std::snprintf(what, sizeof what, "sync %s nc=%d mode=%d timed", f.name, nc, mode);
                ck(cudaGetLastError(), what);
                ck(cudaEventSynchronize(e1), what);
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                us[mode] = ms * 1000.0f / kIters;
            }
            k::rdna_rawbuf_test_override(-1);
            if (!ok) { std::printf("%-7s %3d declined (below the kernel's column minimum)\n", f.name, nc); continue; }
            std::printf("%-7s %3d %8.1f %8.1f %8.1f %8.1f%% %8.1f%%   %.0f GB/s at mode 0\n", f.name, nc, us[0], us[1], us[2], 100.0 * (us[0] / us[1] - 1.0),
                        100.0 * (us[0] / us[2] - 1.0), (double) wbytes / (us[0] * 1e3));
        }
        cudaFree(dw);
        cudaFree(dq);
        cudaFree(dy);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool time_only = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "props");
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    std::printf("SKIP: the RDNA GEMVs are not built here (CUDA or gfx906)\n");
    return 77;
#endif
    if (prop.warpSize != 32 || !k::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::printf("SKIP: %s is not a gfx11 wave32 device (the raw-buffer descriptor word is the gfx11 one)\n", prop.gcnArchName);
        return 77;
    }
    setenv("STRATA_RDNA_Q6K", "1", 1);   // the engine's RDNA fast-decode gate (read once, before the first call)
    if (!k::rdna_q6k_enabled()) {
        std::printf("the RDNA kernels are off (STRATA_RDNA_Q6K)  FAIL\n");
        return 1;
    }
    std::printf("raw buffer weight loads against the pointer kernels, bitwise (device %s)\n", prop.gcnArchName);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    if (time_only) return time_main(st);
    std::mt19937 rng(12345);
    int fails = 0, checks = 0;
    for (const Fmt& f : kFmts) {
        for (const Shape& sh : kShapes) {
            const auto w = random_weights(rng, f, sh.n_in, sh.n_out), w2 = random_weights(rng, f, sh.n_in, kOut2);
            const auto q = random_q81(rng, sh.n_in, 8);
            void *dw = nullptr, *dw2 = nullptr, *dq = nullptr;
            float *dy = nullptr, *dy2 = nullptr;
            ck(cudaMalloc(&dw, w.size()), "malloc w");
            ck(cudaMalloc(&dw2, w2.size()), "malloc w2");
            ck(cudaMalloc(&dq, q.size()), "malloc q");
            ck(cudaMalloc((void**) &dy, (size_t) 8 * sh.n_out * 4), "malloc y");
            ck(cudaMalloc((void**) &dy2, (size_t) 8 * kOut2 * 4), "malloc y2");
            ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "h2d w");
            ck(cudaMemcpy(dw2, w2.data(), w2.size(), cudaMemcpyHostToDevice), "h2d w2");
            ck(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice), "h2d q");
            for (int pair = 0; pair < 2; ++pair) {
                if (pair == 1 && sh.n_out % 8 != 0) continue;   // the two-matrix launch declines
                for (int nc = 1; nc <= 8; ++nc) {
                    std::vector<float> ref, ref2;
                    for (int mode = 0; mode <= 2; ++mode) {
                        k::rdna_rawbuf_test_override(mode);
                        ck(cudaMemset(dy, 0xff, (size_t) nc * sh.n_out * 4), "memset y");
                        ck(cudaMemset(dy2, 0xff, (size_t) nc * kOut2 * 4), "memset y2");
                        const void* a2 = pair ? dw2 : nullptr;
                        float* b2 = pair ? dy2 : nullptr;
                        bool taken;
                        if (f.type == 14) taken = k::rdna_q6k_mmvq2(dw, dq, dy, sh.n_in, sh.n_out, nc, st, a2, b2, kOut2);
                        else taken = k::rdna_kq_mmvq2(f.type, dw, dq, dy, sh.n_in, sh.n_out, nc, st, a2, b2, kOut2);
                        ck(cudaGetLastError(), "launch");
                        ck(cudaStreamSynchronize(st), "sync");
                        if (!taken) {   // Q4_K / Q5_K decline below 4 columns (STRATA_RDNA_KQ_ALL unset): nothing to compare
                            if (mode == 0) break;
                            continue;
                        }
                        std::vector<float> y((size_t) nc * sh.n_out), y2((size_t) nc * kOut2);
                        ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "d2h y");
                        if (pair) ck(cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost), "d2h y2");
                        if (mode == 0) {
                            ref = y;
                            ref2 = y2;
                            if (!finite_nonzero(ref) || (pair && !finite_nonzero(ref2))) {
                                std::printf("  %s %dx%d nc=%d pair=%d: the pointer kernels' output is not finite and non-zero  FAIL\n", f.name, sh.n_in,
                                            sh.n_out, nc, pair);
                                ++fails;
                                break;
                            }
                            continue;
                        }
                        ++checks;
                        const bool ok = std::memcmp(y.data(), ref.data(), y.size() * 4) == 0 && (!pair || std::memcmp(y2.data(), ref2.data(), y2.size() * 4) == 0);
                        if (!ok) {
                            ++fails;
                            if (fails <= 12) std::printf("  %s %dx%d nc=%d pair=%d mode=%d: NOT bitwise the pointer kernels'  FAIL\n", f.name, sh.n_in, sh.n_out, nc, pair, mode);
                        }
                    }
                }
            }
            k::rdna_rawbuf_test_override(-1);
            cudaFree(dw);
            cudaFree(dw2);
            cudaFree(dq);
            cudaFree(dy);
            cudaFree(dy2);
        }
        std::printf("  %s done\n", f.name);
    }
    std::printf("%d comparisons, %d failures: %s\n", checks, fails, fails == 0 && checks > 0 ? "PASS (bitwise equal)" : "FAIL");
    return fails == 0 && checks > 0 ? 0 : 1;
}
