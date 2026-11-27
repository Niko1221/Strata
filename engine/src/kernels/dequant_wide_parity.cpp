// src/kernels/dequant_wide_parity.cpp - the wide dequant kernels (a thread per 8 values, dequant_bf16.cu) against the
// per-group ones, bitwise, for Q4_K / Q5_K / Q6_K / IQ4_XS into FP16, BF16 and FP32: whole tensors, row slices and a
// padded row stride, on blocks with sane fields and on raw random bytes (NaN and Inf scales included).
//
//     build/dequant_wide_parity [--fast] [--bench]
// --fast compares the STRATA_DQ_FAST kernels (Q6_K, IQ4_XS into FP16 / BF16) instead: reference per-group, test with
// the fast switch on.  It adds an aligned stride of cols + 8, a BF16 row slice, an output 2 bytes off 16 and the
// refused stride cols + 4; FP32, Q4_K, Q5_K and the misaligned output must stay on the per-group kernel.
// In both modes both arms set both switches, so STRATA_DQ_FAST and STRATA_DEQUANT_WIDE in the environment change
// nothing, and the fast kernels' launch count must be what the case expects (a reference that took them, or a test
// that did not, is a failure).
// --bench adds each kernel's time per call on the prompt path's shapes (FP16 out; with --fast: per-group, wide and
// fast, at the plain stride and at cols + 64).  Exit 0: every case bitwise equal.
#include "strata/kernels/dequant_bf16.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace K = strata::kernels;

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "dequant_wide_parity: %s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
static uint16_t f2h(float f) {   // FP32 -> FP16 bits, round to nearest even (normal range only: the scales below)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = sign | ((uint32_t) e << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}
struct Type { int id; const char* name; int block_bytes; };
static const Type kTypes[] = {{12, "Q4_K", 144}, {13, "Q5_K", 176}, {14, "Q6_K", 210}, {23, "IQ4_XS", 136}};

// `sane`: random codes and scales with a block scale in a weight's range; else raw random bytes
static std::vector<uint8_t> make_blocks(const Type& t, int64_t rows, int64_t cols, bool sane, uint32_t seed) {
    std::mt19937 rng(seed);
    const int64_t nb = rows * (cols / 256);
    std::vector<uint8_t> b((size_t) nb * t.block_bytes);
    for (size_t i = 0; i + 4 <= b.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&b[i], &r, 4); }
    for (size_t i = b.size() & ~(size_t) 3; i < b.size(); ++i) b[i] = (uint8_t) rng();
    if (sane) {
        std::uniform_real_distribution<float> ud(1e-4f, 3e-2f);
        for (int64_t k = 0; k < nb; ++k) {
            uint8_t* p = b.data() + (size_t) k * t.block_bytes;
            const uint16_t d = f2h((rng() & 1 ? 1.0f : -1.0f) * ud(rng)), dm = f2h(-ud(rng));
            if (t.id == 14) std::memcpy(p + 208, &d, 2);
            else if (t.id == 23) std::memcpy(p, &d, 2);
            else { std::memcpy(p, &d, 2); std::memcpy(p + 2, &dm, 2); }
        }
    }
    return b;
}

// kernel choice, both switches always explicit: the environment never picks a side
static void select_kernels(int wide, int fast) {
    K::dequant_set_wide(wide);
    K::dequant_set_fast(fast);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool bench = false, fast_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") bench = true;
        else if (std::string(argv[i]) == "--fast") fast_mode = true;
        else { std::fprintf(stderr, "usage: dequant_wide_parity [--fast] [--bench]\n"); return 2; }
    }
    const char* tool = fast_mode ? "dequant_wide_parity --fast" : "dequant_wide_parity";
    const char* under_test = fast_mode ? "fast" : "wide";
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    struct Shape { int64_t rows, cols; };
    const Shape shapes[] = {{10240, 2560}, {6144, 2560}, {2560, 6144}, {12288, 2560}, {640, 2560}, {512, 2560}, {2560, 4096}, {320, 10240}, {7, 256}, {33, 768}};
    int cases = 0, failures = 0;
    uint64_t fast_cases = 0;
    constexpr size_t kGuard = 256;                                  // bytes before and after the output (16-byte aligned)
    for (const Type& t : kTypes) {
        for (const Shape& sh : shapes) {
            for (int sane = 1; sane >= 0; --sane) {
                const int64_t rows = sh.rows, cols = sh.cols, n = rows * cols;
                const std::vector<uint8_t> hb = make_blocks(t, rows, cols, sane != 0, (uint32_t) (t.id * 1000003 + rows * 31 + cols + sane));
                uint8_t* db = nullptr;
                ck(cudaMalloc((void**) &db, hb.size()), "blocks");
                ck(cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice), "upload");
                const int64_t ldp = cols + 64;                      // the padded stride (dequant_f16_ld)
                const size_t cap = (size_t) rows * (size_t) ldp * 4 + 2 * kGuard;
                uint8_t *o0 = nullptr, *o1 = nullptr;
                ck(cudaMalloc((void**) &o0, cap), "out0");
                ck(cudaMalloc((void**) &o1, cap), "out1");
                std::vector<uint8_t> h0(cap), h1(cap);
                // what: 0 FP16, 1 BF16, 2 FP32, 3 FP16 with the padded stride, 4 FP16 of a row slice; --fast also
                // 5 FP16 of a row slice at stride cols + 8, 6 BF16 of a row slice, 7 FP16 2 bytes off 16-byte alignment
                const int n_what = fast_mode ? 8 : 5;
                for (int what = 0; what < n_what; ++what) {
                    const bool slice = what == 4 || what == 5 || what == 6;
                    const int64_t r0 = slice ? rows / 3 : 0, nr = slice ? rows - rows / 3 - rows / 5 : rows;
                    if (nr <= 0) continue;
                    const int64_t stride = what == 3 ? ldp : (what == 5 ? cols + 8 : cols);
                    const size_t esz = what == 2 ? 4 : 2, off = kGuard + (what == 7 ? 2 : 0);
                    const uint64_t want_fast = (fast_mode && (t.id == 14 || t.id == 23) && what != 2 && what != 7) ? 1 : 0;
                    for (int arm = 0; arm < 2; ++arm) {             // 0 the per-group reference, 1 the kernel under test
                        uint8_t* o = arm ? o1 : o0;
                        uint8_t* dst = o + off;
                        ck(cudaMemsetAsync(o, 0xA5, cap, s), "memset");
                        select_kernels(!fast_mode && arm ? 1 : 0, fast_mode && arm ? 1 : 0);
                        const uint64_t before = K::dequant_fast_launches();
                        if (what == 0 || what == 4 || what == 7) K::dequant_f16(t.id, db, r0, nr, cols, (uint16_t*) dst, s);
                        else if (what == 1 || what == 6) K::dequant_bf16(t.id, db, r0, nr, cols, (uint16_t*) dst, s);
                        else if (what == 2) K::dequant_f32(t.id, db, r0, nr, cols, (float*) dst, s);
                        else if (!K::dequant_f16_ld(t.id, db, r0, nr, cols, stride, (uint16_t*) dst, s)) { std::printf("FAIL %s: dequant_f16_ld refused\n", t.name); ++failures; }
                        const uint64_t got = K::dequant_fast_launches() - before, want = arm ? want_fast : 0;
                        if (got != want) {
                            std::printf("FAIL %s %lldx%lld what %d %s: %llu fast launches, expected %llu\n", t.name, (long long) rows, (long long) cols,
                                        what, arm ? under_test : "reference", (unsigned long long) got, (unsigned long long) want);
                            ++failures;
                        }
                        ck(cudaMemcpyAsync(arm ? h1.data() : h0.data(), o, cap, cudaMemcpyDeviceToHost, s), "download");
                    }
                    ck(cudaStreamSynchronize(s), "sync");
                    ++cases;
                    fast_cases += want_fast;
                    if (std::memcmp(h0.data(), h1.data(), cap) != 0) {
                        size_t nd = 0, first = 0;
                        for (size_t i = 0; i < cap; ++i) if (h0[i] != h1[i]) { if (!nd) first = i; ++nd; }
                        std::printf("FAIL %s %lldx%lld %s what %d: %zu bytes differ, first at %zu\n", t.name, (long long) rows, (long long) cols,
                                    sane ? "sane" : "raw", what, nd, first);
                        ++failures;
                    }
                    // the fill-pattern bytes outside the written values (the guards, the stride's gaps) must be untouched
                    size_t bad = 0, pos = 0;
                    for (int64_t r = 0; r <= nr; ++r) {
                        const size_t begin = r < nr ? off + (size_t) (r * stride) * esz : cap;
                        for (; pos < begin; ++pos) bad += h1[pos] != 0xA5;
                        if (r < nr) pos = begin + (size_t) cols * esz;
                    }
                    if (bad) { std::printf("FAIL %s %lldx%lld what %d: the %s kernel changed %zu bytes outside its output\n", t.name, (long long) rows, (long long) cols, what, under_test, bad); ++failures; }
                }
                if (fast_mode && sane) {   // a stride that is not a multiple of 8 stays refused, with nothing launched
                    select_kernels(0, 1);
                    const uint64_t before = K::dequant_fast_launches();
                    if (K::dequant_f16_ld(t.id, db, 0, rows, cols, cols + 4, (uint16_t*) (o1 + kGuard), s) || K::dequant_fast_launches() != before) {
                        std::printf("FAIL %s %lldx%lld: the stride cols + 4 was not refused\n", t.name, (long long) rows, (long long) cols);
                        ++failures;
                    }
                }
                if (bench && sane && rows >= 512 && (!fast_mode || t.id == 14 || t.id == 23)) {
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    const int reps = 20, n_arms = fast_mode ? 3 : 2;   // per-group, wide, and with --fast the fast kernel
                    for (int padded = 0; padded < (fast_mode ? 2 : 1); ++padded) {
                        double ms[3] = {0, 0, 0};
                        for (int arm = 0; arm < n_arms; ++arm) {
                            select_kernels(arm == 1, arm == 2);
                            auto run = [&] {
                                if (!padded) K::dequant_f16(t.id, db, 0, rows, cols, (uint16_t*) o0, s);
                                else (void) K::dequant_f16_ld(t.id, db, 0, rows, cols, ldp, (uint16_t*) o0, s);
                            };
                            for (int i = 0; i < 3; ++i) run();
                            cudaEventRecord(e0, s);
                            for (int i = 0; i < reps; ++i) run();
                            cudaEventRecord(e1, s);
                            ck(cudaEventSynchronize(e1), "bench sync");
                            float tms = 0;
                            cudaEventElapsedTime(&tms, e0, e1);
                            ms[arm] = tms / reps;
                        }
                        const double bytes = (double) hb.size() + (double) n * 2;
                        std::printf("BENCH %-6s %6lldx%-6lld%s per-group %8.3f ms (%5.1f GB/s) | wide %8.3f ms (%5.1f GB/s) | %.2fx", t.name, (long long) rows,
                                    (long long) cols, padded ? " ld+64" : "", ms[0], bytes / ms[0] / 1e6, ms[1], bytes / ms[1] / 1e6, ms[0] / ms[1]);
                        if (fast_mode) std::printf(" | fast %8.3f ms (%5.1f GB/s) | %.2fx per-group, %.2fx wide", ms[2], bytes / ms[2] / 1e6, ms[0] / ms[2], ms[1] / ms[2]);
                        std::printf("\n");
                    }
                    cudaEventDestroy(e0);
                    cudaEventDestroy(e1);
                }
                cudaFree(db);
                cudaFree(o0);
                cudaFree(o1);
            }
        }
    }
    select_kernels(-1, -1);
    if (fast_mode && fast_cases == 0) { std::printf("FAIL: no case took the fast kernels\n"); ++failures; }
    std::printf("%s: %d cases (%llu on the fast kernels), %s\n", tool, cases, (unsigned long long) fast_cases, failures ? "FAILED" : "OK (bitwise)");
    return failures ? 1 : 0;
}
