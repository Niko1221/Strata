// STRATA_EXPERT_I8E / STRATA_EXPERT_I8L: native_expert_i8 on the second / third expert kernels (src/kernels/cuda/i8_expert2.cuh, i8_expert3.cuh) against the same call on the current int8 kernels
// (i8_kernel / i8b_kernel, STRATA_EXPERT_I8E off), gfx1030 only.  Synthetic expert blobs of the production formats, the same activation image, the same group tables.
//
//     hip_expert_i8e_parity            (exit 0 all passed, 1 a failure, 2 a setup error, 77 no gfx1030 / nothing covered)
//
// Pairs: Qwen4 (n_embd 2048, n_ff 512) IQ4_XS / Q4_K, Q4_K / Q5_K, Q5_K / Q5_K, Q8_0 / Q8_0; Qwen3.8 Flash-Next (2560 x 640) IQ4_XS / IQ4_NL, IQ4_XS / Q5_1, Q8_0 / Q8_0
// (Q4_K down only in a build with STRATA_Q4_OPT; a pair the current kernels do not cover is skipped).  Plans: groups of 0..300 entries, zero-entry groups, a base
// offset, the engine's call (cap_groups = the groups, cap_entries = the entries: the 64-entry tile from 48 entries an expert on average) and a call with
// cap_groups = cap_entries (the 32-entry tile).  Per call:
//   * the output rows (scattered destinations; rows no entry maps to keep their 0xFF pattern) are bitwise the current kernels' (default tile and STRATA_I8_TM=2);
//   * the H blocks (the gate/up launch's q8_1 output in the scratch) are bitwise the current kernels';
//   * two runs over differently filled scratch give the same bits.
// The relative L2 against the reference is printed (0 when bitwise); the bound if the kernel ever stops being bitwise would be 1e-6 (float rounding of the same terms).
#include <hip/hip_runtime.h>

#include "strata/kernels/dense_i8.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

#define HCHECK(call) do { const hipError_t e_ = (call); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e_)); std::exit(2); } } while (0)

int g_fail = 0, g_run = 0;

const char* name_of(int t) {
    switch (t) {
        case 20: return "IQ4_NL"; case 23: return "IQ4_XS"; case 8: return "Q8_0"; case 12: return "Q4_K"; case 13: return "Q5_K"; case 7: return "Q5_1";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 8 || t == 7 ? 32 : 256; }

std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {   // (native_i8_parity's generator)
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
        std::memcpy(&w[o], &h, 2);
        if (t == 12 || t == 13 || t == 7) {
            const uint16_t h2 = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));
            std::memcpy(&w[o + 2], &h2, 2);
        }
    }
    return w;
}

template <typename T>
T* dalloc(size_t n) {
    void* p = nullptr;
    HCHECK(hipMalloc(&p, n * sizeof(T) + 256));
    HCHECK(hipMemset(p, 0, n * sizeof(T) + 256));
    HCHECK(hipDeviceSynchronize());
    return (T*) p;
}

struct Run {
    std::vector<float> out;
    std::vector<uint8_t> hq;
};

void check_pair(int gu, int dt, int64_t H, int64_t FF, hipStream_t s, std::mt19937& rng) {
    const k::NativeExpertLayout L = k::native_expert_layout(gu, dt, H, FF);
    if (!k::native_expert_i8_supported(L)) {
        std::printf("%-6s/%-6s %4lld x %4lld  skipped: not covered by the current int8 kernels in this build\n", name_of(gu), name_of(dt), (long long) H, (long long) FF);
        return;
    }
    if (!k::native_expert_i8e_takes(L)) {
        std::printf("%-6s/%-6s %4lld x %4lld  not taken by the second kernel (stays on i8_kernel)\n", name_of(gu), name_of(dt), (long long) H, (long long) FF);
        return;
    }
    ++g_run;
    const int T = 64, cap = 512, n_blobs = 6;
    const size_t slot = (L.bytes + 255) & ~(size_t) 255;
    uint8_t* blobs = dalloc<uint8_t>(slot * n_blobs);
    for (int b = 0; b < n_blobs; ++b) {
        auto blob = random_rows(gu, 2 * FF, H, rng);
        const auto down = random_rows(dt, H, FF, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
        HCHECK(hipMemcpy(blobs + slot * b, blob.data(), blob.size(), hipMemcpyHostToDevice));
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * H);
    for (auto& v : x) v = nd(rng);
    float* dx = dalloc<float>(x.size());
    HCHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    uint8_t* xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
    k::native_expert_i8_quantize(dx, T, H, xq, s);
    HCHECK(hipStreamSynchronize(s));
    const size_t scr_bytes = k::native_expert_i8_scratch_bytes(cap, cap, FF);
    const size_t hq_bytes = (size_t) cap * (size_t) (FF / 32) * 36;
    uint8_t* scr = dalloc<uint8_t>(scr_bytes);
    float* out = dalloc<float>((size_t) cap * H);
    unsigned long long* ptr = dalloc<unsigned long long>(cap);
    int32_t* start = dalloc<int32_t>(cap + 1);
    int32_t* ng_d = dalloc<int32_t>(1);
    int32_t* dst = dalloc<int32_t>(cap);
    int32_t* tok = dalloc<int32_t>(cap);
    const std::vector<std::vector<int>> plans = {
        {1, 0, 31, 32, 33}, {47, 48, 49, 0, 63, 64, 65}, {130, 5}, {200, 5, 63, 0, 33}, {300, 7}, {64, 64, 64, 64, 64}, {9, 3, 17, 1, 2, 30},
    };
    int calls = 0, bad = 0;
    double worst = 0;
    for (const int base : {0, 9}) {
        for (const auto& sizes : plans) {
            int total = 0;
            for (int m : sizes) total += m;
            if (base + total > cap) continue;
            std::vector<unsigned long long> p;
            std::vector<int32_t> st(1, base), ds(cap), tk(cap);
            for (const int m : sizes) {
                p.push_back((unsigned long long) (blobs + slot * (p.size() % n_blobs)));
                st.push_back(st.back() + m);
            }
            const int ng = (int) p.size();
            std::iota(ds.begin(), ds.end(), 0);
            std::shuffle(ds.begin(), ds.end(), rng);
            std::uniform_int_distribution<int> td(0, T - 1);
            for (auto& t : tk) t = td(rng);
            HCHECK(hipMemcpy(ptr, p.data(), p.size() * 8, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(start, st.data(), st.size() * 4, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(ng_d, &ng, 4, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(dst, ds.data(), ds.size() * 4, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(tok, tk.data(), tk.size() * 4, hipMemcpyHostToDevice));
            for (const bool engine_caps : {true, false}) {   // (groups, entries) as the engine passes them / cap_groups = cap_entries
                const int64_t cg = engine_caps ? std::max(ng, 1) : cap, ce = engine_caps ? std::max(base + total, 1) : cap;
                auto run = [&](int mode, int junk, const char* tm) {
                    if (tm) setenv("STRATA_I8_TM", tm, 1); else unsetenv("STRATA_I8_TM");
                    k::native_expert_i8e_set_mode(mode == 1 ? 1 : 0);
                    k::native_expert_i8l_set_mode(mode == 2 ? 1 : 0);
                    HCHECK(hipMemsetAsync(out, 0xFF, (size_t) cap * H * 4, s));
                    HCHECK(hipMemsetAsync(scr, junk, scr_bytes, s));
                    k::native_expert_i8(L, ptr, start, ng_d, dst, tok, cg, ce, xq, scr, out, s);
                    HCHECK(hipStreamSynchronize(s));
                    Run r;
                    r.out.resize((size_t) cap * H);
                    HCHECK(hipMemcpy(r.out.data(), out, r.out.size() * 4, hipMemcpyDeviceToHost));
                    r.hq.resize(hq_bytes);
                    HCHECK(hipMemcpy(r.hq.data(), scr, hq_bytes, hipMemcpyDeviceToHost));
                    return r;
                };
                const Run ref = run(0, 0x00, nullptr);
                const Run ref2 = run(0, 0x00, "2");
                const Run a = run(1, 0x00, nullptr);
                const Run b = run(1, 0x7F, nullptr);
                const Run l = run(2, 0x00, nullptr);    // STRATA_EXPERT_I8L
                const Run l2 = run(2, 0x7F, nullptr);
                ++calls;
                const std::string tag = std::string(name_of(gu)) + "/" + name_of(dt) + " base " + std::to_string(base) + " groups " + std::to_string(ng) +
                                        " entries " + std::to_string(total) + (engine_caps ? " (engine caps)" : " (cap_groups = cap)");
                bool fail = false;
                if (std::memcmp(a.out.data(), b.out.data(), a.out.size() * 4) != 0) { std::printf("  FAIL %s: two runs differ\n", tag.c_str()); fail = true; }
                if (std::memcmp(ref.out.data(), ref2.out.data(), ref.out.size() * 4) != 0) { std::printf("  FAIL %s: the reference's tiles disagree\n", tag.c_str()); fail = true; }
                if (std::memcmp(a.out.data(), ref.out.data(), a.out.size() * 4) != 0) { std::printf("  FAIL %s: the output rows are not bitwise the current kernels'\n", tag.c_str()); fail = true; }
                if (std::memcmp(l.out.data(), l2.out.data(), l.out.size() * 4) != 0) { std::printf("  FAIL %s: i8l: two runs differ\n", tag.c_str()); fail = true; }
                if (std::memcmp(l.out.data(), ref.out.data(), l.out.size() * 4) != 0) { std::printf("  FAIL %s: i8l: the output rows are not bitwise the current kernels'\n", tag.c_str()); fail = true; }
                // the H blocks of the active entries (the others are junk-filled scratch in both)
                const size_t hrow = (size_t) (FF / 32) * 36;
                if (std::memcmp(a.hq.data() + (size_t) base * hrow, ref.hq.data() + (size_t) base * hrow, (size_t) total * hrow) != 0) {
                    std::printf("  FAIL %s: the H blocks are not bitwise the current kernels'\n", tag.c_str());
                    fail = true;
                }
                if (std::memcmp(l.hq.data() + (size_t) base * hrow, ref.hq.data() + (size_t) base * hrow, (size_t) total * hrow) != 0) {
                    std::printf("  FAIL %s: i8l: the H blocks are not bitwise the current kernels'\n", tag.c_str());
                    fail = true;
                }
                double e2 = 0, r2 = 0;
                bool untouched = true, written = total == 0;
                std::vector<char> active(cap, 0);
                for (int e = base; e < base + total; ++e) active[(size_t) ds[(size_t) e]] = 1;
                for (int r = 0; r < cap; ++r)
                    for (int64_t c = 0; c < H; ++c) {
                        const size_t i = (size_t) r * H + c;
                        uint32_t u;
                        std::memcpy(&u, &a.out[i], 4);
                        if (!active[(size_t) r]) { untouched = untouched && u == 0xFFFFFFFFu; continue; }
                        written = written || u != 0xFFFFFFFFu;
                        const double d = (double) a.out[i] - (double) ref.out[i];
                        e2 += d * d;
                        r2 += (double) ref.out[i] * ref.out[i];
                    }
                if (!untouched) { std::printf("  FAIL %s: a row no entry maps to was written\n", tag.c_str()); fail = true; }
                if (!written) { std::printf("  FAIL %s: nothing was written\n", tag.c_str()); fail = true; }
                const double rel = r2 > 0 ? std::sqrt(e2 / r2) : 0;
                worst = std::max(worst, rel);
                bad += fail;
            }
        }
    }
    k::native_expert_i8e_set_mode(-1);
    k::native_expert_i8l_set_mode(-1);
    unsetenv("STRATA_I8_TM");
    std::printf("%-6s/%-6s %4lld x %4lld  %d calls: %s (i8e and i8l: output and H bitwise the current int8 kernels; i8e relative L2 %.1e)\n", name_of(gu), name_of(dt), (long long) H,
                (long long) FF, calls, bad ? "FAIL" : "ok", worst);
    g_fail += bad;
    hipFree(blobs); hipFree(dx); hipFree(xq); hipFree(scr); hipFree(out); hipFree(ptr); hipFree(start); hipFree(ng_d); hipFree(dst); hipFree(tok);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int n = 0;
    if (hipGetDeviceCount(&n) != hipSuccess || n == 0) { std::printf("no HIP device: skipped\n"); return 77; }
    if (!k::native_dense_i8_device_ok()) { std::printf("device 0 is not a gfx1030: skipped\n"); return 77; }
    hipStream_t s;
    HCHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    std::mt19937 rng(20261209);
    for (const auto& pr : std::vector<std::pair<int, int>>{{23, 12}, {12, 13}, {13, 13}, {8, 8}, {23, 13}, {12, 12}}) check_pair(pr.first, pr.second, 2048, 512, s, rng);
    for (const auto& pr : std::vector<std::pair<int, int>>{{23, 20}, {23, 7}, {8, 8}, {12, 7}}) check_pair(pr.first, pr.second, 2560, 640, s, rng);
    HCHECK(hipStreamDestroy(s));
    if (g_run == 0) { std::printf("hip_expert_i8e_parity: nothing covered\n"); return 77; }
    std::printf(g_fail ? "hip_expert_i8e_parity: %d calls FAILED\n" : "hip_expert_i8e_parity: all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
