// tests/cuda/q36_fa_hip_test.cu - the q36 flash-attention prompt kernel (src/qwen35/q36_fa_hip.cuh) against a
// double-precision reference on the same FP16 inputs (HIP, gfx12; exit 77 on any other card).
// ctest: hip_q36_fa (STRATA_Q36_FA=1 set by the test). By hand: STRATA_Q36_FA=1 ./q36_fa_hip_test [bench]
// Shapes: the Qwen3.6-35B-A3B geometry (H 16, HKV 2, HD 256), prompt rows T and earlier cells p0 that are and are not
// multiples of the block (8 rows) and the slice (32 cells), so the tails and the causal edge are covered.
// bench: the kernel's time for one 2048-row chunk at several earlier prefixes.
#include "q36_fa_hip.cuh"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <algorithm>
#include <vector>
#include <cstdlib>

// a failed HIP call ends the test (exit 1), never a silent pass
#define CK(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

static bool run_case(int T, int p0, unsigned seed, float qk_scale = 0.35f) {
    const int H = 16, HKV = 2, HD = 256, G = H / HKV, P = p0 + T;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__half> q((size_t) T * H * HD), k((size_t) HKV * P * HD), v((size_t) HKV * P * HD);
    // queries and keys scaled like real ones after the norms (scores of a few units), values O(1)
    for (auto& x : q) x = __float2half(nd(rng) * qk_scale);
    for (auto& x : k) x = __float2half(nd(rng) * qk_scale);
    for (auto& x : v) x = __float2half(nd(rng));
    __half *dq, *dk, *dv;
    float* dO;
    CK(hipMalloc(&dq, q.size() * 2)); CK(hipMalloc(&dk, k.size() * 2)); CK(hipMalloc(&dv, v.size() * 2));
    CK(hipMalloc(&dO, (size_t) T * H * HD * 4));
    CK(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemset(dO, 0xff, (size_t) T * H * HD * 4));   // NaN: a row the kernel forgets shows up
    const bool launched = q36fa_hip::q36_fa_hip_launch(nullptr, dq, dk, dv, dO, T, P, p0, H, HKV, HD, 1.0f / std::sqrt((float) HD));
    const hipError_t e = hipDeviceSynchronize();
    std::vector<float> o((size_t) T * H * HD);
    CK(hipMemcpy(o.data(), dO, o.size() * 4, hipMemcpyDeviceToHost));
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(dO));
    if (!launched || e != hipSuccess) {
        std::printf("T %5d p0 %5d: launched %d, error %s\n", T, p0, (int) launched, hipGetErrorString(e));
        return false;
    }
    // reference in double from the same FP16 inputs
    double worst = 0.0, worst_rel = 0.0;
    bool finite = true;
    std::vector<double> s(P);
    const double scale = 1.0 / std::sqrt((double) HD);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            const int kvh = h / G, vis = p0 + t + 1;
            double mx = -1e300;
            for (int c = 0; c < vis; ++c) {
                double d = 0.0;
                for (int i = 0; i < HD; ++i)
                    d += (double) __half2float(q[((size_t) t * H + h) * HD + i]) * __half2float(k[((size_t) kvh * P + c) * HD + i]);
                s[c] = d * scale;
                mx = std::max(mx, s[c]);
            }
            double sum = 0.0;
            for (int c = 0; c < vis; ++c) { s[c] = std::exp(s[c] - mx); sum += s[c]; }
            double ref_max = 0.0, diff_max = 0.0;
            for (int i = 0; i < HD; ++i) {
                double r = 0.0;
                for (int c = 0; c < vis; ++c) r += s[c] * __half2float(v[((size_t) kvh * P + c) * HD + i]);
                r /= sum;
                const float got = o[((size_t) t * H + h) * HD + i];
                if (!std::isfinite(got)) finite = false;
                diff_max = std::max(diff_max, std::fabs(got - r));
                ref_max = std::max(ref_max, std::fabs(r));
            }
            worst = std::max(worst, diff_max);
            worst_rel = std::max(worst_rel, diff_max / (ref_max + 1e-12));
        }
    // FP16 probabilities (as the hipBLAS branch) bound the error at about 1e-3 of the output's size
    const bool ok = finite && worst_rel < 5e-3;
    std::printf("T %5d p0 %5d: max_abs %.3e, max rel %.3e%s -> %s\n", T, p0, worst, worst_rel, finite ? "" : " (NOT FINITE)",
                ok ? "ok" : "FAIL");
    return ok;
}

// bench: the kernel's time for one 2048-row chunk at a given earlier prefix, random inputs (all-zero inputs always
// skip the accumulator rescale and read faster); warmed up for ~1 s first (a cold GPU reads up to 2x slower)
static void bench(int T, int p0) {
    const int H = 16, HKV = 2, HD = 256, P = p0 + T;
    __half *dq, *dk, *dv;
    float* dO;
    CK(hipMalloc(&dq, (size_t) T * H * HD * 2)); CK(hipMalloc(&dk, (size_t) HKV * P * HD * 2)); CK(hipMalloc(&dv, (size_t) HKV * P * HD * 2));
    CK(hipMalloc(&dO, (size_t) T * H * HD * 4));
    {
        std::mt19937 rng(99);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        auto fill = [&](__half* d, size_t n, float sd) {
            std::vector<__half> h(n);
            for (auto& x : h) x = __float2half(nd(rng) * sd);
            CK(hipMemcpy(d, h.data(), n * 2, hipMemcpyHostToDevice));
        };
        fill(dq, (size_t) T * H * HD, 0.35f); fill(dk, (size_t) HKV * P * HD, 0.35f); fill(dv, (size_t) HKV * P * HD, 1.0f);
    }
    hipEvent_t a, b;
    CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    {
        CK(hipEventRecord(a));
        float warm = 0.f;
        for (int i = 0; i < 2000 && warm < 1000.f; ++i) {   // ~1 s of work: the clocks settle
            q36fa_hip::q36_fa_hip_launch(nullptr, dq, dk, dv, dO, T, P, p0, H, HKV, HD, 0.0625f);
            CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); CK(hipEventElapsedTime(&warm, a, b));
        }
    }
    float ms = 1e30f;
    for (int rep = 0; rep < 4; ++rep) {
        CK(hipEventRecord(a));
        for (int i = 0; i < 5; ++i) q36fa_hip::q36_fa_hip_launch(nullptr, dq, dk, dv, dO, T, P, p0, H, HKV, HD, 0.0625f);
        CK(hipEventRecord(b));
        CK(hipEventSynchronize(b));
        float t = 0.f;
        CK(hipEventElapsedTime(&t, a, b));
        if (rep > 0) ms = std::min(ms, t);   // rep 0 warms the clocks up
    }
    const double flop = 4.0 * T * H * HD * (p0 + T / 2.0);
    std::printf("bench T %d p0 %d: %.2f ms per call, %.1f TFLOP/s\n", T, p0, ms / 5, flop / (ms / 5 * 1e-3) / 1e12);
    CK(hipFree(dq)); CK(hipFree(dk)); CK(hipFree(dv)); CK(hipFree(dO));
}

int main(int argc, char** argv) {
    if (!q36fa_hip::q36_fa_hip_enabled()) {
        std::printf("skipped: set STRATA_Q36_FA=1 on a gfx12 card\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "bench") {
        for (int p0 : {0, 2048, 6144, 14336, 30720, 47952, 97752}) bench(2048, p0);
        return 0;
    }
    const int cases[][2] = {{9, 0}, {16, 0}, {37, 0}, {64, 5}, {33, 31}, {40, 32}, {100, 1000}, {257, 700}, {512, 1543}};
    bool all = true;
    unsigned seed = 1;
    for (const auto& c : cases) all = run_case(c[0], c[1], seed++) && all;
    // peaked scores (q.k of tens of units: the softmax is close to one-hot, the online rescaling matters most), and a
    // few rows after a ~98K-cell prefix (the long-context end of a real prompt)
    all = run_case(64, 5000, seed++, 1.5f) && all;
    all = run_case(8, 98000, seed++) && all;
    std::printf(all ? "all cases ok\n" : "SOME CASES FAILED\n");
    return all ? 0 : 1;
}
