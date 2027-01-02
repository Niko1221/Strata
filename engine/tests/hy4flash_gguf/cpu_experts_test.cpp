// CpuExperts and the native expert glue on Strata's own row kernels (no ggml).  Structure kept from the original test:
// SwiGLU clamp on both sides of each bound, SIMD vs scalar bitwise, reversed ranks, window vs singleton memcmp,
// duplicate rank / zero jobs / oversize rejection.  The oracle is float64, written from FORMAT-SPEC.md
// (own_rows_oracle.hpp), applied to the activation as quantised by the rule of own/act_format.hpp.
#include "strata/hy4flash_gguf/cpu_experts.hpp"
#include "strata/hy4flash_gguf/cpu/native_expert.hpp"

#include "own_rows_oracle.hpp"

#include "own/swiglu_math.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace c = strata::hy4_flash::cpu;
using strata::hy4_flash::CpuExperts;

static int g_fail = 0, g_cases = 0;
static void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) ++g_fail;
}

// h = silu(min(g, c)) * clamp(u, -c, c); c == 0: unclamped (the model's definition)
static double swiglu_d(double g, double u, double clamp) {
    if (clamp > 0) {
        g = std::fmin(g, clamp);
        u = std::fmax(-clamp, std::fmin(u, clamp));
    }
    return g / (1.0 + std::exp(-g)) * u;
}
static float swiglu_f(float g, float u, float clamp) {   // the production formula, to compare tiers bit for bit
    if (clamp > 0.f) {
        g = std::fmin(g, clamp);
        u = std::fmax(-clamp, std::fmin(u, clamp));
    }
    // the production silu: the exponential shared with the GPU decode kernels (own/swiglu_math.hpp)
    const float s = strata::hy4_flash::own::own_silu(g);
    volatile float h = s * u;
    return h;
}

// Compare the production SwiGLU row kernel to the formula on both sides of each bound.  Q8_0 planes, width 64 (two
// blocks); the activation is x[0] = 1 (so its integer is 127 and its scale 1/127) and each weight row has one non-zero
// integer, so the gate and up dots are the chosen values.
static bool swiglu_rows_match() {
    constexpr int width = 64, rows = 32;
    c::NativeFmt fmt{};
    std::string err;
    if (!c::native_fmt(8, 8, width, rows, fmt, err)) {
        std::puts(err.c_str());
        return false;
    }
    std::vector<std::uint8_t> weights(fmt.bytes, 0), act(fmt.act_bytes);
    constexpr float dots[] = {-32.f, -10.f, 4.f, 10.f, 32.f};
    auto put_row = [&](std::uint8_t* row, int value) {
        for (int b = 0; b < width / 32; ++b) {   // d = 1.0 (0x3C00), one integer in the first block
            std::uint8_t* p = row + b * 34;
            p[0] = 0x00;
            p[1] = 0x3C;
            std::memset(p + 2, 0, 32);
        }
        row[2] = static_cast<std::uint8_t>(static_cast<std::int8_t>(value));
    };
    for (int r = 0; r < rows; ++r) {
        put_row(weights.data() + r * fmt.gu_row, static_cast<int>(dots[r % 5]));
        put_row(weights.data() + fmt.up_off + r * fmt.gu_row, static_cast<int>(dots[(r / 5) % 5]));
    }
    std::array<float, width> x{};
    x[0] = 1.f;
    c::native_quant_act(fmt, x.data(), act.data());
    const void* input[] = {act.data()};
    std::array<float, rows> out{};
    float* output[] = {out.data()};
    for (float limit : {0.f, 10.f}) {
        fmt.swiglu_clamp = limit;
        c::native_gu_rows(fmt, weights.data(), input, 1, output, 0, rows);
        for (int r = 0; r < rows; ++r) {
            const double expected = swiglu_d(dots[r % 5], dots[(r / 5) % 5], limit);
            if (!(std::fabs(out[r] - expected) <= 1e-5 * std::fabs(expected) + 1e-12)) {
                std::fprintf(stderr, "SwiGLU row %d limit %g: got %g, expected %g\n", r, limit, out[r], expected);
                return false;
            }
        }
    }
    return true;
}

// a random expert plane row: random bytes, moderate half scales (weights of order 0.1)
static void fill_row(std::uint8_t* row, int type, std::int64_t k, Rng& r) {
    const std::size_t bb = rows::block_bytes(type), nb = static_cast<std::size_t>(k / rows::block_elems(type));
    for (std::size_t b = 0; b < nb; ++b) {
        std::uint8_t* p = row + b * bb;
        for (std::size_t i = 0; i < bb; ++i) p[i] = static_cast<std::uint8_t>(r.next());
        auto put = [&](std::size_t at) {
            const std::uint16_t h = static_cast<std::uint16_t>(0x0900 + r.next() % 0x0300);
            p[at] = h & 255;
            p[at + 1] = h >> 8;
        };
        if (type == rows::kTypeQ8_0) put(0);
        else if (type == rows::kTypeQ4_K) { put(0); put(2); }
        else put(208);
    }
}

int main() {
    // The rejection check below requires the opt-in guard, cached on the first compute call.
#ifdef _WIN32
    check(_putenv_s("STRATA_HY4_FLASH_CPU_CHECK_FINITE", "1") == 0, "enable finite checks");
#else
    check(setenv("STRATA_HY4_FLASH_CPU_CHECK_FINITE", "1", 1) == 0, "enable finite checks");
#endif
    check(swiglu_rows_match(), "Q8_0 SwiGLU rows match the formula (clamp 0 and 10, both sides of each bound)");
    CpuExperts pool(4);
    std::string err;
    std::printf("CPU_ROW_TIER=%s\n", rows::best().name);
    const int dim = 1536, ff = 1536;
    std::vector<float> x(dim);
    for (int i = 0; i < dim; ++i) x[i] = std::sin(i * .051f) * 1.7f;
    const int pairs[][2] = {{12, 14}, {12, 12}, {14, 14}, {14, 12}, {8, 8}, {12, 8}};
    int combo = 0;
    for (const auto& pr : pairs) {
        const int gt = pr[0], dt = pr[1];
        for (bool compat : {false, true}) {
            if (compat && combo != 0) continue;   // the flag is accepted and has no effect: one combination covers it
            for (float clamp : {0.f, 10.f}) {
                c::NativeFmt f{};
                if (!CpuExperts::make_format(gt, dt, dim, ff, clamp, f, err, compat)) { std::puts(err.c_str()); return 2; }
                std::vector<std::uint8_t> blob(f.bytes), reverse(f.bytes);
                Rng rng{42u + static_cast<std::uint32_t>(gt * 31 + dt)};
                for (int r = 0; r < ff; ++r) fill_row(blob.data() + r * f.gu_row, gt, dim, rng);
                for (int r = 0; r < ff; ++r) fill_row(blob.data() + f.up_off + r * f.gu_row, gt, dim, rng);
                for (int r = 0; r < dim; ++r) fill_row(blob.data() + f.down_off + r * f.d_row, dt, ff, rng);
                // Explicit planes deliberately reverse address ordering: down < up < gate.
                const size_t down_bytes = f.d_row * dim, gu_bytes = f.gu_row * ff;
                std::memcpy(reverse.data(), blob.data() + f.down_off, down_bytes);
                std::memcpy(reverse.data() + down_bytes, blob.data() + f.up_off, gu_bytes);
                std::memcpy(reverse.data() + down_bytes + gu_bytes, blob.data(), gu_bytes);
                std::array<const std::uint8_t*, 16> g{}, u{}, d{};
                int ranks[3] = {15, 2, 7};
                for (int e = 0; e < 3; ++e) {
                    g[e] = reverse.data() + down_bytes + gu_bytes;
                    u[e] = reverse.data() + down_bytes;
                    d[e] = reverse.data();
                }
                std::vector<float> out(16 * dim, 12345.f), want(dim), hidden(ff), g_s(ff), u_s(ff), hidden_ref(ff);
                std::vector<std::uint8_t> act(c::kNativeActBytes), hq(c::kNativeHBytesMax);
                c::native_quant_act(f, x.data(), act.data());

                // the activation equals the reference quantiser's, bit for bit
                {
                    std::vector<own::ActBlock> ref(dim / 32);
                    for (int b = 0; b < dim / 32; ++b) own::quantize_act_block(x.data() + 32 * b, &ref[b]);
                    check(std::memcmp(ref.data(), act.data(), ref.size() * sizeof(own::ActBlock)) == 0,
                          "native_quant_act equals the rule-E reference quantiser bit for bit");
                }
                const void* ap[] = {act.data()};
                float* hp[] = {hidden.data()};
                c::native_gu_rows_invariant(f, blob.data(), ap, 1, hp, 0, ff);

                // stage 1 against float64: gate and up dots, then the SwiGLU
                {
                    bool ok = true;
                    const auto* a = reinterpret_cast<const own::ActBlock*>(act.data());
                    double worst = 0;
                    for (int r = 0; r < ff; r += 7) {
                        double mg = 0, mu = 0;
                        const double gd = oracle_dot(gt, blob.data() + r * f.gu_row, dim, a, &mg);
                        const double ud = oracle_dot(gt, blob.data() + f.up_off + r * f.gu_row, dim, a, &mu);
                        const double h = swiglu_d(gd, ud, clamp);
                        const double gc = clamp > 0 ? std::fmin(gd, clamp) : gd, uc = clamp > 0 ? std::fmax(-clamp, std::fmin(ud, clamp)) : ud;
                        // error of h from the errors (1e-5 * magnitude) of the two dots; silu' <= 1.1
                        const double bound = 1e-5 * (1.1 * mg * std::fabs(uc) + std::fabs(gc / (1.0 + std::exp(-gc))) * mu) + 1e-30;
                        const double e = std::fabs(static_cast<double>(hidden[r]) - h);
                        worst = std::fmax(worst, e / bound);
                        ok &= e <= bound;
                    }
                    char msg[120];
                    std::snprintf(msg, sizeof msg, "Q%d/Q%d clamp%.0f gate/up/SwiGLU within the float64 bound (worst %.3g of the bound)", gt, dt, clamp, worst);
                    check(ok, msg);
                }
                // SIMD vs scalar: the scalar tier's dots with the same SwiGLU, bit for bit
                {
                    const rows::Kernels& S = rows::scalar_kernels();
                    std::vector<own::ActBlock> sact(dim / 32);
                    S.quant(x.data(), dim, sact.data());
                    const void* sp[] = {sact.data()};
                    float* gp[] = {g_s.data()};
                    float* up2[] = {u_s.data()};
                    S.for_type(gt)(blob.data(), f.gu_row, dim, sp, 1, 0, ff, gp);
                    S.for_type(gt)(blob.data() + f.up_off, f.gu_row, dim, sp, 1, 0, ff, up2);
                    for (int r = 0; r < ff; ++r) hidden_ref[r] = swiglu_f(g_s[r], u_s[r], clamp);
                    check(std::memcmp(hidden_ref.data(), hidden.data(), ff * 4) == 0,
                          "runtime SIMD tier equals the scalar tier bitwise (gate/up/SwiGLU of one expert)");
                }
                c::native_quant_h(f, hidden.data(), hq.data());
                const void* qp[] = {hq.data()};
                float* op[] = {want.data()};
                c::native_down_rows_invariant(f, blob.data(), qp, 1, op, 0, dim);
                // stage 2 against float64: the down rows over the quantised intermediate
                {
                    bool ok = true;
                    const auto* a = reinterpret_cast<const own::ActBlock*>(hq.data());
                    double worst = 0;
                    for (int r = 0; r < dim; r += 5) {
                        double mag = 0;
                        const double o = oracle_dot(dt, blob.data() + f.down_off + r * f.d_row, ff, a, &mag);
                        const double e = std::fabs(static_cast<double>(want[r]) - o);
                        worst = std::fmax(worst, e / (1e-5 * (mag + 1e-30)));
                        ok &= e <= 1e-5 * (mag + 1e-30);
                    }
                    char msg[120];
                    std::snprintf(msg, sizeof msg, "Q%d/Q%d down rows within the float64 bound (worst %.3g of the bound)", gt, dt, worst);
                    check(ok, msg);
                }
                bool ok = pool.compute(f, g.data(), u.data(), d.data(), ranks, 3, x.data(), out.data(), err);
                for (int r = 0; r < 16; ++r) {
                    const bool selected = r == 15 || r == 2 || r == 7;
                    if (selected) ok &= std::memcmp(out.data() + r * dim, want.data(), dim * 4) == 0;
                    else for (int i = 0; i < dim; ++i) ok &= out[r * dim + i] == 12345.f;
                }
                if (clamp > 0.f) {
                    bool bounded = true;
                    for (float h : hidden) bounded &= std::fabs(h) <= 100.f;
                    check(bounded, "clamped hidden values stay within bound");
                }
                // Full16 reuses the same planes without copying weights; every rank must be overwritten.
                for (int e = 0; e < 16; ++e) {
                    g[e] = reverse.data() + down_bytes + gu_bytes;
                    u[e] = reverse.data() + down_bytes;
                    d[e] = reverse.data();
                }
                int allr[16];
                for (int e = 0; e < 16; ++e) allr[e] = 15 - e;
                std::vector<float> full(16 * dim, -999.f);
                bool fullok = pool.compute(f, g.data(), u.data(), d.data(), allr, 16, x.data(), full.data(), err);
                for (int r = 0; r < 16; ++r) fullok &= std::memcmp(full.data() + r * dim, want.data(), dim * 4) == 0;
                check(fullok, "all16 reversed ranks match the single-expert composition");
                char msg[100];
                std::snprintf(msg, sizeof(msg), "Q%d/Q%d clamp%.0f compat%d reverse planes CPU bitwise", gt, dt, clamp, int(compat));
                check(ok, msg);
                ++g_cases;
                // The four positions for three drafts have different activations and route the
                // same expert at different ranks. Unselected parts must survive the scatter.
                constexpr int nt = 4;
                std::vector<float> input(nt * dim), reference(nt * 16 * dim, 12345.f), window = reference;
                CpuExperts::WindowJob window_jobs[2]{};
                // Give the second expert distinct weights so exchanging experts fails the oracle too.
                std::swap(g[1], u[1]);
                for (int j = 0; j < 2; ++j) {
                    window_jobs[j].plane[0] = g[j];
                    window_jobs[j].plane[1] = u[j];
                    window_jobs[j].plane[2] = d[j];
                }
                bool window_ok = true;
                for (int t = 0; t < nt; ++t) {
                    for (int i = 0; i < dim; ++i) input[t * dim + i] = x[i] + float(t) * 0.1f;
                    int row_ranks[2] = {2 + t, 15 - t};
                    int count = (t == 1 ? 1 : 2);
                    for (int j = 0; j < count; ++j) window_jobs[j].entries[window_jobs[j].count++] = t * 16 + row_ranks[j];
                    window_ok &= pool.compute(f, g.data(), u.data(), d.data(), row_ranks, count, input.data() + t * dim,
                                              reference.data() + t * 16 * dim, err);
                }
                window_ok &= pool.compute_window(f, window_jobs, 2, nt, input.data(), window.data(), err);
                check(window_ok && std::memcmp(window.data(), reference.data(), window.size() * sizeof(float)) == 0,
                      "four-row CPU window matches four independent rows, including untouched ranks");
                if (g_cases == 1) {
                    auto rotated = f;
                    rotated.had_gu = true;
                    check(!pool.compute_window(rotated, window_jobs, 2, nt, input.data(), window.data(), err),
                          "unsupported window layout rejected");
                }
                auto saved = out;
                int dup[2] = {2, 2};
                check(!pool.compute(f, g.data(), u.data(), d.data(), dup, 2, x.data(), out.data(), err) && out == saved,
                      "duplicate rank rejected before write");
                check(pool.compute(f, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, err), "zero jobs is a no-op");
            }
        }
        ++combo;
    }
    c::NativeFmt bad{};
    check(!CpuExperts::make_format(12, 14, 1536, 1792, 10, bad, err) && !err.empty(), "oversized native FF rejected with a message");
    check(!CpuExperts::make_format(12, 14, 1536, 1536, std::numeric_limits<float>::quiet_NaN(), bad, err), "NaN clamp rejected");
    check(!CpuExperts::make_format(99, 14, 1536, 1536, 10, bad, err), "unknown plane type rejected");
    check(CpuExperts::make_format(13, 14, 1536, 1536, 10, bad, err), "Q5_K plane accepted");
    {
        std::vector<float> bad_input(dim, 1.f);
        bad_input[5] = std::numeric_limits<float>::infinity();
        c::NativeFmt f{};
        CpuExperts::make_format(12, 14, dim, ff, 10, f, err);
        std::vector<std::uint8_t> w(f.bytes, 0);
        const std::uint8_t* gp[1] = {w.data()};
        int rk[1] = {0};
        std::vector<float> o(16 * dim);
        check(!pool.compute(f, gp, gp, gp, rk, 1, bad_input.data(), o.data(), err) &&
              err.find("non-finite input") != std::string::npos, "non-finite input rejected");
    }
    // Plan 3 R6 + J7: verify merged single-batch native pool dispatch is 0-ULP bit-exact vs
    // scalar single-expert composition across IQ2_S/IQ3_S, IQ4_XS/Q5_K, IQ2_XXS/IQ2_XS, IQ3_XXS/IQ3_S.
    {
        const int iq_pairs[][2] = {{22, 21}, {23, 13}, {16, 17}, {18, 21}};
        auto fill_iq_row = [](std::uint8_t* row, int type, std::int64_t k, Rng& r) {
            const std::size_t bb = rows::block_bytes(type), nb = static_cast<std::size_t>(k / rows::block_elems(type));
            for (std::size_t b = 0; b < nb; ++b) {
                std::uint8_t* p = row + b * bb;
                for (std::size_t i = 0; i < bb; ++i) p[i] = static_cast<std::uint8_t>(r.next());
                auto put = [&](std::size_t at) {
                    const std::uint16_t h = static_cast<std::uint16_t>(0x0900 + r.next() % 0x0300);
                    p[at] = h & 255;
                    p[at + 1] = h >> 8;
                };
                if (type == rows::kTypeQ5_K) { put(0); put(2); }
                else put(0);
            }
        };
        for (const auto& pr : iq_pairs) {
            c::NativeFmt f{};
            check(CpuExperts::make_format(pr[0], pr[1], dim, ff, 10.f, f, err, true), "R6/J7 make_format IQ");
            std::vector<std::uint8_t> blob(f.bytes);
            Rng rng{100u + static_cast<std::uint32_t>(pr[0] * 17 + pr[1])};
            for (int r = 0; r < ff; ++r) fill_iq_row(blob.data() + r * f.gu_row, pr[0], dim, rng);
            for (int r = 0; r < ff; ++r) fill_iq_row(blob.data() + f.up_off + r * f.gu_row, pr[0], dim, rng);
            for (int r = 0; r < dim; ++r) fill_iq_row(blob.data() + f.down_off + r * f.d_row, pr[1], ff, rng);

            // Scalar reference
            const rows::Kernels& S = rows::scalar_kernels();
            std::vector<own::ActBlock> sact(dim / 32), shact(ff / 32);
            S.quant(x.data(), dim, sact.data());
            std::vector<float> gs(ff), us(ff), hs(ff), want(dim);
            const void* ap1[] = {sact.data()};
            float* gp1[] = {gs.data()};
            float* up1[] = {us.data()};
            S.for_type(pr[0])(blob.data(), f.gu_row, dim, ap1, 1, 0, ff, gp1);
            S.for_type(pr[0])(blob.data() + f.up_off, f.gu_row, dim, ap1, 1, 0, ff, up1);
            for (int r = 0; r < ff; ++r) hs[r] = swiglu_f(gs[r], us[r], 10.f);
            S.quant(hs.data(), ff, shact.data());
            const void* hp1[] = {shact.data()};
            float* dp1[] = {want.data()};
            S.for_type(pr[1])(blob.data() + f.down_off, f.d_row, ff, hp1, 1, 0, dim, dp1);

            // Multi-expert pool compute (exercises R6 single-batch merged dispatch + 6x GU splitting + J7 SIMD)
            const std::uint8_t* gp[8]; const std::uint8_t* up[8]; const std::uint8_t* dp[8];
            int rk[8] = {0, 3, 5, 7, 9, 11, 13, 15};
            for (int i = 0; i < 8; ++i) {
                gp[i] = blob.data();
                up[i] = blob.data() + f.up_off;
                dp[i] = blob.data() + f.down_off;
            }
            std::vector<float> out(16 * dim, -77.f);
            bool ok = pool.compute(f, gp, up, dp, rk, 8, x.data(), out.data(), err);
            for (int i = 0; i < 8; ++i)
                ok &= std::memcmp(out.data() + rk[i] * dim, want.data(), dim * sizeof(float)) == 0;
            char msg[128];
            std::snprintf(msg, sizeof msg, "R6+J7 merged pool IQ(%d/%d) 8-expert 0-ULP bit-exact vs scalar", pr[0], pr[1]);
            check(ok, msg);
        }
    }
    std::printf("SUMMARY cases=%d fail=%d own_rows_float64_oracle\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
