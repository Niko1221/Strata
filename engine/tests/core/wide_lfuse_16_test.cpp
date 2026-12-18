// tests/core/wide_lfuse_16_test.cpp - standalone CPU unit & 0-ULP oracle tests for STRATA_WIDE_LFUSE_16=1.
#include "strata/core/wide_lfuse_16.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, line, expr);
        ++g_fails;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

inline uint32_t f2u(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline float u2f(uint32_t u) {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float f32_from_bf16(uint16_t b) {
    return u2f(static_cast<uint32_t>(b) << 16);
}

// Exact bit-for-bit simulation of mmvf_warp_sum (butterfly xor reduction: 16, 8, 4, 2, 1).
void warp_sum_32(float v[32]) {
    for (int offset : {16, 8, 4, 2, 1}) {
        float next[32];
        for (int lane = 0; lane < 32; ++lane) {
            next[lane] = v[lane] + v[lane ^ offset];
        }
        std::memcpy(v, next, sizeof(next));
    }
}

// Exact CPU model of bf16_f32_mmvf_multi_kernel<256, NT, true> (reference stock T=9..16 kernel).
void ref_mmvf_multi_256(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                        int n_in, int n_out, int n_tok) {
    constexpr int BS = 256;
    constexpr int NW = BS / 32;
    for (int o = 0; o < n_out; ++o) {
        const uint16_t* row = w + static_cast<size_t>(o) * static_cast<size_t>(n_in);
        std::vector<float> partials(static_cast<size_t>(n_tok) * 32, 0.0f);
        for (int warp = 0; warp < NW; ++warp) {
            std::vector<float> wvals(static_cast<size_t>(n_tok) * 32, 0.0f);
            for (int lane = 0; lane < 32; ++lane) {
                const int t = warp * 32 + lane;
                for (int pair = t; pair < n_in / 2; pair += BS) {
                    const float w0 = f32_from_bf16(row[2 * pair]);
                    const float w1 = f32_from_bf16(row[2 * pair + 1]);
                    for (int k = 0; k < n_tok; ++k) {
                        const float* xp = x + static_cast<size_t>(k) * static_cast<size_t>(ldx) + 2 * pair;
                        float& acc = wvals[static_cast<size_t>(k) * 32 + static_cast<size_t>(lane)];
                        acc = std::fmaf(w0, xp[0], acc);
                        acc = std::fmaf(w1, xp[1], acc);
                    }
                }
            }
            for (int k = 0; k < n_tok; ++k) {
                float buf[32];
                std::memcpy(buf, &wvals[static_cast<size_t>(k) * 32], sizeof(buf));
                warp_sum_32(buf);
                partials[static_cast<size_t>(k) * 32 + static_cast<size_t>(warp)] = buf[0];
            }
        }
        for (int k = 0; k < n_tok; ++k) {
            float buf[32];
            std::memcpy(buf, &partials[static_cast<size_t>(k) * 32], sizeof(buf));
            warp_sum_32(buf);
            y[static_cast<size_t>(k) * static_cast<size_t>(ldy) + static_cast<size_t>(o)] = buf[0];
        }
    }
}

// Exact CPU model of bf16_f32_mmvf_multi_aux_wide_cta_kernel<256, 8> (2D grid: (n_out+1, ceil(n_tok/8))).
void wide_mmvf_aux_256_tile8(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                             const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                             int n_in, int n_out, int n_tok) {
    constexpr int BS = 256;
    constexpr int NW = BS / 32;
    const int n_tiles = strata::core::wide_lfuse_16_token_tiles(n_tok);
    for (int ty = 0; ty < n_tiles; ++ty) {
        const int t0 = ty * 8;
        const int nt = strata::core::wide_lfuse_16_tile_count(n_tok, ty);
        for (int bx = 0; bx < n_out + 1; ++bx) {
            const bool is_aux = bx >= n_out;
            const uint16_t* row = is_aux ? w_aux : (w + static_cast<size_t>(bx) * static_cast<size_t>(n_in));
            float partials[8][NW];
            std::memset(partials, 0, sizeof(partials));
            for (int warp = 0; warp < NW; ++warp) {
                float wvals[8][32];
                std::memset(wvals, 0, sizeof(wvals));
                for (int lane = 0; lane < 32; ++lane) {
                    const int t = warp * 32 + lane;
                    for (int pair = t; pair < n_in / 2; pair += BS) {
                        const float w0 = f32_from_bf16(row[2 * pair]);
                        const float w1 = f32_from_bf16(row[2 * pair + 1]);
                        for (int k = 0; k < nt; ++k) {
                            const float* xp = x + static_cast<size_t>(t0 + k) * static_cast<size_t>(ldx) + 2 * pair;
                            wvals[k][lane] = std::fmaf(w0, xp[0], wvals[k][lane]);
                            wvals[k][lane] = std::fmaf(w1, xp[1], wvals[k][lane]);
                        }
                    }
                }
                for (int k = 0; k < nt; ++k) {
                    warp_sum_32(wvals[k]);
                    partials[k][warp] = wvals[k][0];
                }
            }
            for (int k = 0; k < nt; ++k) {
                float buf[32];
                for (int lane = 0; lane < 32; ++lane) buf[lane] = lane < NW ? partials[k][lane] : 0.0f;
                warp_sum_32(buf);
                if (is_aux) y_aux[static_cast<size_t>(t0 + k) * static_cast<size_t>(ldy_aux)] = buf[0];
                else y[static_cast<size_t>(t0 + k) * static_cast<size_t>(ldy) + static_cast<size_t>(bx)] = buf[0];
            }
        }
    }
}

void test_parser_and_bounds() {
    using namespace strata::core;
    // Strict parser: ONLY exact "1" enables
    CHECK(!wide_lfuse_16_parse(nullptr));
    CHECK(!wide_lfuse_16_parse(""));
    CHECK(!wide_lfuse_16_parse("0"));
    CHECK(!wide_lfuse_16_parse("2"));
    CHECK(!wide_lfuse_16_parse("-1"));
    CHECK(!wide_lfuse_16_parse("01"));
    CHECK(!wide_lfuse_16_parse("10"));
    CHECK(!wide_lfuse_16_parse("1 "));
    CHECK(!wide_lfuse_16_parse(" 1"));
    CHECK(!wide_lfuse_16_parse("true"));
    CHECK(wide_lfuse_16_parse("1"));

    // Default-OFF preserves exact 8-token stock cap even on wide builds
    CHECK(wide_lfuse_16_max_n(8, false) == 8);
    CHECK(wide_lfuse_16_max_n(16, false) == 8);
    CHECK(wide_lfuse_16_max_n(32, false) == 8);

    // Enabled lifts cap to min(verify_max_t, 16) (floor 8, strict ceiling 16 so T>=24 sh_w64_tc stays untouched)
    CHECK(wide_lfuse_16_max_n(8, true) == 8);
    CHECK(wide_lfuse_16_max_n(16, true) == 16);
    CHECK(wide_lfuse_16_max_n(32, true) == 16);
    CHECK(wide_lfuse_16_max_n(64, true) == 16);

    // sh_w64_tc 0-ULP conflict guard: yield whenever T > 8 and sh_w64_tc activates for n
    CHECK(!wide_lfuse_16_blocked_by_sh_w64_tc(8, 0));
    CHECK(!wide_lfuse_16_blocked_by_sh_w64_tc(16, 0));
    CHECK(!wide_lfuse_16_blocked_by_sh_w64_tc(16, 24));   // default sm_120 mode 1 (min_tok=24): T=9..16 allowed
    CHECK(wide_lfuse_16_blocked_by_sh_w64_tc(24, 24));    // T>=24 blocked
    CHECK(!wide_lfuse_16_blocked_by_sh_w64_tc(8, 9));     // T<=8 stays on stock path
    CHECK(wide_lfuse_16_blocked_by_sh_w64_tc(9, 9));      // STRATA_SH_W64_TC=2 (min_tok=9): T=9..16 blocked!
    CHECK(wide_lfuse_16_blocked_by_sh_w64_tc(16, 9));

    // Token tile geometry across 0..32
    CHECK(wide_lfuse_16_token_tiles(0) == 0);
    CHECK(wide_lfuse_16_token_tiles(-4) == 0);
    for (int nt = 1; nt <= 32; ++nt) {
        const int tiles = wide_lfuse_16_token_tiles(nt);
        CHECK(tiles == (nt + 7) / 8);
        int sum = 0;
        for (int ty = 0; ty < tiles; ++ty) {
            const int c = wide_lfuse_16_tile_count(nt, ty);
            CHECK(c >= 1 && c <= 8);
            sum += c;
        }
        CHECK(sum == nt);
        CHECK(wide_lfuse_16_tile_count(nt, tiles) == 0);
    }

    // Aux eligibility guards
    CHECK(!wide_lfuse_16_aux_eligible(false, true, true, 16, 16, 256, 2048, 2048, 256)); // opt-in OFF
    CHECK(!wide_lfuse_16_aux_eligible(true, false, true, 16, 16, 256, 2048, 2048, 256)); // STRATA_MMVF_ROWS=1
    CHECK(!wide_lfuse_16_aux_eligible(true, true, false, 16, 16, 256, 2048, 2048, 256)); // STRATA_BF16_TC=1
    CHECK(!wide_lfuse_16_aux_eligible(true, true, true, 8, 16, 256, 2048, 2048, 256));   // T<=8 stays on stock kernel
    CHECK(!wide_lfuse_16_aux_eligible(true, true, true, 17, 16, 256, 2048, 2048, 256));  // T>max_t
    CHECK(!wide_lfuse_16_aux_eligible(true, true, true, 16, 8, 256, 2048, 2048, 256));   // narrow build
    CHECK(!wide_lfuse_16_aux_eligible(true, true, true, 16, 16, 63, 2048, 2048, 256));   // n_out < 64
    CHECK(!wide_lfuse_16_aux_eligible(true, true, true, 16, 16, 256, 2047, 2048, 256));  // odd n_in
    CHECK(!wide_lfuse_16_aux_eligible(true, true, true, 16, 16, 256, 2048, 2049, 256));  // odd ldx
    CHECK(!wide_lfuse_16_aux_eligible(true, true, true, 16, 16, 256, 2048, 2048, 128));  // block_size != 256

    // Positive controls: q4_lite (2048->256) and Flash-Next (2560->512) for T=9..16
    for (int nt = 9; nt <= 16; ++nt) {
        CHECK(wide_lfuse_16_aux_eligible(true, true, true, nt, 16, 256, 2048, 2048, 256));
        CHECK(wide_lfuse_16_aux_eligible(true, true, true, nt, 16, 512, 2560, 2560, 256));
        CHECK(wide_lfuse_16_aux_eligible(true, true, true, nt, 32, 256, 2048, 2048, 256));
        CHECK(wide_lfuse_16_tc_defer_eligible(true, true, true, nt, 16, 256, 2048, 2048, 1));
        CHECK(wide_lfuse_16_tc_defer_eligible(true, true, true, nt, 32, 512, 2560, 2560, 1));
    }
    // Ceiling at 16 even when verify_max_t > 16
    CHECK(!wide_lfuse_16_aux_eligible(true, true, true, 17, 32, 256, 2048, 2048, 256));
    CHECK(!wide_lfuse_16_tc_defer_eligible(true, true, true, 17, 32, 256, 2048, 2048, 1));
    // TC-deferral negative controls
    CHECK(!wide_lfuse_16_tc_defer_eligible(false, true, true, 16, 16, 256, 2048, 2048, 1));
    CHECK(!wide_lfuse_16_tc_defer_eligible(true, false, true, 16, 16, 256, 2048, 2048, 1));
    CHECK(!wide_lfuse_16_tc_defer_eligible(true, true, false, 16, 16, 256, 2048, 2048, 1));
    CHECK(!wide_lfuse_16_tc_defer_eligible(true, true, true, 8, 16, 256, 2048, 2048, 1));
    CHECK(!wide_lfuse_16_tc_defer_eligible(true, true, true, 16, 16, 256, 2048, 2048, 0));

    // Wide gated combine_k_vec4 guard (prevents 4x scalar demotion & HIP contraction drift at T=9..16 when !nv8211_current())
    CHECK(!wide_lfuse_16_gated_vec4_allowed(false, true, 16));  // default-OFF untouched
    CHECK(!wide_lfuse_16_gated_vec4_allowed(true, false, 16));  // non-gated untouched
    for (int nt = 0; nt <= 8; ++nt) {
        CHECK(!wide_lfuse_16_gated_vec4_allowed(true, true, nt)); // T<=8 untouched
    }
    for (int nt = 9; nt <= 16; ++nt) {
        CHECK(wide_lfuse_16_gated_vec4_allowed(true, true, nt));  // T=9..16 gated stays on combine_k_vec4
    }
}

void test_bit_exact_oracle_and_negative_control() {
    // Deterministic PRNG filling activations & BF16 weights (including negative zeros, signs, varied exponents)
    uint64_t rng = 0x5EED1600CAFEBABEull;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
    };
    auto rand_f32 = [&]() -> float {
        const int32_t s = static_cast<int32_t>(next_u32() & 0xFFFFu) - 32768;
        return static_cast<float>(s) * (1.0f / 16384.0f);
    };
    auto rand_bf16 = [&]() -> uint16_t {
        const float v = rand_f32();
        return static_cast<uint16_t>(f2u(v) >> 16);
    };

    // Test both q4_lite (n_in=2048, n_out=64 sub-slice) and Flash-Next (n_in=2560, n_out=64 sub-slice)
    // across boundary token counts T in {9, 10, 15, 16} (covering partial 2nd tile + full 2x8 tiles).
    for (int n_in : {2048, 2560}) {
        const int n_out = 64;
        std::vector<uint16_t> w(static_cast<size_t>(n_out) * static_cast<size_t>(n_in));
        std::vector<uint16_t> w_aux(static_cast<size_t>(n_in));
        for (auto& v : w) v = rand_bf16();
        for (auto& v : w_aux) v = rand_bf16();
        // Inject explicit edge BF16 values (-0.0, +0.0, small subnormal-adjacent magnitudes)
        w_aux[0] = 0x8000u; // -0.0
        w_aux[1] = 0x0000u; // +0.0

        for (int n_tok : {9, 10, 15, 16}) {
            const int64_t ldx = n_in + 16; // strided even ldx
            const int64_t ldy = n_out;
            std::vector<float> x(static_cast<size_t>(n_tok) * static_cast<size_t>(ldx), 0.0f);
            for (int k = 0; k < n_tok; ++k) {
                for (int j = 0; j < n_in; ++j) x[static_cast<size_t>(k) * static_cast<size_t>(ldx) + static_cast<size_t>(j)] = rand_f32();
            }
            x[0] = -0.0f;

            // Reference: two separate launches (router GEMV + shared-gate GEMV), exactly as stock T=9..16 runs
            std::vector<float> y_ref(static_cast<size_t>(n_tok) * static_cast<size_t>(ldy), 0.0f);
            std::vector<float> g_ref(static_cast<size_t>(n_tok), 0.0f);
            ref_mmvf_multi_256(x.data(), ldx, w.data(), y_ref.data(), ldy, n_in, n_out, n_tok);
            ref_mmvf_multi_256(x.data(), ldx, w_aux.data(), g_ref.data(), 1, n_in, 1, n_tok);

            // Wide 2x8 aux fused kernel
            std::vector<float> y_wide(static_cast<size_t>(n_tok) * static_cast<size_t>(ldy), 0.0f);
            std::vector<float> g_wide(static_cast<size_t>(n_tok), 0.0f);
            wide_mmvf_aux_256_tile8(x.data(), ldx, w.data(), y_wide.data(), ldy,
                                    w_aux.data(), g_wide.data(), 1, n_in, n_out, n_tok);

            // 0-ULP bit-exact check on every router logit and every shared gate logit
            for (size_t i = 0; i < y_ref.size(); ++i) CHECK(f2u(y_ref[i]) == f2u(y_wide[i]));
            for (size_t i = 0; i < g_ref.size(); ++i) CHECK(f2u(g_ref[i]) == f2u(g_wide[i]));
        }
    }

    // Independent combine-kind-3 vs stock (launch_sigmoid_scale_rows + combine kind 1) 0-ULP oracle:
    // Stock path runs two distinct passes separated by global memory (sh_scaled[i] = sh_raw[i] * sigmoid(g[t]),
    // then out[i] = sum_routed[i] + sh_scaled[i]). Combine kind 3 computes gt = sigmoid(g[t]) and
    // out[i] = sum_routed[i] + __fmul_rn(sh_raw[i], gt) in one pass. Verify 0-ULP identity across independent
    // functions + negative control showing unguarded FMA (fmaf(sh, gt, sum)) diverges by 1 ULP.
    auto sigmoid_f32 = [](float g_raw) -> float {
        const volatile float denom = 1.0f + std::exp(-g_raw);
        return 1.0f / denom;
    };
    auto stock_separate_gate_then_combine = [&](const std::vector<float>& routed_sum,
                                                const std::vector<float>& sh_raw,
                                                const std::vector<float>& g_raw,
                                                std::vector<float>& out) {
        const size_t n = routed_sum.size();
        std::vector<float> sh_scaled(n, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            const float gt = sigmoid_f32(g_raw[i]);
            sh_scaled[i] = sh_raw[i] * gt; // separate global store (launch_sigmoid_scale_rows)
        }
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = routed_sum[i] + sh_scaled[i]; // separate global load + add (combine kind 1)
        }
    };
    auto fused_combine_kind3 = [&](const std::vector<float>& routed_sum,
                                   const std::vector<float>& sh_raw,
                                   const std::vector<float>& g_raw,
                                   std::vector<float>& out) {
        const size_t n = routed_sum.size();
        out.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const float gt = sigmoid_f32(g_raw[i]);
            const volatile float prod_rn = sh_raw[i] * gt; // mirrors __fmul_rn(sh, gt)
            out[i] = routed_sum[i] + static_cast<float>(prod_rn);
        }
    };
    constexpr size_t kCombineN = 4096;
    std::vector<float> routed_sum(kCombineN), sh_raw(kCombineN), g_raw(kCombineN);
    for (size_t i = 0; i < kCombineN; ++i) {
        routed_sum[i] = rand_f32() * 10.0f;
        sh_raw[i] = rand_f32() * 3.0f;
        g_raw[i] = rand_f32();
    }
    std::vector<float> out_stock, out_kind3;
    stock_separate_gate_then_combine(routed_sum, sh_raw, g_raw, out_stock);
    fused_combine_kind3(routed_sum, sh_raw, g_raw, out_kind3);
    bool saw_fma_1ulp_diff = false;
    for (size_t i = 0; i < kCombineN; ++i) {
        CHECK(f2u(out_stock[i]) == f2u(out_kind3[i]));
        const float gt = sigmoid_f32(g_raw[i]);
        const float bad_fma = std::fmaf(sh_raw[i], gt, routed_sum[i]);
        if (f2u(bad_fma) != f2u(out_stock[i])) saw_fma_1ulp_diff = true;
    }
    CHECK(saw_fma_1ulp_diff);
}

void test_live_env_default_off() {
    if (std::getenv("STRATA_WIDE_LFUSE_16") == nullptr) {
        CHECK(!strata::core::wide_lfuse_16_enabled());
        strata::core::wide_lfuse_16_log_once(16, false); // must emit nothing
    }
}

}  // namespace

int main() {
    test_parser_and_bounds();
    test_bit_exact_oracle_and_negative_control();
    test_live_env_default_off();
    if (g_fails != 0) {
        std::fprintf(stderr, "wide_lfuse_16_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("wide_lfuse_16_test: ALL PASS\n");
    return 0;
}
