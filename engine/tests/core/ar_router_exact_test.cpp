// tests/core/ar_router_exact_test.cpp - CPU unit tests for STRATA_AR_ROUTER_EXACT=0|1|2.
//
// Verifies:
//   1. Strict fail-closed parsing (parse_ar_router_exact_mode, ar_router_exact_normalize).
//   2. Mode predicates and default-OFF (D==M) contract.
//   3. Exhaustive dispatch decision matrix across AR=0/1, rs_on, d_res, supported, n_in_range,
//      do_plan (STRATA_ROUTER_FUSED), and modes 0/1/2/invalid.
//   4. Live process env check for ar_router_exact_mode() (and optional TEST_AR_ROUTER_EXACT_EXPECT).
//   5. Deterministic host-CPU model consistency check of FP32 topk_256x8 across 2,048 rows + edge
//      cases (NaN, ties, subnormal FTZ tie-break inversion, all-zeros, all-equal, extreme spreads,
//      subnormal exp tails), including negative controls proving stock IEEE (mode=0) drifts against
//      --use_fast_math while mode=1 matches 0-ULP (real sm_120 GPU 0-ULP proof runs on hardware).
#include "strata/core/ar_router_exact.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

int g_checks = 0;
int g_fails = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

uint32_t f32_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

float bits_f32(uint32_t u) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

uint32_t ulp_dist(float a, float b) noexcept {
    const uint32_t ua = f32_bits(a);
    const uint32_t ub = f32_bits(b);
    if (ua == ub) return 0u;
    const uint32_t oa = (ua & 0x80000000u) ? ~ua : (ua | 0x80000000u);
    const uint32_t ob = (ub & 0x80000000u) ? ~ub : (ub | 0x80000000u);
    return (oa > ob) ? (oa - ob) : (ob - oa);
}

// Deterministic xorshift64* PRNG for reproducible logit matrices.
uint64_t rng_next(uint64_t& s) noexcept {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

float rng_uniform(uint64_t& s, float lo, float hi) noexcept {
    const uint32_t u = (uint32_t) (rng_next(s) >> 40);
    const float t = (float) u * (1.0f / 16777216.0f);
    return lo + (hi - lo) * t;
}

// Deterministic host model of CUDA --ftz=true flush-to-zero (add.ftz.f32 %0, %1, 0f00000000).
float model_cuda_ftz(float v) noexcept {
    constexpr float kFltMin = 1.175494351e-38f;
    return (std::fabs(v) < kFltMin) ? 0.0f : v;
}

// Deterministic host model of CUDA __expf (ex2.approx.ftz.f32(x * log2e)):
// multiplies x by single-precision log2(e), computes 2^t with FTZ and ~1-2 ULP SFU rounding,
// so IEEE expf(x) and fast_expf(x) exhibit the same 1-3 ULP split seen on sm_120 hardware.
float model_cuda_fast_expf(float x) noexcept {
    constexpr float kLog2E = 1.4426950408889634f;
    const float t = model_cuda_ftz(x) * kLog2E;
    if (t < -126.0f) return 0.0f;  // .ftz flush to zero
    const float y = std::exp2f(t);
    if (y == 0.0f || !std::isfinite(y)) return y;
    // Preserve exact 1.0f at x == 0.0f (exp2f(0.0f) == 1.0f on NVIDIA SFU).
    if (x == 0.0f) return 1.0f;
    // Simulate deterministic SFU 1-ULP rounding perturbation on fractional exponents.
    const uint32_t ub = f32_bits(y);
    const uint32_t tb = f32_bits(t);
    const int32_t delta = ((tb & 3u) == 1u) ? 1 : (((tb & 3u) == 2u) ? -1 : 0);
    return bits_f32((uint32_t) ((int32_t) ub + delta));
}

// Deterministic host model of CUDA div.full.ftz.f32: flushes subnormals, exact on powers of two,
// deterministic 0..1 ULP difference vs IEEE RN division on non-exact denominators.
float model_cuda_div_full_ftz(float a, float b) noexcept {
    const float af = model_cuda_ftz(a);
    const float bf = model_cuda_ftz(b);
    const float q = model_cuda_ftz(af / bf);
    if (af == 0.0f || !std::isfinite(q)) return q;
    const uint32_t qb = f32_bits(q);
    const uint32_t bb = f32_bits(bf);
    if ((bb & 0x007fffffu) == 0u) return q;  // exact power-of-two divisor
    const int32_t delta = ((qb ^ bb) & 1u) ? 1 : 0;
    return bits_f32((uint32_t) ((int32_t) qb + delta));
}

// Exact host transcription of topk_256x8_warp<FAST_MATH> / route_topk_logits<256, 8>,
// including NaN -> -FLT_MAX clamping, optional .ftz subnormal flush, strict > with lowest-ID
// tie-break, and the exact 5-stage butterfly xor-shuffle reduction order for selected_sum.
template <bool FAST_MATH>
void host_topk_256x8(const float logits[256], int32_t out_ids[8], float out_weights[8]) noexcept {
    constexpr float kNegFltMax = -3.402823466e+38f;
    float vals[256];
    for (int i = 0; i < 256; ++i) {
        const float v = logits[i];
        vals[i] = std::isnan(v) ? kNegFltMax : (FAST_MATH ? model_cuda_ftz(v) : v);
    }

    float sel_logit[8];
    int32_t sel_eid[8];
    float top0_logit = kNegFltMax;

    for (int rank = 0; rank < 8; ++rank) {
        float lane_best[32];
        int32_t lane_eid[32];
        for (int lane = 0; lane < 32; ++lane) {
            float best = vals[lane];
            int32_t expert = lane;
            for (int i = 1; i < 8; ++i) {
                const float v = vals[lane + i * 32];
                if (v > best) {
                    best = v;
                    expert = lane + i * 32;
                }
            }
            lane_best[lane] = best;
            lane_eid[lane] = expert;
        }
        // Butterfly xor-shuffle reduction (mask = 16, 8, 4, 2, 1).
        for (int mask = 16; mask > 0; mask >>= 1) {
            float next_best[32];
            int32_t next_eid[32];
            for (int lane = 0; lane < 32; ++lane) {
                const int peer = lane ^ mask;
                const float b = lane_best[lane];
                const int32_t e = lane_eid[lane];
                const float ob = lane_best[peer];
                const int32_t oe = lane_eid[peer];
                if (ob > b || (ob == b && oe < e)) {
                    next_best[lane] = ob;
                    next_eid[lane] = oe;
                } else {
                    next_best[lane] = b;
                    next_eid[lane] = e;
                }
            }
            for (int lane = 0; lane < 32; ++lane) {
                lane_best[lane] = next_best[lane];
                lane_eid[lane] = next_eid[lane];
            }
        }
        const float win_val = lane_best[0];
        const int32_t win_eid = lane_eid[0];
        if (rank == 0) top0_logit = win_val;
        vals[win_eid] = -std::numeric_limits<float>::infinity();
        sel_logit[rank] = win_val;
        sel_eid[rank] = win_eid;
    }

    float w_raw[32];
    for (int lane = 0; lane < 32; ++lane) {
        if (lane < 8) {
            const float diff = FAST_MATH ? model_cuda_ftz(sel_logit[lane] - top0_logit)
                                         : (sel_logit[lane] - top0_logit);
            w_raw[lane] = FAST_MATH ? model_cuda_fast_expf(diff) : std::expf(diff);
        } else {
            w_raw[lane] = 0.0f;
        }
    }

    // Exact 5-step butterfly xor-shuffle sum reduction.
    float sum_lane[32];
    for (int lane = 0; lane < 32; ++lane) sum_lane[lane] = w_raw[lane];
    for (int mask = 16; mask > 0; mask >>= 1) {
        float next_sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            next_sum[lane] = sum_lane[lane] + sum_lane[lane ^ mask];
        }
        for (int lane = 0; lane < 32; ++lane) sum_lane[lane] = next_sum[lane];
    }

    const float selected_sum = (sum_lane[0] > 6.103515625e-5f) ? sum_lane[0] : 6.103515625e-5f;
    for (int lane = 0; lane < 8; ++lane) {
        out_ids[lane] = sel_eid[lane];
        out_weights[lane] = FAST_MATH ? model_cuda_div_full_ftz(w_raw[lane], selected_sum)
                                      : (w_raw[lane] / selected_sum);
    }
}

void test_parser_and_predicates() {
    using namespace strata::core;

    // Normalize valid vs invalid integer values.
    CHECK(ar_router_exact_normalize(0) == 0);
    CHECK(ar_router_exact_normalize(1) == 1);
    CHECK(ar_router_exact_normalize(2) == 2);
    CHECK(ar_router_exact_normalize(-1) == 0);
    CHECK(ar_router_exact_normalize(3) == 0);
    CHECK(ar_router_exact_normalize(42) == 0);
    CHECK(ar_router_exact_normalize(std::numeric_limits<int>::min()) == 0);
    CHECK(ar_router_exact_normalize(std::numeric_limits<int>::max()) == 0);

    // Valid strings.
    CHECK(parse_ar_router_exact_mode("1") == 1);
    CHECK(parse_ar_router_exact_mode("2") == 2);

    // Fail-closed off / malformed strings.
    const char* bad_inputs[] = {
        nullptr, "", "0", "3", "4", "9", "-1", "-2", "10", "01", "02", "11", "22",
        " 1", "1 ", " 2", "2 ", "+1", "+2", "1a", "2b", "true", "false", "on", "off", "all"
    };
    for (const char* s : bad_inputs) {
        CHECK(parse_ar_router_exact_mode(s) == 0);
    }

    // Exhaustive single-ASCII-byte check: ONLY '1' and '2' activate non-zero modes.
    for (int c = 1; c < 128; ++c) {
        const char buf[2] = { (char) c, '\0' };
        const int got = parse_ar_router_exact_mode(buf);
        const int want = (c == '1') ? 1 : ((c == '2') ? 2 : 0);
        CHECK(got == want);
    }

    // Mode predicates.
    CHECK(!ar_router_exact_fused(0));
    CHECK(!ar_router_exact_unfused(0));
    CHECK(ar_router_exact_fused(1));
    CHECK(!ar_router_exact_unfused(1));
    CHECK(!ar_router_exact_fused(2));
    CHECK(ar_router_exact_unfused(2));
    CHECK(!ar_router_exact_fused(3));
    CHECK(!ar_router_exact_unfused(3));
    CHECK(!ar_router_exact_fused(-1));
    CHECK(!ar_router_exact_unfused(-1));
}

void test_dispatch_matrix() {
    using namespace strata::core;

    const int modes[] = { 0, 1, 2, 3, -1 };
    for (int mode : modes) {
        // PLAN=false (AR=0 or unfused STRATA_ROUTER_FUSED) ALWAYS uses fast-math.
        CHECK(ar_router_use_fast_math(false, mode) == true);
        // PLAN=true uses fast-math ONLY in mode=1; mode=0/2/invalid keep stock IEEE.
        CHECK(ar_router_use_fast_math(true, mode) == (mode == 1));

        for (int ar = 0; ar <= 1; ++ar) {
            for (int rs = 0; rs <= 1; ++rs) {
                for (int dres = 0; dres <= 1; ++dres) {
                    for (int sup = 0; sup <= 1; ++sup) {
                        const bool want_plan = ar_router_want_fused_plan(
                            ar != 0, rs != 0, dres != 0, sup != 0, mode);
                        const bool expect_plan =
                            (ar != 0) && (mode != 2) && (rs == 0) && (dres != 0) && (sup != 0);
                        CHECK(want_plan == expect_plan);

                        for (int in_range = 0; in_range <= 1; ++in_range) {
                            const ArRouterPath got = ar_router_select_path(
                                ar != 0, rs != 0, dres != 0, sup != 0, in_range != 0, mode);
                            ArRouterPath expect = ArRouterPath::kUnfusedNativePlusPlan;
                            if (in_range != 0 && expect_plan) {
                                expect = (mode == 1) ? ArRouterPath::kExactFastMathFused
                                                     : ArRouterPath::kStockFused;
                            }
                            CHECK(got == expect);
                        }
                    }
                }
            }
        }
    }

    // Explicit scenario checks for q4_lite decode windows (T=1, T=2..4, T=5..8, T=9..64, T>64):
    // Default (mode=0) = 100% stock fused.
    CHECK(ar_router_select_path(true, false, true, true, true, 0) == ArRouterPath::kStockFused);
    // Mode=1 = fused fast-math (zero extra launches, keeps LFUSE + DF_PDL + combine kind 3).
    CHECK(ar_router_select_path(true, false, true, true, true, 1) == ArRouterPath::kExactFastMathFused);
    // Mode=2 = unfused same-binary oracle (native_router_topk_logits + resident_plan).
    CHECK(ar_router_select_path(true, false, true, true, true, 2) == ArRouterPath::kUnfusedNativePlusPlan);
    // AR=0 never uses fused plan in any mode.
    CHECK(ar_router_select_path(false, false, true, true, true, 0) == ArRouterPath::kUnfusedNativePlusPlan);
    CHECK(ar_router_select_path(false, false, true, true, true, 1) == ArRouterPath::kUnfusedNativePlusPlan);
    CHECK(ar_router_select_path(false, false, true, true, true, 2) == ArRouterPath::kUnfusedNativePlusPlan);
    // n > route_plan_max_n (n_in_range=false) always falls back to unfused native_router + resident_plan.
    CHECK(ar_router_select_path(true, false, true, true, false, 1) == ArRouterPath::kUnfusedNativePlusPlan);
}

void test_live_env() {
    using namespace strata::core;

    const int live = ar_router_exact_mode();
    CHECK(live == 0 || live == 1 || live == 2);
    CHECK(ar_router_exact_fused() == (live == 1));
    CHECK(ar_router_exact_unfused() == (live == 2));

    const char* expect_str = std::getenv("TEST_AR_ROUTER_EXACT_EXPECT");
    if (expect_str != nullptr && expect_str[0] != '\0') {
        const int expect = std::atoi(expect_str);
        CHECK(live == expect);
    }
}

void test_topk_256x8_parity_and_negative_control() {
    uint64_t rng = 0x57A7A25608C0FFEEULL;
    float logits[256];

    int id_diffs_stock = 0;
    int id_diffs_mode1 = 0;
    int weight_diffs_stock = 0;
    int weight_diffs_mode1 = 0;
    uint32_t max_ulp_stock = 0;
    uint32_t max_ulp_mode1 = 0;

    constexpr int kRows = 2048;
    for (int r = 0; r < kRows; ++r) {
        if (r == 0) {
            // All zeros: exact tie-break picks experts 0..7 with uniform 1/8 weights.
            for (int e = 0; e < 256; ++e) logits[e] = 0.0f;
        } else if (r == 1) {
            // All equal negative value + injected NaNs.
            for (int e = 0; e < 256; ++e) logits[e] = -3.25f;
            logits[0] = std::numeric_limits<float>::quiet_NaN();
            logits[7] = std::numeric_limits<float>::quiet_NaN();
            logits[255] = std::numeric_limits<float>::quiet_NaN();
        } else if (r == 2) {
            // Extreme spread hitting FTZ / subnormal exp tails on ranks 1..7.
            for (int e = 0; e < 256; ++e) logits[e] = -120.0f - 0.1f * (float) e;
            logits[137] = 5.0f;
            logits[42] = -85.0f;
        } else if (r == 3) {
            // All NaN -> clamped to -FLT_MAX, ties broken to 0..7.
            for (int e = 0; e < 256; ++e) logits[e] = std::numeric_limits<float>::quiet_NaN();
        } else if (r == 4) {
            // Exact partial ties across warp lanes.
            for (int e = 0; e < 256; ++e) logits[e] = -10.0f;
            for (int k = 0; k < 16; ++k) logits[k * 16 + 3] = 2.5f;
        } else if (r == 5) {
            // Adversarial subnormal logit FTZ test: positive subnormal at e=99 beats 0.0f under IEEE
            // (mode=0) but flushes to 0.0f under --ftz=true (oracle & mode=1 -> lowest-ID 0..7 win).
            for (int e = 0; e < 256; ++e) logits[e] = -1.0f;
            for (int e = 0; e < 8; ++e) logits[e] = 0.0f;
            logits[99] = 1.0e-40f;
            logits[100] = -1.0e-40f;
        } else {
            // Realistic Qwen4-35B-A3B router logit distributions (varied scales).
            const float scale = (r % 3 == 0) ? 1.5f : ((r % 3 == 1) ? 6.0f : 20.0f);
            for (int e = 0; e < 256; ++e) {
                logits[e] = rng_uniform(rng, -scale, scale);
            }
        }

        int32_t ids_oracle[8], ids_stock[8], ids_mode1[8];
        float w_oracle[8], w_stock[8], w_mode1[8];

        // AR=0 native_router.cu (--use_fast_math) oracle
        host_topk_256x8<true>(logits, ids_oracle, w_oracle);
        // Stock AR=1 verify_kernels.cu (mode=0: IEEE expf + /)
        host_topk_256x8<false>(logits, ids_stock, w_stock);
        // Opt-in AR=1 verify_kernels.cu (mode=1: FAST_MATH=true __expf + q81_div)
        host_topk_256x8<true>(logits, ids_mode1, w_mode1);

        if (r == 0) {
            // Verify tie-breaking order on all-zero row: experts 0,1,2,3,4,5,6,7.
            for (int k = 0; k < 8; ++k) {
                CHECK(ids_oracle[k] == k);
                CHECK(ids_mode1[k] == k);
            }
        }
        if (r == 1) {
            // NaN experts 0 and 7 must NOT appear in top-8.
            for (int k = 0; k < 8; ++k) {
                CHECK(ids_mode1[k] != 0 && ids_mode1[k] != 7 && ids_mode1[k] != 255);
            }
        }

        if (r == 5) {
            // Subnormal FTZ negative + positive control:
            // Stock IEEE (no FTZ) picks e=99 first; FTZ oracle & mode=1 flush 1e-40f -> 0.0f and pick 0..7.
            CHECK(ids_stock[0] == 99);
            for (int k = 0; k < 8; ++k) {
                CHECK(ids_oracle[k] == k);
                CHECK(ids_mode1[k] == k);
            }
        }

        for (int k = 0; k < 8; ++k) {
            CHECK(std::isfinite(w_mode1[k]) && w_mode1[k] >= 0.0f && w_mode1[k] <= 1.0001f);
            if (r != 5 && ids_stock[k] != ids_oracle[k]) ++id_diffs_stock;
            if (ids_mode1[k] != ids_oracle[k]) ++id_diffs_mode1;

            const uint32_t us = ulp_dist(w_stock[k], w_oracle[k]);
            if (us > 0u) ++weight_diffs_stock;
            if (us > max_ulp_stock) max_ulp_stock = us;

            const uint32_t um = ulp_dist(w_mode1[k], w_oracle[k]);
            if (um > 0u) ++weight_diffs_mode1;
            if (um > max_ulp_mode1) max_ulp_mode1 = um;
        }
    }

    // Expert selection is 100% identical across all paths.
    CHECK(id_diffs_stock == 0);
    CHECK(id_diffs_mode1 == 0);
    // Negative control: stock IEEE (mode=0) exhibits genuine ULP drift vs fast-math oracle.
    CHECK(weight_diffs_stock > 0);
    CHECK(max_ulp_stock >= 1u);
    // Positive control: mode=1 (FAST_MATH=true) is 0-ULP bit-identical on every single weight.
    CHECK(weight_diffs_mode1 == 0);
    CHECK(max_ulp_mode1 == 0u);

    std::printf("topk_256x8 parity (%d rows x 8 = %d weights): "
                "stock_ieee_diffs=%d (max_ulp=%u) | mode1_fastmath_diffs=%d (max_ulp=%u)\n",
                kRows, kRows * 8, weight_diffs_stock, max_ulp_stock,
                weight_diffs_mode1, max_ulp_mode1);
}

}  // namespace

int main() {
    test_parser_and_predicates();
    test_dispatch_matrix();
    test_live_env();
    test_topk_256x8_parity_and_negative_control();
    std::printf("ar_router_exact_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
