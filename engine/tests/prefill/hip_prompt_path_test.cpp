// tests/prefill/hip_prompt_path_test.cpp - Unit tests for X2 unified HIP prompt_path(card, gate, down).
#include "strata/prefill/hip_prompt_path.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
using strata::prefill::hip_prompt::Card;
using strata::prefill::hip_prompt::Path;
using strata::prefill::hip_prompt::prompt_path;
using strata::quant::Type;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}
}  // namespace

int main() {
    // 1. R9700 (gfx1201): h12p vs w12p priority across K, IQ, Q6_K
    {
        Card c{};
        c.ok = true; c.w12 = true; c.n_ff_256 = true; c.has_x16 = true;
        c.r9700_moe = true; c.r9700_h12p = true;
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kH12p, "R9700 h12p Q4_K/Q5_K");
        require(prompt_path(c, (int) Type::IQ3_S, (int) Type::IQ3_S) == Path::kH12p, "R9700 h12p IQ3_S/IQ3_S");
        require(prompt_path(c, (int) Type::Q6_K, (int) Type::Q6_K) == Path::kH12p, "R9700 h12p Q6_K/Q6_K");
        c.r9700_w12p = true; c.r9700_h12p = false;
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kW12p, "R9700 w12p Q4_K/Q5_K");
    }

    // 2. RX 9060/9070 (gfx12 without R9700 switch): #10909 STRATA_PF_FUSED_IQD=1 unlocks IQ3_XXS/IQ3_S, IQ4_XS/Q4_K, IQ3_S/IQ4_XS
    {
        Card c{};
        c.ok = true; c.w12 = true; c.n_ff_256 = true; c.fused_env = 1;
        require(prompt_path(c, (int) Type::IQ3_XXS, (int) Type::IQ3_S) == Path::kFallback, "gfx12 IQD off blocks IQ3_S down");
        require(prompt_path(c, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kFallback, "gfx12 IQD off blocks Q4_K down");
        c.iqd_on = true;
        require(prompt_path(c, (int) Type::IQ3_XXS, (int) Type::IQ3_S) == Path::kW11, "gfx12 IQD on unlocks IQ3_XXS/IQ3_S");
        require(prompt_path(c, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kW11, "gfx12 IQD on unlocks IQ4_XS/Q4_K");
        require(prompt_path(c, (int) Type::IQ3_S, (int) Type::IQ4_XS) == Path::kW11, "gfx12 IQD on unlocks IQ3_S/IQ4_XS");
    }

    // 3. Discrete RDNA3 (RX 7700 XT / RX 7900 XT): #11185 Q2_K/Q3_K gated cleanly behind f16_kq23_on
    {
        Card c{};
        c.ok = true; c.g11_wmma = true; c.g11 = true; c.n_ff_256 = true; c.fused_env = 1; c.f16_req = true; c.kq_on = true;
        require(prompt_path(c, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kFallback, "gfx11 Q3_K stays off without STRATA_PF_F16_KQ23=1");
        require(prompt_path(c, (int) Type::Q2_K, (int) Type::Q3_K) == Path::kFallback, "gfx11 Q2_K stays off without STRATA_PF_F16_KQ23=1");
        c.f16_kq23_on = true;
        require(prompt_path(c, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kF16Kq23, "gfx11 Q3_K/Q3_K takes kF16Kq23 when opted in");
        require(prompt_path(c, (int) Type::Q2_K, (int) Type::Q3_K) == Path::kF16Kq23, "gfx11 Q2_K/Q3_K takes kF16Kq23 when opted in");
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kF16, "gfx11 Q4_K/Q5_K takes kF16");
    }

    // 4. Strix Halo (gfx1151): KQP h11p default + register-direct Q6_K/Q8_0
    {
        Card c{};
        c.ok = true; c.g1151 = true; c.g11_wmma = true; c.n_ff_256 = true; c.has_x16 = true;
        c.kqp_strix = true; c.kqp_strix_h11p = true;
        require(prompt_path(c, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kH11p, "Strix Halo KQP h11p covers Q3_K/Q3_K");
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kH11p, "Strix Halo KQP h11p covers Q4_K/Q5_K");
        c.kqp_strix = false; c.kqp_strix_h11p = false; c.halo_q4_fast = true;
        require(prompt_path(c, (int) Type::Q6_K, (int) Type::Q6_K) == Path::kHaloRegDirect, "Strix Halo regdirect Q6_K/Q6_K");
        require(prompt_path(c, (int) Type::Q8_0, (int) Type::Q8_0) == Path::kHaloRegDirect, "Strix Halo regdirect Q8_0/Q8_0");
    }

    // 5. Explicit STRATA_PF_FUSED=0 disables all fused routes
    {
        Card c{};
        c.ok = true; c.w12 = true; c.r9700_moe = true; c.r9700_h12p = true; c.has_x16 = true; c.fused_env = 0;
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kFallback, "STRATA_PF_FUSED=0 disables all");
    }

    std::printf("hip_prompt_path_test: all checks passed\n");
    return 0;
}
