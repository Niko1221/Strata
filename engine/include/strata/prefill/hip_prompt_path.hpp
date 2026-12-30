// include/strata/prefill/hip_prompt_path.hpp - X2: unified AMD HIP prompt expert path selector.
// Single pure-C++ source of truth ranking HIP prompt expert routes for (card, gate/up type, down type)
// across K-quant builds (Q2_K..Q6_K, Q8_0), IQ builds (IQ1_M..IQ4_XS/IQ4_NL), Q2_0, trellis, and NVFP4.
#pragma once

#include "strata/quant/types.hpp"

namespace strata::prefill::hip_prompt {

enum class Path : int {
    kFallback = 0,       // Not taken by fused WMMA kernels -> falls through to native_expert_i8 / FP16 GEMM
    kP1a,                // gfx11 P1A FP16 (Q4_K/Q5_K + Q5_1/Q8_0)
    kW12p,               // gfx12 128-token-pair INT8 WMMA (R9700 / KQP w12p)
    kH12p,               // gfx12 128-token-pair FP16 WMMA (R9700 / KQP h12p)
    kPp890,              // gfx1150 / gfx1103 PP890 IQ3_S/IQ4_NL
    kH11p,               // gfx11 128-token-pair FP16 WMMA (Strix Halo KQP / STRATA_PF_F16=2)
    kHaloRegDirect,      // gfx1151 register-direct INT8 WMMA for Q6_K/Q8_0
    kF16Kq23,            // gfx11 FP16 WMMA Q2_K / Q3_K (#11185, opt-in STRATA_PF_F16_KQ23=1)
    kF16,                // gfx11 FP16 WMMA (moe_f16_kq + native_f16_kernel)
    kW11,                // gfx11 / gfx12 Wave32 INT8 WMMA (native_w11_kernel, incl. #10909 STRATA_PF_FUSED_IQD=1)
};

constexpr const char* path_name(Path p) noexcept {
    switch (p) {
        case Path::kFallback:      return "fallback";
        case Path::kP1a:           return "p1a";
        case Path::kW12p:          return "w12p";
        case Path::kH12p:          return "h12p";
        case Path::kPp890:         return "pp890";
        case Path::kH11p:          return "h11p";
        case Path::kHaloRegDirect: return "halo_regdirect";
        case Path::kF16Kq23:       return "f16_kq23";
        case Path::kF16:           return "f16";
        case Path::kW11:           return "w11";
    }
    return "unknown";
}

struct Card {
    // Hardware identity
    bool ok = false;
    bool w12 = false;           // RDNA4 (gfx1200 / gfx1201)
    bool g1151 = false;         // Strix Halo (gfx1151)
    bool g1150 = false;         // Strix Point / 890M (or PP890-enabled 780M)
    bool g11_wmma = false;      // Any gfx11 WMMA part
    bool g11 = false;           // Discrete RDNA3 (gfx1100 / gfx1101 / gfx1102)
    bool rx7900xt = false;      // RX 7900 XT/XTX fast preset active
    bool rdna23_exact = false;  // STRATA_RDNA23_EXACT=1
    bool halo_q4_fast = false;  // STRATA_HALO_Q4=1 fast mode
    // Compiled geometry
    bool n_ff_256 = true;       // n_ff % 256 == 0 (q4_lite: 512)
    bool tq_geo_ok = true;      // n_ff <= n_embd && n_ff % 128 == 0 && n_embd % 128 == 0
    // Call-time / env switches
    bool rot_on = false;        // Hadamard down rotation active
    bool has_x16 = false;       // FP16 activation buffer available (g_p1a_x16)
    bool req_dm16 = false;      // Caller accepts FP16 down output
    bool p1a_on = false;
    bool p1a_l2 = false;
    bool r9700_moe = false;
    bool r9700_w12p = false;
    bool r9700_h12p = false;
    bool kqp_r9700 = false;
    bool kqp_r9700_w12p = false;
    bool kqp_r9700_h12p = false;
    bool kqp_strix = false;
    bool kqp_strix_h11p = false;
    bool pp890_on = false;
    bool h11p_f16_2 = false;    // STRATA_PF_F16=2
    bool f16_req = false;       // STRATA_PF_F16=1
    bool f16_kq23_on = false;   // #11185 opt-in STRATA_PF_F16_KQ23=1
    bool q8d_f16_def = false;
    bool kq_on = false;         // STRATA_PF_FUSED_KQ=1 / default
    bool iqd_on = false;        // #10909 opt-in STRATA_PF_FUSED_IQD=1 on gfx12
    bool q50_on = false;
    bool q8d_on = false;
    bool q8gu_on = false;
    bool q6k_on = false;
    bool tq_gyro_s = false;
    bool tq_gyro_m = false;
    bool nvfp4_w4a8 = false;
    // STRATA_PF_FUSED switch state: -1 unset, 0 off, 1 on
    int fused_env = -1;
    bool gfx12_prompt_defaults = false;
    bool gfx12_iq2s_def = false;
    bool gfx12_iq2x_def = false;
};

constexpr bool is_iq_down(int t) noexcept {
    using T = strata::quant::Type;
    return t == (int) T::IQ2_XXS || t == (int) T::IQ2_XS || t == (int) T::IQ2_S ||
           t == (int) T::IQ3_XXS || t == (int) T::IQ3_S;
}

constexpr bool is_iq_gu(int t) noexcept {
    using T = strata::quant::Type;
    return t == (int) T::IQ2_XXS || t == (int) T::IQ2_XS || t == (int) T::IQ2_S ||
           t == (int) T::IQ3_XXS || t == (int) T::IQ3_S || t == (int) T::IQ4_XS;
}

constexpr bool is_r9700_gu(int t) noexcept {
    using T = strata::quant::Type;
    return t == (int) T::IQ1_M || is_iq_gu(t) || t == (int) T::Q2_0 ||
           t == (int) T::Q4_K || t == (int) T::Q5_K || t == (int) T::Q6_K || t == (int) T::Q8_0;
}

constexpr bool is_r9700_d(int t, bool n_ff_256) noexcept {
    using T = strata::quant::Type;
    if (t == (int) T::Q2_0 || t == (int) T::IQ4_NL || t == (int) T::Q5_0 || t == (int) T::Q5_1 || t == (int) T::Q8_0)
        return true;
    if (n_ff_256) {
        if (t == (int) T::IQ1_M || t == (int) T::Q4_K || t == (int) T::Q5_K || t == (int) T::Q6_K ||
            t == (int) T::IQ4_XS || is_iq_down(t))
            return true;
    }
    return false;
}

constexpr bool is_kqp_gu(int t) noexcept {
    using T = strata::quant::Type;
    return is_r9700_gu(t) || t == (int) T::Q2_K || t == (int) T::Q3_K;
}

constexpr bool is_kqp_d(int t, bool n_ff_256) noexcept {
    using T = strata::quant::Type;
    if (is_r9700_d(t, n_ff_256)) return true;
    return n_ff_256 && (t == (int) T::Q2_K || t == (int) T::Q3_K);
}

constexpr bool is_kq23_pair(int gu_type, int d_type, bool n_ff_256) noexcept {
    using T = strata::quant::Type;
    const bool gu_k23 = gu_type == (int) T::Q2_K || gu_type == (int) T::Q3_K;
    const bool d_k23 = n_ff_256 && (d_type == (int) T::Q2_K || d_type == (int) T::Q3_K);
    if (!gu_k23 && !d_k23) return false;
    const bool gu_ok = gu_k23 || gu_type == (int) T::Q4_K || gu_type == (int) T::Q5_K || is_iq_gu(gu_type);
    const bool d_ok = d_k23 || d_type == (int) T::Q5_1 || d_type == (int) T::Q8_0 || d_type == (int) T::IQ4_NL ||
                      d_type == (int) T::Q2_0 || d_type == (int) T::Q5_0 || (n_ff_256 && d_type == (int) T::Q6_K);
    return gu_ok && d_ok;
}

// Unified HIP prompt expert path decision for (card, gate/up type, down type).
constexpr Path prompt_path(const Card& c, int gu_type, int d_type) noexcept {
    using T = strata::quant::Type;
    constexpr int T_Q2_0 = (int) T::Q2_0, T_Q5_0 = (int) T::Q5_0, T_Q5_1 = (int) T::Q5_1, T_Q8_0 = (int) T::Q8_0;
    constexpr int T_Q2_K = (int) T::Q2_K, T_Q3_K = (int) T::Q3_K, T_Q4_K = (int) T::Q4_K, T_Q5_K = (int) T::Q5_K, T_Q6_K = (int) T::Q6_K;
    constexpr int T_IQ3_S = (int) T::IQ3_S, T_IQ3_XXS = (int) T::IQ3_XXS, T_IQ2_S = (int) T::IQ2_S, T_IQ4_XS = (int) T::IQ4_XS;
    constexpr int T_IQ2_XXS = (int) T::IQ2_XXS, T_IQ2_XS = (int) T::IQ2_XS, T_IQ4_NL = (int) T::IQ4_NL;
    constexpr int T_NVFP4 = (int) T::NVFP4;
    constexpr int T_TQ2_T = 144, T_TQK6 = 145, T_TQK7 = 146;

    if (!c.ok || c.fused_env == 0) return Path::kFallback;

    // 1. Specialized high-throughput WMMA fast paths (ordered identically to runtime priority)
    if (c.p1a_on && c.g11_wmma && !c.rot_on && c.has_x16 && c.req_dm16) {
        const bool p1a_pair = (gu_type == T_Q4_K && d_type == T_Q5_1) ||
                              (c.p1a_l2 && ((gu_type == T_Q5_K && (d_type == T_Q5_1 || d_type == T_Q8_0)) ||
                                            (gu_type == T_Q4_K && d_type == T_Q8_0)));
        if (p1a_pair) return Path::kP1a;
    }

    if (c.w12 && !c.rot_on) {
        const bool kqp_ok = c.kqp_r9700 && is_kqp_gu(gu_type) && is_kqp_d(d_type, c.n_ff_256);
        const bool r97_ok = c.r9700_moe && is_r9700_gu(gu_type) && is_r9700_d(d_type, c.n_ff_256);
        if ((c.kqp_r9700_w12p && kqp_ok) || (c.r9700_w12p && r97_ok)) return Path::kW12p;
        if (c.has_x16 && ((c.kqp_r9700_h12p && kqp_ok) || (c.r9700_h12p && r97_ok))) return Path::kH12p;
    }

    if (c.pp890_on && c.g1150 && !c.rot_on && c.has_x16 && gu_type == T_IQ3_S && (d_type == T_IQ4_NL || d_type == T_IQ3_S))
        return Path::kPp890;

    if (c.g11_wmma && !c.w12 && !c.rot_on && c.has_x16) {
        if (c.g1151 && c.kqp_strix_h11p && is_kqp_gu(gu_type) && is_kqp_d(d_type, c.n_ff_256)) return Path::kH11p;
        if (c.h11p_f16_2) {
            if (gu_type == T_NVFP4 && d_type == T_NVFP4 && c.nvfp4_w4a8) return Path::kH11p;
            const bool h11_gu = is_iq_gu(gu_type) || gu_type == T_Q2_0 || gu_type == T_Q4_K || gu_type == T_Q5_K;
            const bool h11_d = d_type == T_Q2_0 || d_type == T_IQ4_NL || d_type == T_Q5_0 || d_type == T_Q5_1 || d_type == T_Q8_0 ||
                               (c.n_ff_256 && (d_type == T_Q5_K || d_type == T_Q6_K));
            if (h11_gu && h11_d) return Path::kH11p;
        }
    }

    // 2. Strix Halo register-direct Wave32 INT8 WMMA for Q6_K/Q8_0
    if (c.g1151 && !c.w12 && c.halo_q4_fast && !c.rot_on) {
        if ((gu_type == T_Q8_0 && d_type == T_Q8_0) ||
            (gu_type == T_Q6_K && (d_type == T_Q8_0 || (d_type == T_Q6_K && c.n_ff_256))))
            return Path::kHaloRegDirect;
    }

    // 3. Trellis pairs
    if (gu_type == T_TQK6 || gu_type == T_TQ2_T || d_type == T_TQK7 || d_type == T_TQ2_T) {
        if (!c.tq_geo_ok) return Path::kFallback;
        const bool ok_pair = (gu_type == T_TQK6 && d_type == T_TQK7 && c.tq_gyro_s) ||
                             (gu_type == T_TQ2_T && d_type == T_TQ2_T && c.tq_gyro_m);
        return ok_pair ? Path::kW11 : Path::kFallback;
    }

    // 4. Q8_0 / Q6_K gate/up pairs
    if (gu_type == T_Q8_0) {
        const bool arch_ok = c.w12 || (c.g11_wmma && c.rx7900xt);
        return (d_type == T_Q8_0 && arch_ok && c.q8gu_on) ? Path::kW11 : Path::kFallback;
    }
    if (gu_type == T_Q6_K) {
        const bool arch_ok = c.w12 || (c.g11_wmma && c.rx7900xt);
        const bool d_ok = d_type == T_Q8_0 || (c.g11_wmma && !c.w12 && c.n_ff_256 && d_type == T_Q6_K);
        return (arch_ok && d_ok && c.q6k_on) ? Path::kW11 : Path::kFallback;
    }
    if (gu_type == T_NVFP4 || d_type == T_NVFP4) return Path::kFallback;

    // 5. #11185 opt-in gfx11 FP16 WMMA for Q2_K / Q3_K (STRATA_PF_F16_KQ23=1 with STRATA_PF_F16=1)
    if (c.g11_wmma && !c.w12 && c.f16_req && c.f16_kq23_on && is_kq23_pair(gu_type, d_type, c.n_ff_256))
        return Path::kF16Kq23;

    // 6. RDNA3 / RX 7900 XT fast mode K-quant pairs
    const bool d_cov_generic = (d_type == T_Q2_0 || d_type == T_IQ4_NL) ||
                               ((d_type == T_Q5_1 || d_type == T_Q8_0 || ((d_type == T_Q5_K || d_type == T_Q6_K) && c.n_ff_256)) && c.kq_on) ||
                               ((d_type == T_Q5_K || d_type == T_Q6_K) && c.n_ff_256 && c.w12) ||
                               (d_type == T_Q5_0 && (c.w12 ? c.q50_on : (c.q50_on && c.f16_req))) ||
                               (d_type == T_Q8_0 && !c.w12 && (c.f16_req || c.q8d_f16_def || (c.g11_wmma && c.rx7900xt && (c.q8gu_on || c.q6k_on)))) ||
                               (d_type == T_Q8_0 && c.w12 && (c.q8d_on || c.kq_on)) ||
                               (d_type == T_Q6_K && c.g11_wmma && !c.w12 && c.n_ff_256 && c.rx7900xt && c.q6k_on) ||
                               ((is_iq_down(d_type) || d_type == T_IQ4_XS || d_type == T_Q4_K) && c.w12 && c.n_ff_256 && c.iqd_on);

    if ((gu_type == T_Q4_K || gu_type == T_Q5_K) && c.g11_wmma && !c.w12 && c.rx7900xt && !c.rdna23_exact && c.kq_on && d_cov_generic)
        return c.f16_req ? Path::kF16 : Path::kW11;

    // 7. #10909 gfx12 IQ/IQ4_XS/Q4_K down opt-in (STRATA_PF_FUSED_IQD=1)
    if (c.w12 && c.n_ff_256 && c.iqd_on && is_iq_gu(gu_type) &&
        (is_iq_down(d_type) || d_type == T_IQ4_XS || d_type == T_Q4_K))
        return Path::kW11;

    // 8. Generic gfx11 / gfx12 fused coverage
    const bool gu_cov = is_iq_gu(gu_type) ||
                        (gu_type == T_Q2_0 && c.w12) ||
                        ((gu_type == T_Q4_K || gu_type == T_Q5_K) && (c.kq_on || c.w12));
    if (!gu_cov || !d_cov_generic) return Path::kFallback;
    if (c.w12 && gu_type == T_Q2_0 && d_type == T_Q8_0 && !c.kq_on) return Path::kFallback;
    if (c.w12 && d_type == T_Q8_0 && !c.kq_on && !c.q8d_on) return Path::kFallback;
    if (c.fused_env < 0) {
        const bool def_gu = gu_type == T_IQ3_S || gu_type == T_IQ3_XXS ||
                            (gu_type == T_Q2_0 && c.gfx12_prompt_defaults) ||
                            (c.gfx12_iq2s_def && (gu_type == T_IQ2_S || gu_type == T_IQ4_XS)) ||
                            (c.gfx12_iq2x_def && (gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS));
        if (!def_gu || !c.w12) return Path::kFallback;
    }
    const bool use_f16 = !c.w12 && (c.f16_req || (d_type == T_Q8_0 && c.q8d_f16_def));
    return use_f16 ? Path::kF16 : Path::kW11;
}

}  // namespace strata::prefill::hip_prompt
