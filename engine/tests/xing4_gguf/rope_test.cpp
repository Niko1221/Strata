// engine/tests/xing4_gguf/rope_test.cpp - Xing4.0's YaRN keys resolved into RopeScaling, and the rotation they
// produce held against the HuggingFace reference.  No model, no GPU: the shared helper is header-only.
//
// The expected cos/sin below were produced in float64 from modeling_xing4_0.py's formulas and rounded to
// float32 in the same order the helper uses (freq_scale * theta, ramp mix, cosf/sinf, times mscale).  The
// final check pins the equivalence that matters: folding mscale into cos/sin gives the same q.k as HF's
// unscaled rotation times mscale^2 (HF puts it on the attention scale instead), so it must be applied once.
//
// LARGE ANGLES.  The expected theta uses a float64 inv_freq - the table path's convention.  HuggingFace keeps
// inv_freq in float32, so at pos 4096 / pair 5 (angle ~971) its cos differs from these goldens by ~4.6e-5;
// verify_hf_reference.py scales its tolerance with the angle.  The engine must pick ONE precision for prefill
// and decode (see docs/XING4_STRATA_PORT_PLAN.md §6.5-B-9).
#include "strata/kernels/rope_scaling.hpp"
#include "strata/xing4_gguf/rope.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    std::printf("  %-84s %s\n", label.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool close_to(double got, double want, double tol) {
    return std::fabs(got - want) <= tol * (1.0 + std::fabs(want));
}

strata::xing4_0::Geometry real_geometry() {
    strata::xing4_0::Geometry g;
    g.rope_dim = 64;
    g.rope_theta_sparse = 10000.0f;
    g.rope_theta_sliding = g.rope_theta_sparse;
    g.rope_factor = 64.0;
    g.rope_orig_ctx = 4096.0;
    g.rope_beta_fast = 32.0;
    g.rope_beta_slow = 1.0;
    g.rope_log_multiplier = 0.1;
    return g;
}

}  // namespace

int main() {
    using strata::kernels::RopeScaling;
    using strata::kernels::RopeScalingType;

    const strata::xing4_0::Geometry g = real_geometry();
    RopeScaling sc;
    const std::string err = strata::xing4_0::make_rope_scaling(g, sc);
    check(err.empty(), "the real Xing4 rope keys resolve");
    check(sc.type == RopeScalingType::YaRN, "type is YaRN");
    check(close_to(sc.freq_base, 10000.0, 1e-12), "freq_base is 1e4");
    check(close_to(sc.factor, 64.0, 1e-12), "factor is 64");
    check(close_to(sc.freq_scale(), 1.0 / 64.0, 1e-12), "freq_scale resolves to 1/64");
    check(close_to(sc.orig_ctx, 4096.0, 1e-12), "orig_ctx is the trained 4096");
    check(close_to(sc.ext_factor, 1.0, 1e-12) && close_to(sc.attn_factor, 1.0, 1e-12), "full correction, raw attn factor 1");
    check(close_to(sc.beta_fast, 32.0, 1e-12) && close_to(sc.beta_slow, 1.0, 1e-12), "betas 32 / 1");

    double cd[2];
    sc.corr_dims(64, cd);
    check(close_to(cd[0], 10.0, 1e-12) && close_to(cd[1], 23.0, 1e-12),
          "correction window is pairs 10..23 (floor/ceil of the reference's corr dims)");

    const double ms = sc.mscale();
    check(close_to(ms, 1.0 + 0.1 * std::log(64.0), 1e-12) && close_to(ms, 1.4158883083359672, 1e-12),
          "mscale is 1 + 0.1*ln(64) = 1.4158883");

    const strata::kernels::RopeKernelArgs a = sc.kernel_args(64);
    check(close_to(a.freq_scale, 1.0f / 64.0f, 1e-6), "kernel freq_scale 1/64");
    check(close_to(a.corr_low, 10.0f, 1e-6) && close_to(a.corr_high, 23.0f, 1e-6), "kernel correction window 10..23");
    check(close_to(a.ext_factor, 1.0f, 1e-6) && close_to(a.attn_factor, 1.0f, 1e-6), "kernel ext/attn factors 1");
    // Hugging Face's Xing4 config sets mscale == mscale_all_dim, so its cos/sin carry 1.0 and the score carries
    // mscale^2. The kernel args must say so, or the fold would apply the magnitude twice (or not at all).
    check(!sc.mscale_in_rope, "the Xing4 reference magnitude rides on the attention scale, not on cos/sin");
    check(a.magnitude == 0, "kernel args say cos/sin carry no magnitude");

    // The ramp itself, shared with the reference's linear_ramp_factor.
    check(close_to(strata::kernels::rope_yarn_ramp(10, 23, 5), 1.0, 1e-7), "pair 5 extrapolates (ramp 1)");
    check(close_to(strata::kernels::rope_yarn_ramp(10, 23, 15), 0.615384578704834, 1e-7), "pair 15 blends (0.61538)");
    check(close_to(strata::kernels::rope_yarn_ramp(10, 23, 20), 0.23076921701431274, 1e-7), "pair 20 blends (0.23077)");
    check(close_to(strata::kernels::rope_yarn_ramp(10, 23, 25), 0.0, 1e-7), "pair 25 interpolates (ramp 0)");

    struct Sample {
        int pos;
        int pair;
        double cos;
        double sin;
        const char* label;
    };
    // float32 values from the reference formulas (see the file header).
    const Sample samples[] = {
        {0, 0, 1.4158883094787598, 0.0, "pos 0 / pair 0: cos is mscale, sin is 0"},
        {1, 16, 1.4158672094345093, 0.007726083509624004, "pos 1 / pair 16: blended angle"},
        {100, 16, 1.2102704048156738, 0.7348369359970093, "pos 100 / pair 16: blended angle"},
        {4096, 5, -1.1976838111877441, -0.7551776170730591, "pos 4096 / pair 5: extrapolated pair"},
        {4096, 16, -1.325313687324524, -0.49828052520751953, "pos 4096 / pair 16: blended pair"},
        {4096, 20, -1.4158811569213867, -0.004489176440984011, "pos 4096 / pair 20: blended pair"},
        {1024, 31, 1.415885090827942, 0.0030209857504814863, "pos 1024 / pair 31: interpolated pair"},
    };
    for (const Sample& s : samples) {
        const double inv = std::pow((double) g.rope_theta_sparse, -2.0 * (double) s.pair / (double) g.rope_dim);
        const float theta_extrap = (float) ((double) s.pos * inv);
        float c = 0, sn = 0;
        strata::kernels::rope_scaled_angle(theta_extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor,
                                           a.attn_factor, s.pair, c, sn);
        check(close_to(c, s.cos, 2e-6) && close_to(sn, s.sin, 2e-6), s.label);
    }
    // The magnitude-free form is exactly the plain rotation: cos/sin of the blended angle with 1.0 in front.
    {
        const int pos = 100, pair = 16;
        const double inv = std::pow((double) g.rope_theta_sparse, -2.0 * (double) pair / (double) g.rope_dim);
        const double extrap = (double) pos * inv;
        const double interp = sc.freq_scale() * extrap;
        const double mix = (double) strata::kernels::rope_yarn_ramp(a.corr_low, a.corr_high, pair);
        const double angle = interp * (1.0 - mix) + extrap * mix;
        float c = 0, sn = 0;
        strata::kernels::rope_scaled_angle((float) extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor,
                                           a.attn_factor, pair, c, sn, false);
        check(close_to(c, std::cos(angle), 2e-6) && close_to(sn, std::sin(angle), 2e-6),
              "magnitude off: cos/sin are the plain blended angles");
        strata::kernels::rope_scaled_angle((float) extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor,
                                           a.attn_factor, pair, c, sn, true);
        check(close_to(c, std::cos(angle) * ms, 2e-6), "magnitude on: the same angle times mscale");
    }

    // HF equivalence: our folded rotation must equal HF's unscaled rotation with the q.k product times mscale^2.
    {
        const int pos = 4096, pair = 16;
        const double inv = std::pow((double) g.rope_theta_sparse, -2.0 * (double) pair / (double) g.rope_dim);
        const double extrap = (double) pos * inv;
        const double interp = sc.freq_scale() * extrap;
        const double mix = (double) strata::kernels::rope_yarn_ramp(a.corr_low, a.corr_high, pair);
        const double angle = interp * (1.0 - mix) + extrap * mix;
        const double c_hf = std::cos(angle), s_hf = std::sin(angle);

        const double q1 = 0.37, q2 = -0.81, k1 = 0.53, k2 = 0.19;
        const double qh1 = q1 * c_hf - q2 * s_hf, qh2 = q2 * c_hf + q1 * s_hf;
        const double kh1 = k1 * c_hf - k2 * s_hf, kh2 = k2 * c_hf + k1 * s_hf;
        const double hf_dot = qh1 * kh1 + qh2 * kh2;

        float c = 0, sn = 0;
        strata::kernels::rope_scaled_angle((float) extrap, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor,
                                           a.attn_factor, pair, c, sn);
        const double qo1 = q1 * c - q2 * sn, qo2 = q2 * c + q1 * sn;
        const double ko1 = k1 * c - k2 * sn, ko2 = k2 * c + k1 * sn;
        const double ours = qo1 * ko1 + qo2 * ko2;
        check(close_to(ours, hf_dot * ms * ms, 1e-4),
              "folded rotation == HF rotation x mscale^2 (the correction is applied once)");
    }

    // Refusals: values the shared helper cannot honour, or that are not this model's rope.
    {
        RopeScaling bad;
        strata::xing4_0::Geometry b = real_geometry();
        b.rope_log_multiplier = 0.07;
        const std::string e1 = strata::xing4_0::make_rope_scaling(b, bad);
        check(!e1.empty() && e1.find("yarn_log_multiplier") != std::string::npos, "another log multiplier is refused");

        b = real_geometry();
        b.rope_factor = 1.0;
        check(!strata::xing4_0::make_rope_scaling(b, bad).empty(), "factor 1 is refused (nothing to correct)");

        b = real_geometry();
        b.rope_dim = 63;
        check(!strata::xing4_0::make_rope_scaling(b, bad).empty(), "an odd rope dimension count is refused");

        b = real_geometry();
        b.rope_beta_slow = 40.0;
        check(!strata::xing4_0::make_rope_scaling(b, bad).empty(), "beta_slow above beta_fast is refused");

        b = real_geometry();
        b.rope_orig_ctx = 0.0;
        check(!strata::xing4_0::make_rope_scaling(b, bad).empty(), "a zero trained context is refused");
    }

    std::printf("xing4 rope: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
