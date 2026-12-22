// src/xing4_gguf/rope.cpp - Xing4.0's YaRN keys -> the engine's RopeScaling.
#include "strata/xing4_gguf/rope.hpp"

#include <cmath>
#include <string>

namespace strata::xing4_0 {
namespace {

// HuggingFace's yarn_get_mscale and the engine's shared YaRN helper both use this coefficient.
constexpr double kReferenceLogMultiplier = 0.1;

bool near(double a, double b) { return std::fabs(a - b) <= 1e-6 * (1.0 + std::fabs(b)); }

}  // namespace

std::string make_rope_scaling(const Geometry& g, kernels::RopeScaling& out) {
    out = kernels::RopeScaling{};

    if (g.rope_dim <= 0 || g.rope_dim % 2 != 0)
        return "rope.dimension_count " + std::to_string(g.rope_dim) + " is not a positive even count";
    if (!(g.rope_theta_sparse > 1.0))
        return "rope.freq_base " + std::to_string(g.rope_theta_sparse) + " is not above 1";
    if (!(g.rope_factor > 1.0))
        return "rope.scaling.factor " + std::to_string(g.rope_factor) + " must be above 1 for YaRN";
    if (!(g.rope_orig_ctx >= 1.0))
        return "rope.scaling.original_context_length " + std::to_string(g.rope_orig_ctx) + " is not a context length";
    if (!(g.rope_beta_fast > 0.0) || !(g.rope_beta_slow > 0.0) || !(g.rope_beta_slow < g.rope_beta_fast))
        return "the YaRN betas must be positive with beta_slow < beta_fast";
    if (!near(g.rope_log_multiplier, kReferenceLogMultiplier))
        return "rope.scaling.yarn_log_multiplier " + std::to_string(g.rope_log_multiplier) +
               " is not the reference's 0.1; the shared YaRN helper folds that constant into cos/sin";

    out.type = kernels::RopeScalingType::YaRN;
    out.freq_base = g.rope_theta_sparse;
    out.factor = g.rope_factor;
    out.freq_scale_in = 0.0;  // resolve to 1/factor
    out.orig_ctx = g.rope_orig_ctx;
    out.ext_factor = 1.0;     // full YaRN: extrapolate high pairs, interpolate low ones, blend between
    out.attn_factor = 1.0;    // raw knob; the magnitude is decided by mscale_in_rope
    // Xing4's Hugging Face reference sets mscale == mscale_all_dim == 1, so its yarn init returns
    // attention_factor = 1 (cos/sin carry no magnitude) and `self.scaling` carries mscale(factor)^2. Follow the
    // reference: the forward pass multiplies kq_scale by mscale^2 (see forward.cu).
    out.mscale_in_rope = false;
    out.beta_fast = g.rope_beta_fast;
    out.beta_slow = g.rope_beta_slow;

    if (const char* bad = kernels::rope_scaling_invalid(out)) return bad;
    return {};
}

}  // namespace strata::xing4_0
