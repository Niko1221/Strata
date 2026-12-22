// Xing4.0-29B-A4B's rotary scaling, resolved from the geometry into the engine's one YaRN configuration.
//
// The file carries the full YaRN key set (`xing4_0.rope.scaling.*`): type "yarn", factor 64 over the trained
// 4096 positions, the reference's betas (32 / 1), freq_base 1e4 and yarn_log_multiplier 0.1.  The kernel math
// already lives in strata/kernels/rope_scaling.hpp; this header only decides HOW the model's numbers reach it.
//
// THE MAGNITUDE CORRECTION IS APPLIED ONCE, IN THE ROTATION.  HuggingFace's Xing4 code multiplies cos/sin by
// `attention_factor = 1.0` and the attention scale by `mscale_all_dim^2`; llama.cpp equivalently folds
// `1 + 0.1*ln(factor)` into cos/sin.  Strata takes the llama.cpp form: `RopeScaling` with ext_factor 1 folds
// mscale into every rotated pair, and the qk scale stays `1/sqrt(qk_head_dim)`.  Doing both would square it
// twice (logits x4).  See docs/XING4_STRATA_PORT_PLAN.md §6.4.4.
//
// THE 0.1 IS THE REFERENCE'S CONSTANT, NOT A KNOB.  HuggingFace's `yarn_get_mscale` hardcodes 0.1
// (`modeling_xing4_0.py:327-330`), and the GGUF agrees (`yarn_log_multiplier = 0.1`).  The engine's shared
// YaRN helper also hardcodes it, so a file carrying another multiplier is refused here instead of silently
// running the wrong temperature.  Generalising the helper is a separate change (it touches every analytic
// rope kernel); Xing4 does not need it.
#pragma once

#include <string>

#include "strata/kernels/rope_scaling.hpp"
#include "strata/xing4_gguf/geometry.hpp"

namespace strata::xing4_0 {

/// Fill `out` with the model's YaRN configuration (type YaRN, factor 64, orig_ctx 4096, full correction,
/// mscale folded into cos/sin). Returns "" on success, else why the geometry cannot be run with the shared
/// helper. `read_geometry()` already ran the architecture guard, so this repeats only the checks the rope
/// path itself cares about (and the ones the guard deliberately keeps broad: the log multiplier's value).
std::string make_rope_scaling(const Geometry& g, kernels::RopeScaling& out);

}  // namespace strata::xing4_0
