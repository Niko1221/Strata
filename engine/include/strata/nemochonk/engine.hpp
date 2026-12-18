// include/strata/nemochonk/engine.hpp - the NemoChonk runner: its Config from a GGUF, and `strata`'s entry point.
//
// The forward itself is forward.hpp (GPU-free, header-only); this header adds the metadata mapping and
// declares the CLI/engine path that src/nemochonk/nemochonk_main.cpp implements.  `strata` switches to
// `run` for a nemochonk model when the build defines STRATA_HAVE_NEMOCHONK (the
// STRATA_BUILD_NEMOCHONK option), the same single-engine dispatch style as qwen35 and hy4-flash.

#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/nemochonk/forward.hpp"

#include <string>

namespace strata::nemochonk {

/// Fills `cfg` from a `nemochonk` GGUF's metadata: the geometry (which carries the per-layer masks)
/// and the numeric settings the forward takes from the file.  False with `err` when the guard refuses
/// the file.  Missing optional keys keep the Config defaults.
inline bool config_from_gguf(const strata::GgufFile& meta, Config& cfg, std::string& err) {
    int64_t top_k = 0;
    if (!core::geometry_from_gguf(meta, cfg.g, top_k, err)) return false;
    cfg.top_k = top_k;
    const std::string p = "nemochonk.";
    auto get = [&](const char* key) { return meta.get(p + key); };
    if (const strata::MetaValue* v = get("attention.layer_norm_rms_epsilon")) cfg.rms_eps = (float) v->num();
    if (const strata::MetaValue* v = get("attention.layer_norm_epsilon")) cfg.ln_eps = (float) v->num();
    if (const strata::MetaValue* v = get("attention.indexer.top_k")) cfg.indexer_top_k = (int64_t) v->u;
    if (const strata::MetaValue* v = get("expert_weights_scale")) cfg.routed_scale = (float) v->num();
    if (const strata::MetaValue* v = get("expert_weights_norm")) cfg.weights_norm = v->num() != 0.0;
    if (const strata::MetaValue* v = get("ssm.decay_min")) cfg.decay_min = (float) v->num();
    if (const strata::MetaValue* v = get("router_bias_space")) cfg.router_bias_on_logits = v->s == "logit";
    cfg.g.rms_eps = cfg.rms_eps;
    return true;
}

/// `strata`'s NemoChonk path: the whole command line (the family's own arguments, like qwen35::run).
int run(int argc, char** argv);

}  // namespace strata::nemochonk
