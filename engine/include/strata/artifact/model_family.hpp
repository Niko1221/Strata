// include/strata/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// Strata was written for one model (Qwen3.8-Flash-Next, `qwen4exp`).  Qwen3.6-35B-A3B (`qwen35moe`) is a close
// cousin (same tokenizer, the same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims), so the
// reader, the geometry and the layout tables know both.  The ENGINE runs only the families `model_family_runs`
// names; a recognised family it does not run yet is refused with `model_family_not_supported`, not mis-run.
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace strata {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    Hy4Flash,   ///< Hy4-Flash GGUF, with its dedicated official engine path
    Qwen38Dense, ///< Fork engine: Qwen3.8-27B dense (general.architecture=qwen35, 64 trunk layers, no experts)
    Inkling2,    ///< Inkling-2 Mini (general.architecture=inkling2): strata-inkling2 engine by kuraneko1 (_ryu15_, MIT)
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "hy_v4_flash") return ModelFamily::Hy4Flash;
    if (arch == "qwen35") return ModelFamily::Qwen38Dense;  // fork dense Q38
    if (arch == "inkling2" || arch == "inkling2_loop") return ModelFamily::Inkling2;   // strata-inkling2 (kuraneko1, MIT); Sakura GGUF uses inkling2_loop
    return ModelFamily::Unknown;
}

/// The GGUF architecture string (also the metadata key prefix: "<arch>.block_count").
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Hy4Flash:
        return "hy_v4_flash";
    case ModelFamily::Qwen38Dense:
        return "qwen35";
    case ModelFamily::Inkling2:
        return "inkling2";
    default:
        return "";
    }
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "Qwen3.8-Flash-Next";
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    case ModelFamily::Hy4Flash:
        return "Hy4-Flash";
    case ModelFamily::Qwen38Dense:
        return "Qwen3.8-27B dense (fork native CUDA)";
    case ModelFamily::Inkling2:
        return "Inkling-2 Mini (strata-inkling2 by kuraneko1, MIT)";
    default:
        return "an unknown model";
    }
}

/// Whether Flash-Next's engine path runs the family.  Qwen3.6 has an engine path of its own (src/qwen35), which the
/// CUDA and HIP builds of `strata` switch to at the top of main(); the Intel Arc (SYCL) build has none yet, so there
/// (and on Flash-Next's path) the family is refused with `model_family_not_supported`.
inline bool model_family_runs(ModelFamily f) {
    return f == ModelFamily::Qwen4Exp || f == ModelFamily::Qwen38Dense;  // fork Q38 runs on CUDA
}

/// The refusal for a recognised family the engine does not run (empty when it runs it).
inline std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    if (f == ModelFamily::Unknown) return "this is not a model family Strata knows";
    if (f == ModelFamily::Inkling2)
        return "Inkling-2 Mini (architecture 'inkling2') runs on the strata-inkling2 engine "
               "(CUDA + AVX2 hybrid, ported from kuraneko1/Strata, MIT)";
    if (f == ModelFamily::Hy4Flash)
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') needs a build made with -DSTRATA_BUILD_HY4_FLASH=ON; this build does not run it yet. "
               "`strata --families` lists what this build runs";
    return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
           "') runs on the NVIDIA (CUDA) and AMD (HIP) builds of Strata; this build does not run it yet (the Intel "
           "Arc / SYCL port is in development). Use a CUDA or HIP build, or a Qwen3.8-Flash-Next model file";
}

}  // namespace strata
