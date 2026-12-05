// include/strata/artifact/fused_split.hpp - the tensor pairs Qwen4exp stores fused into one GGUF tensor.
//
// The canonical layout (core/family_layout.hpp) names these separately:
//
//   blk.N.attn_qkv_gate.weight    = attn_qkv | attn_gate          (GDN layers only)
//   blk.N.ssm_beta_alpha.weight   = ssm_beta | ssm_alpha          (GDN layers only)
//   blk.N.hc_attn_down_inject.weight = hc_attn_down | hc_attn_inject   (every layer)
//   blk.N.hc_ffn_down_inject.weight  = hc_ffn_down  | hc_ffn_inject    (every layer)
//
// Every split is along the slow axis (GGUF dim 1, the row axis), so each part is a contiguous byte range of
// the fused payload and no kernel needs a stride.  A reader that exposes the two canonical names as views of
// the fused bytes lets the engine run a Qwen4 file without rewriting 28 GB of GGUF.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::artifact {

struct FusedPart {
    std::string name;      ///< the canonical tensor's name (the file's prefix, the split suffix)
    uint64_t first_row = 0;///< the first row (GGUF dim 1) this part covers
    uint64_t rows = 0;     ///< how many rows
};

/// The two canonical parts of a fused tensor, in file order.  Returns 2 when `name` is one of the fused
/// tensors, else 0.  `shape` is GGUF order (shape[0] is the contiguous dimension).  The split points follow
/// the compiled geometry: attn_qkv is ssm_conv_channels = 2 * ssm_value_dim (k_heads 16, v_heads 32), the two
/// SSM gates are equal halves, and the hyper-connection inject rows are the last `hc` (4) of `hc_lr + hc`.
inline int fused_parts(const std::string& name, const std::vector<uint64_t>& shape, FusedPart out[2]) {
    if (shape.size() != 2 || shape[0] == 0 || shape[1] < 2) return 0;
    const uint64_t rows = shape[1];
    auto stem = [&](const std::string& suffix, std::string& base) {
        if (name.size() <= suffix.size() ||
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
            return false;
        base = name.substr(0, name.size() - suffix.size());
        return true;
    };
    std::string b;
    if (stem("attn_qkv_gate.weight", b)) {
        if (rows % 3) return 0;                       // 12288 = 8192 + 4096
        const uint64_t qkv = rows / 3 * 2;
        out[0] = {b + "attn_qkv.weight", 0, qkv};
        out[1] = {b + "attn_gate.weight", qkv, rows - qkv};
        return 2;
    }
    if (stem("ssm_beta_alpha.weight", b)) {
        if (rows % 2) return 0;
        out[0] = {b + "ssm_beta.weight", 0, rows / 2};
        out[1] = {b + "ssm_alpha.weight", rows / 2, rows / 2};
        return 2;
    }
    for (const char* which : {"hc_attn", "hc_ffn"}) {
        if (stem(std::string(which) + "_down_inject.weight", b)) {
            if (rows <= 4) return 0;                  // hc_lr + hc, hc = 4
            out[0] = {b + which + "_down.weight", 0, rows - 4};
            out[1] = {b + which + "_inject.weight", rows - 4, 4};
            return 2;
        }
    }
    return 0;
}

}  // namespace strata::artifact
