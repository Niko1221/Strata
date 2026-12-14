// include/strata/core/native_merged.hpp - the row ranges that split llama.cpp's merged qwen4exp tensors into the
// separate names Strata serves natively. Single source of truth: it mirrors terminal/tools/qwen4_split_gguf.py exactly,
// so a GGUF served through NativeDense slices identically to the offline trunk-view tool (byte-exact quant rows).
//
// llama.cpp fuses along the output dimension (GGUF ne1) in `create_merged` order: qkv then gate, beta then alpha,
// down then inject. A quantized row is self-contained (Q8_0/Q5_K/Q4_K/IQ4_XS block along ne0), so each part is a
// contiguous run of whole source rows - never a re-quantization. These are the ranges for one GDN block; full
// attention blocks already carry attn_q/k/v/output separately and are not merged.
#pragma once

#include "strata/core/geometry.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace strata::core {

// Output-row width of each strata projection on a GDN block, from the compiled geometry. These are the same products
// family_layout uses for ssm_conv_channels/inner_size, so serving natively and packing offline cannot drift apart.
struct MergedWidths {
    int64_t qkv;     // attn_qkv   = 2*state*k_heads + value_dim (== ModelGeometry::ssm_conv_channels)
    int64_t gate;    // attn_gate  = value_dim
    int64_t beta;    // ssm_beta/alpha each = value_dim / state (= v-heads count)
    int64_t hc_down; // hc_*_down  = hyper_connection.low_rank
    int64_t hc_inject; // hc_*_inject = hyper_connection.count
};

inline MergedWidths merged_widths(const ModelGeometry& g) {
    return MergedWidths{g.ssm_conv_channels, g.ssm_value_dim, g.ssm_value_dim / g.ssm_state_size,
                        g.hc_lr, g.hc};
}

// One canonical tensor a fused GGUF tensor splits into, named exactly as Strata's WeightTable holds it and carrying its
// output-row range in the source (GGUF ne1). The block prefix and ".weight" tail are copied from the source name.
struct MergedSlice {
    std::string target;   // separate name served natively: "blk.7.attn_qkv.weight", "blk.7.hc_ffn_inject.weight", ...
    int64_t first_row;     // inclusive, in output (ne1) rows of the fused source tensor
    int64_t end_rows;      // exclusive
};

// The two separate tensors one merged qwen4exp GGUF tensor becomes, as byte-exact whole-row slices. Returns false for any
// name that is not one of llama.cpp's three merges (a file already carrying the separate names, or an unrelated tensor), so
// callers fall through to their existing per-tensor path untouched.  The ranges mirror qwen4_split_gguf.py merged_splits()
// line-for-line - qkv then gate, beta then alpha, down then inject - and each part is a contiguous run of whole source rows:
// a quantized row blocks along ne0 only (Q8_0/Q5_K/Q4_K/IQ4_XS), so no re-quantization is involved.  Keeping the block
// prefix means the attn and ffn hyper-connection pairs land on their own separate names, not a shared one.
inline bool merged_slices(const ModelGeometry& g, const std::string_view name, MergedSlice out[2]) {
    auto ends = [&](std::string_view suffix) { return name.size() >= suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0; };
    // the source name with `suffix` removed from its end (the shared "blk.<l>.<...>_" stem before the replaced tail).
    auto without = [&](std::string_view suffix) { return std::string(name.substr(0, name.size() - suffix.size())); };

    const MergedWidths w = merged_widths(g);
    if (ends("attn_qkv_gate.weight")) {
        const std::string pre = without("attn_qkv_gate.weight");   // "blk.<l>."
        out[0] = {pre + "attn_qkv.weight", 0, w.qkv};
        out[1] = {pre + "attn_gate.weight", w.qkv, w.qkv + w.gate};
    } else if (ends("ssm_beta_alpha.weight")) {
        const std::string pre = without("ssm_beta_alpha.weight");   // "blk.<l>."
        out[0] = {pre + "ssm_beta.weight", 0, w.beta};
        out[1] = {pre + "ssm_alpha.weight", w.beta, 2 * w.beta};
    } else if (ends("down_inject.weight")) {   // hc_attn_down_inject / hc_ffn_down_inject: pre keeps the group ("hc_attn_"|"hc_ffn_")
        const std::string pre = without("down_inject.weight");       // "blk.<l>.hc_<attn|ffn>_"
        out[0] = {pre + "down.weight", 0, w.hc_down};
        out[1] = {pre + "inject.weight", w.hc_down, w.hc_down + w.hc_inject};
    } else {
        return false;
    }
    return true;
}

// The total output rows llama.cpp must have fused for each merged name; a source tensor whose ne1 differs is not the
// layout this split expects (a different geometry or an already-split file) and must be refused, never silently sliced.
inline int64_t merged_source_rows(const ModelGeometry& g, const char* suffix) {
    const MergedWidths w = merged_widths(g);
    if (std::string_view(suffix).find("attn_qkv_gate") != std::string_view::npos) return w.qkv + w.gate;
    if (std::string_view(suffix).find("ssm_beta_alpha") != std::string_view::npos) return 2 * w.beta;
    // hc_attn_down_inject / hc_ffn_down_inject share the down+inject width.
    return w.hc_down + w.hc_inject;
}

}  // namespace strata::core
