// tests/core/native_merged_test.cpp - the pure row ranges that split llama.cpp's merged qwen4exp tensors into the separate
// names Strata serves natively (native_merged.hpp).  GPU-free by construction: it only reads compiled widths and returns
// integer ranges, so it is the proof for everything about Weg B except the CUDA memcpy/pack glue.  It checks that
// merged_slices mirrors qwen4_split_gguf.py merged_splits() exactly - same target names (block prefix and hyper-connection
// group preserved), same [first, end) output-row ranges summing to the fused ne1 in native_merged.hpp's own order
// (qkv then gate, beta then alpha, down then inject) - and that a file already carrying separate names is refused.
#include "strata/core/native_merged.hpp"

#include <cstdio>
#include <string>

using strata::core::ModelGeometry;
using strata::core::MergedSlice;
using strata::core::merged_slices;
using strata::core::merged_source_rows;
using strata::core::merged_widths;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

// q4_lite's GDN shape: state 128 x k-heads 16 -> conv_channels, value_dim = 128*48 = 6144, beta = value/state = 48.
ModelGeometry geometry() {
    ModelGeometry g;   // defaults are qwen4exp's (state=128,k=16,v=48 -> conv_channels 10240, value_dim 6144)
    g.hc = 4;
    g.hc_lr = 384;     // a multiple of 64 within the geometry_checks range (the fused down+inject width)
    return g;
}

bool is_slice(const ModelGeometry& g, const std::string& name, const std::string& t0, int64_t f0, int64_t e0,
              const std::string& t1, int64_t f1, int64_t e1) {
    MergedSlice out[2];
    if (!merged_slices(g, name, out)) return false;
    return out[0].target == t0 && out[0].first_row == f0 && out[0].end_rows == e0 &&
           out[1].target == t1 && out[1].first_row == f1 && out[1].end_rows == e1;
}

bool refused(const ModelGeometry& g, const std::string& name) {
    MergedSlice out[2];
    return !merged_slices(g, name, out);
}
}  // namespace

int main() {
    const ModelGeometry g = geometry();
    const auto w = merged_widths(g);

    std::printf("1. the compiled widths drive every range (q4_lite GDN shape)\n");
    check(w.qkv == 2 * 128 * 16 + 6144, "attn_qkv width = 2*state*k_heads + value_dim (= ssm_conv_channels)");
    check(w.gate == 6144 && w.beta == 6144 / 128, "gate = value_dim, beta = value_dim/state (v-heads count)");
    check(w.hc_down == 384 && w.hc_inject == 4, "hc down = low_rank, inject = hyper_connection.count");

    std::printf("2. attn_qkv_gate -> qkv [0,qkv) then gate [qkv, qkv+gate), block prefix preserved\n");
    check(is_slice(g, "blk.7.attn_qkv_gate.weight", "blk.7.attn_qkv.weight", 0, w.qkv,
                   "blk.7.attn_gate.weight", w.qkv, w.qkv + w.gate),
          "blk.7.attn_qkv_gate.weight splits to attn_qkv + attn_gate in fused order");

    std::printf("3. ssm_beta_alpha -> beta [0,beta) then alpha [beta,2*beta)\n");
    check(is_slice(g, "blk.12.ssm_beta_alpha.weight", "blk.12.ssm_beta.weight", 0, w.beta,
                   "blk.12.ssm_alpha.weight", w.beta, 2 * w.beta),
          "blk.12.ssm_beta_alpha.weight splits to ssm_beta + ssm_alpha");

    std::printf("4. hc_<group>_down_inject -> down [0,lr) then inject [lr, lr+hc); attn and ffn keep their own names\n");
    check(is_slice(g, "blk.3.hc_attn_down_inject.weight", "blk.3.hc_attn_down.weight", 0, w.hc_down,
                   "blk.3.hc_attn_inject.weight", w.hc_down, w.hc_down + w.hc_inject),
          "hc_attn pair: down then inject on the attn group");
    check(is_slice(g, "blk.9.hc_ffn_down_inject.weight", "blk.9.hc_ffn_down.weight", 0, w.hc_down,
                   "blk.9.hc_ffn_inject.weight", w.hc_down, w.hc_down + w.hc_inject),
          "hc_ffn pair: same ranges but the ffn group's own names (never a shared target)");

    std::printf("5. each split's total output rows equals merged_source_rows for that suffix\n");
    { MergedSlice o[2]; merged_slices(g, "blk.0.attn_qkv_gate.weight", o);
      check(o[1].end_rows == merged_source_rows(g, "attn_qkv_gate"), "attn fused rows = qkv + gate"); }
    { MergedSlice o[2]; merged_slices(g, "blk.0.ssm_beta_alpha.weight", o);
      check(o[1].end_rows == merged_source_rows(g, "ssm_beta_alpha"), "beta/alpha fused rows = 2*beta"); }
    { MergedSlice o[2]; merged_slices(g, "blk.0.hc_attn_down_inject.weight", o);
      check(o[1].end_rows == merged_source_rows(g, "hc_attn_down_inject"), "down/inject fused rows = low_rank + count"); }

    // an absolute literal (not derived from the functions under test) so a shared bug in both cannot pass silently:
    check(merged_source_rows(g, "attn_qkv_gate") == 2 * 128 * 16 + 6144 + 6144,
          "merged_source_rows(attn_qkv_gate) = qkv(=qgate+k+value_dim) + gate as a literal");
    check(merged_source_rows(g, "ssm_beta_alpha") == 2 * (6144 / 128), "merged_source_rows(ssm_beta_alpha) = 2*beta as a literal");
    // the fallback branch: any other suffix returns the hyper-connection down+inject width.
    check(merged_source_rows(g, "hc_ffn_down_inject") == 384 + 4 && merged_source_rows(g, "whatever_else") == 384 + 4,
          "unknown/fallback suffix -> hc down+inject width (literal)");

    std::printf("6. a file already carrying separate names is refused (falls through to the per-tensor path)\n");
    for (const char* n : {"blk.7.attn_qkv.weight", "blk.7.attn_gate.weight", "blk.12.ssm_beta.weight",
                          "blk.12.ssm_alpha.weight", "blk.9.hc_ffn_inject.weight",
                          "blk.3.hc_attn_down.weight", "output_hc_down.weight", "token_embd.weight", ""}) {
        check(refused(g, n), std::string("refuses ") + (*n ? n : "<empty>"));
    }

    // the contiguous whole-row property that makes serving byte-exact (native_mmvq_weight_bytes is linear in ne1): a part's
    // row count times one source row equals its slice, and the two parts tile [0, fused) with no gap or overlap.
    std::printf("7. the two parts tile the fused rows exactly (whole-row slices, byte-exact)\n");
    { MergedSlice o[2]; merged_slices(g, "blk.5.attn_qkv_gate.weight", o);
      check(o[0].first_row == 0 && o[1].end_rows - o[0].end_rows == w.gate && o[0].end_rows == o[1].first_row,
            "attn: [0,qkv) and [qkv,qkv+gate) are adjacent with no gap or overlap"); }

    std::printf(g_fail ? "native_merged_test: %d FAILED\n" : "native_merged_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
