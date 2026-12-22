// engine/tests/xing4_gguf/geometry_test.cpp - Xing4.0's geometry from synthetic `xing4_0.*` metadata: the scalar
// head count is expanded to one layer per block, the two dense blocks and the MTP draft are placed, and the
// YaRN / mHC / standard-MoE fields reach the forward path. No model, no GPU.
#include "../core/gguf_fixture.hpp"

#include "strata/xing4_gguf/expert_cache.hpp"
#include "strata/xing4_gguf/geometry.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using fixture::Kv;

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    std::printf("  %-84s %s\n", label.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::vector<Kv> keys() {
    return {
        fixture::str("general.architecture", "xing4_0"),
        fixture::u32("xing4_0.block_count", 41),
        fixture::u32("xing4_0.nextn_predict_layers", 1),
        fixture::u32("xing4_0.leading_dense_block_count", 2),
        fixture::u32("xing4_0.embedding_length", 3584),
        fixture::u32("xing4_0.feed_forward_length", 9216),
        fixture::u32("xing4_0.context_length", 262144),
        fixture::u32("xing4_0.vocab_size", 131072),
        fixture::u32("xing4_0.attention.head_count", 32),
        fixture::u32("xing4_0.attention.head_count_kv", 1),
        fixture::u32("xing4_0.attention.q_lora_rank", 768),
        fixture::u32("xing4_0.attention.kv_lora_rank", 512),
        fixture::u32("xing4_0.attention.key_length", 576),
        fixture::u32("xing4_0.attention.value_length", 512),
        fixture::u32("xing4_0.attention.key_length_mla", 192),
        fixture::u32("xing4_0.attention.value_length_mla", 128),
        fixture::u32("xing4_0.rope.dimension_count", 64),
        fixture::f32("xing4_0.rope.freq_base", 10000.0f),
        fixture::str("xing4_0.rope.scaling.type", "yarn"),
        fixture::f32("xing4_0.rope.scaling.factor", 64.0f),
        fixture::u32("xing4_0.rope.scaling.original_context_length", 4096),
        fixture::f32("xing4_0.rope.scaling.yarn_beta_fast", 32.0f),
        fixture::f32("xing4_0.rope.scaling.yarn_beta_slow", 1.0f),
        fixture::f32("xing4_0.rope.scaling.yarn_log_multiplier", 0.1f),
        fixture::f32("xing4_0.attention.layer_norm_rms_epsilon", 1e-6f),
        fixture::u32("xing4_0.expert_count", 64),
        fixture::u32("xing4_0.expert_used_count", 4),
        fixture::u32("xing4_0.expert_feed_forward_length", 1024),
        fixture::u32("xing4_0.expert_shared_count", 1),
        fixture::u32("xing4_0.expert_gating_func", 2),
        fixture::f32("xing4_0.expert_weights_scale", 2.0f),
        fixture::u32("xing4_0.expert_weights_norm", 1),
        fixture::u32("xing4_0.hyper_connection.count", 4),
        fixture::u32("xing4_0.hyper_connection.sinkhorn_iterations", 20),
        fixture::f32("xing4_0.hyper_connection.epsilon", 1e-6f),
        fixture::u32("tokenizer.ggml.eos_token_id", 2),
        fixture::u32("tokenizer.ggml.eot_token_id", 2),
    };
}

bool replace(std::vector<Kv>& kv, const Kv& with) {
    for (Kv& k : kv)
        if (k.key == with.key) {
            k = with;
            return true;
        }
    return false;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-xing4-geom-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

}  // namespace

int main() {
    TempDir dir;
    const fs::path path = dir.path / "xing4.gguf";
    fixture::write(path, keys(), {});
    const strata::GgufFile f(path.string());

    strata::xing4_0::Geometry g;
    const std::string err = strata::xing4_0::read_geometry(f, g, 0);
    check(err.empty(), "read_geometry accepts the real metadata");
    check(g.block_count == 41 && g.trunk_blocks == 40 && g.n_mtp_blocks == 1, "41 blocks = 40 trunk + 1 draft");
    check(g.dense_blocks == 2 && g.dense_ff == 9216, "two dense blocks of 9216");
    check(g.hidden_dim == 3584 && g.vocab_size == 131072, "hidden and vocabulary");
    check(g.hc_mult == 4 && g.hc_width() == 14336, "four residual streams, 14336 wide");
    check(g.hc_magnitude == 2.0f, "the post gate takes the reference's constant 2");
    check(g.sinkhorn_iters == 20, "20 Sinkhorn rounds");
    check(g.hc_clamp_min == -30.0f && g.hc_clamp_max == 30.0f, "comb logits clamp to the reference's -30..30");
    check(g.expert_dim == 0, "experts read the hidden state directly (standard MoE marker)");
    check(g.n_experts == 64 && g.top_k == 4 && g.expert_ff == 1024 && g.n_shared_experts == 1, "64 experts, top-4, ff 1024, one shared");
    check(g.routed_scale == 2.0f && g.routed_scale_normalized, "routed weights are normalised then scaled by 2");
    check(g.gating_func == 2 && g.swiglu_clamp == 0, "sigmoid gating and no SwiGLU clamp");
    check(g.q_lora_rank == 768 && g.kv_lora_rank == 512 && g.qk_head_dim == 192 && g.v_head_dim == 128,
          "MLA widths");
    check(g.kv_a_width == 576 && g.kv_a_width == g.kv_lora_rank + g.rope_dim, "one shared key of 512 + 64");
    check(g.rope_theta_sparse == 10000.0f && g.rope_theta_sliding == g.rope_theta_sparse, "rope theta 1e4");
    check(g.rope_factor == 64 && g.rope_orig_ctx == 4096 && g.rope_beta_fast == 32 && g.rope_beta_slow == 1 &&
              g.rope_log_multiplier > 0.09 && g.rope_log_multiplier < 0.11,
          "YaRN x64 over the trained 4096 window");
    check(g.sliding_window == 0 && g.idx_heads == 0 && g.engram_tables.empty(), "no window, indexer or Engram");
    check(g.stop_tokens.size() == 1 && g.stop_tokens[0] == 2 && g.eos_token_id == 2, "eos/eot is the one stop token");
    check(g.max_context == 262144, "no clamp takes the file's context_length");

    check(g.layers.size() == 41, "one layer entry per block");
    bool all_full = true;
    for (const auto& s : g.layers) all_full = all_full && s.attention == strata::xing4_0::Attention::Full && !s.has_indexer && s.engram_table == -1;
    check(all_full, "every block is full attention with no indexer or Engram");
    check(g.layers[0].expert_ordinal == -1 && g.layers[1].expert_ordinal == -1, "blocks 0-1 carry the dense FFN");
    check(g.layers[2].expert_ordinal == 0 && g.layers[39].expert_ordinal == 37, "blocks 2-39 take expert ordinals 0-37");
    check(g.layers[40].is_mtp && g.layers[40].expert_ordinal == 38 && !g.layers[40].has_indexer,
          "block 40 is the MTP draft with the last expert ordinal");
    check(g.n_expert_ordinals() == 39, "39 expert ordinals (2 dense of 41)");
    check(g.layers[0].n_heads == 32 && g.layers[40].n_heads == 32, "the scalar head count reaches every block");

    strata::xing4_0::Geometry clamped;
    check(strata::xing4_0::read_geometry(f, clamped, 32768).empty() && clamped.max_context == 32768,
          "a smaller max_context clamps the run");

    const std::string text = strata::xing4_0::describe(g);
    check(text.find("all full attention") != std::string::npos && text.find("Sinkhorn 20") != std::string::npos,
          "describe() states the full attention and the Sinkhorn rounds");

    // The expert arena is addressed as slot * stride; 48 slots must stay inside the arena exactly like 32.
    const strata::xing4_0::ExpertArenaLayout a32 = strata::xing4_0::expert_arena_layout(1000, 2000, 3000, 32);
    const strata::xing4_0::ExpertArenaLayout a48 = strata::xing4_0::expert_arena_layout(1000, 2000, 3000, 48);
    check(a48.slots == 48 && a48.up_at == 48128 && a48.down_at == 144128 && a48.arena_bytes == 288256 &&
              a48.arena_bytes > a32.arena_bytes,
          "48-slot expert arena grows every section and stays 256-byte aligned");
    const strata::xing4_0::ExpertSlotOffset s47 = strata::xing4_0::expert_slot_offset(a48, 47);
    check(s47.gate == 47000 && s47.up == a48.up_at + 94000 && s47.down == a48.down_at + 141000,
          "slot 47 addresses the last gate/up/down expert inside the 48-slot arena");
    const std::uint64_t mib = 1024ull * 1024ull;
    check(strata::xing4_0::auto_expert_cache_slots(12ull * 1024 * mib, 2ull * 1024 * mib, 6ull * mib, 39) == 43,
          "auto sizing uses the free VRAM, reserve and routed-layer count");
    check(strata::xing4_0::auto_expert_cache_slots(1ull * 1024 * mib, 2ull * 1024 * mib, 6ull * mib, 39) == 32,
          "auto sizing floors at the 32-slot safe default");
    check(strata::xing4_0::auto_expert_cache_slots(64ull * 1024 * mib, 2ull * 1024 * mib, 6ull * mib, 39) == 64,
          "auto sizing caps at the model's 64 experts");
    check(strata::xing4_0::auto_expert_cache_slots(12ull * 1024 * mib, 2ull * 1024 * mib, 0, 39) == 0,
          "auto sizing refuses a zero slot size");

    std::vector<Kv> bad = keys();
    replace(bad, fixture::f32("xing4_0.rope.scaling.factor", 1.0f));
    const fs::path bad_path = dir.path / "bad.gguf";
    fixture::write(bad_path, bad, {});
    const strata::GgufFile bad_file(bad_path.string());
    strata::xing4_0::Geometry bad_g;
    const std::string bad_err = strata::xing4_0::read_geometry(bad_file, bad_g, 0);
    check(bad_err.find("guard:") == 0 && bad_err.find("rope.scaling.factor") != std::string::npos,
          "a file the guard refuses is refused before any field is read");

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "ok", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
