// tests/core/model_family_test.cpp - the model families (NEW-MODELS-PLAN.md T0) on synthetic GGUFs: no model, no GPU.
//
//   * the architecture guard accepts qwen4exp and qwen35moe and refuses anything else; the engine's guard refuses
//     qwen35moe with "not ... yet" (no engine path for Qwen3.6 before T1);
//   * geometry_from_gguf reads Qwen3.6-35B-A3B's real metadata values (hidden 2048, 40 + 1 MTP layers, 32 GDN V
//     heads, conv 8192, no hyper-connections, no indexer) and Flash-Next's as exactly the compiled defaults;
//   * the layout tables, on tiny files of either family: a complete file passes, a wrong shape, a missing tensor
//     and (qwen35moe) a tensor the table does not name are refused, naming the tensor.
//
// `model_family_test --real SHARD`: the same view of a real model (headers only): family, geometry, the kernels'
// verdict and the layout check over every shard.
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-model-family-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;
const uint32_t F32 = 0;

struct Dims {
    uint64_t block_count, embd, heads, heads_kv, key_len, experts, used, ff, ff_sh, conv, state, groups, v_heads,
        inner, interval, nextn, hc, hc_lr, idx_heads, idx_key;
};
// Qwen3.6-35B-A3B (unsloth/Qwen3.6-35B-A3B-MTP-GGUF, every quant) and Qwen3.8-Flash-Next, as their files say
const Dims kQwen36 = {41, 2048, 16, 2, 256, 256, 8, 512, 512, 4, 128, 16, 32, 4096, 4, 1, 0, 0, 0, 0};
const Dims kFlashNext = {48, 2560, 24, 2, 256, 512, 10, 640, 640, 4, 128, 16, 48, 6144, 4, 0, 4, 320, 4, 128};
// tiny models of each family for the layout checks (every tensor F32, a few KB)
const Dims kTiny36 = {5, 64, 2, 1, 16, 4, 2, 32, 32, 4, 8, 2, 4, 32, 4, 1, 0, 0, 0, 0};
const Dims kTinyFlash = {8, 64, 2, 1, 16, 4, 2, 32, 32, 4, 8, 2, 4, 32, 4, 0, 2, 8, 2, 8};

std::vector<Kv> metadata(const char* arch, const Dims& d, uint64_t vocab) {
    const std::string p = std::string(arch) + ".";
    std::vector<Kv> kv = {fixture::str("general.architecture", arch),
                          fixture::u32(p + "block_count", d.block_count),
                          fixture::u32(p + "embedding_length", d.embd),
                          fixture::u32(p + "attention.head_count", d.heads),
                          fixture::u32(p + "attention.head_count_kv", d.heads_kv),
                          fixture::u32(p + "attention.key_length", d.key_len),
                          fixture::u32(p + "attention.value_length", d.key_len),
                          fixture::u32(p + "expert_count", d.experts),
                          fixture::u32(p + "expert_used_count", d.used),
                          fixture::u32(p + "expert_feed_forward_length", d.ff),
                          fixture::u32(p + "expert_shared_feed_forward_length", d.ff_sh),
                          fixture::u32(p + "ssm.conv_kernel", d.conv),
                          fixture::u32(p + "ssm.state_size", d.state),
                          fixture::u32(p + "ssm.group_count", d.groups),
                          fixture::u32(p + "ssm.time_step_rank", d.v_heads),
                          fixture::u32(p + "ssm.inner_size", d.inner),
                          fixture::u32(p + "full_attention_interval", d.interval)};
    if (std::string(arch) == "qwen35moe") {
        kv.push_back(fixture::u32(p + "nextn_predict_layers", d.nextn));
    } else {
        kv.push_back(fixture::u32(p + "hyper_connection.count", d.hc));
        kv.push_back(fixture::u32(p + "hyper_connection.low_rank", d.hc_lr));
        kv.push_back(fixture::u32(p + "attention.indexer.head_count", d.idx_heads));
        kv.push_back(fixture::u32(p + "attention.indexer.key_length", d.idx_key));
    }
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(fixture::str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

/// MiniCPM5-15B-A2.5B: the metadata a guard/geometry reader needs (the official GGUF's values).
std::vector<Kv> minicpm5_metadata(uint64_t vocab) {
    const std::string p = "minicpm5_moe.";
    std::vector<Kv> kv = {fixture::str("general.architecture", "minicpm5_moe"),
                          fixture::u32(p + "block_count", 28),
                          fixture::u32(p + "embedding_length", 2048),
                          fixture::u32(p + "attention.head_count", 32),
                          fixture::u32(p + "attention.head_count_kv", 2),
                          fixture::u32(p + "attention.key_length", 128),
                          fixture::u32(p + "attention.value_length", 128),
                          fixture::u32(p + "rope.dimension_count", 128),
                          fixture::u32(p + "expert_count", 160),
                          fixture::u32(p + "expert_used_count", 16),
                          fixture::u32(p + "expert_feed_forward_length", 512),
                          fixture::u32(p + "feed_forward_length", 8192),
                          fixture::u32(p + "leading_dense_block_count", 1),
                          fixture::u32(p + "expert_shared_count", 1),
                          fixture::u32(p + "expert_gating_func", 2),
                          fixture::u32(p + "expert_weights_norm", 1),
                          fixture::f32(p + "expert_weights_scale", 3.66f)};
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(fixture::str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

/// A tiny MiniCPM5 file for the layout table: two layers, one dense first FFN and one MoE layer.
std::vector<Kv> minicpm5_tiny_metadata(uint64_t vocab) {
    const std::string p = "minicpm5_moe.";
    std::vector<Kv> kv = {fixture::str("general.architecture", "minicpm5_moe"),
                          fixture::u32(p + "block_count", 2),
                          fixture::u32(p + "embedding_length", 16),
                          fixture::u32(p + "attention.head_count", 2),
                          fixture::u32(p + "attention.head_count_kv", 1),
                          fixture::u32(p + "attention.key_length", 4),
                          fixture::u32(p + "attention.value_length", 4),
                          fixture::u32(p + "rope.dimension_count", 4),
                          fixture::u32(p + "expert_count", 4),
                          fixture::u32(p + "expert_used_count", 2),
                          fixture::u32(p + "expert_feed_forward_length", 8),
                          fixture::u32(p + "feed_forward_length", 16),
                          fixture::u32(p + "leading_dense_block_count", 1),
                          fixture::u32(p + "expert_shared_count", 1),
                          fixture::u32(p + "expert_gating_func", 2),
                          fixture::u32(p + "expert_weights_norm", 1),
                          fixture::f32(p + "expert_weights_scale", 3.66f)};
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(fixture::str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

/// The tensors the layout table of `g` names, as F32 fixtures.
std::vector<Tensor> tensors_of(const strata::core::ModelGeometry& g) {
    std::vector<Tensor> ts;
    uint8_t seed = 1;
    auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
        std::vector<uint64_t> s(shape.begin(), shape.end());
        ts.push_back({name, s, F32, seed++});
    };
    for (const auto& w : strata::core::global_tensors(g)) add(w.name, w.shape);
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const auto& w : strata::core::layer_tensors(g, l)) add("blk." + std::to_string(l) + "." + w.name, w.shape);
    return ts;
}

bool geometry_of(const fs::path& p, strata::core::ModelGeometry& g, int64_t& k, std::string& err) {
    const strata::GgufFile f(p.string());
    return strata::core::geometry_from_gguf(f, g, k, err);
}

std::string layout_error(const fs::path& dir, const char* arch, const Dims& d, uint64_t vocab,
                         void (*mutate)(std::vector<Tensor>&)) {
    const fs::path meta = dir / "meta.gguf";
    fixture::write(meta, metadata(arch, d, vocab), {});
    strata::core::ModelGeometry g;
    int64_t k = 0;
    std::string err;
    if (std::string(arch) == "qwen35moe") {
        if (!geometry_of(meta, g, k, err)) return "geometry: " + err;
    } else {
        // the qwen4exp guard pins Flash-Next's own block count and widths, so the tiny model's geometry is set here
        g.n_layers = (int64_t) d.block_count;
        g.n_embd = (int64_t) d.embd;
        g.n_head = (int64_t) d.heads;
        g.n_head_kv = (int64_t) d.heads_kv;
        g.head_dim = (int64_t) d.key_len;
        g.n_expert = (int64_t) d.experts;
        g.n_ff = (int64_t) d.ff;
        g.n_ff_shexp = (int64_t) d.ff_sh;
        g.ssm_d_conv = (int64_t) d.conv;
        g.ssm_state_size = (int64_t) d.state;
        g.ssm_k_heads = (int64_t) d.groups;
        g.ssm_v_heads = (int64_t) d.v_heads;
        g.ssm_value_dim = (int64_t) d.inner;
        g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
        g.hc = (int64_t) d.hc;
        g.hc_lr = (int64_t) d.hc_lr;
        g.idx_q_heads = (int64_t) d.idx_heads;
        g.idx_key_dim = (int64_t) d.idx_key;
        g.n_vocab = (int64_t) vocab;
    }
    std::vector<Tensor> ts = tensors_of(g);
    if (mutate) mutate(ts);
    const fs::path model = dir / (std::string(arch) + "-tiny.gguf");
    fixture::write(model, metadata(arch, d, vocab), ts);
    const strata::GgufModel m({model.string()});
    size_t n = 0;
    if (!strata::core::check_gguf_layout(m, g, err, &n)) return err;
    return {};
}

int real_model(const std::string& any) {
    try {
        const strata::GgufModel m = strata::GgufModel::open(any);
        const std::string arch = strata::check_architecture(m.meta());
        std::printf("  %zu shard(s); architecture guard: %s; engine guard: %s\n", m.size(),
                    arch.empty() ? "ok" : arch.c_str(),
                    strata::check_engine_architecture(m.meta()).empty() ? "runs"
                                                                         : strata::check_engine_architecture(m.meta()).c_str());
        if (!arch.empty()) return 1;
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        if (!strata::core::geometry_from_gguf(m.meta(), g, k, err)) {
            std::printf("  geometry: %s\n", err.c_str());
            return 1;
        }
        std::printf("  family %s: layers %lld (+%lld MTP), hidden %lld, attention %lld/%lld x %lld every %lld, GDN K %lld"
                    " V %lld x %lld conv %lld (%lld), MoE %lld experts top-%lld FF %lld shared %lld, hc %lld, indexer"
                    " %lld, vocab %lld\n",
                    strata::model_family_title(g.family), (long long) g.n_layers, (long long) g.n_mtp_layers,
                    (long long) g.n_embd, (long long) g.n_head, (long long) g.n_head_kv, (long long) g.head_dim,
                    (long long) g.qsa_interval, (long long) g.ssm_k_heads, (long long) g.ssm_v_heads,
                    (long long) g.ssm_state_size, (long long) g.ssm_conv_channels, (long long) g.ssm_d_conv,
                    (long long) g.n_expert, (long long) k, (long long) g.n_ff, (long long) g.n_ff_shexp,
                    (long long) g.hc, (long long) g.idx_q_heads, (long long) g.n_vocab);
        const std::string mm = strata::core::compiled_geometry_mismatch(g);
        std::printf("  compiled kernels: %s\n", mm.empty() ? "match" : mm.c_str());
        size_t n = 0;
        const bool ok = strata::core::check_gguf_layout(m, g, err, &n);
        std::printf("  layout: %s (%zu tensors checked)\n", ok ? "ok" : err.c_str(), n);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    std::printf("model_family_test\n");
    TempDir d;
    {
        // the .strata families by architecture string (a .strata file names its family in the manifest, not in GGUF metadata)
        using strata::ModelFamily;
        check(strata::model_family_from_arch("bailing_moe_v3_vl") == ModelFamily::Ling32Air &&
                  strata::model_family_from_arch("bailing_moe_v3") == ModelFamily::Ling32Air &&
                  strata::model_family_from_arch("bailing_moe_v3_vision") == ModelFamily::Ling32Air &&
                  strata::model_family_from_arch("ling_3_2_air") == ModelFamily::Ling32Air,
              "Ling-3.2-Air's architecture names map to Ling32Air");
        check(std::string(strata::model_family_title(ModelFamily::Ling32Air)) == "Ling-3.2-Air" &&
                  strata::model_family_from_arch(strata::model_family_arch(ModelFamily::Ling32Air)) == ModelFamily::Ling32Air &&
                  !strata::model_family_runs(ModelFamily::Ling32Air),
              "Ling32Air: title, arch round trip, not a family of Flash-Next's engine path (it has its own runner, strata-ling32)");
        check(strata::model_family_from_arch("hy_v4_flash") == ModelFamily::Hy4Flash &&
                  strata::model_family_from_arch("inkling2") == ModelFamily::Inkling2Loop &&
                  strata::model_family_from_arch("qwen4exp") == ModelFamily::Qwen4Exp &&
                  strata::model_family_from_arch("qwen35moe") == ModelFamily::Qwen35Moe &&
                  strata::model_family_from_arch("llama") == ModelFamily::Unknown,
              "the existing families map as before");
    }
    {
        // the guards
        const fs::path q36 = d.path / "q36.gguf", fn = d.path / "fn.gguf", other = d.path / "other.gguf";
        fixture::write(q36, metadata("qwen35moe", kQwen36, 8), {});
        fixture::write(fn, metadata("qwen4exp", kFlashNext, 8), {});
        fixture::write(other, {fixture::str("general.architecture", "llama")}, {});
        const strata::GgufFile a(q36.string()), b(fn.string()), c(other.string());
        check(strata::model_family(a) == strata::ModelFamily::Qwen35Moe &&
                  strata::model_family(b) == strata::ModelFamily::Qwen4Exp &&
                  strata::model_family(c) == strata::ModelFamily::Unknown,
              "model_family: qwen35moe, qwen4exp, unknown");
        check(strata::check_architecture(a).empty(), "the architecture guard accepts qwen35moe");
        check(strata::check_architecture(b).empty(), "the architecture guard accepts qwen4exp");
        check(strata::check_architecture(c).find("'llama'") != std::string::npos, "and refuses llama, naming it");
        const std::string e = strata::check_engine_architecture(a);
        check(e.find("Qwen3.6-35B-A3B") != std::string::npos && e.find("does not run it yet") != std::string::npos,
              "the engine guard refuses Qwen3.6: recognised, not supported yet");
        check(strata::check_engine_architecture(b).empty(), "the engine guard runs qwen4exp");
        std::vector<Kv> kv = metadata("qwen35moe", kQwen36, 8);
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen35moe.ssm.time_step_rank") { kv.erase(it); break; }
        const fs::path miss = d.path / "miss.gguf";
        fixture::write(miss, kv, {});
        check(strata::check_architecture(strata::GgufFile(miss.string())).find("ssm.time_step_rank") != std::string::npos,
              "a qwen35moe file without ssm.time_step_rank is refused, naming the key");
    }
    {
        // Test architecture recognition separately from engine availability.
        check(strata::model_family_from_arch("hy_v4_flash") == strata::ModelFamily::Hy4Flash,
              "model_family_from_arch: hy_v4_flash -> Hy4Flash");
        const std::string e = strata::model_family_not_supported(strata::ModelFamily::Hy4Flash);
        check(e.find("hy_v4_flash") != std::string::npos && e.find("STRATA_BUILD_HY4_FLASH") != std::string::npos,
              "its refusal names the architecture and the build flag");
        check(!strata::model_family_runs(strata::ModelFamily::Hy4Flash),
              "Flash-Next's engine path does not claim to run it");
    }
    {
        // MiniCPM5 is recognised before an engine path exists, so it is refused by its own name.
        const fs::path mc = d.path / "minicpm5.gguf";
        fixture::write(mc, minicpm5_metadata(8), {});
        const strata::GgufFile mf(mc.string());
        check(strata::model_family_from_arch("minicpm5_moe") == strata::ModelFamily::MiniCPM5Moe,
              "model_family_from_arch: minicpm5_moe -> MiniCPM5Moe");
        check(std::string(strata::model_family_title(strata::ModelFamily::MiniCPM5Moe)) == "MiniCPM5" &&
                  strata::model_family_from_arch(strata::model_family_arch(strata::ModelFamily::MiniCPM5Moe)) ==
                      strata::ModelFamily::MiniCPM5Moe && !strata::model_family_runs(strata::ModelFamily::MiniCPM5Moe),
              "MiniCPM5Moe: title, arch round trip, not a family of any engine path yet");
        check(strata::check_architecture(mf).empty(), "the architecture guard accepts minicpm5_moe");
        const std::string guard = strata::check_engine_architecture(mf);
        check(guard.find("MiniCPM5") != std::string::npos && guard.find("no engine build runs it") != std::string::npos,
              "the engine guard refuses MiniCPM5 by name: recognised, no engine path yet");
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        const bool ok = geometry_of(mc, g, k, err);
        check(ok && g.family == strata::ModelFamily::MiniCPM5Moe && g.n_layers == 28 && g.n_embd == 2048 &&
                  g.n_head == 32 && g.n_head_kv == 2 && g.head_dim == 128 && g.n_rot == 128 && g.n_expert == 160 &&
                  k == 16 && g.n_ff == 512 && g.n_expert_shared == 1 && g.n_ff_shexp == 512 &&
                  g.n_ff_dense == 8192 && g.n_dense_layers == 1 && g.qsa_interval == 1 && g.n_gdn_layers() == 0 &&
                  g.expert_gating_func == 2 && g.expert_weights_norm &&
                  std::abs(g.expert_weights_scale - 3.66) < 1e-6 && !g.has_hyper_connections(),
              "MiniCPM5 geometry reads: all attention, leading dense FFN, 160 experts top-16" + (ok ? std::string() : ": " + err));
        std::vector<Kv> missing = minicpm5_metadata(8);
        for (auto it = missing.begin(); it != missing.end(); ++it)
            if (it->key == "minicpm5_moe.expert_feed_forward_length") { missing.erase(it); break; }
        const fs::path mc_missing = d.path / "minicpm5-missing.gguf";
        fixture::write(mc_missing, missing, {});
        check(strata::check_architecture(strata::GgufFile(mc_missing.string())).find("expert_feed_forward_length") !=
                  std::string::npos,
              "a MiniCPM5 file without expert_feed_forward_length is refused, naming the key");
        std::vector<Kv> missing_dense = minicpm5_metadata(8);
        for (auto it = missing_dense.begin(); it != missing_dense.end(); ++it)
            if (it->key == "minicpm5_moe.feed_forward_length") { missing_dense.erase(it); break; }
        const fs::path mc_dense_missing = d.path / "minicpm5-dense-missing.gguf";
        fixture::write(mc_dense_missing, missing_dense, {});
        check(strata::check_architecture(strata::GgufFile(mc_dense_missing.string())).find("feed_forward_length") !=
                  std::string::npos,
              "a MiniCPM5 file without feed_forward_length is refused, naming the key");
    }
    {
        // MiniCPM5's layout table: the dense first layer, the MoE layers, and a complete table that refuses strays.
        const fs::path tiny = d.path / "minicpm5-tiny.gguf";
        fixture::write(tiny, minicpm5_tiny_metadata(8), {});
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        const bool ok = geometry_of(tiny, g, k, err);
        check(ok && g.family == strata::ModelFamily::MiniCPM5Moe && g.n_layers == 2 && g.n_dense_layers == 1 &&
                  g.n_ff == 8 && g.n_expert_shared == 1 && g.n_ff_shexp == 8 && g.n_ff_dense == 16 &&
                  g.expert_gating_func == 2 && g.expert_weights_norm &&
                  std::abs(g.expert_weights_scale - 3.66) < 1e-6,
              "MiniCPM5 tiny geometry: one dense FFN, MoE FF 8, dense FF 16" + (ok ? std::string() : ": " + err));
        std::vector<Tensor> ts = tensors_of(g);
        const fs::path model = d.path / "minicpm5-tiny-layout.gguf";
        fixture::write(model, minicpm5_tiny_metadata(8), ts);
        const strata::GgufModel m({model.string()});
        size_t n = 0;
        check(strata::core::check_gguf_layout(m, g, err, &n),
              "a complete MiniCPM5 file passes its layout" + (err.empty() ? std::string() : ": " + err));
        std::vector<Tensor> missing = ts;
        for (auto it = missing.begin(); it != missing.end(); ++it)
            if (it->name == "blk.0.ffn_gate.weight") { missing.erase(it); break; }
        const fs::path missing_path = d.path / "minicpm5-tiny-missing.gguf";
        fixture::write(missing_path, minicpm5_tiny_metadata(8), missing);
        std::string missing_err;
        check(!strata::core::check_gguf_layout(strata::GgufModel({missing_path.string()}), g, missing_err) &&
                  missing_err.find("blk.0.ffn_gate.weight") != std::string::npos,
              "a MiniCPM5 file without its dense gate tensor is refused, naming it");
        std::vector<Tensor> extra = ts;
        extra.push_back({"blk.1.unknown.weight", {8}, F32, 99});
        const fs::path extra_path = d.path / "minicpm5-tiny-extra.gguf";
        fixture::write(extra_path, minicpm5_tiny_metadata(8), extra);
        std::string extra_err;
        check(!strata::core::check_gguf_layout(strata::GgufModel({extra_path.string()}), g, extra_err) &&
                  extra_err.find("blk.1.unknown.weight") != std::string::npos &&
                  extra_err.find("MiniCPM5") != std::string::npos,
              "a MiniCPM5 file with an unnamed tensor is refused, naming the tensor");
    }
    {
        // the geometry of the real models, from their metadata values
        const fs::path q36 = d.path / "q36g.gguf", fn = d.path / "fng.gguf";
        fixture::write(q36, metadata("qwen35moe", kQwen36, 248320), {});
        fixture::write(fn, metadata("qwen4exp", kFlashNext, 248320), {});
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        const bool ok = geometry_of(q36, g, k, err);
        check(ok, "Qwen3.6 geometry reads" + (ok ? std::string() : ": " + err));
        check(g.family == strata::ModelFamily::Qwen35Moe && g.n_layers == 40 && g.n_mtp_layers == 1 && g.n_embd == 2048,
              "Qwen3.6: 40 trunk layers + 1 MTP block, hidden 2048");
        check(g.n_qsa_layers() == 10 && g.n_gdn_layers() == 30 && strata::core::layer_kind(g, 3) ==
                  strata::core::LayerKind::Attention && strata::core::layer_kind(g, 40) == strata::core::LayerKind::Mtp,
              "Qwen3.6: 10 attention / 30 GDN layers, layer 40 is the MTP block");
        check(g.ssm_k_heads == 16 && g.ssm_v_heads == 32 && g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096,
              "Qwen3.6 GDN: 16 K groups, 32 V heads, conv 8192, inner 4096");
        check(g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 && !g.has_indexer() && !g.has_hyper_connections(),
              "Qwen3.6 attention: 16 Q / 2 KV x 256, no indexer, no hyper-connections");
        check(g.n_expert == 256 && k == 8 && g.n_ff == 512 && g.n_ff_shexp == 512 && g.n_vocab == 248320,
              "Qwen3.6 MoE: 256 experts top-8, FF 512, shared 512; vocab 248320");
        check(!strata::core::compiled_geometry_mismatch(g).empty(), "Qwen3.6 does not match the compiled kernels");
        strata::core::ModelGeometry f;
        const bool okf = geometry_of(fn, f, k, err);
        const strata::core::ModelGeometry c;
        check(okf && strata::core::compiled_geometry_mismatch(f).empty() && k == 10 && f.n_expert == c.n_expert &&
                  f.ssm_conv_channels == c.ssm_conv_channels && f.n_vocab == c.n_vocab && f.hc_dim() == c.hc_dim(),
              "Flash-Next's metadata gives exactly the compiled geometry");
        Dims coder = kFlashNext;
        coder.experts = 256;
        const fs::path cp = d.path / "coder.gguf";
        fixture::write(cp, metadata("qwen4exp", coder, 8), {});
        check(geometry_of(cp, f, k, err) && f.n_expert == 256 && strata::core::compiled_geometry_mismatch(f).empty(),
              "the Coder's 256 experts are a run-time size, not a kernel mismatch");
        Dims wrong = kQwen36;
        wrong.inner = 4000;
        const fs::path wp = d.path / "wrong.gguf";
        fixture::write(wp, metadata("qwen35moe", wrong, 8), {});
        check(!geometry_of(wp, f, k, err) && err.find("ssm.inner_size") != std::string::npos,
              "an inconsistent ssm.inner_size is refused");
    }
    {
        // the layout tables
        check(layout_error(d.path, "qwen35moe", kTiny36, 16, nullptr).empty(),
              "a complete qwen35moe file passes its layout (incl. the nextn MTP block)");
        const std::string ef = layout_error(d.path, "qwen4exp", kTinyFlash, 16, nullptr);
        check(ef.empty(), "a complete qwen4exp file passes its layout (hyper-connections, indexer)" +
                              (ef.empty() ? std::string() : ": " + ef));
        std::string e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name == "blk.1.ssm_conv1d.weight") t.shape[1] += 1;
        });
        check(e.find("blk.1.ssm_conv1d.weight") != std::string::npos && e.find("wants") != std::string::npos,
              "a wrong shape is refused, naming the tensor and both shapes");
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.4.nextn.eh_proj.weight") { ts.erase(it); break; }
        });
        check(e == "missing blk.4.nextn.eh_proj.weight", "a missing MTP tensor is refused");
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            ts.push_back({"blk.0.hc_attn_norm.weight", {64}, F32, 99});
        });
        check(e.find("blk.0.hc_attn_norm.weight") != std::string::npos && e.find("not in the") != std::string::npos,
              "a tensor the qwen35moe table does not name is refused");
        e = layout_error(d.path, "qwen4exp", kTinyFlash, 16, [](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.3.indexer.k_proj.weight") { ts.erase(it); break; }
        });
        check(e == "missing blk.3.indexer.k_proj.weight", "Flash-Next: a missing indexer tensor is refused (" + e + ")");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
