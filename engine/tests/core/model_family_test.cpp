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
#include "nemochonk_fixture.hpp"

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

// NemoChonk-Nano-95B-A7B's metadata and dimensions: nemochonk_fixture.hpp (shared with the forward test).
using nemofixture::kNemo;
using nemofixture::kNemoVocab;
using nemofixture::NemoDims;
using nemofixture::nemochonk_metadata;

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
    if (std::string(strata::core::kGeometryName) != "flash_next") {
        // These fixtures pin Flash-Next's geometry on purpose; in a shape build they would compare a Flash-Next
        // file with another compiled shape. The q4_lite shape has its own test (q4_lite_gguf_test).
        std::printf("model_family_test: skipped (compiled geometry %s, fixtures pin flash_next)\n",
                    strata::core::kGeometryName);
        return 0;
    }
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
        check(strata::model_family_from_arch("muse-glimmer") == ModelFamily::MuseGlimmer &&
                  strata::model_family_from_arch("muse_glimmer") == ModelFamily::MuseGlimmer,
              "Muse Glimmer's architecture names map to MuseGlimmer");
        check(std::string(strata::model_family_title(ModelFamily::MuseGlimmer)) == "Muse-Glimmer 1.5 30B" &&
                  strata::model_family_from_arch(strata::model_family_arch(ModelFamily::MuseGlimmer)) == ModelFamily::MuseGlimmer &&
                  !strata::model_family_runs(ModelFamily::MuseGlimmer),
              "MuseGlimmer: title, arch round trip, not a family of Flash-Next's engine path");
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
        // Muse Glimmer: the architecture guard reads its own keys, and the engine guard says it is not run yet
        std::vector<uint64_t> sliding(52, 1);
        for (size_t layer = 3; layer < sliding.size(); layer += 4) sliding[layer] = 0;
        std::vector<Kv> kv = {fixture::str("general.architecture", "muse-glimmer"),
                              fixture::u32("muse-glimmer.block_count", 52),
                              fixture::u32("muse-glimmer.embedding_length", 6656),
                              fixture::u32("muse-glimmer.feed_forward_length", 19968),
                              fixture::u32("muse-glimmer.attention.head_count", 32),
                              fixture::u32("muse-glimmer.attention.head_count_kv", 2),
                              fixture::u32("muse-glimmer.attention.key_length", 128),
                              fixture::u32("muse-glimmer.attention.value_length", 128),
                              fixture::u32("muse-glimmer.rope.dimension_count", 128),
                              fixture::f32("muse-glimmer.rope.freq_base", 10000.f),
                              fixture::u32s("muse-glimmer.attention.sliding_window_pattern", sliding),
                              fixture::u32("muse-glimmer.attention.sliding_window", 2048),
                              fixture::f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f),
                              fixture::f32("muse-glimmer.logit_scale", 0.196116f)};
        const fs::path mg = d.path / "muse.gguf";
        fixture::write(mg, kv, {});
        check(strata::model_family(strata::GgufFile(mg.string())) == strata::ModelFamily::MuseGlimmer,
              "model_family: muse-glimmer");
        const std::string gate = strata::check_architecture(strata::GgufFile(mg.string()));
        check(gate.empty(), "the architecture guard accepts muse-glimmer" + (gate.empty() ? std::string() : ": " + gate));
        const std::string e = strata::check_engine_architecture(strata::GgufFile(mg.string()));
        check(e.find("Muse-Glimmer") != std::string::npos && e.find("does not run it yet") != std::string::npos,
              "the engine guard refuses Muse Glimmer: recognised, not supported yet");
        std::vector<Kv> shortkv = kv;
        for (auto it = shortkv.begin(); it != shortkv.end(); ++it)
            if (it->key == "muse-glimmer.attention.sliding_window") { shortkv.erase(it); break; }
        const fs::path missing = d.path / "muse-missing.gguf";
        fixture::write(missing, shortkv, {});
        check(strata::check_architecture(strata::GgufFile(missing.string())).find("attention.sliding_window") != std::string::npos,
              "a muse-glimmer file without attention.sliding_window is refused, naming the key");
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
        // NemoChonk: architecture recognition, guard, geometry and the layout table, on the IQ1_S header values
        using strata::ModelFamily;
        check(strata::model_family_from_arch("nemochonk") == ModelFamily::NemoChonk &&
                  strata::model_family_from_arch(strata::model_family_arch(ModelFamily::NemoChonk)) == ModelFamily::NemoChonk,
              "nemochonk: arch round trip, and `llama` stays unknown");
        std::vector<uint64_t> hkv(40, 0), ffn(40, 0), eff(40, 0);
        for (int l : {3, 7, 12, 17, 22, 27, 32, 36}) hkv[(size_t) l] = 1;
        ffn[0] = ffn[1] = ffn[38] = ffn[39] = 12288;
        for (int l = 0; l < 40; ++l)
            if (!(l == 0 || l == 1 || l == 2 || l == 6 || l == 11 || l == 16 || l == 21 || l == 26 || l == 31 || l == 35 ||
                  l == 38 || l == 39))
                eff[(size_t) l] = 4096;
        const fs::path nc = d.path / "nemochonk-real.gguf";
        fixture::write(nc, nemochonk_metadata(kNemo, hkv, ffn, eff, kNemoVocab), {});
        const strata::GgufFile f(nc.string());
        check(strata::model_family(f) == ModelFamily::NemoChonk, "model_family: nemochonk");
        check(strata::check_architecture(f).empty(), "the architecture guard accepts nemochonk");
        const std::string why = strata::check_engine_architecture(f);
        check(why.find("no runner") != std::string::npos, "the engine guard refuses it as recognised but not runnable");
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        const bool ok = geometry_of(nc, g, k, err);
        check(ok, "NemoChonk geometry reads" + (ok ? std::string() : ": " + err));
        check(g.family == ModelFamily::NemoChonk && g.n_layers == 40 && g.n_embd == 3072 && g.n_head == 16 &&
                  g.n_head_kv == 1 && g.head_dim == 256,
              "NemoChonk: 40 layers, hidden 3072, 16 Q / 1 KV x 256");
        check(g.n_qsa_layers() == 8 && g.n_gdn_layers() == 32 &&
                  strata::core::layer_kind(g, 3) == strata::core::LayerKind::Attention &&
                  strata::core::layer_kind(g, 4) == strata::core::LayerKind::Gdn,
              "NemoChonk: 8 full-attention / 32 GDN layers from the per-layer list");
        check(g.n_expert == 512 && k == 10 && g.n_ff == 4096 && g.n_ff_shexp == 4096 && g.n_ff_dense == 12288 &&
                  g.n_ff_latent == 768 && g.n_expert_shared == 1,
              "NemoChonk MoE: 512 experts top-10, FF 4096, latent 768, one shared; dense FF 12288");
        check(g.ssm_k_heads == 24 && g.ssm_v_heads == 24 && g.ssm_value_dim == 1536 && g.ssm_conv_channels == 16896 &&
                  g.n_vocab == 262144,
              "NemoChonk GDN: 24 groups, 24 V heads, inner 1536, conv 16896; vocab 262144");
        check(!strata::core::compiled_geometry_mismatch(g).empty(),
              "NemoChonk does not match this engine's compiled kernels");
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
    {
        // NemoChonk's layout table on a tiny file: all four layer kinds (attention+MoE, GDN+MoE, GDN+dense FFN,
        // GDN with no FFN) in one model.
        const NemoDims tiny = {10, 64, 4, 4, 2, 1, 32, 4, 8, 2, 2, 16, 3, 2, 8, 8};
        std::vector<uint64_t> hkv(10, 0), ffn(10, 0), eff(10, 0);
        hkv[3] = hkv[7] = 1;
        ffn[0] = ffn[1] = ffn[8] = ffn[9] = 64;
        eff[3] = eff[4] = eff[5] = eff[7] = 32;
        auto layout_err = [&](void (*mutate)(std::vector<Tensor>&)) -> std::string {
            strata::core::ModelGeometry g;
            int64_t k = 0;
            std::string err;
            const fs::path meta = d.path / "nemochonk-tiny-meta.gguf";
            fixture::write(meta, nemochonk_metadata(tiny, hkv, ffn, eff, 16), {});
            if (!geometry_of(meta, g, k, err)) return "geometry: " + err;
            std::vector<Tensor> ts = tensors_of(g);
            if (mutate) mutate(ts);
            const fs::path model = d.path / "nemochonk-tiny.gguf";
            fixture::write(model, nemochonk_metadata(tiny, hkv, ffn, eff, 16), ts);
            const strata::GgufModel m({model.string()});
            size_t n = 0;
            if (!strata::core::check_gguf_layout(m, g, err, &n)) return err;
            return {};
        };
        const std::string base = layout_err(nullptr);
        check(base.empty(), "a complete nemochonk file passes its layout (attention, GDN, MoE, dense FFN, no FFN)" +
                                (base.empty() ? std::string() : ": " + base));
        const std::string padded = layout_err([](std::vector<Tensor>& ts) {
            for (auto& t : ts) t.shape.push_back(1);       // AtomicChat's converter writes four dimensions
        });
        check(padded.empty(), "trailing 1 dimensions (the converter's 4-D shapes) are accepted for nemochonk" +
                                  (padded.empty() ? std::string() : ": " + padded));
        std::string e = layout_err([](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name == "blk.3.ffn_up_exps.weight") t.shape[1] += 1;
        });
        check(e.find("blk.3.ffn_up_exps.weight") != std::string::npos && e.find("wants") != std::string::npos,
              "a wrong shape is refused, naming the tensor and both shapes");
        e = layout_err([](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.1.ffn_up.weight") { ts.erase(it); break; }
        });
        check(e == "missing blk.1.ffn_up.weight", "a missing dense-FFN tensor is refused");
        e = layout_err([](std::vector<Tensor>& ts) {
            ts.push_back({"blk.2.ffn_norm.weight", {64}, F32, 99});
        });
        check(e.find("blk.2.ffn_norm.weight") != std::string::npos && e.find("not in the") != std::string::npos,
              "a tensor the nemochonk table does not name (on a no-FFN layer) is refused");
        std::vector<Kv> kv = nemochonk_metadata(tiny, hkv, ffn, eff, 16);
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "nemochonk.moe_latent_size") { kv.erase(it); break; }
        const fs::path miss = d.path / "nemochonk-miss.gguf";
        fixture::write(miss, kv, {});
        check(strata::check_architecture(strata::GgufFile(miss.string())).find("moe_latent_size") != std::string::npos,
              "a nemochonk file without moe_latent_size is refused, naming the key");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
