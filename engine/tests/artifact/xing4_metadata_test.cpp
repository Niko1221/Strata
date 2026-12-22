// engine/tests/artifact/xing4_metadata_test.cpp - the xing4_0 architecture guard (family recognition and every
// geometry key the forward path will read), on synthetic GGUF headers: no model, no GPU.
#include "../core/gguf_fixture.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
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
    std::printf("  %-88s %s\n", label.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// The real Xing4.0-29B-A4B metadata (the q6_k file's header), as key/value pairs.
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

bool remove(std::vector<Kv>& kv, const std::string& key) {
    const auto at = std::find_if(kv.begin(), kv.end(), [&](const Kv& k) { return k.key == key; });
    if (at == kv.end()) return false;
    kv.erase(at);
    return true;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-xing4-meta-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

/// Write the metadata as a GGUF header and run the engine's own guard on it.
std::string guard(const fs::path& dir, const std::vector<Kv>& kv, int serial) {
    const fs::path path = dir / ("xing4-" + std::to_string(serial) + ".gguf");
    fixture::write(path, kv, {});
    const strata::GgufFile f(path.string());
    return strata::check_architecture(f);
}

}  // namespace

int main() {
    TempDir dir;
    int serial = 0;

    check(guard(dir.path, keys(), ++serial).empty(), "the real metadata passes the guard");
    check(strata::model_family_from_arch("xing4_0") == strata::ModelFamily::Xing4_0,
          "model_family_from_arch maps xing4_0 to Xing4_0");
    check(std::string(strata::model_family_arch(strata::ModelFamily::Xing4_0)) == "xing4_0",
          "model_family_arch names the file's architecture");
    check(!strata::model_family_runs(strata::ModelFamily::Xing4_0),
          "Xing4 has its own engine, not the Flash-Next path");
    {
        const std::string why = strata::model_family_not_supported(strata::ModelFamily::Xing4_0);
#if defined(STRATA_HAVE_XING4_0)
        check(why.find("own engine path") != std::string::npos &&
                  why.find("no Xing4 forward path") == std::string::npos,
              "a build that carries Xing4 names its own engine, not a missing forward path");
#else
        check(why.find("no Xing4 forward path") != std::string::npos,
              "a build without Xing4 says the forward path is absent");
#endif
    }

    // Every required key, removed in turn: the guard names it.
    for (const Kv& required : keys()) {
        if (required.key == "general.architecture" || required.key.rfind("xing4_0.", 0) != 0) continue;
        std::vector<Kv> kv = keys();
        remove(kv, required.key);
        const std::string err = guard(dir.path, kv, ++serial);
        check(!err.empty() && err.find(required.key) != std::string::npos,
              "missing " + required.key + " is refused by name");
    }

    const struct {
        const char* label;
        Kv with;
    } rejected[] = {
        {"rope scaling type must be yarn", fixture::str("xing4_0.rope.scaling.type", "linear")},
        {"rope scaling factor must be above 1", fixture::f32("xing4_0.rope.scaling.factor", 1.0f)},
        {"the trained window must be below the context", fixture::u32("xing4_0.rope.scaling.original_context_length", 262144)},
        {"yarn needs 0 < beta_slow < beta_fast", fixture::f32("xing4_0.rope.scaling.yarn_beta_fast", 1.0f)},
        {"the shared key width is kv_lora + rope",
         fixture::u32("xing4_0.attention.key_length", 512)},
        {"the compressed value width is kv_lora",
         fixture::u32("xing4_0.attention.value_length", 576)},
        {"one shared latent key per token", fixture::u32("xing4_0.attention.head_count_kv", 32)},
        {"the MLA key is value_length_mla + rope",
         fixture::u32("xing4_0.attention.key_length_mla", 256)},
        {"top-k must not exceed the expert count", fixture::u32("xing4_0.expert_used_count", 65)},
        {"the engine implements sigmoid gating", fixture::u32("xing4_0.expert_gating_func", 1)},
        {"one shared expert", fixture::u32("xing4_0.expert_shared_count", 0)},
        {"four residual streams", fixture::u32("xing4_0.hyper_connection.count", 2)},
        {"sinkhorn rounds are bounded", fixture::u32("xing4_0.hyper_connection.sinkhorn_iterations", 0)},
        {"the draft block is inside block_count", fixture::u32("xing4_0.nextn_predict_layers", 41)},
        {"dense blocks are inside the trunk", fixture::u32("xing4_0.leading_dense_block_count", 41)},
        {"routed weights are normalised", fixture::u32("xing4_0.expert_weights_norm", 0)},
        {"the norm epsilon is positive", fixture::f32("xing4_0.attention.layer_norm_rms_epsilon", 0.0f)},
        {"the head count is a scalar, not an array", fixture::u32s("xing4_0.attention.head_count", {32})},
    };
    for (const auto& c : rejected) {
        std::vector<Kv> kv = keys();
        const bool present = replace(kv, c.with);
        const std::string err = present ? guard(dir.path, kv, ++serial) : std::string();
        check(present && !err.empty(), c.label);
    }

    std::vector<Kv> linear = keys();
    replace(linear, fixture::str("xing4_0.rope.scaling.type", "linear"));
    check(guard(dir.path, linear, ++serial).find("yarn") != std::string::npos,
          "a non-yarn scaling is refused by name");

    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "ok", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
