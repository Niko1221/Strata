// tests/core/q4_lite_gguf_test.cpp - a q4exp file of the Qwen4-35B-A3B shape (q4_lite) reads and passes the
// geometry guard when this engine is built with -DSTRATA_GEOMETRY=q4_lite. Synthetic metadata from the real
// MouseWurX/Qwen4-35B-A3B-Uncensored-Q3_K_M.gguf header (HTTP range read, 2026-12-04); no model, no GPU.
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::ModelGeometry;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-92s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-q4lite-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

/// The metadata of MouseWurX's Qwen4-35B-A3B GGUF, as an HTTP range read of its header returned on 2026-12-04.
std::vector<fixture::Kv> qwen4_35b_keys() {
    using namespace fixture;
    const std::string p = "qwen4exp.";
    std::vector<std::string> tokens(1000);
    for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = "t" + std::to_string(i);
    // 40 trunk layers: full attention at 3, 7, ... 39.  The list covers all 41 blocks, and the entry at 40 is the
    // in-file MTP block's own: in the real MouseWurX file it pools 4 like the trunk's full-attention layers, so the
    // reader skips it rather than reading it against the trunk's split (it once refused exactly that).
    std::vector<uint64_t> ratios(41, 0);
    for (int64_t l = 3; l < 40; l += 4) ratios[(size_t) l] = 4;
    ratios[(size_t) 40] = 4;
    return {str("general.architecture", "qwen4exp"),
            u32(p + "block_count", 41),
            u32(p + "nextn_predict_layers", 1),
            u32(p + "context_length", 1048576),
            u32(p + "embedding_length", 2048),
            u32(p + "attention.head_count", 16),
            u32(p + "attention.head_count_kv", 2),
            f32(p + "rope.freq_base", 1e7f),
            f32(p + "attention.layer_norm_rms_epsilon", 1e-6f),
            u32(p + "expert_count", 256),
            u32(p + "expert_used_count", 8),
            u32(p + "attention.key_length", 256),
            u32(p + "attention.value_length", 256),
            u32(p + "expert_feed_forward_length", 512),
            u32(p + "expert_shared_feed_forward_length", 512),
            u32(p + "ssm.conv_kernel", 4),
            u32(p + "ssm.state_size", 128),
            u32(p + "ssm.group_count", 16),
            u32(p + "ssm.time_step_rank", 32),
            u32(p + "ssm.inner_size", 4096),
            u32(p + "full_attention_interval", 4),
            u32(p + "rope.dimension_count", 64),
            u32(p + "hyper_connection.count", 4),
            u32(p + "hyper_connection.low_rank", 256),
            u32(p + "attention.indexer.head_count", 4),
            u32(p + "attention.indexer.key_length", 128),
            u32(p + "attention.indexer.top_k", 2048),
            u32s(p + "attention.compress_ratios", ratios),
            str("tokenizer.ggml.model", "gpt2"),
            strs("tokenizer.ggml.tokens", tokens)};
}

std::vector<fixture::Kv> with(std::vector<fixture::Kv> kv, const std::string& key, const fixture::Kv& v) {
    for (auto it = kv.begin(); it != kv.end(); ++it)
        if (it->key == key) {
            *it = v;
            return kv;
        }
    kv.push_back(v);
    return kv;
}

struct Result {
    std::string read_err, unsupported, guard, layout_err;
    ModelGeometry g;
    int64_t top_k = 0;
};

Result run(const fs::path& dir, const std::vector<fixture::Kv>& kv) {
    static int n = 0;
    const fs::path p = dir / ("q4-" + std::to_string(n++) + ".gguf");
    fixture::write(p, kv, {});
    Result r;
    const strata::GgufFile f(p.string());
    r.read_err = strata::read_geometry(f, r.g);
    if (r.read_err.empty()) r.unsupported = strata::geometry_unsupported(r.g);
    r.guard = strata::check_architecture(f);
    ModelGeometry from = {};
    std::string from_err;
    strata::core::geometry_from_gguf(f, from, r.top_k, from_err);
    if (from_err.empty()) r.g = from;
    r.layout_err = from_err;
    return r;
}
}  // namespace

int main() {
    if (std::string(strata::core::kGeometryName) != "q4_lite") {
        std::printf("q4_lite_gguf_test: skipped (compiled geometry %s, not q4_lite)\n", strata::core::kGeometryName);
        return 0;
    }
    std::printf("q4_lite_gguf_test\n");
    TempDir d;
    {
        const Result r = run(d.path, qwen4_35b_keys());
        check(r.read_err.empty(), "the Qwen4-35B metadata reads" + (r.read_err.empty() ? "" : ": " + r.read_err));
        check(r.g.n_layers == 40 && r.g.n_mtp_layers == 1, "  block_count 41 splits into 40 trunk layers and 1 MTP block");
        check(r.g.n_qsa_layers() == 10 && r.g.n_gdn_layers() == 30, "  10 full-attention and 30 GDN trunk layers");
        check(r.g.n_embd == 2048 && r.g.n_head == 16 && r.g.n_head_kv == 2 && r.g.ssm_v_heads == 32, "  width, heads and GDN value heads are q4_lite");
        check(r.g.n_expert == 256 && r.g.n_expert_used == 8 && r.g.n_ff == 512 && r.g.hc_lr == 256, "  256/top-8 experts, 512 ff, HC rank 256");
        check(r.unsupported.empty() && r.guard.empty(), "  and the q4_lite kernels accept it" + (r.unsupported.empty() ? "" : ": " + r.unsupported));
        check(r.layout_err.empty() && r.top_k == 8, "  the shared geometry reader agrees" + (r.layout_err.empty() ? "" : ": " + r.layout_err));
    }
    {
        // Without the in-file draft block the file has 40 blocks, not this shape's 41.
        const std::string p = "qwen4exp.";
        auto kv = qwen4_35b_keys();
        for (auto it = kv.begin(); it != kv.end();) {
            if (it->key == p + "nextn_predict_layers") it = kv.erase(it);
            else ++it;
        }
        kv = with(kv, p + "block_count", fixture::u32(p + "block_count", 40));
        kv = with(kv, p + "attention.compress_ratios",
                  fixture::u32s(p + "attention.compress_ratios", std::vector<uint64_t>(40, 0)));
        const Result r = run(d.path, kv);
        check(has(r.guard, "nextn_predict_layers = 0") && r.g.n_layers == 40,
              "a 40-block file with no draft block is refused by the compiled shape" + r.guard);
    }
    {
        // The pooling list may cover the trunk only, or every block including the MTP one: upstream's reader
        // accepts either, because the tail entry is not a trunk layer's and is not checked against it.
        auto kv = qwen4_35b_keys();
        kv = with(kv, "qwen4exp.attention.compress_ratios",
                  fixture::u32s("qwen4exp.attention.compress_ratios", std::vector<uint64_t>(40, 0)));
        const Result r = run(d.path, kv);
        check(r.read_err.empty(), "a compress_ratios list of exactly the trunk's 40 entries is accepted" + r.read_err);
        // a list that is neither the trunk count nor the full block count is still refused, naming both
        kv = with(kv, "qwen4exp.attention.compress_ratios",
                  fixture::u32s("qwen4exp.attention.compress_ratios", std::vector<uint64_t>(39, 0)));
        const Result r2 = run(d.path, kv);
        check(has(r2.read_err, "one entry for each of the 40"), "a compress_ratios list of 39 is refused" + r2.read_err);
    }
    {
        // The entry at the draft block's row is its own, not a trunk layer's: it is skipped either way.  Here the
        // trunk keeps its split (full attention at 3, 7, ... 39) and only row 40 is zeroed.
        std::vector<uint64_t> only_zero_at_draft(41, 0);
        for (int64_t l = 3; l < 40; l += 4) only_zero_at_draft[(size_t) l] = 4;
        auto kv = with(qwen4_35b_keys(), "qwen4exp.attention.compress_ratios",
                       fixture::u32s("qwen4exp.attention.compress_ratios", only_zero_at_draft));
        const Result r = run(d.path, kv);
        check(r.read_err.empty(), "a zero entry at the draft block's row is accepted too" + r.read_err);
    }
    {
        // Skipping the draft block's entry must not weaken the trunk's check: a linear-attention layer that pools
        // is still refused, with the layer named.
        std::vector<uint64_t> bad(41, 0);
        for (int64_t l = 3; l < 40; l += 4) bad[(size_t) l] = 4;
        bad[(size_t) 40] = 4;
        bad[(size_t) 4] = 4;   // layer 4 is linear attention (only l % 4 == 3 is full attention)
        auto kv = with(qwen4_35b_keys(), "qwen4exp.attention.compress_ratios",
                       fixture::u32s("qwen4exp.attention.compress_ratios", bad));
        const Result r = run(d.path, kv);
        check(has(r.read_err, "compress_ratios[4] = 4") && has(r.read_err, "linear attention"),
              "a linear-attention trunk layer that pools is still refused" + r.read_err);
    }
    std::printf("q4_lite_gguf_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}