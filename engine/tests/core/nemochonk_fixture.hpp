// tests/core/nemochonk_fixture.hpp - NemoChonk-Nano-95B-A7B's metadata for the synthetic-GGUF tests
// (no model, no GPU).  Shared by model_family_test (guards, geometry, layout) and nemochonk_forward_test.
//
// The values are the published IQ1_S header's: 40 blocks, hidden 3072, 16 Q heads x 256, 8
// full-attention blocks with one KV head, 24 GDN groups x 128 state, 512 experts top-10 through a
// 768-wide latent with one shared expert, hyper-connections 3.  A test passes its own smaller
// dimensions (and key length / indexer top-k) through NemoDims and the optional arguments.
#pragma once

#include "gguf_fixture.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace nemofixture {

struct NemoDims {
    uint64_t block_count, embd, heads, experts, used, shared, ff, conv, state, groups, v_heads, inner, hc,
        idx_heads, idx_key, latent;
};

inline const NemoDims kNemo = {40, 3072, 16, 512, 10, 1, 4096, 4, 128, 24, 24, 1536, 3, 4, 128, 768};
inline const uint64_t kNemoVocab = 262144;

/// The metadata a `nemochonk` GGUF carries, as the guard reads it.  `head_count_kv`, `feed_forward`
/// and `expert_feed_forward` are the per-block lists (0 where the block has none).  `key_len` and
/// `idx_top_k` default to the published file's values.
inline std::vector<fixture::Kv> nemochonk_metadata(const NemoDims& d, const std::vector<uint64_t>& head_count_kv,
                                                  const std::vector<uint64_t>& feed_forward,
                                                  const std::vector<uint64_t>& expert_feed_forward, uint64_t vocab,
                                                  uint64_t key_len = 256, uint64_t idx_top_k = 2048) {
    const std::string p = "nemochonk.";
    std::vector<fixture::Kv> kv = {fixture::str("general.architecture", "nemochonk"),
                                  fixture::u32(p + "block_count", d.block_count),
                                  fixture::u32(p + "embedding_length", d.embd),
                                  fixture::u32(p + "attention.head_count", d.heads),
                                  fixture::u32(p + "attention.key_length", key_len),
                                  fixture::u32(p + "attention.value_length", key_len),
                                  fixture::u32(p + "expert_count", d.experts),
                                  fixture::u32(p + "expert_used_count", d.used),
                                  fixture::u32(p + "expert_shared_count", d.shared),
                                  fixture::u32(p + "moe_latent_size", d.latent),
                                  fixture::u32(p + "ssm.conv_kernel", d.conv),
                                  fixture::u32(p + "ssm.group_count", d.groups),
                                  fixture::u32(p + "ssm.state_size", d.state),
                                  fixture::u32(p + "ssm.time_step_rank", d.v_heads),
                                  fixture::u32(p + "ssm.inner_size", d.inner),
                                  fixture::u32(p + "hyper_connection.count", d.hc),
                                  fixture::u32(p + "attention.indexer.head_count", d.idx_heads),
                                  fixture::u32(p + "attention.indexer.key_length", d.idx_key),
                                  fixture::u32(p + "attention.indexer.top_k", idx_top_k),
                                  fixture::u32(p + "vocab_size", vocab),
                                  fixture::f32(p + "attention.layer_norm_rms_epsilon", 1e-5f),
                                  fixture::u32s(p + "attention.head_count_kv", head_count_kv),
                                  fixture::u32s(p + "feed_forward_length", feed_forward),
                                  fixture::u32s(p + "expert_feed_forward_length", expert_feed_forward)};
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(fixture::str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

}  // namespace nemofixture
