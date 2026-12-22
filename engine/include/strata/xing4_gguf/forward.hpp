// Xing4.0-29B-A4B's model forward: embedding into the four mHC streams, every trunk block through
// layer_forward(), then the reference's stream mean + output_norm + LM head.
//
// The MTP draft block (blk.40.nextn.*) is deliberately outside this entry point: the reference itself ignores
// `model.layers.40.*`, so a first correct pass runs the 40 trunk blocks and leaves drafting to a later step.
#pragma once

#include "strata/xing4_gguf/geometry.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::xing4_0 {
struct KvCache;
}

namespace strata::xing4_0 {

using xing4_0::Geometry;

struct ForwardOptions {
    /// Latent KV cache.  nullptr runs one chunk with `n_kv == n_tok` (prompt-only).  With a cache the pass
    /// appends at `cache->len`, attends over everything visible, and advances `len` by n_tok on success.
    xing4_0::KvCache* cache = nullptr;
    /// First absolute position when there is no cache.  Ignored when `cache` is set (the cache knows).
    int first_pos = 0;
    bool want_logits = true;
    bool logits_last_only = false;
    /// Optional device [n_tok][n_embd] rows after the final output_norm, for a later MTP/verifier step.
    float* hidden_out = nullptr;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    /// Opt-in sampler adapter: give the caller the synchronized device logits row instead of the D2H copy
    /// (a 131k-vocabulary row is 512 KiB, and the device sampler wants it where it already is). `logits`
    /// then comes back empty. Borrowed until the next forward; the caller must finish sampling first.
    const float** device_logits_out = nullptr;
#endif
};

struct LoadOptions {
    /// Expert cache slots per routed layer.  0 = size from the VRAM free after the non-expert weights; 32 is
    /// the previous fixed count.  The CLI (`--expert-cache-slots`) and `STRATA_XING4_EXPERT_SLOTS` set it.
    int expert_cache_slots = 0;
    /// Keep one global LRU pool of routed experts instead of one fixed pool per layer.  The total slot count is
    /// `expert_cache_slots * routed layers`, so the VRAM budget is unchanged; layers that route more often can
    /// borrow slots from layers that do not.  `STRATA_XING4_CACHE_POLICY=global` turns it on.
    bool global_expert_cache = false;
    /// Load blk.<trunk_blocks> and make its draft forward available.  The speculative loop in run.cpp turns this
    /// on with `--spec N`; without it the block is not loaded and no VRAM is spent on it.
    bool enable_mtp = false;
};

/// The loaded model: every non-expert weight resident on the device and one expert arena, reused by every
/// pass.  `forward_prefill` is the one-shot convenience wrapper below; a decoder loop loads this once.
class Model {
public:
    static std::unique_ptr<Model> load(const std::string& gguf_path, const Geometry& g, std::string& err,
                                       const LoadOptions& load_opt = {});
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    /// Run one chunk.  The cache is advanced by `tokens.size()` on success.
    bool forward(const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err,
                 const ForwardOptions& opt = {});

    /// Start a request.  With the global cache's profile mode this rebuilds the pinned expert set from the routing
    /// counts of earlier requests; it is cheap (a few thousand counters) and does not touch the KV cache.
    void begin_request();

    /// Long-prompt prefill (opt-in, STRATA_XING4_LONG_PREFILL=1).  When `tokens` is more than `chunk`, lend the
    /// global expert pool's VRAM to the prompt pass and raise `chunk` to a size that fits, so a long prompt runs
    /// in a few large chunks instead of many small ones.  Returns true when the pool was lent; the caller must
    /// call end_prefill() before decoding.  A short prompt, the switch off or a prompt that fits the configured
    /// chunk returns false and leaves `chunk` unchanged.  `err` is set only on a hard failure.
    bool begin_prefill(int tokens, int& chunk, std::string& err);
    /// Give the lent VRAM back and restore the global expert pool for decoding.  Does nothing after a
    /// begin_prefill() that returned false.  Returns false (with `err`) when the pool cannot be restored.
    bool end_prefill(std::string& err);

    /// True when the MTP draft block was loaded (`LoadOptions::enable_mtp`).
    bool mtp_loaded() const;
    /// One draft-block pass.  `seeds` is device [tokens, hidden]: the trunk's normed hidden of each token's
    /// previous position.  The draft cache is advanced by `tokens.size()`; the caller rewinds it after a reject.
    /// `logits_last` (optional) is the last row on the host, `hidden_last` (optional) the last normed row on device.
    bool mtp_forward(const std::vector<int32_t>& tokens, const float* seeds, xing4_0::KvCache& cache,
                     std::vector<float>* logits_last, float* hidden_last, std::string& err);

    const Geometry& geometry() const;

private:
    struct Impl;
    explicit Model(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// Run one chunk.  `logits` is [vocab][rows] on return (rows = n_tok, or 1 with `logits_last_only`).  The
/// process-wide rope scaling is set from this geometry (Xing4 YaRN) before the first kernel launches.
bool forward_prefill(const std::string& gguf_path, const Geometry& g, const std::vector<int32_t>& tokens,
                     std::vector<float>& logits, std::string& err, const ForwardOptions& opt = {},
                     const LoadOptions& load_opt = {});

}  // namespace strata::xing4_0
