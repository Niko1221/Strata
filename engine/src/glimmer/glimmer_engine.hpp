#pragma once
// engine/src/glimmer/glimmer_engine.hpp - Inference engine interface for Muse-Glimmer 1.5 GGUF

#include "glimmer_config.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::glimmer {

struct SampleOptions {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 0;
    bool penalties_active() const {
        return penalty_last_n != 0 &&
               (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    }
#ifdef STRATA_GLIMMER_HIP
    // The HIP engine can keep generating past EOS when the request says ignore_eos=1
    // (PR #60); the CUDA engine stops at EOS and only the DONE finish label honours it.
    bool ignore_eos = false;
#endif
};

struct RunStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int generated_tokens = 0;
    int rounds = 0;
    int drafts_accepted = 0;
    int drafts_offered = 0;
    double setup_s = 0.0;
    double pp_s = 0.0;
    double decode_s = 0.0;
    double wall_s = 0.0;
    double tok_s = 0.0;
};

enum class KvMode { Fp16, Q8_0, Q5_0, Q4_0 };

#ifdef STRATA_GLIMMER_HIP
// Machine-class tuning knobs of the single-GPU HIP engine (PR #60), exposed as
// --tier-hot / --tier-slots / --chunk / --draft-tokens instead of hard-coded constants.
struct HipOptions {
    int hot_layers = -1;
    int slots = 4;
    int chunk = 128;
    int draft_tokens = 4;
};
#endif

struct BatchReq {
    int slot = 0;
    std::vector<int32_t> prompt_ids;
    int max_tokens = 128;
    SampleOptions opts;
    bool reuse_prefix = true;
};

struct BatchResult {
    int slot = 0;
    std::vector<int32_t> ids;
    RunStats stats;
};

class GlimmerEngine {
public:
    GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                  int gpus, int max_context, KvMode kv_mode = KvMode::Fp16,
                  bool elastic = false, int kv_init_tokens = 4096,
                  const std::string& mmproj_path = "", bool mmproj_keep_ram = true,
                  int image_cache_mib = 512,
                  const std::string& image_cache_dir = "",
                  int image_cache_disk_mib = 2048,
                  int image_cache_disk_days = 30,
                  int split_layer = 0,
                  int max_batch = 1
#ifdef STRATA_GLIMMER_HIP
                  , HipOptions hip = {}
#endif
                  );
    ~GlimmerEngine();

    const GlimmerConfig& config() const;
    const DFlashConfig& draft_config() const;
    int max_batch() const;
    int slot_capacity() const;
    size_t device_bytes(int dev) const;
    bool has_mmproj() const;
    const std::string& mmproj_path() const;

    // Prefill token IDs into the target KV cache starting at pos0 (no generation).
    // If on_chunk is provided, called after each chunk with (done, total); returning false invalidates cache and stops.
    void prefill_tokens(const int32_t* token_ids, int T, int pos0,
                        const std::function<bool(int done, int total)>& on_chunk = nullptr);

    // Inject projected [T, n_embd] float32 embeddings (e.g. from an external mtmd CPU vision reader)
    // directly into the target KV cache starting at pos0.
    // If on_chunk is provided, called after each chunk with (done, total); returning false invalidates cache and stops.
    void ingest_embeddings(const float* emb_f32, int T, int pos0,
                           const std::function<bool(int done, int total)>& on_chunk = nullptr);

    // Encode a PNG/JPEG/BMP image file on CPU/RAM using --mmproj and inject it into the KV cache.
    bool encode_and_ingest_image(const std::string& image_path, int pos0, int& out_tokens, std::string& err,
                                 const std::function<bool(int done, int total)>& on_chunk = nullptr);

    // Invalidate cached prompt prefix and mark explicit-position continuation invalid until a fresh pos0=0 write.
    void invalidate_cache();

    // Generate tokens from prompt_ids. If on_delta is provided, called with newly committed token IDs;
    // returning false from on_delta stops generation early. If on_prefill is provided, called after each
    // prefill chunk with (done, total, elapsed_ms); returning false cancels prefill cleanly.
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids, int max_tokens,
                                  const SampleOptions& opts, bool reuse_prefix,
                                  RunStats& stats,
                                  const std::function<bool(const std::vector<int32_t>&)>& on_delta = nullptr,
                                  int pos0_override = -1,
                                  const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill = nullptr,
                                  const std::vector<int32_t>* penalty_prompt_override = nullptr);

    // Multi-request batch entry point (opt-in --batch N).
    std::vector<BatchResult> generate_batch(const std::vector<BatchReq>& reqs);

    struct BatchStepSlot {
        int slot = 0;
        int pos = 0;
        int32_t tok = 0;
        const SampleOptions* opts = nullptr;
        std::mt19937_64* rng = nullptr;
        const std::vector<int32_t>* pen_hist = nullptr;
    };

    // Prefill prompt_ids into an isolated batch slot (0..max_batch()-1) with per-slot prefix reuse.
    // Returns false if cancelled by on_chunk (slot is marked kv_corrupted until next full prefill).
    bool prefill_slot(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                      const SampleOptions& opts, bool reuse_prefix,
                      std::mt19937_64& rng, std::vector<int32_t>& pen_hist,
                      int32_t& out_first_tok, int& out_cached, int& out_fresh,
                      double& out_pp_ms,
                      const std::function<bool(int done, int total, double elapsed_ms)>& on_chunk = nullptr,
                      const std::vector<int32_t>* penalty_prompt_override = nullptr);

    // Run one lockstep decode step across active batch slots (sub-batched up to kMaxDraft=16).
    void batch_decode_step(const std::vector<BatchStepSlot>& slots, std::vector<int32_t>& out_next);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::glimmer
