// src/ling32/ling32_tier_store.hpp - the expert store of Mode B / C: the routed-expert slabs of Section 4 spread over the card, pinned RAM and the SSD, a lookahead prefetcher,
// and the per-layer table of slab addresses the MoE kernels read through.  See ling32_tier.hpp and the plan (ling32_tier_planner.hpp).
//
//   tiers   hot prefix      one contiguous byte range [0, vram_prefix) of Section 4 on the card (read once, sequentially, O_DIRECT)
//           warm prefix     [vram_prefix, vram_prefix + ram_prefix) in pinned RAM (also one sequential O_DIRECT read); the GPU can read it in place (zero copy)
//           dynamic slots   VRAM slots (one max-slab each) filled by prefetch or staged on demand, evicted LRU
//           ring            pinned bounce ring the SSD reads land in (Mode C), 16 KiB aligned
//   lookahead   the engine hands ranked expert lists of layer il, made k layers earlier, to sink(); a worker thread turns them into async H2D copies (RAM -> slots) and
//               queue-depth-N O_DIRECT reads (SSD -> ring -> slots).  The prefetcher is a hint: the true routing decides, and a miss is loaded on demand (exact).
#pragma once

#include "ling32_engine.hpp"
#include "strata/ling32/ling32_tier.hpp"
#include "strata/ling32/ling32_tier_planner.hpp"

#include <memory>
#include <string>

namespace strata::ling32 {

struct StoreOptions {
    int device = 0;
    int max_tokens = 256;          // forward() batch size (sizes the host tables)
    bool zero_copy = false;        // a miss used by one token is read in place (pinned RAM / ring); false: always staged into a slot first
    bool adaptive_default = true;  // the adaptive warm tier is on by default where zero_copy and a RAM tier exist; main turns it off for MTP (its verify batches gain nothing: Strix ABAB -2 %)
    bool verify = true;            // compare a few slabs of every loaded tier with the file after the start-up fill
    int prefill_budget = 192;      // experts per layer prefetched for a batch (ranked union)
    bool turbo = false;            // --turbo-ssd: skip SSD-resident experts of decode layers once the covered routing mass reaches turbo_threshold (renormalised weights); NOT exact
    float turbo_threshold = 0.90f;
    int cpu_coexec = 0;            // experts per decode layer the CPU may compute instead of staging them to the card (0: off); needs float activations
    int cpu_threads = 0;           // worker threads for them (0: half the hardware threads)
    int prefill_min_batch = 128;   // a batch of fewer tokens is not prefetched (measured: 47-68 token prompts prefilled 27 % slower with the union prefetch, a 391-token one 6 % faster)
    bool quiet = false;
};

class ExpertStore : public Ling32Engine::ExpertProvider, public DemandSink {
public:
    // Allocates the tiers and fills them from the file (the Section 4 prefix reads).  `model` must have been loaded with load_experts = false.
    static std::unique_ptr<ExpertStore> create(const Ling32File& file, const GpuModel& model, const TierPlan& plan, const RankTable& ranks, const StoreOptions& opt, std::string& err);
    ~ExpertStore() override;

    // Ling32Engine::ExpertProvider
    const uint8_t* const* prepare(int il, int n_tokens, const int* d_ridx, int top_k, void* stream) override;
    void route_begin(int il, int n_tokens, const int* d_ridx, int top_k, void* stream) override;   // STRATA_L32_ROUTE_EARLY=1: the routing copy and its event are enqueued before the shared expert
    int passes() override;
    size_t release_bytes(size_t need) override;   // lazy latent KV: frees whole tail chunks of dynamic slots (>= need bytes if possible)
    size_t grow_bytes(size_t max_bytes) override;   // scratch regrow: re-allocates released chunks of dynamic slots (empty) after the engine freed its prefill scratch
    bool serves_mtp() override;   // the MTP layer's experts (GpuModel::mtp_pool) are served here as slots of the pool
    const uint8_t* const* next_pass(int j, void* stream) override;
    bool cpu_pending() override;
    void cpu_begin(int il, int n_tokens, const float* d_ah, float* d_gu, float* d_actp, float* d_ye, void* stream) override;
    void cpu_after_gu(void* stream) override;
    void cpu_after_act(void* stream) override;
    void cpu_before_combine(void* stream) override;
    void layer_hint(int il, int n_tokens, bool prev_done = false) override;
    void set_span_hint(bool on);      // run-time switch of the layer-major next-layer hint (A/B in one process)
    void begin_forward(int n_tokens) override;
    void end_forward() override;
    // DemandSink
    void on_prediction(int target_layer, int k, const int* ranked, int n_tokens, int top_n) override;
    bool wants_prediction(int n_tokens) const override;

    TierStats stats() const;
    void reset_stats();
    void set_prefetch_width(int w);   // experts per layer prefetched for a decode token (a run-time knob of the measurements)
    void set_turbo(bool on);          // run-time switch of --turbo-ssd (only if the store was created with it)
    void set_route_buffers(float* d_rw, float* d_ye) override;
    void set_cpu(int max_experts);    // run-time: experts per decode layer computed on the CPU (0: off)
    void set_pf_k(int k);             // the predictor that drives prefetching: 1, 2 or 4 (0: the mode own)
    void set_policy(int scan, int hint_rank, int inflight_mb, int lead = -1);   // rank cut-off of the predicted list (confidence gate), residency hints (predicted ranks that protect a resident expert), cap on unfinished prefetch MB; -1: unchanged
    void set_miss_stage(bool stage);  // false: a miss used by one token is read in place; true: always copied into a slot first
    std::string report() const;
    uint64_t gpu_bytes() const;     // what the store allocated on the card
    uint64_t pinned_bytes() const;  // pinned host memory (warm prefix + ring + staging)

private:
    struct Impl;
    ExpertStore() = default;
    Impl* p_ = nullptr;
};

}  // namespace strata::ling32
