#pragma once
#include "strata/hy4flash_gguf/vision.hpp"
#include <cstdint>
#include <string>
#include <vector>
#include <functional>
#include "strata/hy4flash_gguf/round_state.hpp"

namespace strata::hy4_flash {

struct Geometry;
struct DenseResidency;
class PeerExpertTier;

/// Wall-clock time per phase, including host work and waits.
struct PhaseTime {
    double engram_read = 0.0;   ///< reading Engram rows out of the 67 GB table
    double engram_gpu = 0.0;    ///< the Engram layer itself
    double weights = 0.0;       ///< uploading or looking up this block's dense weights
    double attention = 0.0;     ///< hc_pre, the MLA chain, hc_post
    double moe = 0.0;           ///< the router, the experts, the shared expert - and the slice fetch, which
                                ///< is inside the expert loop by design and cannot be split out without
                                ///< serialising the thing the fetch exists to overlap
    double dense_ffn = 0.0;     ///< the one block that has one
    double head = 0.0;          ///< the output head
    double total = 0.0;         ///< the whole call, so the unattributed remainder is visible
    int passes = 0;
    // Inside `moe`: the slice fetch, split three ways, because "the expert loop is slow" is not an answer.
    double fetch_wait = 0.0;    ///< blocked on a way's previous copy - i.e. on the GPU, not on the file
    double fetch_read = 0.0;    ///< the memcpy out of the mapping - i.e. on the file
    double fetch_post = 0.0;    ///< enqueueing the copies and the events
    long fetches = 0;
    // The fetcher counts cumulatively; these hold what has already been attributed.
    double seen_wait = 0.0, seen_read = 0.0, seen_post = 0.0;
    long seen_fetch = 0;
};

/// Capture intermediate target activations on device when requested by a drafter.
struct Geometry;
struct DflyCapture {
    enum class Mode { prefill_tail, verify_window };
    // ---- set by the caller before `init` / each pass
    Mode mode = Mode::verify_window;
    std::vector<int> sel_blocks;     ///< block ids whose selection is kept; each must be a sparse block
    // ---- set by `init`
    int capacity_rows = 0, n_embd = 0, key_dim = 0, kpool = 0, sel_cap = 0, n_idx_layers = 0;
    void* hidden = nullptr;          ///< device f32 [capacity_rows, n_embd]
    std::vector<void*> sel;          ///< device i32 [capacity_rows, sel_cap], one per `sel_blocks`
    std::vector<void*> vg;           ///< device f32 [kpool - 1 + capacity_rows, 2 * key_dim], per indexer layer
    // ---- set by a successful pass
    bool valid = false;
    bool has_window = false;         ///< `vg` holds this pass's window (verify_window)
    bool engaged = false;            ///< the selection was in force for the kept row(s)
    int pos_begin = 0;               ///< absolute position of the first kept row
    int n_rows = 0;                  ///< rows kept in `hidden`
    int n_sel = 0;                   ///< cells per row in `sel`
    int win_start = 0;               ///< absolute position of `vg` row 0
    int win_rows = 0;                ///< rows valid in `vg`
    uint64_t generation = 0;         ///< bumped by every successful fill

    bool init(const Geometry& g, int capacity_rows, std::string& err);
    void release();
    ~DflyCapture() { release(); }
    DflyCapture() = default;
    DflyCapture(const DflyCapture&) = delete;
    DflyCapture& operator=(const DflyCapture&) = delete;
};

/// Run a chunk of target tokens through the trunk and output head.
struct ForwardOptions {
    VisionPrompt* picture = nullptr;
    /// Called when the trunk expert tier is allocated or resized (slots and usable expert bytes).
    void (*on_expert_tier)(int slots, std::size_t bytes) = nullptr;
    /// Called after each block with the 4-stream state on the device, [hidden, hc, n_tok]. A test uses it to
    /// compare against the model; return false to stop the pass.
    bool (*on_block)(int block, const float* state, void* user) = nullptr;
    /// Observe the device attention output before gating and the output projection.
    void (*on_attn)(int block, const float* kqv, void* user) = nullptr;
    /// Called with the block's routed expert ids on the device, [top_k, n_tok], for the blocks that route.
    void (*on_routing)(int block, const int32_t* ids, void* user) = nullptr;
    /// Plan 3 Y1: optional top-32 router dump callback (device ids[32], ranking scores[32] for token 0).
    void (*on_routing_top32)(int block, const int32_t* ids32, const float* scores32, void* user) = nullptr;
    /// Plan 3 Y1: optional early next-layer router hook called right after block `block`'s attention half
    /// with the predicted top-16 expert IDs for `next_block` (host int32_t[16]).
    void (*on_early_routing)(int block, int next_block, const int32_t* pred_ids16, void* user) = nullptr;
    void* user = nullptr;
    /// Replace the state after each block with this (the model's own `l_out`), so no drift accumulates. A
    /// diagnostic: it attributes error per block instead of measuring the accumulation. nullptr = off.
    const float* (*teacher_state)(int block, void* user) = nullptr;
    /// Fill scratch with a NaN pattern rather than zero, so a read-before-write shows up as NaN in the
    /// logits instead of a quiet 0.
    bool poison_scratch = false;
    /// The latent KV cache. nullptr: single-chunk, `n_kv == n_tok`. Given one, the pass appends at
    /// `cache->len` and attends over everything cached, and advances `len` by `n_tok` on success - so the
    /// caller just calls again with the next token.
    struct KvCache* cache = nullptr;
    /// The position of the first token. 0 for a prefill; for decode it is the cache's length, so RoPE and the
    /// causal mask see the real position rather than 0 again. Ignored when `cache` is set, which knows it.
    int first_pos = 0;
    /// Retain dense weights on device across calls.
    struct DenseResidency* dense = nullptr;
    /// Device budget for expert weights in bytes. Requires a persistent dense residency.
    std::size_t expert_vram_bytes = 0;
    /// Keep each trunk expert in a permanent GPU slot or the complementary RAM pool.
    bool resident_experts = false;

    /// Every token of the sequence so far, by absolute position. The Engram hash reads TWO PREDECESSORS, and
    /// during decode they are behind the one token being passed in - without this a decode step would hash as
    /// though it were at the start of a sequence, which is a different row and so a different answer.
    const std::vector<int32_t>* history = nullptr;
    /// Accumulate per-phase wall clock here. nullptr: no timing, and no synchronisation added for it.
    PhaseTime* timing = nullptr;
    /// false: run the trunk and append to the cache, but do not project the output head - `logits` comes
    /// back empty. What a prompt chunk that is not the last one wants: nothing reads its rows, and the head
    /// is 371 MB of weight (120,832 x 3,072), 0.24 ms a chunk that would otherwise be spent per chunk.
    bool want_logits = true;
    /// Return only the last vocabulary row when the caller needs the next-token logits.
    bool logits_last_only = false;
    // Optional caller-owned device rows after hc_head + output_norm, for MTP.
    // Same row selection as logits. The buffer must outlive any captured graph.
    float* hidden_out = nullptr;
    bool hidden_all_rows = false;
    bool speculative = false;
    bool decode_equivalent = false; // preserve single-column projection arithmetic in verify windows
    // Opt-in sampler adapter: return synchronized device logits instead of D2H.
    // Borrowed until the next forward; callers must finish sampling first.
    const float** device_logits_out = nullptr;
    /// Copy what a drafter needs out of this pass (see `DflyCapture`). nullptr: nothing. Needs a cache, a
    /// resident dense set and `want_logits`. Exact verify windows with resident experts can use
    /// graphs cached by (width, indexer engagement); STRATA_HY4_FLASH_DFLY_GRAPH=0 keeps eager execution.
    DflyCapture* dfly = nullptr;
    /// Exact 1–4-row verification requires a cache and one indexer plan for the entire window.
    bool exact_columns = false;
    /// C11: Dynamic wide-batch verification (`W = 9..32`) for `SuffixSamV2` verbatim bursts (0-ULP vs W=1 AR).
    bool wide_verify = false;
    /// Enable CUDA decode graphs (--decode-graphs; default ON on single GPU, guarded OFF with multi-GPU peer).
    bool decode_graphs = true;
    /// Multi-GPU mode: 0 = single, 1 = peer VRAM expert pooling (--gpu-mode peer), 2 = layer-split (--gpu-mode layer-split).
    int gpu_mode = 0;
    /// Optional layer-split specification (e.g. "auto" or "21,21").
    std::string layer_split_spec;
    /// Optional out-of-process IPC (X2) or remote-PC TCP (X3) peer worker endpoint (ipc://... or tcp://host:port).
    std::string remote_peer_spec;
    /// Plan 3 S9: optional mirror/secondary-drive shard path (or comma-separated paths) for NVMe read striping.
    std::string ssd_mirror_spec;
    /// Optional external un-numbered Engram GGUF path (--engram <path>); empty enables automatic sibling ngram.gguf discovery.
    std::string engram_path;
    /// Suppress Engram loading & execution (--no-engram), ignoring any sibling ngram.gguf or Shard 2.
    bool no_engram = false;
    /// Load-time BF16 -> Q8_0 dense trunk compression (-1 = auto on tight VRAM < 20 GiB or --expert-vram <= 16 GiB, 0 = off, 1 = force on).
    int dense_q8 = -1;
    /// Extra VRAM headroom reserved before open_expert_tier when a companion drafter (e.g. DFly2.1)
    /// will be loaded after prepare_experts(). Cleared once the drafter is loaded to avoid double-counting.
    std::size_t draft_vram_reserve = 0;
    /// Optional cancellation callback polled inside multi-layer / multi-chunk prefill loops.
    /// Return true to abort prefill promptly and cleanly restore lent expert-pool and indexer state.
    std::function<bool()> cancel;
    /// Optional output flag set to true when forward_prefill returns false due to `cancel()`.
    bool* cancelled_out = nullptr;
    /// Strictly opt-in residency-aware routing prior (`--route-prior <lambda>` / `STRATA_ROUTE_PRIOR`, default 0.0 = OFF).
    /// When > 0 on partial-VRAM tiers, adds +lambda to finite selection rank for VRAM-resident experts while keeping
    /// output weights strictly unbiased.
    float route_prior_lambda = 0.0f;
    /// 18A: scalar RoPE position offset for post-image follow-up text turns reusing an image prefix (0 = standard).
    int32_t rope_delta = 0;
    /// Bucket B (ARCH-5/9): optional offline Zipf STRP profile path (`--expert-profile`) for warm-heat/hot-pool seeding.
    std::string expert_profile_path;
    /// Bucket B (17I): strictly opt-in non-destructive expert mask path (`--expert-mask`, empty = 0-ULP stock).
    std::string expert_mask_path;
    /// Bucket B (17I): strictly opt-in router profiler output path (`--expert-stats-out`, empty = 0-ULP stock).
    std::string expert_stats_out_path;
    /// C2: keep `output.weight` in native BF16 even on <= 16.5 GiB cards (`--lm-head-bf16`).
    bool lm_head_bf16 = false;
    /// D11/F11: explicit CPU expert worker count (`--pool-workers <N>`, 0 = auto via plan_pool_workers).
    int cpu_workers = 0;
    /// Phase B (46-5): Optional exact-greedy bitplane LM head output (`>= 22 GiB`, `T = 1..16`).
    /// When set on a greedy pass without full-logits request, if `vhead_bitplane` is active it skips
    /// the full vocab GEMV + logits D2H and fills `*greedy_argmax_out` (and optional `*greedy_scores_out`).
    /// If `vhead_bitplane` is inactive, leaves `*greedy_argmax_out` empty so caller falls back seamlessly.
    std::vector<int32_t>* greedy_argmax_out = nullptr;
    std::vector<float>* greedy_scores_out = nullptr;
};

struct ForwardV3Stats {
    uint64_t t1_submitted = 0;
    uint64_t t1_published = 0;
    uint64_t t1_skipped = 0;
    uint64_t dev_hits_skip = 0;
    uint64_t engram_norm_skips = 0;
    uint64_t super_moe_16k_calls = 0;
    uint64_t super_moe_mixed_calls = 0;
    uint64_t super_moe_cpu_tail_experts = 0;
    uint64_t c4_l3_prefetches = 0;
    uint64_t pcie_probe_gbps_x10 = 0;
    uint64_t l2_persist_mib_active = 0;
    uint64_t host_pinned_embd_active = 0;
    uint64_t output_q8_active = 0;
    uint64_t dense_q8_packed_tensors = 0;
    uint64_t bf16_lm_state_saved_mib = 0;
    uint64_t resident_pdl_passes = 0;
    uint64_t dfly_async_rewinds = 0;
    uint64_t entropy_quota_layers = 0;
    uint64_t zipf_warm_experts = 0;
};
ForwardV3Stats forward_v3_telemetry() noexcept;

/// 17I: Opt-in router profiler controls (`STATS_RESET` / `STATS_DUMP` in --serve and CLI).
void forward_expert_stats_reset(DenseResidency& dense);
bool forward_expert_stats_dump(DenseResidency& dense, const std::string& path, std::string& err);

/// M1: Runtime prefill chunk cap override & temporary scratch release for pre-READY OOM retry ladder.
void forward_set_prefill_chunk_cap(int chunk) noexcept;
void forward_release_temp_scratch(DenseResidency& dense);
/// D4: Pre-warm hot/initial expert pool slots before READY (profile-guided or balanced round-robin).
void forward_prewarm_expert_pool(DenseResidency& dense, const Geometry& g, const ForwardOptions& opt);

/// Preload the ordinary host copy or seed the bounded GPU/RAM pools before the first request.
bool prepare_experts(const std::string& path, const Geometry& g, const ForwardOptions& opt,
                              std::string& err);

/// Return whether every routed expert has a device slot. The first forward pass allocates
/// the tier from the available device memory, up to the configured budget. Before then
/// this returns false. Partial residency can select different prefill and decode paths.
bool dense_experts_complete(const DenseResidency& res);

bool expert_window_enabled();

/// Borrowed embedding and output head views are valid only while the residency is alive.
struct DflyTargetWeights {
    const void* token_embd = nullptr;
    int token_embd_type = 0;
    std::vector<int64_t> token_embd_shape;
    const void* output = nullptr;
    int output_type = 0;
    std::vector<int64_t> output_shape;
    const PeerExpertTier* peer_lm = nullptr;
};
bool dfly_target_weights(const DenseResidency& res, DflyTargetWeights& out, std::string& err);

/// Rewind the indexer after verification to the prefix the caller accepted.
bool dfly_rewind(DenseResidency& res, struct KvCache& cache, const DflyCapture& cap, int new_len,
                 std::string& err);

/// DIAGNOSTIC: the indexer's live state as bytes, for an exact comparison between two histories that should
/// be the same: host `{n_pool, carry, valid_pos}`, the device `{carry, n_pool}`, every layer's pooled rows
/// `[0, n_pool)` and in-flight rows `[0, carry)`. Dead tails are deliberately not included.
bool dfly_indexer_snapshot(const DenseResidency& res, std::vector<unsigned char>& out, std::string& err);

enum class DflyResetResult { clean, restart_worker };
/// After ANY failure that may have left the device ahead of the host: wait for all device work, write the
/// indexer's device pair to zero unconditionally (the ordinary rewind returns early when host == target),
/// zero the host mirror and `cache.len`. `restart_worker` when the CUDA context cannot be trusted.
DflyResetResult dfly_abort_reset(DenseResidency& res, struct KvCache& cache, std::string& err);

/// Per-layer compute chunk width selected for this GPU/arch.
int prefill_compute_chunk();
/// Maximum tokens accepted by one forward_prefill call.
int prefill_chunk_max();

// Borrow a device weight already owned by the target residency (embedding/head).
const void* forward_weight(DenseResidency& dense, const std::string& name, int& type);
struct IndexerCache* forward_indexer(DenseResidency& dense);
struct IndexerCache* forward_ensure_indexer(DenseResidency& dense, const Geometry& g, int n_blocks, int max_tokens);
void forward_commit_device(DenseResidency& dense,const struct RoundVerdict* verdict,void* stream);
void forward_commit_mirror(DenseResidency& dense,KvCache& cache,const struct RoundVerdict& verdict);
/// Record expert cache heat only for the `accepted_rows` accepted after speculative window verification.
void forward_observe_window_heat(DenseResidency& dense, int accepted_rows);
/// Plan 3 S10 / X1: export/import compact uint16_t expert heat scores (~42 KB) for session parking & warm restart.
void forward_export_heat(const DenseResidency& dense, std::vector<uint16_t>& out);
void forward_import_heat(DenseResidency& dense, const std::vector<uint16_t>& in);
/// Plan 3 S11: true when the Direct-IO SSD expert store is actively backing misses from disk.
bool forward_ssd_active(const DenseResidency& dense);
/// Plan 3 Y2: notify expert heat tables whether speculative drafting is active (3*fast vs 6*fast).
void forward_set_drafting(DenseResidency& dense, bool drafting);
// Experimental bounded GPU loop. False without error means not warmed/supported;
// it has queued no work and the caller may use the normal serving path.
bool forward_device_loop(DenseResidency& dense,KvCache& cache,const Geometry& g,
    class Mtp& mtp,class GpuSampler& sampler,const std::vector<int32_t>& history,float* hidden,
    int remaining,int draft_tokens,const std::vector<int32_t>& stops,
    const std::function<bool()>& cancel,const std::function<void(int32_t)>& emit,
    DeviceLoopState& result,std::string& error);

/// `logits` comes back as [vocab, n_tok]. False on error, with `err` set.
bool forward_prefill(const std::string& gguf_path, const Geometry& g, const std::string& pack_dir,
                     const std::vector<int32_t>& tokens, std::vector<float>& logits, std::string& err,
                     const ForwardOptions& opt = {});

/// Persistent device storage for dense weights, populated on first use.
struct OffloadCounters {
    uint64_t expert_bytes=0,transfers=0,hits=0,misses=0;
    uint64_t window_layers=0,window_entries=0,window_unique=0;
};
struct DenseResidency {
    struct Slot;
    /// Keep the model metadata and its backing mapping alive with the residency.
    struct Open;
    Open* file = nullptr;
    /// Retain device scratch and the expert fetcher across passes.
    struct Work;
    Work* work = nullptr;
    /// The Engram token map, 120,832 entries, read from the pack once instead of once per step.
    std::vector<int32_t> token_map;
    /// One per trunk block, and one more at the end for the embedding and output head.
    std::vector<Slot*> slots;
    bool kv_pos_filled = false;    ///< kv_pos[i] == i, so it is written once for the whole reservation
    std::size_t host_bytes = 0;    ///< trunk expert bytes preloaded into the ordinary host file cache
    std::size_t bytes = 0;         ///< the dense weights it holds on the device, for a budget line
    // Actual allocated expert capacity and cache counters.
    int tier_slots = 0;            ///< experts the tier can hold
    int tier_filled = 0;           ///< how many it holds
    std::size_t tier_bytes = 0;
    long tier_hits = 0, tier_misses = 0;
    unsigned long long cpu_experts = 0, cpu_result_bytes = 0; // CPU-computed misses, separate from weight DMA
    unsigned long long h2d_bytes = 0;   ///< read from the host for the misses
    unsigned long long d2d_bytes = 0;   ///< copied on the card for the hits
    // Published after a completed forward; includes prefill-ring weight DMA.
    // Metadata, Engram, dense weights and MTP residency are excluded.
    OffloadCounters offload;
    DenseResidency() = default;
    ~DenseResidency();
    DenseResidency(const DenseResidency&) = delete;
    DenseResidency& operator=(const DenseResidency&) = delete;
};

/// Collect per-step Engram row-read timing and reuse counts.
void engram_read_cost(double& secs, long& steps, long& requests, long& recur, long& distinct);

/// Bytes of host RAM saved by Stage W2 cache_complement planner (0 B pinned on 96 GB full-resident GPUs,
/// plus OS safety-floor capping on partial-VRAM hosts).
std::uint64_t forward_cache_complement_saved_bytes() noexcept;

}  // namespace strata::hy4_flash
