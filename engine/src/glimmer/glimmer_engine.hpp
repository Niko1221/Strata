#pragma once
// engine/src/glimmer/glimmer_engine.hpp - Cleanroom Muse-Glimmer 1.5 GGUF + DFlash-2 + C1-C64 + Hybrid CPU/GPU engine

#include "glimmer_model.hpp"
#include <cstdint>
#include <functional>
#include <memory>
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
    int logprobs_k = -1;
    std::vector<int32_t> allowed_token_ids;
    bool penalties_active() const {
        return penalty_last_n != 0 &&
               (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    }
};

struct RunStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int generated_tokens = 0;
    int rounds = 0;
    int drafts_accepted = 0;
    int drafts_offered = 0;
    int suffix_rounds = 0;
    int suffix_accepted = 0;
    double setup_s = 0.0;
    double pp_s = 0.0;
    double decode_s = 0.0;
    double wall_s = 0.0;
    double tok_s = 0.0;
};

enum class KvMode {
    Auto = -1,
    Fp16 = 0,
    Q8_0 = 1,
    Q5_0 = 2,
    Q4_0 = 3,
    Q4_1 = 4,   // Meta QAD-native asymmetric INT4 global KV (group 32, 320 B/layer/tok)
    NvFp4 = 5   // Meta QAD-native Blackwell FP4 global KV (1x16 E2M1+E4M3, 288 B/layer/tok)
};

// Only the FP16 fallback attention kernels accept DFlash-2 tree ancestor masks.
// Quantized KV modes must run through fatc::launch_gqa16_splitk_tc or fail closed.
inline constexpr bool tree_verify_kv_fallback_allowed(bool active_tree_verify, KvMode mode) noexcept {
    return !active_tree_verify || mode == KvMode::Fp16;
}

enum class VisionDeviceMode {
    Auto = 0,   // CPU (0 VRAM) on < 23.5 GiB discrete; lazy GPU (120s unload) on >= 23.5 GiB / UMA
    Cpu = 1,
    Gpu = 2
};

struct GlimmerControlVector {
    std::string path;
    float scale = 1.0f;
};

// More than two cards, --layer-split and request lanes are in glimmer_engine.cu only; the HIP, SYCL and Metal engines share
// this header and glimmer_main.cpp.
#if defined(STRATA_GLIMMER_HIP) || defined(STRATA_GLIMMER_SYCL) || defined(STRATA_GLIMMER_METAL)
#define GLIMMER_CUDA_ENGINE 0
#else
#define GLIMMER_CUDA_ENGINE 1
#endif

struct GlimmerEngineOptions {
    std::string target_gguf;
    std::string draft_gguf;
    int gpus = 1;
    int max_context = 131072;
    KvMode kv_mode = KvMode::Auto;          // Global layer KV format (Auto picks optimal per VRAM/arch)
    KvMode swa_kv_mode = KvMode::Auto;      // Local SWA layer KV format (Auto = FP16, or Q8_0 on high-C pressure)
    bool elastic = false;
    int kv_init_tokens = 4096;
    int parallel_slots = 1;                 // 1..64 concurrent slots (C1..C64 continuous batching)
    int prefill_chunk = 0;                  // 0 = auto from planner (256 tight, 512/1024 ample)
    int host_selector = -1;                 // -1 = auto (ON <= 16 GiB), 0 = GPU, 1 = Host RAM (saves 197.3 MiB)
    int cpu_ffn_groups = -1;                // -1 = auto from planner (0 on >=12-16G, 16..36 on 8-10G), 0..78 explicit
    int suffix_mode = -1;                   // -1 = auto (ON standalone & chained), 0 = off, 1 = force on
    int suffix_strict = -1;                 // -1 = env/default (1), 0 = legacy suffix gating, 1 = strict (wide/cursor only)
    int draft_offer_k = 15;                 // 4, 7, 8, or 15 proposals verified per DFlash-2 round
    bool draft_offer_k_explicit = false;    // true when user explicitly passed --draft-k
    int df2_selector = -1;                  // -1 = env/default (tree), 0=greedy, 1=bellman, 2=viterbi, 3=tree
    float df2_tau = -1.0f;                  // <= 0 = env/default (1.5f), else softmax calibration tau in [0.1, 10.0]
    float df2_beta0 = -1.0f;                // < 0 = env/default (0.5f), else row-0 bilinear weight in [0.0, 2.0]
    float df2_beta_deep = -1.0f;            // < 0 = env/default (0.5f), else row>=1 bilinear weight in [0.0, 2.0]
    float df2_gamma = -1.0f;                // <= 0 = env/default (1.0f), else tree depth discount in [0.1, 1.0]
    float df2_logz = -1.0f;                 // < 0 = env/default (0.0f), else full-vocab logZ power in [0.0, 2.0]
    float df2_tau_ramp = -1.0f;             // < 0 = env/default (0.0f), else per-depth tau ramp in [0.0, 1.0]
    int df2_adaptive = -1;                  // -1 = env/default (0), 0 = fixed width, 1 = adaptive W in {4,8,16}
    int split_layer = 0;                    // 0 = auto byte-balanced dual-GPU layer cut
    std::vector<int> layer_counts;          // layers per card (--layer-split a,b,c...), empty = auto
    int lanes = 1;                          // engines that will share the weights: > 1 leaves the spare memory to them
    int prefill_fp8 = -1;                   // -1 = auto (ON on SM89/120/121), 0 = force BF16/FP16, 1 = force FP8
    bool fast_exp2 = false;
    bool disable_tc16 = false;
    bool profile_ops = false;
    bool profile_rounds = false;
    std::string mmproj_path;
    VisionDeviceMode vision_mode = VisionDeviceMode::Auto;
    bool mmproj_keep_ram = true;
    int image_cache_mib = 512;
    std::string image_cache_dir;
    int image_cache_disk_mib = 2048;
    int image_cache_disk_days = 30;
    std::string kv_spill_dir;               // Optional NVMe directory for Tier-2 KV spill / persistent snapshots
    std::vector<GlimmerControlVector> control_vectors; // Opt-in runtime control vectors (standard controlvector GGUF)
    int control_vector_first = 0;           // 0 = default first layer 1
    int control_vector_last = 0;            // 0 = default last layer
    int control_vector_single = -1;         // --cvec-dir single:L source layer; -1 = per-layer
    int cvec_mode = 1;                      // 0 = project, 1 = add (default)
    std::string conversation_spill_dir;      // --conversation-spill-dir: root for the solo conversation KV disk save (HIP only)
    bool conversation_spill_persist = false; // --conversation-spill-persist: save the solo KV cache to disk on shutdown and adopt it at start (HIP only)
    int slot_cache_mib = 0;                 // Host-RAM conversation slot KV cache budget in MiB (0 = off; #11341/#11286)
    int tp_mode = -1;                       // Dual-GPU mode: -1 = auto, 0 = layer-split, 1 = 2-GPU tensor parallel
    int vram_reserve_mib = 0;               // 0 = auto safety reserve, >0 = user VRAM work-reserve floor in MiB (#12760)
    double vram_gib_cap = 0.0;              // Optional VRAM cap (--vram-gib N, 0 = disabled, else >= 4.0)
    std::string rank1_adapter_path;         // Optional rank-1 safetensors / PEFT dir (e.g. Thinkingless)
    float rank1_scale = 1.0f;               // Multiplier applied on top of adapter lora_alpha / r
};

struct BatchSlotStep {
    int slot = 0;
    int32_t token_id = 0;
    bool finished = false;
    std::string finish_reason;              // "stop", "length", "cancel"
    int generated = 0;
    double decode_ms = 0.0;
};

struct EngineRuntimeInfo {
    std::string arch_class;
    std::string global_kv_name;
    std::string swa_kv_name;
    int batch_slots = 1;
    int max_context = 0;
    int swa_ring_cap = 0;
    int draft_ring_cap = 0;
    int cpu_ffn_layers_split = 0;
    int total_cpu_ffn_groups = 0;
    bool dflash_loaded = false;
    bool host_selector_active = false;
    bool suffix_enabled = false;
    bool fp8_prefill_active = false;
    bool paged_batch_active = false;
    bool tp_active = false;
    bool kv_headmajor_fp16 = false;
    int slot_cache_mib = 0;
    uint64_t vram_reserve_bytes = 0;
    bool conversation_spill_persist = false;
    std::string conversation_spill_dir;   // resolved fp-<fingerprint> folder, empty when not persisted
    bool conversation_spill_restored = false;
    uint64_t kv_tier2_ssd_bytes = 0;
    std::string kv_spill_dir;
    size_t vram_bytes[8] = {};
    size_t host_ffn_bytes = 0;
};

// How a prompt read can end before its prompt does (#11028). `on_prefill_chunk` of batch_admit may set `want`:
// 's' ends the read, 'y' parks what is read in the slot for a later admission to go on from. For a solo read,
// returning false from on_prefill with `park_slot` set parks it in that slot. `ended` / `read` say what happened.
struct ReadHook {
    char want = 0;
    int park_slot = -1;
    char ended = 0;
    int read = 0;
};

class GlimmerEngine {
public:
    ReadHook read_hook;

    explicit GlimmerEngine(const GlimmerEngineOptions& options);
    // A lane: its own KV, streams and work memory on the weights `primary` loaded.  One thread at a time per engine.
    GlimmerEngine(const GlimmerEngineOptions& options, const GlimmerEngine& primary);

    // Backward-compatible constructor forwarding to GlimmerEngineOptions
    GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                  int gpus, int max_context, KvMode kv_mode = KvMode::Fp16,
                  bool elastic = false, int kv_init_tokens = 4096,
                  const std::string& mmproj_path = "", bool mmproj_keep_ram = true,
                  int image_cache_mib = 512,
                  const std::string& image_cache_dir = "",
                  int image_cache_disk_mib = 2048,
                  int image_cache_disk_days = 30,
                  int split_layer = 0);
    ~GlimmerEngine();

    const GlimmerConfig& config() const;
    const DFlashConfig& draft_config() const;
    const EngineRuntimeInfo& runtime_info() const;
    size_t device_bytes(int dev) const;
    int batch_slots() const;
    bool has_mmproj() const;
    const std::string& mmproj_path() const;

    // Prefill token IDs into target KV cache starting at pos0 (no generation).
    void prefill_tokens(const int32_t* token_ids, int T, int pos0,
                        const std::function<bool(int done, int total)>& on_chunk = nullptr);

    // Inject projected [T, n_embd] float32 embeddings (from CPU or GPU vision reader) into target KV cache.
    void ingest_embeddings(const float* emb_f32, int T, int pos0,
                           const std::function<bool(int done, int total)>& on_chunk = nullptr);

    // Encode a PNG/JPEG/BMP image file using --mmproj and inject into KV cache.
    bool encode_and_ingest_image(const std::string& image_path, int pos0, int& out_tokens, std::string& err,
                                 const std::function<bool(int done, int total)>& on_chunk = nullptr,
                                 const std::function<bool()>& should_cancel = nullptr);

    // Invalidate cached prompt prefix.
    void invalidate_cache();

#if !defined(STRATA_GLIMMER_SYCL) && !defined(STRATA_GLIMMER_HIP) && !defined(STRATA_GLIMMER_METAL)
    const std::string& last_lp_line() const;
#endif

    // HIP only: write the live solo conversation KV cache to --conversation-spill-dir
    // (fp-<model fingerprint>/conv.bin) when --conversation-spill-persist is set.
    // Called on a graceful shutdown (QUIT / EOF); a failed or refused save leaves
    // any previous file untouched.  Returns true when a file was written.
    bool save_conversation_spill_on_shutdown();

#if !defined(STRATA_GLIMMER_SYCL)
    // Match longest cached prefix against expanded text/multimodal token IDs (read-only query).
    int match_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                            const std::function<int(int)>& clamp_fn = nullptr) const;

    // Match AND restore longest cached prefix (live KV, SWA host-RAM checkpoint, or HostSlotCache
    // park/restore) before explicit multimodal prefill_tokens/ingest_embeddings (#12314).
    int prepare_cached_prefix(const std::vector<int32_t>& expanded_ids, bool reuse_prefix,
                              const std::function<int(int)>& clamp_fn = nullptr);

    // Single-snapshot image preparation: hashes raw file bytes, hits RAM/disk cache or encodes to canonical BF16.
    bool prepare_image(const std::string& image_path, uint64_t& out_hash, int& out_tokens,
                       std::vector<uint16_t>* out_bf16, std::string& err,
                       const std::function<bool()>& should_cancel = nullptr);

    // Solo generation retaining an explicit expanded prefix (used for multimodal prefix caching).
    std::vector<int32_t> generate_with_prefix_cache(
        const std::vector<int32_t>& prompt_ids, int max_tokens,
        const SampleOptions& opts, bool reuse_prefix,
        RunStats& stats,
        const std::function<bool(const std::vector<int32_t>&)>& on_delta,
        int pos0_override,
        const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill,
        const std::vector<int32_t>* penalty_prompt_override,
        const std::vector<int32_t>* cache_prefix_override);
#endif

    // Solo generation (C1: supports DFlash-2, standalone adaptive Suffix Lookahead, hybrid CPU+GPU FFN, CUDA Graphs).
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids, int max_tokens,
                                  const SampleOptions& opts, bool reuse_prefix,
                                  RunStats& stats,
                                  const std::function<bool(const std::vector<int32_t>&)>& on_delta = nullptr,
                                  int pos0_override = -1,
                                  const std::function<bool(int done, int total, double elapsed_ms)>& on_prefill = nullptr,
                                  const std::vector<int32_t>* penalty_prompt_override = nullptr);

    // Golden-36 teacher-forcing evaluator matching engine/tests/ling32/golden_compare.py exact binary contract:
    // Feeds prompt_ids, then cont_ids[0..tf_count-1] one decode step at a time, recording top_k sorted token IDs,
    // float32 logits, and exact full-vocab float32 logsumexp at each of the P = tf_count positions.
    bool eval_teacher_forced(const std::vector<int32_t>& prompt_ids,
                             const std::vector<int32_t>& cont_ids,
                             int tf_count, int top_k,
                             std::vector<int32_t>& out_top_ids,
                             std::vector<float>& out_top_logits,
                             std::vector<float>& out_lse);

    // ---- Multi-request C1..C64 continuous batching API (Shared Paged CoW KV + Bucketed CUDA Graphs) ----
    // Admit and prefill a request into `slot` (0 <= slot < batch_slots()). Emits first token in out_first_token.
    // Returns true if admitted (slot becomes active if max_tokens > 1 and first token != stop).
    // Optional `on_prefill_chunk` runs between prefill chunks (E7: the other slots' decode step); it may end the read through `read_hook`.
    bool batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                     const SampleOptions& opts, int32_t& out_first_token,
                     bool& out_done, double& out_prompt_ms, int& out_reused_tokens,
                     std::string& out_err,
                     const std::function<void(int done, int total)>& on_prefill_chunk = nullptr);

#if !defined(STRATA_GLIMMER_HIP) && !defined(STRATA_GLIMMER_SYCL) && !defined(__APPLE__)
    bool batch_admit(int slot, const std::vector<int32_t>& prompt_ids, int max_tokens,
                     const SampleOptions& opts, int32_t& out_first_token, bool& out_done, double& out_prompt_ms,
                     int& out_reused_tokens, std::string& out_err,
                     const std::function<void(int done, int total)>& on_prefill_chunk, bool reuse_prefix);
#endif

    // Run ONE single-stream batched decode step across all currently active slots (1..64) using bucketed CUDA Graphs.
    // Appends emitted token / finish status per active slot into out_steps.
    bool batch_step(std::vector<BatchSlotStep>& out_steps);

    // Cancel and release an active slot cleanly (deferred page release post-sync).
    void batch_cancel(int slot);

    // Number of currently active batch slots.
    int batch_active_count() const;

    // Run a self-contained C1..CN multi-request benchmark (N identical or distinct prompts in parallel) and return
    // aggregate decode tok/s + per-slot generated tokens (used for C1==C64 parity & C8/C16/C32/C64 speed sweeps).
    bool run_batch_benchmark(const std::vector<std::vector<int32_t>>& prompts, int max_tokens,
                             const SampleOptions& opts,
                             std::vector<std::vector<int32_t>>& out_generations,
                             double& out_prefill_s, double& out_decode_s,
                             double& out_agg_tok_s, double& out_p95_step_ms);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::glimmer
