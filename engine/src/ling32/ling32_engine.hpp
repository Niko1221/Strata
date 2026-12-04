// src/ling32/ling32_engine.hpp - the Ling-3.2-Air forward pass on the GPU (Mode A: every weight resident).
//
// forward() takes token ids, runs them at the next positions through the 42 layers (35 KDA + 7 absorbed MLA; 2 dense MLP + 40 MoE), and
// returns the logits of the last n_logits tokens.  One entry point serves decode (N = 1), a drafter's verify batch (N ~ 9) and prefill
// chunks (N up to max_tokens): the KDA state, the conv history and the MLA latent cache are the engine's, and checkpoint() / restore()
// rewind them (a speculative verify that accepts a prefix restores and re-runs it).
#pragma once

#include "ling32_spec.hpp"
#include "ling32_model.hpp"
#include "strata/ling32/ling32_lookahead.hpp"

#include <functional>
#include <string>
#include <vector>

namespace strata::ling32 {

struct EngineOptions {
    bool act_q8 = true;            // activations of the trunk GEMVs as Q8_1 (the engine's native path); false: float activations (accuracy reference)
    bool head_q8 = false;          // lm_head on Q8_1 activations too (default: float, the last decision stays accurate)
    // SwiGLU clamp order, ONE switch.  Upstream (modeling_bailing_moe_v3_vl.py BailingMoeV3MLP): min(silu(g), lim) * clamp(u, -lim, lim), i.e. clamp AFTER silu.
    // Docs 02 / 05 of the hand-off pack say clamp-then-silu; they are wrong (settled against upstream, see PLAN / P1-RESULTS).
    bool clamp_after_silu = true;
    // The MLA latent cache: float32 by default.  fp16 (a 2x smaller cache, the pack's plan) is NOT accurate enough on the real model: measured on the real file against the
    // golden set it costs top-1 and KL from the very first prompts (json_3 96.9 % -> 100 %, KL 2.7e-3 -> 1.7e-8 with float32); the q.k scores of the MLA layers are large, so a
    // 5e-4 relative rounding of the latent moves the softmax.  fp16 stays available as a speed option (--latent f16).
    // L32-LONG: the precision of the cache is an option (F32 = the exact default, F16, Q8 = int8 + fp16 block scales, 672 B per position and layer instead of 2304; Q8 needs a mla_kernel > 0).
    // emul_lat / emul_pe: study switches, an fp32 cache whose stored values are rounded through a smaller format (ling32_latent.hpp emul_parse); 0 = exact.
    LatentFmt latent = LatentFmt::F32;
    int emul_lat = 0, emul_pe = 0;
    int age_recent = 0;            // study (--age-mix N): the newest N positions of every query read the exact fp32 cache, older ones a copy rounded by emul_lat / emul_pe (a second fp32 cache)
    bool rope_fp32 = false;        // RoPE angles in float32 like a float32 framework (ablation; double by default)
    int max_ctx = 8192;            // MLA latent cache rows per MLA layer (fp16, 576 values each)
    int kv_init_ctx = 0;           // lazy latent KV (tier B / C): the cache starts with this many rows per MLA layer (the planner counted only these) and doubles when the position gets close; the tier store gives pool slots back when the card has no room.  0 = max_ctx rows up front
    int max_tokens = 256;          // tokens per forward() call
    bool scratch_regrow = false;   // tier B / C with lazy KV: the activation scratch of a chunk exists only while a prompt is prefilled (a second, small set of decode_rows rows serves decode); when the prompt is done the big set is freed and the store regrows its dynamic pool into the memory (STRATA_L32_REGROW)
    int decode_rows = 64;          // rows of the always-resident scratch set of scratch_regrow (decode steps, verify batches of a speculative cycle)
    int logits_rows = 0;           // rows of the logits buffer (V floats each): 0 = max_tokens (every row of a chunk can be asked for); a chat / serve run asks for at most the verify rows of a speculative cycle, so the engine sets 32 there and the 0.6 GiB of a 1024-token chunk stay free for expert slots
    int tc_min_n = 0;              // trunk projections with float activations and at least this many tokens: tensor-core GEMM (fp16 tiles, fp32 accumulate); 0 = always the float GEMV
    int tc_moe_min_n = 0;          // routed experts of batches with at least this many tokens (float activations): grouped by expert, tensor-core tiles; 0 = per-pair kernels
    bool cuda_graph = false;       // batches of 1..graph_max_n tokens run as one captured CUDA graph per (N, n_logits) (not with lookahead, capture, profile or an ExpertProvider)
    int graph_max_n = 16;
    bool mla_hipx = false;         // AMD: the expanded-form WMMA MLA kernel for prefill chunks (ling32_mla_exp_hip.cu; needs the fp32 latent cache; not bit-identical to the absorbed kernels)
    int mla_hipx_slab = 2048;      // keys per projection slab of it (a multiple of 64)
    bool tier_grouped = false;     // L32-PREFILL: the grouped tensor-core experts (tc_moe_min_n) also with an ExpertProvider (tiers B / C): each pass runs the grouped kernels on its table (null entries are skipped)
    bool moe_q8 = false;          // routed experts of small batches (below tc_moe_min_n) on FWHT-128 + Q8_1 activations and dp4a (the Hadamard rotation flattens the outliers); the trunk stays float
    bool fuse_gu = true;           // shared experts / dense MLP: gate, up and swiglu in one kernel for small float batches (same arithmetic as the three kernels, bit-identical)
    int mla_exp_min_n = 0;         // the expanded form is used for prefill chunks of at least this many tokens (0: every batch above kda_seq_max_n)
    bool mla_expanded = false;     // prefill chunks (batches of more than kda_seq_max_n tokens, CUDA, fp32 latent cache): the expanded-form MLA (per-head K / V projected slab by slab, 3.4x fewer flops); --mla-prefill expanded
    int mla_exp_slab = 2048;       // keys per slab of the expanded form (the transient K / V buffer is H x slab x 1280 B, 84 MB at 32 heads and 2048 keys; plus 16.6 KB per chunk token of attention state)
    int mla_prefill_kernel = 0;    // > 0: batches of more than kda_seq_max_n tokens (prefill chunks) use this MLA kernel kind (2 = tensor cores, hi/lo split about fp32) while decode and verify steps keep mla_kernel
    int mla_kernel = 0;            // 0: the original per-head attention kernel; 1: Strata's multi-head latent-attention kernel (scalar fp32); 2: tensor cores, hi/lo split (about fp32); 3: tensor cores, fp16 operands (lossy)
    int tc_mode = 0;               // tensor-core precision: bit 0 = three-term activation split, bit 1 = fresh accumulator per MMA (see gpu::g_tc_mode)
    bool s8_packed = true;         // single-token decode reads the S8_K trunk matrices from packed copies (aligned wide loads, bit-identical results; +4 % of the trunk bytes in VRAM; skipped when memory is short)
    bool pdl = false;              // programmatic dependent launch for the decode kernels that support it (sm_90+; --pdl)
    bool fuse_experts = false;      // decode (N = 1, experts resident, float activations): routed gate/up + swiglu + down in one persistent kernel (bit-identical)
    bool kda_par = true;           // chunk-parallel KDA (N > kda_seq_max_n): the state-independent part of every chunk in a parallel kernel, then the sequential walk (same numbers)
    bool fuse_router = true;       // decode (N = 1) MoE layers: post_ln rmsnorm, the fp32 gate GEMV and the ALF-LB routing in one kernel (bit-identical)
    bool fuse_kda = true;          // N <= kda_seq_max_n: causal conv, L2 norm, the recurrence and the conv-history update in one kernel (same arithmetic)
    bool dual_stream = true;       // MoE layers: the shared expert and the routed experts' FWHT run on a second stream beside the router (fork / join with events, also inside a captured graph); same numbers; off while profiling
    bool profile = false;          // GPU time per section (events between sections: adds a few % and no sync); profile_report()
    int kda_seq_max_n = 16;        // batches of up to this many tokens use the sequential KDA recurrence (bit-identical to decode steps: verify batches); larger ones the chunk-parallel form
    bool kda_chunked = true;       // N > 1: the chunk-parallel KDA form (false: the sequential recurrence)
    bool lookahead_group_mask = true;   // rank with the router's group-limited mask (top-4 of 8 groups); false: no mask (L32-ART: better at K >= 16, the tail a prefetcher fills)
    int lookahead_ks = 3;          // which predictors to evaluate: bit 0 = k 2, bit 1 = k 4 (the tiers use one)
    float skip_tau = 0.0f;         // --skip-tau T / STRATA_L32_SKIP_TAU (opt-in, NOT exact, default off): a decode / verify token's routed experts whose share of its routing weight is below T are dropped (top expert kept, weights renormalized, nothing fetched for them)
    bool lookahead_k1 = false;     // L32-TIER: also a k = 1 prediction per MoE layer (its own router on the residual entering it); needs `lookahead` and a demand sink
    bool lookahead_stats = true;  // log prediction vs truth (off in a tier run unless asked: it costs host time per layer)
    bool lookahead = false;        // evaluate the Section 2 lookahead routers (needs LoadOptions::load_lookahead) and log prediction vs truth
    bool capture = false;          // keep every layer's input / output residual and routing on the host (tests)
    int device = 0;
};

struct LayerCapture {
    std::vector<float> x_in, x_out;           // [N, D]
    std::vector<int> route_idx;               // [N, top_k]   (MoE layers)
    std::vector<float> route_w;               // [N, top_k]
    std::vector<int> pred[2];                 // lookahead ranked lists [N, kLookaheadTopN] for k = 2 / 4
};

class Ling32Engine {
public:
    Ling32Engine() = default;
    ~Ling32Engine() { destroy(); }
    Ling32Engine(const Ling32Engine&) = delete;
    Ling32Engine& operator=(const Ling32Engine&) = delete;

    bool init(GpuModel& model, const EngineOptions& opt, std::string& err);
    void destroy();

    void reset();                       // empty context: position 0, zero KDA state and conv history
    void fake_context(int n);           // L32-LONG: position n with zeroed caches and state, no prefill (decode-cost studies only)
    int pos() const { return pos_; }
    bool tiered() const { return provider_ != nullptr; }   // an expert store is attached (Mode B / C): prefill goes layer-major (forward_span)
    int checkpoint_pos() const { return ckpt_pos_; }   // the position of the last checkpoint() (-1: none)
    // Runs `ids[0..N)` at positions pos .. pos+N-1.  The logits of the LAST n_logits of them (0: none) go to `logits` [n_logits][V].
    bool forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err);
    // Pictures: the tokens of this call whose is_embed[t] != 0 take the host row embeds[t * D .. +D) instead of the embedding of their id (the placeholder), and, when mpos is given, their MLA
    // layers rotate with the (T, H, W) positions mpos[t * 3 .. +3) instead of the cache row (the cache row and the causal order stay the token order).  Eager path (no CUDA graph).
    struct MmChunk {
        const float* embeds = nullptr;
        const uint8_t* is_embed = nullptr;
        const int* mpos = nullptr;
    };
    // Layer-major prefill: the same arithmetic as chunks of opt.max_tokens tokens through forward() (same chunk boundaries, same N per kernel call, same state hand-over), but layer il runs over all
    // chunks of the span before layer il + 1 starts, so a tier store streams the experts of a layer once per span instead of once per chunk.  Logits of the last n_logits (<= max_tokens) tokens.
    // Falls back to the chunk loop for what it does not carry (speculative / MTP runs, capture).
    bool forward_span(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err);
    bool ensure_kv(int rows, std::string& err);   // lazy latent KV: capacity for at least this many positions (+ the over-read margin), clamped to max_ctx
    bool forward_mm(const int* ids, int N, int n_logits, std::vector<float>* logits, const MmChunk& mm, std::string& err);
    // Text tokens after a prompt that carried pictures sit at angle position (cache row + delta); delta = max T position + 1 - prompt length (vision_mrope_positions().delta).  reset() clears it.
    void set_rope_delta(int delta);
    int rope_delta() const { return rope_delta_; }
    // The same for a single layer fed from the host (tests): x [N, D] in, out [N, D].  Layer state advances like a real pass.
    bool run_layer(int il, const float* x_in, int N, std::vector<float>& x_out, std::string& err, int pos0 = 0);
    std::string profile_report(bool reset = true);   // ms per section since the last report, per forward() call and per token
    void checkpoint();                  // snapshot of the KDA states, conv histories and pos
    void restore();                     // back to the last checkpoint

    // ---- speculative decoding with the MTP layer of the sidecar (needs GpuModel::load_mtp before the engine init).  One engine, one sequence.
    // spec_init allocates the per-token KDA snapshots and the MTP buffers (and, for the adaptive K, times every verify length once).  spec_start resets the engine, prefills the prompt (chunks of `chunk`;
    // the MTP cache is filled on the way), samples the first token and drafts the first block.  Each spec_cycle() verifies the current block in ONE target step (a captured CUDA graph with
    // opt.cuda_graph), accepts / samples on the GPU, rolls the KDA state back to the accepted prefix, runs the MTP layer over the verified rows and drafts the next block; it hands back
    // the committed tokens (accepted drafts then the bonus token).  Output tokens: first token, then the cycles' tokens in order.
    bool spec_init(const SpecParams& p, std::string& err);
    bool spec_active() const { return spec_on_; }
    // per request (serve): the target sampling the draft / accept kernels use; temp <= 0 is greedy; top_k 1..64 when temp > 0.  The cycle graphs are keyed by it.
    bool spec_set_sampling(float temp, float top_p, int top_k, uint64_t seed, std::string& err);
    // the hidden rows of a token sequence, no drafter needed: pre = the residual stream after the last layer (the input of the final norm), post = after the final norm (what the lm_head reads); [n][D] each
    bool debug_hidden(const int* ids, int n, std::vector<float>& pre, std::vector<float>& post, std::string& err, int one_by_one_from = -1);   // one_by_one_from >= 0: the rows from that position on go through the single-token (decode) path
    void spec_diag(bool on);              // count the distinct routed experts of every verify batch
    double spec_unique_experts();         // their mean per MoE layer and verify step
    double debug_time_forward(const int* ids, int N, int reps, std::string& err);
    void spec_shutdown();               // free the MTP buffers / snapshots (spec_init may be called again with other parameters)
    // resume_from > 0 (MTP only): the engine state already holds the first resume_from tokens of `prompt` (KV / KDA state and MTP cache rows, e.g. the previous request of a chat after spec_trim_to); only the rest is prefilled
    bool spec_start(const int* prompt, int n, int chunk, int& first_token, std::string& err, int resume_from = 0);
    // after a speculative request: drop the committed tokens that were not shown (the cycle that hit a stop token may have committed more) so that exactly `fed_target` positions stay fed; rewinds the KDA state
    // from the last verify batch's per-token snapshots.  MTP runs only; fed_target <= pos().
    bool spec_trim_to(int fed_target, std::string& err);
    bool spec_calibrate(std::string& err);   // MTP: time every verify length on a synthetic request (called by spec_init for adaptive runs)
    bool spec_cycle(std::vector<int>& committed, std::string& err);
    // MTP on, nothing to gain from it (the calibrated cost model says every K >= 1 loses against a plain decode step): the request runs as plain decode steps through forward() (lookahead prefetch,
    // CUDA graph where the tier store allows it, no top-k / accept kernels, no MTP layer, no extra host sync); same ids as MTP off.  spec_start decides, spec_cycle runs one step.
    bool spec_plain() const { return plain_on_; }
    const SpecStats& spec_stats() const { return sstats_; }
    std::string mtp_controller_report() const;   // MTP: per-slot acceptance EMAs and the measured steady cycle times (ms) per verify length
    void spec_reset_stats() { sstats_ = SpecStats{}; }
    // test hook (greedy identity with controlled acceptance): called before each verify with the number of drafted tokens; may overwrite the drafts the drafter produced
    std::function<void(int n_drafts, std::vector<int>& drafts)> spec_inject;

    void set_demand_sink(DemandSink* sink) { sink_ = sink; }
    // Expert store hook (Mode B / C, tiering). Called in every MoE layer right after the router, on the compute stream, before the routed-expert kernels. The provider returns the
    // device table of slab addresses (indexed by the global expert id = (il - first_k_dense) * n_exp + e) that the kernels of this layer read; it may enqueue copies or waits on
    // `stream` first and must keep the entries valid until the layer's kernels are done. nullptr or no provider: the slabs of the resident Section 4 (Mode A, bit-identical).
    struct ExpertProvider {
        virtual ~ExpertProvider() = default;
        virtual const uint8_t* const* prepare(int il, int n_tokens, const int* d_ridx, int top_k, void* stream) = 0;  // stream = the cudaStream_t of the compute stream
        // Optional (single-stream decode layers): the routing of layer il is on the card (d_ridx).  The store may enqueue its copy to the host and an event on `stream` now, so that the work the engine
        // enqueues before prepare() (the shared expert, the FWHT) overlaps the host's planning and the demand copies of the layer; prepare() then waits for that event instead of copying and synchronizing.
        virtual void route_begin(int il, int n_tokens, const int* d_ridx, int top_k, void* stream) { (void)il; (void)n_tokens; (void)d_ridx; (void)top_k; (void)stream; }
        // Multi-pass layers (L32-TIER): after prepare(), passes() >= 1 says how many times the engine runs gu / act / dn for this layer; pass j >= 1 uses next_pass(j, stream), a table
        // whose non-null entries are the experts of that pass.  A kernel skips a null entry, and the results of the other passes' pairs stay as they are.
        virtual int passes() { return 1; }
        // the store also serves the MTP layer's experts (the sidecar's Section 4 in pinned RAM, GpuModel::mtp_pool): the engine then calls prepare() for il = n_layers as for a trunk layer
        virtual bool serves_mtp() { return false; }
        virtual size_t release_bytes(size_t /*need*/) { return 0; }   // lazy KV: free at least this many bytes of the provider's card memory (dynamic expert slots, whole chunks); returns the bytes freed (0: nothing left to give)
        virtual size_t grow_bytes(size_t /*max_bytes*/) { return 0; }   // scratch regrow: hand back up to this many bytes of the card to the provider (dynamic expert slots of chunks that release_bytes freed); returns the bytes taken
        // called right before prepare(): the device routing weights [N * top_k] and the pair rows of ye [N * top_k, D] of this layer (--turbo-ssd renormalises the weights and clears skipped rows)
        virtual void set_route_buffers(float* /*d_rw*/, float* /*d_ye*/) {}
        virtual const uint8_t* const* next_pass(int /*j*/, void* /*stream*/) { return nullptr; }
        // the forward() boundaries (the store counts tokens, and drops predictions of an earlier forward)
        // layer-major prefill (forward_span): called once per layer, right after the staging of layer il - 1 was enqueued, with the next MoE layer il and the number of tokens of the span; the provider may
        // start moving its experts (nearly all of them are used by a span) while layer il - 1 computes.  Must not slow the demand copies.
        virtual void layer_hint(int /*il*/, int /*n_tokens*/, bool /*prev_done*/ = false) {}   // prev_done: every sub-chunk of layer il - 1 has run (its experts are dead for this span)
        virtual void begin_forward(int /*n_tokens*/) {}
        virtual void end_forward() {}
        // CPU co-execution of cold misses (L32-TIER; float activations only, single-token layers).  cpu_pending() after prepare(): some pairs of this layer are computed on the CPU, whose table entry
        // points to a stub slab (only its S_xd is real).  cpu_begin hands over the layer buffers; the CPU gu result is copied into gu before moe_act, the CPU dn runs while the GPU runs
        // moe_dn, and its result is copied into ye before moe_combine.  The CPU arithmetic is bit-identical to the kernels (ling32_cpu_expert.hpp).
        virtual bool cpu_pending() { return false; }
        virtual void cpu_begin(int /*il*/, int /*n_tokens*/, const float* /*d_ah*/, float* /*d_gu*/, float* /*d_actp*/, float* /*d_ye*/, void* /*stream*/) {}
        virtual void cpu_after_gu(void* /*stream*/) {}
        virtual void cpu_after_act(void* /*stream*/) {}
        virtual void cpu_before_combine(void* /*stream*/) {}
    };
    void set_expert_provider(ExpertProvider* p) { provider_ = p; }
    const LookaheadStats& lookahead_stats() const { return stats_; }
    const std::vector<LayerCapture>& captures() const { return cap_; }
    const GpuModel& model() const { return *m_; }
    EngineOptions opt;
    double last_forward_ms = 0;

private:
    struct StageCtx;   // everything that lives on one device for a run of layers (streams, activations, KDA state, latent caches, graphs); one stage today
    struct Impl;       // the list of stages
    Impl* p_ = nullptr;
    GpuModel* m_ = nullptr;
    int pos_ = 0, ckpt_pos_ = 0, rope_delta_ = 0;
    DemandSink* sink_ = nullptr;
    ExpertProvider* provider_ = nullptr;
    LookaheadStats stats_;
    std::vector<LayerCapture> cap_;
    bool spec_on_ = false;
    SpecStats sstats_;
    bool plain_on_ = false;           // the current request runs as plain decode steps (see spec_plain)
    bool span_spec_ = false;          // spec_start runs forward_span for a spec request: the MTP layer's cache rows of the span follow it (span_next_tok_: the token after the span, -1: none)
    int span_next_tok_ = -1;
    int plain_tok_ = 0;               // the committed token that the next plain step feeds
    std::vector<float> plain_lg_;
    bool plain_cycle(std::vector<int>& committed, std::string& err);
    bool plain_measure(std::string& err);   // calibration: the time of a plain decode step on the synthetic request
};

}  // namespace strata::ling32
