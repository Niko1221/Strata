// src/q4lite/q4_engine.hpp - the Qwen4-35B-A3B forward pass on the GPU (Mode A: every weight resident).
//
// forward() takes token ids, runs them at the next positions through the 40 layers (30 GatedDeltaNet + 10 QSA attention, all with a MoE block and two
// hyper-connections), and returns the logits of the last n_logits tokens.  One entry point serves decode (N = 1), a verify batch and prefill chunks
// (N up to max_tokens).  The recurrent state, the conv histories and the KV caches are the engine's; checkpoint() / restore() rewind them.
// The token mixers (GDN, QSA attention + indexer) are behind the Mixers interface (q4_mixers.hpp) so that the kernels of the other sub-workers plug in.
#pragma once

#include "q4_model.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include <cuda_runtime.h>

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace strata::kernels { class PleTable; }

namespace strata::q4lite {

class KvElastic;   // q4_kv_elastic.hpp
namespace gpu { struct BwTree16Dev; }   // q4_tree_bw.hpp

struct EngineOptions {
    int max_tokens = 256;        // tokens per forward() call
    int max_ctx = 8192;          // KV rows per attention layer
    int logits_rows = 0;         // rows of the logits buffer: 0 = max_tokens
    bool act_q8 = false;         // trunk projections on Q8_1 activations (the fast path); false = float activations (accuracy reference)
    bool capture = false;        // keep named intermediates on the host (tests): captures()
    int device = 0;
    bool profile = false;        // STRATA_Q4_PROFILE=1 or --profile: per-section GPU time (syncs between sections: relative numbers only)
    KvElastic* kv_elastic = nullptr;   // Q4-ELASTIC: the K / V pools are virtual ranges mapped as the context grows (owned by the caller, must outlive the engine)
    int kv_init_cells = 8192;          // cells mapped at start with kv_elastic
    int slots = 1;                     // --parallel N: batch slots (independent sequences with their own state); 1 = the single-request engine as it was
    std::vector<KvElastic*> kv_elastic_more;   // elastic KV: the KvElastic of slots 1..N-1 (kv_elastic is slot 0's), owned by the caller
    int loop_passes = 0;         // the owner's Loop (q4_loop.hpp): 0 = off (today's code path), 2 / 3 = recurrent core passes; CUDA graphs are off with it
    std::string loop_file;       // Qwen4-35B-A3B-Loop.safetensors
    std::string loop_coda = "universal";   // coda LoRA set: "compact" for the Compact tier, "universal" for Balanced / Ultra
    int loop_core_start = 12, loop_core_end = 28;   // set from the file when it is loaded (the mixers' extra state slots follow it)
    int kv_format = 0;           // --kv: 0 fp16 (default), 1 int8, 2 fp8 (E4M3), 3 k8v4, 4 q4_0 - the attention layers' K/V pools (q4_attn.hpp AttnKvFormat)
    int moe_tc_min_n = 16;       // routed experts of batches with at least this many tokens: grouped kernels (0 = per-pair)
    int tc_min_n = -1;           // dense S_K projections of batches with at least this many tokens: Ling's tensor-core GEMM (0 = the scalar GEMV; -1 = STRATA_Q4_TC_MIN_N, else the default)
    int tc_mode = -1;            // precision of the tensor-core paths (ling32 g_tc_mode: bit 0 three-term activation split, bit 1 fresh accumulator per MMA; -1 = STRATA_Q4_TC_MODE, else 0)
    int moe_tc = -1;             // routed experts of prefill batches on the tensor-core grouped kernels (0 = scalar grouped kernels; -1 = STRATA_Q4_MOE_TC, else the default)
    int moe_tc_min_tokens = -1;  // ... from this many tokens per batch (-1 = STRATA_Q4_MOE_TC_MIN_N, else 64)
    int moe_tc_mode = -1;        // activation split of the expert tensor-core kernels: 0 = hi + lo fp16 (22 bits), 1 = three terms, 4 = fp16 activations (-1 = STRATA_Q4_MOE_TC_MODE, else 0)
    bool allow_wide_win = true;  // allow 64-token Wide verify arena allocation when bw::wide_win_on(device) is active (false on 24 GB cards with < 512 MiB headroom)
    bool warm_df2_windows = false; // warm N=8..16 verify window kernels when DFlash2 is explicitly selected (off when DFlash2 is not selected)
};

class Mixers;   // q4_mixers.hpp

class Q4Engine {
public:
    Q4Engine();
    ~Q4Engine();
    Q4Engine(const Q4Engine&) = delete;
    Q4Engine& operator=(const Q4Engine&) = delete;

    // ple: the opened PLE table (PLE-Q4.gguf / PLE-Q8_0.gguf), not owned; may be null only for a test that skips PLE layers (the PLE layer then adds nothing)
    bool init(GpuModel& model, const EngineOptions& opt, strata::kernels::PleTable* ple, std::string& err);
    void destroy();

    void set_graphs(bool on);            // Q4-ELASTIC: off while the SSD tier is attached (it synchronises the stream at every MoE layer: nothing may be captured)
    void reset();                        // empty context: position 0, zero recurrent state / histories / caches
    // ---- pictures (--vision).  enable_mm() allocates the device M-RoPE table [max_ctx][3] (identity: text) and registers it for the rope kernels; it must be called before the first forward (the decode
    // graphs capture the table's address).  set_mm_positions() uploads the (t, h, w) of cells 0..cells-1 (host int32 [cells][3]); null = the identity again.  set_embd_rows() gives the NEXT forward() call
    // the embedding of some of its N rows: rows[i] (float [D], the model's true domain, no FWHT) replaces the token embedding of row i when not null; consumed by that call.  Rows are read during the call.
    bool enable_mm(std::string& err);
    bool mm_enabled() const;
    bool set_mm_positions(const int32_t* host_tab3, int cells, std::string& err);
    void set_embd_rows(const float* const* rows);
    // the owner's Loop (opt.loop_passes >= 2): true = the next forward() calls run the stock single pass (--serve: a request with loop_passes=1).  Change it only on an empty context (reset()).
    void set_loop_bypass(bool b);
    bool loop_loaded() const;
    int pos() const { return pos_; }
    // ---- batch slots (--parallel N = opt.slots): every slot is an independent sequence with its own position, GDN / KV state, PLE context and decode graphs.  Everything above (forward, reset,
    // pos, the speculative windows ...) works on the CURRENT slot (select_slot); with one slot nothing changes.  MTP speculation is for slot 0 only.  reset() empties the current slot.
    int slots() const;
    size_t state_bytes() const;          // the mixers' state arena (all slots): GDN / conv / KV (static pools) / indexer state + scratch
    int slot() const;
    bool select_slot(int k);
    int slot_pos(int k) const;
    // one decode step of B sequences: row r = ids[r] in slot slots[r] (distinct) at that slot's next position; logits [B][V] and / or the greedy token of each row
    bool forward_batch(const int* slots, const int* ids, int B, std::vector<float>* logits, std::string& err, int* argmax_out = nullptr);
    // the joint read of several prompts: segment j = lens[j] consecutive tokens of slot slots[j] (distinct) from that slot's position (ids = the segments one after the other, at most max_tokens in all);
    // the logits of the last token of each segment with want[j] != 0 come back in `logits` [n][V]
    bool forward_segments(const int* slots, const int* lens, const int* want, int nseg, const int* ids, std::vector<float>* logits, std::string& err);
    // ---- slot files (SAVE / RESTORE): slot k's conversation - the device state of its first `ids.size()` positions, its PLE context and conv history, and the ids
    // themselves - written to `path` (a temporary file renamed over it at the end) / read back into slot k (which is emptied first: a failed restore leaves it empty).
    // `sig` names the model (a file written for another model, KV format or context is refused).  kind on failure: invalid | storage | memory | io (the server's SERR).
    struct SlotFile { int tokens = 0; uint64_t bytes = 0; double ms = 0; std::string kind = "io"; };
    bool slot_save(int k, const std::vector<int>& ids, const std::string& sig, const std::string& path, SlotFile& out, std::string& err);
    bool slot_restore(int k, const std::string& sig, const std::string& path, std::vector<int>& ids, SlotFile& out, std::string& err);
    int vocab() const { return m_ ? m_->cfg.V : 0; }
    // Runs ids[0..N) at positions pos .. pos+N-1.  Logits of the LAST n_logits of them go to `logits` [n_logits][V].
    // argmax_out (optional, n_logits ints): the greedy token of each returned logits row, computed on the device (logits may then be null: no logits D2H)
    bool forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out = nullptr);
    // the residual streams [N][hc*D] after the last layer for the last forward() (for the R39 comparison)
    bool last_streams(std::vector<float>& out, int rows, std::string& err);
    // the ids of the NEXT forward() call (a prefill chunk): the engine gathers their PLE rows on the host while the GPU runs the current chunk.  Optional; one use (cleared by forward and reset).
    void hint_next(const int* ids, int n);
    // SpecMoEOff++ (STRATA_Q4_PLE_SPEC_BATCH=1): issue async batch NVMe prefetch of all 16*N PLE rows right after drafting, before Layer 0 launches. No-op when switch is OFF.
    void ple_spec_prefetch(const int* ids, int N);

    // ---- speculative decoding (MTP): a verify window.  forward_spec runs ids[0..N) (N >= 2, <= 16; the last committed token's successor + the drafts) as ONE window at the
    // next positions with the mixers' checkpoint armed, and returns the greedy token of EVERY row in argmax_out[0..N).  The state is then provisional: spec_commit(n_keep) keeps
    // the first n_keep tokens (1 <= n_keep <= N): the GDN / attention mixers are rolled back to that prefix (Mixers::rollback), the PLE conv history and the PLE context
    // (the last two tokens) are restored from the snapshot taken before the window and replayed for the kept tokens, pos() = start + n_keep.  A window not followed by
    // spec_commit must not be followed by anything else.
    bool forward_spec(const int* ids, int N, int* argmax_out, std::string& err);
    bool forward_spec_logits(const int* ids, int N, std::vector<float>* logits, int* argmax_out, std::string& err);
    bool spec_commit(int n_keep, std::string& err);
    bool eager_spec_ok(int N) const;
    int host_experts() const { return m_ ? m_->experts_host : 0; }
    // ---- graph-based speculative window (the mixers' window-graph interface, q4_mixers.hpp).  spec_launch enqueues, WITHOUT a host sync: the ids / PLE rows H2D, the verify
    // graph of size N (embed -> 40 layers -> head -> device argmax -> device accept) and the commit graph (mixer state, PLE conv history of the first `keep` rows).  The
    // results stay on the device (spec_dev()): argmax of every row, `keep` = 1 + the accepted drafts, the streams of the window rows.  After the host has read `keep`
    // (one sync per round, done by the caller) it must call spec_finish(keep): positions, the PLE context, the mixers' host trackers.
    bool window_ok(int N) const;
    int  wide_window_max() const;
    // sample = true: the verify graph WITHOUT the device accept and without the commit (the window logits are left in the device buffer for spec_logits; the host decides the accepted
    // count and calls spec_commit_keep: lossless speculative SAMPLING with the greedy drafts as point-mass proposals, penalties and filters applied on the host)
    bool spec_launch(const int* ids, int N, std::string& err, bool sample = false);
    bool spec_logits(float* host, int N, std::string& err);                  // blocking: the N x V logits of the sampling window
    bool spec_commit_keep(int keep, int next_tok, std::string& err);       // commit graph with the host's accepted count (keep in 1..N, next_tok: the token that follows the kept rows)
    bool spec_commit_dev(std::string& err);                                // commit graph when d_keep and d_argmax[keep - 1] were already written on device
    const float* logits_dev() const;                                       // device [N][V] logits of the open window
    int* keep_dev();
    int* argmax_dev();
    void spec_finish(int keep);
    struct SpecDev { const int* ids; const int* am; const int* keep; const int* p0; const float* R; };
    SpecDev spec_dev() const;
    // Blackwell Stage 9: DFlash2 block-input tap capture, m<=16 Tree16 single-graph verify+commit, and Zero-Doorbell Conditional WHILE Graph.
    bool enable_taps(const std::vector<int>& layers, std::string& err);
    const float* taps_dev() const;
    float* taps_win_dev() const;
    int taps_width() const;
    bool has_ple() const;
    bool spec_launch_tree(const gpu::BwTree16Dev& tree, int N, const int* h_ids, const int* h_parent,
                          const std::function<bool(cudaStream_t, std::string&)>& post_commit, std::string& err, int graph_tag = 0);
    void spec_tree_finish(int keep, const int* accepted_toks);
    struct CondLoopResult {
        int n_emitted = 0;
        int n_rounds = 0;
        int total_accepted = 0;
        int next_anchor = 0;
        bool hit_eos = false;
    };
    bool spec_run_cond_loop(const gpu::BwTree16Dev& tree, int N, int max_new, int max_iters,
                            const int* stop_ids, int n_stop,
                            const std::function<bool(cudaStream_t, std::string&)>& post_commit,
                            std::vector<int>& out_tokens, CondLoopResult& res, std::string& err);
    // device [rows][hc*D]: the residual streams after layer 39 of the last forward() / forward_spec() (the MTP drafter's input); valid until the next forward
    const float* streams_dev() const;
    cudaStream_t stream() const;
    // STRATA_HALO_Q4 (Strix Halo, q4_halo.hpp): 0 = off (the stock paths), 1 = exact form, 2 = fast form; decided by init() for opt.device (card-guarded)
    int halo_mode() const;
    // STRATA_HALO_Q4 only: after a forward() that returned argmax_out, false when a logits row had a non-finite value at the indices the serve loop samples (every 97th, finite_row)
    bool last_argmax_finite() const;

    // test hook: named intermediates "L<il>.<tag>" of the last forward() when opt.capture: [N][width] floats
    const std::map<std::string, std::vector<float>>& captures() const { return cap_; }
    std::string profile_report(bool reset = true);
    EngineOptions opt;
    double last_forward_ms = 0;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    GpuModel* m_ = nullptr;
    int pos_ = 0;
    std::map<std::string, std::vector<float>> cap_;
    std::map<std::string, double> prof_ms_;
    int prof_calls_ = 0;
    friend class Mixers;
};

}  // namespace strata::q4lite
