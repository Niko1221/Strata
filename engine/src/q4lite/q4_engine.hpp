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

#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::kernels { class PleTable; }

namespace strata::q4lite {

class KvElastic;   // q4_kv_elastic.hpp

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
    // q4dev layer split: a stage runs the layers [layer_begin, layer_end) (-1 = to the end).  The first stage embeds the tokens; a later one starts from the streams
    // the previous stage left in its io_streams() buffer; only the last stage runs the final mixer, the head, the argmax and the accept kernel.
    int layer_begin = 0, layer_end = -1;
};

class Mixers;   // q4_mixers.hpp

// One device's part of the forward pass (all 40 layers without a split).  Q4Engine (below) runs one or more of them in layer order.
class Q4Stage {
public:
    Q4Stage();
    ~Q4Stage();
    Q4Stage(const Q4Stage&) = delete;
    Q4Stage& operator=(const Q4Stage&) = delete;

    // ---- q4dev layer split: the stage's place in the chain
    bool is_first() const { return opt.layer_begin == 0; }
    bool is_last() const;
    float* io_streams();                 // device [max_tokens][hc*D]: the streams this stage starts from (a later stage) and leaves after its last layer
    int* keep_dev();                     // device int: the accepted count of the last window (written by the last stage's accept kernel, copied in for the others)
    // a greedy window on a stage that is not the last: spec_launch ran only its verify; after keep_dev() holds the count, this launches its commit (graph)
    bool commit_launch(std::string& err);
    int device() const { return opt.device; }
    void release_stager();               // q4dev: every expert is on the card: the prefill stager's buffers go back
    bool defer_sync = false;             // q4dev: a prompt chunk without logits returns without waiting for the GPU (Q4Engine pipelines the stages)
    const GpuModel& model() const { return *m_; }

    // ple: the opened PLE table (PLE-Q4.gguf / PLE-Q8_0.gguf), not owned; may be null only for a test that skips PLE layers (the PLE layer then adds nothing)
    bool init(GpuModel& model, const EngineOptions& opt, strata::kernels::PleTable* ple, std::string& err);
    void destroy();

    void set_graphs(bool on);            // Q4-ELASTIC: off while the SSD tier is attached (it synchronises the stream at every MoE layer: nothing may be captured)
    void reset();                        // empty context: position 0, zero recurrent state / histories / caches
    // the owner's Loop (opt.loop_passes >= 2): true = the next forward() calls run the stock single pass (--serve: a request with loop_passes=1).  Change it only on an empty context (reset()).
    void set_loop_bypass(bool b);
    bool loop_loaded() const;
    int pos() const { return pos_; }
    int vocab() const { return m_ ? m_->cfg.V : 0; }
    // Runs ids[0..N) at positions pos .. pos+N-1.  Logits of the LAST n_logits of them go to `logits` [n_logits][V].
    // argmax_out (optional, n_logits ints): the greedy token of each returned logits row, computed on the device (logits may then be null: no logits D2H)
    bool forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out = nullptr);
    // the residual streams [N][hc*D] after the last layer for the last forward() (for the R39 comparison)
    bool last_streams(std::vector<float>& out, int rows, std::string& err);
    // the ids of the NEXT forward() call (a prefill chunk): the engine gathers their PLE rows on the host while the GPU runs the current chunk.  Optional; one use (cleared by forward and reset).
    void hint_next(const int* ids, int n);

    // ---- q4dev conversation cache.  snap: the state at pos() (position, PLE context and conv history, the mixers' GDN state and attention indexer tails) as a host
    // blob; restoring it at a later time needs the KV of [0, pos) still in place (the same conversation) or loaded first with kv_load (a parked one).  kv: the KV
    // pages and pooled index keys of [0, pos) of every attention layer.  All copies run on the engine's stream and are complete when the call returns.
    size_t snap_bytes() const;
    bool snap_save(uint8_t* host, std::string& err);
    bool snap_load(const uint8_t* host, int& pos_out, std::string& err);
    size_t kv_bytes(int pos) const;
    bool kv_save(int pos, uint8_t* host, std::string& err);
    bool kv_load(int pos, const uint8_t* host, std::string& err);

    // ---- speculative decoding (MTP): a verify window.  forward_spec runs ids[0..N) (N >= 2, <= 16; the last committed token's successor + the drafts) as ONE window at the
    // next positions with the mixers' checkpoint armed, and returns the greedy token of EVERY row in argmax_out[0..N).  The state is then provisional: spec_commit(n_keep) keeps
    // the first n_keep tokens (1 <= n_keep <= N): the GDN / attention mixers are rolled back to that prefix (Mixers::rollback), the PLE conv history and the PLE context
    // (the last two tokens) are restored from the snapshot taken before the window and replayed for the kept tokens, pos() = start + n_keep.  A window not followed by
    // spec_commit must not be followed by anything else.
    bool forward_spec(const int* ids, int N, int* argmax_out, std::string& err);
    bool spec_commit(int n_keep, std::string& err);
    // ---- graph-based speculative window (the mixers' window-graph interface, q4_mixers.hpp).  spec_launch enqueues, WITHOUT a host sync: the ids / PLE rows H2D, the verify
    // graph of size N (embed -> 40 layers -> head -> device argmax -> device accept) and the commit graph (mixer state, PLE conv history of the first `keep` rows).  The
    // results stay on the device (spec_dev()): argmax of every row, `keep` = 1 + the accepted drafts, the streams of the window rows.  After the host has read `keep`
    // (one sync per round, done by the caller) it must call spec_finish(keep): positions, the PLE context, the mixers' host trackers.
    bool window_ok(int N) const;
    // sample = true: the verify graph WITHOUT the device accept and without the commit (the window logits are left in the device buffer for spec_logits; the host decides the accepted
    // count and calls spec_commit_keep: lossless speculative SAMPLING with the greedy drafts as point-mass proposals, penalties and filters applied on the host)
    bool spec_launch(const int* ids, int N, std::string& err, bool sample = false);
    bool spec_logits(float* host, int N, std::string& err);                  // blocking: the N x V logits of the sampling window
    bool spec_commit_keep(int keep, int next_tok, std::string& err);       // commit graph with the host's accepted count (keep in 1..N, next_tok: the token that follows the kept rows)
    void spec_finish(int keep);
    struct SpecDev { const int* ids; const int* am; const int* keep; const int* p0; const float* R; };
    SpecDev spec_dev() const;
    // device [rows][hc*D]: the residual streams after layer 39 of the last forward() / forward_spec() (the MTP drafter's input); valid until the next forward
    const float* streams_dev() const;
    cudaStream_t stream() const;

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

// q4dev: the forward pass over one or more stages (a layer split over several cards), with the API every caller (serve, the MTP drafter, the tests) uses.  With one
// stage every call goes straight through.  With several: stage i's streams go to stage i + 1 through a pinned host buffer (no P2P on GeForce cards) on the two
// streams, ordered by an event; a greedy window's accepted count goes from the last stage back to the others before their commit.  Every call returns with the
// LAST stage's device current (the drafter, which lives there, launches right after it).
class Q4Engine {
public:
    using SpecDev = Q4Stage::SpecDev;
    Q4Engine() = default;
    ~Q4Engine();
    Q4Engine(const Q4Engine&) = delete;
    Q4Engine& operator=(const Q4Engine&) = delete;

    // the stages in layer order, each initialised on its device (not owned; they must outlive this object)
    bool set_stages(const std::vector<Q4Stage*>& stages, std::string& err);
    int n_stages() const { return static_cast<int>(st_.size()); }
    Q4Stage& stage(int i) { std::string e; sync(e); return *st_[static_cast<size_t>(i)]; }
    // q4dev stage threads (several stages, STRATA_Q4_STAGE_THREADS != 0): a prompt chunk without logits is queued on one host thread per stage and forward()
    // returns at once; post_last() queues work for the last stage's thread after it (the drafter's chunk step); every other call waits for the queues first.
    bool sync(std::string& err);
    bool post_last(std::function<bool(std::string&)> fn, std::string& err);
    bool threaded() const { return !wk_.empty(); }

    void set_graphs(bool on);
    void reset();
    void set_loop_bypass(bool b);
    bool loop_loaded() const;
    int pos() const;
    int vocab() const;
    bool forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out = nullptr);
    bool last_streams(std::vector<float>& out, int rows, std::string& err);
    void hint_next(const int* ids, int n);
    size_t snap_bytes() const;
    bool snap_save(uint8_t* host, std::string& err);
    bool snap_load(const uint8_t* host, int& pos_out, std::string& err);
    size_t kv_bytes(int pos) const;
    bool kv_save(int pos, uint8_t* host, std::string& err);
    bool kv_load(int pos, const uint8_t* host, std::string& err);
    bool forward_spec(const int* ids, int N, int* argmax_out, std::string& err);
    bool spec_commit(int n_keep, std::string& err);
    bool window_ok(int N) const;
    bool spec_launch(const int* ids, int N, std::string& err, bool sample = false);
    bool spec_logits(float* host, int N, std::string& err);
    bool spec_commit_keep(int keep, int next_tok, std::string& err);
    void spec_finish(int keep);
    SpecDev spec_dev() const;
    const float* streams_dev() const;
    cudaStream_t stream() const;
    const std::map<std::string, std::vector<float>>& captures() const;
    std::string profile_report(bool reset = true);
    EngineOptions opt;           // the last stage's (max_tokens, max_ctx, logits_rows are the same in every stage)
    double last_forward_ms = 0;

private:
    struct Hop {                 // between stage i and i + 1: two pinned buffers in turn (prompt chunks overlap on the two cards)
        float* h_pinned[2] = {nullptr, nullptr};
        cudaEvent_t ev_h[2] = {nullptr, nullptr};      // recorded on stage i after its copy out of the card
        cudaEvent_t ev_used[2] = {nullptr, nullptr};   // recorded on stage i + 1 after its copy in: the buffer may be written again
        long seq = 0;            // hand-overs issued (main thread)
        long h_cnt = 0;          // ev_h records issued (stage i's thread; under mu_)
        long used_cnt = 0;       // ev_used records issued (stage i + 1's thread; under mu_)
    };
    struct Worker {
        std::thread th;
        std::deque<std::function<bool(std::string&)>> q;
        bool busy = false;
        long fwd_posted = 0, fwd_done = 0;
    };
    std::vector<Q4Stage*> st_;
    std::vector<Hop> hops_;
    std::vector<std::unique_ptr<Worker>> wk_;   // one per stage when threaded
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false, failed_ = false;
    std::string werr_;
    int lpos_ = 0;                              // the position after every queued chunk
    std::vector<int> hint_;
    void worker_main(int i);
    void post(int i, std::function<bool(std::string&)> fn, bool is_fwd);
    bool idle_locked() const;
    void stop_threads();
    bool hop_out(int i, long seq, int N, std::string& err);   // stage i: its streams into the pinned buffer of hand-over seq
    bool hop_in(int i, long seq, int N, std::string& err);    // stage i + 1: from the pinned buffer onto its card
    bool wait_cnt(const long Hop::*cnt, int hop, long need);  // until hops_[hop].*cnt >= need (false: a stage thread failed)
    void bump(long Hop::*cnt, int hop);
    int* k_pinned = nullptr;     // the last stage's accepted count on its way to the others
    cudaEvent_t ev_k = nullptr;
    size_t hd_ = 0;
    bool pass_streams(int i, int N, std::string& err);   // stage i's streams (N rows) -> stage i + 1, async
    bool pass_keep(std::string& err);                    // the last stage's keep -> every other stage, then their commits, async
    void release();
};

}  // namespace strata::q4lite
