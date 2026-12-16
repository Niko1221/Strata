// sycl/include/strata/core/dflash2.hpp - the DFlash2 drafter for Qwen3.8-Flash-Next on an Intel GPU (SYCL).  Port of include/strata/core/dflash2.hpp; see that
// file for the model.  Differences:
//   * No MTP beside it (--draft-fallback none); batch slots share the original drafter's weights and head.
//   * One in-order queue (no context/block fork).  The round is one sycl graph (per context-row count n = 1..8) of compute kernels only; the host stages the
//     positions, the anchor and the rope tables (computed on the host: a device FP64 kernel slows every later kernel on an Arc Alchemist) with one memcpy
//     before the graph and takes the 7 picks back with one memcpy after it (a kernel that touches the engine's uncached host memory does the same).
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include "strata/core/session.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <string>
#include <vector>

namespace strata::core {

class NativeHead;

class Dflash2Drafter {
public:
    static constexpr int kRows = 8;           ///< block rows: the anchor + 7 masks
    static constexpr int kDrafts = kRows - 1;
    static constexpr int kRing = 2064;        ///< K/V slots per layer: the 2048 window + slack for rows written ahead of a rejection

    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// Reads the pack (tools/dflash2_pack.py --q4_0) to the GPU `device` and allocates the ring and the buffers (about 0.5 GB of weights, 0.1 GB of buffers).
    bool load(const std::string& pack_path, int device, std::string& err);
    /// Batch slots own their queues, rings and scratch. The original drafter outlives them and owns the weights and head.
    bool clone_alloc(const Dflash2Drafter& parent, std::string& err);
    bool clone_bind(const Dflash2Drafter& parent, int max_drafts, std::string& err);
    bool copy_state_from(Dflash2Drafter& source, std::string& err);
    void remember_parked(const Dflash2Drafter& source);
    bool enqueue_slot(const float* taps, int rows, int64_t pos0, int32_t anchor, std::string& err,
                      int drafts = 0, bool defer_head = false);
    static constexpr int kBatchSlots = 4;
    static constexpr int kBatchDrafts = 12;
    bool prepare_batch_head(std::string& err);
    /// Use the parent queue and scratch for several slots' shared head.
    bool enqueue_batch_head(std::span<Dflash2Drafter*> slots, std::string& err);
    struct SlotDraft {
        const float* taps;
        int rows;
        int64_t pos;
        int32_t anchor;
        int drafts;
    };
    bool enqueue_batch(std::span<Dflash2Drafter*> slots, std::span<const SlotDraft> inputs, std::string& err);
    bool finish_draft(int32_t* drafts, float* probs, std::string& err);
    bool enqueue_slot_context(const float* taps, int rows, int64_t pos0, bool defer, std::string& err);
    bool finish_context(std::string& err);
    /// The target's embedding and head (and the draft vocabulary file, "" or missing: the whole head).
    bool bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err);
    using EmbedFn = std::function<void(const int32_t* tokens_dev, int n, float* out, sycl::queue*)>;
    bool bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err);
    /// #5286: the draft vocabulary's rows of the target head, as a new device allocation (the caller frees it with sycl::free, after native_q6_k_unpack).  A Q6_K head
    /// that STRATA_Q6_PLANAR stores as planes is gathered from the planes and stays planar (a GGUF-row gather of it gave a garbage head: 0 of every draft accepted);
    /// any other head is gathered as rows.  Null with `err` set when the draft head does not fit.  `ids_dev` holds the `n` row numbers (device memory).
    static uint8_t* gather_draft_head(const void* head_w, int head_type, int64_t row_bytes, const int32_t* ids_dev, int64_t n, sycl::queue* cs, std::string& err);

    /// A new request: the ring is empty again.
    void reset();
    /// Serve: a request starts with prompt `ids` (n tokens) and the session continues at `resume`.  The drafter keeps the token history of the rows its ring was
    /// filled for and (RING LOG) the activation rows those K/V rows were made from; the part of the first draft's window [n - 2047, n - 1) below `resume` is not read
    /// again by the prompt, so the ring slots a later, longer turn overwrote (the ring wraps every 2064 positions) are rebuilt from the log; a parked lineage is
    /// swapped back in from the stash; a conversation it has no log of starts over and `*cold` is set (drafts poor for the first rounds, never wrong).
    bool begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold);
    /// RING LOG (STRATA_DF2_RING_LOG=0 turns it off, the pre-log behaviour for A/Bs; STRATA_DF2_LOG_MIB sets the stash, default 256): every context update copies
    /// the quantized activation rows the K/V of the five layers are made from (2560 int8 codes + 80 block scales a position) into a host log of the lineage; a
    /// rebuild runs the K/V projections, norms, rope and ring writes over the logged rows with the same kernels, so the rebuilt rows are those of the original update.
    struct RingStats {
        int64_t requests = 0, rebuilds = 0, rows_rebuilt = 0, rows_missing = 0, stash_hits = 0, stash_stores = 0, stash_evictions = 0, cold_starts = 0;
        double ms_rebuild = 0, ms_swap = 0;
    };
    RingStats ring_stats;
    int64_t last_rebuilt = 0, last_missing = 0;   ///< the last begin_request: ring rows rebuilt, rows that could not be
    double last_ms = 0;
    bool last_swapped = false;                    ///< ... and whether a parked lineage was brought back
    bool ring_log_on() const { return log_on_; }
    uint64_t ring_log_bytes() const;
    uint64_t ring_stash_bytes() const;
    /// Tests: the whole ring (layer-major: per layer K then V, each [8 heads][kRing slots][128]) and its slot tags (epoch << 32 | position, -1 none).
    bool debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err);
    int32_t epoch() const { return epoch_; }
    /// Serve: rows [pos0, pos0 + n) were committed with these tokens.
    void note_rows(const int32_t* toks, int64_t n, int64_t pos0);
    /// Context rows without a draft: `n` rows of taps (device, [n][5 * n_embd]) for positions pos0 ... pos0 + n - 1.
    bool context(const float* taps_dev, int64_t n, int64_t pos0, std::string& err);
    /// One round: the new context rows (n_new in 1..8: the committed window rows, taps device [n_new][5 * n_embd], positions pos0 ...),
    /// then the block for `anchor` (the last committed token, at pos0 + n_new).  `drafts` / `probs` get kDrafts entries.  The taps pointer must be the
    /// same device buffer on every call (graphs are captured on it).
    bool draft(const float* taps_dev, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err);

    /// Captures the eight round graphs (n_new = 1..8) on `taps` now, so no round pays for a capture.
    bool prepare(const float* taps_dev, std::string& err, int max_rows = kRows);

    /// The most drafts a window will use (the engine's widest window - 1, 1..kDrafts; default kDrafts).  The head, the top-k and the selector's walk run for
    /// that many rows only (DF-04): the first `n` drafts and probabilities are bitwise the ones a full block makes; draft() returns token 0 with
    /// probability 0 for the rest.  Before prepare() / the first draft(); a later change drops the captured graphs.
    void set_max_drafts(int n);

    uint64_t vram_bytes() const { return vram_; }
    int64_t n_draft_vocab() const { return n_dvocab_; }
    int n_embd() const { return N_; }
    int device() const { return device_; }
    struct Proposal {
        int count = 1;
        int32_t tokens[kRows]{}, parent[kRows]{};
    };
    /// Enable the single-card optimizations after loading the pack, before capturing a draft.
    void configure_qwen4(bool resident, bool allow_tree);
    /// Choose the graph for this request. Greedy tree verification alone
    /// can use a different set of draft candidates.
    void use_greedy_tree(bool enabled) { greedy_graph_ = enabled && (screen_ || weight_history_); }
    bool device_tree_enabled() const { return tree_cut_ >= 0; }
    Proposal tree_plan() const;
    int kv_heads() const { return NKV_; }
    int layers() const { return L_; }
    // Only the proposal model reads this window. The verifier keeps full history.
    int prompt_window() const { return prompt_window_; }
    const std::vector<int>& tap_layers() const { return taps_; }
    sycl::queue* stream() const { return cs_; }

    double ms_draft = 0, ms_gpu = 0, ms_ctx = 0, ms_capture = 0;
    int64_t rounds = 0;

private:
    struct Tensor {
        std::string name, dtype;
        int64_t rows = 0, cols = 0;
        uint64_t off = 0, bytes = 0;
        uint8_t* panel = nullptr;
    };
    static constexpr int kPromptRows = 128;
    void prepare_q4_panels();
    void prepare_screen();
    dpct::experimental::command_graph_exec_ptr& draft_graph(int drafts, int n, bool defer_head);
    uint8_t* screen_ = nullptr;
    bool greedy_graph_ = false, weight_history_ = false;
    uint8_t* q4_panels_ = nullptr;
    bool use_panels_ = false;
    bool prompt_tiles_ = false;
    float tree_cut_ = -1.f;
    int prompt_window_ = 2048;
    bool prompt_context(const float* taps, int rows, int64_t pos0, std::string& err);
    int conv_stride() const { return 4 * (N_ / group_); }
    const Tensor& find(const std::string& name) const;
    const float* f32(const std::string& name) const { return reinterpret_cast<const float*>(blob_ + find(name).off); }
    void gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols,
              const uint8_t* xq, const float* xd, sycl::queue* queue = nullptr);
    bool record_context(const float* taps, int n, std::string& err, sycl::queue* queue = nullptr);
    bool record_kv(int n, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err,
                   sycl::queue* queue = nullptr);
    bool record_block(int drafts, std::string& err, bool defer_head);
    using Projection = std::pair<const char*, float* Dflash2Drafter::*>;
    void project_slots(std::span<Dflash2Drafter*> slots, std::initializer_list<Projection> outputs,
                       int columns);
    bool record_blocks(std::span<Dflash2Drafter*> slots, std::span<const int> drafts,
                       bool defer_head, std::string& err);
    void project_batch_head(std::span<Dflash2Drafter*> slots, std::span<const int> drafts);
    bool valid_batch(std::span<Dflash2Drafter*> slots, std::span<const int> drafts, std::string& err);
    void finish_batch_on_queue(std::span<Dflash2Drafter*> slots);
    void clear_batch_graphs();
    void select_draft(const float* logits, int drafts, sycl::queue* queue = nullptr);
    bool capture(int n, const float* taps, int drafts, std::string& err, bool defer_head = false);
    bool enqueue_context(const float* taps, int rows, int64_t pos0, std::string& err);
    bool flush_slot_context(std::string& err);
    bool enqueue_draft(const float* taps, int n, int64_t pos0, int32_t anchor, std::string& err,
                       int drafts = 0, bool defer_head = false);
    bool alloc(std::string& err);
    /// the host's staging of one launch: positions and rope tables (rows 0..7 context, 8..15 block), the anchor, then ONE copy to the device
    void stage(int n_ctx, int64_t pos0, int block_n, int64_t block_s, int32_t anchor, sycl::queue* queue = nullptr);

    int device_ = -1;
    sycl::queue* cs_ = nullptr;
    std::vector<Tensor> tensors_;
    uint8_t* blob_ = nullptr;
    bool shared_weights_ = false;
    uint8_t* slab_ = nullptr;       ///< one device allocation for the work buffers, the rings and the rebuild scratch (the launch cost on Arc grows with the live allocations)
    uint64_t vram_ = 0;
    int N_ = 2560, L_ = 5, NH_ = 32, NKV_ = 8, HD_ = 128, I_ = 7680, window_ = 2048, group_ = 16, rank_ = 256, mask_token_ = 0;
    bool cb_q4_ = false;
    bool causal_ = false;
    float theta_ = 10000.0f, eps_ = 1e-6f;
    std::vector<int> taps_;
    int64_t vocab_ = 0;

    // target pieces
    EmbedFn embed_;
    const void* head_w_ = nullptr;
    int head_type_ = -1;
    int64_t n_dvocab_ = 0;
    int32_t* dvocab_ = nullptr;
    uint8_t* dhead_ = nullptr;      ///< the draft vocabulary's head rows (owned), or null with head_w_ the whole head
    bool bound_ = false;

    // device buffers
    int32_t* d_meta_ = nullptr;     ///< ints [0..7] context positions, [8..15] block positions, [16] anchor token, [17] anchor position, [18] epoch, [24..31] block tokens; then 16 rope tables of 128 floats
    int32_t* h_meta_ = nullptr;     ///< host staging of d_meta_ (the engine's uncached host memory: only memcpy touches it)
    float* rt_ctx_ = nullptr;       ///< d_meta_ + 32 (as floats); rt_blk_ = rt_ctx_ + 8 * 128
    float* rt_blk_ = nullptr;
    float* slot_taps_ = nullptr;   ///< a fixed landing address for this slot's recorded graph
    int32_t* d_out_ = nullptr;      ///< the select kernel's 7 picks, then 9 pad, then 7 probabilities
    int32_t* h_out_ = nullptr;
    float *kring_[8] = {}, *vring_[8] = {};
    uint8_t* xq_ = nullptr;         ///< the head's q8_1 activations
    uint8_t* xqp_ = nullptr;        ///< planar activations of the drafter's own GEMMs (kernels/dflash2.hpp)
    float* xdp_ = nullptr;
    uint8_t* xqc_ = nullptr;        ///< the same for the context update
    float* xdc_ = nullptr;
    float *fcy_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
    float *h_ = nullptr, *xn_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qn_ = nullptr, *k_ = nullptr, *v_ = nullptr, *kblk_ = nullptr;
    float *o_ = nullptr, *gate_ = nullptr, *up_ = nullptr, *mlp_ = nullptr, *part_ = nullptr, *fn_ = nullptr;
    float *logits_ = nullptr, *topval_ = nullptr, *hsel_ = nullptr;
    int32_t* toptok_ = nullptr;
    uint32_t* topscratch_ = nullptr;
    dpct::experimental::command_graph_exec_ptr exec_greedy_[kRows + 1] = {};
    dpct::experimental::command_graph_exec_ptr exec_[kDrafts + 1][kRows + 1] = {};
    dpct::experimental::command_graph_exec_ptr exec_without_head_[kDrafts + 1][kRows + 1] = {};
    using BatchKey = std::array<std::tuple<std::uintptr_t, int, int>, kBatchSlots>;
    struct BatchGraph {
        dpct::experimental::command_graph_exec_ptr exec = nullptr;
        uint64_t used = 0;
    };
    std::map<BatchKey, BatchGraph> batch_exec_;
    uint64_t batch_tick_ = 0;
    uint8_t* batch_xq_ = nullptr;
    float* batch_logits_ = nullptr;
    Dflash2Drafter* batch_owner_ = nullptr;   ///< Parent outlives its cloned slots.
    std::optional<sycl::event> batch_round_done_;
    const float* graph_taps_ = nullptr;
    int ndraft_ = kDrafts;          ///< drafts a window can use (set_max_drafts)
    int pending_drafts_ = 0;
    int64_t update_end_ = -1;
    int64_t held_pos0_ = 0;
    int held_rows_ = 0;
    std::chrono::steady_clock::time_point draft_started_;
    int64_t have_ctx_ = 0;
    // ---- ring log (see begin_request)
    static constexpr int kLogChunk = 256;   ///< positions per log chunk (allocated on first use)
    struct LogChunk { std::vector<int8_t> q; std::vector<float> d; std::vector<uint8_t> ok; };   ///< codes [256][2560], scales [256][80], row logged
    struct Lineage {
        std::vector<int32_t> hist;                        ///< the token of every position the ring was filled for (serve)
        std::vector<std::shared_ptr<LogChunk>> chunks;    ///< the activation rows by position / 256 (copy on write: a stashed copy shares them)
        bool logged(int64_t pos) const;
        uint64_t bytes() const;
        void truncate(int64_t keep, int n_embd);          ///< forget the rows of positions >= keep
        LogChunk& writable(size_t chunk, int n_embd);     ///< the chunk, allocated or un-shared first
    };
    Lineage cur_;                                         ///< the lineage the ring belongs to
    std::deque<Lineage> stash_;                           ///< parked lineages, newest last
    bool log_on_ = true;
    uint64_t stash_budget_ = 256ull << 20;
    int8_t* h_logq_ = nullptr;      ///< host (cached USM): the last update's codes [rows][N_] ...
    float* h_logd_ = nullptr;       ///< ... and scales [rows][N_ / 32], copied from the device after the update
    int64_t pend_pos0_ = -1;        ///< positions the update in flight will leave in h_log*
    int pend_n_ = 0;
    int64_t slot_pos_[kRing] = {};  ///< host shadow of the device ring tags: (epoch << 32 | position) of the row each slot holds, -1 none
    uint8_t* rb_q_ = nullptr;       ///< rebuild scratch (device): the window's codes, scales and positions
    float* rb_d_ = nullptr;
    int32_t* rb_pos_ = nullptr;
    uint64_t rb_bytes_ = 0;
    void log_stage(int64_t pos0, int n);       ///< an update of rows [pos0, pos0 + n) is queued: remember where its h_log* rows go, mark the slots
    void log_fetch(int n, sycl::queue* queue = nullptr);   ///< queue the copy of the update's codes and scales to the host
    void log_flush();                          ///< after the queue is waited for: move the staged rows into the lineage's log
    bool rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err);
    void stash_push(Lineage&& l);
    void invalidate_ring();                    ///< a new epoch: every slot is stale, the shadow forgets them
    int64_t ring_hi_ = 0;           ///< one past the highest position written in this epoch
    int32_t epoch_ = 0;             ///< stamped into the ring tags: a new epoch makes every older slot invalid
    int64_t* tag_ = nullptr;        ///< per ring slot: (epoch << 32 | position) of the row it holds, -1 none
    bool timing_ = false;
};

}  // namespace strata::core
