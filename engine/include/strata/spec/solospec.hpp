// include/strata/spec/solospec.hpp - SoloSpec (NVIDIA): a language model drafts and verifies with the same weights.
//
// Reference implementation: NVlabs/SoloSpec (https://github.com/NVlabs/SoloSpec), MIT. A LoRA adapter proposes
// several tokens in parallel and the frozen target verifies which of them to keep. Two-pass SoloSpec runs the draft
// forward and the verify forward in sequence; one-pass SoloSpec verifies the current proposal while drafting the
// next one in the same forward pass.
//
// This file is the portable host core of the Strata port (issue #9903): the two-pass chain (the reference's
// rollout.py: block, proposal, cumprod acceptance, carry of the unverified tail) and the one-pass tree (the
// reference's packed one-pass: a learned LiteTree scorer over draft features, a best-first 32-node tree, the tree
// walk). No device types: the CUDA/HIP drafter (src/core/solospec.cpp), the SYCL port (sycl/src/core/solospec.cpp),
// the Metal engine (metal/src/engine/solospec.inc) and the CPU tests all run this same code. Each backend produces
// the candidate rows a round needs (draft head over the window's taps, the MTP layer, a DFlash2 selector, or a
// LoRA canvas where one is ported) and reads the answers back; everything below runs on the host.
//
// Strata mapping (docs/SOLOSPEC.md carries the full story):
//   - the reference's 32-wide canvas maps onto Strata's verify window (--spec, TreePlan16's 32-node trees);
//   - one-pass mode builds the next tree from the window forward's own taps (the same forward that verifies),
//     which is the Strata form of "verify while drafting in one pass";
//   - two-pass mode keeps the reference's chain shape: propose a linear window, verify, carry the unverified tail.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "strata/spec/ubtree.hpp"   // TreePlan16: the one-pass tree is verified through the engine's tree16 window

namespace strata::spec {

/// The reference's constants (serving/sglang_qwen38_onepass/head.py, rollout.py). A pack carries its own copies
/// of the shape ones; these are the defaults the pack tool writes and the caps every mode honors.
struct SolospecConfig {
    static constexpr int kMaxWidth = 32;     ///< the widest chain the two-pass block holds (the reference's width)
    static constexpr int kMaxCarryK = 8;     ///< the reference's carry top-k (OUT_K)
    static constexpr int kDepth = 31;        ///< one-pass draft rows (DEPTH)
    static constexpr int kK = 20;            ///< candidates per draft row (K)
    static constexpr int kSlots = kK + 1;    ///< + the root slot (slot 20); only row 0 uses it
    static constexpr int kBudget = kDepth + 1;   ///< nodes in one tree (root + 31), the reference's BUDGET
    static constexpr int kMaxRank = 1024;    ///< scorer bilinear rank cap (the one-pass head uses 256)
    static constexpr int kMaxHidden = 8192;  ///< model hidden width cap
    static constexpr int kMaxHid = 2048;     ///< scorer MLP width cap
    static constexpr int kFeatures = 147;    ///< 72 row context | 21 slot one-hot | 1 parent log-p | 21 parent rank | 32 hidden
    static constexpr int kMlpOut = kK + 2;   ///< 20 child heads | 1 none head | 1 temperature head

    int width = kMaxWidth;        ///< two-pass chain rows (Strata windows cap it at --spec; the engine clamps)
    int carry_k = kMaxCarryK;     ///< candidates a carry row keeps
    int depth = kDepth;           ///< one-pass draft rows
    int k = kK;                   ///< candidates per draft row
    int hidden = 0;               ///< the model's hidden width (from the pack)
    int rank = 256;               ///< the scorer's bilinear rank (one-pass head)
    int hid = 512;                ///< the scorer's MLP width
    int mh = 32;                  ///< hidden-feature count (the compressed hidden)
    int32_t mask_token = -1;      ///< the family's mask token (<|fim_pad|> on Qwen3.8: 248063)
    int vocab = 0;                ///< vocabulary size (pack tables are indexed by token id)
    float mask_penalty = -1e4f;   ///< added to the draft logits before the argmax (the reference's -1e4)
    float none_floor = 1e-7f;     ///< residual-mass floor (one-pass; the two-pass kernel uses 1e-6)
    float rms_eps = 1e-6f;        ///< rms_bf16 epsilon (one-pass head)
    float ln_eps = 1e-5f;         ///< LayerNorm epsilon (torch's default)
    int gate_depth = 16;          ///< hidden features gate: rows below this depth and live rows only
};

/// Round counters a caller can fold into its own metrics (docs/DETAILS.md's drafts_offered / drafts_accepted).
struct SolospecStats {
    int64_t rounds = 0;          ///< verify rounds served
    int64_t proposed = 0;        ///< tokens put into a verify window (chains: width rows; trees: tree nodes - 1)
    int64_t accepted = 0;        ///< proposed tokens the verifier kept (the walk's matched path length)
    int64_t emitted = 0;         ///< tokens that left the engine (accepted + bonuses, EOS-clipped)
    int64_t tree_nodes = 0;      ///< one-pass: real (non-sentinel) nodes the builder produced
    int64_t carries = 0;         ///< two-pass: rows the carry moved into the next block
    double accepted_rate() const { return proposed > 0 ? (double) accepted / (double) proposed : 0.0; }
};

// ---------------------------------------------------------------- two-pass chain (the reference's rollout.py)

/// One two-pass round over a linear window of `width` rows. The caller (a backend drafter) fills one proposal
/// token per row (row 0 stays the pending token) and, after the window ran, one verifier argmax per row; `accept`
/// then applies the reference's recurrence and `carry` prepares the next block's soft grid. The grid itself
/// (candidate ids + weights per row, the soft embedding a canvas sums) is kept here so every backend shares the
/// exact same block math; a backend without a canvas only uses proposal/accept/carry over its own candidates.
class SolospecChain {
public:
    explicit SolospecChain(const SolospecConfig& cfg);

    /// A new request: row 0 takes `pending` (the first token the prefill's argmax drew), every other row holds the
    /// mask token one-hot (weights[:, :, 0] = 1).
    void begin(int32_t pending);
    /// A new round with no carry (a fresh prompt): the same one-hot state begin() makes.
    void reset_round(int32_t pending);
    /// The proposal for row `row` (1..width-1): the candidate the draft source picked for that position. Row 0 is
    /// forced back to the pending token whatever arrives (the reference's proposal[:, 0] = pending).
    void set_proposal(int row, int32_t token);
    /// The verifier's greedy token for window row `row` (its argmax, mask penalty already applied by the source).
    void set_verifier_row(int row, int32_t token);
    /// The reference's acceptance: the longest prefix with proposal[j + 1] == verifier[j], then the verifier's own
    /// token after it. Returns the number of accepted proposal tokens (`a`); `*bonus` (when non-null) takes
    /// verifier[accepted]; `*count` takes 1 + accepted (the tokens this round commits).
    int accept(int32_t* bonus = nullptr, int* count = nullptr) const;
    /// Carry the unverified tail into the next block (the reference's carry, at the end of blocks()): row 0 becomes
    /// the one-hot bonus; rows 1..width-count-1 take verifier rows count..width-2's top-`carry_k` candidates (the
    /// mask token excluded, softmax over the survivors renormalized); the rest revert to one-hot mask. `count` is
    /// this round's commit count (accept()'s). The caller passes, per candidate slot c, the source's candidate ids
    /// (src_ids[c]) and logits laid out [src_row][cand] (src_logits[src_row * n_cand + c]); candidates equal to the
    /// mask token are dropped here. Rows without candidates revert to one-hot mask. Returns the carried rows.
    int carry(int32_t bonus, int count, const int32_t* src_ids, const float* src_logits, int n_cand);
    /// The soft grid a canvas turns into input embeddings: row-major [row][cand] token ids and weights
    /// (weights sum to 1 per row; a canvas computes sum_k w * E[token]).
    const int32_t* grid_ids() const { return ids_.data(); }
    const float* grid_weights() const { return weights_.data(); }
    /// The proposal this round drafted (row-major, width entries; row 0 = the pending token).
    const int32_t* proposal() const { return proposal_.data(); }
    /// Rows that carry no draft this round (the engine fills them with the suffix drafter or leaves them out).
    int width() const { return width_; }
    /// eos clipping: of the `count` committed tokens (proposal[0..count-1] with the pending at row 0), the first
    /// eos in `stop_ids` ends the request; returns the visible length and sets *terminal (or -1).
    static int split_at_eos(const int32_t* tokens, int n, const int32_t* stop_ids, int n_stop, int32_t* terminal);

private:
    SolospecConfig cfg_;
    int width_ = 0;
    int carry_k_ = 0;
    int32_t pending_ = -1;
    void one_hot_row(int row, int32_t token);
    std::vector<int32_t> ids_;       ///< [width][carry_k] soft-grid candidate ids
    std::vector<float> weights_;     ///< [width][carry_k] soft-grid weights
    std::vector<int32_t> proposal_;  ///< [width]
    std::vector<int32_t> verifier_;  ///< [width] the window's greedy argmaxes
};

// ------------------------------------------------------------------- one-pass tree (the reference's one-pass)

/// The learned LiteTree scorer's weights (the one-pass head; serving/sglang_qwen38_onepass/head.py). Shapes follow
/// SolospecConfig; every array is row-major and owned by the pack loader.
struct SolospecHead {
    std::vector<float> T;         ///< [depth][slots][k] the learned per-slot candidate bias table
    std::vector<float> log_a;     ///< [depth] temperature base
    std::vector<float> bn;        ///< [depth] residual (none-slot) bias
    std::vector<float> eq;        ///< [depth] parent-token equality bonus
    std::vector<float> g;         ///< [depth][rank] query gate
    std::vector<float> gh;        ///< [depth][rank] hidden direct gate
    std::vector<float> M;         ///< [rank][rank] projected-hidden query mix
    std::vector<float> Wu;        ///< [rank][hidden] parent projection (pack tables are pre-projected; kept for checks)
    std::vector<float> Wv;        ///< [rank][hidden] child projection (ditto)
    std::vector<float> Wh;        ///< [rank][hidden] hidden projection
    std::vector<float> Wm;        ///< [mh][hidden] hidden compression
    std::vector<float> w_tok;     ///< [hidden] per-token unary row
    std::vector<float> cross;     ///< [2 * slots] previous/next-row rank biases
    std::vector<float> ln_u;      ///< [rank] parent LN gain
    std::vector<float> ln_u_b;    ///< [rank] parent LN bias
    std::vector<float> ln_h;      ///< [rank] hidden LN gain
    std::vector<float> ln_h_b;    ///< [rank] hidden LN bias
    std::vector<float> mlp1_w;    ///< [hid][kFeatures]
    std::vector<float> mlp1_b;    ///< [hid]
    std::vector<float> mlp2_w;    ///< [kMlpOut][hid]
    std::vector<float> mlp2_b;    ///< [kMlpOut]
};

/// Rows the pack's pre-projected tables hold for the tokens this build needs (a backend gathers them on its
/// device; the host gathers straight out of the pack). All row-major.
struct SolospecRows {
    const int32_t* ids = nullptr;      ///< [depth][k] candidate token ids
    const float* lp = nullptr;         ///< [depth][k] log-softmax values of those candidates
    const float* none = nullptr;       ///< [depth] log-mass outside the candidates (the none slot's base)
    const float* hidden = nullptr;     ///< [depth][hidden] draft features (lm-head inputs of the draft rows)
    const uint8_t* live = nullptr;     ///< [depth] 1 = the row carries a real candidate set
    int32_t root = -1;                 ///< the tree's root token (this round's bonus)
    const float* child = nullptr;      ///< [depth][k][rank] pack child rows for ids (rms(E[id]) @ Wv)
    const float* parent_u = nullptr;   ///< [depth][slots][rank] pack parent rows for the slot tokens (LN'd)
    const float* unary_tok = nullptr;  ///< [depth][k] pack unary rows for ids (rms(E[id]) . w_tok)
};

/// One LiteTree build: scores the lattice (SolospecHead, exact head.py math including the bf16 round-trips of
/// rms_bf16) and walks it best-first into at most kBudget nodes. Tie-breaks follow the reference (parent insertion
/// order, then candidate rank); an exhausted tape pads with mask-token sentinels in K-ary heap shape.
///
/// The tree owns the current lattice: a round fills it with the draft features (set_root + set_row per live row),
/// build() scores and walks it, accept() reads the walk, shift() drops the committed rows and moves the rest to the
/// front for the next round (the reference's PackedTree.build). The pre-projected rows the scorer needs for the
/// CURRENT ids are gathered by the caller (on the host straight out of the pack, on a device from the device copy)
/// and handed to build() inside `rows`; after a shift the ids move, so the caller re-gathers.
class SolospecTree {
public:
    SolospecTree(const SolospecConfig& cfg, const SolospecHead& head);
    /// A new request: the lattice starts empty (one live row for the root only, the cold start), the root is
    /// `root`. Every row holds the mask token with lp/none -60 and a zero hidden row, the reference's fill.
    void begin(int32_t root);
    /// Overwrites row `d` (0..depth-1) of the lattice: its candidate ids and log-softmax values (k entries), its
    /// draft hidden row (hidden entries) and its live flag. Rows not set this round keep their previous content.
    void set_row(int d, const int32_t* ids_k, const float* lp_k, const float* hidden_row, int live);
    /// Scores the lattice and walks it best-first. Returns the number of real nodes (the reference's `valid`).
    int build(const SolospecRows& rows);
    /// The built tree (root + nodes): node 0 is the root; node u's token/parent/depth; a node's cumulative
    /// log-probability along its path (log reach) and its own conditional log-probability (log draft_p).
    int nodes() const { return n_nodes_; }
    int real_nodes() const { return n_real_; }
    int32_t tok(int u) const { return tok_[(size_t) u]; }
    int parent(int u) const { return parent_[(size_t) u]; }
    int depth(int u) const { return depth_[(size_t) u]; }
    float reach(int u) const { return reach_[(size_t) u]; }          ///< probability (exp of the cumulative score)
    float draft_p(int u) const { return draft_p_[(size_t) u]; }      ///< probability (exp of the edge score)
    /// The Strata verify plan for this tree: T = the real nodes (sentinel rows are a canvas notion; Strata runs
    /// exactly the real ones), tok[0] = root, parent[0] = -1, reach/draft_p on the edges the walk scored.
    void plan(TreePlan16& out) const;
    /// The reference's accept walk: follow the children the verifier's argmaxes name, bonus = the prediction at
    /// the first unmatched node. `ver_out` holds one argmax per window row (row u belongs to node u). Returns the
    /// accepted count; `*bonus` (non-null) takes the bonus token; `*path` (non-null) takes the node indices
    /// (path[0] = 0).
    int accept(const int32_t* ver_out, int32_t* bonus = nullptr, int* path = nullptr) const;
    /// The next round's lattice (PackedTree.build): the first `committed` rows are dropped (their positions are
    /// settled), the rest shift to the front, rows beyond keep the mask/-60 fill, and the root becomes `bonus`.
    /// `committed` is the accepted path length including the root (the walk's `a` + 1). The caller then fills the
    /// shifted rows from the next draft features and re-gathers the projection rows.
    void shift(int committed, int32_t bonus);
    /// The current lattice (a caller reads the shifted rows to know which ids to gather and which rows to refill).
    int live_rows() const { return live_rows_; }
    const int32_t* row_ids(int d) const { return ids_.data() + (size_t) d * cfg_.k; }
    const float* row_lp(int d) const { return lp_.data() + (size_t) d * cfg_.k; }
    const float* row_hidden(int d) const { return hidden_.data() + (size_t) d * cfg_.hidden; }
    /// The scores the last build() produced ([depth][slots][k]; a device backend checks its own scorer against them).
    const float* last_scores() const { return scores_.data(); }
    static int score_floats(const SolospecConfig& cfg) {
        return cfg.depth * SolospecConfig::kSlots * cfg.k;
    }

private:
    SolospecConfig cfg_;
    const SolospecHead* head_ = nullptr;
    std::vector<int32_t> tok_;
    std::vector<int32_t> parent_;
    std::vector<int32_t> depth_;
    std::vector<float> reach_;
    std::vector<float> draft_p_;
    std::vector<float> scores_;     ///< [depth][slots][k] the scorer's log-probabilities
    int n_nodes_ = 0;
    int n_real_ = 0;
    int live_rows_ = 0;
    // the current lattice (shift() moves it)
    std::vector<int32_t> ids_;
    std::vector<float> lp_;
    std::vector<float> none_;
    std::vector<float> hidden_;
    std::vector<uint8_t> live_;
    int32_t root_ = -1;
};

/// The scorer's core: fill `out` ([depth][slots][k] log-probabilities) for one lattice. Exposed for tests and for
/// a backend that scores on its own device and only wants the host reference to check against.
void solospec_head_scores(const SolospecConfig& cfg, const SolospecHead& head, const SolospecRows& rows, float* out);

/// The reference's candidate extraction from a drafter row's full logits (PackedTree.build): mask token excluded,
/// top-`k`, log-softmax values, and the none slot's residual log-mass. `logits` is one row's [vocab] floats;
/// writes `ids_out`/`lp_out` ([k] each) and `*none_out`. Returns 0.
void solospec_row_lattice(const SolospecConfig& cfg, const float* logits, int32_t* ids_out, float* lp_out,
                          float* none_out);

/// bf16 round-to-nearest-even as float (the reference's rms_bf16 round-trips; torch's float->bfloat16 cast).
float solospec_bf16_round(float v);

/// One tensor of an SSPK pack: name, dtype ("f32" | "bf16" | "q8_0"), shape (rows x cols), offset and bytes.
struct SspkTensor {
    std::string name;
    std::string dtype;
    int64_t rows = 0;
    int64_t cols = 0;
    uint64_t off = 0;
    uint64_t bytes = 0;
};

/// An SSPK v1 pack (tools/solospec_pack.py): the LiteTree head, the pre-projected vocabulary tables and the
/// optional LoRA (for a canvas backend). Same container as DF2P: "SSPK", u32 version (1), u32 index bytes, then a
/// line index ("cfg <key> <value>" and "t <name> <dtype> <rows> <cols> <offset> <bytes>"), then the tensors on 16
/// bytes alignment. Loads fully into memory (the projected tables dominate; q8_0 keeps a Qwen3.8-sized pack near
/// 130 MiB).
class SspkPack {
public:
    SspkPack() = default;
    /// Reads `path`; on failure returns false, fills `err` (the message names the file and the problem) and
    /// leaves the pack empty (no tensors, no blobs, no head), so a failed load is safe to probe and to retry.
    bool load(const std::string& path, std::string& err);
    /// The cfg table (unknown keys are kept verbatim; see tools/solospec_pack.py for the keys the engine reads).
    const std::string* cfg(const char* key) const;
    int cfg_int(const char* key, int fallback) const;
    float cfg_float(const char* key, float fallback) const;
    /// The tensor list and one tensor's decoded bytes (f32, little-endian; q8_0/bf16 are dequantized on load).
    const std::vector<SspkTensor>& tensors() const { return tensors_; }
    const SspkTensor* tensor(const char* name) const;
    const std::vector<float>& data(const SspkTensor& t) const { return blobs_[(size_t) (&t - tensors_.data())]; }
    /// The decoded head (the shape tensors moved into place) and config. `bind` checks the pack's shapes against
    /// the config it writes; a mismatch is a load error, so callers can trust the fields after load().
    SolospecConfig config;
    bool has_lora() const { return !lora_.empty(); }
    /// LoRA sidecars (canvas backends only; empty otherwise): per target layer, A [rank_lora][hidden] and
    /// B [hidden][rank_lora] with the projection name it belongs to ("q" | "k" | "v" | "o").
    struct LoraLayer {
        std::string proj;
        int layer = -1;
        std::vector<float> a;   ///< [lora_rank][hidden]
        std::vector<float> b;   ///< [hidden][lora_rank]
    };
    const std::vector<LoraLayer>& lora() const { return lora_; }
    int lora_rank() const { return lora_rank_; }
    int lora_alpha() const { return lora_alpha_; }
    /// The head's decoded weights (null until load() succeeded: the head tensors moved into place).
    const SolospecHead* head() const { return head_.get(); }
    /// Host gathers from the pre-projected tables (a device backend gathers its own copy the same way).
    /// `child` writes [n][rank] rows for the token ids (rms(E[id]) @ Wv), `parent` the LN'd parent rows,
    /// `unary` the [n] per-token unary dot products. Ids must be < vocab.
    void gather_child(const int32_t* ids, int n, float* out) const;
    void gather_parent(const int32_t* ids, int n, float* out) const;
    void gather_unary(const int32_t* ids, int n, float* out) const;

private:
    bool load_impl(const std::string& path, std::string& err);
    std::vector<SspkTensor> tensors_;
    std::vector<std::vector<float>> blobs_;
    std::vector<std::pair<std::string, std::string>> cfg_;
    std::vector<LoraLayer> lora_;
    std::unique_ptr<SolospecHead> head_;
    int lora_rank_ = 0;
    int lora_alpha_ = 0;
};

/// The Strata drafter (issue #9903). The reference drafts with the model's own weights through a LoRA adapter
/// (its packed canvas); Strata's cheap per-depth draft source is the model's MTP layer, whose per-step top-k
/// candidates the LiteTree scorer turns into the next verify tree - the scorer's exact role in the reference.
/// Two modes:
///   - OnePass: the tree (the reference's packed one-pass, mapped onto Strata's window: the tree is built while
///     this round's window verifies, and the TreePlan carries it into the next window);
///   - TwoPass: the reference's chain shape (propose a linear window, verify, carry the unverified tail). The
///     proposals come from the bound source (the MTP); the adapter canvas is a later port (the pack already
///     carries the LoRA sidecar for it).
/// Host-only: every backend (CUDA/HIP, the SYCL port, the Metal engine) runs this same class; the backend
/// supplies the candidates and consumes the plan.
class SolospecDrafter {
public:
    enum class Mode { TwoPass, OnePass };
    static constexpr int kMaxSourceK = 4;    ///< the MTP capture's top-4 per step

    SolospecDrafter();
    ~SolospecDrafter();
    SolospecDrafter(const SolospecDrafter&) = delete;
    SolospecDrafter& operator=(const SolospecDrafter&) = delete;

    /// Reads an SSPK pack (an empty path, or one that cannot be read: the raw log-p scorer, no error). `depth`
    /// caps the tree's rows (the widest proposal count a window makes - 1); `mask_token` is the family's mask id.
    bool load(const std::string& pack_path, int depth, int32_t mask_token, std::string& err);
    void set_mode(Mode m);
    Mode mode() const { return mode_; }
    bool tree_mode() const { return mode_ == Mode::OnePass; }
    bool has_pack() const { return pack_ != nullptr; }
    const SspkPack* pack() const { return pack_.get(); }

    /// One one-pass round: `depth` rows of the source's top-`k` candidates (`toks`/`ps` are [depth][k] row-major;
    /// ps holds probabilities, logged on the way in). `root` is the anchor token the tree hangs from. Emits the
    /// verify plan for the next window (clipped to `max_nodes` on the best-first prefix, which is the optimal
    /// one) and the linear fallback chain (`drafts`/`probs`, `*n_drafts` entries). Returns false (with `err`)
    /// when the round cannot produce a proposal; the caller drafts linearly then.
    bool draft_tree(int depth, int32_t root, const int32_t* toks, const float* ps, int k, int max_nodes,
                    TreePlan& plan, int32_t* drafts, float* probs, int* n_drafts, std::string& err);
    /// The next round's lattice after a tree round committed `committed` rows (the accepted path including the
    /// root) with `bonus` as the new anchor.
    void shift_tree(int committed, int32_t bonus);
    /// Round counters (the caller's verify outcome; folded into stats()).
    void note_round(int proposed, int accepted, int emitted, int carried);

    void reset();
    const SolospecStats& stats() const { return stats_; }
    /// The zero head the raw log-p scorer runs on (exposed for tests): z = lp * 1 + unary, no learned terms.
    static SolospecHead raw_head(int depth, int k, int rank, int hid, int mh, int hidden);

private:
    Mode mode_ = Mode::TwoPass;
    SolospecConfig cfg_;
    std::unique_ptr<SspkPack> pack_;
    std::unique_ptr<SolospecHead> head_;   ///< the pack's head, or the raw log-p head
    std::unique_ptr<SolospecTree> tree_;
    SolospecStats stats_;
    bool tree_live_ = false;               ///< a tree round ran: shift_tree() owns the lattice between rounds
};


/// Decodes one q8_0 block row (32 codes + f16 scale per block, the GGML layout the pack tool writes) into `dst`.
/// Exposed for tests.
void solospec_dequant_q8_0(const uint8_t* src, int64_t n, float* dst);

}  // namespace strata::spec
