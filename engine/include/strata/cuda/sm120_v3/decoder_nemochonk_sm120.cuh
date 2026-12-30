#pragma once
// decoder_nemochonk_sm120.cuh — one decode step of NemoChonk-Nano-95B-A7B on NVIDIA Blackwell, from the token to the next token, as one chain of launches that can
// be captured into a CUDA graph and replayed without the CPU. M = 1, 2, 3 or 4 rows. Independent matrices share launches (Config::stages); at M = 1 the results
// are the same bits with and without.
//
// SEVERAL ROWS. The input tokens of the rows are StepState::window[4 ..]; a row without a draft (-1) gives a result that nobody uses, but its experts are read. Every kernel takes all rows
// in one launch. With M = 3 the state update computes four rows (linear_attention_sm120.cuh): the numbers in the fourth do not matter and nobody reads its results. No M = 8: the draft layer of the model never gives 7 drafts.
// To an engine it looks like decoder_qwen4_sm120.cuh.
//
// USAGE
//   Decoder d;  d.card = card;  d.weights = &weights;  d.books = books;  d.cfg = {...};     // DecoderOf<selected::Format::FP8>: attention cache in FP8
//   d.bind(memory);                                   // memory: Decoder::bytes(card, cfg) bytes of device memory. cfg.max_pos is fixed from here on, see Decoder::bound
//   d.prepare(stream);                                // behind every bind() and for other weights: checks the types of the matrices, reads numbers that follow from them
//   d.reset(params, first_token, stream);             // a new text
//   d.launch_step<1>(stream, linked);                 // capture this, once or several times per graph; graphs for different M may follow each other in any order
//
// SAMPLING. Supported: greedy, temperature, top-k, top-p, min-p, and drafts by the same-token rule (loop::Accept::kSame). Config::pipeline has to be enough for them when the steps are captured:
//   d.cfg.pipeline = loop::pipeline_for(params, nc::kVocab);     // default kPlain: greedy and plain temperature
// A graph keeps the pipeline of its capture. For a larger one, destroy the graphs, set d.captured = -1 and capture again; until then reset() refuses parameters that the graphs would ignore.
// Not supported, and refused by reset(): the repetition penalty and the ratio rule (Accept::kRatio). The kernels exist (step_loop_sm120.cuh), but the penalty needs Loop::last_pos (1 MB of device
// memory that is set to -1 for every text), and the ratio rule the probabilities that each draft was drawn from.
//
// STATE. StepState (step_loop_sm120.cuh) says where the text stands; every kernel reads it after its wait. Caches are addressed by absolute position. The
// buffers are sized for kMaxRows tokens, so graphs for different M can share one state.
//
// ORDER. The routed experts read the residual streams at the start of the block, so their branch does not depend on the attention of the same block. The launches
// of both branches alternate such that neighbours are independent of each other: that is what version 2 merges.
//
// PDL. Every kernel waits before it reads or writes anything that changes, and triggers behind that wait. So when any wait returns, everything launched before
// the kernel in front has completed as well. The state update of the linear attention reads its state, written one step earlier, before its wait; that is safe
// because every kernel in between is such a checkpoint.
// Config::early lets kinds of launches trigger before their wait. The rule that allows it: every later kernel waits before it reads anything that the chain
// writes. Two do not, and need a checkpoint behind the kernel that wrote it: the state update (its state, one step earlier) and the attention inside the sparse
// step (its prepared query, two launches earlier). So the state updates, the sparse step, the output matrix and the tail always keep the safe order.
// The four launches inside the sparse step (sparse_step_sm120.cuh) are always linked to each other, also with pdl = false.

#include "chain_settle_sm120.hpp"
#include "dense_m_sm120.cuh"
#include "dense_sm120.cuh"
#include "iq1_sm120.cuh"
#include "iqm_sm120.cuh"
#include "joint_sm120.cuh"
#include "linear_attention_sm120.cuh"
#include "nemochonk_ops_sm120.cuh"
#include "nemochonk_weights.hpp"
#include "sparse_step_sm120.cuh"
#include "step_loop_sm120.cuh"
#include "streams_nemochonk_sm120.cuh"
#include "xl_sm120.cuh"

namespace strata::cuda::sm120_v3::nemochonk_decoder {

namespace nc = strata::nemochonk;
namespace la = strata::cuda::sm120_v3::linear_attention;
namespace ops = strata::cuda::sm120_v3::nemochonk_ops;

// Rows per step that launch_step() offers.
constexpr int kRowCounts[] = {1, 2, 3, 4}, kRowKinds = 4;
constexpr int place_of(int M) { return M - 1; }
constexpr int kMaxRows = 4, kDim = nc::kHidden, kWide = nc::kStreams * kDim, kHeadsDim = 4096;

struct Books {
    iq::Book iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s;
    iq1::Book iq1;
};
// Kinds of launches, one bit each in Config::skip.
enum Kind : int { kStreams, kInput, kState, kRouter, kPick, kLatent, kQuantise, kOutput, kIndexNorm, kSparseStep, kFfnUp, kActivation, kFfnDown, kExpertsUp, kExpertsDown, kRoutedNorm, kLogits, kTail, kKinds };
inline const char* kind_name(int k) {
    static const char* const names[] = {"streams",     "input projections", "state update",   "router",       "top-k",      "latent down and up", "quantisers",  "output projections", "index query norm", "sparse step",
                                        "shared/dense up",   "activations",    "shared/dense down", "experts up", "experts down",       "routed norm", "output matrix",      "tail"};
    return names[k];
}
// Matrices that share a launch, one bit each in Config::stages.
enum Stage : std::uint32_t {
    kStageInput = 1,   // in-projections of the attention, router, projection to the experts' space
    kStageOutput = 2,  // output projection of the attention, experts up
    kStageMiddle = 4,  // shared expert up, experts down
    kStageDown = 8,    // shared expert down, projection back from the experts' space
    kStageSmall = 16,  // top-k + quantiser of the experts' input; norm of the routed sum + activation of the shared expert
    kAllStages = 31,
    kStageStreams = 32,   // second launch of the streams + activation of the routed experts
};
// Kinds of launches that have an early trigger. The others are the checkpoints of the chain.
constexpr std::uint32_t kEarlyKinds = 1u << kStreams | 1u << kInput | 1u << kRouter | 1u << kPick | 1u << kLatent | 1u << kQuantise | 1u << kOutput | 1u << kIndexNorm | 1u << kFfnUp | 1u << kActivation | 1u << kFfnDown |
                                      1u << kExpertsUp | 1u << kExpertsDown | 1u << kRoutedNorm;
struct Config {  // default_config() gives the measured choice for a card
    std::uint32_t early = 0; // bit k: launches of Kind k trigger before their wait; only kinds in kEarlyKinds
    std::uint32_t skip = 0;  // bit k: leave the launches of Kind k out. Only to measure what they cost; the results are then meaningless
    int max_pos = 2040;      // tokens of a text; caches get 2 * kMaxRows spare rows
    loop::Pipeline pipeline = loop::Pipeline::kPlain;  // of the tail: greedy and plain temperature; others as loop::pipeline_for() says
    std::uint32_t stages = 0;
    std::uint32_t row_stages = ~0u;  // for tests, M > 1: which joint launches of matrices may run, on top of what default_row_stages() allows if this is all ones
    bool rows_together = true;  // M > 1: codebook matrices take all rows in one launch (iqm_sm120.cuh). false: one launch per row, the bits of M = 1
    bool best_singles = true;  // codebook matrices that run alone: iqd_sm120.cuh with its measured settings. false: the joint kernel with one part
    const joint::Config* input_joint = nullptr;  // for tests: setting of the joint input projections of the linear blocks, instead of the default
    const std::uint32_t* given_rows = nullptr;  // for tests, device memory [8][sparse::Work::stride]: the rows that each sparse block attends to, instead of the index search
    bool fetch_rows = true;  // the index search asks the L2 cache for the picked rows, where that pays (sparse_step_sm120.cuh). false: never, for tests
    bool keep_f32 = false;   // also write FP32 results that no kernel of the step reads (Buffers::mid), for tests
};
enum class Part : unsigned char { kBlockRead, kAttention, kFfnRead, kFfn, kLastRead, kLogits, kTail };

// Settings that were measured inside this step on each card, chain_settings_sm120.hpp. Called with the setting that the decoder would take otherwise, directly before the launch.
template <class C>
inline void settle(const Card& card, int M, const char* name, std::uint32_t format, int N, int K, C* c) { chain::settle(card, {chain::Model::kNemoChonk, M, name, format, N, K}, c); }
constexpr std::uint32_t gguf_of(dense::Fmt f) { return f == dense::Fmt::BF16 ? nc::kBF16 : f == dense::Fmt::Q8_0 ? nc::kQ8_0 : nc::kF32; }
constexpr std::uint32_t gguf_of(iqd::Format f) {
    return f == iqd::Format::kIQ1_S ? nc::kIQ1_S : f == iqd::Format::kIQ1_M ? nc::kIQ1_M : f == iqd::Format::kIQ2_XXS ? nc::kIQ2_XXS : f == iqd::Format::kIQ2_XS ? nc::kIQ2_XS
         : f == iqd::Format::kIQ2_S ? nc::kIQ2_S : f == iqd::Format::kIQ3_XXS ? nc::kIQ3_XXS : nc::kIQ3_S;
}
// Whether chain_settings_sm120.hpp holds rows for this card, measured with this version of the decoder. false: the card runs on the start values above; an engine can tell its user so.
inline bool settings_measured(const Card& card) { return chain::measured(card, chain::Model::kNemoChonk); }
struct TriggerChoice { bool early; };  // kMeasuredEarly or no early trigger at all
struct StageChoice { bool stage_input, stage_output, stage_middle, stage_down, stage_small, stage_streams; };

struct Buffers {
    loop::StepState* state;
    std::int32_t* tokens;
    loop::SampleParams* params;
    loop::Work* work;
    float* H;                 // [M][3][3072]
    float* x;                 // input of the attention, FP32 and 16 bits
    std::int16_t* xq;
    Q81Meta* xm;
    // attention part
    float *yq, *yk, *yv, *yz;  // results of the in-projections, row m at m * N; yq also holds the query of a sparse block
    float* mid;                // input of the output projection
    std::int16_t* mq;
    Q81Meta* mm;
    float* y_attn;
    float *kvi, *index_x, *index_q, *index_w;  // sparse blocks: k | v | index key [M][640], input of the index query, index query [M][512], its weights [M][4]
    void* sparse_work[kRowKinds];              // [place_of(M)]
    // feed-forward part
    float* fx;                 // input of the shared expert or of the dense part
    std::int16_t* fq;
    Q81Meta* fm;
    float *hidden, *y_ffn;
    std::int16_t* hq;
    Q81Meta* hm;
    // routed experts
    float* rx;
    std::int16_t* rq;
    Q81Meta* rm;
    float *router, *gates, *latent, *up, *routed, *y_routed;
    std::int32_t* ids;
    std::int16_t *lq, *aq, *nq;  // latent, activations, normed sum; room for 16 bits, Q8_1 uses the first half
    Q81Meta *lm, *am, *nm;
    void *sums[kRowKinds][2], *joint_sums[2];  // workspaces of the experts down, in turn, because two launches of a step can overlap; the second kind for kStageMiddle, with any M. sums: a set of its own for
                                       // every M: their counters lie in different places, and every launch expects its counters at zero
    // output
    float* logits;
    // state of the blocks
    struct Cache {
        void *k, *v;        // [cap][256]
        float *ks, *vs;     // [cap], FP8 rows only
        void* keys;         // [cap][128], E4M3
        float* key_scale;   // [cap]
    } cache[nc::kSparseBlocks];
    la::State linear[nc::kLinearBlocks];
};

// ============================================================================
// Single matrices
// ============================================================================
struct Input {
    const float* f;
    const std::int16_t* q;
    const Q81Meta* meta;
};
template <class Act>
inline GroupedGemv<Act> single(const nc::Matrix& w, Act x, float* y, int M) {
    GroupedGemv<Act> g{};
    g.experts.count = 1;
    g.dense = w.data;
    g.x = x;
    g.y = y;
    g.M = M;
    g.N = w.N;
    g.K = w.K;
    g.shared_x = true;
    return g;
}
// Nothing tuned is shared between the ranges of cards. kLarge: measured on an RTX 5090 (170 SMs). kSmall: measured on an RTX 5070 (48 SMs); cards with 36 and 30 SMs were not measured. kMiddle
// (RTX 5080, 5070 Ti): nothing was measured in this step, so every launch takes its kernel's own default, every matrix has a launch of its own and every trigger comes behind its wait, until rows for
// the card stand in chain_settings_sm120.hpp.
enum class Range : unsigned char { kSmall, kMiddle, kLarge };
inline Range range_of(const Card& card) { return card.sm_count >= 140 ? Range::kLarge : card.sm_count >= 60 ? Range::kMiddle : Range::kSmall; }

// Q8_0 with x in 16 bits, M = 1: searched over 196 settings on an RTX 5090 and an RTX 5070 (tune_dense.cu). default_config() needs 1.01 to 1.51 times as long on the first, 1.00 to 1.07 on
// the second. Everything else keeps default_config().
inline void tune_dense(const Card& card, dense::Fmt f, int M, int N, int K, dense::Config* c) {
    struct Setting { short N, K; unsigned char fat_rows, ahead, warps, split, lane_rows; };
    static constexpr Setting big[] = {{12288, 3072, 1, 2, 2, 2, 1}, {3072, 12288, 1, 1, 4, 4, 1}, {3072, 4096, 1, 1, 4, 4, 2}, {4096, 3072, 2, 2, 16, 2, 2}, {768, 3072, 2, 2, 8, 8, 2}, {3072, 768, 4, 1, 8, 1, 1}};
    static constexpr Setting small[] = {{12288, 3072, 1, 2, 16, 1, 4}, {3072, 12288, 2, 1, 8, 8, 1}, {3072, 4096, 2, 2, 4, 1, 2}, {4096, 3072, 2, 1, 8, 2, 4}, {768, 3072, 2, 1, 8, 8, 4}, {3072, 768, 2, 1, 8, 2, 4}};
    const Range range = range_of(card);
    if (f != dense::Fmt::Q8_0 || M != 1 || range == Range::kMiddle) return;
    for (const Setting& s : range == Range::kLarge ? big : small) {
        if (s.N == N && s.K == K) c->fat_rows = s.fat_rows, c->ahead = s.ahead, c->warps = s.warps, c->split = s.split, c->lane_rows = s.lane_rows;
    }
}
// Only the instances for this M, so that a program that needs one M does not compile the others.
template <dense::Fmt F, int M, class Act>
inline cudaError_t launch_dense(const Card& card, const GroupedGemv<Act>& g, cudaStream_t s, bool pdl, bool early) {
    if constexpr (M > 1) {
        dense_m::Config c = dense_m::default_config<Act>(card, F, M, g.N, g.K);
        settle(card, M, "matrix/dense_m", gguf_of(F), g.N, g.K, &c);
        c.early_trigger = early;
        return dense_m::launch_as<F, M>(g, c, s, pdl);
    } else {
        dense::Config c = dense::default_config<Act>(card, F, M, g.N, g.K);
        c.fmt = F;
        c.plain = false;
        c.max_ctas = 0;
        tune_dense(card, F, M, g.N, g.K, &c);
        settle(card, M, "matrix/dense", gguf_of(F), g.N, g.K, &c);
        if (early) c.order = dense::Order::kSolo;
        return dense::launch_instance(dense::pick_rows<dense::PolicyOf<F, Act>, M>(c.fat_rows, c.ahead), g, c, s, pdl);
    }
}

inline bool iqd_format(std::uint32_t type, iqd::Format* f) {
    switch (type) {
        case nc::kIQ1_S: *f = iqd::Format::kIQ1_S; return true;
        case nc::kIQ1_M: *f = iqd::Format::kIQ1_M; return true;
        case nc::kIQ2_XXS: *f = iqd::Format::kIQ2_XXS; return true;
        case nc::kIQ2_XS: *f = iqd::Format::kIQ2_XS; return true;
        case nc::kIQ2_S: *f = iqd::Format::kIQ2_S; return true;
        case nc::kIQ3_XXS: *f = iqd::Format::kIQ3_XXS; return true;
        case nc::kIQ3_S: *f = iqd::Format::kIQ3_S; return true;
        default: return false;
    }
}
inline iqd::Book iqd_book(const Books& b, iqd::Format f) {
    switch (f) {
        case iqd::Format::kIQ2_XXS: return iqd::book_of(b.iq2_xxs);
        case iqd::Format::kIQ2_XS: return iqd::book_of(b.iq2_xs);
        case iqd::Format::kIQ2_S: return iqd::book_of(b.iq2_s);
        case iqd::Format::kIQ3_XXS: return iqd::book_of(b.iq3_xxs);
        case iqd::Format::kIQ3_S: return iqd::book_of(b.iq3_s);
        default: return iqd::book_of(b.iq1);
    }
}
// ---- several matrices in one launch
using Part16 = joint::Part<ActQ16>;
inline Part16 part_of(const Books& books, const nc::Matrix& w, const Input& x, float* y) {
    iqd::Format f;
    if (iqd_format(w.type, &f)) return joint::dense_part<ActQ16>(f, w.data, {x.q, x.meta}, y, w.N, w.K, iqd_book(books, f));
    if (w.type == nc::kQ8_0) return joint::dense_part<ActQ16>(joint::Dense::kQ8_0, w.data, {x.q, x.meta}, y, w.N, w.K);
    return joint::float_part<ActQ16>(w.type == nc::kBF16 ? joint::Dense::kBF16 : joint::Dense::kF32, w.data, x.f, y, w.N, w.K);
}
// The stages that are faster than single launches in the whole step (test_bench.cu, part 1, each one switched): all of them on the RTX 5090, all but kStageMiddle on the RTX 5070, where
// kStageMiddle loses 45 us per token and kStageOutput gains 37 (Task 30b) to 62. The activation inside the experts' down launch (xl::Activated) lost 145 to 150 us per token on the RTX 5090 and
// 20 to 30 on the RTX 5070 against these, at its own settings (measured by Task 26c in a copy of this step).
inline std::uint32_t default_stages(const Card& card) {
    switch (range_of(card)) {
        case Range::kLarge: return kAllStages | kStageStreams;
        case Range::kSmall: return kStageInput | kStageOutput | kStageDown | kStageSmall | kStageStreams;
        default: return 0;
    }
}
// The early triggers that pay on the RTX 5090 and 5070, as one mask: 66 us of 2590 and 18 to 30 of 5740 per token. The streams and top-k lose with it. It is safe with every choice of stages and
// every M: what it needs are the checkpoints named at the top, and those kinds (state update, sparse step, output matrix, tail) are never among kEarlyKinds.
constexpr std::uint32_t kMeasuredEarly = 1u << kActivation | 1u << kOutput | 1u << kInput | 1u << kExpertsDown;
static_assert((kMeasuredEarly & ~kEarlyKinds) == 0 && (kEarlyKinds & (1u << kState | 1u << kSparseStep | 1u << kLogits | 1u << kTail)) == 0, "the checkpoints of the chain trigger behind their wait");
inline std::uint32_t default_early(const Card& card) { return range_of(card) == Range::kMiddle ? 0u : kMeasuredEarly; }
inline Config default_config(const Card& card, int max_pos = 2040) {
    Config c;
    c.max_pos = max_pos;
    c.stages = default_stages(card);
    c.early = default_early(card);
    return c;
}
// The input projections keep the default: {4 rows, 5 warps, 3 blocks per SM, dense_cost 80}, which won in a chain of one block, lost 68 us per token on an RTX 5090 and 209 on an RTX 5070.
// The joint launches of matrices that are faster than single launches with M rows, each one switched in the whole step with rows that share as many experts as real text does (Task 26a, and
// test_bench.cu, part 6). Their settings are the defaults of joint_sm120.cuh.
inline std::uint32_t default_row_stages(const Card& card, int M) {
    switch (range_of(card)) {
        case Range::kLarge: return M == 2 ? kStageInput | kStageOutput | kStageMiddle | kStageDown : M == 3 ? kStageInput | kStageOutput | kStageDown : kStageInput | kStageDown;
        case Range::kSmall: return M == 2 ? kStageInput | kStageDown : static_cast<std::uint32_t>(kStageInput);
        default: return 0;
    }
}
template <int M, int n>
inline cudaError_t launch_joint(const char* name, const Card& card, const Part16 (&part)[n], cudaStream_t s, bool pdl, bool early, const joint::Config* given = nullptr) {
    joint::Config c = given != nullptr ? *given : joint::default_config(card, part, n, M);
    if (given == nullptr) settle(card, M, name, 0, 0, 0, &c);
    c.early_trigger = early;
    return joint::launch<M>(part, n, c, s, pdl);
}
template <iqd::Format F>
inline cudaError_t launch_iqd(const Card& card, const Books& books, const nc::Matrix& w, const Input& x, float* y, cudaStream_t s, bool pdl, bool early) {
    iqd::Config c = iqd::default_config(card, F, w.N, w.K, true);
    settle(card, 1, "matrix/iqd", w.type, w.N, w.K, &c);
    c.early_trigger = early;
    return iqd::launch_as<F>(single(w, ActQ16{x.q, x.meta}, y, 1), iqd_book(books, F), c, s, pdl);
}
// M = 2, 3 or 4 rows of x in one launch, with the settings of Task 25b.
template <iqd::Format F, int M>
inline cudaError_t launch_iqm(const Card& card, const Books& books, const nc::Matrix& w, const Input& x, float* y, cudaStream_t s, bool pdl, bool early) {
    iqm::Config c = iqm::default_config<ActQ16>(card, F, M, w.N, w.K);
    settle(card, M, "matrix/iqm", w.type, w.N, w.K, &c);
    c.early_trigger = early;
    return iqm::launch_as<F, M>(single(w, ActQ16{x.q, x.meta}, y, M), iqd_book(books, F), c, s, pdl);
}
struct RowsConfig { bool best_singles, rows_together; };
template <int M>
inline cudaError_t launch_single(const Card& card, const Books& books, RowsConfig cfg, const nc::Matrix& w, const Input& x, float* y, cudaStream_t s, bool pdl, bool early) {
    if (w.type == nc::kBF16) return launch_dense<dense::Fmt::BF16, M>(card, single(w, ActF32{x.f}, y, M), s, pdl, early);
    if (w.type == nc::kF32) return launch_dense<dense::Fmt::F32, M>(card, single(w, ActF32{x.f}, y, M), s, pdl, early);
    if (w.type == nc::kQ8_0) return launch_dense<dense::Fmt::Q8_0, M>(card, single(w, ActQ16{x.q, x.meta}, y, M), s, pdl, early);
    if constexpr (M > 1) {
        if (cfg.rows_together) {
            if (w.type == nc::kIQ2_XXS) return launch_iqm<iqd::Format::kIQ2_XXS, M>(card, books, w, x, y, s, pdl, early);
            if (w.type == nc::kIQ2_XS) return launch_iqm<iqd::Format::kIQ2_XS, M>(card, books, w, x, y, s, pdl, early);
            if (w.type == nc::kIQ2_S) return launch_iqm<iqd::Format::kIQ2_S, M>(card, books, w, x, y, s, pdl, early);
            if (w.type == nc::kIQ3_XXS) return launch_iqm<iqd::Format::kIQ3_XXS, M>(card, books, w, x, y, s, pdl, early);
            if (w.type == nc::kIQ3_S) return launch_iqm<iqd::Format::kIQ3_S, M>(card, books, w, x, y, s, pdl, early);
            if (w.type == nc::kIQ1_S) return launch_iqm<iqd::Format::kIQ1_S, M>(card, books, w, x, y, s, pdl, early);
            if (w.type == nc::kIQ1_M) return launch_iqm<iqd::Format::kIQ1_M, M>(card, books, w, x, y, s, pdl, early);
        }
        // One launch per row, the same bits as at M = 1. Later launches wait for the earlier ones like for any other
        for (int m = 0; m < M; ++m) {
            const Input row{nullptr, x.q + static_cast<std::size_t>(m) * w.K, x.meta + static_cast<std::size_t>(m) * (w.K / 32)};
            const cudaError_t e = launch_single<1>(card, books, cfg, w, row, y + static_cast<std::size_t>(m) * w.N, s, pdl, early);
            if (e != cudaSuccess) return e;
        }
        return cudaSuccess;
    }
    if (cfg.best_singles) {
        if (w.type == nc::kIQ2_XXS) return launch_iqd<iqd::Format::kIQ2_XXS>(card, books, w, x, y, s, pdl, early);
        if (w.type == nc::kIQ2_XS) return launch_iqd<iqd::Format::kIQ2_XS>(card, books, w, x, y, s, pdl, early);
        if (w.type == nc::kIQ2_S) return launch_iqd<iqd::Format::kIQ2_S>(card, books, w, x, y, s, pdl, early);
        if (w.type == nc::kIQ3_XXS) return launch_iqd<iqd::Format::kIQ3_XXS>(card, books, w, x, y, s, pdl, early);
        if (w.type == nc::kIQ3_S) return launch_iqd<iqd::Format::kIQ3_S>(card, books, w, x, y, s, pdl, early);
        if (w.type == nc::kIQ1_S) return launch_iqd<iqd::Format::kIQ1_S>(card, books, w, x, y, s, pdl, early);
        if (w.type == nc::kIQ1_M) return launch_iqd<iqd::Format::kIQ1_M>(card, books, w, x, y, s, pdl, early);
    }
    iqd::Format f;
    if (!iqd_format(w.type, &f)) return cudaErrorNotSupported;
    return launch_joint<1>("alone/joint", card, {part_of(books, w, x, y)}, s, pdl, early);
}

// ============================================================================
// Routed experts, M = 1. Everything about their kernels is in this section, so that others can take their place.
// ============================================================================
template <class Act>
inline GroupedGemv<Act> expert_list(const nc::Experts& w, const std::int32_t* ids, int tokens, Act x, const float* gate, float* y, bool down) {
    GroupedGemv<Act> g{};
    g.experts = {w.ptr, ids, nc::kTopK * tokens};
    g.x = x;
    g.gate = down ? gate : nullptr;
    g.y = y;
    g.M = 1;  // also for several tokens, see xl_sm120.cuh
    g.N = w.N;
    g.K = w.K;
    g.shared_x = !down;
    g.sum = down;
    return g;
}
template <iqd::Format F>
inline cudaError_t launch_xl(const Card& card, const Books& b, const GroupedGemv<ActQ16>& g, int tokens, void* work, cudaStream_t s, bool pdl, bool early) {
    xl::Config c = xl::default_config<ActQ16>(card, F, g.N, g.K, g.experts.count, g.sum, tokens);
    settle(card, tokens, g.sum ? "experts_down/xl" : "experts_up/xl", gguf_of(F), g.N, g.K, &c);
    c.work = work;
    c.early_trigger = early;
    return xl::launch_as<F>(g, iqd_book(b, F), c, s, pdl);
}
// work: only for down, whose results are summed with the gates.
inline cudaError_t launch_experts(const Card& card, const Books& b, const nc::Experts& w, const std::int32_t* ids, int tokens, ActQ16 x, const float* gate, float* y, void* work, cudaStream_t s, bool pdl, bool early) {
    const auto g = expert_list(w, ids, tokens, x, gate, y, work != nullptr);
    if (w.type == nc::kIQ1_S) return launch_xl<iqd::Format::kIQ1_S>(card, b, g, tokens, work, s, pdl, early);
    if (w.type == nc::kIQ1_M) return launch_xl<iqd::Format::kIQ1_M>(card, b, g, tokens, work, s, pdl, early);
    if (w.type == nc::kIQ2_XXS) return launch_xl<iqd::Format::kIQ2_XXS>(card, b, g, tokens, work, s, pdl, early);
    if (w.type == nc::kIQ2_XS) return launch_xl<iqd::Format::kIQ2_XS>(card, b, g, tokens, work, s, pdl, early);
    if (w.type == nc::kIQ2_S) return launch_xl<iqd::Format::kIQ2_S>(card, b, g, tokens, work, s, pdl, early);
    if (w.type == nc::kIQ3_XXS) return launch_xl<iqd::Format::kIQ3_XXS>(card, b, g, tokens, work, s, pdl, early);
    return cudaErrorNotSupported;  // IQ3_S does not occur in the experts of the IQ2_XXS build
}
// ============================================================================
// The decoder
// ============================================================================
// kRows: format of the rows of the attention cache. FP16: 1024 bytes per token and sparse block, FP8: 520; the index keys need 256 (FP16) or 132 (E4M3) more.
// kKeys: format of the index keys. FP16 picks the rows of an FP32 reference up to near ties; with E4M3 9 to 20 of 2048 rows differed behind 3000 tokens (real weights).
template <selected::Format kRows, search::KeyFormat kKeys = search::KeyFormat::FP16>
struct DecoderOf {
    using Model = sparse::NemoChonk<kRows, kKeys>;
    static constexpr int kRowBytes = 256 * Model::Shape::BYTES;

    Card card;
    const nc::Weights* weights = nullptr;
    Books books{};
    Config cfg;
    std::uint64_t* ring = nullptr;  // device address of the host's ring for the tokens, or null. The host has to zero the ring in front of every text; reset() does not touch it
    unsigned ring_mask = 0;
    const std::uint32_t* fault = nullptr;  // optional, device memory: not 0 when a step ends = the step does not count, see loop::Loop::fault
    Buffers b{};
    float key_norm[nc::kSparseBlocks] = {};  // prepare()
    mutable int failed_kind = -1, failed_block = -1;  // where launch_step() met its first error

    template <int M> std::size_t sparse_bytes_of() const { return sparse::work_bytes<Model, M>(cap(), card); }
    std::size_t sparse_bytes(int i) const { return i == 0 ? sparse_bytes_of<1>() : i == 1 ? sparse_bytes_of<2>() : i == 2 ? sparse_bytes_of<3>() : sparse_bytes_of<4>(); }
    static std::size_t sum_bytes(int i) { return xl::work_bytes(nc::kLatent, kRowCounts[i] * nc::kTopK, kRowCounts[i]); }
    // Where the buffers are, and everything that decided a size when bind() laid them out. Behind bind() all sizes and addresses follow from this copy: raising cfg.max_pos does not make the memory larger.
    struct Layout {
        const void* memory = nullptr;
        int max_pos = -1;  // -1: bind() was not called
        bool operator==(const Layout& o) const { return memory == o.memory && max_pos == o.max_pos; }
    };
    Layout bound;
    // What a captured step keeps, whatever changes here later
    struct Kept {
        Layout buffers;
        const nc::Weights* weights = nullptr;
        const std::uint64_t* ring = nullptr;
        const std::uint32_t* fault = nullptr;
        unsigned ring_mask = 0;
        bool operator==(const Kept& o) const { return buffers == o.buffers && weights == o.weights && ring == o.ring && fault == o.fault && ring_mask == o.ring_mask; }
    };
    Kept now() const { return {bound, weights, ring, fault, ring_mask}; }
    // The smallest pipeline of the steps that were captured, as a number, and what they keep; -1: none yet. After destroying ALL graphs, set `captured` to -1.
    mutable int captured = -1;
    mutable Kept captured_with;
    const nc::Weights* prepared = nullptr;  // whose numbers prepare() has read
    bool started = false;  // reset() was called behind the last bind() and prepare()
    int text_needs = 0;  // the pipeline that the parameters of the last reset() need, as a number. launch_step() refuses a smaller Config::pipeline: the step would ignore top-k, top-p or min-p
    // reset() and launch_step() ask this first and return cudaErrorInvalidValue before they launch or write anything if
    //   bind() was not called, or cfg.max_pos is not the one that it saw. For another length: destroy the graphs, captured = -1, bytes(), new memory, bind(), capture again;
    //   prepare() was not called for these weights behind the last bind();
    //   there are graphs that keep other buffers, weights, or another ring or fault word than the decoder has now: they would go on with the old ones, in memory that may be freed.
    // Not seen: other Books, and other addresses inside the same Weights. Whoever changes those captures again.
    bool ready() const { return bound.memory != nullptr && bound.max_pos >= 0 && cfg.max_pos == bound.max_pos && weights != nullptr && prepared == weights && (captured < 0 || captured_with == now()); }
    int cap() const { return ((bound.max_pos >= 0 ? bound.max_pos : cfg.max_pos) + 2 * kMaxRows + 255) / 256 * 256; }

    // Lays the buffers out from `memory` on and returns the size. Everything starts at a multiple of 256 bytes. prepare() has to follow.
    std::size_t bind(void* memory) {
        bound = {memory, cfg.max_pos};
        prepared = nullptr, started = false;
        const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(memory);
        std::uintptr_t at = first;
        const auto take = [&at](auto** p, std::size_t count) {
            *p = reinterpret_cast<std::remove_reference_t<decltype(*p)>>(at);
            at += (count * sizeof(**p) + 255) / 256 * 256;
        };
        const auto take_bytes = [&at](void** p, std::size_t bytes) {
            *p = reinterpret_cast<void*>(at);
            at += (bytes + 255) / 256 * 256;
        };
        const auto take_act = [&take](std::int16_t** q, Q81Meta** m, std::size_t count) {
            take(q, count);
            take(m, count / 32);
        };
        constexpr std::size_t R = kMaxRows, S = R * nc::kTopK;
        const std::size_t rows = static_cast<std::size_t>(cap());
        take(&b.state, 1);
        take(&b.tokens, rows + 16);
        take(&b.params, 1);
        take(&b.work, 1);
        take(&b.H, R * kWide);
        take(&b.x, R * kDim);
        take_act(&b.xq, &b.xm, R * kDim);
        take(&b.yq, R * kHeadsDim);
        take(&b.yk, R * nc::kKeyRows);
        take(&b.yv, R * nc::kValueRows);
        take(&b.yz, R * nc::kGateRows);
        take(&b.mid, R * kHeadsDim);
        take_act(&b.mq, &b.mm, R * kHeadsDim);
        take(&b.y_attn, R * kDim);
        take(&b.kvi, R * ops::kProjected);
        take(&b.index_x, R * kDim);
        take(&b.index_q, R * 4 * ops::kIndexDim);
        take(&b.index_w, R * 4);
        for (int i = 0; i < kRowKinds; ++i) take_bytes(&b.sparse_work[i], sparse_bytes(i));
        take(&b.fx, R * kDim);
        take_act(&b.fq, &b.fm, R * kDim);
        take(&b.hidden, R * nc::kDenseDim);
        take_act(&b.hq, &b.hm, R * nc::kDenseDim);
        take(&b.y_ffn, R * kDim);
        take(&b.rx, R * kDim);
        take_act(&b.rq, &b.rm, R * kDim);
        take(&b.router, R * nc::kExperts);
        take(&b.gates, S);
        take(&b.ids, S);
        take(&b.latent, R * nc::kLatent);
        take_act(&b.lq, &b.lm, R * nc::kLatent);
        take(&b.up, S * nc::kExpertDim);
        take_act(&b.aq, &b.am, S * nc::kExpertDim);
        take(&b.routed, R * nc::kLatent);
        for (int i = 0; i < kRowKinds; ++i) for (void*& p : b.sums[i]) take_bytes(&p, sum_bytes(i));
        for (void*& p : b.joint_sums) take_bytes(&p, joint::work_bytes(nc::kLatent, nc::kTopK * kMaxRows));
        take_act(&b.nq, &b.nm, R * nc::kLatent);
        take(&b.y_routed, R * kDim);
        take(&b.logits, R * nc::kVocab);
        for (Buffers::Cache& c : b.cache) {
            take_bytes(&c.k, rows * kRowBytes);
            take_bytes(&c.v, rows * kRowBytes);
            take(&c.ks, kRows == selected::Format::FP8 ? rows : 1);
            take(&c.vs, kRows == selected::Format::FP8 ? rows : 1);
            take_bytes(&c.keys, rows * ops::kIndexDim * (kKeys == search::KeyFormat::FP16 ? 2 : 1));
            take(&c.key_scale, rows);
        }
        for (la::State& l : b.linear) at += (la::layout_state<la::Gdp>(&l, reinterpret_cast<void*>(at), 16, 32) + 255) / 256 * 256;
        return static_cast<std::size_t>(at - first);
    }
    static std::size_t bytes(const Card& card, const Config& c) {
        DecoderOf d;
        d.card = card;
        d.cfg = c;
        return d.bind(nullptr);
    }

    // Does every matrix have a type that its launch can read? Most inputs exist as FP32 and as 16-bit activations. But the mixer's result, the shared expert's activation and the routed sum are only
    // written in 16 bits, so a BF16 or F32 matrix behind them would read numbers that nobody has written, or those in front of the activation; and the query of the index is only there in FP32.
    bool formats_fit() const {
        const auto fits = [](const nc::Matrix& m, bool f32, bool q16) {
            iqd::Format f;
            return m.type == nc::kBF16 || m.type == nc::kF32 ? f32 : q16 && (m.type == nc::kQ8_0 || iqd_format(m.type, &f));
        };
        iqd::Format f;
        bool good = fits(weights->output, true, true);
        for (const nc::Block& B : weights->block) {
            good = good && fits(B.q, true, true) && fits(B.output, false, true);
            if (B.linear) good = good && fits(B.k, true, true) && fits(B.v, true, true) && fits(B.gate, true, true) && B.beta_alpha.type == nc::kBF16;
            else good = good && fits(B.kv_index, true, true) && fits(B.index_weight, true, true) && fits(B.index_q, true, false);
            if (B.ffn != nc::FeedForward::kNone) good = good && fits(B.up, true, true) && fits(B.down, false, true);
            if (B.ffn == nc::FeedForward::kExperts) good = good && fits(B.router, true, true) && fits(B.latent_down, true, true) && fits(B.latent_up, false, true) && iqd_format(B.experts_up.type, &f) && iqd_format(B.experts_down.type, &f);
        }
        return good;
    }

    // What a kernel may read before the chain has written it. The attention caches are not among it: no row counts before it is written.
    cudaError_t clear(cudaStream_t s) const {
        cudaError_t e = cudaMemsetAsync(b.work, 0, sizeof(loop::Work), s);
        const auto zero = [&](void* p, std::size_t bytes) {
            if (e == cudaSuccess) e = cudaMemsetAsync(p, 0, bytes, s);
        };
        for (int i = 0; i < kRowKinds; ++i) zero(b.sparse_work[i], sparse_bytes(i));
        for (int i = 0; i < kRowKinds; ++i) for (void* p : b.sums[i]) zero(p, sum_bytes(i));
        for (void* p : b.joint_sums) zero(p, joint::work_bytes(nc::kLatent, nc::kTopK * kMaxRows));
        for (const la::State& l : b.linear) zero(l.s, la::state_bytes<la::Gdp>(16, 32));
        // The state update with M = 3 also computes a fourth row. Whatever stands there must not matter (test_bench.cu, part 3, puts NaN there); defined numbers are a second line of defence
        const auto spare = [&zero](auto* p, std::size_t row) { zero(p + row, (kMaxRows - 1) * row * sizeof(*p)); };
        spare(b.x, kDim), spare(b.xq, kDim), spare(b.xm, kDim / 32), spare(b.yq, kHeadsDim), spare(b.yk, nc::kKeyRows), spare(b.yv, nc::kValueRows), spare(b.yz, nc::kGateRows);
        return e;
    }

    // Numbers that follow from the weights, and a state that says "finished", so that a graph that is launched before the first reset() gives no token. Synchronous. A text in work ends.
    // cudaErrorNotSupported if a matrix has a type that its launch cannot read, see formats_fit(); cudaErrorInvalidValue without weights or bind().
    cudaError_t prepare(cudaStream_t s) {
        prepared = nullptr, started = false;
        if (weights == nullptr || b.state == nullptr) return cudaErrorInvalidValue;
        if (!formats_fit()) return cudaErrorNotSupported;
        loop::StepState finished{};
        finished.done = 3;
        for (std::int32_t& t : finished.window) t = -1;
        const loop::SampleParams greedy = loop::make_params(loop::Options{});
        cudaError_t f = clear(s);
        if (f == cudaSuccess) f = cudaMemcpyAsync(b.params, &greedy, sizeof(greedy), cudaMemcpyHostToDevice, s);
        if (f == cudaSuccess) f = cudaMemcpyAsync(b.state, &finished, sizeof(finished), cudaMemcpyHostToDevice, s);
        if (f == cudaSuccess) f = cudaStreamSynchronize(s);
        if (f != cudaSuccess) return f;
        int sparse = 0;
        for (const nc::Block& B : weights->block) {
            if (B.linear) continue;
            float w[ops::kIndexDim], c[ops::kIndexDim];
            cudaError_t e = cudaMemcpyAsync(w, B.index_k_norm, sizeof(w), cudaMemcpyDeviceToHost, s);
            if (e == cudaSuccess) e = cudaMemcpyAsync(c, B.index_k_bias, sizeof(c), cudaMemcpyDeviceToHost, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) return e;
            key_norm[sparse++] = search::norm_bound(w, c);
        }
        prepared = weights;
        return cudaSuccess;
    }

    // The cache of sparse block i (0 .. 7), as sparse_step_sm120.cuh takes it.
    sparse::Layer sparse_layer(const nc::Block& B, int i) const {
        const Buffers::Cache& c = b.cache[i];
        sparse::Layer y{};
        y.ik_norm = B.index_k_norm, y.ik_bias = B.index_k_bias;
        y.k = c.k, y.v = c.v;
        if (kRows == selected::Format::FP8) y.ks = c.ks, y.vs = c.vs;
        y.keys = c.keys, y.key_scale = c.key_scale, y.key_norm = key_norm[i];
        y.cap = cap();
        return y;
    }

    // A new text that starts with one token. Synchronous. Sets everything that a kernel may read before the chain has written it; the attention caches are not
    // among it: no row counts before it is written. Tests fill the memory with NaN in front of this call.
    // cudaErrorInvalidValue, and nothing is changed, if the tail would ignore a parameter without a message:
    //   top-k, top-p or min-p that need more than Config::pipeline. Set cfg.pipeline = loop::pipeline_for(params, nc::kVocab) before the steps are captured;
    //   the same if steps were captured with a smaller pipeline than cfg.pipeline says now, see `captured`;
    //   a repetition penalty (this step keeps no Loop::last_pos) and Accept::kRatio (it gets no probabilities of the drafts), with every pipeline.
    // The same for a first token outside the vocabulary, and for everything that ready() names.
    // The text ends at Config::max_pos at the latest, whatever the parameters say: the caches and Loop::tokens end there. Whoever writes Buffers::params without reset() has to see to all this.
    cudaError_t reset(loop::SampleParams params, std::int32_t token, cudaStream_t s) {
        if (!ready() || token < 0 || token >= nc::kVocab) return cudaErrorInvalidValue;
        const int needs = static_cast<int>(loop::pipeline_for(params, nc::kVocab));
        if (needs > static_cast<int>(cfg.pipeline) || (captured >= 0 && needs > captured)) return cudaErrorInvalidValue;
        if (params.penalty != 1.0f || params.accept != loop::Accept::kSame) return cudaErrorInvalidValue;
        if (params.max_pos > bound.max_pos) params.max_pos = bound.max_pos;
        text_needs = needs;
        started = false;
        cudaError_t e = clear(s);
        loop::StepState st{};
        st.advance = 1;
        for (std::int32_t& t : st.window) t = -1;
        st.window[loop::kPast] = token;
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.state, &st, sizeof(st), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.params, &params, sizeof(params), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.tokens, &token, 4, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = loop::launch_embed(embed(), b.state, 1, s, false);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        started = e == cudaSuccess;
        return e;
    }

    loop::Embed embed() const { return {loop::EmbedFormat::BF16, weights->embedding.data, b.H, kDim, nc::kStreams}; }

    struct NoHook {
        void operator()(Part, int) const {}
    };
    // cudaErrorInvalidValue, and nothing is launched, if ready() says no, or if Config::pipeline is smaller than the present text needs. For steps with a smaller pipeline, call reset() first.
    // The same for a step that runs before the first reset(). Capturing it is allowed.
    // One step. linked: the first kernel may start while the last one of the step before is still running. pdl = false: no link anywhere, for tests.
    // hook(part, block) is called behind the launches of every part, also while a graph is captured; hook(kind, block), if it exists, behind every launch.
    template <int M, class Hook = NoHook>
    cudaError_t launch_step(cudaStream_t s, bool linked, bool pdl = true, const Hook& hook = {}) const {
        static_assert(M >= 1 && M <= kMaxRows, "1 to 4 rows");
        failed_kind = failed_block = -1;
        if (!ready() || static_cast<int>(cfg.pipeline) < text_needs) return cudaErrorInvalidValue;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(s, &status) == cudaSuccess && status == cudaStreamCaptureStatusActive;
        if (!started && !capturing) return cudaErrorInvalidValue;  // steps may be captured before the first reset(), but not run
        const nc::Weights& w = *weights;
        std::uint32_t stages = M == 1 ? cfg.stages : cfg.stages & (kStageSmall | kStageStreams | (cfg.row_stages == ~0u ? default_row_stages(card, M) : cfg.row_stages));
        if (cfg.stages == default_stages(card) && cfg.row_stages == ~0u) {
            const auto has = [stages](std::uint32_t bit) { return (stages & bit) != 0; };
            StageChoice c{has(kStageInput), has(kStageOutput), has(kStageMiddle), has(kStageDown), has(kStageSmall), has(kStageStreams)};
            settle(card, M, "step/stages", 0, 0, 0, &c);
            const auto bit = [](bool on, Stage x) { return on ? static_cast<std::uint32_t>(x) : 0u; };
            stages = bit(c.stage_input, kStageInput) | bit(c.stage_output, kStageOutput) | bit(c.stage_middle, kStageMiddle) | bit(c.stage_down, kStageDown) | bit(c.stage_small, kStageSmall) | bit(c.stage_streams, kStageStreams);
        }
        cudaError_t e = cudaSuccess;
        int block = 0;
        failed_kind = failed_block = -1;
        const auto run = [&e, &block, &hook, this](Kind k, const auto& launch_it) {
            if (e != cudaSuccess || (cfg.skip >> k & 1u) != 0) return;
            e = launch_it();
            if (e != cudaSuccess) failed_kind = k, failed_block = block;
            else if constexpr (std::is_invocable<const Hook&, Kind, int>::value) hook(k, block);
        };
        std::uint32_t early_kinds = cfg.early;
        if (cfg.early == default_early(card)) {
            TriggerChoice c{cfg.early != 0};
            settle(card, M, "step/triggers", 0, 0, 0, &c);
            early_kinds = c.early ? kMeasuredEarly : 0u;
        }
        const auto early = [early_kinds, pdl](Kind k) { return pdl && (early_kinds & kEarlyKinds & 1u << k) != 0; };
        const auto trigger = [&early](Kind k) { return early(k) ? glue::Trigger::kEarly : glue::Trigger::kAfterWait; };
        const auto matrix = [&](Kind k, const nc::Matrix& m, const Input& x, float* y) { run(k, [&] { return launch_single<M>(card, books, RowsConfig{cfg.best_singles, cfg.rows_together}, m, x, y, s, pdl, early(k)); }); };
        const auto activation = [&](const float* x, std::int16_t* q, Q81Meta* meta, const std::int32_t* ids, int rows, int width) {
            run(kActivation, [&] { return ops::launch_activation(x, glue::Out<std::int16_t>{nullptr, q, meta}, ids, rows, 1, width, s, pdl, early(kActivation)); });
        };
        streams::NemoWrite pending{};  // the result that the next read of the streams adds
        const auto queue = [&pending](const nc::Write& f, const float* y, const float* y2) {
            pending.y = y;
            pending.y2 = y2;
            for (int i = 0; i < nc::kStreams; ++i) pending.mix[i] = f.mix[i], pending.write[i] = f.write[i];
        };
        const auto spec = [](const float* gamma, const float (&read)[nc::kStreams]) { return streams::NemoReadSpec{gamma, {read[0], read[1], read[2]}}; };
        const glue::Out<std::int16_t> none{nullptr, nullptr, nullptr};
        const Input x{b.x, b.xq, b.xm}, mid{b.mid, b.mq, b.mm}, fx{b.fx, b.fq, b.fm}, rx{b.rx, b.rq, b.rm}, hidden{b.hidden, b.hq, b.hm}, routed{nullptr, b.nq, b.nm};

        if (M > 1) run(kTail, [&] { return loop::launch_embed(embed(), b.state, M, s, linked && pdl); });  // the drafts; the tail of the step before only knows row 0
        int linear = 0, sparse = 0;
        for (int l = 0; l < nc::kBlocks; ++l) {
            const nc::Block& B = w.block[l];
            block = l;
            const bool moe = B.ffn == nc::FeedForward::kExperts;
            const bool joint_input = moe && (stages & kStageInput) != 0, joint_output = moe && (stages & kStageOutput) != 0, joint_middle = moe && (stages & kStageMiddle) != 0, joint_down = moe && (stages & kStageDown) != 0, joint_small = moe && (stages & kStageSmall) != 0;
            const bool beside = moe && (stages & kStageStreams) != 0;
            // ---- write of the block before; reads for the attention and for the routed experts
            streams::NemoStep first{b.H, pending, {spec(B.attn_norm, B.attn_read), moe ? spec(B.moe_norm, B.moe_read) : streams::NemoReadSpec{}}, kDim, nc::kNormEps};
            run(kStreams, [&] { return streams::launch_nemo_step<std::int16_t>(first, {b.x, b.xq, b.xm}, moe ? glue::Out<std::int16_t>{b.rx, b.rq, b.rm} : none, M, s, l == 0 && M == 1 ? linked && pdl : pdl, trigger(kStreams)); });
            hook(Part::kBlockRead, l);
            // ---- products of both inputs
            const Input ix{b.index_x, nullptr, nullptr};
            if (!B.linear) run(kIndexNorm, [&] { return ops::launch_index_norm(b.x, B.index_q_norm, B.index_q_bias, b.index_x, M, kDim, nc::kIndexEps, s, pdl, early(kIndexNorm)); });
            if (joint_input && B.linear) {
                run(kInput, [&] {
                    return launch_joint<M>("input_linear/joint", card, {part_of(books, B.q, x, b.yq), part_of(books, B.k, x, b.yk), part_of(books, B.v, x, b.yv), part_of(books, B.gate, x, b.yz),
                                                                    part_of(books, B.router, rx, b.router), part_of(books, B.latent_down, rx, b.latent)}, s, pdl, early(kInput), cfg.input_joint);
                });
            } else if (joint_input) {
                run(kInput, [&] {
                    return launch_joint<M>("input_sparse/joint", card, {part_of(books, B.q, x, b.yq), part_of(books, B.kv_index, x, b.kvi), part_of(books, B.index_weight, x, b.index_w), part_of(books, B.index_q, ix, b.index_q),
                                                                    part_of(books, B.router, rx, b.router), part_of(books, B.latent_down, rx, b.latent)}, s, pdl, early(kInput));
                });
            } else if (B.linear && (stages & kStageInput) != 0) {
                run(kInput, [&] {
                    return launch_joint<M>("input_linear_dense/joint", card, {part_of(books, B.q, x, b.yq), part_of(books, B.k, x, b.yk), part_of(books, B.v, x, b.yv), part_of(books, B.gate, x, b.yz)}, s, pdl, early(kInput), cfg.input_joint);
                });
            } else if (B.linear) {
                matrix(kInput, B.q, x, b.yq);
                matrix(kInput, B.k, x, b.yk);
                matrix(kInput, B.v, x, b.yv);
                matrix(kInput, B.gate, x, b.yz);
            } else {
                matrix(kInput, B.q, x, b.yq);
                matrix(kInput, B.kv_index, x, b.kvi);
                matrix(kInput, B.index_weight, x, b.index_w);
                matrix(kInput, B.index_q, ix, b.index_q);
            }
            if (moe && !joint_input) {
                matrix(kRouter, B.router, rx, b.router);
                matrix(kLatent, B.latent_down, rx, b.latent);
            }
            // ---- mixer; choice of the experts
            if (B.linear) {
                const std::uint16_t* gates = reinterpret_cast<const std::uint16_t*>(B.beta_alpha.data);
                la::Weights lw{};
                lw.conv = B.conv, lw.a = B.a, lw.dt = B.dt, lw.norm = B.ssm_norm;
                lw.w_beta = gates, lw.w_alpha = gates + static_cast<std::size_t>(72) * kDim;
                lw.K = kDim, lw.q_scale = 0.08838834764831845f, lw.l2_eps = nc::kUnitEps, lw.norm_eps = nc::kNormEps;
                const la::Output to{cfg.keep_f32 ? b.mid : nullptr, b.mq, b.mm};
                const la::Input li{{b.yq, nc::kQueryRows}, {b.yk, nc::kKeyRows}, {b.yv, nc::kValueRows}, {b.yz, nc::kGateRows}, {b.x, kDim}, {}, {}, &b.state->pos};
                la::Config state = la::default_config<la::Gdp>(card, M);
                settle(card, M, "state/state", 0, 0, 0, &state);
                run(kState, [&] { return la::decode<la::Gdp, M>(lw, b.linear[linear], li, to, state, s, pdl); });
                ++linear;
            }
            if (moe) {
                const glue::Router r{b.router, B.router_bias, b.ids, b.gates, nullptr, M, nc::kExperts, nc::kTopK, nc::kTopK * M, nc::kRoutedScale, glue::RouterKind::kSigmoidBiasNorm};
                if (joint_small) run(kPick, [&] { return ops::launch_pick_quantise(r, b.latent, b.lq, b.lm, nc::kLatent, s, pdl, early(kPick)); });
                else run(kPick, [&] { return glue::launch_router_topk(r, glue::SlotForm::kPairs, s, pdl, trigger(kPick)); });
                if (!joint_small) run(kQuantise, [&] {
                    act::QuantConfig q;
                    q.early_trigger = early(kQuantise);
                    return act::launch_quantize(b.latent, b.lq, b.lm, M, nc::kLatent, s, pdl, q);
                });
            }
            if (!B.linear) {
                sparse::Input si{b.yq, b.kvi, b.kvi + ops::kRow, b.index_q, b.kvi + 2 * ops::kRow, b.index_w};
                si.stride = ops::kProjected, si.iq_stride = 4 * ops::kIndexDim;
                run(kSparseStep, [&] {
                    const sparse::Layer layer = sparse_layer(B, sparse);
                    sparse::Work work = sparse::make_work<Model, M>(b.sparse_work[place_of(M)], cap(), card);
                    work.fetch_rows = cfg.fetch_rows;
                    settle(card, M, "sparse/search", 0, 0, 0, &work.search);
                    settle(card, M, "sparse/selected", 0, 0, 0, &work.attention);
                    float* f32 = cfg.keep_f32 ? b.mid : nullptr;
                    if (cfg.given_rows == nullptr || M > 1) return sparse::launch_step<Model, M>(layer, si, &b.state->pos, work, sparse::Result{f32, nullptr, b.mq, b.mm}, s, pdl);
                    using Shape = typename Model::Shape;
                    cudaError_t r = sparse::launch_write<Model, M>(layer, si, &b.state->pos, work, s, pdl);
                    if (r == cudaSuccess) r = selected::prepare_query<Shape>(b.yq, work.query, M, s, pdl);
                    selected::Config attention = work.attention;
                    attention.q_ready = false;  // without a launch in between the query may still be on its way
                    const std::uint32_t* list = cfg.given_rows + static_cast<std::size_t>(sparse) * static_cast<std::size_t>(work.stride);
                    selected::Output o{f32};
                    o.q16 = b.mq, o.meta = b.mm;
                    return r != cudaSuccess ? r : selected::launch<Shape>({layer.k, layer.v, layer.ks, layer.vs, static_cast<std::size_t>(cap()), 0}, {list, work.stride, sparse::list_entries<Model>(), &b.state->pos}, M,
                                                                          work.query, Model::SCALE, attention, work.ws, o, s);
                });
                ++sparse;
            }
            const ActQ16 latent{b.lq, b.lm};
            if (joint_output) {
                run(kOutput, [&] {
                    iqd::Format f;
                    if (!iqd_format(B.experts_up.type, &f)) return cudaErrorNotSupported;
                    return launch_joint<M>("output_and_up/joint", card, {part_of(books, B.output, mid, b.y_attn), joint::list_part<ActQ16>(f, B.experts_up.ptr, b.ids, nc::kTopK * M, latent, true, nullptr, nullptr, b.up, B.experts_up.N,
                                                                                                                                 B.experts_up.K, iqd_book(books, f), M)}, s, pdl, early(kOutput));
                });
            } else {
                if (moe) run(kExpertsUp, [&] { return launch_experts(card, books, B.experts_up, b.ids, M, latent, nullptr, b.up, nullptr, s, pdl, early(kExpertsUp)); });
                matrix(kOutput, B.output, mid, b.y_attn);
            }
            if (moe && !beside) activation(b.up, b.aq, b.am, b.ids, nc::kTopK * M, nc::kExpertDim);
            queue(B.attn_write, b.y_attn, nullptr);
            hook(Part::kAttention, l);
            if (B.ffn == nc::FeedForward::kNone) continue;
            // ---- write of the attention, read for the dense part or the shared expert; the routed experts go on beside it
            const streams::NemoStep second{b.H, pending, {spec(B.ffn_norm, B.ffn_read), {}}, kDim, nc::kNormEps};
            if (beside) run(kStreams, [&] { return ops::launch_streams_activation(second, {b.fx, b.fq, b.fm}, b.up, {nullptr, b.aq, b.am}, nc::kTopK * M, nc::kExpertDim, M, s, pdl); });
            else run(kStreams, [&] { return streams::launch_nemo_step<std::int16_t>(second, {b.fx, b.fq, b.fm}, none, M, s, pdl, trigger(kStreams)); });
            hook(Part::kFfnRead, l);
            if (joint_middle) {
                run(kExpertsDown, [&] {
                    iqd::Format f;
                    if (!iqd_format(B.experts_down.type, &f)) return cudaErrorNotSupported;
                    return launch_joint<M>("up_and_down/joint", card, {part_of(books, B.up, fx, b.hidden), joint::list_part<ActQ16>(f, B.experts_down.ptr, b.ids, nc::kTopK * M, ActQ16{b.aq, b.am}, false, b.gates, joint::Workspace{b.joint_sums[l & 1], joint::work_bytes(nc::kLatent, nc::kTopK * kMaxRows)},
                                                                                                                             b.routed, B.experts_down.N, B.experts_down.K, iqd_book(books, f), M)}, s, pdl, early(kExpertsDown));
                });
            } else if (moe) run(kExpertsDown, [&] { return launch_experts(card, books, B.experts_down, b.ids, M, ActQ16{b.aq, b.am}, b.gates, b.routed, b.sums[place_of(M)][l & 1], s, pdl, early(kExpertsDown)); });
            if (!joint_middle) matrix(kFfnUp, B.up, fx, b.hidden);
            if (joint_small) run(kActivation, [&] { return ops::launch_norm_activation(b.routed, B.routed_norm, {nullptr, b.nq, b.nm}, nc::kLatent, nc::kNormEps, b.hidden, {nullptr, b.hq, b.hm}, nc::kExpertDim, M, s, pdl, early(kActivation)); });
            else if (moe) run(kRoutedNorm, [&] { return glue::launch_rmsnorm<std::int16_t>(b.routed, B.routed_norm, {nullptr, b.nq, b.nm}, M, nc::kLatent, nc::kNormEps, s, pdl, trigger(kRoutedNorm)); });
            if (!joint_small) activation(b.hidden, b.hq, b.hm, nullptr, M, moe ? nc::kExpertDim : nc::kDenseDim);
            if (joint_down) {
                run(kFfnDown, [&] { return launch_joint<M>("down/joint", card, {part_of(books, B.down, hidden, b.y_ffn), part_of(books, B.latent_up, routed, b.y_routed)}, s, pdl, early(kFfnDown)); });
            } else {
                if (moe) matrix(kLatent, B.latent_up, routed, b.y_routed);
                matrix(kFfnDown, B.down, hidden, b.y_ffn);
            }
            queue(B.ffn_write, b.y_ffn, moe ? b.y_routed : nullptr);
            hook(Part::kFfn, l);
        }
        // ---- output
        block = nc::kBlocks;
        const streams::NemoStep last{b.H, pending, {spec(w.out_norm, w.head_read), {}}, kDim, nc::kNormEps};
        run(kStreams, [&] { return streams::launch_nemo_step<std::int16_t>(last, {b.x, b.xq, b.xm}, none, M, s, pdl, trigger(kStreams)); });
        hook(Part::kLastRead, nc::kBlocks);
        matrix(kLogits, w.output, x, b.logits);
        hook(Part::kLogits, nc::kBlocks);
        loop::Loop t{};
        t.logits = b.logits;
        t.M = M;
        t.V = nc::kVocab;
        t.params = b.params;
        t.state = b.state;
        t.tokens = b.tokens;
        t.work = b.work;
        t.embed = embed();
        t.ring = reinterpret_cast<loop::u64*>(ring);
        t.ring_mask = ring_mask;
        t.fault = fault;
        loop::Config tail = loop::default_config(card, nc::kVocab, M);
        settle(card, M, "tail/loop", 0, nc::kVocab, 0, &tail);
        run(kTail, [&] { return loop::launch_tail(t, cfg.pipeline, tail, s, pdl); });
        if (e == cudaSuccess && capturing) {
            const int with = static_cast<int>(cfg.pipeline);
            captured = captured < 0 || with < captured ? with : captured;
            captured_with = now();
        }
        hook(Part::kTail, nc::kBlocks);
        return e;
    }
};
using Decoder = DecoderOf<selected::Format::FP16>;

}  // namespace strata::cuda::sm120_v3::nemochonk_decoder
