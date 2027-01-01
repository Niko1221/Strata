#pragma once
// decoder_hy41_sm120.cuh — one decode step of Hy4.1-Flash on NVIDIA Blackwell, from the token to the next token, as one chain of launches that can be captured
// into a CUDA graph and replayed without the CPU. To an engine it looks like decoder_nemochonk_sm120.cuh.
//
// USAGE
//   Decoder d;  d.card = card;  d.weights = &weights;  d.books = books;  d.cfg = {...};
//   d.engram.table = device address of the engram table;  d.engram.rows = its rows;         // or d.engram.server, see EngramSource
//   d.bind(memory);                                   // memory: Decoder::bytes(card, cfg) bytes of device memory
//   d.prepare(stream);                                // once: numbers that follow from the weights
//   d.reset(params, first_token, stream);             // a new text
//   d.launch_step<1>(stream, linked);                 // capture this, once or several times per graph
// THE ORDER IS ENFORCED: bind(), prepare(), then reset() and launch_step(), captured or not; the first capture may come before the first reset(). Out of order, or with something
// changed, reset() and launch_step() return cudaErrorInvalidValue, write nothing and launch nothing:
//   max_pos, rows, plain or cache_f32 of d.cfg changed after bind()   bind() again, with memory of the new size, then prepare()
//   bind() again, or another model in d.weights                       prepare() again. A copy of the weights with other expert tables needs nothing
//   a graph exists and memory, layout, model, d.engram or d.ring       a graph keeps those of its capture: destroy all graphs, set d.captured = -1, capture again
//   (also ring_mask) are other ones now                               Set d.engram and d.ring before the first capture; a server that was started again has new addresses
//   a smaller Config::pipeline than the current text needs            reset() first, then launch or capture
//   a step (not a capture) before the first reset() after bind()       reset() first. Launching a graph before it cannot be noticed: there is no text then
// NOT CHECKED: parameters that are written straight into Buffers::params. A step then ignores what its pipeline cannot do, and a max_pos beyond Config::max_pos lets it write past the
// caches. Use reset(). Also not noticed: other weights at the same addresses.
//
// ONE LAYER, M = 1
//   streams (2 launches, streams_mixed_sm120.cuh): writes the result of the part before, reads x
//   q_a, kv_a, gate [, index key, index weights]      one joint launch
//   head: norm of q_a, new cache row                  q_b [, index query]              attention with k_b, v_b, sink and gate              output matrix
//   streams (2 launches)
//   routed_down, shared gate and up, router           one joint launch
//   top-k | quantiser | SwiGLU of the shared expert   one small launch
//   experts gate and up      SwiGLU with the limit 10      experts down, summed with the gates into the first half of `merged`
//   merge: [routed_up | shared_down] * merged         one product instead of two and a sum
// Layer 0 has a dense feed-forward part instead. In front of layers 1, 11, 21 and 31 an engram layer adds to the streams; its lookup runs once per step.
//
// EXPERTS go through a pointer table per layer in device memory, everywhere. An expert may lie on the card or in pinned host memory, and nothing assumes
// that two of them are neighbours.
//
// SAMPLING. Greedy, temperature, top-k, top-p, min-p; drafts by the same-token rule, so they never change the text. Config::pipeline = loop::pipeline_for(params, vocabulary)
// before the step is captured; reset() refuses what it cannot do. A graph keeps the pipeline of its capture. For a larger one, destroy the graphs, set d.captured = -1 and capture
// again; until then reset() refuses parameters that the graphs would ignore. Not supported yet, refused too: repetition penalty, ratio rule for drafts.
//
// STATE. StepState (step_loop_sm120.cuh) says where the text stands; every kernel reads it after its wait. A step can run again at the same position.
//
// PDL. Every kernel waits before it reads or writes anything that changes, and triggers behind that wait. Config::early lets kinds of launches trigger before
// their wait: allowed, because every later kernel waits before it reads anything that the chain writes. The first kernel of a streams step always triggers early.

#include "chain_settle_sm120.hpp"
#include "dense_m_sm120.cuh"
#include "dense_sm120.cuh"
#include "hy41_attention_sm120.cuh"
#include "hy41_ops_sm120.cuh"
#include "hy41_sparse_sm120.cuh"
#include "hy41_weights.hpp"
#include "joint_sm120.cuh"
#include "ngram_fetch_sm120.cuh"
#include "ngram_hy41_sm120.cuh"
#include "plain_attention_sm120.cuh"
#include "step_loop_sm120.cuh"
#include "streams_mixed_sm120.cuh"
#include "xl_sm120.cuh"

namespace strata::cuda::sm120_v3::hy41_decoder {

namespace hy = strata::hy41;
namespace ops = strata::cuda::sm120_v3::hy41_ops;
namespace att = strata::cuda::sm120_v3::hy41;

constexpr int kMaxRows = 4, kDim = hy::kHidden, kWide = hy::kStreams * kDim, kMostHeadsDim = hy::kMostHeads * hy::kHeadDim;

struct Books { iq::Book iq2_xxs, iq3_xxs; };

// Kinds of launches, one bit each in Config::skip and Config::early.
enum Kind : int { kStreams, kInput, kHead, kQuery, kAttention, kOutput, kFfnInput, kPick, kExpertsUp, kActivation, kExpertsDown, kMerge, kDenseUp, kDenseDown, kLookup, kEngramProduct, kFlush, kEngramMix, kLogits, kTail, kEmbed, kQuantise, kKinds };
inline const char* kind_name(int k) {
    static const char* const names[] = {"streams",    "q_a, kv_a, gate", "head",           "q_b",          "attention",    "attention output", "ffn inputs", "top-k and shared act", "experts gate, up", "activation",
                                        "experts down", "merge",         "dense gate, up", "dense down",   "engram lookup", "engram product",   "engram flush", "engram mix",           "output matrix",    "tail",         "embedding", "quantiser"};
    return k >= 0 && k < kKinds ? names[k] : "settings, before any launch";
}
// The others are the checkpoints of the chain.
constexpr std::uint32_t kEarlyKinds = 1u << kStreams | 1u << kInput | 1u << kQuery | 1u << kOutput | 1u << kFfnInput | 1u << kPick | 1u << kExpertsUp | 1u << kActivation | 1u << kExpertsDown | 1u << kMerge | 1u << kDenseUp | 1u << kDenseDown;

// Settings of single launches in place of the defaults, to search them inside the step. Zeros: the default.
struct JointSetting { int rows, warps, per_sm, cost; };         // joint_sm120.cuh: rows, warps, blocks per SM, dense_cost
struct ListSetting { int rows, warps, per_sm; };                // xl_sm120.cuh
struct SingleSetting { int warps, split, fat_rows, lane_rows, ahead; };  // dense_sm120.cuh
struct Tuning {
    JointSetting input{}, query{}, ffn{};
    ListSetting up{}, down{};
    SingleSetting q_b{}, output{}, merge{};  // the first two only for window layers
    int slices = 0;
    bool own_rules = false;  // single matrices: the rules of the dense kernels, without kDenseSettings
    bool own_window = false, own_sparse = false;  // window, sparse instead of the defaults of Task 25j
    att::Config window{};
    att::SparseConfig sparse{};
};

struct Config {
    Tuning tune;
    loop::Pipeline pipeline = loop::Pipeline::kPlain;  // of the tail: greedy and plain temperature. For top-k, top-p and min-p what loop::pipeline_for() says
    std::uint32_t early = 0;   // bit k: launches of Kind k trigger before their wait; only kinds in kEarlyKinds
    std::uint32_t skip = 0;    // bit k: leave the launches of Kind k out. Only to measure what they cost; the results are then meaningless
    std::uint64_t layers = ~0ull;  // bit l: run layer l. Only to measure, like skip
    int max_pos = 2040;        // tokens of a text
    att::RowFormat rows = att::RowFormat::kFineRotary;  // cache rows: 1280 bytes, or 1152 with a larger error (hy41_attention_sm120.cuh). Takes effect in bind()
    bool joint = true;         // matrices with the same x in one launch (M = 1 to 3)
    bool plain = false;        // tests: the plain attention instead of the kernels of Task 25j. Sparse layers then see every row: texts of at most 2044 tokens
    bool cache_f32 = false;    // tests: FP32 cache rows (needs plain; takes effect in bind())
    bool latent_fp16 = false;  // tests: with cache_f32, but the 512 latent values rounded to FP16
    bool act_f32 = false;      // tests: FP32 activations also for the quantised matrices (needs keep_f32 and DecoderOf<true>)
    bool act_in_down = true;   // the activation of the routed experts runs inside their down launch
    bool keep_f32 = false;     // also write FP32 results that no kernel of the step reads, for tests
    bool forcing = false;      // tests: the router takes the experts in Buffers::forced_ids where the first id of a row is not negative
    bool forced_gates = false; // tests: with the gates in Buffers::forced_gates
};
// Everything in this file that was chosen by measuring holds only for cards like the one it was measured on: RTX 5090 (170 SMs) and RTX 5070 (48 SMs). Cards in between take
// the kernels' own rules, single launches and triggers behind the wait, and what chain_settle_sm120.hpp has measured on exactly that card.
enum Cards : unsigned char { kBigCard, kMiddleCard, kSmallCard };
inline Cards cards_like(const Card& card) { return card.sm_count >= 140 ? kBigCard : card.sm_count >= 60 ? kMiddleCard : kSmallCard; }
// What is fastest in the whole step, M = 1 (test_bench.cu, part 1).
inline Config default_config(const Card& card) {
    Config c;
    if (cards_like(card) == kBigCard) c.early = 1u << kInput | 1u << kFfnInput | 1u << kMerge;
    c.act_in_down = cards_like(card) != kMiddleCard;
    return c;
}
// Behind which launches the hook is called with a Part
enum class Part : unsigned char { kEngram, kBlockRead, kAttention, kFfnRead, kFfn, kLastRead, kLogits, kTail };

// Where the rows of the engram table come from: the GPU reads the table (pinned host memory or video memory), or a host thread gathers them.
struct EngramSource {
    const std::uint8_t* table = nullptr;
    std::uint64_t rows = 0;
    const ngram::RowServer* server = nullptr;
    unsigned long long limit_clocks = 500000000ull;  // so long the GPU waits for the host thread
};

struct Buffers {
    loop::StepState* state;
    std::int32_t* tokens;
    loop::SampleParams* params;
    loop::Work* work;
    float* X;                  // [M][4][3072], the streams
    float *write[2], *sums;    // write weights of the attention (0) and the feed-forward part (1) [M][4]; workspace of the streams' steps
    float* x;                  // input of the attention, FP32 and 16 bits
    std::int16_t* xq;
    Q81Meta* xm;
    float *qa, *kv, *gate, *index_k, *index_w;  // products of x: [M][1024], [M][576], [M][heads * 256], [M][128], [M][16]
    float *rq, *q, *index_q;   // [M][1024], [M][heads][256], [M][16][128]
    float* mid;                // input of the output matrix
    std::int16_t* mq;
    Q81Meta* mm;
    float* y;                  // result of a part [M][3072]
    float* fx;                 // input of the feed-forward part
    float *gate_up, *latent, *router, *gates;  // [M][2 * 1536] or, in layer 0, [M][2 * 13824]; [M][1536]; [M][512]; [M][16]
    std::int32_t* ids;
    std::int16_t *lq, *aq;
    Q81Meta *lm, *am;
    float *up, *act_f32;       // [M * 16][2 * 1536], [M * 16][1536] for tests
    void* sums_down[2];        // workspaces of the experts down, in turn
    float *merged, *hidden;    // [M][routed sum 1536 | activations of the shared expert 1536]; activations of layer 0 [M][13824]
    float *e, *engram_y;       // [4][M][1536], [M][15360]
    std::int16_t *rqq, *fxq, *mgq, *hq;  // 16-bit forms of rq, fx, merged and hidden, only written if a matrix that reads them is Q8_0
    Q81Meta *rqm, *fxm, *mgm, *hm;
    float* logits;
    std::uint64_t* freq;       // [2][32]: rotation per position, window layers first
    std::int32_t* forced_ids;  // [42][M][16]
    float* forced_gates;
    std::int32_t* chosen_ids;  // [42][M][16], written if Config::forcing is set
    __half* cache[hy::kBlocks];
    att::Work attention;       // workspace of the window layers
    float* recent[hy::kBlocks];      // sparse layers: keys of the last 16 tokens [16][128]
    __half* group_keys[hy::kBlocks]; // and of every group of 4 tokens [cache rows / 4][128]
    std::uint32_t* picked[hy::kBlocks];  // sparse layers: the groups of 4 rows that each row of the last step attended to [M][512], 0xFFFFFFFF = empty. For a draft model
    void* sparse_memory;
    att::SparseWork sparse;    // workspace of the sparse layers, the same for every number of tokens: the index search keeps its state between calls
};

// Settings that were measured inside this step on each card, chain_settings_sm120.hpp. Called with the setting that the decoder would take otherwise, directly before the launch.
template <class C>
inline void settle(const Card& card, int M, const char* name, std::uint32_t format, int N, int K, C* c) { chain::settle(card, {chain::Model::kHy41, M, name, format, N, K}, c); }
// Does the table of measured settings hold rows for exactly this card and this version of the decoder? If not, the step is as correct, but it runs on start values: what was
// measured on the RTX 5090 or 5070 for cards of their size, and for cards in between (60 to 139 SMs) the kernels' own rules, which partly come from other cards.
// M: for steps with so many tokens; 0: for any.
inline bool settings_measured(const Card& card, int M = 0) { return chain::measured(card, chain::Model::kHy41, M); }
constexpr std::uint32_t gguf_of(dense::Fmt f) { return f == dense::Fmt::BF16 ? hy::kBF16 : f == dense::Fmt::Q8_0 ? hy::kQ8_0 : hy::kF32; }

template <class Act>
inline GroupedGemv<Act> single(const hy::Matrix& w, Act x, float* y, int M) {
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
// Settings of the single matrices, searched per shape on an RTX 5090 and an RTX 5070 (tune_dense.cu, every matrix alone in a linked chain; for one token the output matrix
// of window layers and merge on the RTX 5090 inside the whole step, where other settings win than alone: test_bench.cu, part 1).
// No entry: the kernel's own rule, which is up to 1.26x slower for one token and up to 1.43x for two (small matrices).
using dense::Fmt;
struct DenseSetting { Cards cards; int M; Fmt fmt; int N, K; int warps, split, fat_rows, lane_rows, ahead; };
inline constexpr DenseSetting kDenseSettings[] = {
    {kBigCard, 1, Fmt::BF16, 16384, 1024, 16, 1, 4, 1, 2}, {kBigCard, 1, Fmt::BF16, 8192, 1024, 16, 2, 4, 1, 1}, {kBigCard, 1, Fmt::BF16, 1024, 3072, 16, 8, 4, 1, 1},
    {kBigCard, 1, Fmt::BF16, 3072, 3072, 16, 8, 2, 1, 1}, {kBigCard, 1, Fmt::BF16, 1536, 3072, 8, 8, 4, 1, 1}, {kBigCard, 1, Fmt::BF16, 15360, 1536, 16, 1, 1, 2, 2},
    {kBigCard, 1, Fmt::BF16, 27648, 3072, 8, 8, 2, 1, 1}, {kBigCard, 1, Fmt::BF16, 3072, 13824, 16, 8, 2, 1, 1}, {kBigCard, 1, Fmt::BF16, 120832, 3072, 4, 4, 2, 1, 1},
    {kBigCard, 1, Fmt::F32, 512, 3072, 8, 8, 4, 1, 1}, {kBigCard, 1, Fmt::Q8_0, 16384, 3072, 4, 1, 1, 1, 2}, {kBigCard, 1, Fmt::Q8_0, 8192, 3072, 8, 2, 2, 1, 1},
    {kBigCard, 1, Fmt::Q8_0, 3072, 16384, 8, 4, 2, 1, 2}, {kBigCard, 1, Fmt::Q8_0, 3072, 8192, 4, 2, 1, 1, 1}, {kSmallCard, 1, Fmt::BF16, 16384, 1024, 16, 1, 1, 2, 2},
    {kSmallCard, 1, Fmt::BF16, 8192, 1024, 16, 1, 1, 2, 2}, {kSmallCard, 1, Fmt::BF16, 1024, 3072, 8, 4, 2, 1, 1}, {kSmallCard, 1, Fmt::BF16, 3072, 3072, 16, 2, 4, 1, 1},
    {kSmallCard, 1, Fmt::BF16, 2048, 1024, 8, 2, 1, 2, 2}, {kSmallCard, 1, Fmt::BF16, 27648, 3072, 8, 8, 2, 1, 1}, {kSmallCard, 1, Fmt::BF16, 3072, 13824, 16, 4, 4, 1, 1},
    {kSmallCard, 1, Fmt::BF16, 120832, 3072, 8, 1, 1, 1, 1}, {kSmallCard, 1, Fmt::F32, 512, 3072, 8, 4, 1, 1, 1}, {kSmallCard, 1, Fmt::Q8_0, 16384, 3072, 4, 2, 2, 1, 1},
    {kSmallCard, 1, Fmt::Q8_0, 8192, 3072, 4, 2, 2, 1, 1}, {kSmallCard, 1, Fmt::Q8_0, 3072, 16384, 8, 2, 2, 1, 1}, {kSmallCard, 1, Fmt::Q8_0, 3072, 8192, 4, 4, 2, 1, 1},
    {kBigCard, 2, Fmt::BF16, 16384, 1024, 16, 1, 2, 2, 2}, {kBigCard, 2, Fmt::BF16, 8192, 1024, 4, 4, 4, 2, 1}, {kBigCard, 2, Fmt::BF16, 2048, 1024, 4, 4, 2, 1, 1},
    {kBigCard, 2, Fmt::BF16, 15360, 1536, 2, 2, 4, 1, 2}, {kBigCard, 2, Fmt::BF16, 1024, 3072, 16, 4, 1, 1, 2}, {kBigCard, 2, Fmt::BF16, 3072, 3072, 4, 4, 1, 2, 2},
    {kBigCard, 2, Fmt::BF16, 1536, 3072, 8, 8, 2, 1, 1}, {kBigCard, 2, Fmt::F32, 512, 3072, 16, 8, 4, 1, 1}, {kBigCard, 2, Fmt::Q8_0, 16384, 3072, 2, 2, 4, 2, 1},
    {kBigCard, 2, Fmt::Q8_0, 8192, 3072, 16, 2, 4, 2, 1}, {kBigCard, 2, Fmt::Q8_0, 3072, 16384, 4, 4, 2, 1, 1}, {kBigCard, 2, Fmt::Q8_0, 3072, 8192, 4, 4, 2, 1, 1},
    {kBigCard, 2, Fmt::BF16, 27648, 3072, 4, 4, 4, 1, 1}, {kBigCard, 2, Fmt::BF16, 3072, 13824, 8, 4, 1, 1, 2}, {kBigCard, 2, Fmt::BF16, 576, 3072, 16, 8, 4, 1, 1},
    {kBigCard, 2, Fmt::F32, 16, 3072, 16, 8, 1, 1, 2},
    {kBigCard, 3, Fmt::BF16, 16384, 1024, 8, 1, 4, 2, 2}, {kBigCard, 3, Fmt::BF16, 8192, 1024, 8, 1, 4, 1, 2}, {kBigCard, 3, Fmt::BF16, 15360, 1536, 8, 2, 4, 2, 1},
    {kBigCard, 3, Fmt::BF16, 1024, 3072, 16, 4, 4, 1, 2}, {kBigCard, 3, Fmt::BF16, 3072, 3072, 4, 4, 4, 1, 2}, {kBigCard, 3, Fmt::BF16, 1536, 3072, 8, 8, 4, 1, 1},
    {kBigCard, 3, Fmt::F32, 512, 3072, 16, 8, 4, 1, 2}, {kBigCard, 3, Fmt::Q8_0, 16384, 3072, 2, 2, 2, 1, 1}, {kBigCard, 3, Fmt::Q8_0, 8192, 3072, 8, 1, 4, 2, 1},
    {kBigCard, 3, Fmt::Q8_0, 3072, 16384, 4, 4, 4, 2, 1}, {kBigCard, 3, Fmt::Q8_0, 3072, 8192, 4, 4, 4, 2, 1}, {kBigCard, 3, Fmt::BF16, 27648, 3072, 8, 4, 4, 1, 1},
    {kBigCard, 3, Fmt::BF16, 3072, 13824, 8, 8, 4, 1, 1}, {kBigCard, 3, Fmt::BF16, 120832, 3072, 4, 2, 4, 1, 2}, {kBigCard, 3, Fmt::BF16, 128, 3072, 16, 8, 4, 1, 2},
    {kBigCard, 3, Fmt::F32, 16, 3072, 16, 8, 1, 1, 2},
};  // four tokens: dense_m_sm120.cuh has measured these shapes itself
// One token: dense_sm120.cuh; two to four: dense_m_sm120.cuh. own_rules: without the settings above, to measure what they bring.
template <dense::Fmt F, int M, class Act>
inline cudaError_t launch_dense(const Card& card, const GroupedGemv<Act>& g, cudaStream_t s, bool pdl, bool early, const SingleSetting& forced, bool own_rules) {
    const auto take = [](auto& c, const auto& d) { c.warps = d.warps, c.split = d.split, c.fat_rows = d.fat_rows, c.lane_rows = d.lane_rows, c.ahead = d.ahead, c.plain = false; };
    const auto choose = [&](auto& c) {
        for (const DenseSetting& d : kDenseSettings) if (!own_rules && d.cards == cards_like(card) && d.M == M && d.fmt == F && d.N == g.N && d.K == g.K) take(c, d);
        if (forced.warps > 0) take(c, forced);
    };
    if constexpr (M == 1) {
        dense::Config c = dense::default_config<Act>(card, F, 1, g.N, g.K);
        c.fmt = F, c.plain = false, c.max_ctas = 0;
        choose(c);
        settle(card, M, "matrix/dense", gguf_of(F), g.N, g.K, &c);
        if (early) c.order = dense::Order::kSolo;
        return dense::launch_instance(dense::pick_rows<dense::PolicyOf<F, Act>, 1>(c.fat_rows, c.ahead), g, c, s, pdl);  // only the instances for one token
    } else {
        dense_m::Config c = dense_m::default_config<Act>(card, F, M, g.N, g.K);
        choose(c);
        settle(card, M, "matrix/dense_m", gguf_of(F), g.N, g.K, &c);
        c.early_trigger = early;
        return dense_m::launch_as<F, M>(g, c, s, pdl);
    }
}
struct Input {
    const float* f;
    const std::int16_t* q;
    const Q81Meta* meta;
};
struct Product {  // y = w x
    const hy::Matrix& w;
    Input x;
    float* y;
};
template <int M>
inline cudaError_t launch_single(const Card& card, const Product& p, cudaStream_t s, bool pdl, bool early, const SingleSetting& forced = {}, bool own_rules = false) {
    if (p.w.type == hy::kBF16) return launch_dense<dense::Fmt::BF16, M>(card, single(p.w, ActF32{p.x.f}, p.y, M), s, pdl, early, forced, own_rules);
    if (p.w.type == hy::kF32) return launch_dense<dense::Fmt::F32, M>(card, single(p.w, ActF32{p.x.f}, p.y, M), s, pdl, early, forced, own_rules);
    if constexpr (M == 1) if (p.w.type == hy::kQ8_0 && p.x.q == nullptr) return launch_dense<dense::Fmt::Q8_0, M>(card, single(p.w, ActF32{p.x.f}, p.y, M), s, pdl, early, forced, own_rules);  // tests
    if (p.w.type == hy::kQ8_0 && p.x.q != nullptr) {
        const auto g = single(p.w, ActQ16{p.x.q, p.x.meta}, p.y, M);
        return launch_dense<dense::Fmt::Q8_0, M>(card, g, s, pdl, early, forced, own_rules);
    }
    return cudaErrorNotSupported;
}
using Part16 = joint::Part<ActQ16>;
inline Part16 part_of(const Product& p) {
    if (p.w.type == hy::kQ8_0) return joint::dense_part<ActQ16>(joint::Dense::kQ8_0, p.w.data, {p.x.q, p.x.meta}, p.y, p.w.N, p.w.K);
    return joint::float_part<ActQ16>(p.w.type == hy::kBF16 ? joint::Dense::kBF16 : joint::Dense::kF32, p.w.data, p.x.f, p.y, p.w.N, p.w.K);
}
// Settings for the RTX 5090. Joint launches {rows, warps, blocks per SM, dense_cost}: window layers and ffn searched inside the step, the others by Task 26a. Smaller
// cards launch single matrices.
constexpr JointSetting kJointWindow{2, 12, 1, 30}, kJointSparse{2, 16, 1, 30}, kJointQuery{2, 16, 1, 30}, kJointFfn{2, 8, 2, 30};
// The same for two and three tokens, measured by Task 26a in this step: 144 us (1.5%) and 119 us (1.1%). q_b with the index query stays single there. Four tokens: single.
struct RowsJoint { JointSetting window, sparse, query, ffn; };
inline RowsJoint joint_rows(const Card& card, int M) {
    if (cards_like(card) != kBigCard || M < 2 || M > 3) return {};
    return M == 2 ? RowsJoint{{4, 4, 2, 30}, {2, 12, 1, 30}, {}, {2, 8, 2, 30}} : RowsJoint{{4, 4, 4, 30}, {4, 4, 2, 30}, {}, {2, 10, 2, 30}};
}
// Which groups of matrices with the same x go into one launch: the inputs of the attention (window and sparse layers), q_b with the index query, the inputs of the ffn
struct StageChoice { bool stage_input, stage_query, stage_ffn; };
// Products that are ready at the same time: one launch, or one after the other. standard: the setting of the joint launch for this M, rows = 0: there is none
template <int M, int n>
inline cudaError_t launch_products(const char* name, const Card& card, const Product (&p)[n], bool together, const JointSetting& standard, const JointSetting& forced, cudaStream_t s, bool pdl, bool early, bool own_rules) {
    const JointSetting& j = forced.rows > 0 ? forced : standard;
    if (together) {
        if (j.rows <= 0) return cudaErrorInvalidValue;
        Part16 part[n];
        for (int i = 0; i < n; ++i) part[i] = part_of(p[i]);
        joint::Config c;
        c.rows = j.rows, c.warps = j.warps, c.ctas = j.per_sm * card.sm_count, c.dense_cost = j.cost;
        settle(card, M, name, 0, 0, 0, &c);
        c.early_trigger = early;
        return joint::launch<M>(part, n, c, s, pdl);
    }
    cudaError_t e = cudaSuccess;
    for (int i = 0; i < n && e == cudaSuccess; ++i) e = launch_single<M>(card, p[i], s, pdl, early, {}, own_rules);
    return e;
}

// ---- routed experts
inline iqd::Book book_of(const Books& b, iqd::Format f) { return iqd::book_of(f == iqd::Format::kIQ2_XXS ? b.iq2_xxs : b.iq3_xxs); }
template <int M, iqd::Format F, class Act>
inline cudaError_t launch_xl(const Card& card, const Books& b, const hy::Experts& w, const std::int32_t* ids, Act x, const float* gates, float* y, void* work, bool list_ready, const ListSetting& forced, cudaStream_t s, bool pdl, bool early) {
    GroupedGemv<Act> g{};
    g.experts = {w.ptr, ids, M * hy::kTopK};
    g.x = x;
    g.gate = gates;
    g.y = y;
    g.M = 1;
    g.N = w.N;
    g.K = w.K;
    g.shared_x = work == nullptr;
    g.sum = work != nullptr;
    xl::Config c = xl::default_config<Act>(card, F, w.N, w.K, M * hy::kTopK, g.sum, M);
    c.work = work;
    c.y_stride = work != nullptr ? 2 * hy::kLatent : 0;  // the sum is the first half of a row of `merged`
    c.list_ready = list_ready;
    if (forced.rows > 0) c.rows = forced.rows, c.warps = forced.warps, c.ctas = forced.per_sm * card.sm_count;
    settle(card, M, work != nullptr ? "experts_down/xl" : "experts_up/xl", work != nullptr ? hy::kIQ3_XXS : hy::kIQ2_XXS, w.N, w.K, &c);
    c.early_trigger = early;
    return xl::launch_as<F>(g, book_of(b, F), c, s, pdl);
}
// Down reads the FP32 results of gate and up and applies the activation itself, or takes finished activations.
using ActInside = xl::Activated<ActQ16, xl::SwiGlu>;
// work: only for down, whose results are summed with the gates. list_ready: the list was complete before the launch in front of this one could start.
template <int M, class Act>
inline cudaError_t launch_experts(const Card& card, const Books& b, const hy::Experts& w, const std::int32_t* ids, Act x, const float* gates, float* y, void* work, bool list_ready, const ListSetting& forced, cudaStream_t s, bool pdl, bool early) {
    if (work == nullptr && w.type == hy::kIQ2_XXS) return launch_xl<M, iqd::Format::kIQ2_XXS>(card, b, w, ids, x, gates, y, work, list_ready, forced, s, pdl, early);
    if (work != nullptr && w.type == hy::kIQ3_XXS) return launch_xl<M, iqd::Format::kIQ3_XXS>(card, b, w, ids, x, gates, y, work, list_ready, forced, s, pdl, early);
    return cudaErrorNotSupported;  // the other builds: Q3_K, Q4_K, Q6_K
}

// Tests: FP32 activations, with the kernels of Wave 2.
template <iqd::Format F>
inline cudaError_t launch_experts_f32(const Card& card, const iq::Book& book, const hy::Experts& w, const std::int32_t* ids, const float* x, const float* gates, float* y, cudaStream_t s, bool pdl) {
    GroupedGemv<ActF32> g{};
    g.experts = {w.ptr, ids, hy::kTopK};
    g.x = {x};
    g.gate = gates;
    g.y = y;
    g.M = 1;
    g.N = w.N;
    g.K = w.K;
    g.shared_x = gates == nullptr;
    g.sum = gates != nullptr;
    constexpr iq::Format kFormat = F == iqd::Format::kIQ2_XXS ? iq::Format::kIQ2_XXS : iq::Format::kIQ3_XXS;
    return iq::launch_as<kFormat>(g, iq::default_config(card, book, 1, w.N, w.K, hy::kTopK, g.sum, true), s, pdl);
}

// ============================================================================
// The decoder
// ============================================================================
// kExactTests: also compile the kernels that Config::act_f32 needs.
template <bool kExactTests>
struct DecoderOf {
    Card card;
    const hy::Weights* weights = nullptr;
    Books books{};
    Config cfg;
    EngramSource engram;
    std::uint64_t* ring = nullptr;  // device address of the host's ring for the tokens, or null
    unsigned ring_mask = 0;
    Buffers b{};
    ngram::HashSpec hash{};         // prepare()
    float key_bound[hy::kBlocks] = {};  // prepare(): no index key of the layer is longer
    mutable int failed_kind = -1, failed_block = -1;  // where launch_step() met its first error; kind -1: it refused the settings and launched nothing
    // The smallest pipeline of the steps that were captured, as a number; -1: none yet. A graph keeps the pipeline, the memory, the model, the engram source and the ring that it was captured with. After
    // destroying all graphs, set it to -1.
    mutable int captured = -1;
    int needed = -1;                // pipeline that the text of the last reset() needs, as a number; -1: no reset() since bind()

    // Everything that decided where the buffers lie and how large they are, and the model that prepare() has seen
    struct Layout {
        void* memory = nullptr;
        std::uint64_t model = 0;    // model_of() the weights; 0: prepare() has not run for this memory
        int max_pos = 0;            // 0: not bound yet
        att::RowFormat rows = att::RowFormat::kFineRotary;
        bool plain = false, cache_f32 = false;
        bool same(const Layout& o) const { return memory == o.memory && model == o.model && max_pos == o.max_pos && rows == o.rows && plain == o.plain && cache_f32 == o.cache_f32; }
    };
    // A number for what prepare() takes from the weights: addresses of the norms of the index keys and of the token map, numbers of the engram hash. Never 0 for a model. A copy of the
    // weights with other experts' tables has the same number and may be used without prepare(). Other values at the same addresses are not noticed.
    static std::uint64_t model_of(const hy::Weights* w) {
        if (w == nullptr) return 0;
        std::uint64_t h = 14695981039346656037ull;
        const auto add = [&h](const auto& v) {
            const unsigned char* p = reinterpret_cast<const unsigned char*>(&v);
            for (std::size_t i = 0; i < sizeof(v); ++i) h = (h ^ p[i]) * 1099511628211ull;
        };
        for (int l = 0; l < hy::kBlocks; ++l) if (hy::is_sparse(l)) add(w->block[l].pool_norm);
        add(w->engram.token_map), add(w->engram.multiplier), add(w->engram.prime), add(w->engram.offset);
        return h | 1u;
    }
    Layout bound{};                 // bind() and prepare()
    mutable Layout graphs{};        // the same at the first capture; counts if captured >= 0
    Layout today() const {          // what bind() and prepare() would have to be called with now
        Layout y;
        y.memory = bound.memory, y.model = model_of(weights), y.max_pos = cfg.max_pos, y.rows = cfg.rows, y.plain = cfg.plain, y.cache_f32 = cfg.cache_f32;
        return y;
    }
    // Addresses that a graph also keeps from its capture: the rows of the engram table, the words between the GPU and the host thread with its fault word, the ring for the tokens
    struct Sources {
        const void *table = nullptr, *bell = nullptr, *fault = nullptr, *ring = nullptr;
        std::uint64_t rows = 0;
        unsigned ring_mask = 0;
        bool same(const Sources& o) const { return table == o.table && bell == o.bell && fault == o.fault && ring == o.ring && rows == o.rows && ring_mask == o.ring_mask; }
    };
    mutable Sources graph_sources{};  // at the first capture; counts if captured >= 0
    Sources sources() const {
        ngram::FetchArgs f{};
        f.table = engram.table, f.table_rows = engram.rows;
        if (engram.server != nullptr) engram.server->attach(&f, engram.limit_clocks);  // other addresses after stop() and start()
        Sources y;
        y.table = f.table, y.bell = f.bell, y.fault = f.bell_state, y.ring = ring, y.rows = f.table_rows, y.ring_mask = ring_mask;
        return y;
    }
    // Can the step take the weights in these formats? One list for every matrix, so that no launch has to guess. Every product takes BF16, F32 and Q8_0, with these limits: the engram
    // matrix not Q8_0; the embedding only BF16; experts gate and up only IQ2_XXS, down only IQ3_XXS. And some matrices read a form of their input that the step only writes if another
    // matrix needs it: the attention output has to be Q8_0 (another format would read the FP32 values that only Config::keep_f32 writes); router and index query may be Q8_0 only
    // together with the matrices beside them.
    static bool formats_fit(const hy::Weights& w, const Config& c) {
        const auto dense = [](const hy::Matrix& m) { return m.type == hy::kBF16 || m.type == hy::kF32 || m.type == hy::kQ8_0; };
        const auto q8 = [](const hy::Matrix& m) { return m.type == hy::kQ8_0; };
        bool good = w.embedding.type == hy::kBF16 && dense(w.output);
        for (int l = 0; l < hy::kBlocks; ++l) {
            const hy::Block& B = w.block[l];
            good = good && dense(B.q_a) && dense(B.kv_a) && dense(B.gate) && dense(B.q_b) && dense(B.output) && dense(B.gate_up) && (q8(B.output) || c.keep_f32 || c.act_f32);
            if (B.sparse) good = good && dense(B.index_k) && dense(B.index_proj) && dense(B.index_q) && (!q8(B.index_q) || q8(B.q_b) || c.act_f32);
            if (B.engram >= 0) good = good && dense(B.engram_kv) && !q8(B.engram_kv);
            if (l == 0) good = good && dense(B.down);
            else good = good && dense(B.routed_down) && dense(B.router) && dense(B.merge) && B.experts_gate_up.type == hy::kIQ2_XXS && B.experts_down.type == hy::kIQ3_XXS && (!q8(B.router) || q8(B.gate_up) || q8(B.routed_down) || c.act_f32);
        }
        return good;
    }
    // The one check in front of reset() and launch_step(): do memory, settings, model and captured graphs belong together?
    bool ready() const {
        return bound.max_pos > 0 && bound.model != 0 && bound.same(today()) && (captured < 0 || (graphs.same(bound) && graph_sources.same(sources())));
    }
    Layout layout() const { return bound.max_pos > 0 ? bound : today(); }
    static std::size_t sums_bytes() { return xl::work_bytes(hy::kLatent, kMaxRows * hy::kTopK); }
    int sparse_rows() const { return (layout().max_pos + 2 * kMaxRows + 255) / 256 * 256; }  // steps that are queued behind the end of the text still write rows
    int cache_rows(int l) const { return hy::is_sparse(l) ? sparse_rows() : plain_attention::kRing; }

    // FP16 values from one cache row to the next. The plain attention of the tests has rows of its own, 576 values.
    int cache_row() const { return layout().plain ? hy::kCacheRow : att::row_values(layout().rows); }

    // Lays the buffers out from `memory` on and returns the size. Everything starts at a multiple of 256 bytes. prepare() has to follow. 0: max_pos is not positive.
    std::size_t bind(void* memory) {
        bound = Layout{}, needed = -1;
        if (cfg.max_pos < 1) return 0;
        bound = today();
        bound.memory = memory, bound.model = 0;
        const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(memory);
        std::uintptr_t at = first;
        const auto take = [&at](auto** p, std::size_t count) {
            *p = reinterpret_cast<std::remove_reference_t<decltype(*p)>>(at);
            at += (count * sizeof(**p) + 255) / 256 * 256;
        };
        const auto take_act = [&take](std::int16_t** q, Q81Meta** m, std::size_t count) {
            take(q, count);
            take(m, count / 32);
        };
        constexpr std::size_t R = kMaxRows, S = R * hy::kTopK;
        take(&b.state, 1);
        take(&b.tokens, static_cast<std::size_t>(cfg.max_pos) + 32);
        take(&b.params, 1);
        take(&b.work, 1);
        take(&b.X, R * kWide);
        for (float*& p : b.write) take(&p, R * hy::kStreams);
        take(&b.sums, streams::hy_sum_floats(kMaxRows, kDim));
        take(&b.x, R * kDim);
        take_act(&b.xq, &b.xm, R * kDim);
        take(&b.qa, R * hy::kQueryDim);
        take(&b.kv, R * hy::kCacheRow);
        take(&b.gate, R * kMostHeadsDim);
        take(&b.index_k, R * hy::kIndexDim);
        take(&b.index_w, R * hy::kIndexHeads);
        take(&b.rq, R * hy::kQueryDim);
        take(&b.q, R * kMostHeadsDim);
        take(&b.index_q, R * hy::kIndexHeads * hy::kIndexDim);
        take(&b.mid, R * kMostHeadsDim);
        take_act(&b.mq, &b.mm, R * kMostHeadsDim);
        take(&b.y, R * kDim);
        take(&b.fx, R * kDim);
        take(&b.gate_up, R * 2 * hy::kDenseDim);
        take(&b.latent, R * hy::kLatent);
        take(&b.router, R * hy::kExperts);
        take(&b.gates, S);
        take(&b.ids, S);
        take_act(&b.lq, &b.lm, R * hy::kLatent);
        take(&b.up, S * 2 * hy::kExpertDim);
        take(&b.act_f32, S * hy::kExpertDim);
        take_act(&b.aq, &b.am, S * hy::kExpertDim);
        for (void*& p : b.sums_down) {
            p = reinterpret_cast<void*>(at);
            at += (sums_bytes() + 255) / 256 * 256;
        }
        take(&b.merged, R * 2 * hy::kLatent);
        take(&b.hidden, R * hy::kDenseDim);
        take(&b.e, hy::kEngramLayers * R * hy::kEngramRow);
        take(&b.engram_y, R * hy::kEngramProduct);
        take_act(&b.rqq, &b.rqm, R * hy::kQueryDim);
        take_act(&b.fxq, &b.fxm, R * kDim);
        take_act(&b.mgq, &b.mgm, R * 2 * hy::kLatent);
        take_act(&b.hq, &b.hm, R * hy::kDenseDim);
        take(&b.logits, R * hy::kVocab);
        take(&b.freq, 64);
        take(&b.forced_ids, hy::kBlocks * S);
        take(&b.forced_gates, hy::kBlocks * S);
        take(&b.chosen_ids, hy::kBlocks * S);
        for (int l = 0; l < hy::kBlocks; ++l) take(&b.cache[l], static_cast<std::size_t>(cache_rows(l)) * (cfg.cache_f32 ? 2 * hy::kCacheRow : att::row_values(cfg.rows)));
        const std::size_t parts = att::part_count(kMaxRows, hy::kMostHeads, hy::kWindow, att::Config{4, 16, 2, false, true});  // for the smallest blocks
        take(&b.attention.query, att::query_words(kMaxRows, hy::kMostHeads));
        take(&b.attention.o, parts * hy::kCacheLatent);
        take(&b.attention.ml, parts);
        take(&b.attention.rhs, att::rhs_words(kMaxRows, hy::kMostHeads));
        for (int l = 0; l < hy::kBlocks; ++l) {
            b.recent[l] = nullptr, b.group_keys[l] = nullptr, b.picked[l] = nullptr;
            if (!hy::is_sparse(l)) continue;
            take(&b.recent[l], 16 * hy::kIndexDim);
            take(&b.picked[l], R * att::kListed);
            take(&b.group_keys[l], static_cast<std::size_t>(cache_rows(l)) / 4 * hy::kIndexDim);
        }
        b.sparse_memory = reinterpret_cast<void*>(at);
        b.sparse = att::make_sparse_work(b.sparse_memory, kMaxRows, sparse_rows());
        at += (att::sparse_work_bytes(kMaxRows, sparse_rows()) + 255) / 256 * 256;
        return static_cast<std::size_t>(at - first);
    }
    static std::size_t bytes(const Card& card, const Config& c) {
        DecoderOf d;
        d.card = card;
        d.cfg = c;
        return d.bind(nullptr);
    }

    // Numbers that follow from the weights. Synchronous. cudaErrorNotSupported: weights in formats that the step cannot take, see formats_fit().
    cudaError_t prepare(cudaStream_t s) {
        bound.model = 0;
        if (bound.max_pos < 1 || bound.memory == nullptr || weights == nullptr) return cudaErrorInvalidValue;
        if (!formats_fit(*weights, cfg)) return cudaErrorNotSupported;
        std::uint64_t freq[64];
        for (int kind = 0; kind < 2; ++kind) {
            const long double base = kind == 0 ? hy::kRopeBaseWindow : hy::kRopeBaseSparse;
            for (int i = 0; i < 32; ++i) {  // turns per position as a 64-bit fraction: the phase wraps exactly
                const long double turns = 1.0L / (powl(base, static_cast<long double>(i) / 32) * 6.283185307179586476925286766559L);
                freq[32 * kind + i] = static_cast<std::uint64_t>(turns * 18446744073709551616.0L);
            }
        }
        cudaError_t e = cudaMemcpyAsync(b.freq, freq, sizeof(freq), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        for (int l = 0; l < hy::kBlocks && e == cudaSuccess; ++l) {
            if (!hy::is_sparse(l)) continue;
            float norm[hy::kIndexDim];
            e = cudaMemcpyAsync(norm, weights->block[l].pool_norm, sizeof(norm), cudaMemcpyDeviceToHost, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
            key_bound[l] = search::norm_bound(norm);
        }
        const hy::Engram& g = weights->engram;
        if (e == cudaSuccess) {
            e = ngram::make_hash(&hash, 3, 8, hy::kEngramLayers, {g.multiplier, g.multiplier + hy::kEngramLayers * 3}, {g.prime, g.prime + hy::kEngramLayers * hy::kEngramHeads}, {g.offset, g.offset + hy::kEngramLayers * hy::kEngramHeads}, hy::kPadToken,
                                 -1, g.token_map, hy::kVocab);
        }
        if (e == cudaSuccess) bound.model = model_of(weights);
        return e;
    }

    // A new text that starts with one token. Synchronous. Sets everything that a kernel may read before the chain has written it; the caches are not among it:
    // no row counts before it is written. Tests fill the memory with NaN in front of this call.
    // cudaErrorInvalidValue, and nothing is changed,
    //   for what the step would ignore: rules that need more than Config::pipeline or than the steps that were captured (see `captured`), the repetition penalty (nobody keeps the
    //   last positions of the tokens, Loop::last_pos) and the ratio rule for drafts (nobody hands over their probabilities);
    //   if the settings are no longer those of bind(), the model not that of prepare(), or if there are graphs of other memory, another model, engram source or ring, see ready();
    //   if the token is not in the vocabulary.
    // cudaErrorNotSupported: weights in formats that the step cannot take, see formats_fit().
    // The text ends at Config::max_pos at the latest, whatever the parameters say. Whoever writes Buffers::params without reset() has to see to all this.
    cudaError_t reset(loop::SampleParams params, std::int32_t token, cudaStream_t s) {
        const int needs = static_cast<int>(loop::pipeline_for(params, hy::kVocab));
        if (!ready() || token < 0 || token >= hy::kVocab) return cudaErrorInvalidValue;
        if (!formats_fit(*weights, cfg)) return cudaErrorNotSupported;
        if (params.penalty != 1.0f || params.accept != loop::Accept::kSame || needs > static_cast<int>(cfg.pipeline) || (captured >= 0 && needs > captured)) return cudaErrorInvalidValue;
        needed = needs;
        if (params.max_pos > bound.max_pos) params.max_pos = bound.max_pos;  // the caches of the sparse layers end there
        cudaError_t e = cudaMemsetAsync(b.work, 0, sizeof(loop::Work), s);
        for (void* p : b.sums_down) if (e == cudaSuccess) e = cudaMemsetAsync(p, 0, sums_bytes(), s);
        if (e == cudaSuccess) e = cudaMemsetAsync(b.forced_ids, 0xFF, sizeof(std::int32_t) * hy::kBlocks * kMaxRows * hy::kTopK, s);
        if (e == cudaSuccess) e = att::reset_sparse_work(b.sparse, s);
        loop::StepState st{};
        st.advance = 1;
        for (std::int32_t& t : st.window) t = -1;
        st.window[loop::kPast] = token;
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.state, &st, sizeof(st), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.params, &params, sizeof(params), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.tokens, &token, 4, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = loop::launch_embed(embed(), b.state, 1, s, false);
        return e == cudaSuccess ? cudaStreamSynchronize(s) : e;
    }

    loop::Embed embed() const { return {loop::EmbedFormat::BF16, weights->embedding.data, b.X, kDim, hy::kStreams}; }
    att::Config attention_config(int M) const {
        return cfg.tune.own_window ? cfg.tune.window : att::default_config(card, M);
    }
    att::SparseConfig sparse_config(int M) const { return cfg.tune.own_sparse ? cfg.tune.sparse : att::default_sparse_config(card, M, sparse_rows()); }
    att::Layer fast_layer(int l) const {
        const hy::Block& B = weights->block[l];
        return {B.k_b, B.v_b, B.sinks, B.q_norm, B.c_norm, reinterpret_cast<const att::u64*>(b.freq) + (B.sparse ? 32 : 0), b.cache[l], cache_rows(l), B.heads, cfg.rows};
    }
    att::Index index_of(int l) const {
        const hy::Block& B = weights->block[l];
        return {B.index_k_norm, B.pool_gate, B.pool_value, B.pool_ape, B.pool_norm, b.recent[l], b.group_keys[l], key_bound[l]};
    }
    plain_attention::Layer attention_layer(int l) const {
        const hy::Block& B = weights->block[l];
        return {B.k_b, B.v_b, B.q_norm, B.c_norm, B.sinks, b.cache[l], b.freq + (B.sparse ? 32 : 0), B.heads, B.sparse, cfg.cache_f32, cfg.latent_fp16};
    }
    ngram::FetchArgs lookup(int M) const {
        ngram::FetchArgs f{};
        f.hash = hash;
        f.table = engram.table;
        f.table_rows = engram.rows;
        f.step = &b.state->pos;
        f.row_norm = weights->engram.row_norm;
        f.e = b.e;
        f.eps = ngram::hy41::kEps;
        f.M = M;
        f.by_layer = true;
        if (engram.server != nullptr) engram.server->attach(&f, engram.limit_clocks);
        return f;
    }

    struct NoHook {
        void operator()(Part, int) const {}
    };
    // One step. linked: the first kernel may start while the last one of the step before is still running. pdl = false: no link anywhere, for tests.
    // hook(part, layer) is called behind the launches of every part, also while a graph is captured; hook(kind, layer), if it exists, behind every launch.
    // cudaErrorInvalidValue, and nothing is launched, if ready() says no, if Config::pipeline is smaller than what the text of the last reset() needs, or if there was no reset() since
    // bind(); only a capture may come before it. cudaErrorNotSupported: see formats_fit().
    template <int M, class Hook = NoHook>
    cudaError_t launch_step(cudaStream_t s, bool linked, bool pdl = true, const Hook& hook = {}) const {
        static_assert(M >= 1 && M <= kMaxRows, "1 to 4 tokens");
        failed_kind = failed_block = -1;
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (const cudaError_t q = cudaStreamIsCapturing(s, &capture); q != cudaSuccess) return q;
        const bool capturing = capture == cudaStreamCaptureStatusActive;
        if (!ready() || static_cast<int>(cfg.pipeline) < needed || (needed < 0 && !capturing)) return cudaErrorInvalidValue;
        if (!formats_fit(*weights, cfg)) return cudaErrorNotSupported;
        const hy::Weights& w = *weights;
        const std::int32_t* pos = &b.state->pos;
        cudaError_t e = cudaSuccess;
        int block = 0;
        bool first = true, looked_up = false;
        const auto run = [&](Kind k, const auto& launch_it) {
            if (e != cudaSuccess || (cfg.skip >> k & 1u) != 0) return;
            e = launch_it(first ? linked && pdl : pdl);
            first = false;
            if (e != cudaSuccess) failed_kind = k, failed_block = block;
            else if constexpr (std::is_invocable<const Hook&, Kind, int>::value) hook(k, block);
        };
        const auto early = [this, pdl](Kind k) { return pdl && (cfg.early & kEarlyKinds & 1u << k) != 0; };
        const auto trigger = [&early](Kind k) { return early(k) ? glue::Trigger::kEarly : glue::Trigger::kAfterWait; };
        const auto matrix = [&](Kind k, const hy::Matrix& m, const Input& x, float* y, const SingleSetting& forced = {}) { run(k, [&](bool link) { return launch_single<M>(card, {m, x, y}, s, link, early(k), forced, cfg.tune.own_rules); }); };
        const bool together = cfg.joint && !cfg.act_f32 && cards_like(card) == kBigCard;
        const RowsJoint several = joint_rows(card, M);
        const JointSetting in_window = M == 1 ? kJointWindow : several.window, in_sparse = M == 1 ? kJointSparse : several.sparse, in_query = M == 1 ? kJointQuery : several.query, in_ffn = M == 1 ? kJointFfn : several.ffn;
        StageChoice stage{together && (in_window.rows > 0 || cfg.tune.input.rows > 0), together && (in_query.rows > 0 || cfg.tune.query.rows > 0), together && (in_ffn.rows > 0 || cfg.tune.ffn.rows > 0)};
        if (cfg.joint && !cfg.act_f32) settle(card, M, "step/stages", 0, 0, 0, &stage);

        streams::HyStep pending{};  // what the next step of the streams has to write
        pending.X = b.X, pending.sums = b.sums, pending.M = M, pending.K = kDim, pending.eps = hy::kNormEps;
        const auto queue = [&pending](const float* y, const float* norm, const float* write) { pending.a = y, pending.post_norm = norm, pending.write = write; };
        const auto step = [&](const hy::Mixing& mix, const float* norm, float* next_write, const glue::Out<std::int16_t>& out) {
            streams::HyStep h = pending;
            h.fn = mix.fn, h.base = mix.base, h.scale = mix.scale, h.norm = norm, h.next_write = next_write;
            if (h.post_norm == nullptr) h.post_norm = norm;  // not used without a result to add, but it is loaded
            streams::MixConfig c = streams::default_config_hy(card, M);
            c.link = pdl;
            if (cfg.tune.slices > 0) c.slices = cfg.tune.slices;
            settle(card, M, "streams/streams", 0, 0, 0, &c);
            c.early_trigger = early(kStreams);
            run(kStreams, [&](bool link) { return streams::launch_hy_step<std::int16_t>(h, out, c, s, link); });
            pending.a = nullptr;
        };

        // With drafts the input tokens are known only now: the commit kernel has embedded the first one
        if (M > 1) run(kEmbed, [&](bool link) { return loop::launch_embed(embed(), b.state, M, s, link); });
        const ngram::FetchArgs f = lookup(M);
        if (engram.server != nullptr) run(kLookup, [&](bool link) { return ngram::launch_post(f, s, link); });
        const bool exact = cfg.act_f32;
        const Input x{b.x, exact ? nullptr : b.xq, b.xm}, rq{b.rq, exact ? nullptr : b.rqq, b.rqm}, mid{b.mid, exact ? nullptr : b.mq, b.mm}, fx{b.fx, exact ? nullptr : b.fxq, b.fxm},
            merged{b.merged, exact ? nullptr : b.mgq, b.mgm}, hidden{b.hidden, exact ? nullptr : b.hq, b.hm};
        // BF16 and F32 matrices read FP32, Q8_0 matrices 16 bits. In the published file only gate, attention output and experts are quantised; other builds have more
        const auto quantised = [exact](const hy::Matrix& m) { return !exact && m.type == hy::kQ8_0; };
        const auto quantise = [&](const float* v, std::int16_t* q, Q81Meta* m, int K) { run(kQuantise, [&](bool link) { return act::launch_quantize(v, q, m, M, K, s, link); }); };
        for (int l = 0; l < hy::kBlocks; ++l) {
            const hy::Block& B = w.block[l];
            if ((cfg.layers >> l & 1u) == 0) continue;
            block = l;
            if (B.engram >= 0 && pending.a != nullptr) {
                if (!looked_up) {
                    looked_up = true;
                    run(kLookup, [&](bool link) { return engram.server != nullptr ? ngram::launch_fetch_from<ngram::Source::kStaged>(ngram::RowFmt::FP8_96, f, s, link) : ngram::launch_fetch(ngram::RowFmt::FP8_96, f, s, link); });
                }
                const Product p{B.engram_kv, {b.e + static_cast<std::size_t>(B.engram) * M * hy::kEngramRow, nullptr, nullptr}, b.engram_y};
                run(kEngramProduct, [&](bool link) { return launch_single<M>(card, p, s, link, false, {}, cfg.tune.own_rules); });
                run(kFlush, [&](bool link) { return streams::launch_hy_write(b.X, pending.a, pending.post_norm, pending.write, M, kDim, hy::kNormEps, s, link); });
                pending.a = nullptr;
                ngram::hy41::MixArgs m{};
                m.y = b.engram_y, m.bias = B.engram_bias, m.x = b.X, m.x_out = b.X, m.gate = B.engram_gate, m.hc_scale = B.engram_scale, m.pre_gamma = B.engram_gamma, m.step = pos;
                m.skip[0] = hy::kPadToken, m.skip[1] = m.skip[2] = m.skip[3] = -2;  // image and video tokens: not in a text
                m.eps = ngram::hy41::kEps, m.M = M;
                run(kEngramMix, [&](bool link) { return ngram::hy41::launch_mix(m, s, link); });
                hook(Part::kEngram, l);
            }
            // ---- attention
            step(B.mix_attn, B.attn_norm, b.write[0], {b.x, b.xq, b.xm});
            hook(Part::kBlockRead, l);
            const plain_attention::Layer layer = attention_layer(l);
            if (B.sparse) {
                run(kInput, [&](bool link) {
                    return launch_products<M>("input_sparse/joint", card, {Product{B.q_a, x, b.qa}, Product{B.kv_a, x, b.kv}, Product{B.gate, x, b.gate}, Product{B.index_k, x, b.index_k}, Product{B.index_proj, x, b.index_w}}, stage.stage_input, in_sparse, cfg.tune.input, s, link, early(kInput), cfg.tune.own_rules);
                });
            } else {
                run(kInput, [&](bool link) { return launch_products<M>("input_window/joint", card, {Product{B.q_a, x, b.qa}, Product{B.kv_a, x, b.kv}, Product{B.gate, x, b.gate}}, stage.stage_input, in_window, cfg.tune.input, s, link, early(kInput), cfg.tune.own_rules); });
            }
            const att::Layer own = fast_layer(l);
            const att::Index index = index_of(l);
            run(kHead, [&](bool link) {
                if (cfg.plain) return plain_attention::launch_head(layer, b.qa, b.kv, pos, b.rq, M, hy::kNormEps, s, link);
                return B.sparse ? att::launch_sparse_head(own, index, b.qa, b.kv, b.index_k, pos, b.rq, M, s, link) : att::launch_head(own, true, b.qa, b.kv, pos, b.rq, M, s, link);
            });
            if (quantised(B.q_b)) quantise(b.rq, b.rqq, b.rqm, hy::kQueryDim);
            if (B.sparse) run(kQuery, [&](bool link) { return launch_products<M>("query_sparse/joint", card, {Product{B.q_b, rq, b.q}, Product{B.index_q, rq, b.index_q}}, stage.stage_query, in_query, cfg.tune.query, s, link, early(kQuery), cfg.tune.own_rules); });
            else matrix(kQuery, B.q_b, rq, b.q, cfg.tune.q_b);
            const att::Output to{b.mq, b.mm, cfg.keep_f32 ? b.mid : nullptr};
            if (!cfg.plain) run(kAttention, [&](bool link) {
                if (B.sparse) {
                    att::SparseConfig c = sparse_config(M);
                    settle(card, M, "sparse/search", 0, 0, 0, &c.search);
                    settle(card, M, "sparse/hysparse", 0, 0, 0, &c.attention);
                    c.attention.link = pdl;
                    att::SparseWork work = b.sparse;
                    work.list = b.picked[l];
                    return att::launch_sparse<M>(own, index, b.q, b.index_q, b.index_w, b.gate, pos, c, work, to, s, link);
                }
                att::Config c = attention_config(M);
                settle(card, M, "window/window", 0, 0, 0, &c);
                c.link = pdl;
                return att::launch_window(own, b.q, b.gate, pos, M, c, b.attention, to, s, link);
            });
            else run(kAttention, [&](bool link) { return plain_attention::launch_attention(layer, b.q, b.gate, pos, M, cfg.max_pos, cfg.keep_f32 ? b.mid : nullptr, b.mq, b.mm, s, link); });
            matrix(kOutput, B.output, mid, b.y, B.sparse ? SingleSetting{} : cfg.tune.output);
            queue(b.y, B.post_attn_norm, b.write[0]);
            hook(Part::kAttention, l);
            // ---- feed-forward part
            const bool fine = quantised(B.gate_up) || (l > 0 && quantised(B.routed_down));
            step(B.mix_ffn, B.ffn_norm, b.write[1], {b.fx, fine ? b.fxq : nullptr, fine ? b.fxm : nullptr});
            hook(Part::kFfnRead, l);
            if (l == 0) {
                matrix(kDenseUp, B.gate_up, fx, b.gate_up);
                run(kActivation, [&](bool link) { return glue::launch_swiglu<std::int16_t>(b.gate_up, {b.hidden, quantised(B.down) ? b.hq : nullptr, quantised(B.down) ? b.hm : nullptr}, nullptr, 1, M, hy::kDenseDim, HUGE_VALF, s, link, trigger(kActivation)); });
                matrix(kDenseDown, B.down, hidden, b.y);
            } else {
                run(kFfnInput, [&](bool link) { return launch_products<M>("ffn/joint", card, {Product{B.routed_down, fx, b.latent}, Product{B.gate_up, fx, b.gate_up}, Product{B.router, fx, b.router}}, stage.stage_ffn, in_ffn, cfg.tune.ffn, s, link, early(kFfnInput), cfg.tune.own_rules); });
                ops::Pick p{};
                p.router = {b.router, B.router_bias, b.ids, b.gates, nullptr, M, hy::kExperts, hy::kTopK, hy::kTopK * M, hy::kRoutedScale, glue::RouterKind::kSigmoidBiasNorm};
                if (cfg.forcing) p.chosen = b.chosen_ids + static_cast<std::size_t>(l) * M * hy::kTopK;
                if (cfg.forcing) p.forced_ids = b.forced_ids + static_cast<std::size_t>(l) * M * hy::kTopK;
                if (cfg.forcing && cfg.forced_gates) p.forced_gates = b.forced_gates + static_cast<std::size_t>(l) * M * hy::kTopK;
                p.latent = b.latent, p.lq = b.lq, p.lm = b.lm, p.K = hy::kLatent;
                p.gate_up = b.gate_up, p.hidden = b.merged + hy::kLatent, p.width = hy::kSharedDim, p.hidden_stride = 2 * hy::kLatent;
                run(kPick, [&](bool link) { return ops::launch_pick(p, s, link, early(kPick)); });
                run(kExpertsUp, [&](bool link) {
                    if constexpr (kExactTests) if (exact) return launch_experts_f32<iqd::Format::kIQ2_XXS>(card, books.iq2_xxs, B.experts_gate_up, b.ids, b.latent, nullptr, b.up, s, link);
                    return launch_experts<M>(card, books, B.experts_gate_up, b.ids, ActQ16{b.lq, b.lm}, nullptr, b.up, nullptr, false, cfg.tune.up, s, link, early(kExpertsUp));
                });
                const bool inside = cfg.act_in_down && !cfg.keep_f32;
                if (!inside) run(kActivation, [&](bool link) {
                    return glue::launch_swiglu<std::int16_t>(b.up, {cfg.keep_f32 ? b.act_f32 : nullptr, b.aq, b.am}, b.ids, M * hy::kTopK, 1, hy::kExpertDim, hy::kClamp, s, link, trigger(kActivation));
                });
                void* sums = b.sums_down[l & 1];
                // The list comes from the top-k launch. It is complete when the launch in front of this one may start, if that one is a checkpoint
                run(kExpertsDown, [&](bool link) {
                    if constexpr (kExactTests) if (exact) return launch_experts_f32<iqd::Format::kIQ3_XXS>(card, books.iq3_xxs, B.experts_down, b.ids, b.act_f32, b.gates, b.merged, s, link);
                    if (inside) return launch_experts<M>(card, books, B.experts_down, b.ids, ActInside{b.up, hy::kClamp}, b.gates, b.merged, sums, !early(kExpertsUp), cfg.tune.down, s, link, early(kExpertsDown));
                    return launch_experts<M>(card, books, B.experts_down, b.ids, ActQ16{b.aq, b.am}, b.gates, b.merged, sums, !early(kActivation), cfg.tune.down, s, link, early(kExpertsDown));
                });
                if (quantised(B.merge)) quantise(b.merged, b.mgq, b.mgm, 2 * hy::kLatent);
                matrix(kMerge, B.merge, merged, b.y, cfg.tune.merge);
            }
            queue(b.y, B.post_ffn_norm, b.write[1]);
            hook(Part::kFfn, l);
        }
        // ---- output
        block = hy::kBlocks;
        step(w.mix_out, w.out_norm, nullptr, {b.x, quantised(w.output) ? b.xq : nullptr, quantised(w.output) ? b.xm : nullptr});
        hook(Part::kLastRead, hy::kBlocks);
        matrix(kLogits, w.output, x, b.logits);
        hook(Part::kLogits, hy::kBlocks);
        loop::Loop t{};
        t.logits = b.logits;
        t.M = M;
        t.V = hy::kVocab;
        t.params = b.params;
        t.state = b.state;
        t.tokens = b.tokens;
        t.work = b.work;
        t.embed = embed();
        t.ring = reinterpret_cast<loop::u64*>(ring);
        t.ring_mask = ring_mask;
        if (engram.server != nullptr) t.fault = engram.server->fault_word();
        loop::Config tail = loop::default_config(card, hy::kVocab, M);
        settle(card, M, "tail/loop", 0, hy::kVocab, 0, &tail);
        run(kTail, [&](bool link) { return loop::launch_tail(t, cfg.pipeline, tail, s, link); });
        if (e == cudaSuccess && capturing) {
            const int now = static_cast<int>(cfg.pipeline);
            if (captured < 0) graphs = bound, graph_sources = sources();
            captured = captured < 0 || now < captured ? now : captured;
        }
        hook(Part::kTail, hy::kBlocks);
        return e;
    }
};

using Decoder = DecoderOf<false>;

}  // namespace strata::cuda::sm120_v3::hy41_decoder
