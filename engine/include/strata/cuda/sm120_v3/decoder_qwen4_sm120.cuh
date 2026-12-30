#pragma once
// decoder_qwen4_sm120.cuh — one decode step of Qwen4-35B-A3B on NVIDIA Blackwell, from the token to the next token, as one chain of launches that can be
// captured into a CUDA graph and replayed without the CPU. M = 1, 4 and 8.
//
// USAGE
//   Decoder d;  d.card = card;  d.weights = &weights;  d.books = books;  d.cfg = {...};
//   d.bind(memory);                                   // memory: Decoder::bytes(card, cfg) bytes of device memory
//   d.prepare(stream);                                // once: tables that follow from the weights
//   d.reset(params, first_token, stream);             // a new text
//   d.launch_step<1>(stream, linked);                 // capture this, once or several times per graph
//
// STATE. StepState (step_loop_sm120.cuh) says where the text stands; every kernel reads it after its wait. Caches are addressed by absolute position. The
// buffers are sized for kMaxRows tokens, so graphs for different M can share one state.
//
// PDL. Every kernel waits before it reads or writes anything that changes, and triggers behind that wait, with one exception: the first kernel of a read of the
// residual streams triggers first, which is safe because its successor waits before it reads anything but weights (streams_qwen4_sm120.cuh).
// So when any wait returns, everything launched before the kernel in front has completed as well.
//
// CACHE. Rows of keys and values and the keys of the index search are FP16 (Decoder) or FP8 (SmallDecoder). On real weights, up to 2051 tokens, FP8 rows change about 2%
// of the greedy tokens, FP16 rows none beyond rounding. Beyond 2048 tokens FP8 index keys also pick other rows (3 to 4% of the groups at 32K, Task 25h).

#include "chain_settle_sm120.hpp"
#include "iq1_sm120.cuh"
#include "linear_attention_sm120.cuh"
#include "mma16_sm120.cuh"
#include "ngram_fetch_sm120.cuh"
#include "ngram_qwen4_sm120.cuh"
#include "q5k_sm120.cuh"
#include "qwen4_moe_sm120.cuh"
#include "qwen4_weights.hpp"
#include "sparse_step_sm120.cuh"
#include "step_loop_sm120.cuh"
#include "streams_qwen4_sm120.cuh"
#include "xl_sm120.cuh"

#include <initializer_list>
#include <string>

namespace strata::cuda::sm120_v3::qwen4_decoder {

namespace qw = strata::qwen4;
namespace la = strata::cuda::sm120_v3::linear_attention;
namespace sp = strata::cuda::sm120_v3::sparse;

constexpr int kMaxRows = 8, kDim = qw::kHidden, kWide = 4 * kDim, kMid = 4096, kSparse = 10, kLinear = 30;
constexpr int kIndexed = 1664;  // rows of kv_index: k 512, v 512, index query 512, index key 128
constexpr int kTaps = 5;  // attention inputs of the layers 20, 24, 28, 32, 36, which the draft model reads
constexpr int tap_of(int layer) { return layer >= 20 && layer <= 36 && layer % 4 == 0 ? (layer - 20) / 4 : -1; }

struct Books {
    iq::Book iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s;
    iq1::Book iq1;
    std::int8_t iq4[16];
};
// Kinds of launches that can trigger before their own wait (Config::early, one bit each). The rule of the chain that allows it: every kernel waits before it reads
// anything that the chain writes. One kernel is an exception: the state update of the linear attention reads its state, written one step earlier, before its wait.
// So the output matrix and the tail always keep the safe order: when the wait behind them returns, everything of the step before has completed.
enum Kind : int { kReadAttention, kReadFfn, kInput, kState, kQuantise, kOutput, kAttend, kFront, kPick, kGateUp, kActivation, kDown, kNgram, kLastRead, kLogits, kTail, kKinds };
inline const char* kind_name(int k) {
    static const char* const names[] = {"reads, attention", "reads, feed-forward", "input projections", "state update", "quantiser", "output projections", "sparse attention", "front", "pick",
                                        "experts gate and up", "activation", "experts down", "n-gram layer", "last read", "output matrix", "tail"};
    return names[k];
}
struct Config {
    // Bit k: launches of Kind k trigger early, where such a variant exists. The output projections gain 40 us per token that way on the RTX 5070, nothing on the RTX 5090; the
    // activation only counts where it has a launch of its own. The others gain nothing or lose. Gate/up stays a checkpoint, which list_ready needs.
    std::uint32_t early = 1u << kActivation | 1u << kOutput;
    std::uint32_t skip = 0;   // bit k: leave the launches of Kind k out. Only to measure what they cost; the results are then meaningless
    int max_pos = 2040;        // tokens of a text; caches get 2 * kMaxRows spare rows
    bool fetch_ngram = true;   // false: somebody else writes Buffers::e, the 2048 n-gram values of every row, before the step
    loop::Pipeline pipeline = loop::Pipeline::kPlain;  // of the tail: greedy and plain temperature; others as loop::pipeline_for() says
    // M = 8, reads of the streams. false: separate steps with ActQ16, faster by 177 us per step on an RTX 5090 (3.3%) and 872 on an RTX 5070 (6.5%). true: the fused read, exact
    // to 1e-7, as with M = 1 and 4. LIMIT of the separate steps: a large channel takes the last digits of the 31 values that share its scale. In the real file norm weights
    // reach 14, so a normed channel reaches 630 at most (Task 25c), and the distribution stays right: mean KL 3.6e-8 with the reference's experts, 3.0e-8 with exact reads
    // (32 positions). With norm weights of 9000 and -7000, which no real file has, x was off by up to 6.4e-3 and the write weights by 2.2e-3.
    bool exact_reads = false;
    bool keep_floats = false;  // also write the FP32 values of what is quantised in front of the output projections (tests). With BF16 output projections the step does so by itself
    bool merged_down = true;   // ActQ16: experts down computes the activation from the results of gate/up itself; no launch and no buffer in between, same bits
    bool down_list_ready = true;  // experts down, ActQ16: load weights before the wait. The list is complete before the activation kernel in front may start
};
enum class ExpertAct : unsigned char { kQ16, kQ81, kF32 };  // activations of the routed experts: 26c's kernels, the pack's, the pack's
enum class SingleAct : unsigned char { kQ16, kQ81 };       // activations of the single matrices in Q4_K, Q5_K, Q6_K and IQ4_XS
enum class Part : unsigned char { kNgram, kAttentionRead, kAttention, kFfnRead, kExperts, kLastRead, kLogits, kTail };

struct Buffers {
    loop::StepState* state;
    std::int32_t* tokens;
    loop::SampleParams* params;
    loop::Work* work;
    float *H[2], *inject[2], *scratch;
    // reads of the streams in separate steps: normalised streams, products, RMS factors
    float *factor, *low, *wide;
    std::int16_t *nq, *lq;
    Q81Meta *nm, *lm;
    // attention part
    float *x, *tap[kTaps];
    std::int16_t* xq;  // like mq, oq, fq and aq: room for 16 bits, Q8_1 uses the first half
    Q81Meta* xm;
    float *proj, *kvi, *mid, *y_attn;
    std::int16_t* mq;
    Q81Meta* mm;
    sp::Work search1, search4, search8;  // of the sparse layers, for M = 1, 4 and 8
    void* search_memory[3];
    // feed-forward part
    float *fx, *router, *hidden, *scale, *gates, *y2, *up, *act, *routed;
    std::int32_t* ids;
    std::int32_t* forced;  // [layers][kMaxRows * 8]: experts that launch_step<..., true> takes instead of the router's choice; first id of a row below 0: its own choice
    std::int16_t *fq, *aq;  // room for 16 bits; Q8_1 uses the first half
    void* sums[2];          // workspaces of the experts down, in turn; any M may follow any other in them
    Q81Meta *fm, *am;
    // n-gram layer, last read, output
    float *e, *p, *ring_v, *ring_c, *kq, *cw, *logits;
    std::int16_t* oq;
    Q81Meta* om;
    unsigned long long* freq;
    // state of the layers
    sp::Layer cache[kSparse];  // cache rows, index keys and constants of the sparse layers
    la::State linear[kLinear];
};

// For measurements only: if set, it is called with the setting of a launch before the launch goes out, and may change it. `setting` points to what Setting names; format is the
// GGUF number of the weights and N the number of rows, 0 where there is no single matrix.
enum class Setting : int { kDense, kRows, kCores, kList, kExperts, kState, kReads, kSparse };  // dense::Config, q5k::Config, mma16::Config, iqd::Config, xl::Config, la::Config, streams::QwenConfig, sp::Work
inline void (*tune)(Setting what, std::uint32_t format, int N, void* setting) = nullptr;
// Settings that win inside this step where the default_config() of a kernel names another one, which had won in a chain of equal launches. Found and proven with tune.cu: pairs of
// A B B A and B A A B, both graphs captured anew, with the same step against itself as control (2026-12-28, 19:25; control at most 2 us, 8 on the RTX 5070 at M = 4). They hold for
// exactly the two cards that were measured, with 170 and with 48 SMs. Every other card gets none of them, only its own rows of chain_settings_sm120.hpp. Gains in us per step:
//   RTX 5090  M = 1: reads of the streams with 16 instead of 8 warps per block and 2 instead of 4 rows per warp -67, Q5_K output projections -3. All together -69 of 2306
//             M = 4: state update 16 x 8 lazy 4 instead of 16 x 4 lazy 8 -36, IQ4_XS query projection on the tensor cores with 4 instead of 8 warps -12,
//             gate and up of the experts with 6 warps per block and 2 blocks per SM -74 (Task 26c, with real windows of expert choices: -58). All together -123 of 3617
//   RTX 5070  M = 1: IQ4_XS input projections with 3 instead of 2 blocks per SM -15, reads with 4 values of x per warp -13, Q5_K output projections -13, Q6_K -10. Together -62 of 4851
//             M = 4: nothing held
// The rows of chain_settings_sm120.hpp (Task 30b), measured inside this step on each card. A card without rows keeps what it has.
inline void settle_from_table(const Card& card, int M, Setting what, std::uint32_t format, int N, void* setting) {
    const int K = format == qw::kQ8_0 ? (N == kWide ? streams::kQwenRank : kWide) : N == 2048 ? kMid : kDim;  // of a single matrix; Q8_0 only in the stream reads at M = 8
    const auto put = [&](const char* name, std::uint32_t f, int n, int k, auto* c) { chain::settle(card, {chain::Model::kQwen4, M, name, f, n, k}, c); };
    switch (what) {
        case Setting::kDense: return put("matrix/dense", format, N, K, static_cast<dense::Config*>(setting));
        case Setting::kRows: return put("matrix/q5k", format, N, K, static_cast<q5k::Config*>(setting));
        case Setting::kCores: return put("matrix/mma16", format, N, K, static_cast<mma16::Config*>(setting));
        case Setting::kList: return put("matrix/iqd", format, N, K, static_cast<iqd::Config*>(setting));
        case Setting::kExperts: return put(N == 2048 ? "experts_down/xl" : "experts_up/xl", format, N, N == 2048 ? 512 : kDim, static_cast<xl::Config*>(setting));  // format: iqd::Format, not the GGUF number
        case Setting::kState: return put("state/state", 0, 0, 0, static_cast<la::Config*>(setting));
        case Setting::kReads: return put(format == qw::kBF16 ? "last_read/reads" : "reads/reads", 0, 0, 0, static_cast<streams::QwenConfig*>(setting));
        case Setting::kSparse:
            put("sparse/search", 0, 0, 0, &static_cast<sp::Work*>(setting)->search);
            return put("sparse/selected", 0, 0, 0, &static_cast<sp::Work*>(setting)->attention);
    }
}
// Whether chain_settings_sm120.hpp holds rows for this card, measured with exactly this version of the decoder. false: the card runs on start values, right but not tuned; an engine
// can tell its user.
inline bool settings_measured(const Card& card) {
    if (!chain::rows_in_use(chain::Model::kQwen4)) return false;
    for (const chain::Row& r : chain::kRows) {
        if (r.launch.model == chain::Model::kQwen4 && r.sm_count == card.sm_count && r.vram_gb == card.vram_gb) return true;
    }
    return false;
}
inline unsigned settle_mask = ~0u;  // measurements only: bit i off = without setting i of settle()
inline void settle(const Card& card, int M, Setting what, std::uint32_t format, int N, void* setting) {
    const bool big = card.sm_count == 170, small = card.sm_count == 48;  // the RTX 5090 and the RTX 5070 themselves
    const auto on = [](int i) { return (settle_mask >> i & 1u) != 0; };
    if (M == 1 && big) {
        if (on(1) && what == Setting::kRows && format == qw::kQ5_K && N == 2048) static_cast<q5k::Config*>(setting)->warps = 4;
        if (on(2) && what == Setting::kReads) static_cast<streams::QwenConfig*>(setting)->down_rows = 2, static_cast<streams::QwenConfig*>(setting)->down_warps = 16;
    }
    if (M == 4 && big) {
        if (on(3) && what == Setting::kCores && format == qw::kIQ4_XS && N == 8192) static_cast<mma16::Config*>(setting)->warps = 4;
        if (on(0) && what == Setting::kState) {
            la::Config& c = *static_cast<la::Config*>(setting);
            c.rows_per_warp = 16, c.warps = 8, c.lazy = 4;
        }
        if (on(6) && what == Setting::kExperts && N == 1024) {
            xl::Config& c = *static_cast<xl::Config*>(setting);
            c.rows = 4, c.warps = 6, c.ctas = 2 * card.sm_count;
        }
    }
    if (M == 1 && small) {
        if (on(4) && what == Setting::kDense && format == qw::kQ6_K && N == 2048) static_cast<dense::Config*>(setting)->lane_rows = 1;
        if (on(5) && what == Setting::kRows && format == qw::kQ5_K && N == 2048) {
            q5k::Config& c = *static_cast<q5k::Config*>(setting);
            c.rows = 1, c.groups = 4, c.warps = 4;
        }
        if (on(7) && what == Setting::kList && N == 12288) static_cast<iqd::Config*>(setting)->ctas = 3 * card.sm_count;
        if (on(8) && what == Setting::kReads) static_cast<streams::QwenConfig*>(setting)->up_rows = 4;
    }
    settle_from_table(card, M, what, format, N, setting);
    if (tune) tune(what, format, N, setting);
}

// ============================================================================
// Single matrices: the setting per shape and format
// ============================================================================
struct Input {
    const float* f;
    const void* q;  // int16_t or int8_t
    const Q81Meta* meta;
};

template <class Act>
inline GroupedGemv<Act> single(const qw::Matrix& w, Act x, float* y, int M) {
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
// Only the instances for this M, so that a program that needs one M does not compile the others.
template <dense::Fmt F, int M, class Act>
inline cudaError_t launch_dense(const GroupedGemv<Act>& g, dense::Config c, cudaStream_t s, bool pdl) {
    c.fmt = F;
    c.plain = false;
    c.max_ctas = 0;
    return dense::launch_instance(dense::pick_rows<dense::PolicyOf<F, Act>, M>(c.fat_rows, c.ahead), g, c, s, pdl);
}
// The classes of cards for the rows below. A card between the two that were measured gets no row of either: only the kernels' own default_config().
enum class CardClass : unsigned char { kSmall, kMiddle, kBig };  // below 60 SMs, 60 to 139, 140 and more
inline CardClass class_of(const Card& card) { return card.sm_count >= 140 ? CardClass::kBig : card.sm_count >= 60 ? CardClass::kMiddle : CardClass::kSmall; }
// Measured with Q8_1 activations at M = 1 (Task 25b, SETTINGS_LIST.md); for ActQ16 a starting point.
template <class IntAct>
inline dense::Config dense_setting(const Card& card, dense::Fmt f, int M, int N, int K) {
    const auto make = [f](int warps, int split, int fat, int lanes, int ahead) {
        dense::Config c;
        c.fmt = f;
        c.warps = warps;
        c.split = split;
        c.fat_rows = fat;
        c.lane_rows = lanes;
        c.ahead = ahead;
        return c;
    };
    const bool big = class_of(card) == CardClass::kBig, middle = class_of(card) == CardClass::kMiddle;
    if (M == 1 && f == dense::Fmt::Q6_K && !middle) return N > 100000 ? (big ? make(4, 1, 4, 1, 1) : make(8, 1, 2, 1, 1)) : (big ? make(2, 2, 2, 1, 2) : make(8, 1, 2, 1, 1));
    if (M == 1 && f == dense::Fmt::IQ4_XS && big) return N == 12288 ? make(4, 2, 4, 2, 1) : make(4, 1, 2, 1, 2);
    if (f == dense::Fmt::BF16 || f == dense::Fmt::F32) return dense::default_config<ActF32>(card, f, M, N, K);
    return dense::default_config<IntAct>(card, f, M, N, K);
}
// The fastest known kernel per matrix and, for the dense and the pack's Q4_K kernels, its setting: Task 25b, SETTINGS_LIST.md of 2026-12-28 17:38, linked, L2 flushed. The other
// kernels find theirs in their own default_config().
// Task 30b's table names a kernel by its number here: do not change the order.
enum class SingleKernel : unsigned char { kDense, kRows, kCores, kPack, kList };  // dense_sm120, q5k_sm120, mma16_sm120, q4_sm120, iqd_sm120
struct KernelChoice { int kernel; };
struct SingleRow {
    bool big;  // measured on the RTX 5090, for cards of 140 SMs and more; else on the RTX 5070, for those below 60
    int M;
    bool q16;
    std::uint32_t type;
    int N, K;
    SingleKernel kernel;
    int v[7];  // kDense: warps, split, fat_rows, lane_rows, ahead. kPack: warps, split, rows, batch, groups, spread, blocks_per_sm
    bool mma;
};
inline constexpr SingleRow kSingles[] = {
    {true, 1, false, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {4, 1, 4, 1, 1, 0, 0}, false},  // 248.83 us
    {true, 1, true, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {4, 1, 4, 1, 1, 0, 0}, false},  // 248.83 us
    {true, 1, false, qw::kQ5_K, 12288, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 11.01 us
    {true, 1, true, qw::kQ5_K, 12288, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 11.35 us
    {true, 1, false, qw::kQ4_K, 12288, 2048, SingleKernel::kPack, {4, 1, 4, 1, 1, 0, 0}, false},  // 8.76 us
    {true, 1, true, qw::kQ4_K, 12288, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 9.07 us
    {true, 1, true, qw::kIQ4_XS, 12288, 2048, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 9.08 us
    {true, 1, false, qw::kIQ4_XS, 12288, 2048, SingleKernel::kDense, {4, 2, 4, 2, 1, 0, 0}, false},  // 8.52 us
    {true, 1, true, qw::kQ5_K, 8192, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 7.20 us
    {true, 1, false, qw::kQ5_K, 8192, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 7.31 us
    {true, 1, false, qw::kIQ4_XS, 8192, 2048, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 5.79 us
    {true, 1, true, qw::kIQ4_XS, 8192, 2048, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 5.92 us
    {true, 1, true, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 2, 2, 1, 2, 0, 0}, false},  // 4.48 us
    {true, 1, false, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 4, 2, 2, 2, 0, 0}, false},  // 4.36 us
    {true, 1, false, qw::kQ5_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 3.95 us
    {true, 1, true, qw::kQ5_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 4.01 us
    {true, 1, false, qw::kQ4_K, 2048, 4096, SingleKernel::kPack, {4, 2, 2, 1, 1, 0, 0}, false},  // 3.40 us
    {true, 1, true, qw::kQ4_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 3.38 us
    {true, 1, true, qw::kIQ4_XS, 2048, 4096, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 3.41 us
    {true, 1, false, qw::kIQ4_XS, 2048, 4096, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 3.24 us
    {true, 4, false, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {2, 1, 2, 2, 1, 0, 0}, false},  // 254.46 us
    {true, 4, true, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {4, 1, 2, 2, 1, 0, 0}, false},  // 260.10 us
    {true, 4, false, qw::kQ5_K, 12288, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 11.86 us
    {true, 4, true, qw::kQ5_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 13.65 us
    {true, 4, true, qw::kQ4_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 11.48 us
    {true, 4, false, qw::kQ4_K, 12288, 2048, SingleKernel::kPack, {4, 2, 2, 1, 1, 0, 0}, true},  // 10.03 us
    {true, 4, true, qw::kIQ4_XS, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 11.00 us
    {true, 4, false, qw::kIQ4_XS, 12288, 2048, SingleKernel::kDense, {4, 1, 2, 2, 2, 0, 0}, false},  // 9.71 us
    {true, 4, true, qw::kQ5_K, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 8.72 us
    {true, 4, false, qw::kQ5_K, 8192, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 8.10 us
    {true, 4, true, qw::kIQ4_XS, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 7.21 us
    {true, 4, false, qw::kIQ4_XS, 8192, 2048, SingleKernel::kDense, {4, 1, 4, 1, 1, 0, 0}, false},  // 6.61 us
    {true, 4, false, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 4, 2, 2, 1, 0, 0}, false},  // 5.31 us
    {true, 4, true, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 4, 2, 2, 1, 0, 0}, false},  // 6.14 us
    {true, 4, false, qw::kQ5_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 4.48 us
    {true, 4, true, qw::kQ5_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 6.76 us
    {true, 4, false, qw::kQ4_K, 2048, 4096, SingleKernel::kPack, {8, 2, 4, 1, 1, 0, 0}, false},  // 4.03 us
    {true, 4, true, qw::kQ4_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 6.03 us
    {true, 4, true, qw::kIQ4_XS, 2048, 4096, SingleKernel::kDense, {16, 8, 4, 2, 1, 0, 0}, false},  // 4.77 us
    {true, 4, false, qw::kIQ4_XS, 2048, 4096, SingleKernel::kDense, {4, 4, 4, 1, 1, 0, 0}, false},  // 3.76 us
    {true, 8, true, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {4, 1, 2, 2, 1, 0, 0}, false},  // 290.82 us
    {true, 8, false, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {2, 2, 2, 4, 1, 0, 0}, false},  // 269.82 us
    {true, 8, false, qw::kQ5_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 12.84 us
    {true, 8, true, qw::kQ5_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 14.21 us
    {true, 8, true, qw::kQ4_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 13.03 us
    {true, 8, false, qw::kQ4_K, 12288, 2048, SingleKernel::kPack, {6, 2, 2, 1, 1, 0, 0}, true},  // 10.66 us
    {true, 8, false, qw::kIQ4_XS, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 11.00 us
    {true, 8, true, qw::kIQ4_XS, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 12.22 us
    {true, 8, false, qw::kQ5_K, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 9.65 us
    {true, 8, true, qw::kQ5_K, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 9.83 us
    {true, 8, true, qw::kIQ4_XS, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 8.53 us
    {true, 8, false, qw::kIQ4_XS, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 8.04 us
    {true, 8, false, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 4, 2, 2, 1, 0, 0}, false},  // 6.61 us
    {true, 8, true, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {8, 8, 2, 4, 1, 0, 0}, false},  // 7.93 us
    {true, 8, false, qw::kQ5_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 6.61 us
    {true, 8, true, qw::kQ5_K, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 9.01 us
    {true, 8, true, qw::kQ4_K, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 9.24 us
    {true, 8, false, qw::kQ4_K, 2048, 4096, SingleKernel::kPack, {2, 2, 4, 1, 1, 0, 0}, false},  // 5.12 us
    {true, 8, true, qw::kIQ4_XS, 2048, 4096, SingleKernel::kDense, {4, 4, 2, 2, 2, 0, 0}, false},  // 7.96 us
    {true, 8, false, qw::kIQ4_XS, 2048, 4096, SingleKernel::kDense, {4, 2, 2, 1, 2, 0, 0}, false},  // 5.22 us
    {true, 8, true, qw::kQ8_0, 260, 8192, SingleKernel::kDense, {16, 16, 2, 2, 1, 0, 0}, false},  // 5.44 us
    {true, 8, true, qw::kQ8_0, 8192, 256, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 2.47 us
    {false, 1, false, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {4, 1, 1, 1, 1, 0, 0}, false},  // 658.69 us
    {false, 1, true, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {2, 1, 1, 1, 1, 0, 0}, false},  // 659.19 us
    {false, 1, true, qw::kQ5_K, 12288, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 27.82 us
    {false, 1, false, qw::kQ5_K, 12288, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 27.90 us
    {false, 1, false, qw::kQ4_K, 12288, 2048, SingleKernel::kPack, {8, 2, 4, 1, 4, 0, 0}, false},  // 22.53 us
    {false, 1, true, qw::kQ4_K, 12288, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 22.59 us
    {false, 1, true, qw::kIQ4_XS, 12288, 2048, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 21.44 us
    {false, 1, false, qw::kIQ4_XS, 12288, 2048, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 21.25 us
    {false, 1, false, qw::kQ5_K, 8192, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 18.72 us
    {false, 1, true, qw::kQ5_K, 8192, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 18.77 us
    {false, 1, true, qw::kIQ4_XS, 8192, 2048, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 14.20 us
    {false, 1, false, qw::kIQ4_XS, 8192, 2048, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 14.11 us
    {false, 1, false, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {8, 1, 2, 1, 1, 0, 0}, false},  // 11.33 us
    {false, 1, true, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 2, 4, 2, 1, 0, 0}, false},  // 11.50 us
    {false, 1, false, qw::kQ5_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 9.39 us
    {false, 1, true, qw::kQ5_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 9.54 us
    {false, 1, false, qw::kQ4_K, 2048, 4096, SingleKernel::kPack, {8, 1, 1, 0, 1, 2, 4}, false},  // 7.86 us
    {false, 1, true, qw::kQ4_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 8.10 us
    {false, 1, false, qw::kIQ4_XS, 2048, 4096, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 7.17 us
    {false, 1, true, qw::kIQ4_XS, 2048, 4096, SingleKernel::kList, {0, 0, 0, 0, 0, 0, 0}, false},  // 7.59 us
    {false, 4, true, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {2, 2, 2, 4, 1, 0, 0}, false},  // 668.66 us
    {false, 4, false, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {4, 1, 2, 1, 1, 0, 0}, false},  // 664.56 us
    {false, 4, true, qw::kQ5_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 30.21 us
    {false, 4, false, qw::kQ5_K, 12288, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 28.50 us
    {false, 4, false, qw::kQ4_K, 12288, 2048, SingleKernel::kPack, {2, 1, 2, 1, 1, 0, 0}, false},  // 23.62 us
    {false, 4, true, qw::kQ4_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 26.21 us
    {false, 4, false, qw::kIQ4_XS, 12288, 2048, SingleKernel::kDense, {8, 1, 4, 2, 1, 0, 0}, false},  // 22.56 us
    {false, 4, true, qw::kIQ4_XS, 12288, 2048, SingleKernel::kDense, {16, 1, 4, 4, 1, 0, 0}, false},  // 24.51 us
    {false, 4, true, qw::kQ5_K, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 21.73 us
    {false, 4, false, qw::kQ5_K, 8192, 2048, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 19.80 us
    {false, 4, true, qw::kIQ4_XS, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 18.97 us
    {false, 4, false, qw::kIQ4_XS, 8192, 2048, SingleKernel::kDense, {2, 1, 4, 1, 1, 0, 0}, false},  // 16.12 us
    {false, 4, false, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 1, 2, 2, 1, 0, 0}, false},  // 12.56 us
    {false, 4, true, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 1, 2, 2, 2, 0, 0}, false},  // 12.84 us
    {false, 4, false, qw::kQ5_K, 2048, 4096, SingleKernel::kRows, {0, 0, 0, 0, 0, 0, 0}, false},  // 10.94 us
    {false, 4, true, qw::kQ5_K, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 13.11 us
    {false, 4, true, qw::kQ4_K, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 11.53 us
    {false, 4, false, qw::kQ4_K, 2048, 4096, SingleKernel::kPack, {4, 1, 4, 1, 1, 0, 0}, false},  // 8.19 us
    {false, 4, true, qw::kIQ4_XS, 2048, 4096, SingleKernel::kDense, {4, 4, 4, 4, 1, 0, 0}, false},  // 10.60 us
    {false, 4, false, qw::kIQ4_XS, 2048, 4096, SingleKernel::kDense, {8, 2, 2, 2, 1, 0, 0}, false},  // 9.26 us
    {false, 8, false, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {4, 1, 2, 2, 1, 0, 0}, false},  // 679.17 us
    {false, 8, true, qw::kQ6_K, 248320, 2048, SingleKernel::kDense, {2, 1, 2, 4, 1, 0, 0}, false},  // 794.62 us
    {false, 8, false, qw::kQ5_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 30.12 us
    {false, 8, true, qw::kQ5_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 33.45 us
    {false, 8, false, qw::kQ4_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 24.99 us
    {false, 8, true, qw::kQ4_K, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 27.79 us
    {false, 8, false, qw::kIQ4_XS, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 24.32 us
    {false, 8, true, qw::kIQ4_XS, 12288, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 26.62 us
    {false, 8, false, qw::kQ5_K, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 21.62 us
    {false, 8, true, qw::kQ5_K, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 24.23 us
    {false, 8, true, qw::kIQ4_XS, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 19.77 us
    {false, 8, false, qw::kIQ4_XS, 8192, 2048, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 17.76 us
    {false, 8, true, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 2, 2, 4, 2, 0, 0}, false},  // 17.28 us
    {false, 8, false, qw::kQ6_K, 2048, 4096, SingleKernel::kDense, {4, 1, 2, 2, 2, 0, 0}, false},  // 13.24 us
    {false, 8, false, qw::kQ5_K, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 12.81 us
    {false, 8, true, qw::kQ5_K, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 14.37 us
    {false, 8, false, qw::kQ4_K, 2048, 4096, SingleKernel::kPack, {4, 4, 1, 0, 1, 0, 0}, true},  // 9.34 us
    {false, 8, true, qw::kQ4_K, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 13.72 us
    {false, 8, true, qw::kIQ4_XS, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 12.15 us
    {false, 8, false, qw::kIQ4_XS, 2048, 4096, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 10.86 us
    {false, 8, true, qw::kQ8_0, 260, 8192, SingleKernel::kDense, {4, 4, 2, 1, 2, 0, 0}, false},  // 7.89 us
    {false, 8, true, qw::kQ8_0, 8192, 256, SingleKernel::kCores, {0, 0, 0, 0, 0, 0, 0}, false},  // 3.97 us
};
// The row for this M, activation type and format that comes closest in size; a matrix with the same K goes first. Null for a card of the middle class.
inline const SingleRow* single_row(const Card& card, int M, bool q16, std::uint32_t type, int N, int K) {
    const SingleRow* best = nullptr;
    double off = 0.0;
    if (class_of(card) == CardClass::kMiddle) return nullptr;
    for (const SingleRow& r : kSingles) {
        if (r.big != (class_of(card) == CardClass::kBig) || r.M != M || r.q16 != q16 || r.type != type) continue;
        const double a = static_cast<double>(r.N) * r.K, b = static_cast<double>(N) * K, d = (a > b ? a / b : b / a) + (r.K == K ? 0.0 : 1000.0);
        if (!best || d < off) best = &r, off = d;
    }
    return best;
}
// With 16-bit activations chain_settings_sm120.hpp may name another kernel ("matrix/choice"). It then starts from its own setting, not from the numbers of the row; a kernel that does
// not exist for the format and M is refused before anything is launched.
// The setting of a matrix depends on the card, its shape and format and on M, never on links or triggers: another setting adds in another order, and with Q8_1 the last
// bit of a sum can change the text.
template <int M, class IntAct>
inline cudaError_t launch_single(const Card& card, const Books& books, const qw::Matrix& w, const Input& x, float* y, cudaStream_t s, bool pdl, bool early = false) {
    constexpr bool k16 = std::is_same<IntAct, ActQ16>::value;
    using Q = std::conditional_t<k16, std::int16_t, std::int8_t>;
    const SingleRow* row = single_row(card, M, k16, w.type, w.N, w.K);
    SingleKernel kernel = w.type == qw::kQ5_K || (k16 && w.type == qw::kQ4_K) ? SingleKernel::kRows : w.type == qw::kQ4_K ? SingleKernel::kPack : M == 1 && w.type == qw::kIQ4_XS ? SingleKernel::kList : SingleKernel::kDense;
    if constexpr (k16) {
        // 16-bit activations of several rows: the tensor cores win at many shapes, never with Q6_K, where the dense kernel is 1.7 times as fast
        if (M > 1 && row && row->kernel == SingleKernel::kCores && w.type != qw::kQ6_K && w.type != qw::kBF16) kernel = SingleKernel::kCores;
        KernelChoice k{static_cast<int>(kernel)};
        if (w.type != qw::kBF16) chain::settle(card, {chain::Model::kQwen4, M, "matrix/choice", w.type, w.N, w.K}, &k);
        kernel = static_cast<SingleKernel>(k.kernel);
    }
    const auto dense_config = [&](dense::Fmt f) {
        dense::Config c = dense_setting<IntAct>(card, f, M, w.N, w.K);
        if (row && row->kernel == SingleKernel::kDense) c.warps = row->v[0], c.split = row->v[1], c.fat_rows = row->v[2], c.lane_rows = row->v[3], c.ahead = row->v[4];
        settle(card, M, Setting::kDense, w.type, w.N, &c);
        if (early) c.order = dense::Order::kSolo;
        return c;
    };
    q5k::Config rows = q5k::default_config(card, M, w.N, w.K, 1, true, k16, w.type == qw::kQ4_K ? q5k::Format::kQ4_K : q5k::Format::kQ5_K);
    if (kernel == SingleKernel::kRows) settle(card, M, Setting::kRows, w.type, w.N, &rows);  // only where q5k runs
    rows.early_trigger = early;
    const auto g = single(w, IntAct{static_cast<const Q*>(x.q), x.meta}, y, M);
    if constexpr (M > 1 && k16) {
        if (kernel == SingleKernel::kCores) {
            const auto cores = [&](auto format) {
                constexpr mma16::Format F = decltype(format)::value;
                mma16::Config c = mma16::default_config(card, F, M, w.N, w.K, k16);
                settle(card, M, Setting::kCores, w.type, w.N, &c);
                c.early_trigger = early;
                if (F == mma16::Format::kIQ4_XS) mma16::set_levels(c, books.iq4);
                return mma16::launch_as<F, M>(g, c, s, pdl);
            };
            if (w.type == qw::kQ5_K) return cores(std::integral_constant<mma16::Format, mma16::Format::kQ5_K>{});
            if (w.type == qw::kQ4_K) return cores(std::integral_constant<mma16::Format, mma16::Format::kQ4_K>{});
            if (w.type == qw::kIQ4_XS) return cores(std::integral_constant<mma16::Format, mma16::Format::kIQ4_XS>{});
            return cudaErrorNotSupported;
        }
    }
    if (w.type == qw::kBF16) return launch_dense<dense::Fmt::BF16, M>(single(w, ActF32{x.f}, y, M), dense_config(dense::Fmt::BF16), s, pdl);
    if (w.type == qw::kQ6_K) return kernel == SingleKernel::kDense ? launch_dense<dense::Fmt::Q6_K, M>(g, dense_config(dense::Fmt::Q6_K), s, pdl) : cudaErrorNotSupported;
    if (w.type == qw::kQ5_K) return kernel == SingleKernel::kRows ? q5k::launch_m<M>(g, rows, s, pdl) : cudaErrorNotSupported;
    if constexpr (M == 1) {
        if (w.type == qw::kIQ4_XS && kernel == SingleKernel::kList) {
            iq::Book book;
            const cudaError_t e = iq::register_levels(books.iq4, &book);
            iqd::Config c = iqd::default_config(card, iqd::Format::kIQ4_XS, w.N, w.K, k16);
            settle(card, M, Setting::kList, w.type, w.N, &c);
            c.early_trigger = early;
            return e == cudaSuccess ? iqd::launch_as<iqd::Format::kIQ4_XS>(g, iqd::book_of(book), c, s, pdl) : e;
        }
    }
    if (w.type == qw::kIQ4_XS) {
        if (kernel != SingleKernel::kDense) return cudaErrorNotSupported;
        dense::Config c = dense_config(dense::Fmt::IQ4_XS);
        dense::set_levels(c, books.iq4);
        return launch_dense<dense::Fmt::IQ4_XS, M>(g, c, s, pdl);
    }
    if (w.type == qw::kQ4_K) {
        if constexpr (k16) {
            return kernel == SingleKernel::kRows ? q5k::launch_m<M, q5k::Format::kQ4_K>(g, rows, s, pdl) : cudaErrorNotSupported;
        } else {  // the pack's kernels, only those of the three shapes
            q4::Config c = q4::default_config<ActQ81>(card, q4::Format::Q4_K, M, w.N, w.K, 1, true, false);  // the same setting for every way to launch it, see above
            if (row && row->kernel == SingleKernel::kPack && (row->v[3] > 0 || row->mma)) {
                c.warps = row->v[0], c.split = row->v[1], c.rows = row->v[2], c.batch = row->v[3], c.groups = row->v[4], c.mma = row->mma;
                if (row->v[5]) c.spread = row->v[5], c.blocks_per_sm = row->v[6];
            }
            c.early_trigger = early;
            if (row && (c.batch > 0 || c.mma)) return q4::launch_rows(q4::pick_rows<q4::Q4K, M, false>(c, q4::Set::dense), g, c, s, pdl);  // launch_shape() has only the pack's own settings
            if (w.N == 12288) return q4::launch_shape<q4::Format::Q4_K, M, 12288, 2048, 1, false>(g, c, s, pdl);
            if (w.N == 8192) return q4::launch_shape<q4::Format::Q4_K, M, 8192, 2048, 1, false>(g, c, s, pdl);
            if (w.N == 2048) return q4::launch_shape<q4::Format::Q4_K, M, 2048, 4096, 1, false>(g, c, s, pdl);
        }
    }
    return cudaErrorNotSupported;
}

// ============================================================================
// Routed experts, M = 1, with the pack's kernels. Everything about them is in this section, so that other kernels can take its place.
// ============================================================================
template <iq::Format F, class Act>
inline cudaError_t launch_iq_list(const Card& card, const iq::Book& book, const GroupedGemv<Act>& g, cudaStream_t s, bool pdl, bool early) {
    if (book.format != F || g.M != 1) return cudaErrorInvalidValue;
    iq::Config c = iq::default_config(card, book, 1, g.N, g.K, g.experts.count, g.sum, std::is_same<Act, ActF32>::value);
    if (early) c.trigger = iq::Trigger::kStart;
    return iq::detail::launch_with(g, c, s, pdl, [](iq::Path path, int) -> iq::KernelFn {  // what the default settings for lists at M = 1 lead to
        using D = typename iq::detail::DecoderOf<F>::type;
        if (path == iq::Path::kRows) return iq::detail::iq_rows<D, Act, 1, false>;
        if constexpr (std::is_same<Act, ActF32>::value) return path == iq::Path::kDot ? iq::detail::iq_gemv<D, Act, false> : nullptr;  // where the staged rows do not fit into shared memory
        else return path == iq::Path::kWide ? iq::detail::iq_rows<D, Act, 1, true> : nullptr;
    });
}
template <class Act>
inline cudaError_t launch_experts(const Card& card, const Books& b, const qw::Experts& w, const std::int32_t* ids, Act x, const float* gate, float* y, bool down, cudaStream_t s, bool pdl, bool early = false) {
    GroupedGemv<Act> g{};
    g.experts = {w.ptr, ids, qw::kTopK};
    g.x = x;
    g.gate = down ? gate : nullptr;
    g.y = y;
    g.M = 1;
    g.N = w.N;
    g.K = w.K;
    g.shared_x = !down;
    g.sum = down;
    if (w.type == qw::kIQ2_XXS) return launch_iq_list<iq::Format::kIQ2_XXS>(card, b.iq2_xxs, g, s, pdl, early);
    if (w.type == qw::kIQ2_XS) return launch_iq_list<iq::Format::kIQ2_XS>(card, b.iq2_xs, g, s, pdl, early);
    if (w.type == qw::kIQ2_S) return launch_iq_list<iq::Format::kIQ2_S>(card, b.iq2_s, g, s, pdl, early);
    if (w.type == qw::kIQ3_XXS) return launch_iq_list<iq::Format::kIQ3_XXS>(card, b.iq3_xxs, g, s, pdl, early);
    if (w.type == qw::kIQ3_S) return launch_iq_list<iq::Format::kIQ3_S>(card, b.iq3_s, g, s, pdl, early);
    if (w.type == qw::kIQ1_M || w.type == qw::kIQ1_S) {
        const iq1::Format f = w.type == qw::kIQ1_M ? iq1::Format::kIQ1_M : iq1::Format::kIQ1_S;
        iq1::Config c = iq1::default_config(card, b.iq1, f, 1, w.N, w.K, qw::kTopK, down);
        if (early) c.trigger = iq1::Trigger::kStart;
        return iq1::launch(g, c, s, pdl);
    }
    return cudaErrorNotSupported;
}

// The same with ActQ16, for `tokens` tokens in one launch: ids and gates [tokens][8]. gate/up: x has a row per token, y a row per token and expert; down: x has a row per
// token and expert, y one per token. work: only for down. x = Activated{results of gate/up, 0}: down computes the activation itself.
using Activated = xl::Activated<ActQ16, xl::SwiGlu>;
template <iqd::Format F, class Act>
inline cudaError_t launch_xl(const Card& card, const iqd::Book& book, const GroupedGemv<Act>& g, int tokens, bool list_ready, void* work, cudaStream_t s, bool pdl, bool early) {
    xl::Config c = xl::default_config<Act>(card, F, g.N, g.K, g.experts.count, g.sum, tokens);
    settle(card, tokens, Setting::kExperts, static_cast<std::uint32_t>(F), g.N, &c);
    c.list_ready = list_ready;
    c.work = work;
    if (g.sum) c.work_size = xl::work_bytes(kDim, kMaxRows * qw::kTopK);
    c.early_trigger = early;
    return xl::launch_as<F>(g, book, c, s, pdl);
}
template <class Act>
inline cudaError_t launch_experts16(const Card& card, const Books& b, const qw::Experts& w, const std::int32_t* ids, Act x, const float* gate, float* y, void* work, bool list_ready, cudaStream_t s, bool pdl,
                                    bool early, int tokens = 1) {
    const bool down = work != nullptr;
    GroupedGemv<Act> g{};
    g.experts = {w.ptr, ids, tokens * qw::kTopK};
    g.x = x;
    g.gate = down ? gate : nullptr;
    g.y = y;
    g.M = 1;
    g.N = w.N;
    g.K = w.K;
    g.shared_x = !down;
    g.sum = down;
    if (w.type == qw::kIQ2_XXS) return launch_xl<iqd::Format::kIQ2_XXS>(card, iqd::book_of(b.iq2_xxs), g, tokens, list_ready, work, s, pdl, early);
    if (w.type == qw::kIQ2_XS) return launch_xl<iqd::Format::kIQ2_XS>(card, iqd::book_of(b.iq2_xs), g, tokens, list_ready, work, s, pdl, early);
    if (w.type == qw::kIQ2_S) return launch_xl<iqd::Format::kIQ2_S>(card, iqd::book_of(b.iq2_s), g, tokens, list_ready, work, s, pdl, early);
    if (w.type == qw::kIQ3_XXS) return launch_xl<iqd::Format::kIQ3_XXS>(card, iqd::book_of(b.iq3_xxs), g, tokens, list_ready, work, s, pdl, early);
    if (w.type == qw::kIQ3_S) return launch_xl<iqd::Format::kIQ3_S>(card, iqd::book_of(b.iq3_s), g, tokens, list_ready, work, s, pdl, early);
    if (w.type == qw::kIQ1_M) return launch_xl<iqd::Format::kIQ1_M>(card, iqd::book_of(b.iq1), g, tokens, list_ready, work, s, pdl, early);
    return cudaErrorNotSupported;
}

// ============================================================================
// The decoder
// ============================================================================
template <selected::Format F = selected::Format::FP16, search::KeyFormat KEYS = search::KeyFormat::FP16>
struct DecoderT {
    static constexpr selected::Format kCache = F;
    static constexpr search::KeyFormat kKeys = KEYS;
    using Model = sp::Qwen4<F, KEYS>;
    using Shape = typename Model::Shape;

    Card card;
    const qw::Weights* weights = nullptr;
    Books books{};
    Config cfg;
    ngram::HashSpec hash{};
    const std::uint8_t* ngram_table = nullptr;  // row 0, BF16, 256 bytes per row; device memory or mapped pinned memory
    std::uint64_t ngram_rows = 0;               // rows that the table really has
    const std::uint32_t* ngram_fault = nullptr;  // RowServer::fault_word() if the rows come from a host thread
    std::uint64_t* ring = nullptr;              // device address of the host's ring for the tokens, or null
    unsigned ring_mask = 0;
    Buffers b{};

    static int cap_of(int max_pos) { return (max_pos + 2 * kMaxRows + 3) / 4 * 4; }
    int cap() const { return cap_of(cfg.max_pos); }

    // What the last bind() laid out. reset() compares it with the settings of now: with another max_pos it would write behind its buffers.
    struct Layout {
        const void* memory = nullptr;
        std::size_t bytes = 0;
        int max_pos = 0;
        bool operator==(const Layout& o) const { return memory == o.memory && bytes == o.bytes && max_pos == o.max_pos; }
    };
    Layout bound{};
    // What a graph keeps from the moment of its capture, whatever is set here afterwards: the buffers, and the addresses that the host sets. SET ALL OF THEM BEFORE THE FIRST CAPTURE. A graph that
    // does not know the fault word, for example, goes on with missing table rows, and its tokens are wrong without a message.
    struct Kept {
        Layout layout{};
        const void *weights = nullptr, *embedding = nullptr, *ngram_table = nullptr, *ngram_fault = nullptr, *ring = nullptr;
        std::uint64_t ngram_rows = 0;
        unsigned ring_mask = 0;
        bool fetch_ngram = true;
        bool operator==(const Kept& o) const {
            return layout == o.layout && weights == o.weights && embedding == o.embedding && ngram_table == o.ngram_table && ngram_fault == o.ngram_fault && ring == o.ring && ngram_rows == o.ngram_rows &&
                   ring_mask == o.ring_mask && fetch_ngram == o.fetch_ngram;
        }
    };
    Kept kept_now() const { return {bound, weights, weights ? weights->embedding.data : nullptr, ngram_table, ngram_fault, ring, ngram_rows, ring_mask, cfg.fetch_ngram}; }
    bool prepared = false;  // since the last bind()
    bool started = false;   // reset() has run since the last prepare()

    // Lays the buffers out from `memory` on and returns the size. Everything starts at a multiple of 256 bytes. Behind every bind() comes a prepare(). For another max_pos: bytes(), bind() and
    // prepare() again, and new graphs, because a graph keeps the addresses that it was captured with.
    std::size_t bind(void* memory) {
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
        constexpr std::size_t R = kMaxRows;
        const std::size_t rows = static_cast<std::size_t>(cap());
        take(&b.state, 1);
        take(&b.tokens, rows + 16);
        take(&b.params, 1);
        take(&b.work, 1);
        for (int i = 0; i < 2; ++i) take(&b.H[i], R * kWide), take(&b.inject[i], R * 4);
        take(&b.scratch, streams::qwen_scratch_floats(kMaxRows));
        take(&b.nq, R * kWide);
        take(&b.nm, R * kWide / 32);
        take(&b.lq, R * streams::kQwenRank);
        take(&b.lm, R * streams::kQwenRank / 32);
        take(&b.factor, R * 4);
        take(&b.low, R * streams::kQwenDownRows);
        take(&b.wide, R * kWide);
        take(&b.x, R * kDim);
        for (float*& t : b.tap) take(&t, R * kDim);
        take(&b.xq, R * kDim);
        take(&b.xm, R * kDim / 32);
        take(&b.proj, R * 12288);
        take(&b.kvi, R * kIndexed);
        take(&b.mid, R * kMid);
        take(&b.mq, R * kMid);
        take(&b.mm, R * kMid / 32);
        take(&b.y_attn, R * kDim);
        constexpr std::size_t S = R * qw::kTopK;
        take(&b.fx, R * kDim);
        take(&b.fq, R * kDim);
        take(&b.fm, R * kDim / 32);
        take(&b.router, R * qw::kExperts);
        take(&b.hidden, R * 2 * qw::kExpertDim);
        take(&b.scale, R);
        take(&b.ids, S);
        take(&b.forced, qw::kLayers * S);
        take(&b.gates, S);
        take(&b.y2, R * kDim);
        take(&b.up, S * 2 * qw::kExpertDim);
        take(&b.act, S * qw::kExpertDim);
        take(&b.aq, S * qw::kExpertDim);
        take(&b.am, S * qw::kExpertDim / 32);
        take(&b.routed, R * kDim);
        for (void*& p : b.sums) take_bytes(&p, xl::work_bytes(kDim, static_cast<int>(S)));
        take(&b.e, R * kDim);
        take(&b.p, R * ngram::qwen4::kProduct);
        take(&b.ring_v, static_cast<std::size_t>(ngram::qwen4::kRing) * kDim);
        take(&b.ring_c, static_cast<std::size_t>(ngram::qwen4::kRing) * 4);
        take(&b.kq, kWide);
        take(&b.cw, 4 * kWide);
        take(&b.oq, R * kDim);
        take(&b.om, R * kDim / 32);
        take(&b.logits, R * qw::kVocab);
        take(&b.freq, 32);
        for (la::State& l : b.linear) at += (la::layout_state<la::Gdn>(&l, reinterpret_cast<void*>(at), 16, 32) + 255) / 256 * 256;
        // Last, because only these sizes depend on the format of the cache: all other addresses are the same for FP8 and FP16
        const auto search_room = [&](auto rows_per_step, sp::Work* w, void** at_memory) {
            constexpr int M = decltype(rows_per_step)::value;
            take_bytes(at_memory, sp::work_bytes<Model, M>(cap(), card));
            *w = sp::make_work<Model, M>(*at_memory, cap(), card);
        };
        search_room(std::integral_constant<int, 1>{}, &b.search1, &b.search_memory[0]);
        search_room(std::integral_constant<int, 4>{}, &b.search4, &b.search_memory[1]);
        search_room(std::integral_constant<int, 8>{}, &b.search8, &b.search_memory[2]);
        const std::size_t entries = static_cast<std::size_t>(sp::max_entries<Model>(cap()));
        for (sp::Layer& c : b.cache) {
            take_bytes(&c.k, 2 * rows * 256 * Shape::BYTES);
            take_bytes(&c.v, 2 * rows * 256 * Shape::BYTES);
            take(&c.ks, 2 * rows);
            take(&c.vs, 2 * rows);
            take(&c.raw, 16 * 128);
            take_bytes(&c.keys, entries * 128 * (KEYS == search::KeyFormat::FP16 ? 2 : 1));
            take(&c.key_scale, entries);
            c.cap = cap();
        }
        bound = {memory, static_cast<std::size_t>(at - first), cfg.max_pos};
        prepared = started = false;
        return bound.bytes;
    }
    static std::size_t bytes(const Card& card, const Config& c) {
        DecoderT d;
        d.card = card;
        d.cfg = c;
        return d.bind(nullptr);
    }

    // Every matrix of the weights against the formats that its launch can take: the first one that does not fit, in words for the user; empty: all are right. prepare() refuses the others. Some
    // matrices are read in one fixed format, whatever their type says; the others choose their kernel by type. Also the codebooks they need: a book in the slot of another format, or IQ4_XS
    // levels that are all zero, would compute rubbish without an error. A missing book is refused at the launch.
    std::string wrong_format() const {
        if (weights == nullptr) return "no weights";
        const qw::Weights& w = *weights;
        std::string why;
        const auto want = [&why](const char* name, int layer, const qw::Matrix& m, std::uint32_t type) {
            if (why.empty() && m.type != type) why = std::string(name) + (layer < 0 ? "" : " of layer " + std::to_string(layer)) + ": GGUF type " + std::to_string(m.type) + " instead of " + std::to_string(type);
        };
        const auto streams = [&why](const char* name, int layer, const qw::Matrix& down, const qw::Matrix& up) {  // one read takes both in the same format
            if (why.empty() && (down.type != up.type || (down.type != qw::kQ8_0 && down.type != qw::kBF16)))
                why = std::string(name) + (layer < 0 ? "" : " of layer " + std::to_string(layer)) + ": GGUF types " + std::to_string(down.type) + " and " + std::to_string(up.type) + " instead of twice 8 or twice 30";
        };
        bool iq4 = false;
        const auto among = [&why, &iq4](const char* name, int layer, std::uint32_t type, std::initializer_list<std::uint32_t> types) {
            iq4 = iq4 || type == qw::kIQ4_XS;
            for (const std::uint32_t t : types) if (t == type) return;
            if (why.empty()) why = std::string(name) + (layer < 0 ? "" : " of layer " + std::to_string(layer)) + ": no kernel for GGUF type " + std::to_string(type);
        };
        const auto matrix = [&among](const char* name, int layer, const qw::Matrix& m) { among(name, layer, m.type, {qw::kBF16, qw::kQ6_K, qw::kQ5_K, qw::kQ4_K, qw::kIQ4_XS}); };
        const auto experts = [&among](const char* name, int layer, const qw::Experts& m) {  // IQ1_S: only with ActQ81 or FP32 activations; the launch with ActQ16 refuses it
            among(name, layer, m.type, {qw::kIQ2_XXS, qw::kIQ2_XS, qw::kIQ2_S, qw::kIQ3_XXS, qw::kIQ3_S, qw::kIQ1_M, qw::kIQ1_S});
        };
        want("embedding", -1, w.embedding, qw::kBF16);
        matrix("output matrix", -1, w.output);
        want("key and value of the n-gram layer", -1, w.ngram.key_value, qw::kBF16);
        streams("last read of the streams", -1, w.out_down, w.out_up);
        for (int l = 0; l < qw::kLayers; ++l) {
            const qw::Layer& L = w.layer[l];
            streams("stream matrices in front of the attention", l, L.attn_down, L.attn_up);
            streams("stream matrices in front of the feed-forward part", l, L.ffn_down_read, L.ffn_up_read);
            if (L.linear) {
                want("beta and alpha", l, L.beta_alpha, qw::kBF16);
                matrix("q, k, v and gate", l, L.qkv_gate), matrix("output projection", l, L.ssm_out);
            } else {
                matrix("q and gate", l, L.q_gate), matrix("k, v and indexer", l, L.kv_index), matrix("output projection", l, L.attn_output);
            }
            experts("gate and up of the experts", l, L.gate_up), experts("down of the experts", l, L.down);
            want("router", l, L.router, qw::kF32);
            want("gate and up of the shared expert", l, L.shared_gate_up, qw::kQ8_0);
            want("down of the shared expert", l, L.shared_down, qw::kQ8_0);
        }
        const auto slot = [&why](const char* name, const iq::Book& book, iq::Format format) {
            if (why.empty() && book.table != nullptr && book.format != format) why = std::string("codebook ") + name + ": the book of another format";
        };
        slot("IQ2_XXS", books.iq2_xxs, iq::Format::kIQ2_XXS), slot("IQ2_XS", books.iq2_xs, iq::Format::kIQ2_XS), slot("IQ2_S", books.iq2_s, iq::Format::kIQ2_S);
        slot("IQ3_XXS", books.iq3_xxs, iq::Format::kIQ3_XXS), slot("IQ3_S", books.iq3_s, iq::Format::kIQ3_S);
        bool levels = false;
        for (const std::int8_t v : books.iq4) levels = levels || v != 0;
        if (why.empty() && iq4 && !levels) why = "the 16 levels of IQ4_XS are all zero";
        return why;
    }

    // Tables that follow from the weights; set weights and books before, and call it again for others. Synchronous. cudaErrorNotSupported: see wrong_format().
    cudaError_t prepare(cudaStream_t s) {
        prepared = started = false;
        if (!wrong_format().empty()) return cudaErrorNotSupported;
        unsigned long long f[32];
        sp::rope_table(qw::kRotaryBase, 32, f);
        cudaError_t e = cudaMemcpyAsync(b.freq, f, sizeof(f), cudaMemcpyHostToDevice, s);
        const qw::Ngram& n = weights->ngram;
        std::vector<float> k(kWide), q(kWide), c(kWide), w(4 * kWide), kq(kWide), cw(4 * kWide);
        const auto fetch = [&](std::vector<float>& to, const float* from) {
            if (e == cudaSuccess) e = cudaMemcpyAsync(to.data(), from, to.size() * 4, cudaMemcpyDeviceToHost, s);
        };
        fetch(k, n.norm_key);
        fetch(q, n.norm_query);
        fetch(c, n.norm_conv);
        fetch(w, n.conv);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) return e;
        ngram::qwen4::prepare(k.data(), q.data(), c.data(), w.data(), kq.data(), cw.data());
        int sparse = 0;
        for (const qw::Layer& L : weights->layer) {
            if (L.linear) continue;
            sp::Layer& y = b.cache[sparse++];
            float key_norm[128];
            e = cudaMemcpy(key_norm, L.index_k_norm, sizeof(key_norm), cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) return e;
            y.q_norm = L.q_norm, y.k_norm = L.k_norm, y.iq_norm = L.index_q_norm, y.ik_norm = L.index_k_norm, y.ik_bias = nullptr;
            y.freq = b.freq;
            y.key_norm = search::norm_bound(key_norm);
        }
        e = cudaMemcpyAsync(b.kq, kq.data(), kq.size() * 4, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.cw, cw.data(), cw.size() * 4, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = ngram::make_hash(&hash, 3, 8, 1, {n.multipliers, n.multipliers + 3}, {n.primes, n.primes + 16}, {n.offsets, n.offsets + 16}, n.eos, n.eos, nullptr, 0);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        // Until the first reset() the text counts as ended: a graph that is launched too early then draws no token and moves nothing.
        if (e == cudaSuccess) e = clear(loop::make_params(loop::Options{}), 0, 2, s);
        prepared = e == cudaSuccess;
        started = false;
        return e;
    }

    // A new text that starts with one token. Synchronous.
    // Sampling: greedy, temperature, top-k, top-p, min-p, and the same-token rule for drafts. Not yet: the repetition penalty (it needs Loop::last_pos, 1 MB with a reset per text) and the
    // ratio rule (it needs the probabilities of the drafts). cudaErrorInvalidValue, and nothing is changed, for these two and if the parameters need more than Config::pipeline: the step would
    // ignore them without a message. Set cfg.pipeline = loop::pipeline_for(params, qw::kVocab) before the steps are captured. The same if steps were captured with a smaller pipeline than
    // cfg.pipeline says now: see `captured`.
    // The same for settings that do not belong to the memory: cfg.max_pos (or whatever else changes the size) is not that of the last bind(), no prepare() since then, graphs captured with the
    // buffers of another bind() or with other values of what Kept lists, or a first token outside the vocabulary.
    // The text ends at Config::max_pos at the latest, whatever the parameters say: caches and tokens end there. Whoever writes Buffers::params without reset() has to see to all this.
    cudaError_t reset(loop::SampleParams params, std::int32_t token, cudaStream_t s) {
        if (params.penalty != 1.0f || params.accept == loop::Accept::kRatio) return cudaErrorInvalidValue;
        const int needs = static_cast<int>(loop::pipeline_for(params, qw::kVocab));
        if (needs > static_cast<int>(cfg.pipeline) || (captured >= 0 && needs > captured)) return cudaErrorInvalidValue;
        if (!prepared || cfg.max_pos != bound.max_pos || bytes(card, cfg) != bound.bytes || token < 0 || token >= qw::kVocab) return cudaErrorInvalidValue;
        if (captured >= 0 && !(captured_in == kept_now())) return cudaErrorInvalidValue;
        text_needs = needs;
        started = false;
        const cudaError_t e = clear(params, token, 0, s);
        started = e == cudaSuccess;
        return e;
    }

    // The part of reset() and prepare() that writes: a text that starts with one token. done: 0 running, 2 ended (see loop::StepState).
    cudaError_t clear(loop::SampleParams params, std::int32_t token, std::int32_t done, cudaStream_t s) {
        if (params.max_pos > bound.max_pos) params.max_pos = bound.max_pos;
        cudaError_t e = cudaMemsetAsync(b.work, 0, sizeof(loop::Work), s);
        const auto zero = [&](void* p, std::size_t bytes) {
            if (e == cudaSuccess) e = cudaMemsetAsync(p, 0, bytes, s);
        };
        // Only what the headers ask for. Caches, rings and keys are addressed by position, and nobody reads a row in front of the text or one that was not written.
        zero(b.search_memory[0], sp::work_bytes<Model, 1>(cap_of(bound.max_pos), card));
        zero(b.search_memory[1], sp::work_bytes<Model, 4>(cap_of(bound.max_pos), card));
        zero(b.search_memory[2], sp::work_bytes<Model, 8>(cap_of(bound.max_pos), card));
        for (void* p : b.sums) zero(p, xl::work_bytes(kDim, kMaxRows * qw::kTopK));
        for (const la::State& l : b.linear) zero(l.s, la::state_bytes<la::Gdn>(16, 32));
        loop::StepState st{};
        st.advance = done == 0 ? 1 : 0;
        st.done = done;
        for (std::int32_t& t : st.window) t = -1;
        st.window[loop::kPast] = token;
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.state, &st, sizeof(st), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.params, &params, sizeof(params), cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.tokens, &token, 4, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = loop::launch_embed(embed(), b.state, 1, s, false);
        return e == cudaSuccess ? cudaStreamSynchronize(s) : e;
    }

    // The smallest pipeline of the steps that were captured, as a number; -1: none yet. A graph keeps the pipeline that it was captured with. For a larger one, and
    // behind a bind() to other memory or with another size and behind any change of what Kept lists, destroy the graphs, set this to -1 and capture again.
    mutable int captured = -1;
    mutable Kept captured_in{};  // of the captured steps; launch_step() refuses to capture another one with other values
    // The pipeline that the parameters of the last reset() need. launch_step() refuses a smaller Config::pipeline, which would ignore them. For a smaller one: reset() first, then launch or capture.
    int text_needs = 0;

    loop::Embed embed() const { return {loop::EmbedFormat::BF16, weights->embedding.data, b.H[0], kDim, 4}; }

    // One read of the streams as five launches, both products with ActQ16. A channel of several thousand, which real models have, takes the last digits of the other 31 values
    // of its block: Task 25c measured 3.4e-5 of error in x on average with real values, 1.1e-4 at worst. See Config::exact_reads.
    template <int M, typename Q>
    cudaError_t launch_read_steps(const streams::QwenRead& r, const glue::Out<Q>& out, cudaStream_t s, bool pdl) const {
        const auto product = [&](const std::uint8_t* data, int N, int K, const ActQ16& x, float* y) {
            const GroupedGemv<ActQ16> g = single(qw::Matrix{data, qw::kQ8_0, N, K}, x, y, M);
            const SingleRow* row = single_row(card, M, true, qw::kQ8_0, N, K);
            if (row && row->kernel == SingleKernel::kCores) {
                mma16::Config c = mma16::default_config(card, mma16::Format::kQ8_0, M, N, K, true);
                settle(card, M, Setting::kCores, qw::kQ8_0, N, &c);
                return mma16::launch_as<mma16::Format::kQ8_0, M>(g, c, s, pdl);
            }
            dense::Config c = dense::default_config<ActQ16>(card, dense::Fmt::Q8_0, M, N, K);
            if (row && row->kernel == SingleKernel::kDense) c.warps = row->v[0], c.split = row->v[1], c.fat_rows = row->v[2], c.lane_rows = row->v[3], c.ahead = row->v[4];
            settle(card, M, Setting::kDense, qw::kQ8_0, N, &c);
            return launch_dense<dense::Fmt::Q8_0, M>(g, c, s, pdl);
        };
        cudaError_t e = streams::launch_qwen_norm(r.H, r.add, r.norm, b.factor, glue::Out<std::int16_t>{nullptr, b.nq, b.nm}, M, r.eps, s, pdl);
        if (e == cudaSuccess) e = product(r.down, streams::kQwenDownRows, kWide, ActQ16{b.nq, b.nm}, b.low);
        if (e == cudaSuccess) e = streams::launch_qwen_low(b.low, glue::Out<std::int16_t>{nullptr, b.lq, b.lm}, r.inject, M, s, pdl);
        if (e == cudaSuccess) e = product(r.up, kWide, streams::kQwenRank, ActQ16{b.lq, b.lm}, b.wide);
        return e == cudaSuccess ? streams::launch_qwen_mix(b.wide, r.H, r.norm, b.factor, out, M, s, pdl) : e;
    }

    struct NoHook {
        void operator()(Part, int) const {}
    };
    // Forced = true, for tests only: the experts come from Buffers::forced, their gates from the router's own scores.
    // One step. linked: the first kernel may start while the last one of the step before is still running. pdl = false: no link anywhere, for tests.
    // hook(part, layer) is called behind the launches of every part, also while a graph is captured.
    // M = 1, 4, 8. With M > 1 the drafts stand in StepState::window[5 ..] and tokens[pos + 1 ..] before the step. Steps of different M can follow each other in any
    // order on the same state.
    template <int M, ExpertAct A = ExpertAct::kQ16, SingleAct B = SingleAct::kQ16, bool Forced = false, class Hook = NoHook>
    cudaError_t launch_step(cudaStream_t s, bool linked, bool pdl = true, const Hook& hook = {}) const {
        static_assert(M == 1 || (M == 4 && A == ExpertAct::kQ16) || (M == 8 && A == ExpertAct::kQ16 && B == SingleAct::kQ16), "M = 1, M = 4 with ActQ16 for the routed experts, M = 8 with ActQ16 throughout");
        if (static_cast<int>(cfg.pipeline) < text_needs) return cudaErrorInvalidValue;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(s, &status) == cudaSuccess && status == cudaStreamCaptureStatusActive;
        if (capturing && captured >= 0 && !(captured_in == kept_now())) return cudaErrorInvalidValue;
        if (!prepared || (!capturing && !started)) return cudaErrorInvalidValue;  // no step before the first reset(); capturing is allowed, and such a graph draws nothing before it
        using IntAct = std::conditional_t<B == SingleAct::kQ16, ActQ16, ActQ81>;
        using SQ = std::conditional_t<B == SingleAct::kQ16, std::int16_t, std::int8_t>;
        SQ *xq = reinterpret_cast<SQ*>(b.xq), *mq = reinterpret_cast<SQ*>(b.mq), *oq = reinterpret_cast<SQ*>(b.oq);
        const qw::Weights& w = *weights;
        cudaError_t e = cudaSuccess;
        const auto early = [this, pdl](Kind k) { return pdl && (cfg.early >> k & 1u) != 0; };
        const auto run = [&e, this](Kind k, const auto& launch_it) {
            if (e == cudaSuccess && (cfg.skip >> k & 1u) == 0) e = launch_it();
        };
        const bool merged = A == ExpertAct::kQ16 && cfg.merged_down;
        // The list of the experts comes from pick. A launch between pick and down has to be a checkpoint (trigger after the own wait), or it may not be complete yet:
        // gate/up, or else the activation where it has a launch of its own.
        const bool list_ready = cfg.down_list_ready && !(early(kGateUp) && (merged || early(kActivation)));
        // ---- n-gram layer, as far as it needs only the token ids
        ngram::FetchArgs f{};
        f.hash = hash;
        f.table = ngram_table;
        f.table_rows = ngram_rows;
        f.step = &b.state->pos;
        f.e = b.e;
        f.M = M;
        if (M > 1) run(kTail, [&] { return loop::launch_embed(embed(), b.state, M, s, linked && pdl); });  // the tail before knew only the first row
        if (cfg.fetch_ngram) run(kNgram, [&] { return ngram::launch_fetch(ngram::RowFmt::BF16_128, f, s, M > 1 ? pdl : linked && pdl); });
        dense::Config product = ngram::qwen4::product_config(card, M);
        chain::settle(card, {chain::Model::kQwen4, M, "ngram/dense", qw::kBF16, w.ngram.key_value.N, w.ngram.key_value.K}, &product);
        run(kNgram, [&] { return launch_dense<dense::Fmt::BF16, M>(single(w.ngram.key_value, ActF32{b.e}, b.p, M), product, s, M > 1 || cfg.fetch_ngram ? pdl : linked && pdl); });

        float* H = b.H[0];
        int turn = 0;  // which inject buffer the next read writes
        streams::QwenResult pending{nullptr, nullptr, nullptr, nullptr};
        const auto read = [&](Kind kind, const qw::Matrix& down, const qw::Matrix& up, const float* norm, const auto& out, bool last) {
            streams::QwenRead r{H, pending, norm, down.data, up.data, b.scratch, last ? nullptr : b.inject[turn], M, qw::kNormEps};
            r.add.inject = pending.y != nullptr ? b.inject[turn ^ 1] : nullptr;
            streams::QwenConfig c = streams::default_config_qwen(card, down.type == qw::kBF16 ? dense::Fmt::BF16 : dense::Fmt::Q8_0, M);
            settle(card, M, Setting::kReads, down.type, 0, &c);
            c.link = pdl;
            c.early_trigger = !last && early(kind);
            turn ^= 1;
            if constexpr (M == 8) {
                if (!last && !cfg.exact_reads && down.type == qw::kQ8_0 && up.type == qw::kQ8_0) return launch_read_steps<M>(r, out, s, pdl);
            }
            return streams::launch_qwen_read(r, out, c, s, pdl);
        };
        using Q = std::conditional_t<A == ExpertAct::kQ81, std::int8_t, std::int16_t>;
        constexpr bool kF32 = A == ExpertAct::kF32;
        Q *fq = reinterpret_cast<Q*>(b.fq), *aq = reinterpret_cast<Q*>(b.aq);
        int linear = 0, sparse = 0;
        for (int l = 0; l < qw::kLayers; ++l) {
            const qw::Layer& L = w.layer[l];
            if (l == w.ngram.layer) {
                pending.inject = b.inject[turn ^ 1];
                run(kNgram, [&] { return streams::launch_qwen_add(H, pending, M, s, pdl); });
                ngram::qwen4::MixArgs a{b.p, H, b.H[1], b.kq, b.cw, b.ring_v, b.ring_c, nullptr, &b.state->pos, nullptr, ngram_fault, qw::kNormEps, M, pdl};
                run(kNgram, [&] { return ngram::qwen4::launch_mix(a, s, pdl); });
                H = b.H[1];
                pending = {nullptr, nullptr, nullptr, nullptr};
                hook(Part::kNgram, l);
            }
            // ---- attention
            float* x = tap_of(l) >= 0 ? b.tap[tap_of(l)] : b.x;
            const Input in{x, xq, b.xm}, mid{b.mid, mq, b.mm};
            // The output projection reads FP32 values if it is BF16. Of all inputs only these are not always written.
            const bool floats = cfg.keep_floats || (L.linear ? L.ssm_out : L.attn_output).type == qw::kBF16;
            run(kReadAttention, [&] { return read(kReadAttention, L.attn_down, L.attn_up, L.attn_norm, glue::Out<SQ>{x, xq, b.xm}, false); });
            hook(Part::kAttentionRead, l);
            if (L.linear) {
                run(kInput, [&] { return launch_single<M, IntAct>(card, books, L.qkv_gate, in, b.proj, s, pdl, early(kInput)); });
                const std::uint16_t* gates = reinterpret_cast<const std::uint16_t*>(L.beta_alpha.data);
                const la::Weights lw{L.conv, L.a, L.dt, L.ssm_norm, gates + 32 * kDim, gates, kDim, 0.08838834764831845f, 1e-6f, qw::kNormEps};
                const la::Input li{{b.proj, 12288}, {b.proj + 2048, 12288}, {b.proj + 4096, 12288}, {b.proj + 8192, 12288}, {x, kDim}, {}, {}, &b.state->pos};
                la::Config c = la::default_config<la::Gdn>(card, M);
                settle(card, M, Setting::kState, 0, 0, &c);
                if constexpr (B == SingleAct::kQ16) {
                    run(kState, [&] { return la::decode<la::Gdn, M>(lw, b.linear[linear], li, la::Output{floats ? b.mid : nullptr, mq, b.mm}, c, s, pdl); });
                } else {
                    act::QuantConfig quantise;
                    quantise.early_trigger = early(kQuantise);
                    run(kState, [&] { return la::decode<la::Gdn, M>(lw, b.linear[linear], li, b.mid, c, s, pdl); });
                    run(kQuantise, [&] { return act::launch_quantize(b.mid, mq, b.mm, M, kMid, s, pdl, quantise); });
                }
                run(kOutput, [&] { return launch_single<M, IntAct>(card, books, L.ssm_out, mid, b.y_attn, s, pdl, early(kOutput)); });
                ++linear;
            } else {
                run(kInput, [&] { return launch_single<M, IntAct>(card, books, L.q_gate, in, b.proj, s, pdl, early(kInput)); });
                run(kInput, [&] { return launch_single<M, IntAct>(card, books, L.kv_index, in, b.kvi, s, pdl, early(kInput)); });
                const sp::Input projected{b.proj, b.kvi, b.kvi + 512, b.kvi + 1024, b.kvi + 1536, nullptr, kIndexed, 0, 0};
                sp::Result to;
                to.f = floats ? b.mid : nullptr;
                to.meta = b.mm;
                if constexpr (B == SingleAct::kQ16) to.q16 = mq;
                else to.q8 = mq;
                sp::Work work = M == 1 ? b.search1 : M == 4 ? b.search4 : b.search8;
                work.search.pdl = work.attention.pdl = work.attention.pdl_merge = pdl;
                settle(card, M, Setting::kSparse, 0, 0, &work);
                run(kAttend, [&] { return sp::launch_step<Model, M>(b.cache[sparse], projected, &b.state->pos, work, to, s, pdl); });
                run(kOutput, [&] { return launch_single<M, IntAct>(card, books, L.attn_output, mid, b.y_attn, s, pdl, early(kOutput)); });
                ++sparse;
            }
            pending = {b.y_attn, nullptr, nullptr, nullptr};
            hook(Part::kAttention, l);
            // ---- feed-forward part
            run(kReadFfn, [&] { return read(kReadFfn, L.ffn_down_read, L.ffn_up_read, L.ffn_norm, glue::Out<Q>{b.fx, kF32 ? nullptr : fq, b.fm}, false); });
            hook(Part::kFfnRead, l);
            const float* router = reinterpret_cast<const float*>(L.router.data);
            const qwen4_moe::Front front{b.fx, router, router + static_cast<std::size_t>(qw::kExperts) * kDim, L.shared_gate_up.data,
                                         L.shared_gate_up.data + static_cast<std::size_t>(qw::kExpertDim) * qwen4_moe::kQ8Row, b.router, b.hidden, b.scale, M};
            run(kFront, [&] { return qwen4_moe::launch_front(front, s, pdl, early(kFront)); });
            run(kPick, [&] {
                qwen4_moe::Pick pick{b.router, b.hidden, L.shared_down.data, b.ids, b.gates, b.y2, M};
                if constexpr (Forced) pick.forced = b.forced + static_cast<std::size_t>(l) * kMaxRows * qw::kTopK;
                return qwen4_moe::launch_pick<Forced>(pick, s, pdl, early(kPick));
            });
            const glue::Out<Q> act = kF32 ? glue::Out<Q>{b.act, nullptr, nullptr} : glue::Out<Q>{nullptr, aq, b.am};
            run(kGateUp, [&] {
                if constexpr (kF32) return launch_experts(card, books, L.gate_up, b.ids, ActF32{b.fx}, nullptr, b.up, false, s, pdl, early(kGateUp));
                else if constexpr (A == ExpertAct::kQ81) return launch_experts(card, books, L.gate_up, b.ids, ActQ81{fq, b.fm}, nullptr, b.up, false, s, pdl, early(kGateUp));
                else return launch_experts16(card, books, L.gate_up, b.ids, ActQ16{fq, b.fm}, nullptr, b.up, nullptr, false, s, pdl, early(kGateUp), M);
            });
            if (!merged) run(kActivation, [&] { return glue::launch_swiglu(b.up, act, b.ids, M * qw::kTopK, 1, qw::kExpertDim, HUGE_VALF, s, pdl, early(kActivation) ? glue::Trigger::kEarly : glue::Trigger::kAfterWait); });
            run(kDown, [&] {
                if constexpr (kF32) return launch_experts(card, books, L.down, b.ids, ActF32{b.act}, b.gates, b.routed, true, s, pdl, early(kDown));
                else if constexpr (A == ExpertAct::kQ81) return launch_experts(card, books, L.down, b.ids, ActQ81{aq, b.am}, b.gates, b.routed, true, s, pdl, early(kDown));
                else if (merged) return launch_experts16(card, books, L.down, b.ids, Activated{b.up, 0.0f}, b.gates, b.routed, b.sums[l & 1], list_ready, s, pdl, early(kDown), M);
                else return launch_experts16(card, books, L.down, b.ids, ActQ16{aq, b.am}, b.gates, b.routed, b.sums[l & 1], list_ready, s, pdl, early(kDown), M);
            });
            pending = {b.routed, b.y2, b.scale, nullptr};
            hook(Part::kExperts, l);
        }
        // ---- output
        run(kLastRead, [&] { return read(kLastRead, w.out_down, w.out_up, w.out_norm, glue::Out<SQ>{b.x, oq, b.om}, true); });
        hook(Part::kLastRead, qw::kLayers);
        run(kLogits, [&] { return launch_single<M, IntAct>(card, books, w.output, Input{b.x, oq, b.om}, b.logits, s, pdl); });
        hook(Part::kLogits, qw::kLayers);
        loop::Loop t{};
        t.logits = b.logits;
        t.M = M;
        t.V = qw::kVocab;
        t.params = b.params;
        t.state = b.state;
        t.tokens = b.tokens;
        t.work = b.work;
        t.embed = embed();
        t.ring = reinterpret_cast<loop::u64*>(ring);
        t.ring_mask = ring_mask;
        t.fault = ngram_fault;
        loop::Config tail = loop::default_config(card, qw::kVocab, M);
        chain::settle(card, {chain::Model::kQwen4, M, "tail/loop", 0, qw::kVocab, 0}, &tail);
        run(kTail, [&] { return loop::launch_tail(t, cfg.pipeline, tail, s, pdl); });
        if (e == cudaSuccess && capturing) {
            const int now = static_cast<int>(cfg.pipeline);
            captured = captured < 0 || now < captured ? now : captured;
            captured_in = kept_now();
        }
        hook(Part::kTail, qw::kLayers);
        return e;
    }

};
using Decoder = DecoderT<>;                                                                  // FP16 rows and keys
using SmallDecoder = DecoderT<selected::Format::FP8, search::KeyFormat::FP8>;  // half the memory per token of context, less exact

}  // namespace strata::cuda::sm120_v3::qwen4_decoder
