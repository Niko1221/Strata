#pragma once
// dfly21_sm120.cuh — one draft step of DFly2.1, the draft model of Hy4.1-Flash, on the GPU, for NVIDIA Blackwell (sm_120 / sm_120a).
//
// 5 causal layers of 3072 values with the latent attention of Hy4.1 (32 heads, matrices per head, sink, gate), FFN 9216. The drafter has no context of its own: draft layer
// i reads the cache rows that layer 25, 29, 33, 37 or 41 of the main model wrote, at the places that this layer's index search picked for the last accepted token. The
// formulas follow the authors' published definition (Tencent AngelSpec, Apache 2.0).
//
//   Drafter d{};  ...                                      // addresses of the weights and of the main model's data, all in device memory; see the structs
//   d.s = make_scratch(memory, d.w.listed);                // scratch_bytes(listed) bytes at a multiple of 256, set to 0 once
//   const Plan p = make_plan(card, d);                     // once per number of drafts
//   launch_draft_step(d, p, stream, /*linked*/ true);      // between the commit of one main step and the first launch of the next
//
// TIME for 1 / 2 / 3 drafts: 0.52 / 0.58 / 0.62 ms on an RTX 5090, 1.17 / 1.28 / 1.35 ms on an RTX 5070. The number of drafts matters little, because all 641 MB of weights are read anyway.
// ACCEPTANCE on 24 texts that Hy4.1 (IQ2) wrote greedily, these kernels with the real weights: 1.58 / 1.86 / 1.98 tokens per step (prose 1.53, code 2.64, chat 2.08 with 3 drafts).
// 4 bits and the shortlist of 64K tokens cost 2% of that. Best use: always 3 drafts, then choose_rows() for the number of rows of the main step.
//
// POSITIONS. A = state->pos is the position of the newest token, which the main model has chosen but not processed. Slot k stands at A + k and drafts the token at A + k + 1.
// INPUT   state->pos, advance, window[4] (the newest token). Main::x, the input of the output matrix, and Main::picked, the lists of the step before: row advance - 1 of each
//         belongs to the last accepted token. The cache rows below A.
// OUTPUT  state->window[5 ..] and tokens[A + 1 ..]: the drafts, 1 to 3. list_ids, list_p [3][16]: what each draft was drawn from (DraftList of step_loop_sm120.cuh, width 16).
//         sure [3]: the product of the drafts' own probabilities at temperature 1 up to each draft, for choose_rows().
//         Behind the end of the text (state->done) nothing is written. Where no row of the step before counts, the drafts are -1, "no draft", and sure is 0: at A = 0, and with
//         advance = 0, which a main step leaves that has to be repeated.
//
// THE MAIN MODEL'S CACHE. The drafter's own rows go into rows A .. A + drafts - 1 of the same five layers. They are free: the main model writes a row before it reads it, and the
// rows of refused drafts are garbage anyway. So all rows that a slot sees lie in one place and are read by one function, hy41::detail::Row, which belongs to Task 25j's
// attention. If the format of the rows changes there, it changes here. The list of a slot is the main model's list plus, if needed, the group of 4 rows that the drafts begin.
//
// PDL: every kernel waits before it reads or writes anything that changes, then triggers. The exceptions are those of hy41_attention_sm120.cuh. One of them needs care: the
// partial kernel reads the prepared queries before its wait. They come from the key kernel, and store_kernel, which waits before it triggers, lies in between.

#include "dflash2_sm120.cuh"
#include "hy41_attention_sm120.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::cuda::sm120_v3::dfly21 {

namespace att = strata::cuda::sm120_v3::hy41;
namespace d2 = strata::cuda::sm120_v3::dflash2;
using d2::bf16;
using d2::Cutter;
using d2::Fmt;
using d2::Path;
using d2::Product;
using d2::Quantised;
using glue::load4;
using loop::SampleParams;
using loop::StepState;

constexpr int kLayers = 5, kDim = 3072, kWords = kDim / 4, kHeads = 32, kFfn = 9216, kQuery = 1024, kKv = att::kRowDim, kValues = kHeads * att::kValueDim;
constexpr int kFirst = kQuery + kKv + kValues;       // q_a, kv_a and the gate as one matrix
constexpr int kLow = 128, kNet = 2 * kDim;           // logit correction: rank, [gate | up] of its small network
constexpr int kTop = 16, kTile = 64, kMostDrafts = 3, kMostRows = 4;
constexpr int kListed = 512, kRowsPerPart = 32, kEntries = 520, kSplits = 4 * kEntries / kRowsPerPart;  // main model's list; rows per block of the attention; own list, padded to whole blocks
constexpr std::uint32_t kEmpty = 0xFFFFFFFFu;
constexpr float kEps = 1e-5f;
inline constexpr int kMainLayers[kLayers] = {25, 29, 33, 37, 41};

// ============================================================================
// Weights and memory
// ============================================================================
// Matrices: Q4_0 with Path::k4Bit, BF16 with Path::kFp32 (tests), rows x columns.
struct Layer {
    const std::uint8_t *first, *q_b, *o, *gate_up, *down;                      // 9792 x 3072: q_a_proj, kv_a_proj_with_mqa, linear_gate; 8192 x 1024; 3072 x 8192; 18432 x 3072: gate_proj, up_proj; 3072 x 9216
    const std::uint8_t *k_b, *v_b;                                             // BF16 [32][512][192], [32][256][512]: both parts of kv_b_proj, the keys transposed
    const float *norm_attn, *norm_ffn, *norm_post, *norm_q, *norm_c, *sink;    // [3072], [3072], [3072], [1024], [512], [32]
};
struct Weights {
    Path path;
    int layers;                                   // 5; tests may take fewer
    Layer layer[kLayers];
    const std::uint8_t* fusion;                   // eh_proj, 3072 x 6144
    const float *norm_e, *norm_h, *fuse[3];       // [3072]; fuse: gate, gate1, gate2
    const float* norm_final;
    const std::uint8_t* embedding;                // main model: BF16 [vocabulary][3072]
    const std::uint8_t* head;                     // first `listed` rows of the main model's output matrix
    const std::uint8_t *net_h, *net_e, *net_down; // logit correction: gate_proj, up_proj (6144 rows), split into the columns for the hidden state and for the token before, 3072 each; 128 x 3072
    const float *norm_net_h, *norm_net_e;         // hidden_norm, embed_norm
    const std::uint8_t* low_codes;                // out_proj in 4 bits, see split_low(): [listed][64]
    const __half* low_scale;                      // [listed][4]
    float slot_scale[kMostDrafts];
    const att::u64* freq;                         // [32], att::rope_table(1e7, ...)
    int listed, mask_id;                          // listed: tokens that can be drafted, a multiple of 256, at least 1024 and at most 262144
};
struct Main {  // what the main model's step leaves
    const float* x;                               // [M][3072]
    __half* cache[kLayers];                       // of layers kMainLayers, [cap][att::row_values(rows)]
    const std::uint32_t* picked[kLayers];         // [M][512]: groups of 4 rows, the own group last
    int cap;                                      // rows of a cache
    att::RowFormat rows = att::RowFormat::kFineRotary;
};
struct Scratch {
    float *u, *x, *h, *first, *q, *gate, *mid, *y, *ffn, *act;  // FP32; [4] rows of 3072, 3072, 3072, 9792, 8192, 8192, 8192, 3072, 18432, 9216; u: one row
    float *pair, *rq, *net_in, *token, *net_h, *net_e, *net_act, *low, *logits, *tile_max;  // 6144; [4][1024]; [4][3072]; 3072; [4][6144]; 6144; 3072; 128; [4][listed]; listed / 64
    Quantised pair8, h8, rq8, mid8, act8, net_in8, token8, net_act8;
    std::uint32_t* list;                          // [520]
    att::Work attention;
    d2::MadeFor made_for;                         // see fits()
};
inline Scratch make_scratch(void* memory, int listed, std::size_t* bytes = nullptr) {
    Scratch s{};
    s.made_for.listed = listed;
    Cutter c{static_cast<std::uint8_t*>(memory)};
    const std::size_t R = kMostRows;
    c.cut(s.u, kDim);
    for (float** p : {&s.x, &s.h, &s.y, &s.net_in}) c.cut(*p, R * kDim);
    c.cut(s.first, R * kFirst);
    for (float** p : {&s.q, &s.gate, &s.mid}) c.cut(*p, R * kValues);
    c.cut(s.ffn, R * 2 * kFfn);
    c.cut(s.act, R * kFfn);
    c.cut(s.pair, 2 * kDim);
    c.cut(s.rq, R * kQuery);
    for (float** p : {&s.token, &s.net_act}) c.cut(*p, kDim);
    c.cut(s.net_h, R * kNet);
    c.cut(s.net_e, kNet);
    c.cut(s.low, kLow);
    c.cut(s.logits, R * listed);
    c.cut(s.tile_max, listed / kTile);
    c.cut(s.pair8, 2 * kDim);
    for (Quantised* p : {&s.h8, &s.net_in8}) c.cut(*p, R * kDim);
    c.cut(s.rq8, R * kQuery);
    c.cut(s.mid8, R * kValues);
    c.cut(s.act8, R * kFfn);
    for (Quantised* p : {&s.token8, &s.net_act8}) c.cut(*p, kDim);
    c.cut(s.list, kEntries);
    c.cut(s.attention.query, att::query_words(kMostRows, kHeads));
    c.cut(s.attention.o, R * kHeads * kSplits * att::kLatent);
    c.cut(s.attention.ml, R * kHeads * kSplits);
    c.cut(s.attention.rhs, att::rhs_words(kMostRows, kHeads));
    if (bytes) *bytes = c.used;
    return s;
}
inline std::size_t scratch_bytes(int listed) {
    std::size_t n = 0;
    make_scratch(nullptr, listed, &n);
    return n;
}
struct Drafter {
    Weights w;
    Main m;
    Scratch s;
    int drafts;                                   // 1, 2 or 3
    StepState* state;
    const SampleParams* params;
    std::int32_t* tokens;                         // the whole text, may be nullptr
    std::int32_t* list_ids;                       // [3][16]
    float *list_p, *sure;                         // [3][16], [3]
};

// Host. out_proj, rows of 128 weights, in 4 bits: the numbers of Q4_0, but codes and scales apart. codes [rows][64]: weight i in nibble i, low nibble first; scale [rows][4].
// blocks: Q4_0, 18 bytes for 32 weights, 4 blocks per row.
inline void split_low(const std::uint8_t* blocks, std::size_t rows, std::uint8_t* codes, __half* scale) {
    for (std::size_t b = 0; b < rows * 4; ++b, blocks += 18) {
        std::memcpy(scale + b, blocks, 2);
        for (int i = 0; i < 16; ++i) {
            const auto code = [&](int k) { return k < 16 ? blocks[2 + k] & 15 : blocks[2 + k - 16] >> 4; };
            codes[16 * b + i] = static_cast<std::uint8_t>(code(2 * i) | code(2 * i + 1) << 4);
        }
    }
}// Host. kv_b_proj, BF16 [32][192 rows for the keys | 256 for the values][512], into k_b and v_b.
inline void split_kv_b(const std::uint16_t* kv_b, std::uint16_t* k_b, std::uint16_t* v_b) {
    for (int h = 0; h < kHeads; ++h) {
        const std::uint16_t* from = kv_b + static_cast<std::size_t>(h) * (att::kNope + att::kValueDim) * att::kLatent;
        for (int r = 0; r < att::kNope; ++r)
            for (int c = 0; c < att::kLatent; ++c) k_b[(static_cast<std::size_t>(h) * att::kLatent + c) * att::kNope + r] = from[static_cast<std::size_t>(r) * att::kLatent + c];
        std::memcpy(v_b + static_cast<std::size_t>(h) * att::kValueDim * att::kLatent, from + static_cast<std::size_t>(att::kNope) * att::kLatent, static_cast<std::size_t>(att::kValueDim) * att::kLatent * 2);
    }
}

// ============================================================================
// Entrance: token, mask and the main model's last hidden state
// ============================================================================
__device__ __forceinline__ float4 embedded(const std::uint8_t* table, int id, int word) {
    const uint2 e = reinterpret_cast<const uint2*>(table)[static_cast<std::size_t>(id) * kWords + word];
    return make_float4(bf16(e.x & 0xFFFFu), bf16(e.x >> 16), bf16(e.y & 0xFFFFu), bf16(e.y >> 16));
}
constexpr int kPieces = kWords / 256;  // float4 per thread in blocks of 256 threads
__device__ __forceinline__ int word_of(int i) { return static_cast<int>(threadIdx.x) + 256 * i; }

// Grid: 0: norm of the newest token's embedding, for the fusion; 1: norm of the hidden state; 2: norm of the embedding for the logit correction of slot 0. 256 threads.
template <int = 0>  // a template, so that several source files can include it
__global__ void pair_kernel(const std::uint8_t* table, const float* x, const StepState* state, const float* norm_e, const float* norm_h, const float* norm_net, glue::Out<std::int8_t> pair,
                                   glue::Out<std::int8_t> token) {
    __shared__ float chunk[glue::kMaxChunks];
    glue::enter<false>();
    const int part = static_cast<int>(blockIdx.x), id = state->window[loop::kPast];
    const std::size_t row = static_cast<std::size_t>(state->advance > 0 ? state->advance - 1 : 0) * kWords;
    const float* gamma = part == 0 ? norm_e : part == 1 ? norm_h : norm_net;
    float4 v[kPieces];
#pragma unroll
    for (int i = 0; i < kPieces; ++i) v[i] = part == 1 ? load4(x, row + word_of(i), true) : embedded(table, id, word_of(i));
    const float r = glue::inverse_rms<kPieces>(v, chunk, kDim / 128, kDim, kEps);
#pragma unroll
    for (int i = 0; i < kPieces; ++i) glue::emit4(part == 2 ? token : pair, (part == 1 ? kWords : 0) + word_of(i), glue::scale4(v[i], r, reinterpret_cast<const float4*>(gamma)[word_of(i)]), true);
}

// x = embedding + fuse[k] * u, h = norm * RMSNorm(x). One block per slot.
template <int = 0>  // a template, so that several source files can include it
__global__ void enter_kernel(const std::uint8_t* table, int mask_id, const StepState* state, const float* u, const float* fuse0, const float* fuse1, const float* fuse2, const float* gamma, float* x,
                                    glue::Out<std::int8_t> h) {
    __shared__ float chunk[glue::kMaxChunks];
    glue::enter<false>();
    const int slot = static_cast<int>(blockIdx.x), id = slot == 0 ? state->window[loop::kPast] : mask_id;
    const float4* fuse = reinterpret_cast<const float4*>(slot == 0 ? fuse0 : slot == 1 ? fuse1 : fuse2);
    float4 v[kPieces];
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
        const float4 e = embedded(table, id, word_of(i)), f = fuse[word_of(i)], a = load4(u, word_of(i), true);
        v[i] = make_float4(fmaf(f.x, a.x, e.x), fmaf(f.y, a.y, e.y), fmaf(f.z, a.z, e.z), fmaf(f.w, a.w, e.w));
        reinterpret_cast<float4*>(x)[slot * kWords + word_of(i)] = v[i];
    }
    const float r = glue::inverse_rms<kPieces>(v, chunk, kDim / 128, kDim, kEps);
#pragma unroll
    for (int i = 0; i < kPieces; ++i) glue::emit4(h, slot * kWords + word_of(i), glue::scale4(v[i], r, reinterpret_cast<const float4*>(gamma)[word_of(i)]), true);
}

// ============================================================================
// Around the attention
// ============================================================================
// From the rows of the first product. Grid: x = 0: norm of the input of q_b, 1 .. 4: the gate, without gaps between the rows; y = slot. 256 threads.
template <int = 0>  // a template, so that several source files can include it
__global__ void head_kernel(const float* first, const float* norm_q, glue::Out<std::int8_t> rq, float* gate) {
    __shared__ float chunk[glue::kMaxChunks];
    glue::enter<false>();
    const std::size_t slot = blockIdx.y, row = slot * (kFirst / 4);
    if (blockIdx.x == 0) {
        const float4 v[1] = {load4(first, row + threadIdx.x, true)};
        const float r = glue::inverse_rms<1>(v, chunk, kQuery / 128, kQuery, kEps);
        glue::emit4(rq, slot * (kQuery / 4) + threadIdx.x, glue::scale4(v[0], r, reinterpret_cast<const float4*>(norm_q)[threadIdx.x]), true);
        return;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const std::size_t w = (blockIdx.x - 1) * 512 + word_of(i);
        reinterpret_cast<float4*>(gate)[slot * (kValues / 4) + w] = load4(first, row + (kQuery + kKv) / 4 + w, true);
    }
}

// The slots' own cache rows, and the list that all slots share: who sees which row of it follows from the position. Grid: one block per slot, then one for the list. 160 threads.
constexpr int kStoreThreads = 160;
struct StoreArgs {
    const float *first, *norm_c;
    const att::u64* freq;
    const StepState* state;
    __half* cache;
    const std::uint32_t* picked;
    std::uint32_t* list;
    int drafts, cap;
};
template <att::RowFormat F>
__global__ void store_kernel(StoreArgs a) {
    __shared__ float chunk[glue::kMaxChunks];
    glue::enter<false>();
    const int slot = static_cast<int>(blockIdx.x), pos = a.state->pos, t = static_cast<int>(threadIdx.x);
    if (slot == a.drafts) {
        const std::size_t row = static_cast<std::size_t>(a.state->advance > 0 ? a.state->advance - 1 : 0) * kListed;
        const int own = pos > 0 ? (pos - 1) >> 2 : -1, last = (pos + a.drafts - 1) >> 2;
        for (int i = t; i < kEntries; i += kStoreThreads) {
            a.list[i] = i < kListed ? (own >= 0 ? a.picked[row + i] : kEmpty) : i == kListed && last != own ? static_cast<std::uint32_t>(last) : kEmpty;
        }
        return;
    }
    const int p = pos + slot, rotary = t - att::kLatent / 4;
    using Row = att::detail::Row<F>;
    float4 v[1] = {load4(a.first, (static_cast<std::size_t>(slot) * kFirst + kQuery) / 4 + t, t < kKv / 4)};
    const float r = glue::inverse_rms<1>(v, chunk, att::kLatent / 128, att::kLatent, kEps);
    if (p >= a.cap) return;                              // a queued step behind the end of the text
    if (rotary < 0) Row::store_latent(a.cache, p, t, glue::scale4(v[0], r, reinterpret_cast<const float4*>(a.norm_c)[t]));
    else if (rotary < att::kRope / 4) Row::store_rotary(a.cache, p, rotary, att::detail::rotate4(v[0], a.freq, rotary, p));
}

// ============================================================================
// Logit correction and choice, slot by slot
// ============================================================================
// Activation of the small network. Its product is the sum of the part for the hidden state, row `slot` of net_h, and the part for the token before.
template <int = 0>  // a template, so that several source files can include it
__global__ void net_kernel(const float* net_h, const float* net_e, int slot, glue::Out<std::int8_t> out) {
    glue::enter<false>();
    const std::size_t row = static_cast<std::size_t>(slot) * (kNet / 4);
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
        const int w = word_of(i);
        const float4 g = glue::add4(load4(net_h, row + w, true), load4(net_e, w, true)), u = glue::add4(load4(net_h, row + kWords + w, true), load4(net_e, kWords + w, true));
        glue::emit4(out, w, make_float4(g.x * glue::sigmoid(g.x) * u.x, g.y * glue::sigmoid(g.y) * u.y, g.z * glue::sigmoid(g.z) * u.z, g.w * glue::sigmoid(g.w) * u.w), true);
    }
}

// logits += scale * out_proj * low, one token per thread, and the largest result of every tile of 64 tokens. 256 threads.
template <int = 0>  // a template, so that several source files can include it
__global__ void correct_kernel(const std::uint8_t* codes, const __half* scales, const float* low, float scale, float* logits, int listed, float* tile_max) {
    __shared__ float4 l[kLow / 4];
    __shared__ float most[8];
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, token = static_cast<int>(blockIdx.x) * 256 + t;
    // Weights: on their way before the wait
    const uint4* c = reinterpret_cast<const uint4*>(codes) + static_cast<std::size_t>(token) * 4;
    const uint4 w[4] = {__ldcg(c), __ldcg(c + 1), __ldcg(c + 2), __ldcg(c + 3)};
    const uint2 s = __ldcg(reinterpret_cast<const uint2*>(scales) + token);
    glue::enter<false>();
    if (warp == 0) l[lane] = load4(low, lane, true);
    __syncthreads();
    const float block_scale[4] = {dense::half_bits(s.x), dense::half_bits(s.x >> 16), dense::half_bits(s.y), dense::half_bits(s.y >> 16)};
    float sum = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const std::uint32_t words[4] = {w[b].x, w[b].y, w[b].z, w[b].w};
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t four = words[i >> 1] >> (16 * (i & 1));
            const float4 v = l[8 * b + i];
            part = fmaf(static_cast<float>(static_cast<int>(four & 15u) - 8), v.x, part);
            part = fmaf(static_cast<float>(static_cast<int>(four >> 4 & 15u) - 8), v.y, part);
            part = fmaf(static_cast<float>(static_cast<int>(four >> 8 & 15u) - 8), v.z, part);
            part = fmaf(static_cast<float>(static_cast<int>(four >> 12 & 15u) - 8), v.w, part);
        }
        sum = fmaf(part, block_scale[b], sum);
    }
    const float y = fmaf(sum, scale, logits[token]);
    logits[token] = y;
    float m = y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
    if (lane == 0) most[warp] = m;
    __syncthreads();
    if (t < 4) tile_max[blockIdx.x * 4 + t] = fmaxf(most[2 * t], most[2 * t + 1]);
}

struct PickArgs {
    const float *logits, *tile_max;               // of this slot
    int listed, slot;
    const SampleParams* params;
    StepState* state;
    std::int32_t *tokens, *list_ids;
    float *list_p, *sure;
    const std::uint8_t* table;
    const float* norm_net;
    glue::Out<std::int8_t> token;                 // normalised embedding of the draft, for the next slot
};
// The 16 best tokens, the draft among them, and the input of the next slot's correction. One block of 256 threads.
template <int = 0>  // a template, so that several source files can include it
__global__ void pick_kernel(PickArgs a) {
    __shared__ d2::Key scratch[256], top[kTop];
    __shared__ float chances[kTop], chunk[glue::kMaxChunks];
    __shared__ int newest;
    glue::enter<false>();
    if (a.state->done != 0) return;                     // a queued step behind the end of the text
    const int count = a.listed / kTile, t = static_cast<int>(threadIdx.x), k = a.slot, pos = a.state->pos;
    if (pos < 1 || a.state->advance < 1) {              // no row of the last step counts, so there is nothing to draft from
        if (t == 0) a.state->window[loop::kPast + 1 + k] = -1, a.sure[k] = 0.0f;
        return;
    }
    d2::Key tiles[d2::kMaxTiles / 256];
#pragma unroll
    for (int i = 0; i < d2::kMaxTiles / 256; ++i) {
        const int at = t + 256 * i;
        tiles[i] = at < count ? loop::composite(loop::order_key(a.tile_max[at]), at) : static_cast<d2::Key>(static_cast<std::uint32_t>(~at));
    }
    d2::select16(tiles, scratch, top);
    const int tile = static_cast<int>(~static_cast<std::uint32_t>(top[t >> 4]));
    __syncthreads();                                    // everybody has read top
    const float4 v4 = reinterpret_cast<const float4*>(a.logits + static_cast<std::size_t>(tile) * kTile)[t & 15];
    const int id4 = tile * kTile + 4 * (t & 15);
    const d2::Key four[4] = {loop::composite(loop::order_key(v4.x), id4), loop::composite(loop::order_key(v4.y), id4 + 1), loop::composite(loop::order_key(v4.z), id4 + 2), loop::composite(loop::order_key(v4.w), id4 + 3)};
    d2::select16(four, scratch, top);
    if (t < 32) {                                       // as in walk_kernel of dflash2_sm120.cuh: lanes 0 .. 15 hold the candidates, best first
        const SampleParams p = *a.params;
        const bool live = t < kTop;
        const int token = live ? static_cast<int>(~static_cast<std::uint32_t>(top[t & 15])) : 0;
        const float v = live ? loop::key_value(static_cast<std::uint32_t>(top[t & 15] >> 32)) : -INFINITY;
        const loop::Purpose purpose = p.accept == loop::Accept::kRatio ? loop::Purpose::kDraft : loop::Purpose::kRace;
        const float noisy = live && p.inv_t > 0.0f ? fmaf(v, p.inv_t, loop::race_noise(p.seed, purpose, pos + k, token)) : v;
        const auto total = [](float x) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, o);
            return x;
        };
        float m = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        float w = live ? expf((v - m) * (p.inv_t > 0.0f ? p.inv_t : 1.0f)) : 0.0f, l = total(w);
        bool stays = live;
        if (p.inv_t > 0.0f && (p.p_on || p.k_on)) {     // the main model's top-p and top-k, on the 16 candidates
            if (live) chances[t & 15] = w / l;
            __syncwarp();
            const float mine = chances[t & 15], most = p.p_on ? static_cast<float>(p.top_p) * 5.421010862427522e-20f : 2.0f;  // 2^-64
            float in_front = 0.0f;
            int rank = 0;
            for (int i = 0; i < kTop; ++i) {
                const float other = chances[i];
                const bool larger = other > mine || (other == mine && i < t);
                in_front += larger ? other : 0.0f;
                rank += larger ? 1 : 0;
            }
            stays = live && (rank == 0 || (in_front < most && (!p.k_on || rank < p.top_k)));
            w = stays ? w : 0.0f;
            l = total(w);
        }
        loop::Best best{stays ? noisy : -INFINITY, stays ? t : -1};
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const loop::Best other{__shfl_xor_sync(0xFFFFFFFFu, best.v, o), __shfl_xor_sync(0xFFFFFFFFu, best.id, o)};
            if (loop::beats(other, best)) best = other;
        }
        const float w1 = live ? expf(v - m) : 0.0f, l1 = total(w1);
        if (live) {
            a.list_ids[k * kTop + t] = token;
            a.list_p[k * kTop + t] = p.inv_t > 0.0f ? w / l : t == best.id ? 1.0f : 0.0f;
        }
        if (t == best.id) {
            a.sure[k] = (k > 0 ? a.sure[k - 1] : 1.0f) * (w1 / l1);
            a.state->window[loop::kPast + 1 + k] = token;
            if (a.tokens != nullptr) a.tokens[pos + 1 + k] = token;
            newest = token;
        }
    }
    __syncthreads();
    if (a.norm_net == nullptr) return;                  // the last slot
    float4 e[kPieces];
#pragma unroll
    for (int i = 0; i < kPieces; ++i) e[i] = embedded(a.table, newest, word_of(i));
    const float r = glue::inverse_rms<kPieces>(e, chunk, kDim / 128, kDim, kEps);
#pragma unroll
    for (int i = 0; i < kPieces; ++i) glue::emit4(a.token, word_of(i), glue::scale4(e[i], r, reinterpret_cast<const float4*>(a.norm_net)[word_of(i)]), true);
}

// ============================================================================
// Host side
// ============================================================================
// How many rows the main step should take, 1 to 4, given sure[3] of a draft step with 3 drafts, for greedy text and for Accept::kSame. us[4]: time of a whole step with 1, 2, 3 and
// 4 rows, the draft step included, because it has already run. Draft k is taken to be accepted with probability sure[k - 1] ^ 3; the drafter is too sure of itself.
// Returns 0 for sampling with Accept::kRatio: there M must not depend on the drafts, or the text no longer follows the main model (see choose_rows() in dflash2_sm120.cuh).
// Use a fixed M then.
// The exponent is fitted on 48 texts that Hy4.1 (IQ2) wrote, 24 greedy ones and 24 at temperature 0.9. Between 2.4 and 4 the gain changes by at most 1%.
inline int choose_rows(const SampleParams& p, const float* sure3, const float* us) {
    if (p.inv_t > 0.0f && p.accept == loop::Accept::kRatio) return 0;
    float expected = 1.0f, best = 1.0f / us[0];
    int rows = 1;
    for (int k = 0; k < kMostDrafts; ++k) {
        expected += sure3[k] * sure3[k] * sure3[k];
        if (expected / us[k + 1] > best) best = expected / us[k + 1], rows = k + 2;
    }
    return rows;
}

// The kinds of launches, in their order. Plan::leave_out is for measurements and tests only.
enum class Part : int { kPair, kFusion, kEnter, kFirst, kHead, kQb, kKey, kStore, kPartial, kRest, kO, kLeave, kGateUp, kSwiGlu, kDown, kNext, kNetIn, kNetH, kLogits, kNetE, kNet, kNetDown, kCorrect, kPick, kCount };
constexpr int kFrontLaunches = 3, kLayerLaunches = 13;
struct Plan {
    Product fusion, first, q_b, o, gate_up, down, net_h, head, net_e, net_down;
    att::Config attention;
    unsigned leave_out = 0;  // bit i: skip the launches of kind i; the drafts are garbage then
    int first_launches = 1 << 30;  // tests only: stop behind so many launches. kFrontLaunches, then kLayerLaunches per layer (kFirst .. kNext), then the choice of the tokens
    bool keep_f32 = false;         // tests only: the attention also leaves its result in FP32, Scratch::mid
    mutable int failed = -1;       // the Part whose launch returned an error
};
inline int rows_of(const Drafter& d) { return d.drafts == 1 ? 1 : 4; }  // the matrix kernels take 1 or 4 rows. Rows that no slot uses hold anything

// Settings of the Q4_0 products, found by a search inside the whole captured step (test_bench.cu, --tune1 and --tune3): 4 to 5% faster on an RTX 5090 (BW_BIG) and 2 to 7% on an
// RTX 5070 (BW_SMALL) than q4::default_config(). BW_MID was not measured and keeps the defaults, as do the products that are not listed.
using PlanProduct = Product Plan::*;
struct Tuned { Tier tier; int rows; PlanProduct product; int lane_rows, groups, warps, split; };
inline constexpr Tuned kTuned[] = {
    {Tier::BW_BIG, 4, &Plan::gate_up, 4, 2, 4, 2},   {Tier::BW_BIG, 4, &Plan::head, 2, 1, 8, 1},     {Tier::BW_BIG, 4, &Plan::first, 4, 2, 4, 2},   {Tier::BW_BIG, 4, &Plan::o, 4, 1, 4, 2},
    {Tier::BW_BIG, 4, &Plan::down, 4, 2, 4, 4},      {Tier::BW_BIG, 4, &Plan::q_b, 4, 2, 4, 1},      {Tier::BW_BIG, 4, &Plan::net_e, 2, 1, 4, 1},   {Tier::BW_BIG, 4, &Plan::fusion, 2, 2, 2, 2},
    {Tier::BW_BIG, 1, &Plan::gate_up, 4, 1, 2, 1},   {Tier::BW_BIG, 1, &Plan::head, 2, 1, 8, 2},     {Tier::BW_BIG, 1, &Plan::first, 4, 1, 2, 1},   {Tier::BW_BIG, 1, &Plan::q_b, 4, 2, 4, 1},
    {Tier::BW_SMALL, 4, &Plan::gate_up, 4, 2, 4, 2}, {Tier::BW_SMALL, 4, &Plan::head, 2, 1, 2, 1},   {Tier::BW_SMALL, 4, &Plan::first, 4, 1, 4, 1}, {Tier::BW_SMALL, 4, &Plan::o, 4, 2, 4, 4},
    {Tier::BW_SMALL, 4, &Plan::down, 4, 2, 4, 2},    {Tier::BW_SMALL, 4, &Plan::net_e, 2, 1, 8, 1},  {Tier::BW_SMALL, 4, &Plan::fusion, 4, 2, 8, 1},
    {Tier::BW_SMALL, 1, &Plan::gate_up, 2, 1, 4, 1}, {Tier::BW_SMALL, 1, &Plan::head, 2, 1, 4, 1},   {Tier::BW_SMALL, 1, &Plan::first, 2, 1, 4, 1}, {Tier::BW_SMALL, 1, &Plan::o, 2, 1, 8, 4},
    {Tier::BW_SMALL, 1, &Plan::down, 2, 1, 4, 2},    {Tier::BW_SMALL, 1, &Plan::q_b, 4, 2, 8, 1},    {Tier::BW_SMALL, 1, &Plan::net_h, 2, 2, 8, 1}, {Tier::BW_SMALL, 1, &Plan::net_e, 2, 1, 4, 1}};

inline Plan make_plan(const Card& card, const Drafter& d) {
    Plan p;
    const auto product = [&](int M, int N, int K) {
        Product c;
        if (d.w.path == Path::kFp32) c.fp32 = dense::default_config<ActF32>(card, Fmt::BF16, M, N, K);
        else c.four = q4::default_config(card, q4::Format::Q4_0, M, N, K, 1, /*pdl=*/true, false);
        return c;
    };
    const int R = rows_of(d);
    p.fusion = product(1, kDim, 2 * kDim);
    p.first = product(R, kFirst, kDim);
    p.q_b = product(R, kValues, kQuery);
    p.o = product(R, kDim, kValues);
    p.gate_up = product(R, 2 * kFfn, kDim);
    p.down = product(R, kDim, kFfn);
    p.net_h = product(R, kNet, kDim);
    p.head = product(R, d.w.listed, kDim);
    p.net_e = product(1, kNet, kDim);
    p.net_down = product(1, kLow, kDim);
    for (const Tuned& e : kTuned) {
        if (d.w.path != Path::k4Bit || e.tier != card.tier || e.rows != R) continue;
        q4::Config& c = (p.*e.product).four;
        c.mma = false, c.exact_shape = false, c.batch = 1;
        c.rows = e.lane_rows, c.groups = e.groups, c.warps = e.warps, c.split = e.split;
    }
    p.attention = att::default_config(card, d.drafts);
    p.attention.rows = kRowsPerPart;
    p.attention.merge_launch = true;
    p.attention.value_units = 2;
    return p;
}

template <bool FP32>
inline cudaError_t multiply(const Weights& w, const Product& c, const std::uint8_t* matrix, const float* f, const Quantised& q, float* y, int M, int N, int K, cudaStream_t s, bool pdl) {
    if (w.path == Path::k4Bit) return q4::launch_as<q4::Format::Q4_0>(d2::dense_product(matrix, ActQ81{q.q, q.m}, y, M, N, K), c.four, s, pdl);
    if constexpr (FP32) return dense::launch_as<Fmt::BF16>(d2::dense_product(matrix, ActF32{f}, y, M, N, K), c.fp32, s, pdl);
    else return cudaErrorNotSupported;
}
inline glue::Out<std::int8_t> rows_out(const Weights& w, float* f, const Quantised& q, bool keep = false) {
    const bool four = w.path == Path::k4Bit;
    return {four && !keep ? nullptr : f, four ? q.q : nullptr, four ? q.m : nullptr};
}

#define DFLY21_TRY(kind, call)                                              \
    do {                                                                    \
        if (launched++ >= p.first_launches) return cudaSuccess;             \
        if ((p.leave_out >> static_cast<int>(Part::kind) & 1u) == 0) {      \
            const cudaError_t e_ = (call);                                  \
            if (e_ != cudaSuccess) {                                        \
                p.failed = static_cast<int>(Part::kind);                    \
                return e_;                                                  \
            }                                                               \
        }                                                                   \
    } while (0)

// Every entry asks here before it launches anything: do the settings of today fit the scratch memory? It was laid out for one number of listed tokens. Weights with another one need
// scratch memory of their own; with a larger one the head product would write past the end.
inline bool fits(const Drafter& d) {
    return d.s.made_for.listed == d.w.listed && d.w.listed % (4 * kTile) == 0 && d.w.listed >= kTop * kTile && d.w.listed <= d2::kMaxTiles * kTile && d.drafts >= 1 && d.drafts <= kMostDrafts &&
           d.w.layers >= 1 && d.w.layers <= kLayers;
}

template <bool FP32 = false>
inline cudaError_t launch_block(const Drafter& d, const Plan& p, cudaStream_t s, bool pdl) {
    if (!fits(d)) return cudaErrorInvalidValue;
    const Weights& w = d.w;
    const Scratch& t = d.s;
    const StepState* state = d.state;
    const int R = rows_of(d), D = d.drafts;
    const unsigned slots = static_cast<unsigned>(D);
    int launched = 0;
    const glue::Out<std::int8_t> h_out = rows_out(w, t.h, t.h8);
    const float *u = t.u, *first = t.first;
    const bool four = w.path == Path::k4Bit;
    DFLY21_TRY(kPair, launch(pair_kernel<>, dim3(3), dim3(256), 0, s, pdl, w.embedding, d.m.x, state, w.norm_e, w.norm_h, w.norm_net_e, rows_out(w, t.pair, t.pair8), rows_out(w, t.token, t.token8)));
    DFLY21_TRY(kFusion, multiply<FP32>(w, p.fusion, w.fusion, t.pair, t.pair8, t.u, 1, kDim, 2 * kDim, s, pdl));
    DFLY21_TRY(kEnter, launch(enter_kernel<>, dim3(slots), dim3(256), 0, s, pdl, w.embedding, w.mask_id, state, u, w.fuse[0], w.fuse[1], w.fuse[2], w.layer[0].norm_attn, t.x, h_out));
    att::Config c = p.attention;
    c.link = pdl;
    for (int i = 0; i < w.layers; ++i) {
        const Layer& l = w.layer[i];
        const att::Layer a{l.k_b, l.v_b, l.sink, l.norm_q, l.norm_c, w.freq, d.m.cache[i], d.m.cap, kHeads, d.m.rows};
        DFLY21_TRY(kFirst, multiply<FP32>(w, p.first, l.first, t.h, t.h8, t.first, R, kFirst, kDim, s, pdl));
        DFLY21_TRY(kHead, launch(head_kernel<>, dim3(5, slots), dim3(256), 0, s, pdl, first, l.norm_q, rows_out(w, t.rq, t.rq8), t.gate));
        DFLY21_TRY(kQb, multiply<FP32>(w, p.q_b, l.q_b, t.rq, t.rq8, t.q, R, kValues, kQuery, s, pdl));
        DFLY21_TRY(kKey, att::detail::launch_key(att::detail::KeyArgs<att::detail::NoSide>{{}, a, t.q, &state->pos, t.attention.query, D, false}, c.key_units, s, pdl));
        DFLY21_TRY(kStore, launch(d.m.rows == att::RowFormat::kFineRotary ? store_kernel<att::RowFormat::kFineRotary> : store_kernel<att::RowFormat::kFP16>, dim3(slots + 1), dim3(kStoreThreads), 0, s, pdl, StoreArgs{first, l.norm_c, w.freq, state, d.m.cache[i], d.m.picked[i], t.list, D, d.m.cap}));
        DFLY21_TRY(kPartial, (att::detail::launch_partial<kRowsPerPart, true>({d.m.cache[i], t.attention.query, &state->pos, t.attention.o, t.attention.ml, d.m.cap, kHeads, kSplits, false, t.list, 0}, d.m.rows, D, s, pdl)));
        DFLY21_TRY(kRest, att::detail::launch_rest(a, t.gate, D, kSplits, c, t.attention, four ? att::Output{nullptr, t.mid8.m, p.keep_f32 ? t.mid : nullptr, t.mid8.q} : att::Output{nullptr, nullptr, t.mid}, s));
        DFLY21_TRY(kO, multiply<FP32>(w, p.o, l.o, t.mid, t.mid8, t.y, R, kDim, kValues, s, pdl));
        DFLY21_TRY(kLeave, glue::launch_residual_norm(glue::ResidualNorm{t.x, t.y, nullptr, l.norm_post, l.norm_ffn, kDim, kEps}, h_out, D, s, pdl));
        DFLY21_TRY(kGateUp, multiply<FP32>(w, p.gate_up, l.gate_up, t.h, t.h8, t.ffn, R, 2 * kFfn, kDim, s, pdl));
        DFLY21_TRY(kSwiGlu, glue::launch_swiglu(t.ffn, rows_out(w, t.act, t.act8), nullptr, 1, D, kFfn, INFINITY, s, pdl));
        DFLY21_TRY(kDown, multiply<FP32>(w, p.down, l.down, t.act, t.act8, t.y, R, kDim, kFfn, s, pdl));
        const bool last = i + 1 == w.layers;
        DFLY21_TRY(kNext, glue::launch_residual_norm(glue::ResidualNorm{t.x, t.y, nullptr, nullptr, last ? w.norm_final : w.layer[i + 1].norm_attn, kDim, kEps}, last ? rows_out(w, t.h, t.h8, true) : h_out, D, s, pdl));
    }
    return cudaSuccess;
}

template <bool FP32 = false>
inline cudaError_t launch_select(const Drafter& d, const Plan& p, cudaStream_t s, bool pdl) {
    if (!fits(d)) return cudaErrorInvalidValue;
    const Weights& w = d.w;
    const Scratch& t = d.s;
    const int R = rows_of(d);
    int launched = kFrontLaunches + w.layers * kLayerLaunches;
    DFLY21_TRY(kNetIn, glue::launch_rmsnorm(t.h, w.norm_net_h, rows_out(w, t.net_in, t.net_in8), d.drafts, kDim, kEps, s, pdl));
    DFLY21_TRY(kNetH, multiply<FP32>(w, p.net_h, w.net_h, t.net_in, t.net_in8, t.net_h, R, kNet, kDim, s, pdl));
    DFLY21_TRY(kLogits, multiply<FP32>(w, p.head, w.head, t.h, t.h8, t.logits, R, w.listed, kDim, s, pdl));
    const float *net_h = t.net_h, *net_e = t.net_e, *low = t.low;
    for (int k = 0; k < d.drafts; ++k) {
        float* logits = t.logits + static_cast<std::size_t>(k) * w.listed;
        const bool last = k + 1 == d.drafts;
        DFLY21_TRY(kNetE, multiply<FP32>(w, p.net_e, w.net_e, t.token, t.token8, t.net_e, 1, kNet, kDim, s, pdl));
        DFLY21_TRY(kNet, launch(net_kernel<>, dim3(1), dim3(256), 0, s, pdl, net_h, net_e, k, rows_out(w, t.net_act, t.net_act8)));
        DFLY21_TRY(kNetDown, multiply<FP32>(w, p.net_down, w.net_down, t.net_act, t.net_act8, t.low, 1, kLow, kDim, s, pdl));
        DFLY21_TRY(kCorrect, launch(correct_kernel<>, dim3(static_cast<unsigned>(w.listed / 256)), dim3(256), 0, s, pdl, w.low_codes, w.low_scale, low, w.slot_scale[k], logits, w.listed, t.tile_max));
        DFLY21_TRY(kPick, launch(pick_kernel<>, dim3(1), dim3(256), 0, s, pdl,
                                 PickArgs{logits, t.tile_max, w.listed, k, d.params, d.state, d.tokens, d.list_ids, d.list_p, d.sure, w.embedding, last ? nullptr : w.norm_net_e, rows_out(w, t.token, t.token8)}));
    }
    return cudaSuccess;
}
#undef DFLY21_TRY

template <bool FP32 = false>
inline cudaError_t launch_draft_step(const Drafter& d, const Plan& p, cudaStream_t s, bool linked) {
    if (!fits(d)) return cudaErrorInvalidValue;
    if (!FP32 && d.w.path != Path::k4Bit) return cudaErrorNotSupported;
    const cudaError_t e = launch_block<FP32>(d, p, s, linked);
    return e == cudaSuccess ? launch_select<FP32>(d, p, s, linked) : e;
}

}  // namespace strata::cuda::sm120_v3::dfly21
