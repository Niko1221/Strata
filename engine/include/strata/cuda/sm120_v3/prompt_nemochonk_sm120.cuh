#pragma once
// prompt_nemochonk_sm120.cuh — NemoChonk-Nano-95B-A7B reads a prompt in blocks of many tokens, for the decoder of decoder_nemochonk_sm120.cuh on NVIDIA Blackwell.
// The counterpart of prompt_qwen4_sm120.cuh, with the same calls.
//
// USAGE
//   Decoder d; ... d.bind(memory); d.prepare(stream);                 // as for decoding, cfg.max_pos large enough for prompt and answer
//   Prompt<Decoder> p; p.d = &d; p.block = default_block(card); p.link = true;   // most tokens per block: 1024 or 512, or any other number up to kMaxBlock = 1024
//   p.bind(memory2);                                                  // Prompt::bytes(d, block) bytes, 256-byte aligned. Set block, cfg.max_pos and card before; behind it they must stay
//   p.prepare(stream);                                                // once: zeroes the work buffers
//   p.start(params, tokens, count, stream);                           // a new text: clears the decoder's state and uploads the tokens
//   for (int at = 0; at < count; at += m) p.launch_block(at, m = min(block, count - at), at + m == count, stream);
//   // A block reads d.b.tokens[first ..]. To go on with blocks behind steps of the decoder (the next turn of a conversation), write the new tokens there first: every step
//   // leaves tokens of its own behind its position.
//   p.launch_finish(count, stream);                                   // chooses the first new token; from here on d.launch_step<M>() goes on as always
//
// DRAFT LAYER (nemo_draft_sm120.cuh, Task 25k). Its cache needs the main model's state behind output_norm for every token of the prompt. Set p.states = true: then every block leaves
// them in p.b.states, FP32 [M][3072], until the next block, and the caller launches behind each block
//   drafter.launch_prompt(p.b.states, at, at + m == count ? m - 1 : m, stream, pdl);      // not with 0 tokens
// The last token of the prompt has no successor yet: its state stands in d.b.x, where the first step with drafts looks for it. Call drafter.reset() behind p.start(). states = false:
// no such launch, the draft layer cannot follow on this prompt.
//
// PROVEN ON THE RTX 5090 ONLY (170 SMs). It runs on the RTX 5070 too and refuses nothing there, but it is NOT PROVEN there: the file does not fit on that card, and with artificial weights
// behind more than 2048 tokens one of the lab's checks failed. In 3 of 10 texts a kind of state was 2.1 to 6.0 times as far from single steps as the decoder's own steps of 4 are, 2 allowed.
// What is known: in the case that was examined the index search picked other rows whose scores lie close together, and with the same rows picked the logits agree. See HANDOFF_REPORT.md.
//
// STATE. There is none of its own. A block writes the decoder's cache rows, index keys, linear-attention states and tokens, and leaves them as single steps would, up to rounding.
// The position of a block stands in a word of its own (`pos`), StepState changes only in launch_finish(). Blocks may have any length from 1 to `block`, in any order of lengths.
// M IS THE NUMBER OF VALID TOKENS: never fill up the last block of a prompt. A block cannot simply be launched again at the same position: it has moved the linear-attention
// states on. To repeat one, put the decoder's memory back first.
//
// MEMORY. The first volatile_bytes() of the working memory need no content between two blocks; the tests fill them with NaN. Behind them lie the work buffers that prepare()
// zeroes. Rows behind M and cache rows behind the prompt are never read.
// PDL: with `link` every launch is linked to the one in front of it. Every kernel waits before it reads what the chain writes.
#include "block_step_sm120.cuh"
#include "decoder_nemochonk_sm120.cuh"
#include "linear_attention_prefill_sm120.cuh"
#include "prompt_act_sm120.cuh"
#include "prompt_bf16_sm120.cuh"
#include "prompt_experts_sm120.cuh"
#include "prompt_list_sm120.cuh"
#include "prompt_matrix_sm120.cuh"
#include "prompt_router_nemochonk_sm120.cuh"

namespace strata::cuda::sm120_v3::nemochonk_prompt {

namespace nd = nemochonk_decoder;
namespace la = linear_attention;
namespace ops = nemochonk_ops;
namespace pr = prompt;
using nd::kDim;
using nd::kHeadsDim;
using nd::kWide;

namespace detail {

template <int = 0>
__global__ void set_word_kernel(std::int32_t* to, std::int32_t value) {
    pdl_wait_fence_trigger();  // completion is not transitive: every kernel of a linked chain waits
    *to = value;
}

// The embedding of tokens[pos .. pos + M - 1], BF16 rows, into all three streams. Grid: 3 x M, 256 threads with 4 values each.
template <int = 0>
__global__ void embed_kernel(const std::uint16_t* table, const std::int32_t* tokens, const std::int32_t* pos, float* H) {
    pdl_wait_fence_trigger();
    const int m = static_cast<int>(blockIdx.y), at = 4 * static_cast<int>(256 * blockIdx.x + threadIdx.x);
    const std::int32_t id = tokens[*pos + m];
    const uint2 v = *reinterpret_cast<const uint2*>(table + static_cast<std::size_t>(id) * kDim + at);
    const float4 x = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000u));
#pragma unroll
    for (int s = 0; s < nc::kStreams; ++s) *reinterpret_cast<float4*>(H + static_cast<std::size_t>(m) * kWide + s * kDim + at) = x;
}

// StepState as it would stand in front of the step that reads the last token of the prompt: that step's tail then finds everything in place.
// It does not wait: only for launches without PDL, as launch_finish() does it.
template <int = 0>
__global__ void finish_kernel(loop::StepState* state, const std::int32_t* tokens, std::int32_t count) {
    loop::StepState s{};
    s.pos = count - 1;
    s.advance = 1;
    for (int i = 0; i < loop::kPast + 8; ++i) {
        const int p = count - 1 - loop::kPast + i;
        s.window[i] = p >= 0 && p < count ? tokens[p] : -1;
    }
    for (std::int32_t& slot : s.slot) slot = count - 1;
    *state = s;
}

// For tests, behind the choice of the router: given experts (ascending) with the weights that their own scores give them. A row whose first id is below 0 keeps its choice.
template <int = 0>
__global__ void force_kernel(const std::int32_t* want, const float* logits, std::int32_t* ids, float* gates) {
    pdl_wait_fence_trigger();
    const std::size_t row = blockIdx.x;
    const int t = static_cast<int>(threadIdx.x);
    want += row * nc::kTopK;
    if (want[0] < 0) return;
    const bool live = t < nc::kTopK;
    const int id = live ? want[t] : 0;
    const float p = live ? glue::sigmoid(logits[row * nc::kExperts + id]) : 0.0f;
    float sum = p;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    if (!live) return;
    ids[row * nc::kTopK + t] = id;
    gates[row * nc::kTopK + t] = p * (nc::kRoutedScale / sum);
}

}  // namespace detail

inline cudaError_t launch_force(const std::int32_t* want, const float* logits, std::int32_t* ids, float* gates, int M, cudaStream_t s, bool pdl) {
    return launch(detail::force_kernel<>, dim3(static_cast<unsigned>(M)), dim3(32), 0, s, pdl, want, logits, ids, gates);
}

// On the RTX 5090 blocks of 1024 tokens take 99 us per token instead of 111 with 512 and need 722 instead of 426 MB of working memory. On cards with less than 30 GB the IQ2_XXS file does not
// fit anyway. default_block_measured(): false on every card but the RTX 5090 (170 SMs); there the choice only follows the memory size.
// Longer blocks were never tried and are refused.
constexpr int kMaxBlock = 1024;
inline int default_block(const Card& card) { return card.vram_gb >= 30 ? 1024 : 512; }
inline bool default_block_measured(const Card& card) { return card.sm_count == 170; }

template <class Decoder>
struct Prompt {
    using Model = typename Decoder::Model;
    static constexpr int kPicks = nc::kTopK, kLinearOut = nc::kGateRows;

    Decoder* d = nullptr;
    int block = 512;
    bool link = false;
    bool states = false;  // also the states behind output_norm of all tokens, for the draft layer, in Buffers::states
    bool forced = false;  // tests only: experts from Buffers::forced

    struct Buffers {
        std::int32_t* pos;
        float *H, *x, *rx, *fx;
        std::int16_t *xq, *rq, *fq;
        Q81Meta *xm, *rm, *fm;
        float *yq, *yk, *yv, *yz, *kvi, *index_x, *index_q, *index_w, *mid, *y_attn;
        std::int16_t *mq, *iq;
        Q81Meta *mm, *im;
        void *linear, *sparse;
        block_step::Work search;
        float *router, *gates, *latent, *rows, *routed, *y_routed;
        std::int32_t *ids, *forced;  // forced: [kBlocks][block][10]
        std::int16_t *lq, *h, *nq;
        Q81Meta *lm, *hm, *nm;
        void* list;
        float *hidden, *y_ffn;
        std::int16_t* hq;
        Q81Meta* hidden_m;
        float* states;  // [block][3072], if Prompt::states is set
        void* sums[2];  // keep their content: work buffers of launch_matrix(), in turn
    } b{};
    std::size_t volatile_size = 0, sums_bytes = 0;
    mutable int sums_turn = 0;
    std::size_t volatile_bytes() const { return volatile_size; }

    // What the memory was laid out for. start(), launch_block() and launch_finish() refuse to run if one of these is another one today: the memory would be too small, without a message.
    struct Bound {
        int block = 0, max_pos = 0, sm_count = 0;
    } bound{};
    bool fits() const { return d != nullptr && bound.block > 0 && bound.block == block && block <= kMaxBlock && bound.max_pos == d->cfg.max_pos && bound.sm_count == d->card.sm_count; }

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
        const auto take_act = [&take](std::int16_t** q, Q81Meta** m, std::size_t count) { take(q, count), take(m, count / 32); };
        const std::size_t R = static_cast<std::size_t>(block), P = R * kPicks;
        take(&b.pos, 1);
        take(&b.H, R * kWide), take(&b.x, R * kDim), take(&b.rx, R * kDim), take(&b.fx, R * kDim);
        take_act(&b.xq, &b.xm, R * kDim), take_act(&b.rq, &b.rm, R * kDim), take_act(&b.fq, &b.fm, R * kDim);
        take(&b.yq, R * kHeadsDim), take(&b.yk, R * nc::kKeyRows), take(&b.yv, R * nc::kValueRows), take(&b.yz, R * nc::kGateRows);
        take(&b.kvi, R * ops::kProjected), take(&b.index_x, R * kDim), take_act(&b.iq, &b.im, R * kDim), take(&b.index_q, R * 4 * ops::kIndexDim), take(&b.index_w, R * 4);
        take(&b.mid, R * kHeadsDim), take_act(&b.mq, &b.mm, R * kHeadsDim), take(&b.y_attn, R * kDim);
        take_bytes(&b.linear, la::prefill_scratch_bytes<la::Gdp>(la::default_prefill_config<la::Gdp>(d->card)));
        take_bytes(&b.sparse, block_step::work_bytes<Model>(block, d->cap(), d->card));
        b.search = block_step::make_work<Model>(b.sparse, block, d->cap(), d->card);
        take(&b.router, R * nc::kExperts), take(&b.gates, P), take(&b.ids, P), take(&b.forced, nc::kBlocks * P);
        take(&b.latent, R * nc::kLatent), take_act(&b.lq, &b.lm, R * nc::kLatent);
        take_bytes(&b.list, pr::block_list_bytes(block * kPicks, nc::kExperts));
        take_act(&b.h, &b.hm, P * nc::kExpertDim), take(&b.rows, P * nc::kLatent), take(&b.routed, R * nc::kLatent), take_act(&b.nq, &b.nm, R * nc::kLatent), take(&b.y_routed, R * kDim);
        take(&b.hidden, R * nc::kDenseDim), take_act(&b.hq, &b.hidden_m, R * nc::kDenseDim), take(&b.y_ffn, R * kDim);
        take(&b.states, R * kDim);
        volatile_size = static_cast<std::size_t>(at - first);
        const int ctas = pr::default_matrix_config(d->card, block, nc::kDenseDim, kDim).ctas, bf16 = pr::default_bf16_config(d->card).ctas;
        sums_bytes = pr::matrix_work_bytes(ctas > bf16 ? ctas : bf16, block, nc::kDenseDim);
        for (void*& p : b.sums) take_bytes(&p, sums_bytes);
        bound = {block, d->cfg.max_pos, d->card.sm_count};
        return static_cast<std::size_t>(at - first);
    }
    static std::size_t bytes(Decoder& decoder, int block) {
        Prompt p;
        p.d = &decoder;
        p.block = block;
        return p.bind(nullptr);
    }
    cudaError_t prepare(cudaStream_t s) const {  // synchronous
        cudaError_t e = cudaSuccess;
        for (void* p : b.sums) if (e == cudaSuccess) e = cudaMemsetAsync(p, 0, sums_bytes, s);
        return e == cudaSuccess ? cudaStreamSynchronize(s) : e;
    }
    // A new text. Synchronous. The decoder's own reset() clears its state; the tokens go where its steps look for them.
    cudaError_t start(const loop::SampleParams& params, const std::int32_t* tokens, int count, cudaStream_t s) const {
        if (!fits() || count < 1 || count > d->cfg.max_pos) return cudaErrorInvalidValue;
        cudaError_t e = d->reset(params, tokens[0], s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(d->b.tokens, tokens, static_cast<std::size_t>(count) * 4, cudaMemcpyHostToDevice, s);
        return e == cudaSuccess ? cudaStreamSynchronize(s) : e;
    }

    // One matrix times M rows of 16-bit activations.
    template <pr::Format F>
    cudaError_t packed(const GroupedGemv<ActQ16>& g, const pr::Book& book, pr::MatrixConfig c, cudaStream_t s) const { return pr::launch_matrix<F>(g, book, c, s, link); }
    cudaError_t matrix(const nc::Matrix& w, const std::int16_t* q, const Q81Meta* meta, float* y, int M, cudaStream_t s) const {
        const GroupedGemv<ActQ16> g = nd::single(w, ActQ16{q, meta}, y, M);
        pr::MatrixConfig c = w.type == nc::kBF16 ? pr::default_bf16_config(d->card) : pr::default_matrix_config(d->card, M, w.N, w.K);
        c.work = b.sums[sums_turn ^= 1];
        c.work_size = sums_bytes;
        switch (w.type) {
            case nc::kIQ1_S: return packed<pr::Format::kIQ1_S>(g, pr::book_of(d->books.iq1), c, s);
            case nc::kIQ1_M: return packed<pr::Format::kIQ1_M>(g, pr::book_of(d->books.iq1), c, s);
            case nc::kIQ2_XXS: return packed<pr::Format::kIQ2_XXS>(g, pr::book_of(d->books.iq2_xxs), c, s);
            case nc::kIQ2_XS: return packed<pr::Format::kIQ2_XS>(g, pr::book_of(d->books.iq2_xs), c, s);
            case nc::kIQ2_S: return packed<pr::Format::kIQ2_S>(g, pr::book_of(d->books.iq2_s), c, s);
            case nc::kIQ3_XXS: return packed<pr::Format::kIQ3_XXS>(g, pr::book_of(d->books.iq3_xxs), c, s);
            case nc::kIQ3_S: return packed<pr::Format::kIQ3_S>(g, pr::book_of(d->books.iq3_s), c, s);
            case nc::kQ8_0: return packed<pr::Format::kQ8_0>(g, pr::Book{}, c, s);
            case nc::kBF16: return pr::launch_matrix_bf16(g, c, s, link);
            default: return cudaErrorNotSupported;
        }
    }
    template <class F>
    cudaError_t by_format(std::uint32_t type, const F& f) const {
        switch (type) {
            case nc::kIQ1_S: return f(std::integral_constant<pr::Format, pr::Format::kIQ1_S>{}, pr::book_of(d->books.iq1));
            case nc::kIQ1_M: return f(std::integral_constant<pr::Format, pr::Format::kIQ1_M>{}, pr::book_of(d->books.iq1));
            case nc::kIQ2_XXS: return f(std::integral_constant<pr::Format, pr::Format::kIQ2_XXS>{}, pr::book_of(d->books.iq2_xxs));
            case nc::kIQ2_XS: return f(std::integral_constant<pr::Format, pr::Format::kIQ2_XS>{}, pr::book_of(d->books.iq2_xs));
            case nc::kIQ2_S: return f(std::integral_constant<pr::Format, pr::Format::kIQ2_S>{}, pr::book_of(d->books.iq2_s));
            case nc::kIQ3_XXS: return f(std::integral_constant<pr::Format, pr::Format::kIQ3_XXS>{}, pr::book_of(d->books.iq3_xxs));
            default: return cudaErrorNotSupported;  // IQ3_S does not occur in the experts of the IQ2_XXS build
        }
    }
    // The routed experts of the whole block, from the latents to the normed sum [M][768] in 16 bits.
    cudaError_t experts(const nc::Block& B, int M, cudaStream_t s) const {
        pr::ExpertBlock p;
        p.list = b.list;
        p.up = B.experts_up.ptr, p.down = B.experts_down.ptr;
        p.x = {b.lq, b.lm};
        p.h = b.h, p.h_meta = b.hm, p.rows = b.rows, p.y = b.routed;
        p.M = M, p.k = kPicks, p.E = nc::kExperts, p.K = nc::kLatent, p.H = nc::kExpertDim, p.N = nc::kLatent;
        const pr::ExpertConfig c = pr::default_expert_config(d->card);
        cudaError_t e = pr::launch_block_list(b.ids, b.gates, M, kPicks, nc::kExperts, b.list, s, link);
        if (e == cudaSuccess) e = by_format(B.experts_up.type, [&](auto f, const pr::Book& book) { return pr::launch_expert_up<decltype(f)::value, pr::Act::kSoftClampedSquare>(p, book, c, s, link); });
        if (e == cudaSuccess) e = by_format(B.experts_down.type, [&](auto f, const pr::Book& book) { return pr::launch_expert_down<decltype(f)::value>(p, book, c, s, link); });
        if (e == cudaSuccess) e = pr::launch_expert_sum(p, c, s, link);
        return e == cudaSuccess ? glue::launch_rmsnorm<std::int16_t>(b.routed, B.routed_norm, {nullptr, b.nq, b.nm}, M, nc::kLatent, nc::kNormEps, s, link) : e;
    }

    struct NoHook {
        void part(const char*) const {}
        void picks(int, int) const {}
    };
    // Tokens first .. first + M - 1 of the prompt. last: also the logits of the last one. For tests and measurements: hook.part(name) behind the launches of every kind of part,
    // hook.picks(i, M) behind the attention of sparse block i, while b.search still holds its picks.
    template <class Hook = NoHook>
    cudaError_t launch_block(int first, int M, bool last, cudaStream_t s, const Hook& hook = {}) const {
        if (!fits() || M < 1 || M > block || first < 0 || first + M > d->cfg.max_pos) return cudaErrorInvalidValue;
        const nc::Weights& w = *d->weights;
        const auto& c = d->b;  // the decoder's state
        cudaError_t e = launch(detail::set_word_kernel<>, dim3(1), dim3(1), 0, s, link, b.pos, first);
        const auto run = [&e](const auto& f) {
            if (e == cudaSuccess) e = f();
        };
        hook.part("position");
        run([&] { return launch(detail::embed_kernel<>, dim3(3, static_cast<unsigned>(M)), dim3(256), 0, s, link, reinterpret_cast<const std::uint16_t*>(w.embedding.data), c.tokens, b.pos, b.H); });
        hook.part("streams, embedding");
        streams::NemoWrite pending{};
        const auto queue = [&pending](const nc::Write& f, const float* y, const float* y2) {
            pending.y = y, pending.y2 = y2;
            for (int i = 0; i < nc::kStreams; ++i) pending.mix[i] = f.mix[i], pending.write[i] = f.write[i];
        };
        const auto spec = [](const float* gamma, const float (&read)[nc::kStreams]) { return streams::NemoReadSpec{gamma, {read[0], read[1], read[2]}}; };
        const glue::Out<std::int16_t> none{nullptr, nullptr, nullptr};
        int linear = 0, sparse = 0;
        for (int l = 0; l < nc::kBlocks; ++l) {
            const nc::Block& B = w.block[l];
            const bool moe = B.ffn == nc::FeedForward::kExperts;
            // ---- write of the block before; reads for the attention and for the routed experts
            const streams::NemoStep one{b.H, pending, {spec(B.attn_norm, B.attn_read), moe ? spec(B.moe_norm, B.moe_read) : streams::NemoReadSpec{}}, kDim, nc::kNormEps};
            run([&] { return streams::launch_nemo_step<std::int16_t>(one, {b.x, b.xq, b.xm}, moe ? glue::Out<std::int16_t>{b.rx, b.rq, b.rm} : none, M, s, link); });
            hook.part("streams, embedding");
            // ---- routed experts: they read the streams of the block's start
            if (moe) {
                run([&] { return launch_router_scores({b.rx, reinterpret_cast<const float*>(B.router.data), b.router, M}, s, link); });
                const glue::Router r{b.router, B.router_bias, b.ids, b.gates, nullptr, M, nc::kExperts, kPicks, kPicks * M, nc::kRoutedScale, glue::RouterKind::kSigmoidBiasNorm};
                run([&] { return glue::launch_router_topk(r, glue::SlotForm::kPairs, s, link); });
                if (forced) run([&] { return launch_force(b.forced + static_cast<std::size_t>(l) * static_cast<std::size_t>(block) * kPicks, b.router, b.ids, b.gates, M, s, link); });
                hook.part("router");
                run([&] { return matrix(B.latent_down, b.rq, b.rm, b.latent, M, s); });
                run([&] { return act::launch_quantize(b.latent, b.lq, b.lm, M, nc::kLatent, s, link); });
                hook.part("latent down and up");
                run([&] { return experts(B, M, s); });
                hook.part("routed experts");
                run([&] { return matrix(B.latent_up, b.nq, b.nm, b.y_routed, M, s); });
                hook.part("latent down and up");
            }
            // ---- attention
            run([&] { return matrix(B.q, b.xq, b.xm, b.yq, M, s); });
            if (B.linear) {
                run([&] { return matrix(B.k, b.xq, b.xm, b.yk, M, s); });
                run([&] { return matrix(B.v, b.xq, b.xm, b.yv, M, s); });
                run([&] { return matrix(B.gate, b.xq, b.xm, b.yz, M, s); });
                hook.part("input matrices, linear blocks");
                const std::uint16_t* gates = reinterpret_cast<const std::uint16_t*>(B.beta_alpha.data);
                la::Weights lw{};
                lw.conv = B.conv, lw.a = B.a, lw.dt = B.dt, lw.norm = B.ssm_norm;
                lw.w_beta = gates, lw.w_alpha = gates + static_cast<std::size_t>(72) * kDim;
                lw.K = kDim, lw.q_scale = 0.08838834764831845f, lw.l2_eps = nc::kUnitEps, lw.norm_eps = nc::kNormEps;
                const la::Input li{{b.yq, nc::kQueryRows}, {b.yk, nc::kKeyRows}, {b.yv, nc::kValueRows}, {b.yz, nc::kGateRows}, {b.x, kDim}, {}, {}, b.pos};
                run([&] { return la::prefill<la::Gdp>(lw, c.linear[linear], li, la::Output{nullptr, b.mq, b.mm}, b.linear, M, la::default_prefill_config<la::Gdp>(d->card), s, link); });
                hook.part("linear attention");
                ++linear;
            } else {
                run([&] { return matrix(B.kv_index, b.xq, b.xm, b.kvi, M, s); });
                run([&] { return ops::launch_index_norm(b.x, B.index_q_norm, B.index_q_bias, b.index_x, M, kDim, nc::kIndexEps, s, link); });
                run([&] { return act::launch_quantize(b.index_x, b.iq, b.im, M, kDim, s, link); });
                run([&] { return matrix(B.index_q, b.iq, b.im, b.index_q, M, s); });
                run([&] { return launch_index_weights({b.x, reinterpret_cast<const float*>(B.index_weight.data), b.index_w, M}, s, link); });
                hook.part("input matrices, sparse blocks");
                sparse::Input si{b.yq, b.kvi, b.kvi + ops::kRow, b.index_q, b.kvi + 2 * ops::kRow, b.index_w};
                si.stride = ops::kProjected, si.iq_stride = 4 * ops::kIndexDim;
                run([&] { return block_step::launch_block<Model>(d->sparse_layer(B, sparse), si, M, b.pos, b.search, b.mid, s, link); });
                hook.picks(sparse, M);
                run([&] { return act::launch_quantize(b.mid, b.mq, b.mm, M, kHeadsDim, s, link); });
                hook.part("sparse attention");
                ++sparse;
            }
            run([&] { return matrix(B.output, b.mq, b.mm, b.y_attn, M, s); });
            hook.part("output matrices");
            queue(B.attn_write, b.y_attn, nullptr);
            if (B.ffn == nc::FeedForward::kNone) continue;
            // ---- write of the attention, read for the dense part or the shared expert
            const streams::NemoStep two{b.H, pending, {spec(B.ffn_norm, B.ffn_read), {}}, kDim, nc::kNormEps};
            run([&] { return streams::launch_nemo_step<std::int16_t>(two, {b.fx, b.fq, b.fm}, none, M, s, link); });
            hook.part("streams, embedding");
            run([&] { return matrix(B.up, b.fq, b.fm, b.hidden, M, s); });
            pr::SquareAct a;
            a.v = b.hidden, a.h = b.hq, a.h_meta = b.hidden_m, a.M = M, a.H = B.up.N;
            run([&] { return pr::launch_square_act(a, d->card.sm_count, s, link); });
            run([&] { return matrix(B.down, b.hq, b.hidden_m, b.y_ffn, M, s); });
            hook.part("dense parts, shared experts");
            queue(B.ffn_write, b.y_ffn, moe ? b.y_routed : nullptr);
        }
        if (states) {  // this read adds the pending result to the streams, so the one below must not do it again
            const streams::NemoStep all{b.H, pending, {spec(w.out_norm, w.head_read), {}}, kDim, nc::kNormEps};
            run([&] { return streams::launch_nemo_step<std::int16_t>(all, {b.states, nullptr, nullptr}, none, M, s, link); });
            pending = streams::NemoWrite{};
            hook.part("states for the draft layer");
        }
        if (!last) return e;
        // ---- the last token alone: read of the streams and output matrix with the decoder's kernels for one row
        const std::size_t r = static_cast<std::size_t>(M - 1);
        streams::NemoWrite row = pending;
        if (row.y != nullptr) row.y += r * kDim;
        if (row.y2 != nullptr) row.y2 += r * kDim;
        const streams::NemoStep end{b.H + r * kWide, row, {spec(w.out_norm, w.head_read), {}}, kDim, nc::kNormEps};
        run([&] { return streams::launch_nemo_step<std::int16_t>(end, {c.x, c.xq, c.xm}, none, 1, s, link); });
        run([&] { return nd::launch_single<1>(d->card, d->books, nd::RowsConfig{d->cfg.best_singles, d->cfg.rows_together}, w.output, nd::Input{c.x, c.xq, c.xm}, c.logits, s, link, false); });
        hook.part("last token");
        return e;
    }

    // Behind the last block: puts StepState where the step of the last token would have found it and lets the decoder's tail choose the next token and go on from there.
    cudaError_t launch_finish(int count, cudaStream_t s) const {
        if (!fits() || count < 1 || count > d->cfg.max_pos) return cudaErrorInvalidValue;
        const cudaError_t e = launch(detail::finish_kernel<>, dim3(1), dim3(1), 0, s, false, d->b.state, d->b.tokens, count);
        if (e != cudaSuccess) return e;
        loop::Loop t{};
        t.logits = d->b.logits;
        t.M = 1;
        t.V = nc::kVocab;
        t.params = d->b.params;
        t.state = d->b.state;
        t.tokens = d->b.tokens;
        t.work = d->b.work;
        t.embed = d->embed();
        t.ring = reinterpret_cast<loop::u64*>(d->ring);
        t.ring_mask = d->ring_mask;
        t.fault = d->fault;
        return loop::launch_tail(t, d->cfg.pipeline, loop::default_config(d->card, nc::kVocab, 1), s, false);
    }
};

}  // namespace strata::cuda::sm120_v3::nemochonk_prompt
