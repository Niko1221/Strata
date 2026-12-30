#pragma once
// prompt_qwen4_sm120.cuh — Qwen4-35B-A3B reads a prompt in blocks of many tokens, for the decoder of decoder_qwen4_sm120.cuh on NVIDIA Blackwell.
//
// USAGE
//   Decoder d; ... d.bind(memory); d.prepare(stream);                 // as for decoding, cfg.max_pos large enough for prompt and answer
//   Prompt<Decoder> p; p.d = &d; p.block = default_block(card);       // most tokens per block: 1024 or 512, or any other number up to kMaxBlock = 1024
//   p.bind(memory2);                                                  // Prompt::bytes(d, block) bytes, 256-byte aligned. Set block, cfg.max_pos and card before; behind it they must stay
//   p.prepare(stream);                                                // once: tables that follow from the weights
//   p.start(params, tokens, count, stream);                           // a new text: clears the decoder's state and uploads the tokens
//   for (int at = 0; at < count; at += m) p.launch_block(at, m = min(block, count - at), at + m == count, stream);
//   // A block reads d.b.tokens[first ..]. To go on with blocks behind steps of the decoder (the next turn of a conversation), write the new tokens there first: every step
//   // leaves tokens of its own behind its position.
//   p.launch_finish(count, stream);                                   // chooses the first new token; from here on d.launch_step<M>() goes on as always
//
// N-GRAM TABLE. The blocks read their rows from the whole table themselves: d.ngram_table has to be an address that the GPU can read (device memory, or pinned host memory as
// ngram_table_sm120.cuh maps it). Rows that a host thread brings for every step, as the decoder can take them, are not supported here; without a table launch_block() refuses.
//
// STATE. There is none of its own. A block writes the decoder's cache rows, index keys, linear-attention states, n-gram ring and tokens, and leaves them as single steps
// would, up to rounding: other kernels add in another order. The position of a block stands in a word of its own (`pos`), StepState changes only in launch_finish().
// Blocks may have any length from 1 to `block`, in any order of lengths.
// M IS THE NUMBER OF VALID TOKENS: never fill up the last block of a prompt. A block cannot be rolled back and cannot simply be launched again at the same position: it has
// moved the linear-attention states on and overwritten raw index keys that it read itself. To repeat one (after a fault, in a measurement), put the decoder's memory back first.
//
// PARTS. `use` says which parts run as one block (Task 25i's kernels) and which in pieces of 8, 4 and 1 rows with the decoder's own kernels. Blocks of up to 8 tokens always
// take the decoder's kernels. The results differ by rounding only. link: every launch is linked to the one in front of it (PDL).
//
// MEMORY. The first volatile_bytes() of the working memory need no content between two blocks; the tests fill them with NaN. Behind them lie tables and work buffers that
// prepare() and start() write. Rows behind M and cache rows behind the prompt are never read.
#include "block_step_sm120.cuh"
#include "decoder_qwen4_sm120.cuh"
#include "linear_attention_prefill_sm120.cuh"
#include "ngram_prompt_sm120.cuh"
#include "prompt_bf16_sm120.cuh"
#include "prompt_matrix_sm120.cuh"
#include "prompt_router_sm120.cuh"
#include "prompt_shared_sm120.cuh"

namespace strata::cuda::sm120_v3::qwen4_prompt {

namespace qd = qwen4_decoder;
namespace qw = strata::qwen4;
namespace la = linear_attention;
namespace pr = prompt;
using qd::kDim;
using qd::kIndexed;
using qd::kMid;
using qd::kTaps;
using qd::kWide;

namespace detail {

template <int = 0>
__global__ void set_word_kernel(std::int32_t* to, std::int32_t value) {
    pdl_wait_fence_trigger();  // completion is not transitive: every kernel of a linked chain waits
    *to = value;
}

// The embedding of tokens[pos .. pos + M - 1], BF16 rows, into all four streams. Grid: 2 x M, 256 threads with 4 values each.
template <int = 0>
__global__ void embed_kernel(const std::uint16_t* table, const std::int32_t* tokens, const std::int32_t* pos, float* H) {
    pdl_wait_fence_trigger();
    const int m = static_cast<int>(blockIdx.y), at = 4 * static_cast<int>(256 * blockIdx.x + threadIdx.x);
    const std::int32_t id = tokens[*pos + m];
    const uint2 v = *reinterpret_cast<const uint2*>(table + static_cast<std::size_t>(id) * kDim + at);
    const float4 x = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000u));
#pragma unroll
    for (int s = 0; s < qw::kStreams; ++s) *reinterpret_cast<float4*>(H + static_cast<std::size_t>(m) * kWide + s * kDim + at) = x;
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

}  // namespace detail

// On the RTX 5090 blocks of 1024 tokens read a prompt about 13% faster than blocks of 512 and need 669 instead of 388 MB of working memory.
// default_block_measured(): false on every card but the RTX 5090 (170 SMs); there the choice only follows the memory size.
// Longer blocks were never tried and are refused.
constexpr int kMaxBlock = 1024;
inline int default_block(const Card& card) { return card.vram_gb >= 24 ? 1024 : 512; }
inline bool default_block_measured(const Card& card) { return card.sm_count == 170; }

struct Use {
    bool matrices = true;  // the large matrices of the attention parts
    bool reads = true;     // both products in every read of the residual streams
    bool experts = true;   // the routed experts
    bool shared = true;    // the shared expert; needs `experts`
    bool router = true;    // router and top-k; needs `experts` and `shared`, because the decoder's kernel does the first half of the shared expert as well
};
// Bytes of 256 weights in a row of the file.
inline std::size_t bytes_of_256(std::uint32_t type) {
    switch (type) {
        case qw::kIQ1_S: return 48;
        case qw::kIQ1_M: return 56;
        case qw::kIQ2_XXS: return 66;
        case qw::kIQ2_XS: return 74;
        case qw::kIQ2_S: return 82;
        case qw::kIQ3_XXS: return 98;
        case qw::kIQ3_S: return 110;
        default: return 0;
    }
}

template <class Decoder>
struct Prompt {
    using Model = typename Decoder::Model;
    static constexpr int K8 = qw::kTopK;

    Decoder* d = nullptr;
    int block = 512;
    Use use{};
    bool link = false;
    // The n-gram values of every row, [block][2048], if somebody else writes them (tests without the complete table). false: the block reads the table itself.
    bool given_ngram = false;
    // Tests only: experts for every row, int32 [layers][block][8]; the first id of a row below 0: the router's own choice. Used if `forced` is set.
    bool forced = false;

    struct Buffers {
        std::int32_t* pos;
        float *H[2], *inject[2];
        float *factor, *low, *wide, *x, *tap[kTaps];
        std::int16_t *nq, *lq, *xq;
        Q81Meta *nm, *lm, *xm;
        float *proj, *kvi, *mid, *y_attn;
        std::int16_t* mq;
        Q81Meta* mm;
        float *fx, *router, *hidden, *scale, *gates, *y2, *up, *routed;
        std::int16_t* fq;
        Q81Meta* fm;
        std::int32_t *ids, *forced;
        float *e, *p, *coef;
        std::uint8_t* raw;  // the rows of the n-gram table as they are, BF16 [M][2048]
        void *linear, *sparse;
        block_step::Work search;
        // routed experts of a block
        void* list;
        std::int16_t *h, *sh;
        Q81Meta *hm, *sm;
        float* rows;
        // keep their content
        const std::uint8_t** up_table;  // [layers][256]: the lower half of every gate + up matrix
        void* sums[2];                  // work buffers of launch_matrix(), in turn, zeroed once
    } b{};
    std::size_t volatile_size = 0, sums_bytes = 0;
    std::size_t volatile_bytes() const { return volatile_size; }
    iq::Book levels{};  // of IQ4_XS
    mutable int sums_turn = 0;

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
        const std::size_t R = static_cast<std::size_t>(block);
        take(&b.pos, 1);
        for (int i = 0; i < 2; ++i) take(&b.H[i], R * kWide), take(&b.inject[i], R * 4);
        take(&b.factor, R * 4), take(&b.low, R * streams::kQwenDownRows), take(&b.wide, R * kWide), take(&b.x, R * kDim);
        for (float*& t : b.tap) take(&t, R * kDim);
        take(&b.nq, R * kWide), take(&b.nm, R * kWide / 32), take(&b.lq, R * streams::kQwenRank), take(&b.lm, R * streams::kQwenRank / 32);
        take(&b.xq, R * kDim), take(&b.xm, R * kDim / 32);
        take(&b.proj, R * 12288), take(&b.kvi, R * kIndexed), take(&b.mid, R * kMid), take(&b.y_attn, R * kDim), take(&b.mq, R * kMid), take(&b.mm, R * kMid / 32);
        take(&b.fx, R * kDim), take(&b.router, R * qw::kExperts), take(&b.hidden, R * 2 * qw::kExpertDim), take(&b.scale, R), take(&b.gates, R * K8), take(&b.y2, R * kDim);
        take(&b.up, R * K8 * 2 * qw::kExpertDim), take(&b.routed, R * kDim), take(&b.fq, R * kDim), take(&b.fm, R * kDim / 32), take(&b.ids, R * K8);
        take(&b.forced, qw::kLayers * R * K8);
        take(&b.e, R * kDim), take(&b.p, R * ngram::qwen4::kProduct), take(&b.coef, R * 4), take(&b.raw, R * kDim * 2);
        take_bytes(&b.linear, la::prefill_scratch_bytes<la::Gdn>(la::default_prefill_config<la::Gdn>(d->card)));
        take_bytes(&b.sparse, block_step::work_bytes<Model>(block, d->cap(), d->card));
        b.search = block_step::make_work<Model>(b.sparse, block, d->cap(), d->card);
        take_bytes(&b.list, pr::block_list_bytes(block * K8, qw::kExperts));
        take(&b.h, R * K8 * qw::kExpertDim), take(&b.hm, R * K8 * qw::kExpertDim / 32), take(&b.rows, R * K8 * kDim), take(&b.sh, R * qw::kExpertDim), take(&b.sm, R * qw::kExpertDim / 32);
        volatile_size = static_cast<std::size_t>(at - first);
        take(&b.up_table, qw::kLayers * qw::kExperts);
        sums_bytes = pr::matrix_work_bytes(pr::default_matrix_config(d->card, block, 12288, kDim).ctas, block, 12288);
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

    // Tables that follow from the weights. Synchronous.
    cudaError_t prepare(cudaStream_t s) {
        std::vector<const std::uint8_t*> table(static_cast<std::size_t>(qw::kLayers) * qw::kExperts);
        cudaError_t e = cudaSuccess;
        for (std::size_t l = 0; e == cudaSuccess && l < qw::kLayers; ++l) {
            const qw::Experts& g = d->weights->layer[l].gate_up;
            const std::size_t half = bytes_of_256(g.type) * (kDim / 256) * qw::kExpertDim;
            if (half == 0 || half % 16 != 0) return cudaErrorNotSupported;
            e = cudaMemcpy(&table[l * qw::kExperts], g.ptr, qw::kExperts * sizeof(table[0]), cudaMemcpyDeviceToHost);
            for (std::size_t i = 0; i < qw::kExperts; ++i) table[l * qw::kExperts + i] += half;
        }
        if (e == cudaSuccess) e = cudaMemcpyAsync(b.up_table, table.data(), table.size() * sizeof(table[0]), cudaMemcpyHostToDevice, s);
        for (void* p : b.sums) if (e == cudaSuccess) e = cudaMemsetAsync(p, 0, sums_bytes, s);
        if (e == cudaSuccess && levels.table == nullptr) e = iq::register_levels(d->books.iq4, &levels);
        return e == cudaSuccess ? cudaStreamSynchronize(s) : e;
    }
    void release() { iq::release_book(&levels); }

    // A new text. Synchronous. The decoder's own reset() clears its state; the tokens go where its steps look for them.
    cudaError_t start(const loop::SampleParams& params, const std::int32_t* tokens, int count, cudaStream_t s) const {
        if (!fits() || count < 1 || count > d->cfg.max_pos) return cudaErrorInvalidValue;
        cudaError_t e = d->reset(params, tokens[0], s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(d->b.tokens, tokens, static_cast<std::size_t>(count) * 4, cudaMemcpyHostToDevice, s);
        return e == cudaSuccess ? cudaStreamSynchronize(s) : e;
    }

    // f(rows, first): rows is an integral_constant of 8, 4 or 1.
    template <class F>
    static cudaError_t in_pieces(int M, const F& f) {
        cudaError_t e = cudaSuccess;
        int at = 0;
        for (; e == cudaSuccess && M - at >= 8; at += 8) e = f(std::integral_constant<int, 8>{}, at);
        for (; e == cudaSuccess && M - at >= 4; at += 4) e = f(std::integral_constant<int, 4>{}, at);
        for (; e == cudaSuccess && at < M; ++at) e = f(std::integral_constant<int, 1>{}, at);
        return e;
    }
    // One matrix times M rows of 16-bit activations.
    template <pr::Format F>
    cudaError_t whole(const GroupedGemv<ActQ16>& g, const pr::Book& book, cudaStream_t s) const {
        pr::MatrixConfig c = pr::default_matrix_config(d->card, g.M, g.N, g.K);
        c.work = b.sums[sums_turn ^= 1];  // any shape and block length may follow any other in one buffer (Task 25i's v2; not so in v1)
        c.work_size = sums_bytes;
        return pr::launch_matrix<F>(g, book, c, s, link);
    }
    cudaError_t whole(const qw::Matrix& w, const std::int16_t* q, const Q81Meta* meta, float* y, int M, cudaStream_t s) const {
        const GroupedGemv<ActQ16> g = qd::single(w, ActQ16{q, meta}, y, M);
        switch (w.type) {
            case qw::kQ5_K: return whole<pr::Format::kQ5_K>(g, pr::Book{}, s);
            case qw::kQ4_K: return whole<pr::Format::kQ4_K>(g, pr::Book{}, s);
            case qw::kQ6_K: return whole<pr::Format::kQ6_K>(g, pr::Book{}, s);
            case qw::kQ8_0: return whole<pr::Format::kQ8_0>(g, pr::Book{}, s);
            case qw::kIQ4_XS: return whole<pr::Format::kIQ4_XS>(g, pr::book_of(levels), s);
            case qw::kBF16: {  // k, v and indexer in one launch
                pr::MatrixConfig c = pr::default_bf16_config(d->card);
                c.work = b.sums[sums_turn ^= 1];
                c.work_size = sums_bytes;
                return pr::launch_matrix_bf16(g, c, s, link);
            }
            default: return cudaErrorNotSupported;
        }
    }
    cudaError_t product(const qw::Matrix& w, const std::int16_t* q, const Q81Meta* meta, const float* x, float* y, int M, cudaStream_t s) const {
        if (use.matrices && M > 8) return whole(w, q, meta, y, M, s);
        return in_pieces(M, [&](auto rows, int first) {
            constexpr int m = decltype(rows)::value;
            const std::size_t r = static_cast<std::size_t>(first), K = static_cast<std::size_t>(w.K);
            // launch_single() reads x only for formats that it multiplies in FP32
            return qd::launch_single<m, ActQ16>(d->card, d->books, w, qd::Input{const_cast<float*>(x) + r * K, const_cast<std::int16_t*>(q) + r * K, const_cast<Q81Meta*>(meta) + r * K / 32}, y + r * static_cast<std::size_t>(w.N), s, link);
        });
    }
    // Read of the residual streams: adds the result of the part in front and gives x for the next one, FP32 and 16 bits.
    cudaError_t read(float* H, const streams::QwenResult& add, const qw::Matrix& down, const qw::Matrix& up, const float* norm, float* inject, const glue::Out<std::int16_t>& out, int M, cudaStream_t s) const {
        cudaError_t e = streams::launch_qwen_norm(H, add, norm, b.factor, glue::Out<std::int16_t>{nullptr, b.nq, b.nm}, M, qw::kNormEps, s, link);
        if (e == cudaSuccess) e = product_q8(down, b.nq, b.nm, b.low, M, s);
        if (e == cudaSuccess) e = streams::launch_qwen_low(b.low, glue::Out<std::int16_t>{nullptr, b.lq, b.lm}, inject, M, s, link);
        if (e == cudaSuccess) e = product_q8(up, b.lq, b.lm, b.wide, M, s);
        return e == cudaSuccess ? streams::launch_qwen_mix(b.wide, H, norm, b.factor, out, M, s, link) : e;
    }
    cudaError_t product_q8(const qw::Matrix& w, const std::int16_t* q, const Q81Meta* meta, float* y, int M, cudaStream_t s) const {
        if (w.type != qw::kQ8_0) return cudaErrorNotSupported;
        if (use.reads && M > 8) return whole(w, q, meta, y, M, s);
        return in_pieces(M, [&](auto rows, int first) {
            constexpr int m = decltype(rows)::value;
            const std::size_t r = static_cast<std::size_t>(first), K = static_cast<std::size_t>(w.K);
            const GroupedGemv<ActQ16> g = qd::single(w, ActQ16{q + r * K, meta + r * K / 32}, y + r * static_cast<std::size_t>(w.N), m);
            return qd::launch_dense<dense::Fmt::Q8_0, m>(g, dense::default_config<ActQ16>(d->card, dense::Fmt::Q8_0, m, w.N, w.K), s, link);
        });
    }

    struct NoHook {
        void attention(int, const float*) const {}
        void part(const char*) const {}
    };
    // Tokens first .. first + M - 1 of the prompt. last: also the logits of the last one. For tests and measurements: hook.attention(layer, x) behind every attention part, x: its input, [M][2048];
    // hook.part(name) behind the launches of every kind of part.
    template <class Hook = NoHook>
    cudaError_t launch_block(int first, int M, bool last, cudaStream_t s, const Hook& hook = {}) const {
        if (!fits() || M < 1 || M > block || first < 0 || first + M > d->cfg.max_pos) return cudaErrorInvalidValue;
        if (!given_ngram && (d->ngram_table == nullptr || d->ngram_rows == 0)) return cudaErrorInvalidValue;
        const qw::Weights& w = *d->weights;
        const auto& c = d->b;  // the decoder's state
        cudaError_t e = launch(detail::set_word_kernel<>, dim3(1), dim3(1), 0, s, link, b.pos, first);
        const auto run = [&e](const auto& f) {
            if (e == cudaSuccess) e = f();
        };
        hook.part("position");
        run([&] { return launch(detail::embed_kernel<>, dim3(2, static_cast<unsigned>(M)), dim3(256), 0, s, link, reinterpret_cast<const std::uint16_t*>(w.embedding.data), c.tokens, b.pos, b.H[0]); });
        // ---- n-gram layer, as far as it needs only the tokens
        if (given_ngram) {
            run([&] {
                return in_pieces(M, [&](auto rows, int at) {
                    constexpr int m = decltype(rows)::value;
                    const std::size_t r = static_cast<std::size_t>(at);
                    return qd::launch_dense<dense::Fmt::BF16, m>(qd::single(w.ngram.key_value, ActF32{b.e + r * kDim}, b.p + r * ngram::qwen4::kProduct, m), ngram::qwen4::product_config(d->card, m), s, link);
                });
            });
        } else {
            ngram::FetchArgs f{};
            f.hash = d->hash;
            f.table = d->ngram_table;
            f.table_rows = d->ngram_rows;
            f.step = b.pos;
            f.tokens = c.tokens;
            f.raw = b.raw;
            f.M = M;
            run([&] { return ngram::launch_fetch(ngram::RowFmt::BF16_128, f, s, link); });
            run([&] { return ngram::prompt::launch_gemm({reinterpret_cast<const std::uint16_t*>(b.raw), nullptr, reinterpret_cast<const std::uint16_t*>(w.ngram.key_value.data), b.p, M, ngram::qwen4::kProduct, kDim, link}, s, link); });
        }

        hook.part("embedding, n-gram rows");
        float* H = b.H[0];
        int turn = 0, linear = 0, sparse = 0;
        streams::QwenResult pending{nullptr, nullptr, nullptr, nullptr};
        const auto read_for = [&](const qw::Matrix& down, const qw::Matrix& up, const float* norm, const glue::Out<std::int16_t>& out) {
            pending.inject = pending.y != nullptr ? b.inject[turn ^ 1] : nullptr;
            float* inject = b.inject[turn];
            turn ^= 1;
            return read(H, pending, down, up, norm, inject, out, M, s);
        };
        for (int l = 0; l < qw::kLayers; ++l) {
            const qw::Layer& L = w.layer[l];
            if (l == w.ngram.layer) {
                pending.inject = b.inject[turn ^ 1];
                run([&] { return streams::launch_qwen_add(H, pending, M, s, link); });
                ngram::qwen4::MixArgs a{b.p, H, b.H[1], c.kq, c.cw, c.ring_v, c.ring_c, M > ngram::qwen4::kMaxStep ? b.coef : nullptr, b.pos, nullptr, nullptr, qw::kNormEps, M, link};
                run([&] { return ngram::qwen4::launch_mix(a, s, link); });
                H = b.H[1];
                pending = {nullptr, nullptr, nullptr, nullptr};
            }
            if (l == w.ngram.layer) hook.part("embedding, n-gram rows");
            // ---- attention
            float* x = qd::tap_of(l) >= 0 ? b.tap[qd::tap_of(l)] : b.x;
            run([&] { return read_for(L.attn_down, L.attn_up, L.attn_norm, {x, b.xq, b.xm}); });
            hook.part("reads of the streams");
            if (L.linear) {
                run([&] { return product(L.qkv_gate, b.xq, b.xm, x, b.proj, M, s); });
                hook.part("input matrices, linear layers");
                const std::uint16_t* gates = reinterpret_cast<const std::uint16_t*>(L.beta_alpha.data);
                const la::Weights lw{L.conv, L.a, L.dt, L.ssm_norm, gates + 32 * kDim, gates, kDim, 0.08838834764831845f, 1e-6f, qw::kNormEps};
                const la::Input li{{b.proj, 12288}, {b.proj + 2048, 12288}, {b.proj + 4096, 12288}, {b.proj + 8192, 12288}, {x, kDim}, {}, {}, b.pos};
                run([&] { return la::prefill<la::Gdn>(lw, c.linear[linear], li, la::Output{b.mid, nullptr, nullptr}, b.linear, M, la::default_prefill_config<la::Gdn>(d->card), s, link); });
                hook.part("linear attention");
                ++linear;
            } else {
                run([&] { return product(L.q_gate, b.xq, b.xm, x, b.proj, M, s); });
                run([&] { return product(L.kv_index, b.xq, b.xm, x, b.kvi, M, s); });
                hook.part("input matrices, sparse layers");
                const sparse::Input in{b.proj, b.kvi, b.kvi + 512, b.kvi + 1024, b.kvi + 1536, nullptr, kIndexed, 8192};
                run([&] { return block_step::launch_block<Model>(c.cache[sparse], in, M, b.pos, b.search, b.mid, s, link); });
                hook.part("sparse attention");
                ++sparse;
            }
            run([&] { return act::launch_quantize(b.mid, b.mq, b.mm, M, kMid, s, link); });
            run([&] { return product(L.linear ? L.ssm_out : L.attn_output, b.mq, b.mm, b.mid, b.y_attn, M, s); });
            pending = {b.y_attn, nullptr, nullptr, nullptr};
            hook.part("output matrices");
            hook.attention(l, x);
            // ---- feed-forward part
            run([&] { return read_for(L.ffn_down_read, L.ffn_up_read, L.ffn_norm, {b.fx, b.fq, b.fm}); });
            hook.part("reads of the streams");
            if (use.router && use.experts && use.shared && M > 8) {
                const Router a{b.fx, reinterpret_cast<const float*>(L.router.data), b.router, b.ids, b.gates, forced ? b.forced + static_cast<std::size_t>(l) * static_cast<std::size_t>(block) * K8 : nullptr, M};
                run([&] { return launch_router_scores(a, s, link); });
                hook.part("router, scores");
                run([&] { return launch_router_choice(a, s, link); });
                hook.part("router, choice");
            } else {
                run([&] { return in_pieces(M, [&](auto rows, int at) { return experts<decltype(rows)::value>(L, l, at, M, s); }); });
            }
            const bool summed = use.experts && use.shared && M > 8;  // then `routed` holds the shared expert already
            run([&] { return M > 8 ? block_experts(L, l, M, s) : cudaSuccess; });
            hook.part("experts");
            pending = {b.routed, summed ? nullptr : b.y2, summed ? nullptr : b.scale, nullptr};
        }
        if (!last) return e;
        // ---- the last token alone: read of the streams and output matrix with the decoder's kernels for one row
        const std::size_t r = static_cast<std::size_t>(M - 1);
        streams::QwenRead q{H + r * kWide, {b.routed + r * kDim, pending.y2 ? b.y2 + r * kDim : nullptr, pending.y2 ? b.scale + r : nullptr, b.inject[turn ^ 1] + 4 * r}, w.out_norm, w.out_down.data, w.out_up.data, c.scratch, nullptr, 1, qw::kNormEps};
        streams::QwenConfig qc = streams::default_config_qwen(d->card, w.out_down.type == qw::kBF16 ? dense::Fmt::BF16 : dense::Fmt::Q8_0, 1);
        qc.link = link;
        run([&] { return streams::launch_qwen_read(q, glue::Out<std::int16_t>{c.x, c.oq, c.om}, qc, s, link); });
        run([&] { return qd::launch_single<1, ActQ16>(d->card, d->books, w.output, qd::Input{c.x, c.oq, c.om}, c.logits, s, link); });
        return e;
    }

    // Router, shared expert and routed experts of m tokens from row `at` on.
    template <int m>
    cudaError_t experts(const qw::Layer& L, int l, int at, int first_of_block, cudaStream_t s) const {  // first_of_block: tokens in the block
        const std::size_t r = static_cast<std::size_t>(at);
        const float* router = reinterpret_cast<const float*>(L.router.data);
        const qwen4_moe::Front front{b.fx + r * kDim, router, router + static_cast<std::size_t>(qw::kExperts) * kDim, L.shared_gate_up.data, L.shared_gate_up.data + static_cast<std::size_t>(qw::kExpertDim) * qwen4_moe::kQ8Row,
                                     b.router + r * qw::kExperts, b.hidden + r * 2 * qw::kExpertDim, b.scale + r, m};
        cudaError_t e = qwen4_moe::launch_front(front, s, link);
        std::int32_t* ids = b.ids + r * K8;
        float *gates = b.gates + r * K8, *up = b.up + r * K8 * 2 * qw::kExpertDim;
        qwen4_moe::Pick pick{b.router + r * qw::kExperts, b.hidden + r * 2 * qw::kExpertDim, use.experts && use.shared && first_of_block > 8 ? nullptr : L.shared_down.data, ids, gates, b.y2 + r * kDim, m};
        if (e == cudaSuccess && forced) {
            pick.forced = b.forced + (static_cast<std::size_t>(l) * static_cast<std::size_t>(block) + r) * K8;
            e = qwen4_moe::launch_pick<true>(pick, s, link);
        } else if (e == cudaSuccess) {
            e = qwen4_moe::launch_pick<false>(pick, s, link);
        }
        if (use.experts && first_of_block > 8) return e;  // block_experts() goes on
        if (e == cudaSuccess) e = qd::launch_experts16(d->card, d->books, L.gate_up, ids, ActQ16{b.fq + r * kDim, b.fm + r * kDim / 32}, nullptr, up, nullptr, false, s, link, false, m);
        if (e == cudaSuccess) e = qd::launch_experts16(d->card, d->books, L.down, ids, qd::Activated{up, 0.0f}, gates, b.routed + r * kDim, d->b.sums[0], false, s, link, false, m);
        return e;
    }

    // The routed experts of the whole block, with the shared one: list of the tokens of every expert, gate + up with the activation, down, sum.
    template <class F>
    cudaError_t by_format(std::uint32_t type, const F& f) const {
        switch (type) {
            case qw::kIQ1_S: return f(std::integral_constant<pr::Format, pr::Format::kIQ1_S>{}, pr::book_of(d->books.iq1));
            case qw::kIQ1_M: return f(std::integral_constant<pr::Format, pr::Format::kIQ1_M>{}, pr::book_of(d->books.iq1));
            case qw::kIQ2_XXS: return f(std::integral_constant<pr::Format, pr::Format::kIQ2_XXS>{}, pr::book_of(d->books.iq2_xxs));
            case qw::kIQ2_XS: return f(std::integral_constant<pr::Format, pr::Format::kIQ2_XS>{}, pr::book_of(d->books.iq2_xs));
            case qw::kIQ2_S: return f(std::integral_constant<pr::Format, pr::Format::kIQ2_S>{}, pr::book_of(d->books.iq2_s));
            case qw::kIQ3_XXS: return f(std::integral_constant<pr::Format, pr::Format::kIQ3_XXS>{}, pr::book_of(d->books.iq3_xxs));
            case qw::kIQ3_S: return f(std::integral_constant<pr::Format, pr::Format::kIQ3_S>{}, pr::book_of(d->books.iq3_s));
            default: return cudaErrorNotSupported;
        }
    }
    cudaError_t block_experts(const qw::Layer& L, int l, int M, cudaStream_t s) const {
        if (!use.experts) return cudaSuccess;
        pr::ExpertBlock p;
        p.list = b.list;
        p.gate = L.gate_up.ptr;
        p.up = b.up_table + static_cast<std::size_t>(l) * qw::kExperts;
        p.down = L.down.ptr;
        p.x = {b.fq, b.fm};
        p.h = b.h, p.h_meta = b.hm, p.rows = b.rows, p.y = b.routed;
        p.M = M, p.k = K8, p.E = qw::kExperts, p.K = kDim, p.H = qw::kExpertDim, p.N = kDim;
        const pr::ExpertConfig c = pr::default_expert_config(d->card);
        cudaError_t e = pr::launch_block_list(b.ids, b.gates, M, K8, qw::kExperts, b.list, s, link);
        if (e == cudaSuccess) e = by_format(L.gate_up.type, [&](auto f, const pr::Book& book) { return pr::launch_expert_up<decltype(f)::value, pr::Act::kSwiGlu>(p, book, c, s, link); });
        if (e == cudaSuccess) e = by_format(L.down.type, [&](auto f, const pr::Book& book) { return pr::launch_expert_down<decltype(f)::value>(p, book, c, s, link); });
        if (e != cudaSuccess || !use.shared) return e == cudaSuccess ? pr::launch_expert_sum(p, c, s, link) : e;
        pr::SharedAct a;
        a.gate_up = b.hidden, a.x = p.x, a.g = reinterpret_cast<const float*>(L.router.data) + static_cast<std::size_t>(qw::kExperts) * kDim;
        a.h = b.sh, a.h_meta = b.sm, a.sigma = b.scale, a.M = M, a.H = qw::kExpertDim, a.K = kDim;
        e = whole(L.shared_gate_up, b.fq, b.fm, b.hidden, M, s);
        if (e == cudaSuccess) e = pr::launch_shared_act(a, d->card.sm_count, s, link);
        if (e == cudaSuccess) e = whole(L.shared_down, b.sh, b.sm, b.y2, M, s);
        pr::SharedRows shared;
        shared.rows = b.y2, shared.sigma = b.scale;
        return e == cudaSuccess ? pr::launch_expert_sum_shared(p, shared, c, s, link) : e;
    }

    // Behind the last block: puts StepState where the step of the last token would have found it and lets the decoder's tail choose the next token and go on from there.
    cudaError_t launch_finish(int count, cudaStream_t s) const {
        if (!fits() || count < 1 || count > d->cfg.max_pos) return cudaErrorInvalidValue;
        const cudaError_t e = launch(detail::finish_kernel<>, dim3(1), dim3(1), 0, s, false, d->b.state, d->b.tokens, count);
        if (e != cudaSuccess) return e;
        loop::Loop t{};
        t.logits = d->b.logits;
        t.M = 1;
        t.V = qw::kVocab;
        t.params = d->b.params;
        t.state = d->b.state;
        t.tokens = d->b.tokens;
        t.work = d->b.work;
        t.embed = d->embed();
        t.ring = reinterpret_cast<loop::u64*>(d->ring);
        t.ring_mask = d->ring_mask;
        t.fault = d->ngram_fault;
        return loop::launch_tail(t, d->cfg.pipeline, loop::default_config(d->card, qw::kVocab, 1), s, false);
    }
};

}  // namespace strata::cuda::sm120_v3::qwen4_prompt
