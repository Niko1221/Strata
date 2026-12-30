#pragma once
// dflash2_sm120.cuh — one draft step of a DFlash2 drafter on the GPU, for NVIDIA Blackwell (sm_120 / sm_120a).
//
// Made for RadixArk/Qwen4-35B-A3B-Dflash2: 5 causal layers of 2048 values, 16 query heads on 2 key/value heads of 128, FFN 6144, a two-tap convolution
// around every attention and FFN, 7 drafts per pass, and a selector that picks a path through the 16 best tokens per slot. The formulas follow
// the authors' published definition (z-lab/dflash, MIT).
//
//   Drafter d{};  ...                                   // addresses of the weights and the cache, all in device memory; see the structs
//   d.s = make_scratch(memory, d.w.listed);             // scratch_bytes(listed) bytes at a multiple of 16
//   const Plan p = make_plan(card, d);                  // once: configurations of the matrix products
//   launch_draft_step(d, p, norm_k, stream, /*pdl*/ true);  // = launch_context() + launch_block() + launch_select(). 75 launches in the 4-bit path; capture them between the commit of one step and launch_embed()
//
// TWO PATHS. Path::k4Bit, for use: the drafter's matrices in Q4_0 (quantise_q4_0() makes them from the published BF16 file) and Q8_1 activations.
// Path::kFp32, for tests: matrices in Q8_0 or BF16 and FP32 activations, follows an FP32 reference closely. It is compiled only on request,
// launch_draft_step<true>(...), because it brings many large kernels with it. On 24 texts written by Qwen4 (greedy) Q4_0 matrices keep 99.6% of the tokens per step with 3 drafts and 98.8% with 7.
//
// SHORTLIST. Drafts come from the first `listed` tokens only: head points to the main model's own output matrix, and only its first rows are read. Low ids are the
// frequent ones in a BPE vocabulary. Tokens per step that are left with 3 / 7 drafts: first 64K rows 98.5 / 97.4%. With the most frequent
// tokens of a corpus instead, 128K 99.9 / 100%, 64K 98.3 / 97.2%, 32K 94.4 / 92.2%. Tokens behind the list, such as the end of the text, are never drafted; the main model still produces them.
//
// INPUT   state->pos, advance, window[4] (the newest token), and taps[i], [M][2048] FP32: what the attention of the main model's layers 20, 24, 28, 32
//         and 36 (counted from 0) read, the output of their hyper-connection, for the M input rows of the step before. Row m of them belongs to position
//         pos - advance + m and counts if m < advance.
// OUTPUT  state->window[5 ..] and tokens[pos + 1 ..]: rows - 1 drafts. list_ids and list_p [7][16]: what each draft was drawn from (DraftList of
//         step_loop_sm120.cuh, width 16). sure [7]: the product of the drafts' own probabilities at temperature 1 up to each draft. It estimates the
//         chance that all of them are accepted. For greedy text and Accept::kSame, M can be chosen from it before the main step: choose_rows(). Not with kRatio.
//         Steps behind the end of the text (state->done) write no drafts: window, tokens and the lists stay as they are.
//
// RANDOM NUMBERS. Draft k is the best of score / T + noise(seed, position of the row that checks it, token), with the noise of the main model's own draw
// if params->accept is kSame, and other noise for kRatio. The main model's top-k and top-p also cut the 16 candidates (min-p and the repetition penalty do not):
// a draft that the main model cannot draw is wasted. list_p holds the probabilities behind the cut, 0 for candidates that are out.
// On 24 texts that Qwen4 wrote at temperature 1, top-k 20, top-p 0.95 the rules give, with M fixed at 4 / 8 rows, 2.35 / 2.62 tokens per step (kRatio) and
// 2.27 / 2.50 (kSame); without the cut 2.32 / 2.58 and 2.24 / 2.46.
//
// STEPS WITHOUT DRAFTS. Every accepted token needs its cache row before the next draft, without gaps. A step that is not to draft runs launch_context() alone: 5
// launches, 12 to 21 us on an RTX 5090 and 20 to 35 us on an RTX 5070 for 1 to 4 rows. A step with drafts may follow on any number of such steps.
//
// PROMPT. The tokens of the prompt need cache rows too, before the first draft. Keep the same five taps of every prompt block, [M][2048] each, and call
//   launch_prompt(d, card, norm_k, taps, first, count, end, stream, pdl);
// for each block: count rows of positions first, first + 1, ...; end = length of the prompt. It works in pieces of 8, 4 and 1 rows with the launches of launch_context()
// and skips positions that no query will see, so a prompt of any length costs at most 256 pieces of 8, about 5 ms on an RTX 5090. It does not read StepState. Then the
// first step runs as usual: pos = end, window[4] = first new token, advance = 0, because its rows are already there. launch_context() itself takes 1, 4 or 8 rows only.
//
// CACHE. Per layer a ring of kRing rows of FP16 keys and values, addressed by position & (kRing - 1). Rows of refused drafts are never stored, because the
// block's own rows stay in scratch memory. Nothing has to be rolled back.
//
// PDL: every kernel runs its wait before it reads what another kernel wrote. Default order: wait, fence, trigger, safe in every chain. Plan::early_trigger
// lets every kernel trigger first. Allowed only if every later kernel of the graph also waits before it reads anything that this step, or a kernel in front of
// it, writes; within the step this holds. No pointer has __restrict__.

#include "dense_sm120.cuh"
#include "glue_sm120.cuh"
#include "q4_sm120.cuh"
#include "step_loop_sm120.cuh"

namespace strata::cuda::sm120_v3::dflash2 {

using glue::load4;
using loop::SampleParams;
using loop::StepState;

constexpr int kLayers = 5, kDim = 2048, kHeads = 16, kKvHeads = 2, kGroup = kHeads / kKvHeads, kHeadDim = 128, kFfn = 6144;
constexpr int kBlock = 8, kDrafts = kBlock - 1, kTop = 16, kRank = 256, kTaps = 5;
constexpr int kConvGroups = 128, kConvOut = 4 * kConvGroups;      // [input or output side][tap][group of 16 values]
constexpr int kWindow = 2048, kRing = 4096;                       // a row sees positions down to its own - (kWindow - 1)
constexpr int kQkv = kDim + 2 * kKvHeads * kHeadDim;              // 2048 query, 256 key, 256 value
constexpr int kPart = 32, kParts = kWindow / kPart;               // tokens per block of the attention; one more part holds the block's own rows
constexpr int kQueries = kGroup * kBlock;                         // query rows on one key/value head
constexpr int kTile = 64;                                         // tokens per tile of the top-16 search
constexpr float kEps = 1e-6f;

using dense::Fmt;

// ============================================================================
// Weights and memory
// ============================================================================
struct Layer {
    const std::uint8_t *conv_attn, *qkv, *o, *conv_ffn, *gate_up, *down;  // 512 x 2048, 2560 x 2048, 2048 x 2048, 512 x 2048, 12288 x 2048, 2048 x 6144
    const float *norm_attn, *norm_ffn;                                    // [2048]
    const float *kernel_attn, *kernel_ffn;                                // [2 sides][2 taps][2048]
    const float *norm_q, *norm_k;                                         // [128]
};
enum class Path : unsigned char { k4Bit, kFp32 };
struct Weights {
    Path path;
    Fmt fmt;                           // kFp32 only: format of the drafter's matrices, BF16 or Q8_0. k4Bit: all of them are Q4_0
    Fmt head_fmt;                      // of the output matrix: Q6_K or Q8_0
    Layer layer[kLayers];
    const std::uint8_t *fc, *context_kv;       // 2048 x 10240; 2560 x 2048: per layer 256 rows of k_proj, then 256 of v_proj
    const float *norm_context, *norm_final;    // [2048]
    const std::uint8_t* embedding;             // main model: BF16 [vocabulary][2048]
    const std::uint8_t* head;                  // main model: output matrix, rows of 2048 weights
    const std::uint8_t* gate;                  // selector: hidden_projection, 256 x 2048
    const std::uint16_t *before, *after;       // selector: predecessor and successor codebook, BF16 [vocabulary][256]
    const std::uint64_t* freq;                 // [64], filled by rope_table()
    int listed, mask_id;                       // listed: tokens that can be drafted, a multiple of 256, at least 1024 and at most 262144
};
struct Quantised {
    std::int8_t* q;
    Q81Meta* m;
};
struct MadeFor { int listed = 0; };  // what decided the sizes when the scratch memory was laid out
struct Scratch {  // [8] rows times the length given; filled by make_scratch()
    float *mixed, *fused, *context, *context_kv;   // 10240, 2048, 2048, 2560
    float *x, *h, *u, *dyn, *qkv, *y, *ffn, *act;  // 2048, 2048, 2048, 512, 2560, 2048, 12288, 6144
    Quantised mixed8, context8, h8, u8, act8;      // the same rows with 8 bits
    std::int16_t* h16;                             // hidden states with 16 bits for the output matrix (kFp32)
    float *part, *part_ml;                         // [2][kParts + 1][64][128], [2][kParts + 1][64][2]
    float *logits, *gate, *tile_max, *best_v;      // listed, 256, listed / 64, 16
    std::int32_t* best_id;                         // 16
    MadeFor made_for;
};

// Cuts the scratch memory. The first call, with memory = nullptr, only counts.
struct Cutter {
    std::uint8_t* memory;
    std::size_t used = 0;
    template <typename T>
    void cut(T*& p, std::size_t n) {
        p = memory ? reinterpret_cast<T*>(memory + used) : nullptr;
        used += (n * sizeof(T) + 255) / 256 * 256;
    }
    void cut(Quantised& p, std::size_t n) {
        cut(p.q, n);
        cut(p.m, n / kActBlock);
    }
};
inline Scratch make_scratch(void* memory, int listed, std::size_t* bytes = nullptr) {
    Scratch s{};
    s.made_for.listed = listed;
    Cutter c{static_cast<std::uint8_t*>(memory)};
    const std::size_t rows = kBlock, parts = static_cast<std::size_t>(kKvHeads) * (kParts + 1) * kQueries;
    c.cut(s.mixed, rows * kTaps * kDim);
    for (float** p : {&s.fused, &s.context, &s.x, &s.h, &s.u, &s.y}) c.cut(*p, rows * kDim);
    for (float** p : {&s.context_kv, &s.qkv}) c.cut(*p, rows * kQkv);
    c.cut(s.dyn, rows * kConvOut);
    c.cut(s.ffn, rows * 2 * kFfn);
    c.cut(s.act, rows * kFfn);
    c.cut(s.mixed8, rows * kTaps * kDim);
    for (Quantised* p : {&s.context8, &s.h8, &s.u8}) c.cut(*p, rows * kDim);
    c.cut(s.act8, rows * kFfn);
    c.cut(s.h16, rows * kDim);
    c.cut(s.part, parts * kHeadDim);
    c.cut(s.part_ml, parts * 2);
    c.cut(s.logits, rows * listed);
    c.cut(s.gate, rows * kRank);
    c.cut(s.tile_max, rows * listed / kTile);
    c.cut(s.best_v, rows * kTop);
    c.cut(s.best_id, rows * kTop);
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
    Scratch s;
    __half *cache_k, *cache_v;                 // [kLayers][2][kRing][128] each
    const float* taps[kTaps];                  // [M][2048]
    int context_rows;                          // M of the main step in front: 1, 4 or 8
    int rows;                                  // rows of this block, 4 or 8: rows - 1 drafts
    StepState* state;
    const SampleParams* params;
    std::int32_t* tokens;                      // the whole text, may be nullptr
    std::int32_t* list_ids;                    // [7][16]
    float *list_p, *sure;                      // [7][16], [7]
};

// Host: n / 32 blocks of Q4_0 from n weights, the best of 25 scales per block, among them the plain one, largest weight / -8. Weights must be finite.
inline void quantise_q4_0(const float* w, std::size_t n, std::uint8_t* out) {
    for (std::size_t b = 0; b < n / 32; ++b, w += 32, out += 18) {
        float big = 0.0f;
        for (int i = 0; i < 32; ++i) big = std::fabs(w[i]) > std::fabs(big) ? w[i] : big;
        float best = INFINITY;
        __half scale = __float2half(0.0f);
        int code[32];
        for (int& c : code) c = 8;
        for (int k = 0; k < 25; ++k) {
            const __half h = __float2half(big / -8.0f * (k == 24 ? 1.0f : 0.7f + 0.4f * static_cast<float>(k) / 23.0f));
            const float s = __half2float(h);
            int q[32];
            float e = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float r = s == 0.0f ? 0.0f : std::nearbyint(w[i] / s);
                q[i] = static_cast<int>(r < -8.0f ? -8.0f : r > 7.0f ? 7.0f : r);
                const float d = static_cast<float>(q[i]) * s - w[i];
                e += d * d;
            }
            if (e < best) {
                best = e;
                scale = h;
                for (int i = 0; i < 32; ++i) code[i] = q[i] + 8;
            }
        }
        const unsigned short bits = __half_as_ushort(scale);
        out[0] = static_cast<std::uint8_t>(bits & 0xFFu);
        out[1] = static_cast<std::uint8_t>(bits >> 8);
        for (int i = 0; i < 16; ++i) out[2 + i] = static_cast<std::uint8_t>(code[i] | code[i + 16] << 4);
    }
}

inline void rope_table(std::uint64_t* freq64, double base = 1e7) {
    for (int i = 0; i < kHeadDim / 2; ++i) {
        freq64[i] = static_cast<std::uint64_t>(std::ldexp(std::pow(base, -2.0 * i / kHeadDim) / 6.283185307179586476925286766559, 64));
    }
}

__device__ __forceinline__ float bf16(std::uint32_t low16) { return __uint_as_float(low16 << 16); }
__device__ __forceinline__ std::uint32_t half_word(float v) { return static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(v))); }
__device__ __forceinline__ uint2 pack_half4(float4 v) { return make_uint2(half_word(v.x) | half_word(v.y) << 16, half_word(v.z) | half_word(v.w) << 16); }
__device__ __forceinline__ float4 unpack_half4(uint2 u) {
    return make_float4(dense::half_bits(u.x), dense::half_bits(u.x >> 16), dense::half_bits(u.y), dense::half_bits(u.y >> 16));
}

// ============================================================================
// Accepted tokens -> cache rows
// ============================================================================
// The five taps side by side. Grid: x = tap, y = row; 256 threads.
template <bool kEarly>
__global__ void gather_kernel(const float* s0, const float* s1, const float* s2, const float* s3, const float* s4, glue::Out<std::int8_t> out) {
    glue::enter<kEarly>();
    const int tap = static_cast<int>(blockIdx.x);
    const std::size_t row = blockIdx.y;
    const float* s = tap == 0 ? s0 : tap == 1 ? s1 : tap == 2 ? s2 : tap == 3 ? s3 : s4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const std::size_t w = threadIdx.x + h * 256;
        glue::emit4(out, (row * kTaps + tap) * (kDim / 4) + w, load4(s, row * (kDim / 4) + w, true), true);
    }
}

// One warp per key row of 128 values, four per lane: RMS norm, weights, rotation of value i with value i + 64.
__device__ __forceinline__ float4 norm_rotate(float4 v, const float* gamma, const std::uint64_t* freq, int pos) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
    float s = __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x))));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    const float r = __fdiv_rn(1.0f, __fsqrt_rn(__fmaf_rn(s, 1.0f / kHeadDim, kEps)));
    const float4 g = reinterpret_cast<const float4*>(gamma)[lane];
    v = glue::scale4(v, r, g);
    const bool low = lane < 16;
    const float4 o = make_float4(__shfl_xor_sync(0xFFFFFFFFu, v.x, 16), __shfl_xor_sync(0xFFFFFFFFu, v.y, 16), __shfl_xor_sync(0xFFFFFFFFu, v.z, 16),
                                 __shfl_xor_sync(0xFFFFFFFFu, v.w, 16));
    const std::uint64_t* f = freq + 4 * (lane & 15);
    const float2 a = glue::rotate(low ? make_float2(v.x, o.x) : make_float2(o.x, v.x), f[0], pos), b = glue::rotate(low ? make_float2(v.y, o.y) : make_float2(o.y, v.y), f[1], pos);
    const float2 c = glue::rotate(low ? make_float2(v.z, o.z) : make_float2(o.z, v.z), f[2], pos), d = glue::rotate(low ? make_float2(v.w, o.w) : make_float2(o.w, v.w), f[3], pos);
    return low ? make_float4(a.x, b.x, c.x, d.x) : make_float4(a.y, b.y, c.y, d.y);
}

// Grid: x = layer, y = row; 4 warps: keys of head 0 and 1, values of head 0 and 1. Row 0 has position pos - advance of the state, or `first` if there is no state.
template <bool kEarly>
__global__ void store_kernel(const float* kv, const float* const* norm_k, const std::uint64_t* freq, const StepState* state, int first, __half* cache_k, __half* cache_v) {
    glue::enter<kEarly>();
    const int layer = static_cast<int>(blockIdx.x), warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u), head = warp & 1;
    const int pos = (state != nullptr ? state->pos - state->advance : first) + static_cast<int>(blockIdx.y);
    float4 v = load4(kv, (static_cast<std::size_t>(blockIdx.y) * kLayers + layer) * 128 + threadIdx.x, true);
    if (warp < 2) v = norm_rotate(v, norm_k[layer], freq, pos);
    __half* dst = (warp < 2 ? cache_k : cache_v) + ((static_cast<std::size_t>(layer) * kKvHeads + head) * kRing + (pos & (kRing - 1))) * kHeadDim + 4 * lane;
    *reinterpret_cast<uint2*>(dst) = pack_half4(v);
}

// ============================================================================
// The block: embedding, convolutions, residuals
// ============================================================================
// x = embedding of the newest token (row 0) or of the mask token, h = norm * RMSNorm(x). One block of 256 threads per row.
template <bool kEarly>
__global__ void enter_kernel(const std::uint8_t* table, int mask_id, const StepState* state, const float* gamma, float* x, glue::Out<std::int8_t> h) {
    __shared__ float chunk[glue::kMaxChunks];
    glue::enter<kEarly>();
    const std::size_t row = blockIdx.x, id = static_cast<std::size_t>(row == 0 ? state->window[loop::kPast] : mask_id);
    float4 v[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = static_cast<int>(threadIdx.x) + 256 * i;
        const uint2 e = reinterpret_cast<const uint2*>(table)[id * (kDim / 4) + w];
        v[i] = make_float4(bf16(e.x & 0xFFFFu), bf16(e.x >> 16), bf16(e.y & 0xFFFFu), bf16(e.y >> 16));
        reinterpret_cast<float4*>(x)[row * (kDim / 4) + w] = v[i];
    }
    const float r = glue::inverse_rms<2>(v, chunk, kDim / 128, kDim, kEps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = static_cast<int>(threadIdx.x) + 256 * i;
        glue::emit4(h, row * (kDim / 4) + w, glue::scale4(v[i], r, reinterpret_cast<const float4*>(gamma)[w]), true);
    }
}

// Four values of side `side` of a convolution: (k0 + d0) * in[row] + (k1 + d1) * in[row - 1]; the row in front of the block is zero.
__device__ __forceinline__ float4 convolve(const float* in, const float* dyn, const float* kernel, int side, std::size_t row, int w) {
    const float* d = dyn + row * kConvOut + side * 2 * kConvGroups + (w >> 2);
    const float4 *base = reinterpret_cast<const float4*>(kernel) + side * 2 * (kDim / 4) + w;
    const float4 a = load4(in, row * (kDim / 4) + w, true), k0 = base[0];
    const float d0 = d[0];
    float4 r = make_float4((k0.x + d0) * a.x, (k0.y + d0) * a.y, (k0.z + d0) * a.z, (k0.w + d0) * a.w);
    if (row > 0) {
        const float4 b = load4(in, (row - 1) * (kDim / 4) + w, true), k1 = base[kDim / 4];
        const float d1 = d[kConvGroups];
        r = make_float4(__fmaf_rn(k1.x + d1, b.x, r.x), __fmaf_rn(k1.y + d1, b.y, r.y), __fmaf_rn(k1.z + d1, b.z, r.z), __fmaf_rn(k1.w + d1, b.w, r.w));
    }
    return r;
}

template <bool kEarly>
__global__ void conv_kernel(const float* h, const float* dyn, const float* kernel, glue::Out<std::int8_t> u) {
    glue::enter<kEarly>();
    const std::size_t row = blockIdx.x;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = static_cast<int>(threadIdx.x) + 256 * i;
        glue::emit4(u, row * (kDim / 4) + w, convolve(h, dyn, kernel, 0, row, w), true);
    }
}

// x += convolution(y);  h = gamma * RMSNorm(x), and the same quantised if out.q is set.
template <typename Q, bool kEarly>
__global__ void leave_kernel(const float* y, const float* dyn, const float* kernel, const float* gamma, float* x, glue::Out<Q> out) {
    __shared__ float chunk[glue::kMaxChunks];
    glue::enter<kEarly>();
    const std::size_t row = blockIdx.x;
    float4 v[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = static_cast<int>(threadIdx.x) + 256 * i;
        v[i] = glue::add4(load4(x, row * (kDim / 4) + w, true), convolve(y, dyn, kernel, 1, row, w));
        reinterpret_cast<float4*>(x)[row * (kDim / 4) + w] = v[i];
    }
    const float r = glue::inverse_rms<2>(v, chunk, kDim / 128, kDim, kEps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int w = static_cast<int>(threadIdx.x) + 256 * i;
        glue::emit4<Q>(out, row * (kDim / 4) + w, glue::scale4(v[i], r, reinterpret_cast<const float4*>(gamma)[w]), true);
    }
}

// ============================================================================
// Attention: 16 query heads on 2 key/value heads, 128 values each
// ============================================================================
// Grid: x = part of the window (kPart tokens; the last part holds the block's own rows), y = key/value head. One block computes a softmax over its own
// tokens for the 64 query rows of its head and leaves the largest score, the sum of the weights and the weighted values. 128 threads.
struct Attention {
    const float* qkv;                  // [rows][2560]
    const float *norm_q, *norm_k;
    const std::uint64_t* freq;
    const StepState* state;
    const __half *cache_k, *cache_v;   // of this layer: [2][kRing][128]
    float *part, *part_ml;
    int rows;
};
constexpr std::size_t kAttentionSmem = (kQueries * kHeadDim + 2 * kPart * kHeadDim + kPart * kQueries) * sizeof(float);

template <bool kEarly>
__global__ void attention_kernel(Attention a) {
    extern __shared__ float4 smem[];
    glue::enter<kEarly>();
    float4* q = smem;                                      // [64 queries][32]; query = row * 8 + head of the group
    float4* k = q + kQueries * (kHeadDim / 4);             // [32 tokens][32]
    float4* v = k + kPart * (kHeadDim / 4);
    float* weight = reinterpret_cast<float*>(v + kPart * (kHeadDim / 4));  // [32 tokens][64 queries]
    const int part = static_cast<int>(blockIdx.x), head = static_cast<int>(blockIdx.y), warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u);
    const int anchor = a.state->pos, first = anchor - kWindow + part * kPart, queries = a.rows * kGroup;
    const bool own = part == kParts;
    float* ml = a.part_ml + (static_cast<std::size_t>(head) * (kParts + 1) + part) * kQueries * 2;
    if (!own && first + kPart <= 0) {                      // nothing there yet: weight 0
        if (static_cast<int>(threadIdx.x) < queries) reinterpret_cast<float2*>(ml)[threadIdx.x] = make_float2(-INFINITY, 0.0f);
        return;
    }
#pragma unroll 1
    for (int i = warp; i < queries; i += 4) {
        const int row = i / kGroup, h = head * kGroup + i % kGroup;
        q[i * 32 + lane] = norm_rotate(load4(a.qkv, (static_cast<std::size_t>(row) * kQkv + h * kHeadDim) / 4 + lane, true), a.norm_q, a.freq, anchor + row);
    }
#pragma unroll 1
    for (int t = warp; t < kPart; t += 4) {
        float4 kt = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vt = kt;
        if (own) {
            if (t < a.rows) {
                const std::size_t at = (static_cast<std::size_t>(t) * kQkv + kDim + head * kHeadDim) / 4 + lane;
                kt = norm_rotate(load4(a.qkv, at, true), a.norm_k, a.freq, anchor + t);
                vt = load4(a.qkv, at + kKvHeads * kHeadDim / 4, true);
            }
        } else if (first + t >= 0 && first + t > anchor - kWindow) {  // see the note in attention_mma_kernel
            const std::size_t at = (static_cast<std::size_t>(head) * kRing + ((first + t) & (kRing - 1))) * (kHeadDim / 4) + lane;
            kt = unpack_half4(reinterpret_cast<const uint2*>(a.cache_k)[at]);
            vt = unpack_half4(reinterpret_cast<const uint2*>(a.cache_v)[at]);
        }
        k[t * 32 + lane] = kt;
        v[t * 32 + lane] = vt;
    }
    __syncthreads();
    // Scores: each thread takes 4 queries x 4 tokens over all 128 values.
    const int qb = 4 * static_cast<int>(threadIdx.x >> 3), tb = 4 * static_cast<int>(threadIdx.x & 7u);
    if (qb < queries) {
        float s[4][4] = {};
        for (int d = 0; d < kHeadDim / 4; ++d) {
            float4 kt[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) kt[j] = k[(tb + j) * 32 + d];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 qi = q[(qb + i) * 32 + d];
#pragma unroll
                for (int j = 0; j < 4; ++j) s[i][j] = fmaf(qi.x, kt[j].x, fmaf(qi.y, kt[j].y, fmaf(qi.z, kt[j].z, fmaf(qi.w, kt[j].w, s[i][j]))));
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = (qb + i) / kGroup;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = tb + j, p = first + t;
                const bool see = own ? t <= row && t < a.rows : p >= 0 && anchor + row - p < kWindow;
                weight[t * kQueries + qb + i] = see ? s[i][j] * 0.08838834764831845f : -INFINITY;  // 1 / sqrt(128)
            }
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int i = warp; i < queries; i += 4) {              // one warp per query, one lane per token
        const float s = weight[lane * kQueries + i];
        float m = s;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        const float w = s == -INFINITY ? 0.0f : expf(s - m);
        float l = w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
        weight[lane * kQueries + i] = w;
        if (lane == 0) reinterpret_cast<float2*>(ml)[i] = make_float2(m, l);
    }
    __syncthreads();
    float4* out = reinterpret_cast<float4*>(a.part) + (static_cast<std::size_t>(head) * (kParts + 1) + part) * kQueries * (kHeadDim / 4);
#pragma unroll 1
    for (int b = warp; b < queries / 4; b += 4) {          // 4 queries, one lane per 4 values
        float4 o[4] = {};
        for (int t = 0; t < kPart; ++t) {
            const float4 w = reinterpret_cast<const float4*>(weight)[t * (kQueries / 4) + b], x = v[t * 32 + lane];
            const float f[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = make_float4(fmaf(f[i], x.x, o[i].x), fmaf(f[i], x.y, o[i].y), fmaf(f[i], x.z, o[i].z), fmaf(f[i], x.w, o[i].w));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) out[(4 * b + i) * 32 + lane] = o[i];
    }
}

// D = A * B + C on the FP16 tensor cores with FP32 sums. Lane l has i = l / 4, j = l % 4. a: rows i and i + 8 of A, columns 2 j, 2 j + 1 and 8 more;
// b: column i of B, rows 2 j, 2 j + 1 and 8 more; c: rows i (c[0], c[1]) and i + 8 (c[2], c[3]), columns 2 j, 2 j + 1.
__device__ __forceinline__ void mma16(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The same as attention_kernel with queries and weights rounded to FP16. One block of 16 warps holds TEAMS parts of kPart tokens, 2 or 4. Normalising and rotating the
// queries costs more than the tensor cores and waits for latencies, so all warps share it. Then four warps take one part each, a warp 16 queries.
// 2 parts give 66 blocks, 4 parts 34: a card with fewer than 66 SMs does those in one wave.
// The weights never leave the registers, because the scores of an MMA lie in the lanes that need them for the next one.
constexpr std::size_t mma_smem(int teams) { return static_cast<std::size_t>(kQueries + 2 * teams * kPart) * kHeadDim * sizeof(std::uint16_t); }
template <int kTeams, bool kEarly>
__global__ void attention_mma_kernel(Attention a) {
    extern __shared__ std::uint32_t pairs[];
    glue::enter<kEarly>();
    constexpr int kWords = kHeadDim / 2, kBlocks = kPart / 8, kHeld = kTeams * kPart;  // kHeld: tokens per block
    std::uint32_t* q = pairs;                              // [64 queries][64 pairs]
    std::uint32_t* k = q + kQueries * kWords;              // [kHeld tokens][64 pairs]
    std::uint32_t* v = k + kHeld * kWords;
    const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u), team = warp >> 2;
    const int part0 = static_cast<int>(blockIdx.x) * kTeams, head = static_cast<int>(blockIdx.y), anchor = a.state->pos, first0 = anchor - kWindow + part0 * kPart, queries = a.rows * kGroup;
    const bool own = part0 == kParts;                      // the last block holds only the block's own rows, in the first team
    float2* ml0 = reinterpret_cast<float2*>(a.part_ml) + (static_cast<std::size_t>(head) * (kParts + 1) + part0) * kQueries;
    if (!own && first0 + kHeld <= 0) {
        for (int i = 0; i < kTeams; ++i) {
            if (static_cast<int>(threadIdx.x) < queries) ml0[i * kQueries + threadIdx.x] = make_float2(-INFINITY, 0.0f);
        }
        return;
    }
    // All loads go out together: one after the other, each of them costs a full trip to the L2 cache.
    constexpr int kTurns = kHeld / 16, kQueryTurns = kQueries / 16;
    uint2 kt[kTurns], vt[kTurns];
    float4 x[kQueryTurns];
#pragma unroll
    for (int i = 0; i < kTurns; ++i) {
        const int t = 16 * i + warp;
        kt[i] = vt[i] = make_uint2(0u, 0u);
        // Load only rows that some query sees: the others may never have been written. A weight of 0 does not hide a NaN: 0 * NaN = NaN
        if (!own && first0 + t >= 0 && first0 + t > anchor - kWindow) {
            const std::size_t at = (static_cast<std::size_t>(head) * kRing + ((first0 + t) & (kRing - 1))) * (kHeadDim / 4) + lane;
            kt[i] = reinterpret_cast<const uint2*>(a.cache_k)[at];
            vt[i] = reinterpret_cast<const uint2*>(a.cache_v)[at];
        }
    }
#pragma unroll
    for (int i = 0; i < kQueryTurns; ++i) {
        const int query = 16 * i + warp, h = head * kGroup + (query & (kGroup - 1));
        x[i] = load4(a.qkv, (static_cast<std::size_t>(query >> 3) * kQkv + h * kHeadDim) / 4 + lane, query < queries);
    }
    if (own && warp < a.rows) {
        const std::size_t at = (static_cast<std::size_t>(warp) * kQkv + kDim + head * kHeadDim) / 4 + lane;
        kt[0] = pack_half4(norm_rotate(load4(a.qkv, at, true), a.norm_k, a.freq, anchor + warp));
        vt[0] = pack_half4(load4(a.qkv, at + kKvHeads * kHeadDim / 4, true));
    }
#pragma unroll
    for (int i = 0; i < kTurns; ++i) {
        reinterpret_cast<uint2*>(k)[(16 * i + warp) * 32 + lane] = kt[i];
        reinterpret_cast<uint2*>(v)[(16 * i + warp) * 32 + lane] = vt[i];
    }
#pragma unroll
    for (int i = 0; i < kQueryTurns; ++i) {
        const int query = 16 * i + warp;
        if (query < queries) reinterpret_cast<uint2*>(q)[query * 32 + lane] = pack_half4(norm_rotate(x[i], a.norm_q, a.freq, anchor + (query >> 3)));
    }
    __syncthreads();
    const int q0 = 16 * (warp & 3), i = lane >> 2, j = lane & 3;
    if (team >= kTeams || q0 >= queries || (own && team > 0)) return;
    const int part = part0 + team, first = first0 + team * kPart;
    k += team * kPart * kWords;
    v += team * kPart * kWords;
    float2* ml = ml0 + team * kQueries;
    float s[kBlocks][4] = {};
#pragma unroll
    for (int d = 0; d < kWords; d += 8) {                  // 16 of the 128 values
        const std::uint32_t *x = q + (q0 + i) * kWords + d + j, *y = x + 8 * kWords;
        const std::uint32_t f[4] = {x[0], y[0], x[4], y[4]};
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            const std::uint32_t* z = k + (8 * b + i) * kWords + d + j;
            mma16(s[b], f, z[0], z[4]);
        }
    }
    // Softmax of rows i and i + 8 over the tokens of this part
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    const int row[2] = {(q0 + i) / kGroup, (q0 + i + 8) / kGroup};
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int t = 8 * b + 2 * j + (e & 1), p = first + t, r = row[e >> 1];
            const bool see = own ? t <= r && t < a.rows : p >= 0 && anchor + r - p < kWindow;
            s[b][e] = see ? s[b][e] * 0.08838834764831845f : -INFINITY;
            m[e >> 1] = fmaxf(m[e >> 1], s[b][e]);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        m[h] = fmaxf(m[h], __shfl_xor_sync(0xFFFFFFFFu, m[h], 1));
        m[h] = fmaxf(m[h], __shfl_xor_sync(0xFFFFFFFFu, m[h], 2));
    }
    std::uint32_t w[kBlocks][2];
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float e0 = s[b][2 * h] == -INFINITY ? 0.0f : expf(s[b][2 * h] - m[h]), e1 = s[b][2 * h + 1] == -INFINITY ? 0.0f : expf(s[b][2 * h + 1] - m[h]);
            const std::uint32_t h0 = half_word(e0), h1 = half_word(e1);
            l[h] += dense::half_bits(h0) + dense::half_bits(h1);  // the sum of the weights as they are used
            w[b][h] = h0 | h1 << 16;
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        l[h] += __shfl_xor_sync(0xFFFFFFFFu, l[h], 1);
        l[h] += __shfl_xor_sync(0xFFFFFFFFu, l[h], 2);
        if (j == 0) ml[q0 + i + 8 * h] = make_float2(m[h], l[h]);
    }
    float* out = a.part + (static_cast<std::size_t>(head) * (kParts + 1) + part) * kQueries * kHeadDim + static_cast<std::size_t>(q0 + i) * kHeadDim;
    const std::uint16_t* v16 = reinterpret_cast<const std::uint16_t*>(v);
#pragma unroll 4
    for (int n = 0; n < kHeadDim / 8; ++n) {               // 8 of the 128 values
        float o[4] = {};
#pragma unroll
        for (int b = 0; b < kBlocks; b += 2) {
            const std::uint32_t f[4] = {w[b][0], w[b][1], w[b + 1][0], w[b + 1][1]};
            const std::uint16_t* z = v16 + (8 * b + 2 * j) * kHeadDim + 8 * n + i;
            mma16(o, f, z[0] | static_cast<std::uint32_t>(z[kHeadDim]) << 16, z[8 * kHeadDim] | static_cast<std::uint32_t>(z[9 * kHeadDim]) << 16);
        }
        *reinterpret_cast<float2*>(out + 8 * n + 2 * j) = make_float2(o[0], o[1]);
        *reinterpret_cast<float2*>(out + 8 * kHeadDim + 8 * n + 2 * j) = make_float2(o[2], o[3]);
    }
}

// Joins the parts. Grid: x = row * 8 + head of the group, y = key/value head: one block per query row, on as many SMs as possible. 8 warps take 9 parts each, so
// that all loads of a query are under way at the same time. y[row][head * 128 + ...] is the input of the output projection.
template <bool kEarly>
__global__ void merge_kernel(const float* part, const float* part_ml, glue::Out<std::int8_t> y) {
    constexpr int kLoads = kParts / 32 + 1, kEach = 9;  // kParts is a multiple of 32, plus the block's own rows
    static_assert(8 * kEach > kParts, "every part needs a warp");
    __shared__ float4 sums[8][32];
    __shared__ float weight[32 * kLoads];
    glue::enter<kEarly>();
    const int query = static_cast<int>(blockIdx.x), head = static_cast<int>(blockIdx.y), warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u);
    const std::size_t base = static_cast<std::size_t>(head) * (kParts + 1);
    float r = 0.0f;
    if (warp == 0) {
        float m = -INFINITY;
        float2 ml[kLoads];
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int p = lane + 32 * i;
            ml[i] = p <= kParts ? reinterpret_cast<const float2*>(part_ml)[(base + p) * kQueries + query] : make_float2(-INFINITY, 0.0f);
            m = fmaxf(m, ml[i].x);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const float w = ml[i].y > 0.0f ? expf(ml[i].x - m) : 0.0f;
            total = fmaf(w, ml[i].y, total);
            weight[lane + 32 * i] = w;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) total += __shfl_xor_sync(0xFFFFFFFFu, total, o);
        r = __fdiv_rn(1.0f, total);
    }
    // The values do not wait for the weights. Parts without tokens leave them unwritten; their weight is 0, and they are dropped below.
    float4 v[kEach];
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const int p = warp * kEach + i;
        v[i] = p <= kParts ? reinterpret_cast<const float4*>(part)[((base + p) * kQueries + query) * (kHeadDim / 4) + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kEach; ++i) {
        const float w = weight[warp * kEach + i];           // 72 entries are used, 96 are there
        if (w > 0.0f) o = make_float4(fmaf(w, v[i].x, o.x), fmaf(w, v[i].y, o.y), fmaf(w, v[i].z, o.z), fmaf(w, v[i].w, o.w));
    }
    sums[warp][lane] = o;
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int i = 1; i < 8; ++i) o = glue::add4(o, sums[i][lane]);
        const int row = query >> 3, h = head * kGroup + (query & (kGroup - 1));
        glue::emit4(y, (static_cast<std::size_t>(row) * kDim + h * kHeadDim) / 4 + lane, make_float4(o.x * r, o.y * r, o.z * r, o.w * r), true);
    }
}

// ============================================================================
// The 16 best tokens per row
// ============================================================================
// The largest logit of every tile of 64 tokens. Rows 1 .. rows - 1 only: the row of the newest token has no draft.
// V: number of listed tokens, here and in top_kernel.
template <bool kEarly>
__global__ void tile_kernel(const float* logits, int V, float* tile_max) {
    glue::enter<kEarly>();
    const std::size_t row = blockIdx.y + 1;
    const int tile = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tile >= V / kTile) return;
    const float4* p = reinterpret_cast<const float4*>(logits + row * V + static_cast<std::size_t>(tile) * kTile);
    float m = -INFINITY;
#pragma unroll 4
    for (int i = 0; i < kTile / 4; ++i) {
        const float4 v = p[i];
        m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    tile_max[row * (V / kTile) + tile] = m;
}

using Key = unsigned long long;  // loop::composite(): value first, then the lower index; all different

// Ranks one key per thread among the first n threads' keys in shared memory. 0 = the largest.
__device__ __forceinline__ int rank_of(const Key* keys, int n, Key mine) {
    int r = 0;
#pragma unroll 8
    for (int i = 0; i < n; ++i) r += keys[i] > mine ? 1 : 0;
    return r;
}
// The 16 largest of 256 x P keys, P per thread, sorted into top[16]. The threads that hold the 16 largest thread maxima hold all 16 winners: a key outside
// has at least 16 larger ones. So 16 x P candidates are left, and P <= 16 makes that one per thread.
template <int P>
__device__ __forceinline__ void select16(const Key (&mine)[P], Key* scratch, Key* top) {
    static_assert(P <= 16, "one candidate per thread");
    const int t = static_cast<int>(threadIdx.x);
    Key best = mine[0];
#pragma unroll
    for (int i = 1; i < P; ++i) best = mine[i] > best ? mine[i] : best;
    scratch[t] = best;
    __syncthreads();
    const int r = rank_of(scratch, 256, best);
    __syncthreads();
    if (r < kTop) {
#pragma unroll
        for (int i = 0; i < P; ++i) scratch[r * P + i] = mine[i];
    }
    __syncthreads();
    if (t < kTop * P) {
        const Key c = scratch[t];
        const int s = rank_of(scratch, kTop * P, c);
        if (s < kTop) top[s] = c;
    }
    __syncthreads();
}

constexpr int kMaxTiles = 4096;
// One block of 256 threads per row: the 16 best tiles, then the 16 best of their 1024 tokens, best first, equal ones by lower id.
template <bool kEarly>
__global__ void top_kernel(const float* logits, const float* tile_max, int V, float* best_v, std::int32_t* best_id) {
    __shared__ Key scratch[256], top[kTop];
    glue::enter<kEarly>();
    const std::size_t row = blockIdx.x + 1;
    const int count = V / kTile, t = static_cast<int>(threadIdx.x);
    Key tiles[kMaxTiles / 256];
#pragma unroll
    for (int i = 0; i < kMaxTiles / 256; ++i) {
        const int at = t + 256 * i;
        tiles[i] = at < count ? loop::composite(loop::order_key(tile_max[row * count + at]), at) : static_cast<Key>(static_cast<std::uint32_t>(~at));
    }
    select16(tiles, scratch, top);
    const int tile = static_cast<int>(~static_cast<std::uint32_t>(top[t >> 4]));
    __syncthreads();                                       // everybody has read top
    const float4 v = reinterpret_cast<const float4*>(logits + row * V + static_cast<std::size_t>(tile) * kTile)[t & 15];
    const int id = tile * kTile + 4 * (t & 15);
    const Key four[4] = {loop::composite(loop::order_key(v.x), id), loop::composite(loop::order_key(v.y), id + 1), loop::composite(loop::order_key(v.z), id + 2),
                         loop::composite(loop::order_key(v.w), id + 3)};
    select16(four, scratch, top);
    if (t < kTop) {
        best_v[row * kTop + t] = loop::key_value(static_cast<std::uint32_t>(top[t] >> 32));
        best_id[row * kTop + t] = static_cast<int>(~static_cast<std::uint32_t>(top[t]));
    }
}

// ============================================================================
// The path through the candidates
// ============================================================================
struct Walk {
    const float* best_v;               // [8][16]
    const std::int32_t* best_id;
    const float* gate;                 // [8][256]
    const std::uint16_t *before, *after;
    const SampleParams* params;
    StepState* state;
    std::int32_t *tokens, *list_ids;
    float *list_p, *sure;
    int rows;
};

// One block of 512 threads: 16 candidates x 32 lanes, each lane 8 of the 256 values.
constexpr std::size_t kWalkSmem = kDrafts * kTop * 32 * sizeof(uint4);  // more than static shared memory allows
template <bool kEarly>
__global__ void walk_kernel(Walk a) {
    extern __shared__ uint4 after[];                       // [draft][candidate][lane]
    __shared__ float score[kTop], noisy[kTop], chances[kTop];
    __shared__ int newest;
    glue::enter<kEarly>();
    const int c = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u), drafts = a.rows - 1;
    const SampleParams p = *a.params;
    const int pos = a.state->pos;
    if (a.state->done != 0) return;                         // a queued step behind the end of the text
    int id[kDrafts];
    float value[kDrafts];
#pragma unroll
    for (int k = 0; k < kDrafts; ++k) {                     // everything that does not depend on the path, in one go
        id[k] = 0;
        value[k] = 0.0f;
        if (k < drafts) {
            id[k] = a.best_id[(k + 1) * kTop + c];
            value[k] = a.best_v[(k + 1) * kTop + c];
            after[(k * kTop + c) * 32 + lane] = reinterpret_cast<const uint4*>(a.after)[static_cast<std::size_t>(id[k]) * (kRank / 8) + lane];
        }
    }
    if (threadIdx.x == 0) newest = a.state->window[loop::kPast];
    __syncthreads();
    float chance = 1.0f;
#pragma unroll 1
    for (int k = 0; k < drafts; ++k) {
        const uint4 b = reinterpret_cast<const uint4*>(a.before)[static_cast<std::size_t>(newest) * (kRank / 8) + lane], s = after[(k * kTop + c) * 32 + lane];
        const float4 g = reinterpret_cast<const float4*>(a.gate)[(k + 1) * (kRank / 4) + 2 * lane], h = reinterpret_cast<const float4*>(a.gate)[(k + 1) * (kRank / 4) + 2 * lane + 1];
        float d = bf16(b.x & 0xFFFFu) * g.x * bf16(s.x & 0xFFFFu);
        d = fmaf(bf16(b.x >> 16) * g.y, bf16(s.x >> 16), d);
        d = fmaf(bf16(b.y & 0xFFFFu) * g.z, bf16(s.y & 0xFFFFu), d);
        d = fmaf(bf16(b.y >> 16) * g.w, bf16(s.y >> 16), d);
        d = fmaf(bf16(b.z & 0xFFFFu) * h.x, bf16(s.z & 0xFFFFu), d);
        d = fmaf(bf16(b.z >> 16) * h.y, bf16(s.z >> 16), d);
        d = fmaf(bf16(b.w & 0xFFFFu) * h.z, bf16(s.w & 0xFFFFu), d);
        d = fmaf(bf16(b.w >> 16) * h.w, bf16(s.w >> 16), d);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xFFFFFFFFu, d, o);
        if (lane == 0) {
            const float v = value[k] + d;
            const loop::Purpose purpose = p.accept == loop::Accept::kRatio ? loop::Purpose::kDraft : loop::Purpose::kRace;
            score[c] = v;
            noisy[c] = p.inv_t > 0.0f ? fmaf(v, p.inv_t, loop::race_noise(p.seed, purpose, pos + k, id[k])) : v;
        }
        __syncthreads();
        // One warp does the rest: lanes 0 .. 15 hold the candidates.
        if (c == 0) {
            const bool live = lane < kTop;
            const float v = live ? score[lane & 15] : -INFINITY;
            float m = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
            float w = live ? expf((v - m) * (p.inv_t > 0.0f ? p.inv_t : 1.0f)) : 0.0f, l = w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            bool stays = live;
            if (p.inv_t > 0.0f && (p.p_on || p.k_on)) {     // the main model's top-p and top-k, on the 16 candidates
                if (live) chances[lane & 15] = w / l;
                __syncwarp();
                const float mine = chances[lane & 15], most = p.p_on ? static_cast<float>(p.top_p) * 5.421010862427522e-20f : 2.0f;  // 2^-64
                float in_front = 0.0f;
                int rank = 0;
                for (int i = 0; i < kTop; ++i) {
                    const float other = chances[i];
                    const bool larger = other > mine || (other == mine && i < lane);
                    in_front += larger ? other : 0.0f;
                    rank += larger ? 1 : 0;
                }
                stays = live && (rank == 0 || (in_front < most && (!p.k_on || rank < p.top_k)));
                w = stays ? w : 0.0f;
                l = w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xFFFFFFFFu, l, o);
            }
            loop::Best best{stays ? noisy[lane & 15] : -INFINITY, stays ? lane : -1};
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const loop::Best other{__shfl_xor_sync(0xFFFFFFFFu, best.v, o), __shfl_xor_sync(0xFFFFFFFFu, best.id, o)};
                if (loop::beats(other, best)) best = other;  // equal scores: the token with the larger logit, then the lower id
            }
            const float w1 = live ? expf(v - m) : 0.0f;
            float l1 = w1;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) l1 += __shfl_xor_sync(0xFFFFFFFFu, l1, o);
            const int token = a.best_id[(k + 1) * kTop + (lane < kTop ? lane : 0)];
            if (live) {
                a.list_ids[k * kTop + lane] = token;
                a.list_p[k * kTop + lane] = p.inv_t > 0.0f ? w / l : lane == best.id ? 1.0f : 0.0f;
            }
            if (lane == best.id) {
                chance *= w1 / l1;
                a.sure[k] = chance;
                a.state->window[loop::kPast + 1 + k] = token;
                if (a.tokens != nullptr) a.tokens[pos + 1 + k] = token;
                newest = token;
            }
            chance = __shfl_sync(0xFFFFFFFFu, chance, best.id);
        }
        __syncthreads();
    }
}

// ============================================================================
// Host side
// ============================================================================
// How many rows the main step should take, 1, 4 or 8, given sure[7] of a draft step with 8 rows, for greedy text and for Accept::kSame. us[3]: time of a
// whole step with 1, 4 and 8 rows, the draft step included, because it has already run. Draft k is taken to be accepted with probability sure[k - 1] ^ power,
// and the M with the most expected tokens per time wins.
//
// NOT WITH THE RATIO RULE: sampling with Accept::kRatio returns 0, use a fixed M there. sure[] belongs to the drafts that were drawn. An unlikely draft would lead to M = 1
// and never be checked, so the drafts that are checked would no longer follow the probabilities in list_p, and the text would no longer follow the main model. On
// real texts the first token of a step was off by a total variation of 0.04, towards the likely tokens. With kSame and greedily the text does not depend on the drafts at all,
// so any choice is allowed. A choice that does not look at the drafts of this step, for example from the steps before, would be allowed for kRatio too.
//
// The two exponents are fitted on texts that Qwen4 (IQ3_XXS) wrote itself, 24 greedy ones and 24 at temperature 1 with top-k 20 and top-p 0.95, a third each prose,
// code and chat, with acceptance simulated in PyTorch. At assumed step times of 2.07, 3.21 and 4.55 ms plus 0.32 ms for the draft the rule gives 1.58 times the speed of
// one token per step for greedy text, against 1.49 with M = 4 and 1.26 with M = 8 in every step; for kSame at temperature 1 1.38 against 1.33 and 1.06. (kRatio with
// M = 4 in every step: 1.38.) An exponent fitted on one half of the texts loses less than 1% on the other half, and so does the exponent 1 for all: the exponent
// hardly matters, the step times do. Measure them on the card in use.
constexpr float kPowerGreedy = 1.5f, kPowerSampling = 0.9f;
inline int choose_rows(const SampleParams& p, const float* sure7, const float* us) {
    const bool sampling = p.inv_t > 0.0f;
    if (sampling && p.accept == loop::Accept::kRatio) return 0;
    const float power = sampling ? kPowerSampling : kPowerGreedy;
    float expected = 1.0f, best = 1.0f / us[0];
    int rows = 1;
    for (int k = 0; k < kDrafts; ++k) {
        expected += std::pow(sure7[k], power);
        const int step = k == 2 ? 1 : k == kDrafts - 1 ? 2 : 0;
        if (step > 0 && expected / us[step] > best) {
            best = expected / us[step];
            rows = k + 2;
        }
    }
    return rows;
}

// The kinds of launches of a draft step. Plan::leave_out is for measurements only: the step without one kind shows what that kind costs in the chain.
enum class Part : int { kGather, kFc, kContextNorm, kContextKv, kStore, kEnter, kConvWeights, kConv, kQkv, kAttention, kMerge, kO, kLeave, kGateUp, kSwiGlu, kDown, kGate, kHead, kTile, kTop, kWalk, kCount };

struct Product {  // one matrix: the configuration of the path that the drafter uses
    dense::Config fp32;
    q4::Config four;
};
struct Plan {
    bool exact_attention = false;  // true: FP32 throughout instead of FP16 queries and weights on the tensor cores
    int teams = 2;                 // of attention_mma_kernel: 2 or 4
    bool early_trigger = false;    // see the top of the file
    unsigned unlinked = 0;         // bit i (Part): launch kind i without the PDL attribute, in a chain that is linked otherwise
    unsigned leave_out = 0;        // measurements only, bit i: skip the launches of kind i; the drafts are garbage then
    Product fc, context_kv, conv, qkv, o, gate_up, down, gate;
    dense::Config head;
};

// Settings of the Q4_0 products found by a search inside the whole captured step, 3 to 5% faster than q4::default_config(). RTX 5090 for BW_BIG, RTX 5070 for
// BW_SMALL; BW_MID was not measured and keeps the defaults. Kernels with 4 rows per lane need more than 64 registers per thread.
inline void use_tuned_products(Plan& p, const Card& card, int rows, int context_rows) {
    const auto set = [](Product& c, int lane_rows, int groups, int warps, int split) {
        c.four.mma = false;
        c.four.batch = 1;
        c.four.rows = lane_rows;
        c.four.groups = groups;
        c.four.warps = warps;
        c.four.split = split;
        c.four.exact_shape = false;
    };
    if (card.tier == Tier::BW_BIG && rows == 4) {
        set(p.gate_up, 2, 2, 2, 1);
        set(p.down, 4, 1, 4, 2);
        set(p.conv, 4, 1, 4, 2);
    } else if (card.tier == Tier::BW_BIG) {
        set(p.down, 4, 1, 8, 2);
        set(p.qkv, 4, 1, 2, 2);
        set(p.o, 4, 1, 8, 2);
        set(p.conv, 4, 1, 4, 2);
    } else if (card.tier == Tier::BW_SMALL && rows == 4) {
        set(p.gate_up, 2, 2, 4, 1);
        set(p.down, 4, 1, 4, 2);
        set(p.conv, 4, 1, 2, 2);
    } else if (card.tier == Tier::BW_SMALL) {
        set(p.gate_up, 4, 2, 2, 2);
        set(p.down, 4, 1, 2, 2);
        set(p.o, 4, 1, 2, 1);
        set(p.conv, 4, 1, 8, 2);
        if (context_rows == 8) set(p.fc, 4, 1, 2, 2);
    }
}

inline Plan make_plan(const Card& card, const Drafter& d, bool early_trigger = false) {
    Plan p;
    p.early_trigger = early_trigger;
    const auto product = [&](int M, int N, int K) {
        Product c;
        if (d.w.path == Path::kFp32) c.fp32 = dense::default_config<ActF32>(card, d.w.fmt, M, N, K);
        else c.four = q4::default_config(card, q4::Format::Q4_0, M, N, K, 1, /*pdl=*/true, early_trigger);
        if (early_trigger) c.fp32.order = dense::Order::kSolo;
        return c;
    };
    const int M = d.rows, C = d.context_rows;
    p.fc = product(C, kDim, kTaps * kDim);
    p.context_kv = product(C, kQkv, kDim);
    p.conv = product(M, kConvOut, kDim);
    p.qkv = product(M, kQkv, kDim);
    p.o = product(M, kDim, kDim);
    p.gate_up = product(M, 2 * kFfn, kDim);
    p.down = product(M, kDim, kFfn);
    p.gate = product(M, kRank, kDim);
    p.head = d.w.path == Path::kFp32 ? dense::default_config<ActQ16>(card, d.w.head_fmt, M, d.w.listed, kDim) : dense::default_config<ActQ81>(card, d.w.head_fmt, M, d.w.listed, kDim);
    if (early_trigger) p.head.order = dense::Order::kSolo;
    p.exact_attention = d.w.path == Path::kFp32;
    p.teams = card.sm_count < kKvHeads * (kParts / 2 + 1) ? 4 : 2;
    if (d.w.path == Path::k4Bit) use_tuned_products(p, card, M, C);
    return p;
}

inline cudaError_t launch_attention(const Attention& a, int teams, bool early, cudaStream_t s, bool pdl) {
    if (teams != 2 && teams != 4) return cudaErrorInvalidValue;
    const auto kernel = teams == 2 ? (early ? attention_mma_kernel<2, true> : attention_mma_kernel<2, false>) : (early ? attention_mma_kernel<4, true> : attention_mma_kernel<4, false>);
    return launch(kernel, dim3(static_cast<unsigned>(kParts / teams + 1), kKvHeads), dim3(512), mma_smem(teams), s, pdl, a);
}

template <class Act>
inline GroupedGemv<Act> dense_product(const std::uint8_t* w, Act x, float* y, int M, int N, int K) {
    GroupedGemv<Act> g{};
    g.experts.count = 1;
    g.dense = w;
    g.x = x;
    g.y = y;
    g.M = M;
    g.N = N;
    g.K = K;
    g.shared_x = true;
    return g;
}
// y = W x, with x in the form of the path: f (FP32) or q (Q8_1)
template <bool FP32>
inline cudaError_t multiply(const Weights& w, const Product& c, const std::uint8_t* matrix, const float* f, const Quantised& q, float* y, int M, int N, int K, cudaStream_t s, bool pdl) {
    if (w.path == Path::k4Bit) return q4::launch_as<q4::Format::Q4_0>(dense_product(matrix, ActQ81{q.q, q.m}, y, M, N, K), c.four, s, pdl);
    if constexpr (FP32) {
        const GroupedGemv<ActF32> g = dense_product(matrix, ActF32{f}, y, M, N, K);
        return w.fmt == Fmt::BF16 ? dense::launch_as<Fmt::BF16>(g, c.fp32, s, pdl) : w.fmt == Fmt::Q8_0 ? dense::launch_as<Fmt::Q8_0>(g, c.fp32, s, pdl) : cudaErrorInvalidValue;
    } else {
        static_cast<void>(f);
        return cudaErrorNotSupported;
    }
}
template <class Act>
inline cudaError_t multiply_head(const Weights& w, const dense::Config& c, Act x, float* y, int M, cudaStream_t s, bool pdl) {
    const GroupedGemv<Act> g = dense_product(w.head, x, y, M, w.listed, kDim);
    return w.head_fmt == Fmt::Q6_K ? dense::launch_as<Fmt::Q6_K>(g, c, s, pdl) : w.head_fmt == Fmt::Q8_0 ? dense::launch_as<Fmt::Q8_0>(g, c, s, pdl) : cudaErrorInvalidValue;
}
// Where a kernel in front of a product writes its rows. keep: somebody reads them in FP32 too.
inline glue::Out<std::int8_t> rows_out(const Weights& w, float* f, const Quantised& q, bool keep) {
    const bool four = w.path == Path::k4Bit;
    return {four && !keep ? nullptr : f, four ? q.q : nullptr, four ? q.m : nullptr};
}

#define DFLASH2_TRY(kind, call)                                                \
    do {                                                                       \
        if ((p.leave_out >> static_cast<int>(Part::kind) & 1u) == 0) {         \
            const bool pdl = linked && (p.unlinked >> static_cast<int>(Part::kind) & 1u) == 0; \
            const cudaError_t e_ = (call);                                     \
            if (e_ != cudaSuccess) return e_;                                  \
        }                                                                      \
    } while (0)

// Every entry asks here before it launches anything: do the settings of today fit the scratch memory? It was laid out for one number of listed tokens. Weights with another one need
// scratch memory of their own; with a larger one the head product would write past the end.
inline bool fits(const Drafter& d) {
    return d.s.made_for.listed == d.w.listed && d.w.listed % (4 * kTile) == 0 && d.w.listed >= kTop * kTile && d.w.listed <= kMaxTiles * kTile;
}
inline bool block_fits(const Drafter& d) { return fits(d) && (d.rows == 4 || d.rows == 8); }
// The accepted tokens of the step before go into the cache: 1, 4 or 8 rows from the main step. state = nullptr: rows of positions first, first + 1, ... instead. norm_k: device array with the kLayers addresses Layer::norm_k.
template <bool FP32 = false>
inline cudaError_t launch_context_rows(const Drafter& d, const Plan& p, const float* const* norm_k, const StepState* state, int first, cudaStream_t s, bool linked) {
    if (!fits(d) || (d.context_rows != 1 && d.context_rows != 4 && d.context_rows != 8) || (!FP32 && d.w.path != Path::k4Bit)) return cudaErrorInvalidValue;  // more rows would leave the scratch memory
    const Weights& w = d.w;
    const Scratch& t = d.s;
    const int M = d.context_rows;
    const unsigned C = static_cast<unsigned>(M);
    const glue::Trigger trigger = p.early_trigger ? glue::Trigger::kEarly : glue::Trigger::kAfterWait;
    DFLASH2_TRY(kGather, launch(p.early_trigger ? gather_kernel<true> : gather_kernel<false>, dim3(kTaps, C), dim3(256), 0, s, pdl, d.taps[0], d.taps[1], d.taps[2], d.taps[3], d.taps[4], rows_out(w, t.mixed, t.mixed8, false)));
    DFLASH2_TRY(kFc, multiply<FP32>(w, p.fc, w.fc, t.mixed, t.mixed8, t.fused, M, kDim, kTaps * kDim, s, pdl));
    DFLASH2_TRY(kContextNorm, glue::launch_rmsnorm(t.fused, w.norm_context, rows_out(w, t.context, t.context8, false), M, kDim, kEps, s, pdl, trigger));
    DFLASH2_TRY(kContextKv, multiply<FP32>(w, p.context_kv, w.context_kv, t.context, t.context8, t.context_kv, M, kQkv, kDim, s, pdl));
    DFLASH2_TRY(kStore, launch(p.early_trigger ? store_kernel<true> : store_kernel<false>, dim3(kLayers, C), dim3(128), 0, s, pdl, static_cast<const float*>(t.context_kv), norm_k, w.freq, state, first, d.cache_k, d.cache_v));
    return cudaSuccess;
}

template <bool FP32 = false>
inline cudaError_t launch_context(const Drafter& d, const Plan& p, const float* const* norm_k, cudaStream_t s, bool linked) {
    return launch_context_rows<FP32>(d, p, norm_k, d.state, 0, s, linked);
}

// Cache rows for `count` tokens of a prompt block, see PROMPT at the top. taps[i]: [count][2048] FP32, 16-byte aligned, unchanged until this has run.
template <bool FP32 = false>
inline cudaError_t launch_prompt(Drafter d, const Card& card, const float* const* norm_k, const float* const* taps, int first, int count, int end, cudaStream_t s, bool linked) {
    if (!fits(d) || first < 0 || count < 0 || first + count > end) return cudaErrorInvalidValue;
    int row = end - (kWindow - 1) - first;  // the first query stands at `end` and sees kWindow - 1 positions in front of it
    row = row < 0 ? 0 : row;
    for (const int rows : {8, 4, 1}) {
        if (row + rows > count) continue;
        d.context_rows = rows;
        const Plan p = make_plan(card, d);
        for (; row + rows <= count; row += rows) {
            for (int i = 0; i < kTaps; ++i) d.taps[i] = taps[i] + static_cast<std::size_t>(row) * kDim;
            const cudaError_t e = launch_context_rows<FP32>(d, p, norm_k, nullptr, first + row, s, linked);
            if (e != cudaSuccess) return e;
        }
    }
    return cudaSuccess;
}

template <bool FP32 = false>
inline cudaError_t launch_block(const Drafter& d, const Plan& p, cudaStream_t s, bool linked) {
    if (!block_fits(d)) return cudaErrorInvalidValue;
    const Weights& w = d.w;
    const Scratch& t = d.s;
    const int M = d.rows;
    const unsigned R = static_cast<unsigned>(M);
    const StepState* state = d.state;
    const glue::Trigger trigger = p.early_trigger ? glue::Trigger::kEarly : glue::Trigger::kAfterWait;
    const auto merge = p.early_trigger ? merge_kernel<true> : merge_kernel<false>;
    const float *y = t.y, *dyn = t.dyn, *h = t.h;
    const glue::Out<std::int8_t> h_out = rows_out(w, t.h, t.h8, true), u_out = rows_out(w, t.u, t.u8, false);
    DFLASH2_TRY(kEnter, launch(p.early_trigger ? enter_kernel<true> : enter_kernel<false>, dim3(R), dim3(256), 0, s, pdl, w.embedding, w.mask_id, state, w.layer[0].norm_attn, t.x, h_out));
    for (int i = 0; i < kLayers; ++i) {
        const Layer& l = w.layer[i];
        const std::size_t plane = static_cast<std::size_t>(i) * kKvHeads * kRing * kHeadDim;
        DFLASH2_TRY(kConvWeights, multiply<FP32>(w, p.conv, l.conv_attn, t.h, t.h8, t.dyn, M, kConvOut, kDim, s, pdl));
        DFLASH2_TRY(kConv, launch(p.early_trigger ? conv_kernel<true> : conv_kernel<false>, dim3(R), dim3(256), 0, s, pdl, h, dyn, l.kernel_attn, u_out));
        DFLASH2_TRY(kQkv, multiply<FP32>(w, p.qkv, l.qkv, t.u, t.u8, t.qkv, M, kQkv, kDim, s, pdl));
        const Attention a{t.qkv, l.norm_q, l.norm_k, w.freq, state, d.cache_k + plane, d.cache_v + plane, t.part, t.part_ml, M};
        if constexpr (FP32) {
            if (p.exact_attention) DFLASH2_TRY(kAttention, launch(p.early_trigger ? attention_kernel<true> : attention_kernel<false>, dim3(kParts + 1, kKvHeads), dim3(128), kAttentionSmem, s, pdl, a));
        }
        if (!p.exact_attention) DFLASH2_TRY(kAttention, launch_attention(a, p.teams, p.early_trigger, s, pdl));
        DFLASH2_TRY(kMerge, launch(merge, dim3(R * kGroup, kKvHeads), dim3(256), 0, s, pdl, static_cast<const float*>(t.part), static_cast<const float*>(t.part_ml), u_out));
        DFLASH2_TRY(kO, multiply<FP32>(w, p.o, l.o, t.u, t.u8, t.y, M, kDim, kDim, s, pdl));
        DFLASH2_TRY(kLeave, launch(p.early_trigger ? leave_kernel<std::int8_t, true> : leave_kernel<std::int8_t, false>, dim3(R), dim3(256), 0, s, pdl, y, dyn, l.kernel_attn, l.norm_ffn, t.x, h_out));
        DFLASH2_TRY(kConvWeights, multiply<FP32>(w, p.conv, l.conv_ffn, t.h, t.h8, t.dyn, M, kConvOut, kDim, s, pdl));
        DFLASH2_TRY(kConv, launch(p.early_trigger ? conv_kernel<true> : conv_kernel<false>, dim3(R), dim3(256), 0, s, pdl, h, dyn, l.kernel_ffn, u_out));
        DFLASH2_TRY(kGateUp, multiply<FP32>(w, p.gate_up, l.gate_up, t.u, t.u8, t.ffn, M, 2 * kFfn, kDim, s, pdl));
        DFLASH2_TRY(kSwiGlu, glue::launch_swiglu(t.ffn, rows_out(w, t.act, t.act8, false), nullptr, 1, M, kFfn, INFINITY, s, pdl, trigger));
        DFLASH2_TRY(kDown, multiply<FP32>(w, p.down, l.down, t.act, t.act8, t.y, M, kDim, kFfn, s, pdl));
        const bool last = i + 1 == kLayers;
        const float* norm = last ? w.norm_final : w.layer[i + 1].norm_attn;
        if (last && w.path == Path::kFp32) {
            DFLASH2_TRY(kLeave, launch(p.early_trigger ? leave_kernel<std::int16_t, true> : leave_kernel<std::int16_t, false>, dim3(R), dim3(256), 0, s, pdl, y, dyn, l.kernel_ffn, norm, t.x, glue::Out<std::int16_t>{t.h, t.h16, t.h8.m}));
        } else {
            DFLASH2_TRY(kLeave, launch(p.early_trigger ? leave_kernel<std::int8_t, true> : leave_kernel<std::int8_t, false>, dim3(R), dim3(256), 0, s, pdl, y, dyn, l.kernel_ffn, norm, t.x, h_out));
        }
    }
    return cudaSuccess;
}

template <bool FP32 = false>
inline cudaError_t launch_select(const Drafter& d, const Plan& p, cudaStream_t s, bool linked) {
    if (!block_fits(d)) return cudaErrorInvalidValue;
    const Weights& w = d.w;
    const Scratch& t = d.s;
    const int M = d.rows;
    const unsigned R = static_cast<unsigned>(M);
    DFLASH2_TRY(kGate, multiply<FP32>(w, p.gate, w.gate, t.h, t.h8, t.gate, M, kRank, kDim, s, pdl));
    if (w.path == Path::k4Bit) {
        DFLASH2_TRY(kHead, multiply_head(w, p.head, ActQ81{t.h8.q, t.h8.m}, t.logits, M, s, pdl));
    } else if constexpr (FP32) {
        DFLASH2_TRY(kHead, multiply_head(w, p.head, ActQ16{t.h16, t.h8.m}, t.logits, M, s, pdl));
    }
    const unsigned tiles = static_cast<unsigned>(w.listed / kTile);
    DFLASH2_TRY(kTile, launch(p.early_trigger ? tile_kernel<true> : tile_kernel<false>, dim3((tiles + 255) / 256, R - 1), dim3(256), 0, s, pdl, static_cast<const float*>(t.logits), w.listed, t.tile_max));
    DFLASH2_TRY(kTop, launch(p.early_trigger ? top_kernel<true> : top_kernel<false>, dim3(R - 1), dim3(256), 0, s, pdl, static_cast<const float*>(t.logits), static_cast<const float*>(t.tile_max), w.listed, t.best_v, t.best_id));
    const Walk k{t.best_v, t.best_id, t.gate, w.before, w.after, d.params, d.state, d.tokens, d.list_ids, d.list_p, d.sure, M};
    DFLASH2_TRY(kWalk, launch(p.early_trigger ? walk_kernel<true> : walk_kernel<false>, dim3(1), dim3(512), kWalkSmem, s, pdl, k));
    return cudaSuccess;
}

template <bool FP32 = false>
inline cudaError_t launch_draft_step(const Drafter& d, const Plan& p, const float* const* norm_k, cudaStream_t s, bool linked) {
    if (!block_fits(d) || (d.context_rows != 1 && d.context_rows != 4 && d.context_rows != 8)) return cudaErrorInvalidValue;
    if (!FP32 && (d.w.path != Path::k4Bit || p.exact_attention)) return cudaErrorNotSupported;
    cudaError_t e = launch_context<FP32>(d, p, norm_k, s, linked);
    if (e == cudaSuccess) e = launch_block<FP32>(d, p, s, linked);
    return e == cudaSuccess ? launch_select<FP32>(d, p, s, linked) : e;
}
#undef DFLASH2_TRY

}  // namespace strata::cuda::sm120_v3::dflash2
