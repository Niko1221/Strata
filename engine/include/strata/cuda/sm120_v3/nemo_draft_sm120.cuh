#pragma once
// nemo_draft_sm120.cuh — the draft layer of NemoChonk-Nano-95B-A7B on the GPU, for NVIDIA Blackwell (sm_120 / sm_120a): block 40 of the public draft file, one sparse
// attention and one MoE with 512 experts, used once per drafted token between two steps of the main model.
//
//   Drafter d;  d.card = card;  d.layer = {...};  d.main = {...};  d.levels / d.head_book = codebooks;     // device addresses, see the structs
//   d.cap = Drafter::cap_for(max_pos);   // cache rows; max_pos: the longest text, as in the main decoder's settings. The main decoder's own number of rows can be too small
//   d.bind(memory);                      // Drafter::bytes(card, cap, listed) bytes of device memory. Another card, cap or listed afterwards needs another bind()
//   d.prepare(stream);                   // once, and again for another layer
//   A captured graph keeps the memory, the addresses in main and layer, host and the codebooks. Set them before the capture. To change one: destroy all graphs, d.captured = false,
//   bind(), prepare(), reset(), capture again. Until then reset() and every launch refuse. Only main.hidden may differ from launch to launch.
//   d.reset(stream);                     // a new text, behind the main decoder's reset(): refuses a text limit that the cache rows are too few for
//   d.launch_prompt(states, first, count, stream, pdl);     // the prompt: cache rows of `count` tokens, in pieces of 4
//   d.launch_context<R>(stream, pdl);    // behind a step with up to R rows that is followed by a step without drafts: only the cache rows of its tokens
//   d.launch_first<R>(stream, pdl);      // the same and the first draft
//   d.launch_next(1, stream, pdl);       // the second draft; launch_next(2, ...) the third
// Capture them behind the main step into one linked graph. Whether a second draft pays can be decided behind the first one, by choose_rule(): on the GPU, with a switch node in
// the graph (step_switch_sm120.cuh), or by the host with graphs of their own. Both were equally fast in the loop with the real model.
//
// FORMULAS (measured on the public files by Task 23). rms(a) = a / sqrt(mean(a^2) + 1e-5). Position t: the main model has read x[0 .. t] and produced x[t + 1].
//   x0 = eh * [ rms(embedding of x[t + 1]) * enorm | rms(h) * hnorm ]       h: the main model's state behind output_norm at t; in the next use the state of this one behind
//   a  = rms(x0) * attn_norm;  y = o * attention(a), as in the main model's sparse blocks                                                              shared_head_norm
//   h1 = x0 + y
//   o  = h1 + shared expert(rms(h1) * ffn_norm) + latent_up * (rms(sum of the 10 experts) * routed_norm),  the experts and the router read rms(x0) * moe_norm
//   logits = main model's output matrix * (rms(o) * shared_head_norm)
// The attention sees the rows of the first use at all earlier positions, which have the main model's own states, and the rows of the uses in front of it. Both are ordinary
// cache rows: use u writes row t + u, and the next step writes the rows of accepted tokens again, with the main model's states.
//
// FORMATS. Large matrices and experts in IQ4_XS (convert() makes it from the file's MXFP4 and Q8_0), small ones in Q8_0, inputs of all products in Q8_1. Drafts come from the
// first `listed` rows of the main model's output matrix. On text that the model wrote itself this keeps the tokens per step of the exact layer (reference\nemo_cheaper.py).
//
// INPUT   state, tokens, params of step_loop_sm120.cuh; main.hidden [M][3072] FP32, the state behind output_norm of the rows of the step before. Row m counts if
//         m < state->advance. It must stay unchanged until the first kernel here has read it.
// OUTPUT  state->window[5 + u] and tokens[pos + 1 + u] = draft u; Report u in device memory and, if `host` is set, in pinned memory: written last, for a host that waits.
//         Behind the end of the text, and behind a step that did not count (advance = 0), window and tokens stay as they are; the report then has token -1.
// SAMPLING. Greedy, or temperature with the noise of the main model's own draw at the row that checks the draft (Accept::kSame). min-p is applied up to rare exceptions. Top-k,
//         top-p and the repetition penalty are not: the text stays exact, because the main model checks every draft, but a few more drafts are refused.
//
// PDL. Every kernel waits before it reads anything that the chain writes, and triggers behind that wait. No pointer has __restrict__.

#include "glue_sm120.cuh"
#include "iqd_sm120.cuh"
#include "iqm_sm120.cuh"
#include "joint_sm120.cuh"
#include "sparse_step_sm120.cuh"
#include "step_loop_sm120.cuh"

#include <cstring>

namespace strata::cuda::sm120_v3::nemo_draft {

constexpr int kDim = 3072, kHeadsDim = 4096, kRow = 256, kIndexDim = 128, kProjected = 2 * kRow + kIndexDim, kIndexQuery = 512, kExperts = 512, kTopK = 10, kLatent = 768, kWidth = 4096;
constexpr int kMaxContext = 4, kMaxUses = 3, kBlocksDraw = 32;
constexpr float kNormEps = 1e-5f, kIndexEps = 1e-6f, kLimit = 16.0f, kRoutedScale = 3.16f;
constexpr int kDead = 8;  // the cache row that a step without a valid row writes: state->pos + kDead, behind the text
constexpr int kSpare = 16;  // cache rows behind the longest text. A text ends at position max_pos + 1 at the latest, and steps queued behind its end write row max_pos + 1 + kDead
static_assert(kSpare > 1 + kDead && kDead > kMaxUses);

struct Layer {  // device memory; matrices without padding, 16-byte aligned
    const std::uint8_t *eh, *q, *out, *shared_up, *shared_down, *latent_down, *latent_up;  // IQ4_XS: [3072][6144], [4096][3072], [3072][4096], [4096][3072], [3072][4096], [768][3072], [3072][768]
    const std::uint8_t *kvi, *index_q, *index_w, *router;                                  // Q8_0: k | v | index key [640][3072], [512][3072], [4][3072], [512][3072]
    const std::uint8_t *const *up, *const *down;                                           // IQ4_XS, [512] addresses: [4096][768], [768][4096]
    const float *enorm, *hnorm, *attn_norm, *moe_norm, *ffn_norm, *routed_norm, *head_norm, *index_q_norm, *index_q_bias, *index_k_norm, *index_k_bias, *router_bias;
};
struct Main {  // what comes from the main model
    const std::uint8_t* embedding;  // BF16 [V][3072]
    const std::uint8_t* output;     // IQ3_S, the first `listed` rows are read
    const float* hidden;            // [M][3072]
    loop::StepState* state;
    std::int32_t* tokens;
    const loop::SampleParams* params;
};
struct alignas(16) Report {
    std::int32_t place;  // position of the draft in the text + 1, so that 0 means: nothing yet
    std::int32_t token;  // -1: no draft
    float p;             // its probability at temperature 1 among the listed tokens
    std::int32_t number;  // how many reports of all uses were written since reset(), this one included: a host that counts its launches waits for its number
};
struct alignas(32) DrawPart { float top, sum, value, logit; std::int32_t id, pad[3]; };

namespace detail {

using glue::emit4;
using glue::load4;
using glue::Out;
using Q8 = Out<std::int8_t>;

__device__ __forceinline__ void enter() {
    if (threadIdx.x < 32u) pdl_wait_fence_trigger();
    else pdl_wait();
}
__device__ __forceinline__ float sum4(float4 v) { return __fadd_rn(__fadd_rn(v.x, v.y), __fadd_rn(v.z, v.w)); }
__device__ __forceinline__ float warp_sum(float s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    return s;
}
__device__ __forceinline__ float warp_max(float s) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_xor_sync(0xFFFFFFFFu, s, o));
    return s;
}
// Sum over a block of up to 32 warps; one barrier.
__device__ __forceinline__ float block_sum(float s, float* slot) {
    s = warp_sum(s);
    if ((threadIdx.x & 31u) == 0u) slot[threadIdx.x >> 5] = s;
    __syncthreads();
    const std::uint32_t lane = threadIdx.x & 31u;
    return warp_sum(lane < blockDim.x >> 5 ? slot[lane] : 0.0f);
}
__device__ __forceinline__ float4 soft_square(float4 v) {  // (16 tanh(max(x, 0) / 16))^2
    const auto f = [](float x) {
        const float t = __fmul_rn(kLimit, tanhf(__fmul_rn(fmaxf(x, 0.0f), 1.0f / kLimit)));
        return __fmul_rn(t, t);
    };
    return make_float4(f(v.x), f(v.y), f(v.z), f(v.w));
}

// ---- 1: the two normed halves of eh's input. Grid: x = half, y = row. 768 threads, one float4 each
struct Enter {
    Main main;
    const float* fed;  // state of the use before, for use > 0
    const float *enorm, *hnorm;
    Q8 out;               // [rows][6144]
    std::int32_t* where;  // [rows] cache row of each row, -1: not valid
    std::int32_t* here;   // cache row of the newest row, always valid
    int use;
    int first, count;  // count > 0: rows of a prompt, positions first .. first + count - 1, states in main.hidden from row 0 on; StepState is not read
};
template <int = 0>
__global__ void enter_kernel(Enter a) {
    __shared__ float chunk[glue::kMaxChunks];
    enter();
    const int half = static_cast<int>(blockIdx.x), r = static_cast<int>(blockIdx.y), rows = static_cast<int>(gridDim.y), t = static_cast<int>(threadIdx.x);
    const int pos = a.count > 0 ? a.first + a.count : a.main.state->pos, advance = a.count > 0 ? a.count : a.main.state->advance;
    const int j = a.use > 0 ? 0 : advance - rows + r;  // row of the main step
    const bool valid = advance > 0 && j >= 0;
    const int row = a.use > 0 ? pos - 1 + a.use : pos - rows + r;
    if (half == 0 && t == 0) {
        a.where[r] = valid ? row : -1;
        if (r == rows - 1) *a.here = valid ? row : pos + kDead;
    }
    float4 v[1] = {make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
    if (valid) {
        if (half == 0) {
            const std::int32_t token = a.main.tokens[row + 1];
            if (token >= 0) {
                const uint2 w = reinterpret_cast<const uint2*>(a.main.embedding + static_cast<std::size_t>(token) * (2 * kDim))[t];
                v[0] = make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xFFFF0000u), __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xFFFF0000u));
            }
        } else {
            v[0] = reinterpret_cast<const float4*>(a.use > 0 ? a.fed : a.main.hidden + static_cast<std::size_t>(j) * kDim)[t];
        }
    }
    const float4 g = reinterpret_cast<const float4*>(half == 0 ? a.enorm : a.hnorm)[t];
    const float s = glue::inverse_rms<1>(v, chunk, kDim / 128, kDim, kNormEps);
    emit4<std::int8_t>(a.out, static_cast<std::size_t>(r) * (2 * kDim / 4) + half * (kDim / 4) + t, glue::scale4(v[0], s, g), true);
}

// ---- 3: inputs of all products of the block. Grid: x = row. The last row also has the input of router and experts, and of the index query
struct Norms {
    const float* x0;  // [rows][3072]
    const float *attn_norm, *moe_norm, *iq_norm, *iq_bias;
    Q8 a, m, i;  // [rows][3072], [3072], [3072]
};
template <int = 0>
__global__ void norms_kernel(Norms a) {
    __shared__ float chunk[glue::kMaxChunks];
    enter();
    const int t = static_cast<int>(threadIdx.x);
    const std::size_t w = static_cast<std::size_t>(blockIdx.x) * (kDim / 4) + t;
    const float4 v[1] = {reinterpret_cast<const float4*>(a.x0)[w]};
    const float s = glue::inverse_rms<1>(v, chunk, kDim / 128, kDim, kNormEps);
    float4 x = glue::scale4(v[0], s, reinterpret_cast<const float4*>(a.attn_norm)[t]);
    emit4<std::int8_t>(a.a, w, x, true);
    if (blockIdx.x + 1u < gridDim.x) return;
    emit4<std::int8_t>(a.m, t, glue::scale4(v[0], s, reinterpret_cast<const float4*>(a.moe_norm)[t]), true);
    __syncthreads();  // chunk is used again
    const float mean = __fmul_rn(block_sum(sum4(x), chunk), 1.0f / kDim);
    x = make_float4(__fsub_rn(x.x, mean), __fsub_rn(x.y, mean), __fsub_rn(x.z, mean), __fsub_rn(x.w, mean));
    __syncthreads();
    const float squares = block_sum(__fmaf_rn(x.w, x.w, __fmaf_rn(x.z, x.z, __fmaf_rn(x.y, x.y, __fmul_rn(x.x, x.x)))), chunk);
    const float d = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fmul_rn(squares, 1.0f / kDim), kIndexEps)));
    const float4 g = reinterpret_cast<const float4*>(a.iq_norm)[t], c = reinterpret_cast<const float4*>(a.iq_bias)[t];
    emit4<std::int8_t>(a.i, t, make_float4(__fmaf_rn(__fmul_rn(x.x, d), g.x, c.x), __fmaf_rn(__fmul_rn(x.y, d), g.y, c.y), __fmaf_rn(__fmul_rn(x.z, d), g.z, c.z), __fmaf_rn(__fmul_rn(x.w, d), g.w, c.w)), true);
}

// ---- 5: block 0: the 10 experts. Block 1: quantiser of their input. The other blocks: cache rows of the tokens in front of the newest one, 3 per block, 5 warps each.
// The same rows as sparse_step_sm120.cuh writes: k and v in FP16, the index key behind its LayerNorm in FP16
struct Pick {
    glue::Router router;
    const float* latent;
    Q8 lq;
    const float* kvi;           // [rows][640]
    const std::int32_t* where;  // [rows]
    int rows;                   // to write here
    __half *k, *v, *keys;
    const float *ik_norm, *ik_bias;
};
__device__ __forceinline__ uint2 halves4(float4 v) {
    const auto two = [](float x, float y) { return static_cast<std::uint32_t>(__half_as_ushort(__float2half(x))) | static_cast<std::uint32_t>(__half_as_ushort(__float2half(y))) << 16; };
    return make_uint2(two(v.x, v.y), two(v.z, v.w));
}
template <bool kPick>
__global__ void pick_kernel(Pick a) {
    __shared__ glue::Pick lists[kPick ? 16 : 1][glue::kMaxTopK];
    enter();
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5;
    int block = static_cast<int>(blockIdx.x);
    if constexpr (kPick) {
        if (block == 0) {
            const glue::Pick p = glue::select_topk(a.router, 0, lists);
            if (t < kTopK) a.router.ids[t] = p.id, a.router.gate[t] = p.score;
            return;
        }
        if (block == 1) {
            const bool live = t < kLatent / 4;
            emit4<std::int8_t>(a.lq, t, load4(a.latent, t, live), live);
            return;
        }
        block -= 2;
    }
    const int r = 3 * block + warp / 5, part = warp % 5;
    if (warp >= 15 || r >= a.rows) return;
    const int row = a.where[r];
    if (row < 0) return;
    const float4* from = reinterpret_cast<const float4*>(a.kvi + static_cast<std::size_t>(r) * kProjected);
    if (part < 4) {  // k, k, v, v
        const uint2 h = halves4(from[32 * part + lane]);
        __half* to = part < 2 ? a.k : a.v;
        reinterpret_cast<uint2*>(to + static_cast<std::size_t>(row) * kRow)[32 * (part & 1) + lane] = h;
        return;
    }
    float4 x = from[2 * kRow / 4 + lane];
    const float mean = warp_sum(x.x + x.y + x.z + x.w) * (1.0f / kIndexDim);
    x = make_float4(x.x - mean, x.y - mean, x.z - mean, x.w - mean);
    const float f = __frsqrt_rn(warp_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w) * (1.0f / kIndexDim) + kIndexEps);
    const float4 g = reinterpret_cast<const float4*>(a.ik_norm)[lane], c = reinterpret_cast<const float4*>(a.ik_bias)[lane];
    reinterpret_cast<uint2*>(a.keys + static_cast<std::size_t>(row) * kIndexDim)[lane] = halves4(make_float4(fmaf(x.x * f, g.x, c.x), fmaf(x.y * f, g.y, c.y), fmaf(x.z * f, g.z, c.z), fmaf(x.w * f, g.w, c.w)));
}

// ---- 11: block 0: h1 = x0 + y and the input of the shared expert. The other blocks: activation of the experts
struct Middle {
    const float *x0, *y, *ffn_norm;
    float* h1;
    Q8 xf;
    const float* up;  // [10][4096]
    Q8 act;
};
template <int = 0>
__global__ void middle_kernel(Middle a) {
    __shared__ float chunk[glue::kMaxChunks];
    enter();
    const int t = static_cast<int>(threadIdx.x), block = static_cast<int>(blockIdx.x);
    if (block > 0) {
        const int w = (block - 1) * static_cast<int>(blockDim.x) + t;
        const bool live = w < kTopK * kWidth / 4;
        emit4<std::int8_t>(a.act, w, soft_square(load4(a.up, w, live)), live);
        return;
    }
    const float4 v[1] = {glue::add4(reinterpret_cast<const float4*>(a.x0)[t], reinterpret_cast<const float4*>(a.y)[t])};
    reinterpret_cast<float4*>(a.h1)[t] = v[0];
    const float s = glue::inverse_rms<1>(v, chunk, kDim / 128, kDim, kNormEps);
    emit4<std::int8_t>(a.xf, t, glue::scale4(v[0], s, reinterpret_cast<const float4*>(a.ffn_norm)[t]), true);
}

// ---- 13: block 0: norm of the experts' sum. Blocks 1 .. 4: activation of the shared expert. 256 threads
struct Late {
    const float *routed, *routed_norm;
    Q8 normed;
    const float* hidden;
    Q8 act;
};
template <int = 0>
__global__ void late_kernel(Late a) {
    __shared__ float chunk[glue::kMaxChunks];
    enter();
    const int t = static_cast<int>(threadIdx.x), block = static_cast<int>(blockIdx.x);
    if (block > 0) {
        const int w = (block - 1) * 256 + t;
        emit4<std::int8_t>(a.act, w, soft_square(reinterpret_cast<const float4*>(a.hidden)[w]), true);
        return;
    }
    const bool live = t < kLatent / 4;
    const float4 v[1] = {load4(a.routed, t, live)};
    const float s = glue::inverse_rms<1>(v, chunk, kLatent / 128, kLatent, kNormEps);
    emit4<std::int8_t>(a.normed, t, glue::scale4(v[0], s, load4(a.routed_norm, t, live)), live);
}

// ---- 15: o = h1 + shared + routed, its norm in FP32 (for the next use) and quantised (for the output matrix)
struct Leave {
    const float *h1, *shared, *routed, *head_norm;
    float* fed;
    Q8 out;
};
template <int = 0>
__global__ void leave_kernel(Leave a) {
    __shared__ float chunk[glue::kMaxChunks];
    enter();
    const int t = static_cast<int>(threadIdx.x);
    const float4 v[1] = {glue::add4(reinterpret_cast<const float4*>(a.h1)[t], glue::add4(reinterpret_cast<const float4*>(a.shared)[t], reinterpret_cast<const float4*>(a.routed)[t]))};
    const float s = glue::inverse_rms<1>(v, chunk, kDim / 128, kDim, kNormEps);
    const float4 o = glue::scale4(v[0], s, reinterpret_cast<const float4*>(a.head_norm)[t]);
    reinterpret_cast<float4*>(a.fed)[t] = o;
    emit4<std::int8_t>(a.out, t, o, true);
}

// ---- 17: the draft. 32 blocks of 256 threads; the last one to arrive joins the parts, writes the draft and the reports
struct Draw {
    const float* logits;
    int V, words;  // words: float4 per thread
    Main main;
    int use;
    DrawPart* part;
    std::uint32_t* arrived;
    Report *report, *host;
};
struct Runner { float value, logit; std::int32_t id; };  // value: what the race is about
__device__ __forceinline__ Runner join(const Runner& a, const Runner& b) {  // equal values: the lower id
    return a.value > b.value || (a.value == b.value && static_cast<std::uint32_t>(a.id) < static_cast<std::uint32_t>(b.id)) ? a : b;
}
__device__ __forceinline__ Runner nobody() { return {-INFINITY, -INFINITY, -1}; }
__device__ __forceinline__ Runner warp_join(Runner a) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = join(a, Runner{__shfl_xor_sync(0xFFFFFFFFu, a.value, o), __shfl_xor_sync(0xFFFFFFFFu, a.logit, o), __shfl_xor_sync(0xFFFFFFFFu, a.id, o)});
    return a;
}template <int = 0>
__global__ void draw_kernel(Draw a) {
    __shared__ float slot[32];
    __shared__ Runner runners[8];
    __shared__ int flag;
    enter();
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, block = static_cast<int>(blockIdx.x);
    const int first = block * (a.V / kBlocksDraw), pos = a.main.state->pos;
    const bool live = a.main.state->done == 0 && a.main.state->advance > 0;
    const float inv_t = a.main.params->inv_t;
    const float drop = a.main.params->m_on ? fminf(a.main.params->max_drop, loop::kMaxDrop) : loop::kMaxDrop;
    const unsigned long long seed = a.main.params->seed;
    const auto word = [&](int i) { return first + 4 * (i * 256 + t); };
    const auto at = [&](int i) { return reinterpret_cast<const float4*>(a.logits + word(i))[0]; };
    float top = -INFINITY;
#pragma unroll 1
    for (int i = 0; i < a.words; ++i) {
        const float4 l = at(i);
        top = fmaxf(top, fmaxf(fmaxf(l.x, l.y), fmaxf(l.z, l.w)));
    }
    top = warp_max(top);
    if (lane == 0) slot[warp] = top;
    __syncthreads();
    top = warp_max(lane < 8 ? slot[lane] : -INFINITY);
    __syncthreads();
    float sum = 0.0f;
    Runner best = nobody();
#pragma unroll 1
    for (int i = 0; i < a.words; ++i) {
        const float4 l = at(i);
        const float v[4] = {l.x, l.y, l.z, l.w};
        const int id = word(i);
        float noise[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (inv_t > 0.0f) {
            const uint4 r = loop::race_words(seed, loop::Purpose::kRace, pos + a.use, id), q = loop::race_words(seed, loop::Purpose::kRace, pos + a.use, id + 2);
            noise[0] = loop::gumbel(r.x, r.y), noise[1] = loop::gumbel(r.z, r.w), noise[2] = loop::gumbel(q.x, q.y), noise[3] = loop::gumbel(q.z, q.w);
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (v[k] > -INFINITY) sum += expf(v[k] - top);  // a block may hold nothing but -inf
            if (inv_t > 0.0f && !((top - v[k]) * inv_t <= drop)) continue;
            const float s = inv_t > 0.0f ? fmaf(v[k], inv_t, noise[k]) : v[k];
            best = join(best, Runner{s, v[k], id + k});
        }
    }
    sum = block_sum(sum, slot);
    best = warp_join(best);
    if (lane == 0) runners[warp] = best;
    __syncthreads();
    best = warp_join(lane < 8 ? runners[lane] : nobody());
    if (t == 0) a.part[block] = DrawPart{top, sum, best.value, best.logit, best.id, {0, 0, 0}};
    if (!loop::last_to_arrive(a.arrived, kBlocksDraw, &flag)) return;

    // ---- this block came last of all ----
    if (warp != 0) return;
    const DrawPart p = a.part[lane];
    top = warp_max(p.top);
    sum = warp_sum(p.sum * expf(p.top - top));
    const bool in = !(inv_t > 0.0f) || (top - p.logit) * inv_t <= drop;
    best = warp_join(in ? Runner{p.value, p.logit, p.id} : nobody());
    if (lane != 0) return;
    const int place = pos + 1 + a.use;
    if (live) {
        a.main.tokens[place] = best.id;
        a.main.state->window[loop::kPast + 1 + a.use] = best.id;
    }
    const uint4 r = make_uint4(static_cast<std::uint32_t>(place + 1), static_cast<std::uint32_t>(live ? best.id : -1), __float_as_uint(__fdiv_rn(expf(best.logit - top), sum)), ++a.arrived[1]);
    *reinterpret_cast<uint4*>(a.report) = r;
    if (a.host != nullptr) *reinterpret_cast<uint4*>(a.host) = r;
}

// ============================================================================
// Loading: the file's formats to IQ4_XS
// ============================================================================
enum class From : unsigned char { kF32, kQ8_0, kMxfp4 };
__device__ __forceinline__ float fp4_value(int n) {  // E2M1 with a sign in bit 3
    const int e = n >> 1 & 3, m = n & 1;
    const float v = e == 0 ? 0.5f * m : (1.0f + 0.5f * m) * static_cast<float>(1 << (e - 1));
    return n & 8 ? -v : v;
}
__device__ __forceinline__ float half_at(const std::uint8_t* p) { return __half2float(__ushort_as_half(static_cast<unsigned short>(p[0] | p[1] << 8))); }
__device__ __forceinline__ float value_of(From from, const std::uint8_t* src, std::size_t block, int j) {  // weight j of 32
    if (from == From::kF32) return reinterpret_cast<const float*>(src)[32 * block + j];
    if (from == From::kQ8_0) return half_at(src + 34 * block) * static_cast<float>(static_cast<signed char>(src[34 * block + 2 + j]));
    const std::uint8_t* b = src + 17 * block;
    return ldexpf(fp4_value(j < 16 ? b[1 + j] & 15 : b[1 + j - 16] >> 4), static_cast<int>(b[0]) - 127);
}
// The level closest to v: the levels ascend, so four comparisons with the middles between neighbours.
__device__ __forceinline__ int nearest(const float* middle, float v) {
    int n = 0;
#pragma unroll
    for (int s = 8; s > 0; s >>= 1) n += v > middle[n + s - 1] ? s : 0;
    return n;
}
// One block of 256 threads makes one IQ4_XS block after the other: a warp for each of its 8 scales, and a candidate for that scale in every lane.
template <int = 0>
__global__ void convert_kernel(From from, const std::uint8_t* src, std::uint8_t* dst, std::size_t count, const float* levels) {
    __shared__ float w[8][32], level[16], middle[16], scale[8];
    __shared__ int code[8][32], step[8];
    __shared__ unsigned short d_bits;
    __shared__ float d;
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, s = t >> 5;
    if (t < 16) level[t] = levels[t], middle[t] = t < 15 ? 0.5f * (levels[t] + levels[t + 1]) : INFINITY;
    __syncthreads();
#pragma unroll 1
    for (std::size_t n = blockIdx.x; n < count; n += gridDim.x) {
        const float mine = value_of(from, src, 8 * n + s, lane);
        w[s][lane] = mine;
        __syncthreads();
        float top = mine;  // the value with the largest magnitude
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, top, o);
            if (fabsf(other) > fabsf(top) || (fabsf(other) == fabsf(top) && other > top)) top = other;
        }
        const float candidate = top / (level[lane & 1 ? 15 : 0] * (0.8f + 0.025f * static_cast<float>(lane >> 1))), inv = candidate != 0.0f ? 1.0f / candidate : 0.0f;
        float e = 0.0f;
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const float q = level[nearest(middle, w[s][j] * inv)], miss = fmaf(q, candidate, -w[s][j]);
            e = fmaf(miss, miss, e);
        }
        float best = e, chosen = candidate;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, best, o), its = __shfl_xor_sync(0xFFFFFFFFu, chosen, o);
            if (other < best || (other == best && its > chosen)) best = other, chosen = its;
        }
        if (lane == 0) scale[s] = chosen;
        __syncthreads();
        if (t == 0) {
            float largest = 0.0f;
            for (int i = 0; i < 8; ++i) largest = fmaxf(largest, fabsf(scale[i]));
            const __half h = __float2half(largest / 31.0f);
            d_bits = __half_as_ushort(h);
            d = __half2float(h);
        }
        __syncthreads();
        const int ls = d > 0.0f ? min(31, max(-32, round_to_int(scale[s] / d))) : 0;
        const float final_scale = static_cast<float>(ls) * d;
        code[s][lane] = final_scale != 0.0f ? nearest(middle, mine / final_scale) : 0;
        if (lane == 0) step[s] = ls + 32;
        __syncthreads();
        std::uint8_t* to = dst + 136 * n;
        if (lane < 16) to[8 + 16 * s + lane] = static_cast<std::uint8_t>(code[s][lane] | code[s][lane + 16] << 4);
        if (t == 0) {
            unsigned high = 0;
            for (int i = 0; i < 8; ++i) high |= static_cast<unsigned>(step[i] >> 4) << (2 * i);
            to[0] = static_cast<std::uint8_t>(d_bits & 255), to[1] = static_cast<std::uint8_t>(d_bits >> 8);
            to[2] = static_cast<std::uint8_t>(high & 255), to[3] = static_cast<std::uint8_t>(high >> 8);
            for (int i = 0; i < 4; ++i) to[4 + i] = static_cast<std::uint8_t>((step[2 * i] & 15) | (step[2 * i + 1] & 15) << 4);
        }
        __syncthreads();
    }
}
}  // namespace detail

using detail::From;
constexpr std::size_t iq4_bytes(std::size_t weights) { return weights / 256 * 136; }
constexpr std::size_t q8_bytes(std::size_t weights) { return weights / 32 * 34; }
// weights: a multiple of 256, in rows of a multiple of 256. src, dst and levels (the 16 levels of IQ4_XS, ascending, FP32) in device memory. About a second for the whole layer.
inline cudaError_t convert(From from, const std::uint8_t* src, std::uint8_t* dst, std::size_t weights, const float* levels, cudaStream_t s) {
    if (!src || !dst || !levels || weights % 256 != 0 || weights == 0) return cudaErrorInvalidValue;
    const std::size_t blocks = weights / 256;
    return launch(detail::convert_kernel<>, dim3(static_cast<unsigned>(blocks < 4096 ? blocks : 4096)), dim3(256), 0, s, false, from, src, dst, blocks, levels);
}
// Host: Q8_0 from FP32, for the router and the weights of the index heads.
inline void quantise_q8_0(const float* x, std::size_t n, std::uint8_t* out) {
    for (std::size_t b = 0; b < n / 32; ++b) {
        float top = 0.0f;
        for (int j = 0; j < 32; ++j) top = std::fmax(top, std::fabs(x[32 * b + j]));
        const __half h = __float2half(top / 127.0f);
        const float s = __half2float(h);
        const unsigned short bits = __half_as_ushort(h);
        out[34 * b] = static_cast<std::uint8_t>(bits & 255), out[34 * b + 1] = static_cast<std::uint8_t>(bits >> 8);
        for (int j = 0; j < 32; ++j) {
            const float v = s > 0.0f ? std::nearbyint(x[32 * b + j] / s) : 0.0f;
            out[34 * b + 2 + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(v < -127.0f ? -127.0f : v > 127.0f ? 127.0f : v));
        }
    }
}

// ============================================================================
// Host: how many rows the main step should take, from the probability p of the first draft
// ============================================================================
// t1, t2, t3: measured times of a whole step of the loop with 1, 2 and 3 rows: main step, first draft behind it, host, and for 3 rows the second draft in front. The rule takes the
// number of rows with the largest (expected tokens - rate * time), where rate is the tokens per time that the rule itself reaches. The curves come from 16 greedy and 16 sampled texts of
// the model (reference\nemo_rule.py): how often p falls into each tenth, and how often the first draft, and the first two, are then accepted.
// Allowed for greedy text and Accept::kSame, where the text does not depend on the drafts; not for Accept::kRatio.
struct Rule {
    int rows[10];
    double rate;  // expected tokens per unit of time
    int operator()(float p) const { return rows[p >= 0.9f ? 9 : p > 0.0f ? static_cast<int>(10.0f * p) : 0]; }
};
inline Rule choose_rule(double t1, double t2, double t3, bool sampling) {
    static constexpr float curves[2][3][10] = {
        {{0.005f, 0.033f, 0.073f, 0.090f, 0.096f, 0.082f, 0.086f, 0.081f, 0.095f, 0.358f}, {0.164f, 0.188f, 0.225f, 0.279f, 0.354f, 0.452f, 0.569f, 0.691f, 0.801f, 0.885f},
         {0.082f, 0.091f, 0.104f, 0.124f, 0.153f, 0.195f, 0.253f, 0.332f, 0.433f, 0.551f}},
        {{0.209f, 0.083f, 0.070f, 0.063f, 0.060f, 0.054f, 0.054f, 0.066f, 0.064f, 0.277f}, {0.320f, 0.313f, 0.321f, 0.347f, 0.390f, 0.454f, 0.538f, 0.636f, 0.739f, 0.832f},
         {0.131f, 0.129f, 0.132f, 0.143f, 0.161f, 0.190f, 0.232f, 0.291f, 0.371f, 0.473f}}};
    const auto& c = curves[sampling];
    const double time[3] = {t1, t2, t3};
    Rule r{{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, t1 > 0.0 ? 1.0 / t1 : 0.0};
    if (!(t1 > 0.0) || !(t2 > 0.0) || !(t3 > 0.0)) return r;
    for (int round = 0; round < 50; ++round) {
        double tokens = 0.0, us = 0.0;
        for (int i = 0; i < 10; ++i) {
            const double expected[3] = {1.0, 1.0 + c[1][i], 1.0 + c[1][i] + c[2][i]};
            int best = 0;
            for (int m = 1; m < 3; ++m) if (expected[m] - r.rate * time[m] > expected[best] - r.rate * time[best]) best = m;
            r.rows[i] = best + 1;
            tokens += c[0][i] * expected[best], us += c[0][i] * time[best];
        }
        r.rate = tokens / us;
    }
    return r;
}

// ============================================================================
// The drafter
// ============================================================================
struct Plan {  // settings of the matrix products; default_plan() has the measured ones
    struct { int warps = 16, ctas = 0; bool loads_first = false; } eh_rows;  // several context rows: always 2 matrix rows per warp
    iqd::Config eh, head;
    bool measured = false;  // the settings come from a card of the same class: 140 SMs and more (RTX 5090) or fewer than 60 (RTX 5070). false: the plain defaults of the kernels
    joint::Config in, out_up, up_down, down;
};
using Part8 = joint::Part<ActQ81>;

struct Buffers {
    // written by one kernel, read by the next ones; shared by all uses
    std::int8_t *eq, *aq, *mq, *iq, *lq, *oq, *fq, *uq, *nq, *hq, *gq;
    Q81Meta *em, *am, *mm, *im, *lm, *om, *fm, *um, *nm, *hm, *gm;
    float *x0, *y_q, *y_kvi, *y_iq, *y_iw, *y_router, *latent, *gates, *y_out, *h1, *up, *hidden, *routed, *y_shared, *y_routed, *fed, *logits;
    std::int32_t *ids, *where, *here;  // where [kMaxContext], here [kMaxUses]
    void* sums[kMaxUses];
    void* sparse_work;
    DrawPart* part;
    std::uint32_t* arrived;  // [0] blocks of the running draw, [1] reports written
    Report* report;          // [kMaxUses]
    // state
    __half *k, *v, *keys;
};

struct Drafter {
    using Model = sparse::NemoChonk<selected::Format::FP16, search::KeyFormat::FP16>;
    Card card;
    Layer layer{};
    Main main{};
    iqd::Book levels{};     // IQ4_XS
    iqd::Book head_book{};  // IQ3_S
    int cap = 0;            // cache rows: at least the longest text + kSpare, see cap_for()
    int listed = 65536;     // drafts come from the first rows of the output matrix; a multiple of 1024
    Report* host = nullptr; // [kMaxUses], pinned memory, may be null
    Plan plan;
    Buffers b{};
    float key_norm = 0.0f;
    std::uint32_t skip = 0;  // bit k: leave launch k of a use out, see kNames. Only to measure what it costs; the results are then meaningless
    static constexpr const char* kNames[] = {"enter", "eh", "norms", "q, k, v, index, router, latent down", "top-10, cache rows", "sparse step (4 launches)", "attention output + experts up", "sum + activation", "shared up + experts down",
                                             "norm + activation", "shared down + latent up", "leave", "output matrix", "draw"};

    // reset() and every launch ask ready() first and return cudaErrorInvalidValue, before they launch or write anything, if
    //   there was no bind(), or card, cap or listed have been changed since in a way that needs another layout of the memory: bind() again;
    //   prepare() has not run for this layer;
    //   a graph has been captured and something that it keeps is another one today: see above.
    struct Bound {
        int cap = -1, listed = 0;
        std::size_t work = 0;
    } bound;
    struct Kept {  // what a captured launch keeps, whatever changes here later
        const void *memory = nullptr, *levels = nullptr, *head_book = nullptr;
        Bound bound;
        Layer layer{};
        Main main{};  // without hidden
        const Report* host = nullptr;
    };
    mutable bool captured = false;  // set by the first launch into a capture. After destroying ALL graphs, set it to false
    mutable Kept captured_with;
    const void* prepared[2] = {};  // the two arrays that prepare() has read
    Kept now() const {
        Kept k;
        k.memory = b.eq, k.levels = levels.table, k.head_book = head_book.table, k.bound = bound, k.layer = layer, k.main = main, k.host = host;
        k.main.hidden = nullptr;
        return k;
    }
    static bool same(const Kept& a, const Kept& o) {
        static_assert(sizeof(Layer) == 25 * sizeof(void*) && sizeof(Main) == 6 * sizeof(void*));  // addresses only, no padding
        return a.memory == o.memory && a.levels == o.levels && a.head_book == o.head_book && a.bound.cap == o.bound.cap && a.bound.listed == o.bound.listed && a.bound.work == o.bound.work && a.host == o.host &&
               std::memcmp(&a.layer, &o.layer, sizeof(Layer)) == 0 && std::memcmp(&a.main, &o.main, sizeof(Main)) == 0;
    }
    bool as_bound() const { return bound.cap > 0 && bound.cap == cap && bound.listed == listed && bound.work == sparse::work_bytes<Model, 1>(cap, card); }
    bool ready() const {
        return as_bound() && prepared[0] != nullptr && prepared[0] == layer.index_k_norm && prepared[1] == layer.index_k_bias && (!captured || same(captured_with, now()));
    }
    cudaError_t may_launch(cudaStream_t s) const {
        if (!ready()) return cudaErrorInvalidValue;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        const cudaError_t e = cudaStreamIsCapturing(s, &status);
        if (e == cudaSuccess && status == cudaStreamCaptureStatusActive && !captured) captured = true, captured_with = now();
        return e;
    }

    static constexpr int cap_for(int max_pos) { return (max_pos + kSpare + 255) / 256 * 256; }
    std::size_t bind(void* memory) {
        const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(memory);
        std::uintptr_t at = begin;
        const auto take = [&at](auto** p, std::size_t count) {
            *p = reinterpret_cast<std::remove_reference_t<decltype(*p)>>(at);
            at += (count * sizeof(**p) + 255) / 256 * 256;
        };
        const auto bytes_for = [&at](void** p, std::size_t n) {
            *p = reinterpret_cast<void*>(at);
            at += (n + 255) / 256 * 256;
        };
        const auto act = [&take](std::int8_t** q, Q81Meta** m, std::size_t count) { take(q, count), take(m, count / 32); };
        constexpr std::size_t R = kMaxContext;
        act(&b.eq, &b.em, R * 2 * kDim), act(&b.aq, &b.am, R * kDim), act(&b.mq, &b.mm, kDim), act(&b.iq, &b.im, kDim), act(&b.lq, &b.lm, kLatent), act(&b.oq, &b.om, kHeadsDim);
        act(&b.fq, &b.fm, kDim), act(&b.uq, &b.um, kTopK * kWidth), act(&b.nq, &b.nm, kLatent), act(&b.hq, &b.hm, kWidth), act(&b.gq, &b.gm, kDim);
        take(&b.x0, R * kDim), take(&b.y_q, kHeadsDim), take(&b.y_kvi, R * kProjected), take(&b.y_iq, kIndexQuery), take(&b.y_iw, 4), take(&b.y_router, kExperts), take(&b.latent, kLatent);
        take(&b.gates, 16), take(&b.y_out, kDim), take(&b.h1, kDim), take(&b.up, kTopK * kWidth), take(&b.hidden, kWidth), take(&b.routed, kLatent), take(&b.y_shared, kDim), take(&b.y_routed, kDim);
        take(&b.fed, kDim), take(&b.logits, static_cast<std::size_t>(listed)), take(&b.ids, 16), take(&b.where, R), take(&b.here, kMaxUses);
        for (void*& s : b.sums) bytes_for(&s, joint::work_bytes(kLatent, kTopK));
        bound = {memory != nullptr ? cap : -1, listed, sparse::work_bytes<Model, 1>(cap, card)};
        bytes_for(&b.sparse_work, bound.work);
        take(&b.part, kBlocksDraw), take(&b.arrived, 2), take(&b.report, kMaxUses);
        take(&b.k, static_cast<std::size_t>(cap) * kRow), take(&b.v, static_cast<std::size_t>(cap) * kRow), take(&b.keys, static_cast<std::size_t>(cap) * kIndexDim);
        return static_cast<std::size_t>(at - begin);
    }
    static std::size_t bytes(const Card& card, int cap, int listed) {
        Drafter d;
        d.card = card, d.cap = cap, d.listed = listed;
        return d.bind(nullptr);
    }

    // The parts of the four joint launches. rows: rows of the first one that need k, v and an index key
    int parts_in(Part8 (&p)[joint::kMaxParts], int rows) const {
        const ActQ81 a{b.aq, b.am}, last{b.aq + static_cast<std::size_t>(rows - 1) * kDim, b.am + static_cast<std::size_t>(rows - 1) * (kDim / 32)}, m{b.mq, b.mm};
        int n = 0;
        p[n++] = joint::dense_part<ActQ81>(iqd::Format::kIQ4_XS, layer.q, last, b.y_q, kHeadsDim, kDim, levels);
        for (int r = 0; r < rows; ++r)
            p[n++] = joint::dense_part<ActQ81>(joint::Dense::kQ8_0, layer.kvi, {a.q + static_cast<std::size_t>(r) * kDim, a.meta + static_cast<std::size_t>(r) * (kDim / 32)}, b.y_kvi + static_cast<std::size_t>(r) * kProjected, kProjected, kDim);
        p[n++] = joint::dense_part<ActQ81>(joint::Dense::kQ8_0, layer.index_q, {b.iq, b.im}, b.y_iq, kIndexQuery, kDim);
        p[n++] = joint::dense_part<ActQ81>(joint::Dense::kQ8_0, layer.index_w, last, b.y_iw, 4, kDim);
        p[n++] = joint::dense_part<ActQ81>(joint::Dense::kQ8_0, layer.router, m, b.y_router, kExperts, kDim);
        p[n++] = joint::dense_part<ActQ81>(iqd::Format::kIQ4_XS, layer.latent_down, m, b.latent, kLatent, kDim, levels);
        return n;
    }
    void parts_out_up(Part8 (&p)[2]) const {
        p[0] = joint::dense_part<ActQ81>(iqd::Format::kIQ4_XS, layer.out, {b.oq, b.om}, b.y_out, kDim, kHeadsDim, levels);
        p[1] = joint::list_part<ActQ81>(iqd::Format::kIQ4_XS, layer.up, b.ids, kTopK, ActQ81{b.lq, b.lm}, true, nullptr, nullptr, b.up, kWidth, kLatent, levels);
    }
    void parts_up_down(Part8 (&p)[2], int use) const {
        p[0] = joint::dense_part<ActQ81>(iqd::Format::kIQ4_XS, layer.shared_up, {b.fq, b.fm}, b.hidden, kWidth, kDim, levels);
        p[1] = joint::list_part<ActQ81>(iqd::Format::kIQ4_XS, layer.down, b.ids, kTopK, ActQ81{b.uq, b.um}, false, b.gates, joint::Workspace{b.sums[use], joint::work_bytes(kLatent, kTopK)}, b.routed, kLatent, kWidth, levels);
    }
    void parts_down(Part8 (&p)[2]) const {
        p[0] = joint::dense_part<ActQ81>(iqd::Format::kIQ4_XS, layer.shared_down, {b.hq, b.hm}, b.y_shared, kDim, kWidth, levels);
        p[1] = joint::dense_part<ActQ81>(iqd::Format::kIQ4_XS, layer.latent_up, {b.nq, b.nm}, b.y_routed, kDim, kLatent, levels);
    }
    Plan default_plan() const {
        Plan p;
        p.eh = iqd::default_config<ActQ81>(card, iqd::Format::kIQ4_XS, kDim, 2 * kDim);
        p.head = iqd::default_config<ActQ81>(card, iqd::Format::kIQ3_S, listed, kDim);
        Part8 a[joint::kMaxParts], two[2];
        const int n = parts_in(a, 1);
        p.in = joint::default_config(card, a, n);
        parts_out_up(two), p.out_up = joint::default_config(card, two, 2);
        parts_up_down(two, 0), p.up_down = joint::default_config(card, two, 2);
        parts_down(two), p.down = joint::default_config(card, two, 2);
        // Three classes of cards. The first and the last were searched inside a whole use, on an RTX 5090 and an RTX 5070 (dev_time.cu); worth 3 of 137 and 3 of 304 us. Cards in
        // between (RTX 5080, RTX 5070 Ti) were not measured and get the defaults above.
        const int sms = card.sm_count > 0 ? card.sm_count : 1;
        const auto set = [sms](joint::Config& c, int rows, int warps, int per_sm) { c.rows = rows, c.warps = warps, c.ctas = per_sm * sms, c.dense_cost = 80; };
        p.eh_rows.ctas = 2 * sms;
        p.measured = sms >= 140 || sms < 60;
        if (sms >= 140) {
            set(p.in, 2, 14, 1), set(p.out_up, 4, 5, 2), set(p.down, 2, 6, 2);
            p.eh.rows = 2, p.eh.split = 2, p.eh.warps = 4, p.eh.ctas = 0, p.eh.burst = p.eh.loads_first = false;
            p.head.rows = 2, p.head.split = 1, p.head.warps = 16, p.head.ctas = 2 * sms, p.head.burst = p.head.loads_first = false;
            p.eh_rows.loads_first = true;
        } else if (sms < 60) {
            p.eh_rows.ctas = sms;
            set(p.in, 2, 8, 3), set(p.up_down, 4, 8, 2);
        }
        return p;
    }

    // Once, behind bind() and with `layer` filled in. Synchronous.
    cudaError_t prepare(cudaStream_t s) {
        float w[kIndexDim], c[kIndexDim];
        cudaError_t e = cudaMemcpyAsync(w, layer.index_k_norm, sizeof(w), cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaMemcpyAsync(c, layer.index_k_bias, sizeof(c), cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) return e;
        key_norm = search::norm_bound(w, c), prepared[0] = layer.index_k_norm, prepared[1] = layer.index_k_bias;
        plan = default_plan();
        return cudaSuccess;
    }
    // A new text, and also after a chain that was stopped half-way: counters have to be 0 between two launches. The cache rows are not touched: no row counts before it is written.
    // Synchronous. Call it when main.params holds the parameters of this text, so behind the main decoder's reset() and on the same stream: the limit that ends the text is read there.
    // cudaErrorInvalidValue, and nothing is changed, if max_pos + kSpare is more than cap, because the last steps would write behind the cache, if max_pos is below 1, or
    // if ready() says no.
    // Whoever writes a larger max_pos into main.params afterwards has to call it again.
    cudaError_t reset(cudaStream_t s) {
        if (main.params == nullptr || !ready()) return cudaErrorInvalidValue;
        std::int32_t max_pos = 0;
        cudaError_t e = cudaMemcpyAsync(&max_pos, &main.params->max_pos, sizeof(max_pos), cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) return e;
        if (max_pos < 1 || max_pos > cap - kSpare) return cudaErrorInvalidValue;
        e = cudaMemsetAsync(b.sparse_work, 0, sparse::work_bytes<Model, 1>(cap, card), s);
        for (void* p : b.sums) if (e == cudaSuccess) e = cudaMemsetAsync(p, 0, joint::work_bytes(kLatent, kTopK), s);
        if (e == cudaSuccess) e = cudaMemsetAsync(b.arrived, 0, 8, s);
        if (e == cudaSuccess) e = cudaMemsetAsync(b.report, 0, kMaxUses * sizeof(Report), s);
        return e;
    }

    // linked = false: the first launch waits for everything in front of it, for example behind a conditional node; the others stay linked to each other.
    template <int R>
    cudaError_t launch_context(cudaStream_t s, bool pdl, bool linked = true) const { return launch_rows<R, true>(s, pdl, linked); }
    template <int R>
    cudaError_t launch_first(cudaStream_t s, bool pdl, bool linked = true) const {
        const cudaError_t e = launch_rows<R, false>(s, pdl, linked);
        return e != cudaSuccess ? e : launch_rest(0, R, s, pdl);
    }
    cudaError_t launch_next(int use, cudaStream_t s, bool pdl, bool linked = true) const {
        if (use < 1 || use >= kMaxUses) return cudaErrorInvalidValue;
        cudaError_t e = may_launch(s);
        e = run(0, e, [&] { return launch_enter(use, 1, s, pdl && linked); });
        e = run(1, e, [&] { return iqd::launch_as<iqd::Format::kIQ4_XS>(eh_product(1), levels, plan.eh, s, pdl); });
        return e != cudaSuccess ? e : launch_rest(use, 1, s, pdl);
    }

    // The cache rows of a prompt block: positions first .. first + count - 1, with the main model's states behind output_norm in hidden [count][3072] and tokens[] known up to
    // position first + count. The last token of a prompt has no successor yet: its row belongs to the first step with drafts (advance = 1, state in main.hidden).
    // 5 launches for every 4 rows; the states must stay unchanged until they have run.
    cudaError_t launch_prompt(const float* hidden, int first, int count, cudaStream_t s, bool pdl) const {
        if (hidden == nullptr || first < 0 || count < 1 || first + count >= cap) return cudaErrorInvalidValue;
        cudaError_t e = may_launch(s);
        for (int at = 0; at < count && e == cudaSuccess; at += kMaxContext) {
            Drafter d = *this;
            d.main.hidden = hidden + static_cast<std::size_t>(at) * kDim;
            d.prompt_first = first + at, d.prompt_count = count - at < kMaxContext ? count - at : kMaxContext;
            e = d.launch_rows<kMaxContext, true>(s, pdl, true);
        }
        return e;
    }

    // ---- pieces
    int prompt_first = 0, prompt_count = 0;
    template <class F>
    cudaError_t run(int k, cudaError_t e, const F& launch_it) const { return e != cudaSuccess || (skip >> k & 1u) != 0 ? e : launch_it(); }
    GroupedGemv<ActQ81> eh_product(int rows) const {
        GroupedGemv<ActQ81> g{};
        g.experts.count = 1, g.dense = layer.eh, g.x = {b.eq, b.em}, g.y = b.x0, g.M = rows, g.N = kDim, g.K = 2 * kDim, g.shared_x = true;
        return g;
    }
    // iqm::launch_as() for the one instance that is needed: the general call compiles all of them, and one of those spills.
    template <int R>
    cudaError_t launch_eh_rows(cudaStream_t s, bool pdl) const {
        const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
        const auto& c = plan.eh_rows;
        if (bad(layer.eh) || c.warps < 1 || c.warps > 16 || c.ctas < 1) return cudaErrorInvalidValue;
        iqd::detail::Args<ActQ81> a{};
        a.weights = layer.eh, a.x = {b.eq, b.em}, a.table = levels.table, a.y = b.x0, a.unit = levels.unit, a.N = kDim, a.K = 2 * kDim, a.units = 2 * kDim / 32, a.groups = kDim / 2;
        for (int i = 0; i < 4; ++i) a.level[i] = levels.level[i];
        a.trigger_first = !pdl, a.loads_first = c.loads_first;
        const int most = (a.groups + c.warps - 1) / c.warps;
        return launch(iqm::detail::iqm_rows<iqd::detail::IQ4_XS, ActQ81, R, 2, false, 0>, dim3(static_cast<unsigned>(c.ctas < most ? c.ctas : most)), dim3(static_cast<unsigned>(32 * c.warps)), 0, s, pdl, a);
    }
    cudaError_t launch_enter(int use, int rows, cudaStream_t s, bool pdl) const {
        const detail::Enter a{main, b.fed, layer.enorm, layer.hnorm, {nullptr, b.eq, b.em}, b.where, b.here + use, use, prompt_first, prompt_count};
        return launch(detail::enter_kernel<>, dim3(2, static_cast<unsigned>(rows)), dim3(kDim / 4), 0, s, pdl, a);
    }
    template <int R, bool kOnly>
    cudaError_t launch_rows(cudaStream_t s, bool pdl, bool linked) const {
        static_assert(R >= 1 && R <= kMaxContext);
        cudaError_t e = may_launch(s);
        e = run(0, e, [&] { return launch_enter(0, R, s, pdl && linked); });
        e = run(1, e, [&] {
            if constexpr (R == 1) return iqd::launch_as<iqd::Format::kIQ4_XS>(eh_product(1), levels, plan.eh, s, pdl);
            else return launch_eh_rows<R>(s, pdl);
        });
        if constexpr (kOnly) {
            e = run(2, e, [&] { return launch_norms(R, s, pdl); });
            e = run(3, e, [&] {
                Part8 all[joint::kMaxParts], p[R];
                parts_in(all, R);
                for (int r = 0; r < R; ++r) p[r] = all[1 + r];
                return joint::launch(p, R, joint::default_config(card, p, R), s, pdl);
            });
            e = run(4, e, [&] { return launch(detail::pick_kernel<false>, dim3(static_cast<unsigned>((R + 2) / 3)), dim3(512), 0, s, pdl, pick_args(R)); });
        }
        return e;
    }
    cudaError_t launch_norms(int rows, cudaStream_t s, bool pdl) const {
        const detail::Norms a{b.x0, layer.attn_norm, layer.moe_norm, layer.index_q_norm, layer.index_q_bias, {nullptr, b.aq, b.am}, {nullptr, b.mq, b.mm}, {nullptr, b.iq, b.im}};
        return launch(detail::norms_kernel<>, dim3(static_cast<unsigned>(rows)), dim3(kDim / 4), 0, s, pdl, a);
    }
    detail::Pick pick_args(int rows) const {
        return {{b.y_router, layer.router_bias, b.ids, b.gates, nullptr, 1, kExperts, kTopK, kTopK, kRoutedScale, glue::RouterKind::kSigmoidBiasNorm}, b.latent, {nullptr, b.lq, b.lm}, b.y_kvi, b.where, rows, b.k, b.v, b.keys,
                layer.index_k_norm, layer.index_k_bias};
    }
    // Everything behind eh's product, for the newest of `rows` rows.
    cudaError_t launch_rest(int use, int rows, cudaStream_t s, bool pdl) const {
        const std::size_t last = static_cast<std::size_t>(rows - 1);
        cudaError_t e = may_launch(s);
        e = run(2, e, [&] { return launch_norms(rows, s, pdl); });
        e = run(3, e, [&] {
            Part8 in[joint::kMaxParts];
            const int n = parts_in(in, rows);
            return joint::launch(in, n, plan.in, s, pdl);
        });
        e = run(4, e, [&] { return launch(detail::pick_kernel<true>, dim3(static_cast<unsigned>(2 + (rows + 1) / 3)), dim3(512), 0, s, pdl, pick_args(rows - 1)); });
        e = run(5, e, [&] {
            const float* kvi = b.y_kvi + last * kProjected;
            sparse::Layer y{};
            y.ik_norm = layer.index_k_norm, y.ik_bias = layer.index_k_bias, y.k = b.k, y.v = b.v, y.keys = b.keys, y.key_norm = key_norm, y.cap = cap;
            sparse::Input si{b.y_q, kvi, kvi + kRow, b.y_iq, kvi + 2 * kRow, b.y_iw};
            si.stride = kProjected, si.iq_stride = kIndexQuery;
            sparse::Result r{};
            r.q8 = b.oq, r.meta = b.om;
            return sparse::launch_step<Model, 1>(y, si, b.here + use, sparse::make_work<Model, 1>(b.sparse_work, cap, card), r, s, pdl);
        });
        Part8 two[2];
        e = run(6, e, [&] { return parts_out_up(two), joint::launch(two, 2, plan.out_up, s, pdl); });
        e = run(7, e, [&] {
            const detail::Middle a{b.x0 + last * kDim, b.y_out, layer.ffn_norm, b.h1, {nullptr, b.fq, b.fm}, b.up, {nullptr, b.uq, b.um}};
            return launch(detail::middle_kernel<>, dim3(1 + glue::pieces(kTopK * kWidth / 4, kDim / 4)), dim3(kDim / 4), 0, s, pdl, a);
        });
        e = run(8, e, [&] { return parts_up_down(two, use), joint::launch(two, 2, plan.up_down, s, pdl); });
        e = run(9, e, [&] {
            const detail::Late a{b.routed, layer.routed_norm, {nullptr, b.nq, b.nm}, b.hidden, {nullptr, b.hq, b.hm}};
            return launch(detail::late_kernel<>, dim3(1 + kWidth / 1024), dim3(256), 0, s, pdl, a);
        });
        e = run(10, e, [&] { return parts_down(two), joint::launch(two, 2, plan.down, s, pdl); });
        e = run(11, e, [&] {
            const detail::Leave a{b.h1, b.y_shared, b.y_routed, layer.head_norm, b.fed, {nullptr, b.gq, b.gm}};
            return launch(detail::leave_kernel<>, dim3(1), dim3(kDim / 4), 0, s, pdl, a);
        });
        e = run(12, e, [&] {
            GroupedGemv<ActQ81> g{};
            g.experts.count = 1, g.dense = main.output, g.x = {b.gq, b.gm}, g.y = b.logits, g.M = 1, g.N = listed, g.K = kDim, g.shared_x = true;
            return iqd::launch_as<iqd::Format::kIQ3_S>(g, head_book, plan.head, s, pdl);
        });
        return run(13, e, [&] {
            if (listed < kBlocksDraw * 1024 || listed % (kBlocksDraw * 1024) != 0) return cudaErrorInvalidValue;
            const detail::Draw a{b.logits, listed, listed / (kBlocksDraw * 1024), main, use, b.part, b.arrived, b.report + use, host != nullptr ? host + use : nullptr};
            return launch(detail::draw_kernel<>, dim3(kBlocksDraw), dim3(256), 0, s, pdl, a);
        });
    }
};

}  // namespace strata::cuda::sm120_v3::nemo_draft
