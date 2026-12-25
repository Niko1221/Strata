#pragma once
// glue_sm120.cuh — the small kernels between the matrix products of a decoder layer, for Blackwell (sm_120a), M = 1..8 tokens.
//
//   launch_rmsnorm          RMSNorm, with the quantiser in the same launch
//   launch_residual_norm    [post-norm of a branch, or of the sum of two branches] + residual addition + next RMSNorm + quantiser
//   launch_swiglu           clamped SwiGLU on [gate | up] rows + quantiser
//   launch_relu2            clamped squared ReLU + quantiser
//   launch_router_topk      router with bias, sigmoid or square root of softplus: exact top-k, expert list and gates for GroupedGemv
//   launch_expert_sum       gate-weighted sum of the experts' rows + quantiser, for weight kernels launched with sum = false
//   launch_add              y = a + b
//   launch_repeat_rows      every row copies times: the input of a grouped launch with one slot per (expert, token) pair
//   launch_mla_rope_query, launch_mla_kv_write, launch_mla_gate_value      the parts around the latent attention of Hy4.1
//   launch_kv_write_fp8     E4M3 cache rows with one FP32 scale per token, for latent and for plain key/value rows
//
// Every result goes to an Out<Q>: FP32, quantised (Q = int8_t: ActQ81, int16_t: ActQ16), or both. Null pointers are skipped.
// All arrays are flat and row-major, 16-byte aligned, and row lengths are multiples of 32. Inputs must be finite.
//
// PDL. Every kernel waits before its first global load and before its first store. Trigger::kAfterWait (default: wait, fence, trigger) is safe
// in front of any kernel. Trigger::kEarly triggers before the wait: use it only if every later kernel that reads an input of this one waits
// before it reads. Otherwise, in a chain A, B, C with B early, C may read what A has not written yet. No pointer has __restrict__. Without
// the launch attribute both instructions do nothing.
//
// Fused and separate forms give the same bits: products and sums that a compiler could contract are rounded one by one.
//
// STRATA VERIFIED FORMULAS (Wave 0 patches):
//   SwiGLU: min(g, limit) * sigmoid(min(g, limit)) * clamp(u, -limit, limit), gate rows before up rows (unclamped when !isfinite(limit)).
//   Relu2 (NemoChonk): soft tanh clamp (limit * tanhf(x * (1.0f / limit)))^2 for x > 0, else 0 (matches nc_kernels.cu / ncx_kernels.cu).
//   Routers: all models normalize over the selected top-k with zero-sum & NaN guards and multiply by gate_scale (routed_scale):
//     - kSigmoidBiasNorm (Hy4.1):     sigmoid(logit)+bias -> score / fmaxf(sum, 2^-14) * (gate_scale != 0 ? gate_scale : 1)
//     - kSigmoidBias (NemoChonk):     sigmoid(logit)+bias -> (sum > 0 ? score * (gate_scale / sum) : 0)  [default gate_scale = 3.16f]
//     - kSqrtSoftplusBias (DSV41):    sqrt(softplus(logit))+bias[_vl] -> score / (sum + 1e-20f) * gate_scale  [default gate_scale = 1.5f]
//     - kSoftmaxTopK (Qwen4):         top-k raw logits -> exp(sel - max) / fmaxf(sum, 2^-14) * gate_scale
//   Equal keys: the lower expert id wins. Non-finite inputs sort last and never produce NaN weights.

#include "act_quant_sm120.cuh"

namespace strata::cuda::sm120::glue {

enum class Trigger : unsigned char { kEarly, kAfterWait };

template <typename Q>
struct Out {
    float* f;
    Q* q;
    Q81Meta* meta;
};

template <bool kEarly>
__device__ __forceinline__ void enter() {
    if constexpr (kEarly) {
        pdl_trigger();
        pdl_wait();
    } else {
        pdl_wait_fence_trigger();
    }
}

__device__ __forceinline__ float4 load4(const float* p, std::size_t word, bool live) {
    return live ? reinterpret_cast<const float4*>(p)[word] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// Stores four values at flat position 4 * word. Lane i of the warp must hold a word with word % 8 == i % 8; the whole warp must call it.
template <typename Q>
__device__ __forceinline__ void emit4(const Out<Q>& o, std::size_t word, float4 v, bool live) {
    if (o.q != nullptr) {
        Q81Meta m;
        const typename act::QuantTraits<Q>::Word w = act::quantize_lanes<Q>(v, m);
        if (live) {
            reinterpret_cast<typename act::QuantTraits<Q>::Word*>(o.q)[word] = w;
            if ((word & 7u) == 0) o.meta[word >> 3] = m;
        }
    }
    if (o.f != nullptr && live) reinterpret_cast<float4*>(o.f)[word] = v;
}

__device__ __forceinline__ float sigmoid(float x) { return __fdiv_rn(1.0f, 1.0f + expf(-x)); }

// ============================================================================
// Norms
// ============================================================================
constexpr int kMaxChunks = 64;  // 128 values each: rows of up to 8192

// One block per row. Warp w holds the chunks w, w + warps, ... (H of them), one float4 per lane.
// Returns 1 / sqrt(mean of squares + eps). The sum is taken per chunk and then over the chunks in a fixed tree, so it does not depend on
// the block size. Contains one barrier.
template <int H>
__device__ __forceinline__ float inverse_rms(const float4 (&x)[H], float* chunk, int chunks, int K, float eps) {
    const int warps = static_cast<int>(blockDim.x >> 5), warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
    float t[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const float s = __fmaf_rn(x[h].y, x[h].y, __fmul_rn(x[h].x, x[h].x));
        t[h] = __fmaf_rn(x[h].w, x[h].w, __fmaf_rn(x[h].z, x[h].z, s));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int h = 0; h < H; ++h) t[h] += __shfl_down_sync(0xFFFFFFFFu, t[h], o);
    }
    if (lane == 0) {
#pragma unroll
        for (int h = 0; h < H; ++h) {
            if (warp + h * warps < chunks) chunk[warp + h * warps] = t[h];
        }
    }
    __syncthreads();
    float s = (lane < chunks ? chunk[lane] : 0.0f) + (lane + 32 < chunks ? chunk[lane + 32] : 0.0f);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    return __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(s, static_cast<float>(K)) + eps));
}

__device__ __forceinline__ float4 scale4(float4 v, float r, float4 g) {
    return make_float4(__fmul_rn(__fmul_rn(v.x, r), g.x), __fmul_rn(__fmul_rn(v.y, r), g.y), __fmul_rn(__fmul_rn(v.z, r), g.z), __fmul_rn(__fmul_rn(v.w, r), g.w));
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) {
    return make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
}

template <typename Q, int H, bool kEarly>
__global__ void rmsnorm_kernel(const float* x, const float* gamma, Out<Q> out, int K, float eps) {
    __shared__ float chunk[kMaxChunks];
    enter<kEarly>();
    const int warps = static_cast<int>(blockDim.x >> 5), words = K >> 2;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * words;
    float4 v[H], g[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int w = static_cast<int>(threadIdx.x) + h * warps * 32;
        v[h] = load4(x, row + w, w < words);
        g[h] = load4(gamma, w, w < words);
    }
    const float r = inverse_rms<H>(v, chunk, (K + 127) >> 7, K, eps);
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int w = static_cast<int>(threadIdx.x) + h * warps * 32;
        emit4<Q>(out, row + w, scale4(v[h], r, g[h]), w < words);
    }
}

// residual += [post_gamma * RMSNorm] (a + b);  out = pre_gamma * RMSNorm(residual). b may be null. kPost = false adds the branch as it is.
// post_eps > 0 overrides eps for the post-norm only (e.g. Glimmer post_norm_eps = 1e-8f while pre-norm uses 1e-5f).
struct ResidualNorm {
    float* residual;
    const float *a, *b, *post_gamma, *pre_gamma;
    int K;
    float eps;
    float post_eps = 0.0f;
};

template <typename Q, int H, bool kPost, bool kEarly>
__global__ void residual_norm_kernel(ResidualNorm n, Out<Q> out) {
    __shared__ float chunk[2][kMaxChunks];
    enter<kEarly>();
    const int warps = static_cast<int>(blockDim.x >> 5), words = n.K >> 2, chunks = (n.K + 127) >> 7;
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * words;
    float4 v[H], res[H], pre[H], post[H];
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int w = static_cast<int>(threadIdx.x) + h * warps * 32;
        const bool live = w < words;
        v[h] = load4(n.a, row + w, live);
        if (n.b != nullptr) v[h] = add4(v[h], load4(n.b, row + w, live));
        res[h] = load4(n.residual, row + w, live);
        pre[h] = load4(n.pre_gamma, w, live);
        if constexpr (kPost) post[h] = load4(n.post_gamma, w, live);
    }
    if constexpr (kPost) {
        const float r = inverse_rms<H>(v, chunk[0], chunks, n.K, n.post_eps > 0.0f ? n.post_eps : n.eps);
#pragma unroll
        for (int h = 0; h < H; ++h) v[h] = scale4(v[h], r, post[h]);
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int w = static_cast<int>(threadIdx.x) + h * warps * 32;
        res[h] = add4(res[h], v[h]);
        if (w < words) reinterpret_cast<float4*>(n.residual)[row + w] = res[h];
    }
    const float r = inverse_rms<H>(res, chunk[1], chunks, n.K, n.eps);
#pragma unroll
    for (int h = 0; h < H; ++h) {
        const int w = static_cast<int>(threadIdx.x) + h * warps * 32;
        emit4<Q>(out, row + w, scale4(res[h], r, pre[h]), w < words);
    }
}

template <bool kEarly>
__global__ void add_kernel(const float* a, const float* b, float* y, int words) {
    enter<kEarly>();
    const int w = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (w < words) reinterpret_cast<float4*>(y)[w] = add4(load4(a, w, true), load4(b, w, true));
}

// ============================================================================
// Activation functions: rows (e, m) of the experts, or M rows of a dense FFN
// ============================================================================
struct SwiGlu {  // in: F gate values, then F up values
    static constexpr int kInputs = 2;
    __device__ __forceinline__ static float apply(float g, float u, float limit) {
        g = fminf(g, limit);
        return __fmul_rn(__fmul_rn(g, sigmoid(g)), fmaxf(fminf(u, limit), -limit));
    }
};
struct Relu2 {
    static constexpr int kInputs = 1;
    __device__ __forceinline__ static float apply(float x, float, float limit) {
        if (x <= 0.0f) return 0.0f;
        const float c = isfinite(limit) && limit > 0.0f ? __fmul_rn(limit, tanhf(__fmul_rn(x, __fdiv_rn(1.0f, limit)))) : x;
        const float r = c > 0.0f ? c : 0.0f;
        return __fmul_rn(r, r);
    }
};

// Grid: x = piece of a row, y = token, z = expert slot. Rows of empty slots stay as they are.
template <class F, typename Q, bool kEarly>
__global__ void activation_kernel(const float* in, Out<Q> out, const std::int32_t* ids, int width, float limit) {
    enter<kEarly>();
    if (ids != nullptr && ids[blockIdx.z] < 0) return;
    const int words = width >> 2, w = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::size_t row = (static_cast<std::size_t>(blockIdx.z) * gridDim.y + blockIdx.y) * words;
    const bool live = w < words;
    const float4 a = load4(in, F::kInputs * row + w, live);
    float4 b = a;
    if constexpr (F::kInputs == 2) b = load4(in, 2 * row + words + w, live);
    emit4<Q>(out, row + w, make_float4(F::apply(a.x, b.x, limit), F::apply(a.y, b.y, limit), F::apply(a.z, b.z, limit), F::apply(a.w, b.w, limit)), live);
}

// ============================================================================
// Router
// ============================================================================
// All four RouterKind variants normalize over the k selected experts, guard against zero sums and NaN logits, and apply gate_scale (routed_scale):
//   kSigmoidBiasNorm   Hy4.1:     score / fmaxf(sum, 2^-14) * (gate_scale != 0 ? gate_scale : 1.0f)
//   kSigmoidBias       NemoChonk: (sum > 0 ? score * (gate_scale / sum) : 0.0f), optional bias_in_score_space
//   kSqrtSoftplusBias  DSV41:     score / (sum + 1e-20f) * gate_scale, optional bias_vl + vl_mask + bad_flag NaN detector
//   kSoftmaxTopK       Qwen4:     top-k raw logits -> exp(sel - max) / fmaxf(sum, 2^-14) * gate_scale
enum class RouterKind : unsigned char { kSigmoidBiasNorm, kSigmoidBias, kSqrtSoftplusBias, kSoftmaxTopK };

// sqrt(log(1 + e^x)) without overflow for large x (matches ds4_kernels.cu:540).
__device__ __forceinline__ float sqrt_softplus(float x) {
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    return __fsqrt_rn(fmaxf(sp, 0.0f));
}
__device__ __forceinline__ float router_score(RouterKind kind, float logit) {
    if (kind == RouterKind::kSoftmaxTopK) return logit;
    return kind == RouterKind::kSqrtSoftplusBias ? sqrt_softplus(logit) : sigmoid(logit);
}

// How the picks of M tokens become slots of a GroupedGemv.
//   kPairs  slots = k * M, one per (token, expert): slot m * k + r is pick r of token m. Launch the weight kernels with M = 1,
//           shared_x = false. gate has one value per slot.
//   kUnion  slots = min(k * M, experts) or fewer if the caller knows better: every expert once, for all M tokens. gate[e * M + m] is 0 for a
//           token that did not pick the expert; unused slots get ids = -1 and gates of 0. overflow counts experts that found no slot.
// The two are the same for M = 1. Picks are in ascending order of the expert id in both.
enum class SlotForm : unsigned char { kPairs, kUnion };

constexpr int kMaxExperts = 512, kMaxTopK = 16, kMaxRouterTokens = 8;
constexpr float kRouterMinDenom = 6.103515625e-5f;  // 2^-14 (Hy4.1 & Qwen4 zero-sum guard)

struct Router {
    const float* logits;        // [M][experts]
    const float* bias;          // [experts], may be null
    std::int32_t* ids;          // [slots]
    float* gate;                // kPairs: [slots], kUnion: [slots][M]
    std::int32_t* overflow;     // kUnion only, may be null: one value, 0 if every expert found a slot
    int M, experts, k, slots;
    float gate_scale;           // routed_scale (Hy4.1 expert_weights_scale, NemoChonk 3.16f, DSV41 1.5f, Qwen4 1.0f)
    RouterKind kind;
    const float* bias_vl = nullptr;      // DSV41 optional vision bias [experts]
    std::uint32_t vl_mask = 0u;          // bit m = 1: token m uses bias_vl instead of bias
    bool bias_in_score_space = true;     // NemoChonk: true -> score + bias, false -> logit + bias
    std::int32_t* bad_flag = nullptr;    // optional device flag set to 1 on non-finite router input
};

struct Pick { std::uint32_t key; std::int32_t id; float score; };

// a before b: larger key first, then the lower id.
__device__ __forceinline__ bool pick_before(const Pick& a, const Pick& b) { return a.key > b.key || (a.key == b.key && a.id < b.id); }
__device__ __forceinline__ bool id_before(const Pick& a, const Pick& b) { return static_cast<std::uint32_t>(a.id) < static_cast<std::uint32_t>(b.id); }

// Compare-exchange with lane ^ flip; the lower lane keeps the one that comes first.
template <bool kById>
__device__ __forceinline__ void exchange(Pick& p, int flip) {
    const int lane = static_cast<int>(threadIdx.x & 31), other = lane ^ flip;
    const Pick q{__shfl_sync(0xFFFFFFFFu, p.key, other), __shfl_sync(0xFFFFFFFFu, p.id, other), __shfl_sync(0xFFFFFFFFu, p.score, other)};
    const bool mine_first = kById ? id_before(p, q) : pick_before(p, q);
    if (mine_first != (lane < other)) p = q;
}
// Lanes 0 .. size/2-1 and size/2 .. size-1 are sorted; afterwards all `size` lanes are.
template <bool kById>
__device__ __forceinline__ void merge_halves(Pick& p, int size) {
    exchange<kById>(p, size - 1);
    for (int s = size >> 2; s > 0; s >>= 1) exchange<kById>(p, s);
}

// Orders floats like unsigned integers, NaN last.
__device__ __forceinline__ std::uint32_t order_bits(float v) {
    const std::uint32_t u = __float_as_uint(v + 0.0f);
    return v != v ? 0u : (u & 0x80000000u) ? ~u : u | 0x80000000u;
}

// The k best experts of one token in lanes 0 .. k-1 of warp 0, in ascending order of their ids, with their gates. 512 threads: every warp
// sorts 32 keys and keeps 16, then the lists are merged in pairs. Exact, and deterministic for equal keys.
__device__ __forceinline__ Pick select_topk(const Router& r, int m, Pick (*lists)[kMaxTopK]) {
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5;
    const float* bias_row = (r.bias_vl != nullptr && ((r.vl_mask >> m) & 1u)) ? r.bias_vl : r.bias;
    Pick p{0u, 0x7FFFFFFF, 0.0f};
    if (t < r.experts) {
        const float logit = r.logits[static_cast<std::size_t>(m) * r.experts + t];
        float b = bias_row != nullptr ? bias_row[t] : 0.0f;
        if (!isfinite(b)) b = 0.0f;
        const bool logit_ok = !__isnanf(logit);
        const float raw_score = logit_ok ? router_score(r.kind, logit) : (r.kind == RouterKind::kSoftmaxTopK ? -3.402823466e+38f : 0.0f);
        const bool score_ok = logit_ok && (r.kind == RouterKind::kSoftmaxTopK ? true : isfinite(raw_score));
        if (!score_ok && r.bad_flag != nullptr) *r.bad_flag = 1;
        p.score = score_ok ? raw_score : (r.kind == RouterKind::kSoftmaxTopK ? -3.402823466e+38f : 0.0f);
        const float key_base = (r.kind == RouterKind::kSigmoidBias && !r.bias_in_score_space) ? logit : p.score;
        const float key_val = score_ok ? __fadd_rn(key_base, b) : -3.402823466e+38f;
        p.key = score_ok && !__isnanf(key_val) ? order_bits(key_val) : 0u;
        p.id = t;
    }
    for (int size = 2; size <= 32; size <<= 1) merge_halves<false>(p, size);
    for (int step = 1; step < 16; step <<= 1) {
        const bool sends = (warp & (2 * step - 1)) == step, takes = (warp & (2 * step - 1)) == 0;
        if (sends && lane < kMaxTopK) lists[warp][lane] = p;
        __syncthreads();
        if (takes) {
            if (lane >= kMaxTopK) p = lists[warp + step][lane - kMaxTopK];
            merge_halves<false>(p, 32);
        }
    }
    __syncthreads();  // the next token may overwrite the lists now
    if (warp == 0) {
        if (lane >= r.k) p = Pick{0u, 0x7FFFFFFF, 0.0f};
        for (int size = 2; size <= 32; size <<= 1) merge_halves<true>(p, size);
        if (r.kind == RouterKind::kSoftmaxTopK) {
            float top0 = lane < r.k ? p.score : -3.402823466e+38f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) top0 = fmaxf(top0, __shfl_xor_sync(0xFFFFFFFFu, top0, o));
            const float w_raw = lane < r.k ? expf(__fsub_rn(p.score, top0)) : 0.0f;
            float sum = w_raw;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            const float denom = fmaxf(sum, kRouterMinDenom);
            const float scale = r.gate_scale != 0.0f ? r.gate_scale : 1.0f;
            p.score = lane < r.k ? __fmul_rn(__fdiv_rn(w_raw, denom), scale) : 0.0f;
        } else {
            float sum = lane < r.k ? p.score : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            if (r.kind == RouterKind::kSigmoidBiasNorm) {
                const float denom = fmaxf(sum, kRouterMinDenom);
                const float scale = r.gate_scale != 0.0f ? r.gate_scale : 1.0f;
                p.score = lane < r.k ? __fmul_rn(__fdiv_rn(p.score, denom), scale) : 0.0f;
            } else if (r.kind == RouterKind::kSqrtSoftplusBias) {
                const float denom = __fadd_rn(sum, 1e-20f);
                p.score = lane < r.k ? __fmul_rn(__fdiv_rn(p.score, denom), r.gate_scale) : 0.0f;
            } else {  // RouterKind::kSigmoidBias (NemoChonk): sum_w normalization + routed_scale
                const float inv = sum > 0.0f ? __fdiv_rn(r.gate_scale, sum) : 0.0f;
                p.score = lane < r.k ? __fmul_rn(p.score, inv) : 0.0f;
            }
        }
    }
    return p;
}

template <bool kEarly>
__global__ void router_pairs_kernel(Router r) {
    __shared__ Pick lists[16][kMaxTopK];
    enter<kEarly>();
    const Pick p = select_topk(r, static_cast<int>(blockIdx.x), lists);
    const int t = static_cast<int>(threadIdx.x), slot = static_cast<int>(blockIdx.x) * r.k + t;
    if (t < r.k) {
        r.ids[slot] = p.id;
        r.gate[slot] = p.score;
    }
}

template <bool kEarly>
__global__ void router_union_kernel(Router r) {
    __shared__ Pick lists[16][kMaxTopK];
    __shared__ std::int32_t picked[kMaxRouterTokens][kMaxTopK];
    __shared__ float weight[kMaxRouterTokens][kMaxTopK];
    __shared__ std::uint32_t used[16];
    __shared__ std::int32_t first[17], slot_id[kMaxRouterTokens * kMaxTopK];
    enter<kEarly>();
    const int t = static_cast<int>(threadIdx.x);
    if (t < 16) used[t] = 0u;
    if (t < kMaxRouterTokens * kMaxTopK) slot_id[t] = -1;
    for (int m = 0; m < r.M; ++m) {
        const Pick p = select_topk(r, m, lists);
        if (t < r.k) {
            picked[m][t] = p.id;
            weight[m][t] = p.score;
            atomicOr(&used[p.id >> 5], 1u << (p.id & 31));
        }
    }
    __syncthreads();
    if (t < 32) {  // rank of each 32-expert word
        int n = t < 16 ? __popc(used[t]) : 0;
        const int own = n;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int left = __shfl_up_sync(0xFFFFFFFFu, n, o);
            if (t >= o) n += left;
        }
        if (t < 16) first[t] = n - own;
        if (t == 16) first[16] = n;
    }
    __syncthreads();
    if ((used[t >> 5] >> (t & 31)) & 1u) {
        const int slot = first[t >> 5] + __popc(used[t >> 5] & ((1u << (t & 31)) - 1u));
        if (slot < r.slots) slot_id[slot] = t;
    }
    __syncthreads();
    if (t < r.slots) r.ids[t] = slot_id[t];
    if (t == 0 && r.overflow != nullptr) *r.overflow = first[16] > r.slots ? first[16] - r.slots : 0;
    for (int m = 0; m < r.M; ++m) {
        if (t >= r.slots) break;
        float g = 0.0f;
        for (int i = 0; i < r.k; ++i) {
            if (picked[m][i] == slot_id[t]) g = weight[m][i];
        }
        r.gate[t * r.M + m] = g;
    }
}

// ============================================================================
// Weighted sum of expert rows
// ============================================================================
// y[m][n] = sum over the slots of token m of gate * rows[slot row][n], in ascending slot order. Grid: x = piece of a row, y = token.
struct ExpertSum {
    const float* rows;
    const float* gate;
    const std::int32_t* ids;
    int N, count, first_step, slot_step;  // row of (token m, i): m * first_step + i * slot_step, i < count
    bool ids_per_row;                     // kPairs: ids[row], kUnion: ids[i]
};

template <typename Q, bool kEarly>
__global__ void expert_sum_kernel(ExpertSum s, Out<Q> out) {
    enter<kEarly>();
    const int words = s.N >> 2, w = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const bool live = w < words;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < s.count; ++i) {
        const int row = static_cast<int>(blockIdx.y) * s.first_step + i * s.slot_step;
        const float g = s.gate[row];
        if (g == 0.0f || s.ids[s.ids_per_row ? row : i] < 0) continue;
        const float4 v = load4(s.rows, static_cast<std::size_t>(row) * words + w, live);
        acc = make_float4(__fmaf_rn(g, v.x, acc.x), __fmaf_rn(g, v.y, acc.y), __fmaf_rn(g, v.z, acc.z), __fmaf_rn(g, v.w, acc.w));
    }
    emit4<Q>(out, static_cast<std::size_t>(blockIdx.y) * words + w, acc, live);
}

template <bool kEarly>
__global__ void repeat_rows_kernel(const float* x, float* y, int copies, int words) {
    enter<kEarly>();
    const int w = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), m = static_cast<int>(blockIdx.y);
    const bool live = w < words;
    const float4 v = load4(x, static_cast<std::size_t>(m) * words + w, live);
    if (!live) return;
    for (int i = 0; i < copies; ++i) reinterpret_cast<float4*>(y)[static_cast<std::size_t>(m * copies + i) * words + w] = v;
}

// ============================================================================
// Latent attention of Hy4.1: per head 192 plain and 64 rotary query values; KV rows of 512 latent and 64 rotary values
// ============================================================================
constexpr int kNope = 192, kRope = 64, kHeadDim = kNope + kRope, kLatent = 512, kKvRow = kLatent + kRope;

// Rotary angles: freq[i] is the rotation per position of pair i, in turns, as a 64-bit fraction. The phase wraps exactly, so the error
// does not grow with the position. Pairs are neighbours: values 2 i and 2 i + 1.
struct Rope {
    const std::uint64_t* freq;  // [32]
    const std::int32_t* pos;    // device memory: position of token 0; token m is at *pos + m
};
__device__ __forceinline__ float2 rotate(float2 v, std::uint64_t freq, int pos) {
    const std::uint64_t phase = freq * static_cast<std::uint64_t>(static_cast<std::int64_t>(pos));
    // Quadrant from the top bits, the rest is an angle in [-pi/4, pi/4). sincospif would do the same with a float-to-int conversion.
    const std::uint32_t p = static_cast<std::uint32_t>(phase >> 32), quadrant = (p + 0x20000000u) >> 30;
    const float a = static_cast<float>(static_cast<std::int32_t>(p - (quadrant << 30))) * 1.46291807926715968e-9f;  // 2 pi / 2^32
    const float a2 = a * a;
    const float sa = __fmaf_rn(a * a2, __fmaf_rn(a2, __fmaf_rn(a2, __fmaf_rn(a2, 2.75573192e-6f, -1.98412698e-4f), 8.33333333e-3f), -1.66666667e-1f), a);
    const float ca = __fmaf_rn(a2, __fmaf_rn(a2, __fmaf_rn(a2, __fmaf_rn(a2, __fmaf_rn(a2, -2.75573192e-7f, 2.48015873e-5f), -1.38888889e-3f), 4.16666667e-2f), -0.5f), 1.0f);
    float s = (quadrant & 1u) ? ca : sa, c = (quadrant & 1u) ? sa : ca;
    if (quadrant & 2u) s = -s;
    if ((quadrant + 1u) & 2u) c = -c;
    return make_float2(__fmaf_rn(c, v.x, -__fmul_rn(s, v.y)), __fmaf_rn(s, v.x, __fmul_rn(c, v.y)));
}
__device__ __forceinline__ float4 rotate_pairs(float4 v, const Rope& r, int pair, int pos) {
    const float2 a = rotate(make_float2(v.x, v.y), r.freq[pair], pos), b = rotate(make_float2(v.z, v.w), r.freq[pair + 1], pos);
    return make_float4(a.x, a.y, b.x, b.y);
}

// q[M][heads][256] -> rows (head, token) = head * M + token of 256 values, the last 64 of each rotated. They are the input of one
// 576 x 256 matrix per head: W_UK^T on the first 192 values and an identity block for the rotary ones, so its output rows are the
// attention's query rows of 512 latent and 64 rotary values. Two warps per row.
template <typename Q, bool kEarly>
__global__ void mla_rope_query_kernel(const float* q, Out<Q> out, Rope r, int M, int heads) {
    enter<kEarly>();
    const int unit = static_cast<int>(blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)), i = static_cast<int>(threadIdx.x & 63);
    const int m = static_cast<int>(blockIdx.y);
    if (unit >= heads) return;
    float4 v = load4(q, (static_cast<std::size_t>(m) * heads + unit) * (kHeadDim / 4) + i, true);
    if (i >= kNope / 4) v = rotate_pairs(v, r, 2 * (i - kNope / 4), *r.pos + m);
    emit4<Q>(out, (static_cast<std::size_t>(unit) * M + m) * (kHeadDim / 4) + i, v, true);
}

// Four values in [-448, 448] -> four E4M3 bytes, nearest, ties to even.
__device__ __forceinline__ std::uint32_t pack_fp8(float4 v) {
    unsigned short lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v.y), "f"(v.x));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v.w), "f"(v.z));
    return static_cast<std::uint32_t>(lo) | static_cast<std::uint32_t>(hi) << 16;
}

// FP8 cache rows: value = scale[token] * e4m3. The scale is the power of two that puts max|x| of the row into [232, 464), floored at
// min_scale when > 0 (e.g. 2^-14 of max cache value scale), and 1 for a row of zeros, as in kv_fp8_sm120.cuh; x / scale is therefore exact.
// Non-finite inputs (NaN/Inf) are detected via integer bit-max (bits & 0x7FFFFFFF >= 0x7F800000), sanitized to 0 so 0x7F/0xFF NaN bytes never
// enter the cache, and reported to optional nonfinite_flag. Token m goes to row *slot + m.
//   kMla = true    c[M][576] from kv_a: RMSNorm on the 512 latent values, rotation of the other 64
//   kMla = false   c[M][width] as it is, for example 256 key and 256 value entries
struct Fp8Rows {
    std::uint8_t* kv;
    float* scale;
    const std::int32_t* slot;
    float min_scale = 0.0f;                 // optional floor (e.g. max_v_scale * 2^-14) for value rows
    std::uint32_t* nonfinite_flag = nullptr;  // optional device flag set to 1 if any NaN/Inf is encountered
};
template <bool kMla, bool kEarly>
__global__ void kv_write_fp8_kernel(const float* c, const float* gamma, Fp8Rows dst, Rope r, int width, float eps) {
    __shared__ float chunk[kMaxChunks];
    __shared__ std::uint32_t top_bits[32], top_fin[32];
    enter<kEarly>();
    const int m = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x), warp = t >> 5, warps = static_cast<int>(blockDim.x >> 5);
    const bool live = t < width / 4;
    float4 v[1] = {load4(c, static_cast<std::size_t>(m) * (width / 4) + t, live)};
    if constexpr (kMla) {
        const bool latent = t < kLatent / 4;
        const float4 part[1] = {latent ? v[0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
        const float n = inverse_rms<1>(part, chunk, kLatent / 128, kLatent, eps);
        if (latent) {
            v[0] = scale4(v[0], n, load4(gamma, t, true));
        } else if (live) {
            v[0] = rotate_pairs(v[0], r, 2 * (t - kLatent / 4), *r.pos + m);
        }
    }
    const auto abs_bits = [](float x) -> std::uint32_t { return __float_as_uint(x) & 0x7FFFFFFFu; };
    const std::uint32_t b0 = abs_bits(v[0].x), b1 = abs_bits(v[0].y), b2 = abs_bits(v[0].z), b3 = abs_bits(v[0].w);
    std::uint32_t mb = max(max(b0, b1), max(b2, b3));
    std::uint32_t mf = max(max(b0 < 0x7F800000u ? b0 : 0u, b1 < 0x7F800000u ? b1 : 0u),
                           max(b2 < 0x7F800000u ? b2 : 0u, b3 < 0x7F800000u ? b3 : 0u));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mb = max(mb, __shfl_xor_sync(0xFFFFFFFFu, mb, o));
        mf = max(mf, __shfl_xor_sync(0xFFFFFFFFu, mf, o));
    }
    if ((t & 31) == 0) {
        top_bits[warp] = mb;
        top_fin[warp] = mf;
    }
    __syncthreads();
    for (int w = 0; w < warps; ++w) {
        mb = max(mb, top_bits[w]);
        mf = max(mf, top_fin[w]);
    }
    const bool has_nonfinite = mb >= 0x7F800000u;
    if (has_nonfinite && t == 0 && dst.nonfinite_flag != nullptr) atomicOr(dst.nonfinite_flag, 1u);
    const float a = __uint_as_float(mf);
    const bool zero = !(a > 1e-30f);
    std::uint32_t e = 127u;
    if (!zero) {
        const std::uint32_t raw_e = (mf + 0x180000u) >> 23;
        e = raw_e > 9u ? (raw_e - 8u < 253u ? raw_e - 8u : 253u) : 1u;
        if (dst.min_scale > 0.0f && isfinite(dst.min_scale)) {
            const std::uint32_t f_min = (__float_as_uint(dst.min_scale) + 0x007FFFFFu) >> 23;
            const std::uint32_t clamped_min = f_min < 1u ? 1u : (f_min > 253u ? 253u : f_min);
            if (e < clamped_min) e = clamped_min;
        }
    }
    const float scale = zero ? 1.0f : __uint_as_float(e << 23), inv = zero ? 0.0f : __uint_as_float((254u - e) << 23);
    const std::size_t row = static_cast<std::size_t>(*dst.slot) + m;
    if (live) {
        const auto safe = [](float x, std::uint32_t bx) { return bx < 0x7F800000u ? x : 0.0f; };
        const float4 q = make_float4(__fmul_rn(safe(v[0].x, b0), inv), __fmul_rn(safe(v[0].y, b1), inv),
                                     __fmul_rn(safe(v[0].z, b2), inv), __fmul_rn(safe(v[0].w, b3), inv));
        reinterpret_cast<std::uint32_t*>(dst.kv + row * width)[t] = pack_fp8(q);
    }
    if (t == 0) dst.scale[row] = scale;
}
// c[M][576] from the kv_a projection -> KV rows: RMSNorm on the 512 latent values, rotation of the other 64, stored as FP16 at
// kv[slot + m]. slot is read from device memory, so a captured graph can advance.
template <bool kEarly>
__global__ void mla_kv_write_kernel(const float* c, const float* gamma, __half* kv, const std::int32_t* slot, Rope r, float eps) {
    __shared__ float chunk[kMaxChunks];
    enter<kEarly>();
    const int m = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);  // 160 threads, one float4 each
    const bool latent = t < kLatent / 4, live = t < kKvRow / 4;
    float4 v[1] = {load4(c, static_cast<std::size_t>(m) * (kKvRow / 4) + t, live)};
    const float4 none[1] = {latent ? v[0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f)};
    const float n = inverse_rms<1>(none, chunk, kLatent / 128, kLatent, eps);
    if (latent) {
        v[0] = scale4(v[0], n, load4(gamma, t, true));
    } else if (live) {
        v[0] = rotate_pairs(v[0], r, 2 * (t - kLatent / 4), *r.pos + m);
    }
    if (live) {
        __half2* dst = reinterpret_cast<__half2*>(kv + (static_cast<std::size_t>(*slot) + m) * kKvRow) + 2 * t;
        dst[0] = __floats2half2_rn(v[0].x, v[0].y);
        dst[1] = __floats2half2_rn(v[0].z, v[0].w);
    }
}

// v: rows (head, token) of `dim` values; g[M][heads * dim]. out[m][head * dim + n] = v * sigmoid(g), the input of the output projection.
template <typename Q, bool kEarly>
__global__ void mla_gate_value_kernel(const float* v, const float* g, Out<Q> out, int M, int heads) {
    enter<kEarly>();
    const int unit = static_cast<int>(blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6)), i = static_cast<int>(threadIdx.x & 63);
    const int m = static_cast<int>(blockIdx.y);
    if (unit >= heads) return;
    const float4 a = load4(v, (static_cast<std::size_t>(unit) * M + m) * (kHeadDim / 4) + i, true);
    const std::size_t w = (static_cast<std::size_t>(m) * heads + unit) * (kHeadDim / 4) + i;
    const float4 b = load4(g, w, true);
    emit4<Q>(out, w, make_float4(__fmul_rn(a.x, sigmoid(b.x)), __fmul_rn(a.y, sigmoid(b.y)), __fmul_rn(a.z, sigmoid(b.z)), __fmul_rn(a.w, sigmoid(b.w))), true);
}

// ============================================================================
// Launchers. All return cudaErrorInvalidValue, and launch nothing, for a size they do not support.
// ============================================================================
inline bool row_ok(int K) { return K >= kActBlock && K % kActBlock == 0; }
inline unsigned pieces(int words, int threads) { return static_cast<unsigned>((words + threads - 1) / threads); }
// Threads per block for rows of `words` float4: the largest listed size that divides the row, else 256.
inline int row_threads(int words) {
    for (int t : {384, 256, 192, 128, 96, 64}) {
        if (words % t == 0) return t;
    }
    return 256;
}

template <typename Q>
inline cudaError_t launch_rmsnorm(const float* x, const float* gamma, const Out<Q>& out, int M, int K, float eps, cudaStream_t s, bool pdl,
                                  Trigger trigger = Trigger::kAfterWait) {
    if (!row_ok(K) || K > kMaxChunks * 128 || M < 1) return cudaErrorInvalidValue;
    const int chunks = (K + 127) / 128, H = chunks > 32 ? 2 : 1;
    const bool early = trigger == Trigger::kEarly;
    auto* kernel = H == 1 ? (early ? rmsnorm_kernel<Q, 1, true> : rmsnorm_kernel<Q, 1, false>) : (early ? rmsnorm_kernel<Q, 2, true> : rmsnorm_kernel<Q, 2, false>);
    return launch(kernel, dim3(static_cast<unsigned>(M)), dim3(static_cast<unsigned>((chunks + H - 1) / H * 32)), 0, s, pdl, x, gamma, out, K, eps);
}

template <typename Q>
inline cudaError_t launch_residual_norm(const ResidualNorm& n, const Out<Q>& out, int M, cudaStream_t s, bool pdl, Trigger trigger = Trigger::kAfterWait) {
    if (!row_ok(n.K) || n.K > kMaxChunks * 128 || M < 1) return cudaErrorInvalidValue;
    const int chunks = (n.K + 127) / 128, H = chunks > 32 ? 2 : 1;
    const bool early = trigger == Trigger::kEarly, post = n.post_gamma != nullptr;
    void (*kernel)(ResidualNorm, Out<Q>);
    if (H == 1) {
        kernel = post ? (early ? residual_norm_kernel<Q, 1, true, true> : residual_norm_kernel<Q, 1, true, false>)
                      : (early ? residual_norm_kernel<Q, 1, false, true> : residual_norm_kernel<Q, 1, false, false>);
    } else {
        kernel = post ? (early ? residual_norm_kernel<Q, 2, true, true> : residual_norm_kernel<Q, 2, true, false>)
                      : (early ? residual_norm_kernel<Q, 2, false, true> : residual_norm_kernel<Q, 2, false, false>);
    }
    return launch(kernel, dim3(static_cast<unsigned>(M)), dim3(static_cast<unsigned>((chunks + H - 1) / H * 32)), 0, s, pdl, n, out);
}

inline cudaError_t launch_add(const float* a, const float* b, float* y, int M, int K, cudaStream_t s, bool pdl, Trigger trigger = Trigger::kAfterWait) {
    if (!row_ok(K) || M < 1) return cudaErrorInvalidValue;
    return launch(trigger == Trigger::kEarly ? add_kernel<true> : add_kernel<false>, dim3(pieces(M * K / 4, 256)), dim3(256), 0, s, pdl, a, b, y, M * K / 4);
}

// in: rows (e, m) of kInputs * width values, out: rows (e, m) of width values. ids: the slots' expert ids, or null for a dense FFN (count = 1).
template <class F, typename Q>
inline cudaError_t launch_activation(const float* in, const Out<Q>& out, const std::int32_t* ids, int count, int M, int width, float limit, cudaStream_t s,
                                     bool pdl, Trigger trigger = Trigger::kAfterWait) {
    if (!row_ok(width) || M < 1 || count < 1) return cudaErrorInvalidValue;
    const int threads = row_threads(width / 4);
    return launch(trigger == Trigger::kEarly ? activation_kernel<F, Q, true> : activation_kernel<F, Q, false>,
                  dim3(pieces(width / 4, threads), static_cast<unsigned>(M), static_cast<unsigned>(count)), dim3(static_cast<unsigned>(threads)), 0, s, pdl, in, out, ids,
                  width, limit);
}
template <typename Q>
inline cudaError_t launch_swiglu(const float* gate_up, const Out<Q>& out, const std::int32_t* ids, int count, int M, int width, float limit, cudaStream_t s,
                                 bool pdl, Trigger trigger = Trigger::kAfterWait) {
    return launch_activation<SwiGlu, Q>(gate_up, out, ids, count, M, width, limit, s, pdl, trigger);
}
template <typename Q>
inline cudaError_t launch_relu2(const float* in, const Out<Q>& out, const std::int32_t* ids, int count, int M, int width, float limit, cudaStream_t s,
                                bool pdl, Trigger trigger = Trigger::kAfterWait) {
    return launch_activation<Relu2, Q>(in, out, ids, count, M, width, limit, s, pdl, trigger);
}

inline cudaError_t launch_router_topk(const Router& r, SlotForm form, cudaStream_t s, bool pdl, Trigger trigger = Trigger::kAfterWait) {
    const bool early = trigger == Trigger::kEarly;
    if (r.M < 1 || r.experts < 1 || r.experts > kMaxExperts || r.k < 1 || r.k > kMaxTopK || r.k > r.experts) return cudaErrorInvalidValue;
    if (form == SlotForm::kPairs) {
        if (r.slots != r.k * r.M) return cudaErrorInvalidValue;
        return launch(early ? router_pairs_kernel<true> : router_pairs_kernel<false>, dim3(static_cast<unsigned>(r.M)), dim3(512), 0, s, pdl, r);
    }
    if (r.M > kMaxRouterTokens || r.slots < r.k || r.slots > r.k * r.M) return cudaErrorInvalidValue;
    return launch(early ? router_union_kernel<true> : router_union_kernel<false>, dim3(1), dim3(512), 0, s, pdl, r);
}

// rows: the output of a GroupedGemv with sum = false whose slots came from launch_router_topk with the same form, M, k and slots.
template <typename Q>
inline cudaError_t launch_expert_sum(const float* rows, const Router& r, SlotForm form, int N, const Out<Q>& out, cudaStream_t s, bool pdl,
                                     Trigger trigger = Trigger::kAfterWait) {
    if (!row_ok(N) || r.M < 1) return cudaErrorInvalidValue;
    const bool pairs = form == SlotForm::kPairs;
    const ExpertSum e{rows, r.gate, r.ids, N, pairs ? r.k : r.slots, pairs ? r.k : 1, pairs ? 1 : r.M, pairs};
    const int threads = row_threads(N / 4);
    return launch(trigger == Trigger::kEarly ? expert_sum_kernel<Q, true> : expert_sum_kernel<Q, false>, dim3(pieces(N / 4, threads), static_cast<unsigned>(r.M)),
                  dim3(static_cast<unsigned>(threads)), 0, s, pdl, e, out);
}

// x [M][K] -> y [M * copies][K]; row m * copies + i is row m of x.
inline cudaError_t launch_repeat_rows(const float* x, float* y, int M, int copies, int K, cudaStream_t s, bool pdl, Trigger trigger = Trigger::kAfterWait) {
    if (M < 1 || copies < 1 || !row_ok(K)) return cudaErrorInvalidValue;
    const int threads = row_threads(K / 4);
    return launch(trigger == Trigger::kEarly ? repeat_rows_kernel<true> : repeat_rows_kernel<false>, dim3(pieces(K / 4, threads), static_cast<unsigned>(M)),
                  dim3(static_cast<unsigned>(threads)), 0, s, pdl, x, y, copies, K / 4);
}

template <typename Q>
inline cudaError_t launch_mla_rope_query(const float* q, const Out<Q>& out, const Rope& r, int M, int heads, cudaStream_t s, bool pdl,
                                         Trigger trigger = Trigger::kAfterWait) {
    if (M < 1 || heads < 1) return cudaErrorInvalidValue;
    return launch(trigger == Trigger::kEarly ? mla_rope_query_kernel<Q, true> : mla_rope_query_kernel<Q, false>, dim3(pieces(heads, 4), static_cast<unsigned>(M)),
                  dim3(256), 0, s, pdl, q, out, r, M, heads);
}
// gamma = nullptr: rows are stored as they are, r is not used. Otherwise the latent rows of Hy4.1, width must be 576.
inline cudaError_t launch_kv_write_fp8(const float* c, const float* gamma, const Fp8Rows& dst, const Rope& r, int M, int width, float eps, cudaStream_t s, bool pdl,
                                       Trigger trigger = Trigger::kAfterWait) {
    const bool mla = gamma != nullptr, early = trigger == Trigger::kEarly;
    if (M < 1 || !row_ok(width) || width > 4096 || (mla && width != kKvRow)) return cudaErrorInvalidValue;
    auto* kernel = mla ? (early ? kv_write_fp8_kernel<true, true> : kv_write_fp8_kernel<true, false>) : (early ? kv_write_fp8_kernel<false, true> : kv_write_fp8_kernel<false, false>);
    return launch(kernel, dim3(static_cast<unsigned>(M)), dim3(pieces(width / 4, 32) * 32), 0, s, pdl, c, gamma, dst, r, width, eps);
}
inline cudaError_t launch_mla_kv_write(const float* c, const float* gamma, __half* kv, const std::int32_t* slot, const Rope& r, int M, float eps, cudaStream_t s,
                                       bool pdl, Trigger trigger = Trigger::kAfterWait) {
    if (M < 1) return cudaErrorInvalidValue;
    return launch(trigger == Trigger::kEarly ? mla_kv_write_kernel<true> : mla_kv_write_kernel<false>, dim3(static_cast<unsigned>(M)), dim3(160), 0, s, pdl, c, gamma, kv,
                  slot, r, eps);
}
template <typename Q>
inline cudaError_t launch_mla_gate_value(const float* v, const float* g, const Out<Q>& out, int M, int heads, cudaStream_t s, bool pdl,
                                         Trigger trigger = Trigger::kAfterWait) {
    if (M < 1 || heads < 1) return cudaErrorInvalidValue;
    return launch(trigger == Trigger::kEarly ? mla_gate_value_kernel<Q, true> : mla_gate_value_kernel<Q, false>, dim3(pieces(heads, 4), static_cast<unsigned>(M)),
                  dim3(256), 0, s, pdl, v, g, out, M, heads);
}

}  // namespace strata::cuda::sm120::glue
