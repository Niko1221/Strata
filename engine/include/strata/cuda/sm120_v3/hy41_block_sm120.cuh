#pragma once
// hy41_block_sm120.cuh — the attention of Hy4.1-Flash between its weight products for a whole block of prompt tokens (M of 128 and more), for sm_120a.
// It takes the place of hy41_attention_sm120.cuh, which does the same for 1 to 8 tokens, and leaves the same cache.
//
//   hy41_block::launch_head(layer, window, qa, kv, pos, rq, M, stream, pdl);                   // norms and cache rows: the bits of hy41::launch_head()
//   hy41_block::Work w = hy41_block::make_work<WINDOW>(memory, layer.heads, M, card);          // work_bytes<WINDOW>(heads, M, card) bytes, 256-byte aligned
//   hy41_block::reset_work(w, stream);                                                         // once per memory
//   hy41_block::launch_window(layer, q, gate, pos, M, w, out, stream, pdl);                    // out: FP32 [M][heads * 256]
//
// FORMULAS: see hy41_attention_sm120.cuh. After q has been turned into 16-bit values, for a portion of the heads at a time, so that what lies between the kernels stays
// in the L2 cache:
//   launch_keys       qc_h = attn_k_b[h] * q_h[0 to 191];  rotation of q_h[192 to 255]          1 launch, Task 25i's matrices per head (prompt_bf16_sm120.cuh)
//   attention         latent_attention_sm120.cuh, sink included                                2 launches
//   launch_values     attn_v_b[h] * z_h, times sigmoid(gate)                                   1 launch, the same
// PRECISION. Weights BF16 as in the file, their inputs as 16-bit values with a scale per 32, sums in FP32.
// WORK. One Work for the largest M serves all shorter blocks of layers with the same number of heads. Several of them, for other M, window and sparse layers, may lie over the same memory:
//   the only part that has to survive a call, the counters of the products, comes first and has the same size in all of them, so one reset_work() is enough. A Work that is too small or
//   for another number of heads is refused before anything is launched.
// PDL. Every kernel waits before it triggers.

#include "hy41_attention_sm120.cuh"
#include "latent_attention_sm120.cuh"
#include "prompt_bf16_sm120.cuh"

namespace strata::cuda::sm120_v3::hy41_block {

using u32 = std::uint32_t;
using u64 = unsigned long long;
namespace la = strata::cuda::sm120_v3::latent_attention;

struct Work {
    la::Work attention;
    std::int16_t* q;    // [M][heads][256]
    Q81Meta* q_meta;    // [M][heads][8]
    la::Output z;       // [M][portion][512]
    prompt::MatrixConfig matrix;
    int portion, ctas;  // heads at a time; SMs
    int M, heads;       // what the memory was laid out for
};

namespace detail {

// What becomes of the products per head. All 256 threads of a block call tile() together: v[i][j] = result of token m0 + i for row 128 * part + j of the head. Threads 4 i to 4 i + 3 have
// token i. They share every piece of 64 bytes: a warp's store then touches 8 cache lines and not 32 (attn_k_b of 32 heads, 512 tokens: 82 us with a piece per thread, RTX 5090).
struct KeySink {  // the queries of the attention, with the rotary values, which need no matrix
    static constexpr bool kGather = true;
    const float* q;  // [M][heads][256]
    const u64* freq;
    const std::int32_t* pos;
    la::Query* query;  // [M][portion / 16][4]
    int heads, head0, sets;
    __device__ __forceinline__ void tile(const float (*v)[128], int head, int side, int m0, int tokens) const {
        const int tid = threadIdx.x, token = tid >> 2, j = tid & 3, m = m0 + token;
        const bool live = token < tokens;
        float y[5][8];  // [piece]: 8 values, latent ones 32 u + 8 j ...; piece 4: rotary ones, the same in threads j and j + 2
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int i = 0; i < 8; ++i) y[u][i] = live ? v[token][32 * u + 8 * j + i] : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) y[4][i] = 0.0f;
        if (live) {
            const int at = __ldcg(pos) + m, first = 4 * side + 2 * (j & 1);  // of the 16 groups of 4 rotary values
            const float4* from = reinterpret_cast<const float4*>(q + (static_cast<std::size_t>(m) * heads + head0 + head) * hy41::kQueryDim + hy41::kNope) + first;
            const float4 r0 = hy41::detail::rotate4(__ldcg(from), freq, first, at), r1 = hy41::detail::rotate4(__ldcg(from + 1), freq, first + 1, at);
            y[4][0] = r0.x, y[4][1] = r0.y, y[4][2] = r0.z, y[4][3] = r0.w, y[4][4] = r1.x, y[4][5] = r1.y, y[4][6] = r1.z, y[4][7] = r1.w;
        }
        float mx = 0.0f;
#pragma unroll
        for (int u = 0; u < 5; ++u)
#pragma unroll
            for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(y[u][i]));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        if (!live) return;
        // A power of two brings the largest value into [2^14, 2^15), as in flat_attention_sm120.cuh.
        const u32 e = min(max(__float_as_uint(mx) >> 23, 24u), 230u) - 14u;
        const float inv = __uint_as_float((254u - e) << 23);
        la::Query& to = query[(static_cast<std::size_t>(m) * sets + head / la::kSet) * la::kParts + side];
        const int hb = (head >> 3) & 1, lane8 = 4 * (head & 7);
        if (j == 0) to.unit[8 * hb + (head & 7)] = __uint_as_float(e << 23);
#pragma unroll
        for (int u = 0; u < 5; ++u) {
            u32 half[4];
            float rest[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float r = y[u][2 * i] * inv, s = y[u][2 * i + 1] * inv;
                half[i] = la::detail::to_half2(r, s);
                rest[2 * i] = (r - indexer::half_bits_to_float(half[i])) * (1.0f / 32.0f), rest[2 * i + 1] = (s - indexer::half_bits_to_float(half[i] >> 16)) * (1.0f / 32.0f);
            }
            to.b[hb][u][lane8 + j] = make_uint4(half[0], half[1], half[2], half[3]);  // piece 4: quads 2 and 3 are for what the rounding of the rotary keys left out
            to.low[hb][u][lane8 + j] = make_uint2(la::detail::to_e5m2x4(rest), la::detail::to_e5m2x4(rest + 4));
        }
    }
};
struct ValueSink {  // times sigmoid(gate)
    static constexpr bool kGather = true;
    const float* gate;  // both [M][heads][256]
    float* out;
    int heads, head0;
    __device__ __forceinline__ void tile(const float (*v)[128], int head, int part, int m0, int tokens) const {
        const int token = threadIdx.x >> 2, j = threadIdx.x & 3;
        if (token >= tokens) return;
        const std::size_t at = (static_cast<std::size_t>(m0 + token) * heads + head0 + head) * hy41::kValueDim + 128 * part + 4 * j;
        float4 g[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) g[i] = __ldcg(reinterpret_cast<const float4*>(gate + at) + 4 * i);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 x = *reinterpret_cast<const float4*>(&v[token][16 * i + 4 * j]);
            const auto open = [](float f) { return la::detail::rcp(1.0f + la::detail::ex2(-1.44269504f * f)); };
            reinterpret_cast<float4*>(out + at)[4 * i] = make_float4(x.x * open(g[i].x), x.y * open(g[i].y), x.z * open(g[i].z), x.w * open(g[i].w));
        }
    }
};

}  // namespace detail

// ============================================================================
// Memory and launch
// ============================================================================
// Heads at a time: what lies between the kernels, about 4 KB per token and head, should fit into three quarters of the L2 cache.
inline int default_portion(const Card& card, int heads, int M) {
    const std::size_t room = static_cast<std::size_t>(card.l2_bytes) / 4 * 3;
    int p = heads;
    while (p > 16 && static_cast<std::size_t>(p) * M * 4096 > room) p >>= 1;
    return p;
}
template <bool WINDOW>
inline std::size_t work_layout(Work* w, void* memory, int heads, int M, const Card& card) {
    using G = la::Geo<!WINDOW, true>;  // the size does not depend on the format of the rows
    w->portion = default_portion(card, heads, M), w->ctas = card.sm_count;
    std::size_t at = 0;
    const auto take = [&](std::size_t bytes) {
        char* p = static_cast<char*>(memory) + at;
        at += (bytes + 255) / 256 * 256;
        return p;
    };
    w->M = M, w->heads = heads;
    // First, at the same place for every shape: the counters in here stay zero between the calls
    w->matrix = prompt::default_bf16_config(card);
    w->matrix.work_size = prompt::matrix_work_bytes(w->matrix.ctas);
    w->matrix.work = take(w->matrix.work_size);
    w->attention = la::make_work<G>(take(la::work_bytes<G>(M, w->portion, w->ctas)), M, w->portion, w->ctas);
    const std::size_t queries = static_cast<std::size_t>(M) * heads * hy41::kQueryDim, values = static_cast<std::size_t>(M) * w->portion * la::kLatent;
    w->q = reinterpret_cast<std::int16_t*>(take(queries * sizeof(std::int16_t)));
    w->q_meta = reinterpret_cast<Q81Meta*>(take(queries / kActBlock * sizeof(Q81Meta)));
    w->z.q = reinterpret_cast<std::int16_t*>(take(values * sizeof(std::int16_t)));
    w->z.meta = reinterpret_cast<Q81Meta*>(take(values / kActBlock * sizeof(Q81Meta)));
    return at;
}
template <bool WINDOW>
inline std::size_t work_bytes(int heads, int M, const Card& card) {
    Work w{};
    return work_layout<WINDOW>(&w, nullptr, heads, M, card);
}
template <bool WINDOW>
inline Work make_work(void* memory, int heads, int M, const Card& card) {
    Work w{};
    work_layout<WINDOW>(&w, memory, heads, M, card);
    return w;
}
inline bool fits(const Work& w, int M, int heads) { return M >= 1 && M <= w.M && heads == w.heads; }
// Once per memory before the first use, and again after an aborted run. Everything else in Work is written before it is read in every call.
inline cudaError_t reset_work(const Work& w, cudaStream_t stream) { return cudaMemsetAsync(w.matrix.work, 0, w.matrix.work_size, stream); }
// qa [M][1024] and kv [M][576]: products of attn_q_a and attn_kv_a_mqa. rq [M][1024]: input of attn_q_b. Writes the cache rows of the tokens *pos to *pos + M - 1.
inline cudaError_t launch_head(const hy41::Layer& layer, bool window, const float* qa, const float* kv, const std::int32_t* pos, float* rq, int M, cudaStream_t stream, bool pdl) {
    if (M < 1 || (window && ((layer.cap & (layer.cap - 1)) != 0 || layer.cap < hy41::kWindow + M - 1))) return cudaErrorInvalidValue;
    const hy41::detail::HeadArgs a{layer, qa, kv, pos, rq, window, false};
    return launch(layer.rows == hy41::RowFormat::kFineRotary ? hy41::detail::head_kernel<hy41::RowFormat::kFineRotary> : hy41::detail::head_kernel<hy41::RowFormat::kFP16>, dim3(2, M), dim3(256), 0, stream, pdl, a);
}
// The single stages, for measurements. head0: first head of the portion.
inline cudaError_t launch_queries(const hy41::Layer& layer, const float* q, int M, const Work& w, cudaStream_t stream, bool pdl) {
    if (!fits(w, M, layer.heads)) return cudaErrorInvalidValue;
    return act::launch_quantize(q, w.q, w.q_meta, M, layer.heads * hy41::kQueryDim, stream, pdl);
}
inline cudaError_t launch_keys(const hy41::Layer& layer, const float* q, const std::int32_t* pos, int M, int head0, const Work& w, cudaStream_t stream, bool pdl) {
    if (!fits(w, M, layer.heads) || head0 < 0 || head0 + w.portion > layer.heads) return cudaErrorInvalidValue;
    GroupedGemv<ActQ16> g{};
    g.dense = layer.k_b + static_cast<std::size_t>(head0) * hy41::kLatent * hy41::kNope * 2;
    g.x = {w.q + head0 * hy41::kQueryDim, w.q_meta + head0 * (hy41::kQueryDim / kActBlock)};
    g.M = M, g.N = w.portion * hy41::kLatent, g.K = hy41::kNope;
    return prompt::launch_heads_bf16_to(g, prompt::Heads{w.portion, hy41::kQueryDim, layer.heads * hy41::kQueryDim, 0}, detail::KeySink{q, layer.freq, pos, w.attention.query, layer.heads, head0, w.portion / la::kSet}, w.matrix, stream, pdl);
}
inline cudaError_t launch_values(const hy41::Layer& layer, const float* gate, int M, int head0, const Work& w, float* out, cudaStream_t stream, bool pdl) {
    if (!fits(w, M, layer.heads) || head0 < 0 || head0 + w.portion > layer.heads) return cudaErrorInvalidValue;
    GroupedGemv<ActQ16> g{};
    g.dense = layer.v_b + static_cast<std::size_t>(head0) * hy41::kValueDim * hy41::kLatent * 2;
    g.x = {w.z.q, w.z.meta};
    g.M = M, g.N = w.portion * hy41::kValueDim, g.K = hy41::kLatent;
    return prompt::launch_heads_bf16_to(g, prompt::Heads{w.portion, hy41::kLatent, 0, 0}, detail::ValueSink{gate, out, layer.heads, head0}, w.matrix, stream, pdl);
}
// Everything between the products of attn_q_b and attn_gate and the input of attn_output, for picks that the caller brings (sparse layers) or for the window.
template <class G>
inline cudaError_t launch_latent(const hy41::Layer& layer, const float* q, const float* gate, const la::Picks& picks, int M, const Work& w, float* out, cudaStream_t stream, bool pdl) {
    if (!fits(w, M, layer.heads) || !la::attention_fits<G>({layer.cache, layer.cap}, M, w.portion, w.attention, w.ctas)) return cudaErrorInvalidValue;  // before the first launch
    cudaError_t e = launch_queries(layer, q, M, w, stream, pdl);
    for (int head0 = 0; head0 < layer.heads && e == cudaSuccess; head0 += w.portion) {
        e = launch_keys(layer, q, picks.first, M, head0, w, stream, true);
        if (e == cudaSuccess) e = la::launch_attention<G>({layer.cache, layer.cap}, picks, layer.sink + head0, 1.0f / 16.0f, M, w.portion, w.attention, w.z, w.ctas, stream, true);
        if (e == cudaSuccess) e = launch_values(layer, gate, M, head0, w, out, stream, true);
    }
    return e;
}
// q [M][64][256] = [192 without | 64 with rotation]; gate [M][64 * 256]: product of attn_gate. The rows of the block have to be in the cache.
inline cudaError_t launch_window(const hy41::Layer& layer, const float* q, const float* gate, const std::int32_t* pos, int M, const Work& w, float* out, cudaStream_t stream, bool pdl) {
    const la::Picks p{nullptr, nullptr, 0, pos};
    return layer.rows == hy41::RowFormat::kFineRotary ? launch_latent<la::Geo<false, true>>(layer, q, gate, p, M, w, out, stream, pdl) : launch_latent<la::Geo<false, false>>(layer, q, gate, p, M, w, out, stream, pdl);
}

}  // namespace strata::cuda::sm120_v3::hy41_block
