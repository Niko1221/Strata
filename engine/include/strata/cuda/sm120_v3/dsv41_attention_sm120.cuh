#pragma once
// dsv41_attention_sm120.cuh — the latent attention of DeepSeek-V4.1-Flash between its weight products, for M = 1 ... 8 tokens of one sequence, on sm_120a.
//
//   attn_wq_b -> q [M][64][512] -> attention() -> rows for attn_wo_a_grouped       attn_wkv -> c [M][512] -> launch_window_write() -> cache rows
//
// FORMULAS (published model definition). One cache row holds 512 values: 448 plain ones and 64 rotary ones, already rotated. The same row is key and value.
//   row     c = RMSNorm(attn_wkv x, eps 1e-20), then the last 64 values rotated at the token's position
//   query   the last 64 of the 512 values of every head rotated at the token's position
//   s_j     = (q_h . c_j) / sqrt(512)
//   p_j     = exp(s_j) / (sum_i exp(s_i) + exp(sink_h))             sink: one learned number per head, not scaled, without a value
//   o_h     = sum_j p_j c_j, then the last 64 values rotated BACK by the query's own position
// Rows j: the token itself and the 127 before it from the layer's own window, and in layers 2 to 39 up to 512 compressed rows that the index search picked. A
// token can be in both; the model keeps both. Pairs of the rotation are neighbours. rope_frequencies() gives the two sets of angles that the model uses.
//
// CACHE. All rows of the model lie in ONE block, FP8 E4M3 [rows][512] with one FP32 scale per row in a second array: value = scale * e4m3. A window is a ring of
//   Layer::ring rows (a power of two, at least 128 + M) from row Layer::window_first on, position p in row p % ring. The compressed rows of layers 2, 8, 14 and
//   20 are other areas of the same block; Layer::picked_first is the first row of the area that the layer reads. The authors round the window to FP8 with one
//   scale per 32 values and the compressed rows to FP4, so FP8 with one scale per row is close to what they store, but not the same bits.
//   Rows that a token may not see are never loaded.
//
//   Not here: the compressor that makes a compressed row from one or two tokens, and the index search (indexer_sm120.cuh, limited_search_sm120.cuh).
//   Tested against FP64 formulas with synthetic rows. Never run inside the complete model.
//
// PDL. Every kernel waits before its first global load and triggers after that. q is overwritten (its rotary values are rotated in place).
#include "glue_sm120.cuh"
#include "selected_attention_sm120.cuh"

#include <cmath>

namespace strata::cuda::sm120_v3::dsv41 {

constexpr int kLatentRow = 512, kPlainValues = 448, kLatentHeads = 64, kWindowRows = 128, kOutputGroups = 8;
constexpr float kLatentEps = 1e-20f, kLatentScale = 0.04419417382415922f;  // 1 / sqrt(512)
// 16 query rows share a block. The four groups of heads read the same rows: the cache is passed with a distance of 0 rows between them.
using LatentShape = selected::Geo<selected::Format::FP8, kLatentHeads, 4, kLatentRow, kLatentRow, 0>;

// Rotation per position in turns, as a 64-bit fraction, for glue::Rope::freq. Layers 0 and 1: base 10000. Layers 2 to 39, their windows included: base 160000
// with YaRN (factor 16, original length 65536, beta 32 and 1), which leaves pairs 0 to 15 as they are, divides pairs 25 to 31 by 16 and blends in between.
inline void rope_frequencies(int layer, std::uint64_t (&freq)[32]) {
    for (int i = 0; i < 32; ++i) {
        double f = std::pow(layer < 2 ? 10000.0 : 160000.0, -2.0 * i / 64.0);
        if (layer >= 2) {
            const double t = i <= 15 ? 0.0 : i >= 25 ? 1.0 : (i - 15) / 10.0;
            f = f * (1.0 - t) + f / 16.0 * t;
        }
        freq[i] = static_cast<std::uint64_t>(std::ldexp(f / 6.283185307179586476925, 64));
    }
}

struct Layer {
    std::uint8_t* rows;           // [all rows][512], 16-byte aligned
    float* scales;                // [all rows]
    int window_first, ring;
    int picked_first = 0;
    const std::uint32_t* picks = nullptr;  // [M][stride]: compressed rows, counted from picked_first; 0xFFFFFFFF = empty. nullptr in layers 0 and 1
    int picked = 0, stride = 0;            // picks per token, words from one token to the next
    const float* sink = nullptr;           // FP32 [64], attn_sinks. Required
};

struct AttentionBytes { std::size_t list, prepared, o, ml, y, all; };
inline AttentionBytes attention_bytes(const Card& card, int M, int picked) {
    const int entries = kWindowRows + picked;
    const selected::Config c = selected::default_config<LatentShape>(card, M, entries);
    const auto up = [](std::size_t b) { return (b + 255) & ~static_cast<std::size_t>(255); };
    AttentionBytes b{};
    b.list = up(static_cast<std::size_t>(M) * entries * sizeof(std::uint32_t));
    b.prepared = up(selected::query_bytes<LatentShape>(M));
    b.o = up(selected::workspace_floats<LatentShape>(M, entries, c) * sizeof(float));
    b.ml = up(selected::workspace_parts<LatentShape>(M, entries, c) * sizeof(float2));
    b.y = up(static_cast<std::size_t>(M) * kLatentHeads * kLatentRow * sizeof(float));
    b.all = b.list + b.prepared + b.o + b.ml + b.y;
    return b;
}

namespace latent {

// Rotates the last 64 of every row of 512 in place. Grid: x = 4 rows, y = token. One warp per 2 rows.
template <int = 0>
__global__ void rotate_kernel(float* q, glue::Rope r, int heads) {
    pdl_wait_fence_trigger();
    const int unit = static_cast<int>(blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4)), i = static_cast<int>(threadIdx.x & 15), m = static_cast<int>(blockIdx.y);
    if (unit >= heads) return;
    float4* p = reinterpret_cast<float4*>(q + (static_cast<std::size_t>(m) * heads + unit) * kLatentRow + kPlainValues) + i;
    *p = glue::rotate_pairs(*p, r, 2 * i, *r.pos + m);
}

// Window rows of token m, newest last, then its picks.
template <int = 0>
__global__ void list_kernel(Layer l, const std::int32_t* pos, std::uint32_t* list, int entries) {
    pdl_wait_fence_trigger();
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), m = static_cast<int>(blockIdx.y);
    if (i >= entries) return;
    std::uint32_t row = 0xFFFFFFFFu;
    if (i < kWindowRows) {
        const int p = *pos + m - (kWindowRows - 1) + i;
        if (p >= 0) row = static_cast<std::uint32_t>(l.window_first + (p & (l.ring - 1)));
    } else {
        const std::uint32_t e = l.picks[static_cast<std::size_t>(m) * l.stride + (i - kWindowRows)];
        if (e != 0xFFFFFFFFu) row = e + static_cast<std::uint32_t>(l.picked_first);
    }
    list[static_cast<std::size_t>(m) * entries + i] = row;
}

// RMSNorm over all 512 values, rotation of the last 64, FP8 with the power-of-two scale of glue::kv_write_fp8_kernel(). One block of 128 threads per token.
template <int = 0>
__global__ void window_write_kernel(const float* c, const float* gamma, Layer l, glue::Rope r) {
    __shared__ float chunk[glue::kMaxChunks], top[4];
    pdl_wait_fence_trigger();
    const int m = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x), pos = *r.pos + m;
    const float4 v[1] = {glue::load4(c, static_cast<std::size_t>(m) * (kLatentRow / 4) + t, true)};
    const float n = glue::inverse_rms<1>(v, chunk, kLatentRow / 128, kLatentRow, kLatentEps);
    float4 x = glue::scale4(v[0], n, glue::load4(gamma, t, true));
    if (t >= kPlainValues / 4) x = glue::rotate_pairs(x, r, 2 * (t - kPlainValues / 4), pos);
    float a = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, o));
    if ((t & 31) == 0) top[t >> 5] = a;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 4; ++w) a = fmaxf(a, top[w]);
    const bool zero = !(a > 1e-30f);
    const std::uint32_t e = ((__float_as_uint(a) + 0x180000u) >> 23) - 8u;
    const float scale = zero ? 1.0f : __uint_as_float(e << 23), inv = zero ? 0.0f : __uint_as_float((254u - e) << 23);
    const std::size_t row = static_cast<std::size_t>(l.window_first + (pos & (l.ring - 1)));
    reinterpret_cast<std::uint32_t*>(l.rows + row * kLatentRow)[t] = glue::pack_fp8(make_float4(__fmul_rn(x.x, inv), __fmul_rn(x.y, inv), __fmul_rn(x.z, inv), __fmul_rn(x.w, inv)));
    if (t == 0) l.scales[row] = scale;
}

// y [M][64][512] -> rows (group, token) of 8 x 512 values, the last 64 of each head rotated back. Grid: x = 2 heads, y = token.
template <typename Q>
__global__ void output_kernel(const float* y, glue::Out<Q> out, glue::Rope r, int M) {
    pdl_wait_fence_trigger();
    const int head = static_cast<int>(2 * blockIdx.x + (threadIdx.x >> 7)), i = static_cast<int>(threadIdx.x & 127), m = static_cast<int>(blockIdx.y);
    constexpr int kHeadWords = kLatentRow / 4, kPer = kLatentHeads / kOutputGroups;
    float4 v = glue::load4(y, (static_cast<std::size_t>(m) * kLatentHeads + head) * kHeadWords + i, true);
    if (i >= kPlainValues / 4) v = glue::rotate_pairs(v, r, 2 * (i - kPlainValues / 4), -(*r.pos + m));
    const std::size_t row = static_cast<std::size_t>(head / kPer) * M + m;
    glue::emit4<Q>(out, (row * kPer + head % kPer) * kHeadWords + i, v, true);
}

}  // namespace latent

// c: FP32 [M][512] from attn_wkv, gamma: [512]. Writes the window rows of positions *rope.pos ... + M - 1. Launch it before attention() of the same layer.
inline cudaError_t launch_window_write(const float* c, const float* gamma, const Layer& l, const glue::Rope& rope, int M, cudaStream_t stream, bool pdl) {
    if (M < 1 || M > 8 || l.ring < kWindowRows + M || (l.ring & (l.ring - 1)) != 0) return cudaErrorInvalidValue;
    return launch(latent::window_write_kernel<0>, dim3(static_cast<unsigned>(M)), dim3(128), 0, stream, pdl, c, gamma, l, rope);
}

// q: FP32 [M][64][512] as attn_wq_b writes it. rope.pos: device memory, position of token 0. out: FP32 and / or quantised, rows [group * M + m][4096], the input of
// attn_wo_a_grouped. work: attention_bytes(card, M, l.picked).all bytes at a multiple of 256; launches that can overlap in time need separate ones.
template <typename Q>
inline cudaError_t attention(const Card& card, const Layer& l, int M, float* q, const glue::Rope& rope, void* work, const glue::Out<Q>& out, cudaStream_t stream, bool pdl) {
    if (M < 1 || M > 8 || l.ring < kWindowRows + M || (l.ring & (l.ring - 1)) != 0 || l.sink == nullptr || l.picked < 0 || l.picked % 32 != 0 || (l.picked > 0 && (l.picks == nullptr || l.stride < l.picked))) return cudaErrorInvalidValue;
    if (work == nullptr || (reinterpret_cast<std::uintptr_t>(work) & 255) != 0) return cudaErrorInvalidValue;
    const int entries = kWindowRows + l.picked;
    const AttentionBytes b = attention_bytes(card, M, l.picked);
    std::uint8_t* at = static_cast<std::uint8_t*>(work);
    std::uint32_t* list = reinterpret_cast<std::uint32_t*>(at);
    void* prepared = at + b.list;
    const selected::Config cfg = selected::default_config<LatentShape>(card, M, entries);  // the same that attention_bytes() counts with
    const selected::Workspace ws{reinterpret_cast<float*>(at + b.list + b.prepared), reinterpret_cast<float2*>(at + b.list + b.prepared + b.o), selected::workspace_parts<LatentShape>(M, entries, cfg)};
    float* y = reinterpret_cast<float*>(at + b.list + b.prepared + b.o + b.ml);
    selected::Output to{y};
    to.sink = l.sink;
    const selected::Cache cache{l.rows, l.rows, l.scales, l.scales, 0, 0};
    const selected::Selection sel{list, entries, entries, nullptr};  // the list holds visible rows only
    const unsigned tokens = static_cast<unsigned>(M);
    cudaError_t e = launch(latent::rotate_kernel<0>, dim3(kLatentHeads / 4, tokens), dim3(64), 0, stream, pdl, q, rope, static_cast<int>(kLatentHeads));
    if (e == cudaSuccess) e = launch(latent::list_kernel<0>, dim3(static_cast<unsigned>((entries + 127) / 128), tokens), dim3(128), 0, stream, true, l, rope.pos, list, entries);
    if (e == cudaSuccess) e = selected::prepare_query<LatentShape>(q, prepared, M, stream, true);
    if (e == cudaSuccess) e = selected::launch<LatentShape>(cache, sel, M, prepared, kLatentScale, cfg, ws, to, stream);
    if (e == cudaSuccess) e = launch(latent::output_kernel<Q>, dim3(kLatentHeads / 2, tokens), dim3(256), 0, stream, true, static_cast<const float*>(y), out, rope, M);
    return e;
}

}  // namespace strata::cuda::sm120_v3::dsv41
