#include <cmath>
#pragma once
// sparse_step_sm120.cuh — one decode or verify step of a sparse attention layer, from the raw projections to the attention output, for sm_120a.
//
//   scan     one launch: most blocks score the index keys; a few blocks next to them do everything else that starts from the projections: norms and rotary
//            embedding, the prepared attention query, new cache rows, new index keys and their scores
//   select   one launch (limited_search_sm120.cuh); it also fetches the picked cache rows into the L2 cache
//   attention two launches (selected_attention_sm120.cuh); the second one can apply the output gate
//
//   using Model = sparse::Qwen4<selected::Format::FP16, search::KeyFormat::FP16>;  // the default, also for NemoChonk; cache rows FP8 or FP16. Index keys: FP16,
//                                                                               // FP8 (half the memory, changes some rows), or SPLIT (exact like FP16, faster in long texts; needs Layer::keys_low)
//   sparse::Layer layer{...};  sparse::Input in{...};  sparse::Work work = sparse::make_work<Model, M>(memory, max_tokens, card);  reset once
//   sparse::launch_step<Model, M>(layer, in, pos, work, out, stream);
//
// pos points to StepState::pos: the absolute position of input row 0. Row m is the token pos + m. Cache row = absolute position, no wrap. Everything that
// changes from step to step is read from device memory, so one captured graph can run step after step. A step that runs again at the same position, with
// other tokens or the same ones, overwrites its rows and keys. Token m sees the rows of tokens 0 .. m of its own step.
//
// QWEN4 (FACTS_qwen4.md, section 6): q and k: rms(a) * norm, rotary embedding on values 0 .. 63, pairs (i, i + 32). Index query the same per head of 128.
//   Index key of tokens 4n .. 4n + 3: rms(mean of the four) * norm, rotary embedding at position 4n. Selection: the 512 best complete groups and the unfinished one.
//   Output gate: q arrives as [M][16][512], 256 query values and 256 gate values per head; the result is o * sigmoid(gate).
// NEMOCHONK (FACTS_nemochonk.md, section 4): q, k, v as they are, no gate. Index key per token: LayerNorm with weight and bias. Index query as it arrives (its
//   norm sits in front of the projection), one weight per head. Selection: the 2048 best tokens, relu on, the token itself has to win its place.
//
// The work memory is made for the longest text. Short texts in a large cache are the normal case; they cost a little more than in a small one (Qwen4, 2048 tokens,
// RTX 5090: 13 us in a cache for 128K tokens, 11 us in one of 2048).
// NaN: rows, scales and keys that no visible token has written may hold anything; they are never used.
//
// PDL. Every kernel waits before it triggers. The prepared attention query is complete before select starts to run, so the attention reads it early.

#include "limited_search_sm120.cuh"
#include "selected_attention_sm120.cuh"

namespace strata::cuda::sm120_v3::sparse {

using selected::Format;
using u32 = std::uint32_t;
using u64 = unsigned long long;

// Index keys if none are named: the format of the rows.
template <Format F_ = Format::FP16, search::KeyFormat KEYS_ = F_ == Format::FP8 ? search::KeyFormat::FP8 : search::KeyFormat::FP16>
struct Qwen4 {
    static constexpr Format F = F_;
    static constexpr search::KeyFormat KEYS = KEYS_;
    using Shape = selected::Qwen4<F_>;
    static constexpr int H = 4, KV = 2, Q_STRIDE = 512, K = 512;  // index heads, KV heads, values from one query row to the next, entries picked by score
    static constexpr bool ROPE = true, RMS = true, GROUPS = true, GATE = true;
    static constexpr float EPS = 1e-6f, SCALE = 1.0f / 16.0f;
    static constexpr search::Rule RULE{2, search::Own::kUnfinished};
};
template <Format F_ = Format::FP16, search::KeyFormat KEYS_ = F_ == Format::FP8 ? search::KeyFormat::FP8 : search::KeyFormat::FP16>
struct NemoChonk {
    static constexpr Format F = F_;
    static constexpr search::KeyFormat KEYS = KEYS_;
    using Shape = selected::NemoChonk<F_>;
    static constexpr int H = 4, KV = 1, Q_STRIDE = 256, K = 2048;
    static constexpr bool ROPE = false, RMS = false, GROUPS = false, GATE = false;
    static constexpr float EPS = 1e-6f, SCALE = 1.0f / 16.0f;
    static constexpr search::Rule RULE{0, search::Own::kByScore};
};

// FP32 projections of the M tokens. The strides say how many values lie between the parts of two tokens, so that several projections can come from one
// product: with k, v, iq and ik as rows of one matrix of 1664 rows, k = y, v = y + 512, iq = y + 1024, ik = y + 1536 and stride = 1664. 0: packed.
// All pointers and strides are multiples of 4 values.
struct Input {
    const float* q;    // [M][16][Q_STRIDE]
    const float* k;    // [M][KV * 256]
    const float* v;    // [M][KV * 256]
    const float* iq;   // [M][4 * 128]  index query
    const float* ik;   // [M][128]      index key
    const float* iw;   // [M][4]        index head weights; not used by Qwen4
    int stride = 0;    // of k, v, iq and ik
    int q_stride = 0;  // of q
    int iw_stride = 0;
    int iq_stride = 0;  // of iq, if it comes from a product of its own; 0: as stride says
};
// Where the result goes: [M][4096] flat, FP32, or 8 or 16 bits with one scale and sum per 32 values (ActQ81, ActQ16), or FP32 and one of them.
struct Result {
    float* f = nullptr;
    std::int8_t* q8 = nullptr;
    std::int16_t* q16 = nullptr;
    Q81Meta* meta = nullptr;
};
struct Layer {
    // weights of the norms in GGUF form; Qwen4: all four, 256, 256, 128, 128 values. NemoChonk: ik_norm and ik_bias
    const float *q_norm, *k_norm, *iq_norm, *ik_norm, *ik_bias;
    const u64* freq;     // [32], see rope_table()
    void *k, *v;         // cache rows [KV][cap][256]
    float *ks, *vs;      // [KV][cap], FP8 only
    void* keys;          // index keys [entries][128]: FP16, E4M3, or the high bytes of SPLIT. entries = max_entries<Model>(tokens)
    float* key_scale;    // [entries], FP8 and SPLIT keys; for SPLIT 16-byte aligned and with room for a multiple of 4 entries
    float key_norm;      // search::norm_bound(ik_norm, ik_bias or nullptr), computed once on the host: no stored key has a larger 2-norm
    float* raw;          // [16][128]: raw index keys of the last tokens, by position & 15. Qwen4 only
    int cap;             // rows per KV head
    void* keys_low = nullptr;  // SPLIT keys only: [entries][128], the low parts; keys holds the high parts
};
struct Work {
    void* query;         // prepared attention query
    void* index_query;
    search::State state;
    u32* list;           // [M][stride]
    int stride;
    selected::Workspace ws;
    selected::Config attention;
    search::Config search;
    bool fetch_rows = true;  // the selection asks the L2 cache for the picked rows, unless a block would have to send more than most_requests
    int most_requests = 2048;
};

// Rotation per position of pair i, in turns, as a 64-bit fraction: the phase wraps exactly. On the host.
inline void rope_table(double base, int pairs, u64* freq) {
    for (int i = 0; i < pairs; ++i) {
        const long double turns = 1.0L / (std::pow(static_cast<long double>(base), static_cast<long double>(i) / pairs) * 6.283185307179586476925286766559L);
        freq[i] = static_cast<u64>(turns * 18446744073709551616.0L);
    }
}

namespace detail {

__device__ __forceinline__ float2 rotate(float2 v, u64 freq, int pos) {  // (x, y) -> (x cos - y sin, y cos + x sin)
    const u64 phase = freq * static_cast<u64>(static_cast<long long>(pos));
    const u32 p = static_cast<u32>(phase >> 32), quadrant = (p + 0x20000000u) >> 30;  // the rest is an angle in [-pi/4, pi/4)
    const float a = static_cast<float>(static_cast<std::int32_t>(p - (quadrant << 30))) * 1.46291807926715968e-9f, a2 = a * a;
    const float sa = fmaf(a * a2, fmaf(a2, fmaf(a2, fmaf(a2, 2.75573192e-6f, -1.98412698e-4f), 8.33333333e-3f), -1.66666667e-1f), a);
    const float ca = fmaf(a2, fmaf(a2, fmaf(a2, fmaf(a2, fmaf(a2, -2.75573192e-7f, 2.48015873e-5f), -1.38888889e-3f), 4.16666667e-2f), -0.5f), 1.0f);
    float s = (quadrant & 1u) ? ca : sa, c = (quadrant & 1u) ? sa : ca;
    if (quadrant & 2u) s = -s;
    if ((quadrant + 1u) & 2u) c = -c;
    return make_float2(fmaf(c, v.x, -(s * v.y)), fmaf(s, v.x, c * v.y));
}
// Rotates N consecutive values of a lane that start at value `first` < 64 of the row. The partner values, 32 further on or back, are in lane ^ flip.
template <int N>
__device__ __forceinline__ void rope(float (&x)[N], int first, int flip, const u64* freq, int pos) {
    const bool active = first < 64, upper = (first & 32) != 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float y = __shfl_xor_sync(0xFFFFFFFFu, x[i], flip);
        if (active) {
            const float2 r = rotate(upper ? make_float2(y, x[i]) : make_float2(x[i], y), freq[(first + i) & 31], pos);
            x[i] = upper ? r.y : r.x;
        }
    }
}
__device__ __forceinline__ float warp_sum(float v) { return selected::detail::warp_sum(v); }
__device__ __forceinline__ float warp_max(float v) { return selected::detail::warp_max(v); }

// Exponent field of the power of two that brings the largest value into [232, 464), as in store_fp8() of kv_fp8_sm120.cuh; 1 for a row of zeros.
__device__ __forceinline__ u32 scale_field(float amax) {
    const u32 b = __float_as_uint(amax);
    if (b == 0u) return 127u;
    const u32 e = (b + 0x00180000u) >> 23;
    return e > 9u ? e - 8u : 1u;
}

struct StepArgs {
    Input in;
    Layer layer;
    const std::int32_t* pos;
    uint4* query;
    void* index_query;
    int iq_stride, ik_stride;
};

// Block kv < KV: the attention query of (token, KV head). Warp w: row w of 8 (and w + 8 of 16).
template <class Model>
__device__ __forceinline__ void query_block(const StepArgs& a, int m, int kv, int warp, int lane, int pos) {
    using G = typename Model::Shape;
    constexpr int QN = (G::STEPS + 7) / 8, N = G::K / 4;  // values per lane, row and step
    const int t = lane & 3;
    uint4* dst = a.query + (m * G::KV + kv) * (selected::kQueryBlock<G> / 16);
    float x[2][QN][N] = {};
#pragma unroll
    for (int i = 0; i < G::QR; ++i) {
        const float* src = a.in.q + static_cast<std::size_t>(m) * a.in.q_stride + (kv * G::RH + warp + 8 * i) * Model::Q_STRIDE;
#pragma unroll
        for (int n = 0; n < QN; ++n)
#pragma unroll
            for (int j = 0; j < N; j += 4) {
                const float4 y = *reinterpret_cast<const float4*>(src + selected::detail::value_at<G>((lane >> 2) + 8 * n, t) + j);
                x[i][n][j] = y.x, x[i][n][j + 1] = y.y, x[i][n][j + 2] = y.z, x[i][n][j + 3] = y.w;
            }
    }
    float inv[2] = {1.0f, 1.0f};
#pragma unroll
    for (int i = 0; i < G::QR; ++i) {
        if constexpr (Model::RMS) {
            float sum = 0.0f;
#pragma unroll
            for (int n = 0; n < QN; ++n)
#pragma unroll
                for (int j = 0; j < N; ++j) sum = fmaf(x[i][n][j], x[i][n][j], sum);
            const float f = __frsqrt_rn(warp_sum(sum) * (1.0f / G::QD) + Model::EPS);
#pragma unroll
            for (int n = 0; n < QN; ++n) {
                const float* w = a.layer.q_norm + selected::detail::value_at<G>((lane >> 2) + 8 * n, t);
#pragma unroll
                for (int j = 0; j < N; ++j) x[i][n][j] *= f * w[j];
            }
        }
        if constexpr (Model::ROPE) {
            // Values below 64 are the pieces 0 .. 3 of the row; 32 values further on is quad lane t ^ 2 at the same step for FP8, two steps further on for FP16.
#pragma unroll
            for (int n = 0; n < QN; ++n) rope<N>(x[i][n], selected::detail::value_at<G>((lane >> 2) + 8 * n, t), G::PIECE == 16 ? 2 : 8, a.layer.freq, pos + m);
        }
        float mx = 0.0f;
#pragma unroll
        for (int n = 0; n < QN; ++n)
#pragma unroll
            for (int j = 0; j < N; ++j) mx = fmaxf(mx, fabsf(x[i][n][j]));
        const u32 b = __float_as_uint(warp_max(mx)), e = G::F == Format::FP8 ? (b + 0x00180000u) >> 23 : b >> 23, d = G::F == Format::FP8 ? 8u : 14u;
        const u32 field = min(max(e, 16u), 239u) - d;
        inv[i] = __uint_as_float((254u - field) << 23);
        if (lane == 0) reinterpret_cast<float*>(dst + G::PARTS * G::STEPS * 32)[warp + 8 * i] = __uint_as_float(field << 23);
    }
#pragma unroll
    for (int n = 0; n < QN; ++n) {
        u32 w[2][N / 4][G::PARTS][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < N / 4; ++j) selected::detail::split4<G>(make_float4(x[i][n][4 * j], x[i][n][4 * j + 1], x[i][n][4 * j + 2], x[i][n][4 * j + 3]), inv[i], w[i][j]);
#pragma unroll
        for (int p = 0; p < G::PARTS; ++p) {
            uint4* to = dst + 32 * (p * G::STEPS + (lane >> 2) + 8 * n) + 4 * warp + t;
            if constexpr (G::F == Format::FP8) *to = make_uint4(w[0][0][p][0], w[1][0][p][0], w[0][N / 4 - 1][p][0], w[1][N / 4 - 1][p][0]);
            else *to = make_uint4(w[0][0][p][0], w[1][0][p][0], w[0][0][p][1], w[1][0][p][1]);
        }
    }
    if (G::QR == 1 && lane == 0) reinterpret_cast<float*>(dst + G::PARTS * G::STEPS * 32)[warp + 8] = 1.0f;
    if (warp == 0 && lane < 4) dst[G::PARTS * G::STEPS * 32 + 4 + lane] = make_uint4(0u, 0u, 0u, 0u);  // stands in for rows that nobody may see
}

// One cache row of 256 values. Lane: values 8 * lane .. + 7.
template <class Model>
__device__ __forceinline__ void cache_row(const StepArgs& a, int m, int kv, bool value, int lane, int pos) {
    const float4* src = reinterpret_cast<const float4*>((value ? a.in.v + static_cast<std::size_t>(m) * a.in.stride : a.in.k + static_cast<std::size_t>(m) * a.in.stride) + kv * 256) + 2 * lane;
    const float4 y0 = src[0], y1 = src[1];
    float x[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
    if (Model::RMS && !value) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum = fmaf(x[i], x[i], sum);
        const float f = __frsqrt_rn(warp_sum(sum) * (1.0f / 256.0f) + Model::EPS);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= f * a.layer.k_norm[8 * lane + i];
    }
    if (Model::ROPE && !value) rope<8>(x, 8 * lane, 4, a.layer.freq, pos + m);
    const std::size_t row = static_cast<std::size_t>(kv) * a.layer.cap + pos + m;
    void* base = value ? a.layer.v : a.layer.k;
    if constexpr (Model::F == Format::FP8) {
        float mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(x[i]));
        const u32 field = scale_field(warp_max(mx));
        const float inv = __uint_as_float((254u - field) << 23);
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] *= inv;
        reinterpret_cast<uint2*>(static_cast<std::uint8_t*>(base) + row * 256)[lane] = make_uint2(search::detail::to_fp8x4(x), search::detail::to_fp8x4(x + 4));
        if (lane == 0) (value ? a.layer.vs : a.layer.ks)[row] = __uint_as_float(field << 23);
    } else {
        reinterpret_cast<uint4*>(static_cast<__half*>(base) + row * 256)[lane] =
            make_uint4(selected::detail::halves(x[0], x[1]), selected::detail::halves(x[2], x[3]), selected::detail::halves(x[4], x[5]), selected::detail::halves(x[6], x[7]));
    }
}

// Index key: 128 values, 4 per lane. x: raw values; afterwards the values as they are stored. store: writes them into entry `entry`. Returns the scale.
template <class Model>
__device__ __forceinline__ float index_key(const StepArgs& a, float (&x)[4], int entry, int first_pos, bool store, int lane) {
    if constexpr (Model::RMS) {
        const float f = __frsqrt_rn(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.0f / 128.0f) + Model::EPS);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= f * a.layer.ik_norm[4 * lane + i];
    } else {  // LayerNorm
        const float mean = warp_sum(x[0] + x[1] + x[2] + x[3]) * (1.0f / 128.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] -= mean;
        const float f = __frsqrt_rn(warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) * (1.0f / 128.0f) + Model::EPS);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = fmaf(x[i] * f, a.layer.ik_norm[4 * lane + i], a.layer.ik_bias[4 * lane + i]);
    }
    if constexpr (Model::ROPE) rope<4>(x, 4 * lane, 8, a.layer.freq, first_pos);
    [[maybe_unused]] u32 lo, hi;
    float scale = 1.0f;
    if constexpr (Model::KEYS == search::KeyFormat::SPLIT) {
        const float mx = fmaxf(warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])))), 1e-30f), inv = 8150.0f * __frcp_rn(mx);
        int v[4], high[4], low[4], sum = 0;  // at most 8150 = 64 * 127 + 22
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = round_to_int(x[i] * inv);
            high[i] = (v[i] + 32) >> 6;
            low[i] = v[i] - 64 * high[i];
            sum += low[i] * low[i];
        }
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        // The lowest byte of the scale: 2-norm of the low parts in steps of 1.5, rounded up; at most 32 * sqrt(128) / 1.5 + 1 < 256
        const u32 code = static_cast<u32>(round_to_int(sqrtf(static_cast<float>(sum)) * (1.0001f / 1.5f) + 0.5f));
        scale = __uint_as_float((__float_as_uint(mx * (1.0f / 8150.0f)) & ~255u) | code);
        if (store) {
            const std::size_t at = static_cast<std::size_t>(entry) * 32 + lane;
            static_cast<u32*>(a.layer.keys)[at] = search::detail::bytes4(high[0], high[1], high[2], high[3]);
            static_cast<u32*>(a.layer.keys_low)[at] = search::detail::bytes4(low[0], low[1], low[2], low[3]);
            if (lane == 0) a.layer.key_scale[entry] = scale;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = static_cast<float>(v[i]) * scale;
    } else if constexpr (Model::KEYS == search::KeyFormat::FP8) {
        const u32 field = scale_field(warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])))));
        const float inv = __uint_as_float((254u - field) << 23);
        scale = __uint_as_float(field << 23);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= inv;
        const u32 codes = search::detail::to_fp8x4(x);
        lo = search::detail::fp8x2_to_fp16x2(codes);
        hi = search::detail::fp8x2_to_fp16x2(codes >> 16);
        if (store) {
            reinterpret_cast<u32*>(static_cast<std::uint8_t*>(a.layer.keys) + static_cast<std::size_t>(entry) * 128)[lane] = codes;
            if (lane == 0) a.layer.key_scale[entry] = scale;
        }
    } else {
        lo = selected::detail::halves(x[0], x[1]);
        hi = selected::detail::halves(x[2], x[3]);
        if (store) reinterpret_cast<uint2*>(static_cast<__half*>(a.layer.keys) + static_cast<std::size_t>(entry) * 128)[lane] = make_uint2(lo, hi);
    }
    if constexpr (Model::KEYS != search::KeyFormat::SPLIT) {
        x[0] = search::detail::half_bits(lo) * scale;
        x[1] = search::detail::half_bits(lo >> 16) * scale;
        x[2] = search::detail::half_bits(hi) * scale;
        x[3] = search::detail::half_bits(hi >> 16) * scale;
    }
    return scale;
}
// Index query of one token: norm, rotary embedding, FP16, then the parts for the tensor cores. V values per lane, so 128 / V warps for 4 heads: a single warp
// with 16 values per lane would take 4 us for it. Several blocks compute the same query, and all of them must get the same `size`, which sets the unit of the
// scores: every operation behind it is rounded one by one, so no compiler can contract it here and not there.
struct IndexQuery {
    uint4* a;       // [STEPS][32] operands
    float* w;       // weight * unit of the parts
    __half* q;      // [4][128], or nullptr
    float* exact;   // weights, or nullptr
};
struct QuerySums {  // per head: |weight| * 2-norm, the same of what the parts leave out, 2-norm
    float size[4], rest[4], head[4], unit[4];
};
struct QuerySize {
    float size, rest, head;
};
__device__ __forceinline__ QuerySize total(const QuerySums& s) {
    return {__fmul_rn(__fadd_rn(__fadd_rn(s.size[0], s.size[1]), __fadd_rn(s.size[2], s.size[3])), 1.0001f), ((s.rest[0] + s.rest[1]) + (s.rest[2] + s.rest[3])) * 1.0001f,
            fmaxf(fmaxf(s.head[0], s.head[1]), fmaxf(s.head[2], s.head[3])) * 1.0001f};
}
template <class Model, int V>
__device__ __forceinline__ void index_query(const StepArgs& a, const IndexQuery& o, __half* q2, QuerySums& sums, int m, int warp, int lane, int pos) {
    using Q = search::Query<Model::KEYS, 4>;
    constexpr int LANES = 128 / V;  // per head
    const int h = warp * (32 / LANES) + lane / LANES, at = lane % LANES, first = V * at;
    const float4* src = reinterpret_cast<const float4*>(a.in.iq + static_cast<std::size_t>(m) * a.iq_stride + h * 128 + first);
    float v[V];
#pragma unroll
    for (int i = 0; i < V / 4; ++i) {
        const float4 y = src[i];
        v[4 * i] = y.x, v[4 * i + 1] = y.y, v[4 * i + 2] = y.z, v[4 * i + 3] = y.w;
    }
    const float w = a.in.iw != nullptr ? a.in.iw[m * a.in.iw_stride + h] : 1.0f;
    const auto squares = [&]() {
        float y[V / 4];  // four values at a time, so that the order does not depend on V
#pragma unroll
        for (int i = 0; i < V; ++i) y[i >> 2] = (i & 3) == 0 ? __fmul_rn(v[i], v[i]) : __fmaf_rn(v[i], v[i], y[i >> 2]);
#pragma unroll
        for (int d = 1; d < V / 4; d <<= 1)
#pragma unroll
            for (int i = 0; i < V / 4; i += 2 * d) y[i] = __fadd_rn(y[i], y[i + d]);
        float x = y[0];
#pragma unroll
        for (int d = 1; d < LANES; d <<= 1) x = __fadd_rn(x, __shfl_xor_sync(0xFFFFFFFFu, x, d));
        return x;
    };
    if constexpr (Model::RMS) {
        const float f = __frsqrt_rn(__fmaf_rn(squares(), 1.0f / 128.0f, Model::EPS));
#pragma unroll
        for (int i = 0; i < V; ++i) v[i] = __fmul_rn(v[i], __fmul_rn(f, a.layer.iq_norm[first + i]));
    }
    if constexpr (Model::ROPE) rope<V>(v, first, 32 / V, a.layer.freq, pos + m);
    float mx = 0.0f;
    if constexpr (Model::KEYS == search::KeyFormat::SPLIT) {
        // Integers up to 32639 = 256 * 127 + 127: more would not fit into two signed bytes
#pragma unroll
        for (int i = 0; i < V; ++i) mx = fmaxf(mx, fabsf(v[i]));
#pragma unroll
        for (int d = 1; d < LANES; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
        mx = fmaxf(mx, 1e-30f);
        const float inv = __fmul_rn(32639.0f, __frcp_rn(mx)), unit = __fmul_rn(mx, 1.0f / 32639.0f);
#pragma unroll
        for (int i = 0; i < V; i += 4) {
            int hi[4], lo[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int z = round_to_int(__fmul_rn(v[i + j], inv));
                lo[j] = ((z + 128) & 255) - 128;
                hi[j] = (z - lo[j]) >> 8;
                v[i + j] = static_cast<float>(z);
            }
            const u32 word[2] = {search::detail::bytes4(hi[0], hi[1], hi[2], hi[3]), search::detail::bytes4(lo[0], lo[1], lo[2], lo[3])};
            const int n = first + i, piece = n >> 4;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (o.q != nullptr) reinterpret_cast<u32*>(o.q + 128 * h)[32 * p + n / 4] = word[p];
                if (q2 != nullptr) reinterpret_cast<u32*>(q2 + 128 * h)[32 * p + n / 4] = word[p];
                reinterpret_cast<u32*>(o.a + 32 * (2 * (piece >> 2) + (n >> 3 & 1)) + 4 * h + (piece & 3))[p + 2 * (n >> 2 & 1)] = word[p];
            }
            o.a[32 * (2 * (piece >> 2) + (n >> 3 & 1)) + 4 * h + (piece & 3) + 16] = make_uint4(0u, 0u, 0u, 0u);  // rows that no head uses
        }
        const float size = __fmul_rn(__fsqrt_rn(squares()), unit);
        if (at == 0) {
            o.w[h] = __fmul_rn(w, unit);
            if (o.exact != nullptr) o.exact[h] = __fmul_rn(w, unit);
            sums.size[h] = __fmul_rn(fabsf(w), size);
            sums.rest[h] = 0.0f;
            sums.head[h] = size;
            sums.unit[h] = unit;
        }
    } else {
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const __half z = __float2half(v[i]);
        if (o.q != nullptr) o.q[128 * h + first + i] = z;
        if (q2 != nullptr) q2[128 * h + first + i] = z;
        v[i] = __half2float(z);
        mx = fmaxf(mx, fabsf(v[i]));
    }
    const float size = __fsqrt_rn(squares());
    float unit = 1.0f, rest = 0.0f;
    if constexpr (Model::KEYS == search::KeyFormat::FP8) {
#pragma unroll
        for (int d = 1; d < LANES; d <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, d));
        const u32 field = max((__float_as_uint(mx) + 0x00180000u) >> 23, 40u) - 8u;
        const float inv = __uint_as_float((254u - field) << 23);
        unit = __uint_as_float(field << 23);
#pragma unroll
        for (int i = 0; i < V; ++i) v[i] = __fmul_rn(v[i], inv);
#pragma unroll
        for (int p = 0; p < Q::PARTS; ++p) {
            const int row = h + 4 * (p >> 1) + 8 * (p & 1);
            float f[V];
#pragma unroll
            for (int i = 0; i < V; ++i) {
                f[i] = search::detail::round_fp8(v[i]);
                v[i] = (v[i] - f[i]) * 16.0f;
            }
#pragma unroll
            for (int i = 0; i < V; i += 4) {  // word (value / 4) % 2 of step 2 (piece / 4) + (value / 8) % 2, quad lane piece % 4; a piece has 16 values
                const int n = first + i, piece = n >> 4;
                reinterpret_cast<u32*>(o.a + 32 * (2 * (piece >> 2) + (n >> 3 & 1)) + 4 * (row & 7) + (piece & 3))[(row >> 3) + 2 * (n >> 2 & 1)] = search::detail::to_fp8x4(f + i);
            }
        }
        rest = __fsqrt_rn(squares()) * (unit * 0x1p-16f);
    } else {
#pragma unroll
        for (int i = 0; i < V; i += 4) {  // steps of 4 values per quad lane, pieces of 8 values; rows that no head uses are zero
            const int n = first + i, piece = n >> 3;
            uint4* to = o.a + 32 * (2 * (piece >> 2) + (n >> 2 & 1)) + 4 * h + (piece & 3);
            to[0] = make_uint4(selected::detail::halves(v[i], v[i + 1]), 0u, selected::detail::halves(v[i + 2], v[i + 3]), 0u);
            to[16] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (at == 0) {
        o.w[h] = w * unit;
        if (o.exact != nullptr) o.exact[h] = w;
        sums.size[h] = __fmul_rn(fabsf(w), size);
        sums.rest[h] = fabsf(w) * rest;
        sums.head[h] = size;
    }
    }
}
// ============================================================================
// Side blocks: everything of a step that is not the scan
// ============================================================================
template <class Model, int M>
struct SideSmem {
    __half q[4][128];
    float w[4];
    QuerySums sums;
};
// side < KV * M: attention query of (token, KV head). Then one block per token: warps 0 .. 3 cache rows, 4 .. 7 index query, from 8 on the new
// index keys; the last of them also keeps the raw key. Every block computes the new keys that its token can see; one of them stores each. search != nullptr: also their scores.
template <class Model, int M>
__device__ __forceinline__ void side_block(const StepArgs& a, SideSmem<Model, M>& sm, const search::detail::Args* search, int side, int pos) {
    constexpr int KV = Model::KV, NEW = Model::GROUPS ? 2 : M;
    static_assert(NEW <= 8, "at most 8 new keys");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (side < KV * M) {
        if (warp < 8) query_block<Model>(a, side / KV, side % KV, warp, lane, pos);
        return;
    }
    const int m = side - KV * M, j = warp - 8;
    float x[4] = {0.0f, 0.0f, 0.0f, 0.0f}, unit = 1.0f;
    if (warp < 4) {
        if ((warp & 1) < KV) cache_row<Model>(a, m, warp & 1, warp >= 2, lane, pos);
    } else if (warp < 8) {
        auto& o = static_cast<search::Query<Model::KEYS, 4>*>(a.index_query)[m];
        index_query<Model, 4>(a, {&o.a[0][0][0], o.w, &o.q[0][0], o.exact}, &sm.q[0][0], sm.sums, m, warp - 4, lane, pos);
        if (lane == 0) sm.w[warp - 4] = a.in.iw != nullptr ? a.in.iw[m * a.in.iw_stride + warp - 4] : 1.0f;
    } else if (j >= 0 && j < NEW) {
        if constexpr (Model::GROUPS) {  // groups that become complete in this step, at most two
            const int n = (pos >> 2) + j;
            const bool on = 4 * n + 3 < pos + M;
            float4 y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = 4 * n + i;
                const float* src = p < pos ? a.layer.raw + (p & 15) * 128 : a.in.ik + static_cast<std::size_t>(on ? p - pos : 0) * a.ik_stride;
                y[i] = reinterpret_cast<const float4*>(src)[lane];
            }
            x[0] = 0.25f * ((y[0].x + y[1].x) + (y[2].x + y[3].x)), x[1] = 0.25f * ((y[0].y + y[1].y) + (y[2].y + y[3].y));
            x[2] = 0.25f * ((y[0].z + y[1].z) + (y[2].z + y[3].z)), x[3] = 0.25f * ((y[0].w + y[1].w) + (y[2].w + y[3].w));
            unit = index_key<Model>(a, x, n, 4 * n, on && m == 0, lane);
            if (j == NEW - 1)  // the raw key of this token, for steps to come
                reinterpret_cast<float4*>(a.layer.raw + ((pos + m) & 15) * 128)[lane] = reinterpret_cast<const float4*>(a.in.ik + static_cast<std::size_t>(m) * a.ik_stride)[lane];
        } else {
            const float4 y = reinterpret_cast<const float4*>(a.in.ik + static_cast<std::size_t>(j) * a.ik_stride)[lane];
            x[0] = y.x, x[1] = y.y, x[2] = y.z, x[3] = y.w;
            unit = index_key<Model>(a, x, pos + j, pos + j, j == m, lane);
        }
    }
    __syncthreads();
    const QuerySize size = total(sm.sums);
    if (threadIdx.x == 0) {
        auto& o = static_cast<search::Query<Model::KEYS, 4>*>(a.index_query)[m];
        o.size = size.size, o.rest = size.rest, o.head = size.head, o.pad = 0.0f;
    }
    if (search == nullptr || j < 0 || j >= NEW) return;
    // Score of new entry j for token m, in the same unit as the scan
    const search::detail::Args& s = *search;
    const int entry = (pos >> s.shift) + j;
    if (entry >= min(search::detail::visible(s, pos + m), s.st.max_entries)) return;
    float score = 0.0f, top = -INFINITY, any = warp_max(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const __half* q = sm.q[h] + 4 * lane;
        float d = 0.0f, weight = sm.w[h];
        if constexpr (Model::KEYS == search::KeyFormat::SPLIT) {
            const signed char* b = reinterpret_cast<const signed char*>(sm.q[h]) + 4 * lane;
#pragma unroll
            for (int i = 0; i < 4; ++i) d += static_cast<float>(256 * b[i] + b[128 + i]) * x[i];
            d = warp_sum(d);
            weight *= sm.sums.unit[h];
        } else {
            d = warp_sum((__half2float(q[0]) * x[0] + __half2float(q[1]) * x[1]) + (__half2float(q[2]) * x[2] + __half2float(q[3]) * x[3]));
        }
        score += weight * (s.relu ? fmaxf(d, 0.0f) : d);
        top = fmaxf(top, d);
    }
    if (lane != 0) return;
    const float norm = s.keys.norm, y = score * search::detail::shrink(fmaxf(__fmul_rn(size.size, norm), 1e-30f)) + 0.0f;
    if constexpr (Model::KEYS == search::KeyFormat::SPLIT) {  // counted with the bounds that the selection will compute from the scale
        const float e = search::detail::low_part(unit) * (size.size * search::detail::shrink(fmaxf(__fmul_rn(size.size, norm), 1e-30f)) * 1.501f) + search::kErrOf<Model::KEYS>;
        s.st.score[static_cast<std::size_t>(m) * s.st.max_entries + entry] = search::detail::mark_first(y);
        atomicAdd(s.st.hist + m * search::kBins + search::detail::bin_of(y - e), 1u);
        atomicAdd(s.st.hist2 + m * search::kBins + search::detail::bin_of(y + e), 1u);
        return;
    }
    const bool zero = y == 0.0f && (any == 0.0f || (s.relu && top <= -4.0f * search::kErr * size.head * norm));
    s.st.score[static_cast<std::size_t>(m) * s.st.max_entries + entry] = zero ? -0.0f : y;
    atomicAdd(s.st.hist + m * search::kBins + (zero ? search::kZero + (entry >> s.zero_shift) : search::detail::bin_of(y)), 1u);
}

// Rows and keys only, without a search: for texts that enter the cache outside a decode step. Grid: x = side block. 16 warps.
template <class Model, int M>
__global__ __maxnreg__(64) void write_kernel(StepArgs a) {
    __shared__ SideSmem<Model, M> sm;
    if (threadIdx.x == blockDim.x - 1) pdl_wait_fence_trigger();
    else pdl_wait();
    side_block<Model, M>(a, sm, nullptr, blockIdx.x, *a.pos);
}

// The first `scan` blocks score the index keys that were complete before this step, the others are side blocks. At least 16 warps.
template <class Model, int M>
struct StepSmem {
    search::detail::ScanShared<Model::KEYS, 4, M> scan;
    QuerySums sums[M];
};
template <class Model, int M>
struct StepSource {
    static constexpr int V = M == 1 ? 4 : 8, kPer = V == 4 ? 4 : 2, kWarps = kPer * M;  // warps per query
    using Shared = search::detail::ScanShared<Model::KEYS, 4, M>;
    StepArgs a;
    QuerySums* sums;
    __device__ __forceinline__ void compute(const search::detail::Args&, Shared& sm, int warp, int lane, int pos) const {
        const int m = warp / kPer;
        index_query<Model, V>(a, {&sm.a[m][0][0][0], sm.w[m], nullptr, nullptr}, nullptr, sums[m], m, warp % kPer, lane, pos);
    }
    __device__ __forceinline__ void load(const search::detail::Args&, Shared&, float*) const {}
    __device__ __forceinline__ void finish(int m, float* size, float* head) const {  // behind a barrier
        const QuerySize r = total(sums[m]);
        *size = r.size, *head = r.head;
    }
};
template <class Model, int M>
__global__ __maxnreg__(64) void scan_step_kernel(StepArgs a, search::detail::Args s, int scan) {
    extern __shared__ __align__(16) char sparse_scan_smem[];
    if (threadIdx.x == blockDim.x - 1) pdl_wait_fence_trigger();
    else pdl_wait();
    const int pos = *a.pos;
    if (static_cast<int>(blockIdx.x) < scan) {
        StepSmem<Model, M>& sm = *reinterpret_cast<StepSmem<Model, M>*>(sparse_scan_smem);
        search::detail::scan_block<Model::KEYS, 4, M>(s, sm.scan, StepSource<Model, M>{a, sm.sums}, pos, blockIdx.x, scan, true);
    } else {
        side_block<Model, M>(a, *reinterpret_cast<SideSmem<Model, M>*>(sparse_scan_smem), &s, blockIdx.x - scan, pos);
    }
}
}  // namespace detail
// ============================================================================
// Memory and launch
// ============================================================================
template <class Model>
inline int list_entries() { return Model::K + (Model::RULE.own == search::Own::kByScore ? 0 : 1); }
template <class Model>
inline int max_entries(int max_tokens) { return (max_tokens >> Model::RULE.shift) + 16; }

// Memory shared by all sparse layers of a model that run one after the other. work_bytes() bytes, 256-byte aligned. reset_work() once, before the first step; the
// rest of the memory may hold anything. A Work for M tokens also serves steps of fewer tokens. Works for different M (or max_tokens) may share one memory of the
// largest work_bytes(), reset once, if their steps run one after the other: what outlives a step lies at the start and has the same layout for all of them.
// Work::attention and Work::search may be changed after make_work(): there is room for every valid setting, and launch_step() refuses the others.
template <class Model, int M>
inline std::size_t work_layout(Work* w, void* memory, int max_tokens, const Card& card) {
    using G = typename Model::Shape;
    std::size_t at = 0;
    char* base = static_cast<char*>(memory);
    const auto take = [&](std::size_t bytes) {
        char* p = base + at;
        at += (bytes + 255) / 256 * 256;
        return p;
    };
    w->attention = selected::default_config<G>(card, M, list_entries<Model>());
    w->attention.q_ready = true;
    w->search = search::default_config(card, Model::H, M, max_entries<Model>(max_tokens), Model::KEYS == search::KeyFormat::FP16 ? 8 : 16);
    w->stride = (Model::K + 4) / 4 * 4;
    w->state = search::make_state(take(search::state_bytes(M, max_entries<Model>(max_tokens))), M, max_entries<Model>(max_tokens));  // first, see above
    w->query = take(selected::query_bytes<G>(M));
    w->index_query = take(search::prepared_bytes<Model::KEYS, 4>(M));
    w->list = reinterpret_cast<u32*>(take(static_cast<std::size_t>(M) * w->stride * 4));
    selected::Config most = w->attention;
    most.rows = 32;  // the smallest blocks need the most room, whatever the default is
    w->ws.parts = selected::workspace_parts<G>(M, list_entries<Model>(), most);
    w->ws.ml = reinterpret_cast<float2*>(take(w->ws.parts * sizeof(float2)));
    w->ws.o = reinterpret_cast<float*>(take(selected::workspace_floats<G>(M, list_entries<Model>(), most) * sizeof(float)));
    return at;
}
inline cudaError_t reset_work(const Work& w, cudaStream_t stream) { return search::reset_state(w.state, stream); }
template <class Model, int M>
inline std::size_t work_bytes(int max_tokens, const Card& card) {
    Work w{};
    return work_layout<Model, M>(&w, nullptr, max_tokens, card);
}
template <class Model, int M>
inline Work make_work(void* memory, int max_tokens, const Card& card) {
    Work w{};
    work_layout<Model, M>(&w, memory, max_tokens, card);
    return w;
}

// The arguments of the step kernel, with every stride filled in.
template <class Model>
inline detail::StepArgs step_args(const Layer& layer, const Input& in, const std::int32_t* pos, const Work& w) {
    detail::StepArgs a{in, layer, pos, static_cast<uint4*>(w.query), w.index_query, in.iq_stride != 0 ? in.iq_stride : in.stride != 0 ? in.stride : 512, in.stride != 0 ? in.stride : 128};
    if (in.stride == 0) a.in.stride = Model::KV * 256;
    if (in.q_stride == 0) a.in.q_stride = 16 * Model::Q_STRIDE;
    if (in.iw_stride == 0) a.in.iw_stride = 4;
    return a;
}
// Only the cache rows and index keys of M tokens, one launch.
template <class Model, int M>
inline cudaError_t launch_write(const Layer& layer, const Input& in, const std::int32_t* pos, const Work& w, cudaStream_t stream, bool pdl = true) {
    return sm120_v3::launch(detail::write_kernel<Model, M>, dim3((Model::KV + 1) * M), dim3(512), 0, stream, pdl, step_args<Model>(layer, in, pos, w));
}
template <class Model, int M>
inline cudaError_t launch_step(const Layer& layer, const Input& in, const std::int32_t* pos, const Work& w, const Result& out, cudaStream_t stream, bool pdl = true) {
    static_assert(M >= 1 && M <= 8, "1 ... 8 tokens");
    using G = typename Model::Shape;
    if (in.stride % 4 != 0 || in.q_stride % 4 != 0 || in.iq_stride % 4 != 0) return cudaErrorInvalidValue;
    const detail::StepArgs a = step_args<Model>(layer, in, pos, w);
    search::Rows rows;
    if (w.fetch_rows) {
        rows.base[0] = layer.k, rows.base[1] = layer.v;
        rows.scale[0] = layer.ks, rows.scale[1] = layer.vs;
        rows.cap = layer.cap, rows.planes = Model::KV, rows.bytes = 256 * G::BYTES, rows.most = w.most_requests;
    }
    const search::detail::Args s = search::make_args({layer.keys, layer.key_scale, layer.key_norm, layer.keys_low}, w.index_query, pos, Model::RULE, Model::K, true, w.state, w.list, w.stride, rows, w.search.fixed_order);
    if (M > w.state.queries) return cudaErrorInvalidValue;  // the Work is made for fewer tokens
    // Settings that would write behind the memory. Checked here, before the first launch: a step must not stop half way.
    if (!selected::fits<G>(w.attention, M, list_entries<Model>(), w.ws)) return cudaErrorInvalidValue;
    if (w.search.select_ctas < 1 || w.search.select_ctas > search::kMaxBlocks || w.search.scan_ctas < 1 || w.state.max_entries / w.search.scan_ctas >= 60000) return cudaErrorInvalidValue;
    if (w.search.scan_warps < 16 || w.search.scan_warps > 32 || !(layer.key_norm > 0.0f)) return cudaErrorInvalidValue;
    if (Model::KEYS == search::KeyFormat::SPLIT && (layer.keys_low == nullptr || layer.key_scale == nullptr)) return cudaErrorInvalidValue;
    constexpr std::size_t scan = sizeof(detail::StepSmem<Model, M>), side = sizeof(detail::SideSmem<Model, M>), smem = scan > side ? scan : side;
    cudaError_t e = sm120_v3::launch(detail::scan_step_kernel<Model, M>, dim3(w.search.scan_ctas + (Model::KV + 1) * M), dim3(32 * w.search.scan_warps), smem, stream, pdl, a, s, w.search.scan_ctas);
    if (e != cudaSuccess) return e;
    e = search::launch_select<Model::KEYS, 4>(s, w.search, M, stream);
    if (e != cudaSuccess) return e;
    selected::Output o{out.f};
    o.q8 = out.q8;
    o.q16 = out.q16;
    o.meta = out.meta;
    if (Model::GATE) o.gate = in.q + 256, o.gate_stride = Model::Q_STRIDE, o.gate_token = a.in.q_stride;
    return selected::launch<G>({layer.k, layer.v, layer.ks, layer.vs, static_cast<std::size_t>(layer.cap), 0}, {w.list, w.stride, list_entries<Model>(), pos}, M, w.query, Model::SCALE, w.attention, w.ws, o, stream);
}

template <class Model, int M>
inline cudaError_t launch_step(const Layer& layer, const Input& in, const std::int32_t* pos, const Work& w, float* out, cudaStream_t stream, bool pdl = true) {
    return launch_step<Model, M>(layer, in, pos, w, Result{out}, stream, pdl);
}

}  // namespace strata::cuda::sm120_v3::sparse
