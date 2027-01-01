#pragma once
// hy41_sparse_sm120.cuh — the sparse attention layers of Hy4.1-Flash (0, 1, 5, 9, ..., 41; 32 heads), for 1 ... 8 tokens of one sequence, on sm_120a.
//
//   launch_sparse_head()   products of attn_q_a, attn_kv_a_mqa and indexer.attn_k -> input of attn_q_b, cache rows, index keys                       1 launch
//   launch_sparse<M>()     products of attn_q_b, indexer.attn_q_b, indexer.proj and attn_gate, and the caches -> rows for attn_output               5 launches, 6 with a merge launch:
//        key_kernel (with the index query beside it), scan and selection (limited_search_sm120.cuh), partial_kernel, [merge_kernel], value_kernel
//   launch_group_keys()    index keys of a whole text from its token keys
//
// WHAT A TOKEN SEES (FACTS_hy41.md, section 5). The token at position p: the 511 best groups of 4 tokens among the complete groups 0 .. p / 4 - 1, and the tokens of its
//   own group up to and including itself. Selection is exact for the stored keys: higher score first, the lower group on equal scores.
//   score_g = sum over 16 heads of w_h * max(0, Q_h . K_g). The constant factor 1 / (4 sqrt(128)) of the weights changes no order and is left out.
// GROUP KEY.  K_g = norm(sum_i softmax_i(gate * t_i + ape_i) * (value * t_i)), per channel, over the four token keys t_i; values 64 .. 127 rotated at position 4 g.
// CACHES. Rows: as in window layers (RowFormat), row = position. Token keys: FP32 [16][128] after their norm, by position & 15. Group keys: see store_key(),
//   [groups][128], by position / 4; only keys of complete groups are read. Everything that has not been written may hold anything, also NaN. A step that runs again at the same or at an earlier position
//   overwrites its rows and keys, so rejected drafts need no clean-up.
// PDL. Every launch waits before it reads anything that the chain writes, with one exception: partial_kernel reads the prepared queries before its wait. They were written
//   three launches earlier, and the scan and the selection in between wait before they trigger.
// SHARING. SparseWork::state must stay as it is from call to call (reset_sparse_work() once). Make one SparseWork for the largest M and use it for every M: a second one laid
//   out for another M over the same memory would destroy the state. Everything else in it is written before it is read in every call.

#include "hy41_attention_sm120.cuh"
#include "limited_search_sm120.cuh"

namespace strata::cuda::sm120_v3::hy41 {

constexpr int kKeyDim = 128, kIndexHeads = 16, kPicked = 511, kListed = kPicked + 1, kRecent = 16;
constexpr search::Rule kRule{2, search::Own::kAlways};

// Device pointers, all aligned to 16 bytes.
struct Index {
    const float* token_norm;    // [128], indexer.k_norm
    const std::uint8_t* gate;   // BF16 [128][128], indexer_compressor_gate
    const std::uint8_t* value;  // BF16 [128][128], indexer_compressor_value
    const float* ape;           // [4][128]
    const float* group_norm;    // [128], indexer_compressor_norm
    float* recent;              // [16][128]: token keys
    void* keys;                 // FP16 [Layer::cap / 4][128]
    float bound;                // search::norm_bound(host copy of group_norm)
};
struct SparseWork {
    Work attention;
    void* index_query;
    u32* list;  // [M][512]: picked groups, then the own one
    search::State state;
    int max_M;
};
struct SparseConfig {
    Config attention;  // rows has to be 32 or 64, early_trigger false
    search::Config search;
    int fetch = 2048;  // the selection asks the L2 cache early for the rows of its picked groups: up to this many requests of 128 bytes per block (40 per group, 36 with
                       // the short rows). A block that would need more sends none, see search::Rows::most. 0: no early rows
};

namespace detail {

constexpr search::KeyFormat kKeys = search::KeyFormat::FP16;
// The only place that knows how a group key is stored. Lane: values 4 * lane .. + 3.
__device__ __forceinline__ void store_key(void* keys, int group, int lane, float4 v) {
    reinterpret_cast<uint2*>(static_cast<__half*>(keys) + static_cast<std::size_t>(group) * kKeyDim)[lane] = make_uint2(halves(v.x, v.y), halves(v.z, v.w));
}
// rms(v) = 1 norm of 128 values, 4 per lane, one warp.
__device__ __forceinline__ float4 norm128(float4 v, const float* weight, int lane) {
    const float f = __frsqrt_rn(warp_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w)) * (1.0f / kKeyDim) + 1e-5f);
    const float4 w = reinterpret_cast<const float4*>(weight)[lane];
    return make_float4(v.x * f * w.x, v.y * f * w.y, v.z * f * w.z, v.w * f * w.w);
}

// ============================================================================
// Token keys to group keys. One block of 16 warps per group
// ============================================================================
struct GroupArgs {
    Index ix;
    const u64* freq;
    const float* tokens;  // token keys, [position & mask][128]
    int mask;
};
struct GroupSmem {
    float4 t[4][32];
    float part[2][2][4][4][32];  // [gate, value][half of the columns][32 rows][token][row]
};
// Weights are constant: they are on their way before the wait. fresh: raw products of the tokens from position pos on (nullptr: none).
__device__ __forceinline__ void load_matrices(Tile& x, const Index& ix, int warp, int lane) {
    load_tile(x, warp < 8 ? ix.gate : ix.value, 32u * ((warp >> 1) & 3) * (2u * kKeyDim) + 128u * (warp & 1), 2 * kKeyDim, lane);
}
__device__ __forceinline__ void group_block(const GroupArgs& a, GroupSmem& sm, const Tile& x, const float* fresh, int pos, int group, int warp, int lane) {
    if (warp < 4) {
        const int p = 4 * group + warp;
        const bool old = fresh == nullptr || p < pos;
        const float4 v = __ldcg(reinterpret_cast<const float4*>(old ? a.tokens + static_cast<std::size_t>(p & a.mask) * kKeyDim : fresh + static_cast<std::size_t>(p - pos) * kKeyDim) + lane);
        const float4 n = norm128(v, a.ix.token_norm, lane);
        sm.t[warp][lane] = old ? v : n;
    }
    __syncthreads();
    const int half = warp & 1, column = lane >> 2, token = column >> 1;
    u32 b[4][2];
#pragma unroll
    for (int s = 0; s < 4; ++s) split_bf16(sm.t[token][16 * half + word_at(s, lane & 3)], (column & 1) != 0, b[s]);
    multiply(x, b, sm.part[warp >> 3][half][(warp >> 1) & 3], 0, 4, lane);
    __syncthreads();
    if (warp > 0) return;
    const int unit = lane >> 3, at = 4 * (lane & 7);
    const auto product = [&](int matrix, int i) { return plus(*reinterpret_cast<const float4*>(&sm.part[matrix][0][unit][i][at]), *reinterpret_cast<const float4*>(&sm.part[matrix][1][unit][i][at])); };
    float4 s[4];
    float4 top = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY), sum = zero4(), k = zero4();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s[i] = plus(product(0, i), reinterpret_cast<const float4*>(a.ix.ape + i * kKeyDim)[lane]);
        top = make_float4(fmaxf(top.x, s[i].x), fmaxf(top.y, s[i].y), fmaxf(top.z, s[i].z), fmaxf(top.w, s[i].w));
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 e = make_float4(ex2((s[i].x - top.x) * 1.44269504f), ex2((s[i].y - top.y) * 1.44269504f), ex2((s[i].z - top.z) * 1.44269504f), ex2((s[i].w - top.w) * 1.44269504f));
        const float4 v = product(1, i);
        sum = plus(sum, e);
        k = make_float4(fmaf(e.x, v.x, k.x), fmaf(e.y, v.y, k.y), fmaf(e.z, v.z, k.z), fmaf(e.w, v.w, k.w));
    }
    k = norm128(make_float4(k.x * rcp(sum.x), k.y * rcp(sum.y), k.z * rcp(sum.z), k.w * rcp(sum.w)), a.ix.group_norm, lane);
    if (lane >= 16) k = rotate4(k, a.freq, lane - 16, 4 * group);
    store_key(a.ix.keys, group, lane, k);
}
template <int THREADS>
__global__ __maxnreg__(64) void group_kernel(GroupArgs a, int first) {
    __shared__ GroupSmem sm;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    Tile x;
    load_matrices(x, a.ix, warp, lane);
    pdl_wait_fence_trigger();
    group_block(a, sm, x, nullptr, 0, first + blockIdx.x, warp, lane);
}

// ============================================================================
// Head of a sparse layer.  Grid: M blocks for the tokens, then one for every group that can become complete in this step
// ============================================================================
struct SparseHeadArgs {
    Layer layer;
    GroupArgs group;
    const float *qa, *kv, *ik;  // [M][1024], [M][576], [M][128]
    const std::int32_t* pos;
    float* rq;
    int M;
    bool early;
};
template <RowFormat F>
__global__ __maxnreg__(64) void sparse_head_kernel(SparseHeadArgs a) {
    constexpr int THREADS = 512;
    __shared__ GroupSmem sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, m = blockIdx.x;
    const bool token = m < a.M;
    Tile x;
    if (!token) load_matrices(x, a.group.ix, warp, lane);
    if (a.early) pdl_trigger();
    pdl_wait();
    if (!a.early && warp == THREADS / 32 - 1) {
        __threadfence();
        pdl_trigger();
    }
    const int pos = __ldcg(a.pos);
    if (!token) {
        const int group = (pos >> 2) + m - a.M;  // complete behind this step?
        if (4 * group + 3 < min(pos + a.M, a.layer.cap)) group_block(a.group, sm, x, a.ik, pos, group, warp, lane);
        return;
    }
    // Warps 0 .. 7: input of q_b, 8 .. 11: c, 12: k, 13: token key
    float* squares = reinterpret_cast<float*>(sm.t);
    const int p = pos + m;
    if (warp == 13) {
        const float4 v = norm128(__ldcg(reinterpret_cast<const float4*>(a.ik + static_cast<std::size_t>(m) * kKeyDim) + lane), a.group.ix.token_norm, lane);
        reinterpret_cast<float4*>(a.group.ix.recent + (p & (kRecent - 1)) * kKeyDim)[lane] = v;
    }
    const bool query = warp < 8, row = tid >= 256 && tid < 256 + kRowDim / 4, normed = query || (row && warp < 12);
    const float4* src = query ? reinterpret_cast<const float4*>(a.qa + static_cast<std::size_t>(m) * 1024) + tid : reinterpret_cast<const float4*>(a.kv + static_cast<std::size_t>(m) * kRowDim) + (tid - 256);
    float4 v = query || row ? __ldcg(src) : zero4();
    const float s = warp_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    if (lane == 0) squares[warp] = s;
    __syncthreads();
    if (!query && !row) return;
    if (normed) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) total += query ? squares[w] + squares[w + 4] : squares[w + 8];
        const float f = __frsqrt_rn(total * (query ? 1.0f / 1024.0f : 1.0f / kLatent) + 1e-5f);
        const float4 w = query ? reinterpret_cast<const float4*>(a.layer.q_norm)[tid] : reinterpret_cast<const float4*>(a.layer.c_norm)[tid - 256];
        v = make_float4(v.x * f * w.x, v.y * f * w.y, v.z * f * w.z, v.w * f * w.w);
    }
    if (query) {
        reinterpret_cast<float4*>(a.rq + static_cast<std::size_t>(m) * 1024)[tid] = v;
        return;
    }
    if (p >= a.layer.cap) return;
    if (normed) Row<F>::store_latent(a.layer.cache, p, tid - 256, v);
    else Row<F>::store_rotary(a.layer.cache, p, tid - 384, rotate4(v, a.layer.freq, tid - 384, p));
}

// ============================================================================
// Index query, beside attn_k_b: rotation, FP16, operands of the scan and what the selection wants to know
// ============================================================================
struct IndexSide {
    static constexpr int kRows = 1;
    using Query = search::Query<kKeys, kIndexHeads>;
    const float *iq, *iw;  // [M][16][128], [M][16]
    Query* prepared;
    struct Smem {
        float size[kIndexHeads], weight[kIndexHeads];
    };
    template <int WARPS>
    __device__ __forceinline__ void run(Smem& sm, const u64* freq, int pos, int m) const {
        static_assert(Query::TILES == 1 && Query::PARTS == 1, "FP16 keys, 16 heads");
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        Query& o = prepared[m];
#pragma unroll 1
        for (int h = warp; h < kIndexHeads; h += WARPS) {
            float4 v = __ldcg(reinterpret_cast<const float4*>(iq + (static_cast<std::size_t>(m) * kIndexHeads + h) * kKeyDim) + lane);
            if (lane >= 16) v = rotate4(v, freq, lane - 16, pos + m);
            const u32 a = halves(v.x, v.y), b = halves(v.z, v.w);
            reinterpret_cast<uint2*>(o.q[h])[lane] = make_uint2(a, b);
            // Word `lane` of the row: step 2 (lane / 8) + lane % 2 of quad lane (lane / 2) % 4
            u32* to = reinterpret_cast<u32*>(&o.a[0][2 * (lane >> 3) + (lane & 1)][4 * (h & 7) + ((lane >> 1) & 3)]) + (h >> 3);
            to[0] = a;
            to[2] = b;
            const float x = __half2float(__float2half(v.x)), y = __half2float(__float2half(v.y)), z = __half2float(__float2half(v.z)), w = __half2float(__float2half(v.w));
            const float size = sqrtf(warp_sum((x * x + y * y) + (z * z + w * w)));
            if (lane == 0) {
                const float f = __ldcg(iw + static_cast<std::size_t>(m) * kIndexHeads + h);
                sm.size[h] = size;
                sm.weight[h] = f;
                o.w[h] = f;
                o.exact[h] = f;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0.0f, most = 0.0f;
            for (int h = 0; h < kIndexHeads; ++h) {
                total += fabsf(sm.weight[h]) * sm.size[h];
                most = fmaxf(most, sm.size[h]);
            }
            o.size = total * 1.0001f;
            o.rest = 0.0f;
            o.head = most * 1.0001f;
            o.pad = 0.0f;
        }
        __syncthreads();
    }
};

}  // namespace detail

// ============================================================================
// Memory
// ============================================================================
// Searched on an RTX 5090 and an RTX 5070 at 131072 and 32768 tokens, one parameter after the other, for M = 1, 2, 3, 4 (M = 8 at 131072 only).
inline SparseConfig default_sparse_config(const Card& card, int M, int max_tokens) {
    const bool big = card.sm_count >= 140;
    SparseConfig c;
    const bool fat = M <= 2;  // blocks of 64 rows: 32 parts per head fit into the last kernel, which saves the merge launch (up to 114 registers). With 32 rows no kernel needs more than 64
    c.attention.rows = fat ? 64 : 32;
    c.attention.merge_launch = !fat;
    c.attention.key_units = big ? 8 : 4;
    c.attention.value_units = big || fat ? 4 : 2;
    c.attention.pace = M == 2 || (!big && M > 2) ? 300 : 0;  // the selection runs beside the early loads of the last kernel
    c.search = search::default_config(card, kIndexHeads, M, (max_tokens >> 2) + 16);
    c.search.scan_warps = big ? (M > 2 && max_tokens > 65536 ? 32 : 16) : M > 1 ? 32 : 24;
    if (M > 1 && c.search.select_ctas < 16) c.search.select_ctas = 16;  // short texts have fewer batches than that
    return c;
}
// For up to M tokens per step and max_tokens positions. sparse_work_bytes() bytes, 256-byte aligned; reset_sparse_work() once before the first step.
// w == nullptr: only counts the bytes, no pointer is formed.
inline std::size_t sparse_work_layout(SparseWork* w, void* memory, int M, int max_tokens) {
    const std::size_t parts = static_cast<std::size_t>(M) * 32 * (4 * kListed / 16);  // enough for blocks of 16 rows
    const int entries = (max_tokens >> 2) + 16;
    const std::size_t bytes[7] = {query_words(M, 32) * sizeof(uint4), parts * kLatent * sizeof(float), parts * sizeof(float2), rhs_words(M, 32) * sizeof(uint2), static_cast<std::size_t>(M) * sizeof(detail::IndexSide::Query),
                                  static_cast<std::size_t>(M) * kListed * sizeof(u32), search::state_bytes(M, entries)};
    std::size_t at[8] = {0};
    for (int i = 0; i < 7; ++i) at[i + 1] = at[i] + (bytes[i] + 255) / 256 * 256;
    if (w != nullptr) {
        char* base = static_cast<char*>(memory);
        w->attention.query = reinterpret_cast<uint4*>(base + at[0]);
        w->attention.o = reinterpret_cast<float*>(base + at[1]);
        w->attention.ml = reinterpret_cast<float2*>(base + at[2]);
        w->attention.rhs = reinterpret_cast<uint2*>(base + at[3]);
        w->index_query = base + at[4];
        w->list = reinterpret_cast<u32*>(base + at[5]);
        w->state = search::make_state(base + at[6], M, entries);
        w->max_M = M;
    }
    return at[7];
}
inline std::size_t sparse_work_bytes(int M, int max_tokens) { return sparse_work_layout(nullptr, nullptr, M, max_tokens); }
inline SparseWork make_sparse_work(void* memory, int M, int max_tokens) {
    SparseWork w{};
    sparse_work_layout(&w, memory, M, max_tokens);
    return w;
}
inline cudaError_t reset_sparse_work(const SparseWork& w, cudaStream_t stream) { return search::reset_state(w.state, stream); }

// ============================================================================
// Launch
// ============================================================================
// ik [M][128]: product of indexer.attn_k. Writes the cache rows and token keys of positions *pos .. *pos + M - 1 and the keys of the groups that become complete.
inline cudaError_t launch_sparse_head(const Layer& layer, const Index& ix, const float* qa, const float* kv, const float* ik, const std::int32_t* pos, float* rq, int M, cudaStream_t stream, bool pdl, bool early_trigger = false) {
    if (M < 1 || M > 8) return cudaErrorInvalidValue;
    const detail::SparseHeadArgs a{layer, {ix, layer.freq, ix.recent, kRecent - 1}, qa, kv, ik, pos, rq, M, early_trigger};
    return sm120_v3::launch(layer.rows == RowFormat::kFineRotary ? detail::sparse_head_kernel<RowFormat::kFineRotary> : detail::sparse_head_kernel<RowFormat::kFP16>, dim3(M + (M + 3) / 4), dim3(512), 0, stream, pdl, a);
}
// Keys of the groups first .. first + groups - 1 from tokens [positions][128], the token keys of a whole text after their norm.
inline cudaError_t launch_group_keys(const Layer& layer, const Index& ix, const float* tokens, int first, int groups, cudaStream_t stream, bool pdl) {
    if (groups < 1) return cudaErrorInvalidValue;
    return sm120_v3::launch(detail::group_kernel<512>, dim3(groups), dim3(512), 0, stream, pdl, detail::GroupArgs{ix, layer.freq, tokens, 0x7FFFFFFF}, first);
}
// q [M][heads][256], iq [M][16][128], iw [M][16], gate [M][heads * 256]: raw products, FP32, flat, 16-byte aligned. Layer::heads: 32, or 16 for one half of the heads on each
// of two cards; k_b, v_b and sink then point to the first head of the half. The index search does not depend on Layer::heads: with the same keys, queries, position, SparseConfig
// and number of SMs both cards get the same list in the same order, whatever the timing.
template <int M>
inline cudaError_t launch_sparse(const Layer& layer, const Index& ix, const float* q, const float* iq, const float* iw, const float* gate, const std::int32_t* pos, const SparseConfig& c, const SparseWork& ws, const Output& out,
                                 cudaStream_t stream, bool pdl) {
    static_assert(M >= 1 && M <= 8, "1 ... 8 tokens");
    if ((layer.heads != 16 && layer.heads != 32) || M > ws.max_M || !(ix.bound > 0.0f) || c.attention.early_trigger) return cudaErrorInvalidValue;
    if (!output_ok(out)) return cudaErrorInvalidValue;
    const Config& ca = c.attention;
    using Query = detail::IndexSide::Query;
    const detail::KeyArgs<detail::IndexSide> k{{iq, iw, static_cast<Query*>(ws.index_query)}, layer, q, pos, ws.attention.query, M, false};
    cudaError_t e = detail::launch_key(k, ca.key_units, stream, pdl);
    if (e != cudaSuccess) return e;
    search::Config s = c.search;
    s.pdl = ca.link;
    search::Rows rows;
    if (c.fetch > 0) rows.base[0] = layer.cache, rows.cap = layer.cap, rows.planes = 1, rows.bytes = 2 * row_values(layer.rows), rows.most = c.fetch;
    e = search::launch<detail::kKeys, kIndexHeads, M>({ix.keys, nullptr, ix.bound}, ws.index_query, pos, kRule, kPicked, true, s, ws.state, ws.list, kListed, stream, rows);
    if (e != cudaSuccess) return e;
    const int splits = splits_of(4 * kListed, ca);
    const detail::PartialArgs p{layer.cache, ws.attention.query, pos, ws.attention.o, ws.attention.ml, layer.cap, layer.heads, splits, false, ws.list, kListed};
    e = ca.rows == 32 ? detail::launch_partial<32, true>(p, layer.rows, M, stream, ca.link) : ca.rows == 64 ? detail::launch_partial<64, true>(p, layer.rows, M, stream, ca.link) : cudaErrorInvalidValue;
    if (e != cudaSuccess) return e;
    return detail::launch_rest(layer, gate, M, splits, ca, ws.attention, out, stream);
}

}  // namespace strata::cuda::sm120_v3::hy41
