#pragma once
// hy41_sparse_block_sm120.cuh — the sparse attention layers of Hy4.1-Flash for a whole block of prompt tokens (M of 128 and more), for sm_120a.
// It takes the place of hy41_sparse_sm120.cuh, which does the same for 1 to 8 tokens, and leaves the same cache rows, token keys and group keys, bit by bit.
//
//   hy41_block::launch_sparse_head(layer, ix, qa, kv, ik, pos, rq, M, stream, pdl);                // norms, cache rows, token keys, group keys       1 launch
//   hy41_block::SparseWork w = hy41_block::make_sparse_work(memory, layer.heads, M, max_tokens, card);   // 256-byte aligned; reset_work(w.latent, stream) once per memory
//   hy41_block::launch_sparse(layer, ix, q, iq, iw, gate, pos, M, w, out, stream, pdl);            // out: FP32 [M][heads * 256]
//        index queries 1 launch, search 4 launches (prefill_index_sm120.cuh), then as in window layers with the picked groups (hy41_block_sm120.cuh)
//
// WHAT A TOKEN SEES, FORMULAS, CACHES: see hy41_sparse_sm120.cuh. The picks are the same; they come in ascending order, so sums can differ in the last bits.
// M is the number of VALID tokens; do not pad a block.
// WORK: see hy41_block_sm120.cuh. Not checked, because only the device knows *pos: more than max_tokens tokens.
// REPEATS. A block overwrites the places of Index::recent that its own first group was read from. It may run again at the same position if that is a multiple of 4.
//   Otherwise save the 16 token keys before the first time and put them back before every repeat.
// PDL. Every kernel waits before it triggers.

#include "hy41_block_sm120.cuh"
#include "hy41_sparse_sm120.cuh"
#include "prefill_index_sm120.cuh"

namespace strata::cuda::sm120_v3::hy41_block {

struct SparseWork {
    Work latent;
    __half* index_query;  // [M][16][128]
    u32 *index, *count;   // [M][511], [M]: the picks without the token's own group
    block_index::IndexState state;
    block_index::IndexConfig search;
    int M;
};

namespace detail {

// For tests: the token keys of this block are stored before the first group is read, which has to give a wrong group key.
enum class Probe : unsigned char { kNone, kRingFirst };

// Blocks of 16 warps: M / 4 + 1 for the groups that can become complete, then one per token.
template <hy41::RowFormat F, Probe PROBE>
__global__ __maxnreg__(64) void sparse_head_kernel(hy41::detail::SparseHeadArgs a) {
    namespace hd = hy41::detail;
    __shared__ hd::GroupSmem sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, groups = a.M / 4 + 1;
    const bool token = static_cast<int>(blockIdx.x) >= groups;
    hd::Tile x;
    if (!token) hd::load_matrices(x, a.group.ix, warp, lane);  // constant
    if (warp == 0) pdl_wait_fence_trigger();
    else pdl_wait();
    const int pos = __ldcg(a.pos);
    if (!token) {
        const int group = (pos >> 2) + blockIdx.x;
        // Block 0 stores the token keys of the last 16 tokens, for the groups to come. They can take the places that the first group is read from, so no other block may do it,
        // and it has to come last: group_block() has barriers behind its reading.
        const auto store_ring = [&] {
            const int m = a.M - 16 + warp;
            if (blockIdx.x > 0 || m < 0) return;
            const float4 v = hd::norm128(__ldcg(reinterpret_cast<const float4*>(a.ik + static_cast<std::size_t>(m) * hy41::kKeyDim) + lane), a.group.ix.token_norm, lane);
            reinterpret_cast<float4*>(a.group.ix.recent + ((pos + m) & (hy41::kRecent - 1)) * hy41::kKeyDim)[lane] = v;
        };
        if (PROBE == Probe::kRingFirst) {
            store_ring();
            __syncthreads();
        }
        if (4 * group + 3 < min(pos + a.M, a.layer.cap)) hd::group_block(a.group, sm, x, a.ik, pos, group, warp, lane);
        if (PROBE == Probe::kNone) store_ring();
        return;
    }
    // Warps 0 to 7: input of q_b, 8 to 11: c, 12: k. The same operations in the same order as in the steps.
    const int m = blockIdx.x - groups, p = pos + m;
    float* squares = reinterpret_cast<float*>(sm.t);
    const bool query = warp < 8, row = tid >= 256 && tid < 256 + hy41::kRowDim / 4, normed = query || (row && warp < 12);
    const float4* src = query ? reinterpret_cast<const float4*>(a.qa + static_cast<std::size_t>(m) * 1024) + tid : reinterpret_cast<const float4*>(a.kv + static_cast<std::size_t>(m) * hy41::kRowDim) + (tid - 256);
    float4 v = query || row ? __ldcg(src) : hd::zero4();
    const float s = hd::warp_sum((v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w));
    if (lane == 0) squares[warp] = s;
    __syncthreads();
    if (!query && !row) return;
    if (normed) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) total += query ? squares[w] + squares[w + 4] : squares[w + 8];
        const float f = __frsqrt_rn(total * (query ? 1.0f / 1024.0f : 1.0f / hy41::kLatent) + 1e-5f);
        const float4 w = query ? reinterpret_cast<const float4*>(a.layer.q_norm)[tid] : reinterpret_cast<const float4*>(a.layer.c_norm)[tid - 256];
        v = make_float4(v.x * f * w.x, v.y * f * w.y, v.z * f * w.z, v.w * f * w.w);
    }
    if (query) {
        reinterpret_cast<float4*>(a.rq + static_cast<std::size_t>(m) * 1024)[tid] = v;
        return;
    }
    if (p >= a.layer.cap) return;
    if (normed) hd::Row<F>::store_latent(a.layer.cache, p, tid - 256, v);
    else hd::Row<F>::store_rotary(a.layer.cache, p, tid - 384, hd::rotate4(v, a.layer.freq, tid - 384, p));
}

// Rotation and rounding of the index queries, as in hy41::detail::IndexSide. Grid: tokens. One warp per head.
template <int = 0>
__global__ __maxnreg__(40) void index_query_kernel(const float* iq, const u64* freq, const std::int32_t* first, __half* out) {
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int lane = threadIdx.x & 31, h = threadIdx.x >> 5, m = blockIdx.x;
    const std::size_t at = (static_cast<std::size_t>(m) * hy41::kIndexHeads + h) * hy41::kKeyDim;
    float4 v = __ldcg(reinterpret_cast<const float4*>(iq + at) + lane);
    if (lane >= 16) v = hy41::detail::rotate4(v, freq, lane - 16, __ldcg(first) + m);
    reinterpret_cast<uint2*>(out + at)[lane] = make_uint2(hy41::detail::halves(v.x, v.y), hy41::detail::halves(v.z, v.w));
}

}  // namespace detail

// ============================================================================
// Memory and launch
// ============================================================================
inline std::size_t sparse_work_layout(SparseWork* w, void* memory, int heads, int M, int max_tokens, const Card& card) {
    const int entries = (max_tokens >> 2) + 1;
    std::size_t at = work_layout<false>(&w->latent, memory, heads, M, card);
    const auto take = [&](std::size_t bytes) {
        char* p = static_cast<char*>(memory) + at;
        at += (bytes + 255) / 256 * 256;
        return p;
    };
    w->M = M;
    w->index_query = reinterpret_cast<__half*>(take(static_cast<std::size_t>(M) * hy41::kIndexHeads * hy41::kKeyDim * sizeof(__half)));
    w->index = reinterpret_cast<u32*>(take(static_cast<std::size_t>(M) * hy41::kPicked * sizeof(u32)));
    w->count = reinterpret_cast<u32*>(take(static_cast<std::size_t>(M) * sizeof(u32)));
    w->state = block_index::make_index_state(take(block_index::index_state_bytes(M, entries)), M, entries);
    w->search = block_index::default_index_config(card, hy41::kIndexHeads, M);
    return at;
}
inline std::size_t sparse_work_bytes(int heads, int M, int max_tokens, const Card& card) {
    SparseWork w{};
    return sparse_work_layout(&w, nullptr, heads, M, max_tokens, card);
}
inline SparseWork make_sparse_work(void* memory, int heads, int M, int max_tokens, const Card& card) {
    SparseWork w{};
    sparse_work_layout(&w, memory, heads, M, max_tokens, card);
    return w;
}
// Arguments as for hy41::launch_sparse_head(), for any M.
template <detail::Probe PROBE = detail::Probe::kNone>
inline cudaError_t launch_sparse_head(const hy41::Layer& layer, const hy41::Index& ix, const float* qa, const float* kv, const float* ik, const std::int32_t* pos, float* rq, int M, cudaStream_t stream, bool pdl) {
    if (M < 1) return cudaErrorInvalidValue;
    const hy41::detail::SparseHeadArgs a{layer, {ix, layer.freq, ix.recent, hy41::kRecent - 1}, qa, kv, ik, pos, rq, M, false};
    return launch(layer.rows == hy41::RowFormat::kFineRotary ? detail::sparse_head_kernel<hy41::RowFormat::kFineRotary, PROBE> : detail::sparse_head_kernel<hy41::RowFormat::kFP16, PROBE>, dim3(M / 4 + 1 + M), dim3(512), 0, stream, pdl, a);
}
// The picks of every token.
inline cudaError_t launch_sparse_search(const hy41::Layer& layer, const hy41::Index& ix, const float* iq, const float* iw, const std::int32_t* pos, int M, const SparseWork& w, cudaStream_t stream, bool pdl) {
    if (M < 1 || M > w.M || !fits(w.latent, M, layer.heads)) return cudaErrorInvalidValue;
    const cudaError_t e = launch(detail::index_query_kernel<>, dim3(M), dim3(512), 0, stream, pdl, iq, layer.freq, pos, w.index_query);
    if (e != cudaSuccess) return e;
    const block_index::IndexProblem p{ix.keys, nullptr, w.index_query, iw, pos, M, 2, false, true, hy41::kPicked};
    return block_index::search_index<block_index::KeyFormat::FP16, hy41::kIndexHeads>(p, w.search, w.state, {w.index, w.count}, stream, true);
}
// q [M][heads][256], iq [M][16][128], iw [M][16], gate [M][heads * 256]: raw products as for hy41::launch_sparse(). Rows and keys of the block have to be stored.
inline cudaError_t launch_sparse(const hy41::Layer& layer, const hy41::Index& ix, const float* q, const float* iq, const float* iw, const float* gate, const std::int32_t* pos, int M, const SparseWork& w, float* out, cudaStream_t stream, bool pdl) {
    const cudaError_t e = launch_sparse_search(layer, ix, iq, iw, pos, M, w, stream, pdl);
    if (e != cudaSuccess) return e;
    const la::Picks p{w.index, w.count, hy41::kPicked, pos};
    return layer.rows == hy41::RowFormat::kFineRotary ? launch_latent<la::Geo<true, true>>(layer, q, gate, p, M, w.latent, out, stream, true) : launch_latent<la::Geo<true, false>>(layer, q, gate, p, M, w.latent, out, stream, true);
}

}  // namespace strata::cuda::sm120_v3::hy41_block
