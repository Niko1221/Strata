#pragma once
// block_step_sm120.cuh — the attention part of a sparse layer for a whole block of prompt tokens (M of 128 and more), from the raw projections to the
// attention output, for sm_120a. It leaves the layer exactly as launch_step() of sparse_step_sm120.cuh would, token by token: same rows, same index keys,
// same raw keys, bit by bit. So a prompt can be read in blocks and continued with launch_step().
//
//   rows       one launch: cache rows, index keys, raw keys; index queries and attention queries as the next kernels want them
//   search     four launches (prefill_index_sm120.cuh): exact picks of every token, each within the rows it may see
//   attention  two launches (flat_attention_sm120.cuh), the output gate included
//
//   using Model = sparse::Qwen4<selected::Format::FP16, search::KeyFormat::FP16>;   // or NemoChonk; FP8 or FP16 rows, FP8 or FP16 index keys
//   sparse::Layer layer{...};  sparse::Input in{...};                               // as for launch_step(), in holds the projections of all M tokens
//   block_step::Work work = block_step::make_work<Model>(memory, M, max_tokens, card);   // no reset; all layers that run one after the other may share it
//   One Work for the largest M serves all shorter blocks. Several of them, also of different models, may lie over the same memory: nothing in it has to survive a call.
//   A Work for fewer tokens, another model or another format of the rows is refused. Not checked, because only the device knows *pos: more than max_tokens tokens.
//   block_step::launch_block<Model>(layer, in, M, pos, work, out, stream);          // out: FP32 [M][16][256]
//
// M is the number of VALID tokens. Do not pad a block: its last 16 tokens go into the ring of raw keys (Layer::raw), where the next step or block looks for the
// tokens of a group that is not complete yet.
// REPEATS (models with groups, Qwen4). A block overwrites the places of the ring that its own first group was read from. It may run again at the same position if that is
// a multiple of 4. Otherwise launch_save_ring() has to run before the first time and launch_restore_ring() before every repeat.
// pos: device memory, absolute position of the first token of the block. max_tokens: largest number of tokens in the context, this block included.
// PDL. Every kernel waits before it triggers.

#include "flat_attention_sm120.cuh"
#include "prefill_index_sm120.cuh"
#include "sparse_step_sm120.cuh"

namespace strata::cuda::sm120_v3::block_step {

using u32 = std::uint32_t;

template <class Model>
struct Traits {
    static_assert(Model::KEYS != search::KeyFormat::SPLIT, "index keys in two parts are not supported here");
    static_assert(Model::H == 4 && Model::RULE.own != search::Own::kAlways, "Qwen4 and NemoChonk");
    static constexpr flat_attention::Format F = Model::F == selected::Format::FP8 ? flat_attention::Format::FP8 : flat_attention::Format::FP16;
    using Shape = flat_attention::Geo<F, Model::KV, Model::RULE.shift>;
    static constexpr block_index::KeyFormat KEYS = Model::KEYS == search::KeyFormat::FP8 ? block_index::KeyFormat::FP8 : block_index::KeyFormat::FP16;
    static constexpr flat_attention::Tail TAIL = Model::RULE.own == search::Own::kUnfinished ? flat_attention::Tail::kUnfinished : flat_attention::Tail::kNone;
};

struct Work {
    flat_attention::Work attention;
    __half* index_query;  // [M][4][128]
    float* index_weight;  // [M][4]
    u32 *index, *count;   // [M][K], [M]: the picks
    block_index::IndexState state;
    block_index::IndexConfig search;
    int M, ctas;
    int model;  // see model_id()
};
template <class Model> constexpr int model_id() { return (Model::K * 4 + Model::KV) * 2 + (Traits<Model>::F == flat_attention::Format::FP16 ? 1 : 0); }
template <class Model> inline bool fits(const Work& w, int M) { return M >= 1 && M <= w.M && w.model == model_id<Model>(); }

namespace detail {

template <class Model>
struct RowsMemory {
    search::Query<Model::KEYS, 4> scratch;  // index_query() also makes the operands of the step's own scan, which nobody needs here
    sparse::detail::QuerySums sums;
};
constexpr int kKeysPerBlock = 8;
// For tests: the reading of the ring takes 20 us longer; the same without the barrier behind it, which has to give wrong keys.
enum class Probe : unsigned char { kNone, kSlowRing, kSlowRingNoBarrier };
template <class Model> constexpr int key_blocks(int M) { return ((Model::GROUPS ? M / 4 + 1 : M) + kKeysPerBlock - 1) / kKeysPerBlock; }

// Blocks of 8 warps: 2 M for the attention queries, M for cache rows and index queries, the rest for the index keys.
template <class Model, Probe PROBE = Probe::kNone>
__global__ __maxnreg__(64) void rows_kernel(sparse::detail::StepArgs a, flat_attention::Query* query, __half* index_query, float* index_weight, int M) {
    using Shape = typename Traits<Model>::Shape;
    __shared__ RowsMemory<Model> sm;
    if (threadIdx.x < 32) pdl_wait_fence_trigger();
    else pdl_wait();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, pos = *a.pos;
    int block = blockIdx.x;
    if (block < 2 * M) {  // head 8 * hb + warp of token m
        const int m = block >> 1, hb = block & 1;
        const float4* src = reinterpret_cast<const float4*>(a.in.q + static_cast<std::size_t>(m) * a.in.q_stride + (8 * hb + warp) * Model::Q_STRIDE) + 2 * lane;
        const float4 y = src[0], z = src[1];
        float x[8] = {y.x, y.y, y.z, y.w, z.x, z.y, z.z, z.w};
        if constexpr (Model::RMS) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum = fmaf(x[i], x[i], sum);
            const float f = __frsqrt_rn(sparse::detail::warp_sum(sum) * (1.0f / 256.0f) + Model::EPS);
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] *= f * a.layer.q_norm[8 * lane + i];
        }
        if constexpr (Model::ROPE) sparse::detail::rope<8>(x, 8 * lane, 4, a.layer.freq, pos + m);
        flat_attention::detail::write_query<Shape>(query[2 * m + hb], x, warp, lane);
        return;
    }
    block -= 2 * M;
    if (block < M) {
        if (warp < 4) {
            if ((warp & 1) < Model::KV) sparse::detail::cache_row<Model>(a, block, warp & 1, warp >= 2, lane, pos);
        } else {
            const int h = warp - 4;
            sparse::detail::index_query<Model, 4>(a, {&sm.scratch.a[0][0][0], sm.scratch.w, nullptr, nullptr}, index_query + static_cast<std::size_t>(block) * 512, sm.sums, block, h, lane, pos);
            if (lane == 0) index_weight[4 * block + h] = a.in.iw != nullptr ? a.in.iw[static_cast<std::size_t>(block) * a.in.iw_stride + h] : 1.0f;
        }
        return;
    }
    block -= M;
    const int j = kKeysPerBlock * block + warp;
    if constexpr (Model::GROUPS) {
        const int n = (pos >> 2) + j;  // a group that becomes complete in this block
        if (4 * n + 3 < pos + M) {
            if (PROBE != Probe::kNone && 4 * n < pos) {
                const long long start = clock64();
                while (clock64() - start < 60000) {
                }
            }
            float4 y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int p = 4 * n + i;  // tokens in front of the block: only for the first group, which block 0 has
                y[i] = reinterpret_cast<const float4*>(p < pos ? a.layer.raw + (p & 15) * 128 : a.in.ik + static_cast<std::size_t>(p - pos) * a.ik_stride)[lane];
            }
            float x[4] = {0.25f * ((y[0].x + y[1].x) + (y[2].x + y[3].x)), 0.25f * ((y[0].y + y[1].y) + (y[2].y + y[3].y)), 0.25f * ((y[0].z + y[1].z) + (y[2].z + y[3].z)), 0.25f * ((y[0].w + y[1].w) + (y[2].w + y[3].w))};
            sparse::detail::index_key<Model>(a, x, n, 4 * n, true, lane);
        }
        if (block > 0) return;
        // The raw keys of the last 16 tokens, for the groups to come. They can take the places that the first group was just read from, so this has to
        // happen here and behind a barrier.
        if (PROBE != Probe::kSlowRingNoBarrier) __syncthreads();
#pragma unroll
        for (int i = warp; i < 16; i += 8) {
            const int m = M - 16 + i;
            if (m >= 0) reinterpret_cast<float4*>(a.layer.raw + ((pos + m) & 15) * 128)[lane] = reinterpret_cast<const float4*>(a.in.ik + static_cast<std::size_t>(m) * a.ik_stride)[lane];
        }
    } else if (j < M) {
        const float4 y = reinterpret_cast<const float4*>(a.in.ik + static_cast<std::size_t>(j) * a.ik_stride)[lane];
        float x[4] = {y.x, y.y, y.z, y.w};
        sparse::detail::index_key<Model>(a, x, pos + j, pos + j, true, lane);
    }
}

}  // namespace detail

// ============================================================================
// Memory and launch
// ============================================================================
template <class Model>
inline std::size_t work_layout(Work* w, void* memory, int M, int max_tokens, const Card& card) {
    using Shape = typename Traits<Model>::Shape;
    std::size_t at = 0;
    char* base = static_cast<char*>(memory);
    const auto take = [&](std::size_t bytes) {
        char* p = base + at;
        at += (bytes + 255) / 256 * 256;
        return p;
    };
    const int entries = (max_tokens >> Model::RULE.shift) + 1;
    w->M = M;
    w->ctas = card.sm_count;
    w->model = model_id<Model>();
    w->attention = flat_attention::make_work<Shape>(take(flat_attention::work_bytes<Shape>(M, w->ctas)), M, w->ctas);
    w->index_query = reinterpret_cast<__half*>(take(static_cast<std::size_t>(M) * 512 * sizeof(__half)));
    w->index_weight = reinterpret_cast<float*>(take(static_cast<std::size_t>(M) * 4 * sizeof(float)));
    w->index = reinterpret_cast<u32*>(take(static_cast<std::size_t>(M) * Model::K * sizeof(u32)));
    w->count = reinterpret_cast<u32*>(take(static_cast<std::size_t>(M) * sizeof(u32)));
    w->state = block_index::make_index_state(take(block_index::index_state_bytes(M, entries)), M, entries);
    w->search = block_index::default_index_config(card, Model::H, M);
    return at;
}
template <class Model>
inline std::size_t work_bytes(int M, int max_tokens, const Card& card) {
    Work w{};
    return work_layout<Model>(&w, nullptr, M, max_tokens, card);
}
template <class Model>
inline Work make_work(void* memory, int M, int max_tokens, const Card& card) {  // 256-byte aligned memory
    Work w{};
    work_layout<Model>(&w, memory, M, max_tokens, card);
    return w;
}

// The three stages one by one, for measurements; launch_block() is what a decoder calls.
template <class Model, detail::Probe PROBE = detail::Probe::kNone>
inline cudaError_t launch_rows(const sparse::Layer& layer, const sparse::Input& in, int M, const std::int32_t* pos, const Work& w, cudaStream_t stream, bool pdl) {
    if (!fits<Model>(w, M) || in.stride % 4 != 0 || in.q_stride % 4 != 0 || in.iq_stride % 4 != 0) return cudaErrorInvalidValue;
    return launch(detail::rows_kernel<Model, PROBE>, dim3(3 * M + detail::key_blocks<Model>(M)), dim3(256), 0, stream, pdl, sparse::step_args<Model>(layer, in, pos, sparse::Work{}), w.attention.query, w.index_query, w.index_weight, M);
}
template <class Model>
inline cudaError_t launch_search(const sparse::Layer& layer, int M, const std::int32_t* pos, const Work& w, cudaStream_t stream, bool pdl) {
    if (!fits<Model>(w, M)) return cudaErrorInvalidValue;
    const block_index::IndexProblem p{layer.keys, Model::KEYS == search::KeyFormat::FP8 ? layer.key_scale : nullptr, w.index_query, w.index_weight, pos, M, Model::RULE.shift, true, true, Model::K};
    return block_index::search_index<Traits<Model>::KEYS, Model::H>(p, w.search, w.state, {w.index, w.count}, stream, pdl);
}
template <class Model>
inline cudaError_t launch_attention(const sparse::Layer& layer, const sparse::Input& in, int M, const std::int32_t* pos, const Work& w, float* out, cudaStream_t stream, bool pdl) {
    if (!fits<Model>(w, M)) return cudaErrorInvalidValue;
    flat_attention::Output o{out};
    if (Model::GATE) o.gate = in.q + 256, o.gate_stride = Model::Q_STRIDE, o.gate_token = in.q_stride;
    return flat_attention::launch_attention<typename Traits<Model>::Shape>({layer.k, layer.v, layer.ks, layer.vs, static_cast<std::size_t>(layer.cap)}, {w.index, w.count, Model::K, pos, Traits<Model>::TAIL}, Model::SCALE, M, w.attention, o,
                                                                           w.ctas, stream, pdl);
}
// The ring of raw keys, [16][128] FP32, to and from a buffer of the caller: see REPEATS. Also for graphs.
inline cudaError_t launch_save_ring(const sparse::Layer& layer, float* saved, cudaStream_t stream) { return cudaMemcpyAsync(saved, layer.raw, 16 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream); }
inline cudaError_t launch_restore_ring(const sparse::Layer& layer, const float* saved, cudaStream_t stream) { return cudaMemcpyAsync(layer.raw, saved, 16 * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream); }
template <class Model>
inline cudaError_t launch_block(const sparse::Layer& layer, const sparse::Input& in, int M, const std::int32_t* pos, const Work& w, float* out, cudaStream_t stream, bool pdl = true) {
    cudaError_t e = launch_rows<Model>(layer, in, M, pos, w, stream, pdl);
    if (e == cudaSuccess) e = launch_search<Model>(layer, M, pos, w, stream, true);
    return e != cudaSuccess ? e : launch_attention<Model>(layer, in, M, pos, w, out, stream, true);
}

}  // namespace strata::cuda::sm120_v3::block_step
