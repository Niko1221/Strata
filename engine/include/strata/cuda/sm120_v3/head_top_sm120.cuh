#pragma once
// head_top_sm120.cuh - the k best tokens of an output matrix (k <= 16), for M = 1, 4, 8 rows, for Blackwell (sm_120a). Two ways with the same result:
//
//   launch_top_from_logits()   behind any product that wrote logits [M][V]: 2 kernels
//   launch_product_top<F>()    the product itself, for the dense formats of dense_sm120.cuh: it never writes the logits; plus 1 short kernel
//
//   TopWork w{};  w.shared = ...;  w.list = ...;      // device memory, see the struct; zero `shared` once
//   Top t{ids, logits, k};                            // int32 [M][k] and float [M][k]: best first, equal logits by lower id. Tokens with a logit of -inf
//                                                     // are never listed; if fewer than k others exist, the rest is id -1 and -inf
//
// HOW THE PRODUCT KEEPS ITS LIST SHORT. The tokens are split into 16 classes by id, and the largest logit so far of every class is kept in device memory.
// The smallest of these 16 is reached by 16 different tokens, so nothing below it can be among the best 16. A thread compares its results with this
// floor, and only what reaches it raises a class maximum and goes to the list. The list has room for all V tokens, so it cannot overflow. The floor
// only ever rises: an old value read by another block costs a longer list, never a wrong result.
//
// PDL as in dense_sm120.cuh with Order::kFirstReader: wait, fence, trigger, then read x. Weights are read before the wait.

#include "dense_sm120.cuh"
#include "step_loop_sm120.cuh"

namespace strata::cuda::sm120_v3::loop {

constexpr int kMaxTop = 16;
struct TopShared {
    std::uint32_t floor[kMaxRows];
    std::uint32_t best[kMaxRows][kMaxTop];
    std::uint32_t listed[kMaxRows];
};
struct TopWork {
    TopShared* shared;  // zero it once
    Entry* list;        // [M][V]
};
struct Top {
    std::int32_t* ids;
    float* logits;
    int k;
};

// Offers token `id` of row m. Called by any thread at any time.
__device__ __forceinline__ void offer(const TopWork& w, int V, int m, int id, float v) {
    const std::uint32_t key = order_key(v);
    atomicMax(&w.shared->best[m][id & (kMaxTop - 1)], key);
    const uint4* b = reinterpret_cast<const uint4*>(w.shared->best[m]);
    std::uint32_t low = 0xFFFFFFFFu;
#pragma unroll
    for (int i = 0; i < kMaxTop / 4; ++i) {
        const uint4 x = __ldcg(b + i);
        low = min(low, min(min(x.x, x.y), min(x.z, x.w)));
    }
    if (low != 0u) atomicMax(&w.shared->floor[m], low);
    if (key >= low && v > -INFINITY) w.list[static_cast<std::size_t>(m) * V + atomicAdd(&w.shared->listed[m], 1u)] = {key, id};
}

constexpr int kTopCap = 2048;
struct TopSmem {
    Entry entry[kTopCap];
    int slots[16];
    std::uint32_t n;
};
__device__ __forceinline__ int id_bits_of(int V) { return 32 - __clz(V - 1); }
// One block of 256 threads: sorts the list of row m down to the best k and clears the row's scratch.
__device__ __forceinline__ void finish_top(const TopWork& w, const Top& out, int V, int m, std::uint32_t floor_key, TopSmem& sh) {
    const int t = static_cast<int>(threadIdx.x), n = static_cast<int>(__ldcg(&w.shared->listed[m]));
    const Entry* list = w.list + static_cast<std::size_t>(m) * V;
    if (t == 0) sh.n = 0u;
    __syncthreads();
#pragma unroll 1
    for (int i = t; i < n; i += static_cast<int>(blockDim.x)) {
        const Entry e = list[i];
        if (e.key < floor_key) continue;
        const std::uint32_t at = atomicAdd(&sh.n, 1u);
        if (at < static_cast<std::uint32_t>(kTopCap)) sh.entry[at] = e;
    }
    __syncthreads();
    int found = static_cast<int>(sh.n);
    if (found > kTopCap) {  // thousands of nearly equal logits: narrow the list first
        const int id_bits = id_bits_of(V);
        const u64 from = number_of_kth(out.k, kTopCap, (1ull << (32 + id_bits)) - 1ull, 32 + id_bits, reinterpret_cast<std::uint32_t*>(sh.entry), sh.slots, [&](auto&& f) {
            each_entry(list, n, [&](const Entry& e) {
                if (e.key >= floor_key) f(rank_number(e.key, e.id, id_bits));
            });
        });
        if (t == 0) sh.n = 0u;
        __syncthreads();
        each_entry(list, n, [&](const Entry& e) {
            if (e.key >= floor_key && rank_number(e.key, e.id, id_bits) >= from) sh.entry[atomicAdd(&sh.n, 1u)] = e;
        });
        __syncthreads();
        found = static_cast<int>(sh.n);
    }
    int size = kMaxTop;
    while (size < found) size <<= 1;
#pragma unroll 1
    for (int i = t; i < size; i += static_cast<int>(blockDim.x)) {
        if (i >= found) sh.entry[i] = {0u, 0x7FFFFFFF};
    }
    __syncthreads();
    sort_entries(sh.entry, size);
    if (t < out.k) {
        const Entry e = sh.entry[t];
        out.ids[m * out.k + t] = e.key != 0u ? e.id : -1;
        out.logits[m * out.k + t] = e.key != 0u ? key_value(e.key) : -INFINITY;
    }    if (t < kMaxTop) w.shared->best[m][t] = 0u;
    if (t == 0) w.shared->floor[m] = w.shared->listed[m] = 0u;
}

template <int kUnused>
__global__ void finish_top_kernel(TopWork w, Top out, int V) {
    __shared__ TopSmem sh;
    enter_block();
    const int m = static_cast<int>(blockIdx.x);
    finish_top(w, out, V, m, __ldcg(&w.shared->floor[m]), sh);
}

// Behind floor_kernel: lists the tokens that reach the floor. The last block of a row sorts them.
template <int kUnused>
__global__ void collect_top_kernel(Loop s, TopWork w, Top out) {
    __shared__ TopSmem sh;
    __shared__ int flag;
    enter_block();
    const int m = static_cast<int>(blockIdx.y), c = static_cast<int>(blockIdx.x);
    const float low = s.work->plan[m].floor;
    Penalty q{};
    std::uint32_t near = 0u;
    int turn = 0;
    const int begin = c * s.per_cta;
    each_word(s, q, m, begin, min(s.V, begin + s.per_cta), [&](int, const float4& l) {
#pragma unroll
        for (int j = 0; j < 4; ++j) near |= part_of(l, j) >= low && part_of(l, j) > -INFINITY ? 1u << (4 * turn + j) : 0u;
        ++turn;
    });
    const float* row = s.logits + static_cast<std::size_t>(m) * s.V;
    auto near_tokens = [&](auto&& f) {
        for (std::uint32_t rest = near; rest != 0u; rest &= rest - 1u) {
            const int bit = __ffs(static_cast<int>(rest)) - 1, id = begin + 4 * (static_cast<int>(threadIdx.x) + (bit >> 2) * static_cast<int>(blockDim.x)) + (bit & 3);
            f(order_key(row[id]), id);
        }
    };
    const int id_bits = id_bits_of(s.V);
    u64 from = 0ull;
    if (__syncthreads_count(near != 0u) > 4) {  // more than 16 tokens of one block cannot be among the best 16
        int here;
        block_scan(__popc(near), sh.slots, &here);
        if (here > kMaxTop) from = number_of_kth(kMaxTop, kMaxTop, (1ull << (32 + id_bits)) - 1ull, 32 + id_bits, reinterpret_cast<std::uint32_t*>(sh.entry), sh.slots,
                                                 [&](auto&& f) { near_tokens([&](std::uint32_t key, int id) { f(rank_number(key, id, id_bits)); }); });
    }
    near_tokens([&](std::uint32_t key, int id) {
        if (rank_number(key, id, id_bits) >= from) w.list[static_cast<std::size_t>(m) * s.V + atomicAdd(&w.shared->listed[m], 1u)] = {key, id};
    });    if (last_to_arrive(&s.work->arrived[m], gridDim.x, &flag)) finish_top(w, out, s.V, m, 0u, sh);
}

// s: logits, M, V, params (any with temperature > 0, top-k = 16 and no penalty) and work. Like the drafter's picks it leaves the state alone.
inline cudaError_t launch_top_from_logits(Loop s, const TopWork& w, const Top& out, const Config& c, cudaStream_t stream, bool pdl) {
    if (!s.logits || !s.params || !s.work || !s.picks || !w.shared || !w.list || out.k < 1 || out.k > kMaxTop || s.M < 1 || s.M > kMaxRows || s.V % 4 != 0 || c.threads != 256) return cudaErrorInvalidValue;
    s.per_cta = c.per_cta;
    const int ctas = (s.V + c.per_cta - 1) / c.per_cta;
    if (ctas > kMaxCtas) return cudaErrorInvalidConfiguration;
    const dim3 grid(static_cast<unsigned>(ctas), static_cast<unsigned>(s.M)), block(256);
    const cudaError_t e = launch(floor_kernel<0>, grid, block, 0, stream, pdl, s);
    return e != cudaSuccess ? e : launch(collect_top_kernel<0>, grid, block, 0, stream, pdl, s, w, out);
}

// gemv_kernel of dense_sm120.cuh for one dense matrix, with offer() in place of the store.
template <class P, int M, int FR, int AHEAD>
__global__ void product_top_kernel(dense::Args a, TopWork w) {
    using dense::opaque;
    constexpr int NV = FR * M, kKeep = NV > 8 ? NV / 8 : 1;
    extern __shared__ float part[];
    const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5);
    const int lanes = 1 << a.lanes_log2, col = lane & (lanes - 1), group = lane >> a.lanes_log2, groups = 32 >> a.lanes_log2;
    const int split = 1 << a.split_log2, member = warp & (split - 1), team = warp >> a.split_log2;
    const int teams = static_cast<int>(blockDim.x >> 5) >> a.split_log2, stride = split << a.lanes_log2;
    bool waited = false;
    if (warp == 0) {
        pdl_wait_fence_trigger();
        waited = true;
    }
    const int tile = static_cast<int>(blockIdx.x) * teams + team, n0 = (tile * groups + group) * FR;
    const bool has_work = tile < a.tiles;
    std::uint32_t row[FR];
#pragma unroll
    for (int r = 0; r < FR; ++r) row[r] = static_cast<std::uint32_t>(min(n0 + r, a.N - 1)) * a.row_bytes;
    float acc[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) acc[i] = 0.0f;
    if (has_work) {
        int s = member << a.lanes_log2, u = s + col;
        typename P::W v[AHEAD][FR];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) {
            if (u + i * stride < a.units) {
#pragma unroll
                for (int r = 0; r < FR; ++r) P::load(v[i][r], a.dense, row[r], static_cast<std::uint32_t>(u + i * stride));
            }
        }
        if (!waited) {
            pdl_wait();
            waited = true;
        }
        while (s < a.units) {
#pragma unroll
            for (int i = 0; i < AHEAD; ++i) {
                if (s < a.units) {
                    if (P::kAllLanes || u < a.units) P::template mac<M, FR, FR == 1 && AHEAD == 1>(acc, v[i], row, a, 0u, opaque(static_cast<std::uint32_t>(u)));
                    if (u + AHEAD * stride < a.units) {
                        const std::uint32_t next = opaque(static_cast<std::uint32_t>(u + AHEAD * stride));
#pragma unroll
                        for (int r = 0; r < FR; ++r) P::load(v[i][r], a.dense, row[r], next);
                    }
                    s += stride;
                    u += stride;
                }
            }
        }
        if (lanes == 32) dense::reduce_scatter<NV, 16>(acc, lane);
        else if (lanes == 16) dense::reduce_scatter<NV, 8>(acc, lane);
        else dense::reduce_scatter<NV, 4>(acc, lane);
    }
    if (!waited) pdl_wait();
    int base;
    bool owner;
    dense::result_place(NV, lanes, lane, base, owner);
    const int keep = max(1, NV >> a.lanes_log2);
    if (split > 1) {
        float* mine = part + (warp * groups + group) * NV + base;
        if (owner) {
#pragma unroll
            for (int i = 0; i < kKeep; ++i)
                if (i < keep) mine[i] = acc[i];
        }
        __syncthreads();
        if (member == 0 && owner) {
#pragma unroll
            for (int i = 0; i < kKeep; ++i) {
                if (i < keep) {
                    for (int k = 1; k < split; ++k) acc[i] += mine[k * groups * NV + i];
                }
            }
        }
    }
    if (member != 0 || !owner || !has_work) return;
    const uint4* f = reinterpret_cast<const uint4*>(w.shared->floor);
    const uint4 f0 = __ldcg(f), f1 = M > 4 ? __ldcg(f + 1) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int i = 0; i < kKeep; ++i) {
        const int r = (base + i) / M, m = (base + i) & (M - 1);
        if (i >= keep || n0 + r >= a.N) continue;
        const uint4 q = m < 4 ? f0 : f1;
        const std::uint32_t low = (m & 3) == 0 ? q.x : (m & 3) == 1 ? q.y : (m & 3) == 2 ? q.z : q.w;
        if (order_key(acc[i]) >= low) offer(w, a.N, m, n0 + r, acc[i]);
    }
}

template <class P, int M>
inline auto pick_product_top(int fat_rows, int ahead) -> void (*)(dense::Args, TopWork) {
    if (fat_rows == 1) return ahead == 1 ? product_top_kernel<P, M, 1, 1> : product_top_kernel<P, M, 1, 2>;
    if (fat_rows == 2) return ahead == 1 ? product_top_kernel<P, M, 2, 1> : product_top_kernel<P, M, 2, 2>;
    if constexpr (dense::built<P, M, 4, 1>()) {
        if (fat_rows == 4 && ahead == 1) return product_top_kernel<P, M, 4, 1>;
    }
    return nullptr;
}

// g: one dense matrix (g.y is not used). c: a configuration of dense_sm120.cuh with plain = false and batch_rows = 0.
template <dense::Fmt F, class Act>
inline cudaError_t launch_product_top(const GroupedGemv<Act>& g, const dense::Config& c, const TopWork& w, const Top& out, cudaStream_t stream, bool pdl) {
    using P = dense::PolicyOf<F, Act>;
    const int split_log2 = dense::log2_of(c.split), group_log2 = c.lane_rows <= 4 ? dense::log2_of(c.lane_rows) : -1;
    if (c.fmt != F || c.plain || c.batch_rows != 0 || split_log2 < 0 || group_log2 < 0 || c.warps < 1 || c.warps > 16 || c.warps % c.split != 0) return cudaErrorInvalidConfiguration;
    if (!g.dense || g.K < 256 || g.K % 256 != 0 || g.N < 1 || !w.shared || !w.list || out.k < 1 || out.k > kMaxTop) return cudaErrorInvalidValue;
    auto* kernel = g.M == 1 ? pick_product_top<P, 1>(c.fat_rows, c.ahead) : g.M == 4 ? pick_product_top<P, 4>(c.fat_rows, c.ahead) : g.M == 8 ? pick_product_top<P, 8>(c.fat_rows, c.ahead) : nullptr;
    if (!kernel) return cudaErrorInvalidConfiguration;
    dense::Args a{};
    a.dense = g.dense;
    if constexpr (std::is_same<Act, ActF32>::value) {
        a.x = g.x.x;
    } else {
        a.x = g.x.q;
        a.meta = g.x.meta;
    }
    a.row_bytes = static_cast<std::uint32_t>(dense::row_bytes(F, g.K));
    a.N = g.N;
    a.K = g.K;
    a.count = 1;
    a.batch = g.M;
    a.units = g.K / (dense::is_float(F) ? 8 : 32);
    const int tile_rows = c.lane_rows * c.fat_rows, teams = c.warps / c.split;
    a.tiles = (g.N + tile_rows - 1) / tile_rows;
    for (int i = 0; i < 4; ++i) a.levels[i] = c.levels[i];
    a.split_log2 = static_cast<std::uint8_t>(split_log2);
    a.lanes_log2 = static_cast<std::uint8_t>(5 - group_log2);
    a.shared_x = true;
    const std::size_t smem = c.split > 1 ? sizeof(float) * static_cast<std::size_t>(c.warps) * tile_rows * g.M : 0;
    const cudaError_t e = launch(kernel, dim3(static_cast<unsigned>((a.tiles + teams - 1) / teams)), dim3(static_cast<unsigned>(32 * c.warps)), smem, stream, pdl, a, w);
    return e != cudaSuccess ? e : launch(finish_top_kernel<0>, dim3(static_cast<unsigned>(g.M)), dim3(256), 0, stream, pdl, w, out, g.N);
}

}  // namespace strata::cuda::sm120_v3::loop
