#pragma once
// expert_list_sm120.cuh — the token list per expert: each expert that a layer needs for M tokens once, with the tokens that chose it.
//
// USAGE
//   1. Buffer: token_list_bytes(M * k) bytes of device memory, 16-byte aligned, one per layer and step in flight.
//   2a. As a kernel of its own:   launch_build_token_list(ids, gates, M, k, list, stream, pdl);
//   2b. Inside another kernel, by one block with any number of warps, all threads calling:
//         build_token_list(ids, gates, M, k, list, smem);         smem: token_list_smem(M * k) bytes of shared memory, 16-byte aligned; has barriers
//       With one block per token doing the top-k: every block writes its picks to ids + m * k and gates + m * k, then
//         if (last_block(counter, M)) build_token_list(...);      counter: an int in device memory, zeroed once; it is back at 0 afterwards
//   3. Readers: TokenList t(list, M * k), after their PDL wait.
//
// ids, gates: [M][k], token m's picks in the order of its top-k; id < 0 = empty place. No M = 1 kernel needs a list: they take ids and gates as they are.
//
// LAYOUT, S = M * k
//   +0           TokenListHead   experts D (0 .. S), pairs
//   +16          ExpertUse[S]    entry d < D, ascending id; its pairs are first .. first + tokens - 1
//   +16 + 16 S   TokenPair[S]    pair p: token (row of the shared input), place in that token's top-k, gate. Order: expert id, then token
//   +16 + 24 S   int32[S]        [m * k + j] -> pair, -1 = empty place
//   Entries behind D and behind `pairs` are undefined. Buffers between gate/up and down are indexed by the pair p.
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::experts {

struct alignas(16) TokenListHead { std::int32_t experts, pairs, zero[2]; };
struct alignas(16) ExpertUse { std::int32_t id, first, tokens, zero; };
struct alignas(8) TokenPair { std::int16_t token, place; float gate; };

struct TokenList {
    const TokenListHead* head;
    const ExpertUse* use;
    const TokenPair* pair;
    const std::int32_t* pair_of;
    __host__ __device__ TokenList(const void* list, int S)
        : head(static_cast<const TokenListHead*>(list)), use(reinterpret_cast<const ExpertUse*>(head + 1)), pair(reinterpret_cast<const TokenPair*>(use + S)),
          pair_of(reinterpret_cast<const std::int32_t*>(pair + S)) {}
};
__host__ __device__ constexpr std::size_t token_list_bytes(int S) { return 16 + 28 * static_cast<std::size_t>(S); }
__host__ __device__ constexpr std::size_t token_list_smem(int S) { return 4 * static_cast<std::size_t>((S + 3) & ~3) * 3; }

// True for exactly one of the `blocks` blocks that call it, the last one; by then everything that the others stored before their call is visible to it.
// All threads of the block call it; it has barriers.
__device__ __forceinline__ bool last_block(int* counter, int blocks) {
    __threadfence();
    __syncthreads();
    int last = 0;
    if (threadIdx.x == 0) {
        last = atomicAdd(counter, 1) == blocks - 1;
        if (last) *counter = 0;
        __threadfence();
    }
    return __syncthreads_or(last) != 0;
}

namespace detail {
template <class T> __device__ __forceinline__ T load_l2(const T* p) {  // not from the L1, which may hold what was there before another block wrote
    std::uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return *reinterpret_cast<const T*>(&v);
}
}  // namespace detail

__device__ __forceinline__ void build_token_list(const std::int32_t* ids, const float* gates, int M, int k, void* list, void* smem) {
    const int S = M * k, padded = (S + 3) & ~3, tid = threadIdx.x, place = tid & 31, warp = tid >> 5, warps = blockDim.x >> 5;  // one warp per token, k <= 32
    TokenListHead* head = static_cast<TokenListHead*>(list);
    ExpertUse* use = reinterpret_cast<ExpertUse*>(head + 1);
    TokenPair* pair = reinterpret_cast<TokenPair*>(use + S);
    std::int32_t* pair_of = reinterpret_cast<std::int32_t*>(pair + S);
    int* s_id = static_cast<int*>(smem);
    int* s_new = s_id + padded;     // the id where it occurs for the first time, else -1
    int* s_use = s_new + padded;    // there: its first pair | number of tokens << 16
    if (tid < padded - S) s_id[S + tid] = s_new[S + tid] = -1;
#pragma unroll 1
    for (int m = warp; m < M; m += warps) {
        if (place < k) s_id[m * k + place] = detail::load_l2(ids + m * k + place);
    }
    __syncthreads();
    int pairs = 0;
#pragma unroll 1
    for (int m = warp; m < M; m += warps) {
        const int s = m * k + place;
        const int id = place < k ? s_id[s] : -1;
        int below = 0, same = 0, before = 0, all = 0;  // picks of smaller ids, of this id, of this id by earlier tokens, and all
#pragma unroll 1
        for (int i = 0; i < S; i += 4) {
            const int4 o = *reinterpret_cast<const int4*>(s_id + i);
            const int v[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                all += v[j] >= 0;
                below += v[j] >= 0 && v[j] < id;
                same += v[j] == id;
                before += v[j] == id && i + j < s;
            }
        }
        if (tid == 0) pairs = all;
        if (place >= k) continue;
        const int p = below + before;
        s_new[s] = id >= 0 && before == 0 ? id : -1;
        s_use[s] = below | same << 16;
        pair_of[s] = id >= 0 ? p : -1;
        if (id >= 0) *reinterpret_cast<uint2*>(pair + p) = make_uint2(static_cast<std::uint32_t>(m) | static_cast<std::uint32_t>(place) << 16, __float_as_uint(detail::load_l2(gates + s)));
    }
    __syncthreads();
#pragma unroll 1
    for (int m = warp; m < M; m += warps) {
        const int s = m * k + place;
        const int id = place < k ? s_new[s] : -1;
        int below = 0, all = 0;
#pragma unroll 1
        for (int i = 0; i < S; i += 4) {
            const int4 o = *reinterpret_cast<const int4*>(s_new + i);
            all += (o.x >= 0) + (o.y >= 0) + (o.z >= 0) + (o.w >= 0);
            below += (o.x >= 0 && o.x < id) + (o.y >= 0 && o.y < id) + (o.z >= 0 && o.z < id) + (o.w >= 0 && o.w < id);
        }
        if (id >= 0) *reinterpret_cast<int4*>(use + below) = make_int4(id, s_use[s] & 0xFFFF, s_use[s] >> 16, 0);
        if (tid == 0) *reinterpret_cast<int4*>(head) = make_int4(all, pairs, 0, 0);
    }
}

// The same as a kernel of its own, one block of min(M, 8) warps.
template <int kSlots = 256>
__global__ void token_list_kernel(const std::int32_t* ids, const float* gates, int M, int k, void* list, bool trigger_first) {
    __shared__ __align__(16) char s_mem[token_list_smem(kSlots)];
    if (trigger_first) pdl_trigger();
    pdl_wait();
    if (!trigger_first && threadIdx.x == 0) {
        __threadfence();
        pdl_trigger();
    }
    build_token_list(ids, gates, M, k, list, s_mem);
}
inline cudaError_t launch_build_token_list(const std::int32_t* ids, const float* gates, int M, int k, void* list, cudaStream_t stream, bool pdl) {
    if (!ids || !gates || !list || reinterpret_cast<std::uintptr_t>(list) % 16 != 0 || M < 1 || k < 1 || k > 32 || M * k > 256) return cudaErrorInvalidValue;
    return launch(token_list_kernel<>, dim3(1), dim3(static_cast<unsigned>(32 * (M < 8 ? M : 8))), 0, stream, pdl, ids, gates, M, k, list, !pdl);
}

}  // namespace strata::cuda::sm120_v3::experts