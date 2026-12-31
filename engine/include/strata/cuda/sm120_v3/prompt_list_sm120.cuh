#pragma once
// prompt_list_sm120.cuh — the token list per expert for a prompt block: which experts M tokens use, and which tokens each of them serves.
// The larger brother of expert_list_sm120.cuh (at most 128 pairs); `use`, `pair` and `pair_of` mean the same there and here.
//
//   buffer: block_list_bytes(S, E) bytes of device memory, 16-byte aligned.   S = M * k pairs (at most 20480), E experts of the layer (at most 512)
//   launch_block_list(ids, gates, M, k, E, list, stream, pdl);                ids, gates: [M][k], token m's picks in the order of its top-k; an id below 0 or from E on = empty place
//   A token must not name the same expert twice: its two places would share one pair, and other entries of the list would stay unwritten. The launch cannot see that and does not check it.
//   Readers, after their PDL wait: BlockList l(list, S, E);
//
// LAYOUT
//   +0                      BlockHead      experts in use D, valid pairs, chunks C, tokens per chunk (64)
//   +64                     ExpertUse[E]   entry d < D, ascending id: its pairs are first .. first + tokens - 1
//   +64 + 16 E              ExpertUse[E + S / 64]   chunk c < C: at most 64 neighbouring pairs of one expert; most tokens first, then by id
//   behind the chunks       TokenPair[S]   pair p: token (row of the shared input), place in that token's top-k, gate. Order: expert id, then token
//   behind the pairs        int32[S]       [m * k + j] -> pair, -1 = empty place
//   Entries behind D, C and the number of pairs are undefined.
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::prompt {

constexpr int kChunkTokens = 64, kMaxListPairs = 20480, kMaxListExperts = 512, kMaxListTokens = 2048;
struct alignas(16) BlockHead { std::int32_t experts, pairs, chunks, chunk_tokens, zero[12]; };
struct alignas(16) BlockUse { std::int32_t id, first, tokens, zero; };
struct alignas(8) BlockPair { std::int16_t token, place; float gate; };

__host__ __device__ constexpr int max_chunks(int S, int E) { return E + S / kChunkTokens; }
struct BlockList {
    const BlockHead* head;
    const BlockUse *use, *chunk;
    const BlockPair* pair;
    const std::int32_t* pair_of;
    __host__ __device__ BlockList(const void* list, int S, int E)
        : head(static_cast<const BlockHead*>(list)), use(reinterpret_cast<const BlockUse*>(head + 1)), chunk(use + E), pair(reinterpret_cast<const BlockPair*>(chunk + max_chunks(S, E))),
          pair_of(reinterpret_cast<const std::int32_t*>(pair + S)) {}
};
__host__ __device__ constexpr std::size_t block_list_bytes(int S, int E) { return (64 + 16 * static_cast<std::size_t>(E + max_chunks(S, E)) + 12 * static_cast<std::size_t>(S) + 15) / 16 * 16; }

namespace detail {
constexpr int kListThreads = 1024, kListPart = 64;  // block b of the grid places the pairs of experts 64 b .. 64 b + 63

// Sums over all smaller indices for up to 512 values, one per thread. All 1024 threads call it; `warp_sum` has 16 places. Two numbers of 16 bits may share a value.
__device__ __forceinline__ std::uint32_t sums_before(std::uint32_t v, volatile std::uint32_t* warp_sum) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    std::uint32_t upto = v;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        const std::uint32_t o = __shfl_up_sync(0xFFFFFFFFu, upto, i);
        if (lane >= i) upto += o;
    }
    if (lane == 31 && warp < 16) warp_sum[warp] = upto;
    __syncthreads();
    std::uint32_t before = upto - v;
#pragma unroll 1
    for (int w = 0; w < min(warp, 16); ++w) before += warp_sum[w];
    __syncthreads();
    return before;
}

template <int kDummy = 0>
__global__ __launch_bounds__(kListThreads) void block_list_kernel(const std::int32_t* ids, const float* gates, int M, int k, int E, void* list, bool trigger_first) {
    constexpr int kWords = kMaxListTokens / 32, kBatch = 8;  // kBatch: loads of a lane under way together
    __shared__ std::int32_t s_count[kMaxListExperts], s_first[kMaxListExperts];
    __shared__ std::uint32_t s_tokens[kWords][kListPart];       // bit m % 32 of [m / 32][e]: token m uses expert e of this part
    __shared__ std::uint16_t s_before[kWords][kListPart];       // tokens in front of word w that use the expert
    __shared__ std::uint32_t s_sum[16], s_rest[kChunkTokens][kMaxListExperts / 32], s_size[kChunkTokens];
    if (trigger_first) pdl_trigger();
    if (threadIdx.x < 32 && !trigger_first) pdl_wait_fence_trigger();
    else pdl_wait();
    const int tid = threadIdx.x, S = M * k, part = blockIdx.x, words = (M + 31) >> 5;
    BlockHead* head = static_cast<BlockHead*>(list);
    BlockUse *use = reinterpret_cast<BlockUse*>(head + 1), *chunk = use + E;
    BlockPair* pair = reinterpret_cast<BlockPair*>(chunk + max_chunks(S, E));
    std::int32_t* pair_of = reinterpret_cast<std::int32_t*>(pair + S);

    if (tid < kMaxListExperts) s_count[tid] = 0;
#pragma unroll 1
    for (int i = tid; i < kListPart * words; i += kListThreads) s_tokens[i >> 6][i & (kListPart - 1)] = 0u;
#pragma unroll 1
    for (int i = tid; i < kChunkTokens * (kMaxListExperts / 32); i += kListThreads) s_rest[i >> 4][i & 15] = 0u;
    if (tid < kChunkTokens) s_size[tid] = 0u;
    __syncthreads();
    // Token m = warp + 32 i, place = lane: the picks of a token are read together. k <= 32.
    const int lane = tid & 31, warp = tid >> 5;
    // -1: an empty place. kNoPlace, which is no expert either: this lane has no place here at all.
    constexpr int kNoPlace = -2;
    const auto picks = [&](int (&id)[kBatch], int from) {
#pragma unroll
        for (int i = 0; i < kBatch; ++i) id[i] = lane < k && from + 32 * i < M ? ids[(from + 32 * i) * k + lane] : 0;  // all loads first, so that they are under way together
#pragma unroll
        for (int i = 0; i < kBatch; ++i) id[i] = !(lane < k && from + 32 * i < M) ? kNoPlace : static_cast<unsigned>(id[i]) < static_cast<unsigned>(E) ? id[i] : -1;
    };
#pragma unroll 1
    for (int from = warp; from < M; from += 32 * kBatch) {
        int id[kBatch];
        picks(id, from);
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
            if (id[i] < 0) continue;
            const int m = from + 32 * i;
            atomicAdd(&s_count[id[i]], 1);
            if (id[i] >> 6 == part) atomicOr(&s_tokens[m >> 5][id[i] & (kListPart - 1)], 1u << (m & 31));
        }
    }
    __syncthreads();
    const int count = tid < E ? s_count[tid] : 0;
    const int first = static_cast<int>(sums_before(static_cast<std::uint32_t>(count), s_sum));
    if (tid < E) s_first[tid] = first;
    if (tid < kListPart) {
        int n = 0;
#pragma unroll 1
        for (int w = 0; w < words; ++w) {
            s_before[w][tid] = static_cast<std::uint16_t>(n);
            n += __popc(s_tokens[w][tid]);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int from = warp; from < M; from += 32 * kBatch) {
        int id[kBatch];
        float gate[kBatch];
        picks(id, from);
#pragma unroll
        for (int i = 0; i < kBatch; ++i) gate[i] = id[i] >= 0 && id[i] >> 6 == part ? gates[(from + 32 * i) * k + lane] : 0.0f;
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
            const int m = from + 32 * i;
            if (id[i] == -1 && part == 0) pair_of[m * k + lane] = -1;
            if (id[i] < 0 || id[i] >> 6 != part) continue;
            const int e = id[i] & (kListPart - 1), p = s_first[id[i]] + s_before[m >> 5][e] + __popc(s_tokens[m >> 5][e] & ((1u << (m & 31)) - 1u));
            *reinterpret_cast<uint2*>(pair + p) = make_uint2(static_cast<std::uint32_t>(m) | static_cast<std::uint32_t>(lane) << 16, __float_as_uint(gate[i]));
            pair_of[m * k + lane] = p;
        }
    }
    if (part != 0) return;

    // Block 0: the experts in use and the chunks. Full chunks come first, in the order of the experts; the rests follow, the largest first.
    const int full = count / kChunkTokens, rest = count % kChunkTokens;
    const std::uint32_t before = sums_before(static_cast<std::uint32_t>(count > 0) | static_cast<std::uint32_t>(full) << 16, s_sum);
    const int place = static_cast<int>(before & 0xFFFFu), full_before = static_cast<int>(before >> 16);
    if (count > 0) *reinterpret_cast<int4*>(use + place) = make_int4(tid, first, count, 0);
#pragma unroll 1
    for (int c = 0; c < full; ++c) *reinterpret_cast<int4*>(chunk + full_before + c) = make_int4(tid, first + c * kChunkTokens, kChunkTokens, 0);
    if (rest > 0) {
        atomicAdd(&s_size[rest], 1u);
        atomicOr(&s_rest[rest][tid >> 5], 1u << (tid & 31));
    }
    if (tid == E - 1) {
        s_sum[0] = static_cast<std::uint32_t>(full_before + full);
        s_sum[1] = static_cast<std::uint32_t>(place + (count > 0));
        s_sum[2] = static_cast<std::uint32_t>(first + count);
    }
    __syncthreads();
    if (rest > 0) {
        int c = static_cast<int>(s_sum[0]) + __popc(s_rest[rest][tid >> 5] & ((1u << (tid & 31)) - 1u));
#pragma unroll 1
        for (int r = kChunkTokens - 1; r > rest; --r) c += static_cast<int>(s_size[r]);
#pragma unroll 1
        for (int w = 0; w < tid >> 5; ++w) c += __popc(s_rest[rest][w]);
        *reinterpret_cast<int4*>(chunk + c) = make_int4(tid, first + full * kChunkTokens, rest, 0);
    }
    if (tid == 0) {
        int chunks = static_cast<int>(s_sum[0]);
#pragma unroll 1
        for (int r = 1; r < kChunkTokens; ++r) chunks += static_cast<int>(s_size[r]);
        *reinterpret_cast<int4*>(head) = make_int4(static_cast<int>(s_sum[1]), static_cast<int>(s_sum[2]), chunks, kChunkTokens);
    }
}
}  // namespace detail

inline cudaError_t launch_block_list(const std::int32_t* ids, const float* gates, int M, int k, int E, void* list, cudaStream_t stream, bool pdl) {
    if (!ids || !gates || !list || reinterpret_cast<std::uintptr_t>(list) % 16 != 0 || M < 1 || M > kMaxListTokens || k < 1 || k > 32 || M * k > kMaxListPairs || E < 1 || E > kMaxListExperts) return cudaErrorInvalidValue;
    return launch(detail::block_list_kernel<>, dim3(static_cast<unsigned>((E + detail::kListPart - 1) / detail::kListPart)), dim3(detail::kListThreads), 0, stream, pdl, ids, gates, M, k, E, list, !pdl);
}
}  // namespace strata::cuda::sm120_v3::prompt
