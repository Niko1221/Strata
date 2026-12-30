#pragma once
// qwen4_moe_sm120.cuh — the expert part of a Qwen4 layer without its small launches, for NVIDIA Blackwell (sm_120 / sm_120a), M = 1, 4, 8.
//
// Public definition of the model, own notation. x: 2048 values per token, the output of the read of the residual streams.
//   p = softmax(router x) over 256 experts; the 8 largest p, divided by their sum, are the gates
//   routed = sum of gate_e * down_e (silu(gate_e x) * (up_e x))
//   shared = sigmoid(s . x) * down_s (silu(gate_s x) * (up_s x))          y = routed + shared
//
// WHERE IT PAYS (measured against separate launches; with the routed experts behind it): M = 1 on RTX 5090 and 5070. M = 4 on the RTX 5090 is a tie. It LOSES with M = 8 on
// the RTX 5090 (2%) and with M = 4 and 8 on the RTX 5070 (2 to 3%): keep separate launches there. early: with the routed experts behind it the safe order was 1 to 2% faster.
//
// Two launches do the work of six (router, top-k, shared gate and up, scalar gate, activation, shared down):
//   launch_front()   router, scalar gate s and the shared gate and up matrices. They read the same x, so every block takes rows of all of them.
//   launch_pick()    top-k in the first blocks; beside it the shared down matrix. Each block applies the activation to its input itself.
// Behind them run the routed experts (gate and up, activation, down with sum = true). y = result of the experts, y2 = Pick::y2, y2_gate = Front::scale go into
// QwenResult of the next read of the streams (streams_qwen4_sm120.cuh), which adds them on the fly.
//
// All activations are FP32 and all products exact; only the additions round. The order of the additions does not depend on M.
// Weights: router and s row-major FP32, the shared matrices Q8_0 (34 bytes per 32 weights), all 16-byte aligned.
//
// PDL. Weights are fetched into shared memory before the wait; everything that changes is read after it. One warp without loads under way runs wait, fence,
// trigger, the default that is safe in front of any kernel. early: trigger before the wait. Allowed only if every later kernel waits before it reads anything
// that a kernel in front of this one wrote.

#include "dense_sm120.cuh"
#include "glue_sm120.cuh"

namespace strata::cuda::sm120_v3::qwen4_moe {

constexpr int kDim = 2048, kExperts = 256, kTopK = 8, kFfn = 512;
constexpr int kQ8Row = kDim / 32 * 34, kDownRow = kFfn / 32 * 34;  // bytes of a row of the shared matrices

struct Front {
    const float* x;            // [M][2048]
    const float* router;       // 256 x 2048
    const float* scalar;       // 2048 values
    const std::uint8_t* gate;  // shared expert, 512 x 2048
    const std::uint8_t* up;    // 512 x 2048
    float* logits;             // [M][256]
    float* hidden;             // [M][2][512]: gate values, then up values
    float* scale;              // [M]: sigmoid(scalar . x)
    int M;
};
struct Pick {
    const float* logits;       // [M][256]
    const float* hidden;       // [M][2][512]
    const std::uint8_t* down;  // shared expert, 2048 x 512; null: top-k only
    std::int32_t* ids;         // [M][8], ascending
    float* gates;              // [M][8]
    float* y2;                 // [M][2048], without Front::scale
    int M;
    const std::int32_t* forced = nullptr;  // launch_pick<true>() only, see there
};

namespace detail {

__device__ __forceinline__ void fetch16(void* shared, const void* global) {
    const std::uint32_t to = static_cast<std::uint32_t>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(to), "l"(global) : "memory");
}
__device__ __forceinline__ void fetch_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void fetch_wait() { asm volatile("cp.async.wait_all;" ::: "memory"); }

// Four weights of a Q8_0 row in shared memory as exact floats: word j (0 to 7) of block b. Blocks are 34 bytes, so the bytes of every other block start in the
// middle of a 4-byte word. A byte v in bits 8 to 15 of 0x47000000 is the float 32768 + v, and scale * (32768 + v) - scale * 32896 rounds once, to the exact product.
__device__ __forceinline__ void weights4(const std::uint8_t* row, int b, int j, float (&f)[4]) {
    const int at = 34 * b + 2 + 4 * j, odd = at & 2;
    const std::uint32_t* p = reinterpret_cast<const std::uint32_t*>(row + (at - odd));
    const std::uint32_t lo = p[0], hi = odd ? p[1] : 0u;  // an aligned word may be the last one of the matrix
    const std::uint32_t q = (odd ? __funnelshift_r(lo, hi, 16) : lo) ^ 0x80808080u;
    const float s = __half2float(*reinterpret_cast<const __half*>(row + 34 * b)), back = -32896.0f * s;
    f[0] = fmaf(__uint_as_float(__byte_perm(q, 0x47000000u, 0x7504)), s, back);
    f[1] = fmaf(__uint_as_float(__byte_perm(q, 0x47000000u, 0x7514)), s, back);
    f[2] = fmaf(__uint_as_float(__byte_perm(q, 0x47000000u, 0x7524)), s, back);
    f[3] = fmaf(__uint_as_float(__byte_perm(q, 0x47000000u, 0x7534)), s, back);
}

// FR rows of a Q8_0 matrix times M input rows, all in shared memory. In step i a lane takes word 32 i + lane of the input: a warp then reads 512 bytes in a
// row, without two lanes on the same bank. Leaves result (row r, token m) = number r * M + m on the lanes that result_place() names.
template <int M, int FR>
__device__ __forceinline__ void multiply_q8(float* acc, const std::uint8_t* rows, int row_bytes, const float4* x, int words, int lane) {
#pragma unroll
    for (int i = 0; i < FR * M; ++i) acc[i] = 0.0f;
#pragma unroll 1
    for (int w = lane; w < words; w += 32) {
        float f[FR][4];
#pragma unroll
        for (int r = 0; r < FR; ++r) weights4(rows + r * row_bytes, w >> 3, w & 7, f[r]);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 v = x[m * words + w];
#pragma unroll
            for (int r = 0; r < FR; ++r) acc[r * M + m] = fmaf(f[r][3], v.w, fmaf(f[r][2], v.z, fmaf(f[r][1], v.y, fmaf(f[r][0], v.x, acc[r * M + m]))));
        }
    }
    dense::reduce_scatter<FR * M, 16>(acc, lane);
}

constexpr int kFrontRouterRows = 2, kFrontSharedWarps = 2, kRowsPerWarp = 4;
constexpr int kFrontSharedRows = kFrontSharedWarps * kRowsPerWarp, kFrontWarps = kFrontRouterRows + kFrontSharedWarps;
constexpr int kFrontBlocks = kExperts / kFrontRouterRows + 1;  // the last one holds the scalar gate
static_assert(2 * kFfn / kFrontSharedRows == kExperts / kFrontRouterRows);

template <int M>
struct FrontMemory {  // 41 KB for one token, 97 KB for eight
    float4 x[M][kDim / 4];
    float4 router[kFrontRouterRows][kDim / 4];
    uint4 rows[kFrontSharedRows][kQ8Row / 16];
};
// Warps 0 and 1: a row of the router each. Warps 2 and 3: four rows of the shared gate or up matrix each. Warp 4: trigger.
template <int M>
__global__ void front_kernel(Front a, bool early) {
    extern __shared__ uint4 s_raw[];
    FrontMemory<M>& s = *reinterpret_cast<FrontMemory<M>*>(s_raw);

    if (early) pdl_trigger();
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, block = static_cast<int>(blockIdx.x);
    constexpr int kThreads = 32 * kFrontWarps;
    const bool works = t < kThreads, scalar = block == kFrontBlocks - 1;
    const int first = block * kFrontSharedRows;  // row of [gate | up]

    if (works) {
#pragma unroll 1
        for (int i = t; i < kFrontRouterRows * (kDim / 4); i += kThreads) {
            const int r = i / (kDim / 4), w = i % (kDim / 4);
            if (!scalar) fetch16(&s.router[r][w], a.router + static_cast<std::size_t>(block * kFrontRouterRows + r) * kDim + 4 * w);
            else if (r == 0) fetch16(&s.router[0][w], a.scalar + 4 * w);
        }
        if (!scalar) {
            const std::uint8_t* from = first < kFfn ? a.gate + static_cast<std::size_t>(first) * kQ8Row : a.up + static_cast<std::size_t>(first - kFfn) * kQ8Row;
#pragma unroll 1
            for (int i = t; i < kFrontSharedRows * kQ8Row / 16; i += kThreads) fetch16(&s.rows[0][0] + i, from + 16 * i);
        }
        fetch_commit();
        pdl_wait();
#pragma unroll 1
        for (int i = t; i < M * (kDim / 4); i += kThreads) s.x[i / (kDim / 4)][i % (kDim / 4)] = reinterpret_cast<const float4*>(a.x)[i];
        fetch_wait();
    } else {
        pdl_wait_fence_trigger();
    }
    __syncthreads();
    if (!works) return;

    if (warp < kFrontRouterRows) {
        if (scalar && warp > 0) return;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
#pragma unroll 1
        for (int w = lane; w < kDim / 4; w += 32) {
            const float4 f = s.router[warp][w];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 v = s.x[m][w];
                acc[m] = fmaf(f.w, v.w, fmaf(f.z, v.z, fmaf(f.y, v.y, fmaf(f.x, v.x, acc[m]))));
            }
        }
        dense::reduce_scatter<M, 16>(acc, lane);
        int m;
        bool owner;
        dense::result_place(M, 32, lane, m, owner);
        if (!owner) return;
        if (scalar) a.scale[m] = glue::sigmoid(acc[0]);
        else a.logits[m * kExperts + block * kFrontRouterRows + warp] = acc[0];
    } else if (!scalar) {
        const int mine = (warp - kFrontRouterRows) * kRowsPerWarp;
        float acc[kRowsPerWarp * M];
        multiply_q8<M, kRowsPerWarp>(acc, reinterpret_cast<const std::uint8_t*>(s.rows[mine]), kQ8Row, &s.x[0][0], kDim / 4, lane);
        int value;
        bool owner;
        dense::result_place(kRowsPerWarp * M, 32, lane, value, owner);
        if (owner) a.hidden[(value % M) * 2 * kFfn + first + mine + value / M] = acc[0];
    }
}

// The 8 largest logits of one token in lanes 0 .. 7 of warp 0, in ascending order of the expert id; equal logits: the lower id wins. 256 threads: every warp
// sorts 32 keys, then the best 16 of two warps are merged, three times.
__device__ __forceinline__ glue::Pick best_of_256(const float* logits, glue::Pick (*lists)[16]) {
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5;
    glue::Pick p;
    p.score = logits[t];
    p.key = glue::order_bits(p.score);
    p.id = t;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) glue::merge_halves<false>(p, size);
#pragma unroll
    for (int step = 1; step < kExperts / 32; step <<= 1) {
        const bool sends = (warp & (2 * step - 1)) == step, takes = (warp & (2 * step - 1)) == 0;
        if (sends && lane < 16) lists[warp][lane] = p;
        __syncthreads();
        if (takes) {
            if (lane >= 16) p = lists[warp + step][lane - 16];
            glue::merge_halves<false>(p, 32);
        }
    }
    if (warp == 0) {
        if (lane >= kTopK) p = glue::Pick{0u, 0x7FFFFFFF, 0.0f};
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) glue::merge_halves<true>(p, size);
    }
    return p;
}

constexpr int kPickWarps = kExperts / 32, kPickRows = kPickWarps * kRowsPerWarp, kDownBlocks = kDim / kPickRows;

// Blocks 0 .. M-1: the experts of one token. The other blocks: 32 rows of the shared down matrix each, four per warp.
template <int M, bool Forced>
__global__ void pick_kernel(Pick a, bool early) {
    constexpr int kInput = M * kFfn * 4;  // bytes of the activations; the rows of the matrix follow. The top-k blocks use the same memory for their lists
    __shared__ __align__(16) std::uint8_t s_mem[kInput + kPickRows * kDownRow];
    static_assert(sizeof(glue::Pick) * kPickWarps * 16 <= sizeof(s_mem));
    glue::Pick (*lists)[16] = reinterpret_cast<glue::Pick (*)[16]>(s_mem);
    float4* s_x = reinterpret_cast<float4*>(s_mem);

    if (early) pdl_trigger();
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, block = static_cast<int>(blockIdx.x) - M;
    const bool works = warp < kPickWarps;
    const int first = block * kPickRows;
    if (block >= 0 && works) {
        const std::uint8_t* from = a.down + static_cast<std::size_t>(first) * kDownRow;
#pragma unroll 1
        for (int i = t; i < kPickRows * kDownRow / 16; i += 32 * kPickWarps) fetch16(s_mem + kInput + 16 * i, from + 16 * i);
        fetch_commit();
    }
    if (!works) {
        pdl_wait_fence_trigger();
        if (block >= 0) {
            __syncthreads();
        } else {
#pragma unroll
            for (int step = 1; step < kPickWarps; step <<= 1) __syncthreads();
        }
        return;
    }
    pdl_wait();

    if (block < 0) {
        const int m = static_cast<int>(blockIdx.x);
        glue::Pick p = best_of_256(a.logits + m * kExperts, lists);
        if (warp != 0) return;
        if constexpr (Forced) {
            const std::int32_t* given = a.forced + m * kTopK;
            if (given[0] >= 0) {
                p = glue::Pick{0u, 0x7FFFFFFF, 0.0f};
                if (lane < kTopK) {
                    p.id = given[lane] & (kExperts - 1);
                    p.score = a.logits[m * kExperts + p.id];
                }
#pragma unroll
                for (int size = 2; size <= 32; size <<= 1) glue::merge_halves<true>(p, size);
            }
        }
        const bool live = lane < kTopK;
        float top = live ? p.score : -3.4e38f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xFFFFFFFFu, top, o));
        const float e = live ? __expf(p.score - top) : 0.0f;  // the softmax over all experts cancels out
        float sum = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
        if (live) {
            a.ids[m * kTopK + lane] = p.id;
            a.gates[m * kTopK + lane] = __fdiv_rn(e, sum);
        }
        return;
    }
#pragma unroll 1
    for (int i = t; i < M * (kFfn / 4); i += 32 * kPickWarps) {  // silu(gate) * up
        const int m = i / (kFfn / 4), w = i % (kFfn / 4);
        const float4* h = reinterpret_cast<const float4*>(a.hidden) + m * (2 * kFfn / 4);
        const float4 g = h[w], u = h[kFfn / 4 + w];
        s_x[i] = make_float4(g.x * glue::sigmoid(g.x) * u.x, g.y * glue::sigmoid(g.y) * u.y, g.z * glue::sigmoid(g.z) * u.z, g.w * glue::sigmoid(g.w) * u.w);
    }
    fetch_wait();
    __syncthreads();
    float acc[kRowsPerWarp * M];
    multiply_q8<M, kRowsPerWarp>(acc, s_mem + kInput + warp * kRowsPerWarp * kDownRow, kDownRow, s_x, kFfn / 4, lane);
    int value;
    bool owner;
    dense::result_place(kRowsPerWarp * M, 32, lane, value, owner);
    if (owner) a.y2[static_cast<std::size_t>(value % M) * kDim + first + warp * kRowsPerWarp + value / M] = acc[0];
}

inline bool aligned16(const void* p) { return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

}  // namespace detail

inline cudaError_t launch_front(const Front& a, cudaStream_t s, bool pdl, bool early = false) {
    using detail::aligned16;
    if (!aligned16(a.x) || !aligned16(a.router) || !aligned16(a.scalar) || !aligned16(a.gate) || !aligned16(a.up) || !a.logits || !a.hidden || !a.scale) return cudaErrorInvalidValue;
    void (*k)(Front, bool) = a.M == 1 ? detail::front_kernel<1> : a.M == 4 ? detail::front_kernel<4> : a.M == 8 ? detail::front_kernel<8> : nullptr;
    if (!k) return cudaErrorInvalidValue;
    const std::size_t smem = a.M == 1 ? sizeof(detail::FrontMemory<1>) : a.M == 4 ? sizeof(detail::FrontMemory<4>) : sizeof(detail::FrontMemory<8>);
    return launch(k, dim3(detail::kFrontBlocks), dim3(32 * detail::kFrontWarps + 32), smem, s, pdl, a, early);
}
// Forced = true, for tests only: Pick::forced holds the experts, int32 [M][8] in any order, read after the wait. The kernel takes them instead of its own choice, writes
// them in ascending order as always and computes the gates from its own logits. A row whose first id is below 0 chooses by itself. A comparison with a reference then
// does not stumble over near-ties of the router and still sees every error in the scores.
template <bool Forced = false>
inline cudaError_t launch_pick(const Pick& a, cudaStream_t s, bool pdl, bool early = false) {
    using detail::aligned16;
    if (!a.logits || !a.ids || !a.gates || (a.down && (!aligned16(a.down) || !aligned16(a.hidden) || !a.y2)) || (Forced && !a.forced)) return cudaErrorInvalidValue;
    void (*k)(Pick, bool) = a.M == 1 ? detail::pick_kernel<1, Forced> : a.M == 4 ? detail::pick_kernel<4, Forced> : a.M == 8 ? detail::pick_kernel<8, Forced> : nullptr;
    if (!k) return cudaErrorInvalidValue;
    return launch(k, dim3(static_cast<unsigned>(a.M + (a.down ? detail::kDownBlocks : 0))), dim3(32 * detail::kPickWarps + 32), 0, s, pdl, a, early);
}

}  // namespace strata::cuda::sm120_v3::qwen4_moe
