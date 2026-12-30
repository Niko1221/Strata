#pragma once
// prompt_bf16_sm120.cuh — one BF16 weight matrix times a prompt block of M activation rows (ActQ16) on Blackwell:  y[m][n] = sum_k x[m][k] W[n][k].
//
//   GroupedGemv<ActQ16> g{};  g.dense = weights (BF16, [N][K]);  g.x = {q, meta};  g.y = y;  g.M = M;  g.N = N;  g.K = K;
//   prompt::MatrixConfig c = prompt::default_bf16_config(card);  c.work = workspace;  c.work_size = bytes;       // the buffer of launch_matrix(), see prompt_core_sm120.cuh; both may use the same one in turn
//   cudaError_t e = prompt::launch_matrix_bf16(g, c, stream, /*pdl=*/true);              // without a work buffer: whole tiles only, slow for small matrices
//
// CONTRACT  K is a multiple of 64; weights, x.q and x.meta start at multiples of 16 bytes. Weights are read before the wait; x is read and y written after it. The trigger comes
//           after wait and fence. Results are the same bits in every run.
// PRECISION The tensor cores take BF16 times BF16, and one BF16 number holds only 8 bits of an activation. So every activation is split into two of them, high + low, which keeps
//           16 bits. The small products are added first, and 64 columns at a time on their own: the tensor cores round sums towards zero.
// HOW       A block of 8 warps computes 128 rows x 64 tokens and moves along K in stages of 64 columns with two slots in shared memory; one barrier per stage. As in
//           prompt_matrix_sm120.cuh all stages of all tiles form one sequence that is cut evenly; the parts of a cut tile are added in order by whoever finishes last.
// MATRICES PER HEAD  launch_heads_bf16(g, Heads{count, x_head, x_row, y_row}, c, stream, pdl): one matrix per head, each with a part of x of its own (Hy4.1: attn_k_b 512 x 192, attn_v_b 256 x 512).
//           y[m * y_row + h * n1 + n] = sum over k < K of x[m * x_row + h * x_head + k] * W_h[n][k],  n1 = N / count, a multiple of 128
//           g: dense = the matrices of these heads one behind the other, N = count * n1, K = columns of one head. For a part of the heads, let dense, x and y point to the first of them.
// OTHER OUTPUTS      launch_heads_bf16_to(g, heads, sink, c, stream, pdl) calls `sink` instead of storing FP32; g.y is not used. A sink is a small struct, copied to the kernel:
//   kGather = false:   void value(float v, int m, int head, int n) const;      once per result, n = row of the head's matrix. Different threads, no order.
//   kGather = true:    void tile(const float (*v)[128], int head, int part, int m0, int tokens) const;
//                      all 256 threads of a block call it together, behind a barrier: v[i][j] = result of token m0 + i for row 128 * part + j of the head, in shared memory. Only the first
//                      `tokens` rows of v are valid (1 to 64). No thread may leave v changed for others without a barrier of its own; shuffles are allowed.
//   Whatever a sink reads of the chain is read after the wait of this kernel.
#include "prompt_core_sm120.cuh"

namespace strata::cuda::sm120_v3::prompt {

struct Heads {  // 0: the values stand without gaps: x_head = K, x_row = count * x_head, y_row = N
    int count = 1, x_head = 0, x_row = 0, y_row = 0;
};
struct StoreFp32 {
    static constexpr bool kGather = false;
    float* y;
    int y_row, per_head;
    __device__ __forceinline__ void value(float v, int m, int head, int n) const { y[static_cast<std::size_t>(m) * static_cast<std::size_t>(y_row) + static_cast<std::size_t>(head * per_head + n)] = v; }
};
namespace detail {
struct Bf16Args {
    const std::uint8_t* weights;
    ActQ16 x;
    float* parts;  // [2 * block + (0: its first tile, 1: its last)][kBfRows * kBfTokens]; nullptr: tiles stay whole
    int* done;     // [tile][warp] stages that are in `parts`
    int share, extra, unit;  // block i takes the stages cut(i) .. cut(i + 1) - 1, cut(i) = unit * (i * share + min(i, extra))
    std::uint32_t inv_stages;
    int M, N, K, tiles, token_tiles;
    int tiles_per_head, x_head, x_row;
    std::uint32_t inv_token_tiles, inv_tiles_per_head;
    bool trigger_first;
};
constexpr int kBfRows = 128, kBfTokens = 64, kBfThreads = 256;
struct BfSlot {  // a row is 128 bytes, 64 numbers; its piece of 16 bytes p lies at place p ^ (row & 1), which keeps rows that are read together in different banks
    std::uint8_t w[kBfRows][128], x[2][kBfTokens][128];  // x: [high, low]
};

__device__ __forceinline__ std::uint32_t bf16_pair(float a, float b) { return __byte_perm(__float_as_uint(a), __float_as_uint(b), 0x7632); }
__device__ __forceinline__ float bf16_round(float v) {  // to the nearest BF16 number, still as FP32
    const std::uint32_t u = __float_as_uint(v);
    return __uint_as_float((u + 0x7FFFu + (u >> 16 & 1u)) & 0xFFFF0000u);
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <class Sink = StoreFp32>
__global__ __launch_bounds__(kBfThreads) void prompt_matrix_bf16(const Bf16Args a, const Sink sink) {
    extern __shared__ __align__(16) std::uint8_t sm[];
    BfSlot* slots = reinterpret_cast<BfSlot*>(sm);  // two
    if (a.trigger_first) pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, stages = a.K >> 6;
    uint4 w[4], q[2];
    float s[2];
    const auto load_w = [&](int tile, int stage) {
        const int rt = iq::detail::div_any(tile, a.inv_token_tiles, a.token_tiles);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = tid + 256 * i, row = min(rt * kBfRows + (j >> 3), a.N - 1);
            w[i] = load_stream16(a.weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(2 * a.K) + 128 * stage + 16 * (j & 7));
        }
    };
    const auto load_x = [&](int tile, int stage) {
        const int rt = iq::detail::div_any(tile, a.inv_token_tiles, a.token_tiles), m0 = (tile - rt * a.token_tiles) * kBfTokens;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const std::size_t m = static_cast<std::size_t>(min(m0 + (tid >> 3) + 32 * i, a.M - 1));
            const std::size_t at = m * static_cast<std::size_t>(a.x_row) + static_cast<std::size_t>(iq::detail::div_any(rt, a.inv_tiles_per_head, a.tiles_per_head) * a.x_head + 64 * stage);
            q[i] = *reinterpret_cast<const uint4*>(a.x.q + at + 8 * (tid & 7));
            s[i] = a.x.meta[(at >> 5) + (tid >> 2 & 1)].scale;
        }
    };
    const auto put = [&](int slot) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = tid + 256 * i, row = j >> 3;
            *reinterpret_cast<uint4*>(&slots[slot].w[row][16 * ((j & 7) ^ (row & 1))]) = w[i];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const std::uint32_t v[4] = {q[i].x, q[i].y, q[i].z, q[i].w};
            std::uint32_t high[4], low[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float f0 = s[i] * static_cast<float>(static_cast<int>(v[k] << 16) >> 16), f1 = s[i] * static_cast<float>(static_cast<int>(v[k]) >> 16);
                const float h0 = bf16_round(f0), h1 = bf16_round(f1);
                high[k] = bf16_pair(h0, h1);
                low[k] = bf16_pair(bf16_round(f0 - h0), bf16_round(f1 - h1));
            }
            const int token = (tid >> 3) + 32 * i, at = 16 * ((tid & 7) ^ (token & 1));
            *reinterpret_cast<uint4*>(&slots[slot].x[0][token][at]) = make_uint4(high[0], high[1], high[2], high[3]);
            *reinterpret_cast<uint4*>(&slots[slot].x[1][token][at]) = make_uint4(low[0], low[1], low[2], low[3]);
        }
    };

    const auto cut = [&](int i) { return a.unit * (i * a.share + min(i, a.extra)); };
    const int me = static_cast<int>(blockIdx.x), last_pos = cut(me + 1) - 1;
    int pos = cut(me);
    if (pos > last_pos) return;
    int tile = iq::detail::div_any(pos, a.inv_stages, stages), stage = pos - tile * stages, begun = stage;
    if (warp == 7) {  // the fence waits for the loads of its own warp: this one has none yet
        if (a.trigger_first) pdl_wait();
        else pdl_wait_fence_trigger();
    }
    load_w(tile, stage);
    if (warp != 7) pdl_wait();
    load_x(tile, stage);
    int slot = 0;
    put(0);
    __syncthreads();
    float sum[8][4];
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[c][i] = 0.0f;
#pragma unroll 1
    for (;; ++pos) {
        const bool more = pos < last_pos, tile_ends = stage + 1 == stages;
        const int grp = lane >> 2, t = lane & 3;
        if (more) {
            load_w(tile + tile_ends, tile_ends ? 0 : stage + 1);
            load_x(tile + tile_ends, tile_ends ? 0 : stage + 1);
        }
        // Lane t of a group of four takes columns 16 t .. 16 t + 15, four per product: any order of the columns will do that weights and x share.
        uint4 w0[2], w8[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int at = 16 * ((2 * t + u) ^ (grp & 1));
            w0[u] = *reinterpret_cast<const uint4*>(&slots[slot].w[16 * warp + grp][at]);
            w8[u] = *reinterpret_cast<const uint4*>(&slots[slot].w[16 * warp + grp + 8][at]);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int plane = 1; plane >= 0; --plane)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const uint4 x = *reinterpret_cast<const uint4*>(&slots[slot].x[plane][8 * c + grp][16 * ((2 * t + u) ^ (grp & 1))]);
                    mma_bf16(part, w0[u].x, w8[u].x, w0[u].y, w8[u].y, x.x, x.y);
                    mma_bf16(part, w0[u].z, w8[u].z, w0[u].w, w8[u].w, x.z, x.w);
                }
#pragma unroll
            for (int i = 0; i < 4; ++i) sum[c][i] += part[i];
        }
        if (more) put(slot ^ 1);
        slot ^= 1;
        __syncthreads();
        if (more && !tile_ends) {
            ++stage;
            continue;
        }
        // The end of a tile, or of this block's part of it.
        bool store = true;
        const int count = stage + 1 - begun;
        if (count < stages) {  // every warp settles its own rows
            const int base = tile * stages;
            const auto part_of = [&](int b) { return a.parts + static_cast<std::size_t>(2 * b + (cut(b) >= base ? 0 : 1)) * (kBfRows * kBfTokens) + 1024 * warp + lane; };
            float* mine = part_of(me);
#pragma unroll
            for (int j = 0; j < 32; ++j) mine[32 * j] = sum[j >> 2][j & 3];
            __threadfence();
            __syncwarp();
            int all = 0;
            if constexpr (Sink::kGather) {  // the block settles the whole tile
                volatile int* verdict = reinterpret_cast<volatile int*>(sm + 2 * sizeof(BfSlot));
                __syncthreads();
                if (tid == 0) {
                    int* done = a.done + 8 * tile;
                    all = atomicAdd(done, count) + count == stages;
                    if (all) *done = 0;
                    __threadfence();
                    *verdict = all;
                }
                __syncthreads();
                store = *verdict != 0;
                __syncthreads();
            } else {
                if (lane == 0) {
                    int* done = a.done + 8 * tile + warp;
                    all = atomicAdd(done, count) + count == stages;
                    if (all) *done = 0;
                    __threadfence();
                }
                store = __shfl_sync(0xFFFFFFFFu, all, 0) != 0;
            }
            if (store) {
                int first = me;
                while (cut(first) > base) --first;
#pragma unroll 1
                for (int b = first; cut(b) < base + stages; ++b) {
                    const float* p = part_of(b);
#pragma unroll
                    for (int k = 0; k < 32; k += 16) {
                        float v[16];  // 16 loads under way together
#pragma unroll
                        for (int j = 0; j < 16; ++j) asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v[j]) : "l"(p + 32 * (k + j)));
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            float& to = sum[(k + j) >> 2][j & 3];
                            to = b == first ? v[j] : to + v[j];
                        }
                    }
                }
            }
        }
        const int rt = iq::detail::div_any(tile, a.inv_token_tiles, a.token_tiles), m0 = (tile - rt * a.token_tiles) * kBfTokens;
        const int head = iq::detail::div_any(rt, a.inv_tiles_per_head, a.tiles_per_head), part = rt - head * a.tiles_per_head;
        if constexpr (Sink::kGather) {
            if (store) {
                float(*v)[kBfRows] = reinterpret_cast<float(*)[kBfRows]>(&slots[slot ^ 1]);  // the slot whose products are done; the other one holds the next stage
#pragma unroll
                for (int c = 0; c < 8; ++c)
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[8 * c + 2 * t + (i & 1)][16 * warp + grp + 8 * (i >> 1)] = sum[c][i];
                __syncthreads();
                sink.tile(reinterpret_cast<const float(*)[kBfRows]>(v), head, part, m0, min(kBfTokens, a.M - m0));
                __syncthreads();
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (!Sink::kGather) {
                    const int m = m0 + 8 * c + 2 * t + (i & 1), n = 128 * part + 16 * warp + grp + 8 * (i >> 1);
                    if (store && m < a.M && head * a.tiles_per_head * kBfRows + n < a.N) sink.value(sum[c][i], m, head, n);
                }
                sum[c][i] = 0.0f;
            }
        if (!more) break;
        ++tile;
        stage = begun = 0;
    }
}}  // namespace detail

inline MatrixConfig default_bf16_config(const Card& card) {  // one block per SM; two were no faster on either card
    MatrixConfig c;
    c.ctas = card.sm_count;
    return c;
}
template <class Sink>
inline cudaError_t launch_heads_bf16_to(const GroupedGemv<ActQ16>& g, Heads h, const Sink& sink, const MatrixConfig& c, cudaStream_t stream, bool pdl) {
    using namespace detail;
    static_assert(sizeof(BfSlot) == sizeof(float) * kBfRows * kBfTokens);
    if (h.x_head == 0) h.x_head = g.K;
    if (h.x_row == 0) h.x_row = h.count * h.x_head;
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (g.sum || bad(g.dense) || bad(g.x.q) || bad(g.x.meta) || g.M < 1 || g.N < 1 || g.K < 64 || g.K % 64 != 0 || h.count < 1 || h.x_head < g.K || h.x_head % 64 != 0 || h.x_row % 64 != 0 || h.x_row < (h.count - 1) * h.x_head + g.K || g.N % h.count != 0 || ((h.count > 1 || Sink::kGather) && g.N / h.count % kBfRows != 0) || c.ctas < 1) return cudaErrorInvalidValue;
    Bf16Args a{};
    a.weights = g.dense;
    a.x = g.x;
    a.M = g.M;
    a.N = g.N;
    a.K = g.K;
    a.token_tiles = (g.M + kBfTokens - 1) / kBfTokens;
    a.tiles = a.token_tiles * ((g.N + kBfRows - 1) / kBfRows);
    a.inv_token_tiles = iq::detail::divider(a.token_tiles);
    a.x_head = h.x_head;
    a.x_row = h.x_row;
    a.tiles_per_head = (g.N / h.count + kBfRows - 1) / kBfRows;
    a.inv_tiles_per_head = iq::detail::divider(a.tiles_per_head);
    const int stages = g.K / 64;
    const long long positions = static_cast<long long>(a.tiles) * stages;
    if (positions > 0x3FFFFFFF || (c.work && (a.tiles > kMaxTiles || c.work_size < matrix_work_bytes(c.ctas)))) return cudaErrorInvalidValue;
    a.unit = c.work ? 1 : stages;
    const int units = static_cast<int>(positions / a.unit), grid = units < c.ctas ? units : c.ctas;
    a.share = units / grid;
    a.extra = units % grid;
    a.inv_stages = iq::detail::divider(stages);
    a.done = static_cast<int*>(c.work);
    a.parts = c.work ? reinterpret_cast<float*>(static_cast<std::uint8_t*>(c.work) + kCounterBytes) : nullptr;
    a.trigger_first = c.early_trigger || !pdl;
    return sm120_v3::launch(prompt_matrix_bf16<Sink>, dim3(static_cast<unsigned>(grid)), dim3(kBfThreads), 2 * sizeof(BfSlot) + 16, stream, pdl, a, sink);
}
inline cudaError_t launch_heads_bf16(const GroupedGemv<ActQ16>& g, const Heads& h, const MatrixConfig& c, cudaStream_t stream, bool pdl) {
    if (!g.y || h.count < 1 || (h.y_row != 0 && h.y_row < g.N)) return cudaErrorInvalidValue;
    return launch_heads_bf16_to(g, h, StoreFp32{g.y, h.y_row ? h.y_row : g.N, g.N / h.count}, c, stream, pdl);
}
inline cudaError_t launch_matrix_bf16(const GroupedGemv<ActQ16>& g, const MatrixConfig& c, cudaStream_t stream, bool pdl) { return launch_heads_bf16(g, Heads{}, c, stream, pdl); }
// The call of the first version: whole tiles, no work buffer.
inline cudaError_t launch_matrix_bf16(const GroupedGemv<ActQ16>& g, const Card& card, cudaStream_t stream, bool pdl, bool early_trigger = false) {
    MatrixConfig c = default_bf16_config(card);
    c.early_trigger = early_trigger;
    return launch_heads_bf16(g, Heads{}, c, stream, pdl);
}}  // namespace strata::cuda::sm120_v3::prompt
