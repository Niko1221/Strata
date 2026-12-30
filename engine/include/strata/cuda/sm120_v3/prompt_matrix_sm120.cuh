#pragma once
// prompt_matrix_sm120.cuh ? one packed weight matrix times a prompt block of M activation rows (ActQ16) on Blackwell:  y[m][n] = sum_k x[m][k] W[n][k].
// Q5_K, Q4_K, IQ4_XS, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S; the weights stay as they are in the file.
//
//   prompt::MatrixConfig c = prompt::default_matrix_config(card, M, N, K);
//   c.work = workspace;  c.work_size = bytes;            // matrix_work_bytes(ctas) bytes of device memory, zeroed ONCE; one buffer serves all launches of a stream in turn, whatever their shapes
//   GroupedGemv<ActQ16> g{};  g.dense = weights;  g.x = {q, meta};  g.y = y;  g.M = M;  g.N = N;  g.K = K;
//   cudaError_t e = prompt::launch_matrix<prompt::Format::kQ5_K>(g, prompt::Book{}, c, stream, /*pdl=*/true);        // IQ formats: prompt::book_of(...)
//
// CONTRACT
//   K is a multiple of 256. Weights, x.q and x.meta start at multiples of 16 bytes; the weights are readable up to the next multiple of 16 bytes after their end.
//   PDL: weights and tables are read before the wait, so the kernel in front must not write them; x is read, y and work are written after it. The trigger comes
//   after wait and fence. early_trigger: only if every later kernel reads what the kernel in front of this one wrote after its own wait.
//   The results do not depend on timing: they are the same bits in every run with the same configuration.
//
// HOW IT WORKS
//   The output is cut into tiles of 256 rows x 64 tokens (prompt_core_sm120.cuh). All stages of all tiles form one sequence, and every block takes an equal part of it, so
//   all SMs finish together. A block that holds only a part of a tile stores its sums in `work`; whoever finishes the last part adds the parts in order.
#include "prompt_core_sm120.cuh"

namespace strata::cuda::sm120_v3::prompt {

namespace detail {
struct MatrixArgs {
    Tables tab;
    const std::uint8_t* weights;
    ActQ16 x;
    float* y;
    float* parts;  // [2 * block + (0: its first tile, 1: its last)][kRows * kTokens]
    int* done;     // [tile][warp] stages that are in `parts`
    std::uint32_t row_bytes;
    int M, N, K, stages, token_tiles;
    int heads, tiles_per_head, x_head;  // N rows are heads * tiles_per_head tiles; head h reads the columns h * x_head .. h * x_head + K - 1 of a row of x
    std::uint32_t inv_tiles_per_head;
    int share, extra;  // block i takes stages cut(i) .. cut(i + 1) - 1 of the sequence, cut(i) = i * share + min(i, extra)
    std::uint32_t inv_stages, inv_token_tiles;
    bool trigger_first;
};

struct Piece {  // stages s0 .. s1 - 1 of a tile
    int tile, s0, s1, m0, n0, tokens;  // tokens: valid ones in the tile
};

template <class F>
__global__ __launch_bounds__(kThreads, 1) void prompt_matrix(const __grid_constant__ MatrixArgs a) {
    using L = Layout<F>;
    extern __shared__ __align__(16) std::uint8_t sm[];
    if (a.trigger_first) pdl_trigger();
    const int tid = threadIdx.x;
    const auto cut = [&](int i) { return i * a.share + min(i, a.extra); };
    const auto make_piece = [&](int i) {
        const int c0 = cut(static_cast<int>(blockIdx.x)), c1 = cut(static_cast<int>(blockIdx.x) + 1);
        const int tile = div_any(c0, a.inv_stages, a.stages) + i, base = tile * a.stages, r = div_any(tile, a.inv_token_tiles, a.token_tiles), m0 = (tile - r * a.token_tiles) * kTokens;
        return Piece{tile, max(c0 - base, 0), min(c1 - base, a.stages), m0, r * kRows, min(kTokens, a.M - m0)};
    };
    const auto first_row = [&](const Piece& p) { return min(p.n0 + kWarpRows * (thread_index() >> 5), a.N - 1); };
    const auto from = [&](const Piece& p, int stage) { return static_cast<std::uint32_t>(first_row(p)) * a.row_bytes + static_cast<std::uint32_t>(stage / L::kStages * F::kBytes); };

    Piece cur = make_piece(0), nxt = make_piece(1);
    Packed<F> packed;
    Slice<F, false> x;
    // The last warp waits, fences and triggers before it loads anything: the fence waits for the loads of its own warp.
    if (tid >> 5 == kWarps - 1) {
        if (a.trigger_first) pdl_wait();
        else pdl_wait_fence_trigger();
    }
    packed.load(a.weights, nullptr, from(cur, cur.s0), a.N - 1 - first_row(cur), a.row_bytes, 0, true);
    load_tables<F>(sm, a.tab, tid, kThreads);
    if (tid < 2 * L::kSlots) mbar_init(sm + L::kBarriers + 8 * tid);
    if (tid >> 5 != kWarps - 1) pdl_wait();
    __syncthreads();

    // x is loaded two stages ahead of the products. left: stages of the piece that x is in; next_piece: x goes to this block's next piece after it.
    int left = cur.s1 - cur.s0;
    const auto aim = [&](const Piece& p) {
#pragma unroll
        for (int j = 0; j < kPieces; ++j) x.aim(j, p.m0 + min((thread_index() >> 3) + j * (kThreads / 8), p.tokens - 1), a.heads * a.x_head, p.s0 + div_any(p.n0 / kRows, a.inv_tiles_per_head, a.tiles_per_head) * (a.x_head / 64));
    };
    const auto load_x = [&](const Piece& then) {  // false: this block has no further stage
        if (left == 0) {
            if (then.s0 >= then.s1) return false;
            left = then.s1 - then.s0;
            aim(then);
        }
        --left;
        x.load(a.x);
        return true;
    };
    aim(cur);
    Ring<F> ring;
    load_x(nxt);
    x.put(sm, 0);
    ring.filled(sm);
    bool more = load_x(nxt);

    Sums sum;
#pragma unroll 1
    for (int i = 0;; ++i) {
        const int groups = (cur.tokens + 7) >> 3;
        Heads<F> heads;
        sum.clear();
#pragma unroll 1
        for (int s = cur.s0; s < cur.s1; ++s) {
            const int q = s & (L::kStages - 1);
            if (more) {
                const Ring<F> r = ring.next();
                r.wait_free(sm);
                x.put(sm, r.slot);
                r.filled(sm);
                more = load_x(nxt);
            }
            if (q == 0 || s == cur.s0) {
                packed.put(sm);
                __syncwarp();
                heads.read(sm, false, from(cur, s), a.N - 1 - first_row(cur), a.row_bytes, a.tab.unit);
            }
            const int ahead = s - q + L::kStages, part = min(q, s - cur.s0);  // the next block replaces this one at stage `ahead` or at the end of the piece
            const bool rest = s + 1 == cur.s1 || q == L::kStages - 1;
            if (ahead < cur.s1) packed.load(a.weights, nullptr, from(cur, ahead), a.N - 1 - first_row(cur), a.row_bytes, part, rest);
            else if (nxt.s0 < nxt.s1) packed.load(a.weights, nullptr, from(nxt, nxt.s0), a.N - 1 - first_row(nxt), a.row_bytes, part, rest);
            decode_stage<F>(sm, heads, q, a.tab.level);
            ring.wait_full(sm);
            __syncwarp();
            multiply_stage<F>(sm, sum, groups, ring.slot);
            ring.done(sm);
            ring = ring.next();
        }

        bool store = true;
        const int id = thread_index(), lane = id & 31, warp = id >> 5, count = cur.s1 - cur.s0;
        if (count < a.stages) {  // a part of a tile: every warp settles its own rows
            const int me = static_cast<int>(blockIdx.x), base = cur.tile * a.stages;
            const auto part_of = [&](int block) { return a.parts + static_cast<std::size_t>(2 * block + (cut(block) >= base ? 0 : 1)) * kPartFloats + (warp * kTiles * kGroups * 4) * 32 + lane; };
            float* mine = part_of(me);
#pragma unroll
            for (int j = 0; j < kTiles * kGroups * 4; ++j)
                if ((j >> 2) % kGroups < groups) mine[32 * j] = sum.v[(j >> 2) / kGroups][(j >> 2) % kGroups][j & 3];
            __threadfence();
            __syncwarp();
            int last = 0;
            if (lane == 0) {
                int* done = a.done + cur.tile * kWarps + warp;
                last = atomicAdd(done, count) + count == a.stages;
                if (last) *done = 0;
                __threadfence();
            }
            store = __shfl_sync(0xFFFFFFFFu, last, 0) != 0;
            if (store) {
                int first = me;
                while (cut(first) > base) --first;
#pragma unroll 1
                for (int b = first; cut(b) < base + a.stages; ++b) {
                    const float* p = part_of(b);
#pragma unroll
                    for (int k = 0; k < kTiles * kGroups * 4; k += 16) {
                        float v[16];  // 16 loads under way together. Groups without tokens hold garbage that nobody stores
#pragma unroll
                        for (int j = 0; j < 16; ++j) asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v[j]) : "l"(p + 32 * (k + j)));
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            float& to = sum.v[((k + j) >> 2) / kGroups][((k + j) >> 2) % kGroups][j & 3];
                            to = b == first ? v[j] : to + v[j];
                        }
                    }
                }
            }
        }
        if (store) {
            const int t = 2 * (lane & 3), n = cur.n0 + kWarpRows * warp + (lane >> 2);
            float* to = a.y + static_cast<std::size_t>(cur.m0 + t) * a.N + n;
#pragma unroll
            for (int c = 0; c < kGroups; ++c) {
                __syncwarp();  // group by group: all addresses at once would not fit into the registers
#pragma unroll
                for (int j = 0; j < kTiles * 4; ++j)
                    if (8 * c + t + (j & 1) < cur.tokens && n + 8 * (j >> 1) < a.N) to[(j & 1 ? a.N : 0) + 8 * (j >> 1)] = sum.v[j >> 2][c][j & 3];
                to += static_cast<std::size_t>(8) * a.N;
            }
        }
        if (nxt.s0 >= nxt.s1) break;
        cur = nxt;
        nxt = make_piece(i + 2);
    }
}
}  // namespace detail


// Returns cudaErrorInvalidValue, and launches nothing, for a shape, an alignment or a configuration that the kernel cannot run.
namespace detail {
template <class D>
inline cudaError_t launch_heads_as(const GroupedGemv<ActQ16>& g, int heads, int x_head, const Book& book, const MatrixConfig& c, cudaStream_t stream, bool pdl) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (g.sum || bad(g.dense) || bad(g.x.q) || bad(g.x.meta) || !g.y || g.M < 1 || g.N < 1 || heads < 1 || x_head < g.K || (heads > 1 && x_head % 64 != 0) || g.N % heads != 0 || (heads > 1 && g.N / heads % kRows != 0) || g.K < D::kCols || g.K % D::kCols != 0 || c.ctas < 1 || !c.work || !tables_ok<D>(book)) return cudaErrorInvalidValue;
    MatrixArgs a{};
    a.tab = make_tables<D>(book);
    a.weights = g.dense;
    a.x = g.x;
    a.y = g.y;
    a.M = g.M;
    a.N = g.N;
    a.K = g.K;
    a.row_bytes = static_cast<std::uint32_t>(g.K / D::kCols * D::kBytes);
    a.stages = g.K / 64;
    a.heads = heads;
    a.x_head = x_head;
    a.tiles_per_head = heads > 1 ? g.N / heads / kRows : (g.N + kRows - 1) / kRows;
    a.inv_tiles_per_head = divider(a.tiles_per_head);
    a.token_tiles = (g.M + kTokens - 1) / kTokens;
    const long long tiles = static_cast<long long>(a.token_tiles) * ((g.N + kRows - 1) / kRows), all = tiles * a.stages;
    if (tiles > kMaxTiles || c.work_size < matrix_work_bytes(c.ctas)) return cudaErrorInvalidValue;
    if (all > 0x3FFFFFFF || static_cast<unsigned long long>(g.N) * a.row_bytes >> 32 || 2ull * static_cast<unsigned long long>(g.M) * static_cast<unsigned long long>(x_head) * static_cast<unsigned long long>(heads) >> 32) return cudaErrorInvalidValue;
    const int grid = all < c.ctas ? static_cast<int>(all) : c.ctas;
    a.share = static_cast<int>(all) / grid;
    a.extra = static_cast<int>(all) % grid;
    a.inv_stages = divider(a.stages);
    a.inv_token_tiles = divider(a.token_tiles);
    a.done = static_cast<int*>(c.work);
    a.parts = reinterpret_cast<float*>(static_cast<std::uint8_t*>(c.work) + kCounterBytes);
    a.trigger_first = c.early_trigger || !pdl;
    return sm120_v3::launch(prompt_matrix<D>, dim3(static_cast<unsigned>(grid)), dim3(kThreads), static_cast<std::size_t>(Layout<D>::kEnd), stream, pdl, a);
}
}  // namespace detail

template <Format F>
inline cudaError_t launch_matrix(const GroupedGemv<ActQ16>& g, const Book& book, const MatrixConfig& c, cudaStream_t stream, bool pdl) {
    if (g.K % 256 != 0) return cudaErrorInvalidValue;
    return detail::launch_heads_as<typename CodecOf<F>::type>(g, 1, g.K, book, c, stream, pdl);
}
// One Q8_0 matrix per head, each with a part of x of its own (Hy4.1: attn_k_b 512 x 192, attn_v_b 256 x 512):
//   y[m][h * n1 + n] = sum over k < K of x[m][h * x_head + k] * W_h[n][k],  n1 = N / heads
// g: dense = the matrices of all heads one behind the other without gaps, N = heads * n1 with n1 a multiple of 256, K = columns of ONE head, a multiple of 64; x has rows of heads * x_head values.
// x_head: 0 = K. Larger, a multiple of 64: the head skips the rest of its part of x. So attn_k_b can read the first 192 of the 256 values per head that attn_q_b makes.
inline cudaError_t launch_heads_q80(const GroupedGemv<ActQ16>& g, int heads, const MatrixConfig& c, cudaStream_t stream, bool pdl, int x_head = 0) {
    const int own = x_head > 0 ? x_head : g.K;
    return g.K % 128 == 0 ? detail::launch_heads_as<detail::Q80>(g, heads, own, {}, c, stream, pdl) : detail::launch_heads_as<detail::Q80Short>(g, heads, own, {}, c, stream, pdl);
}}  // namespace strata::cuda::sm120_v3::prompt
