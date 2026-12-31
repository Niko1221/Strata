#pragma once
// prompt_experts_sm120.cuh — all routed experts of one layer for a prompt block of M tokens on Blackwell. x and the activations between the products are ActQ16.
//
//   Qwen4 (SiLU(gate x) * (up x), then down):                         NemoChonk (max(0, 16 tanh(up x / 16))^2, then down):
//     1. launch_block_list(ids, gates, M, k, E, list, ...)              the same
//     2. launch_expert_up<Fmt, Act::kSwiGlu>(p, ...)                    launch_expert_up<Fmt, Act::kSoftClampedSquare>(p, ...)
//     3. launch_expert_down<FmtDown>(p, ...)                            the same
//     4. launch_expert_sum(p, ...)                                      the same:  y[m][n] = sum over j = 0 .. k-1 of gate * (row of pair_of[m * k + j])
//   Hy4.1: Act::kClampedSwiGlu with p.limit = 10:  g = min(gate x, limit),  u = clamp(up x, -limit, limit),  h = SiLU(g) * u.
//   prompt_list_sm120.cuh describes the list. ExpertBlock p names all buffers; the comments there give their sizes.
//
// CONTRACT
//   Weights: every expert matrix starts at a multiple of 16 bytes and is readable up to the next multiple of 16 bytes after its end. ptr tables hold one address per expert.
//   K and H are multiples of 256 and 512; H and N multiples of 256 (kSwiGlu: H a multiple of 128).
//   h.meta[].sum is left at 0: the down kernel computes these sums itself.
//   PDL: everything is read after the wait; the trigger comes after wait and fence.
//   The results do not depend on which block did what, and are the same bits in every run.
//
// HOW IT WORKS
//   A job is one tile of prompt_core_sm120.cuh: 256 weight rows (128 of gate and 128 of up) times one chunk of at most 64 tokens of one expert. The chunks are sorted, those
//   with the most tokens first, and dealt out to the blocks back and forth (0 .. G-1, G-1 .. 0, ...), so that every block gets about the same work. Every second block
//   starts with its smallest job: large jobs are limited by the tensor cores and small ones by the memory, so both kinds should run at the same time.
#include "prompt_core_sm120.cuh"
#include "prompt_list_sm120.cuh"

namespace strata::cuda::sm120_v3::prompt {

enum class Act : std::uint8_t { kSwiGlu, kSoftClampedSquare, kClampedSwiGlu };

struct ExpertBlock {
    const void* list = nullptr;                    // block_list_bytes(M * k, E)
    const std::uint8_t* const* gate = nullptr;     // [E] matrices of H x K; kSwiGlu only
    const std::uint8_t* const* up = nullptr;       // [E] matrices of H x K
    const std::uint8_t* const* down = nullptr;     // [E] matrices of N x H
    ActQ16 x{};                                    // [M][K]
    std::int16_t* h = nullptr;                     // [M * k][H]
    Q81Meta* h_meta = nullptr;                     // [M * k][H / 32]
    float* rows = nullptr;                         // [M * k][N]
    float* y = nullptr;                            // [M][N]
    int M = 0, k = 0, E = 0, K = 0, H = 0, N = 0;
    float limit = 0.0f;                            // kClampedSwiGlu only: above 0
};
struct ExpertConfig {
    int ctas = 0;  // blocks of 8 warps, normally the SM count
    bool early_trigger = false;
};
inline ExpertConfig default_expert_config(const Card& card) {
    ExpertConfig c;
    c.ctas = card.sm_count;
    return c;
}

namespace detail {
struct ExpertArgs {
    Tables tab;
    const void* list;
    const std::uint8_t* const* first;   // gate, or the only matrix
    const std::uint8_t* const* second;  // up
    ActQ16 x;
    std::int16_t* h;
    Q81Meta* h_meta;
    float* rows;
    int S, E, N, K, stages, parts;  // N: outputs; parts: jobs per chunk
    std::uint32_t row_bytes, inv_parts, inv_grid;
    float limit;
    bool trigger_first;
};
enum class Job { kSwiGlu, kSquare, kPlain, kClamped };

struct Task {  // one job as a thread sees it
    const std::uint8_t *w0, *w1;
    int tokens, first, n0;  // tokens = 0: no such job. n0: first output of the block
    int row[kPieces];       // x rows of the tokens whose x this thread loads
};
struct Now { const std::uint8_t *w0, *w1; int tokens, first, n0, zero; };  // the job under work, one copy per warp in shared memory to save registers
constexpr int kNowBytes = sizeof(Now), kTops = kWarps * kTokens * 4;  // bytes: [warp][token] largest value of a token in the warp's rows

template <class F, Job kJob>
__global__ __launch_bounds__(kThreads, 1) void prompt_experts(const __grid_constant__ ExpertArgs a) {
    using L = Layout<F>;
    constexpr bool kTwo = kJob == Job::kSwiGlu || kJob == Job::kClamped, kOwnX = kJob == Job::kPlain;
    constexpr int kOutputs = kTwo ? kRows / 2 : kRows, kWarpOutputs = kOutputs / kWarps, kTeam = kOwnX ? 1 : 32 / kWarpOutputs;  // outputs per block and warp; warps that round 32 outputs together
    constexpr int kNowAt = L::kEnd, kTopsAt = kNowAt + kNowBytes * kWarps, kTeamsAt = kTopsAt + kTops;
    extern __shared__ __align__(16) std::uint8_t sm[];
    if (a.trigger_first) pdl_trigger();
    const int tid = threadIdx.x;
    if (tid >> 5 == kWarps - 1) {
        if (a.trigger_first) pdl_wait();
        else pdl_wait_fence_trigger();
    } else {
        load_tables<F>(sm, a.tab, tid, kThreads - 32);
        if (tid < 2 * L::kSlots) mbar_init(sm + L::kBarriers + 8 * tid);
        if (kTeam > 1 && tid < kWarps / kTeam) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(sm + kTeamsAt + 8 * tid)), "r"(kTeam) : "memory");
        pdl_wait();
    }

    // The jobs of this block. The list entry of a job is loaded one job before everything that depends on it, so that nobody waits for either.
    const BlockList list(a.list, a.S, a.E);
    const int me = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
    const auto place = [&](int round) { return round & 1 ? grid - 1 - me : me; };
    const int jobs = list.head->chunks * a.parts, full = div_any(jobs, a.inv_grid, grid), mine = full + (place(full) < jobs - full * grid ? 1 : 0);
    const auto job_of = [&](int i) {
        const int round = me & 1 ? mine - 1 - i : i;
        return round * grid + place(round);
    };
    const auto entry_of = [&](int i) { return i < mine ? load_stream16(list.chunk + div_any(job_of(i), a.inv_parts, a.parts)) : make_uint4(0u, 0u, 0u, 0u); };
    const auto task_of = [&](int i, const uint4& e) {
        Task t{nullptr, nullptr, 0, 0, 0, {}};
        if (i >= mine) return t;
        const int job = job_of(i);
        t.first = static_cast<int>(e.y);
        t.tokens = static_cast<int>(e.z);
        t.n0 = (job - div_any(job, a.inv_parts, a.parts) * a.parts) * kOutputs;
        t.w0 = a.first[e.x];
        if (kTwo) t.w1 = a.second[e.x];
#pragma unroll
        for (int j = 0; j < kPieces; ++j) {
            const int p = t.first + min((thread_index() >> 3) + j * (kThreads / 8), t.tokens - 1);
            t.row[j] = kOwnX ? p : static_cast<int>(list.pair[p].token);
        }
        return t;
    };
    if (mine == 0) return;
    uint4 e0 = entry_of(0), entry = entry_of(1);
    Task nxt = task_of(0, e0);
    volatile Now& now = reinterpret_cast<volatile Now*>(sm + kNowAt)[tid >> 5];
    const auto start = [&](const Task& t) {
        if ((thread_index() & 31) == 0) {
            now.w0 = t.w0;
            now.w1 = t.w1;
            now.tokens = t.tokens;
            now.first = t.first;
            now.n0 = t.n0;
        }
        __syncwarp();
    };
    const auto from = [&](int n0, int stage) { return static_cast<std::uint32_t>(n0 + kWarpOutputs * (thread_index() >> 5)) * a.row_bytes + static_cast<std::uint32_t>(stage / L::kStages * F::kBytes); };

    Packed<F> packed;
    packed.load(nxt.w0, kTwo ? nxt.w1 : nullptr, from(nxt.n0, 0), kWarpRows - 1, a.row_bytes, 0, true);
    __syncthreads();
    // x is loaded two stages ahead of the products. left: stages of the job that x is in.
    Slice<F, kOwnX> x;
    int left = a.stages;
    const auto aim = [&](const Task& t) {
#pragma unroll
        for (int j = 0; j < kPieces; ++j) x.aim(j, t.row[j], a.K, 0);
    };
    const auto load_x = [&](const Task& then) {  // false: this block has no further stage
        if (left == 0) {
            if (then.tokens == 0) return false;
            left = a.stages;
            aim(then);
        }
        --left;
        x.load(a.x);
        return true;
    };
    aim(nxt);
    start(nxt);
    nxt = task_of(1, entry);
    Ring<F> ring;
    load_x(nxt);
    x.put(sm, 0);
    ring.filled(sm);
    bool more = load_x(nxt);

    Sums sum;
#pragma unroll 1
    for (int i = 0;; ++i) {
        entry = entry_of(i + 2);
        const int groups = (now.tokens + 7) >> 3;
        Heads<F> heads;
        sum.clear();
#pragma unroll 1
        for (int s = 0; s < a.stages; ++s) {
            const int q = s & (L::kStages - 1);
            if (more) {
                const Ring<F> r = ring.next();
                r.wait_free(sm);
                x.put(sm, r.slot);
                r.filled(sm);
                more = load_x(nxt);
            }
            if (q == 0) {
                packed.put(sm);
                __syncwarp();
                heads.read(sm, kTwo, from(now.n0, s), kWarpRows - 1, a.row_bytes, a.tab.unit);
            }
            if (s - q + L::kStages < a.stages) packed.load(now.w0, kTwo ? now.w1 : nullptr, from(now.n0, s + L::kStages), kWarpRows - 1, a.row_bytes, q, false);
            else if (nxt.tokens > 0) packed.load(nxt.w0, kTwo ? nxt.w1 : nullptr, from(nxt.n0, 0), kWarpRows - 1, a.row_bytes, q, false);
            decode_stage<F>(sm, heads, q, a.tab.level);
            ring.wait_full(sm);
            __syncwarp();
            multiply_stage<F>(sm, sum, groups, ring.slot);
            ring.done(sm);
            ring = ring.next();
        }

        const int id = thread_index(), lane = id & 31, warp = id >> 5, t = 2 * (lane & 3), grp = lane >> 2;
        const int first = now.first, tokens = now.tokens, n = now.n0 + kWarpOutputs * warp + grp;
        if constexpr (kJob == Job::kPlain) {
            float* to = a.rows + static_cast<std::size_t>(first + t) * a.N + n;
#pragma unroll
            for (int c = 0; c < kGroups; ++c) {
                __syncwarp();  // group by group: all addresses at once would not fit into the registers
#pragma unroll
                for (int j = 0; j < kTiles * 4; ++j)
                    if (8 * c + t + (j & 1) < tokens) to[(j & 1 ? a.N : 0) + 8 * (j >> 1)] = sum.v[j >> 2][c][j & 3];
                to += static_cast<std::size_t>(8) * a.N;
            }
        } else {
            // The activation. A lane holds outputs n + 8 r, r < kOwn, of every token; kSwiGlu: rows grp of tile a are gate rows, rows grp + 8 the same rows of up.
            // The rounding needs the largest of 32 outputs of a token. kSwiGlu: two warps share them.
            constexpr int kOwn = kWarpOutputs / 8;
            const int team = warp / kTeam, member = warp % kTeam;
            float* tops = reinterpret_cast<float*>(sm + kTopsAt) + team * kTeam * kTokens;
            std::int16_t* to = a.h + static_cast<std::size_t>(first + t) * a.N + n;
            Q81Meta* meta = a.h_meta + static_cast<std::size_t>(first + t) * (a.N >> 5) + (n >> 5);
            const auto over_rows = [](float most) {
#pragma unroll
                for (int b = 4; b < 32; b *= 2) most = fmaxf(most, __shfl_xor_sync(0xFFFFFFFFu, most, b));
                return most;
            };
            const auto round = [&](const float (&h)[kOwn], float most, int j) {
                const float scale = most * (1.0f / 32767.0f);
                const bool zero = !(scale > 1.2e-38f);  // all zero, or so small that 1 / scale overflows
                const float inv = zero ? 0.0f : 32767.0f / most;
#pragma unroll
                for (int r = 0; r < kOwn; ++r) to[(j ? a.N : 0) + 8 * r] = static_cast<std::int16_t>(max(-32767, min(32767, round_to_int(h[r] * inv))));
                if (grp == 0 && member == 0) *reinterpret_cast<uint2*>(meta + (j ? a.N >> 5 : 0)) = make_uint2(__float_as_uint(zero ? 0.0f : scale), 0u);
            };
            if constexpr (kTwo) {
#pragma unroll
                for (int c = 0; c < kGroups; ++c) {
                    if (c >= groups) break;
                    __syncwarp();
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float most = 0.0f;
#pragma unroll
                        for (int r = 0; r < kOwn; ++r) {
                            float g = sum.v[r][c][j], u = sum.v[r][c][2 + j];
                            if constexpr (kJob == Job::kClamped) {
                                g = fminf(g, a.limit);
                                u = fmaxf(fminf(u, a.limit), -a.limit);
                            }
                            sum.v[r][c][j] = g / (1.0f + expf(-g)) * u;
                            most = fmaxf(most, fabsf(sum.v[r][c][j]));
                        }
                        most = over_rows(most);
                        if (grp == 0) tops[member * kTokens + 8 * c + t + j] = most;
                    }
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(sm + kTeamsAt + 8 * team);
                mbar_wait(sm + kTeamsAt + 8 * team, static_cast<std::uint32_t>(i) & 1u);
                __syncwarp();
            }
#pragma unroll
            for (int c = 0; c < kGroups; ++c) {
                if (c >= groups) break;
                __syncwarp();
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float h[kOwn], most = 0.0f;
                    if constexpr (kTwo) {
#pragma unroll
                        for (int r = 0; r < kOwn; ++r) h[r] = sum.v[r][c][j];
#pragma unroll
                        for (int w = 0; w < kTeam; ++w) most = fmaxf(most, tops[w * kTokens + 8 * c + t + j]);
                    } else {
#pragma unroll
                        for (int r = 0; r < kOwn; ++r) {
                            const float v = fmaxf(16.0f * tanhf(sum.v[r >> 1][c][2 * (r & 1) + j] * 0.0625f), 0.0f);
                            h[r] = v * v;
                            most = fmaxf(most, h[r]);
                        }
                        most = over_rows(most);
                    }
                    if (8 * c + t + j < tokens) round(h, most, j);
                }
                to += static_cast<std::size_t>(8) * a.N;
                meta += a.N >> 2;
            }
        }
        if (nxt.tokens == 0) break;
        start(nxt);
        nxt = task_of(i + 2, entry);
    }
}
struct SumArgs {
    const void* list;
    const float* rows;
    float* y;
    int M, k, E, N, segments;  // a segment: the 1024 outputs of a token that a block adds at a time
    std::uint32_t inv_segments;
    bool trigger_first;
};
constexpr int kSumThreads = 256;
template <int kDummy = 0>
__global__ __launch_bounds__(kSumThreads) void prompt_expert_sum(const SumArgs a) {
    if (a.trigger_first) pdl_trigger();
    if (threadIdx.x < 32 && !a.trigger_first) pdl_wait_fence_trigger();
    else pdl_wait();
    const BlockList list(a.list, a.M * a.k, a.E);
#pragma unroll 1
    for (int i = blockIdx.x; i < a.M * a.segments; i += gridDim.x) {
        const int m = div_any(i, a.inv_segments, a.segments), at = (i - m * a.segments) * 4 * kSumThreads + 4 * threadIdx.x;
        if (at >= a.N) continue;
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
        for (int j = 0; j < a.k; j += 4) {
            uint4 r[4];
            float g[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int p = j + c < a.k ? list.pair_of[m * a.k + j + c] : -1;
                g[c] = p < 0 ? 0.0f : list.pair[p].gate;
                r[c] = p < 0 ? make_uint4(0u, 0u, 0u, 0u) : load_stream16(a.rows + static_cast<std::size_t>(p) * a.N + at);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                y.x = fmaf(g[c], __uint_as_float(r[c].x), y.x);
                y.y = fmaf(g[c], __uint_as_float(r[c].y), y.y);
                y.z = fmaf(g[c], __uint_as_float(r[c].z), y.z);
                y.w = fmaf(g[c], __uint_as_float(r[c].w), y.w);
            }
        }
        *reinterpret_cast<float4*>(a.y + static_cast<std::size_t>(m) * a.N + at) = y;
    }
}

template <class D>
inline ExpertArgs expert_args(const ExpertBlock& p, const Book& book, const ExpertConfig& c, int N, int K, int outputs, bool pdl) {
    ExpertArgs a{};
    a.tab = make_tables<D>(book);
    a.list = p.list;
    a.h = p.h;
    a.h_meta = p.h_meta;
    a.rows = p.rows;
    a.S = p.M * p.k;
    a.E = p.E;
    a.N = N;
    a.K = K;
    a.stages = K / 64;
    a.parts = N / outputs;
    a.inv_parts = divider(a.parts);
    a.inv_grid = divider(c.ctas);
    a.row_bytes = static_cast<std::uint32_t>(K / D::kCols * D::kBytes);
    a.trigger_first = c.early_trigger || !pdl;
    return a;
}
inline bool not16(const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; }
inline bool bad_block(const ExpertBlock& p, const ExpertConfig& c) {
    return not16(p.list) || p.M < 1 || p.k < 1 || p.M > kMaxListTokens || p.M * p.k > kMaxListPairs || p.E < 1 || p.E > kMaxListExperts || c.ctas < 1;
}
template <class F, Job kJob> constexpr int expert_smem() { return Layout<F>::kEnd + kNowBytes * kWarps + (kJob == Job::kPlain ? 0 : kTops + 64); }
}  // namespace detail

// All launches return cudaErrorInvalidValue, and launch nothing, for shapes, alignments or missing buffers that the kernels cannot run with.
// Gate and up (kSwiGlu) or up alone, the activation, and the rounding to ActQ16: h[p] of every pair p.
template <Format F, Act kAct>
inline cudaError_t launch_expert_up(const ExpertBlock& p, const Book& book, const ExpertConfig& c, cudaStream_t stream, bool pdl) {
    using D = typename CodecOf<F>::type;
    using namespace detail;
    constexpr Job kJob = kAct == Act::kSwiGlu ? Job::kSwiGlu : kAct == Act::kClampedSwiGlu ? Job::kClamped : Job::kSquare;
    constexpr int kOutputs = kJob == Job::kSquare ? kRows : kRows / 2;
    if (bad_block(p, c) || not16(p.x.q) || not16(p.x.meta) || not16(p.h) || not16(p.h_meta) || !p.up || (kJob != Job::kSquare && !p.gate) || (kJob == Job::kClamped && !(p.limit > 0.0f)) || p.K < 512 || p.K % 256 != 0 || p.H < kOutputs || p.H % kOutputs != 0 || !tables_ok<D>(book))
        return cudaErrorInvalidValue;
    ExpertArgs a = expert_args<D>(p, book, c, p.H, p.K, kOutputs, pdl);
    a.limit = p.limit;
    a.first = kJob == Job::kSquare ? p.up : p.gate;
    a.second = p.up;
    a.x = p.x;
    return sm120_v3::launch(prompt_experts<D, kJob>, dim3(static_cast<unsigned>(c.ctas)), dim3(kThreads), static_cast<std::size_t>(expert_smem<D, kJob>()), stream, pdl, a);
}
// rows[p] = down matrix of pair p's expert times h[p].
template <Format F>
inline cudaError_t launch_expert_down(const ExpertBlock& p, const Book& book, const ExpertConfig& c, cudaStream_t stream, bool pdl) {
    using D = typename CodecOf<F>::type;
    using namespace detail;
    if (bad_block(p, c) || not16(p.h) || not16(p.h_meta) || !p.rows || !p.down || p.H < 512 || p.H % 256 != 0 || p.N < kRows || p.N % kRows != 0 || !tables_ok<D>(book)) return cudaErrorInvalidValue;
    ExpertArgs a = expert_args<D>(p, book, c, p.N, p.H, kRows, pdl);
    a.first = p.down;
    a.x = {p.h, p.h_meta};
    return sm120_v3::launch(prompt_experts<D, Job::kPlain>, dim3(static_cast<unsigned>(c.ctas)), dim3(kThreads), static_cast<std::size_t>(expert_smem<D, Job::kPlain>()), stream, pdl, a);
}
inline cudaError_t launch_expert_sum(const ExpertBlock& p, const ExpertConfig& c, cudaStream_t stream, bool pdl) {
    using namespace detail;
    if (bad_block(p, c) || not16(p.rows) || not16(p.y) || p.N < 4 || p.N % 4 != 0) return cudaErrorInvalidValue;
    SumArgs a{};
    a.list = p.list;
    a.rows = p.rows;
    a.y = p.y;
    a.M = p.M;
    a.k = p.k;
    a.E = p.E;
    a.N = p.N;
    a.segments = (p.N + 4 * kSumThreads - 1) / (4 * kSumThreads);
    a.inv_segments = divider(a.segments);
    a.trigger_first = c.early_trigger || !pdl;
    const int all = p.M * a.segments, grid = 4 * c.ctas;
    return sm120_v3::launch(prompt_expert_sum<>, dim3(static_cast<unsigned>(all < grid ? all : grid)), dim3(kSumThreads), 0, stream, pdl, a);
}
}  // namespace strata::cuda::sm120_v3::prompt