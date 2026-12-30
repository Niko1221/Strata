#pragma once
// linear_attention_prefill_sm120.cuh — prompt blocks for the linear attention layers of linear_attention_sm120.cuh (same State, Weights, Input, Output).
//
//   prefill<Gdn>(weights, st, in, out, scratch, M, default_prefill_config<Gdn>(card), stream, pdl);     // M = 1 .. any number of tokens
//   scratch: prefill_scratch_bytes<Gdn>(config) bytes, 256-byte aligned, no content to keep; one buffer serves all layers.
//
// Takes over from any state that decode() left (also with pending tokens) and hands a state back that decode() continues: all M tokens are final, so the
// next step has to run at position pos + M (StepState.advance = M). A prompt block cannot be rolled back. Rows behind the last token are never read.
//
// How it works. The rows of the state are independent, so a block of rows runs over all tokens and keeps its state in registers. Chunks of kChunk tokens hold
// 32 vectors: keys k_i and queries q_m. For a row s of the state before the chunk, with D = vector . s:
//   y_i = v_i - a_i D(k_i)            v: convolved values, a: decay since the start of the chunk
//   o_m = a_m D(q_m) + sum_i y_i g_im           s_new = a_last s + sum_i y_i k'_i
// g and k' depend only on keys, queries and gates. They follow from the inverse of a small triangular matrix, once per head and chunk (coef_kernel).
// Launches per sub-block of Config.block tokens: gates | keys, queries and coefficients | rows | output norm.
//
// PDL: every kernel waits before it reads anything that a kernel writes, and triggers after its wait (a checkpoint).

#include "linear_attention_sm120.cuh"

#include <cstddef>

namespace strata::cuda::sm120_v3::linear_attention {

template <class S> inline constexpr int kChunk = 32 / (S::kUpdates + 1);  // tokens per chunk: 16 Gdn, 8 Gdp
template <class S> inline constexpr int kPack = kChunk<S> * S::kUpdates * (S::kKey + kChunk<S>) + 32;

struct PrefillConfig {
    int block = 512;                   // tokens per sub-block, a multiple of 16; bounds the scratch memory
    int rows = 32;                     // state rows per block of the row kernel: 32 (8 per warp) or 16 (two warps share 8 rows), always 4 warps
    int chunk_step = 16;               // the coefficient kernel runs kKeyHeads * chunk_step blocks, each on every chunk_step-th chunk
};

struct PrefillScratch {
    float* unit;   // [chunks][kKeyHeads][32][kKey]: normalised keys and queries; per token its keys, then its query
    float* fade;   // [tokens][kHeads]: alpha - 1
    float* beta;   // [tokens][kUpdates][kHeads]
    float* pack;   // [chunks][kHeads][kPack]: k' [updates of a chunk][kKey], g [updates of a chunk][kChunk], a [32] (the last entry: decay over the whole chunk, minus one)
    float* o;      // [tokens][kOutDim]
};

template <class S>
inline std::size_t bind_prefill_scratch(PrefillScratch* s, void* memory, const PrefillConfig& c) {
    constexpr std::size_t R = S::kUpdates;
    const std::size_t tokens = static_cast<std::size_t>(c.block), chunks = tokens / kChunk<S>;
    const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(memory);
    std::uintptr_t at = first;
    const auto take = [&at](float** p, std::size_t count) {
        *p = reinterpret_cast<float*>(at);
        at += align256(count * 4);
    };
    take(&s->unit, tokens * (R + 1) * kQueryDim<S>);
    take(&s->fade, tokens * S::kHeads);
    take(&s->beta, tokens * R * S::kHeads);
    take(&s->pack, chunks * S::kHeads * kPack<S>);
    take(&s->o, tokens * kOutDim<S>);
    return static_cast<std::size_t>(at - first);
}
template <class S>
inline std::size_t prefill_scratch_bytes(const PrefillConfig& c) {
    PrefillScratch s{};
    return bind_prefill_scratch<S>(&s, nullptr, c);
}

namespace detail {

// One warp waits, fences and triggers; the others only wait.
__device__ __forceinline__ void checkpoint_start() {
    if (threadIdx.x < 32) {
        pdl_wait_fence_trigger();
    } else {
        pdl_wait();
    }
}
__device__ __forceinline__ float4 silu4(float4 v) { return make_float4(silu(v.x), silu(v.y), silu(v.z), silu(v.w)); }
__device__ __forceinline__ float4 fma4(float a, float4 b, float4 c) { return make_float4(fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w)); }

// What bounds these kernels (measured, clocks per warp instruction and SM): FMA 0.25, shuffle 2, shared-memory load of 16 bytes per lane 4, the same address in
// all lanes 2.2; shuffles and loads share a pipe. So a lane holds as many of the 128 key elements as the registers allow: every doubling halves the shuffles.

// ---- 1. gates: 4 rows of the weights times 8 tokens per warp. Tokens behind M get alpha = 1 and beta = 0: they change nothing.
template <class S>
__global__ void gate_kernel(Weights wt, Input in, PrefillScratch sc, int M, int done) {
    constexpr int R = S::kUpdates, H = S::kHeads, K = S::kWidth, kGroups = (R + 1) * H / 4;
    checkpoint_start();
    const int lane = threadIdx.x & 31, item = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, m0 = item / kGroups * 8, n0 = item % kGroups * 4;
    float acc[32] = {};
    const std::uint16_t* W = n0 < H ? wt.w_alpha + static_cast<std::size_t>(n0) * K : wt.w_beta + static_cast<std::size_t>(n0 - H) * K;
    if (wt.w_alpha != nullptr) {
#pragma unroll 1
        for (int c = 8 * lane; c < K; c += 256) {
            uint4 q[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) q[n] = *reinterpret_cast<const uint4*>(W + n * K + c);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float* x = in.x.p + static_cast<std::size_t>(done + (m0 + i < M ? m0 + i : M - 1)) * in.x.stride + c;
                const float4 x0 = load4(x), x1 = load4(x + 4);
#pragma unroll
                for (int n = 0; n < 4; ++n) acc[i * 4 + n] = dot8(q[n], x0, x1, acc[i * 4 + n]);
            }
        }
    }
    reduce_scatter<32>(acc, lane);
    const int m = m0 + lane / 4, n = n0 + lane % 4;
    float v = acc[0];
    if (wt.w_alpha == nullptr) {
        const std::size_t at = static_cast<std::size_t>(done + (m < M ? m : M - 1));
        v = n < H ? in.alpha_raw.p[at * in.alpha_raw.stride + n] : in.beta_raw.p[at * in.beta_raw.stride + n - H];
    }
    if (n < H) {
        sc.fade[m * H + n] = m < M ? decay_minus_one(wt.a[n], v + wt.dt[n]) : 0.0f;
    } else {
        sc.beta[m * R * H + n - H] = m < M ? sigmoid(v) : 0.0f;
    }
}

// ---- 2. keys, queries and coefficients. A block belongs to one key head, serves all of its value heads and takes every `step`-th chunk, so that it reads its
// convolution weights once: an SM gets only about 16 bytes per clock out of the L2 cache.
template <class S>
struct CoefShared {
    static constexpr int R = S::kUpdates, B = kChunk<S>, E = B * R, HP = S::kHeads / S::kKeyHeads;
    float4 vec[32][32];
    float gram[E][32];                             // key i times vector v
    float am1[HP][B], beta[HP][E], decay[HP][B][B];  // alpha - 1; decay[m][n]: product of alpha over the tokens n + 1 .. m
    alignas(16) float lower[HP][E][E];             // [i][l]: effect of correction i on update l behind it
    alignas(16) float inv[HP][E][E], inv_end[HP][E][E];  // [i][j]: correction i when only y_j is 1; the same decayed to the end of the chunk
    alignas(16) float to_query[HP][E][B];          // effect of correction i on the output of token m
};

template <class S>
__global__ void coef_kernel(Weights wt, State st, Input in, PrefillScratch sc, int M, int done, int chunks, int step) {
    using Sm = CoefShared<S>;
    constexpr int R = Sm::R, B = Sm::B, E = Sm::E, HP = Sm::HP, H = S::kHeads, P = S::kKeyHeads, DK = S::kKey, W = 4, T = 32 * W;
    constexpr int kQ = kQueryDim<S>, kC = kChannels<S>;
    extern __shared__ __align__(16) unsigned char raw[];
    Sm& sm = *reinterpret_cast<Sm*>(raw);
    checkpoint_start();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, p = blockIdx.x % P, pos = *in.pos + done;

    // convolution: a warp takes one kind of vector and eight tokens of a chunk, a lane four elements
    static_assert((R + 1) * (B / 8) == W);
    const int r = w % (R + 1), t0 = w / (R + 1) * 8;  // r == R: query
    const int ch = (r == R ? 0 : kQ * (1 + r)) + p * DK + 4 * lane, off = (r == R ? 0 : kQ * r) + p * DK + 4 * lane;
    const Rows src = r == R ? in.q : in.k;
    float4 k[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) k[e] = load4(wt.conv + static_cast<std::size_t>(ch + e) * 4);
#pragma unroll 1
    for (int chunk = blockIdx.x / P; chunk < chunks; chunk += step) {
    {
        const int c = lane, m0 = chunk * B + t0;
        float4 u[11];
#pragma unroll
        for (int i = 0; i < 11; ++i) {
            const int m = m0 - 3 + i;
            u[i] = m < 0 ? load4(st.u + static_cast<std::size_t>((pos + m) & st.u_mask) * kC + ch) : load4(src.p + static_cast<std::size_t>(done + (m < M ? m : M - 1)) * src.stride + off);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto one = [](float4 f, float x0, float x1, float x2, float x3) { return silu(fmaf(f.x, x0, fmaf(f.y, x1, fmaf(f.z, x2, f.w * x3)))); };
            float4 v = make_float4(one(k[0], u[i].x, u[i + 1].x, u[i + 2].x, u[i + 3].x), one(k[1], u[i].y, u[i + 1].y, u[i + 2].y, u[i + 3].y),
                                   one(k[2], u[i].z, u[i + 1].z, u[i + 2].z, u[i + 3].z), one(k[3], u[i].w, u[i + 1].w, u[i + 2].w, u[i + 3].w));
            float sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            const float f = m0 + i < M ? rsqrtf(fmaxf(sum + wt.l2_eps, 1e-24f)) * (r == R ? wt.q_scale : 1.0f) : 0.0f;
            v = make_float4(v.x * f, v.y * f, v.z * f, v.w * f);
            sm.vec[(t0 + i) * (R + 1) + r][c] = v;
            *reinterpret_cast<float4*>(sc.unit + ((static_cast<std::size_t>(chunk) * P + p) * 32 + (t0 + i) * (R + 1) + r) * DK + 4 * c) = v;
        }
    }
#pragma unroll
    for (int g = 0; g < HP; ++g) {
        const int h = p + g * P;
        if (tid < B) sm.am1[g][tid] = sc.fade[(chunk * B + tid) * H + h];
        if (tid < E) sm.beta[g][tid] = sc.beta[(static_cast<std::size_t>(chunk * B + tid / R) * R + tid % R) * H + h];
    }
    __syncthreads();

    // Gram matrix: 32 elements of three (Gdp) or two (Gdn) keys per lane, eight groups of four lanes; every warp takes eight of the 32 vectors.
    {
        constexpr int J = E / 8;
        const int g = lane >> 2, l = lane & 3;
        float sum[8][J] = {};
#pragma unroll 2
        for (int x = 0; x < 8; ++x) {
            const int at = 4 * (x ^ (g & 1)) + l;  // this order spreads the lanes over all memory banks
            float4 key[J];
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const int e = g * J + j;
                key[j] = sm.vec[e / R * (R + 1) + e % R][at];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 q = sm.vec[8 * w + (i ^ l)][at];  // the lane keeps vectors 8 w + l and 8 w + 4 + l: no selects, see products()
#pragma unroll
                for (int j = 0; j < J; ++j) sum[i][j] = fmaf(q.x, key[j].x, fmaf(q.y, key[j].y, fmaf(q.z, key[j].z, fmaf(q.w, key[j].w, sum[i][j]))));
            }
        }
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const float a = sum[i][j] + __shfl_xor_sync(0xFFFFFFFFu, sum[i + 1][j], 1), b = sum[i + 2][j] + __shfl_xor_sync(0xFFFFFFFFu, sum[i + 3][j], 1);
                sm.gram[g * J + j][8 * w + i + l] = a + __shfl_xor_sync(0xFFFFFFFFu, b, 2);
            }
        }
    }
#pragma unroll 1
    for (int i = tid; i < HP * B * B; i += T) {
        const int g = i / (B * B), m = i / B % B, n = i % B;
        float d = m >= n ? 1.0f : 0.0f;
#pragma unroll 1
        for (int t = n + 1; t <= m; ++t) d = fade(d, sm.am1[g][t]);
        sm.decay[g][m][n] = d;
    }
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < HP * E * E; i += T) {
        const int g = i / (E * E), e = i / E % E, l = i % E;
        sm.lower[g][e][l] = l > e ? sm.gram[e][l / R * (R + 1) + l % R] * sm.decay[g][l / R][e / R] : 0.0f;
    }
#pragma unroll 1
    for (int i = tid; i < HP * E * B; i += T) {
        const int g = i / (E * B), e = i / B % E, m = i % B;
        sm.to_query[g][e][m] = m >= e / R ? sm.gram[e][m * (R + 1) + R] * sm.decay[g][m][e / R] : 0.0f;
    }
    __syncthreads();

    // Inverse, one warp per value head, one lane per column: as soon as row i is final it goes into all rows below.
    {
        const int g = w % HP;
        float x[E];
#pragma unroll
        for (int i = 0; i < E; ++i) x[i] = i == lane ? 1.0f : 0.0f;
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const float v = x[i] * sm.beta[g][i];
            if (w < HP && lane < E) {
                sm.inv[g][i][lane] = v;
                sm.inv_end[g][i][lane] = v * sm.decay[g][B - 1][i / R];
            }
#pragma unroll
            for (int q = i / 4; q < E / 4; ++q) {
                const float4 f = *reinterpret_cast<const float4*>(&sm.lower[g][i][4 * q]);
                const float e[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (4 * q + c > i) x[4 * q + c] = fmaf(-e[c], v, x[4 * q + c]);
                }
            }
        }
    }
    __syncthreads();

    // k' and g: four columns j per warp and round
#pragma unroll 1
    for (int item = w; item < HP * E / 4; item += W) {
        const int g = item / (E / 4), j0 = item % (E / 4) * 4, h = p + g * P;
        float4 k[4];
        float to[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) k[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f), to[j] = 0.0f;
#pragma unroll 1
        for (int i = j0; i < E; ++i) {
            const float4 v = sm.vec[i / R * (R + 1) + i % R][lane], a = *reinterpret_cast<const float4*>(&sm.inv_end[g][i][j0]), b = *reinterpret_cast<const float4*>(&sm.inv[g][i][j0]);
            const float t = sm.to_query[g][i][lane % B];
            k[0] = fma4(a.x, v, k[0]), k[1] = fma4(a.y, v, k[1]), k[2] = fma4(a.z, v, k[2]), k[3] = fma4(a.w, v, k[3]);
            to[0] = fmaf(b.x, t, to[0]), to[1] = fmaf(b.y, t, to[1]), to[2] = fmaf(b.z, t, to[2]), to[3] = fmaf(b.w, t, to[3]);
        }
        float* const pack = sc.pack + (static_cast<std::size_t>(chunk) * H + h) * kPack<S>;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<float4*>(pack + (j0 + j) * DK + 4 * lane) = k[j];
            if (lane < B) pack[E * DK + (j0 + j) * B + lane] = to[j];
        }
    }
    if (tid < HP * 32) {
        const int g = tid / 32, t = lane / (R + 1);
        sc.pack[(static_cast<std::size_t>(chunk) * H + p + g * P) * kPack<S> + E * (DK + B) + lane] = fade(sm.decay[g][t][0], sm.am1[g][0]);
        if (lane == 31) {
            float all = 0.0f;
#pragma unroll 1
            for (int n = 0; n < B; ++n) all = fade_both(all, sm.am1[g][n]);
            sc.pack[(static_cast<std::size_t>(chunk) * H + p + g * P) * kPack<S> + E * (DK + B) + 31] = all;
        }
    }
    __syncthreads();
    }
}

// ---- 3. rows of the state over all tokens. Two groups of 16 lanes work on different rows, RL rows per lane. A lane holds EL of the 128 elements: 8, or 4 with
// two warps sharing the same rows (half the time per chunk where a block has few rows).
__device__ __forceinline__ void bulk_copy(void* shared, const void* global, std::uint32_t bytes, std::uint64_t* bar) {  // completes on the mbarrier
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(shared))), "l"(global),
                 "r"(bytes), "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar))) : "memory");
}
__device__ __forceinline__ void bar_init(std::uint64_t* bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar))) : "memory");
}
__device__ __forceinline__ void bar_expect(std::uint64_t* bar, std::uint32_t bytes) {  // the only arrival of a phase: it completes when these bytes are in
    asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar))), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_wait(std::uint64_t* bar, std::uint32_t parity) {
    std::uint32_t done;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(bar))),
                     "r"(parity) : "memory");
    } while (done == 0u);
}

template <class S, int EL, int RL, int W>
struct RowShared {
    static constexpr int R = S::kUpdates, B = kChunk<S>, E = B * R, PAIR = 8 / EL, WR = W / PAIR, ROWS = 2 * RL * WR;
    struct Chunk {
        float4 vec[32][32];
        float4 push[E][32];  // this and the next two arrive as one piece (kPack)
        alignas(16) float give[E][B];
        alignas(16) float fade[32];
        float4 uv[3 + B][R][ROWS / 4 + 1];  // one more than needed: lanes with different tokens then meet different memory banks
    } chunk[2];  // the next chunk loads while one is worked on
    float4 taps[4][R][ROWS / 4];
    float4 y[ROWS / 4][E];
    float part[PAIR == 2 ? W : 1][2][RL][32];
    std::uint64_t bar[2];
};

template <class S, int EL, int RL, int W>
__global__ __launch_bounds__(32 * W + 32, 1) void row_kernel(Weights wt, State st, Input in, PrefillScratch sc, int M, int done) {
    using Sm = RowShared<S, EL, RL, W>;
    constexpr int R = S::kUpdates, H = S::kHeads, P = S::kKeyHeads, DK = S::kKey, B = Sm::B, E = Sm::E, ROWS = Sm::ROWS, PAIR = Sm::PAIR, T = 32 * W, NQ = RL / 4;
    constexpr int kC = kChannels<S>, kQ = kQueryDim<S>, kO = kOutDim<S>, kV0 = kQ * (1 + R), kPieces = (3 + B) * R;
    static_assert(RL % 4 == 0 && S::kValue % ROWS == 0 && ROWS % kTagRows == 0);
    static_assert(offsetof(typename Sm::Chunk, give) == offsetof(typename Sm::Chunk, push) + E * DK * 4 && offsetof(typename Sm::Chunk, fade) == offsetof(typename Sm::Chunk, give) + E * B * 4);
    extern __shared__ __align__(16) unsigned char raw[];
    Sm& sm = *reinterpret_cast<Sm*>(raw);
    checkpoint_start();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, l = lane & 15, row0 = blockIdx.x * ROWS, h = row0 / S::kValue, p = h % P;
    const int half = w % PAIR, at = l + 16 * half, mine = w / PAIR * 2 * RL + (lane >> 4) * RL;  // the lane's elements and the first of its rows in the block
    const int pos = *in.pos + done, base = st.tag[row0 / kTagRows], chunks = (M + B - 1) / B;

    float s[RL][EL];
    float4* const home = reinterpret_cast<float4*>(st.s + static_cast<std::size_t>(row0 + mine) * DK + 4 * at);
#pragma unroll
    for (int f = 0; f < RL && w < W; ++f) {
        const float4 a = home[f * (DK / 4)];
        s[f][0] = a.x, s[f][1] = a.y, s[f][2] = a.z, s[f][3] = a.w;
        if constexpr (EL == 8) {
            const float4 b = home[f * (DK / 4) + 16];
            s[f][4] = b.x, s[f][5] = b.y, s[f][6] = b.z, s[f][7] = b.w;
        }
    }
    const auto add = [&](int f, float e, float4 a, float4 b) {
        s[f][0] = fmaf(e, a.x, s[f][0]), s[f][1] = fmaf(e, a.y, s[f][1]), s[f][2] = fmaf(e, a.z, s[f][2]), s[f][3] = fmaf(e, a.w, s[f][3]);
        if constexpr (EL == 8) s[f][4] = fmaf(e, b.x, s[f][4]), s[f][5] = fmaf(e, b.y, s[f][5]), s[f][6] = fmaf(e, b.z, s[f][6]), s[f][7] = fmaf(e, b.w, s[f][7]);
    };
    const auto shrink = [&](float a) {  // a: decay minus one
#pragma unroll
        for (int f = 0; f < RL; ++f) {
#pragma unroll
            for (int c = 0; c < EL; ++c) s[f][c] = fade(s[f][c], a);
        }
    };
#pragma unroll 1
    for (int t = base; t < pos && w < W; ++t) {  // tokens that decode() left pending
        shrink(st.fade[h * (st.p_mask + 1) + (t & st.p_mask)]);
#pragma unroll 1
        for (int r = 0; r < R; ++r) {
            const std::size_t slot = static_cast<std::size_t>(t & st.p_mask) * R + r;
            const float4 a = load4(st.k + slot * kQ + p * DK + 4 * at), b = EL == 8 ? load4(st.k + slot * kQ + p * DK + 4 * at + 64) : a;
#pragma unroll
            for (int f = 0; f < RL; ++f) add(f, st.e[slot * kO + row0 + mine + f], a, b);
        }
    }
    // Bulk copies hold up the thread that starts them for as long as they take (1600 to 2700 clocks per chunk), so an extra warp does nothing else.
    const auto fetch = [&](int j) {
        typename Sm::Chunk& to = sm.chunk[j & 1];
        std::uint64_t* const bar = &sm.bar[j & 1];
        if (lane == 0) {
            bar_expect(bar, 32 * DK * 4 + kPack<S> * 4 + kPieces * ROWS * 4);
            bulk_copy(to.vec, sc.unit + (static_cast<std::size_t>(j) * P + p) * 32 * DK, 32 * DK * 4, bar);
            bulk_copy(to.push, sc.pack + (static_cast<std::size_t>(j) * H + h) * kPack<S>, kPack<S> * 4, bar);
        }
#pragma unroll 1
        for (int i = lane; i < kPieces; i += 32) {
            const int t = i / R, r = i % R, m = j * B - 3 + t;
            const float* row = m < 0 ? st.u + static_cast<std::size_t>((pos + m) & st.u_mask) * kC + kV0 : in.v.p + static_cast<std::size_t>(done + (m < M ? m : M - 1)) * in.v.stride;
            bulk_copy(to.uv[t][r], row + r * kO + row0, ROWS * 4, bar);
        }
    };
#pragma unroll 1
    for (int i = tid; i < R * ROWS; i += T + 32) {
        const int r = i / ROWS, row = i % ROWS;
        const float4 t = load4(wt.conv + static_cast<std::size_t>(kV0 + r * kO + row0 + row) * 4);
        reinterpret_cast<float*>(sm.taps[0][r])[row] = t.x, reinterpret_cast<float*>(sm.taps[1][r])[row] = t.y;
        reinterpret_cast<float*>(sm.taps[2][r])[row] = t.z, reinterpret_cast<float*>(sm.taps[3][r])[row] = t.w;
    }
    if (tid < 2) bar_init(&sm.bar[tid]);
    __syncthreads();
    if (__any_sync(0xFFFFFFFFu, tid >= T)) {  // the vote keeps the branch uniform for the compiler, see decode_kernel
        fetch(0);
#pragma unroll 1
        for (int j = 0; j < chunks; ++j) {
            if (j + 1 < chunks) fetch(j + 1);
            __syncthreads();
        }
        return;
    }
    const int v1 = 2 * l + 1, t1 = v1 / (R + 1);  // the lane's two vectors are 2 l (always a key) and 2 l + 1
#pragma unroll 1
    for (int j = 0; j < chunks; ++j) {
        bar_wait(&sm.bar[j & 1], static_cast<std::uint32_t>(j >> 1) & 1u);
        const typename Sm::Chunk& c = sm.chunk[j & 1];
        float d[2][RL], out[RL];
        products16<16, RL, EL, 2, 8>(c.vec, 0, 0, l, at, s, d[0]);
        products16<16, RL, EL, 2, 8>(c.vec, 1, 0, l, at, s, d[1]);
        if constexpr (PAIR == 2) {
#pragma unroll
            for (int f = 0; f < RL; ++f) sm.part[w][0][f][lane] = d[0][f], sm.part[w][1][f][lane] = d[1][f];
            sync_workers<T>();
#pragma unroll
            for (int f = 0; f < RL; ++f) d[0][f] += sm.part[w ^ 1][0][f][lane], d[1][f] += sm.part[w ^ 1][1][f][lane];
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int v = 2 * l + b, t = v / (R + 1), r = v % (R + 1);
            const float a = c.fade[v & 30];  // the same for all vectors of a token; entry 31 holds something else
#pragma unroll
            for (int f = 0; f < RL; ++f) out[f] = a * d[b][f];
            if (r < R && (PAIR == 1 || half == b)) {
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int g = mine / 4 + q;
                    const float4 u0 = c.uv[t][r][g], u1 = c.uv[t + 1][r][g], u2 = c.uv[t + 2][r][g], u3 = c.uv[t + 3][r][g];
                    const float4 f0 = sm.taps[0][r][g], f1 = sm.taps[1][r][g], f2 = sm.taps[2][r][g], f3 = sm.taps[3][r][g];
                    const float4 x = silu4(make_float4(fmaf(f0.x, u0.x, fmaf(f1.x, u1.x, fmaf(f2.x, u2.x, f3.x * u3.x))), fmaf(f0.y, u0.y, fmaf(f1.y, u1.y, fmaf(f2.y, u2.y, f3.y * u3.y))),
                                                       fmaf(f0.z, u0.z, fmaf(f1.z, u1.z, fmaf(f2.z, u2.z, f3.z * u3.z))), fmaf(f0.w, u0.w, fmaf(f1.w, u1.w, fmaf(f2.w, u2.w, f3.w * u3.w)))));
                    sm.y[g][t * R + r] = make_float4(x.x - out[4 * q], x.y - out[4 * q + 1], x.z - out[4 * q + 2], x.w - out[4 * q + 3]);
                }
            }
        }
        if (PAIR == 2) sync_workers<T>();
        else __syncwarp();
        shrink(c.fade[31]);
#pragma unroll 1
        for (int i0 = 0; i0 < E; i0 += 4) {  // four corrections at a time, for the same reason
            float4 a[4], b[4], y[4][NQ];
            float g[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = b[i] = c.push[i0 + i][at], g[i] = c.give[i0 + i][t1];
                if constexpr (EL == 8) b[i] = c.push[i0 + i][at + 16];
#pragma unroll
                for (int q = 0; q < NQ; ++q) y[i][q] = sm.y[mine / 4 + q][i0 + i];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const float e[4] = {y[i][q].x, y[i][q].y, y[i][q].z, y[i][q].w};
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        add(4 * q + f, e[f], a[i], b[i]);
                        out[4 * q + f] = fmaf(e[f], g[i], out[4 * q + f]);
                    }
                }
            }
        }
        if (half == 0 && v1 % (R + 1) == R && j * B + t1 < M) {
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                *reinterpret_cast<float4*>(sc.o + static_cast<std::size_t>(j * B + t1) * kO + row0 + mine + 4 * q) = make_float4(out[4 * q], out[4 * q + 1], out[4 * q + 2], out[4 * q + 3]);
            }
        }
        __syncthreads();  // nobody reads this chunk any more
    }
#pragma unroll
    for (int f = 0; f < RL; ++f) {
        home[f * (DK / 4)] = make_float4(s[f][0], s[f][1], s[f][2], s[f][3]);
        if constexpr (EL == 8) home[f * (DK / 4) + 16] = make_float4(s[f][4], s[f][5], s[f][6], s[f][7]);
    }
    if (tid < ROWS / kTagRows) st.tag[row0 / kTagRows + tid] = pos + M;
}

// ---- 4. output norm and gate: four values per lane. Also the last three input rows for the convolution of the next tokens: only here, because the first
// chunk may read the same ring slots until the kernels in front are done.
template <class S>
__global__ void norm_kernel(Weights wt, State st, Input in, PrefillScratch sc, Output to, int M, int done) {
    constexpr int DV = S::kValue, kO = kOutDim<S>, kC = kChannels<S>, kQ = kQueryDim<S>, kV0 = kQ * (1 + S::kUpdates);
    checkpoint_start();
    const int pos = *in.pos + done;
#pragma unroll 1
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 3 * (kC / 4); i += gridDim.x * blockDim.x) {
        const int t = M - 3 + i / (kC / 4), ch = 4 * (i % (kC / 4));
        const Rows src = ch < kQ ? in.q : ch < kV0 ? in.k : in.v;
        const int off = ch < kQ ? ch : ch < kV0 ? ch - kQ : ch - kV0;
        if (t >= 0) *reinterpret_cast<float4*>(st.u + static_cast<std::size_t>((pos + t) & st.u_mask) * kC + ch) = load4(src.p + static_cast<std::size_t>(done + t) * src.stride + off);
    }
    const int lane = threadIdx.x & 31, item = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, m = item / (kO / 128), at = item % (kO / 128) * 128 + 4 * lane;
    const bool live = m < M;
    float v[4], g[4], sum = 0.0f;
    const float4 o = live ? load4(sc.o + static_cast<std::size_t>(m) * kO + at) : make_float4(0, 0, 0, 0);
    const float4 z = live ? load4(in.z.p + static_cast<std::size_t>(done + m) * in.z.stride + at) : make_float4(0, 0, 0, 0);
    const float4 n = load4(wt.norm + (S::kGateFirst ? at : at % DV));
    v[0] = o.x, v[1] = o.y, v[2] = o.z, v[3] = o.w, g[0] = z.x, g[1] = z.y, g[2] = z.z, g[3] = z.w;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (S::kGateFirst) v[i] *= silu(g[i]);
        sum = fmaf(v[i], v[i], sum);
        if (!S::kGateFirst) v[i] *= sigmoid(g[i]);
    }
#pragma unroll
    for (int i = DV / 8; i > 0; i >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, i);
    const float f = rsqrtf(sum * (1.0f / DV) + wt.norm_eps);
    const float4 y = make_float4(v[0] * n.x * f, v[1] * n.y * f, v[2] * n.z * f, v[3] * n.w * f);
    const std::size_t place = static_cast<std::size_t>(done + m) * kO + at;
    if (live && to.y != nullptr) *reinterpret_cast<float4*>(to.y + place) = y;
    if (to.q16 != nullptr) {
        Q81Meta meta;
        const uint2 word = act::quantize_lanes<std::int16_t>(y, meta);
        if (live) {
            *reinterpret_cast<uint2*>(to.q16 + place) = word;
            if (lane % 8 == 0) to.meta[place / 32] = meta;
        }
    }
}

}  // namespace detail

template <class S, int EL, int RL, int W>
inline cudaError_t launch_rows(const Weights& w, const State& st, const Input& in, const PrefillScratch& sc, int M, int done, cudaStream_t stream, bool pdl) {
    using Sm = detail::RowShared<S, EL, RL, W>;
    return launch(detail::row_kernel<S, EL, RL, W>, dim3(static_cast<unsigned>(kOutDim<S> / Sm::ROWS)), dim3(32 * (W + 1)), sizeof(Sm), stream, pdl, w, st, in, sc, M, done);
}

template <class S>
inline cudaError_t prefill(const Weights& w, const State& st, const Input& in, const Output& to, void* scratch, int M, const PrefillConfig& c, cudaStream_t stream, bool pdl) {
    if (M < 1 || c.block < 16 || c.block % 16 != 0 || w.K != S::kWidth || !(w.norm_eps > 0.0f)) return cudaErrorInvalidValue;
    PrefillScratch sc{};
    bind_prefill_scratch<S>(&sc, scratch, c);
    for (int done = 0; done < M; done += c.block) {
        const int m = M - done < c.block ? M - done : c.block, chunks = (m + kChunk<S> - 1) / kChunk<S>, runs = chunks * kChunk<S> / 8;
        const auto blocks = [](int warps, int per_block) { return dim3(static_cast<unsigned>((warps + per_block - 1) / per_block)); };
        cudaError_t e = launch(detail::gate_kernel<S>, blocks(runs * (S::kUpdates + 1) * S::kHeads / 4, 4), dim3(128), 0, stream, pdl, w, in, sc, m, done);
        const int step = c.chunk_step < chunks ? c.chunk_step : chunks;
        if (e == cudaSuccess) e = launch(detail::coef_kernel<S>, dim3(static_cast<unsigned>(step * S::kKeyHeads)), dim3(128), sizeof(detail::CoefShared<S>), stream, pdl, w, st, in, sc, m, done, chunks, step);
        if (e == cudaSuccess) {
            e = c.rows == 32   ? launch_rows<S, 8, 4, 4>(w, st, in, sc, m, done, stream, pdl)
                : c.rows == 16 ? launch_rows<S, 4, 4, 4>(w, st, in, sc, m, done, stream, pdl)
                               : cudaErrorInvalidValue;
        }
        if (e == cudaSuccess) e = launch(detail::norm_kernel<S>, blocks(m * (kOutDim<S> / 128), 4), dim3(128), 0, stream, pdl, w, st, in, sc, to, m, done);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

template <class S>
inline PrefillConfig default_prefill_config(const Card& card) {
    PrefillConfig c;
    if (S::kValue == 64 && card.sm_count >= 96) c.rows = 16;
    return c;
}

}  // namespace strata::cuda::sm120_v3::linear_attention
