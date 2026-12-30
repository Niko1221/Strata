#pragma once
// linear_attention_sm120.cuh — the linear attention layers of Qwen4 (gated delta net, 30 layers) and NemoChonk (gated delta product, 32 blocks) for
// NVIDIA Blackwell: everything between the in-projections (q, k, v, z) and the input of the out-projection in ONE launch.
//
//   using namespace strata::cuda::sm120_v3::linear_attention;
//   State st = bind_state<Gdn>(memory, u_slots, p_slots);        // memory: state_bytes<Gdn>(u_slots, p_slots) bytes, set to 0 before a new text
//   decode<Gdn, 1>(weights, st, in, y, default_config<Gdn>(card, 1), stream, pdl);       // M = 1, 2, 3, 4, 8; y: float* or Output{y, q16, meta}
//
// What one launch does for M tokens: products for alpha and beta (BF16 weights, optional), convolution over the last 4 tokens with SiLU, normalisation of
// q and k, gates, all state updates (1 per token in GDN, 3 in GDP), read-out, output norm and output gate. y[m][H * DV] is the input of the out-projection.
//
// How the state is kept (FORMULAS.md): st.s holds all tokens before st.tag; the tokens since then are pairs (k, e) in rings by absolute position. The
// state is read once per launch, whatever M is, and a block of rows is only written every `lazy` tokens. New tokens never touch st.s, so rejected draft
// tokens need no undo: the next step reads its position and simply overwrites them.
//
// in.pos points to the absolute position of row 0 in device memory (StepState.pos). It may change from step to step in any way that keeps
// pos <= last pos + M and never goes back behind the position of the last step (StepState.advance = 0 .. M).
//
// Which rows count. Nobody tells this kernel: rows 0 .. n - 1 of a launch count if the next launch of the layer runs at position pos + n, so n is the
// StepState.advance that the commit kernel writes behind this step, 0 .. M. The rows from n on may hold anything, also NaN, infinity or memory that was never
// written: a row only ever changes the rows behind it.
// M = 3: decode<S, 3> runs the kernel for 4 rows and never lets the last one count. in.q, k, v, z, x (or alpha_raw, beta_raw) and all outputs need room for
// kRows<3> = 4 rows; what the fourth input row holds does not matter, the fourth output row is meaningless, and StepState.advance must be 0 .. 3.
//
// PDL. A checkpoint is a kernel that triggers its successor only after its own wait; everything in front of the kernel before a checkpoint is complete when
// a later kernel starts. This kernel is a checkpoint itself (one extra warp does nothing but wait, fence and trigger).
//   * q, k, v, z may come from the kernel right in front; they are read after the wait.
//   * The state and the rings of a layer are read BEFORE the wait. That needs a checkpoint between this layer's launch in the step before and this one; the
//     launch of any other linear layer in between is one. With a single linear layer and early triggers everywhere else, there is none, and the outputs
//     are wrong WITHOUT ANY ERROR (measured: up to 0.26 relative, on a small card sometimes only 0.005).
//   * Config.early_x = false: the position is read early as a guess and checked after the wait; x is read after the wait. Safe behind any kernel that is
//     itself safe.
//   * Config.early_x = true: x and the position are read before the wait and not checked. Needs a checkpoint between the kernels that write them (stream read or
//     norm; commit) and this one, for example an in-projection that triggers after its own wait; without it the outputs are wrong WITHOUT ANY ERROR. Worth it
//     only with many rows. It saves nothing at M = 1, at most 0.1 us at M = 2, and on the RTX 5070 at most 0.1 us up to M = 4. RTX 5090: 0.1 to 0.5 us at M = 4,
//     0.9 to 1.3 us at M = 8. RTX 5070 at M = 8: 0.4 to 0.7 us. All measured in chains of this kernel alone, not in a whole decoder step.

#include "act_quant_sm120.cuh"
#include "sm120_common.cuh"

#include <type_traits>

namespace strata::cuda::sm120_v3::linear_attention {

// ============================================================================
// Shapes
// ============================================================================
struct Gdn {                                                       // Qwen4-35B-A3B
    static constexpr int kHeads = 32, kKeyHeads = 16, kKey = 128;  // value head h uses key head h % kKeyHeads (order of the GGUF file)
    static constexpr int kValue = 128, kUpdates = 1, kWidth = 2048;
    static constexpr bool kGateFirst = false;                      // rms(o) * w * sigmoid(z), the same kValue weights for all heads
};
struct Gdp {                                                       // NemoChonk-Nano-95B-A7B
    static constexpr int kHeads = 24, kKeyHeads = 24, kKey = 128;
    static constexpr int kValue = 64, kUpdates = 3, kWidth = 3072;  // rows of k, v, beta: update first, then head
    static constexpr bool kGateFirst = true;                       // rms(o * silu(z)) * w, kHeads * kValue weights
};
template <class S> inline constexpr int kQueryDim = S::kKeyHeads * S::kKey;
template <class S> inline constexpr int kOutDim = S::kHeads * S::kValue;
template <class S> inline constexpr int kChannels = kQueryDim<S> * (1 + S::kUpdates) + S::kUpdates * kOutDim<S>;  // order: q, k, v
template <int M> inline constexpr int kRows = M == 3 ? 4 : M;  // rows that the inputs and outputs of a launch for M tokens must have room for
constexpr int kMaxPending = 16;  // tokens that a block of rows may be behind
constexpr int kTagRows = 8;      // rows per tag
constexpr int kTurnRows = 64;    // rows that write their state in the same step, whatever the block size is, so kernels of all shapes can share a state

struct Weights {
    const float* conv;             // [kChannels][4], tap 3 belongs to the current token (ssm_conv1d)
    const float* a;                // [kHeads], negative: -exp(A_log) (ssm_a)
    const float* dt;               // [kHeads] (ssm_dt.bias)
    const float* norm;             // [kValue] for Gdn, [kHeads * kValue] for Gdp (ssm_norm)
    const std::uint16_t* w_alpha;  // BF16 [kHeads][K]; nullptr: Input.alpha_raw and beta_raw hold the finished products
    const std::uint16_t* w_beta;   // BF16 [kUpdates * kHeads][K]
    int K;                         // width of x; must be kWidth
    float q_scale = 0.08838834764831845f, l2_eps = 1e-6f;  // 1 / sqrt(128)
    float norm_eps = 0.0f;  // REQUIRED: 1e-6 Gdn, 1e-5 Gdp. Without it every launch returns cudaErrorInvalidValue: real outputs are so small that it counts
};

struct Rows {  // FP32 rows of one matrix product, row m at p + m * stride, 16-byte aligned
    const float* p;
    int stride;
};
struct Input {
    Rows q, k, v, z;           // widths kQueryDim, kUpdates * kQueryDim, kUpdates * kOutDim, kOutDim
    Rows x;                    // input of the in-projections, for the alpha and beta products
    Rows alpha_raw, beta_raw;  // only read if Weights.w_alpha == nullptr
    const std::int32_t* pos;   // device memory: absolute position of row 0
};

// The input of the out-projection, row m at m * kOutDim. Either format or both; the pointers of an unused one are nullptr.
struct Output {
    float* y;
    std::int16_t* q16;  // with meta: ActQ16, bit for bit what act::launch_quantize would make of y. Needs blocks of 32 or more rows (Config).
    Q81Meta* meta;
};

// ============================================================================
// State of one layer
// ============================================================================
struct State {
    float* s;            // [kHeads][kValue][kKey]: rows of the transposed state matrices
    std::int32_t* tag;   // [kHeads * kValue / kTagRows]: s holds all tokens before this position
    float* u;            // ring [u_slots][kChannels]: rows of the in-projections
    float* k;            // ring [p_slots][kUpdates][kKeyHeads][kKey]: normalised keys
    float* e;            // ring [p_slots][kUpdates][kHeads][kValue]: corrections
    float* fade;         // ring [kHeads][p_slots]: alpha - 1 of each token, NOT alpha. Slow heads have alpha = 1 - 1e-5 and less; with alpha itself from expf
                         // the states were 6 to 19 times and the outputs 3 to 15 times as far off after 4096 tokens of real text (measured).
                         // Weak spot: exact relative to 1, not to alpha. If a head forgets within a few tokens and its old state was thousands of times
                         // larger than what follows, the old rounding error stays: up to 1e-4 in that head's state (synthetic outliers; not seen in the real texts tested)
    int u_mask, p_mask;
};

constexpr std::size_t align256(std::size_t n) { return (n + 255) / 256 * 256; }

template <class S>
inline std::size_t layout_state(State* st, void* memory, int u_slots, int p_slots) {
    const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(memory);
    std::uintptr_t at = first;
    const auto take = [&at](auto** p, std::size_t count) {
        *p = reinterpret_cast<std::remove_reference_t<decltype(*p)>>(at);
        at += align256(count * 4);
    };
    const std::size_t u = static_cast<std::size_t>(u_slots), p = static_cast<std::size_t>(p_slots);
    take(&st->s, static_cast<std::size_t>(kOutDim<S>) * S::kKey);
    take(&st->tag, kOutDim<S> / kTagRows);
    take(&st->u, u * kChannels<S>);
    take(&st->k, p * S::kUpdates * kQueryDim<S>);
    take(&st->e, p * S::kUpdates * kOutDim<S>);
    take(&st->fade, p * S::kHeads);
    st->u_mask = u_slots - 1;
    st->p_mask = p_slots - 1;
    return static_cast<std::size_t>(at - first);
}
// u_slots: 16 for M <= 8, 32 for M = 16. p_slots: 32. Both powers of two.
template <class S>
inline std::size_t state_bytes(int u_slots = 16, int p_slots = 32) {
    State st{};
    return layout_state<S>(&st, nullptr, u_slots, p_slots);
}
template <class S>
inline State bind_state(void* memory, int u_slots = 16, int p_slots = 32) {
    State st{};
    layout_state<S>(&st, memory, u_slots, p_slots);
    return st;
}

// ============================================================================
// Device helpers
// ============================================================================
namespace detail {

__device__ __forceinline__ float4 load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 load4_stream(const float* p) { return __ldcs(reinterpret_cast<const float4*>(p)); }

__device__ __forceinline__ void copy_async16(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(shared))), "l"(global) : "memory");
}
__device__ __forceinline__ void copy_async4(void* shared, const void* global) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(static_cast<std::uint32_t>(__cvta_generic_to_shared(shared))), "l"(global) : "memory");
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void copy_wait_group() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void copy_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

__device__ __forceinline__ float silu(float v) { return __fdividef(v, 1.0f + __expf(-v)); }
__device__ __forceinline__ float sigmoid(float v) { return __fdividef(1.0f, 1.0f + __expf(-v)); }
// alpha - 1 with alpha = exp(a * log(1 + exp(v)))
__device__ __forceinline__ float decay_minus_one(float a, float v) { return expm1f(a * (fmaxf(v, 0.0f) + log1pf(expf(-fabsf(v))))); }
// x * alpha, rounded once
__device__ __forceinline__ float fade(float x, float alpha_minus_one) { return fmaf(x, alpha_minus_one, x); }
// alpha * beta - 1 from alpha - 1 and beta - 1
__device__ __forceinline__ float fade_both(float a, float b) { return fmaf(a, b, a + b); }

// Sums x[0 .. N-1] over the 32 lanes of a warp; afterwards lane l holds the sum of element l >> (5 - log2 N) in x[0]. N shuffles instead of 5 N.
template <int N, int Off = 16>
__device__ __forceinline__ void reduce_scatter(float* x, int lane) {
    if constexpr (Off > 0) {
        if constexpr (N > 1) {
            const bool up = (lane & Off) != 0;
#pragma unroll
            for (int i = 0; i < N / 2; ++i) {
                const float lo = x[i], hi = x[i + N / 2];
                x[i] = (up ? hi : lo) + __shfl_xor_sync(0xFFFFFFFFu, up ? lo : hi, Off);
            }
            reduce_scatter<N / 2, Off / 2>(x, lane);
        } else {
            x[0] += __shfl_xor_sync(0xFFFFFFFFu, x[0], Off);
            reduce_scatter<1, Off / 2>(x, lane);
        }
    }
}
template <int N> inline constexpr int kLog2 = 1 + kLog2<N / 2>;
template <> inline constexpr int kLog2<1> = 0;
template <int N> inline constexpr int kPow2 = 2 * kPow2<(N + 1) / 2>;  // smallest power of two that is not below N
template <> inline constexpr int kPow2<1> = 1;

__device__ __forceinline__ float bf16_lo(std::uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(std::uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
__device__ __forceinline__ float dot8(uint4 w, float4 a, float4 b, float acc) {
    acc = fmaf(bf16_lo(w.x), a.x, fmaf(bf16_hi(w.x), a.y, acc));
    acc = fmaf(bf16_lo(w.y), a.z, fmaf(bf16_hi(w.y), a.w, acc));
    acc = fmaf(bf16_lo(w.z), b.x, fmaf(bf16_hi(w.z), b.y, acc));
    return fmaf(bf16_lo(w.w), b.z, fmaf(bf16_hi(w.w), b.w, acc));
}

// ---- clusters: the blocks of one head exchange the sums for the gates and the output norm through distributed shared memory. Only about one block of a
// cluster launch fits on an SM at a time (measured on RTX 5090 and 5070), so heads * blocks per head should not exceed the number of SMs.
template <int C>
__device__ __forceinline__ void cluster_arrive() {  // waits for all stores under way, also those to global memory
    if constexpr (C > 1) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
// A barrier for the first T threads of a block. The trigger warp behind them never takes part.
template <int T>
__device__ __forceinline__ void sync_workers() {
    asm volatile("barrier.cta.sync.aligned 1, %0;" ::"n"(T) : "memory");
}
template <int C, int T>
__device__ __forceinline__ void cluster_wait() {
    if constexpr (C > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    else sync_workers<T>();
}
// Writes to the same place in the shared memory of all C blocks of the cluster.
template <int C>
__device__ __forceinline__ void store_all(float* at, float v) {
    if constexpr (C == 1) {
        *at = v;
    } else {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            std::uint64_t a;
            asm("mapa.shared::cluster.u64 %0, %1, %2;" : "=l"(a) : "l"(static_cast<std::uint64_t>(__cvta_generic_to_shared(at))), "r"(c));
            asm volatile("st.shared::cluster.f32 [%0], %1;" ::"l"(a), "f"(v) : "memory");
        }
    }
}

// Does a block of rows write its state in this step? Tokens base .. pos - 1 are pending; m new ones follow.
__device__ __forceinline__ bool write_now(int base, int pos, int m, int phase, int lazy, int cap) {
    return pos > base && (pos - base + m > cap || (((pos + phase) ^ (base + phase)) & ~(lazy - 1)) != 0);
}

// Products of vec[0 .. V - 1] (4 of the 128 elements in each lane) with NB * RB rows of the same kind. Afterwards the lane whose index is
// (v * RB + g) << DUP plus anything below holds row b * RB + g times vector v in out[b]. The sums run as a tree over the vectors, so that every vector is
// loaded once and only a few partial sums are alive. A lane goes through the vectors in its own order, first ^ mine with mine = its final v: of two partial
// sums it always keeps the first one and sends the second one, without any select. Call it with first = 0 and Off = 16.
template <int Vn, int RB, int NB, int Off>
__device__ __forceinline__ void products(const float4 (*vec)[32], int first, int mine, const float (&rows)[NB * RB][4], float (&out)[NB], int lane) {
    if constexpr (Vn > 1) {
        float a[NB], b[NB];
        products<Vn / 2, RB, NB, Off / 2>(vec, first, mine, rows, a, lane);
        products<Vn / 2, RB, NB, Off / 2>(vec, first + Vn / 2, mine, rows, b, lane);
#pragma unroll
        for (int i = 0; i < NB; ++i) out[i] = a[i] + __shfl_xor_sync(0xFFFFFFFFu, b[i], Off);
    } else {
        const float4 q = vec[first ^ mine][lane];
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            float x[RB];
#pragma unroll
            for (int g = 0; g < RB; ++g) x[g] = fmaf(q.x, rows[i * RB + g][0], fmaf(q.y, rows[i * RB + g][1], fmaf(q.z, rows[i * RB + g][2], q.w * rows[i * RB + g][3])));
            reduce_scatter<RB, Off>(x, lane);
            out[i] = x[0];
        }
    }
}

// The same over 16 lanes, two sets of rows side by side in a warp: a lane holds the element groups `at` (and at + 16 with EL = 8) of the 32 groups of 4, and ends up
// with the products of vector VB * mine + b. Half the shuffles per row; a shuffle costs as much as eight FMAs (2 clocks per warp and SM, measured). Four vectors
// at a time, so that loads, sums and shuffles of one hide the latency of the others. mine = lane % 16 divided by 16 / Vn; call it with first = 0, Off = 8.
template <int Vn, int RL, int EL, int VB, int Off>
__device__ __forceinline__ void products16(const float4 (*vec)[32], int b, int first, int mine, int at, const float (&s)[RL][EL], float (&out)[RL]) {
    if constexpr (Vn > 4) {
        float x[RL];
        products16<Vn / 2, RL, EL, VB, Off / 2>(vec, b, first, mine, at, s, out);
        products16<Vn / 2, RL, EL, VB, Off / 2>(vec, b, first + Vn / 2, mine, at, s, x);
#pragma unroll
        for (int f = 0; f < RL; ++f) out[f] += __shfl_xor_sync(0xFFFFFFFFu, x[f], Off);
    } else {
        static_assert(Vn == 4 && Off >= 2);
        float4 p[4], q[4];
        float x[4][RL];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v = ((first + i) ^ mine) * VB + b;
            p[i] = vec[v][at];
            if constexpr (EL == 8) q[i] = vec[v][at + 16];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int f = 0; f < RL; ++f) x[i][f] = fmaf(p[i].x, s[f][0], fmaf(p[i].y, s[f][1], fmaf(p[i].z, s[f][2], p[i].w * s[f][3])));
            if constexpr (EL == 8) {
#pragma unroll
                for (int f = 0; f < RL; ++f) x[i][f] = fmaf(q[i].x, s[f][4], fmaf(q[i].y, s[f][5], fmaf(q[i].z, s[f][6], fmaf(q[i].w, s[f][7], x[i][f]))));
            }
        }
#pragma unroll
        for (int f = 0; f < RL; ++f) x[0][f] += __shfl_xor_sync(0xFFFFFFFFu, x[1][f], Off / 2), x[2][f] += __shfl_xor_sync(0xFFFFFFFFu, x[3][f], Off / 2);
#pragma unroll
        for (int f = 0; f < RL; ++f) out[f] = x[0][f] + __shfl_xor_sync(0xFFFFFFFFu, x[2][f], Off);
    }
}

constexpr int odd(int n) { return n | 1; }

// C blocks per head, each with ROWS = F * W rows (value elements), F rows per warp. New vectors v = token * (R + 1) + r: key r, or the query (r == R).
template <class S, int M, int F, int W>
struct DecodeShared {
    static constexpr int R = S::kUpdates, V = M * (R + 1), ROWS = F * W, C = S::kValue / ROWS, L = S::kKey / 4;
    static constexpr int GC = M >= 4 ? C : 1;                  // blocks that share the products for the gates
    static constexpr int PC = M >= 4 ? C : 1;         // blocks that share the products among the new vectors
    static constexpr int GATE = S::kWidth / 8 / GC;
    static constexpr int TR = odd((3 + M) * R), ZR = odd(M);  // odd strides: lanes that read a column do not meet in one memory bank
    float4 pk[kMaxPending * R][L];     // pending keys, by position % kMaxPending
    float pe[kMaxPending * R][ROWS];   // and corrections
    float4 pa[8];                      // decays of the head's last tokens
    union {                            // the products for the gates end before the convolution writes its results
        float4 vec[V][L];              // new keys and queries, not normalised
        uint4 wab[R + 1][GATE];        // this block's columns of W_beta and W_alpha
    };
    float4 tq[R + 1][4 * L];           // convolution weights of the key channels
    float4 uq[3 + M][R + 1][L];        // their inputs: 3 earlier tokens, then the new ones
    float4 tv[ROWS][R];                // the same for this block's value channels
    float uv[ROWS][TR];                // [row][token * R + r]
    float zz[ROWS][ZR], wn[ROWS];
    float gate_part[W][V], gate_sum[GC][V], gate[V];  // gate: finished beta (r < R) and alpha - 1 (r == R)
    float gram[V][V];                  // products among the new vectors
    float ns[V];                       // 1 / norm of each new vector (times q_scale for a query)
    float inner[M][3];                 // products between the updates of one token, scaled
    float part[W][M], square[C][M];
    alignas(16) float eo[M * R][ROWS];  // corrections and outputs, collected so that they leave the block in rows of 16 bytes
    alignas(16) float yo[M][ROWS];
    int pos, now, missed;
};

// EarlyX: x is complete before the kernel in front starts, so the products for the gates run before the wait.
// No shuffle may stand in a branch or loop that depends on the thread: the compiler then puts a WARPSYNC around every single one (about 50 clocks).
// TriggerWarp: an extra warp triggers the next kernel as its first action. Otherwise a working thread does it behind the loads of its block.
// CheckPos = false never corrects a wrong early position: only for the control of the test that a late position is repaired.
template <class S, int M, int F, int W, bool EarlyX, bool TriggerWarp, bool CheckPos = true>
__device__ __forceinline__ void decode_body(const Weights& wt, const State& st, const Input& in, const Output& to, int lazy) {
    using Sm = DecodeShared<S, M, F, W>;
    constexpr int R = Sm::R, V = Sm::V, ROWS = Sm::ROWS, C = Sm::C, GC = Sm::GC, PC = Sm::PC, L = Sm::L, DK = S::kKey, DV = S::kValue, K = S::kWidth, T = 32 * W;
    constexpr int kQ = kQueryDim<S>, kO = kOutDim<S>, kC = kChannels<S>, kV0 = kQ * (1 + R);
    constexpr bool WIDE = M >= 4;                       // a lane holds 8 elements of F / 2 rows instead of 4 elements of F rows
    constexpr int EL = WIDE ? 8 : 4, FL = WIDE ? F / 2 : F;
    constexpr int RB = F < 32 / V ? F : 32 / V, NB = F / RB, DUP = 5 - kLog2<RB * V>;                // rows per lane group, groups, copies
    constexpr int GR = V > W * PC ? V / (W * PC) : 1, GB = GR < 32 / V ? GR : 32 / V, NG = GR / GB, GDUP = 5 - kLog2<GB * V>;  // the same for the products among new vectors
    static_assert(R == 1 || R == 3);
    static_assert(DK == 128 && C * ROWS == DV && C <= 8 && ROWS % kTagRows == 0 && V <= 32 && kPow2<V> == V && K % (8 * GC) == 0 && ROWS % 4 == 0);
    extern __shared__ __align__(16) unsigned char raw[];
    Sm& sm = *reinterpret_cast<Sm*>(raw);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    // The last warp only triggers the next kernel, as its very first action. The vote tells the compiler that the branch is uniform in a warp; without it
    // every shuffle below would get a WARPSYNC. The warp exits, and barriers of the cluster do not wait for threads that have exited.
    if (TriggerWarp && __any_sync(0xFFFFFFFFu, tid >= T)) {
        if constexpr (EarlyX && GC > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");  // the one barrier before the wait
        if (tid == T) pdl_wait_fence_trigger();
        if constexpr (EarlyX && GC > 1) cluster_wait<GC, T>();
        return;
    }
    const int h = blockIdx.x / C, rank = blockIdx.x % C, p = h % S::kKeyHeads, row0 = h * DV + rank * ROWS;
    const int gate_col = GC > 1 ? rank * Sm::GATE : 0, gram_row = ((PC > 1 ? rank * W : 0) + w) * GR;  // first of this block's columns / 8, of this warp's rows
    const int set = WIDE ? lane >> 4 : 0, l = WIDE ? lane & 15 : lane, row1 = w * F + set * FL;  // row1: first of this lane's rows in the block
    const auto ring_u = [&](int position) { return st.u + static_cast<std::size_t>(position & st.u_mask) * kC; };
    const auto key_channel = [&](int r) { return (r == R ? 0 : kQ * (1 + r)) + p * DK; };
    const auto pair_slot = [](int position, int r) { return (position & (kMaxPending - 1)) * R + r; };

    float s[FL][EL];
    float4* const home = reinterpret_cast<float4*>(st.s + static_cast<std::size_t>(row0 + row1) * DK + 4 * l);
    const auto load_state = [&] {
#pragma unroll
        for (int f = 0; f < FL; ++f) {
#pragma unroll
            for (int c = 0; c < EL; c += 4) {
                const float4 q = __ldcs(home + f * L + 4 * c);  // element groups l and l + 16
                s[f][c] = q.x, s[f][c + 1] = q.y, s[f][c + 2] = q.z, s[f][c + 3] = q.w;
            }
        }
    };
    const auto fetch_pairs = [&](int from, int count) {  // keys, corrections and decays of the tokens from .. from + count - 1
#pragma unroll 1
        for (int i = tid; i < count * R * L; i += T) {
            const int t = i / (R * L), r = i / L % R, c = i % L;
            copy_async16(&sm.pk[pair_slot(from + t, r)][c], st.k + (static_cast<std::size_t>((from + t) & st.p_mask) * R + r) * kQ + p * DK + 4 * c);
        }
#pragma unroll 1
        for (int i = tid; i < count * R * (ROWS / 4); i += T) {
            const int t = i / (R * (ROWS / 4)), r = i / (ROWS / 4) % R, c = i % (ROWS / 4);
            copy_async16(&sm.pe[pair_slot(from + t, r)][4 * c], st.e + (static_cast<std::size_t>((from + t) & st.p_mask) * R + r) * kO + row0 + 4 * c);
        }
        if (tid <= st.p_mask / 4) copy_async16(&sm.pa[tid], st.fade + h * (st.p_mask + 1) + 4 * tid);
    };
    const auto fetch_inputs = [&](int pos) {  // the three rows in front of the new ones
#pragma unroll 1
        for (int i = tid; i < 3 * (R + 1) * L; i += T) copy_async16(&sm.uq[i / ((R + 1) * L)][i / L % (R + 1)][i % L], ring_u(pos - 3 + i / ((R + 1) * L)) + key_channel(i / L % (R + 1)) + 4 * (i % L));
#pragma unroll 1
        for (int i = tid; i < 3 * R * ROWS; i += T) copy_async4(&sm.uv[i % ROWS][i / ROWS], ring_u(pos - 3 + i / (R * ROWS)) + kV0 + i / ROWS % R * kO + row0 + i % ROWS);
    };
    const auto add_pairs = [&](int base, int n) {  // s = base state and pending pairs = state before the first new token
        const float* pa = reinterpret_cast<const float*>(sm.pa);
        float total = 0.0f, after = 1.0f;  // total: decay over all pending tokens, minus one
#pragma unroll 1
        for (int t = 0; t < n; ++t) total = fade_both(total, pa[(base + t) & st.p_mask]);
#pragma unroll
        for (int f = 0; f < FL; ++f) {
#pragma unroll
            for (int c = 0; c < EL; ++c) s[f][c] = fade(s[f][c], total);
        }
#pragma unroll 1
        for (int t = n - 1; t >= 0; --t) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float4 k = sm.pk[pair_slot(base + t, r)][l], k2 = WIDE ? sm.pk[pair_slot(base + t, r)][(l + 16) & 31] : k;
#pragma unroll
                for (int f = 0; f < FL; ++f) {
                    const float e = sm.pe[pair_slot(base + t, r)][row1 + f] * after;
                    s[f][0] = fmaf(e, k.x, s[f][0]), s[f][1] = fmaf(e, k.y, s[f][1]), s[f][2] = fmaf(e, k.z, s[f][2]), s[f][3] = fmaf(e, k.w, s[f][3]);
                    if constexpr (WIDE) s[f][4] = fmaf(e, k2.x, s[f][4]), s[f][5] = fmaf(e, k2.y, s[f][5]), s[f][6] = fmaf(e, k2.z, s[f][6]), s[f][7] = fmaf(e, k2.w, s[f][7]);
                }
            }
            after = fade(after, pa[(base + t) & st.p_mask]);
        }
    };
    const auto gate_products = [&] {  // this block's columns of the products for beta (r < R) and alpha (r == R)
        float acc[V] = {};
        if (wt.w_alpha != nullptr) {
#pragma unroll 1
            for (int c = tid; c < Sm::GATE; c += T) {
                const int col = 8 * (gate_col + c);
                float4 x0[M], x1[M];  // all under way at once, not one round trip per token
#pragma unroll
                for (int m = 0; m < M; ++m) x0[m] = load4(in.x.p + m * in.x.stride + col), x1[m] = load4(in.x.p + m * in.x.stride + col + 4);
#pragma unroll
                for (int r = 0; r <= R; ++r) {
                    const uint4 q = sm.wab[r][c];
#pragma unroll
                    for (int m = 0; m < M; ++m) acc[m * (R + 1) + r] = dot8(q, x0[m], x1[m], acc[m * (R + 1) + r]);
                }
            }
        } else if (tid == 0 && (GC == 1 || rank == 0)) {
#pragma unroll
            for (int v = 0; v < V; ++v) {
                const int m = v / (R + 1), r = v % (R + 1);
                acc[v] = r == R ? in.alpha_raw.p[m * in.alpha_raw.stride + h] : in.beta_raw.p[m * in.beta_raw.stride + r * S::kHeads + h];
            }
        }
        reduce_scatter<V>(acc, lane);
        if ((lane & (32 / V - 1)) == 0) sm.gate_part[w][lane / (32 / V)] = acc[0];
    };
    const auto share_gate_sums = [&] {
        if (tid < V) {
            float g = 0.0f;
#pragma unroll
            for (int i = 0; i < W; ++i) g += sm.gate_part[i][tid];
            store_all<GC>(&sm.gate_sum[GC > 1 ? rank : 0][tid], g);
        }
    };
    float a_h, dt_h;
    const auto gate_value = [&](int v) {
        float g = 0.0f;
#pragma unroll
        for (int c = 0; c < GC; ++c) g += sm.gate_sum[c][v];
        return v % (R + 1) == R ? decay_minus_one(a_h, g + dt_h) : sigmoid(g);
    };

    // ==== before the wait: everything that the kernel in front does not write ====
    if (tid == 0) sm.pos = *static_cast<const volatile std::int32_t*>(in.pos);
    const int base = __ldcg(st.tag + (row0 + w * F) / kTagRows);  // of this warp's rows: a block of 128 rows spans two turns
    if (tid == 1) sm.missed = 0;
    load_state();
    a_h = wt.a[h];
    dt_h = wt.dt[h];
    if (wt.w_alpha != nullptr) {
#pragma unroll 1
        for (int i = tid; i < (R + 1) * Sm::GATE; i += T) {
            const int r = i / Sm::GATE, c = i % Sm::GATE;
            copy_async16(&sm.wab[r][c], (r == R ? wt.w_alpha + h * K : wt.w_beta + (r * S::kHeads + h) * K) + 8 * (gate_col + c));
        }
    }
#pragma unroll 1
    for (int i = tid; i < (R + 1) * DK; i += T) copy_async16(&sm.tq[i / DK][i % DK], wt.conv + (key_channel(i / DK) + i % DK) * 4);
#pragma unroll 1
    for (int i = tid; i < R * ROWS; i += T) copy_async16(&sm.tv[i % ROWS][i / ROWS], wt.conv + (kV0 + i / ROWS * kO + row0 + i % ROWS) * 4);
    if (tid < ROWS / 4) copy_async16(&sm.wn[4 * tid], wt.norm + (S::kGateFirst ? row0 : rank * ROWS) + 4 * tid);
    copy_commit();
    sync_workers<T>();
    const int guess = sm.pos, likely = lazy - 1 + M < kMaxPending ? lazy - 1 + M : kMaxPending;  // the most that can be pending if all steps look like this one
    fetch_pairs(guess - likely, likely);
    fetch_inputs(guess);
    copy_commit();
    if constexpr (EarlyX) {
        copy_wait_group<1>();
        sync_workers<T>();
        gate_products();
    }
    copy_wait_all();
    sync_workers<T>();
    if constexpr (EarlyX) {
        share_gate_sums();
        cluster_arrive<GC>();
    }
    int n = guess - base;
    if (n >= 0 && n <= likely) add_pairs(base, n);
    const auto write_state = [&](int pos) {
        const int cap = kMaxPending < st.p_mask + 1 - M ? kMaxPending : st.p_mask + 1 - M;
        if (write_now(base, pos, M, (row0 + w * F) / kTurnRows, lazy, cap)) {
#pragma unroll
            for (int f = 0; f < FL; ++f) {
#pragma unroll
                for (int c = 0; c < EL; c += 4) home[f * L + 4 * c] = make_float4(s[f][c], s[f][c + 1], s[f][c + 2], s[f][c + 3]);
            }
            if (w * F % kTagRows == 0 && lane < (F + kTagRows - 1) / kTagRows) st.tag[(row0 + w * F) / kTagRows + lane] = pos;
        }
    };
    if (n > likely) sm.missed = 1;  // a step of another size came before; n < 0 is only possible while the position is a guess
    if constexpr (EarlyX) {
        cluster_wait<GC, T>();
        if (tid < V) sm.gate[tid] = gate_value(tid);
        if (n <= likely) write_state(guess);
    }
    pdl_wait();
    if (!TriggerWarp && tid == T - 1) {
        __threadfence();
        pdl_trigger();
    }

    // ==== after the wait: the new rows, all under way at once ====
    if (!EarlyX && tid == 0) sm.now = *static_cast<const volatile std::int32_t*>(in.pos);
#pragma unroll 1
    for (int i = tid; i < M * (R + 1) * L; i += T) {
        const int m = i / ((R + 1) * L), r = i / L % (R + 1), c = i % L;
        copy_async16(&sm.uq[3 + m][r][c], (r == R ? in.q.p + m * in.q.stride : in.k.p + m * in.k.stride + r * kQ) + p * DK + 4 * c);
    }
#pragma unroll 1
    for (int i = tid; i < M * R * ROWS; i += T) copy_async4(&sm.uv[i % ROWS][3 * R + i / ROWS], in.v.p + i / (R * ROWS) * in.v.stride + i / ROWS % R * kO + row0 + i % ROWS);
#pragma unroll 1
    for (int i = tid; i < M * ROWS; i += T) copy_async4(&sm.zz[i % ROWS][i / ROWS], in.z.p + i / ROWS * in.z.stride + row0 + i % ROWS);
    copy_commit();
    if constexpr (!EarlyX) gate_products();
    copy_wait_all();
    sync_workers<T>();
    const int pos = EarlyX || !CheckPos ? guess : sm.now;
    if (pos != guess || sm.missed != 0) {  // rare, and the same decision in the whole block
        const bool again = pos != guess || n > likely;  // other warps have their rows right already, and may have written them
        n = pos - base;
        if (again) load_state();
        fetch_pairs(pos - kMaxPending, kMaxPending);
        fetch_inputs(pos);
        copy_commit();
        copy_wait_all();
        sync_workers<T>();
        if (again) add_pairs(base, n);
        if (EarlyX && again) write_state(pos);
    }
    if (!EarlyX) write_state(pos);
    // The ring of the inputs. Now, because stores that are still under way at the end of a kernel hold up the next one by 0.2 to 0.9 us.
#pragma unroll 1
    for (int i = tid; i < M * R * ROWS; i += T) ring_u(pos + i / (R * ROWS))[kV0 + i / ROWS % R * kO + row0 + i % ROWS] = sm.uv[i % ROWS][3 * R + i / ROWS];
    const bool owner = h < S::kKeyHeads && rank == 0;  // this block writes the ring entries of key head p
#pragma unroll 1
    for (int i = tid; i < M * (R + 1) * L && owner; i += T) {
        const int m = i / ((R + 1) * L), r = i / L % (R + 1), c = i % L;
        *reinterpret_cast<float4*>(ring_u(pos + m) + key_channel(r) + 4 * c) = sm.uq[3 + m][r][c];
    }

    // ==== keys and queries: convolution. One thread takes some consecutive tokens of four channels. ====
    constexpr int kRun = V * L > T ? V * L / T : 1, kRuns = M / kRun;
    static_assert(kRun <= M && kRuns * kRun == M);
#pragma unroll 1
    for (int i = tid; i < kRuns * (R + 1) * L; i += T) {
        const int m = i / ((R + 1) * L) * kRun, r = i / L % (R + 1), c = i % L;
        const float4 a = sm.tq[r][4 * c], b = sm.tq[r][4 * c + 1], d = sm.tq[r][4 * c + 2], e = sm.tq[r][4 * c + 3];
        float4 u0 = sm.uq[m][r][c], u1 = sm.uq[m + 1][r][c], u2 = sm.uq[m + 2][r][c];
#pragma unroll
        for (int t = 0; t < kRun; ++t) {
            const float4 u3 = sm.uq[m + t + 3][r][c];
            sm.vec[(m + t) * (R + 1) + r][c] =
                make_float4(silu(fmaf(a.x, u0.x, fmaf(a.y, u1.x, fmaf(a.z, u2.x, a.w * u3.x)))), silu(fmaf(b.x, u0.y, fmaf(b.y, u1.y, fmaf(b.z, u2.y, b.w * u3.y)))),
                            silu(fmaf(d.x, u0.z, fmaf(d.y, u1.z, fmaf(d.z, u2.z, d.w * u3.z)))), silu(fmaf(e.x, u0.w, fmaf(e.y, u1.w, fmaf(e.z, u2.w, e.w * u3.w)))));
            u0 = u1, u1 = u2, u2 = u3;
        }
    }
    if constexpr (EarlyX) {
        sync_workers<T>();
    } else {
        share_gate_sums();
        cluster_arrive<GC>();
        cluster_wait<GC, T>();
        if (tid < V) sm.gate[tid] = gate_value(tid);  // read behind the next barrier
    }

    // ==== products of the new vectors with this warp's state rows and among each other ====
    const auto put_gram = [&](int i, int v, float x) {
        store_all<PC>(&sm.gram[i][v], x);
        if (i == v) store_all<PC>(&sm.ns[v], rsqrtf(fmaxf(x + wt.l2_eps, 1e-24f)) * (v % (R + 1) == R ? wt.q_scale : 1.0f));
    };
    const auto between = [&](int m, int r, int q) {  // how update q of a token changes its update r, q < r
        const int a = m * (R + 1);
        return sm.gate[a + r] * sm.ns[a + r] * sm.gram[a + q][a + r] * sm.ns[a + q];
    };
    const auto value = [&](int v, int j) {  // convolved value for a key vector, gate input for a query; j: row of the block
        const int m = v / (R + 1), r = v % (R + 1);
        if (r == R) return sm.zz[j][m];
        const float4 t = sm.tv[j][r];
        const float* u = &sm.uv[j][m * R + r];
        return silu(fmaf(t.x, u[0], fmaf(t.y, u[R], fmaf(t.z, u[2 * R], t.w * u[3 * R]))));
    };
    const auto output = [&](float read, float z, int j, float& sq) {  // everything but the norm; adds to the sum of squares
        const float o = read * (S::kGateFirst ? silu(z) : 1.0f);
        sq = fmaf(o, o, sq);
        return o * sm.wn[j] * (S::kGateFirst ? 1.0f : sigmoid(z));
    };
    if constexpr (WIDE) {
        constexpr int VB = V > 16 ? V / 16 : 1, VL = V / VB, LD = 4 - kLog2<VL>;  // vectors per lane, lanes with different vectors, log2 of the copies
        constexpr int GL = V > 2 * W * PC ? V / (2 * W * PC) : 1;                 // rows of the Gram matrix per lane
        const int mine = l >> LD, gram1 = ((PC > 1 ? rank * W : 0) + w) * 2 * GL + set * GL;
        const bool first_copy = (l & ((1 << LD) - 1)) == 0;
        float acc[VB][FL], own[VB][FL], eo[VB][FL], sq[VB];
        {
            float rows[FL + GL][8], x[FL + GL];
#pragma unroll
            for (int f = 0; f < FL; ++f) {
#pragma unroll
                for (int i = 0; i < 8; ++i) rows[f][i] = s[f][i];
            }
#pragma unroll
            for (int i = 0; i < GL; ++i) {
                const float4 p4 = sm.vec[(gram1 + i) % V][l], q4 = sm.vec[(gram1 + i) % V][l + 16];
                rows[FL + i][0] = p4.x, rows[FL + i][1] = p4.y, rows[FL + i][2] = p4.z, rows[FL + i][3] = p4.w;
                rows[FL + i][4] = q4.x, rows[FL + i][5] = q4.y, rows[FL + i][6] = q4.z, rows[FL + i][7] = q4.w;
            }
#pragma unroll
            for (int b = 0; b < VB; ++b) {
                products16<VL, FL + GL, 8, VB, 8>(sm.vec, b, 0, mine, l, rows, x);
#pragma unroll
                for (int o = (1 << LD) / 2; o > 0; o >>= 1) {
#pragma unroll
                    for (int f = 0; f < FL + GL; ++f) x[f] += __shfl_xor_sync(0xFFFFFFFFu, x[f], o);
                }
#pragma unroll
                for (int f = 0; f < FL; ++f) acc[b][f] = x[f];
#pragma unroll
                for (int i = 0; i < GL; ++i) {
                    if (first_copy && gram1 + i < V) put_gram(gram1 + i, mine * VB + b, x[FL + i]);
                }
            }
        }
#pragma unroll
        for (int b = 0; b < VB; ++b) {
#pragma unroll
            for (int f = 0; f < FL; ++f) own[b][f] = value(mine * VB + b, row1 + f), eo[b][f] = 0.0f;
        }
        cluster_arrive<PC>();
        cluster_wait<PC, T>();
        if constexpr (R == 3) {
            if (tid < 3 * M) sm.inner[tid / 3][tid % 3] = tid % 3 == 0 ? between(tid / 3, 1, 0) : tid % 3 == 1 ? between(tid / 3, 2, 0) : between(tid / 3, 2, 1);
            sync_workers<T>();
        }
        // One round per token, as below for M = 1.
        float ns[VB], gate[VB];
#pragma unroll
        for (int b = 0; b < VB; ++b) ns[b] = sm.ns[mine * VB + b], gate[b] = sm.gate[mine * VB + b], sq[b] = 0.0f;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float al = sm.gate[m * (R + 1) + R];
            float f3[VB][R];
#pragma unroll
            for (int b = 0; b < VB; ++b) {
                const int v = mine * VB + b;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int vi = m * (R + 1) + r;
                    f3[b][r] = v > vi ? sm.gram[vi][v] * sm.ns[vi] : 0.0f;
                }
                if constexpr (R == 3) {
                    f3[b][1] = fmaf(-f3[b][2], sm.inner[m][2], f3[b][1]);
                    f3[b][0] = fmaf(-f3[b][1], sm.inner[m][0], fmaf(-f3[b][2], sm.inner[m][1], f3[b][0]));
                }
            }
#pragma unroll
            for (int f = 0; f < FL; ++f) {
                float y[VB];
#pragma unroll
                for (int b = 0; b < VB; ++b) {
                    acc[b][f] = (mine * VB + b) / (R + 1) >= m ? fade(acc[b][f], al) : acc[b][f];
                    y[b] = gate[b] * (own[b][f] - ns[b] * acc[b][f]);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int vi = m * (R + 1) + r;
                    const float all = __shfl_sync(0xFFFFFFFFu, y[vi % VB], set * 16 + ((vi / VB) << LD));
#pragma unroll
                    for (int b = 0; b < VB; ++b) acc[b][f] = mine * VB + b > vi ? fmaf(f3[b][r], all, acc[b][f]) : acc[b][f];  // a factor of 0 is not enough: 0 * NaN
                }
#pragma unroll
                for (int b = 0; b < VB; ++b) eo[b][f] = (mine * VB + b) / (R + 1) == m ? gate[b] * (own[b][f] - ns[b] * acc[b][f]) : eo[b][f];
            }
        }
#pragma unroll
        for (int b = 0; b < VB; ++b) {
            const int v = mine * VB + b, mt = v / (R + 1), rt = v % (R + 1);
#pragma unroll
            for (int f = 0; f < FL; ++f) {
                const float x = output(ns[b] * acc[b][f], own[b][f], row1 + f, sq[b]);
                if (first_copy && rt < R) sm.eo[mt * R + rt][row1 + f] = eo[b][f];
                if (first_copy && rt == R) sm.yo[mt][row1 + f] = x;
            }
            sq[b] += __shfl_xor_sync(0xFFFFFFFFu, sq[b], 16);
            if (first_copy && rt == R && set == 0) sm.part[w][mt] = sq[b];
        }
    } else {
    float acc[NB];
    if constexpr (GB == RB) {  // both kinds of rows in one tree: every vector is loaded once
        float rows[F + GR][4], out[NB + NG];
#pragma unroll
        for (int f = 0; f < F; ++f) {
#pragma unroll
            for (int c = 0; c < 4; ++c) rows[f][c] = s[f][c];
        }
#pragma unroll
        for (int i = 0; i < GR; ++i) {
            const float4 q = sm.vec[(gram_row + i) % V][lane];
            rows[F + i][0] = q.x, rows[F + i][1] = q.y, rows[F + i][2] = q.z, rows[F + i][3] = q.w;
        }
        products<V, RB, NB + NG, 16>(sm.vec, 0, lane >> (5 - kLog2<V>), rows, out, lane);
#pragma unroll
        for (int b = 0; b < NB; ++b) acc[b] = out[b];
#pragma unroll
        for (int b = 0; b < NG; ++b) {
            const int i = gram_row + b * GB + (lane >> GDUP) % GB;
            if (i < V && (lane & ((1 << GDUP) - 1)) == 0) put_gram(i, (lane >> GDUP) / GB, out[NB + b]);
        }
    } else {
        products<V, RB, NB, 16>(sm.vec, 0, lane >> (5 - kLog2<V>), s, acc, lane);
        float rows[GR][4], out[NG];
#pragma unroll
        for (int i = 0; i < GR; ++i) {
            const float4 q = sm.vec[(gram_row + i) % V][lane];
            rows[i][0] = q.x, rows[i][1] = q.y, rows[i][2] = q.z, rows[i][3] = q.w;
        }
        products<V, GB, NG, 16>(sm.vec, 0, lane >> (5 - kLog2<V>), rows, out, lane);
#pragma unroll
        for (int b = 0; b < NG; ++b) {
            const int i = gram_row + b * GB + (lane >> GDUP) % GB;
            if (i < V && (lane & ((1 << GDUP) - 1)) == 0) put_gram(i, (lane >> GDUP) / GB, out[b]);
        }
    }

    // ==== row by row: a lane owns one new vector v and one row of every group; update i goes to all later vectors ====
    const int slot = lane >> DUP, v = slot / RB, g = slot % RB, mt = v / (R + 1), rt = v % (R + 1);
    const bool first_copy = (lane & ((1 << DUP) - 1)) == 0;
    float own[NB], eo[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const int j = w * F + b * RB + g;
        eo[b] = 0.0f;
        if (rt < R) {
            const float4 t = sm.tv[j][rt];
            const float* u = &sm.uv[j][mt * R + rt];
            own[b] = silu(fmaf(t.x, u[0], fmaf(t.y, u[R], fmaf(t.z, u[2 * R], t.w * u[3 * R]))));
        } else {
            own[b] = sm.zz[j][mt];
        }
    }
    cluster_arrive<PC>();
    cluster_wait<PC, T>();
    const float ns = sm.ns[v], gate = sm.gate[v];
    if constexpr (R == 3) {
        if (tid < 3 * M) sm.inner[tid / 3][tid % 3] = tid % 3 == 0 ? between(tid / 3, 1, 0) : tid % 3 == 1 ? between(tid / 3, 2, 0) : between(tid / 3, 2, 1);
        sync_workers<T>();
    }
    // y_r = beta_r (v_r - k_r . state before this token) for all updates of a token at once. The corrections are e = y - inner * (earlier e of the token);
    // instead of solving for e first, every later vector uses factors f with sum_r product_r e_r = sum_r f_r y_r.
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float al = sm.gate[m * (R + 1) + R];
        float f[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int vi = m * (R + 1) + r;
            f[r] = v > vi ? sm.gram[vi][v] * sm.ns[vi] : 0.0f;
        }
        if constexpr (R == 3) {
            f[1] = fmaf(-f[2], sm.inner[m][2], f[1]);
            f[0] = fmaf(-f[1], sm.inner[m][0], fmaf(-f[2], sm.inner[m][1], f[0]));
        }
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            acc[b] = mt >= m ? fade(acc[b], al) : acc[b];
            const float mine = gate * (own[b] - ns * acc[b]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float all = __shfl_sync(0xFFFFFFFFu, mine, ((m * (R + 1) + r) * RB + g) << DUP);
                acc[b] = v > m * (R + 1) + r ? fmaf(f[r], all, acc[b]) : acc[b];  // a factor of 0 is not enough: 0 * NaN
            }
            eo[b] = mt == m ? gate * (own[b] - ns * acc[b]) : eo[b];
        }
    }
    float out[NB], sq = 0.0f;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const float o = rt == R ? ns * acc[b] * (S::kGateFirst ? silu(own[b]) : 1.0f) : 0.0f;
        out[b] = o * sm.wn[w * F + b * RB + g] * (S::kGateFirst ? 1.0f : sigmoid(own[b]));
        sq = fmaf(o, o, sq);
    }
#pragma unroll
    for (int o = (RB << DUP) / 2; o >= (1 << DUP); o >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, o);  // over the rows of a group
    if (rt == R && g == 0 && first_copy) sm.part[w][mt] = sq;
    if (first_copy) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int j = w * F + b * RB + g;
            if (rt < R) sm.eo[mt * R + rt][j] = eo[b];
            else sm.yo[mt][j] = out[b];
        }
    }
    }
    sync_workers<T>();
    if (tid < M) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < W; ++i) sum += sm.part[i][tid];
        store_all<C>(&sm.square[rank][tid], sum);
    }
    cluster_arrive<C>();

    // ==== corrections, decays and normalised keys for the next steps. Behind the last arrive, because that waits for stores under way. ====
#pragma unroll 1
    for (int i = tid; i < M * R * (ROWS / 4); i += T) {
        const int m = i / (R * (ROWS / 4)), r = i / (ROWS / 4) % R, c = i % (ROWS / 4);
        *reinterpret_cast<float4*>(st.e + (static_cast<std::size_t>((pos + m) & st.p_mask) * R + r) * kO + row0 + 4 * c) = *reinterpret_cast<const float4*>(&sm.eo[m * R + r][4 * c]);
    }
    if (tid < M && rank == 0) st.fade[h * (st.p_mask + 1) + ((pos + tid) & st.p_mask)] = sm.gate[tid * (R + 1) + R];
#pragma unroll 1
    for (int i = tid; i < M * R * L && owner; i += T) {
        const int m = i / (R * L), r = i / L % R, c = i % L, at = m * (R + 1) + r;
        const float f = sm.ns[at];
        const float4 k = sm.vec[at][c];
        *reinterpret_cast<float4*>(st.k + (static_cast<std::size_t>((pos + m) & st.p_mask) * R + r) * kQ + p * DK + 4 * c) = make_float4(k.x * f, k.y * f, k.z * f, k.w * f);
    }
    cluster_wait<C, T>();

    // ==== output norm; eight neighbouring lanes hold 32 values ====
    static_assert(M * (ROWS / 4) <= T);
    const int items = M * (ROWS / 4), m = tid / (ROWS / 4), c = tid % (ROWS / 4);
    float4 last = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < items) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < C; ++i) sum += sm.square[i][m];
        const float f = rsqrtf(sum * (1.0f / DV) + wt.norm_eps);
        const float4 v4 = *reinterpret_cast<const float4*>(&sm.yo[m][4 * c]);
        last = make_float4(v4.x * f, v4.y * f, v4.z * f, v4.w * f);
        if (to.y != nullptr) *reinterpret_cast<float4*>(to.y + m * kO + row0 + 4 * c) = last;
    }
    if constexpr (ROWS >= 32) {
        if (to.q16 != nullptr) {
            Q81Meta meta;
            const uint2 word = act::quantize_lanes<std::int16_t>(last, meta);
            if (tid < items) {
                *reinterpret_cast<uint2*>(to.q16 + m * kO + row0 + 4 * c) = word;
                if (c % 8 == 0) to.meta[(m * kO + row0 + 4 * c) / 32] = meta;
            }
        }
    }
}

template <class S, int M, int F, int W, bool EarlyX, bool TriggerWarp>
__global__ __launch_bounds__(32 * W + 32, 1) void decode_kernel(Weights wt, State st, Input in, Output to, int lazy) {
    decode_body<S, M, F, W, EarlyX, TriggerWarp>(wt, st, in, to, lazy);
}

}  // namespace detail

// ============================================================================
// Host side
// ============================================================================
struct Config {
    int rows_per_warp = 8, warps = 8;  // rows_per_warp * warps state rows per block; kValue / that = blocks per head. See decode() for the shapes on offer
    int lazy = 4;                      // a block of rows writes its state every `lazy` tokens; a power of two, 1 .. 16
    bool early_x = false;              // x AND the position are complete before the kernel in front starts, see the top
};

// launch() of sm120_common.cuh with a cluster size.
template <typename... KArgs, typename... Args>
inline cudaError_t launch_cluster(void (*kernel)(KArgs...), int blocks, int cluster, int threads, std::size_t smem, cudaStream_t stream, bool pdl, Args... args) {
    const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    if (e != cudaSuccess) return e;
    cudaLaunchAttribute attr[2]{};
    int count = 0;
    if (cluster > 1) {
        attr[count].id = cudaLaunchAttributeClusterDimension;
        attr[count].val.clusterDim.x = static_cast<unsigned>(cluster);
        attr[count].val.clusterDim.y = 1;
        attr[count++].val.clusterDim.z = 1;
    }
    if (pdl) {
        attr[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[count++].val.programmaticStreamSerializationAllowed = 1;
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(blocks));
    cfg.blockDim = dim3(static_cast<unsigned>(threads));
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = static_cast<unsigned>(count);
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// TriggerWarp = false is only for comparisons.
template <class S, int M, int F, int W, bool TriggerWarp = true>
inline cudaError_t decode_with(const Weights& w, const State& st, const Input& in, const Output& to, const Config& c, cudaStream_t stream, bool pdl) {
    using Sm = detail::DecodeShared<S, M, F, W>;
    if constexpr (sizeof(Sm) <= 101376) {  // the most that one block can get
        if (w.K != S::kWidth || !(w.norm_eps > 0.0f) || (to.q16 != nullptr && (F * W < 32 || to.meta == nullptr))) return cudaErrorInvalidValue;
        const auto kernel = c.early_x ? detail::decode_kernel<S, M, F, W, true, TriggerWarp> : detail::decode_kernel<S, M, F, W, false, TriggerWarp>;
        return launch_cluster(kernel, S::kHeads * Sm::C, Sm::C, 32 * (W + TriggerWarp), sizeof(Sm), stream, pdl, w, st, in, to, c.lazy);
    }
    return cudaErrorNotSupported;
}

template <class S, int M>
inline cudaError_t decode(const Weights& w, const State& st, const Input& in, const Output& to, const Config& c, cudaStream_t stream, bool pdl) {
    const int shape = c.rows_per_warp * 100 + c.warps;
    if constexpr (M == 3) {
        return decode<S, kRows<M>>(w, st, in, to, c, stream, pdl);
    } else if constexpr (S::kValue == 128) {
        if (shape == 808) return decode_with<S, M, 8, 8>(w, st, in, to, c, stream, pdl);
        if (shape == 1608) return decode_with<S, M, 16, 8>(w, st, in, to, c, stream, pdl);
        if constexpr (M >= 4) {
            if (shape == 1604) return decode_with<S, M, 16, 4>(w, st, in, to, c, stream, pdl);
        }
    } else {
        if (shape == 408) return decode_with<S, M, 4, 8>(w, st, in, to, c, stream, pdl);
        if (shape == 808) return decode_with<S, M, 8, 8>(w, st, in, to, c, stream, pdl);
        if constexpr (M >= 4) {
            if (shape == 804) return decode_with<S, M, 8, 4>(w, st, in, to, c, stream, pdl);
        }
    }
    return cudaErrorInvalidValue;
}

template <class S, int M>
inline cudaError_t decode(const Weights& w, const State& st, const Input& in, float* y, const Config& c, cudaStream_t stream, bool pdl) {
    return decode<S, M>(w, st, in, Output{y, nullptr, nullptr}, c, stream, pdl);
}

// Two blocks per head, if they and the first blocks of the next kernel find free SMs; otherwise one. Tuned on RTX 5090 (170 SMs) and 5070 (48 SMs).
// early_x stays false: only the caller knows the kernels in front.
template <class S>
inline Config default_config(const Card& card, int M) {
    Config c;
    const bool two = 4 * 2 * S::kHeads <= 3 * card.sm_count;
    c.lazy = M <= 2 ? 4 : 1;
    if constexpr (S::kValue == 128) {
        const bool four = M == 3 || M == 4;
        c.rows_per_warp = two && M == 8 ? 8 : 16;  // M = 1 and 2: one block per head
        c.warps = two && four ? 4 : 8;
        if (!two || four) c.lazy = 8;  // fewer state writes; on a card with little memory bandwidth they pay for every M
    } else {
        const bool one = !two && M <= 4;  // with M = 8 the arithmetic needs the second SM, also when the card has just enough of them
        c.rows_per_warp = one ? 8 : 4;
        c.warps = 8;
    }
    return c;
}

}  // namespace strata::cuda::sm120_v3::linear_attention
