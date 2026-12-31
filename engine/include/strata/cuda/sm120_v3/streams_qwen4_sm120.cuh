#pragma once
// streams_qwen4_sm120.cuh — the four residual streams of Qwen4 on NVIDIA Blackwell (sm_120 / sm_120a).
//
// State per token: H[4][2048]. In front of every attention and every feed-forward part the model reads the streams, and the result y of the
// part goes back into them (public definition of the model, own notation):
//   H_s  = H_s + j_s * y                                       y, j: result and write weights of the part before
//   N_s  = norm_s * H_s / sqrt(mean(H_s^2) + eps)              each stream on its own; norm in the form of the GGUF file (1 + w)
//   low  = silu(down * N / 4)                                  down: 256 x 8192
//   j_s  = 2 * sigmoid(inject_s * N / 4)                       inject: 4 x 8192, stored as rows 256 .. 259 of the same matrix
//   x    = 1/4 * sum over s of sigmoid(up * low)_s * N_s       up: 8192 x 256, x: 2048 values, the input of the next part
// Start: H_s = embedding for all s. End: the same read without inject; its x goes into the output matrix.
//
// Two ways to run it:
//
//   launch_qwen_read()   everything, with both weight products, in TWO launches. M = 1, 4, 8.
//       1. down: every CTA takes 1024 columns of a stream and some rows. It adds j * y on the fly and multiplies without the RMS factor,
//          because the factor is one number per stream and the product is linear. It writes partial sums and changes nothing else.
//       2. up: every CTA adds the partial sums, applies the RMS factors and SiLU, multiplies its rows of `up`, combines the streams for 32
//          values of x, quantises them, and stores its part of the new H. It loads its weights while kernel 1 is still running.
//
//   launch_qwen_norm(), launch_qwen_low(), launch_qwen_mix()   the steps between the products, for any M (prompts too), when the two
//       products run elsewhere: norm -> [down 260 x 8192] -> low -> [up 8192 x 256] -> mix.
//       Input of the two products: ActQ16 (Out<Q>::q) is the fast one, but not exact, because a large channel takes the last digits of the 31 values that share
//       its scale. Error of x:
//         real reads             3.4e-5 on average, 1.1e-4 at worst (80 reads)
//         realistic outliers     3.9e-5. The largest norm weight of the real file is 14, so a normed channel stays below sqrt(2048) * 14 = 630
//         stress                 2.1e-4 over the ordinary channels, 4.6e-3 (RTX 5090) and 6.4e-3 (RTX 5070) over all channels in Task 26b's test. Norm weights of 9000 and
//                                -7000, which the real file does not have
//       With FP32 inputs (Out<Q>::f, ActF32) x is exact to 1e-7, like the fused read, and the products are slower.
//
// Which one: qwen_fused_wins() tells.
//
// Every launch that gets a result y adds it to H. Running a read twice adds y twice. add.inject and inject must be different buffers: a call with the same
// buffer returns cudaErrorInvalidValue and launches nothing.
//
// Q is std::int8_t (ActQ81) or std::int16_t (ActQ16); the FP32 copy in Out<Q>::f comes along if it is not null.
//
// PDL. Every kernel waits before it reads or writes anything that changes. Kernel 1 of launch_qwen_read triggers before its wait. That is
// safe because the only kernel that can start on it is kernel 2, which reads nothing but weights before its own wait and triggers after it.
// Do not put another kernel between the two launches. Kernel 2 is a checkpoint, unless QwenConfig::early_trigger is set.
//
// EARLY TRIGGERS, the full rule. A kernel that triggers after its own wait is a checkpoint: when the kernel behind it starts, everything that was launched
// before the checkpoint is complete. Behind a kernel that triggers early nothing newer than the last checkpoint allows is certain. So a kernel may read before
// its own wait only constant data, and those results of the chain that were written in front of the last checkpoint. An early trigger is allowed only
// where every later kernel keeps to this; usually that means: every kernel waits before it reads anything that the chain writes. A chain needs at least one checkpoint per
// layer. Ordinary tests hardly ever see a violation: test with a late producer at the kernel that wrote the data.

#include "dense_sm120.cuh"
#include "glue_sm120.cuh"

namespace strata::cuda::sm120_v3::streams {

using glue::Out;
using glue::Trigger;

constexpr int kQwenDim = 2048, kQwenWide = 4 * kQwenDim, kQwenRank = 256, kQwenDownRows = kQwenRank + 4;
constexpr float kQwen4Eps = 1e-6f;  // QwenRead::eps
constexpr int kQwenSlices = 8, kQwenSliceCols = kQwenWide / kQwenSlices;

// The result of the part in front: y + y2_gate * y2 for each token. y = nullptr: nothing to add, H stays as it is.
struct QwenResult {
    const float* y;        // [M][2048]
    const float* y2;       // [M][2048] or null: a second result, for example of the shared expert
    const float* y2_gate;  // [M] or null (1)
    const float* inject;   // [M][4], from the read in front of that part

    // The routed experts one by one instead of their finished sum: y holds y_rows rows for each token, and the step adds them up, j = 0, 1, ..:
    //   v = 0;  v = fma(y_gates[m * y_rows + j], y[m * token stride + j * y_row_stride + n], v)      bit by bit what the down kernels compute today
    //   v = v + y[..]                                                                               without y_gates: the gates are already in the rows (other bits)
    // Values between the rows and behind the last one are never read. Every token has all y_rows rows: there are no empty ones. y_rows = 1 without y_gates is the
    // finished sum. In the fused read only at M = 1; launch_qwen_norm() and launch_qwen_add() take rows for every M. qwen_rows_win() tells where it pays.
    int y_rows = 1;                  // 1 to 8
    int y_row_stride = 2048;         // floats from one row to the next, a multiple of 4
    int y_token_stride = 0;          // floats from one token to the next, a multiple of 4; 0: y_rows * y_row_stride
    const float* y_gates = nullptr;  // [M][y_rows]
};

struct QwenRead {
    float* H;                  // [M][8192], updated in place
    QwenResult add;
    const float* norm;         // [8192]
    const std::uint8_t* down;  // 260 x 8192, or 256 x 8192 if inject is null
    const std::uint8_t* up;    // 8192 x 256
    float* scratch;            // qwen_scratch_floats(M) values, 16-byte aligned
    float* inject;             // [M][4] write weights for the next read; must not be add.inject. null at the last read
    int M;
    float eps;
};
// The partial sums of kernel 1, then [M][2048] for the sum of the experts' rows (QwenResult::y_rows).
constexpr std::size_t qwen_partial_floats(int M) { return static_cast<std::size_t>(M) * (kQwenDownRows + 1) * kQwenSlices; }
constexpr std::size_t qwen_scratch_floats(int M) { return qwen_partial_floats(M) + static_cast<std::size_t>(M) * kQwenDim; }

struct QwenConfig;
inline QwenConfig default_config_qwen(const Card& card, dense::Fmt fmt, int M);

struct QwenConfig {
    dense::Fmt fmt = dense::Fmt::Q8_0;  // Q8_0 or BF16, both matrices
    int down_warps = 8;                 // rows per CTA = down_warps * down_rows
    int down_rows = 4;                  // rows per warp: 2 or 4
    int up_rows = 2;                    // values of x per warp: 2 or 4
    bool link = true;                   // false: no PDL between the two kernels (tests, serial graphs)
    bool early_trigger = false;         // kernel 2 triggers before its wait as well and is no checkpoint any more, see the rule at the top
};

// The default form. Fused is exact, separate with ActQ16 inputs is not (numbers at the top), so speed alone does not decide.
//   M = 1: fused, 1.5 to 1.9 times faster on an RTX 5090 (170 SMs) and an RTX 5070 (46 SMs).
//   M = 4: fused, 1.2 times faster on the 5090; on the 5070 it takes 3 to 7% longer and is kept because it is exact.
//   M = 8: separate on both. The fused read takes 4% longer on the 5090 and 23% on the 5070. In the complete decoder (Task 26b) separate saves 177 of 5373 us and 872 of
//          13404 us per step, and with real weights it passes the distribution test: mean KL 3.6e-8, 3.0e-8 with the fused read, limit 1e-7 (32 positions, one text).
// With kQwenSeparateAtM8 = false large cards take the exact fused read at M = 8.
constexpr bool kQwenSeparateAtM8 = true;
inline bool qwen_fused_wins(const Card& card, int M) { return M <= 4 || (!kQwenSeparateAtM8 && card.sm_count >= 140); }
// QwenConfig::early_trigger: no. Alone, a read in front of a large product gains up to 1 us on an RTX 5090, but both complete decoders lost with it in the stream
// kernels, up to 100 us per step.
inline bool qwen_early_pays(const Card&, int) { return false; }
// M = 1: tuned in the whole Qwen4 step (Task 26b), not in a chain of reads. RTX 5090 (170 SMs): 16 warps with 2 rows instead of 8 with 4 saves 59 us per token over the 80
// reads. RTX 5070 (46 SMs): up_rows 4 instead of 2 saves 12 us. Cards between them keep the setting that was the fastest in the chain of reads on both.
// M = 4 and 8: from the chain of reads. Registers per thread times threads must stay within 64 K per block, so eight tokens take two rows per warp.
inline QwenConfig default_config_qwen(const Card& card, dense::Fmt fmt, int M) {
    QwenConfig c;
    c.fmt = fmt;
    if (M == 8) c.down_rows = 2;
    if (M == 1 && card.sm_count >= 140) {
        c.down_warps = 16;
        c.down_rows = 2;
    }
    if (M == 1 && card.sm_count < 60) c.up_rows = 4;
    return c;
}
// ============================================================================
// Weights: one lane holds 32 columns of a row
// ============================================================================
template <dense::Fmt F> struct Cols32;
template <> struct Cols32<dense::Fmt::Q8_0> {
    using Raw = dense::Q80Weights::W;
    __device__ __forceinline__ static constexpr std::uint32_t row_bytes(int K) { return static_cast<std::uint32_t>(K) / 32u * 34u; }
    struct Unit { dense::IntUnit d; float back; };
    __device__ __forceinline__ static void load(Raw& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) { dense::Q80Weights::load(w, base, row, u); }
    __device__ __forceinline__ static void decode(Unit& o, const Raw& w, std::uint32_t u) {
        dense::Q80Weights::decode(o.d, w, u, 0u, nullptr);
        o.back = -32896.0f * o.d.s[0];
    }
    // Weights 4 i .. 4 i + 3, exact: a byte b in bits 8 to 15 of 0x47000000 is the float 32768 + b.
    __device__ __forceinline__ static void four(const Unit& o, int i, float (&f)[4]) {
        const uint4 v = o.d.q[i >> 2];
        const std::uint32_t q = ((i & 3) == 0 ? v.x : (i & 3) == 1 ? v.y : (i & 3) == 2 ? v.z : v.w) ^ 0x80808080u;
        f[0] = fmaf(__uint_as_float(__byte_perm(q, 0x47000000u, 0x7504)), o.d.s[0], o.back);
        f[1] = fmaf(__uint_as_float(__byte_perm(q, 0x47000000u, 0x7514)), o.d.s[0], o.back);
        f[2] = fmaf(__uint_as_float(__byte_perm(q, 0x47000000u, 0x7524)), o.d.s[0], o.back);
        f[3] = fmaf(__uint_as_float(__byte_perm(q, 0x47000000u, 0x7534)), o.d.s[0], o.back);
    }
};
template <> struct Cols32<dense::Fmt::BF16> {
    struct Raw { uint4 v[4]; };
    using Unit = Raw;
    __device__ __forceinline__ static constexpr std::uint32_t row_bytes(int K) { return static_cast<std::uint32_t>(K) * 2u; }
    __device__ __forceinline__ static void load(Raw& w, const std::uint8_t* base, std::uint32_t row, std::uint32_t u) {
#pragma unroll
        for (int i = 0; i < 4; ++i) w.v[i] = load_stream16(base + (row + 64u * u + 16u * static_cast<std::uint32_t>(i)));
    }
    __device__ __forceinline__ static void decode(Unit& o, const Raw& w, std::uint32_t) { o = w; }
    __device__ __forceinline__ static void four(const Unit& o, int i, float (&f)[4]) {
        const uint4 v = o.v[i >> 1];
        const std::uint32_t p = (i & 1) ? v.z : v.x, q = (i & 1) ? v.w : v.y;
        f[0] = __uint_as_float(p << 16);
        f[1] = __uint_as_float(p & 0xFFFF0000u);
        f[2] = __uint_as_float(q << 16);
        f[3] = __uint_as_float(q & 0xFFFF0000u);
    }
};

__device__ __forceinline__ float rms_factor(float sum, int n, float eps) { return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, static_cast<float>(n)), eps))); }
__device__ __forceinline__ float4 fma4s(float a, float4 b, float4 c) {
    return make_float4(__fmaf_rn(a, b.x, c.x), __fmaf_rn(a, b.y, c.y), __fmaf_rn(a, b.z, c.z), __fmaf_rn(a, b.w, c.w));
}
__device__ __forceinline__ float square4(float4 v) { return __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x)))); }

// Tokens that a loop over the weights takes at once. ptxas issues the loads of all unrolled tokens together, four registers each; only a real loop stops it.
template <int M> constexpr int kPassTokens = 1;

// qwen_partial_floats(M) for device code.
template <int M> constexpr std::size_t kPartialFloats = static_cast<std::size_t>(M) * (kQwenDownRows + 1) * kQwenSlices;

// Four values of the result y of token m. kRows: added up from the rows in ascending order; all loads are issued together.
constexpr int kQwenMaxRows = 8;
template <bool kRows>
__device__ __forceinline__ float4 qwen_result(const QwenResult& r, int m, int word) {
    if constexpr (!kRows) {
        return reinterpret_cast<const float4*>(r.y)[static_cast<std::size_t>(m) * (kQwenDim / 4) + word];
    } else {
        const float4* p = reinterpret_cast<const float4*>(r.y + static_cast<std::size_t>(m) * r.y_token_stride) + word;
        float4 t[kQwenMaxRows], v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float g[kQwenMaxRows];
#pragma unroll
        for (int j = 0; j < kQwenMaxRows; ++j) {
            const bool live = j < r.y_rows;
            t[j] = live ? p[static_cast<std::size_t>(j) * (r.y_row_stride / 4)] : v;
            g[j] = live && r.y_gates != nullptr ? r.y_gates[m * r.y_rows + j] : 1.0f;
        }
#pragma unroll
        for (int j = 0; j < kQwenMaxRows; ++j) {
            if (j < r.y_rows) v = r.y_gates != nullptr ? fma4s(g[j], t[j], v) : glue::add4(v, t[j]);
        }
        return v;
    }
}
// Four values of the new H of token m. word: float4 index inside the stream.
template <bool kRows = false>
__device__ __forceinline__ float4 new_h4(const float* H, const QwenResult& r, int m, int stream, int word, float4* sum = nullptr) {
    const float4 h = reinterpret_cast<const float4*>(H)[(static_cast<std::size_t>(m) * 4 + stream) * (kQwenDim / 4) + word];
    if (r.y == nullptr) return h;
    const std::size_t at = static_cast<std::size_t>(m) * (kQwenDim / 4) + word;
    float4 y = qwen_result<kRows>(r, m, word);
    if constexpr (kRows) {
        if (sum != nullptr) *sum = y;
    }
    if (r.y2 != nullptr) y = fma4s(r.y2_gate != nullptr ? r.y2_gate[m] : 1.0f, reinterpret_cast<const float4*>(r.y2)[at], y);
    return fma4s(r.inject[4 * m + stream], y, h);
}

// ============================================================================
// Fused read, kernel 1. Grid: x = slice of 1024 columns, y = group of rows.
// ============================================================================
template <dense::Fmt F, int M, int FR, bool kRows = false>
__global__ void qwen_down_kernel(QwenRead a) {
    using W = Cols32<F>;
    constexpr int NV = FR * M;
    static_assert(NV <= 32, "one lane per result in the reduction");
    // Word i of lane l lies at [i][l]: neighbouring lanes read neighbouring words. The natural order would put them 128 bytes apart, on the same
    // memory banks, and split every load into 32 passes.
    __shared__ float4 x[M][8][32];
    __shared__ float squares[M][16];

    pdl_trigger();  // before the wait on purpose, see the top of the file
    const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5), warps = static_cast<int>(blockDim.x >> 5);
    const int slice = static_cast<int>(blockIdx.x), stream = slice >> 1, rows = a.inject != nullptr ? kQwenDownRows : kQwenRank;
    const int row0 = (static_cast<int>(blockIdx.y) * warps + warp) * FR;
    const std::uint32_t u = static_cast<std::uint32_t>(slice * 32 + lane);
    typename W::Raw w[FR];
#pragma unroll
    for (int r = 0; r < FR; ++r) W::load(w[r], a.down, static_cast<std::uint32_t>(min(row0 + r, rows - 1)) * W::row_bytes(kQwenWide), u);
    // The norm weights do not change either, and in a real model they come from the DRAM. Blocks with less than eight warps take several words per thread.
    constexpr int kWords = 4;
    float4 g[kWords];
#pragma unroll
    for (int i = 0; i < kWords; ++i) {
        const int at = static_cast<int>(threadIdx.x) + i * 32 * warps;
        if (at < kQwenSliceCols / 4) g[i] = reinterpret_cast<const float4*>(a.norm)[stream * (kQwenDim / 4) + (slice & 1) * (kQwenSliceCols / 4) + at];
    }

    pdl_wait();
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < kWords; ++k) {
            const int i = static_cast<int>(threadIdx.x) + k * 32 * warps;
            if (i >= kQwenSliceCols / 4) break;
            float4 sum;
            const int word = (slice & 1) * (kQwenSliceCols / 4) + i;
            const float4 h = new_h4<kRows>(a.H, a.add, m, stream, word, &sum);
            if constexpr (kRows) {  // kernel 2 reads the finished sum; the first group of the two slices of stream 0 writes it
                if (blockIdx.y == 0 && stream == 0) reinterpret_cast<float4*>(a.scratch + kPartialFloats<M>)[m * (kQwenDim / 4) + word] = sum;
            }
            s += square4(h);
            x[m][i & 7][i >> 3] = make_float4(h.x * g[k].x, h.y * g[k].y, h.z * g[k].z, h.w * g[k].w);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        if (lane == 0) squares[m][warp] = s;
    }
    __syncthreads();

    float acc[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) acc[i] = 0.0f;
    typename W::Unit d[FR];
#pragma unroll
    for (int r = 0; r < FR; ++r) W::decode(d[r], w[r], u);
    constexpr int C = kPassTokens<M>;
#pragma unroll 1
    for (int pass = 0; pass < M; pass += C) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float f[FR][4];
#pragma unroll
            for (int r = 0; r < FR; ++r) W::four(d[r], i, f[r]);
#pragma unroll
            for (int m = 0; m < C; ++m) {
                const float4 v = x[pass + m][i][lane];
#pragma unroll
                for (int r = 0; r < FR; ++r) acc[r * M + m] = fmaf(f[r][3], v.w, fmaf(f[r][2], v.z, fmaf(f[r][1], v.y, fmaf(f[r][0], v.x, acc[r * M + m]))));
            }
        }
#pragma unroll
        for (int r = 0; r < FR; ++r) dense::rotate<M, C>(acc + r * M);
    }
    dense::reduce_scatter<NV, 16>(acc, lane);
    int value;
    bool owner;
    dense::result_place(NV, 32, lane, value, owner);
    const int row = row0 + value / M, m = value % M;
    if (owner && row < rows) a.scratch[(static_cast<std::size_t>(m) * (kQwenDownRows + 1) + row) * kQwenSlices + slice] = acc[0];
    if (blockIdx.y == 0 && warp == 0 && lane < M) {
        float s = 0.0f;
        for (int k = 0; k < warps; ++k) s += squares[lane][k];
        a.scratch[(static_cast<std::size_t>(lane) * (kQwenDownRows + 1) + kQwenDownRows) * kQwenSlices + slice] = s;
    }
}

// ============================================================================
// Fused read, kernel 2. Grid: x = block of 32 values of the result. Warp: UR values; lane: stream and 32 columns of `up`.
// One warp more than needed has no loads under way and triggers.
// ============================================================================
template <dense::Fmt F, int M, int UR, typename Q>
__global__ void qwen_up_kernel(QwenRead a, Out<Q> out, bool early) {
    if (early) pdl_trigger();
    using W = Cols32<F>;
    constexpr int kWork = 32 / UR * 32;  // threads that work
    __shared__ float factor[M][4];
    __shared__ float4 low[M][8][8];  // word i of column block c at [i][c], for the same reason
    __shared__ float4 y[M][8];
    __shared__ float n[M][32][4];  // norm * new H for the values of this block; in registers it would cost UR * M of them

    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5, stream = lane >> 3, col = lane & 7;
    const bool works = t < kWork;
    const int n0 = static_cast<int>(blockIdx.x) * 32 + warp * UR;
    typename W::Raw w[UR];
    float g[UR];
    if (works) {
#pragma unroll
        for (int o = 0; o < UR; ++o) g[o] = col == 0 ? a.norm[stream * kQwenDim + n0 + o] : 0.0f;
#pragma unroll
        for (int o = 0; o < UR; ++o) W::load(w[o], a.up, static_cast<std::uint32_t>(stream * kQwenDim + n0 + o) * W::row_bytes(kQwenRank), static_cast<std::uint32_t>(col));
        pdl_wait();
    } else {
        pdl_wait_fence_trigger();
    }

    const auto sums = [&a](int m, int row) { return reinterpret_cast<const float4*>(a.scratch) + (static_cast<std::size_t>(m) * (kQwenDownRows + 1) + row) * (kQwenSlices / 4); };
    if (t < 4 * M) {
        const int m = t >> 2, s = t & 3;
        const float4 q = sums(m, kQwenDownRows)[s >> 1];
        factor[m][s] = rms_factor((s & 1) ? q.z + q.w : q.x + q.y, kQwenDim, a.eps);
    }
    // The new H for the values of this warp, one stream per eight lanes.
    // All loads come before the first store: nvcc cannot move a load of H over a store to H, and each such pair would wait for the memory.
    // Four tokens at a time, because the loads of eight need too many registers.
    if (works && col == 0) {
        constexpr int P = M > 4 ? 4 : M, V = UR * P;
        const bool add = a.add.y != nullptr, two = add && a.add.y2 != nullptr;
#pragma unroll 1
        for (int m0 = 0; m0 < M; m0 += P) {
            float h[V], r[V], r2[V], j[P], q[P];
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const std::size_t m = static_cast<std::size_t>(m0 + i % P);
                const int at = n0 + i / P;
                h[i] = a.H[m * kQwenWide + stream * kQwenDim + at];
                r[i] = add ? a.add.y[m * kQwenDim + at] : 0.0f;
                r2[i] = two ? a.add.y2[m * kQwenDim + at] : 0.0f;
            }
#pragma unroll
            for (int m = 0; m < P; ++m) {
                j[m] = add ? a.add.inject[4 * (m0 + m) + stream] : 0.0f;
                q[m] = two && a.add.y2_gate != nullptr ? a.add.y2_gate[m0 + m] : 1.0f;
            }
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const int m = i % P, o = i / P;
                if (two) r[i] = __fmaf_rn(q[m], r2[i], r[i]);
                if (add) h[i] = __fmaf_rn(j[m], r[i], h[i]);
                n[m0 + m][warp * UR + o][stream] = h[i] * g[o];
            }
            if (add) {
#pragma unroll
                for (int i = 0; i < V; ++i) a.H[static_cast<std::size_t>(m0 + i % P) * kQwenWide + stream * kQwenDim + n0 + i / P] = h[i];
            }
        }
    }
    __syncthreads();
    const auto combine = [&](int m, int row) {
        const float4* p = sums(m, row);
        const float4 l = p[0], r = p[1];
        const float s = __fmaf_rn(factor[m][1], l.z + l.w, __fmul_rn(factor[m][0], l.x + l.y));
        return 0.25f * __fmaf_rn(factor[m][3], r.z + r.w, __fmaf_rn(factor[m][2], r.x + r.y, s));
    };
#pragma unroll
    for (int i = 0; i < (M * kQwenRank + kWork - 1) / kWork; ++i) {
        const int at = t + i * kWork;
        if (works && at < M * kQwenRank) {
            const float v = combine(at / kQwenRank, at % kQwenRank);
            const int word = (at % kQwenRank) >> 2;
            reinterpret_cast<float*>(&low[at / kQwenRank][word & 7][word >> 3])[at & 3] = v * glue::sigmoid(v);
        }
    }
    if (blockIdx.x == 0 && t < 4 * M && a.inject != nullptr) a.inject[t] = 2.0f * glue::sigmoid(combine(t >> 2, kQwenRank + (t & 3)));
    __syncthreads();

    if (works) {
        float acc[UR * M];
#pragma unroll
        for (int i = 0; i < UR * M; ++i) acc[i] = 0.0f;
        constexpr int C = kPassTokens<M>;
#pragma unroll 1
        for (int pass = 0; pass < M; pass += C) {
#pragma unroll
            for (int o = 0; o < UR; ++o) {
                typename W::Unit d;
                W::decode(d, w[o], static_cast<std::uint32_t>(col));
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float f[4];
                    W::four(d, i, f);
#pragma unroll
                    for (int m = 0; m < C; ++m) {
                        const float4 v = low[pass + m][i][col];
                        acc[o * M + m] = fmaf(f[3], v.w, fmaf(f[2], v.z, fmaf(f[1], v.y, fmaf(f[0], v.x, acc[o * M + m]))));
                    }
                }
                dense::rotate<M, C>(acc + o * M);
            }
        }
#pragma unroll
        for (int i = 0; i < UR * M; ++i) {
            float v = acc[i];
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            v = col == 0 ? glue::sigmoid(v) * (n[i % M][warp * UR + i / M][stream] * factor[i % M][stream]) : 0.0f;
#pragma unroll
            for (int o = 16; o > 4; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) reinterpret_cast<float*>(y[i % M])[warp * UR + i / M] = 0.25f * v;
        }
    }
    __syncthreads();
    if (t < (8 * M + 31) / 32 * 32) {
        const int m = t >> 3;
        const bool live = m < M;
        glue::emit4<Q>(out, static_cast<std::size_t>(m) * (kQwenDim / 4) + blockIdx.x * 8 + (t & 7), live ? y[m][t & 7] : make_float4(0.0f, 0.0f, 0.0f, 0.0f), live);
    }
}

// ============================================================================
// The steps between the products, any M
// ============================================================================
// Grid: x = stream, y = token. 512 threads.
template <typename Q, bool kEarly, bool kRows = false>
__global__ void qwen_norm_kernel(float* H, QwenResult add, const float* norm, float* factor, Out<Q> out, float eps) {
    __shared__ float chunk[glue::kMaxChunks];
    glue::enter<kEarly>();
    const int t = static_cast<int>(threadIdx.x), s = static_cast<int>(blockIdx.x), m = static_cast<int>(blockIdx.y);
    const std::size_t word = (static_cast<std::size_t>(m) * 4 + s) * (kQwenDim / 4) + t;
    const float4 h[1] = {new_h4<kRows>(H, add, m, s, t)}, g = reinterpret_cast<const float4*>(norm)[s * (kQwenDim / 4) + t];
    if (add.y != nullptr) reinterpret_cast<float4*>(H)[word] = h[0];
    const float r = glue::inverse_rms<1>(h, chunk, kQwenDim / 128, kQwenDim, eps);
    if (t == 0) factor[4 * m + s] = r;
    glue::emit4<Q>(out, word, glue::scale4(h[0], r, g), true);
}

// d[M][260 or 256] -> low (256 values) and inject. Grid: y = token. 96 threads.
template <typename Q, bool kEarly>
__global__ void qwen_low_kernel(const float* d, Out<Q> low, float* inject, int rows) {
    glue::enter<kEarly>();
    const int t = static_cast<int>(threadIdx.x), m = static_cast<int>(blockIdx.y);
    const float* p = d + static_cast<std::size_t>(m) * rows;
    if (t < kQwenRank / 4) {
        const float4 v = reinterpret_cast<const float4*>(p)[t];
        const auto f = [](float a) { a *= 0.25f; return a * glue::sigmoid(a); };
        glue::emit4<Q>(low, static_cast<std::size_t>(m) * (kQwenRank / 4) + t, make_float4(f(v.x), f(v.y), f(v.z), f(v.w)), true);
    } else if (t < kQwenRank / 4 + 4 && inject != nullptr) {
        inject[4 * m + t - kQwenRank / 4] = 2.0f * glue::sigmoid(0.25f * p[kQwenRank + t - kQwenRank / 4]);
    }
}

// u[M][8192] = up * low, H and factor from qwen_norm_kernel -> x. Grid: x = piece of x, y = token.
template <typename Q, bool kEarly>
__global__ void qwen_mix_kernel(const float* u, const float* H, const float* norm, const float* factor, Out<Q> out) {
    glue::enter<kEarly>();
    const int w = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), m = static_cast<int>(blockIdx.y);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const std::size_t at = (static_cast<std::size_t>(m) * 4 + s) * (kQwenDim / 4) + w;
        const float4 a = reinterpret_cast<const float4*>(u)[at], h = reinterpret_cast<const float4*>(H)[at], g = reinterpret_cast<const float4*>(norm)[s * (kQwenDim / 4) + w];
        const float4 n = glue::scale4(h, factor[4 * m + s], g);
        acc = make_float4(__fmaf_rn(glue::sigmoid(a.x), n.x, acc.x), __fmaf_rn(glue::sigmoid(a.y), n.y, acc.y), __fmaf_rn(glue::sigmoid(a.z), n.z, acc.z),
                          __fmaf_rn(glue::sigmoid(a.w), n.w, acc.w));
    }
    glue::emit4<Q>(out, static_cast<std::size_t>(m) * (kQwenDim / 4) + w, make_float4(0.25f * acc.x, 0.25f * acc.y, 0.25f * acc.z, 0.25f * acc.w), true);
}

// H += inject * result, nothing else. For a read that something else follows first (the n-gram layer) and for tests.
template <bool kEarly, bool kRows = false>
__global__ void qwen_add_kernel(float* H, QwenResult add) {
    glue::enter<kEarly>();
    const int w = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), s = static_cast<int>(blockIdx.y), m = static_cast<int>(blockIdx.z);
    reinterpret_cast<float4*>(H)[(static_cast<std::size_t>(m) * 4 + s) * (kQwenDim / 4) + w] = new_h4<kRows>(H, add, m, s, w);
}

// ============================================================================
// Launchers
// ============================================================================
inline bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

template <dense::Fmt F, int M>
inline auto qwen_down_instance(int rows) { return rows == 4 ? qwen_down_kernel<F, M, 4> : rows == 2 ? qwen_down_kernel<F, M, 2> : nullptr; }
template <dense::Fmt F, int M, typename Q>
inline auto qwen_up_instance(int rows) { return rows == 2 ? qwen_up_kernel<F, M, 2, Q> : rows == 4 ? qwen_up_kernel<F, M, 4, Q> : nullptr; }

// Kernel 1 with the sum over the rows. Only for one token: with more, every block would read the rows of all tokens again.
template <dense::Fmt F, int M>
inline auto qwen_down_rows_instance(int rows) { return rows == 4 ? qwen_down_kernel<F, M, 4, true> : rows == 2 ? qwen_down_kernel<F, M, 2, true> : nullptr; }

inline bool qwen_has_rows(const QwenResult& r) { return r.y != nullptr && (r.y_rows != 1 || r.y_gates != nullptr); }
// Checks the rows and fills in the default of y_token_stride.
inline bool qwen_rows_ok(QwenResult& r) {
    if (!qwen_has_rows(r)) return true;
    if (r.y_token_stride == 0) r.y_token_stride = r.y_rows * r.y_row_stride;
    return r.y_rows >= 1 && r.y_rows <= kQwenMaxRows && r.y_row_stride >= kQwenDim && r.y_row_stride % 4 == 0 && r.y_token_stride % 4 == 0 &&
           r.y_token_stride >= (r.y_rows - 1) * r.y_row_stride + kQwenDim;
}

// Is it faster to leave the routed experts unsummed and let the read behind them add the rows (QwenResult::y_rows)? Measured in the whole Qwen4 step (Task 26c), M = 1: RTX
// 5090 25 to 29 us per token faster, RTX 5070 2 to 5 us slower. M = 4 lost about 31 us on both with the sum in a launch of its own, which is no longer in this file.
inline bool qwen_rows_win(const Card& card, int M) { return M == 1 && card.sm_count >= 140; }

// Does this kernel have registers for that many threads in one block?
template <typename... KArgs>
inline bool block_fits(void (*kernel)(KArgs...), int threads) {
    cudaFuncAttributes at{};
    return cudaFuncGetAttributes(&at, kernel) == cudaSuccess && threads <= at.maxThreadsPerBlock;
}

// Returns cudaErrorInvalidConfiguration, and launches nothing, for a setting that needs too many registers.
// F: the format of cfg. pdl_front: may the first kernel start before the one in front of it has finished? cfg.link does the same for the second one.
template <dense::Fmt F, typename Q>
inline cudaError_t launch_qwen_read_as(const QwenRead& read, const Out<Q>& out, const QwenConfig& c, cudaStream_t s, bool pdl_front) {
    QwenRead a = read;
    if (!qwen_rows_ok(a.add)) return cudaErrorInvalidValue;
    void (*down)(QwenRead) = a.M == 1 ? qwen_down_instance<F, 1>(c.down_rows) : a.M == 4 ? qwen_down_instance<F, 4>(c.down_rows) : a.M == 8 ? qwen_down_instance<F, 8>(c.down_rows) : nullptr;
    void (*up)(QwenRead, Out<Q>, bool) = a.M == 1 ? qwen_up_instance<F, 1, Q>(c.up_rows) : a.M == 4 ? qwen_up_instance<F, 4, Q>(c.up_rows) : a.M == 8 ? qwen_up_instance<F, 8, Q>(c.up_rows) : nullptr;
    const bool by_rows = qwen_has_rows(a.add);
    if (by_rows) down = a.M == 1 ? qwen_down_rows_instance<F, 1>(c.down_rows) : nullptr;
    if (!down || !up || c.fmt != F || c.down_warps < 2 || c.down_warps > 16) return cudaErrorInvalidConfiguration;
    if (!block_fits(down, 32 * c.down_warps) || !block_fits(up, 32 / c.up_rows * 32 + 32)) return cudaErrorInvalidConfiguration;
    if (!aligned16(a.H) || !aligned16(a.add.y) || !aligned16(a.add.y2) || !aligned16(a.norm) || !aligned16(a.down) || !aligned16(a.up) || !aligned16(a.scratch)) return cudaErrorInvalidValue;
    if (a.add.y != nullptr && (a.add.inject == nullptr || a.add.inject == a.inject)) return cudaErrorInvalidValue;
    const int rows = a.inject != nullptr ? kQwenDownRows : kQwenRank, per = c.down_warps * c.down_rows;
    const cudaError_t e = launch(down, dim3(kQwenSlices, static_cast<unsigned>((rows + per - 1) / per)), dim3(static_cast<unsigned>(32 * c.down_warps)), 0, s, pdl_front, a);
    if (e != cudaSuccess) return e;
    if (by_rows) {  // from here on it is a finished sum
        a.add.y = a.scratch + qwen_partial_floats(a.M);
        a.add.y_rows = 1;
        a.add.y_gates = nullptr;
    }
    return launch(up, dim3(kQwenDim / 32), dim3(static_cast<unsigned>(32 / c.up_rows * 32 + 32)), 0, s, c.link, a, out, c.early_trigger);
}
template <typename Q>
inline cudaError_t launch_qwen_read(const QwenRead& a, const Out<Q>& out, const QwenConfig& c, cudaStream_t s, bool pdl_front) {
    return c.fmt == dense::Fmt::BF16 ? launch_qwen_read_as<dense::Fmt::BF16, Q>(a, out, c, s, pdl_front) : launch_qwen_read_as<dense::Fmt::Q8_0, Q>(a, out, c, s, pdl_front);
}

template <typename Q>
inline cudaError_t launch_qwen_norm(float* H, const QwenResult& result, const float* norm, float* factor, const Out<Q>& out, int M, float eps, cudaStream_t s, bool pdl,
                                    Trigger trigger = Trigger::kAfterWait) {
    QwenResult add = result;
    if (M < 1 || !qwen_rows_ok(add) || !aligned16(H) || !aligned16(add.y) || !aligned16(add.y2) || !aligned16(norm)) return cudaErrorInvalidValue;
    const bool early = trigger == Trigger::kEarly, rows = qwen_has_rows(add);
    return launch(rows ? (early ? qwen_norm_kernel<Q, true, true> : qwen_norm_kernel<Q, false, true>) : early ? qwen_norm_kernel<Q, true> : qwen_norm_kernel<Q, false>, dim3(4, static_cast<unsigned>(M)), dim3(kQwenDim / 4), 0, s, pdl, H, add, norm,
                  factor, out, eps);
}
template <typename Q>
inline cudaError_t launch_qwen_low(const float* d, const Out<Q>& low, float* inject, int M, cudaStream_t s, bool pdl, Trigger trigger = Trigger::kAfterWait) {
    if (M < 1 || !aligned16(d)) return cudaErrorInvalidValue;
    return launch(trigger == Trigger::kEarly ? qwen_low_kernel<Q, true> : qwen_low_kernel<Q, false>, dim3(1, static_cast<unsigned>(M)), dim3(96), 0, s, pdl, d, low, inject,
                  inject != nullptr ? kQwenDownRows : kQwenRank);
}
template <typename Q>
inline cudaError_t launch_qwen_mix(const float* u, const float* H, const float* norm, const float* factor, const Out<Q>& out, int M, cudaStream_t s, bool pdl,
                                   Trigger trigger = Trigger::kAfterWait) {
    if (M < 1 || !aligned16(u) || !aligned16(H) || !aligned16(norm)) return cudaErrorInvalidValue;
    return launch(trigger == Trigger::kEarly ? qwen_mix_kernel<Q, true> : qwen_mix_kernel<Q, false>, dim3(4, static_cast<unsigned>(M)), dim3(128), 0, s, pdl, u, H, norm, factor, out);
}
inline cudaError_t launch_qwen_add(float* H, const QwenResult& result, int M, cudaStream_t s, bool pdl, Trigger trigger = Trigger::kAfterWait) {
    QwenResult add = result;
    if (M < 1 || add.y == nullptr || !qwen_rows_ok(add) || !aligned16(H) || !aligned16(add.y) || !aligned16(add.y2)) return cudaErrorInvalidValue;
    const bool early = trigger == Trigger::kEarly, rows = qwen_has_rows(add);
    return launch(rows ? (early ? qwen_add_kernel<true, true> : qwen_add_kernel<false, true>) : early ? qwen_add_kernel<true> : qwen_add_kernel<false>, dim3(2, 4, static_cast<unsigned>(M)), dim3(256), 0, s, pdl, H, add);
}

}  // namespace strata::cuda::sm120_v3::streams
