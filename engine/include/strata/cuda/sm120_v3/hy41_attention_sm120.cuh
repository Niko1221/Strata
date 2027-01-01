#pragma once
// hy41_attention_sm120.cuh — the attention of Hy4.1-Flash between its weight products, for 1 ... 8 tokens of one sequence, on sm_120a.
//
//   launch_head()     q_a and kv_a products -> normalised input of q_b, new cache rows                                       1 launch
//   launch_window()   q, gate and cache -> rows for attn_output, for the layers with a window of 512 tokens (64 heads)       3 launches, 4 with a merge launch:
//        key_kernel        qc_h = attn_k_b[h] * q_h[0 .. 191];  rotation of q_h[192 .. 255]
//        partial_kernel    scores of 16 heads against some of the rows, their part of the softmax and of the weighted sum
//        merge_kernel      (Config::merge_launch) puts the parts together, with the sink
//        value_kernel      (without merge_kernel: the same first) attn_v_b[h] * z_h, times sigmoid(gate), quantiser
//
// FORMULAS (FACTS_hy41.md, section 5):  s_hj = (qc_h . c_j + rot(q_rope_h) . k_j) / 16,  p_hj = exp(s_hj) / (sum_j exp(s_hj) + exp(sink_h)),
//   o_h = (attn_v_b[h] * sum_j p_hj c_j) * sigmoid(gate_h).
// CACHE. FP16 [cap][640]: 512 values c after their norm, 64 values k after the rotation as two numbers each, see RowFormat; [cap][576] as an option. Window layers: a ring,
//   row = (pos + m) & (cap - 1), cap a power of two and at least 512 + 2 M. Rows in front of the text and rows behind pos + m are never loaded: they may hold anything, also NaN.
// PRECISION. Weights BF16 as in the file. Their inputs go into the tensor cores as two BF16 numbers per value (16 bits), sums of 64 products each are added in FP32.
//   Queries: two FP16 numbers per value. Query values have to stay below 1e6. Weights of the softmax: FP16, relative to the largest one of a block. All sums are FP32.
// BITS. The results do not depend on any setting but Config::rows. In window layers they do not depend on M either: M tokens at once give the bits of M single steps if both use
//   the same number of rows per block, which the defaults do. In sparse layers the order of the picked groups can differ from M to M, and with it the last bits.
// PDL. key_kernel and value_kernel load weights, which are constant, before their wait and trigger behind it. partial_kernel triggers first; that is safe, because
//   value_kernel reads nothing before its wait but weights. partial_kernel reads pos and the cache before its own wait: key_kernel triggers after its wait, so everything
//   in front of key_kernel is complete by then. With Config::early_trigger key_kernel triggers first, and partial_kernel then reads them after its wait.

#include "act_quant_sm120.cuh"
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::hy41 {

using u32 = std::uint32_t;
using u64 = unsigned long long;

constexpr int kLatent = 512, kRope = 64, kRowDim = kLatent + kRope, kNope = 192, kQueryDim = 256, kValueDim = 256, kWindow = 512, kGroup = 16;
constexpr int kSteps = kRowDim / 16, kQueryBlock = 2 * kSteps * 32;  // tensor-core steps of a score, 16-byte words of the prepared queries of 16 heads

// Format of the cache rows. Rounding the 64 rotary values to FP16 causes nearly all of the error of an FP16 cache, so the default keeps them as two FP16 numbers.
//   kFineRotary  640 x FP16: [512 latent | 64 rotary: high = FP16(k) | 64 rotary: low = FP16(k - high), not scaled], k = high + low
//   kFP16        576 x FP16: the same without the last 64, for memory
enum class RowFormat : unsigned char { kFineRotary, kFP16 };
__host__ __device__ constexpr int row_values(RowFormat f) { return f == RowFormat::kFineRotary ? kRowDim + kRope : kRowDim; }  // FP16 values from one row to the next

// Device pointers, all aligned to 16 bytes (sink: 4).
struct Layer {
    const std::uint8_t* k_b;  // BF16 [heads][512][192]
    const std::uint8_t* v_b;  // BF16 [heads][256][512]
    const float* sink;        // [heads], natural logarithm
    const float* q_norm;      // [1024]
    const float* c_norm;      // [512]
    const u64* freq;          // [32], see rope_table()
    __half* cache;            // [cap][row_values(rows)]
    int cap;                  // rows of the cache. Sparse layers: the length limit plus 2 M, because steps that are queued behind the end still write rows; rows from cap on
                              // are neither written nor read
    int heads;                // 64 in window layers, 32 in sparse ones; half of that if two cards share the heads
    RowFormat rows = RowFormat::kFineRotary;
};
// Nothing in here survives a call: every call writes what it reads. So one set, sized for the largest M, serves all layers and steps that run one after the other in one
// stream, with any mixture of M. Its contents need not be cleared.
struct Work {
    uint4* query;  // [M][heads / 16][part][step][lane]: finished operands, see store_query()
    float* o;      // [M][heads][splits][512]
    float2* ml;    // [M][heads][splits]: exponent and sum of the weights
    uint2* rhs = nullptr;  // rhs_words(M, heads): finished input of attn_v_b; only with Config::merge_launch
};
struct Output {  // [M][heads * 256]; null pointers are skipped
    std::int16_t* q16;
    Q81Meta* meta;               // of q16 or of q8
    float* out;
    std::int8_t* q8 = nullptr;   // ActQ81 instead of ActQ16: only one of the two
};
inline bool output_ok(const Output& o) { return (o.q16 != nullptr || o.q8 != nullptr || o.out != nullptr) && (o.q16 == nullptr || o.q8 == nullptr) && ((o.q16 == nullptr && o.q8 == nullptr) || o.meta != nullptr); }
struct Config {
    int key_units = 4;    // 32 rows of attn_k_b of one head each, per block: 2, 4 or 8
    int rows = 32;        // cache rows per block: 16, 32, or 64 (up to 118 registers per thread instead of 64). The only setting that the last bits of the results depend on
    int value_units = 2;  // 32 rows of attn_v_b each, per block: 1, 2 or 4
    bool merge_launch = false;  // the parts are put together by a launch of its own. Without it they have to fit into the shared memory of the last kernel, or the launch
                                // returns cudaErrorInvalidValue. Possible: up to 16 parts per head with every M (value_units = 4: up to four tokens), 32 parts with up to two tokens
    int pace = 0;         // clocks between the early loads of two neighbouring warps of the last kernel. 0: all at once. A small gain in sparse layers on an RTX 5090
    bool early_trigger = false;
    bool link = true;     // all launches behind the first one start under PDL
};
inline int splits_of(int rows, const Config& c) { return (rows + c.rows - 1) / c.rows; }
inline std::size_t query_words(int M, int heads) { return static_cast<std::size_t>(M) * (heads / kGroup) * kQueryBlock; }
inline std::size_t rhs_words(int M, int heads) { return static_cast<std::size_t>((M + 3) / 4) * heads * 1024; }
inline std::size_t part_count(int M, int heads, int rows, const Config& c) { return static_cast<std::size_t>(M) * heads * splits_of(rows, c); }

// Rotation per position of pair i, in turns, as a 64-bit fraction: the phase wraps exactly. On the host. base: 10,000 in window layers, 10,000,000 in sparse ones.
inline void rope_table(double base, u64* freq) {
    for (int i = 0; i < kRope / 2; ++i) {
        const long double turns = 1.0L / (std::pow(static_cast<long double>(base), static_cast<long double>(i) / (kRope / 2)) * 6.283185307179586476925286766559L);
        freq[i] = static_cast<u64>(turns * 18446744073709551616.0L);
    }
}

namespace detail {

// ============================================================================
// Device helpers
// ============================================================================
// C[16 x 8] += A[16 x 16] * B[16 x 8]. a0, a2: 4 values of row g, a1, a3: of row g + 8; b0, b1: 4 values of column g. The order of the 16 inner elements is free as
// long as A and B agree: lane t of a quad holds 4 of them.
__device__ __forceinline__ void mma_bf16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<u32>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
// The thread number, read again. Where weights or cache rows fill the registers, indices are computed a second time instead of being kept across those stages.
__device__ __forceinline__ int fresh_tid() {
    int r;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r));
    return r;
}
__device__ __forceinline__ float4 plus(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
__device__ __forceinline__ float4 plus_scaled(float4 a, float4 b, float f) { return make_float4(fmaf(b.x, f, a.x), fmaf(b.y, f, a.y), fmaf(b.z, f, a.z), fmaf(b.w, f, a.w)); }
__device__ __forceinline__ float4 zero4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

__device__ __forceinline__ float2 rotate(float2 v, u64 freq, int pos) {  // (x, y) -> (x cos - y sin, y cos + x sin)
    const u64 phase = freq * static_cast<u64>(static_cast<long long>(pos));
    const u32 p = static_cast<u32>(phase >> 32), quadrant = (p + 0x20000000u) >> 30;  // the rest is an angle in [-pi/4, pi/4)
    const float a = static_cast<float>(static_cast<std::int32_t>(p - (quadrant << 30))) * 1.46291807926715968e-9f, a2 = a * a;
    const float sa = fmaf(a * a2, fmaf(a2, fmaf(a2, fmaf(a2, 2.75573192e-6f, -1.98412698e-4f), 8.33333333e-3f), -1.66666667e-1f), a);
    const float ca = fmaf(a2, fmaf(a2, fmaf(a2, fmaf(a2, fmaf(a2, -2.75573192e-7f, 2.48015873e-5f), -1.38888889e-3f), 4.16666667e-2f), -0.5f), 1.0f);
    float s = (quadrant & 1u) ? ca : sa, c = (quadrant & 1u) ? sa : ca;
    if (quadrant & 2u) s = -s;
    if ((quadrant + 1u) & 2u) c = -c;
    return make_float2(fmaf(c, v.x, -(s * v.y)), fmaf(s, v.x, c * v.y));
}
// Values 4 i .. 4 i + 3 of the 64 rotary ones: two neighbouring pairs.
__device__ __forceinline__ float4 rotate4(float4 v, const u64* freq, int i, int pos) {
    const float2 a = rotate(make_float2(v.x, v.y), freq[2 * i], pos), b = rotate(make_float2(v.z, v.w), freq[2 * i + 1], pos);
    return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ u32 halves(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const u32*>(&h);
}
// Prepared queries of 16 heads. a and b: values 4 w .. 4 w + 3 of the heads g and g + 8. Part 0 holds them as FP16, times 2^-4; part 1 holds what that rounding left
// out, times 2^11. Four values of both heads make one operand: step s of quad lane t takes the values from word 2 (t + 4 (s / 2)) + s % 2 on.
constexpr float kPre = 1.0f / 16.0f, kLow = 2048.0f;
__device__ __forceinline__ void store_query(uint4* block, int w, int g, float4 a, float4 b) {
    const auto rest = [](float f) { return (f - __half2float(__float2half(f))) * kLow; };
    a = make_float4(a.x * kPre, a.y * kPre, a.z * kPre, a.w * kPre);
    b = make_float4(b.x * kPre, b.y * kPre, b.z * kPre, b.w * kPre);
    uint4* to = block + 32 * (2 * (w >> 3) + (w & 1)) + 4 * g + ((w >> 1) & 3);
    to[0] = make_uint4(halves(a.x, a.y), halves(b.x, b.y), halves(a.z, a.w), halves(b.z, b.w));
    to[32 * kSteps] = make_uint4(halves(rest(a.x), rest(a.y)), halves(rest(b.x), rest(b.y)), halves(rest(a.z), rest(a.w)), halves(rest(b.z), rest(b.w)));
}
// Two values as BF16, a in the low half.
__device__ __forceinline__ u32 bf16x2(float a, float b) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
    return r;
}
// Four values as BF16, or (low) what that rounding leaves out, as BF16 again.
__device__ __forceinline__ void split_bf16(float4 v, bool low, u32 (&b)[2]) {
    b[0] = bf16x2(v.x, v.y);
    b[1] = bf16x2(v.z, v.w);
    if (low) {
        b[0] = bf16x2(v.x - __uint_as_float(b[0] << 16), v.y - __uint_as_float(b[0] & 0xFFFF0000u));
        b[1] = bf16x2(v.z - __uint_as_float(b[1] << 16), v.w - __uint_as_float(b[1] & 0xFFFF0000u));
    }
}

// ============================================================================
// Matrices per head: one warp multiplies 32 rows x 64 columns, 4 KB of BF16 weights that all fit into its registers
// ============================================================================
// Lane 4 g + t holds rows g, g + 8, g + 16 and g + 24, of each the 16-byte pieces t and t + 4 of the 64 columns. Step s of the four tensor-core steps multiplies
// the 4 values from word 2 (t + 4 (s / 2)) + s % 2 on. Columns of the right-hand side: 2 (m % 4) + part for token m.
struct Tile {
    uint4 w[2][2][2];  // [16 rows][row g or g + 8][piece]
};
// All addresses are a uniform base plus a 32-bit offset: that takes one register per load instead of two.
__device__ __forceinline__ void load_tile(Tile& x, const std::uint8_t* base, u32 first, u32 row_bytes, int lane) {
    const u32 g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) x.w[a][r][i] = load_stream16(base + (first + (16u * a + 8u * r + g) * row_bytes + 16u * (t + 4u * i)));
}
__device__ __forceinline__ int word_at(int s, int t) { return 2 * (t + 4 * (s >> 1)) + (s & 1); }
// Tokens 4 j .. 4 j + 3: their right-hand sides b, and their sums, both parts of the input added, to part[token][row].
__device__ __forceinline__ void multiply(const Tile& x, const u32 (&b)[4][2], float (*part)[32], int j, int M, int lane) {
    const int g = lane >> 2, m = 4 * j + (lane & 3);
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 u = x.w[a][0][s >> 1], v = x.w[a][1][s >> 1];
            if (s & 1) mma_bf16(c, u.z, v.z, u.w, v.w, b[s][0], b[s][1]);
            else mma_bf16(c, u.x, v.x, u.y, v.y, b[s][0], b[s][1]);
        }
        if (m < M) {
            part[m][16 * a + g] = c[0] + c[1];
            part[m][16 * a + g + 8] = c[2] + c[3];
        }
    }
}

// ============================================================================
// attn_k_b.  Grid: x = part of the 512 rows, y = pair of heads (h, h + 8).  Three warps per 32 rows of a head, one more for the rotation
// ============================================================================
// Further blocks of the same launch, for work that also starts from the products in front: the index query of sparse layers (hy41_sparse_sm120.cuh).
struct NoSide {
    static constexpr int kRows = 0;  // further rows of blocks in the grid
    struct Smem {};
    template <int WARPS>
    __device__ __forceinline__ void run(Smem&, const u64*, int, int) const {}
};
template <class Side>
struct KeyArgs {
    Side side;
    Layer layer;
    const float* q;  // [M][heads][256]
    const std::int32_t* pos;
    uint4* query;
    int M;
    bool early;
};
template <int U, int T>
struct KeySmem {
    float part[U][3][4 * T][32];
};
template <int U, int T, class Side>
__global__ __maxnreg__(64) void key_kernel(KeyArgs<Side> a) {
    extern __shared__ __align__(16) char hy41_key_smem[];
    KeySmem<U, T>& sm = *reinterpret_cast<KeySmem<U, T>*>(hy41_key_smem);
    constexpr u32 kRowBytes = 2 * kNope;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, unit = warp / 3, k = warp % 3, heads = a.layer.heads;
    const int g = blockIdx.y & 7, first = 2 * (blockIdx.y & ~7) + g;  // heads first and first + 8
    if constexpr (Side::kRows > 0) {
        if (static_cast<int>(blockIdx.y) >= heads / 2) {
            if (a.early) pdl_trigger();
            pdl_wait();
            if (!a.early && warp == 0) {
                __threadfence();
                pdl_trigger();
            }
            const int pos = __ldcg(a.pos);
#pragma unroll 1
            for (int m = blockIdx.x; m < a.M; m += 32 / U) a.side.template run<3 * U + 1>(*reinterpret_cast<typename Side::Smem*>(hy41_key_smem), a.layer.freq, pos, m);
            return;
        }
    }
    const std::uint8_t* q = reinterpret_cast<const std::uint8_t*>(a.q);
    const auto operands = [&](int m) { return a.query + (static_cast<std::size_t>(m) * (heads / kGroup) + first / kGroup) * kQueryBlock; };
    if (warp == 3 * U) {  // no loads under way that the fence would have to wait for
        if (a.early) pdl_trigger();
        pdl_wait();
        if (!a.early) {
            __threadfence();
            pdl_trigger();
        }
        if (blockIdx.x == 0) {
            const int pos = __ldcg(a.pos);
#pragma unroll 1
            for (int n = lane; n < 16 * a.M; n += 32) {
                const int m = n >> 4, i = n & 15;
                const float4* v = reinterpret_cast<const float4*>(q) + (static_cast<std::size_t>(m) * heads + first) * (kQueryDim / 4) + kNope / 4 + i;
                const float4 v0 = __ldcg(v), v1 = __ldcg(v + 8 * (kQueryDim / 4));
                store_query(operands(m), kLatent / 4 + i, g, rotate4(v0, a.layer.freq, i, pos + m), rotate4(v1, a.layer.freq, i, pos + m));
            }
        }
        __syncthreads();
    } else {
        const int h = first + 8 * (unit & 1), rows = 32 * (blockIdx.x * (U / 2) + (unit >> 1));
        Tile x;
        load_tile(x, a.layer.k_b, (static_cast<u32>(h) * kLatent + rows) * kRowBytes + 128u * k, kRowBytes, lane);
        pdl_wait();
#pragma unroll 1
        for (int j = 0; j < T; ++j) {
            const int column = 8 * j + (lane >> 2), m = column >> 1;
            const u32 from = ((static_cast<u32>(m) * heads + h) * (kQueryDim / 4) + 16u * k) * 16u;
            float4 v[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) v[s] = m < a.M ? __ldcg(reinterpret_cast<const float4*>(q + (from + 16u * word_at(s, lane & 3)))) : zero4();
            u32 b[4][2];
#pragma unroll
            for (int s = 0; s < 4; ++s) split_bf16(v[s], (column & 1) != 0, b[s]);
            multiply(x, b, sm.part[unit][k], j, a.M, lane);
        }
        __syncthreads();
        const int n = threadIdx.x, i = n & 7, u = (n >> 3) & (U / 2 - 1), m = n / (4 * U);
        if (m < a.M) {
            const auto total = [&](int head) {
                const auto part = [&](int j) { return *reinterpret_cast<const float4*>(&sm.part[2 * u + head][j][m][4 * i]); };
                return plus(plus(part(0), part(1)), part(2));
            };
            store_query(operands(m), 8 * (blockIdx.x * (U / 2) + u) + i, g, total(0), total(1));
        }
    }
}

// ============================================================================
// Format of a cache row. partial_kernel and the head kernels touch the cache only through these functions, and never mix latent and rotary values in one load, so that the
// two parts have formats of their own.
// ============================================================================
template <RowFormat F>
struct Row {
    static constexpr bool kRest = F == RowFormat::kFineRotary;
    static constexpr u32 kBytes = 2 * row_values(F), kRotary = 2 * kLatent;
    // Eight FP16 numbers: piece 0 .. 63 of the latent part, 64 .. 71 of the rotary part, 72 .. 79 of its rest. row < 0: nobody may see it, zeros instead of a load.
    static __device__ __forceinline__ uint4 key(const std::uint8_t* cache, int row, u32 piece) {
        return row >= 0 ? __ldcg(reinterpret_cast<const uint4*>(cache + (static_cast<u32>(row) * kBytes + 16u * piece))) : make_uint4(0u, 0u, 0u, 0u);
    }
    // Four latent values as FP16, from value 4 * word on.
    static __device__ __forceinline__ uint2 value(const std::uint8_t* cache, int row, u32 word) {
        return row >= 0 ? __ldcg(reinterpret_cast<const uint2*>(cache + (static_cast<u32>(row) * kBytes + 8u * word))) : make_uint2(0u, 0u);
    }
    static __device__ __forceinline__ void store_latent(void* cache, int row, int word, float4 v) { store(cache, static_cast<std::size_t>(row) * kBytes + 8u * word, v); }
    static __device__ __forceinline__ void store_rotary(void* cache, int row, int word, float4 v) {
        const std::size_t at = static_cast<std::size_t>(row) * kBytes + kRotary + 8u * word;
        store(cache, at, v);
        const auto rest = [](float x) { return x - __half2float(__float2half(x)); };
        if constexpr (kRest) store(cache, at + 2 * kRope, make_float4(rest(v.x), rest(v.y), rest(v.z), rest(v.w)));
    }

  private:
    static __device__ __forceinline__ void store(void* cache, std::size_t at, float4 v) { *reinterpret_cast<uint2*>(static_cast<std::uint8_t*>(cache) + at) = make_uint2(halves(v.x, v.y), halves(v.z, v.w)); }
};

// ============================================================================
// Scores, softmax and weighted sum of some rows.  Grid: x = part of the rows, y = 16 heads, z = token
// ============================================================================
struct PartialArgs {
    const __half* cache;
    const uint4* query;
    const std::int32_t* pos;
    float* o;
    float2* ml;
    int cap, heads, splits;
    bool early_rows;  // everything in front of the kernel before this one is complete: rows and pos may be read before the wait
    const u32* list;  // [M][stride]: groups of 4 rows, 0xFFFFFFFF = empty; rows behind the token itself are left out. Sparse layers only
    int stride;
};
template <int ROWS>
struct PartialSmem {
    uint4 q[2][kSteps][32];
    float score[4][kGroup][ROWS];  // [part of the row], 20 pieces of 8 values each: the last part holds latent values 480 .. 511 and the rotary ones
    __half p[kGroup][ROWS];
    int place[ROWS];  // row of the cache, -1: not visible. With a list only
};
template <int ROWS>
struct PartialGeo {
    static constexpr int FAT = ROWS > 32 ? 2 : 1, REGS = 64 * FAT;  // tiles of 8 rows per score warp; blocks of 64 rows hold twice as much per thread
    static constexpr int TILES = ROWS / 8 / FAT, SCORE_WARPS = 4 * TILES, HALVES = ROWS / 16, TL = ROWS > 32 ? ROWS / 32 : 1;
    static constexpr int WARPS = SCORE_WARPS > 16 ? SCORE_WARPS : 16, THREADS = 32 * WARPS;
};
// LIST: the rows are those of the groups on the token's list. The prepared queries are complete long before this kernel starts: the two kernels of the index search,
// which wait before they trigger, lie in between.
template <int ROWS, bool LIST, RowFormat F>
__global__ __maxnreg__(PartialGeo<ROWS>::REGS) void partial_kernel(PartialArgs a) {
    using R = Row<F>;
    using G = PartialGeo<ROWS>;
    extern __shared__ __align__(16) char hy41_partial_smem[];
    PartialSmem<ROWS>& sm = *reinterpret_cast<PartialSmem<ROWS>*>(hy41_partial_smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int split = blockIdx.x, group = blockIdx.y, m = blockIdx.z;
    const int tile = warp % G::TILES, part = warp / G::TILES;  // score warps: 8 FAT rows x one part of their values
    const bool scores = warp < G::SCORE_WARPS, values = warp < 16;

    const std::size_t head0 = static_cast<std::size_t>(m) * a.heads + group * kGroup;
    const auto copy_queries = [&] {
        const uint4* q = a.query + head0 / kGroup * kQueryBlock;
#pragma unroll 1
        for (int i = tid; i < kQueryBlock; i += G::THREADS) cp_async16(&sm.q[0][0][0] + i, q + i);
    };
    pdl_trigger();
    if constexpr (LIST) copy_queries();
    if (LIST || !a.early_rows) pdl_wait();
    int first = 0;  // position of this block's first row, negative in front of the text
    if constexpr (LIST) {
        if (tid < ROWS) {  // one or two warps read the list for all
            const u32 id = __ldcg(a.list + static_cast<std::size_t>(m) * a.stride + split * (ROWS / 4) + (tid >> 2));
            const int limit = __ldcg(a.pos) + m, r = static_cast<int>(4u * id) + (tid & 3);
            sm.place[tid] = id != 0xFFFFFFFFu && r <= limit && r < a.cap ? r : -1;
        }
        __syncthreads();
    } else {
        first = __ldcg(a.pos) + m - (kWindow - 1) + split * ROWS;
    }
    const auto place = [&](int j) { return LIST ? sm.place[j] : first + j >= 0 ? (first + j) & (a.cap - 1) : -1; };
    const std::uint8_t* cache = reinterpret_cast<const std::uint8_t*>(a.cache);
    uint4 key[G::FAT][5];
    uint2 word[G::HALVES][4];
    if (scores) {
#pragma unroll
        for (int f = 0; f < G::FAT; ++f) {
            const int r = place(8 * (G::FAT * tile + f) + g);
#pragma unroll
            for (int n = 0; n < 5; ++n) key[f][n] = R::key(cache, R::kRest || part < 3 || n < 3 ? r : -1, 20u * part + t + 4u * n);
        }
    }
    if (values) {
#pragma unroll
        for (int i = 0; i < G::HALVES; ++i)
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int r = place(16 * i + 4 * t + n);
                word[i][n] = R::value(cache, r, 8u * warp + g);
            }
    }
    if constexpr (!LIST) {
        if (a.early_rows) pdl_wait();
        copy_queries();
    }
    cp_async_wait_all();
    __syncthreads();

    // ---- Scores
    if (scores) {
        float hi[G::FAT][4] = {}, lo[G::FAT][4] = {};
#pragma unroll
        for (int n = 0; n < 5; ++n) {
            const bool rest = part == 3 && n >= 3;  // the rests of the rotary values: they meet the same query values as their high parts, two loads earlier
            if (rest && !R::kRest) continue;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int step = 2 * (5 * part + n - (rest ? 2 : 0)) + half;
                const uint4 u = sm.q[0][step][lane];
#pragma unroll
                for (int f = 0; f < G::FAT; ++f) mma_fp16(hi[f], u.x, u.y, u.z, u.w, half ? key[f][n].z : key[f][n].x, half ? key[f][n].w : key[f][n].y);
                if (rest) continue;  // the low part of the query is far too small to matter here
                const uint4 v = sm.q[1][step][lane];
#pragma unroll
                for (int f = 0; f < G::FAT; ++f) mma_fp16(lo[f], v.x, v.y, v.z, v.w, half ? key[f][n].z : key[f][n].x, half ? key[f][n].w : key[f][n].y);
            }
        }
#pragma unroll
        for (int f = 0; f < G::FAT; ++f) {
#pragma unroll
            for (int i = 0; i < 4; ++i) hi[f][i] = fmaf(lo[f][i], 1.0f / kLow, hi[f][i]);
            const int at = 8 * (G::FAT * tile + f) + 2 * t;
            *reinterpret_cast<float2*>(&sm.score[part][g][at]) = make_float2(hi[f][0], hi[f][1]);
            *reinterpret_cast<float2*>(&sm.score[part][g + 8][at]) = make_float2(hi[f][2], hi[f][3]);
        }
    }
    __syncthreads();

    // ---- Weights: warp = head, lane = row
    float e = 0.0f, l = 0.0f;
    if (values) {
        float z[G::TL], top = -INFINITY;
#pragma unroll
        for (int i = 0; i < G::TL; ++i) {
            const int j = 32 * i + lane;
            const bool live = j < ROWS && place(j & (ROWS - 1)) >= 0;
            // Score / 16 in units of log2(e); the 1 / 16 and the factor 2^-4 of the prepared query cancel
            const auto score = [&](int p) { return sm.score[p][warp][j & (ROWS - 1)]; };
            z[i] = live ? ((score(0) + score(1)) + (score(2) + score(3))) * 1.44269504f : -INFINITY;
            top = fmaxf(top, z[i]);
        }
        top = warp_max(top);
        e = top > -INFINITY ? ceilf(top) - 14.0f : 0.0f;  // the largest weight is at most 2^14
#pragma unroll
        for (int i = 0; i < G::TL; ++i) {
            const int j = 32 * i + lane;
            const __half w = __float2half(z[i] > -INFINITY ? ex2(z[i] - e) : 0.0f);
            l += __half2float(w);  // the rounded weights: numerator and denominator stay consistent, and channels that are the same in all rows come out exactly
            if (j < ROWS) sm.p[warp][j] = w;
        }
    }
    __syncthreads();
    if (!values) return;

    // ---- Weights * values: 32 columns per warp
    float acc[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
#pragma unroll
    for (int i = 0; i < G::HALVES; ++i) {
        const uint2 p0 = *reinterpret_cast<const uint2*>(&sm.p[g][16 * i + 4 * t]), p1 = *reinterpret_cast<const uint2*>(&sm.p[g + 8][16 * i + 4 * t]);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const u32 half = (n & 1) ? 0x7632u : 0x5410u;
            const u32 b0 = n < 2 ? __byte_perm(word[i][0].x, word[i][1].x, half) : __byte_perm(word[i][0].y, word[i][1].y, half);
            const u32 b1 = n < 2 ? __byte_perm(word[i][2].x, word[i][3].x, half) : __byte_perm(word[i][2].y, word[i][3].y, half);
            mma_fp16(acc[n], p0.x, p1.x, p0.y, p1.y, b0, b1);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float4* dst = reinterpret_cast<float4*>(a.o + ((head0 + g + 8 * i) * a.splits + split) * kLatent + 32 * warp + 8 * t);
#pragma unroll
        for (int n = 0; n < 2; ++n) dst[n] = make_float4(acc[0][2 * i + n], acc[1][2 * i + n], acc[2][2 * i + n], acc[3][2 * i + n]);
    }
    l = warp_sum(l);
    if (lane == 0) a.ml[(head0 + warp) * a.splits + split] = make_float2(e, l);
}

// ============================================================================
// Merge: z = sum over the parts of 2^(e_s - e) o_s / (sum over the parts of 2^(e_s - e) l_s + 2^(sink - e)), always in the same order
// ============================================================================
constexpr int kMaxSplits = 96, kMaxOwnSplits = 64;  // with a merge launch, and without one
// Factors 2^(e_s - e) / denominator of up to 32 N parts of one token and head. One warp.
template <int N>
__device__ __forceinline__ void merge_factors(float* c, const float2* ml, int splits, float sink_ln, int lane) {
    const float sink = sink_ln * 1.44269504f;
    float2 part[N];
    float top = -INFINITY, sum = 0.0f;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int s = 32 * i + lane;
        part[i] = s < splits ? __ldcg(ml + s) : make_float2(0.0f, 0.0f);
        top = fmaxf(top, part[i].y > 0.0f ? part[i].x : -INFINITY);
    }
    top = fmaxf(sink, warp_max(top));
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float f = part[i].y > 0.0f ? ex2(part[i].x - top) : 0.0f;
        sum += f * part[i].y;
        part[i].x = f;
    }
    const float scale = rcp(warp_sum(sum) + ex2(sink - top));
#pragma unroll
    for (int i = 0; i < N; ++i)
        if (32 * i + lane < splits) c[32 * i + lane] = part[i].x * scale;
}
// As a launch of its own. Grid: x = half of the 512 columns, y = head, z = four tokens. Writes the right-hand sides of value_kernel: rhs[token / 4][head][64 columns]
// [step][lane], so that every lane of value_kernel needs one load of 8 bytes per step. The order of the sums is that of value_kernel with 4 units.
struct MergeArgs {
    const float* o;
    const float2* ml;
    const float* sink;
    uint2* rhs;
    int M, splits, heads;
};
struct MergeSmem {
    float c[4][kMaxSplits];
    float4 z[4][8][64];
};
// TOKENS x LOADS = 8: one token with all eight loads of a thread for it, or up to two (four) tokens with four (two) loads each per round.
template <int TOKENS>
__global__ __maxnreg__(64) void merge_kernel(MergeArgs a) {
    constexpr int LOADS = 8 / TOKENS, kRound = 8 * LOADS;
    __shared__ MergeSmem sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, column = tid & 63, sum = tid >> 6, h = blockIdx.y, m0 = 4 * blockIdx.z;
    pdl_trigger();  // value_kernel reads nothing but weights before its wait
    pdl_wait();
    const std::uint8_t* o = reinterpret_cast<const std::uint8_t*>(a.o);
    const auto load = [&](float4 (&y)[TOKENS][LOADS], int base) {
#pragma unroll
        for (int m = 0; m < TOKENS; ++m)
#pragma unroll
            for (int r = 0; r < LOADS; ++r) {
                const int s = base + sum + 8 * r;
                const u32 at = (((static_cast<u32>(m0 + m) * a.heads + h) * a.splits + s) * (kLatent / 4) + 64u * blockIdx.x + column) * 16u;
                y[m][r] = m0 + m < a.M && s < a.splits ? __ldcg(reinterpret_cast<const float4*>(o + at)) : zero4();
            }
    };
    float4 y[TOKENS][LOADS], z[TOKENS];
    load(y, 0);
    if (warp < TOKENS && m0 + warp < a.M) merge_factors<kMaxSplits / 32>(sm.c[warp], a.ml + (static_cast<std::size_t>(m0 + warp) * a.heads + h) * a.splits, a.splits, a.sink[h], lane);
    __syncthreads();
#pragma unroll
    for (int m = 0; m < TOKENS; ++m) z[m] = zero4();
#pragma unroll 1
    for (int base = 0; base < a.splits; base += kRound) {
        if (base > 0) load(y, base);
#pragma unroll
        for (int m = 0; m < TOKENS; ++m)
#pragma unroll
            for (int r = 0; r < LOADS; ++r)
                if (m0 + m < a.M && base + sum + 8 * r < a.splits) z[m] = plus_scaled(z[m], y[m][r], sm.c[m][base + sum + 8 * r]);
    }
#pragma unroll
    for (int m = 0; m < TOKENS; ++m) sm.z[m][sum][column] = z[m];
    __syncthreads();
    const int m = tid >> 6;
    if (m >= TOKENS || m0 + m >= a.M) return;
    float4 v = sm.z[m][0][column];
#pragma unroll
    for (int n = 1; n < 8; ++n) v = plus(v, sm.z[m][n][column]);
    const int word = 64 * blockIdx.x + column, k = word >> 4, step = 2 * ((word >> 3) & 1) + (word & 1), t = (word >> 1) & 3;
    uint2* to = a.rhs + (((static_cast<std::size_t>(blockIdx.z) * a.heads + h) * 8 + k) * 4 + step) * 32 + 8 * m + t;
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        u32 b[2];
        split_bf16(v, part == 1, b);
        to[4 * part] = make_uint2(b[0], b[1]);
    }
}

// ============================================================================
// Merge, attn_v_b, gate, quantiser.  Grid: x = part of the 256 rows, y = head.  Eight warps per 32 rows
// ============================================================================
// Four values at flat position 4 * word; 8 neighbouring lanes hold a block of 32. The whole warp must call it.
template <typename Q>
__device__ __forceinline__ void store_quantised(Q* q, Q81Meta* to, std::size_t word, float4 v, bool live) {
    using Word = typename act::QuantTraits<Q>::Word;
    Q81Meta meta;
    const Word w = act::quantize_lanes<Q>(v, meta);
    if (!live) return;
    reinterpret_cast<Word*>(q)[word] = w;
    if ((word & 7u) == 0) to[word >> 3] = meta;
}
struct ValueArgs {
    Layer layer;
    const float* o;
    const float2* ml;
    const float* gate;  // [M][heads * 256]
    Output to;
    int M, splits;
    const uint2* rhs;   // from merge_kernel
    int pace;
};
template <int U, int T>
struct ValueSmem {
    float4 gate[4 * T][U][8];
    float part[U][8][4 * T][32];
    float4 o[1][kLatent / 4];  // only if the merge is not a launch of its own. [slots]: kSums for each of up to four tokens, first with the token's first parts and then, in the same place, with its sums over every eighth part.
                               // Behind them the other parts of one token at a time, and then the factors of all parts, [4 T][splits]
};
constexpr int kSums = 8;  // z = the sum of these, from the first to the last, for every U and in merge_kernel: the bits do not depend on the setting
template <int U, int T>
constexpr std::size_t merged_smem() { return sizeof(ValueSmem<U, T>::gate) + sizeof(ValueSmem<U, T>::part); }
__host__ __device__ constexpr int value_slots(int M, int splits) { return (M < 4 ? M : 4) * kSums + (splits > kSums ? splits - kSums : 0); }
constexpr std::size_t kMaxShared = 101376;  // of one block, on the RTX 50 series
template <int U, int T>
constexpr std::size_t value_smem(int M, int splits) {
    return merged_smem<U, T>() + static_cast<std::size_t>(value_slots(M, splits)) * kLatent * sizeof(float) + (static_cast<std::size_t>(4 * T) * splits * sizeof(float) + 15) / 16 * 16;
}
template <int U, int T, bool MERGED>
__global__ __maxnreg__(64) void value_kernel(ValueArgs a) {
    extern __shared__ __align__(16) char hy41_value_smem[];
    ValueSmem<U, T>& sm = *reinterpret_cast<ValueSmem<U, T>*>(hy41_value_smem);
    constexpr u32 kRowBytes = 2 * kLatent;
    constexpr int WARPS = 8 * U, OWN = 2 * U;  // 128 threads for 512 columns: OWN teams, each with kSums / OWN of the sums
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, unit = warp >> 3, k = warp & 7, h = blockIdx.y, heads = a.layer.heads;
    if (a.pace > 0) {
        const long long start = clock64();
        while (clock64() - start < static_cast<long long>(warp) * a.pace) __nanosleep(64);
    }
    Tile x;
    load_tile(x, a.layer.v_b, (static_cast<u32>(h) * kValueDim + 32u * (blockIdx.x * U + unit)) * kRowBytes + 128u * k, kRowBytes, lane);
    pdl_wait();
    if (warp == WARPS - 1) {
        __threadfence();
        pdl_trigger();
    }
    // This thread's place in the output: eight neighbouring lanes hold 32 values of one token
    const int at = tid & 7, u = (tid >> 3) & (U - 1), token = tid / (8 * U);
    const std::size_t word = (static_cast<std::size_t>(token) * heads + h) * (kValueDim / 4) + 8 * (blockIdx.x * U + u) + at;
    if (token < a.M) cp_async16(&sm.gate[token][u][at], reinterpret_cast<const float4*>(a.gate) + word);

    if constexpr (MERGED) {
#pragma unroll 1
        for (int j = 0; j < T; ++j) {
            u32 b[4][2];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint2 v = 4 * j + (lane >> 3) < a.M ? __ldcg(a.rhs + (((static_cast<u32>(j) * heads + h) * 8 + k) * 4 + s) * 32 + lane) : make_uint2(0u, 0u);
                b[s][0] = v.x, b[s][1] = v.y;
            }
            multiply(x, b, sm.part[unit][k], j, a.M, lane);
        }
    } else {
        const int column = tid & 127, team = tid >> 7;
        const int others = (min(a.M, 4) - 1) * kSums;
        float* const c = reinterpret_cast<float*>(sm.o[value_slots(a.M, a.splits)]);
        const auto slot = [&](int m, int s) { return sm.o[s < kSums ? (m & 3) * kSums + s : others + s]; };  // part s, or for s < kSums also sum s, of token m
        const auto copy = [&](int m) {
            const std::uint8_t* o = reinterpret_cast<const std::uint8_t*>(a.o);
            const u32 first = ((static_cast<u32>(m) * heads + h) * a.splits * (kLatent / 4) + column) * 16u;
#pragma unroll 1
            for (int s = team; s < a.splits; s += OWN) cp_async16(slot(m, s) + column, o + (first + 4u * kLatent * s));
        };
        copy(0);
        if (warp < a.M) merge_factors<kMaxOwnSplits / 32>(c + warp * a.splits, a.ml + (static_cast<std::size_t>(warp) * heads + h) * a.splits, a.splits, a.layer.sink[h], lane);
        __syncthreads();
#pragma unroll 1
        for (int j = 0; j < T; ++j) {
            if (j > 0) __syncthreads();  // everybody has read the sums of the tokens before
#pragma unroll 1
            for (int m = 4 * j; m < min(4 * j + 4, a.M); ++m) {
                if (m > 0) copy(m);
                cp_async_wait_all();  // every thread reads only what it copied itself
#pragma unroll 1
                for (int n = team; n < kSums; n += OWN) {
                    float4 z = zero4();
#pragma unroll 1
                    for (int s = n; s < a.splits; s += kSums) z = plus_scaled(z, slot(m, s)[column], c[m * a.splits + s]);
                    slot(m, n)[column] = z;
                }
            }
            __syncthreads();
            // attn_v_b * z
            const int again = fresh_tid(), lane = again & 31, unit = again >> 8, k = (again >> 5) & 7;
            const int col = 8 * j + (lane >> 2), m = col >> 1;
            u32 b[4][2];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                float4 v = zero4();
                if (m < a.M) {
                    const int i = 16 * k + word_at(s, lane & 3);
                    v = slot(m, 0)[i];
#pragma unroll(T == 1 ? kSums : 1)
                    for (int n = 1; n < kSums; ++n) v = plus(v, slot(m, n)[i]);
                }
                split_bf16(v, (col & 1) != 0, b[s]);
            }
            multiply(x, b, sm.part[unit][k], j, a.M, lane);
        }
    }
    cp_async_wait_all();
    __syncthreads();

    // ---- Gate and quantiser
    if (warp >= U * T) return;
    const bool live = token < a.M;
    float4 r = zero4();
    if (live) {
        const auto part = [&](int i) { return *reinterpret_cast<const float4*>(&sm.part[u][i][token][4 * at]); };
        const float4 f = sm.gate[token][u][at];
        r = plus(plus(plus(part(0), part(1)), plus(part(2), part(3))), plus(plus(part(4), part(5)), plus(part(6), part(7))));
        r.x *= rcp(1.0f + ex2(-1.44269504f * f.x));
        r.y *= rcp(1.0f + ex2(-1.44269504f * f.y));
        r.z *= rcp(1.0f + ex2(-1.44269504f * f.z));
        r.w *= rcp(1.0f + ex2(-1.44269504f * f.w));
    }
    if (a.to.out != nullptr && live) reinterpret_cast<float4*>(a.to.out)[word] = r;
    if (a.to.q16 != nullptr) store_quantised(a.to.q16, a.to.meta, word, r, live);
    if (a.to.q8 != nullptr) store_quantised(a.to.q8, a.to.meta, word, r, live);
}

// ============================================================================
// Norms and new cache rows.  Grid: x = 0: input of q_b, 1: cache row; y = token
// ============================================================================
struct HeadArgs {
    Layer layer;
    const float *qa, *kv;  // [M][1024], [M][576]
    const std::int32_t* pos;
    float* rq;             // [M][1024]
    bool window, early;
};
template <RowFormat F>
__global__ void head_kernel(HeadArgs a) {
    __shared__ float squares[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, m = blockIdx.y;
    if (a.early) pdl_trigger();
    if (warp == 7) {
        pdl_wait();
        if (!a.early) {
            __threadfence();
            pdl_trigger();
        }
    } else {
        pdl_wait();
    }
    const bool cache = blockIdx.x == 1;
    const float4* src = cache ? reinterpret_cast<const float4*>(a.kv + static_cast<std::size_t>(m) * kRowDim) : reinterpret_cast<const float4*>(a.qa + static_cast<std::size_t>(m) * 1024);
    const bool normed = !cache || tid < kLatent / 4, rotary = cache && tid >= kLatent / 4 && tid < kRowDim / 4;
    float4 v = normed || rotary ? __ldcg(src + tid) : zero4();
    const float s = warp_sum(normed ? (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w) : 0.0f);
    if (lane == 0) squares[warp] = s;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += squares[w];
    if (normed) {
        const float f = __frsqrt_rn(total * (cache ? 1.0f / kLatent : 1.0f / 1024.0f) + 1e-5f);
        const float4 w = reinterpret_cast<const float4*>(cache ? a.layer.c_norm : a.layer.q_norm)[tid];
        v = make_float4(v.x * f * w.x, v.y * f * w.y, v.z * f * w.z, v.w * f * w.w);
    }
    if (!cache) {
        reinterpret_cast<float4*>(a.rq + static_cast<std::size_t>(m) * 1024)[tid] = v;
        return;
    }
    if (!normed && !rotary) return;
    const int pos = __ldcg(a.pos) + m, row = a.window ? pos & (a.layer.cap - 1) : pos;
    if (rotary) Row<F>::store_rotary(a.layer.cache, row, tid - kLatent / 4, rotate4(v, a.layer.freq, tid - kLatent / 4, pos));
    else Row<F>::store_latent(a.layer.cache, row, tid, v);
}

template <int U, class Side>
inline cudaError_t launch_key_units(const KeyArgs<Side>& a, cudaStream_t stream, bool pdl) {
    const dim3 grid(32 / U, a.layer.heads / 2 + Side::kRows), block(32 * (3 * U + 1));
    return a.M <= 4 ? sm120_v3::launch(key_kernel<U, 1, Side>, grid, block, sizeof(KeySmem<U, 1>), stream, pdl, a) : sm120_v3::launch(key_kernel<U, 2, Side>, grid, block, sizeof(KeySmem<U, 2>), stream, pdl, a);
}
template <class Side>
inline cudaError_t launch_key(const KeyArgs<Side>& a, int units, cudaStream_t stream, bool pdl) {
    return units == 2 ? launch_key_units<2>(a, stream, pdl) : units == 4 ? launch_key_units<4>(a, stream, pdl) : units == 8 ? launch_key_units<8>(a, stream, pdl) : cudaErrorInvalidValue;
}
template <int ROWS, bool LIST>
inline cudaError_t launch_partial(const PartialArgs& a, RowFormat rows, int M, cudaStream_t stream, bool pdl) {
    void (*kernel)(PartialArgs) = rows == RowFormat::kFineRotary ? partial_kernel<ROWS, LIST, RowFormat::kFineRotary> : partial_kernel<ROWS, LIST, RowFormat::kFP16>;
    return sm120_v3::launch(kernel, dim3(a.splits, a.heads / kGroup, M), dim3(PartialGeo<ROWS>::THREADS), sizeof(PartialSmem<ROWS>), stream, pdl, a);
}
template <int U>
inline cudaError_t launch_value(const ValueArgs& a, cudaStream_t stream, bool pdl) {
    const dim3 grid(8 / U, a.layer.heads), block(256 * U);
    if (a.rhs != nullptr)
        return a.M <= 4 ? sm120_v3::launch(value_kernel<U, 1, true>, grid, block, merged_smem<U, 1>(), stream, pdl, a) : sm120_v3::launch(value_kernel<U, 2, true>, grid, block, merged_smem<U, 2>(), stream, pdl, a);
    if ((a.M <= 4 ? value_smem<U, 1>(a.M, a.splits) : value_smem<U, 2>(a.M, a.splits)) > kMaxShared) return cudaErrorInvalidValue;
    if (a.M <= 4) return sm120_v3::launch(value_kernel<U, 1, false>, grid, block, value_smem<U, 1>(a.M, a.splits), stream, pdl, a);
    if constexpr (U < 4) return sm120_v3::launch(value_kernel<U, 2, false>, grid, block, value_smem<U, 2>(a.M, a.splits), stream, pdl, a);
    else return cudaErrorInvalidValue;  // would need more than 64 registers
}

// What follows the partial kernel in both kinds of layers.
inline cudaError_t launch_rest(const Layer& layer, const float* gate, int M, int splits, const Config& c, const Work& ws, const Output& out, cudaStream_t stream) {
    if (splits > (c.merge_launch ? kMaxSplits : kMaxOwnSplits)) return cudaErrorInvalidValue;
    if (c.merge_launch) {
        if (ws.rhs == nullptr) return cudaErrorInvalidValue;
        const cudaError_t e = sm120_v3::launch(M == 1 ? merge_kernel<1> : M == 2 ? merge_kernel<2> : merge_kernel<4>, dim3(2, layer.heads, (M + 3) / 4), dim3(512), 0, stream, c.link, MergeArgs{ws.o, ws.ml, layer.sink, ws.rhs, M, splits, layer.heads});
        if (e != cudaSuccess) return e;
    }
    const ValueArgs v{layer, ws.o, ws.ml, gate, out, M, splits, c.merge_launch ? ws.rhs : nullptr, c.link ? c.pace : 0};
    return c.value_units == 1 ? launch_value<1>(v, stream, c.link) : c.value_units == 2 ? launch_value<2>(v, stream, c.link) : c.value_units == 4 ? launch_value<4>(v, stream, c.link) : cudaErrorInvalidValue;
}

}  // namespace detail

// ============================================================================
// Launch
// ============================================================================
// Up to four tokens: the last kernel merges by itself. More: a launch of its own merges, and Work::rhs is needed. 64 rows per block for every M, so M tokens at once give the bits
// of M single steps. Searched for M = 1, 2, 3, 4, 8 on an RTX 5090 and an RTX 5070 (all combinations of key_units, value_units, merge_launch, pace and 32 or 64 rows).
// With rows = 32 no kernel uses more than 64 registers instead of 118; the best settings of that kind are up to 10% slower (their times are in HANDOFF_REPORT.md).
inline Config default_config(const Card& card, int M) {
    const bool big = card.sm_count >= 140;
    Config c;
    c.rows = 64;
    c.merge_launch = M > 4;
    c.key_units = M <= 2 ? 8 : 4;
    c.value_units = big ? (M <= 2 ? 2 : 4) : (M == 2 || M > 4 ? 2 : 4);
    c.pace = big && M == 3 ? 300 : 0;
    return c;
}

// qa [M][1024] and kv [M][576]: products of attn_q_a and attn_kv_a_mqa. rq [M][1024]: input of attn_q_b. Writes the cache rows of tokens *pos .. *pos + M - 1.
inline cudaError_t launch_head(const Layer& layer, bool window, const float* qa, const float* kv, const std::int32_t* pos, float* rq, int M, cudaStream_t stream, bool pdl, bool early_trigger = false) {
    if (M < 1 || M > 8 || (window && (layer.cap & (layer.cap - 1)) != 0)) return cudaErrorInvalidValue;
    const detail::HeadArgs a{layer, qa, kv, pos, rq, window, early_trigger};
    return sm120_v3::launch(layer.rows == RowFormat::kFineRotary ? detail::head_kernel<RowFormat::kFineRotary> : detail::head_kernel<RowFormat::kFP16>, dim3(2, M), dim3(256), 0, stream, pdl, a);
}
// q [M][heads][256] = [192 without | 64 with rotation], as attn_q_b gives it. gate [M][heads * 256]: product of attn_gate. All FP32, flat, 16-byte aligned.
inline cudaError_t launch_window(const Layer& layer, const float* q, const float* gate, const std::int32_t* pos, int M, const Config& c, const Work& ws, const Output& out, cudaStream_t stream, bool pdl) {
    if (M < 1 || M > 8 || layer.heads % kGroup != 0 || (layer.cap & (layer.cap - 1)) != 0 || layer.cap < kWindow + 2 * M) return cudaErrorInvalidValue;
    if (!output_ok(out)) return cudaErrorInvalidValue;
    const detail::KeyArgs<detail::NoSide> k{{}, layer, q, pos, ws.query, M, c.early_trigger};
    cudaError_t e = detail::launch_key(k, c.key_units, stream, pdl);
    if (e != cudaSuccess) return e;
    const int splits = splits_of(kWindow, c);
    const detail::PartialArgs p{layer.cache, ws.query, pos, ws.o, ws.ml, layer.cap, layer.heads, splits, !c.early_trigger, nullptr, 0};
    e = c.rows == 16 ? detail::launch_partial<16, false>(p, layer.rows, M, stream, c.link) : c.rows == 32 ? detail::launch_partial<32, false>(p, layer.rows, M, stream, c.link)
      : c.rows == 64 ? detail::launch_partial<64, false>(p, layer.rows, M, stream, c.link) : cudaErrorInvalidValue;
    if (e != cudaSuccess) return e;
    return detail::launch_rest(layer, gate, M, splits, c, ws, out, stream);
}

}  // namespace strata::cuda::sm120_v3::hy41
