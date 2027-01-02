#pragma once
// selected_attention_sm120.cuh — attention of M tokens over the cache rows that an index search picked for each of them, for sm_120a.
//
//   using Shape = selected::NemoChonk<selected::Format::FP8>;                  // or Qwen4<...>; FP16 cache: Format::FP16
//   selected::Config cfg = selected::default_config<Shape>(card, M, entries);
//   selected::Cache kv{k, v, ks, vs, cap};                                     // rows of the whole context, row = absolute position
//   selected::Selection sel{index, stride, entries, pos};                      // index[m * stride + i], i < entries: a row, or a group of 4 rows
//   selected::prepare_query<Shape>(q, prepared, M, stream, pdl);               // FP32 [M][heads][QD] -> operands of the tensor cores
//   selected::launch<Shape>(kv, sel, M, prepared, scale, cfg, ws, out, stream);
//   prepared: query_bytes<Shape>(M) bytes. ws.o: workspace_floats<Shape>(M, entries, cfg) floats, ws.ml: workspace_parts<Shape>(M, entries, cfg) float2, and
//   ws.parts says for how many parts there is room. 32 rows per block need twice the parts of 64: launch() refuses a Config that needs more than ws.parts.
//
//   out: selected::Output{pointer}, with an optional output gate and sink. FP32 [M][heads][VD],  out[m][h] = sum over the rows j picked for token m of softmax_j(scale * q[m][h] . k_j) v_j
//
// LISTS. Every token has its own list, so a step with M tokens gives exactly the result of M steps with one token. Entries of 0xFFFFFFFF are empty and
//   may stand anywhere. An entry of a shape with GS = 2 stands for rows 4 e .. 4 e + 3. Rows behind the token itself (row > *pos + m) are left out,
//   so the token's own unfinished group is an ordinary entry. pos = nullptr: nothing is left out. No row may be in a list twice. Rows
//   that a token may not see, and empty entries, are never loaded: zeros behind the prepared query stand in for them. Their memory may hold anything, also NaN.
// CACHE. FP8: E4M3 bytes [kv_head][row][D] with one FP32 scale per row, as store_fp8() of kv_fp8_sm120.cuh writes them; stride: bytes from row to row.
//   FP16: __half with the same shape, ks = vs = nullptr. Rows start at multiples of 16 bytes.
// PRECISION. FP8 keys go into the FP8 tensor cores as they are, against 3 FP8 numbers per query value that carry about 4 bits each; FP16 keys against 2 FP16
//   numbers per query value. Values go into the FP16 tensor cores; the conversion from E4M3 is exact. Weights are rounded to FP16 relative to the largest
//   weight * value scale of the block's rows. The denominator uses the weights before that rounding and without the value scale: value rows that are much
//   smaller than the others need no special care. All sums are FP32.
// HOW. One block per 32 or 64 picked rows, KV head and token. One warp fetches the block's part of the list, then all rows are loaded at once, straight into
//   registers. Score warps multiply 8 rows each, value warps 32 columns each. merge_kernel combines the blocks. A form with one launch, in which the
//   blocks add up in the L2 cache and the last one finishes the token, was slower or level on both cards, see the handoff report.
// PDL. Both kernels wait, then trigger. Config::q_ready = true: the prepared query is complete before the kernel in front of this one started (for example,
//   because an index search stands in between, whose kernels wait before they trigger); the block then reads it before its own wait.

#include "act_quant_sm120.cuh"
#include "sm120_common.cuh"

namespace strata::cuda::sm120_v3::selected {

using u32 = std::uint32_t;
enum class Format : unsigned char { FP8, FP16 };

// RH query rows share a KV head and a token; ROWS picked rows per block; GS: log2 of the rows per list entry.
template <Format F_, int HEADS_, int KV_, int QD_, int VD_, int GS_, int ROWS_ = 32>
struct Geo {
    static constexpr Format F = F_;
    static constexpr int HEADS = HEADS_, KV = KV_, QD = QD_, VD = VD_, GS = GS_, ROWS = ROWS_;
    static constexpr int RH = HEADS / KV;                 // query rows per block
    static constexpr int QR = RH / 8;                     // of them per lane
    static constexpr int BYTES = F == Format::FP8 ? 1 : 2;
    static constexpr int SW = ROWS / 8, VW = VD / 32, WARPS = SW + VW;
    static constexpr int PARTS = F == Format::FP8 ? 3 : 2;  // tensor-core numbers per query value
    static constexpr int K = F == Format::FP8 ? 32 : 16;  // key values per tensor-core step
    static constexpr int STEPS = QD / K;
    static constexpr int PIECE = 16 / BYTES;              // values in 16 bytes
    static constexpr int PIECES = QD / 4 / PIECE;         // 16-byte pieces of a key per lane
    static constexpr int HALVES = ROWS / 16;              // tensor-core steps along the rows
    static constexpr int TL = ROWS / 32;                  // picked rows per lane while the weights are computed
    template <int R> using With = Geo<F_, HEADS_, KV_, QD_, VD_, GS_, R>;
    static_assert((RH == 8 || RH == 16) && (ROWS == 32 || ROWS == 64) && QD % 64 == 0 && VD % 32 == 0 && VW >= 8, "geometry");
};
template <Format F> using NemoChonk = Geo<F, 16, 1, 256, 256, 0>;
template <Format F> using Qwen4 = Geo<F, 16, 2, 256, 256, 2>;

struct Cache {
    const void *k, *v;
    const float *ks, *vs;  // [kv_head][row], FP8 only
    std::size_t cap;       // rows per KV head
    int stride = 0;        // bytes from one row to the next in k and in v; 0: the rows are packed
};
struct Selection {
    const u32* index;
    int stride;               // words from one token's list to the next
    int entries;              // length of a list, empty entries included
    const std::int32_t* pos;  // device memory: row of token 0 of this step, read after the wait
};
struct Workspace {
    float* o;
    float2* ml;
    std::size_t parts = 0;  // room in ml, and in o for VD floats each: workspace_parts() of the Config that the memory was made for. 0 is refused
};
// out[m][h][n], multiplied by sigmoid(gate[m * gate_token + h * gate_stride + n]) if there is a gate. sink: [heads], natural logarithm of one more term of the
// denominator, without a value; or nullptr. Both are read after the wait of the merge kernel.
// The result goes to out (FP32), to q8 or q16 with meta (activations as in ActQ81 or ActQ16, the bits of act::launch_quantize() on the FP32 result), or to
// both; null pointers are skipped. All are flat, rows of heads * VD values.
struct Output {
    float* out;
    const float* gate = nullptr;
    int gate_stride = 0;
    const float* sink = nullptr;
    int gate_token = 0;  // values from one token to the next; 0: heads * gate_stride
    std::int8_t* q8 = nullptr;
    std::int16_t* q16 = nullptr;
    Q81Meta* meta = nullptr;
};
struct Config {
    int rows = 32;           // picked rows per block: 32 or 64
    int merge_columns = 64;  // columns per block of the merge kernel: 32 or 64
    bool q_ready = false;    // see PDL above
    bool pdl = true;         // the first kernel may start while the kernel in front of it is still running
    bool pdl_merge = true;
};

template <class G> inline int splits_of(int entries, const Config& c) { return ((entries << G::GS) + c.rows - 1) / c.rows; }
// Prepared query of one (token, KV head): the parts of 16 rows in the order of the tensor-core operands, the FP32 scales of the 16 rows, 64 bytes of zeros.
template <class G> constexpr std::size_t kQueryBlock = static_cast<std::size_t>(G::PARTS) * G::STEPS * 512 + 128;
template <class G> inline std::size_t query_bytes(int M) { return static_cast<std::size_t>(M) * G::KV * kQueryBlock<G>; }
template <class G> inline std::size_t workspace_parts(int M, int entries, const Config& c) { return static_cast<std::size_t>(M) * G::HEADS * splits_of<G>(entries, c); }
template <class G> inline std::size_t workspace_floats(int M, int entries, const Config& c) { return workspace_parts<G>(M, entries, c) * G::VD; }

// ============================================================================
// Device helpers
// ============================================================================
namespace detail {

// C[16 x 8] += A[16 x 16] * B[16 x 8] in FP16 with FP32 sums. a0, a2: 4 values of row g, a1, a3: of row g + 8. The order of the 16 inner elements is free as
// long as A and B agree: lane t of a quad holds 4 of them, in the order a0, a2 and b0, b1.
__device__ __forceinline__ void mma_fp16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// C[16 x 8] += 2^(e - 127) * A[16 x 32] * B[32 x 8] in FP8 with FP32 sums. Words 0 and 1 of row g in a0, a2, of row g + 8 in a1, a3. Lane t of a quad holds 8
// of the 32 inner elements.
__device__ __forceinline__ void mma_fp8(float (&c)[4], uint4 a, u32 b0, u32 b1, u32 e) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(e), "r"(127u));
}
// Nearest E4M3 value of r as FP32, for |r| < 464, and two such values as bytes, a in the low one.
__device__ __forceinline__ float round_fp8(float r) {
    const float s = fmaxf(fabsf(r) * 1048576.0f, 24576.0f);
    return (r + s) - s;
}
__device__ __forceinline__ u32 to_fp8x2(float a, float b) {
    unsigned short h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(b), "f"(a));
    return h;
}
__device__ __forceinline__ u32 fp8x2_to_fp16x2(u32 low_half) {
    u32 r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(low_half)));
    return r;
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(static_cast<u32>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ u32 halves(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const u32*>(&h);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float lg2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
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
__device__ __forceinline__ float4 scaled(float4 v, float f) { return make_float4(v.x * f, v.y * f, v.z * f, v.w * f); }
__device__ __forceinline__ float4 plus(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
// Bytes of 4 rows x 4 columns to 4 columns x 4 rows.
__device__ __forceinline__ void transpose4(const u32 (&x)[4], u32 (&y)[4]) {
    const u32 a = __byte_perm(x[0], x[1], 0x5140), b = __byte_perm(x[0], x[1], 0x7362);
    const u32 c = __byte_perm(x[2], x[3], 0x5140), d = __byte_perm(x[2], x[3], 0x7362);
    y[0] = __byte_perm(a, c, 0x5410);
    y[1] = __byte_perm(a, c, 0x7632);
    y[2] = __byte_perm(b, d, 0x5410);
    y[3] = __byte_perm(b, d, 0x7632);
}

// ============================================================================
// Query: FP32 rows to finished operands.  Grid: x = token * KV + KV head.  Block: 8 warps, warp w takes rows w and w + 8.
// ============================================================================
// A lane holds the 16-byte pieces t, t + 4, ... of its key, so that one load of a warp covers whole 32-byte sectors. Tensor-core step s of quad lane t
// therefore multiplies K / 4 values from this one on:
template <class G>
__device__ __forceinline__ int value_at(int s, int t) {
    constexpr int kPer = 4 * G::PIECE / G::K;  // steps per piece
    return G::PIECE * (t + 4 * (s / kPer)) + G::K / 4 * (s % kPer);
}
// Splits four values into the parts of the query: FP8 numbers, each of the rest times 16, or FP16 numbers, the second one of the rest times 2^11.
constexpr float kLow = 2048.0f;
template <class G>
__device__ __forceinline__ void split4(float4 x, float inv, u32 (&w)[G::PARTS][2]) {
    float v[4] = {x.x * inv, x.y * inv, x.z * inv, x.w * inv};
#pragma unroll
    for (int p = 0; p < G::PARTS; ++p) {
        if constexpr (G::F == Format::FP8) {
            float f[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i] = round_fp8(v[i]);
                v[i] = (v[i] - f[i]) * 16.0f;
            }
            w[p][0] = to_fp8x2(f[0], f[1]) | to_fp8x2(f[2], f[3]) << 16;
            w[p][1] = 0u;
        } else {
            w[p][0] = halves(v[0], v[1]);
            w[p][1] = halves(v[2], v[3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = (v[i] - __half2float(__float2half(v[i]))) * kLow;
        }
    }
}
template <class G>
__global__ __maxnreg__(64) void query_kernel(const float* q, uint4* prepared) {
    constexpr int QN = (G::STEPS + 7) / 8, W = G::K / 16;  // float4 per lane, row and step
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, t = lane & 3;
    if (warp == 0) pdl_wait_fence_trigger();
    else pdl_wait();
    const float* src = q + static_cast<std::size_t>(blockIdx.x * G::RH + warp) * G::QD;
    uint4* dst = prepared + blockIdx.x * (kQueryBlock<G> / 16);
    float inv[2] = {1.0f, 1.0f};
    float4 x[2][QN][W];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int n = 0; n < QN; ++n)
#pragma unroll
            for (int j = 0; j < W; ++j) {
                const int s = (lane >> 2) + 8 * n;
                x[i][n][j] = i < G::QR && s < G::STEPS ? reinterpret_cast<const float4*>(src + 8 * i * G::QD + value_at<G>(s, t))[j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float mx = 0.0f;
#pragma unroll
        for (int n = 0; n < QN; ++n)
#pragma unroll
            for (int j = 0; j < W; ++j) mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x[i][n][j].x), fabsf(x[i][n][j].y)), fmaxf(fabsf(x[i][n][j].z), fabsf(x[i][n][j].w))));
        // The row is divided by a power of two that brings its largest value into [232, 464) for FP8, into [2^14, 2^15) for FP16.
        const u32 b = __float_as_uint(warp_max(mx)), e = G::F == Format::FP8 ? (b + 0x00180000u) >> 23 : b >> 23, d = G::F == Format::FP8 ? 8u : 14u;
        const u32 field = min(max(e, 16u), 239u) - d;
        inv[i] = __uint_as_float((254u - field) << 23);
        if (lane == 0) reinterpret_cast<float*>(dst + G::PARTS * G::STEPS * 32)[warp + 8 * i] = __uint_as_float(field << 23);
    }
    if (threadIdx.x < 4) dst[G::PARTS * G::STEPS * 32 + 4 + threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int n = 0; n < QN; ++n) {
        const int s = (lane >> 2) + 8 * n;
        u32 w[2][W][G::PARTS][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < W; ++j) split4<G>(x[i][n][j], inv[i], w[i][j]);
        if (s >= G::STEPS) continue;
#pragma unroll
        for (int p = 0; p < G::PARTS; ++p) {
            uint4* to = dst + 32 * (p * G::STEPS + s) + 4 * warp + t;
            if constexpr (G::F == Format::FP8) *to = make_uint4(w[0][0][p][0], w[1][0][p][0], w[0][1][p][0], w[1][1][p][0]);
            else *to = make_uint4(w[0][0][p][0], w[1][0][p][0], w[0][0][p][1], w[1][0][p][1]);
        }
    }
}
// ============================================================================
// One block: ROWS picked rows, one KV head, one token.  Grid: x = part of the list, y = KV head, z = token.
// ============================================================================
struct PartialArgs {
    const std::uint8_t *k, *v;
    const float *ks, *vs;
    const uint4* q;
    const u32* index;
    const std::int32_t* pos;
    float* o;
    float2* ml;
    std::size_t cap, stride;
    int index_stride, entries, splits;
    float scale;
    bool q_ready;
};
template <class G>
struct PartialSmem {
    uint4 q[G::PARTS][G::STEPS][32];  // finished A operands
    float qs[16];           // follows q, as in the prepared block
    float score[16][G::ROWS];
    int row[G::ROWS];       // cache row of every picked row, -1 for empty entries
    float ks[G::ROWS];      // scale of the key
    float lv[G::ROWS];      // log2 of the scale of the value, -infinity for empty entries
    __half p[16][G::ROWS];
};

template <class G>
__global__ __maxnreg__(64) void partial_kernel(PartialArgs a) {
    extern __shared__ __align__(16) char selected_partial_smem[];
    PartialSmem<G>& sm = *reinterpret_cast<PartialSmem<G>*>(selected_partial_smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int m = blockIdx.z, kv = blockIdx.y, split = blockIdx.x;
    const bool scores = warp < G::SW;
    const int block = warp - G::SW;  // value warps: 32 columns each

    // ---- Query
    if (!a.q_ready) pdl_wait();
    const uint4* q = a.q + (m * G::KV + kv) * (kQueryBlock<G> / 16);
#pragma unroll 1
    for (int i = tid; i < G::PARTS * G::STEPS * 32 + 4; i += 32 * G::WARPS) cp_async16(&sm.q[0][0][0] + i, q + i);
    if (a.q_ready) pdl_wait();
    if (tid == 32 * G::WARPS - 1) {  // its copies, at most two, are the only loads that the fence has to wait for
        __threadfence();
        pdl_trigger();
    }

    // ---- Picked rows. One warp reads this block's part of the list for all: if every warp did, the same few cache lines would get dozens of requests.
    const std::size_t plane = kv * a.cap;
    float ks[G::TL], vs[G::TL];
    bool live[G::TL];
    if (block == 0) {
        const int limit = a.pos != nullptr ? *a.pos + m : 0x7FFFFFFF, first = split * (G::ROWS >> G::GS), last = a.entries - 1;
        const u32* list = a.index + static_cast<std::size_t>(m) * a.index_stride;
        u32 id[G::TL];
#pragma unroll
        for (int i = 0; i < G::TL; ++i) id[i] = __ldcg(list + min(first + ((32 * i + lane) >> G::GS), last));
#pragma unroll
        for (int i = 0; i < G::TL; ++i) {
            const int at = 32 * i + lane, row = static_cast<int>(id[i] << G::GS) + (at & ((1 << G::GS) - 1));
            live[i] = id[i] != 0xFFFFFFFFu && first + (at >> G::GS) <= last && row <= limit;
            sm.row[at] = live[i] ? row : -1;
            ks[i] = vs[i] = 1.0f;
            if constexpr (G::F == Format::FP8) {
                const float* none = reinterpret_cast<const float*>(a.q + (m * G::KV + kv) * (kQueryBlock<G> / 16) + G::PARTS * G::STEPS * 32 + 4);
                ks[i] = __ldcg(live[i] ? a.ks + plane + row : none);
                vs[i] = __ldcg(live[i] ? a.vs + plane + row : none);
            }
        }
    }
    __syncthreads();
    const uint4* zeros = q + G::PARTS * G::STEPS * 32 + 4;  // a weight of 0 alone would not do: 0 * NaN is not 0
    uint4 key[G::PIECES];
    uint2 word[G::HALVES][4];
    if (scores) {
        const int r = sm.row[8 * warp + g];
        const uint4* src = r < 0 ? zeros : reinterpret_cast<const uint4*>(a.k + (plane + r) * a.stride) + t;
        const int next = r < 0 ? 0 : 4;
#pragma unroll
        for (int n = 0; n < G::PIECES; ++n) key[n] = __ldcg(src + next * n);
    } else {
#pragma unroll
        for (int i = 0; i < G::HALVES; ++i) {
            const int4 r4 = *reinterpret_cast<const int4*>(&sm.row[16 * i + 4 * t]);
            const int r[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const std::uint8_t* src = r[j] < 0 ? reinterpret_cast<const std::uint8_t*>(zeros) : a.v + (plane + r[j]) * a.stride + (32 * block + 4 * g) * G::BYTES;
                if constexpr (G::F == Format::FP8) word[i][j] = make_uint2(__ldcg(reinterpret_cast<const u32*>(src)), 0u);
                else word[i][j] = __ldcg(reinterpret_cast<const uint2*>(src));
            }
        }
        if (block == 0) {
#pragma unroll
            for (int i = 0; i < G::TL; ++i) {
                const int at = 32 * i + lane;
                sm.ks[at] = ks[i];
                sm.lv[at] = !live[i] ? -INFINITY : vs[i] > 0.0f ? lg2(vs[i]) : 0.0f;
            }
        }
    }
    cp_async_wait_all();
    __syncthreads();

    // ---- Scores
    if (scores) {
        float c[G::PARTS][4];  // one sum per part, so that three products are under way at a time
#pragma unroll
        for (int p = 0; p < G::PARTS; ++p) c[p][0] = c[p][1] = c[p][2] = c[p][3] = 0.0f;
#pragma unroll
        for (int n = 0; n < G::PIECES; ++n) {
            const u32 w[4] = {key[n].x, key[n].y, key[n].z, key[n].w};
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int p = 0; p < G::PARTS; ++p) {
                    const uint4 q4 = sm.q[p][2 * n + i][lane];
                    if constexpr (G::F == Format::FP8) mma_fp8(c[p], q4, w[2 * i], w[2 * i + 1], 127u - 4u * p);
                    else mma_fp16(c[p], q4.x, q4.y, q4.z, q4.w, w[2 * i], w[2 * i + 1]);
                }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) c[0][i] = G::F == Format::FP8 ? c[0][i] + (c[1][i] + c[G::PARTS - 1][i]) : c[0][i] + c[1][i] * (1.0f / kLow);
        *reinterpret_cast<float2*>(&sm.score[g][8 * warp + 2 * t]) = make_float2(c[0][0], c[0][1]);
        if constexpr (G::RH == 16) *reinterpret_cast<float2*>(&sm.score[g + 8][8 * warp + 2 * t]) = make_float2(c[0][2], c[0][3]);
    }
    __syncthreads();

    // ---- Weights: lane = picked row. Both rows of a warp go through the reductions together.
    float e[G::QR], l[G::QR];
    if (!scores && block < 8) {
        float z[G::QR][G::TL], y[G::QR][G::TL], top[G::QR];
        const float to_log2 = 1.44269504f * a.scale;
#pragma unroll
        for (int i = 0; i < G::QR; ++i) {
            top[i] = -INFINITY;
#pragma unroll
            for (int j = 0; j < G::TL; ++j) {
                const int at = 32 * j + lane;
                z[i][j] = sm.score[block + 8 * i][at] * (sm.qs[block + 8 * i] * to_log2 * sm.ks[at]);
                y[i][j] = z[i][j] + sm.lv[at];
                top[i] = fmaxf(top[i], y[i][j]);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int i = 0; i < G::QR; ++i) top[i] = fmaxf(top[i], __shfl_xor_sync(0xFFFFFFFFu, top[i], o));
#pragma unroll
        for (int i = 0; i < G::QR; ++i) {
            e[i] = top[i] > -INFINITY ? ceilf(top[i]) - 14.0f : 0.0f;  // the largest weight is at most 2^14
            l[i] = 0.0f;
#pragma unroll
            for (int j = 0; j < G::TL; ++j) {
                l[i] += y[i][j] > -INFINITY ? ex2(z[i][j] - e[i]) : 0.0f;
                sm.p[block + 8 * i][32 * j + lane] = __float2half(ex2(y[i][j] - e[i]));
            }
        }
    }
    __syncthreads();

    // ---- Weights * values
    if (scores) return;
    float acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
#pragma unroll
    for (int i = 0; i < G::HALVES; ++i) {
        const uint2 p0 = *reinterpret_cast<const uint2*>(&sm.p[g][16 * i + 4 * t]);
        uint2 p1 = make_uint2(0u, 0u);
        if constexpr (G::RH == 16) p1 = *reinterpret_cast<const uint2*>(&sm.p[g + 8][16 * i + 4 * t]);
        if constexpr (G::F == Format::FP8) {
            const u32 w[4] = {word[i][0].x, word[i][1].x, word[i][2].x, word[i][3].x};
            u32 y[4];
            transpose4(w, y);
#pragma unroll
            for (int j = 0; j < 4; ++j) mma_fp16(acc[j], p0.x, p1.x, p0.y, p1.y, fp8x2_to_fp16x2(y[j]), fp8x2_to_fp16x2(y[j] >> 16));
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 half = (j & 1) ? 0x7632u : 0x5410u;
                const u32 b0 = j < 2 ? __byte_perm(word[i][0].x, word[i][1].x, half) : __byte_perm(word[i][0].y, word[i][1].y, half);
                const u32 b1 = j < 2 ? __byte_perm(word[i][2].x, word[i][3].x, half) : __byte_perm(word[i][2].y, word[i][3].y, half);
                mma_fp16(acc[j], p0.x, p1.x, p0.y, p1.y, b0, b1);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < G::QR; ++h) {
        const std::size_t row = (m * G::KV + kv) * G::RH + g + 8 * h;
        float4* dst = reinterpret_cast<float4*>(a.o + (row * a.splits + split) * G::VD + 32 * block + 8 * t);
#pragma unroll
        for (int n = 0; n < 2; ++n) dst[n] = make_float4(acc[0][2 * h + n], acc[1][2 * h + n], acc[2][2 * h + n], acc[3][2 * h + n]);
    }
    if (block < 8) {  // the sum of the weights, which nobody in this block needs, comes last
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int i = 0; i < G::QR; ++i) l[i] += __shfl_xor_sync(0xFFFFFFFFu, l[i], o);
#pragma unroll
        for (int i = 0; i < G::QR; ++i)
            if (lane == 0) a.ml[static_cast<std::size_t>((m * G::KV + kv) * G::RH + block + 8 * i) * a.splits + split] = make_float2(e[i], l[i]);
    }
}
// ============================================================================
// Merge: out[row] = sum_s 2^(e_s - e) O_s / (sum_s 2^(e_s - e) l_s + 2^(sink - e)), always in the same order
// ============================================================================
constexpr int kMaxSplits = 256;
struct MergeArgs {
    const float* o;
    const float2* ml;
    Output to;
    int dim, splits, heads;
};
// Four values at flat position 4 * word; 8 neighbouring lanes hold a block of 32. The whole warp must call it.
template <typename Q>
__device__ __forceinline__ void store_quantised(Q* q, Q81Meta* meta, std::size_t word, float4 v, bool live) {
    using Word = typename act::QuantTraits<Q>::Word;
    Q81Meta m;
    const Word w = act::quantize_lanes<Q>(v, m);
    if (!live) return;
    reinterpret_cast<Word*>(q)[word] = w;
    if ((word & 7u) == 0) meta[word >> 3] = m;
}
// Grid: x = COLS columns, y = head, z = token. 256 threads: thread i takes the float4 number i, i + 256, ... of the parts, counted over all of them.
template <int COLS>
__global__ __maxnreg__(64) void merge_kernel(MergeArgs a) {
    constexpr int PER = COLS / 4, kStep = 256 / PER, kLoads = 4;
    __shared__ float c[kMaxSplits], red[2][8];
    __shared__ float4 part[8][PER];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, col = tid & (PER - 1), s0 = tid / PER;
    const std::size_t row = blockIdx.z * a.heads + blockIdx.y;
    pdl_wait();
    if (warp == 7) {
        __threadfence();
        pdl_trigger();
    }
    const float4* o = reinterpret_cast<const float4*>(a.o + row * a.splits * a.dim + blockIdx.x * COLS) + col;
    const auto load = [&](float4 (&x)[kLoads], int base) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int s = base + s0 + i * kStep;
            x[i] = s < a.splits ? o[static_cast<std::size_t>(s) * (a.dim / 4)] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    float4 x[kLoads];
    const float2 ml = tid < a.splits ? a.ml[row * a.splits + tid] : make_float2(0.0f, 0.0f);
    const float sink = a.to.sink != nullptr ? a.to.sink[blockIdx.y] * 1.44269504f : -INFINITY;
    float4 gate = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (a.to.gate != nullptr && tid < PER)
        gate = reinterpret_cast<const float4*>(a.to.gate + static_cast<std::size_t>(blockIdx.z) * a.to.gate_token + blockIdx.y * a.to.gate_stride + blockIdx.x * COLS)[tid];
    load(x, 0);

    float mx = warp_max(ml.y > 0.0f ? ml.x : -INFINITY);
    if (lane == 0) red[0][warp] = mx;
    __syncthreads();
    mx = sink;
#pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, red[0][w]);
    const float f = ml.y > 0.0f ? ex2(ml.x - mx) : 0.0f;
    c[tid] = f;
    float den = warp_sum(f * ml.y);
    if (lane == 0) red[1][warp] = den;
    __syncthreads();
    den = a.to.sink != nullptr ? ex2(sink - mx) : 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) den += red[1][w];

    float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
    for (int base = 0; base < a.splits; base += kLoads * kStep) {
        if (base > 0) load(x, base);
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int s = base + s0 + i * kStep;
            y = plus(y, scaled(x[i], s < a.splits ? c[s] : 0.0f));
        }
    }
#pragma unroll
    for (int d = PER; d < 32; d <<= 1) {
        y.x += __shfl_xor_sync(0xFFFFFFFFu, y.x, d);
        y.y += __shfl_xor_sync(0xFFFFFFFFu, y.y, d);
        y.z += __shfl_xor_sync(0xFFFFFFFFu, y.z, d);
        y.w += __shfl_xor_sync(0xFFFFFFFFu, y.w, d);
    }
    if (lane < PER) part[warp][lane] = y;
    __syncthreads();
    if (warp > 0) return;
    const bool live = lane < PER;
#pragma unroll
    for (int w = 1; w < 8; ++w) y = plus(y, part[w][lane & (PER - 1)]);
    y = scaled(y, den > 0.0f ? rcp(den) : 0.0f);
    if (a.to.gate != nullptr) {  // 1 / (1 + 2^(-x log2(e)))
        y.x *= rcp(1.0f + ex2(-1.44269504f * gate.x));
        y.y *= rcp(1.0f + ex2(-1.44269504f * gate.y));
        y.z *= rcp(1.0f + ex2(-1.44269504f * gate.z));
        y.w *= rcp(1.0f + ex2(-1.44269504f * gate.w));
    }
    const std::size_t word = (row * a.dim + blockIdx.x * COLS) / 4 + lane;
    if (a.to.out != nullptr && live) reinterpret_cast<float4*>(a.to.out)[word] = y;
    if (a.to.q8 != nullptr) store_quantised(a.to.q8, a.to.meta, word, y, live);
    if (a.to.q16 != nullptr) store_quantised(a.to.q16, a.to.meta, word, y, live);
}

}  // namespace detail

// ============================================================================
// Launch
// ============================================================================
// 64 rows per block save queries and partial results; 32 rows are faster as long as the blocks still find an SM of their own.
template <class G>
inline Config default_config(const Card& card, int M, int entries) {
    Config c;
    c.rows = 5 * splits_of<G>(entries, c) * G::KV * M > 6 * card.sm_count ? 64 : 32;
    if (G::KV == 2 && c.rows == 32) c.merge_columns = 32;  // one token on a large card: more blocks with less work each
    return c;
}

// Is this a valid setting, and is the workspace large enough for it?
template <class G>
inline bool fits(const Config& c, int M, int entries, const Workspace& ws) {
    if ((c.rows != 32 && c.rows != 64) || (c.merge_columns != 32 && c.merge_columns != 64) || M < 1 || entries < 1) return false;
    return splits_of<G>(entries, c) <= detail::kMaxSplits && workspace_parts<G>(M, entries, c) <= ws.parts;
}

template <class G>
inline cudaError_t prepare_query(const float* q, void* prepared, int M, cudaStream_t stream, bool pdl) {
    return sm120_v3::launch(detail::query_kernel<G>, dim3(M * G::KV), dim3(256), 0, stream, pdl, q, static_cast<uint4*>(prepared));
}

template <class G>
inline cudaError_t launch(const Cache& kv, const Selection& sel, int M, const void* prepared, float scale, const Config& c, const Workspace& ws, const Output& out, cudaStream_t stream) {
    const std::size_t packed = static_cast<std::size_t>(G::QD) * G::BYTES;
    if (!fits<G>(c, M, sel.entries, ws) || (M > 1 && sel.stride < sel.entries)) return cudaErrorInvalidValue;
    if ((out.q8 != nullptr || out.q16 != nullptr) && (out.meta == nullptr || (out.q8 != nullptr && out.q16 != nullptr))) return cudaErrorInvalidValue;
    if (out.out == nullptr && out.q8 == nullptr && out.q16 == nullptr) return cudaErrorInvalidValue;
    if (kv.stride != 0 && (kv.stride % 16 != 0 || static_cast<std::size_t>(kv.stride) < packed)) return cudaErrorInvalidValue;
    detail::PartialArgs a{};
    a.k = static_cast<const std::uint8_t*>(kv.k);
    a.v = static_cast<const std::uint8_t*>(kv.v);
    a.ks = kv.ks;
    a.vs = kv.vs;
    a.q = static_cast<const uint4*>(prepared);
    a.index = sel.index;
    a.pos = sel.pos;
    a.o = ws.o;
    a.ml = ws.ml;
    a.cap = kv.cap;
    a.stride = kv.stride != 0 ? static_cast<std::size_t>(kv.stride) : packed;
    a.index_stride = sel.stride;
    a.entries = sel.entries;
    a.splits = splits_of<G>(sel.entries, c);
    a.scale = scale;
    a.q_ready = c.q_ready;
    const dim3 grid(a.splits, G::KV, M);
    using G32 = typename G::template With<32>;
    using G64 = typename G::template With<64>;
    const cudaError_t e = c.rows == 32 ? sm120_v3::launch(detail::partial_kernel<G32>, grid, dim3(32 * G32::WARPS), sizeof(detail::PartialSmem<G32>), stream, c.pdl, a)
                                       : sm120_v3::launch(detail::partial_kernel<G64>, grid, dim3(32 * G64::WARPS), sizeof(detail::PartialSmem<G64>), stream, c.pdl, a);
    if (e != cudaSuccess) return e;
    detail::MergeArgs b{ws.o, ws.ml, out, G::VD, a.splits, G::HEADS};
    if (b.to.gate_token == 0) b.to.gate_token = G::HEADS * b.to.gate_stride;
    return sm120_v3::launch(c.merge_columns == 32 ? detail::merge_kernel<32> : detail::merge_kernel<64>, dim3(G::VD / c.merge_columns, G::HEADS, M), dim3(256), 0, stream, c.pdl_merge, b);
}

}  // namespace strata::cuda::sm120_v3::selected
