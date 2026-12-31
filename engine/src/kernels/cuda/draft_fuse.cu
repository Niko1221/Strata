// src/kernels/cuda/draft_fuse.cu - see include/strata/kernels/draft_fuse.hpp.
//
// SPDX-License-Identifier: MIT
//
// STRATA_DRAFT_FUSE=1.  Compiled with --use_fast_math like the files whose arithmetic it repeats (native_qsa.cu, native_mmvq.cu, q8x_exact.cu,
// native_rope.cu, native_bf16.cu, native_router.cu).  Where a value went through memory between two of the engine's kernels, `keep` stops the compiler
// from contracting across that point.  The two steps that come from files without fast math (the K/V append, the merge) divide with __fdiv_rn.
#include "strata/kernels/draft_fuse.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int N = 2048, HC = 4, NH = 16, NKV = 2, HD = 256, FF = 512;
constexpr uint32_t ALL = 0xffffffffu;

struct Q81Block { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81Block) == 36);

// The programmatic trigger: early = behind the wait and a fence, before anything is read; late = behind the kernel's own output and a fence.  Never before the wait.
__device__ __forceinline__ void df_wait(int early) {
    pdl_wait();
    if (early) { __threadfence(); pdl_trigger(); }
}
__device__ __forceinline__ void df_done(int early) {
    if (!early) { __threadfence(); pdl_trigger(); }
}
__device__ __forceinline__ float keep(float x) {   // as if the value had been stored and loaded
#if defined(__CUDA_ARCH__)
    asm volatile("mov.f32 %0, %1;" : "=f"(x) : "f"(x));
#endif
    return x;
}
__device__ __forceinline__ float add_plain(float a, float b) {   // a + b as a file without fast math compiles it (no flush of denormals)
#if defined(__CUDA_ARCH__)
    float r;
    asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a + b;
#endif
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(ALL, v, o, 32);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(ALL, v, o, 32));
    return v;
}
__device__ __forceinline__ void quant32(float xi, Q81Block* y, int lane) {   // native_quantize_q8_1_kernel: a warp holds one block
    const float amax = wmax(fabsf(xi));
    const float sum = wsum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    y->qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y->ds = q8_1_ds(d, sum);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("draft fuse: ") + what + ": " + cudaGetErrorString(e));
}

// ---- the inputs --------------------------------------------------------------------------------------------------------------------------------
// norm<1024> of native_qsa.cu over P * 1024 columns, x[p] = this thread's column tid + 1024 p; then the quantizer, column blocks tid / 32 + 32 p
template <int P>
__device__ __forceinline__ void norm_quant(const float (&x)[P], const float* gamma, Q81Block* y, float* sums, int n_cols, float eps) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float partial = 0.0f;
#pragma unroll
    for (int p = 0; p < P; ++p) partial += x[p] * x[p];
    partial = wsum(partial);
    if (lane == 0) sums[warp] = partial;
    __syncthreads();
    partial = sums[lane];
    partial = wsum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + eps);
#pragma unroll
    for (int p = 0; p < P; ++p) quant32(keep(scale * x[p] * gamma[tid + 1024 * p]), y + warp + 32 * p, lane);
}

__launch_bounds__(1024, 1)
__global__ void df_front_kernel(DraftFront a, int early) {
    df_wait(early);
    __shared__ float sums[32];
    __shared__ uint2 raw[512];
    const int tid = threadIdx.x, b = blockIdx.x;
    if (b < a.n_tok) {
        const int32_t tok = ((const volatile int32_t*) a.tok)[b];
        if (tok < 0) return;
        const uint2* row = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(a.table) + (size_t) tok * a.row_bytes);
        if (tid < 512) raw[tid] = row[tid];   // four values a thread: the table is read over PCIe
        __syncthreads();
        const uint16_t* v = reinterpret_cast<const uint16_t*>(raw);
        const float x[2] = {__uint_as_float((uint32_t) v[tid] << 16), __uint_as_float((uint32_t) v[tid + 1024] << 16)};
        norm_quant<2>(x, a.g_emb, static_cast<Q81Block*>(a.xq_e) + (size_t) b * (N / 32), sums, a.n, a.eps);
    } else if (b < 2 * a.n_tok) {
        const int t = b - a.n_tok;
        const float* r = a.R + (size_t) t * HC * N;
        float x[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) x[p] = r[tid + 1024 * p];
        norm_quant<8>(x, a.g_hid, static_cast<Q81Block*>(a.xq_h) + (size_t) t * (HC * N / 32), sums, a.n_hid, a.eps);
    } else {
        for (int c = 0; c < a.n_copy; ++c) {
            const volatile int32_t* s = (const volatile int32_t*) a.copy[c].src;
            int32_t* d = (int32_t*) a.copy[c].dst;
            for (int64_t i = tid; i < a.copy[c].words; i += 1024) d[i] = s[i];
        }
    }
    df_done(early);
}

// ---- Q8_0 products: q8x_exact.cu's rows ----------------------------------------------------------------------------------------------------------
constexpr int kI2fMagic = 0x4B400000;
__device__ __forceinline__ float i2f_small(int p) { return __int_as_float(p) - 12582912.0f; }
__device__ __forceinline__ uint4 pick16(const uint4 a, const uint4 b, const uint32_t mis) {   // bytes mis .. mis + 15 of a, b; mis even, 0..14
    const bool by8 = (mis & 8u) != 0, by4 = (mis & 4u) != 0;
    const uint32_t t0 = by8 ? a.z : a.x, t1 = by8 ? a.w : a.y, t2 = by8 ? b.x : a.z, t3 = by8 ? b.y : a.w, t4 = by8 ? b.z : b.x, t5 = by8 ? b.w : b.y;
    const uint32_t s0 = by4 ? t1 : t0, s1 = by4 ? t2 : t1, s2 = by4 ? t3 : t2, s3 = by4 ? t4 : t3, s4 = by4 ? t5 : t4;
    const uint32_t sh = (mis & 2u) << 3;
    return make_uint4(__funnelshift_r(s0, s1, sh), __funnelshift_r(s1, s2, sh), __funnelshift_r(s2, s3, sh), __funnelshift_r(s3, s4, sh));
}
constexpr uint32_t kRow2048 = 64u * 34u;
struct RawBlock { uint4 v[3]; };
struct WBlock { uint4 lo, hi; float d; };
__device__ __forceinline__ uint32_t lane_first(int lane) { return 34u * ((uint32_t) lane & ~7u) + 32u * ((uint32_t) lane & 7u); }
__device__ __forceinline__ void load_block(RawBlock& r, const uint8_t* row, int s, uint32_t first) {
    const uint4* p = reinterpret_cast<const uint4*>(row + (uint32_t) s * 1088u + first);
    r.v[0] = __ldcs(p); r.v[1] = __ldcs(p + 1); r.v[2] = __ldcs(p + 2);
}
__device__ __forceinline__ WBlock unpack_block(const RawBlock& r, int lane) {
    const uint32_t mis = 2u * ((uint32_t) lane & 7u);
    const uint4 v0 = r.v[0], v1 = r.v[1], v2 = r.v[2];
    WBlock w;
    const uint32_t c = (mis & 8u) ? ((mis & 4u) ? v0.w : v0.z) : ((mis & 4u) ? v0.y : v0.x);
    w.d = __half2float(__ushort_as_half((unsigned short) ((mis & 2u) ? c >> 16 : c & 0xffffu)));
    const uint32_t at = mis + 2u;   // 2..16
    const bool whole = at == 16u;
    const uint4 l = pick16(v0, v1, at & 15u), h = pick16(v1, v2, at & 15u);
    w.lo = make_uint4(whole ? v1.x : l.x, whole ? v1.y : l.y, whole ? v1.z : l.z, whole ? v1.w : l.w);
    w.hi = make_uint4(whole ? v2.x : h.x, whole ? v2.y : h.y, whole ? v2.z : h.z, whole ? v2.w : h.w);
    return w;
}
__device__ __forceinline__ void mac_block(float (&c)[4], const WBlock& w, const uint4 a, const uint4 b, float dx) {
    const float dd = w.d * dx;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    c[0] = fmaf(dd, i2f_small(__dp4a((int) w.lo.y, (int) a.y, __dp4a((int) w.lo.x, (int) a.x, kI2fMagic))), c[0]);
    c[1] = fmaf(dd, i2f_small(__dp4a((int) w.lo.w, (int) a.w, __dp4a((int) w.lo.z, (int) a.z, kI2fMagic))), c[1]);
    c[2] = fmaf(dd, i2f_small(__dp4a((int) w.hi.y, (int) b.y, __dp4a((int) w.hi.x, (int) b.x, kI2fMagic))), c[2]);
    c[3] = fmaf(dd, i2f_small(__dp4a((int) w.hi.w, (int) b.w, __dp4a((int) w.hi.z, (int) b.z, kI2fMagic))), c[3]);
#else
    (void) c; (void) dd; (void) w; (void) a; (void) b;
#endif
}
// block k of an activation row set into shared memory: xq[k / 64][(k / 32) % 2][half][k % 32]
__device__ __forceinline__ void stage_block(const Q81Block* x, uint4 (*q)[2][32], float (*d)[32], int b) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(x);
    const uint32_t ds = p[0], a0 = p[1], a1 = p[2], a2 = p[3], a3 = p[4], b0 = p[5], b1 = p[6], b2 = p[7], b3 = p[8];
    q[b >> 5][0][b & 31] = make_uint4(a0, a1, a2, a3);
    q[b >> 5][1][b & 31] = make_uint4(b0, b1, b2, b3);
    d[b >> 5][b & 31] = __half2float(__ushort_as_half((unsigned short) (ds & 0xffffu)));
}

// One warp, one matrix row, half s of it (32 of its 64 blocks) times the first NC staged activation rows.  The four partial sums of a row wait in shared
// memory between the halves; the order of the additions is q8x_exact.cu's.  So a lane holds the weights of one block and four sums, 64 registers in all.
struct RawRow { RawBlock s[2]; };
__device__ __forceinline__ void load_row(RawRow& r, const uint8_t* row, uint32_t first) { load_block(r.s[0], row, 0, first); load_block(r.s[1], row, 1, first); }
template <int NC, int s>
__device__ __forceinline__ void mac_half(const WBlock& w, const uint4 (*xq)[2][2][32], const float (*xd)[2][32], float4 (*red)[32], int lane) {
#pragma unroll (NC == 2 ? 1 : NC)   // (two rows unrolled: the compiler joins them and spills)
    for (int j = 0; j < NC; ++j) {
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (s > 0) { const float4 r = red[j][lane]; c[0] = r.x; c[1] = r.y; c[2] = r.z; c[3] = r.w; }
        mac_block(c, w, xq[j][s][0][lane], xq[j][s][1][lane], xd[j][s][lane]);
        red[j][lane] = make_float4(c[0], c[1], c[2], c[3]);
        if constexpr (NC > 1) __syncwarp();   // keeps the compiler from fetching the next rows' activations early, which would cost registers
    }
}
// the row in v is multiplied; half by half, as soon as its registers are free, the row at `then` (nullptr: none) takes its place
template <int NC>
__device__ __forceinline__ void mac_row(RawRow& v, const uint8_t* then, const uint4 (*xq)[2][2][32], const float (*xd)[2][32], float4 (*red)[32], int lane, uint32_t first) {
    {
        const WBlock w = unpack_block(v.s[0], lane);
        mac_half<NC, 0>(w, xq, xd, red, lane);
        __syncwarp();
        if (then != nullptr) load_block(v.s[0], then, 0, first);
    }
    {
        const WBlock w = unpack_block(v.s[1], lane);
        mac_half<NC, 1>(w, xq, xd, red, lane);
        __syncwarp();
        if (then != nullptr) load_block(v.s[1], then, 1, first);
    }
}
__device__ __forceinline__ float four_warps(const float4 (*red)[32], int j, int lane) {   // the default's four warps, added in their order
    const float* r = reinterpret_cast<const float*>(red[j]);
    float z = r[lane];
    z += r[32 + lane];
    z += r[64 + lane];
    z += r[96 + lane];
    return z;
}

// Both input projections and their sum.  One warp: row r of w_e times the token's embedding row and row r of w_h times its four stream rows, then
// R[s][r] = h[s] + e.  While a matrix row is multiplied the next one is on its way.
constexpr int kInWarps = 8;
__launch_bounds__(kInWarps * 32, 4)
__global__ void df_in_kernel(const uint8_t* __restrict__ w_e, const uint8_t* __restrict__ w_h, const Q81Block* xe_, const Q81Block* xh_, float* R_, int early) {
    __shared__ uint4 xq[1 + HC][2][2][32];
    __shared__ float xd[1 + HC][2][32];
    __shared__ float4 red[kInWarps][1 + HC][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t first = lane_first(lane);
    int row = (int) blockIdx.x * kInWarps + warp;
    RawRow v;
    if (row < N) load_row(v, w_e + (size_t) row * kRow2048, first);
    df_wait(early);
    {
        const Q81Block* xe = xe_ + (size_t) blockIdx.y * 64;
        const Q81Block* xh = xh_ + (size_t) blockIdx.y * 64 * HC;
        for (int k = tid; k < (1 + HC) * 64; k += kInWarps * 32) {
            const int j = k >> 6, b = k & 63;
            stage_block(j == 0 ? xe + b : xh + (j - 1) * 64 + b, xq[j], xd[j], b);
        }
    }
    __syncthreads();
    while (row < N) {
        const int next = row + (int) gridDim.x * kInWarps;
        mac_row<1>(v, w_h + (size_t) row * kRow2048, xq, xd, red[warp], lane, first);
        mac_row<HC>(v, nullptr, xq + 1, xd + 1, red[warp] + 1, lane, first);
        if (next < N) load_block(v.s[0], w_e + (size_t) next * kRow2048, 0, first);
        __syncwarp();
        float sum[8];
#pragma unroll
        for (int i = 0; i < 1 + HC; ++i) sum[i] = four_warps(red[warp], i, lane);
        __syncwarp();
#pragma unroll
        for (int i = 1 + HC; i < 8; ++i) sum[i] = 0.0f;
        const float out = keep(s26ts::tsum<8>(sum, lane));
        if (next < N) load_block(v.s[1], w_e + (size_t) next * kRow2048, 1, first);
        const float e = __shfl_sync(ALL, out, s26ts::tsum_lane<8>(0));
        const int i = s26ts::tsum_token<8>(lane);
        if (i >= 1 && i <= HC && lane == s26ts::tsum_lane<8>(i)) R_[(size_t) blockIdx.y * HC * N + (size_t) (i - 1) * N + row] = add_plain(out, e);
        row = next;
    }
    df_done(early);
}

// q8x_kernel's products for several matrices: a block belongs to one of them
struct RowsArgs {
    struct Seg { const uint8_t* w; float* y; int n_out, blocks, one; } s[3];
    const Q81Block* x;
    const int32_t* row;
};
constexpr int kRowsPerBlock = 32;
template <int T>
__launch_bounds__(256, 4)
__global__ void df_rows_kernel(RowsArgs a, int early) {
    constexpr int NW = 8, P = s26ts::pow2_ceil(T);
    __shared__ uint4 xq[T][2][2][32];
    __shared__ float xd[T][2][32];
    __shared__ float4 red[NW][T][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint32_t first = lane_first(lane);
    const int b0 = a.s[0].blocks, b1 = b0 + a.s[1].blocks, k = (int) blockIdx.x < b0 ? 0 : (int) blockIdx.x < b1 ? 1 : 2;
    const int blk = (int) blockIdx.x - (k == 0 ? 0 : k == 1 ? b0 : b1);   // (written out: an index that is not constant would put the arguments on the stack)
    const uint8_t* const w = k == 0 ? a.s[0].w : k == 1 ? a.s[1].w : a.s[2].w;
    float* const y = k == 0 ? a.s[0].y : k == 1 ? a.s[1].y : a.s[2].y;
    const int n_out = k == 0 ? a.s[0].n_out : k == 1 ? a.s[1].n_out : a.s[2].n_out, one = k == 0 ? a.s[0].one : k == 1 ? a.s[1].one : a.s[2].one;
    int row = blk * NW + warp;
    RawRow v;
    load_row(v, w + (size_t) row * kRow2048, first);   // (n_out is a multiple of 32: every row exists)
    df_wait(early);
    const int only = one ? *a.row : -1;
    for (int j = tid; j < T * 64; j += NW * 32) stage_block(a.x + j, xq[j >> 6], xd[j >> 6], j & 63);
    __syncthreads();
    while (row < n_out) {
        const int next = row + n_out / kRowsPerBlock * NW;
        mac_row<T>(v, next < n_out ? w + (size_t) next * kRow2048 : nullptr, xq, xd, red[warp], lane, first);
        __syncwarp();
        float sum[P];
#pragma unroll
        for (int i = 0; i < P; ++i) sum[i] = i < T ? four_warps(red[warp], i < T ? i : 0, lane) : 0.0f;
        __syncwarp();
        const float out = s26ts::tsum<P>(sum, lane);
        const int j = s26ts::tsum_token<P>(lane);
        if (j < T && lane == s26ts::tsum_lane<P>(j)) {
            if (only < 0) y[(size_t) j * n_out + row] = out;
            else if (j == only) y[row] = out;
        }
        row = next;
    }
    df_done(early);
}

// ---- K, V and Q behind their product --------------------------------------------------------------------------------------------------------------
// native_rope.cu's norm_rope_kernel<false> for one head; the results go to out[256] in shared or global memory
template <class Put>
__device__ __forceinline__ void norm_rope_head(const float* in_row, const float* gamma, int position, const DraftHeads& a, float* sums, int n_cols, Put put) {
    constexpr int half_rot = 32, n_rot = 64;
    const int tid = threadIdx.x, lane = tid & 31;
    const float x_tid = in_row[tid];
    const float x_hi = tid < half_rot ? in_row[tid + half_rot] : 0.0f;
    float partial = 0.0f;
    partial += x_tid * x_tid;
    partial = wsum(partial);
    if (lane == 0) sums[tid >> 5] = partial;
    __syncthreads();
    partial = lane < 8 ? sums[lane] : 0.0f;
    partial = wsum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + a.eps);
    if (tid >= n_rot) {
        put(tid, (scale * x_tid) * gamma[tid]);
    } else if (tid < half_rot) {
        const int pair = tid;
        const float ka = keep((scale * x_tid) * gamma[pair]);
        const float kb = keep((scale * x_hi) * gamma[pair + half_rot]);
        float c, s;
        const float theta_extrap = mrope_pos(a.mtab, position, pair) * powf(a.theta_scale, float(pair));
        rope_scaled_angle(theta_extrap, a.rope.freq_scale, a.rope.corr_low, a.rope.corr_high, a.rope.ext_factor, a.rope.attn_factor, pair, c, s);
        const float bs = keep(kb * s), bc = keep(kb * c);
        put(pair, fmaf(ka, c, -bs));
        put(pair + half_rot, fmaf(ka, s, bc));
    }
}

__launch_bounds__(256)
__global__ void df_heads_kernel(DraftHeads a, int n_cols, int early) {
    df_wait(early);
    __shared__ float sums[32];
    __shared__ float val[HD];
    __shared__ float top[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int b = blockIdx.x;
    if (b < NH) {   // a query head
        float* out = a.q + (size_t) b * HD;
        norm_rope_head(a.q_full + (size_t) b * 2 * HD, a.g_q, a.pos_q[b], a, sums, n_cols, [&](int i, float v) { out[i] = v; });
        df_done(early);
        return;
    }
    b -= NH;
    if (b < 2 * NKV * a.n_tok) {   // K (is_v = 0) or V of one K/V head of one token, then kv_append_q8_body
        const int t = b / (2 * NKV), h = (b >> 1) % NKV;
        const bool is_v = (b & 1) != 0;
        const float* src = (is_v ? a.v : a.k) + ((size_t) t * NKV + h) * HD;
        float x;
        if (is_v) {
            x = src[tid];
        } else {
            norm_rope_head(src, a.g_k, a.pos_kv[(size_t) t * NH + h], a, sums, n_cols, [&](int i, float v) { val[i] = v; });
            __syncthreads();
            x = val[tid];
        }
        const int g = tid >> 6;
        const float m = wmax(fabsf(x));
        if (lane == 0) top[warp] = m;
        __syncthreads();
        const float amax = fmaxf(top[2 * g], top[2 * g + 1]);
        const uint16_t sbits = f16_from_f32(__fdiv_rn(amax, 127.0f));
        const float sf = f32_from_f16(sbits);
        int q = 0;
        if (sf > 0.0f) {
            const float r = __fdiv_rn(x, sf);   // |r| <= 127 (1 + 2^-10): the addition below rounds to the nearest integer, ties to even
            q = __float_as_int(__fadd_rn(r, 12582912.0f)) - kI2fMagic;
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
        }
        const long long pos = a.step[(size_t) t * kStepCount + kStepPos];
        const long long page = a.table[pos / a.page_size];
        if (page >= 0) {
            const long long row = (page * NKV + h) * a.page_size + (pos % a.page_size);
            (is_v ? a.v_q : a.k_q)[row * HD + tid] = (int8_t) q;
            if ((tid & 63) == 0) (is_v ? a.v_scale : a.k_scale)[row * (HD / 64) + g] = sbits;
        }
        if (a.host.k_q != nullptr) {
            const long long row = ((pos / a.page_size) * NKV + h) * a.page_size + (pos % a.page_size);
            (is_v ? a.host.v_q : a.host.k_q)[row * HD + tid] = (int8_t) q;
            if ((tid & 63) == 0) (is_v ? a.host.v_scale : a.host.k_scale)[row * (HD / 64) + g] = sbits;
        }
        df_done(early);
        return;
    }
    b -= 2 * NKV * a.n_tok;   // 0..3: row *row of the residual and of the injection to row 0
    const int from = *a.row;
    if (from == 0) return;
    const float4* s4 = reinterpret_cast<const float4*>(a.R + (size_t) from * HC * N);
    float4* d4 = reinterpret_cast<float4*>(a.R);
    for (int i = b * 256 + tid; i < HC * N / 4; i += 1024) d4[i] = s4[i];
    if (b == 0 && tid < HC) a.inj[tid] = a.inj[from * HC + tid];
    df_done(early);
}

// ---- the attention's merge, the gate and the quantizer ----------------------------------------------------------------------------------------------
constexpr int CHUNK = 64, G = NH / NKV;
__launch_bounds__(HD)
__global__ void df_merge_gate_q8_kernel(const float* part_acc, const float* part_m, const float* part_l, int n_chunks, const int32_t* step, const float* q_full,
                                        Q81Block* y, int early) {
    df_wait(early);
    constexpr int U = 16;
    const int width = step[kStepWidth];
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    const int h = blockIdx.x, kvh = h / G, hl = h % G, d = threadIdx.x;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float *pm = part_m + base, *pl = part_l + base, *pa = part_acc + base * HD + (size_t) d;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_act; c0 += U) {
        float mm[U];
#pragma unroll
        for (int u = 0; u < U; ++u) mm[u] = c0 + u < n_act ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (c0 + u < n_act) M = fmaxf(M, mm[u]);
    }
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_act; c0 += U) {
        float mm[U], ll[U], aa[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const bool in = c0 + u < n_act;
            mm[u] = in ? pm[(size_t) (c0 + u) * G] : -FLT_MAX;
            ll[u] = in ? pl[(size_t) (c0 + u) * G] : 0.0f;
            aa[u] = in ? pa[(size_t) (c0 + u) * G * HD] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float w = __expf(mm[u] - M);
            const float L_next = fmaf(ll[u], w, L), acc_next = fmaf(aa[u], w, acc);
            const bool live = !(mm[u] == -FLT_MAX);
            L = live ? L_next : L;
            acc = live ? acc_next : acc;
        }
    }
    const float attn = keep(L > 0.0f ? __fdiv_rn(acc, L) : 0.0f);
    const float raw = q_full[(size_t) h * 2 * HD + HD + d];
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    quant32(keep(attn * sigmoid), y + h * (HD / 32) + (d >> 5), d & 31);
    df_done(early);
}

// ---- the router ------------------------------------------------------------------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
template <class U>
__device__ __forceinline__ U* cl_map(U* p, unsigned rank) {
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<U*>(o);
}
#endif
struct RoutePlan {
    int32_t* ids; float* weights; const uint8_t* base; long long blob; unsigned long long* grp_ptr; int32_t *grp_start, *counts, *ent_dst, *ent_tok;
};
// one warp: route_topk_logits<256, 8>, then what group_resident_kernel makes of 8 different experts of one token (every one a group of its own)
__device__ __forceinline__ void topk_and_plan(const float* logits, const RoutePlan& o) {
    constexpr int K = 8, V = 8;
    const int lane = threadIdx.x & 31;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = logits[lane + i * 32];
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float sel_logit = -FLT_MAX, top0_logit = -FLT_MAX;
    int sel_id = 0;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i)
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(ALL, best, mask, 32);
            const int other_id = __shfl_xor_sync(ALL, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
#pragma unroll
        for (int i = 0; i < V; ++i)
            if (lane + i * 32 == expert) values[i] = -INFINITY;
        if (rank == lane) { sel_logit = best; sel_id = expert; }
    }
    const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(ALL, selected_sum, mask, 32);
    selected_sum = max(selected_sum, 6.103515625e-5f);
    if (lane < K) {
        o.ids[lane] = sel_id;
        o.weights[lane] = w_raw / selected_sum;
        o.grp_ptr[lane] = (unsigned long long) (o.base + (size_t) sel_id * (size_t) o.blob);
        o.ent_dst[lane] = lane;
        o.ent_tok[lane] = 0;
    }
    if (lane <= K) o.grp_start[lane] = lane;
    if (lane < 2) o.counts[lane] = K;
}

constexpr int kRouteBlocks = 8;
__launch_bounds__(256)
__global__ void df_route_cluster_kernel(const float* x_, const uint16_t* __restrict__ w, RoutePlan o, int early) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ float4 xs[N / 4];
    __shared__ float logits[256];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rank = (int) cl_rank(), row0 = rank * 32 + warp;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w);
    // bf16_f32_mmvf_kernel<256> gives thread vt = lane + 32 v of a row the pairs vt + 256 q; here one lane does the eight of them
    uint32_t wv[8][4];
    auto load = [&](int k) {
        const uint32_t* r = w2 + (size_t) (row0 + 8 * k) * (N / 2) + lane;
#pragma unroll
        for (int v = 0; v < 8; ++v)
#pragma unroll
            for (int q = 0; q < 4; ++q) wv[v][q] = __ldcs(r + 32 * v + 256 * q);
    };
    load(0);
    cl_arrive();   // every block of the cluster runs before one writes into another's shared memory
    df_wait(early);
    const float4* x4 = reinterpret_cast<const float4*>(x_);
    xs[tid] = x4[tid];
    xs[tid + 256] = x4[tid + 256];
    __syncthreads();
    cl_wait();
    const float2* xp = reinterpret_cast<const float2*>(xs);
    float* const dst = cl_map(&logits[0], 0u);
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        float acc[8];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            float s = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 xi = xp[lane + 32 * v + 256 * q];
                s = __fmaf_rn(__uint_as_float(wv[v][q] << 16), xi.x, s);
                s = __fmaf_rn(__uint_as_float(wv[v][q] & 0xffff0000u), xi.y, s);
            }
            acc[v] = s;
        }
        if (k < 3) load(k + 1);
        // the eight warps' sums, then the butterfly over their partials; value v sits in the lanes whose bits 16, 8, 4 spell it
        float s = s26ts::tsum<8>(acc, lane);
        s += __shfl_xor_sync(ALL, s, 16);
        s += __shfl_xor_sync(ALL, s, 8);
        s += __shfl_xor_sync(ALL, s, 4);
        if (lane == 0) dst[row0 + 8 * k] = s;
    }
    __syncthreads();
    cl_arrive();
    if (rank != 0) return;   // (a block that has arrived may end: only rank 0's shared memory is read from here on)
    cl_wait();
    if (warp == 0) topk_and_plan(logits, o);
    df_done(early);
#else
    (void) x_; (void) w; (void) o; (void) early;
#endif
}
__launch_bounds__(32)
__global__ void df_route_plan_kernel(const float* logits, RoutePlan o, int early) {
    df_wait(early);
    topk_and_plan(logits, o);
    df_done(early);
}

// ---- the shared expert -------------------------------------------------------------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void df_shared_mid_kernel(const float* gate, const float* up, Q81Block* y, const float* x, const uint16_t* __restrict__ w, float* g, int early) {
    const int t = threadIdx.x, b = blockIdx.x;
    if (b < FF / 256) {   // native_swiglu_quantize_q8_1_kernel
        df_wait(early);
        const int i = b * 256 + t;
        const float gi = gate[i];
        const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
        quant32(xi, y + (i >> 5), i & 31);
        df_done(early);
        return;
    }
    // bf16_f32_mmvf_kernel<256>, one row
    __shared__ float partials[32];
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w);
    uint32_t wv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) wv[q] = __ldg(w2 + t + q * 256);
    df_wait(early);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    float acc = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 xi = x2[t + q * 256];
        acc = __fmaf_rn(__uint_as_float(wv[q] << 16), xi.x, acc);
        acc = __fmaf_rn(__uint_as_float(wv[q] & 0xffff0000u), xi.y, acc);
    }
    acc = wsum(acc);
    if (t >= 8 && t < 32) partials[t] = 0.0f;
    if ((t & 31) == 0) partials[t >> 5] = acc;
    __syncthreads();
    if (t < 32) acc = wsum(partials[t]);
    if (t == 0) g[0] = acc;
    df_done(early);
}

// native_small_mmvq_kernel<Q80Block, 8, true> for 512 inputs: its threads 0..63 hold blocks t / 4, eight values each; its warps 2 and 3 hold nothing.
// A lane here is its threads lane and lane + 32.  Four rows a warp, 32 a block.
__launch_bounds__(256)
__global__ void df_shared_down_kernel(const uint8_t* __restrict__ w, const Q81Block* x, const float* g, float* out, int early) {
    constexpr uint32_t kRow = 16u * 34u;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int m = lane & 3, b0 = lane >> 2;
    uint32_t q[4][2][2];
    float d[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint8_t* row = w + (size_t) ((int) blockIdx.x * 32 + warp + 8 * r) * kRow;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint32_t off = 34u * (uint32_t) (b0 + 8 * k), at = off + 2u + 8u * (uint32_t) m;
            d[r][k] = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(row + off))));
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row + (at & ~3u));
            const uint32_t s = (at & 3u) << 3, a0 = __ldg(p), a1 = __ldg(p + 1), a2 = s != 0u ? __ldg(p + 2) : 0u;
            q[r][k][0] = __funnelshift_r(a0, a1, s);
            q[r][k][1] = __funnelshift_r(a1, a2, s);
        }
    }
    df_wait(early);
    const float gt = __fdividef(1.0f, 1.0f + __expf(-g[0]));
    int u[2][2];
    float dx[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const Q81Block* xb = x + b0 + 8 * k;
        const int* p = reinterpret_cast<const int*>(xb->qs) + 2 * m;
        u[k][0] = p[0];
        u[k][1] = p[1];
        dx[k] = __low2float(xb->ds);
    }
    float sum[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        float p[2];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#pragma unroll
        for (int k = 0; k < 2; ++k) p[k] = fmaf(d[r][k] * dx[k], (float) __dp4a((int) q[r][k][1], u[k][1], __dp4a((int) q[r][k][0], u[k][0], 0)), 0.0f);
#else
        (void) d; (void) dx; (void) q; (void) u;
        p[0] = p[1] = 0.0f;
#endif
        sum[r] = p[0] + p[1];
    }
    const float v = s26ts::tsum<4>(sum, lane);
    const int r = s26ts::tsum_token<4>(lane);
    if (lane == s26ts::tsum_lane<4>(r)) out[(int) blockIdx.x * 32 + warp + 8 * r] = keep(v) * gt;
    df_done(early);
}

template <int T>
void go_rows(const RowsArgs& a, int blocks, cudaStream_t s) {
    launch_pdl(df_rows_kernel<T>, dim3((unsigned) blocks), dim3(256), 0, s, a, draft_trigger_early());
}

}  // namespace

int draft_trigger_early() {
    static const int early = [] { const char* v = std::getenv("STRATA_DRAFT_TRIGGER_EARLY"); return v != nullptr && std::atoi(v) != 0 ? 1 : 0; }();
    return early;
}

bool draft_fuse_supported() {
#if defined(__HIPCC__) || !defined(CUDART_VERSION) || CUDART_VERSION < 12040
    return false;
#else
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int c = state[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 9 &&
                        cudaFuncGetAttributes(&fa, df_route_cluster_kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90 && pdl_supported();
        (void) cudaGetLastError();
        c = ok ? 1 : 2;
        state[dev].store(c, std::memory_order_relaxed);
    }
    return c == 1;
#endif
}

void draft_front(const DraftFront& a, void* stream) {
    if (a.n != N || a.n_hid != HC * N || a.n_tok < 1 || a.n_tok > kDraftFuseMaxT || a.n_copy < 0 || a.n_copy > 8) throw std::invalid_argument("draft_front: shape");
    launch_pdl(df_front_kernel, dim3((unsigned) (2 * a.n_tok + (a.n_copy > 0 ? 1 : 0))), dim3(1024), 0, (cudaStream_t) stream, a, draft_trigger_early());
    check("front");
}
void draft_in(const void* w_e, const void* w_h, const void* xq_e, const void* xq_h, float* R, int n_tok, void* stream) {
    launch_pdl(df_in_kernel, dim3(128, (unsigned) n_tok), dim3(kInWarps * 32), 0, (cudaStream_t) stream, static_cast<const uint8_t*>(w_e),
               static_cast<const uint8_t*>(w_h), static_cast<const Q81Block*>(xq_e), static_cast<const Q81Block*>(xq_h), R, draft_trigger_early());
    check("in");
}
void draft_rows(const DraftRows* m, int n_m, const void* xq, const int32_t* row, int n_tok, void* stream) {
    RowsArgs a{};
    int blocks = 0;
    if (n_m < 1 || n_m > 3) throw std::invalid_argument("draft_rows: 1 to 3 matrices");
    for (int i = 0; i < n_m; ++i) {
        if (m[i].n_out < kRowsPerBlock || m[i].n_out % kRowsPerBlock != 0 || (reinterpret_cast<uintptr_t>(m[i].w) & 15u) != 0) throw std::invalid_argument("draft_rows: matrix");
        a.s[i] = {static_cast<const uint8_t*>(m[i].w), m[i].y, m[i].n_out, m[i].n_out / kRowsPerBlock, m[i].one_row && n_tok > 1 ? 1 : 0};
        blocks += a.s[i].blocks;
    }
    a.x = static_cast<const Q81Block*>(xq);
    a.row = row;
    const auto s = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: go_rows<1>(a, blocks, s); break;
        case 2: go_rows<2>(a, blocks, s); break;
        case 3: go_rows<3>(a, blocks, s); break;
        case 4: go_rows<4>(a, blocks, s); break;
        case 5: go_rows<5>(a, blocks, s); break;
        case 6: go_rows<6>(a, blocks, s); break;
        default: throw std::invalid_argument("draft_rows: 1 to 6 activation rows");
    }
    check("rows");
}
bool draft_heads_rope(DraftHeads& a, const RopeScaling& scaling, int n_rot) {
    if (n_rot != 64 || rope_table_for(scaling).cos != nullptr || rope_scaling_invalid(scaling) != nullptr) return false;
    a.theta_scale = powf((float) scaling.freq_base, -2.0f / n_rot);
    a.rope = scaling.kernel_args(n_rot);
    a.mtab = mrope_table();
    return true;
}
void draft_heads(const DraftHeads& a, void* stream) {
    launch_pdl(df_heads_kernel, dim3((unsigned) (NH + 2 * NKV * a.n_tok + (a.n_tok > 1 ? 4 : 0))), dim3(256), 0, (cudaStream_t) stream, a, HD, draft_trigger_early());
    check("heads");
}
void draft_merge_gate_q8(const float* scratch, int64_t cap, const int32_t* step, const float* q_full, void* xq, void* stream) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float* m = scratch + (size_t) n_chunks * NH * HD;
    launch_pdl(df_merge_gate_q8_kernel, dim3(NH), dim3(HD), 0, (cudaStream_t) stream, scratch, m, m + (size_t) n_chunks * NH, n_chunks, step, q_full,
               static_cast<Q81Block*>(xq), draft_trigger_early());
    check("merge");
}
void draft_route(int mode, const float* x, const uint16_t* w, const float* logits, int32_t* ids, float* weights, const uint8_t* base, int64_t blob,
                 unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst, int32_t* ent_tok, void* stream) {
    const RoutePlan o{ids, weights, base, (long long) blob, grp_ptr, grp_start, counts, ent_dst, ent_tok};
    const auto s = (cudaStream_t) stream;
    if (mode == 2) {
        launch_pdl(df_route_plan_kernel, dim3(1), dim3(32), 0, s, logits, o, draft_trigger_early());
    } else {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12030
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = kRouteBlocks;
        at[0].val.clusterDim.y = 1;
        at[0].val.clusterDim.z = 1;
        cfg.numAttrs = 1;
        if (pdl_scope() && pdl_launch_ok((const void*) df_route_cluster_kernel, s)) {
            at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[1].val.programmaticStreamSerializationAllowed = 1;
            cfg.numAttrs = 2;
        }
        cfg.gridDim = dim3(kRouteBlocks);
        cfg.blockDim = dim3(256);
        cfg.stream = s;
        cfg.attrs = at;
        (void) cudaLaunchKernelEx(&cfg, df_route_cluster_kernel, x, w, o, draft_trigger_early());
#endif
    }
    check("route");
}
void draft_shared_mid(const float* gate, const float* up, void* hq, const float* x, const uint16_t* w_gate, float* g, void* stream) {
    launch_pdl(df_shared_mid_kernel, dim3(FF / 256 + 1), dim3(256), 0, (cudaStream_t) stream, gate, up, static_cast<Q81Block*>(hq), x, w_gate, g, draft_trigger_early());
    check("shared gate");
}
void draft_shared_down(const void* w, const void* hq, const float* g, float* out, void* stream) {
    launch_pdl(df_shared_down_kernel, dim3(N / 32), dim3(256), 0, (cudaStream_t) stream, static_cast<const uint8_t*>(w), static_cast<const Q81Block*>(hq), g, out,
               draft_trigger_early());
    check("shared down");
}

}  // namespace strata::kernels
