#pragma once
// streams_mixed_sm120.cuh — residual streams whose mixing weights depend on the token: Hy4.1-Flash and DeepSeek-V4.1-Flash, on NVIDIA Blackwell
// (sm_120 / sm_120a). State per token: X[4][K], K = 3072 (Hy4.1) or 5120 (DeepSeek). Public model definitions, own notation:
//
// Hy4.1, in front of every part (a: result of the part before, p: its write weights):
//   X_s += p_s * g_post * a / rms(a)
//   m = fn * X / rms(X)                                  fn: 8 x 12288, F32; X as one vector
//   pre_s = sigmoid(m_s * scale0 + base_s) + 1e-6        write_s = 2 sigmoid(m_{4+s} * scale1 + base_{4+s}) + 1e-6   (p of the next step)
//   x = g * h / rms(h),  h = sum over s of pre_s X_s
// At the end the same with 4 rows and no write weights.
//
// DeepSeek (f: result of the part before; pre, post, comb: from the mixing in front of that part):
//   X_j = post_j f + sum over i of comb_ij X_i
//   x = g * h / rms(h),  h = sum over j of pre_j X_j     the weights are one part old
//   m = fn * X / rms(X)                                  fn: 24 x 20480, F32
//   next pre, post: sigmoids; next comb: softmax of a 4 x 4 matrix and 20 Sinkhorn iterations
// rms(v) = sqrt(mean(v^2) + eps).
//
// N-GRAM LAYERS. In layers 1, 11, 21 and 31 of Hy4.1 and 1 and 14 of DeepSeek the n-gram kernel changes X between the write of the layer before and the read.
// The fused step cannot be used there. Do it in three parts:
//   launch_hy_write(..) or launch_ds_write(..)        only the write
//   the n-gram kernel                                 reads and writes X
//   launch_hy_step(..) with a = nullptr, or launch_ds_step(..) with f = nullptr       only the read; X stays as it is
// DeepSeek's read still needs `weights` (its pre); Hy4.1's does not read `write` then.
//
// Both run in TWO launches. Kernel 1 cuts the columns into slices and writes, for each slice, every sum that the formulas need: products
// with fn, squares, and for Hy4.1 the inner products of the streams among each other and with a, because all factors (1/rms, p, pre) are single
// numbers per token that can be applied to the sums later. Kernel 2 adds the slices, computes the numbers and then works on each column alone:
// new streams, x, quantiser. No launch waits for a number that another block of the same launch computes.
//
// DeepSeek's next weights are not needed for x. By default an extra warp of kernel 2 computes them. With ds.weights_apart = true kernel 2 leaves
// them out and launch_ds_weights() has to run some time before the next step, for example beside the part (it takes one block per token).
//
// HY4.1, LIMIT. |h|^2 comes from inner products in FP32. That is exact enough as long as the weighted streams do not cancel: with |h| at 10%, 3% and 1% of the
// weighted streams through cancellation, the error of x is 1.9e-6, 2.2e-5 and 1.5e-4. In the real model they do not: over 3315 reads (3 positions, M = 1, 4, 8, all
// layers) |h| is never below the largest single pre_s |X_s|. A small |h| that comes from small pre costs nothing.
//
// Every step or write with a result adds it to the streams: running it twice adds it twice. The old and the new weights must be different buffers: a step with
// one buffer for both returns cudaErrorInvalidValue and launches nothing.
//
// PDL. Every kernel waits before it reads anything that changes. Kernel 1 triggers before its wait. That is safe because the only kernel that can start on it is
// kernel 2, which reads nothing but constants before its own wait: nothing may stand between the two launches. Kernel 2 is a checkpoint, unless
// MixConfig::early_trigger is set.
//
// EARLY TRIGGERS, the full rule. A kernel that triggers after its own wait is a checkpoint: when the kernel behind it starts, everything that was launched
// before the checkpoint is complete. Behind a kernel that triggers early nothing newer than the last checkpoint allows is certain. So a kernel may read before
// its own wait only constant data, and those results of the chain that were written in front of the last checkpoint. An early trigger is allowed only
// where every later kernel keeps to this; usually that means: every kernel waits before it reads anything that the chain writes. A chain needs at least one checkpoint per
// layer. Ordinary tests hardly ever see a violation: test with a late producer at the kernel that wrote the data.

#include "dense_sm120.cuh"
#include "glue_sm120.cuh"

namespace strata::cuda::sm120_v3::streams {

constexpr int kMixCols = 128;  // columns per slice
constexpr float kMixEps = 1e-6f;             // added to the weights, and to the Sinkhorn sums
constexpr float kHy41Eps = 1e-5f;            // HyStep::eps, in every norm of the model
constexpr float kDeepSeekEps = 1e-20f;       // DsStep::eps, not 1e-6

// The sum of the four products of two float4, added to s.
__device__ __forceinline__ float dot4(float4 a, float4 b, float s) { return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, s)))); }
__device__ __forceinline__ float inv_rms(float sum, float n, float eps) { return __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(sum, n) + eps)); }
__device__ __forceinline__ float4 axpy4(float a, float4 x, float4 y) { return make_float4(fmaf(a, x.x, y.x), fmaf(a, x.y, y.y), fmaf(a, x.z, y.z), fmaf(a, x.w, y.w)); }

// ============================================================================
// Hy4.1
// ============================================================================
struct HyStep {
    float* X;               // [M][4][K], updated in place
    const float* a;         // [M][K], result of the part before; null: nothing to add
    const float* post_norm; // [K]
    const float* write;     // [M][4], from the step in front of that part
    const float* fn;        // [8][4 K], or [4][4 K] at the end
    const float* base;      // [8] or [4]
    const float* scale;     // [2] or [1]
    const float* norm;      // [K]
    float* sums;            // hy_sum_floats(M, K), 16-byte aligned
    float* next_write;      // [M][4], not the same buffer as write; null at the end
    int M, K;
    float eps;
};
// Sums per slice, over all streams s, with b = post_norm * a: 0-7 fn X, 8-15 fn (write_s b), 16-19 X_0 X_t, 20-22 X_1 X_t (t > 0), 23-24 X_2 X_t (t > 1),
// 25 X_3 X_3, 26-29 X_s b, 30 b b, 31 a a.
constexpr int kHySums = 32;
constexpr std::size_t hy_sum_floats(int M, int K) { return static_cast<std::size_t>(M) * kHySums * static_cast<std::size_t>(K / kMixCols); }

// Grid: x = slices (warps / 4 per block), y = group of T tokens. Warp: one stream of one slice.
// R: rows of fn per block, 8 or 4 (then z = 0, 1 are the two halves). Half the rows need fewer registers.
template <int T, int R>
__device__ __forceinline__ void hy_sums(const HyStep& a) {
    __shared__ float part[4][4][kHySums];  // [slice of the block][stream][value]
    pdl_trigger();
    const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5), s = warp & 3;
    const int slices = a.K / kMixCols, slice = static_cast<int>(blockIdx.x * (blockDim.x >> 7)) + (warp >> 2), rows = a.next_write != nullptr ? 8 : 4;
    const int words = a.K >> 2, w = min(slice, slices - 1) * (kMixCols / 4) + lane;  // a block may have a slice too many: it repeats the last one
    const int half = static_cast<int>(blockIdx.z);
    float4 f[R];
#pragma unroll
    for (int j = 0; j < R; ++j) f[j] = half * R + j < rows ? reinterpret_cast<const float4*>(a.fn)[static_cast<std::size_t>(4 * (half * R + j) + s) * words + w] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 g = reinterpret_cast<const float4*>(a.post_norm)[w];
    pdl_wait();
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const std::size_t m = static_cast<std::size_t>(blockIdx.y) * T + k;
        if (m >= static_cast<std::size_t>(a.M)) break;
        float4 x[4], y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int t = 0; t < 4; ++t) x[t] = reinterpret_cast<const float4*>(a.X)[(4 * m + t) * words + w];
        if (a.a != nullptr) y = reinterpret_cast<const float4*>(a.a)[m * words + w];
        const float4 b = make_float4(g.x * y.x, g.y * y.y, g.z * y.z, g.w * y.w), mine = s == 0 ? x[0] : s == 1 ? x[1] : s == 2 ? x[2] : x[3];
        const float p = a.a != nullptr ? a.write[4 * m + s] : 0.0f;
        float v[kHySums];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float fx = dot4(f[j], mine, 0.0f), fb = p * dot4(f[j], b, 0.0f);
#pragma unroll
            for (int h = 0; h < 8 / R; ++h) {
                v[h * R + j] = h == half ? fx : 0.0f;
                v[8 + h * R + j] = h == half ? fb : 0.0f;
            }
        }
#pragma unroll
        for (int j = 16; j < kHySums; ++j) v[j] = 0.0f;
#pragma unroll
        for (int i = 0, at = 16; i < 4; ++i) {
#pragma unroll
            for (int t = i; t < 4; ++t, ++at) {
                if (s == i) v[at] = dot4(mine, x[t], 0.0f);
            }
        }
        v[26 + s] = dot4(mine, b, 0.0f);
        if (s == 0) {
            v[30] = dot4(b, b, 0.0f);
            v[31] = dot4(y, y, 0.0f);
        }
        dense::reduce_scatter<kHySums, 16>(v, lane);
        int value;
        bool owner;
        dense::result_place(kHySums, 32, lane, value, owner);
        part[warp >> 2][s][value] = v[0];
        __syncthreads();
        const bool own = lane < 16 ? (lane & 7) / R == half : half == 0;  // which half writes this sum
        if (s == 0 && slice < slices && own) a.sums[(m * kHySums + lane) * slices + slice] = (part[warp >> 2][0][lane] + part[warp >> 2][1][lane]) + (part[warp >> 2][2][lane] + part[warp >> 2][3][lane]);
        __syncthreads();
    }
}

template <int T> __global__ void hy_sums_kernel(HyStep a) { hy_sums<T, 8>(a); }
template <int T> __global__ void __maxnreg__(64) hy_sums_lean_kernel(HyStep a) { hy_sums<T, 4>(a); }

// Grid: x = piece of 256 columns, y = token. Two warps work, the third triggers.
// kLate: the streams are loaded after the sums and not at the same time, which takes fewer registers and more time.
template <typename Q, bool kLate>
__device__ __forceinline__ void hy_read(const HyStep& a, const glue::Out<Q>& out, bool early) {
    if (early) pdl_trigger();
    __shared__ float tot[2][kHySums], num[8];
    const int t = static_cast<int>(threadIdx.x), words = a.K >> 2, slices = a.K / kMixCols, w = static_cast<int>(blockIdx.x) * 64 + t;
    const std::size_t m = blockIdx.y;
    const bool works = t < 64, live = works && w < words;
    float4 g = make_float4(0.0f, 0.0f, 0.0f, 0.0f), gp = g;
    if constexpr (!kLate) {  // constant, so before the wait
        g = glue::load4(a.norm, w, live);
        gp = glue::load4(a.post_norm, w, live);
    }
    if (works) pdl_wait();
    else pdl_wait_fence_trigger();
    float4 x[4], b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const auto load_streams = [&] {
#pragma unroll
    for (int s = 0; s < 4; ++s) x[s] = glue::load4(a.X, (4 * m + s) * words + w, live);
    if (a.a != nullptr) {
        const float4 y = glue::load4(a.a, m * words + w, live);
        b = make_float4(gp.x * y.x, gp.y * y.y, gp.z * y.z, gp.w * y.w);
    }
    };
    if constexpr (!kLate) load_streams();
    float p[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) p[s] = a.a != nullptr ? a.write[4 * m + s] : 0.0f;
    if (works) {
        const float4* q = reinterpret_cast<const float4*>(a.sums + (m * kHySums + (t & 31)) * slices);
        float s = 0.0f;
        for (int i = t >> 5; i < slices / 4; i += 2) {
            const float4 v = q[i];
            s += (v.x + v.y) + (v.z + v.w);
        }
        tot[t >> 5][t & 31] = s;
    }
    __syncthreads();
    const auto sum = [&](int v) { return tot[0][v] + tot[1][v]; };
    const auto gram = [&](int i, int j) {  // X_i X_j
        const int lo = min(i, j), hi = max(i, j);
        return sum(16 + lo * (9 - lo) / 2 + hi - lo);
    };
    const float n = static_cast<float>(a.K), rho = a.a != nullptr ? inv_rms(sum(31), n, a.eps) : 0.0f, bb = sum(30);
    float c[4];  // what b is multiplied with in stream s
#pragma unroll
    for (int s = 0; s < 4; ++s) c[s] = rho * p[s];
    if (t < 8) {
        const float d = fmaf(rho, sum(8 + t), sum(t));
        float all = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) all += fmaf(c[s] * c[s], bb, fmaf(2.0f * c[s], sum(26 + s), gram(s, s)));
        if (t < 4 || a.next_write != nullptr) {
            const float v = glue::sigmoid(fmaf(d * inv_rms(all, 4.0f * n, a.eps), a.scale[t >> 2], a.base[t]));
            num[t] = (t < 4 ? v : 2.0f * v) + kMixEps;
        }
    }
    __syncthreads();
    if (blockIdx.x == 0 && t >= 4 && t < 8 && a.next_write != nullptr) a.next_write[4 * m + t - 4] = num[t];
    // |h|^2 from the inner products: h = sum of pre_s X_s + cb * b with the old X.
    float cb = 0.0f, hh = 0.0f, hb = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float r = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) r = fmaf(num[u], gram(u, s), r);
        hh = fmaf(num[s], r, hh);
        hb = fmaf(num[s], sum(26 + s), hb);
        cb = fmaf(num[s], c[s], cb);
    }
    const float r = inv_rms(fmaxf(fmaf(cb * cb, bb, fmaf(2.0f * cb, hb, hh)), 0.0f), n, a.eps);
    if constexpr (kLate) {
        g = glue::load4(a.norm, w, live);
        gp = glue::load4(a.post_norm, w, live);
        load_streams();
    }
    float4 h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        if (a.a != nullptr) {
            x[s] = axpy4(c[s], b, x[s]);
            if (live) reinterpret_cast<float4*>(a.X)[(4 * m + s) * words + w] = x[s];
        }
        h = axpy4(num[s], x[s], h);
    }
    if (works) glue::emit4<Q>(out, m * words + w, glue::scale4(h, r, g), live);
}

template <typename Q> __global__ void hy_read_kernel(HyStep a, glue::Out<Q> out, bool early) { hy_read<Q, false>(a, out, early); }
template <typename Q> __global__ void __maxnreg__(64) hy_read_lean_kernel(HyStep a, glue::Out<Q> out, bool early) { hy_read<Q, true>(a, out, early); }

// Only the write: X_s += write_s * post_norm * a / rms(a). One block per token; the last warp has no loads under way and triggers.
template <bool kEarly>
__global__ void hy_write_kernel(float* X, const float* a, const float* post_norm, const float* write, int K, float eps) {
    __shared__ float chunk[32];
    const int t = static_cast<int>(threadIdx.x), lane = t & 31, words = K >> 2, chunks = (words + 31) >> 5;
    const std::size_t m = blockIdx.x;
    const bool live = t < words;
    if constexpr (kEarly) pdl_trigger();
    if (t >= static_cast<int>(blockDim.x) - 32) {
        if constexpr (kEarly) pdl_wait();
        else pdl_wait_fence_trigger();
        __syncthreads();
        return;
    }
    const float4 g = glue::load4(post_norm, t, live);
    pdl_wait();
    const float4 y = glue::load4(a, m * words + t, live), p = reinterpret_cast<const float4*>(write)[m];
    float4 x[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) x[s] = glue::load4(X, (4 * m + s) * words + t, live);
    float s = dot4(y, y, 0.0f);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    if (lane == 0) chunk[t >> 5] = s;
    __syncthreads();
    s = lane < chunks ? chunk[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    const float rho = inv_rms(s, static_cast<float>(K), eps);
    const float4 b = make_float4(g.x * y.x, g.y * y.y, g.z * y.z, g.w * y.w);
    if (!live) return;
#pragma unroll
    for (int i = 0; i < 4; ++i) reinterpret_cast<float4*>(X)[(4 * m + i) * words + t] = axpy4(rho * (i == 0 ? p.x : i == 1 ? p.y : i == 2 ? p.z : p.w), b, x[i]);
}

// ============================================================================
// DeepSeek
// ============================================================================
// Weights of one mixing, per token: [0..3] pre, [4..7] post, [8..23] comb, comb[8 + 4 i + j]. Before the first step: pre = 1, 0, 0, 0; the rest is not
// read as long as f is null.
constexpr int kDsRows = 24, kDsRowGroup = 8, kDsSums = 16;

struct DsStep {
    float* X;              // [M][4][K], updated in place
    const float* f;        // [M][K], result of the part before; null: X stays as it is
    const float* weights;  // [M][24], from the step before
    const float* fn;       // [24][4 K]; null at the end
    const float* base;     // [24]
    const float* scale;    // [3]
    const float* norm;     // [K]
    float* sums;           // ds_sum_floats(M, K), 16-byte aligned
    float* next_weights;   // [M][24], not the same buffer as weights
    int M, K;
    float eps;
    bool weights_apart;
};
// Per group of rows, stream and slice: 0-7 products, 8 |X_s|^2, 9 |h|^2 (stream 0).
constexpr std::size_t ds_sum_floats(int M, int K) { return static_cast<std::size_t>(M) * 3 * kDsSums * 4 * static_cast<std::size_t>(K / kMixCols); }

// Weights of the old streams and of f in the new stream j, and in h.
struct DsMix { float comb[4][4], post[4], hx[4], hf; };
__device__ __forceinline__ DsMix ds_mix(const DsStep& a, std::size_t m) {
    DsMix c;
    const float4* p = reinterpret_cast<const float4*>(a.weights) + 6 * m;
    const float4 pre = p[0];
    const bool add = a.f != nullptr;
    const float4 post = add ? p[1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    c.post[0] = post.x; c.post[1] = post.y; c.post[2] = post.z; c.post[3] = post.w;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 r = add ? p[2 + i] : make_float4(i == 0, i == 1, i == 2, i == 3);
        c.comb[i][0] = r.x; c.comb[i][1] = r.y; c.comb[i][2] = r.z; c.comb[i][3] = r.w;
        c.hx[i] = dot4(r, pre, 0.0f);
    }
    c.hf = dot4(post, pre, 0.0f);
    return c;
}

// Grid: x = slices (warps / 4 per block), y = group of R rows of fn (8 or 4), z = group of T tokens. Warp: one stream of one slice.
template <int T, int R>
__device__ __forceinline__ void ds_sums(const DsStep& a) {
    pdl_trigger();
    const int lane = static_cast<int>(threadIdx.x & 31), warp = static_cast<int>(threadIdx.x >> 5), s = warp & 3;
    const int slices = a.K / kMixCols, slice = static_cast<int>(blockIdx.x * (blockDim.x >> 7)) + (warp >> 2), group = static_cast<int>(blockIdx.y) / (kDsRowGroup / R), half = static_cast<int>(blockIdx.y) % (kDsRowGroup / R);
    if (slice >= slices) {
        pdl_wait();
        return;
    }
    const int words = a.K >> 2, w = slice * (kMixCols / 4) + lane;
    float4 f[R];
#pragma unroll
    for (int j = 0; j < R; ++j) {
        f[j] = a.fn != nullptr ? reinterpret_cast<const float4*>(a.fn)[static_cast<std::size_t>(4 * (group * kDsRowGroup + half * R + j) + s) * words + w] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    pdl_wait();
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const std::size_t m = static_cast<std::size_t>(blockIdx.z) * T + k;
        if (m >= static_cast<std::size_t>(a.M)) break;
        const DsMix c = ds_mix(a, m);
        float4 n = make_float4(0.0f, 0.0f, 0.0f, 0.0f), h = n;
        if (a.f != nullptr) {
            const float4 y = reinterpret_cast<const float4*>(a.f)[m * words + w];
            n = axpy4(c.post[s], y, n);
            h = axpy4(c.hf, y, h);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 x = reinterpret_cast<const float4*>(a.X)[(4 * m + i) * words + w];
            n = axpy4(c.comb[i][s], x, n);
            h = axpy4(c.hx[i], x, h);
        }
        float v[kDsSums];
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const float fx = dot4(f[j], n, 0.0f);
#pragma unroll
            for (int k8 = 0; k8 < kDsRowGroup / R; ++k8) v[k8 * R + j] = k8 == half ? fx : 0.0f;
        }
        v[8] = dot4(n, n, 0.0f);
        v[9] = dot4(h, h, 0.0f);
#pragma unroll
        for (int j = 10; j < kDsSums; ++j) v[j] = 0.0f;
        dense::reduce_scatter<kDsSums, 16>(v, lane);
        int value;
        bool owner;
        dense::result_place(kDsSums, 32, lane, value, owner);
        const bool mine = value < kDsRowGroup ? value / R == half : half == 0;  // which half writes this sum
        if (owner && mine) a.sums[(((m * 3 + group) * kDsSums + value) * 4 + s) * slices + slice] = v[0];
    }
}

template <int T> __global__ void ds_sums_kernel(DsStep a) { ds_sums<T, 8>(a); }
template <int T> __global__ void __maxnreg__(64) ds_sums_lean_kernel(DsStep a) { ds_sums<T, 4>(a); }

// Only the write: X_j = post_j f + sum over i of comb_ij X_i. Grid: x = piece of the row, y = token.
template <bool kEarly>
__global__ void ds_write_kernel(DsStep a) {
    glue::enter<kEarly>();
    const int words = a.K >> 2, w = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::size_t m = blockIdx.y;
    if (w >= words) return;
    const DsMix c = ds_mix(a, m);
    const float4 y = reinterpret_cast<const float4*>(a.f)[m * words + w];
    float4 x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = reinterpret_cast<const float4*>(a.X)[(4 * m + i) * words + w];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float4 n = axpy4(c.post[j], y, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
#pragma unroll
        for (int i = 0; i < 4; ++i) n = axpy4(c.comb[i][j], x[i], n);
        reinterpret_cast<float4*>(a.X)[(4 * m + j) * words + w] = n;
    }
}

// 1 / x for normal positive x: approximation and one Newton step, error below one unit in the last place or so.
__device__ __forceinline__ float quick_inverse(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return fmaf(r, fmaf(-x, r, 1.0f), r);
}

// The Sinkhorn iterations. A_ij = u_i K_ij v_j all the time, with K the softmax + 1e-6. Dividing column j by (its sum + e) means
// 1 / v_j <- sum over i of K_ij u_i + e * (1 / v_j), and the same for the rows, so that only four numbers change per half step.
__device__ __forceinline__ void sinkhorn(float (&k)[4][4], int iterations) {
    float u[4] = {1.0f, 1.0f, 1.0f, 1.0f}, v[4], iu[4] = {1.0f, 1.0f, 1.0f, 1.0f}, iv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll 1
    for (int it = 0; it < iterations; ++it) {
        if (it > 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) iu[i] = fmaf(k[i][3], v[3], fmaf(k[i][2], v[2], fmaf(k[i][1], v[1], fmaf(k[i][0], v[0], kMixEps * iu[i]))));
#pragma unroll
            for (int i = 0; i < 4; ++i) u[i] = quick_inverse(iu[i]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) iv[j] = fmaf(k[3][j], u[3], fmaf(k[2][j], u[2], fmaf(k[1][j], u[1], fmaf(k[0][j], u[0], kMixEps * iv[j]))));
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = quick_inverse(iv[j]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) k[i][j] = k[i][j] * u[i] * v[j];
    }
}

// The 25 numbers that the next weights need are sums over 4 streams and all slices: 1000 float4 for K = 5120. One warp would wait for many rounds of
// loads, so 100 threads (4 parts per number) fetch them. Thread t < 100: number t / 4, part t % 4.
constexpr int kDsParts = 4, kDsNumbers = kDsRows + 1;
__device__ __forceinline__ void ds_fetch_sums(const DsStep& a, std::size_t m, float (*part)[kDsNumbers]) {
    const int t = static_cast<int>(threadIdx.x), slices = a.K / kMixCols, number = t / kDsParts, p = t % kDsParts;
    if (number >= kDsNumbers) return;
    const int group = number < kDsRows ? number >> 3 : 0, value = number < kDsRows ? number & 7 : 8;
    const float4* q = reinterpret_cast<const float4*>(a.sums + ((m * 3 + group) * kDsSums + value) * 4 * slices);
    float s = 0.0f;
    for (int i = p; i < slices; i += kDsParts) {
        const float4 v = q[i];
        s += (v.x + v.y) + (v.z + v.w);
    }
    part[p][number] = s;
}
// One warp: next pre, post and comb of token m. Lane j < 24 owns row j of fn.
__device__ __forceinline__ void ds_next_weights(const DsStep& a, std::size_t m, const float (*part)[kDsNumbers]) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    float d = 0.0f;
    if (lane < kDsNumbers) {
#pragma unroll
        for (int p = 0; p < kDsParts; ++p) d += part[p][lane];
    }
    d *= inv_rms(__shfl_sync(0xFFFFFFFFu, d, kDsRows), 4.0f * static_cast<float>(a.K), a.eps);
    if (lane < kDsRows) d = fmaf(d, a.scale[lane < 8 ? lane >> 2 : 2], a.base[lane]);
    if (lane < 8) a.next_weights[kDsRows * m + lane] = lane < 4 ? glue::sigmoid(d) + kMixEps : 2.0f * glue::sigmoid(d);
    float k[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) k[i][j] = __shfl_sync(0xFFFFFFFFu, d, 8 + 4 * i + j);
        const float top = fmaxf(fmaxf(k[i][0], k[i][1]), fmaxf(k[i][2], k[i][3]));
#pragma unroll
        for (int j = 0; j < 4; ++j) k[i][j] = expf(k[i][j] - top);
        const float sum = __fdiv_rn(1.0f, (k[i][0] + k[i][1]) + (k[i][2] + k[i][3]));
#pragma unroll
        for (int j = 0; j < 4; ++j) k[i][j] = fmaf(k[i][j], sum, kMixEps);
    }
    sinkhorn(k, 20);
    if (lane >= 8 && lane < 12) {
        const int i = lane - 8;
        const float* r = i == 0 ? k[0] : i == 1 ? k[1] : i == 2 ? k[2] : k[3];
        reinterpret_cast<float4*>(a.next_weights)[6 * m + 2 + i] = make_float4(r[0], r[1], r[2], r[3]);
    }
}

// Grid: x = piece of 512 columns, y = token. Four warps work, the fifth triggers and, in block x = 0, computes the next weights.
template <typename Q>
__device__ __forceinline__ void ds_read(const DsStep& a, const glue::Out<Q>& out, bool early) {
    if (early) pdl_trigger();
    const int t = static_cast<int>(threadIdx.x), words = a.K >> 2, slices = a.K / kMixCols, w = static_cast<int>(blockIdx.x) * 128 + t, lane = t & 31;
    const std::size_t m = blockIdx.y;
    __shared__ float part[kDsParts][kDsNumbers];
    const bool weights = blockIdx.x == 0 && a.fn != nullptr && !a.weights_apart;
    if (t >= 128) {
        pdl_wait_fence_trigger();
        __syncthreads();
        if (weights) ds_next_weights(a, m, part);
        return;
    }
    const bool live = w < words;
    const float4 g = glue::load4(a.norm, w, live);  // constant, so before the wait
    pdl_wait();
    if (weights) ds_fetch_sums(a, m, part);
    __syncthreads();
    const DsMix c = ds_mix(a, m);
    float4 x[4], y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = glue::load4(a.X, (4 * m + i) * words + w, live);
    if (a.f != nullptr) y = glue::load4(a.f, m * words + w, live);
    float s = 0.0f;
    if (lane < slices / 4) {
        const float4 q = reinterpret_cast<const float4*>(a.sums + (m * 3 * kDsSums + 9) * 4 * slices)[lane];
        s = (q.x + q.y) + (q.z + q.w);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
    const float r = inv_rms(s, static_cast<float>(a.K), a.eps);
    float4 h = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    h = axpy4(c.hf, y, h);
#pragma unroll
    for (int i = 0; i < 4; ++i) h = axpy4(c.hx[i], x[i], h);
    if (a.f != nullptr && live) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 n = axpy4(c.post[j], y, make_float4(0.0f, 0.0f, 0.0f, 0.0f));
#pragma unroll
            for (int i = 0; i < 4; ++i) n = axpy4(c.comb[i][j], x[i], n);
            reinterpret_cast<float4*>(a.X)[(4 * m + j) * words + w] = n;
        }
    }
    glue::emit4<Q>(out, m * words + w, glue::scale4(h, r, g), live);
}

template <typename Q> __global__ void ds_read_kernel(DsStep a, glue::Out<Q> out, bool early) { ds_read<Q>(a, out, early); }
template <typename Q> __global__ void __maxnreg__(64) ds_read_lean_kernel(DsStep a, glue::Out<Q> out, bool early) { ds_read<Q>(a, out, early); }

template <bool kEarly>
__global__ void ds_weights_kernel(DsStep a) {
    __shared__ float part[kDsParts][kDsNumbers];
    glue::enter<kEarly>();
    ds_fetch_sums(a, blockIdx.x, part);
    __syncthreads();
    if (threadIdx.x < 32) ds_next_weights(a, blockIdx.x, part);
}

// ============================================================================
// Launchers
// ============================================================================
struct MixConfig {
    int slices = 1;       // slices of 128 columns per block of kernel 1: 1, 2 or 4
    int tokens = 1;       // tokens per block of kernel 1, one after the other with the matrix in registers: 1, 2, 4 or 16
    bool link = true;     // false: no PDL between the two kernels
    bool early_trigger = false;  // kernel 2 triggers before its wait too and is no checkpoint any more, see the rule at the top
    bool lean = false;    // at most 64 registers per thread in both kernels, same bits, 4 to 36% slower on both cards; for Hy4.1 only with tokens = 1
};

// nullptr: there is no such build. With several tokens per block Hy4.1's kernel 1 does not fit into 64 registers.
inline void (*hy_sums_instance(int tokens, bool lean))(HyStep) {
    if (lean) return tokens == 1 ? hy_sums_lean_kernel<1> : nullptr;
    return tokens == 1 ? hy_sums_kernel<1> : tokens == 2 ? hy_sums_kernel<2> : tokens == 4 ? hy_sums_kernel<4> : hy_sums_kernel<16>;
}
inline auto ds_sums_instance(int tokens, bool lean) {
    return lean ? (tokens == 1 ? ds_sums_lean_kernel<1> : tokens == 2 ? ds_sums_lean_kernel<2> : tokens == 4 ? ds_sums_lean_kernel<4> : ds_sums_lean_kernel<16>)
                : (tokens == 1 ? ds_sums_kernel<1> : tokens == 2 ? ds_sums_kernel<2> : tokens == 4 ? ds_sums_kernel<4> : ds_sums_kernel<16>);
}

// Defaults, measured on an RTX 5090 (170 SMs) and an RTX 5070 (46 SMs) with M = 1, 4 and 8. Prompt blocks keep the matrix in registers for 16 tokens.
inline MixConfig default_config_hy(const Card& card, int M) {
    MixConfig c;
    if (M >= 32) c.tokens = 16;
    else if (M == 8 && card.sm_count < 140) c.tokens = 2;
    return c;
}
inline MixConfig default_config_ds(const Card& card, int M) {
    MixConfig c;
    const bool big = card.sm_count >= 140;
    if (M >= 32) c.tokens = 16;
    else if (M == 8 || (M == 4 && !big)) c.tokens = 2;
    if (big && (M == 4 || M == 8)) c.slices = 4;
    return c;
}
// MixConfig::early_trigger: no. Between single products it gained or lost, and Hy4.1's complete decoder lost with it.
inline bool hy_early_pays(const Card&) { return false; }
inline bool ds_early_pays(const Card&, int) { return false; }

template <typename Q>
inline cudaError_t launch_hy_step(const HyStep& a, const glue::Out<Q>& out, const MixConfig& c, cudaStream_t s, bool pdl_front) {
    const int slices = a.K / kMixCols, T = c.tokens;
    if (a.M < 1 || a.K % 512 != 0 || a.K > 8192 || (a.a != nullptr && (a.write == nullptr || a.write == a.next_write)) || a.post_norm == nullptr) return cudaErrorInvalidValue;
    if ((c.slices != 1 && c.slices != 2 && c.slices != 4) || (T != 1 && T != 2 && T != 4 && T != 16)) return cudaErrorInvalidConfiguration;
    if (hy_sums_instance(T, c.lean) == nullptr) return cudaErrorInvalidConfiguration;
    const cudaError_t e = launch(hy_sums_instance(T, c.lean), dim3(static_cast<unsigned>((slices + c.slices - 1) / c.slices), static_cast<unsigned>((a.M + T - 1) / T), c.lean ? 2 : 1),
                                 dim3(static_cast<unsigned>(128 * c.slices)), 0, s, pdl_front, a);
    if (e != cudaSuccess) return e;
    return launch(c.lean ? hy_read_lean_kernel<Q> : hy_read_kernel<Q>, dim3(static_cast<unsigned>(a.K / 256), static_cast<unsigned>(a.M)), dim3(96), 0, s, c.link, a, out, c.early_trigger);
}

template <typename Q>
inline cudaError_t launch_ds_step(const DsStep& a, const glue::Out<Q>& out, const MixConfig& c, cudaStream_t s, bool pdl_front) {
    const int slices = a.K / kMixCols, T = c.tokens;
    if (a.M < 1 || a.K % 1024 != 0 || a.K > 16384 || (a.fn != nullptr && (a.next_weights == nullptr || a.next_weights == a.weights))) return cudaErrorInvalidValue;
    if ((c.slices != 1 && c.slices != 2 && c.slices != 4) || (T != 1 && T != 2 && T != 4 && T != 16)) return cudaErrorInvalidConfiguration;
    const cudaError_t e = launch(ds_sums_instance(T, c.lean), dim3(static_cast<unsigned>((slices + c.slices - 1) / c.slices), a.fn != nullptr ? (c.lean ? 6 : 3) : 1, static_cast<unsigned>((a.M + T - 1) / T)),
                                 dim3(static_cast<unsigned>(128 * c.slices)), 0, s, pdl_front, a);
    if (e != cudaSuccess) return e;
    return launch(c.lean ? ds_read_lean_kernel<Q> : ds_read_kernel<Q>, dim3(static_cast<unsigned>(a.K / 512), static_cast<unsigned>(a.M)), dim3(160), 0, s, c.link, a, out, c.early_trigger);
}
// The next weights alone, from the sums of the step (weights_apart = true).
inline cudaError_t launch_ds_weights(const DsStep& a, cudaStream_t s, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait) {
    if (a.M < 1 || a.fn == nullptr || a.next_weights == nullptr) return cudaErrorInvalidValue;
    return launch(trigger == glue::Trigger::kEarly ? ds_weights_kernel<true> : ds_weights_kernel<false>, dim3(static_cast<unsigned>(a.M)), dim3(128), 0, s, pdl, a);
}

// The write alone, for the layers with an n-gram kernel between write and read. K up to 3968.
inline cudaError_t launch_hy_write(float* X, const float* a, const float* post_norm, const float* write, int M, int K, float eps, cudaStream_t s, bool pdl,
                                   glue::Trigger trigger = glue::Trigger::kAfterWait) {
    const auto bad = [](const void* p) { return p == nullptr || (reinterpret_cast<std::uintptr_t>(p) & 15u) != 0; };
    if (M < 1 || !glue::row_ok(K) || K > 3968 || bad(X) || bad(a) || bad(post_norm) || bad(write)) return cudaErrorInvalidValue;
    return launch(trigger == glue::Trigger::kEarly ? hy_write_kernel<true> : hy_write_kernel<false>, dim3(static_cast<unsigned>(M)), dim3(static_cast<unsigned>((K / 4 + 31) / 32 * 32 + 32)), 0, s, pdl, X, a,
                  post_norm, write, K, eps);
}
// Reads X, f and weights of `a`, writes X; the other members are not used.
inline cudaError_t launch_ds_write(const DsStep& a, cudaStream_t s, bool pdl, glue::Trigger trigger = glue::Trigger::kAfterWait) {
    if (a.M < 1 || !glue::row_ok(a.K) || a.X == nullptr || a.f == nullptr || a.weights == nullptr) return cudaErrorInvalidValue;
    return launch(trigger == glue::Trigger::kEarly ? ds_write_kernel<true> : ds_write_kernel<false>, dim3(glue::pieces(a.K / 4, 128), static_cast<unsigned>(a.M)), dim3(128), 0, s, pdl, a);
}
}  // namespace strata::cuda::sm120_v3::streams
