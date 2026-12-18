// ncx_kernels.cu - NemoChonk-on-.strata kernels that the PR-derived library (ncpr/) does not have:
// codec decode to BF16 (+ inverse FWHT128), embedding gather, and the codec-aware routed expert path.
#include "ncx_kernels.hpp"

#include "ncx_codec.cuh"

#include <cstdio>

namespace ncx {

// ------------------------------------------------------------------------------------------------
// FWHT128 helper: all 128 threads of the block call it on s[0..127]
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void fwht128_smem(float* s, int tid) {
    #pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const float a = s[tid];
        const float b = s[tid ^ len];
        __syncthreads();
        s[tid] = (tid & len) ? (b - a) : (a + b);
    }
    __syncthreads();
    s[tid] *= 0.08838834764831845f;  // 1/sqrt(128)
    __syncthreads();
}

template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// one block (128 threads) per matrix row; W = decode(code) [ -> FWHT128 along the columns ]
template <typename OutT>
__global__ void k_decode_mat(int code, const uint8_t* __restrict__ src, int rows, int cols, int fwht,
                             const uint8_t* __restrict__ e8p, OutT* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    for (int cb = 0; cb < cols; cb += 128) {
        float v = mat_dec(code, src, rows, cols, row, cb + tid, e8p);
        s[tid] = v;
        if (fwht) {
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[(size_t)row * cols + cb + tid] = cvt_out<OutT>(v);
        __syncthreads();
    }
}

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st) {
    k_decode_mat<__nv_bfloat16><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                       float* out, cudaStream_t st) {
    k_decode_mat<float><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}

// ------------------------------------------------------------------------------------------------
__global__ void k_gather_embed(const __nv_bfloat16* __restrict__ table, const int* __restrict__ ids, int T, int H,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const __nv_bfloat16* row = table + (size_t)ids[t] * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) out[(size_t)t * H + h] = row[h];
}
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st) {
    k_gather_embed<<<T, 256, 0, st>>>(table, d_ids, T, H, out);
}

// ------------------------------------------------------------------------------------------------
// Routed experts. z [T,768] bf16 (the latent), ids [T*10], wts [T*10].
// ------------------------------------------------------------------------------------------------
// zp = plain float copy, zh = FWHT128 of z (per 128 block); block per token, 128 threads
__global__ void k_latent_prep(const __nv_bfloat16* __restrict__ z, int L, float* __restrict__ zp, float* __restrict__ zh) {
    __shared__ float s[128];
    const int t = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < L; cb += 128) {
        const float v = __bfloat162float(z[(size_t)t * L + cb + tid]);
        zp[(size_t)t * L + cb + tid] = v;
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        zh[(size_t)t * L + cb + tid] = s[tid];
        __syncthreads();
    }
}

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x), one warp per row; grid (4096/8, P)
__global__ void k_expert_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const float* __restrict__ zp,
                            const float* __restrict__ zh, const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ float xs[COLS];
    const int p = blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    const float* x = (d.flags & 1) ? (zh + (size_t)t * COLS) : (zp + (size_t)t * COLS);
    for (int i = threadIdx.x; i < COLS; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= ROWS) return;
    float acc = 0.f;
    #pragma unroll 4
    for (int c = lane; c < COLS; c += 32) acc = fmaf(mat_dec(d.c1, d.base, ROWS, COLS, r, c, e8p), xs[c], acc);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) h[(size_t)p * ROWS + r] = acc;
}

// a = clamped relu^2 of h, then (when the w2 matrix wants it) FWHT128 over the 4096; block per pair, 128 threads
__global__ void k_expert_act(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const float* __restrict__ h,
                             float clamp_scale, float* __restrict__ a) {
    __shared__ float s[128];
    const int p = blockIdx.x, tid = threadIdx.x;
    const bool fw = (tab[ids[p]].flags & 2) != 0;
    for (int cb = 0; cb < 4096; cb += 128) {
        const float x = h[(size_t)p * 4096 + cb + tid];
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.f ? c : 0.f;
        float v = r * r;
        if (fw) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
            __syncthreads();
        }
        a[(size_t)p * 4096 + cb + tid] = v;
    }
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a[p]); grid (768/8, P)
__global__ void k_expert_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const float* __restrict__ a,
                            const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    extern __shared__ float xs[];  // 4096 floats
    const int p = blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    for (int i = threadIdx.x; i < COLS; i += blockDim.x) xs[i] = a[(size_t)p * COLS + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= ROWS) return;
    const uint8_t* base = d.base + d.w2off;
    float acc = 0.f;
    #pragma unroll 4
    for (int c = lane; c < COLS; c += 32) acc = fmaf(mat_dec(d.c2, base, ROWS, COLS, r, c, e8p), xs[c], acc);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[(size_t)p * ROWS + r] = acc;
}

__global__ void k_expert_combine(const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                 __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) acc = fmaf(y[((size_t)t * K10 + k) * 768 + j], wts[t * K10 + k], acc);
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}

void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st) {
    const int P = T * K10;
    k_latent_prep<<<T, 128, 0, st>>>(z, 768, sc.zp, sc.zh);
    k_expert_w1<<<dim3(4096 / 8, P), 256, 0, st>>>(tab, d_ids, sc.zp, sc.zh, e8p, K10, sc.h);
    k_expert_act<<<P, 128, 0, st>>>(tab, d_ids, sc.h, clamp_scale, sc.a);
    k_expert_w2<<<dim3(768 / 8, P), 256, 4096 * sizeof(float), st>>>(tab, d_ids, sc.a, e8p, sc.y);
    k_expert_combine<<<T, 256, 0, st>>>(sc.y, d_wts, K10, z_out);
}

// Section 5 helper: decode n elements of a [1, n] row into floats (and the fwht'ed x dot) - used by ncx s5check
}  // namespace ncx
