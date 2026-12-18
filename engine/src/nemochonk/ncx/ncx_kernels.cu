// ncx_kernels.cu - NemoChonk-on-.strata kernels that the PR-derived library (ncpr/) does not have:
// codec decode to BF16 (+ inverse FWHT128), embedding gather, and the codec-aware routed expert path.
#include "ncx_kernels.hpp"

#include "ncx_codec.cuh"

#include <cstdio>
#include <cstdlib>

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
__global__ void k_expert_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                            const float* __restrict__ zp, const float* __restrict__ zh, const uint8_t* __restrict__ e8p, int K10,
                            float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ __align__(16) float xs[COLS];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    const float* x = (d.flags & 1) ? (zh + (size_t)t * COLS) : (zp + (size_t)t * COLS);
    for (int i = threadIdx.x; i < COLS; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= ROWS) return;
    float acc = 0.f;
    #pragma unroll
    for (int sbi = 0; sbi < COLS / 256; ++sbi) acc += lane_dot_sb(d.c1, d.base, ROWS, COLS, r, sbi, xs + sbi * 256, lane, e8p);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) h[(size_t)p * ROWS + r] = acc;
}

// a = clamped relu^2 of h, then (when the w2 matrix wants it) FWHT128 over the 4096; block per pair, 128 threads
__global__ void k_expert_act(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const float* __restrict__ h, float clamp_scale, float* __restrict__ a) {
    __shared__ float s[128];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int tid = threadIdx.x;

    const bool fw = (tab[ids[p]].flags & 2) != 0;
    {
        const int cb = blockIdx.x * 128;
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
__global__ void k_expert_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                            const float* __restrict__ a, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    extern __shared__ __align__(16) float xs[];  // 4096 floats
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    for (int i = threadIdx.x; i < COLS; i += blockDim.x) xs[i] = a[(size_t)p * COLS + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* base = d.base + d.w2off;
    const int r0 = blockIdx.x * 8;
    __shared__ float part[8][8];
    // warp w owns superblocks w and w+8 of the 16 of a row, for all 8 rows of the block (16 independent load chains)
    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j] = lane_dot_sb(d.c2, base, ROWS, COLS, r0 + j, warp, xs + warp * 256, lane, e8p) +
                 lane_dot_sb(d.c2, base, ROWS, COLS, r0 + j, warp + 8, xs + (warp + 8) * 256, lane, e8p);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = acc[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) part[warp][j] = v;
    }
    __syncthreads();
    if (threadIdx.x < 8) {
        float s = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
        y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
    }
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

void (*g_probe)(const char*) = nullptr;
void launch_expert_prep(const __nv_bfloat16* z, int T, ExpertScratch& sc, cudaStream_t st) {
    k_latent_prep<<<T, 128, 0, st>>>(z, 768, sc.zp, sc.zh);
}
// run the pairs in d_pairs[0..np) (or all T*K10 pairs when d_pairs == nullptr); tab is indexed by expert id
void launch_expert_pairs(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                         const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st) {
    if (np <= 0) return;
    if (g_probe) g_probe("x_prep");
    k_expert_w1<<<dim3(4096 / 8, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.zp, sc.zh, e8p, K10, sc.h);
    if (g_probe) g_probe("x_w1");
    k_expert_act<<<dim3(32, np), 128, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.a);
    if (g_probe) g_probe("x_act");
    k_expert_w2<<<dim3(768 / 8, np), 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.a, e8p, sc.y);
    if (g_probe) g_probe("x_w2");
}
void launch_expert_combine(const float* y, const float* wts, int T, int K10, __nv_bfloat16* z_out, cudaStream_t st) {
    k_expert_combine<<<T, 256, 0, st>>>(y, wts, K10, z_out);
    if (g_probe) g_probe("x_combine");
}
void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st) {
    launch_expert_prep(z, T, sc, st);
    launch_expert_pairs(tab, d_ids, nullptr, T * K10, K10, clamp_scale, e8p, sc, st);
    launch_expert_combine(sc.y, d_wts, T, K10, z_out, st);
}

// ------------------------------------------------------------------------------------------------
// Compressed trunk: S8_K tensors are re-laid out on the GPU as int8 q[N][K] + float eff[N][K/64] and applied with
// an int8 GEMV (M <= 8 tokens) or dequantised to BF16 scratch for cuBLAS (M > 8). The tensor is stored FWHT-rotated:
// W x = W' (H x), so the activation gets the 128-block Walsh-Hadamard transform first.
// ------------------------------------------------------------------------------------------------
__global__ void k_relayout_s8(const uint8_t* __restrict__ raw, int8_t* __restrict__ q, float* __restrict__ sc) {
    const size_t sb = blockIdx.x;
    const int t = threadIdx.x;  // 256
    const uint8_t* p = raw + sb * 262;
    q[sb * 256 + t] = (int8_t)p[6 + t];
    if (t < 4) {
        const float D = ld_half_le(p);
        sc[sb * 4 + t] = D * ((float)p[2 + t] * (1.0f / 255.0f));
    }
}
void launch_relayout_s8(const uint8_t* raw, size_t nsb, int8_t* q, float* sc, cudaStream_t st) {
    k_relayout_s8<<<(unsigned)nsb, 256, 0, st>>>(raw, q, sc);
}

// x bf16 [M,K] -> xh float [M,K] (FWHT128 per block when fwht)
__global__ void k_xprep(const __nv_bfloat16* __restrict__ x, int K, int fwht, float* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = __bfloat162float(x[(size_t)m * K + cb + tid]);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = v;
}
void launch_xprep(const __nv_bfloat16* x, int M, int K, bool fwht, float* xh, cudaStream_t st) {
    k_xprep<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, xh);
}

template <int MT, int KT, typename OutT>
__global__ void k_gemv_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, const float* __restrict__ xh, int M, int N,
                          int K_unused, OutT* __restrict__ y) {
    constexpr int K = KT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    const int8_t* qr = q + (size_t)row * K;
    const float* sr = sc + (size_t)row * (K >> 6);
    #pragma unroll
    for (int c = 0; c < K; c += 512) {
        const int base = c + lane * 16;
        const uint4 qq = __ldcs(reinterpret_cast<const uint4*>(qr + base));
        const float e = sr[base >> 6];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&qq);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const float4* xp = reinterpret_cast<const float4*>(xh + (size_t)m * K + base);
                float s = 0.f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 xv = xp[i];
                    s = fmaf((float)qb[4 * i + 0], xv.x, s);
                    s = fmaf((float)qb[4 * i + 1], xv.y, s);
                    s = fmaf((float)qb[4 * i + 2], xv.z, s);
                    s = fmaf((float)qb[4 * i + 3], xv.w, s);
                }
                acc[m] = fmaf(e, s, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0 && m < M) y[(size_t)m * N + row] = cvt_out<OutT>(a);
    }
}
template <typename OutT>
static void gemv_dispatch(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, OutT* y, cudaStream_t st) {
    const dim3 grid((N + 7) / 8);
#define NCX_GEMV_MT(MTV, KTV) k_gemv_q8<MTV, KTV, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y)
#define NCX_GEMV_K(MTV)                                                                   \
    switch (K) {                                                                          \
        case 1536: NCX_GEMV_MT(MTV, 1536); break;                                         \
        case 3072: NCX_GEMV_MT(MTV, 3072); break;                                         \
        case 4096: NCX_GEMV_MT(MTV, 4096); break;                                         \
        case 12288: NCX_GEMV_MT(MTV, 12288); break;                                       \
        default: std::fprintf(stderr, "gemv: unsupported K=%d\n", K); std::abort();       \
    }
    if (M <= 1) { NCX_GEMV_K(1) }
    else if (M <= 2) { NCX_GEMV_K(2) }
    else if (M <= 4) { NCX_GEMV_K(4) }
    else { NCX_GEMV_K(8) }
#undef NCX_GEMV_K
#undef NCX_GEMV_MT
}
void launch_gemv_q8_bf16(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    gemv_dispatch<__nv_bfloat16>(q, sc, xh, M, N, K, y, st);
}
void launch_gemv_q8_f32(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, float* y, cudaStream_t st) {
    gemv_dispatch<float>(q, sc, xh, M, N, K, y, st);
}

// q8 -> BF16 [N,K] (with the inverse FWHT128 over the columns), block per row
__global__ void k_dequant_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, __nv_bfloat16* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < K; cb += 128) {
        const size_t idx = (size_t)row * K + cb + tid;
        float v = (float)q[idx] * sc[idx >> 6];
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[idx] = __float2bfloat16_rn(v);
        __syncthreads();
    }
}
void launch_dequant_q8(const int8_t* q, const float* sc, int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st) {
    k_dequant_q8<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, out);
}

// Section 5 helper: decode n elements of a [1, n] row into floats (and the fwht'ed x dot) - used by ncx s5check
}  // namespace ncx
