// src/ling32/ling32_dfly.cu - see ling32_dfly.hpp
#include "ling32_dfly.hpp"

#include "ling32_dev.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

namespace strata::ling32 {
// Programmatic dependent launch (sm_90+): a kernel launched with the programmatic-stream-serialization attribute may start while its predecessor is still finishing; it must not touch anything the
// predecessor writes before pdl_wait().  Weights are constant, so the GEMV kernels stage them first.  pdl_trigger() lets the successor start as soon as every block of this grid is running.
__device__ __forceinline__ void pdl_wait() {
#if defined(STRATA_USE_HIP)
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

namespace {

constexpr int kMaxD = 4096;   // widest hidden size the single-block norm kernels hold in registers (16 values per thread at 256 threads)
constexpr int kMaxB = 16;

bool cu(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}
// all threads get the total; sm needs 32 floats; safe to call repeatedly
__device__ float block_sum(float v, float* sm) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sm[i];
    __syncthreads();
    return t;
}
__device__ float block_max(float v, float* sm) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = -FLT_MAX;
    for (int i = 0; i < nw; ++i) t = fmaxf(t, sm[i]);
    __syncthreads();
    return t;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

// ------------------------------------------------------------------------------------------------ Philox4x32-10
__device__ __forceinline__ float philox_u(unsigned long long seed, unsigned long long ctr, unsigned stream) {
    uint32_t c0 = static_cast<uint32_t>(ctr), c1 = static_cast<uint32_t>(ctr >> 32), c2 = stream, c3 = 0x5bd1e995u;
    uint32_t k0 = static_cast<uint32_t>(seed), k1 = static_cast<uint32_t>(seed >> 32);
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * c0, p1 = static_cast<uint64_t>(0xCD9E8D57u) * c2;
        const uint32_t n0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0, n1 = static_cast<uint32_t>(p1), n2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1, n3 = static_cast<uint32_t>(p0);
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);   // [0, 1)
}

// the baseline sampler's distribution over a sorted top-k list: softmax(v / temp), cut at top_p (the crossing token kept), renormalised
__device__ void trunc_probs(const float* v, int n, float temp, float top_p, float* pn, int& cut) {
    const float mx = v[0];
    float z = 0.0f;
    for (int i = 0; i < n; ++i) { pn[i] = expf((v[i] - mx) / temp); z += pn[i]; }
    cut = n;
    if (top_p < 1.0f) {
        float acc = 0.0f;
        for (int i = 0; i < n; ++i) { acc += pn[i] / z; if (acc >= top_p) { cut = i + 1; break; } }
    }
    float zc = 0.0f;
    for (int i = 0; i < cut; ++i) zc += pn[i];
    for (int i = 0; i < cut; ++i) pn[i] /= zc;
    for (int i = cut; i < n; ++i) pn[i] = 0.0f;
}

// ------------------------------------------------------------------------------------------------ top-K (radix select, exact, ties by lower index)
__device__ __forceinline__ uint32_t f2key(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) u = 0xFF800000u;     // NaN ranks last
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kTopkThreads = 1024;
__global__ void __launch_bounds__(kTopkThreads) topk_kernel(const float* __restrict__ x, int V, long stride, int K, float* __restrict__ ov, int* __restrict__ oi) {
    const float* row = x + static_cast<size_t>(blockIdx.x) * stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int s_rem, s_cnt;
    __shared__ float sv[64];
    __shared__ int si[64];
    __shared__ int tie_scan[kTopkThreads];
    const int tid = threadIdx.x;
    uint32_t prefix = 0;
    int rem = K;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        for (int i = tid; i < 256; i += kTopkThreads) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < V; i += kTopkThreads) {
            const uint32_t k = f2key(row[i]);
            if (pass == 0 || (k >> (shift + 8)) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, b = 255;
            for (; b > 0; --b) {
                if (cum + static_cast<int>(hist[b]) >= rem) break;
                cum += static_cast<int>(hist[b]);
            }
            s_prefix = (prefix << 8) | static_cast<uint32_t>(b);
            s_rem = rem - cum;
        }
        __syncthreads();
        prefix = s_prefix;
        rem = s_rem;
    }
    const uint32_t kth = prefix;       // key of the K-th largest value; `rem` elements equal to it are needed
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    for (int i = tid; i < V; i += kTopkThreads) {
        if (f2key(row[i]) > kth) {
            const int p = atomicAdd(&s_cnt, 1);
            if (p < 64) { sv[p] = row[i]; si[p] = i; }
        }
    }
    const int chunk = (V + kTopkThreads - 1) / kTopkThreads, lo = min(V, tid * chunk), hi = min(V, lo + chunk);
    int cnt = 0;
    for (int i = lo; i < hi; ++i) cnt += (f2key(row[i]) == kth);
    tie_scan[tid] = cnt;
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        for (int t = 0; t < kTopkThreads; ++t) { const int c = tie_scan[t]; tie_scan[t] = s; s += c; }
    }
    __syncthreads();
    const int before = tie_scan[tid];
    if (before < rem) {
        int take = min(cnt, rem - before);
        for (int i = lo; i < hi && take > 0; ++i)
            if (f2key(row[i]) == kth) {
                const int p = atomicAdd(&s_cnt, 1);
                if (p < 64) { sv[p] = row[i]; si[p] = i; }
                --take;
            }
    }
    __syncthreads();
    if (tid < K) {
        const float v = sv[tid];
        const int ix = si[tid];
        int rank = 0;
        for (int j = 0; j < K; ++j) rank += (sv[j] > v || (sv[j] == v && si[j] < ix)) ? 1 : 0;
        ov[static_cast<size_t>(blockIdx.x) * K + rank] = v;
        oi[static_cast<size_t>(blockIdx.x) * K + rank] = ix;
    }
}

// ------------------------------------------------------------------------------------------------ drafter kernels
struct CondNorms { const float* p[5]; };

// g[i][r] = RMSNorm(c[r] + fc_b + sum_j softmax(w_fuse[i])[j] taps[r][j]; cond_norms[i])  for the five draft layers; grid rows, block 256
__global__ void __launch_bounds__(256) k_cond(const float* __restrict__ c, const float* __restrict__ fcb, const float* __restrict__ taps, const float* __restrict__ wf, CondNorms cn,
                                              float* __restrict__ g, int rows_max, int D, int nt, float eps) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    __shared__ float al[5 * 8];
    __shared__ float sm[32];
    if (threadIdx.x < 5) {
        const int i = threadIdx.x;
        float mx = -FLT_MAX;
        for (int j = 0; j < nt; ++j) mx = fmaxf(mx, wf[i * nt + j]);
        float z = 0.0f;
        for (int j = 0; j < nt; ++j) z += expf(wf[i * nt + j] - mx);
        for (int j = 0; j < nt; ++j) al[i * 8 + j] = expf(wf[i * nt + j] - mx) / z;
    }
    __syncthreads();
    for (int i = 0; i < 5; ++i) {
        float v[16];
        float ss = 0.0f;
        int n = 0;
        for (int d = threadIdx.x; d < D; d += 256, ++n) {
            float s = c[static_cast<size_t>(r) * D + d] + fcb[d];
            for (int j = 0; j < nt; ++j) s += al[i * 8 + j] * taps[(static_cast<size_t>(r) * nt + j) * D + d];
            v[n] = s;
            ss += s * s;
        }
        const float tot = block_sum(ss, sm);
        const float rr = rsqrtf(tot / static_cast<float>(D) + eps);
        n = 0;
        for (int d = threadIdx.x; d < D; d += 256, ++n) g[(static_cast<size_t>(i) * rows_max + r) * D + d] = v[n] * rr * cn.p[i][d];
    }
}

// latent row: RMSNorm(kv[:KL]; ln) | kv[KL:]  -> dst row (dst_row0 + r) ; grid rows, block 256
__global__ void __launch_bounds__(256) k_latent(const float* __restrict__ kv, int src_ld, const float* __restrict__ ln, float* __restrict__ dst, const int* __restrict__ d_row0, int KL, int rope, float eps) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, ld = KL + rope;
    __shared__ float sm[32];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < KL; d += 256) { const float v = kv[static_cast<size_t>(r) * src_ld + d]; ss += v * v; }
    const float tot = block_sum(ss, sm);
    const float rr = rsqrtf(tot / static_cast<float>(KL) + eps);
    float* o = dst + (static_cast<size_t>(d_row0 ? *d_row0 : 0) + r) * ld;
    for (int d = threadIdx.x; d < KL; d += 256) o[d] = kv[static_cast<size_t>(r) * src_ld + d] * rr * ln[d];
    for (int d = threadIdx.x; d < rope; d += 256) o[KL + d] = kv[static_cast<size_t>(r) * src_ld + KL + d];
}

__global__ void k_gather_row(const float* __restrict__ src, const int* __restrict__ row, int D, float* __restrict__ dst) {
    pdl_trigger();
    pdl_wait();
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x) dst[d] = src[static_cast<size_t>(*row) * D + d];
}

// cat = [RMSNorm(e; en) | RMSNorm(h[*hrow]; hn)]  (one block)
__global__ void __launch_bounds__(256) k_anchor_cat(const float* __restrict__ e, const float* __restrict__ h, const int* __restrict__ hrow, const float* __restrict__ en, const float* __restrict__ hn,
                                                    float* __restrict__ cat, int D, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float sm[32];
    const float* hr = h + static_cast<size_t>(*hrow) * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) { s1 += e[d] * e[d]; s2 += hr[d] * hr[d]; }
    const float t1 = block_sum(s1, sm), t2 = block_sum(s2, sm);
    const float r1 = rsqrtf(t1 / static_cast<float>(D) + eps), r2 = rsqrtf(t2 / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += 256) { cat[d] = e[d] * r1 * en[d]; cat[D + d] = hr[d] * r2 * hn[d]; }
}

__global__ void k_slot_add(const float* __restrict__ z0, const float* __restrict__ slot, float* __restrict__ z, int B, int D) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B * D) z[i] = z0[i % D] + slot[i];
}
__global__ void k_add_bcast(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int B, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B * D) y[i] = a[i] + b[i % D];
}

// q_abs[b][h][k] = sum_d wk[h][d][k] q[b][h][d]  (d < nope); grid (B, H), block 256
__global__ void __launch_bounds__(256) k_qabs(const float* __restrict__ q, int q_ld, const float* __restrict__ wk, float* __restrict__ qabs, int H, int nope, int rope, int KL) {
    const int b = blockIdx.x, h = blockIdx.y;
    extern __shared__ float qn[];
    for (int d = threadIdx.x; d < nope; d += 256) qn[d] = q[static_cast<size_t>(b) * q_ld + h * (nope + rope) + d];
    __syncthreads();
    for (int k = threadIdx.x; k < KL; k += 256) {
        float acc = 0.0f;
        for (int d = 0; d < nope; ++d) acc += wk[(static_cast<size_t>(h) * nope + d) * KL + k] * qn[d];
        qabs[(static_cast<size_t>(b) * H + h) * KL + k] = acc;
    }
}

__device__ __forceinline__ int window_rows(const int* d_len, int W) {
    const int len = *d_len;
    return (W > 0 && len > W) ? W : len;
}

constexpr int kKeyTile = 16;
// scores[h][b][k] = (qabs[b][h] . c_k + q_pe[b][h] . k_pe_k) * scale for the window rows of the cache then the B block rows.  grid (H, tiles), block 256, dynamic smem B * (KL + rope) floats
__global__ void __launch_bounds__(256) k_scores(const float* __restrict__ qabs, const float* __restrict__ q, int q_ld, const float* __restrict__ lat, const float* __restrict__ latblk,
                                                const int* __restrict__ d_len, int W, int B, int H, int nope, int rope, int KL, int nmax, float scale, float* __restrict__ scores) {
    pdl_trigger();
    pdl_wait();
    const int h = blockIdx.x, k0 = blockIdx.y * kKeyTile;
    const int nw = window_rows(d_len, W), n = nw + B, start = *d_len - nw, Wd = KL + rope;
    if (k0 >= n) return;
    extern __shared__ float qcat[];
    for (int i = threadIdx.x; i < B * Wd; i += 256) {
        const int b = i / Wd, d = i - b * Wd;
        qcat[i] = d < KL ? qabs[(static_cast<size_t>(b) * H + h) * KL + d] : q[static_cast<size_t>(b) * q_ld + h * (nope + rope) + nope + (d - KL)];
    }
    __syncthreads();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int k = k0 + w; k < min(n, k0 + kKeyTile); k += 8) {
        const float* row = k < nw ? lat + static_cast<size_t>(start + k) * Wd : latblk + static_cast<size_t>(k - nw) * Wd;
        float acc[kMaxB];
#pragma unroll
        for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;
        for (int i = lane; i < Wd; i += 32) {
            const float x = row[i];
#pragma unroll
            for (int b = 0; b < kMaxB; ++b)
                if (b < B) acc[b] += qcat[b * Wd + i] * x;
        }
#pragma unroll
        for (int b = 0; b < kMaxB; ++b) {
            if (b >= B) break;
            const float s = warp_sum(acc[b]);
            if (lane == 0) scores[(static_cast<size_t>(h) * B + b) * nmax + k] = s * scale;
        }
    }
}

// softmax in place over the n valid scores of each (h, b) row; grid H*B, block 256
__global__ void __launch_bounds__(256) k_softmax(float* __restrict__ scores, const int* __restrict__ d_len, int W, int B, int nmax) {
    float* row = scores + static_cast<size_t>(blockIdx.x) * nmax;
    const int n = window_rows(d_len, W) + B;
    __shared__ float sm[32];
    float mx = -FLT_MAX;
    for (int k = threadIdx.x; k < n; k += 256) mx = fmaxf(mx, row[k]);
    mx = block_max(mx, sm);
    float s = 0.0f;
    for (int k = threadIdx.x; k < n; k += 256) { const float e = expf(row[k] - mx); row[k] = e; s += e; }
    const float tot = block_sum(s, sm);
    const float inv = 1.0f / tot;
    for (int k = threadIdx.x; k < n; k += 256) row[k] *= inv;
}

// ctx[b][h][d] = sum_k p[h][b][k] row_k[d] (d < KL <= 512); grid (H, B), block 256
__global__ void __launch_bounds__(256) k_ctx(const float* __restrict__ scores, const float* __restrict__ lat, const float* __restrict__ latblk, const int* __restrict__ d_len, int W, int B, int H,
                                             int KL, int rope, int nmax, float* __restrict__ ctx) {
    const int h = blockIdx.x, b = blockIdx.y, Wd = KL + rope;
    const int nw = window_rows(d_len, W), n = nw + B, start = *d_len - nw;
    const float* p = scores + (static_cast<size_t>(h) * B + b) * nmax;
    const int d0 = threadIdx.x, d1 = threadIdx.x + 256;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < n; ++k) {
        const float pk = p[k];
        const float* row = k < nw ? lat + static_cast<size_t>(start + k) * Wd : latblk + static_cast<size_t>(k - nw) * Wd;
        if (d0 < KL) a0 += pk * row[d0];
        if (d1 < KL) a1 += pk * row[d1];
    }
    if (d0 < KL) ctx[(static_cast<size_t>(b) * H + h) * KL + d0] = a0;
    if (d1 < KL) ctx[(static_cast<size_t>(b) * H + h) * KL + d1] = a1;
}

// av[b][h*vh + d] = sigmoid(gate[b][h]) * sum_k wv[h][d][k] ctx[b][h][k]; grid (B, H), block 256, dynamic smem KL floats
__global__ void __launch_bounds__(256) k_vproj(const float* __restrict__ ctx, const float* __restrict__ wv, const float* __restrict__ gate, int gate_ld, float* __restrict__ av, int H, int vh, int KL) {
    const int b = blockIdx.x, h = blockIdx.y;
    extern __shared__ float cs[];
    for (int k = threadIdx.x; k < KL; k += 256) cs[k] = ctx[(static_cast<size_t>(b) * H + h) * KL + k];
    __syncthreads();
    const float gt = sigmoidf_(gate[static_cast<size_t>(b) * gate_ld + h]);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int d = w; d < vh; d += 8) {
        const float* wr = wv + (static_cast<size_t>(h) * vh + d) * KL;
        float acc = 0.0f;
        for (int k = lane; k < KL; k += 32) acc += wr[k] * cs[k];
        acc = warp_sum(acc);
        if (lane == 0) av[static_cast<size_t>(b) * H * vh + h * vh + d] = acc * gt;
    }
}


// ---- the attention of a draft layer as four short kernels that read every weight / cache element once (B = 8 block queries, KL = 512, vh = 128): the one-kernel version re-reads wk[h] and wv[h] for
// every query block (L2 bound).  grid sizes: (H, 8) / (H, tiles) / (H, 8) / (H, 8), 256 threads each.
// 1) q_abs[b][h][k] = sum_d wk[h][d][k] q[b][h][d]: block (h, k-slice of 64), thread = (k, d quarter)
__global__ void __launch_bounds__(256) k_at_qabs(const float* __restrict__ q, int q_ld, const float* __restrict__ wk, float* __restrict__ qabs, int H, int nope, int rope, int KL) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ float qn[];                    // [8][nope]
    __shared__ float part[4][8][64];
    const int h = blockIdx.x, k0 = blockIdx.y * 64, tid = threadIdx.x, kk = tid & 63, dq = tid >> 6;
    for (int i = tid; i < 8 * nope; i += 256) {
        const int b = i / nope, d = i - b * nope;
        qn[i] = q[static_cast<size_t>(b) * q_ld + h * (nope + rope) + d];
    }
    __syncthreads();
    float acc[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
    const float* wp = wk + static_cast<size_t>(h) * nope * KL + k0 + kk;
#pragma unroll 4
    for (int d = dq; d < nope; d += 4) {
        const float x = wp[static_cast<size_t>(d) * KL];
#pragma unroll
        for (int b = 0; b < 8; ++b) acc[b] += x * qn[b * nope + d];
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) part[dq][b][kk] = acc[b];
    __syncthreads();
    for (int i = tid; i < 8 * 64; i += 256) {
        const int b = i >> 6, k2 = i & 63;
        qabs[(static_cast<size_t>(b) * H + h) * KL + k0 + k2] = part[0][b][k2] + part[1][b][k2] + part[2][b][k2] + part[3][b][k2];
    }
}

// 3) softmax of the 8 query rows of head h and the context slice ctx[b][h][k0 .. k0 + 63] = sum_key p[b][key] row_key[k]: block (h, k-slice), thread = (k, query pair); dynamic smem 8 * nmax floats
__global__ void __launch_bounds__(256) k_at_ctx(const float* __restrict__ scores, const float* __restrict__ lat, const float* __restrict__ latblk, const int* __restrict__ d_len, int W, int H, int KL, int rope,
                                                int nmax, float* __restrict__ ctx) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ float pr[];                    // [8][nmax]
    const int B = 8, h = blockIdx.x, k0 = blockIdx.y * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, Wd = KL + rope;
    const int nw = window_rows(d_len, W), n = nw + B, start = *d_len - nw;
    {
        const float* row = scores + (static_cast<size_t>(h) * B + warp) * nmax;
        float mx = -FLT_MAX;
        for (int k = lane; k < n; k += 32) mx = fmaxf(mx, row[k]);
        mx = warp_max(mx);
        float sum = 0.0f;
        for (int k = lane; k < n; k += 32) { const float e = expf(row[k] - mx); pr[warp * nmax + k] = e; sum += e; }
        sum = warp_sum(sum);
        const float inv = 1.0f / sum;
        for (int k = lane; k < n; k += 32) pr[warp * nmax + k] *= inv;
    }
    __syncthreads();
    const int kk = tid & 63, b0 = (tid >> 6) * 2;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < n; ++k) {
        const float x = (k < nw ? lat + static_cast<size_t>(start + k) * Wd : latblk + static_cast<size_t>(k - nw) * Wd)[k0 + kk];
        a0 += pr[b0 * nmax + k] * x;
        a1 += pr[(b0 + 1) * nmax + k] * x;
    }
    ctx[(static_cast<size_t>(b0) * H + h) * KL + k0 + kk] = a0;
    ctx[(static_cast<size_t>(b0 + 1) * H + h) * KL + k0 + kk] = a1;
}

// 4) av[b][h * vh + d] = sigmoid(gate[b][h]) * sum_k wv[h][d][k] ctx[b][h][k]: block (h, chunk of vh / 8 output dims), warp = dims w and w + 8 of the chunk; dynamic smem 8 * KL floats
__global__ void __launch_bounds__(256) k_at_vproj(const float* __restrict__ ctx, const float* __restrict__ wv, const float* __restrict__ gate, int gate_ld, float* __restrict__ av, int H, int vh, int KL) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ float cs[];                    // [8][KL]
    const int h = blockIdx.x, d0 = blockIdx.y * (vh / 8), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 8 * KL; i += 256) {
        const int b = i / KL, k = i - b * KL;
        cs[i] = ctx[(static_cast<size_t>(b) * H + h) * KL + k];
    }
    __syncthreads();
    float gt[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) gt[b] = sigmoidf_(gate[static_cast<size_t>(b) * gate_ld + h]);
    for (int dd = warp; dd < vh / 8; dd += 8) {
        const int d = d0 + dd;
        const float* wr = wv + (static_cast<size_t>(h) * vh + d) * KL;
        float acc[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
        for (int k = lane; k < KL; k += 32) {
            const float w = wr[k];
#pragma unroll
            for (int b = 0; b < 8; ++b) acc[b] += w * cs[b * KL + k];
        }
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const float v = warp_sum(acc[b]);
            if (lane == 0) av[static_cast<size_t>(b) * H * vh + h * vh + d] = v * gt[b];
        }
    }
}

// The whole attention of a draft layer in one kernel: q_abs = wk^T q_nope, scores over the window rows + the block rows (non-causal, no rotary), softmax, the context
// sum_k p_k c_k, the value projection with wv and the head gate -> av[b][h * vh + d].  One block = one head and QPB of the B block queries (the key rows are read once per block);
// blockDim = KL (<= 512, a multiple of 32).  Dynamic smem: QPB * (KL + KL + rope + nmax) floats.
template <int QPB>
__global__ void __launch_bounds__(512) k_attn_fused(const float* __restrict__ q, int q_ld, const float* __restrict__ wk, const float* __restrict__ wv, const float* __restrict__ lat,
                                                    const float* __restrict__ latblk, const int* __restrict__ d_len, int W, const float* __restrict__ gate, int gate_ld, int B, int H, int nope,
                                                    int rope, int KL, int vh, int nmax, float scale, float* __restrict__ av) {
    pdl_trigger();
    pdl_wait();
    extern __shared__ float sm[];
    float* qa = sm;                       // [QPB][KL]  q_abs
    float* cx = qa + QPB * KL;            // [QPB][KL]  context
    float* qpe = cx + QPB * KL;           // [QPB][rope]
    float* sc = qpe + QPB * rope;         // [QPB][nmax]
    const int h = blockIdx.x, b0 = blockIdx.y * QPB, tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nwarp = nth >> 5;
    const int nw = window_rows(d_len, W), n = nw + B, start = *d_len - nw, Wd = KL + rope;
    // q_nope in smem (reuse cx as scratch for [QPB][nope])
    float* qn = cx;
    for (int i = tid; i < QPB * nope; i += nth) {
        const int bq = i / nope, d = i - bq * nope;
        qn[i] = q[static_cast<size_t>(b0 + bq) * q_ld + h * (nope + rope) + d];
    }
    for (int i = tid; i < QPB * rope; i += nth) {
        const int bq = i / rope, d = i - bq * rope;
        qpe[i] = q[static_cast<size_t>(b0 + bq) * q_ld + h * (nope + rope) + nope + d];
    }
    __syncthreads();
    // q_abs[b][k] = sum_d wk[h][d][k] * q_nope[b][d]
    if (tid < KL) {
        float acc[QPB];
#pragma unroll
        for (int b = 0; b < QPB; ++b) acc[b] = 0.0f;
        const float* w = wk + static_cast<size_t>(h) * nope * KL + tid;
#pragma unroll 4
        for (int d = 0; d < nope; ++d) {
            const float x = w[static_cast<size_t>(d) * KL];
#pragma unroll
            for (int b = 0; b < QPB; ++b) acc[b] += x * qn[b * nope + d];
        }
#pragma unroll
        for (int b = 0; b < QPB; ++b) qa[b * KL + tid] = acc[b];
    }
    __syncthreads();
    // scores
    for (int k = warp; k < n; k += nwarp) {
        const float* row = k < nw ? lat + static_cast<size_t>(start + k) * Wd : latblk + static_cast<size_t>(k - nw) * Wd;
        float acc[QPB];
#pragma unroll
        for (int b = 0; b < QPB; ++b) acc[b] = 0.0f;
        for (int i = lane; i < KL; i += 32) {
            const float x = row[i];
#pragma unroll
            for (int b = 0; b < QPB; ++b) acc[b] += qa[b * KL + i] * x;
        }
        for (int i = lane; i < rope; i += 32) {
            const float x = row[KL + i];
#pragma unroll
            for (int b = 0; b < QPB; ++b) acc[b] += qpe[b * rope + i] * x;
        }
#pragma unroll
        for (int b = 0; b < QPB; ++b) {
            const float v = warp_sum(acc[b]);
            if (lane == 0) sc[b * nmax + k] = v * scale;
        }
    }
    __syncthreads();
    // softmax: warp b of the block takes query b
    if (warp < QPB) {
        float* row = sc + warp * nmax;
        float mx = -FLT_MAX;
        for (int k = lane; k < n; k += 32) mx = fmaxf(mx, row[k]);
        mx = warp_max(mx);
        float sum = 0.0f;
        for (int k = lane; k < n; k += 32) { const float e = expf(row[k] - mx); row[k] = e; sum += e; }
        sum = warp_sum(sum);
        const float inv = 1.0f / sum;
        for (int k = lane; k < n; k += 32) row[k] *= inv;
    }
    __syncthreads();
    // context: thread = latent dim
    if (tid < KL) {
        float acc[QPB];
#pragma unroll
        for (int b = 0; b < QPB; ++b) acc[b] = 0.0f;
        for (int k = 0; k < n; ++k) {
            const float x = k < nw ? lat[static_cast<size_t>(start + k) * Wd + tid] : latblk[static_cast<size_t>(k - nw) * Wd + tid];
#pragma unroll
            for (int b = 0; b < QPB; ++b) acc[b] += sc[b * nmax + k] * x;
        }
        __syncthreads();   // qn (aliased with cx) is no longer needed by anyone: blockDim == KL, every thread is here
#pragma unroll
        for (int b = 0; b < QPB; ++b) cx[b * KL + tid] = acc[b];
    }
    __syncthreads();
    // value projection + head gate: warp per output dim
    float gt[QPB];
#pragma unroll
    for (int b = 0; b < QPB; ++b) gt[b] = sigmoidf_(gate[static_cast<size_t>(b0 + b) * gate_ld + h]);
    for (int d = warp; d < vh; d += nwarp) {
        const float* wr = wv + (static_cast<size_t>(h) * vh + d) * KL;
        float acc[QPB];
#pragma unroll
        for (int b = 0; b < QPB; ++b) acc[b] = 0.0f;
        for (int k = lane; k < KL; k += 32) {
            const float w = wr[k];
#pragma unroll
            for (int b = 0; b < QPB; ++b) acc[b] += w * cx[b * KL + k];
        }
#pragma unroll
        for (int b = 0; b < QPB; ++b) {
            const float v = warp_sum(acc[b]);
            if (lane == 0) av[static_cast<size_t>(b0 + b) * H * vh + h * vh + d] = v * gt[b];
        }
    }
}

// zc[b] = RMSNorm(z[b]; ln) + cp   (the draft layer's input norm and the broadcast add of cond_proj(g_anchor)); grid B, block 256
__global__ void __launch_bounds__(256) k_rms_add(const float* __restrict__ z, const float* __restrict__ ln, const float* __restrict__ cp, float* __restrict__ zc, int D, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float sm[32];
    const float* zr = z + static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) ss += zr[d] * zr[d];
    const float tot = block_sum(ss, sm);
    const float rr = rsqrtf(tot / static_cast<float>(D) + eps);
    float* o = zc + static_cast<size_t>(blockIdx.x) * D;
    for (int d = threadIdx.x; d < D; d += 256) o[d] = zr[d] * rr * ln[d] + cp[d];
}

// zn[b] = RMSNorm(z[b]; ln); grid B, block 256
__global__ void __launch_bounds__(256) k_rms(const float* __restrict__ z, const float* __restrict__ ln, float* __restrict__ zn, int D, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float sm[32];
    const float* zr = z + static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) ss += zr[d] * zr[d];
    const float tot = block_sum(ss, sm);
    const float rr = rsqrtf(tot / static_cast<float>(D) + eps);
    float* o = zn + static_cast<size_t>(blockIdx.x) * D;
    for (int d = threadIdx.x; d < D; d += 256) o[d] = zr[d] * rr * ln[d];
}

// hidden-correction input of slot k in one kernel: cat = [RMSNorm(z_k; hc_z) | RMSNorm(embed(token); hc_e)]; the embedding row is decoded from the S8_K table here; one block of 256
__global__ void __launch_bounds__(256) k_hc_in(const uint8_t* __restrict__ emb, const int* __restrict__ tokp, const float* __restrict__ zk, const float* __restrict__ gz, const float* __restrict__ ge,
                                               float* __restrict__ cat, int D, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float e[kMaxD];
    __shared__ float sm[32];
    const int nsb = D / 256, tok = *tokp;
    const uint8_t* row = emb + static_cast<size_t>(tok) * nsb * 262;
    float se = 0.0f, sz = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const uint8_t* blk = row + static_cast<size_t>(d >> 8) * 262;
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        const float x = static_cast<float>(static_cast<int8_t>(blk[6 + (d & 255)])) * (Dh * (static_cast<float>(blk[2 + ((d & 255) >> 6)]) / 255.0f));
        e[d] = x;
        se += x * x;
        sz += zk[d] * zk[d];
    }
    const float te = block_sum(se, sm), tz = block_sum(sz, sm);
    const float re = rsqrtf(te / static_cast<float>(D) + eps), rz = rsqrtf(tz / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += 256) { cat[d] = zk[d] * rz * gz[d]; cat[D + d] = e[d] * re * ge[d]; }
}

// hidden-correction output of slot k in one kernel: zh = z_k + tmp (tmp = hc_down(...)); hout = RMSNorm(zh; final_norm); conf_k = sigmoid(conf_w . hout + conf_b); one block of 256
__global__ void __launch_bounds__(256) k_hc_out(const float* __restrict__ zk, const float* __restrict__ tmp, const float* __restrict__ fn, const float* __restrict__ cw, const float* __restrict__ cb,
                                                float* __restrict__ hout, SpecDevState* st, int slot, int D, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float zh[kMaxD];
    __shared__ float sm[32];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) { const float v = zk[d] + tmp[d]; zh[d] = v; ss += v * v; }
    const float tot = block_sum(ss, sm);
    const float rr = rsqrtf(tot / static_cast<float>(D) + eps);
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) { const float h = zh[d] * rr * fn[d]; hout[d] = h; dot += cw[d] * h; }
    const float t = block_sum(dot, sm);
    if (threadIdx.x == 0) st->conf[slot] = sigmoidf_(t + cb[0]);
}

__global__ void k_conf(const float* __restrict__ hout, const float* __restrict__ cw, const float* __restrict__ cb, int D, SpecDevState* st, int slot) {
    __shared__ float sm[32];
    float s = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += cw[d] * hout[d];
    const float t = block_sum(s, sm);
    if (threadIdx.x == 0) st->conf[slot] = sigmoidf_(t + cb[0]);
}

__global__ void k_copy_f(const float* __restrict__ a, float* __restrict__ b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i];
}

// candidates: the screen top-64 -> token ids, optional exact lm_head rescoring, sort, then greedy / sample.  One block of 256 threads.
__global__ void __launch_bounds__(256) k_pick(const SpecCfgDev* __restrict__ cfg, SpecDevState* st, int slot, const float* __restrict__ cv, const int* __restrict__ ci, const int32_t* __restrict__ vocab_ids,
                                              const uint8_t* __restrict__ head, int D, const float* __restrict__ hout, int* __restrict__ ids, int* __restrict__ q_tok, float* __restrict__ q_p, int* __restrict__ q_n, int rr) {
    pdl_trigger();
    pdl_wait();
    __shared__ float sl[64], ss[64], pn[64];
    __shared__ int sg[64], sgs[64];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid < 64) { sg[tid] = vocab_ids ? vocab_ids[ci[tid]] : ci[tid]; sl[tid] = cv[tid]; }
    __syncthreads();
    if (rr < 0 ? cfg->rerank != 0 : rr != 0) {
        const int nsb = D / 256;
        for (int c = w; c < 64; c += 8) {
            const uint8_t* rowp = head + static_cast<size_t>(sg[c]) * nsb * gpu::dev::Sk<8>::kBytes;
            float acc[1] = {0.0f};
            gpu::dev::row_dot<8, 1, false>(rowp, nsb, hout, D, 1, 0, lane, acc);
            const float s = warp_sum(acc[0]);
            if (lane == 0) sl[c] = s;
        }
        __syncthreads();
    }
    if (tid < 64) {
        const float v = sl[tid];
        const int g = sg[tid];
        int rank = 0;
        for (int j = 0; j < 64; ++j) rank += (sl[j] > v || (sl[j] == v && sg[j] < g)) ? 1 : 0;
        ss[rank] = v;
        sgs[rank] = g;
    }
    __syncthreads();
    if (tid == 0) {
        int tok;
        float* qp = q_p + static_cast<size_t>(slot) * 64;
        int* qt = q_tok + static_cast<size_t>(slot) * 64;
        if (cfg->temp <= 0.0f) {
            tok = sgs[0];
            qt[0] = tok;
            qp[0] = 1.0f;
            q_n[slot] = 1;
        } else {
            const int ke = min(max(cfg->top_k, 1), 64);
            int cut;
            trunc_probs(ss, ke, cfg->temp, cfg->top_p, pn, cut);
            const float u = philox_u(cfg->seed, st->ctr, 200u + slot);
            float acc = 0.0f;
            int pick = cut - 1;
            for (int i = 0; i < cut; ++i) { acc += pn[i]; if (u < acc) { pick = i; break; } }
            tok = sgs[pick];
            for (int i = 0; i < cut; ++i) { qt[i] = sgs[i]; qp[i] = pn[i]; }
            q_n[slot] = cut;
        }
        ids[slot + 1] = tok;
    }
}

// D-cut (the maker's guide, 4.3): slot 0 is always verified; slot k >= 1 only while the cumulative confidence c_0 ... c_k stays >= cut
__global__ void k_dcut(const SpecCfgDev* __restrict__ cfg, SpecDevState* st, int K) {
    pdl_trigger();
    pdl_wait();
    if (threadIdx.x != 0) return;
    int D = 0;
    float P = 1.0f;
    for (int k = 0; k < K; ++k) {
        P *= st->conf[k];
        if (k == 0 || cfg->cut <= 0.0f || P >= cfg->cut) D = k + 1; else break;
    }
    st->dnext = D;
    st->out[10] = D;
}

__global__ void k_commit(SpecDevState* st) {
    if (threadIdx.x == 0) st->len += st->nacc;
}
__global__ void k_set_nacc(SpecDevState* st, int nacc, int hrow, int grow) {
    if (threadIdx.x == 0) { st->nacc = nacc; st->hrow = hrow; st->grow = grow; }
}
__global__ void k_reset_state(SpecDevState* st) {
    if (threadIdx.x == 0) { st->len = 0; st->nacc = 0; st->hrow = 0; st->grow = 0; st->dnext = 0; }
}

// S4_K GEMV for a few tokens (N <= NT) with the K dimension split over KS = 4 warps per row (the generic kernel runs one warp per row: 2.5K rows leave the card mostly idle and every
// warp walks its row alone, latency bound); the partial sums are reduced in shared memory in a fixed order.  out[t * out_stride + row] (+)= dot(W_row, act_t), float activations.
template <int NT, int KS>
__global__ void __launch_bounds__(256) k_gemv_s4_small(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ act, int N, float* __restrict__ out, int out_stride, int accumulate) {
    pdl_trigger();
    pdl_wait();
    constexpr int RPB = 8 / KS;
    __shared__ float part[8][NT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rl = warp / KS, sp = warp % KS;
    const int row = blockIdx.x * RPB + rl, nsb = K / 256;
    const int sb0 = nsb * sp / KS, sb1 = nsb * (sp + 1) / KS;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const uint8_t* rowp = W + static_cast<size_t>(row) * nsb * gpu::dev::Sk<4>::kBytes + static_cast<size_t>(sb0) * gpu::dev::Sk<4>::kBytes;
        gpu::dev::row_dot<4, NT, false>(rowp, sb1 - sb0, act + static_cast<size_t>(sb0) * 256, K, N, 0, lane, acc);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) part[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < RPB * NT) {
        const int r2 = threadIdx.x / NT, t = threadIdx.x % NT;
        const int rr = blockIdx.x * RPB + r2;
        if (rr < rows && t < N) {
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < KS; ++q) v += part[r2 * KS + q][t];
            float* o = out + static_cast<size_t>(t) * out_stride + rr;
            *o = accumulate ? *o + v : v;
        }
    }
}


// S4_K GEMV for N = 4..8 tokens that reads every weight byte ONCE and every activation element once per 4 rows (the row-per-warp kernel above re-reads the 8 x K activations for every row and
// decodes the superblocks with byte loads: it is load-slot bound, ~0.25 TB/s).  A block of 256 threads handles 4 rows: it copies their (contiguous) weights to shared memory with 32-bit loads, warp w
// takes the superblocks w, w + 8, ...; a lane holds its 8 activation values of all N tokens in registers and runs the 4 rows over them (4 x 8 accumulators), the 32 accumulators are reduced across the
// warp by a reduce-scatter (31 shuffles) and across the 8 warps in shared memory in a fixed order.  GU = 1: rows 0-1 are gate rows 2b, 2b+1 and rows 2-3 the up rows I + 2b, I + 2b + 1 of a stacked
// [gate; up] matrix and the output is silu(gate) * up.  out[t * os + row] (+)= dot(W_row, act_t).
template <int GU>
__global__ void __launch_bounds__(256, 2) k_gemv_s4_r4(const uint8_t* __restrict__ W, int rows, int I, int K, const float* __restrict__ act, int N, float* __restrict__ out, int os, int accumulate) {
    extern __shared__ __align__(16) uint8_t sm_w[];
    __shared__ float part[8][32];
    const int nsb = K >> 8, rb = nsb * 134, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int b = blockIdx.x;
    pdl_trigger();
    const int rowA = GU ? 2 * b : 4 * b, rowB = GU ? I + 2 * b : 0;
    const int words = (GU ? 2 : 4) * rb / 4;   // per segment: 2 rows (GU) or 4 rows
    {
        const uint32_t* srcA = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(rowA) * rb);
        uint32_t* dst = reinterpret_cast<uint32_t*>(sm_w);
        for (int i = tid; i < words; i += 256) dst[i] = srcA[i];
        if (GU) {
            const uint32_t* srcB = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(rowB) * rb);
            for (int i = tid; i < words; i += 256) dst[words + i] = srcB[i];
        }
    }
    pdl_wait();    // everything above touched constant weights only
    __syncthreads();
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0.0f;
    for (int sb = warp; sb < nsb; sb += 8) {
        float x[8][8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < N) {
                const float4* xp = reinterpret_cast<const float4*>(act + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 a = xp[0], c = xp[1];
                x[t][0] = a.x; x[t][1] = a.y; x[t][2] = a.z; x[t][3] = a.w; x[t][4] = c.x; x[t][5] = c.y; x[t][6] = c.z; x[t][7] = c.w;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) x[t][j] = 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint8_t* blk = sm_w + static_cast<size_t>(r) * rb + sb * 134;
            const float D = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(blk)));
            const float eff = D * (static_cast<float>(blk[2 + g]) / 255.0f);
            const unsigned short* p16 = reinterpret_cast<const unsigned short*>(blk + 6 + (idx0 >> 1));
            const uint32_t u0 = p16[0], u1 = p16[1];
            float q[8];
            q[0] = static_cast<float>(u0 & 0xFu) - 7.5f;
            q[1] = static_cast<float>((u0 >> 4) & 0xFu) - 7.5f;
            q[2] = static_cast<float>((u0 >> 8) & 0xFu) - 7.5f;
            q[3] = static_cast<float>((u0 >> 12) & 0xFu) - 7.5f;
            q[4] = static_cast<float>(u1 & 0xFu) - 7.5f;
            q[5] = static_cast<float>((u1 >> 4) & 0xFu) - 7.5f;
            q[6] = static_cast<float>((u1 >> 8) & 0xFu) - 7.5f;
            q[7] = static_cast<float>((u1 >> 12) & 0xFu) - 7.5f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float sacc = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) sacc += q[j] * x[t][j];
                v[r * 8 + t] += eff * sacc;
            }
        }
    }
    // reduce-scatter over the warp: afterwards lane l holds the warp total of value l (= row l >> 3, token l & 7)
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const bool up = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < off; ++i) {
            const float send = up ? v[i] : v[i + off];
            const float keep = up ? v[i + off] : v[i];
            v[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, off);
        }
    }
    part[warp][lane] = v[0];
    __syncthreads();
    if (GU) {
        if (tid < 16) {
            float gt = 0.0f, up = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { gt += part[w][tid]; up += part[w][tid + 16]; }
            const int t = tid & 7, row = 2 * b + (tid >> 3);
            if (t < N) out[static_cast<size_t>(t) * os + row] = gt / (1.0f + expf(-gt)) * up;
        }
    } else if (tid < 32) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += part[w][tid];
        const int t = tid & 7, row = 4 * b + (tid >> 3);
        if (t < N && row < rows) {
            float* o = out + static_cast<size_t>(t) * os + row;
            *o = accumulate ? *o + tot : tot;
        }
    }
}

bool pdl_supported() {
#if defined(STRATA_USE_HIP)
    return false;   // no programmatic dependent launch on AMD (the runtime reports compute capability 11 / 12 for gfx11 / gfx12: not the NVIDIA numbering)
#endif
    static const bool on = [] {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        const char* e = std::getenv("L32_PDL");
        return major >= 9 && (!e || std::atoi(e) != 0);
    }();
    return on;
}
// launch a kernel of the draft chain, with programmatic dependent launch when the device has it
template <typename... P, typename... A>
void launch_k(cudaStream_t st, void (*kern)(P...), dim3 grid, dim3 block, size_t smem, A... args) {
#if defined(STRATA_USE_HIP)   // no programmatic dependent launch: an ordinary launch
    kern<<<grid, block, smem, st>>>(static_cast<P>(args)...);
    return;
#else
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = pdl_supported() ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kern, static_cast<P>(args)...);
#endif
}

// Weight-streaming S4_K GEMV for N <= 8 tokens (the draft's backbone projections).  A block has one warp per 256-wide superblock of K (nsb <= 16 warps): every warp keeps ITS activation slice of all
// tokens in registers for the whole kernel and streams the weights of that superblock row group by row group, the loads of the next group in flight while the current one is computed; the 8 token
// sums of a row are reduced over the lanes (9 shuffles) and the per-warp results over the nsb warps by warp 0 in shared memory, one __syncthreads per group.  A group is 4 rows (GU = 0) or the
// gate rows 2g, 2g + 1 and the up rows I + 2g, I + 2g + 1 of a stacked [gate; up] matrix (GU = 1, output silu(gate) * up).  The blocks stride over the groups (persistent grid).
// out[t * os + row] (+)= dot(W_row, act_t); the row sums are added in a fixed order.
template <int GU, int PRE>
__global__ void __launch_bounds__(512, 1) k_gemv_ws(const uint8_t* __restrict__ W, int rows, int I, int K, const float* __restrict__ act, int N, float* __restrict__ out, int os, int accumulate,
                                                    const float* __restrict__ pln, const float* __restrict__ pcp, float peps) {
    __shared__ float part[2][16][32];
    __shared__ float pss[16][8];
    pdl_trigger();
    const int nsb = K >> 8, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ngroups = GU ? I / 2 : rows / 4;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    struct Wl { uint32_t d, sc, u0, u1; };
    auto row_of = [&](int r, int gi) { return GU ? (r < 2 ? 2 * gi + r : I + 2 * gi + (r - 2)) : 4 * gi + r; };
    auto load = [&](int gi, Wl (&o)[4]) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (gi < ngroups) {
                const uint8_t* blk = W + (static_cast<size_t>(row_of(r, gi)) * nsb + w) * 134;
                o[r].d = *reinterpret_cast<const unsigned short*>(blk);
                o[r].sc = blk[2 + g];
                const unsigned short* p16 = reinterpret_cast<const unsigned short*>(blk + 6 + (idx0 >> 1));
                o[r].u0 = p16[0];
                o[r].u1 = p16[1];
            } else {
                o[r].d = 0; o[r].sc = 0; o[r].u0 = 0; o[r].u1 = 0;
            }
        }
    };
    Wl cur[4], nxt[4];
    int gi = blockIdx.x;
    load(gi, cur);
    pdl_wait();    // the weights above are constant; the activations are produced by the previous kernel
    float x[8][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < N) {
            const float4* xp = reinterpret_cast<const float4*>(act + static_cast<size_t>(t) * K + w * 256 + idx0);
            const float4 a = xp[0], c = xp[1];
            x[t][0] = a.x; x[t][1] = a.y; x[t][2] = a.z; x[t][3] = a.w; x[t][4] = c.x; x[t][5] = c.y; x[t][6] = c.z; x[t][7] = c.w;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) x[t][j] = 0.0f;
        }
    }
    if (PRE) {   // the input norm of the draft layer in the prologue: x := RMSNorm(z) * ln (+ cp); the row sums of squares come from the 256-wide slices the warps hold
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sq += x[t][j] * x[t][j];
            sq = warp_sum(sq);
            if (lane == 0) pss[w][t] = sq;
        }
        __syncthreads();
        float lnv[8], cpv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            lnv[j] = pln[w * 256 + idx0 + j];
            cpv[j] = pcp ? pcp[w * 256 + idx0 + j] : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            float tot = 0.0f;
            for (int ww = 0; ww < nsb; ++ww) tot += pss[ww][t];
            const float rr = rsqrtf(tot / static_cast<float>(K) + peps);
#pragma unroll
            for (int j = 0; j < 8; ++j) x[t][j] = t < N ? x[t][j] * rr * lnv[j] + cpv[j] : 0.0f;
        }
    }
    int buf = 0;
    for (; gi < ngroups; gi += gridDim.x) {
        load(gi + gridDim.x, nxt);
        float res[4];   // lane l ends up with token t(l) of each of the 4 rows (see the reduce-scatter below)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(cur[r].d)));
            const float eff = D * (static_cast<float>(cur[r].sc) / 255.0f);
            const uint32_t u0 = cur[r].u0, u1 = cur[r].u1;
            float q[8];
            q[0] = static_cast<float>(u0 & 0xFu) - 7.5f;
            q[1] = static_cast<float>((u0 >> 4) & 0xFu) - 7.5f;
            q[2] = static_cast<float>((u0 >> 8) & 0xFu) - 7.5f;
            q[3] = static_cast<float>((u0 >> 12) & 0xFu) - 7.5f;
            q[4] = static_cast<float>(u1 & 0xFu) - 7.5f;
            q[5] = static_cast<float>((u1 >> 4) & 0xFu) - 7.5f;
            q[6] = static_cast<float>((u1 >> 8) & 0xFu) - 7.5f;
            q[7] = static_cast<float>((u1 >> 12) & 0xFu) - 7.5f;
            float v[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float sacc = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) sacc += q[j] * x[t][j];
                v[t] = eff * sacc;
            }
            // reduce-scatter of the 8 token values over the 32 lanes: 7 shuffles halve the value set, 2 more finish the sum
#pragma unroll
            for (int off = 16, n = 4; off >= 4; off >>= 1, n >>= 1) {
                const bool up = (lane & off) != 0;
#pragma unroll
                for (int i = 0; i < n; ++i) {
                    const float send = up ? v[i] : v[i + n];
                    const float keep = up ? v[i + n] : v[i];
                    v[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, off);
                }
            }
            v[0] += __shfl_xor_sync(0xFFFFFFFFu, v[0], 2);
            v[0] += __shfl_xor_sync(0xFFFFFFFFu, v[0], 1);
            res[r] = v[0];
        }
        // token of this lane: bit 4 -> +4, bit 3 -> +2, bit 2 -> +1 (the order the halving above leaves it in)
        if ((lane & 3) == 0) {
            const int t = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
#pragma unroll
            for (int r = 0; r < 4; ++r) part[buf][w][r * 8 + t] = res[r];
        }
        __syncthreads();
        if (w == 0) {
            if (GU) {
                if (lane < 16) {
                    float gt = 0.0f, up = 0.0f;
                    for (int ww = 0; ww < nsb; ++ww) { gt += part[buf][ww][lane]; up += part[buf][ww][lane + 16]; }
                    const int t = lane & 7, row = 2 * gi + (lane >> 3);
                    if (t < N) out[static_cast<size_t>(t) * os + row] = gt / (1.0f + expf(-gt)) * up;
                }
            } else {
                float tot = 0.0f;
                for (int ww = 0; ww < nsb; ++ww) tot += part[buf][ww][lane];
                const int t = lane & 7, row = 4 * gi + (lane >> 3);
                if (t < N) {
                    float* o = out + static_cast<size_t>(t) * os + row;
                    *o = accumulate ? *o + tot : tot;
                }
            }
        }
        buf ^= 1;
#pragma unroll
        for (int r = 0; r < 4; ++r) cur[r] = nxt[r];
    }
}

int sm_count() {
    static const int n = [] { int dev = 0, v = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev); return v; }();
    return n;
}
bool ws_enabled() {
    static const bool on = [] { const char* e = std::getenv("L32_WS"); return !e || std::atoi(e) != 0; }();
    return on;
}
bool ws_ok(const DevMat& M, int N, bool gu, int I) {
    if (!ws_enabled() || M.code != 4 || N < 4 || N > 8 || (M.cols & 255)) return false;
    const int nsb = M.cols >> 8;
    if (nsb < 2 || nsb > 16) return false;
    return gu ? (I % 2 == 0 && M.rows == 2 * I) : (M.rows % 4 == 0);
}
void ws_launch(const DevMat& M, int I, bool gu, const float* act, int N, float* out, int os, bool acc, cudaStream_t st, const float* pln = nullptr, const float* pcp = nullptr, float peps = 0.0f) {
    const int nsb = M.cols >> 8, ngroups = gu ? I / 2 : M.rows / 4;
    int per_sm = 1;
    const bool pre = pln != nullptr;
    if (gu) { if (pre) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_gemv_ws<1, 1>, 32 * nsb, 0); else cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_gemv_ws<1, 0>, 32 * nsb, 0); }
    else { if (pre) cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_gemv_ws<0, 1>, 32 * nsb, 0); else cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_gemv_ws<0, 0>, 32 * nsb, 0); }
    const int grid = std::min(ngroups, sm_count() * std::max(1, per_sm));
    if (gu) {
        if (pre) launch_k(st, k_gemv_ws<1, 1>, dim3(grid), dim3(32 * nsb), 0, M.p, M.rows, I, M.cols, act, N, out, os, 0, pln, pcp, peps);
        else launch_k(st, k_gemv_ws<1, 0>, dim3(grid), dim3(32 * nsb), 0, M.p, M.rows, I, M.cols, act, N, out, os, 0, pln, pcp, peps);
    } else {
        if (pre) launch_k(st, k_gemv_ws<0, 1>, dim3(grid), dim3(32 * nsb), 0, M.p, M.rows, I, M.cols, act, N, out, os, acc ? 1 : 0, pln, pcp, peps);
        else launch_k(st, k_gemv_ws<0, 0>, dim3(grid), dim3(32 * nsb), 0, M.p, M.rows, I, M.cols, act, N, out, os, acc ? 1 : 0, pln, pcp, peps);
    }
}

bool r4_enabled() {
    static const bool on = [] { const char* e = std::getenv("L32_R4"); return !e || std::atoi(e) != 0; }();
    return on;
}
void r4_launch(const DevMat& M, int I, bool gu, const float* act, int N, float* out, int os, bool acc, cudaStream_t st) {
    const size_t smem = static_cast<size_t>(gu ? 2 : 4) * (M.cols >> 8) * 134 * (gu ? 2 : 1);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(k_gemv_s4_r4<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        cudaFuncSetAttribute(k_gemv_s4_r4<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        attr = true;
    }
    if (gu) launch_k(st, k_gemv_s4_r4<1>, dim3(I / 2), dim3(256), smem, M.p, M.rows, I, M.cols, act, N, out, os, 0);
    else launch_k(st, k_gemv_s4_r4<0>, dim3((M.rows + 3) / 4), dim3(256), smem, M.p, M.rows, I, M.cols, act, N, out, os, acc ? 1 : 0);
}
bool r4_ok(const DevMat& M, int N, bool gu, int I) {
    if (!r4_enabled() || M.code != 4 || N < 4 || N > 8 || (M.cols & 255)) return false;
    const size_t smem = static_cast<size_t>(gu ? 4 : 4) * (M.cols >> 8) * 134;
    if (smem > 90 * 1024) return false;
    return gu ? (I % 2 == 0 && M.rows == 2 * I) : (M.rows % 4 == 0);
}

void gemv_small(const DevMat& M, const float* act, int N, float* out, int os, bool acc, cudaStream_t st) {
    if (ws_ok(M, N, false, 0)) { ws_launch(M, 0, false, act, N, out, os, acc, st); return; }
    if (r4_ok(M, N, false, 0)) { r4_launch(M, 0, false, act, N, out, os, acc, st); return; }
    if (M.code != 4 || N > 16 || M.cols % 256) { gpu::gemv_sk(M.p, M.code, M.rows, M.cols, act, false, N, out, os, acc, st); return; }
    static const int ks = [] { const char* e = std::getenv("L32_KS"); return e ? std::atoi(e) : 4; }();   // tuning knob of the experiments (2, 4 or 8 warps per row)
    const int rpb = 8 / ks, grid = (M.rows + rpb - 1) / rpb;
#define L32_LAUNCH(NT_, KS_) launch_k(st, k_gemv_s4_small<NT_, KS_>, dim3(grid), dim3(256), 0, M.p, M.rows, M.cols, act, N, out, os, acc ? 1 : 0)
    if (N <= 8) { if (ks == 2) L32_LAUNCH(8, 2); else if (ks == 8) L32_LAUNCH(8, 8); else if (ks == 1) L32_LAUNCH(8, 1); else L32_LAUNCH(8, 4); }
    else { if (ks == 2) L32_LAUNCH(16, 2); else if (ks == 8) L32_LAUNCH(16, 8); else if (ks == 1) L32_LAUNCH(16, 1); else L32_LAUNCH(16, 4); }
#undef L32_LAUNCH
}

// [gate; up] stacked ([2I, K], S4_K) times N <= NT tokens with the SwiGLU as the epilogue: block r reads row r of the gate half (warps 0-3) and of the up half (warps 4-7), K split over 4
// warps each; out[t * os + r] = silu(gate . x_t) * (up . x_t) -- no intermediate, one launch
template <int NT>
__global__ void __launch_bounds__(256) k_gemv_s4_gu(const uint8_t* __restrict__ W, int I, int K, const float* __restrict__ act, int N, float* __restrict__ out, int os) {
    pdl_trigger();
    pdl_wait();
    constexpr int KS = 4;
    __shared__ float part[8][NT];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int half = warp / KS, sp = warp % KS;
    const int row = blockIdx.x + half * I, nsb = K / 256;
    const int sb0 = nsb * sp / KS, sb1 = nsb * (sp + 1) / KS;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const uint8_t* rowp = W + static_cast<size_t>(row) * nsb * gpu::dev::Sk<4>::kBytes + static_cast<size_t>(sb0) * gpu::dev::Sk<4>::kBytes;
    gpu::dev::row_dot<4, NT, false>(rowp, sb1 - sb0, act + static_cast<size_t>(sb0) * 256, K, N, 0, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) part[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < NT && threadIdx.x < N) {
        const int t = threadIdx.x;
        float g = 0.0f, u = 0.0f;
#pragma unroll
        for (int q = 0; q < KS; ++q) { g += part[q][t]; u += part[KS + q][t]; }
        out[static_cast<size_t>(t) * os + blockIdx.x] = g / (1.0f + expf(-g)) * u;
    }
}

void gemv_gu_swiglu(const DevMat& M, int I, const float* act, int N, float* out, int os, cudaStream_t st) {
    if (ws_ok(M, N, true, I)) { ws_launch(M, I, true, act, N, out, os, false, st); return; }
    if (r4_ok(M, N, true, I)) { r4_launch(M, I, true, act, N, out, os, false, st); return; }
    if (N <= 8) launch_k(st, k_gemv_s4_gu<8>, dim3(I), dim3(256), 0, M.p, I, M.cols, act, N, out, os);
    else launch_k(st, k_gemv_s4_gu<16>, dim3(I), dim3(256), 0, M.p, I, M.cols, act, N, out, os);
}

// the five draft layers' cond_proj(g_anchor) in one launch (N = 1): grid (rows / 2, 5)
struct Multi5 { const uint8_t* W[5]; float* out[5]; };
__global__ void __launch_bounds__(256) k_gemv_s4_multi5(Multi5 m, int rows, int K, const float* __restrict__ act5, int D_act) {
    pdl_trigger();
    pdl_wait();
    constexpr int KS = 4, RPB = 2;
    __shared__ float part[8];
    const int prob = blockIdx.y;
    const float* act = act5 + static_cast<size_t>(prob) * D_act;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rl = warp / KS, sp = warp % KS;
    const int row = blockIdx.x * RPB + rl, nsb = K / 256;
    const int sb0 = nsb * sp / KS, sb1 = nsb * (sp + 1) / KS;
    float acc[1] = {0.0f};
    if (row < rows) {
        const uint8_t* rowp = m.W[prob] + static_cast<size_t>(row) * nsb * gpu::dev::Sk<4>::kBytes + static_cast<size_t>(sb0) * gpu::dev::Sk<4>::kBytes;
        gpu::dev::row_dot<4, 1, false>(rowp, sb1 - sb0, act + static_cast<size_t>(sb0) * 256, K, 1, 0, lane, acc);
    }
    const float v = warp_sum(acc[0]);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (threadIdx.x < RPB) {
        const int rr = blockIdx.x * RPB + threadIdx.x;
        if (rr < rows) m.out[prob][rr] = part[threadIdx.x * KS] + part[threadIdx.x * KS + 1] + part[threadIdx.x * KS + 2] + part[threadIdx.x * KS + 3];
    }
}

// the anchor rows g^(i)[grow] of the five layers, side by side: ga5[i][d]
__global__ void k_gather_row5(const float* __restrict__ g, size_t layer_stride, const int* __restrict__ row, int D, float* __restrict__ ga5) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.y;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x) ga5[static_cast<size_t>(i) * D + d] = g[i * layer_stride + static_cast<size_t>(*row) * D + d];
}

// ---- self-test of the N = 4..8 GEMV kernels against the row-per-warp reference kernel on random S4_K matrices of the real shapes; returns the number of failures
}  // namespace

int dfly_gemv_selftest(std::string& report) {
    struct Case { int rows, K, N, acc, gu, pre; };
    const Case cases[] = {{6752, 2560, 8, 0, 0, 0}, {2560, 4096, 8, 1, 0, 0}, {2560, 5120, 8, 1, 0, 0}, {1024, 2560, 5, 0, 0, 0}, {10240, 2560, 8, 0, 1, 0}, {576, 512, 8, 0, 0, 0},
                          {6752, 2560, 8, 0, 0, 1}, {10240, 2560, 8, 0, 1, 1}};
    int fails = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (const Case& c : cases) {
        const int nsb = c.K / 256;
        const size_t wbytes = static_cast<size_t>(c.rows) * nsb * 134;
        std::vector<uint8_t> hw(wbytes);
        for (size_t i = 0; i < wbytes; ++i) hw[i] = static_cast<uint8_t>(rnd());
        for (size_t sbi = 0; sbi < static_cast<size_t>(c.rows) * nsb; ++sbi) {   // a finite half scale of about 0.02 and scale bytes of 100..255
            uint8_t* b = hw.data() + sbi * 134;
            const __half h = __float2half(0.01f + 0.00001f * static_cast<float>(rnd() % 2000));
            b[0] = reinterpret_cast<const uint8_t*>(&h)[0];
            b[1] = reinterpret_cast<const uint8_t*>(&h)[1];
            for (int g = 0; g < 4; ++g) b[2 + g] = static_cast<uint8_t>(100 + rnd() % 156);
        }
        std::vector<float> ha(static_cast<size_t>(c.N) * c.K);
        for (auto& v : ha) v = (static_cast<float>(rnd() % 20001) - 10000.0f) * 1e-4f;
        const int orow = c.gu ? c.rows / 2 : c.rows;
        std::vector<float> hinit(static_cast<size_t>(c.N) * orow);
        for (auto& v : hinit) v = (static_cast<float>(rnd() % 2001) - 1000.0f) * 1e-3f;
        uint8_t* dw = nullptr;
        float *da = nullptr, *dref = nullptr, *dr4 = nullptr, *dws = nullptr;
        cudaMalloc(&dw, wbytes);
        cudaMalloc(&da, ha.size() * 4);
        cudaMalloc(&dref, hinit.size() * 4);
        cudaMalloc(&dr4, hinit.size() * 4);
        cudaMalloc(&dws, hinit.size() * 4);
        cudaMemcpy(dw, hw.data(), wbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
        for (float* o : {dref, dr4, dws}) cudaMemcpy(o, hinit.data(), hinit.size() * 4, cudaMemcpyHostToDevice);
        DevMat M;
        M.p = dw; M.code = 4; M.rows = c.rows; M.cols = c.K;
        const int os = orow;
        const float eps = 1e-6f;
        float *dln = nullptr, *dcp = nullptr, *dzc = nullptr;
        const float* ra = da;                      // the activations the reference and the r4 kernel read
        if (c.pre) {                               // the input norm: reference = the stand-alone norm kernel, ws = the prologue of the GEMV
            std::vector<float> hl(c.K), hc(c.K);
            for (int i = 0; i < c.K; ++i) { hl[i] = 0.5f + 0.001f * static_cast<float>(rnd() % 1000); hc[i] = (static_cast<float>(rnd() % 2001) - 1000.0f) * 1e-3f; }
            cudaMalloc(&dln, c.K * 4); cudaMalloc(&dcp, c.K * 4); cudaMalloc(&dzc, ha.size() * 4);
            cudaMemcpy(dln, hl.data(), c.K * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dcp, hc.data(), c.K * 4, cudaMemcpyHostToDevice);
            if (c.gu) k_rms<<<c.N, 256>>>(da, dln, dzc, c.K, eps); else k_rms_add<<<c.N, 256>>>(da, dln, dcp, dzc, c.K, eps);
            ra = dzc;
        }
        if (c.gu) {
            k_gemv_s4_gu<8><<<orow, 256>>>(dw, orow, c.K, ra, c.N, dref, os);
            if (r4_ok(M, c.N, true, orow)) r4_launch(M, orow, true, ra, c.N, dr4, os, false, 0); else cudaMemcpy(dr4, dref, hinit.size() * 4, cudaMemcpyDeviceToDevice);
            if (ws_ok(M, c.N, true, orow)) ws_launch(M, orow, true, da, c.N, dws, os, false, 0, c.pre ? dln : nullptr, nullptr, eps); else cudaMemcpy(dws, dref, hinit.size() * 4, cudaMemcpyDeviceToDevice);
        } else {
            k_gemv_s4_small<8, 4><<<(c.rows + 1) / 2, 256>>>(dw, c.rows, c.K, ra, c.N, dref, os, c.acc);
            if (r4_ok(M, c.N, false, 0)) r4_launch(M, 0, false, ra, c.N, dr4, os, c.acc != 0, 0); else cudaMemcpy(dr4, dref, hinit.size() * 4, cudaMemcpyDeviceToDevice);
            if (ws_ok(M, c.N, false, 0)) ws_launch(M, 0, false, da, c.N, dws, os, c.acc != 0, 0, c.pre ? dln : nullptr, c.pre ? dcp : nullptr, eps); else cudaMemcpy(dws, dref, hinit.size() * 4, cudaMemcpyDeviceToDevice);
        }
        cudaDeviceSynchronize();
        std::vector<float> ref(hinit.size()), r4v(hinit.size()), wsv(hinit.size());
        cudaMemcpy(ref.data(), dref, ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(r4v.data(), dr4, ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(wsv.data(), dws, ref.size() * 4, cudaMemcpyDeviceToHost);
        double mx = 1e-30, e4 = 0, ew = 0;
        for (float v : ref) mx = std::max(mx, static_cast<double>(std::fabs(v)));
        for (size_t i = 0; i < ref.size(); ++i) {
            e4 = std::max(e4, std::fabs(static_cast<double>(r4v[i]) - ref[i]) / mx);
            ew = std::max(ew, std::fabs(static_cast<double>(wsv[i]) - ref[i]) / mx);
        }
        const bool r4u = c.gu ? r4_ok(M, c.N, true, orow) : r4_ok(M, c.N, false, 0), wsu = c.gu ? ws_ok(M, c.N, true, orow) : ws_ok(M, c.N, false, 0);
        const bool ok = e4 < 2e-6 && ew < 2e-6;
        if (!ok) ++fails;
        char buf[240];
        std::snprintf(buf, sizeof buf, "  gemv %s%s rows %d K %d N %d acc %d: r4 %s err %.2e, ws %s err %.2e (rel. to max |ref|)  %s\n", c.gu ? "gu" : "plain", c.pre ? "+norm" : "", c.rows, c.K, c.N, c.acc, r4u ? "used" : "n/a ", e4, wsu ? "used" : "n/a ", ew, ok ? "ok" : "FAIL");
        report += buf;
        cudaFree(dw); cudaFree(da); cudaFree(dref); cudaFree(dr4); cudaFree(dws);
        if (dln) { cudaFree(dln); cudaFree(dcp); cudaFree(dzc); }
    }
    return fails;
}

namespace {

}  // namespace

// ================================================================================================ the drafter
struct DflyDrafter::Buf {
    float *c = nullptr, *g = nullptr, *kvt = nullptr, *lat[5] = {};
    float *e = nullptr, *cat = nullptr, *z0 = nullptr, *z = nullptr, *zn = nullptr, *zc = nullptr, *qkg = nullptr, *latblk = nullptr, *qabs = nullptr, *scores = nullptr,
          *ctx = nullptr, *av = nullptr, *gg = nullptr, *aa = nullptr, *cp = nullptr, *ga = nullptr, *cp5 = nullptr, *ga5 = nullptr;
    float *pe = nullptr, *cat2 = nullptr, *hg = nullptr, *ha = nullptr, *zh = nullptr, *hout = nullptr, *slog = nullptr, *cand_v = nullptr, *hout_all = nullptr, *slog_dbg = nullptr;
    int* cand_i = nullptr;
    int* ids_dbg = nullptr;
    gpu::Q8Blk* q8 = nullptr;
};

bool DflyDrafter::init(const GpuModel& m, const SpecParams& p, int max_rows, int max_ctx, cudaStream_t st, std::string& err) {
    destroy();
    if (!m.dfl.loaded) { err = "the drafter weights are not loaded (LoadOptions::load_dfly)"; return false; }
    const Cfg& c = m.cfg;
    m_ = &m;
    st_ = st;
    params = p;
    D_ = c.D; H_ = c.H; KL_ = c.kv_lora; rope_ = c.rope; nope_ = c.nope; vh_ = c.vhead;
    I_ = m.dfl.inter; Vs_ = m.dfl.Vs; nt_ = m.dfl.n_taps; taps_ = m.dfl.taps;
    B_ = m.dfl.B;                       // the backbone always runs all B slots (trained with the full block in the key set); p.block caps how many are rolled out
    params.block = std::max(0, std::min(p.block, B_));
    rows_max_ = max_rows;
    cap_ = max_ctx + max_rows;
    if (D_ > kMaxD || B_ > kMaxB || KL_ > 512 || B_ < 1) { err = "DFly: unsupported geometry (hidden <= 4096, block <= 16, kv_lora <= 512)"; return false; }
    if (p.temp > 0.0f && (p.top_k < 1 || p.top_k > 64)) { err = "DFly sampling needs 1 <= top_k <= 64"; return false; }
    const int W = p.ctx_window > 0 ? std::min(p.ctx_window, max_ctx) : max_ctx;
    nmax_ = W + B_;
    b_ = new Buf();
    Buf& b = *b_;
    const int Wd = KL_ + rope_, Hq = H_ * (nope_ + rope_);
    auto al = [&](float*& ptr, size_t n) { return cu(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(float)), "cudaMalloc (drafter)", err); };
    bool ok = al(b.c, size_t(rows_max_) * D_) && al(b.g, size_t(5) * rows_max_ * D_) && al(b.kvt, size_t(rows_max_) * Wd);
    for (int i = 0; ok && i < 5; ++i) ok = al(b.lat[i], size_t(cap_) * Wd);
    ok = ok && al(b.e, D_) && al(b.cat, 2 * D_) && al(b.z0, D_) && al(b.z, size_t(B_) * D_) && al(b.zn, size_t(B_) * D_) && al(b.zc, size_t(B_) * D_) && al(b.qkg, size_t(B_) * (Hq + Wd + H_)) &&
         al(b.latblk, size_t(B_) * Wd) && al(b.qabs, size_t(B_) * H_ * KL_) && al(b.scores, size_t(H_) * B_ * nmax_) && al(b.ctx, size_t(B_) * H_ * KL_) &&
         al(b.av, size_t(B_) * H_ * vh_) && al(b.gg, size_t(B_) * 2 * I_) && al(b.aa, size_t(B_) * I_) && al(b.cp, D_) && al(b.ga, D_) && al(b.cp5, size_t(5) * D_) && al(b.ga5, size_t(5) * D_) && al(b.pe, D_) && al(b.cat2, 2 * D_) &&
         al(b.hg, 2 * D_) && al(b.ha, D_) && al(b.zh, D_) && al(b.hout, D_) && al(b.slog, Vs_) && al(b.cand_v, 64) && al(b.hout_all, size_t(B_) * D_) && al(b.slog_dbg, size_t(B_) * Vs_);
    ok = ok && cu(cudaMalloc(reinterpret_cast<void**>(&b.q8), size_t(B_) * (std::max(5120, std::max(I_, 4096)) / 64) * sizeof(gpu::Q8Blk)), "cudaMalloc (drafter q8)", err) && cu(cudaMalloc(reinterpret_cast<void**>(&b.cand_i), 64 * sizeof(int)), "cudaMalloc (drafter)", err) && cu(cudaMalloc(reinterpret_cast<void**>(&d_st_), sizeof(SpecDevState)), "cudaMalloc", err) &&
         cu(cudaMalloc(reinterpret_cast<void**>(&d_cfg_), sizeof(SpecCfgDev)), "cudaMalloc", err) && cu(cudaMalloc(reinterpret_cast<void**>(&q_tok_), size_t(B_) * 64 * sizeof(int)), "cudaMalloc", err) &&
         al(q_p_, size_t(B_) * 64) && cu(cudaMalloc(reinterpret_cast<void**>(&q_n_), size_t(B_) * sizeof(int)), "cudaMalloc", err);
    if (!ok) return false;
    SpecCfgDev hc{};
    hc.temp = p.temp; hc.top_p = p.top_p; hc.top_k = p.top_k; hc.block = params.block; hc.cut = p.cut; hc.ctx_window = p.ctx_window; hc.rerank = p.rerank ? 1 : 0; hc.seed = p.seed;
    SpecDevState hs;
    std::memset(&hs, 0, sizeof hs);
    if (!cu(cudaMemcpy(d_cfg_, &hc, sizeof hc, cudaMemcpyHostToDevice), "cudaMemcpy", err) || !cu(cudaMemcpy(d_st_, &hs, sizeof hs, cudaMemcpyHostToDevice), "cudaMemcpy", err)) return false;
    cudaMemset(q_n_, 0, size_t(B_) * sizeof(int));
    cudaFuncSetAttribute(k_scores, cudaFuncAttributeMaxDynamicSharedMemorySize, B_ * Wd * 4);
    return true;
}

bool DflyDrafter::init_mtp(const GpuModel& m, const SpecParams& p, cudaStream_t st, std::string& err) {
    destroy();
    m_ = &m;
    st_ = st;
    params = p;
    B_ = std::max(1, std::min(p.block, kMaxB));
    params.block = B_;
    if (p.temp > 0.0f && (p.top_k < 1 || p.top_k > 64)) { err = "MTP sampling needs 1 <= top_k <= 64"; return false; }
    bool ok = cu(cudaMalloc(reinterpret_cast<void**>(&d_st_), sizeof(SpecDevState)), "cudaMalloc", err) && cu(cudaMalloc(reinterpret_cast<void**>(&d_cfg_), sizeof(SpecCfgDev)), "cudaMalloc", err) &&
              cu(cudaMalloc(reinterpret_cast<void**>(&q_tok_), size_t(B_) * 64 * sizeof(int)), "cudaMalloc", err) && cu(cudaMalloc(reinterpret_cast<void**>(&q_p_), size_t(B_) * 64 * sizeof(float)), "cudaMalloc", err) &&
              cu(cudaMalloc(reinterpret_cast<void**>(&q_n_), size_t(B_) * sizeof(int)), "cudaMalloc", err);
    if (!ok) return false;
    SpecCfgDev hc{};
    hc.temp = p.temp; hc.top_p = p.top_p; hc.top_k = p.top_k; hc.block = B_; hc.cut = 0.0f; hc.ctx_window = 0; hc.rerank = 0; hc.seed = p.seed;
    SpecDevState hs;
    std::memset(&hs, 0, sizeof hs);
    if (!cu(cudaMemcpy(d_cfg_, &hc, sizeof hc, cudaMemcpyHostToDevice), "cudaMemcpy", err) || !cu(cudaMemcpy(d_st_, &hs, sizeof hs, cudaMemcpyHostToDevice), "cudaMemcpy", err)) return false;
    cudaMemset(q_n_, 0, size_t(B_) * sizeof(int));
    cudaMemset(q_p_, 0, size_t(B_) * 64 * sizeof(float));
    cudaMemset(q_tok_, 0, size_t(B_) * 64 * sizeof(int));
    return true;
}

void DflyDrafter::destroy() {
    if (b_) {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        Buf& b = *b_;
        f(b.c); f(b.g); f(b.kvt); for (auto*& p : b.lat) f(p);
        f(b.e); f(b.cat); f(b.z0); f(b.z); f(b.zn); f(b.zc); f(b.qkg); f(b.latblk); f(b.qabs); f(b.scores); f(b.ctx); f(b.av); f(b.gg); f(b.aa); f(b.cp); f(b.ga); f(b.cp5); f(b.ga5);
        f(b.pe); f(b.cat2); f(b.hg); f(b.ha); f(b.zh); f(b.hout); f(b.slog); f(b.cand_v); f(b.hout_all); f(b.slog_dbg); f(b.cand_i); if (b.q8) { cudaFree(b.q8); b.q8 = nullptr; }
        delete b_;
        b_ = nullptr;
    }
    auto f2 = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f2(d_st_); f2(d_cfg_); f2(q_tok_); f2(q_p_); f2(q_n_);
}

void DflyDrafter::reset() { k_reset_state<<<1, 32, 0, st_>>>(d_st_); }
void DflyDrafter::commit() { k_commit<<<1, 32, 0, st_>>>(d_st_); }
void DflyDrafter::set_sampling(float temp, float top_p, int top_k, uint64_t seed) {
    params.temp = temp;
    params.top_p = top_p;
    params.top_k = top_k;
    params.seed = seed;
    SpecCfgDev hc{};
    hc.temp = temp; hc.top_p = top_p; hc.top_k = top_k; hc.block = params.block; hc.cut = params.cut; hc.ctx_window = params.ctx_window; hc.rerank = params.rerank ? 1 : 0; hc.seed = seed;
    cudaMemcpy(d_cfg_, &hc, sizeof hc, cudaMemcpyHostToDevice);   // blocking: nothing of the previous cycle is in flight when a request starts
    const unsigned long long zero = 0;
    cudaMemcpy(&d_st_->ctr, &zero, sizeof zero, cudaMemcpyHostToDevice);   // the Philox stream of a request restarts: the same seed gives the same tokens
}
void DflyDrafter::set_nacc(int nacc, int hrow, int grow) { k_set_nacc<<<1, 32, 0, st_>>>(d_st_, nacc, hrow, grow); }

void DflyDrafter::update(const float* taps, int rows) {
    Buf& b = *b_;
    const DflyWeights& W = m_->dfl;
    const Cfg& c = m_->cfg;
    const int Wd = KL_ + rope_;
    if (params.split && rows <= 16) gemv_small(W.fc, taps, rows, b.c, D_, false, st_);
    else gpu::gemv_sk(W.fc.p, W.fc.code, W.fc.rows, W.fc.cols, taps, false, rows, b.c, D_, false, st_);
    CondNorms cn;
    for (int i = 0; i < 5; ++i) cn.p[i] = W.cond_norms[i];
    launch_k(st_, k_cond, dim3(rows), dim3(256), 0, b.c, W.fc_b, taps, W.w_fuse, cn, b.g, rows_max_, D_, nt_, c.eps);
    for (int i = 0; i < 5; ++i) {
        const DflyLayerW& L = W.L[i];
        if (params.split && rows <= 16) gemv_small(L.kva, b.g + static_cast<size_t>(i) * rows_max_ * D_, rows, b.kvt, Wd, false, st_);
        else gpu::gemv_sk(L.kva.p, L.kva.code, L.kva.rows, L.kva.cols, b.g + static_cast<size_t>(i) * rows_max_ * D_, false, rows, b.kvt, Wd, false, st_);
        launch_k(st_, k_latent, dim3(rows), dim3(256), 0, b.kvt, Wd, L.kvln, b.lat[i], &d_st_->len, KL_, rope_, c.eps);
    }
}

void DflyDrafter::draft(const float* hfin, int* ids, int K) {
    Buf& b = *b_;
    if (K < 0 || K > params.block) K = params.block;
    if (K == 0) { launch_k(st_, k_dcut, dim3(1), dim3(32), 0, d_cfg_, d_st_, 0); return; }
    const DflyWeights& W = m_->dfl;
    const Cfg& c = m_->cfg;
    const int Wd = KL_ + rope_, Hq = H_ * (nope_ + rope_), B = B_, D = D_, Ltot = Hq + Wd + H_;
    const float eps = c.eps;
    const int Wwin = params.ctx_window > 0 ? nmax_ - B_ : 0;
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope_ + rope_));
    const int tiles = (nmax_ + kKeyTile - 1) / kKeyTile;
    // the fused attention needs the block queries in groups of 4, KL a multiple of 32 up to 512 and the scores in shared memory (the 96-row window; --spec-ctx 0 / large windows use the kernels below)
    const bool fused_attn = params.fuse && B % 4 == 0 && KL_ % 32 == 0 && KL_ >= 128 && KL_ <= 512 && nope_ <= KL_ && (4 * (2 * KL_ + rope_ + nmax_)) * 4 <= 46000;
    static const bool ws_pre = [] { const char* e = std::getenv("L32_PRE"); return !e || std::atoi(e) != 0; }();   // input norms fused into the weight-streaming GEMV prologue
    static const bool at4_env = [] { const char* e = std::getenv("L32_AT4"); return e && std::atoi(e) != 0; }();   // the four-kernel attention measures faster eagerly but slower in the graph: off by default
    const bool at4 = at4_env && params.fuse && B == 8 && KL_ == 512 && vh_ == 128 && nope_ == 128 && (8 * nope_ * 4) <= 48 * 1024;
    auto gemv = [&](const DevMat& M, const float* act, int N, float* out, int os, bool acc) {
        if (params.split) gemv_small(M, act, N, out, os, acc, st_); else gpu::gemv_sk(M.p, M.code, M.rows, M.cols, act, false, N, out, os, acc, st_);
    };
    // the 8-row GEMVs of the backbone are FMA-bound (8 dot products per decoded weight): tensor-core tiles for N >= 8 when asked (fp16 tiles, fp32 accumulate; the draft only has to be good, the verify is exact)
    const int tc_save = gpu::g_tc_min_n;
    if (params.tc) gpu::g_tc_min_n = 8;
    struct Restore { int v; ~Restore() { gpu::g_tc_min_n = v; } } restore_tc{tc_save};
    // Q8_1 activations (dp4a) for the 8-row projections of the backbone: the float path decodes each weight and does 8 FMAs, this one 2 dp4a per token
    auto gemv8 = [&](const DevMat& M, const float* act, int N, float* out, int os, bool acc) {
        if (params.q8 && N > 1) {
            gpu::quant_q8(act, b.q8, N, M.cols, false, st_);
            gpu::gemv_sk(M.p, M.code, M.rows, M.cols, b.q8, true, N, out, os, acc, st_);
        } else {
            gemv(M, act, N, out, os, acc);
        }
    };
    auto mark = [&](const char* name) { if (!prof) return; cudaEvent_t e; cudaEventCreate(&e); cudaEventRecord(e, st_); marks.emplace_back(name, e); };
    mark("start");
    // anchor -> z block
    gpu::embed_s8k(m_->embed.p, D, ids, 1, b.e, st_);
    launch_k(st_, k_anchor_cat, dim3(1), dim3(256), 0, b.e, hfin, &d_st_->hrow, W.enorm, W.hnorm, b.cat, D, eps);
    gemv(W.eh, b.cat, 1, b.z0, D, false);
    launch_k(st_, k_slot_add, dim3((B * D + 255) / 256), dim3(256), 0, b.z0, W.slot, b.z, B, D);
    // cond_proj(g_anchor[i]) of the five layers does not depend on z: one gather and one GEMV launch for all of them
    const bool cond_batched = params.split && W.L[0].cond.code == 4 && D % 256 == 0;
    if (cond_batched) {
        launch_k(st_, k_gather_row5, dim3(dim3((D + 255) / 256, 5)), dim3(256), 0, b.g, static_cast<size_t>(rows_max_) * D, &d_st_->grow, D, b.ga5);
        Multi5 m5;
        for (int i = 0; i < 5; ++i) { m5.W[i] = W.L[i].cond.p; m5.out[i] = b.cp5 + static_cast<size_t>(i) * D; }
        launch_k(st_, k_gemv_s4_multi5, dim3(dim3((D + 1) / 2, 5)), dim3(256), 0, m5, D, D, b.ga5, D);
    }
    mark("anchor (eh_proj + cond_proj of all layers)");
    for (int i = 0; i < 5; ++i) {
        const DflyLayerW& L = W.L[i];
        if (!cond_batched) {
            launch_k(st_, k_gather_row, dim3((D + 255) / 256), dim3(256), 0, b.g + static_cast<size_t>(i) * rows_max_ * D, &d_st_->grow, D, b.ga);
            gemv(L.cond, b.ga, 1, b.cp, D, false);
        }
        const float* cpi = cond_batched ? b.cp5 + static_cast<size_t>(i) * D : b.cp;
        if (ws_pre && ws_ok(L.qkg, B, false, 0) && L.qkg.cols == D) {
            mark("layer: norm + cond_proj");
            ws_launch(L.qkg, 0, false, b.z, B, b.qkg, Ltot, false, st_, L.ln1, cpi, eps);   // RMSNorm(z) * ln1 + cond in the prologue, then [q | kv_a | gate logits] of the 8 slots
        } else {
            launch_k(st_, k_rms_add, dim3(B), dim3(256), 0, b.z, L.ln1, cpi, b.zc, D, eps);
            mark("layer: norm + cond_proj");
            gemv8(L.qkg, b.zc, B, b.qkg, Ltot, false);                         // [q | kv_a | gate logits] of the 8 slots in one pass
        }
        const float* qp = b.qkg;
        launch_k(st_, k_latent, dim3(B), dim3(256), 0, b.qkg + Hq, Ltot, L.kvln, b.latblk, nullptr, KL_, rope_, eps);
        const float* gatep = b.qkg + Hq + Wd;
        mark("layer: q / kv_a / g projections");
        if (at4) {
            launch_k(st_, k_at_qabs, dim3(H_, 8), dim3(256), static_cast<size_t>(8) * nope_ * 4, qp, Ltot, L.wk, b.qabs, H_, nope_, rope_, KL_);
            launch_k(st_, k_scores, dim3(H_, tiles), dim3(256), static_cast<size_t>(B) * Wd * 4, b.qabs, qp, Ltot, b.lat[i], b.latblk, &d_st_->len, Wwin, B, H_, nope_, rope_, KL_, nmax_, scale, b.scores);
            launch_k(st_, k_at_ctx, dim3(H_, 8), dim3(256), static_cast<size_t>(8) * nmax_ * 4, b.scores, b.lat[i], b.latblk, &d_st_->len, Wwin, H_, KL_, rope_, nmax_, b.ctx);
            launch_k(st_, k_at_vproj, dim3(H_, 8), dim3(256), static_cast<size_t>(8) * KL_ * 4, b.ctx, L.wv, gatep, Ltot, b.av, H_, vh_, KL_);
        } else if (fused_attn) {
            static const int qpb = [] { const char* e = std::getenv("L32_QPB"); return e ? std::atoi(e) : 1; }();   // tuning knob of the experiments (1, 2, 4 block queries per CUDA block)
#define L32_ATT(Q_) launch_k(st_, k_attn_fused<Q_>, dim3(dim3(H_, B / Q_)), dim3(KL_), (static_cast<size_t>(Q_) * (2 * KL_ + rope_ + nmax_)) * sizeof(float), qp, Ltot, L.wk, L.wv, b.lat[i], b.latblk, &d_st_->len, Wwin, gatep, Ltot, B, H_, nope_, rope_, KL_, vh_, nmax_, scale, b.av)
            if (qpb == 1) L32_ATT(1); else if (qpb == 2) L32_ATT(2); else if (qpb == 8) L32_ATT(8); else L32_ATT(4);
#undef L32_ATT
        } else {
        k_qabs<<<dim3(B, H_), 256, nope_ * 4, st_>>>(qp, Ltot, L.wk, b.qabs, H_, nope_, rope_, KL_);
        k_scores<<<dim3(H_, tiles), 256, B * Wd * 4, st_>>>(b.qabs, qp, Ltot, b.lat[i], b.latblk, &d_st_->len, Wwin, B, H_, nope_, rope_, KL_, nmax_, scale, b.scores);
        k_softmax<<<H_ * B, 256, 0, st_>>>(b.scores, &d_st_->len, Wwin, B, nmax_);
        k_ctx<<<dim3(H_, B), 256, 0, st_>>>(b.scores, b.lat[i], b.latblk, &d_st_->len, Wwin, B, H_, KL_, rope_, nmax_, b.ctx);
        k_vproj<<<dim3(B, H_), 256, KL_ * 4, st_>>>(b.ctx, L.wv, gatep, Ltot, b.av, H_, vh_, KL_);
        }
        mark("layer: attention kernels");
        gemv8(L.dense, b.av, B, b.z, D, true);
        mark("layer: dense");
        if (ws_pre && ws_ok(L.gu, B, true, I_) && L.gu.cols == D) {
            ws_launch(L.gu, I_, true, b.z, B, b.aa, I_, false, st_, L.ln2, nullptr, eps);   // RMSNorm(z) * ln2 in the prologue, [gate | up] and the SwiGLU in one pass
        } else if (params.split && !params.q8 && L.gu.code == 4 && B <= 16) {
            launch_k(st_, k_rms, dim3(B), dim3(256), 0, b.z, L.ln2, b.zn, D, eps);
            gemv_gu_swiglu(L.gu, I_, b.zn, B, b.aa, I_, st_);                // [gate | up] and the SwiGLU in one pass
        } else {
            launch_k(st_, k_rms, dim3(B), dim3(256), 0, b.z, L.ln2, b.zn, D, eps);
            gemv8(L.gu, b.zn, B, b.gg, 2 * I_, false);
            gpu::swiglu(b.gg, 2 * I_, b.gg + I_, 2 * I_, 0.0f, true, b.aa, I_, B, I_, st_);
        }
        mark("layer: gate / up / swiglu");
        gemv8(L.down, b.aa, B, b.z, D, true);
        mark("layer: down");
    }
    // left-to-right sweep: hidden correction, confidence, screen head, pick
    for (int k = 0; k < K; ++k) {
        launch_k(st_, k_hc_in, dim3(1), dim3(256), 0, m_->embed.p, ids + k, b.z + static_cast<size_t>(k) * D, W.hc_z, W.hc_e, b.cat2, D, eps);
        if (params.split && W.hcgu.code == 4) gemv_gu_swiglu(W.hcgu, D, b.cat2, 1, b.ha, D, st_);
        else {
            gemv(W.hcgu, b.cat2, 1, b.hg, 2 * D, false);
            gpu::swiglu(b.hg, 2 * D, b.hg + D, 2 * D, 0.0f, true, b.ha, D, 1, D, st_);
        }
        gemv(W.hc_down, b.ha, 1, b.zh, D, false);
        launch_k(st_, k_hc_out, dim3(1), dim3(256), 0, b.z + static_cast<size_t>(k) * D, b.zh, W.final_norm, W.conf_w, W.conf_b, b.hout, d_st_, k, D, eps);
        mark("sweep: hidden correction");
        gemv(W.screen, b.hout, 1, b.slog, Vs_, false);
        mark("sweep: screen head gemv");
        gpu::topk_rows(b.slog, 1, Vs_, Vs_, 64, b.cand_v, b.cand_i, st_);
        mark("sweep: top-64");
        launch_k(st_, k_pick, dim3(1), dim3(256), 0, d_cfg_, d_st_, k, b.cand_v, b.cand_i, W.screen_ids, m_->head.p, D, b.hout, ids, q_tok_, q_p_, q_n_, -1);
        if (debug_keep) {
            cudaMemcpyAsync(b.hout_all + static_cast<size_t>(k) * D, b.hout, D * 4, cudaMemcpyDeviceToDevice, st_);
            cudaMemcpyAsync(b.slog_dbg + static_cast<size_t>(k) * Vs_, b.slog, static_cast<size_t>(Vs_) * 4, cudaMemcpyDeviceToDevice, st_);
        }
    }
    mark("sweep: pick (rerank + sample)");
    launch_k(st_, k_dcut, dim3(1), dim3(32), 0, d_cfg_, d_st_, K);
}

std::string DflyDrafter::profile_report(const float* hfin, int* ids, int K, int reps) {
    std::map<std::string, double> acc;
    std::vector<std::string> order;
    double total = 0;
    prof = true;
    draft(hfin, ids, K);   // warm-up
    cudaStreamSynchronize(st_);
    for (auto& m : marks) cudaEventDestroy(m.second);
    for (int r = 0; r < reps; ++r) {
        marks.clear();
        draft(hfin, ids, K);
        cudaStreamSynchronize(st_);
        for (size_t i = 1; i < marks.size(); ++i) {
            float ms = 0;
            cudaEventElapsedTime(&ms, marks[i - 1].second, marks[i].second);
            if (!acc.count(marks[i].first)) order.push_back(marks[i].first);
            acc[marks[i].first] += ms;
            total += ms;
        }
        for (auto& m : marks) cudaEventDestroy(m.second);
        marks.clear();
    }
    prof = false;
    std::string out;
    char buf[200];
    std::snprintf(buf, sizeof buf, "draft(K=%d) GPU time %.3f ms (eager, summed between stage marks)\n", K, total / reps);
    out += buf;
    for (const auto& n : order) { std::snprintf(buf, sizeof buf, "  %-34s %8.3f ms  %5.1f %%\n", n.c_str(), acc[n] / reps, 100.0 * acc[n] / std::max(1e-12, total)); out += buf; }
    return out;
}

bool DflyDrafter::debug_block(std::vector<float>& z, std::vector<float>& hout, std::vector<float>& conf, std::vector<float>& screen) {
    Buf& b = *b_;
    cudaStreamSynchronize(st_);
    z.resize(static_cast<size_t>(B_) * D_);
    hout.resize(static_cast<size_t>(B_) * D_);
    screen.resize(static_cast<size_t>(B_) * Vs_);
    conf.resize(16);
    SpecDevState hs;
    cudaMemcpy(z.data(), b.z, z.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hout.data(), b.hout_all, hout.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(screen.data(), b.slog_dbg, screen.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&hs, d_st_, sizeof hs, cudaMemcpyDeviceToHost);
    std::copy(hs.conf, hs.conf + 16, conf.begin());
    return cudaGetLastError() == cudaSuccess;
}

int DflyDrafter::cache_len() {
    cudaStreamSynchronize(st_);
    SpecDevState hs;
    cudaMemcpy(&hs, d_st_, sizeof hs, cudaMemcpyDeviceToHost);
    return hs.len;
}

bool DflyDrafter::debug_cache(int layer, int rows, std::vector<float>& out) {
    cudaStreamSynchronize(st_);
    out.resize(static_cast<size_t>(rows) * (KL_ + rope_));
    return cudaMemcpy(out.data(), b_->lat[layer], out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace strata::ling32

// ================================================================================================ device-side cycle steps
namespace strata::ling32::gpu {
namespace {

__global__ void k_accept(const SpecCfgDev* __restrict__ cfg, SpecDevState* st, const float* __restrict__ tv, const int* __restrict__ ti, int K, int N, int* __restrict__ ids,
                         const int* __restrict__ q_tok, const float* __restrict__ q_p, const int* __restrict__ q_n) {
    if (threadIdx.x != 0) return;
    const int D = N - 1;
    int a = 0, bonus;
    if (cfg->temp <= 0.0f) {
        while (a < D && ids[a + 1] == ti[static_cast<size_t>(a) * K]) ++a;
        bonus = ti[static_cast<size_t>(a) * K];
    } else {
        float pn[64], r[64];
        int cut = 0;
        bool rejected = false;
        bonus = -1;
        for (int i = 1; i <= D; ++i) {
            trunc_probs(tv + static_cast<size_t>(i - 1) * K, K, cfg->temp, cfg->top_p, pn, cut);
            const int t = ids[i];
            float p_t = 0.0f, q_t = 0.0f;
            for (int j = 0; j < cut; ++j) if (ti[static_cast<size_t>(i - 1) * K + j] == t) p_t = pn[j];
            for (int j = 0; j < q_n[i - 1]; ++j) if (q_tok[static_cast<size_t>(i - 1) * 64 + j] == t) q_t = q_p[static_cast<size_t>(i - 1) * 64 + j];
            const float u = philox_u(cfg->seed, st->ctr, static_cast<unsigned>((i - 1) * 4));
            if (q_t > 0.0f && u * q_t < p_t) { a = i; continue; }
            // rejected: sample from the residual max(0, p - q)
            float sum = 0.0f;
            for (int j = 0; j < cut; ++j) {
                float qq = 0.0f;
                const int tj = ti[static_cast<size_t>(i - 1) * K + j];
                for (int l = 0; l < q_n[i - 1]; ++l) if (q_tok[static_cast<size_t>(i - 1) * 64 + l] == tj) qq = q_p[static_cast<size_t>(i - 1) * 64 + l];
                r[j] = fmaxf(0.0f, pn[j] - qq);
                sum += r[j];
            }
            if (!(sum > 0.0f)) { for (int j = 0; j < cut; ++j) r[j] = pn[j]; sum = 1.0f; }
            const float u2 = philox_u(cfg->seed, st->ctr, static_cast<unsigned>((i - 1) * 4 + 1)) * sum;
            float acc = 0.0f;
            int pick = cut - 1;
            for (int j = 0; j < cut; ++j) { acc += r[j]; if (u2 < acc) { pick = j; break; } }
            bonus = ti[static_cast<size_t>(i - 1) * K + pick];
            rejected = true;
            break;
        }
        if (!rejected) {
            trunc_probs(tv + static_cast<size_t>(D) * K, K, cfg->temp, cfg->top_p, pn, cut);
            const float u = philox_u(cfg->seed, st->ctr, static_cast<unsigned>(D * 4 + 2));
            float acc = 0.0f;
            int pick = cut - 1;
            for (int j = 0; j < cut; ++j) { acc += pn[j]; if (u < acc) { pick = j; break; } }
            bonus = ti[static_cast<size_t>(D) * K + pick];
        }
    }
    st->out[0] = a;
    for (int i = 1; i <= a; ++i) st->out[i] = ids[i];
    st->out[a + 1] = bonus;
    st->out[11] = 0;
    st->out[12] = N;
    ids[0] = bonus;
    st->nacc = a + 1;
    st->hrow = a;
    st->grow = a;
    st->ctr += 1;
}

__global__ void k_first(const SpecCfgDev* __restrict__ cfg, SpecDevState* st, const float* __restrict__ tv, const int* __restrict__ ti, int K, int* __restrict__ ids) {
    if (threadIdx.x != 0) return;
    int tok;
    if (cfg->temp <= 0.0f) {
        tok = ti[0];
    } else {
        float pn[64];
        int cut;
        trunc_probs(tv, K, cfg->temp, cfg->top_p, pn, cut);
        const float u = philox_u(cfg->seed, st->ctr, 999u);
        float acc = 0.0f;
        int pick = cut - 1;
        for (int j = 0; j < cut; ++j) { acc += pn[j]; if (u < acc) { pick = j; break; } }
        tok = ti[pick];
    }
    st->out[0] = 0;
    st->out[1] = tok;
    st->out[11] = 1;
    st->out[12] = 1;
    ids[0] = tok;
    st->ctr += 1;
}

__global__ void k_kda_rollback(float* __restrict__ S_pool, const float* __restrict__ snap, float* __restrict__ hist_pool, const float* __restrict__ hist_ext, int n_kda, size_t S_sz, int C, int N,
                               int slots, int ext_len, const SpecDevState* st) {
    const int a = st->nacc - 1;
    if (a >= N - 1) return;                 // everything accepted: the live state is the one after the last token
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, nth = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < static_cast<size_t>(n_kda) * S_sz; i += nth) {
        const size_t k = i / S_sz, o = i - k * S_sz;
        S_pool[i] = snap[(k * slots + a) * S_sz + o];
    }
    const size_t hsz = static_cast<size_t>(3) * C * 3;     // [which][c][3]
    for (size_t i = tid; i < static_cast<size_t>(n_kda) * 3 * C; i += nth) {
        const size_t k = i / (3 * C), wc = i - k * 3 * C;   // wc = which * C + c
        const float* ex = hist_ext + (k * 3 * C + wc) * ext_len;
        float* hp = hist_pool + k * hsz + wc * 3;
        const int n = st->nacc;
        hp[0] = ex[n];
        hp[1] = ex[n + 1];
        hp[2] = ex[n + 2];
    }
}

__global__ void k_pos_advance(int* d_pos, const SpecDevState* st) {
    if (threadIdx.x == 0) *d_pos += st->nacc;
}

__global__ void k_count_unique(const int* __restrict__ ridx, int P, int n_exp, int* out) {
    __shared__ unsigned bits[32];
    if (threadIdx.x < 32) bits[threadIdx.x] = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < P; i += blockDim.x) { const int e = ridx[i]; if (e >= 0 && e < n_exp) atomicOr(&bits[e >> 5], 1u << (e & 31)); }
    __syncthreads();
    if (threadIdx.x == 0) { int n = 0; for (int w = 0; w < (n_exp + 31) / 32; ++w) n += __popc(bits[w]); atomicAdd(out, n); }
}

__global__ void k_unit_probs(const float* v, int n, float temp, float top_p, float* pn, int* cut) {
    if (threadIdx.x == 0) { int c; trunc_probs(v, n, temp, top_p, pn, c); *cut = c; }
}

// ---- MTP drafting helpers
__global__ void __launch_bounds__(256) k_mtp_cat(const float* __restrict__ E, const float* __restrict__ X, const float* __restrict__ wfin, const float* __restrict__ wen, const float* __restrict__ whn,
                                                 float eps, float* __restrict__ cat, int D) {
    __shared__ float sm[32];
    const int r = blockIdx.x;
    const float* e = E + static_cast<size_t>(r) * D;
    const float* x = X + static_cast<size_t>(r) * D;
    float* o = cat + static_cast<size_t>(r) * 2 * D;
    float s = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) s += e[d] * e[d];
    const float ie = rsqrtf(block_sum(s, sm) / D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) o[d] = e[d] * ie * wen[d];
    float it = 1.0f;
    if (wfin) {
        s = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) s += x[d] * x[d];
        it = rsqrtf(block_sum(s, sm) / D + eps);
    }
    s = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float t = wfin ? x[d] * it * wfin[d] : x[d]; s += t * t; }
    const float i2 = rsqrtf(block_sum(s, sm) / D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float t = wfin ? x[d] * it * wfin[d] : x[d]; o[D + d] = t * i2 * whn[d]; }
}

__global__ void k_mtp_nxt(const SpecDevState* __restrict__ st, const int* __restrict__ ids, int N, int* __restrict__ nxt) {
    const int a = st->out[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) nxt[i] = i <= a ? st->out[1 + i] : ids[min(i + 1, N - 1)];
}

__global__ void k_mtp_pos(const int* __restrict__ d_pos, int off, int* __restrict__ dst) {
    if (threadIdx.x == 0) *dst = *d_pos + off;
}

__global__ void k_mtp_gather(const float* __restrict__ src, const SpecDevState* __restrict__ st, int row_fixed, int D, float* __restrict__ dst) {
    const int row = row_fixed >= 0 ? row_fixed : st->out[0];
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[d] = src[static_cast<size_t>(row) * D + d];
}

__global__ void k_mtp_setk(SpecDevState* st, int K) {
    if (threadIdx.x == 0) { st->dnext = K; st->out[10] = K; }
}

// the 64 candidates (sorted by value desc, ties by lower token id) -> a draft token drawn like the target does (top-k, temperature, top-p), and its q record
__global__ void k_mtp_pick(const SpecCfgDev* __restrict__ cfg, SpecDevState* st, int slot, const float* __restrict__ cv, const int* __restrict__ ci, int* __restrict__ ids, int* __restrict__ q_tok,
                           float* __restrict__ q_p, int* __restrict__ q_n) {
    if (threadIdx.x != 0) return;
    float* qp = q_p + static_cast<size_t>(slot) * 64;
    int* qt = q_tok + static_cast<size_t>(slot) * 64;
    int tok;
    if (cfg->temp <= 0.0f) {
        tok = ci[0];
        qt[0] = tok;
        qp[0] = 1.0f;
        q_n[slot] = 1;
    } else {
        float pn[64];
        const int ke = min(max(cfg->top_k, 1), 64);
        int cut;
        trunc_probs(cv, ke, cfg->temp, cfg->top_p, pn, cut);
        const float u = philox_u(cfg->seed, st->ctr, 200u + slot);
        float acc = 0.0f;
        int pick = cut - 1;
        for (int i = 0; i < cut; ++i) { acc += pn[i]; if (u < acc) { pick = i; break; } }
        tok = ci[pick];
        for (int i = 0; i < cut; ++i) { qt[i] = ci[i]; qp[i] = pn[i]; }
        q_n[slot] = cut;
    }
    ids[slot + 1] = tok;
}

}  // namespace

void mtp_cat(const float* E, const float* X, const float* wfin, const float* wen, const float* whn, float eps, float* cat, int N, int D, cudaStream_t s) { k_mtp_cat<<<N, 256, 0, s>>>(E, X, wfin, wen, whn, eps, cat, D); }
void mtp_nxt(const SpecDevState* st, const int* ids, int N, int* nxt, cudaStream_t s) { k_mtp_nxt<<<1, 32, 0, s>>>(st, ids, N, nxt); }
void mtp_pos(const int* d_pos, int off, int* dst, cudaStream_t s) { k_mtp_pos<<<1, 32, 0, s>>>(d_pos, off, dst); }
void mtp_gather(const float* src, const SpecDevState* st, int row_fixed, int D, float* dst, cudaStream_t s) { k_mtp_gather<<<1, 256, 0, s>>>(src, st, row_fixed, D, dst); }
void mtp_pick(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, int* ids, int* q_tok, float* q_p, int* q_n, cudaStream_t s) { k_mtp_pick<<<1, 32, 0, s>>>(cfg, st, slot, cv, ci, ids, q_tok, q_p, q_n); }
void mtp_setk(SpecDevState* st, int K, cudaStream_t s) { k_mtp_setk<<<1, 32, 0, s>>>(st, K); }
void mtp_pick_rr(const SpecCfgDev* cfg, SpecDevState* st, int slot, const float* cv, const int* ci, const uint8_t* head, int D, const float* hout, int* ids, int* q_tok, float* q_p, int* q_n, cudaStream_t s) {
    k_pick<<<1, 256, 0, s>>>(cfg, st, slot, cv, ci, nullptr, head, D, hout, ids, q_tok, q_p, q_n, 1);
}

namespace {
}  // namespace

void topk_rows(const float* x, int rows, int V, long stride, int K, float* ov, int* oi, cudaStream_t s) { topk_kernel<<<rows, kTopkThreads, 0, s>>>(x, V, stride, K, ov, oi); }
void spec_accept(const SpecCfgDev* cfg, SpecDevState* st, const float* tv, const int* ti, int K, int N, int* ids, const int* q_tok, const float* q_p, const int* q_n, cudaStream_t s) {
    k_accept<<<1, 32, 0, s>>>(cfg, st, tv, ti, K, N, ids, q_tok, q_p, q_n);
}
void spec_first(const SpecCfgDev* cfg, SpecDevState* st, const float* tv, const int* ti, int K, int* ids, cudaStream_t s) { k_first<<<1, 32, 0, s>>>(cfg, st, tv, ti, K, ids); }
void kda_rollback(float* S_pool, const float* snap, float* hist_pool, const float* hist_ext, int n_kda, size_t S_sz, int C, int N, int slots, int ext_len, const SpecDevState* st, cudaStream_t s) {
    k_kda_rollback<<<512, 256, 0, s>>>(S_pool, snap, hist_pool, hist_ext, n_kda, S_sz, C, N, slots, ext_len, st);
}
void pos_advance(int* d_pos, const SpecDevState* st, cudaStream_t s) { k_pos_advance<<<1, 32, 0, s>>>(d_pos, st); }
void count_unique(const int* ridx, int P, int n_exp, int* out, cudaStream_t s) { k_count_unique<<<1, 256, 0, s>>>(ridx, P, n_exp, out); }
void spec_unit_probs(const float* vals, int n, float temp, float top_p, float* pn, int* cut, cudaStream_t s) { k_unit_probs<<<1, 32, 0, s>>>(vals, n, temp, top_p, pn, cut); }

}  // namespace strata::ling32::gpu

