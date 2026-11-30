// src/ling32/ling32_dfly.cu - see ling32_dfly.hpp
#include "ling32_dfly.hpp"

#include "ling32_dev.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

namespace strata::ling32 {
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
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x) dst[d] = src[static_cast<size_t>(*row) * D + d];
}

// cat = [RMSNorm(e; en) | RMSNorm(h[*hrow]; hn)]  (one block)
__global__ void __launch_bounds__(256) k_anchor_cat(const float* __restrict__ e, const float* __restrict__ h, const int* __restrict__ hrow, const float* __restrict__ en, const float* __restrict__ hn,
                                                    float* __restrict__ cat, int D, float eps) {
    __shared__ float sm[32];
    const float* hr = h + static_cast<size_t>(*hrow) * D;
    float s1 = 0.0f, s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) { s1 += e[d] * e[d]; s2 += hr[d] * hr[d]; }
    const float t1 = block_sum(s1, sm), t2 = block_sum(s2, sm);
    const float r1 = rsqrtf(t1 / static_cast<float>(D) + eps), r2 = rsqrtf(t2 / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += 256) { cat[d] = e[d] * r1 * en[d]; cat[D + d] = hr[d] * r2 * hn[d]; }
}

__global__ void k_slot_add(const float* __restrict__ z0, const float* __restrict__ slot, float* __restrict__ z, int B, int D) {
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

constexpr int kKeyTile = 64;
// scores[h][b][k] = (qabs[b][h] . c_k + q_pe[b][h] . k_pe_k) * scale for the window rows of the cache then the B block rows.  grid (H, tiles), block 256, dynamic smem B * (KL + rope) floats
__global__ void __launch_bounds__(256) k_scores(const float* __restrict__ qabs, const float* __restrict__ q, int q_ld, const float* __restrict__ lat, const float* __restrict__ latblk,
                                                const int* __restrict__ d_len, int W, int B, int H, int nope, int rope, int KL, int nmax, float scale, float* __restrict__ scores) {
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


// The whole attention of a draft layer in one kernel: q_abs = wk^T q_nope, scores over the window rows + the block rows (non-causal, no rotary), softmax, the context
// sum_k p_k c_k, the value projection with wv and the head gate -> av[b][h * vh + d].  One block = one head and QPB of the B block queries (the key rows are read once per block);
// blockDim = KL (<= 512, a multiple of 32).  Dynamic smem: QPB * (KL + KL + rope + nmax) floats.
template <int QPB>
__global__ void __launch_bounds__(512) k_attn_fused(const float* __restrict__ q, int q_ld, const float* __restrict__ wk, const float* __restrict__ wv, const float* __restrict__ lat,
                                                    const float* __restrict__ latblk, const int* __restrict__ d_len, int W, const float* __restrict__ gate, int gate_ld, int B, int H, int nope,
                                                    int rope, int KL, int vh, int nmax, float scale, float* __restrict__ av) {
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
    __shared__ float sm[32];
    const float* zr = z + static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) ss += zr[d] * zr[d];
    const float tot = block_sum(ss, sm);
    const float rr = rsqrtf(tot / static_cast<float>(D) + eps);
    float* o = zc + static_cast<size_t>(blockIdx.x) * D;
    for (int d = threadIdx.x; d < D; d += 256) o[d] = zr[d] * rr * ln[d] + cp[d];
}

// hidden-correction input of slot k in one kernel: cat = [RMSNorm(z_k; hc_z) | RMSNorm(embed(token); hc_e)]; the embedding row is decoded from the S8_K table here; one block of 256
__global__ void __launch_bounds__(256) k_hc_in(const uint8_t* __restrict__ emb, const int* __restrict__ tokp, const float* __restrict__ zk, const float* __restrict__ gz, const float* __restrict__ ge,
                                               float* __restrict__ cat, int D, float eps) {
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
                                              const uint8_t* __restrict__ head, int D, const float* __restrict__ hout, int* __restrict__ ids, int* __restrict__ q_tok, float* __restrict__ q_p, int* __restrict__ q_n) {
    __shared__ float sl[64], ss[64], pn[64];
    __shared__ int sg[64], sgs[64];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid < 64) { sg[tid] = vocab_ids[ci[tid]]; sl[tid] = cv[tid]; }
    __syncthreads();
    if (cfg->rerank) {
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
template <int NT>
__global__ void __launch_bounds__(256) k_gemv_s4_small(const uint8_t* __restrict__ W, int rows, int K, const float* __restrict__ act, int N, float* __restrict__ out, int out_stride, int accumulate) {
    constexpr int KS = 4, RPB = 8 / KS;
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

void gemv_small(const DevMat& M, const float* act, int N, float* out, int os, bool acc, cudaStream_t st) {
    if (M.code != 4 || N > 16 || M.cols % 256) { gpu::gemv_sk(M.p, M.code, M.rows, M.cols, act, false, N, out, os, acc, st); return; }
    const int grid = (M.rows + 1) / 2;
    if (N <= 8) k_gemv_s4_small<8><<<grid, 256, 0, st>>>(M.p, M.rows, M.cols, act, N, out, os, acc ? 1 : 0);
    else k_gemv_s4_small<16><<<grid, 256, 0, st>>>(M.p, M.rows, M.cols, act, N, out, os, acc ? 1 : 0);
}

// [gate; up] stacked ([2I, K], S4_K) times N <= NT tokens with the SwiGLU as the epilogue: block r reads row r of the gate half (warps 0-3) and of the up half (warps 4-7), K split over 4
// warps each; out[t * os + r] = silu(gate . x_t) * (up . x_t) -- no intermediate, one launch
template <int NT>
__global__ void __launch_bounds__(256) k_gemv_s4_gu(const uint8_t* __restrict__ W, int I, int K, const float* __restrict__ act, int N, float* __restrict__ out, int os) {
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
    if (N <= 8) k_gemv_s4_gu<8><<<I, 256, 0, st>>>(M.p, I, M.cols, act, N, out, os);
    else k_gemv_s4_gu<16><<<I, 256, 0, st>>>(M.p, I, M.cols, act, N, out, os);
}

// the five draft layers' cond_proj(g_anchor) in one launch (N = 1): grid (rows / 2, 5)
struct Multi5 { const uint8_t* W[5]; float* out[5]; };
__global__ void __launch_bounds__(256) k_gemv_s4_multi5(Multi5 m, int rows, int K, const float* __restrict__ act5, int D_act) {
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
    const int i = blockIdx.y;
    for (int d = blockIdx.x * blockDim.x + threadIdx.x; d < D; d += gridDim.x * blockDim.x) ga5[static_cast<size_t>(i) * D + d] = g[i * layer_stride + static_cast<size_t>(*row) * D + d];
}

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
    k_cond<<<rows, 256, 0, st_>>>(b.c, W.fc_b, taps, W.w_fuse, cn, b.g, rows_max_, D_, nt_, c.eps);
    for (int i = 0; i < 5; ++i) {
        const DflyLayerW& L = W.L[i];
        if (params.split && rows <= 16) gemv_small(L.kva, b.g + static_cast<size_t>(i) * rows_max_ * D_, rows, b.kvt, Wd, false, st_);
        else gpu::gemv_sk(L.kva.p, L.kva.code, L.kva.rows, L.kva.cols, b.g + static_cast<size_t>(i) * rows_max_ * D_, false, rows, b.kvt, Wd, false, st_);
        k_latent<<<rows, 256, 0, st_>>>(b.kvt, Wd, L.kvln, b.lat[i], &d_st_->len, KL_, rope_, c.eps);
    }
}

void DflyDrafter::draft(const float* hfin, int* ids, int K) {
    Buf& b = *b_;
    if (K < 0 || K > params.block) K = params.block;
    if (K == 0) { k_dcut<<<1, 32, 0, st_>>>(d_cfg_, d_st_, 0); return; }
    const DflyWeights& W = m_->dfl;
    const Cfg& c = m_->cfg;
    const int Wd = KL_ + rope_, Hq = H_ * (nope_ + rope_), B = B_, D = D_, Ltot = Hq + Wd + H_;
    const float eps = c.eps;
    const int Wwin = params.ctx_window > 0 ? nmax_ - B_ : 0;
    const float scale = 1.0f / std::sqrt(static_cast<float>(nope_ + rope_));
    const int tiles = (nmax_ + kKeyTile - 1) / kKeyTile;
    // the fused attention needs the block queries in groups of 4, KL a multiple of 32 up to 512 and the scores in shared memory (the 96-row window; --spec-ctx 0 / large windows use the kernels below)
    const bool fused_attn = params.fuse && B % 4 == 0 && KL_ % 32 == 0 && KL_ >= 128 && KL_ <= 512 && nope_ <= KL_ && (4 * (2 * KL_ + rope_ + nmax_)) * 4 <= 46000;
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
    k_anchor_cat<<<1, 256, 0, st_>>>(b.e, hfin, &d_st_->hrow, W.enorm, W.hnorm, b.cat, D, eps);
    gemv(W.eh, b.cat, 1, b.z0, D, false);
    k_slot_add<<<(B * D + 255) / 256, 256, 0, st_>>>(b.z0, W.slot, b.z, B, D);
    // cond_proj(g_anchor[i]) of the five layers does not depend on z: one gather and one GEMV launch for all of them
    const bool cond_batched = params.split && W.L[0].cond.code == 4 && D % 256 == 0;
    if (cond_batched) {
        k_gather_row5<<<dim3((D + 255) / 256, 5), 256, 0, st_>>>(b.g, static_cast<size_t>(rows_max_) * D, &d_st_->grow, D, b.ga5);
        Multi5 m5;
        for (int i = 0; i < 5; ++i) { m5.W[i] = W.L[i].cond.p; m5.out[i] = b.cp5 + static_cast<size_t>(i) * D; }
        k_gemv_s4_multi5<<<dim3((D + 1) / 2, 5), 256, 0, st_>>>(m5, D, D, b.ga5, D);
    }
    mark("anchor (eh_proj + cond_proj of all layers)");
    for (int i = 0; i < 5; ++i) {
        const DflyLayerW& L = W.L[i];
        if (!cond_batched) {
            k_gather_row<<<(D + 255) / 256, 256, 0, st_>>>(b.g + static_cast<size_t>(i) * rows_max_ * D, &d_st_->grow, D, b.ga);
            gemv(L.cond, b.ga, 1, b.cp, D, false);
        }
        k_rms_add<<<B, 256, 0, st_>>>(b.z, L.ln1, cond_batched ? b.cp5 + static_cast<size_t>(i) * D : b.cp, b.zc, D, eps);
        mark("layer: norm + cond_proj");
        gemv8(L.qkg, b.zc, B, b.qkg, Ltot, false);                         // [q | kv_a | gate logits] of the 8 slots in one pass
        const float* qp = b.qkg;
        k_latent<<<B, 256, 0, st_>>>(b.qkg + Hq, Ltot, L.kvln, b.latblk, nullptr, KL_, rope_, eps);
        const float* gatep = b.qkg + Hq + Wd;
        mark("layer: q / kv_a / g projections");
        if (fused_attn) {
            constexpr int QPB = 4;
            const size_t smem = (static_cast<size_t>(QPB) * (2 * KL_ + rope_ + nmax_)) * sizeof(float);
            k_attn_fused<QPB><<<dim3(H_, B / QPB), KL_, smem, st_>>>(qp, Ltot, L.wk, L.wv, b.lat[i], b.latblk, &d_st_->len, Wwin, gatep, Ltot, B, H_, nope_, rope_, KL_, vh_, nmax_, scale, b.av);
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
        gpu::rmsnorm(b.z, L.ln2, eps, b.zn, B, D, st_);
        if (params.split && !params.q8 && L.gu.code == 4 && B <= 16) {
            gemv_gu_swiglu(L.gu, I_, b.zn, B, b.aa, I_, st_);                // [gate | up] and the SwiGLU in one pass
        } else {
            gemv8(L.gu, b.zn, B, b.gg, 2 * I_, false);
            gpu::swiglu(b.gg, 2 * I_, b.gg + I_, 2 * I_, 0.0f, true, b.aa, I_, B, I_, st_);
        }
        mark("layer: gate / up / swiglu");
        gemv8(L.down, b.aa, B, b.z, D, true);
        mark("layer: down");
    }
    // left-to-right sweep: hidden correction, confidence, screen head, pick
    for (int k = 0; k < K; ++k) {
        k_hc_in<<<1, 256, 0, st_>>>(m_->embed.p, ids + k, b.z + static_cast<size_t>(k) * D, W.hc_z, W.hc_e, b.cat2, D, eps);
        if (params.split && W.hcgu.code == 4) gemv_gu_swiglu(W.hcgu, D, b.cat2, 1, b.ha, D, st_);
        else {
            gemv(W.hcgu, b.cat2, 1, b.hg, 2 * D, false);
            gpu::swiglu(b.hg, 2 * D, b.hg + D, 2 * D, 0.0f, true, b.ha, D, 1, D, st_);
        }
        gemv(W.hc_down, b.ha, 1, b.zh, D, false);
        k_hc_out<<<1, 256, 0, st_>>>(b.z + static_cast<size_t>(k) * D, b.zh, W.final_norm, W.conf_w, W.conf_b, b.hout, d_st_, k, D, eps);
        mark("sweep: hidden correction");
        gemv(W.screen, b.hout, 1, b.slog, Vs_, false);
        mark("sweep: screen head gemv");
        gpu::topk_rows(b.slog, 1, Vs_, Vs_, 64, b.cand_v, b.cand_i, st_);
        mark("sweep: top-64");
        k_pick<<<1, 256, 0, st_>>>(d_cfg_, d_st_, k, b.cand_v, b.cand_i, W.screen_ids, m_->head.p, D, b.hout, ids, q_tok_, q_p_, q_n_);
        if (debug_keep) {
            cudaMemcpyAsync(b.hout_all + static_cast<size_t>(k) * D, b.hout, D * 4, cudaMemcpyDeviceToDevice, st_);
            cudaMemcpyAsync(b.slog_dbg + static_cast<size_t>(k) * Vs_, b.slog, static_cast<size_t>(Vs_) * 4, cudaMemcpyDeviceToDevice, st_);
        }
    }
    mark("sweep: pick (rerank + sample)");
    k_dcut<<<1, 32, 0, st_>>>(d_cfg_, d_st_, K);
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

