// src/ling32/ling32_spec.cu - the device-side steps of the speculative cycle (accept / sample, KDA rollback, position advance, the cycle record) and the MTP drafting helpers; see ling32_spec.hpp
#include "ling32_spec.hpp"

#include "ling32_dev.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
    if (rr != 0) {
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

__global__ void k_set_nacc(SpecDevState* st, int nacc, int hrow, int grow) {
    if (threadIdx.x == 0) { st->nacc = nacc; st->hrow = hrow; st->grow = grow; }
}
__global__ void k_reset_state(SpecDevState* st) {
    if (threadIdx.x == 0) { st->nacc = 0; st->hrow = 0; st->grow = 0; st->dnext = 0; }
}

}  // namespace

// ================================================================================================ the cycle record
bool SpecState::init(const GpuModel& m, const SpecParams& p, cudaStream_t st, std::string& err) {
    destroy();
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
    hc.temp = p.temp; hc.top_p = p.top_p; hc.top_k = p.top_k; hc.block = B_; hc.seed = p.seed;
    SpecDevState hs;
    std::memset(&hs, 0, sizeof hs);
    if (!cu(cudaMemcpy(d_cfg_, &hc, sizeof hc, cudaMemcpyHostToDevice), "cudaMemcpy", err) || !cu(cudaMemcpy(d_st_, &hs, sizeof hs, cudaMemcpyHostToDevice), "cudaMemcpy", err)) return false;
    cudaMemset(q_n_, 0, size_t(B_) * sizeof(int));
    cudaMemset(q_p_, 0, size_t(B_) * 64 * sizeof(float));
    cudaMemset(q_tok_, 0, size_t(B_) * 64 * sizeof(int));
    return true;
}

void SpecState::destroy() {
    auto f2 = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f2(d_st_); f2(d_cfg_); f2(q_tok_); f2(q_p_); f2(q_n_);
}

void SpecState::reset() { k_reset_state<<<1, 32, 0, st_>>>(d_st_); }
void SpecState::set_sampling(float temp, float top_p, int top_k, uint64_t seed) {
    params.temp = temp;
    params.top_p = top_p;
    params.top_k = top_k;
    params.seed = seed;
    SpecCfgDev hc{};
    hc.temp = temp; hc.top_p = top_p; hc.top_k = top_k; hc.block = params.block; hc.seed = seed;
    cudaMemcpy(d_cfg_, &hc, sizeof hc, cudaMemcpyHostToDevice);   // blocking: nothing of the previous cycle is in flight when a request starts
    const unsigned long long zero = 0;
    cudaMemcpy(&d_st_->ctr, &zero, sizeof zero, cudaMemcpyHostToDevice);   // the Philox stream of a request restarts: the same seed gives the same tokens
}
void SpecState::set_nacc(int nacc, int hrow, int grow) { k_set_nacc<<<1, 32, 0, st_>>>(d_st_, nacc, hrow, grow); }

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

