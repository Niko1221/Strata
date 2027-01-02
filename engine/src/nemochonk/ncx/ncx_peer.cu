// ncx_peer.cu - two-GPU routed experts for ncx (see ncx_peer.hpp)
#include "ncx_peer.hpp"
#include "ncx_sm120.hpp"
#include "nc_kernels.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <thread>

namespace ncx {

namespace {

#define PCK(x)                                                                                         \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            char b_[512];                                                                              \
            std::snprintf(b_, sizeof b_, "CUDA %s at %s:%d: %s", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            err = b_;                                                                                  \
            return false;                                                                              \
        }                                                                                              \
    } while (0)
#define PCK_FATAL(x)                                                                                   \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "[ncx-peer] CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::exit(2);                                                                              \
        }                                                                                              \
    } while (0)

// Async cross-stream P2P probe kernel (#11882/#12785): transforms words on dev1 so round-trip
// verification proves both peer copies AND cross-device stream/event ordering work end-to-end.
__global__ void k_peer_probe_xor(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, uint32_t salt, int n) {
    const int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) dst[i] = src[i] ^ salt;
}

// Same arithmetic and order as k_expert_combine (ncx_kernels.cu): acc = fma(y[k], w[k], acc) for k = 0..9, rounded to bf16;
// the row of pair (t,k) comes from the peer landing buffer when the peer owns the expert, from this card's rows otherwise.
__global__ void k_combine_peer(const float* __restrict__ y0, const float* __restrict__ yp, const int32_t* __restrict__ ids,
                               const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            const float* src = own1[ids[p]] ? yp : y0;
            acc = fmaf(src[p * 768 + j], wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_peer_sum(const ExpDesc* __restrict__ tab, const float* __restrict__ y, const int32_t* __restrict__ ids,
                           const float* __restrict__ wts, int K10, float* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (tab[ids[p]].base != nullptr) acc = fmaf(y[p * 768 + j], wts[p], acc);
        }
        out[(size_t)t * 768 + j] = acc;
    }
}
__global__ void k_combine_peer_sum(const float* __restrict__ y0, const float* __restrict__ peer_sum, const int32_t* __restrict__ ids,
                                   const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10,
                                   __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = peer_sum[(size_t)t * 768 + j];
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (!own1[ids[p]]) acc = fmaf(y0[p * 768 + j], wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}

__global__ void k_accum_peer_f64(const float* __restrict__ yp, const int32_t* __restrict__ ids,
                                 const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10,
                                 double* __restrict__ zacc) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        double acc = zacc[(size_t)t * 768 + j];
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (own1[ids[p]]) acc += (double)yp[p * 768 + j] * (double)wts[p];
        }
        zacc[(size_t)t * 768 + j] = acc;
    }
}

// ---- direct mode: mailbox in pinned host memory, flags polled inside kernels ----
struct Mailbox {
    uint32_t in_flag;  uint32_t pad0[31];   // written by the primary: call number whose inputs are ready
    uint32_t out_flag; uint32_t pad1[31];   // written by the peer: call number whose rows are ready
    int32_t ids[8 * 10];
    float wts[8 * 10];                      // router weights for Task 20 local partial reduction
    uint16_t lat[8 * 768];
    float y[8 * 10 * 768];
    unsigned long long dbg[64][8];  // NCX_PEER_TIME: globaltimer stamps per call (seq % 64), see the kernels below
};
__global__ void k_peer_partial_sum(const ExpDesc* __restrict__ tab, const int32_t* __restrict__ ids,
                                   const float* __restrict__ wts, const float* __restrict__ y,
                                   float* __restrict__ part, int K10) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (tab[ids[p]].base != nullptr) acc = fmaf(y[p * 768 + j], wts[p], acc);
        }
        part[(size_t)t * 768 + j] = acc;
    }
}
__global__ void k_ar_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}
#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
    return t;
}
// .acquire / .release need sm_70+ (PTX ISA); Pascal (sm_6x) falls back to volatile accesses + a system fence (nc-vast2)
__device__ __forceinline__ uint32_t ld_acq(const uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    __threadfence_system();
#else
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}
__device__ __forceinline__ void st_rel(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    __threadfence_system();
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#else
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
// primary: publish ids + wts + latent of this call
__global__ void k_pm_send(Mailbox* mb, const uint32_t* c0, const int32_t* ids, const float* wts, const uint16_t* lat, int T) {
    volatile int32_t* mi = mb->ids;
    volatile float* mw = mb->wts;
    volatile uint16_t* ml = mb->lat;
    const unsigned long long t0 = gtimer();
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) mi[i] = ids[i];
    if (wts) {
        for (int i = threadIdx.x; i < T * 10; i += blockDim.x) mw[i] = wts[i];
    }
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) ml[i] = lat[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        st_rel(&mb->in_flag, *c0 + 1);
        const unsigned s = (*c0 + 1) & 63;
        mb->dbg[s][0] = t0;
        mb->dbg[s][1] = gtimer();
    }
}
// peer: wait for the inputs of this call and copy them to local buffers
__global__ void k_pm_recv(Mailbox* mb, const uint32_t* c1, int32_t* ids, float* wts, uint16_t* lat, int T) {
    __shared__ uint32_t want;
    if (threadIdx.x == 0) {
        want = *c1 + 1;
        mb->dbg[want & 63][4] = gtimer();
        while (ld_acq(&mb->in_flag) < want) {}
        __threadfence_system();
        mb->dbg[want & 63][5] = gtimer();
    }
    __syncthreads();
    const volatile int32_t* mi = mb->ids;
    const volatile float* mw = mb->wts;
    const volatile uint16_t* ml = mb->lat;
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) ids[i] = mi[i];
    if (wts) {
        for (int i = threadIdx.x; i < T * 10; i += blockDim.x) wts[i] = mw[i];
    }
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) lat[i] = ml[i];
    __syncthreads();
    if (threadIdx.x == 0) mb->dbg[want & 63][6] = gtimer();
}
// peer: publish the rows of the pairs it owns, then the flag; advance the call counter
__global__ void k_pm_store(Mailbox* mb, uint32_t* c1, const ExpDesc* tab, const int32_t* ids, const float* y, int T) {
    volatile float* my = mb->y;
    for (int p = 0; p < T * 10; ++p) {
        if (tab[ids[p]].base == nullptr) continue;
        for (int j = threadIdx.x; j < 768; j += blockDim.x) my[(size_t)p * 768 + j] = y[(size_t)p * 768 + j];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t w = *c1 + 1;
        st_rel(&mb->out_flag, w);
        mb->dbg[w & 63][7] = gtimer();
        *c1 = w;
    }
}
// primary: wait for the peer rows of this call, combine in k order exactly like k_expert_combine
__global__ void k_pm_combine(Mailbox* mb, const uint32_t* c0, const float* __restrict__ y0, const int32_t* __restrict__ ids,
                             const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10, __nv_bfloat16* __restrict__ out) {
    if (threadIdx.x == 0) {
        const uint32_t want = *c0 + 1;
        const unsigned long long ts = gtimer();
        while (ld_acq(&mb->out_flag) < want) {}
        __threadfence_system();
        if (blockIdx.x == 0) { mb->dbg[want & 63][2] = ts; mb->dbg[want & 63][3] = gtimer(); }
    }
    __syncthreads();
    const volatile float* my = mb->y;
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            const float v = own1[ids[p]] ? my[p * 768 + j] : y0[p * 768 + j];
            acc = fmaf(v, wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}
__global__ void k_pm_inc(uint32_t* c) { *c += 1; }
#endif  // !STRATA_USE_HIP

}  // namespace

// ---------------------------------------------------------------------------------------------
// planner
// ---------------------------------------------------------------------------------------------
bool peer_plan_pool(const Pack& pack, uint64_t cap1, PeerPlan& out, std::string& err) {
    out = PeerPlan{};
    out.n_moe = (int)pack.moe_ids.size();
    out.n_exp = pack.n_experts;
    out.owner.resize(pack.experts.size(), 0);
    std::vector<int> order(pack.experts.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit > pack.experts[(size_t)b].p_hit; });
    for (int g : order) {
        const uint64_t bytes = (pack.experts[(size_t)g].bytes + 255ull) & ~255ull;
        if (bytes > cap1 - out.bytes[1]) continue;
        out.owner[(size_t)g] = 1;
        out.bytes[1] += bytes;
    }
    if (!out.bytes[1]) { err = "no expert fits in the peer VRAM budget"; out.out_of_room = true; return false; }
    return true;
}

bool peer_plan_owner(const Pack& pack, const uint64_t cap[2], double s0, PeerPlan& out, std::string& err) {
    const int n_moe = (int)pack.moe_ids.size(), n_exp = pack.n_experts;
    out.n_moe = n_moe;
    out.n_exp = n_exp;
    if (n_moe <= 0 || n_exp <= 0 || pack.experts.size() != (size_t)n_moe * (size_t)n_exp) { err = "peer plan: bad expert directory"; return false; }
    if (!(s0 > 0.0 && s0 < 1.0)) { err = "peer plan: share must be in (0,1)"; return false; }
    double total = 0;
    for (const auto& x : pack.experts) total += (double)x.bytes;
    if ((double)cap[0] + (double)cap[1] < total) { err = "peer plan: the two cards cannot hold all experts"; out.out_of_room = true; return false; }
    out.owner.assign((size_t)n_moe * n_exp, 0);
    const double w[2] = {s0, 1.0 - s0};
    double used[2] = {0, 0}, heat_sum[2] = {0, 0}, share_acc = 0, worst = 0;
    std::vector<int> order((size_t)n_exp);
    for (int m = 0; m < n_moe; ++m) {
        const Expert* ex = &pack.experts[(size_t)m * (size_t)n_exp];
        double B = 0, H = 0;
        std::vector<double> heat((size_t)n_exp);
        for (int e = 0; e < n_exp; ++e) { B += ex[e].bytes; heat[(size_t)e] = ex[e].p_hit > 0.f ? (double)ex[e].p_hit : 0.0; H += heat[(size_t)e]; }
        if (H <= 0.0) { for (auto& h : heat) h = 1.0; H = (double)n_exp; }
        const double quota[2] = {(double)cap[0] * B / total, (double)cap[1] * B / total};
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (heat[(size_t)a] != heat[(size_t)b]) return heat[(size_t)a] > heat[(size_t)b];
            if (ex[a].bytes != ex[b].bytes) return ex[a].bytes > ex[b].bytes;
            return a < b;
        });
        double lh[2] = {0, 0}, lb[2] = {0, 0};
        for (int e : order) {
            const double b = ex[e].bytes, h = heat[(size_t)e];
            int best = -1;
            double bs = 1e300;
            for (int r = 0; r < 2; ++r) {
                if (lb[r] + b > quota[r] + 1e-6) continue;
                const double sc = (lh[r] + h) / (w[r] * H);
                if (sc < bs) { bs = sc; best = r; }
            }
            if (best < 0) best = (quota[0] - lb[0] >= quota[1] - lb[1]) ? 0 : 1;  // granularity: the card with more room left
            out.owner[(size_t)m * n_exp + e] = (uint8_t)best;
            lh[best] += h;
            lb[best] += b;
        }
        for (int r = 0; r < 2; ++r) { used[r] += lb[r]; heat_sum[r] += lh[r] / H; }
        share_acc += lh[0] / H;
        worst = std::max(worst, std::fabs(lh[0] / H - s0));
    }
    // repair: a card over its global capacity gives its coldest experts to the other one
    for (int r = 0; r < 2; ++r) {
        if (used[r] <= (double)cap[r]) continue;
        std::vector<int> mine;
        for (size_t g = 0; g < pack.experts.size(); ++g) if (out.owner[g] == r) mine.push_back((int)g);
        std::sort(mine.begin(), mine.end(), [&](int a, int b) { return pack.experts[(size_t)a].p_hit < pack.experts[(size_t)b].p_hit; });
        for (int g : mine) {
            if (used[r] <= (double)cap[r]) break;
            const double b = pack.experts[(size_t)g].bytes;
            if (used[1 - r] + b > (double)cap[1 - r]) continue;
            out.owner[(size_t)g] = (uint8_t)(1 - r);
            used[r] -= b;
            used[1 - r] += b;
        }
        if (used[r] > (double)cap[r]) { err = "peer plan: capacity repair failed"; out.out_of_room = true; return false; }
    }
    out.bytes[0] = (uint64_t)used[0];
    out.bytes[1] = (uint64_t)used[1];
    out.heat[0] = heat_sum[0] / n_moe;
    out.heat[1] = heat_sum[1] / n_moe;
    out.share0 = share_acc / n_moe;
    out.worst_layer_share0_err = worst;
    return true;
}

// ---------------------------------------------------------------------------------------------
// PeerExperts
// ---------------------------------------------------------------------------------------------
void PeerExperts::cleanup() {
    if (sm120_ar_) {
        if (inited_ && !sm120::peer_ar_ok()) {
            std::fprintf(stderr, "[ncx-peer] WARN: Task 20 AllReduce channel reported non-OK status before teardown\n");
        }
        sm120::peer_ar_destroy();
        sm120_ar_ = false;
    }
    if (dev1_ >= 0 && cudaSetDevice(dev1_) == cudaSuccess) {
        if (s1_) (void)cudaStreamSynchronize(s1_);
        for (int t = 0; t <= kDirectMaxT; ++t) {
            if (gexec1_[t]) { (void)cudaGraphExecDestroy((cudaGraphExec_t)gexec1_[t]); gexec1_[t] = nullptr; }
        }
        for (int s = 0; s < 64; ++s) {
            if (tev1_[0][s]) { (void)cudaEventDestroy(tev1_[0][s]); tev1_[0][s] = nullptr; }
            if (tev1_[1][s]) { (void)cudaEventDestroy(tev1_[1][s]); tev1_[1][s] = nullptr; }
        }
        if (head_on_) {
            if (cb1_) { cublasDestroy(reinterpret_cast<cublasHandle_t>(cb1_)); cb1_ = nullptr; }
            cudaFree(d_hq1_); d_hq1_ = nullptr;
            cudaFree(d_hsc1_); d_hsc1_ = nullptr;
            cudaFree(d_hraw1_); d_hraw1_ = nullptr;
            cudaFree(d_hhi1_); d_hhi1_ = nullptr;
            cudaFree(d_hsd1_); d_hsd1_ = nullptr;
            cudaFree(d_hsu1_); d_hsu1_ = nullptr;
            cudaFree(d_hbf1_); d_hbf1_ = nullptr;
            cudaFree(d_hx1_); d_hx1_ = nullptr;
            cudaFree(d_hxh1_); d_hxh1_ = nullptr;
            cudaFree(d_hlog1_); d_hlog1_ = nullptr;
            cudaFree(d_hamax_id1_); d_hamax_id1_ = nullptr;
            cudaFree(d_hamax_val1_); d_hamax_val1_ = nullptr;
            if (ev_hout_) { cudaEventDestroy(ev_hout_); ev_hout_ = nullptr; }
            if (h_hx_) { cudaFreeHost(h_hx_); h_hx_ = nullptr; }
            if (h_hlog_) { cudaFreeHost(h_hlog_); h_hlog_ = nullptr; }
            if (h_hamax_id_) { cudaFreeHost(h_hamax_id_); h_hamax_id_ = nullptr; }
            if (h_hamax_val_) { cudaFreeHost(h_hamax_val_); h_hamax_val_ = nullptr; }
            head_on_ = false;
        }
        for (int b = 0; b < 2; ++b) if (h_wts_[b]) { cudaFreeHost(h_wts_[b]); h_wts_[b] = nullptr; }
        if (d_c1_) { cudaFree(d_c1_); d_c1_ = nullptr; }
        cudaFree(d_sum1_); d_sum1_ = nullptr;
        cudaFree(d_sec1_); d_sec1_ = nullptr;
        cudaFree(d_tab1_); d_tab1_ = nullptr;
        cudaFree(d_e8p1_); d_e8p1_ = nullptr;
        cudaFree(d_ids1_); d_ids1_ = nullptr;
        cudaFree(d_wts1_); d_wts1_ = nullptr;
        cudaFree(d_lat1_); d_lat1_ = nullptr;
        cudaFree(d_part1_); d_part1_ = nullptr;
        cudaFree(d_ar_sum1_); d_ar_sum1_ = nullptr;
        cudaFree(xs1_.zp); xs1_.zp = nullptr;
        cudaFree(xs1_.zh); xs1_.zh = nullptr;
        if (xs1_a_owned_) cudaFree(xs1_.a);
        xs1_.a = nullptr; xs1_a_owned_ = false;
        cudaFree(xs1_.h); xs1_.h = nullptr;
        cudaFree(xs1_.y); xs1_.y = nullptr;
        cudaFree(xs1_.aq); xs1_.aq = nullptr;
        cudaFree(xs1_.as); xs1_.as = nullptr;
#if defined(STRATA_USE_HIP)
        for (int i = 0; i < kPipeSlots; ++i) {
            if (ev_out_[i]) { cudaEventDestroy(ev_out_[i]); ev_out_[i] = nullptr; }
            if (ev_rd_[i]) { cudaEventDestroy(ev_rd_[i]); ev_rd_[i] = nullptr; }
        }
#else
        for (int b = 0; b < 2; ++b) {
            if (ev_out_[b]) { cudaEventDestroy(ev_out_[b]); ev_out_[b] = nullptr; }
        }
#endif
        if (s1_) { cudaStreamDestroy(s1_); s1_ = nullptr; }
    }
    if (cudaSetDevice(dev0_) == cudaSuccess) {
        if (ev_hin_) { cudaEventDestroy(ev_hin_); ev_hin_ = nullptr; }
        for (int s = 0; s < 64; ++s) {
            if (tev_[0][s]) { (void)cudaEventDestroy(tev_[0][s]); tev_[0][s] = nullptr; }
            if (tev_[1][s]) { (void)cudaEventDestroy(tev_[1][s]); tev_[1][s] = nullptr; }
        }
        if (d_c0_) { cudaFree(d_c0_); d_c0_ = nullptr; }
        if (mb_) { cudaFreeHost(mb_); mb_ = nullptr; }
        cudaFree(d_sec0_); d_sec0_ = nullptr;
        cudaFree(d_tab0_); d_tab0_ = nullptr;
        cudaFree(d_own1_); d_own1_ = nullptr;
        cudaFree(d_part0_); d_part0_ = nullptr;
        cudaFree(d_ar_sum0_); d_ar_sum0_ = nullptr;
#if defined(STRATA_USE_HIP)
        for (int i = 0; i < kPipeSlots; ++i) {
            if (ev_in_[i]) { cudaEventDestroy(ev_in_[i]); ev_in_[i] = nullptr; }
            if (ev_yp_[i]) { cudaEventDestroy(ev_yp_[i]); ev_yp_[i] = nullptr; }
            if (ev_merge_[i]) { cudaEventDestroy(ev_merge_[i]); ev_merge_[i] = nullptr; }
        }
        for (int b = 0; b < 2; ++b) {
            cudaFree(d_yp0_[b]); d_yp0_[b] = nullptr;
            if (h_disp_[b]) { cudaFreeHost(h_disp_[b]); h_disp_[b] = nullptr; }
            if (h_ret_[b]) { cudaFreeHost(h_ret_[b]); h_ret_[b] = nullptr; }
        }
#else
        for (int b = 0; b < 2; ++b) {
            cudaFree(d_yp0_[b]); d_yp0_[b] = nullptr;
            if (h_disp_[b]) { cudaFreeHost(h_disp_[b]); h_disp_[b] = nullptr; }
            if (h_ret_[b]) { cudaFreeHost(h_ret_[b]); h_ret_[b] = nullptr; }
            if (ev_in_[b]) { cudaEventDestroy(ev_in_[b]); ev_in_[b] = nullptr; }
            if (ev_yp_[b]) { cudaEventDestroy(ev_yp_[b]); ev_yp_[b] = nullptr; }
            if (ev_merge_[b]) { cudaEventDestroy(ev_merge_[b]); ev_merge_[b] = nullptr; }
        }
#endif
        if (s0c_) { cudaStreamDestroy(s0c_); s0c_ = nullptr; }
    }
    (void)cudaGetLastError();
    inited_ = false;
}

PeerExperts::~PeerExperts() {
    if (inited_ && timing_) {  // NCX_PEER_TIME=1 (needs NCX_NO_GRAPH=1): send -> combine time of each layer of the last step
        cudaSetDevice(dev0_);
        cudaDeviceSynchronize();
        double tot = 0;
        for (int s = 0; s < n_moe_; ++s) {
            float ms = 0;
            if (tev_[0][s] && tev_[1][s] && cudaEventElapsedTime(&ms, tev_[0][s], tev_[1][s]) == cudaSuccess) tot += ms;
            float m1 = 0;
            if (tev1_[0][s] && tev1_[1][s]) cudaEventElapsedTime(&m1, tev1_[0][s], tev1_[1][s]);
            std::fprintf(stderr, "[peer-time] layer %2d send->combine %.3f ms, peer expert kernels %.3f ms\n", s, ms, m1);
        }
        std::fprintf(stderr, "[peer-time] sum %.3f ms\n", tot);
        if (mb_) {
            Mailbox* m = (Mailbox*)mb_;
            std::vector<int> ord(64);
            for (int i = 0; i < 64; ++i) ord[(size_t)i] = i;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return m->dbg[a][0] < m->dbg[b][0]; });
            std::fprintf(stderr, "[peer-time] direct handshake, us (GPU0: send, gap send->combine, wait in combine | GPU1: idle before in_flag, recv copy, experts+store | gap to previous send)\n");
            unsigned long long prev = 0;
            for (int i : ord) {
                const unsigned long long* d = (const unsigned long long*)m->dbg[i];
                if (!d[0]) continue;
                std::fprintf(stderr, "[peer-time]  %7.1f %8.1f %8.1f | %8.1f %6.1f %8.1f | %8.1f\n", (d[1] - d[0]) / 1e3, (d[2] - d[1]) / 1e3, (d[3] - d[2]) / 1e3,
                             (d[5] - d[4]) / 1e3, (d[6] - d[5]) / 1e3, (d[7] - d[6]) / 1e3, prev ? (d[0] - prev) / 1e3 : 0.0);
                prev = d[0];
            }
        }
    }
    cleanup();
}

bool PeerExperts::init(const Pack& pack, int dev0, int dev1, int tmax, bool force_staged, std::string& err, bool pool) {
    struct InitGuard {
        PeerExperts* self;
        bool ok = false;
        ~InitGuard() { if (!ok) self->cleanup(); }
    } init_guard{this};
    dev0_ = dev0;
    dev1_ = dev1;
    tmax_ = tmax;
    n_exp_ = pack.n_experts;
    n_moe_ = (int)pack.moe_ids.size();
    int ndev = 0;
    PCK(cudaGetDeviceCount(&ndev));
    if (dev1 < 0 || dev1 >= ndev || dev1 == dev0) { err = "peer device " + std::to_string(dev1) + " is not a second visible CUDA device"; return false; }
    int c01 = 0, c10 = 0;
    PCK(cudaDeviceCanAccessPeer(&c01, dev0, dev1));
    PCK(cudaDeviceCanAccessPeer(&c10, dev1, dev0));
    p2p_ = c01 && c10 && !force_staged;
    if (const char* v = std::getenv("NCX_PEER_STAGED")) if (std::atoi(v)) p2p_ = false;
    if (const char* v = std::getenv("STRATA_PEER_NO_P2P")) if (std::atoi(v)) p2p_ = false;
    if (p2p_) {
        PCK(cudaSetDevice(dev0));
        cudaError_t e = cudaDeviceEnablePeerAccess(dev1, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p_ = false;
        PCK(cudaSetDevice(dev1));
        e = cudaDeviceEnablePeerAccess(dev0, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p_ = false;
        cudaGetLastError();
    }
    if (p2p_) {
        // #11882 / #12785: verify async cross-stream P2P data integrity + cross-device event ordering
        // (4 rounds x 64 KiB: dev0 -> ev -> dev1 PeerAsync -> XOR kernel -> PeerAsync dev0 -> ev -> verify).
        // Catches consumer PCIe/IOMMU/ROCm topologies where synchronous 4 KiB probes pass but async peer
        // transfers or cross-GPU stream waits silently corrupt or race.
        constexpr size_t kProbeWords = 16384;  // 64 KiB
        constexpr size_t kProbeBytes = kProbeWords * sizeof(uint32_t);
        std::vector<uint32_t> pat(kProbeWords), chk(kProbeWords, 0u);
        uint32_t *d_p0 = nullptr, *d_p0b = nullptr, *d_p1a = nullptr, *d_p1b = nullptr;
        cudaStream_t ps0 = nullptr, ps1 = nullptr;
        cudaEvent_t pev0 = nullptr, pev1 = nullptr;
        bool p2p_ok = true;
        if (cudaSetDevice(dev0) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ps0, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&pev0, cudaEventDisableTiming) != cudaSuccess ||
            cudaMalloc(&d_p0, kProbeBytes) != cudaSuccess ||
            cudaMalloc(&d_p0b, kProbeBytes) != cudaSuccess) {
            p2p_ok = false;
        }
        if (p2p_ok && (cudaSetDevice(dev1) != cudaSuccess ||
                       cudaStreamCreateWithFlags(&ps1, cudaStreamNonBlocking) != cudaSuccess ||
                       cudaEventCreateWithFlags(&pev1, cudaEventDisableTiming) != cudaSuccess ||
                       cudaMalloc(&d_p1a, kProbeBytes) != cudaSuccess ||
                       cudaMalloc(&d_p1b, kProbeBytes) != cudaSuccess)) {
            p2p_ok = false;
        }
        for (int rd = 0; p2p_ok && rd < 4; ++rd) {
            const uint32_t salt = 0x5A3C0001u ^ ((uint32_t)rd * 0x9E3779B9u);
            for (size_t i = 0; i < kProbeWords; ++i) pat[i] = (0xA55A0001u + (uint32_t)rd * 17u) ^ (uint32_t)(i * 2654435761u);
            std::fill(chk.begin(), chk.end(), 0u);
            if (cudaSetDevice(dev0) != cudaSuccess ||
                cudaMemcpyAsync(d_p0, pat.data(), kProbeBytes, cudaMemcpyHostToDevice, ps0) != cudaSuccess ||
                cudaMemsetAsync(d_p0b, 0, kProbeBytes, ps0) != cudaSuccess ||
                cudaEventRecord(pev0, ps0) != cudaSuccess ||
                cudaSetDevice(dev1) != cudaSuccess ||
                cudaStreamWaitEvent(ps1, pev0, 0) != cudaSuccess ||
                cudaMemcpyPeerAsync(d_p1a, dev1, d_p0, dev0, kProbeBytes, ps1) != cudaSuccess) {
                p2p_ok = false;
                break;
            }
            k_peer_probe_xor<<<(int)((kProbeWords + 255) / 256), 256, 0, ps1>>>(d_p1a, d_p1b, salt, (int)kProbeWords);
            if (cudaGetLastError() != cudaSuccess ||
                cudaMemcpyPeerAsync(d_p0b, dev0, d_p1b, dev1, kProbeBytes, ps1) != cudaSuccess ||
                cudaEventRecord(pev1, ps1) != cudaSuccess ||
                cudaSetDevice(dev0) != cudaSuccess ||
                cudaStreamWaitEvent(ps0, pev1, 0) != cudaSuccess ||
                cudaMemcpyAsync(chk.data(), d_p0b, kProbeBytes, cudaMemcpyDeviceToHost, ps0) != cudaSuccess ||
                cudaStreamSynchronize(ps0) != cudaSuccess) {
                p2p_ok = false;
                break;
            }
            for (size_t i = 0; i < kProbeWords; ++i) {
                if (chk[i] != (pat[i] ^ salt)) { p2p_ok = false; break; }
            }
        }
        (void)cudaSetDevice(dev1);
        if (ps1) (void)cudaStreamSynchronize(ps1);
        if (pev1) (void)cudaEventDestroy(pev1);
        if (ps1) (void)cudaStreamDestroy(ps1);
        if (d_p1a) (void)cudaFree(d_p1a);
        if (d_p1b) (void)cudaFree(d_p1b);
        (void)cudaSetDevice(dev0);
        if (ps0) (void)cudaStreamSynchronize(ps0);
        if (pev0) (void)cudaEventDestroy(pev0);
        if (ps0) (void)cudaStreamDestroy(ps0);
        if (d_p0) (void)cudaFree(d_p0);
        if (d_p0b) (void)cudaFree(d_p0b);
        (void)cudaGetLastError();
        if (!p2p_ok) {
            std::fprintf(stderr, "[ncx-peer] WARN: async P2P integrity self-test failed between GPU%d and GPU%d; falling back to host-staged transport\n",
                         dev0, dev1);
            p2p_ = false;
        }
    }
    sz_ids_ = (size_t)tmax * 10 * 4;
    sz_lat_ = (size_t)tmax * 768 * 2;
    sz_y_ = (size_t)tmax * 10 * 768 * 4;
    // ---- peer card ----
    PCK(cudaSetDevice(dev1));
    PCK(cudaFree(0));
#if defined(STRATA_USE_HIP)
    // Pre-allocate per-device HIP IQ activation scratch on the peer card (#12685).
    hip_iq_init_act_buf();
#endif
    PCK(cudaStreamCreateWithFlags(&s1_, cudaStreamNonBlocking));
#if defined(STRATA_USE_HIP)
    // events recorded on s1_ belong to the peer card: creating one while the primary is current
    // makes hipEventRecord fail with "invalid resource handle" on its first record
    for (int i = 0; i < kPipeSlots; ++i) {
        PCK(cudaEventCreateWithFlags(&ev_out_[i], cudaEventDisableTiming));
        PCK(cudaEventCreateWithFlags(&ev_rd_[i], cudaEventDisableTiming));
    }
#else
    PCK(cudaEventCreateWithFlags(&ev_out_[0], cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_out_[1], cudaEventDisableTiming));
#endif
    PCK(cudaMalloc(&d_e8p1_, 2048));
    PCK(cudaMemcpy(d_e8p1_, pack.e8p, 2048, cudaMemcpyHostToDevice));
    PCK(cudaMalloc(&d_ids1_, sz_ids_));
    if (const char* v = std::getenv("NCX_PEER_SUM")) sum_ = std::atoi(v) != 0;
    if (sum_) {
        PCK(cudaMalloc(&d_wts1_, sz_ids_));
        PCK(cudaMalloc(&d_sum1_, sz_y_ / 10));
        for (int b = 0; b < 2; ++b) PCK(cudaHostAlloc((void**)&h_wts_[b], sz_ids_, cudaHostAllocPortable));
    }
    PCK(cudaMalloc(&d_lat1_, sz_lat_));
    PCK(cudaMalloc(&xs1_.zp, (size_t)tmax * 768 * 4));
    PCK(cudaMalloc(&xs1_.zh, (size_t)tmax * 768 * 4));
    PCK(cudaMalloc(&xs1_.h, (size_t)tmax * 10 * 4096 * 4));
    // #12859: alias xs1_.a to xs1_.h whenever the peer GPU does not need separate f16tc activation staging
    // (saves 320 MiB at tmax=2048 on Ampere/Ada/Blackwell/Pascal/HIP, matching alloc_row_scratch()).
    bool peer_f16tc = false;
#if !defined(STRATA_USE_HIP)
    {
        cudaDeviceProp dp1{};
        if (cudaGetDeviceProperties(&dp1, dev1) == cudaSuccess) {
            peer_f16tc = (dp1.major == 7);
        }
    }
#endif
    if (peer_f16tc) {
        PCK(cudaMalloc(&xs1_.a, (size_t)tmax * 10 * 4096 * 4));
        xs1_a_owned_ = true;
    } else {
        xs1_.a = xs1_.h;
        xs1_a_owned_ = false;
    }
    PCK(cudaMalloc(&xs1_.y, sz_y_));
    (void)pool;
    PCK(cudaMalloc(&xs1_.aq, (size_t)tmax * 10 * 8192));
    PCK(cudaMalloc(&xs1_.as, (size_t)tmax * 10 * 32 * 4));
    if (!reserve_expert_verify()) { err = "peer device: no memory for the expert verify buffers"; cleanup(); return false; }
    // ---- primary ----
    PCK(cudaSetDevice(dev0));
    PCK(cudaStreamCreateWithFlags(&s0c_, cudaStreamNonBlocking));
#if defined(STRATA_USE_HIP)
    pipe_seq_ = 0;
    cur_slot_[0] = cur_slot_[1] = -1;
    prev_slot_[0] = prev_slot_[1] = -1;
    // these three are recorded on the primary's streams and only waited on across cards, so they
    // belong to the primary device; ev_rd_ is the peer's and is created with it above
    for (int i = 0; i < kPipeSlots; ++i) {
        PCK(cudaEventCreateWithFlags(&ev_in_[i], cudaEventDisableTiming));
        PCK(cudaEventCreateWithFlags(&ev_yp_[i], cudaEventDisableTiming));
        PCK(cudaEventCreateWithFlags(&ev_merge_[i], cudaEventDisableTiming));
    }
    for (int b = 0; b < 2; ++b) {
        PCK(cudaMalloc(&d_yp0_[b], sz_y_));
        if (!p2p_) {
            PCK(cudaHostAlloc((void**)&h_disp_[b], sz_ids_ + sz_lat_, cudaHostAllocPortable));
            PCK(cudaHostAlloc((void**)&h_ret_[b], sz_y_, cudaHostAllocPortable));
        }
    }
#else
    for (int b = 0; b < 2; ++b) {
        PCK(cudaEventCreateWithFlags(&ev_in_[b], cudaEventDisableTiming));
        PCK(cudaEventCreateWithFlags(&ev_yp_[b], cudaEventDisableTiming));
        PCK(cudaEventCreateWithFlags(&ev_merge_[b], cudaEventDisableTiming));
        PCK(cudaMalloc(&d_yp0_[b], sz_y_));
        if (!p2p_) {
            PCK(cudaHostAlloc((void**)&h_disp_[b], sz_ids_ + sz_lat_, cudaHostAllocPortable));
            PCK(cudaHostAlloc((void**)&h_ret_[b], sz_y_, cudaHostAllocPortable));
        }
    }
#endif
    // Pre-allocate per-device verify scratch on both GPUs before any stream capture (#11534 / #11547).
    PCK(cudaSetDevice(dev1));
    prealloc_verify_scratch();
    PCK(cudaSetDevice(dev0));
    prealloc_verify_scratch();
    // direct-mode mailbox (pinned, mapped, visible to both cards) and the per-card call counters
    direct_ = !pool;  // pool classification synchronizes the host, so never poll a mailbox
#if defined(STRATA_USE_HIP)
    direct_ = false;  // direct-mode mailboxes use CUDA PTX; HIP uses the host-staged/P2P transport
#else
    // #12887: Pascal (sm_6x, e.g. 2x Quadro P6000 in a Proxmox/VFIO VM) without P2P uses host-staged async
    // transport by default instead of spin-polling mapped host memory across virtualized PCIe root complexes.
    if (direct_ && !p2p_) {
        cudaDeviceProp dp0{}, dp1{};
        if ((cudaGetDeviceProperties(&dp0, dev0) == cudaSuccess && dp0.major < 7) ||
            (cudaGetDeviceProperties(&dp1, dev1) == cudaSuccess && dp1.major < 7)) {
            direct_ = false;
        }
    }
#endif
    if (const char* v = std::getenv("NCX_PEER_DIRECT")) direct_ = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_NO_GRAPH")) if (std::atoi(v)) direct_ = false;
    if (tmax < kDirectMaxT) direct_ = false;
    timing_ = std::getenv("NCX_PEER_TIME") != nullptr;
#if !defined(STRATA_USE_HIP)
    if (direct_) {
        PCK(cudaHostAlloc(&mb_, sizeof(Mailbox), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(mb_, 0, sizeof(Mailbox));
        PCK(cudaMalloc(&d_c0_, 4));
        PCK(cudaMemset(d_c0_, 0, 4));
        PCK(cudaSetDevice(dev1));
        PCK(cudaMalloc(&d_c1_, 4));
        PCK(cudaMemset(d_c1_, 0, 4));
        const char* ar_env = std::getenv("NCX_PEER_SM120_AR");
        const bool want_ar = !ar_env || std::atoi(ar_env) != 0;
        if (want_ar && sm120::peer_ar_init(dev0, dev1, kDirectMaxT, p2p_)) {
            PCK(cudaSetDevice(dev1));
            if (!d_wts1_) PCK(cudaMalloc(&d_wts1_, (size_t)kDirectMaxT * 10u * sizeof(float)));
            PCK(cudaMalloc(&d_part1_, (size_t)kDirectMaxT * 768u * sizeof(float)));
            PCK(cudaMalloc(&d_ar_sum1_, (size_t)kDirectMaxT * 768u * sizeof(float)));
            PCK(cudaSetDevice(dev0));
            PCK(cudaMalloc(&d_part0_, (size_t)kDirectMaxT * 768u * sizeof(float)));
            PCK(cudaMalloc(&d_ar_sum0_, (size_t)kDirectMaxT * 768u * sizeof(float)));
            sm120_ar_ = true;
        }
        PCK(cudaSetDevice(dev0));
    }
#endif
    inited_ = true;
    init_guard.ok = true;
    return true;
}

void PeerExperts::begin_token(int T, float clamp) {
#if defined(STRATA_USE_HIP)
    (void)T; (void)clamp;
#else
    if (!use_direct(T)) return;
    PCK_FATAL(cudaSetDevice(dev1_));
    Mailbox* mb1 = nullptr;
    PCK_FATAL(cudaHostGetDevicePointer((void**)&mb1, mb_, 0));
    cudaGraphExec_t ge = (cudaGraphExec_t)gexec1_[T];
    if (!ge) {
        // Ensure per-device verify scratch is allocated BEFORE stream capture begins (#11534 / #11547).
        prealloc_verify_scratch();
        cudaGraph_t gr = nullptr;
        PCK_FATAL(cudaStreamBeginCapture(s1_, cudaStreamCaptureModeThreadLocal));
        for (int slot = 0; slot < n_moe_; ++slot) {
            k_pm_recv<<<1, 256, 0, s1_>>>(mb1, d_c1_, d_ids1_, sm120_ar_ ? d_wts1_ : nullptr, (uint16_t*)d_lat1_, T);
            launch_expert_prep(d_lat1_, T, xs1_, s1_);
            { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
              set_expert_rows(T);
              if ((size_t)slot < lc1_.size()) set_iq_host_codes(lc1_[(size_t)slot], lc2_[(size_t)slot]);
              launch_expert_pairs(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, nullptr, T * 10, 10, clamp, d_e8p1_, xs1_, s1_);
              g_probe = pr_; }
            if (sm120_ar_) {
                k_peer_partial_sum<<<T, 256, 0, s1_>>>(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, d_wts1_, xs1_.y, d_part1_, 10);
                k_pm_inc<<<1, 1, 0, s1_>>>(d_c1_);
                if (!sm120::peer_ar_launch(1, d_part1_, d_ar_sum1_, T, 768, s1_, /*pdl=*/false)) {
                    std::fprintf(stderr, "[ncx-peer] FATAL: Task 20 peer_ar_launch(rank=1) failed\n");
                    std::exit(2);
                }
            } else {
                k_pm_store<<<1, 256, 0, s1_>>>(mb1, d_c1_, d_tab1_ + (size_t)slot * n_exp_, d_ids1_, xs1_.y, T);
            }
        }
        PCK_FATAL(cudaStreamEndCapture(s1_, &gr));
        PCK_FATAL(cudaGraphInstantiate(&ge, gr, 0));
        PCK_FATAL(cudaGraphDestroy(gr));
        gexec1_[T] = (void*)ge;
    }
    PCK_FATAL(cudaGraphLaunch(ge, s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
#endif
}

size_t PeerExperts::peer_free_bytes() const {
    size_t fb = 0, tb = 0;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(dev1_);
    cudaMemGetInfo(&fb, &tb);
    cudaSetDevice(cur);
    return fb;
}

bool PeerExperts::load_shards(const Pack& pack, const PeerPlan& plan, ExpDesc*& d_tab0_out, std::string& err) {
    if (!upload(pack, plan, 0, err)) return false;
    d_tab0_out = d_tab0_;
    return true;
}

bool PeerExperts::load_peer_only(const Pack& pack, const PeerPlan& plan, std::string& err) {
    return upload(pack, plan, 1, err);
}

bool PeerExperts::upload(const Pack& pack, const PeerPlan& plan, int first_rank, std::string& err) {
    const size_t total = pack.experts.size();
    // MXFP4 slabs are the untouched native checkpoint experts: the pack sets flags=3 on every slab but only the S*_K / S2_E8P
    // sides are rotated (same fix as Engine::setup_experts)
    auto fix_flags = [&](const Expert& x) {
        uint16_t fl = x.flags;
        if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    std::vector<int64_t> loff(total, -1);
    uint64_t bytes[2] = {0, 0};
    for (size_t g = 0; g < total; ++g) {
        const int r = plan.owner[g];
        if (r < first_rank) continue;
        loff[g] = (int64_t)bytes[r];
        bytes[r] += (pack.experts[g].bytes + 255u) & ~255u;  // 256-byte aligned slabs
    }
    shard_bytes_[0] = bytes[0];
    shard_bytes_[1] = bytes[1];
    uint8_t* d_sec[2] = {nullptr, nullptr};
    for (int r = first_rank; r < 2; ++r) {
        PCK(cudaSetDevice(r == 0 ? dev0_ : dev1_));
        PCK(cudaMalloc(&d_sec[r], std::max<uint64_t>(bytes[r], 256)));
    }
    d_sec0_ = d_sec[0];
    d_sec1_ = d_sec[1];
    lc1_.assign((size_t)(n_moe_ > 0 ? n_moe_ : 1), 0);
    lc2_.assign((size_t)(n_moe_ > 0 ? n_moe_ : 1), 0);
    for (int s = 0; s < n_moe_; ++s) {
        const size_t g = (size_t)s * (size_t)n_exp_;
        if (g < total) { lc1_[(size_t)s] = pack.experts[g].c1; lc2_[(size_t)s] = pack.experts[g].c2; }
    }
    // upload: blocks of ~64 MiB of local bytes per card, read with pread into pinned buffers by 4 threads per card
    struct Blk { int r; size_t first, last; uint64_t lo, hi; };
    std::vector<Blk> blks;
    for (int r = first_rank; r < 2; ++r) {
        size_t first = 0;
        bool open = false;
        uint64_t lo = 0;
        for (size_t g = 0; g < total; ++g) {
            if (plan.owner[g] != r) continue;
            if (!open) { first = g; lo = (uint64_t)loff[g]; open = true; }
            const uint64_t end = (uint64_t)loff[g] + pack.experts[g].bytes;
            if (end - lo >= (64ull << 20)) { blks.push_back({r, first, g, lo, end}); open = false; }
        }
        if (open) {
            size_t lastg = first;
            for (size_t g = first; g < total; ++g) if (plan.owner[g] == r) lastg = g;
            blks.push_back({r, first, lastg, lo, (uint64_t)loff[lastg] + pack.experts[lastg].bytes});
        }
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> th;
    const int NT = 6;
    for (int t = 0; t < NT; ++t)
        th.emplace_back([&, t]() {
            (void)t;
            uint8_t* hb[2] = {nullptr, nullptr};
            cudaStream_t s[2] = {nullptr, nullptr};
            const size_t HB = 192ull << 20;
            for (int r = first_rank; r < 2; ++r) {
                cudaSetDevice(r == 0 ? dev0_ : dev1_);
                if (cudaMallocHost(&hb[r], HB) != cudaSuccess) { failed = true; return; }
                cudaStreamCreateWithFlags(&s[r], cudaStreamNonBlocking);
            }
            while (!failed) {
                const size_t i = next.fetch_add(1);
                if (i >= blks.size()) break;
                const Blk& b = blks[i];
                if (b.hi - b.lo > HB) { failed = true; break; }
                for (size_t g = b.first; g <= b.last; ++g) {
                    if (plan.owner[g] != b.r) continue;
                    if (!pack.pread_expert(pack.experts[g], hb[b.r] + ((uint64_t)loff[g] - b.lo))) { failed = true; break; }
                }
                if (failed) break;
                cudaSetDevice(b.r == 0 ? dev0_ : dev1_);
                cudaMemcpyAsync(d_sec[b.r] + b.lo, hb[b.r], b.hi - b.lo, cudaMemcpyHostToDevice, s[b.r]);
                cudaStreamSynchronize(s[b.r]);
            }
            for (int r = first_rank; r < 2; ++r) {
                cudaSetDevice(r == 0 ? dev0_ : dev1_);
                cudaStreamDestroy(s[r]);
                cudaFreeHost(hb[r]);
            }
        });
    for (auto& x : th) x.join();
    if (failed) { err = "peer: expert upload failed"; return false; }
    // descriptor tables (index = moe_slot * n_exp + e; nullptr base = owned by the other card)
    std::vector<ExpDesc> tab[2];
    if (!first_rank) tab[0].assign(total, ExpDesc{nullptr, 0, 0, 0, 0});
    tab[1].assign(total, ExpDesc{nullptr, 0, 0, 0, 0});
    for (size_t g = 0; g < total; ++g) {
        const Expert& x = pack.experts[g];
        const int r = plan.owner[g];
        if (r < first_rank) continue;
        ExpDesc d;
        d.base = d_sec[r] + loff[g];
        d.w2off = x.w2off;
        d.c1 = x.c1;
        d.c2 = x.c2;
        d.flags = fix_flags(x);
        tab[r][g] = d;
    }
    PCK(cudaSetDevice(dev0_));
    if (!first_rank) {
        PCK(cudaMalloc(&d_tab0_, total * sizeof(ExpDesc)));
        PCK(cudaMemcpy(d_tab0_, tab[0].data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    }
    PCK(cudaMalloc(&d_own1_, total));
    PCK(cudaMemcpy(d_own1_, plan.owner.data(), total, cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev1_));
    PCK(cudaMalloc(&d_tab1_, total * sizeof(ExpDesc)));
    PCK(cudaMemcpy(d_tab1_, tab[1].data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev0_));
    return true;
}

void PeerExperts::dispatch(int slot, int T, const int32_t* d_ids0, const float* d_wts0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0) {
#if !defined(STRATA_USE_HIP)
    if (use_direct(T)) {
        Mailbox* mb0 = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, mb_, 0));
        k_pm_send<<<1, 256, 0, st0>>>(mb0, d_c0_, d_ids0, sm120_ar_ ? d_wts0 : nullptr, (const uint16_t*)d_lat0, T);
        if (timing_) { if (!tev_[0][slot]) { cudaEventCreate(&tev_[0][slot]); cudaEventCreate(&tev_[1][slot]); } cudaEventRecord(tev_[0][slot], st0); }
        return;
    }
#endif
    last_lat0_ = d_lat0;
    last_clamp_ = clamp;
    dispatch_slice(slot, T > tmax_ ? tmax_ : T, d_ids0, d_wts0, d_lat0, clamp, st0, 0);
}

void PeerExperts::dispatch_slice(int slot, int T, const int32_t* d_ids0, const float* d_wts0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0, int b) {
#if defined(STRATA_USE_HIP)
    (void)d_wts0;
    const size_t nid = (size_t)T * 10 * 4, nlat = (size_t)T * 768 * 2, ny = (size_t)T * 10 * 768 * 4;
    if (pipe_seq_ > 0 && (pipe_seq_ % kPipeSlots) == 0) {
        // Reusing a ring slot can happen while earlier cross-device event waits are still
        // queued. 44-layer models make a full pass every few tokens, so this full drain is
        // rare and keeps HIP event re-recording strictly ordered.
        PCK_FATAL(cudaSetDevice(dev1_));
        PCK_FATAL(cudaStreamSynchronize(s1_));
        PCK_FATAL(cudaSetDevice(dev0_));
        PCK_FATAL(cudaStreamSynchronize(s0c_));
        PCK_FATAL(cudaStreamSynchronize(st0));
        prev_slot_[0] = -1;
        prev_slot_[1] = -1;
    }
    const int cur = (int)(pipe_seq_ % kPipeSlots);
    ++pipe_seq_;
    cur_slot_[b] = cur;
    const int prev_b = prev_slot_[b];
    // dev0: hand the inputs over (wait for previous slice on buffer b to finish reading h_disp_[b])
    if (!p2p_) {
        if (prev_b >= 0) PCK_FATAL(cudaStreamWaitEvent(st0, ev_rd_[prev_b], 0));
        PCK_FATAL(cudaMemcpyAsync(h_disp_[b], d_ids0, nid, cudaMemcpyDeviceToHost, st0));
        PCK_FATAL(cudaMemcpyAsync(h_disp_[b] + sz_ids_, d_lat0, nlat, cudaMemcpyDeviceToHost, st0));
    }
    PCK_FATAL(cudaEventRecord(ev_in_[cur], st0));
    // dev1: wait, receive, compute the pairs it owns, send the rows back
    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaStreamWaitEvent(s1_, ev_in_[cur], 0));
    if (p2p_ && prev_b >= 0) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_merge_[prev_b], 0));  // d_yp0_[b] of previous use is consumed
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_ids1_, dev1_, d_ids0, dev0_, nid, s1_));
        PCK_FATAL(cudaMemcpyPeerAsync(d_lat1_, dev1_, d_lat0, dev0_, nlat, s1_));
    } else {
        PCK_FATAL(cudaMemcpyAsync(d_ids1_, h_disp_[b], nid, cudaMemcpyHostToDevice, s1_));
        PCK_FATAL(cudaMemcpyAsync(d_lat1_, h_disp_[b] + sz_ids_, nlat, cudaMemcpyHostToDevice, s1_));
    }
    // finish()/finish_slice_f64() puts this wait on the primary stream before the next layer overwrites
    // the shared ids/latent (and, in the staged path, before h_disp_[b] is reused).
    PCK_FATAL(cudaEventRecord(ev_rd_[cur], s1_));
    launch_expert_prep(d_lat1_, T, xs1_, s1_);
    if (timing_) { if (!tev1_[0][slot]) { cudaEventCreate(&tev1_[0][slot]); cudaEventCreate(&tev1_[1][slot]); } cudaEventRecord(tev1_[0][slot], s1_); }
    { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
      set_expert_rows(T);
      launch_expert_pairs(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, nullptr, T * 10, 10, clamp, d_e8p1_, xs1_, s1_);
      g_probe = pr_; }
    if (timing_) cudaEventRecord(tev1_[1][slot], s1_);
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_yp0_[b], dev0_, xs1_.y, dev1_, ny, s1_));
    } else {
        if (prev_b >= 0) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_yp_[prev_b], 0));  // h_ret_[b] of previous use has been uploaded
        PCK_FATAL(cudaMemcpyAsync(h_ret_[b], xs1_.y, ny, cudaMemcpyDeviceToHost, s1_));
    }
    PCK_FATAL(cudaEventRecord(ev_out_[cur], s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
    if (!p2p_) {  // dev0 copy stream: upload the rows as soon as the peer has sent them
        if (prev_b >= 0) PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_merge_[prev_b], 0));
        PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_out_[cur], 0));
        PCK_FATAL(cudaMemcpyAsync(d_yp0_[b], h_ret_[b], ny, cudaMemcpyHostToDevice, s0c_));
        PCK_FATAL(cudaEventRecord(ev_yp_[cur], s0c_));
    }
#else
    const bool sum = (d_wts0 != nullptr) && use_sum(T);
    const size_t nid = (size_t)T * 10 * 4, nlat = (size_t)T * 768 * 2, nw = (size_t)T * 10 * 4;
    const size_t ny = (size_t)T * (sum ? 1 : 10) * 768 * 4;
    const float* d_out1 = sum ? d_sum1_ : xs1_.y;
    // dev0: hand the inputs over
    if (!p2p_) {
        PCK_FATAL(cudaMemcpyAsync(h_disp_[b], d_ids0, nid, cudaMemcpyDeviceToHost, st0));
        PCK_FATAL(cudaMemcpyAsync(h_disp_[b] + sz_ids_, d_lat0, nlat, cudaMemcpyDeviceToHost, st0));
        if (sum) PCK_FATAL(cudaMemcpyAsync(h_wts_[b], d_wts0, nw, cudaMemcpyDeviceToHost, st0));
    }
    PCK_FATAL(cudaEventRecord(ev_in_[b], st0));
    // dev1: wait, receive, compute the pairs it owns, send the rows back
    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaStreamWaitEvent(s1_, ev_in_[b], 0));
    if (p2p_ && merge_recorded_[b]) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_merge_[b], 0));  // d_yp0_[b] of previous use is consumed
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_ids1_, dev1_, d_ids0, dev0_, nid, s1_));
        PCK_FATAL(cudaMemcpyPeerAsync(d_lat1_, dev1_, d_lat0, dev0_, nlat, s1_));
        if (sum) PCK_FATAL(cudaMemcpyPeerAsync(d_wts1_, dev1_, d_wts0, dev0_, nw, s1_));
    } else {
        PCK_FATAL(cudaMemcpyAsync(d_ids1_, h_disp_[b], nid, cudaMemcpyHostToDevice, s1_));
        PCK_FATAL(cudaMemcpyAsync(d_lat1_, h_disp_[b] + sz_ids_, nlat, cudaMemcpyHostToDevice, s1_));
        if (sum) PCK_FATAL(cudaMemcpyAsync(d_wts1_, h_wts_[b], nw, cudaMemcpyHostToDevice, s1_));
    }
    launch_expert_prep(d_lat1_, T, xs1_, s1_);
    if (timing_) { if (!tev1_[0][slot]) { cudaEventCreate(&tev1_[0][slot]); cudaEventCreate(&tev1_[1][slot]); } cudaEventRecord(tev1_[0][slot], s1_); }
    { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
      set_expert_rows(T);
      if ((size_t)slot < lc1_.size()) set_iq_host_codes(lc1_[(size_t)slot], lc2_[(size_t)slot]);
      launch_expert_pairs(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, nullptr, T * 10, 10, clamp, d_e8p1_, xs1_, s1_);
      g_probe = pr_; }
    if (sum) k_peer_sum<<<T, 256, 0, s1_>>>(d_tab1_ + (size_t)slot * n_exp_, xs1_.y, d_ids1_, d_wts1_, 10, d_sum1_);
    if (timing_) cudaEventRecord(tev1_[1][slot], s1_);
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_yp0_[b], dev0_, d_out1, dev1_, ny, s1_));
    } else {
        if (merge_recorded_[b]) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_yp_[b], 0));  // h_ret_[b] of previous use has been uploaded
        PCK_FATAL(cudaMemcpyAsync(h_ret_[b], d_out1, ny, cudaMemcpyDeviceToHost, s1_));
    }
    PCK_FATAL(cudaEventRecord(ev_out_[b], s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
    if (!p2p_) {  // dev0 copy stream: upload the rows as soon as the peer has sent them
        if (merge_recorded_[b]) PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_merge_[b], 0));
        PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_out_[b], 0));
        PCK_FATAL(cudaMemcpyAsync(d_yp0_[b], h_ret_[b], ny, cudaMemcpyHostToDevice, s0c_));
        PCK_FATAL(cudaEventRecord(ev_yp_[b], s0c_));
    }
#endif
}

void PeerExperts::run_local(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, const uint8_t* d_e8p0,
                            ExpertScratch& xs0, cudaStream_t st0) {
    launch_expert_prep(d_lat0, T, xs0, st0);
    set_expert_rows(T);
    if ((size_t)slot < lc1_.size()) set_iq_host_codes(lc1_[(size_t)slot], lc2_[(size_t)slot]);
    launch_expert_pairs(d_tab0_ + (size_t)slot * n_exp_, d_ids0, nullptr, T * 10, 10, clamp, d_e8p0, xs0, st0);
}

void PeerExperts::finish(int slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0, __nv_bfloat16* d_z_out,
                         cudaStream_t st0) {
#if defined(STRATA_USE_HIP)
    int b = 0;
    for (int off = 0; off < T; off += tmax_) {
        const int tc = (T - off) > tmax_ ? tmax_ : (T - off);
        const int next_off = off + tmax_;
        if (next_off < T) {
            const int ntc = (T - next_off) > tmax_ ? tmax_ : (T - next_off);
            dispatch_slice(slot, ntc, d_ids0 + (size_t)next_off * 10, d_wts0 + (size_t)next_off * 10,
                           last_lat0_ + (size_t)next_off * 768, last_clamp_, st0, 1 - b);
        }
        const int cur = cur_slot_[b];
        PCK_FATAL(cudaStreamWaitEvent(st0, p2p_ ? ev_out_[cur] : ev_yp_[cur], 0));
        PCK_FATAL(cudaStreamWaitEvent(st0, ev_rd_[cur], 0));
        k_combine_peer<<<tc, 256, 0, st0>>>(
            xs0.y + (size_t)off * 10 * 768, d_yp0_[b],
            d_ids0 + (size_t)off * 10, d_wts0 + (size_t)off * 10,
            d_own1_ + (size_t)slot * n_exp_, 10,
            d_z_out + (size_t)off * 768);
        PCK_FATAL(cudaEventRecord(ev_merge_[cur], st0));
        prev_slot_[b] = cur;
        b = 1 - b;
    }
#else
    if (use_direct(T)) {
        if (sm120_ar_) {
            k_peer_partial_sum<<<T, 256, 0, st0>>>(d_tab0_ + (size_t)slot * n_exp_, d_ids0, d_wts0, xs0.y, d_part0_, 10);
            if (!sm120::peer_ar_launch(0, d_part0_, d_ar_sum0_, T, 768, st0, /*pdl=*/false)) {
                std::fprintf(stderr, "[ncx-peer] FATAL: Task 20 peer_ar_launch(rank=0) failed\n");
                std::exit(2);
            }
            k_ar_f32_to_bf16<<<(T * 768 + 255) / 256, 256, 0, st0>>>(d_ar_sum0_, d_z_out, T * 768);
            k_pm_inc<<<1, 1, 0, st0>>>(d_c0_);
            if (timing_ && tev_[1][slot]) cudaEventRecord(tev_[1][slot], st0);
            return;
        }
        Mailbox* mb0 = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, mb_, 0));
        k_pm_combine<<<T, 256, 0, st0>>>(mb0, d_c0_, xs0.y, d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_z_out);
        k_pm_inc<<<1, 1, 0, st0>>>(d_c0_);
        if (timing_ && tev_[1][slot]) cudaEventRecord(tev_[1][slot], st0);
        return;
    }
    int b = 0;
    for (int off = 0; off < T; off += tmax_) {
        const int tc = (T - off) > tmax_ ? tmax_ : (T - off);
        const int next_off = off + tmax_;
        if (next_off < T) {
            const int ntc = (T - next_off) > tmax_ ? tmax_ : (T - next_off);
            dispatch_slice(slot, ntc, d_ids0 + (size_t)next_off * 10, d_wts0 + (size_t)next_off * 10,
                           last_lat0_ + (size_t)next_off * 768, last_clamp_, st0, 1 - b);
        }
        PCK_FATAL(cudaStreamWaitEvent(st0, p2p_ ? ev_out_[b] : ev_yp_[b], 0));
        if (use_sum(tc)) {
            k_combine_peer_sum<<<tc, 256, 0, st0>>>(
                xs0.y + (size_t)off * 10 * 768, d_yp0_[b],
                d_ids0 + (size_t)off * 10, d_wts0 + (size_t)off * 10,
                d_own1_ + (size_t)slot * n_exp_, 10,
                d_z_out + (size_t)off * 768);
        } else {
            k_combine_peer<<<tc, 256, 0, st0>>>(
                xs0.y + (size_t)off * 10 * 768, d_yp0_[b],
                d_ids0 + (size_t)off * 10, d_wts0 + (size_t)off * 10,
                d_own1_ + (size_t)slot * n_exp_, 10,
                d_z_out + (size_t)off * 768);
        }
        PCK_FATAL(cudaEventRecord(ev_merge_[b], st0));
        merge_recorded_[b] = true;
        b = 1 - b;
    }
#endif
}

void PeerExperts::start_slice(int slot, int tc, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0, int b) {
    dispatch_slice(slot, tc, d_ids0, nullptr, d_lat0, clamp, st0, b);
}

void PeerExperts::finish_slice_f64(int slot, int tc, const int32_t* d_ids0, const float* d_wts0, double* d_zacc0, cudaStream_t st0, int b) {
#if defined(STRATA_USE_HIP)
    const int cur = cur_slot_[b];
    PCK_FATAL(cudaStreamWaitEvent(st0, p2p_ ? ev_out_[cur] : ev_yp_[cur], 0));
    PCK_FATAL(cudaStreamWaitEvent(st0, ev_rd_[cur], 0));
    k_accum_peer_f64<<<tc, 256, 0, st0>>>(d_yp0_[b], d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_zacc0);
    PCK_FATAL(cudaEventRecord(ev_merge_[cur], st0));
    prev_slot_[b] = cur;
#else
    PCK_FATAL(cudaStreamWaitEvent(st0, p2p_ ? ev_out_[b] : ev_yp_[b], 0));
    k_accum_peer_f64<<<tc, 256, 0, st0>>>(d_yp0_[b], d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_zacc0);
    PCK_FATAL(cudaEventRecord(ev_merge_[b], st0));
    merge_recorded_[b] = true;
#endif
}

// ---------------------------------------------------------------------------------------------
// 50/50 split LM head across GPU 0 and GPU 1 (#12512, NCX_PEER_HEAD_SPLIT)
// ---------------------------------------------------------------------------------------------
size_t PeerExperts::estimate_head_bytes(const Pack& pack, int n_rows, int K, bool r4_trunk) {
#if defined(STRATA_USE_HIP)
    (void)pack; (void)n_rows; (void)K; (void)r4_trunk;
    return 0;
#else
    const Tensor* t = pack.find("output.weight");
    if (!t) t = pack.find("model.output.weight");
    if (!t || n_rows <= 0 || K <= 0) return 0;
    size_t wbytes = 0;
    if (code_is_gguf_iq(t->code) && (K % 256) == 0) {
        const uint8_t r4c = r4_trunk ? r4_code_for(t->code) : 0;
        if (r4c != 0) wbytes = ((size_t)n_rows * (size_t)K / 256u) * 144u;
        else wbytes = (size_t)matrix_bytes(t->code, (uint64_t)n_rows, (uint64_t)K) + 16u;
    } else if (t->code == C_S8_K && (K % 512) == 0) {
        wbytes = (size_t)n_rows * (size_t)K + ((size_t)n_rows * (size_t)K / 64u) * 4u;
    } else if (t->code == C_S4_K && (K % 512) == 0) {
        const size_t nsb = (size_t)n_rows * (size_t)K / 256u;
        wbytes = (size_t)n_rows * (size_t)K / 2u + nsb * 6u;
    } else if (t->code == C_S3_K && (K % 512) == 0) {
        const size_t nsb = (size_t)n_rows * (size_t)K / 256u;
        wbytes = (size_t)n_rows * (size_t)K * 3u / 8u + nsb * 6u;
    } else if (t->code == C_MXFP4 && (K % 512) == 0) {
        wbytes = (size_t)n_rows * (size_t)K / 2u + (size_t)n_rows * (size_t)K / 32u;
    } else {
        wbytes = (size_t)n_rows * (size_t)K * 2u;  // BF16 fallback
    }
    const size_t scratch = (size_t)kHeadMaxM * (size_t)n_rows * 4u + (32ull << 20);  // logits buf + staging/margin
    return wbytes + scratch;
#endif
}

bool PeerExperts::init_head(const Pack& pack, int n_start, int n_rows, int K, bool r4_trunk, bool use_fused, bool sm120_v3_trunk, std::string& err) {
#if defined(STRATA_USE_HIP)
    (void)pack; (void)n_start; (void)n_rows; (void)K; (void)r4_trunk; (void)use_fused; (void)sm120_v3_trunk;
    err = "NCX_PEER_HEAD_SPLIT is CUDA-only";
    return false;
#else
    if (!inited_ || head_on_) return head_on_;
    const Tensor* t = pack.find("output.weight");
    if (!t) t = pack.find("model.output.weight");
    if (!t) { err = "peer head split: output.weight not found"; return false; }
    const int64_t full_rows = t->numel() / (int64_t)K;
    if (n_start < 0 || n_rows <= 0 || (int64_t)n_start + (int64_t)n_rows > full_rows) {
        err = "peer head split: row slice out of range";
        return false;
    }
    const uint8_t* base_src = pack.ptr(*t);
    if (!base_src) { err = "peer head split: output.weight has no host backing"; return false; }

    PCK(cudaSetDevice(dev1_));
    dm_init_slots(nullptr);  // ensure dev1_ has its own per-device dp4a / iqtrunk activation slots
    head_n0_ = n_start;
    head_n1_ = n_rows;
    head_K_ = K;
    head_use_fused_ = use_fused;
    head_sm120_v3_ = sm120_v3_trunk;
    head_fwht_ = (t->code == C_MXFP4) ? false : t->fwht;
    head_bytes_ = 0;

    uint8_t* d_tmp_stage = nullptr;
    auto cleanup_fail = [&]() {
        if (d_tmp_stage) { cudaFree(d_tmp_stage); d_tmp_stage = nullptr; }
        if (cb1_) { cublasDestroy(reinterpret_cast<cublasHandle_t>(cb1_)); cb1_ = nullptr; }
        cudaFree(d_hq1_); d_hq1_ = nullptr;
        cudaFree(d_hsc1_); d_hsc1_ = nullptr;
        cudaFree(d_hraw1_); d_hraw1_ = nullptr;
        cudaFree(d_hhi1_); d_hhi1_ = nullptr;
        cudaFree(d_hsd1_); d_hsd1_ = nullptr;
        cudaFree(d_hsu1_); d_hsu1_ = nullptr;
        cudaFree(d_hbf1_); d_hbf1_ = nullptr;
        cudaFree(d_hx1_); d_hx1_ = nullptr;
        cudaFree(d_hxh1_); d_hxh1_ = nullptr;
        cudaFree(d_hlog1_); d_hlog1_ = nullptr;
        cudaFree(d_hamax_id1_); d_hamax_id1_ = nullptr;
        cudaFree(d_hamax_val1_); d_hamax_val1_ = nullptr;
        if (ev_hout_) { cudaEventDestroy(ev_hout_); ev_hout_ = nullptr; }
        if (h_hx_) { cudaFreeHost(h_hx_); h_hx_ = nullptr; }
        if (h_hamax_id_) { cudaFreeHost(h_hamax_id_); h_hamax_id_ = nullptr; }
        if (h_hamax_val_) { cudaFreeHost(h_hamax_val_); h_hamax_val_ = nullptr; }
        cudaSetDevice(dev0_);
        if (ev_hin_) { cudaEventDestroy(ev_hin_); ev_hin_ = nullptr; }
        cudaGetLastError();
    };
    #define PH_CK(call) do { cudaError_t e__ = (call); if (e__ != cudaSuccess) { err = std::string("peer head split CUDA ") + #call + ": " + cudaGetErrorString(e__); cleanup_fail(); return false; } } while (0)

    if (code_is_gguf_iq(t->code) && (K % 256) == 0) {
        const size_t rb = (size_t)matrix_bytes(t->code, 1, (uint64_t)K);
        const size_t slice_bytes = (size_t)n_rows * rb;
        const uint8_t* slice_src = base_src + (size_t)n_start * rb;
        const uint8_t r4c = r4_trunk ? r4_code_for(t->code) : 0;
        head_fwht_ = false;
        if (r4c != 0) {
            const size_t nsb = (size_t)n_rows * (size_t)K / 256u;
            head_code_ = r4c;
            PH_CK(cudaMalloc(&d_hraw1_, nsb * 144u));
            PH_CK(cudaMalloc(&d_tmp_stage, slice_bytes));
            PH_CK(cudaMemcpyAsync(d_tmp_stage, slice_src, slice_bytes, cudaMemcpyHostToDevice, s1_));
            launch_repack_iq_to_r4(t->code, d_tmp_stage, d_hraw1_, (int64_t)nsb, s1_);
            PH_CK(cudaStreamSynchronize(s1_));
            cudaFree(d_tmp_stage); d_tmp_stage = nullptr;
            head_bytes_ += nsb * 144u;
        } else {
            head_code_ = t->code;
            PH_CK(cudaMalloc(&d_hraw1_, slice_bytes + 16u));
            PH_CK(cudaMemsetAsync(d_hraw1_ + slice_bytes, 0, 16u, s1_));
            PH_CK(cudaMemcpyAsync(d_hraw1_, slice_src, slice_bytes, cudaMemcpyHostToDevice, s1_));
            PH_CK(cudaStreamSynchronize(s1_));
            head_bytes_ += slice_bytes + 16u;
        }
    } else if (t->code == C_S8_K && (K % 512) == 0) {
        const size_t rb = (size_t)matrix_bytes(C_S8_K, 1, (uint64_t)K);
        const size_t slice_bytes = (size_t)n_rows * rb;
        const size_t nsb = (size_t)n_rows * (size_t)K / 256u;
        head_code_ = C_S8_K;
        PH_CK(cudaMalloc(&d_hq1_, (size_t)n_rows * (size_t)K));
        PH_CK(cudaMalloc(&d_hsc1_, ((size_t)n_rows * (size_t)K / 64u) * sizeof(float)));
        PH_CK(cudaMalloc(&d_tmp_stage, slice_bytes));
        PH_CK(cudaMemcpyAsync(d_tmp_stage, base_src + (size_t)n_start * rb, slice_bytes, cudaMemcpyHostToDevice, s1_));
        launch_relayout_s8(d_tmp_stage, nsb, d_hq1_, d_hsc1_, s1_);
        PH_CK(cudaStreamSynchronize(s1_));
        cudaFree(d_tmp_stage); d_tmp_stage = nullptr;
        head_bytes_ += (size_t)n_rows * (size_t)K + ((size_t)n_rows * (size_t)K / 64u) * sizeof(float);
    } else if (t->code == C_S4_K && (K % 512) == 0) {
        const size_t rb = (size_t)matrix_bytes(C_S4_K, 1, (uint64_t)K);
        const size_t slice_bytes = (size_t)n_rows * rb;
        const size_t nsb = (size_t)n_rows * (size_t)K / 256u;
        head_code_ = C_S4_K;
        PH_CK(cudaMalloc(&d_hraw1_, (size_t)n_rows * (size_t)K / 2u));
        PH_CK(cudaMalloc(&d_hsd1_, nsb * sizeof(uint16_t)));
        PH_CK(cudaMalloc(&d_hsu1_, nsb * sizeof(uint32_t)));
        PH_CK(cudaMalloc(&d_tmp_stage, slice_bytes));
        PH_CK(cudaMemcpyAsync(d_tmp_stage, base_src + (size_t)n_start * rb, slice_bytes, cudaMemcpyHostToDevice, s1_));
        launch_relayout_s4(d_tmp_stage, nsb, d_hraw1_, d_hsd1_, d_hsu1_, s1_);
        PH_CK(cudaStreamSynchronize(s1_));
        cudaFree(d_tmp_stage); d_tmp_stage = nullptr;
        head_bytes_ += (size_t)n_rows * (size_t)K / 2u + nsb * 6u;
    } else if (t->code == C_S3_K && (K % 512) == 0) {
        const size_t rb = (size_t)matrix_bytes(C_S3_K, 1, (uint64_t)K);
        const size_t slice_bytes = (size_t)n_rows * rb;
        const size_t nsb = (size_t)n_rows * (size_t)K / 256u;
        head_code_ = C_S3_K;
        PH_CK(cudaMalloc(&d_hraw1_, (size_t)n_rows * (size_t)K / 4u));
        PH_CK(cudaMalloc(&d_hhi1_, (size_t)n_rows * (size_t)K / 8u));
        PH_CK(cudaMalloc(&d_hsd1_, nsb * sizeof(uint16_t)));
        PH_CK(cudaMalloc(&d_hsu1_, nsb * sizeof(uint32_t)));
        PH_CK(cudaMalloc(&d_tmp_stage, slice_bytes));
        PH_CK(cudaMemcpyAsync(d_tmp_stage, base_src + (size_t)n_start * rb, slice_bytes, cudaMemcpyHostToDevice, s1_));
        launch_relayout_s3(d_tmp_stage, nsb, d_hraw1_, d_hhi1_, d_hsd1_, d_hsu1_, s1_);
        PH_CK(cudaStreamSynchronize(s1_));
        cudaFree(d_tmp_stage); d_tmp_stage = nullptr;
        head_bytes_ += (size_t)n_rows * (size_t)K * 3u / 8u + nsb * 6u;
    } else if (t->code == C_MXFP4 && (K % 512) == 0) {
        // Planar MXFP4 layout in .strata pack: raw [full_rows, K/2] followed by hi [full_rows, K/32]
        const size_t full_wb = (size_t)full_rows * (size_t)K / 2u;
        const size_t slice_wb = (size_t)n_rows * (size_t)K / 2u;
        const size_t slice_sb = (size_t)n_rows * (size_t)K / 32u;
        head_code_ = C_MXFP4;
        PH_CK(cudaMalloc(&d_hraw1_, slice_wb));
        PH_CK(cudaMalloc(&d_hhi1_, slice_sb));
        PH_CK(cudaMemcpyAsync(d_hraw1_, base_src + (size_t)n_start * (size_t)K / 2u, slice_wb, cudaMemcpyHostToDevice, s1_));
        PH_CK(cudaMemcpyAsync(d_hhi1_, base_src + full_wb + (size_t)n_start * (size_t)K / 32u, slice_sb, cudaMemcpyHostToDevice, s1_));
        PH_CK(cudaStreamSynchronize(s1_));
        head_bytes_ += slice_wb + slice_sb;
    } else if (t->code == C_BF16) {
        head_code_ = C_BF16;
        const size_t sb = (size_t)n_rows * (size_t)K * sizeof(__nv_bfloat16);
        PH_CK(cudaMalloc(&d_hbf1_, sb));
        PH_CK(cudaMemcpyAsync(d_hbf1_, base_src + (size_t)n_start * (size_t)K * 2u, sb, cudaMemcpyHostToDevice, s1_));
        cublasHandle_t hcb = nullptr;
        if (cublasCreate(&hcb) != CUBLAS_STATUS_SUCCESS) { err = "peer head split: cublasCreate failed on peer"; cleanup_fail(); return false; }
        cublasSetStream(hcb, s1_);
        cb1_ = reinterpret_cast<void*>(hcb);
        PH_CK(cudaStreamSynchronize(s1_));
        head_bytes_ += sb;
    } else {
        err = "peer head split: unsupported output.weight format code " + std::to_string((int)t->code);
        cleanup_fail();
        return false;
    }

    PH_CK(cudaMalloc(&d_hx1_, (size_t)kHeadMaxM * (size_t)K * sizeof(__nv_bfloat16)));
    PH_CK(cudaMalloc(&d_hxh1_, (size_t)kHeadMaxM * (size_t)K * sizeof(float)));
    PH_CK(cudaMalloc(&d_hlog1_, (size_t)kHeadMaxM * (size_t)n_rows * sizeof(float)));
    PH_CK(cudaMalloc(&d_hamax_id1_, (size_t)kHeadMaxM * sizeof(int32_t)));
    PH_CK(cudaMalloc(&d_hamax_val1_, (size_t)kHeadMaxM * sizeof(float)));
    PH_CK(cudaEventCreateWithFlags(&ev_hout_, cudaEventDisableTiming));
    PH_CK(cudaHostAlloc((void**)&h_hx_, (size_t)kHeadMaxM * (size_t)K * sizeof(__nv_bfloat16), cudaHostAllocPortable));
    PH_CK(cudaHostAlloc((void**)&h_hamax_id_, (size_t)kHeadMaxM * sizeof(int32_t), cudaHostAllocPortable));
    PH_CK(cudaHostAlloc((void**)&h_hamax_val_, (size_t)kHeadMaxM * sizeof(float), cudaHostAllocPortable));
    head_bytes_ += (size_t)kHeadMaxM * (size_t)n_rows * sizeof(float);

    PH_CK(cudaSetDevice(dev0_));
    PH_CK(cudaEventCreateWithFlags(&ev_hin_, cudaEventDisableTiming));
    #undef PH_CK
    head_on_ = true;
    return true;
#endif
}

void PeerExperts::head_launch(const __nv_bfloat16* d_x0, int M, bool do_argmax, cudaStream_t st0) {
#if defined(STRATA_USE_HIP)
    (void)d_x0; (void)M; (void)do_argmax; (void)st0;
#else
    if (!head_on_ || M <= 0 || M > kHeadMaxM) return;
    const size_t xbytes = (size_t)M * (size_t)head_K_ * sizeof(__nv_bfloat16);
    if (!p2p_) {
        PCK_FATAL(cudaMemcpyAsync(h_hx_, d_x0, xbytes, cudaMemcpyDeviceToHost, st0));
    }
    PCK_FATAL(cudaEventRecord(ev_hin_, st0));

    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaStreamWaitEvent(s1_, ev_hin_, 0));
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_hx1_, dev1_, d_x0, dev0_, xbytes, s1_));
    } else {
        PCK_FATAL(cudaMemcpyAsync(d_hx1_, h_hx_, xbytes, cudaMemcpyHostToDevice, s1_));
    }

    // Run upper half [head_n0_, head_n0_ + head_n1_) GEMV -> d_hlog1_ [M, head_n1_]
    if (d_hbf1_) {
        strata::nemochonk::nc_bf16_linear_f32(reinterpret_cast<cublasHandle_t>(cb1_), d_hx1_, d_hbf1_, d_hlog1_, M, head_n1_, head_K_, s1_, nullptr);
    } else if (code_is_gguf_iq(head_code_)) {
        bool ran = false;
        if (head_sm120_v3_ && M <= 8) {
            ran = sm120::v3_launch_iq_single_f32(head_code_, d_hraw1_, d_hx1_, M, head_n1_, head_K_, d_hlog1_, s1_);
        }
        if (!ran) {
            launch_gemv_iq_f32(head_code_, d_hraw1_, d_hx1_, M, head_n1_, head_K_, d_hlog1_, s1_);
        }
    } else if (head_code_ == C_S4_K || head_code_ == C_S3_K || head_code_ == C_MXFP4) {
        for (int r0 = 0; r0 < M; r0 += 8) {
            const int mm = std::min(8, M - r0);
            launch_gemv_qsub_f32(head_code_, d_hraw1_, d_hhi1_, d_hsd1_, d_hsu1_,
                                 d_hx1_ + (size_t)r0 * head_K_, mm, head_n1_, head_K_, head_fwht_,
                                 d_hlog1_ + (size_t)r0 * head_n1_, s1_);
        }
    } else {  // C_S8_K
        for (int r0 = 0; r0 < M; r0 += 8) {
            const int mm = std::min(8, M - r0);
            const __nv_bfloat16* xr = d_hx1_ + (size_t)r0 * head_K_;
            float* yr = d_hlog1_ + (size_t)r0 * head_n1_;
            if (gemv_dm_supported(head_K_)) {
                launch_gemv_dm_f32(d_hq1_, d_hsc1_, xr, mm, head_n1_, head_K_, head_fwht_, yr, s1_);
            } else if (mm == 1 && head_use_fused_ && gemv_fused_supported(head_K_)) {
                launch_gemv_q8f_f32(d_hq1_, d_hsc1_, xr, head_n1_, head_K_, head_fwht_, yr, s1_);
            } else {
                launch_xprep(xr, mm, head_K_, head_fwht_, d_hxh1_, s1_);
                launch_gemv_q8_f32(d_hq1_, d_hsc1_, d_hxh1_, mm, head_n1_, head_K_, yr, s1_);
            }
        }
    }

    if (do_argmax) {
        for (int i = 0; i < M; ++i) {
            strata::nemochonk::nc_argmax_f32(d_hlog1_ + (size_t)i * head_n1_, head_n1_, d_hamax_id1_ + i, d_hamax_val1_ + i, s1_);
        }
        PCK_FATAL(cudaMemcpyAsync(h_hamax_id_, d_hamax_id1_, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, s1_));
        PCK_FATAL(cudaMemcpyAsync(h_hamax_val_, d_hamax_val1_, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost, s1_));
    } else if (!p2p_) {
        const size_t need = (size_t)M * (size_t)head_n1_;
        if (need > h_hlog_cap_) {
            if (h_hlog_) cudaFreeHost(h_hlog_);
            h_hlog_cap_ = (size_t)kHeadMaxM * (size_t)head_n1_;
            PCK_FATAL(cudaHostAlloc((void**)&h_hlog_, h_hlog_cap_ * sizeof(float), cudaHostAllocPortable));
        }
        PCK_FATAL(cudaMemcpyAsync(h_hlog_, d_hlog1_, need * sizeof(float), cudaMemcpyDeviceToHost, s1_));
    }
    PCK_FATAL(cudaEventRecord(ev_hout_, s1_));
    (void)cudaStreamQuery(s1_);  // Windows WDDM flush: submit peer LM-head work immediately before switching back to dev0
    PCK_FATAL(cudaSetDevice(dev0_));
#endif
}

void PeerExperts::head_finish_logits(int M, float* d_logits0_full, int full_vocab, cudaStream_t st0) {
#if defined(STRATA_USE_HIP)
    (void)M; (void)d_logits0_full; (void)full_vocab; (void)st0;
#else
    if (!head_on_ || M <= 0 || M > kHeadMaxM) return;
    // If M > 1, GPU 0 wrote M contiguous rows of width head_n0_ at d_logits0_full[0 .. M*head_n0_).
    // Expand rows [M-1 .. 1] in-place to stride full_vocab before filling upper half [head_n0_, full_vocab).
    for (int r = M - 1; r >= 1; --r) {
        PCK_FATAL(cudaMemcpyAsync(d_logits0_full + (size_t)r * full_vocab,
                                  d_logits0_full + (size_t)r * head_n0_,
                                  (size_t)head_n0_ * sizeof(float), cudaMemcpyDeviceToDevice, st0));
    }
    PCK_FATAL(cudaStreamWaitEvent(st0, ev_hout_, 0));
    const size_t hi_row_bytes = (size_t)head_n1_ * sizeof(float);
    if (p2p_) {
        for (int r = 0; r < M; ++r) {
            PCK_FATAL(cudaMemcpyPeerAsync(d_logits0_full + (size_t)r * full_vocab + head_n0_, dev0_,
                                          d_hlog1_ + (size_t)r * head_n1_, dev1_, hi_row_bytes, st0));
        }
    } else {
        for (int r = 0; r < M; ++r) {
            PCK_FATAL(cudaMemcpyAsync(d_logits0_full + (size_t)r * full_vocab + head_n0_,
                                      h_hlog_ + (size_t)r * head_n1_, hi_row_bytes, cudaMemcpyHostToDevice, st0));
        }
    }
#endif
}

void PeerExperts::head_finish_argmax(int M, int32_t* h_id1, float* h_val1) {
#if defined(STRATA_USE_HIP)
    (void)M; (void)h_id1; (void)h_val1;
#else
    if (!head_on_ || M <= 0 || M > kHeadMaxM) return;
    PCK_FATAL(cudaEventSynchronize(ev_hout_));
    for (int i = 0; i < M; ++i) {
        h_id1[i] = h_hamax_id_[i] + head_n0_;
        h_val1[i] = h_hamax_val_[i];
    }
#endif
}

}  // namespace ncx
