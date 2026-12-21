// ncx_peer.cu - two-GPU routed experts for ncx (see ncx_peer.hpp)
#include "ncx_peer.hpp"
#include "ncx_cpu_expert.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <thread>
#include <chrono>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace ncx {

namespace {

inline void ncx_cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#else
    std::this_thread::yield();
#endif
}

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

__global__ void k_combine_peer_accum(const float* __restrict__ yp, const int32_t* __restrict__ ids,
                                     const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10,
                                     float* __restrict__ z_acc, bool first_group) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        const size_t i = (size_t)t * 768 + j;
        float acc = first_group ? 0.f : z_acc[i];
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (own1[ids[p]]) acc = fmaf(yp[p * 768 + j], wts[p], acc);
        }
        z_acc[i] = acc;
    }
}

// DualGPU fast hybrid prefill (NCX_HYBRID_PEER_PSUM): the peer sums its own pairs of each row (k order) and sends [T, 768] floats back
// instead of all [T*10, 768] pair rows (10x less PCIe traffic per layer). The primary sums the rest in k order and adds the peer's sum,
// so the rounding differs from k_combine_peer in the last bits of the fp32 sum (the result is rounded to bf16 afterwards).
__global__ void k_peer_psum(const float* __restrict__ y1, const int32_t* __restrict__ ids, const float* __restrict__ wts,
                            const uint8_t* __restrict__ own1, int K10, float* __restrict__ z) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (own1[ids[p]] == 1) acc = fmaf(y1[p * 768 + j], wts[p], acc);
        }
        z[(size_t)t * 768 + j] = acc;
    }
}
__global__ void k_combine_psum(const float* __restrict__ y0, const float* __restrict__ zp, const int32_t* __restrict__ ids,
                               const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            if (own1[ids[p]] != 1) acc = fmaf(y0[p * 768 + j], wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc + zp[(size_t)t * 768 + j]);
    }
}

// ---- direct mode: mailbox in pinned host memory, flags polled inside kernels ----
struct Mailbox {
    uint32_t in_flag;  uint32_t pad0[31];   // written by the primary: call number whose inputs are ready
    uint32_t out_flag; uint32_t pad1[31];   // written by the peer: call number whose rows are ready
    int32_t ids[8 * 10];
    uint16_t lat[8 * 768];
    float y[8 * 10 * 768];
    unsigned long long dbg[64][8];  // NCX_PEER_TIME: globaltimer stamps per call (seq % 64), see the kernels below
    // hybrid plan: a host thread computes the pairs of the experts left in host RAM for the same call
    uint32_t cpu_flag; uint32_t pad2[31];   // written by the host thread: call number whose CPU rows are ready
    int32_t t_cur, slot;                    // written by the primary with the inputs: rows of this call, MoE slot
    float ycpu[8 * 10 * 768];
};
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
// primary: publish ids + latent of this call
__global__ void k_pm_send(Mailbox* mb, const uint32_t* c0, const int32_t* ids, const uint16_t* lat, int T, int slot) {
    volatile int32_t* mi = mb->ids;
    volatile uint16_t* ml = mb->lat;
    const unsigned long long t0 = gtimer();
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) mi[i] = ids[i];
    for (int i = threadIdx.x; i < T * 768; i += blockDim.x) ml[i] = lat[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile int32_t*)&mb->t_cur = T;
        *(volatile int32_t*)&mb->slot = slot;
        __threadfence_system();
        st_rel(&mb->in_flag, *c0 + 1);
        const unsigned s = (*c0 + 1) & 63;
        mb->dbg[s][0] = t0;
        mb->dbg[s][1] = gtimer();
    }
}
// peer: wait for the inputs of this call and copy them to local buffers
__global__ void k_pm_recv(Mailbox* mb, const uint32_t* c1, int32_t* ids, uint16_t* lat, int T) {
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
    const volatile uint16_t* ml = mb->lat;
    for (int i = threadIdx.x; i < T * 10; i += blockDim.x) ids[i] = mi[i];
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
                             const float* __restrict__ wts, const uint8_t* __restrict__ own1, int K10, __nv_bfloat16* __restrict__ out, int hybrid) {
    if (threadIdx.x == 0) {
        const uint32_t want = *c0 + 1;
        const unsigned long long ts = gtimer();
        while (ld_acq(&mb->out_flag) < want) {}
        if (hybrid) { while (ld_acq(&mb->cpu_flag) < want) {} }
        __threadfence_system();
        if (blockIdx.x == 0) { mb->dbg[want & 63][2] = ts; mb->dbg[want & 63][3] = gtimer(); }
    }
    __syncthreads();
    const volatile float* my = mb->y;
    const volatile float* mc = mb->ycpu;
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) {
            const size_t p = (size_t)t * K10 + k;
            const uint8_t o = own1[ids[p]];  // 0 this card, 1 the peer, 2 the host thread
            const float v = o == 1 ? my[p * 768 + j] : (o == 2 ? mc[p * 768 + j] : y0[p * 768 + j]);
            acc = fmaf(v, wts[p], acc);
        }
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}
__global__ void k_pm_inc(uint32_t* c) { *c += 1; }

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
    out.owner.assign((size_t)n_moe * n_exp, 0);
    out.cpu_bytes = 0;
    out.n_cpu = 0;
    if ((double)cap[0] + (double)cap[1] < total) {
        // hybrid: the coldest experts stay in host RAM (owner 2) until the rest fits with a 3% margin; the CPU computes their pairs
        if ((double)cap[0] + (double)cap[1] < 0.25 * total) { err = "peer plan: the two cards hold less than a quarter of the experts"; out.out_of_room = true; return false; }
        const double room = 0.985 * ((double)cap[0] + (double)cap[1]);
        std::vector<int> cold(pack.experts.size());
        std::iota(cold.begin(), cold.end(), 0);
        std::vector<uint32_t> use;
        if (const char* hp = std::getenv("NCX_PEER_HEAT")) {
            if (FILE* f = std::fopen(hp, "rb")) {
                use.resize(pack.experts.size());
                if (std::fread(use.data(), 4, use.size(), f) != use.size()) use.clear();
                std::fclose(f);
            }
        }
        uint64_t use_sum = 0;
        for (uint32_t u : use) use_sum += u;
        if (use_sum < 200000) use.clear();  // too few counts to trust: the pack's prior decides
        std::fprintf(stderr, "[ncx] peer hybrid: coldness from %s\n", use.empty() ? "the pack's prior" : "the real use counts (NCX_PEER_HEAT)");
        std::sort(cold.begin(), cold.end(), [&](int x, int y) {
            if (!use.empty() && use[(size_t)x] != use[(size_t)y]) return use[(size_t)x] < use[(size_t)y];
            if (pack.experts[(size_t)x].p_hit != pack.experts[(size_t)y].p_hit) return pack.experts[(size_t)x].p_hit < pack.experts[(size_t)y].p_hit;
            return x < y;
        });
        for (int g : cold) {
            if (total <= room) break;
            out.owner[(size_t)g] = 2;
            total -= (double)pack.experts[(size_t)g].bytes;
            out.cpu_bytes += pack.experts[(size_t)g].bytes;
            ++out.n_cpu;
        }
    }
    const double w[2] = {s0, 1.0 - s0};
    double used[2] = {0, 0}, heat_sum[2] = {0, 0}, share_acc = 0, worst = 0;
    std::vector<int> order((size_t)n_exp);
    for (int m = 0; m < n_moe; ++m) {
        const Expert* ex = &pack.experts[(size_t)m * (size_t)n_exp];
        double B = 0, H = 0;
        std::vector<double> heat((size_t)n_exp);
        const uint8_t* own_l = &out.owner[(size_t)m * (size_t)n_exp];
        for (int e = 0; e < n_exp; ++e) {
            if (own_l[e] == 2) continue;
            B += ex[e].bytes; heat[(size_t)e] = ex[e].p_hit > 0.f ? (double)ex[e].p_hit : 0.0; H += heat[(size_t)e];
        }
        if (H <= 0.0) { H = 0.0; for (int e = 0; e < n_exp; ++e) if (own_l[e] != 2) { heat[(size_t)e] = 1.0; H += 1.0; } if (H <= 0.0) H = 1.0; }
        const double quota[2] = {(double)cap[0] * B / total, (double)cap[1] * B / total};
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (heat[(size_t)a] != heat[(size_t)b]) return heat[(size_t)a] > heat[(size_t)b];
            if (ex[a].bytes != ex[b].bytes) return ex[a].bytes > ex[b].bytes;
            return a < b;
        });
        double lh[2] = {0, 0}, lb[2] = {0, 0};
        for (int e : order) {
            if (own_l[e] == 2) continue;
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
PeerExperts::~PeerExperts() {
    if (cpu_thread_.joinable()) { cpu_stop_ = true; cpu_thread_.join(); }
    cpu_stop_ = true;
    if (pc_thread_.joinable()) pc_thread_.join();
    save_use();
    delete static_cast<NcxCpuExpertPool*>(cpool_);
    cpool_ = nullptr;
    if (inited_) {
        cudaSetDevice(dev0_);
        for (int i = 0; i < kPcStage; ++i) {
            if (pc_stage_ev_[i]) { cudaEventDestroy(pc_stage_ev_[i]); pc_stage_ev_[i] = nullptr; }
        }
        if (ev_sids_) { cudaEventDestroy(ev_sids_); ev_sids_ = nullptr; }
        if (ev_scp_) { cudaEventDestroy(ev_scp_); ev_scp_ = nullptr; }
        if (ev_sfree_) { cudaEventDestroy(ev_sfree_); ev_sfree_ = nullptr; }
        if (s0s_) { cudaStreamDestroy(s0s_); s0s_ = nullptr; }
        if (d_pc_) { cudaFree(d_pc_); d_pc_ = nullptr; }
        if (h_pcs_) { cudaFreeHost(h_pcs_); h_pcs_ = nullptr; }
        if (h_pcsmall_) { cudaFreeHost(h_pcsmall_); h_pcsmall_ = nullptr; }
        if (d_own2_) { cudaFree(d_own2_); d_own2_ = nullptr; }
        if (d_ycpu_) { cudaFree(d_ycpu_); d_ycpu_ = nullptr; }
        if (d_cpidx_) { cudaFree(d_cpidx_); d_cpidx_ = nullptr; }
        if (h_ids_) { cudaFreeHost(h_ids_); h_ids_ = nullptr; }
        if (h_lat_) { cudaFreeHost(h_lat_); h_lat_ = nullptr; }
        if (h_ycpu_) { cudaFreeHost(h_ycpu_); h_ycpu_ = nullptr; }
        if (h_cpidx_) { cudaFreeHost(h_cpidx_); h_cpidx_ = nullptr; }
        if (d_stage_) { cudaFree(d_stage_); d_stage_ = nullptr; }
        if (h_stage_) { cudaFreeHost(h_stage_); h_stage_ = nullptr; }
        if (d_tabh_) { cudaFree(d_tabh_); d_tabh_ = nullptr; }
        if (h_ram_) { cudaFreeHost(h_ram_); h_ram_ = nullptr; }
        if (h_tabr_) { cudaFreeHost(h_tabr_); h_tabr_ = nullptr; }
        cudaSetDevice(dev1_);
        if (d_own1p_) { cudaFree(d_own1p_); d_own1p_ = nullptr; }
        if (d_wts1_) { cudaFree(d_wts1_); d_wts1_ = nullptr; }
        if (d_z1_) { cudaFree(d_z1_); d_z1_ = nullptr; }
        cudaSetDevice(dev0_);
    } else {
        if (d_stage_) cudaFree(d_stage_);
        if (h_stage_) cudaFreeHost(h_stage_);
        if (d_tabh_) cudaFree(d_tabh_);
        if (h_ram_) cudaFreeHost(h_ram_);
        if (h_tabr_) cudaFreeHost(h_tabr_);
    }
    if (!inited_) return;
    if (timing_) {  // NCX_PEER_TIME=1 (needs NCX_NO_GRAPH=1): send -> combine time of each layer of the last step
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
    cudaSetDevice(dev1_);
    cudaStreamSynchronize(s1_);
    for (int t = 0; t <= kDirectMaxT; ++t) {
        if (gexec1_[t]) { cudaGraphExecDestroy((cudaGraphExec_t)gexec1_[t]); gexec1_[t] = nullptr; }
    }
    if (d_c1_) { cudaFree(d_c1_); d_c1_ = nullptr; }
    cudaFree(d_sec1_); cudaFree(d_tab1_); cudaFree(d_e8p1_); cudaFree(d_ids1_); cudaFree(d_lat1_);
    cudaFree(xs1_.zp); cudaFree(xs1_.zh); cudaFree(xs1_.h); cudaFree(xs1_.a); cudaFree(xs1_.y);
    cudaFree(xs1_.aq); cudaFree(xs1_.as);
    cudaEventDestroy(ev_out_);
    cudaStreamDestroy(s1_);
    cudaSetDevice(dev0_);
    if (d_c0_) { cudaFree(d_c0_); d_c0_ = nullptr; }
    if (mb_) { cudaFreeHost(mb_); mb_ = nullptr; }
    cudaFree(d_sec0_); cudaFree(d_tab0_); cudaFree(d_own1_); cudaFree(d_yp0_);
    if (h_disp_) cudaFreeHost(h_disp_);
    if (h_ret_) cudaFreeHost(h_ret_);
    cudaEventDestroy(ev_in_); cudaEventDestroy(ev_yp_); cudaEventDestroy(ev_merge_);
    cudaStreamDestroy(s0c_);
}

bool PeerExperts::init(const Pack& pack, int dev0, int dev1, int tmax, bool force_staged, std::string& err, bool pool) {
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
    if (p2p_) {
        PCK(cudaSetDevice(dev0));
        cudaError_t e = cudaDeviceEnablePeerAccess(dev1, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p_ = false;
        PCK(cudaSetDevice(dev1));
        e = cudaDeviceEnablePeerAccess(dev0, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) p2p_ = false;
        cudaGetLastError();
    }
    sz_ids_ = (size_t)tmax * 10 * 4;
    sz_lat_ = (size_t)tmax * 768 * 2;
    sz_y_ = (size_t)tmax * 10 * 768 * 4;
    // ---- peer card ----
    PCK(cudaSetDevice(dev1));
    PCK(cudaFree(0));
    PCK(cudaStreamCreateWithFlags(&s1_, cudaStreamNonBlocking));
    PCK(cudaEventCreateWithFlags(&ev_out_, cudaEventDisableTiming));
    PCK(cudaMalloc(&d_e8p1_, 2048));
    PCK(cudaMemcpy(d_e8p1_, pack.e8p, 2048, cudaMemcpyHostToDevice));
    PCK(cudaMalloc(&d_ids1_, sz_ids_));
    PCK(cudaMalloc(&d_lat1_, sz_lat_));
    PCK(cudaMalloc(&xs1_.zp, (size_t)tmax * 768 * 4));
    PCK(cudaMalloc(&xs1_.zh, (size_t)tmax * 768 * 4));
    PCK(cudaMalloc(&xs1_.h, (size_t)tmax * 10 * 4096 * 4));
    PCK(cudaMalloc(&xs1_.a, (size_t)tmax * 10 * 4096 * 4));
    PCK(cudaMalloc(&xs1_.y, sz_y_));
    (void)pool;
    PCK(cudaMalloc(&xs1_.aq, (size_t)tmax * 10 * 8192));
    PCK(cudaMalloc(&xs1_.as, (size_t)tmax * 10 * 32 * 4));
    // ---- primary ----
    PCK(cudaSetDevice(dev0));
    PCK(cudaStreamCreateWithFlags(&s0c_, cudaStreamNonBlocking));
    PCK(cudaEventCreateWithFlags(&ev_in_, cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_yp_, cudaEventDisableTiming));
    PCK(cudaEventCreateWithFlags(&ev_merge_, cudaEventDisableTiming));
    PCK(cudaMalloc(&d_yp0_, sz_y_));
    if (!p2p_) {
        PCK(cudaHostAlloc((void**)&h_disp_, sz_ids_ + sz_lat_ + sz_ids_, cudaHostAllocPortable));  // + the routing weights (fast prefill partial sums)
        PCK(cudaHostAlloc((void**)&h_ret_, sz_y_, cudaHostAllocPortable));
    }
    // direct-mode mailbox (pinned, mapped, visible to both cards) and the per-card call counters
    direct_ = !pool;  // pool classification synchronizes the host, so never poll a mailbox
    if (const char* v = std::getenv("NCX_PEER_DIRECT")) if (!std::atoi(v)) direct_ = false;
    if (tmax < kDirectMaxT) direct_ = false;
    timing_ = std::getenv("NCX_PEER_TIME") != nullptr;
    if (direct_) {
        PCK(cudaHostAlloc(&mb_, sizeof(Mailbox), cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(mb_, 0, sizeof(Mailbox));
        PCK(cudaMalloc(&d_c0_, 4));
        PCK(cudaMemset(d_c0_, 0, 4));
        PCK(cudaSetDevice(dev1));
        PCK(cudaMalloc(&d_c1_, 4));
        PCK(cudaMemset(d_c1_, 0, 4));
        PCK(cudaSetDevice(dev0));
    }
    inited_ = true;
    return true;
}

// ---- promotion cache (hybrid plan) ----
void PeerExperts::pc_init(const Pack& pack, const PeerPlan& plan) {
    const char* sv = std::getenv("NCX_PEER_PROMOTE_MIB");
    size_t mib = sv ? (size_t)std::max(0, std::atoi(sv)) : 128;
    if (!mib || !direct_ || !mb_) return;
    const size_t total = pack.experts.size();
    size_t mxb = 0;
    for (size_t g = 0; g < total; ++g) if (plan.owner[g] == 2) mxb = std::max<size_t>(mxb, pack.experts[g].bytes);
    if (!mxb) return;
    pc_slot_bytes_ = (mxb + 255u) & ~(size_t)255u;
    size_t fb = 0, tb = 0;
    cudaSetDevice(dev0_);
    cudaMemGetInfo(&fb, &tb);
    const size_t keep = pc_reserve_ + ((size_t)128 << 20);  // what is loaded after the experts, and some free room
    int ded = 0;
    if (fb >= keep + 8 * pc_slot_bytes_) {
        const size_t bytes = std::min(mib << 20, fb - keep);
        ded = (int)(bytes / pc_slot_bytes_);
        if (cudaMalloc(&d_pc_, (size_t)ded * pc_slot_bytes_) != cudaSuccess) { (void)cudaGetLastError(); d_pc_ = nullptr; ded = 0; }
    }
    if (cudaHostAlloc((void**)&h_pcs_, (size_t)kPcStage * pc_slot_bytes_, cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**)&h_pcsmall_, (size_t)kPcDesc * sizeof(ExpDesc) + 4096, cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        std::fprintf(stderr, "[ncx] peer hybrid: promotion cache allocation failed, off\n");
        return;
    }
    struct S { uint8_t* b; int32_t mr; };
    std::vector<S> sl;
    for (int i = 0; i < ded; ++i) sl.push_back({d_pc_ + (size_t)i * pc_slot_bytes_, INT32_MAX});
    size_t kvb = 0;
    if (!(std::getenv("NCX_PEER_PROMOTE_KV") && !std::atoi(std::getenv("NCX_PEER_PROMOTE_KV"))))
        for (const PcRegion& r : pc_regions_) {
            for (size_t off = r.bytes; off >= pc_slot_bytes_; off -= pc_slot_bytes_) {
                const size_t lo = off - pc_slot_bytes_;
                sl.push_back({r.base + lo, (int32_t)(lo / r.row_bytes)});
                kvb += pc_slot_bytes_;
            }
        }
    if (sl.empty()) { std::fprintf(stderr, "[ncx] peer hybrid: no room for the promotion cache\n"); return; }
    std::stable_sort(sl.begin(), sl.end(), [](const S& a, const S& b) { return a.mr > b.mr; });
    if (sl.size() > plan.n_cpu) sl.resize(plan.n_cpu);  // never more slots than RAM experts
    pc_slots_ = (int)sl.size();
    pc_base_.resize(sl.size());
    pc_minrow_.resize(sl.size());
    for (size_t i = 0; i < sl.size(); ++i) { pc_base_[i] = sl[i].b; pc_minrow_[i] = sl[i].mr; }
    for (int i = 0; i < kPcStage; ++i) {
        pc_stage_state_[i] = 0;
        if (cudaEventCreateWithFlags(&pc_stage_ev_[i], cudaEventDisableTiming) != cudaSuccess) { (void)cudaGetLastError(); pc_stage_ev_[i] = nullptr; }
    }
    pc_slot_g_.assign(sl.size(), -1);
    pc_g_slot_.assign(total, -1);
    pc_last_.assign(sl.size(), 0);
    if (const char* v = std::getenv("NCX_PEER_PROMOTE_LFU")) pc_lfu_ = std::atoi(v) != 0;
    if (const char* v = std::getenv("NCX_PEER_PROMOTE_ADMIT")) pc_admit_ = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("NCX_PEER_PROMOTE_MARGIN")) pc_margin_ = std::max(0, std::atoi(v));
    if (const char* v = std::getenv("NCX_PEER_PROMOTE_HALF")) pc_half_ = std::max(64, std::atoi(v));
    if (pc_lfu_) pc_freq_.assign(total, 0);
    if (const char* v = std::getenv("NCX_PEER_PROMOTE_AGE")) pc_min_age_ = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("NCX_PEER_PROMOTE_PER_TOKEN")) pc_per_token_ = std::max(1, std::min(kPcStage, std::atoi(v)));
    pc_on_ = true;
    pc_thread_ = std::thread([this]() { pc_loop(); });
    std::fprintf(stderr, "[ncx] peer hybrid: promotion cache on GPU0: %d slots of %.2f MiB (%d dedicated, the rest in the unused part of the context memory; lowest slot starts at row %d)\n",
                 pc_slots_, pc_slot_bytes_ / 1048576.0, ded, pc_minrow_.empty() ? 0 : pc_minrow_.back());
    if (pc_lfu_) std::fprintf(stderr, "[ncx] peer hybrid: promotion cache keeps the most used experts (LFU: admit after %d uses, replace at %d more uses, halved every %d steps)\n", pc_admit_, pc_margin_, pc_half_);
}

// helper thread: copies requested slabs from the mapped pack into pinned staging
void PeerExperts::pc_loop() {
    while (!cpu_stop_) {
        int32_t g = -1;
        {
            std::lock_guard<std::mutex> lk(pc_mu_);
            if (!pc_req_.empty()) g = pc_req_.front();
        }
        int si = -1;
        if (g >= 0) for (int i = 0; i < kPcStage; ++i) if (pc_stage_state_[i].load() == 0) { si = i; break; }
        if (g < 0 || si < 0) { std::this_thread::sleep_for(std::chrono::microseconds(300)); continue; }
        {
            std::lock_guard<std::mutex> lk(pc_mu_);
            pc_req_.pop_front();
        }
        pc_stage_state_[si] = 1;
        const Expert& x = pack_->experts[(size_t)g];
        std::memcpy(h_pcs_ + (size_t)si * pc_slot_bytes_, ram_src((size_t)g), x.bytes);
        pc_stage_g_[si] = g;
        pc_stage_state_[si] = 2;
    }
}

// a slot for a new expert g: a free one the context will not reach soon, else (LRU) the least recently used one or (LFU) the least used one
// whose expert g outnumbers by pc_margin_ uses; slots used in the last pc_min_age_ ticks are kept; -1 = none
int PeerExperts::pc_pick_slot(uint32_t tick, int32_t g) {
    const int64_t lim = (int64_t)pc_frontier_ + pc_guard_rows_;
    int lru = -1;
    uint32_t oldest = tick;
    const bool lfu = pc_lfu_ && g >= 0;
    uint32_t low = UINT32_MAX;
    for (int s = 0; s < pc_slots_; ++s) {
        if ((int64_t)pc_minrow_[(size_t)s] < lim) break;  // sorted: the rest is lower still
        if (pc_slot_g_[(size_t)s] < 0) return s;
        if (lfu) {
            if (tick - pc_last_[(size_t)s] < (uint32_t)pc_min_age_) continue;
            const uint32_t f = pc_freq_[(size_t)pc_slot_g_[(size_t)s]];
            if (f < low || (f == low && pc_last_[(size_t)s] < oldest)) { low = f; oldest = pc_last_[(size_t)s]; lru = s; }
        } else if (pc_last_[(size_t)s] < oldest) { oldest = pc_last_[(size_t)s]; lru = s; }
    }
    if (lfu) {
        if (lru >= 0 && (uint32_t)pc_freq_[(size_t)g] >= low + (uint32_t)pc_margin_) return lru;
        return -1;
    }
    if (lru >= 0 && tick - oldest >= (uint32_t)pc_min_age_) return lru;
    return -1;
}

void PeerExperts::pc_demote(int slot, cudaStream_t st0) {
    const int32_t old = pc_slot_g_[(size_t)slot];
    if (old < 0) return;
    ExpDesc* hd = (ExpDesc*)h_pcsmall_;
    uint8_t* ho = h_pcsmall_ + (size_t)kPcDesc * sizeof(ExpDesc);
    if (pc_nd_ >= kPcDesc) { PCK_FATAL(cudaStreamSynchronize(st0)); pc_nd_ = 0; pc_async_dirty_ = false; }
    hd[pc_nd_] = ExpDesc{nullptr, 0, 0, 0, 0};
    PCK_FATAL(cudaMemcpyAsync(d_tab0_ + old, hd + pc_nd_, sizeof(ExpDesc), cudaMemcpyHostToDevice, st0));
    ++pc_nd_;
    PCK_FATAL(cudaMemcpyAsync(d_own2_ + old, ho + 1, 1, cudaMemcpyHostToDevice, st0));
    h_owner_[(size_t)old] = 2;
    pc_g_slot_[(size_t)old] = -1;
    pc_slot_g_[(size_t)slot] = -1;
}

// h_src: pinned copy of the slab; the uploads run on st0 in order, before the kernels queued after this call
void PeerExperts::pc_install(int slot, int32_t g, const uint8_t* h_src, cudaStream_t st0) {
    pc_demote(slot, st0);
    ExpDesc* hd = (ExpDesc*)h_pcsmall_;
    uint8_t* ho = h_pcsmall_ + (size_t)kPcDesc * sizeof(ExpDesc);
    const Expert& x = pack_->experts[(size_t)g];
    uint8_t* dst = pc_base_[(size_t)slot];
    PCK_FATAL(cudaMemcpyAsync(dst, h_src, x.bytes, cudaMemcpyHostToDevice, st0));
    uint16_t fl = x.flags;
    if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
    if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
    if (pc_nd_ >= kPcDesc) { PCK_FATAL(cudaStreamSynchronize(st0)); pc_nd_ = 0; pc_async_dirty_ = false; }
    hd[pc_nd_] = ExpDesc{dst, x.w2off, x.c1, x.c2, fl};
    PCK_FATAL(cudaMemcpyAsync(d_tab0_ + g, hd + pc_nd_, sizeof(ExpDesc), cudaMemcpyHostToDevice, st0));
    ++pc_nd_;
    PCK_FATAL(cudaMemcpyAsync(d_own2_ + g, ho, 1, cudaMemcpyHostToDevice, st0));
    h_owner_[(size_t)g] = 0;
    pc_slot_g_[(size_t)slot] = g;
    pc_g_slot_[(size_t)g] = slot;
    pc_last_[(size_t)slot] = pc_tick_.load();
}

// engine thread, at the start of a forward that writes context rows up to `upto` (the stream has run the previous forward's table updates)
void PeerExperts::pc_apply(cudaStream_t st0, int upto, int T) {
    if (!pc_on_ || !st0) return;
    const uint32_t tick = ++pc_tick_;
    if (pc_lfu_ && tick % (uint32_t)pc_half_ == 0) for (uint16_t& f : pc_freq_) f = (uint16_t)(f >> 1);
    // fast prefill queues table updates without waiting for them: the ring of pinned descriptors is reused only after a sync
    // (a decode step syncs once here, a prefill chunk keeps writing after the pending entries; pc_install / pc_demote sync at the wrap)
    if (pc_direct_pending_ || (pc_async_dirty_ && T <= kDirectMaxT)) {
        PCK_FATAL(cudaStreamSynchronize(st0));
        pc_async_dirty_ = false;
        pc_direct_pending_ = false;
    }
    if (!pc_async_dirty_) pc_nd_ = 0;
    uint8_t* ho = h_pcsmall_ + (size_t)kPcDesc * sizeof(ExpDesc);
    ho[0] = 0; ho[1] = 2;
    pc_frontier_ = upto;
    const int64_t lim = (int64_t)upto + pc_guard_rows_;
    for (int s = pc_slots_ - 1; s >= 0; --s) {  // give back the slots the context is about to write into
        if ((int64_t)pc_minrow_[(size_t)s] >= lim) break;
        if (pc_slot_g_[(size_t)s] >= 0) { pc_demote(s, st0); ++pc_evicted_; }
    }
    for (int i = 0; i < kPcStage; ++i) {
        if (pc_stage_state_[i].load() == 3) {
            if (pc_stage_ev_[i]) {
                if (cudaEventQuery(pc_stage_ev_[i]) == cudaSuccess) pc_stage_state_[i] = 0;
            } else {
                PCK_FATAL(cudaStreamSynchronize(st0));
                pc_stage_state_[i] = 0;
            }
        }
    }
    int done = 0;
    for (int i = 0; i < kPcStage && done < pc_per_token_; ++i) {
        if (pc_stage_state_[i].load() != 2) continue;
        const int32_t g = pc_stage_g_[i];
        if (pc_g_slot_[(size_t)g] >= 0 || h_owner_[(size_t)g] != 2) { pc_stage_state_[i] = 0; continue; }  // a prefill chunk installed it meanwhile
        const int slot = pc_pick_slot(tick, g);
        if (slot < 0) {  // every slot is in recent use (LFU: or holds an expert used as often): this expert stays on the CPU
            pc_g_slot_[(size_t)g] = -1;
            pc_stage_state_[i] = 0;
            ++pc_dropped_;
            continue;
        }
        pc_install(slot, g, h_pcs_ + (size_t)i * pc_slot_bytes_, st0);
        if (pc_stage_ev_[i]) {
            PCK_FATAL(cudaEventRecord(pc_stage_ev_[i], st0));
            pc_stage_state_[i] = 3;
        } else {
            PCK_FATAL(cudaStreamSynchronize(st0));
            pc_stage_state_[i] = 0;
        }
        ++pc_promoted_;
        ++done;
    }
}

void PeerExperts::begin_token(int T, float clamp, cudaStream_t st0, int upto) {
    if (has_cpu_) pc_apply(st0, upto, T);
    if (!use_direct(T)) return;
    pc_direct_pending_ = true;
    PCK_FATAL(cudaSetDevice(dev1_));
    Mailbox* mb1 = nullptr;
    PCK_FATAL(cudaHostGetDevicePointer((void**)&mb1, mb_, 0));
    cudaGraphExec_t ge = (cudaGraphExec_t)gexec1_[T];
    if (!ge) {
        cudaGraph_t gr = nullptr;
        PCK_FATAL(cudaStreamBeginCapture(s1_, cudaStreamCaptureModeThreadLocal));
        for (int slot = 0; slot < n_moe_; ++slot) {
            k_pm_recv<<<1, 256, 0, s1_>>>(mb1, d_c1_, d_ids1_, (uint16_t*)d_lat1_, T);
            launch_expert_prep(d_lat1_, T, xs1_, s1_);
            { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
              set_expert_rows(T);
              launch_expert_pairs(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, nullptr, T * 10, 10, clamp, d_e8p1_, xs1_, s1_);
              g_probe = pr_; }
            k_pm_store<<<1, 256, 0, s1_>>>(mb1, d_c1_, d_tab1_ + (size_t)slot * n_exp_, d_ids1_, xs1_.y, T);
        }
        PCK_FATAL(cudaStreamEndCapture(s1_, &gr));
        PCK_FATAL(cudaGraphInstantiate(&ge, gr, 0));
        PCK_FATAL(cudaGraphDestroy(gr));
        gexec1_[T] = (void*)ge;
    }
    PCK_FATAL(cudaGraphLaunch(ge, s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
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
        if (r < first_rank || r > 1) continue;  // r > 1: in host RAM (hybrid plan), no slab or descriptor on either card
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
                    if (!pack.pread_all(hb[b.r] + ((uint64_t)loff[g] - b.lo), pack.experts[g].off, pack.experts[g].bytes)) { failed = true; break; }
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
        if (r < first_rank || r > 1) continue;  // r > 1: in host RAM (hybrid plan), no slab or descriptor on either card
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
    {
        std::vector<uint8_t> own1(total);
        for (size_t g = 0; g < total; ++g) own1[g] = plan.owner[g] == 1 ? 1 : 0;  // a CPU pair lands in this card's rows
        PCK(cudaMemcpy(d_own1_, own1.data(), total, cudaMemcpyHostToDevice));
    }
    if (plan.n_cpu > 0) {
        has_cpu_ = true;
        pack_ = &pack;
        h_owner_ = plan.owner;
        int thr = (int)std::thread::hardware_concurrency() / 2;
        if (const char* v = std::getenv("NCX_PEER_CPU_THREADS")) thr = std::atoi(v);
        thr = std::max(2, std::min(thr, 32));
        cpool_ = new NcxCpuExpertPool(thr, pack.e8p);
        const size_t np = (size_t)tmax_ * 10;
        PCK(cudaHostAlloc((void**)&h_ids_, np * 4, cudaHostAllocPortable));
        PCK(cudaHostAlloc((void**)&h_lat_, (size_t)tmax_ * 768 * 2, cudaHostAllocPortable));
        PCK(cudaHostAlloc((void**)&h_ycpu_, np * 768 * 4, cudaHostAllocPortable));
        PCK(cudaHostAlloc((void**)&h_cpidx_, np * 4, cudaHostAllocPortable));
        PCK(cudaMalloc(&d_ycpu_, np * 768 * 4));
        PCK(cudaMalloc(&d_cpidx_, np * 4));
        h_zf_.assign((size_t)tmax_ * 768, 0.f);
        h_use_.assign(total, 0u);
        if (const char* hp = std::getenv("NCX_PEER_HEAT")) {  // keep counting on top of the saved counts
            if (FILE* f = std::fopen(hp, "rb")) {
                std::vector<uint32_t> old(total);
                if (std::fread(old.data(), 4, total, f) == total) h_use_ = old;
                std::fclose(f);
            }
        }
        {   // prefill staging (NCX_PEER_STAGE_MIB, default 192; 0 = the CPU computes prefill pairs too)
            const char* sv = std::getenv("NCX_PEER_STAGE_MIB");
            const size_t mib = sv ? (size_t)std::max(0, std::atoi(sv)) : 192;
            if (const char* mt = std::getenv("NCX_PEER_STAGE_MIN_T")) stage_min_t_ = std::max(2, std::atoi(mt));
            if (mib > 0) {
                PCK(cudaSetDevice(dev0_));
                size_t fb0 = 0, tb0 = 0;
                cudaMemGetInfo(&fb0, &tb0);
                size_t want_cap = mib << 20;
                if (fb0 <= pc_reserve_ + (16ull << 20)) {
                    want_cap = 0;
                    std::fprintf(stderr, "[ncx] peer hybrid: free VRAM %.0f MiB within reserve %.0f MiB, skipping prefill staging buffer\n",
                                 fb0 / 1048576.0, pc_reserve_ / 1048576.0);
                } else {
                    want_cap = std::min(want_cap, fb0 - pc_reserve_);
                }
                stage_cap_ = want_cap;
                if (stage_cap_ == 0) {
                    // leave stage_cap_ = 0 so CPU computes prefill pairs
                } else if (cudaMalloc(&d_stage_, stage_cap_) != cudaSuccess || cudaHostAlloc((void**)&h_stage_, stage_cap_, cudaHostAllocPortable) != cudaSuccess ||
                    cudaMalloc(&d_tabh_, (size_t)n_exp_ * sizeof(ExpDesc)) != cudaSuccess) {
                    (void)cudaGetLastError();
                    if (d_stage_) cudaFree(d_stage_);
                    if (h_stage_) cudaFreeHost(h_stage_);
                    d_stage_ = nullptr; h_stage_ = nullptr; stage_cap_ = 0;
                    std::fprintf(stderr, "[ncx] peer hybrid: no room for the prefill staging buffer, the CPU computes prefill pairs\n");
                } else {
                    h_tabh_.assign((size_t)n_exp_, ExpDesc{nullptr, 0, 0, 0, 0});
                    std::fprintf(stderr, "[ncx] peer hybrid: prefill chunks of >= %d rows copy their RAM experts to GPU0 (%zu MiB staging)\n", stage_min_t_, mib);
                }
            }
        }
        PCK(cudaMalloc(&d_own2_, total));
        PCK(cudaMemcpy(d_own2_, plan.owner.data(), total, cudaMemcpyHostToDevice));
        fp_init(pack, plan);  // DualGPU fast hybrid prefill: pinned copy of the RAM experts, copy stream, peer partial sums
        if (!h_ram_) {   // read the host-RAM slabs once so that they are in the file cache before the first token (the pinned copy above read them already)
            std::atomic<size_t> nx{0};
            std::vector<std::thread> wt;
            for (int t = 0; t < 4; ++t)
                wt.emplace_back([&]() {
                    volatile uint64_t sink = 0;
                    for (;;) {
                        const size_t g = nx.fetch_add(1);
                        if (g >= total) break;
                        if (plan.owner[g] != 2) continue;
                        const uint8_t* q = pack.map + pack.experts[g].off;
                        uint64_t acc = 0;
                        for (uint64_t i = 0; i < pack.experts[g].bytes; i += 4096) acc += q[i];
                        sink += acc;
                    }
                });
            for (auto& x : wt) x.join();
        }
        if (direct_ && mb_) {
            cpu_stop_ = false;
            cpu_thread_ = std::thread([this]() { cpu_loop(); });
            pc_init(pack, plan);
        }
        std::fprintf(stderr, "[ncx] peer hybrid: %zu coldest experts (%.2f GiB) stay in host RAM, computed by %d CPU threads (%s)\n", (size_t)plan.n_cpu,
                     plan.cpu_bytes / 1073741824.0, thr, ((NcxCpuExpertPool*)cpool_)->isa());
    }
    PCK(cudaSetDevice(dev1_));
    PCK(cudaMalloc(&d_tab1_, total * sizeof(ExpDesc)));
    PCK(cudaMemcpy(d_tab1_, tab[1].data(), total * sizeof(ExpDesc), cudaMemcpyHostToDevice));
    PCK(cudaSetDevice(dev0_));
    return true;
}

void PeerExperts::dispatch(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, cudaStream_t st0,
                           const float* d_wts0) {
    if (T > tmax_) {
        std::fprintf(stderr, "[ncx-peer] FATAL: dispatch T=%d > tmax=%d\n", T, tmax_);
        std::exit(7);
    }
    const size_t nid = (size_t)T * 10 * 4, nlat = (size_t)T * 768 * 2;
    // fast hybrid prefill: the peer sends back the sum of its pairs per row instead of the rows of all pairs (finish() reads psum_now_)
    psum_now_ = psum_on_ && fp_on_ && d_wts0 && !use_direct(T) && T >= stage_min_t_ && T <= tmax_;
    const size_t ny = psum_now_ ? (size_t)T * 768 * 4 : (size_t)T * 10 * 768 * 4;
    if (use_direct(T)) {
        Mailbox* mb0 = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, mb_, 0));
        k_pm_send<<<1, 256, 0, st0>>>(mb0, d_c0_, d_ids0, (const uint16_t*)d_lat0, T, slot);
        if (timing_) { if (!tev_[0][slot]) { cudaEventCreate(&tev_[0][slot]); cudaEventCreate(&tev_[1][slot]); } cudaEventRecord(tev_[0][slot], st0); }
        return;
    }
    // dev0: hand the inputs over
    if (!p2p_) {
        PCK_FATAL(cudaMemcpyAsync(h_disp_, d_ids0, nid, cudaMemcpyDeviceToHost, st0));
        PCK_FATAL(cudaMemcpyAsync(h_disp_ + sz_ids_, d_lat0, nlat, cudaMemcpyDeviceToHost, st0));
        if (psum_now_) PCK_FATAL(cudaMemcpyAsync(h_disp_ + sz_ids_ + sz_lat_, d_wts0, nid, cudaMemcpyDeviceToHost, st0));
    }
    PCK_FATAL(cudaEventRecord(ev_in_, st0));
    // dev1: wait, receive, compute the pairs it owns, send the rows back
    PCK_FATAL(cudaSetDevice(dev1_));
    PCK_FATAL(cudaStreamWaitEvent(s1_, ev_in_, 0));
    if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_merge_, 0));  // the landing buffers of the previous layer are consumed
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_ids1_, dev1_, d_ids0, dev0_, nid, s1_));
        PCK_FATAL(cudaMemcpyPeerAsync(d_lat1_, dev1_, d_lat0, dev0_, nlat, s1_));
        if (psum_now_) PCK_FATAL(cudaMemcpyPeerAsync(d_wts1_, dev1_, d_wts0, dev0_, nid, s1_));
    } else {
        PCK_FATAL(cudaMemcpyAsync(d_ids1_, h_disp_, nid, cudaMemcpyHostToDevice, s1_));
        PCK_FATAL(cudaMemcpyAsync(d_lat1_, h_disp_ + sz_ids_, nlat, cudaMemcpyHostToDevice, s1_));
        if (psum_now_) PCK_FATAL(cudaMemcpyAsync(d_wts1_, h_disp_ + sz_ids_ + sz_lat_, nid, cudaMemcpyHostToDevice, s1_));
    }
    launch_expert_prep(d_lat1_, T, xs1_, s1_);
    if (timing_) { if (!tev1_[0][slot]) { cudaEventCreate(&tev1_[0][slot]); cudaEventCreate(&tev1_[1][slot]); } cudaEventRecord(tev1_[0][slot], s1_); }
    { auto pr_ = g_probe; g_probe = nullptr;  // the engine probe records events on the primary stream
      set_expert_rows(T);
      launch_expert_pairs(d_tab1_ + (size_t)slot * n_exp_, d_ids1_, nullptr, T * 10, 10, clamp, d_e8p1_, xs1_, s1_);
      g_probe = pr_; }
    if (timing_) cudaEventRecord(tev1_[1][slot], s1_);
    if (psum_now_) k_peer_psum<<<T, 256, 0, s1_>>>(xs1_.y, d_ids1_, d_wts1_, d_own1p_ + (size_t)slot * n_exp_, 10, d_z1_);
    const float* ysrc = psum_now_ ? d_z1_ : xs1_.y;
    if (p2p_) {
        PCK_FATAL(cudaMemcpyPeerAsync(d_yp0_, dev0_, ysrc, dev1_, ny, s1_));
    } else {
        if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s1_, ev_yp_, 0));  // h_ret_ of the previous layer has been uploaded
        PCK_FATAL(cudaMemcpyAsync(h_ret_, ysrc, ny, cudaMemcpyDeviceToHost, s1_));
    }
    PCK_FATAL(cudaEventRecord(ev_out_, s1_));
    PCK_FATAL(cudaSetDevice(dev0_));
    if (!p2p_) {  // dev0 copy stream: upload the rows as soon as the peer has sent them
        if (merge_recorded_) PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_merge_, 0));
        PCK_FATAL(cudaStreamWaitEvent(s0c_, ev_out_, 0));
        PCK_FATAL(cudaMemcpyAsync(d_yp0_, h_ret_, ny, cudaMemcpyHostToDevice, s0c_));
        PCK_FATAL(cudaEventRecord(ev_yp_, s0c_));
    }
}

void PeerExperts::run_local(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, float clamp, const uint8_t* d_e8p0,
                            ExpertScratch& xs0, cudaStream_t st0) {
    launch_expert_prep(d_lat0, T, xs0, st0);
    set_expert_rows(T);
    launch_expert_pairs(d_tab0_ + (size_t)slot * n_exp_, d_ids0, nullptr, T * 10, 10, clamp, d_e8p0, xs0, st0);
}

void PeerExperts::combine_accum(int slot, int T, const int32_t* d_ids0, const float* d_wts0, float* d_z_acc,
                                bool first_group, cudaStream_t st0) {
    PCK_FATAL(cudaStreamWaitEvent(st0, p2p_ ? ev_out_ : ev_yp_, 0));
    k_combine_peer_accum<<<T, 256, 0, st0>>>(d_yp0_, d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_z_acc, first_group);
    PCK_FATAL(cudaEventRecord(ev_merge_, st0));
    merge_recorded_ = true;
}

namespace {
inline float bf16_to_float(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

// real use counts of the routed experts (NCX_PEER_HEAT=<file>): written here, read by peer_plan_owner at the next start
void PeerExperts::save_use() {
    const char* path = std::getenv("NCX_PEER_HEAT");
    if (!path || h_use_.empty()) return;
    const std::string tmp = std::string(path) + ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
        const size_t n = std::fwrite(h_use_.data(), 4, h_use_.size(), f);
        std::fclose(f);
        if (n == h_use_.size()) { std::remove(path); std::rename(tmp.c_str(), path); }
    }
}

// direct mode: the host thread serves every call from the mailbox (ids and latent are in pinned host memory), no CUDA call
void PeerExperts::cpu_loop() {
    Mailbox* mb = (Mailbox*)mb_;
    volatile uint32_t* in_flag = &mb->in_flag;
    volatile uint32_t* cpu_flag = &mb->cpu_flag;
    uint32_t done = *cpu_flag;
    std::vector<NcxCpuExpertJob> jobs;
    std::vector<float> zf((size_t)kDirectMaxT * 768);
    unsigned idle = 0;
    auto last = std::chrono::steady_clock::now();
    while (!cpu_stop_) {
        if (*in_flag == done) {
            ncx_cpu_pause();
            if ((++idle & 4095u) == 0 && std::chrono::steady_clock::now() - last > std::chrono::milliseconds(200))
                std::this_thread::sleep_for(std::chrono::milliseconds(1));  // no token is running
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        idle = 0;
        last = std::chrono::steady_clock::now();
        const uint32_t want = done + 1;
        const int T = *(volatile int32_t*)&mb->t_cur, slot = *(volatile int32_t*)&mb->slot;
        jobs.clear();
        if (T >= 1 && T <= kDirectMaxT && slot >= 0 && slot < n_moe_) {
            const uint8_t* own = h_owner_.data() + (size_t)slot * (size_t)n_exp_;
            char row_done[kDirectMaxT] = {};
            for (int p = 0; p < T * 10; ++p) {
                const int e = mb->ids[p];
                if (e < 0 || e >= n_exp_) continue;
                if (!h_use_.empty()) ++h_use_[(size_t)slot * (size_t)n_exp_ + (size_t)e];
                if (pc_on_) {
                    const size_t gi = (size_t)slot * (size_t)n_exp_ + (size_t)e;
                    const int32_t cs = pc_g_slot_[gi];
                    pc_count(gi, 1);
                    if (cs >= 0) pc_last_[(size_t)cs] = pc_tick_.load(std::memory_order_relaxed);
                    else if (cs == -1 && own[e] == 2 && pc_lfu_ && pc_freq_[gi] < (uint16_t)pc_admit_) ++pc_skipped_;  // LFU: not used often enough yet
                    else if (cs == -1 && own[e] == 2) {
                        pc_g_slot_[gi] = -2;
                        std::lock_guard<std::mutex> lk(pc_mu_);
                        if (pc_req_.size() < 64) pc_req_.push_back((int32_t)gi); else pc_g_slot_[gi] = -1;
                    }
                }
                if (own[e] != 2) continue;
                const int t = p / 10;
                if (!row_done[t]) {
                    for (int j = 0; j < 768; ++j) zf[(size_t)t * 768 + (size_t)j] = bf16_to_float(mb->lat[t * 768 + j]);
                    row_done[t] = 1;
                }
                const Expert& x = pack_->experts[(size_t)slot * (size_t)n_exp_ + (size_t)e];
                uint16_t fl = x.flags;
                if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
                if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
                NcxCpuExpertJob j;
                j.slab = ram_src((size_t)slot * (size_t)n_exp_ + (size_t)e);
                j.w2off = x.w2off;
                j.c1 = x.c1;
                j.c2 = x.c2;
                j.flags = fl;
                j.z = zf.data() + (size_t)t * 768;
                j.zh = nullptr;
                j.y = mb->ycpu + (size_t)p * 768;
                jobs.push_back(j);
            }
            if (!jobs.empty()) {
                ((NcxCpuExpertPool*)cpool_)->run(jobs.data(), (int)jobs.size());
                cpu_calls_ += jobs.size();
            }
        }
        ++cpu_steps_;
        std::atomic_thread_fence(std::memory_order_release);
        *cpu_flag = want;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        done = want;
        if (cpu_steps_ % (uint64_t)(n_moe_ * 400) == 0) {
            static uint64_t lc = 0, ls = 0;
            std::fprintf(stderr, "[ncx] peer hybrid direct: %.2f CPU pairs per token (last 400 tokens: %.2f; cache %d of %d slots, promoted %llu + %llu in prefill, given back %llu, kept on the CPU %llu, not admitted yet %llu)\n", (double)cpu_calls_ * n_moe_ / (double)cpu_steps_,
                         (double)(cpu_calls_ - lc) * n_moe_ / (double)(cpu_steps_ - ls), pc_used(), pc_slots_, (unsigned long long)pc_promoted_, (unsigned long long)pc_bulk_,
                         (unsigned long long)pc_evicted_, (unsigned long long)pc_dropped_, (unsigned long long)pc_skipped_);
            lc = cpu_calls_; ls = cpu_steps_;
            save_use();
            if (timing_) {  // NCX_PEER_TIME: mean of the last 64 layer handshakes (globaltimer stamps written by the kernels)
                double a[7] = {}; int n = 0; unsigned long long lo = ~0ull, hi = 0;
                for (int i = 0; i < 64; ++i) {
                    const unsigned long long* d = (const unsigned long long*)mb->dbg[i];
                    if (!d[0] || !d[3] || !d[7] || d[3] < d[0]) continue;
                    a[0] += (double)(d[1] - d[0]); a[1] += (double)(d[2] - d[1]); a[2] += (double)(d[3] - d[2]);
                    a[3] += (double)(d[5] - d[4]); a[4] += (double)(d[6] - d[5]); a[5] += (double)(d[7] - d[6]);
                    lo = d[0] < lo ? d[0] : lo; hi = d[3] > hi ? d[3] : hi; ++n;
                }
                if (n > 1) std::fprintf(stderr, "[peer-time] per layer, us (n=%d): GPU0 send %.1f, own work before combine %.1f, wait in combine %.1f | GPU1 idle %.1f, recv %.1f, experts+store %.1f | layer period %.1f\n", n,
                                        a[0] / n / 1e3, a[1] / n / 1e3, a[2] / n / 1e3, a[3] / n / 1e3, a[4] / n / 1e3, a[5] / n / 1e3, (double)(hi - lo) / (n - 1) / 1e3);
            }
        }
    }
}

// prefill: the RAM experts this chunk routes to are copied (pinned staging, rounds of stage_cap_ bytes) to GPU0 and computed by the
// same expert kernels as the resident ones; their rows land in xs0.y, where finish() reads every pair this card answers
bool PeerExperts::run_staged(int slot, int T, const int32_t* d_ids0, ExpertScratch& xs0, cudaStream_t st0, float clamp, const uint8_t* d_e8p0) {
    if (!d_stage_ || !d_e8p0 || T < stage_min_t_) return false;
    const size_t np = (size_t)T * 10;
    PCK_FATAL(cudaMemcpyAsync(h_ids_, d_ids0, np * 4, cudaMemcpyDeviceToHost, st0));
    PCK_FATAL(cudaStreamSynchronize(st0));
    const uint8_t* own = h_owner_.data() + (size_t)slot * (size_t)n_exp_;
    std::vector<char> want((size_t)n_exp_, 0);
    std::vector<int> list;
    for (size_t p = 0; p < np; ++p) {
        const int e = h_ids_[p];
        if (e < 0 || e >= n_exp_ || own[e] != 2 || want[(size_t)e]) continue;
        want[(size_t)e] = 1;
        list.push_back(e);
    }
    if (pc_on_) {  // the cached experts this chunk uses stay
        const uint32_t tk = pc_tick_.load();
        std::vector<char> seen((size_t)n_exp_, 0);
        for (size_t p = 0; p < np; ++p) {
            const int e = h_ids_[p];
            if (e < 0 || e >= n_exp_) continue;
            if (!seen[(size_t)e]) { seen[(size_t)e] = 1; pc_count((size_t)slot * (size_t)n_exp_ + (size_t)e, 1); }  // LFU: one use per chunk
            const int32_t cs = pc_g_slot_[(size_t)slot * (size_t)n_exp_ + (size_t)e];
            if (cs >= 0) pc_last_[(size_t)cs] = tk;
        }
    }
    if (list.empty()) return true;
    static uint64_t staged_n = 0, staged_bytes = 0, chunks = 0;
    ++chunks;
    size_t i = 0;
    while (i < list.size()) {
        std::fill(h_tabh_.begin(), h_tabh_.end(), ExpDesc{nullptr, 0, 0, 0, 0});
        size_t used = 0;
        size_t j = i;
        pc_nd_ = 0;  // the stream is idle here (synchronised above / at the end of the previous round)
        pc_async_dirty_ = false;
        for (; j < list.size(); ++j) {
            const size_t gi = (size_t)slot * (size_t)n_exp_ + (size_t)list[j];
            const Expert& x = pack_->experts[gi];
            const size_t sz = ((size_t)x.bytes + 255u) & ~(size_t)255u;
            if (used + sz > stage_cap_) break;
            std::memcpy(h_stage_ + used, ram_src(gi), x.bytes);
            uint16_t fl = x.flags;
            if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
            if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
            ExpDesc d;
            const int cslot = pc_on_ ? pc_pick_slot(pc_tick_.load(), (int32_t)gi) : -1;
            if (cslot >= 0) {  // keep it on the card: the next chunks and the decode steps find it there
                pc_install(cslot, (int32_t)gi, h_stage_ + used, st0);
                ++pc_bulk_;
                d.base = pc_base_[(size_t)cslot];
            } else {
                PCK_FATAL(cudaMemcpyAsync(d_stage_ + used, h_stage_ + used, x.bytes, cudaMemcpyHostToDevice, st0));
                d.base = d_stage_ + used;
            }
            d.w2off = x.w2off;
            d.c1 = x.c1;
            d.c2 = x.c2;
            d.flags = fl;
            h_tabh_[(size_t)list[j]] = d;
            used += sz;
            ++staged_n;
            staged_bytes += x.bytes;
        }
        if (j == i) { std::fprintf(stderr, "[ncx] peer hybrid: an expert slab does not fit the staging buffer\n"); std::exit(9); }
        PCK_FATAL(cudaMemcpyAsync(d_tabh_, h_tabh_.data(), (size_t)n_exp_ * sizeof(ExpDesc), cudaMemcpyHostToDevice, st0));
        set_expert_rows(T);
        launch_expert_pairs(d_tabh_, d_ids0, nullptr, T * 10, 10, clamp, d_e8p0, xs0, st0);
        PCK_FATAL(cudaStreamSynchronize(st0));  // the staging buffers are reused by the next round
        i = j;
    }
    if (chunks % (uint64_t)(n_moe_ * 64) == 0)
        std::fprintf(stderr, "[ncx] peer hybrid prefill: %.1f RAM experts staged per chunk layer, %.1f MiB\n", (double)staged_n / (double)chunks,
                     staged_bytes / 1048576.0 / (double)chunks);
    return true;
}

// ---- DualGPU fast hybrid prefill ----------------------------------------------------------------------------------------------
// What 0.2.36's single-card pool prefill does for a chunk and run_staged() did not: (1) the host asks for the router ids before the
// mixer and waits for them on an event while the GPU computes the mixer and the shared expert, instead of two cudaStreamSynchronize
// per layer with the GPU idle in between; (2) the slabs come from pinned RAM (stock: --ram-gib pinned pool) and go up on a copy stream
// that overlaps the compute, instead of a single-threaded memcpy from the mapped pack into a bounce buffer followed by an upload on the
// compute stream. Decode steps (T <= 8) and the DMTP verify windows never take this path.
void PeerExperts::fp_init(const Pack& pack, const PeerPlan& plan) {
    const char* fv = std::getenv("NCX_HYBRID_FAST_PREFILL");
    fp_on_ = !(fv && !std::atoi(fv));
    if (!fp_on_) { std::fprintf(stderr, "[ncx] hybrid fast prefill: off (NCX_HYBRID_FAST_PREFILL=0)\n"); return; }
    const size_t total = pack.experts.size();
    const char* pv = std::getenv("NCX_HYBRID_PIN_RAM");
    const bool pin = !(pv && !std::atoi(pv));
    if (pin && d_stage_) {
        h_ram_off_.assign(total, -1);
        size_t bytes = 0;
        for (size_t g = 0; g < total; ++g) {
            if (plan.owner[g] != 2) continue;
            h_ram_off_[g] = (int64_t)bytes;
            bytes += ((size_t)pack.experts[g].bytes + 255u) & ~(size_t)255u;
        }
        cudaSetDevice(dev0_);
        if (bytes && cudaHostAlloc((void**)&h_ram_, bytes, cudaHostAllocPortable) == cudaSuccess) {
            const auto t0 = std::chrono::steady_clock::now();
            std::atomic<size_t> nx{0};
            std::vector<std::thread> wt;
            for (int t = 0; t < 8; ++t)
                wt.emplace_back([&]() {
                    for (;;) {
                        const size_t g = nx.fetch_add(1);
                        if (g >= total) break;
                        if (h_ram_off_[g] < 0) continue;
                        // read from the file straight into the pinned copy: the RAM experts are then never paged in through the file view, so
                        // they are held once (pinned) instead of twice (pinned + the view's pages); the CPU path reads the pinned copy too (ram_src)
                        if (!pack.pread_all(h_ram_ + h_ram_off_[g], pack.experts[g].off, pack.experts[g].bytes))
                            std::memcpy(h_ram_ + h_ram_off_[g], pack.map + pack.experts[g].off, pack.experts[g].bytes);
                    }
                });
            for (auto& x : wt) x.join();
            h_ram_bytes_ = bytes;
            std::fprintf(stderr, "[ncx] hybrid fast prefill: RAM experts read into pinned memory (held once, the CPU uses it too), %.2f GiB in %.1fs (NCX_HYBRID_PIN_RAM=0: none)\n",
                         bytes / 1073741824.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        } else {
            (void)cudaGetLastError();
            h_ram_ = nullptr;
            h_ram_off_.clear();
            std::fprintf(stderr, "[ncx] hybrid fast prefill: no pinned RAM for the RAM experts (%.2f GiB), prefill keeps the synchronous staging\n", bytes / 1073741824.0);
        }
        if (h_ram_) {
            if (cudaStreamCreateWithFlags(&s0s_, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_sids_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_scp_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_sfree_, cudaEventDisableTiming) != cudaSuccess ||
                cudaHostAlloc((void**)&h_tabr_, (size_t)kTabRing * (size_t)n_exp_ * sizeof(ExpDesc), cudaHostAllocPortable) != cudaSuccess) {
                (void)cudaGetLastError();
                cudaFreeHost(h_ram_);
                h_ram_ = nullptr;
                h_ram_off_.clear();
                std::fprintf(stderr, "[ncx] hybrid fast prefill: stream / event setup failed, prefill keeps the synchronous staging\n");
            }
        }
        fp_want_.assign((size_t)n_exp_, 0);
    }
    const char* sv = std::getenv("NCX_HYBRID_PEER_PSUM");
    if (!(sv && !std::atoi(sv))) {
        cudaSetDevice(dev1_);
        std::vector<uint8_t> own1(total);
        for (size_t g = 0; g < total; ++g) own1[g] = plan.owner[g] == 1 ? 1 : 0;
        if (cudaMalloc(&d_own1p_, total) == cudaSuccess && cudaMalloc(&d_wts1_, sz_ids_) == cudaSuccess &&
            cudaMalloc(&d_z1_, (size_t)tmax_ * 768 * 4) == cudaSuccess &&
            cudaMemcpy(d_own1p_, own1.data(), total, cudaMemcpyHostToDevice) == cudaSuccess) {
            psum_on_ = true;
        } else {
            (void)cudaGetLastError();
            if (d_own1p_) cudaFree(d_own1p_);
            if (d_wts1_) cudaFree(d_wts1_);
            if (d_z1_) cudaFree(d_z1_);
            d_own1p_ = nullptr; d_wts1_ = nullptr; d_z1_ = nullptr;
        }
        cudaSetDevice(dev0_);
    }
    std::fprintf(stderr, "[ncx] hybrid fast prefill: chunks of >= %d rows: RAM experts %s; peer returns %s (NCX_HYBRID_PEER_PSUM)\n", stage_min_t_,
                 h_ram_ ? "staged on a copy stream behind the mixer (deferred, pinned)" : "staged synchronously (old path)",
                 psum_on_ ? "partial sums [T,768]" : "all pair rows [T*10,768]");
}

// right after dispatch(): the router ids of this chunk go to the host, no wait
void PeerExperts::stage_request(int slot, int T, const int32_t* d_ids0, cudaStream_t st0) {
    PCK_FATAL(cudaMemcpyAsync(h_ids_, d_ids0, (size_t)T * 10 * 4, cudaMemcpyDeviceToHost, st0));
    PCK_FATAL(cudaEventRecord(ev_sids_, st0));
    stage_pending_ = true;
    stage_slot_ = slot;
    stage_T_ = T;
}

// after the engine queued the mixer + shared expert of the layer: wait for the ids (the GPU keeps computing), copy the RAM experts the
// chunk routes to (promotion cache slot when one is free, else the staging buffer), compute their pairs into xs0.y before finish()
void PeerExperts::stage_finish(int slot, int T, const int32_t* d_ids0, ExpertScratch& xs0, cudaStream_t st0, float clamp, const uint8_t* d_e8p0) {
    if (!stage_pending_) return;
    stage_pending_ = false;
    if (slot != stage_slot_ || T != stage_T_) { std::fprintf(stderr, "[ncx] hybrid fast prefill: stage_finish does not match stage_request\n"); std::exit(9); }
    PCK_FATAL(cudaEventSynchronize(ev_sids_));
    const size_t np = (size_t)T * 10;
    const size_t base = (size_t)slot * (size_t)n_exp_;
    const uint8_t* own = h_owner_.data() + base;
    fp_list_.clear();
    for (size_t p = 0; p < np; ++p) {
        const int e = h_ids_[p];
        if (e < 0 || e >= n_exp_ || own[e] != 2 || fp_want_[(size_t)e]) continue;
        fp_want_[(size_t)e] = 1;
        fp_list_.push_back(e);
    }
    for (int e : fp_list_) fp_want_[(size_t)e] = 0;
    if (pc_on_) {  // the cached experts this chunk uses stay (and are never picked as the slot of a new one below)
        const uint32_t tk = pc_tick_.load();
        for (size_t p = 0; p < np; ++p) {
            const int e = h_ids_[p];
            if (e < 0 || e >= n_exp_) continue;
            if (pc_lfu_ && !fp_want_[(size_t)e]) { fp_want_[(size_t)e] = 1; pc_count(base + (size_t)e, 1); }  // LFU: one use per chunk
            const int32_t cs = pc_g_slot_[base + (size_t)e];
            if (cs >= 0) pc_last_[(size_t)cs] = tk;
        }
        if (pc_lfu_) for (size_t p = 0; p < np; ++p) { const int e = h_ids_[p]; if (e >= 0 && e < n_exp_) fp_want_[(size_t)e] = 0; }
    }
    ++fp_chunks_;
    if (!fp_list_.empty()) {
        size_t i = 0;
        int round = 0;
        while (i < fp_list_.size()) {
            if (round > 0 && round % (kTabRing - 1) == 0) PCK_FATAL(cudaStreamSynchronize(st0));  // the table ring wraps inside one layer (never at 192 MiB staging)
            ExpDesc* tab = h_tabr_ + (size_t)tabr_i_ * (size_t)n_exp_;
            tabr_i_ = (tabr_i_ + 1) % kTabRing;
            for (int e = 0; e < n_exp_; ++e) tab[e] = ExpDesc{nullptr, 0, 0, 0, 0};
            size_t used = 0, j = i;
            bool any_copy = false;
            for (; j < fp_list_.size(); ++j) {
                const size_t gi = base + (size_t)fp_list_[j];
                const Expert& x = pack_->experts[gi];
                const size_t sz = ((size_t)x.bytes + 255u) & ~(size_t)255u;
                const uint8_t* src = h_ram_ + h_ram_off_[gi];
                const int cslot = pc_on_ ? pc_pick_slot(pc_tick_.load(), (int32_t)gi) : -1;
                ExpDesc d;
                if (cslot >= 0) {  // keep it on the card: the next chunks and the decode steps find it there (copy + table update on st0, in order)
                    pc_install(cslot, (int32_t)gi, src, st0);
                    pc_async_dirty_ = true;
                    ++pc_bulk_;
                    ++fp_pc_;
                    d.base = pc_base_[(size_t)cslot];
                } else {
                    if (used + sz > stage_cap_) break;
                    if (!any_copy) {
                        if (sfree_rec_) PCK_FATAL(cudaStreamWaitEvent(s0s_, ev_sfree_, 0));  // the staged kernels of the previous layer / round are done with the buffer
                        any_copy = true;
                    }
                    PCK_FATAL(cudaMemcpyAsync(d_stage_ + used, src, x.bytes, cudaMemcpyHostToDevice, s0s_));
                    d.base = d_stage_ + used;
                    used += sz;
                }
                uint16_t fl = x.flags;
                if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
                if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
                d.w2off = x.w2off;
                d.c1 = x.c1;
                d.c2 = x.c2;
                d.flags = fl;
                tab[fp_list_[j]] = d;
                ++fp_staged_;
                fp_bytes_ += x.bytes;
            }
            if (j == i) { std::fprintf(stderr, "[ncx] peer hybrid: an expert slab does not fit the staging buffer\n"); std::exit(9); }
            if (any_copy) {
                PCK_FATAL(cudaEventRecord(ev_scp_, s0s_));
                PCK_FATAL(cudaStreamWaitEvent(st0, ev_scp_, 0));
            }
            PCK_FATAL(cudaMemcpyAsync(d_tabh_, tab, (size_t)n_exp_ * sizeof(ExpDesc), cudaMemcpyHostToDevice, st0));
            set_expert_rows(T);
            launch_expert_pairs(d_tabh_, d_ids0, nullptr, T * 10, 10, clamp, d_e8p0, xs0, st0);
            PCK_FATAL(cudaEventRecord(ev_sfree_, st0));
            sfree_rec_ = true;
            i = j;
            ++round;
        }
    }
    if (fp_chunks_ % (uint64_t)(n_moe_ * 64) == 0)
        std::fprintf(stderr, "[ncx] hybrid fast prefill: %.1f RAM experts per chunk layer (%.1f MiB; %llu kept in the promotion cache so far), peer %s\n",
                     (double)fp_staged_ / (double)fp_chunks_, fp_bytes_ / 1048576.0 / (double)fp_chunks_, (unsigned long long)fp_pc_,
                     psum_on_ ? "partial sums" : "pair rows");
}

// DualGPU: where the bytes of a host-RAM expert are read from: the pinned copy when there is one, else the file view
const uint8_t* PeerExperts::ram_src(size_t g) const {
    if (h_ram_ && g < h_ram_off_.size() && h_ram_off_[g] >= 0) return h_ram_ + h_ram_off_[g];
    return pack_->map + pack_->experts[g].off;
}

void PeerExperts::run_cpu(int slot, int T, const int32_t* d_ids0, const __nv_bfloat16* d_lat0, ExpertScratch& xs0, cudaStream_t st0,
                          float clamp, const uint8_t* d_e8p0) {
    if (!has_cpu_ || use_direct(T)) return;  // direct mode: served by cpu_loop()
    if (run_staged(slot, T, d_ids0, xs0, st0, clamp, d_e8p0)) return;
    const size_t np = (size_t)T * 10;
    PCK_FATAL(cudaMemcpyAsync(h_ids_, d_ids0, np * 4, cudaMemcpyDeviceToHost, st0));
    PCK_FATAL(cudaMemcpyAsync(h_lat_, d_lat0, (size_t)T * 768 * 2, cudaMemcpyDeviceToHost, st0));
    static double t_sync = 0, t_cpu = 0;
    static uint64_t n_layers = 0, n_hit_layers = 0;
    const auto tp0 = std::chrono::steady_clock::now();
    PCK_FATAL(cudaStreamSynchronize(st0));
    const auto tp1 = std::chrono::steady_clock::now();
    t_sync += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    ++n_layers;
    if (n_layers % (uint64_t)(n_moe_ * 200) == 0)
        std::fprintf(stderr, "[ncx] peer hybrid stats: per token (T=%d) %.2f CPU pairs in %.2f layers, wait %.2f ms, CPU %.2f ms\n", T,
                     (double)cpu_calls_ * n_moe_ / (double)n_layers, (double)n_hit_layers * n_moe_ / (double)n_layers, t_sync * n_moe_ / (double)n_layers,
                     t_cpu * n_moe_ / (double)n_layers);
    ++cpu_steps_;
    const uint8_t* own = h_owner_.data() + (size_t)slot * (size_t)n_exp_;
    std::vector<NcxCpuExpertJob> jobs;
    std::vector<char> row_done((size_t)T, 0);
    int n = 0;
    for (size_t p = 0; p < np; ++p) {
        const int e = h_ids_[p];
        if (e < 0 || e >= n_exp_ || own[e] != 2) continue;
        const size_t t = p / 10;
        if (!row_done[t]) {
            for (int j = 0; j < 768; ++j) h_zf_[t * 768 + (size_t)j] = bf16_to_float(h_lat_[t * 768 + (size_t)j]);
            row_done[t] = 1;
        }
        const Expert& x = pack_->experts[(size_t)slot * (size_t)n_exp_ + (size_t)e];
        uint16_t fl = x.flags;
        if (x.c1 == C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == C_MXFP4) fl &= (uint16_t)~2u;
        NcxCpuExpertJob j;
        j.slab = ram_src((size_t)slot * (size_t)n_exp_ + (size_t)e);
        j.w2off = x.w2off;
        j.c1 = x.c1;
        j.c2 = x.c2;
        j.flags = fl;
        j.z = h_zf_.data() + t * 768;
        j.zh = nullptr;
        j.y = h_ycpu_ + (size_t)n * 768;
        jobs.push_back(j);
        h_cpidx_[n] = (int32_t)p;
        ++n;
    }
    if (n == 0) return;
    cpu_calls_ += (uint64_t)n;
    ++n_hit_layers;
    const auto tc0 = std::chrono::steady_clock::now();
    ((NcxCpuExpertPool*)cpool_)->run(jobs.data(), n);
    t_cpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    PCK_FATAL(cudaMemcpyAsync(d_ycpu_, h_ycpu_, (size_t)n * 768 * 4, cudaMemcpyHostToDevice, st0));
    PCK_FATAL(cudaMemcpyAsync(d_cpidx_, h_cpidx_, (size_t)n * 4, cudaMemcpyHostToDevice, st0));
    launch_scatter_rows(d_ycpu_, d_cpidx_, n, xs0.y, st0);
}

void PeerExperts::finish(int slot, int T, const int32_t* d_ids0, const float* d_wts0, const ExpertScratch& xs0, __nv_bfloat16* d_z_out,
                         cudaStream_t st0) {
    if (use_direct(T)) {
        Mailbox* mb0 = nullptr;
        PCK_FATAL(cudaHostGetDevicePointer((void**)&mb0, mb_, 0));
        k_pm_combine<<<T, 256, 0, st0>>>(mb0, d_c0_, xs0.y, d_ids0, d_wts0, (has_cpu_ ? d_own2_ : d_own1_) + (size_t)slot * n_exp_, 10, d_z_out, has_cpu_ ? 1 : 0);
        k_pm_inc<<<1, 1, 0, st0>>>(d_c0_);
        if (timing_ && tev_[1][slot]) cudaEventRecord(tev_[1][slot], st0);
        return;
    }
    PCK_FATAL(cudaStreamWaitEvent(st0, p2p_ ? ev_out_ : ev_yp_, 0));
    if (psum_now_) k_combine_psum<<<T, 256, 0, st0>>>(xs0.y, d_yp0_, d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_z_out);
    else k_combine_peer<<<T, 256, 0, st0>>>(xs0.y, d_yp0_, d_ids0, d_wts0, d_own1_ + (size_t)slot * n_exp_, 10, d_z_out);
    PCK_FATAL(cudaEventRecord(ev_merge_, st0));
    merge_recorded_ = true;
}

}  // namespace ncx
