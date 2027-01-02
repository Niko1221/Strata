// hy4_graph.hip.h - the 42-layer hy_v4_flash forward on gfx1151 (HIP): chunked prefill + decode, KV fp16, absorbed MLA, LatentMoE.
// Built from: skgemm (linear_h / linear_f32), skmoe (moe_experts), mla_attn (mla_*), hy4_kernels (norms, iHC, router, engram), hy4_engram (hash + page reads).
#pragma once
#include "hy4_gpu.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define HY4_HOST_SPIN_PAUSE() _mm_pause()
#elif defined(__aarch64__) || defined(_M_ARM64)
#define HY4_HOST_SPIN_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#else
#define HY4_HOST_SPIN_PAUSE() std::this_thread::yield()
#endif

#include "hy4_cpu_experts.h"
#include "hy4_engram.h"
#include "hy4_gpu_model.hip.h"
#include "strata/core/async_promo.hpp"
#include "strata/core/volta_forever.hpp"
#include "hy4_indexer.hip.h"
#include "hy4_kernels.hip.h"
#include "hy4_vision.hip.h"  // HY4-VISION hook: image rows + 3D rope (all hooks below are no-ops while Runner::vis is null)
#include "mla_attn.hip.h"
#include "skhy4.hip.h"
#if !HY4_CUDA
#include "hy4_wmma_indexer.hip.h"
#include "hy4_flash_mla_unabs.hip.h"
#include "strata/kernels/rdna3_wddm_guard.hpp"
#endif
#ifdef STRATA_HY4_DISTRIBUTED
#include "hy4_remote_experts.hip.h"
#endif

#ifndef TUNE_DEFAULT
#define TUNE_DEFAULT 834  // default HY4_TUNE bitmask when the environment variable is not set (see Runner::tune_init)
#endif

namespace hy4 {

inline bool mla_use_hip_v2(const MlaAttnArgs& a) {
#if !HY4_CUDA
    // Single-Read Tiled Split-K Q8_0 Flash-MLA (3.43-39.92x speedup on Q8_0 KV across RDNA4/3/3.5/2).
    // FP16 KV stays on FBK=64 k_attend_wmma<false> (measured +4.8% faster on RDNA4 FP16 plain decode due to 4x larger key tile).
    const bool fast_ok = !g_mla_force_simple && (a.NH % 16 == 0) && a.cache_slots > 0 && (a.cache_slots % 16 == 0) &&
                         (a.mode != MLA_WINDOW || (a.ring > 0 && a.ring % 16 == 0));
    return fast_ok && a.kv_q8;
#else
    (void)a;
    return false;
#endif
}

inline int mla_choose_splits_dispatch(const MlaAttnArgs& a) {
#if !HY4_CUDA
    if (mla_use_hip_v2(a)) return hipv2::idx::mla_q8_v2_choose_splits(a);
#endif
    return mla_choose_splits(a);
}

inline size_t mla_workspace_bytes_dispatch(const MlaAttnArgs& a) {
#if !HY4_CUDA
    if (mla_use_hip_v2(a)) return std::max(mla_workspace_bytes(a), hipv2::idx::mla_q8_v2_workspace_bytes(a));
#endif
    return mla_workspace_bytes(a);
}

inline void mla_attend_dispatch(hipStream_t s, const __half* qa, const __half* cache, const float* sinks, __half* ctx,
                                const MlaAttnArgs& a, void* ws, size_t ws_bytes) {
#if !HY4_CUDA
    if (mla_use_hip_v2(a)) {
        hipv2::idx::mla_attend_q8_v2(s, qa, cache, sinks, ctx, a, ws, ws_bytes);
        return;
    }
#endif
    mla_attend(s, qa, cache, sinks, ctx, a, ws, ws_bytes);
}

// device dequantization of one layer's kv_b_proj [NH*448][512] (any S_K fmt) into wk_bt [NH][512][192] (transposed for WMMA mla_prep_q_t) and wv_b [NH][256][512] fp16
template <int FMT>
__global__ void __launch_bounds__(256) k_dequant_wkt(const uint8_t* __restrict__ W, __half* __restrict__ wk_bt, int NH) {
    // grid (NH * 6, 16): block (h*6 + it, ct) transposes 32 rows (i0..i0+31) x 32 cols (c0..c0+31) via LDS
    __shared__ __half sh[32][33];
    const int h = blockIdx.x / 6, i0 = (blockIdx.x % 6) * 32, c0 = blockIdx.y * 32;
    const int tid = threadIdx.x, r0 = tid >> 5, col = tid & 31;
    constexpr int SB = sk_sb_bytes(FMT);
    const int sb = c0 >> 8, c_in = (c0 & 255) + col;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int ri = r0 + p * 8;
        const uint8_t* rp = W + ((size_t)h * 448 + i0 + ri) * (2 * SB) + (size_t)sb * SB;
        sh[ri][col] = __float2half(skd::sk_weight<FMT>(rp, c_in));
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int rc = r0 + p * 8;
        wk_bt[((size_t)h * 512 + c0 + rc) * 192 + i0 + col] = sh[col][rc];
    }
}
template <int FMT>
__global__ void __launch_bounds__(256) k_dequant_wv(const uint8_t* __restrict__ W, __half* __restrict__ wv, int NH) {
    // grid (NH * 256): one block per v row (512 cols = 2 per thread)
    const int r = blockIdx.x, h = r >> 8, j = r & 255;
    constexpr int SB = sk_sb_bytes(FMT);
    const uint8_t* rp = W + ((size_t)h * 448 + 192 + j) * (2 * SB);
    __half* dst = wv + ((size_t)h * 256 + j) * 512;
    for (int k = threadIdx.x; k < 512; k += 256) dst[k] = __float2half(skd::sk_weight<FMT>(rp + (size_t)(k >> 8) * SB, k & 255));
}
template <int FMT>
__global__ void k_split_kvb(const uint8_t* __restrict__ W, __half* __restrict__ wk, __half* __restrict__ wv, int NH) {
    int r = blockIdx.x;  // row in [0, NH*448)
    int h = r / 448, j = r % 448;
    constexpr int SB = sk_sb_bytes(FMT);
    const uint8_t* rp = W + (size_t)r * 2 * SB;
    __half* dst = j < 192 ? wk + ((size_t)h * 192 + j) * 512 : wv + ((size_t)h * 256 + (j - 192)) * 512;
    for (int k = threadIdx.x; k < 512; k += blockDim.x) dst[k] = __float2half(skd::sk_weight<FMT>(rp + (size_t)(k >> 8) * SB, k & 255));
}

// Compute-queue D2D copy for dfly_capture inside HIP/CUDA Graphs (avoids SDMA memcpy nodes splitting WDDM graph submissions).
__global__ void __launch_bounds__(256) k_dfly_cap_copy(
    int32_t* __restrict__ dst_keys, const int32_t* __restrict__ src_keys, int n_key_elems,
    int32_t* __restrict__ dst_nk, const int32_t* __restrict__ src_nk, int nr) {
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    for (int i = idx; i < n_key_elems; i += (int)gridDim.x * 256) dst_keys[i] = src_keys[i];
    if (idx < nr) dst_nk[idx] = src_nk[idx];
}

#if !HY4_CUDA && HY4_HAS_GRAPHS
// Zero-Doorbell Monolithic 42-Layer Hybrid HIP Graph shared state (0 SDMA memcpy nodes, 0 mid-step hipEventSynchronize).
struct alignas(64) HybDoorbellShared {
    alignas(64) volatile uint32_t req_seq, seg_done_seq;
    volatile int32_t cur_ml, cur_T;
    alignas(64) volatile uint32_t ack_seq, pcie_done_seq, has_pcie, stall_flag;
    alignas(64) uint8_t use_mask[8 * 16];
    alignas(64) float z_in[8 * 1536], z_cpu[8 * 1536];
    alignas(64) int32_t layer_idx[41][8 * 16];
    alignas(64) float layer_w[41][8 * 16];
};

struct HybDoorbellDevState {
    uint32_t seq_counter, seg_counter, layer_req_seq[41];
};

__device__ __forceinline__ void hy4_doorbell_nap() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

__global__ void __launch_bounds__(32) k_hyb_doorbell_pcie_done(
    HybDoorbellShared* __restrict__ bell, uint32_t req) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*)&bell->pcie_done_seq = req;
        __threadfence_system();
    }
}

// Classify routed experts for layer `ml` inside the captured HIP Graph; skips z_in write & doorbell when n_cpu == 0.
__global__ void __launch_bounds__(256) k_hyb_doorbell_plan_and_ring(
    int ml, int T, int tail_skip, const ExpertDev* __restrict__ base_ex, const uint8_t* __restrict__ tier_ge2,
    const int32_t* __restrict__ moe_idx, const float* __restrict__ moe_w, const float* __restrict__ z_f,
    HybDoorbellShared* __restrict__ bell, HybDoorbellDevState* __restrict__ st_dev) {
    __shared__ int32_t s_idx[128];
    __shared__ uint8_t s_miss[128];
    __shared__ int s_has_cpu;
    const int tid = (int)threadIdx.x, P = T * 16;
    int32_t eid = -1;
    uint8_t miss = 0;
    if (tid < P) {
        eid = moe_idx[tid];
        bell->layer_idx[ml][tid] = eid;
        bell->layer_w[ml][tid] = moe_w[tid];
        if (eid >= 0 && eid < 512 && base_ex[eid].pad != 0 && tier_ge2[eid] != 0) miss = 1;
        s_idx[tid] = eid; s_miss[tid] = miss;
    }
    if (tid == 0) s_has_cpu = 0;
    __syncthreads();
    if (tail_skip > 0 && tid < P && s_miss[tid]) {
        int minr = 99;
        for (int j = 0; j < P; ++j) if (s_idx[j] == eid && (j & 15) < minr) minr = j & 15;
        if (minr >= tail_skip) s_miss[tid] = 0;
    }
    if (tid < P) {
        const uint8_t m = s_miss[tid];
        bell->use_mask[tid] = m;
        if (m) s_has_cpu = 1;
    }
    __syncthreads();
    if (s_has_cpu) {
        const int n4 = (T * 1536) >> 2;
        const float4* src = reinterpret_cast<const float4*>(z_f);
        float4* dst = reinterpret_cast<float4*>(bell->z_in);
        for (int i = tid; i < n4; i += 256) dst[i] = src[i];
        __threadfence_system();
        __syncthreads();
        if (tid == 0) {
            bell->cur_ml = ml; bell->cur_T = T;
            __threadfence_system();
            const uint32_t req = st_dev->seq_counter + 1u;
            st_dev->seq_counter = req; st_dev->layer_req_seq[ml] = req;
            *(volatile uint32_t*)&bell->req_seq = req;
            __threadfence_system();
        }
    } else if (tid == 0) {
        st_dev->layer_req_seq[ml] = 0u;
    }
}

// Single-CTA WDDM-safe wait + fused zout_f += z_cpu + z_pcie + fp16 conversion -> z_h (0 SDMA memcpy nodes).
__global__ void __launch_bounds__(256) k_hyb_doorbell_wait_add_f2h(
    int ml, int T, float* __restrict__ zout_f, __half* __restrict__ z_h,
    const float* __restrict__ pcie_zout,
    HybDoorbellShared* __restrict__ bell, const HybDoorbellDevState* __restrict__ st_dev) {
    __shared__ uint32_t s_want;
    __shared__ int s_stalled;
    __shared__ int s_has_pcie;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const uint32_t want = st_dev->layer_req_seq[ml];
        s_want = want;
        int stalled = 0;
        int hp = 0;
        if (want != 0u) {
#if defined(__HIP_DEVICE_COMPILE__)
            const uint64_t t0 = (uint64_t)wall_clock64();
            uint32_t iter = 0;
            while ((int32_t)(*(const volatile uint32_t*)&bell->ack_seq - want) < 0) {
                hy4_doorbell_nap();
                if (strata::kernels::rdna3_spin_expired(t0, iter, (unsigned*)&bell->stall_flag, (unsigned)(ml + 1))) {
                    stalled = 1; break;
                }
            }
            __threadfence_system();
            if (!stalled && *(const volatile uint32_t*)&bell->has_pcie != 0u) {
                hp = 1;
                while ((int32_t)(*(const volatile uint32_t*)&bell->pcie_done_seq - want) < 0) {
                    hy4_doorbell_nap();
                    if (strata::kernels::rdna3_spin_expired(t0, iter, (unsigned*)&bell->stall_flag, (unsigned)(100 + ml + 1))) {
                        stalled = 1; hp = 0; break;
                    }
                }
                __threadfence_system();
            }
#else
            __threadfence_system();
#endif
        }
        s_stalled = stalled;
        s_has_pcie = hp;
    }
    __syncthreads();
    const int n4 = (T * 1536) >> 2;
    float4* zf4 = reinterpret_cast<float4*>(zout_f);
    uint2* zh2 = reinterpret_cast<uint2*>(z_h);
    const bool add_cpu = (s_want != 0u && !s_stalled);
    const bool add_pcie = (add_cpu && s_has_pcie != 0 && pcie_zout != nullptr);
    const volatile float* zc = bell->z_cpu;
    const float4* zp4 = reinterpret_cast<const float4*>(pcie_zout);
    for (int i = tid; i < n4; i += 256) {
        float4 g = zf4[i];
        if (add_cpu) {
            const int b = i << 2;
            g.x += zc[b + 0]; g.y += zc[b + 1]; g.z += zc[b + 2]; g.w += zc[b + 3];
        }
        if (add_pcie) {
            const float4 p = zp4[i];
            g.x += p.x; g.y += p.y; g.z += p.z; g.w += p.w;
        }
        zf4[i] = g;
        const __half2 h0 = __halves2half2(__float2half(g.x), __float2half(g.y));
        const __half2 h1 = __halves2half2(__float2half(g.z), __float2half(g.w));
        zh2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

__global__ void __launch_bounds__(32) k_hyb_doorbell_seg_done(
    HybDoorbellShared* __restrict__ bell, HybDoorbellDevState* __restrict__ st_dev) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint32_t s = st_dev->seg_counter + 1u;
        st_dev->seg_counter = s;
        *(volatile uint32_t*)&bell->seg_done_seq = s;
        __threadfence_system();
    }
}
#endif

static void save_npy_f32(const std::string& path, const float* d, const std::vector<int64_t>& shape) {
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
    sh += ")";
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + sh + ", }";
    size_t tot = 10 + hdr.size() + 1;
    size_t pad = (64 - tot % 64) % 64;
    hdr += std::string(pad, ' ') + "\n";
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return;
    fwrite("\x93NUMPY", 1, 6, f);
    unsigned char ver[2] = {1, 0};
    fwrite(ver, 1, 2, f);
    uint16_t hl = (uint16_t)hdr.size();
    fwrite(&hl, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    size_t n = 1;
    for (auto s : shape) n *= (size_t)s;
    fwrite(d, 4, n, f);
    fclose(f);
}

struct EngramDev {  // per module, gathered at init
    float* lnw = nullptr;      // [16][96]
    float* kvb = nullptr;      // [5][3072]
    float* egate = nullptr;    // [4][3072] norm_key*norm_query
    float* pre_gamma = nullptr;  // [3072]
    float* hcs = nullptr;      // [4][3072]
};

// Tree-8 speculative verification descriptor (M <= 8 nodes rooted at anchor node 0, topological order parent[i] < i).
struct TreeSpec {
    int M = 0;
    int32_t tok[8] = {};
    int8_t parent[8] = {};
    uint8_t depth[8] = {};
    uint8_t anc[8][8] = {};
    int max_depth() const {
        int md = 0;
        for (int i = 0; i < M; ++i) md = std::max(md, (int)depth[i]);
        return md;
    }
    void build_anc() {
        for (int i = 0; i < M; ++i) {
            int cur = i;
            for (int d = (int)depth[i]; d >= 0; --d) {
                anc[i][d] = (uint8_t)cur;
                cur = cur >= 0 ? (int)parent[cur] : -1;
            }
        }
    }
    TreePos to_mla_pos() const {
        TreePos tp;
        tp.n = M;
        for (int i = 0; i < M; ++i) tp.depth[i] = depth[i];
        return tp;
    }
    idx::IdxTree to_idx_tree() const {
        idx::IdxTree it;
        it.n = M;
        for (int i = 0; i < M; ++i) {
            it.depth[i] = depth[i];
            for (int d = 0; d < 8; ++d) it.anc[i][d] = anc[i][d];
        }
        return it;
    }
};

class Runner {
public:
    GpuModel& g;
    const Cfg& c;
    int max_ctx, Tc;
    hipStream_t st = nullptr;
    // buffers
    int32_t* d_ids = nullptr;
    float *x = nullptr, *pre = nullptr, *post = nullptr, *cur_f = nullptr, *F1 = nullptr, *F2 = nullptr, *F3 = nullptr, *F3_dec = nullptr, *sub = nullptr, *ctx_ws = nullptr;
    __half *cur_h = nullptr, *qr_h = nullptr, *qa_h = nullptr, *o_h = nullptr, *H1 = nullptr, *z_h = nullptr, *er_h = nullptr, *hfin = nullptr;
    float *z_f = nullptr, *zout_f = nullptr, *moe_w = nullptr, *logits = nullptr;
    int logits_cap = 0;
    int32_t *moe_idx = nullptr, *d_argmax = nullptr, *h_argmax = nullptr;
    // A8: Exact GPU Top-K (K <= 64) sampling buffers (516 B/row D2H instead of 483 KB/row!)
    int32_t *d_topk_ids = nullptr, *d_topk_nf = nullptr, *h_topk_ids = nullptr, *h_topk_nf = nullptr;
    float   *d_topk_vals = nullptr, *h_topk_vals = nullptr;
    int32_t *d_pen_ids = nullptr, *d_pen_cnt = nullptr, *h_pen_ids = nullptr, *h_pen_cnt = nullptr;
    int32_t *d_extra_ids = nullptr, *d_extra_n = nullptr, *h_extra_ids = nullptr, *h_extra_n = nullptr;
    void *work_arena = nullptr, *moe_ws = nullptr, *moe_ws_dec = nullptr, *mla_ws = nullptr;
    size_t mla_ws_bytes = 0;
    float* kv_f = nullptr;
    uint8_t* d_eraw[4] = {};
    uint8_t* d_evalid[4] = {};
    EngramDev eng_dev[4];
    ExpertDev* d_experts = nullptr;
    ExpertDev* h_experts = nullptr;    // pinned host mirror of d_experts [41*512] (non-blocking H2D for vcache updates)
    __half* wk_layer = nullptr;        // reusable single-layer [max_NH][192][512] (or [max_NH][512][192] on HIP) fp16 for prefill T > 8 (12.6 MiB)
    __half* wv_layer = nullptr;        // reusable single-layer [max_NH][256][512] fp16 for prefill T > 8 (16.8 MiB)
    std::vector<__half*> kcache;       // per layer
    int ring = 0, slots_sparse = 0;
    // Growable sparse KV + IndexPool state: starts at kv_alloc_pos positions (16,384 by default on discrete cards) in VRAM,
    // grows in 16K increments in VRAM up to kv_dev_limit (or max_ctx), and spills cleanly to pinned host memory if VRAM runs out.
    int kv_alloc_pos = 0;
    int kv_dev_limit = 0;
    bool kv_is_host = false;
    bool kv_q8 = false;
    // Dual-tier --kv-resident <cells>: authoritative full-ctx sparse KV+IndexPool in pinned mapped host RAM
    // plus hot VRAM prefix window of `kv_resident_cells` tokens (works alongside L3 elastic KV & L2 ConvCache).
    int kv_resident_req = -1;  // -1 = auto (from plan_memory / HY4_KV_RESIDENT_CELLS), 0 = off, >0 = explicit cells
    bool kv_resident_on = false;
    bool kv_using_res = false;
    int kv_resident_cells = 0;
    int kv_res_slots = 0;
    int kv_full_slots = 0;
    std::vector<void*> h_kcache_full, h_ivg_full, h_pooled_full;
    std::vector<__half*> d_kcache_full, d_ivg_full, d_pooled_full;
    std::vector<__half*> kcache_res, ivg_res, pooled_res;
    size_t kv_vram_bytes = 0;
    size_t kv_host_bytes = 0;
    int mla_ws_gen = 0;
    uint64_t kv_gen = 0;
    void ensure_logits(int rows) {
        if (rows <= logits_cap) return;
        HCK(hipStreamSynchronize(st));
        if (logits) HCK(hipFree(logits));
        if (hfin) HCK(hipFree(hfin));
        logits_cap = rows;
        logits = dalloc<float>((size_t)logits_cap * c.vocab);
        hfin = dalloc<__half>((size_t)logits_cap * HID);
        ++kv_gen;
    }
    void ensure_mla_ws(size_t need) {
        if (need <= mla_ws_bytes) return;
        HCK(hipStreamSynchronize(st));
        if (mla_ws) HCK(hipFree(mla_ws));
        mla_ws_bytes = need + (need >> 2);
        HCK(hipMalloc(&mla_ws, mla_ws_bytes));
        if (getenv("HY4_POISON")) HCK(hipMemset(mla_ws, 0xFF, mla_ws_bytes));
        ++mla_ws_gen;
#if HY4_HAS_GRAPHS
        cg_clear();
#endif
    }
    // host side engram
    EngramMeta emeta;
    EngramIO eio;
    std::vector<uint8_t> h_eraw, h_evalid;
    bool engram_ready = false;
    // stats
    double t_engram_cpu = 0;
    bool dump = false;
    int dump_layer = -1;  // with dump: also dump the inner buffers of this layer's attention (debug)
    void dump_half(const std::string& name, const __half* dev, size_t n, int T) {
        HCK(hipStreamSynchronize(st));
        std::vector<__half> h(n);
        HCK(hipMemcpy(h.data(), dev, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> f(n);
        for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]);
        save_npy_f32(dump_dir + "/" + name + ".npy", f.data(), {(int64_t)T, (int64_t)(n / T)});
    }
    std::string dump_dir = ".";
    VisionCtx* vis = nullptr;  // HY4-VISION hook: the pictures of the running request (hy4_vision.hip.h); null for a text-only request
    bool dbg_layers = false;
    int index_on = 1;       // IndexPool selection on the sparse layers (off: they attend all keys)
    int index_topk = 2048;  // selection starts when the sequence is longer than this
    // indexer state
    std::vector<__half*> ivg, pooled;
    __half* tmp_pooled = nullptr;  // [16][128] per-node temporary pooled keys during Tree-8 verify
    float *ik_f = nullptr, *iv_f = nullptr, *ig_f = nullptr, *iq_f = nullptr, *hw_f = nullptr, *score = nullptr;
    __half *ik_h = nullptr, *iq_h = nullptr;
    int32_t *keys = nullptr, *nkeys = nullptr;
    size_t ldS = 0;
    bool last_use_list = false;
    // opt-in tail-skip (STRATA_HY4_TAIL_SKIP / --tail-skip): 0 = OFF by default (100% lossless); 1..15 skips missed CPU-tier experts routed only at rank >= tail_skip
    int tail_skip = 0;
    uint64_t tail_skipped_pairs = 0;
    // opt-in VRAM-resident router prior (Addendum #520: --route-prior <lambda> / STRATA_ROUTE_PRIOR; 0.0f = OFF / 0-ULP stock)
    float route_prior = 0.0f;

    // DFly2 hook: the top-index_topk key lists of target layers 25,29,33,37,41 for the last (up to 16) rows of the most recent forward chunk (hy4_dfly2.hip.h reads them)
    bool dfly_cap = false;
    int32_t *dkeys[5] = {}, *dnkc[5] = {};  // [16][index_topk], [16]
    int cap_p0 = -1, cap_rows = 0;
    bool cap_list[5] = {};
    static int dfly_slot(int il) { return il == 25 ? 0 : il == 29 ? 1 : il == 33 ? 2 : il == 37 ? 3 : il == 41 ? 4 : -1; }
    void dfly_capture_alloc() {
        for (int d = 0; d < 5; ++d) {
            if (!dkeys[d]) {
                dkeys[d] = dalloc<int32_t>((size_t)16 * (index_topk + 8));
                dnkc[d] = dalloc<int32_t>(16);
            }
        }
        dfly_cap = true;
    }
    void dfly_capture(int il, int p0, int T, bool use_list) {
        const int d = dfly_slot(il);
        if (d < 0) return;
        const int nr = std::min(T, 16), r0 = T - nr;
        cap_p0 = p0 + r0;
        cap_rows = nr;
        cap_list[d] = use_list;
        if (use_list) {
            if (capturing) {
                const int n_el = nr * index_topk;
                hipLaunchKernelGGL(k_dfly_cap_copy, dim3((n_el + 255) / 256), dim3(256), 0, st,
                                   dkeys[d], keys + (size_t)r0 * index_topk, n_el, dnkc[d], nkeys + r0, nr);
            } else {
                HCK(hipMemcpyAsync(dkeys[d], keys + (size_t)r0 * index_topk, (size_t)nr * index_topk * 4, hipMemcpyDeviceToDevice, st));
                HCK(hipMemcpyAsync(dnkc[d], nkeys + r0, (size_t)nr * 4, hipMemcpyDeviceToDevice, st));
            }
        }
    }

    // hybrid placement: tier-2 experts live in host RAM and are computed by hy4_cpu_experts while the GPU runs the shared experts and the VRAM-resident experts
    CpuExperts cpu;
    bool hyb = false, has_cold = false;
    std::vector<uint8_t> cold_flag, h_use;  // [41*512] cold experts by (layer, id); [Tc*16] per-pair "computed by the CPU" flags of a prefill chunk
    float *h_z = nullptr, *h_w = nullptr, *h_zcpu = nullptr, *d_zcpu = nullptr;
    int32_t* h_idx = nullptr;
    uint32_t *d_hyb_pack = nullptr, *h_hyb_pack = nullptr;  // packed [z_f | moe_idx | moe_w] for 1x D2H/layer when T <= 16
    hipEvent_t ev_hyb = nullptr;
    // prefill streaming of the CPU-tier experts: for chunks of >= pf_min_T tokens the experts of a layer are DMA'd from the host arena into alternating device scratch buffers
    // while attention / earlier groups compute. When whole-arena hipHostRegister fails (Windows WDDM or ulimit -l containers) or HY4_PF_BOUNCE=1, a 2 x 256 MiB pinned host
    // bounce ring filled by parallel memcpy threads feeds st2 hipMemcpyAsync. For medium chunks (pf_min_T <= T < pf_gather_max_T), only active experts (cnt[e] > 0) are gathered!
    struct PfRun {
        const uint8_t* host = nullptr;
        size_t dev_off = 0, bytes = 0;
        bool pinned = false;
        int pin_reg = -1;
        bool from_disk = false;
        uint64_t g_off = 0, u_off = 0, d_off = 0;
        uint32_t g_b = 0, u_b = 0, d_b = 0;
    };
    struct PfGroup {
        std::vector<PfRun> runs;
        std::vector<std::pair<int, size_t>> exp_offs;  // Wave 4E: (expert_id, dev_off in d_scratch[b]) for 640 GB/s D2D vcache promotion
        size_t total_bytes = 0;
        int dma_seq = -1;
        bool needs_bounce = false;
        bool has_disk = false;
        ExpertDev* table = nullptr;
    };
    std::vector<std::vector<PfGroup>> pf_groups;  // [41 MoE layers][groups]
    std::vector<const PfGroup*> pf_dma_groups;    // [pf_ndma] indexed by dma_seq
    std::vector<int> pf_layer_first_dma;          // first dma_seq for layer l (or next layer's if layer l is VRAM-only)
    int pf_ndma = 0, pf_nbuf = 1, pf_next_copy = 0, pf_next_comp = 0;
    size_t pf_cap = 0;
    uint8_t* d_scratch[2] = {nullptr, nullptr};
    uint8_t* h_bounce[2] = {nullptr, nullptr};    // 2 x cap pinned host bounce ring (used when arena is not pinned or partially pinned)
    ExpertDev* d_pf_dyn_table[2] = {nullptr, nullptr};
    ExpertDev* h_pf_dyn_table[2] = {nullptr, nullptr};  // persistent pinned host mirror for pf_use_gather async H2D
    bool pf_bounce = false;
    const uint8_t *pf_pin_lo = nullptr, *pf_pin_hi = nullptr;  // contiguous registered host prefix [pf_pin_lo, pf_pin_hi)
    int pf_pin_region(const uint8_t* p, size_t n) const {
        if (!pf_pin_lo) return -1;
        const uintptr_t a = (uintptr_t)p, b = a + n;
        for (size_t i = 0; i < pf_pinned_regs.size(); ++i) {
            const uintptr_t r0 = (uintptr_t)pf_pinned_regs[i].first;
            const uintptr_t r1 = r0 + pf_pinned_regs[i].second;
            if (a >= r0 && b <= r1) return (int)i;
        }
        return -1;
    }
    bool pf_is_pinned(const uint8_t* p, size_t n) const { return pf_pin_region(p, n) >= 0; }
    int pf_packed_seq[2] = {-1, -1};
    bool ev_pf_copy_set[2] = {false, false};
    // Persistent worker pool for zero-overhead parallel DDR5 -> pinned bounce-ring packing (zero std::thread spawns per chunk!)
    struct PfPackPool {
        static constexpr int NW = 8;
        std::mutex mu;
        std::condition_variable cv_work, cv_done;
        std::thread th[NW];
        bool started = false, stop = false;
        int gen = 0, done_cnt = 0;
        uint8_t* dst = nullptr;
        const PfGroup* cur_G = nullptr;
        hipEvent_t wait_ev = nullptr;
        bool busy = false;
        int active_buf = -1;
        std::string disk_path;
        std::atomic<size_t> next_run{0};
        void start() {
            if (started) return;
            started = true;
            for (int t = 0; t < NW; ++t) {
                th[t] = std::thread([this, t]() {
                    int my_gen = 0;
                    AlignedFile df;
                    bool df_open = false;
                    for (;;) {
                        const PfGroup* G = nullptr;
                        uint8_t* d = nullptr;
                        hipEvent_t ev = nullptr;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                            if (stop) return;
                            my_gen = gen;
                            G = cur_G;
                            d = dst;
                            ev = wait_ev;
                        }
                        if (ev) HCK(hipEventSynchronize(ev));
                        if (G && !G->runs.empty()) {
                            if (G->has_disk) {
                                if (!df_open && !disk_path.empty()) {
                                    df_open = df.open(disk_path, false);
                                    if (df_open) df.set_drop_cache(true);
                                }
                                const size_t nr = G->runs.size();
                                for (;;) {
                                    const size_t ri = next_run.fetch_add(1, std::memory_order_relaxed);
                                    if (ri >= nr) break;
                                    const PfRun& r = G->runs[ri];
                                    if (r.pinned) continue;
                                    if (r.from_disk) {
                                        if (df_open) {
                                            uint8_t* out = d + r.dev_off;
                                            (void)df.read_at(r.g_off, out, r.g_b);
                                            (void)df.read_at(r.u_off, out + r.g_b, r.u_b);
                                            (void)df.read_at(r.d_off, out + r.g_b + r.u_b, r.d_b);
                                        }
                                    } else {
                                        std::memcpy(d + r.dev_off, r.host, r.bytes);
                                    }
                                }
                            } else {
                                const size_t lo = (G->total_bytes * (size_t)t) / (size_t)NW;
                                const size_t hi = (G->total_bytes * (size_t)(t + 1)) / (size_t)NW;
                                for (const PfRun& r : G->runs) {
                                    if (r.pinned) continue;
                                    const size_t r0 = r.dev_off, r1 = r.dev_off + r.bytes;
                                    const size_t a = std::max(r0, lo), z = std::min(r1, hi);
                                    if (a < z) std::memcpy(d + a, r.host + (a - r0), z - a);
                                }
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (++done_cnt == NW) {
                                busy = false;
                                cv_done.notify_all();
                            }
                        }
                    }
                });
            }
        }
        void kick(int b, uint8_t* d, const PfGroup* G, hipEvent_t ev) {
            if (!started) start();
            wait();
            std::lock_guard<std::mutex> lk(mu);
            dst = d; cur_G = G; wait_ev = ev; active_buf = b;
            next_run.store(0, std::memory_order_relaxed);
            done_cnt = 0; busy = true; ++gen;
            cv_work.notify_all();
        }
        void wait() {
            if (!started) return;
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return !busy; });
        }
        void shutdown() {
            if (!started) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
                cv_work.notify_all();
            }
            for (int t = 0; t < NW; ++t) if (th[t].joinable()) th[t].join();
            started = false;
        }
        ~PfPackPool() { shutdown(); }
    } pf_pool;
    hipStream_t st2 = nullptr;
    hipStream_t st_vprom = nullptr;  // dedicated stream for async vcache H2D promotions so they never block st2 PCIe miss-sharing DMAs
    hipEvent_t ev_pf_copy[2] = {nullptr, nullptr}, ev_pf_done[2] = {nullptr, nullptr};
    bool ev_pf_done_set[2] = {false, false};
    bool d_zcpu_dirty = true;
    bool pf_stream = false;
    int pf_min_T = 128;
    int pf_gather_max_T = 512;  // below 512, gather only active experts; at/above 512 (>=99.99% hit), stream full layer overlapped with attention
    ExpertDev* d_pf_tables = nullptr;
    size_t d_pf_tables_cap = 0;
    ExpertDev* d_pf_gpu_masks = nullptr;  // [41*512] pad=0 iff expert runs on GPU0 in any pf_group (for single rank-order k_moe_reduce)
    bool pf_streams_cold = false;         // stream GGUF tier-3 NVMe experts directly into h_bounce -> GPU in prefill (0 CPU MoE compute!)
    bool pf_swap_capped = false;          // true when Linux VmSwap guard capped CpuExperts RAM (skip hipHostRegister to avoid re-swapping)
    // Wave-2 1-Pass 8K Layer-Major Superchunk reusable device state (allocated lazily when T_rem > Tc on discrete hybrid GPUs)
    int sc_cap = 0;
    float *sc_x = nullptr, *sc_post = nullptr, *sc_w = nullptr;
    __half *sc_cur_h = nullptr, *sc_z_h = nullptr;
    double *sc_zout_d = nullptr;
    int32_t *sc_idx = nullptr;
    void sc_free() {
        if (sc_x) { (void)hipFree(sc_x); sc_x = nullptr; }
        if (sc_cur_h) { (void)hipFree(sc_cur_h); sc_cur_h = nullptr; }
        if (sc_z_h) { (void)hipFree(sc_z_h); sc_z_h = nullptr; }
        if (sc_zout_d) { (void)hipFree(sc_zout_d); sc_zout_d = nullptr; }
        if (sc_post) { (void)hipFree(sc_post); sc_post = nullptr; }
        if (sc_idx) { (void)hipFree(sc_idx); sc_idx = nullptr; }
        if (sc_w) { (void)hipFree(sc_w); sc_w = nullptr; }
        sc_cap = 0;
    }
    bool sc_ensure(int T_need) {
        if (T_need <= sc_cap) return true;
        sc_free();
        auto try_alloc = [&](void** p, size_t bytes) -> bool {
            if (hipMalloc(p, bytes) != hipSuccess) { (void)hipGetLastError(); *p = nullptr; return false; }
            return true;
        };
        if (!try_alloc((void**)&sc_x,      (size_t)T_need * 4 * HID * sizeof(float)) ||
            !try_alloc((void**)&sc_cur_h,  (size_t)T_need * HID * sizeof(__half)) ||
            !try_alloc((void**)&sc_z_h,    (size_t)T_need * 1536 * sizeof(__half)) ||
            !try_alloc((void**)&sc_zout_d, (size_t)T_need * 1536 * sizeof(double)) ||
            !try_alloc((void**)&sc_post,   (size_t)T_need * 4 * sizeof(float)) ||
            !try_alloc((void**)&sc_idx,    (size_t)T_need * 16 * sizeof(int32_t)) ||
            !try_alloc((void**)&sc_w,      (size_t)T_need * 16 * sizeof(float))) {
            sc_free();
            return false;
        }
        sc_cap = T_need;
        return true;
    }
    uint64_t vcache_ver = 1, pf_vcache_ver = 0;
    double pf_cpu_frac = 0.0;
    bool has_pf_cpu = false;
    std::vector<uint8_t> pf_cpu_flag;
    // Simultaneous zero-copy PCIe H2D GPU miss-sharing + CPU pool during decode/verify (T <= 8, reuses d_scratch[0..1] + st2 at zero extra VRAM!)
    // A5 + #636: Only zero-copy pinned experts stream to GPU in auto mode (never bounce-memcpy in decode!); T=1 snaps to 1.0 if GPU>=1.6x CPU else 0.0; T>=2 balances GPU/(GPU+CPU).
    double dec_pcie_share = -1.0;  // -1 = auto, 0 = off, (0..1] = fixed share of missed experts to GPU over PCIe
    double dec_pcie_auto_pinned[9] = {0.0, 0.50, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60};
    double dec_pcie_auto_bounce[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double dec_pcie_gbps_ema = 18.0;
    double dec_cpu_gbps_ema = 14.0;
    struct DecCal {
        double gpu_ms_acc = 0.0, cpu_ms_acc = 0.0;
        uint64_t gpu_exp_acc = 0, cpu_exp_acc = 0, gpu_bytes_acc = 0;
        int samples = 0;
        double share = -1.0;
        bool calibrated = false;
    };
    DecCal dec_cal[2];  // [0]: T == 1, [1]: T >= 2 (bandwidth-calibrated from measured H2D+GEMM vs CPU pool rate)
    hipEvent_t ev_cal_a = nullptr, ev_cal_b = nullptr, ev_cal_c = nullptr, ev_cal_d = nullptr;
    bool cal_ev_inflight = false;
    int cal_ev_bucket = 0;
    int cal_ev_ngpu = 0;
    uint64_t cal_ev_bytes = 0;
    double cal_ev_pack_ms = 0.0;
    bool cal_ev_split = false;
    int dec_pcie_min_cnt = 1;
    uint64_t dec_pcie_gpu_experts = 0, dec_pcie_cpu_experts = 0, dec_pcie_bytes = 0, vc_d2d_promotes = 0;
    int vc_scan_cursor = 0;
    int32_t prev_cpu_miss[41][64] = {};
    int prev_cpu_miss_n[41] = {};
    bool pf_active(int T) const { return pf_stream && T >= pf_min_T; }
    bool pf_use_gather(int T) const { return pf_stream && !(pf_streams_cold && has_cold) && T >= pf_min_T && T < pf_gather_max_T && (!pf_bounce || h_bounce[0] != nullptr); }
    std::vector<std::pair<void*, size_t>> pf_pinned_regs;  // L1: registered host arena spans to unregister cleanly in ~Runner()
    std::vector<void*> kv_host_ptrs;                       // L3: pinned host KV/IndexPool buffers from kv_spill_to_host()

    void pf_pack_kick(int k) {
        if (!pf_bounce || k < 0 || k >= pf_ndma) return;
        const PfGroup* G = pf_dma_groups[k];
        if (!G || !G->needs_bounce) return;
        const int b = k % pf_nbuf;
        if (pf_packed_seq[b] == k) return;
        pf_packed_seq[b] = k;
        pf_pool.kick(b, h_bounce[b], G, ev_pf_copy_set[b] ? ev_pf_copy[b] : nullptr);
    }
    void pf_build_groups(bool log_init = false) {
        if (!pf_cap) return;
        pf_pool.wait();
        if (st2) HCK(hipStreamSynchronize(st2));
        auto al = [](size_t x) { return (x + 4095) & ~(size_t)4095; };
        const size_t cap = pf_cap;
        pf_groups.assign(41, {});
        pf_layer_first_dma.assign(41, 0);
        pf_cpu_flag.assign(41 * 512, 0);
        has_pf_cpu = false;
        std::vector<ExpertDev> all;
        std::vector<std::vector<std::vector<int>>> gexp(41);
        int dma_seq = 0, total_groups = 0;
        size_t skipped_vcache = 0, total_dma_bytes = 0, pinned_dma_bytes = 0, disk_dma_bytes = 0, maxb = 0;
        for (int l = 0; l < 41; ++l) {
            std::vector<std::pair<const uint8_t*, int>> lay;
            std::vector<std::pair<uint64_t, int>> lay_disk;
            lay.reserve(512);
            bool has_vram_gpu0 = false;
            for (int e = 0; e < 512; ++e) {
                const int gi = l * 512 + e;
                const bool in_vc = gi < (int)vram_flag.size() && vram_flag[gi];
                const bool on_gpu0 = (gi >= (int)vowner_gpu.size()) || (vowner_gpu[gi] == 0);
                if ((in_vc && on_gpu0) || g.experts[gi].tier < 2) has_vram_gpu0 = true;
                if (g.experts[gi].tier == 3 && pf_streams_cold && g.is_gguf && gi < (int)g.gguf_expert_locs.size()) {
                    if (in_vc) { ++skipped_vcache; continue; }
                    lay_disk.push_back({g.gguf_expert_locs[(size_t)gi].gate_off, e});
                    continue;
                }
                if (g.experts[gi].tier != 2 || !cpu.resident(l, e)) continue;
                if (in_vc) {
                    ++skipped_vcache;  // Already resident in AdaptiveExpertCache -> run directly from VRAM in group 0!
                    continue;
                }
                CpuExpertView vw = cpu.view(l, e);
                if (vw.body) lay.push_back({vw.body, e});
            }
            // Optional CPU/GPU parallel prefill split (HY4_PF_CPU_FRAC): peel coldest subset to CPU while PCIe+GPU runs
            if (pf_cpu_frac > 0.001 && lay.size() > 8) {
                std::sort(lay.begin(), lay.end(), [&](const auto& a, const auto& b) {
                    const int ra = (int)g.expert_rank.size() > l * 512 + a.second ? g.expert_rank[l * 512 + a.second] : a.second;
                    const int rb = (int)g.expert_rank.size() > l * 512 + b.second ? g.expert_rank[l * 512 + b.second] : b.second;
                    return ra < rb;
                });
                const size_t n_cpu = std::min(lay.size() - 1, (size_t)(lay.size() * pf_cpu_frac));
                for (size_t k = lay.size() - n_cpu; k < lay.size(); ++k) {
                    pf_cpu_flag[l * 512 + lay[k].second] = 1;
                    has_pf_cpu = true;
                }
                lay.resize(lay.size() - n_cpu);
            }
            std::sort(lay.begin(), lay.end());
            std::sort(lay_disk.begin(), lay_disk.end());
            pf_layer_first_dma[l] = dma_seq;
            // Dedicated Group 0 for GPU0 VRAM/vcache experts (runs with ZERO H2D wait while st2 streams cold groups!)
            if (has_vram_gpu0 || (lay.empty() && lay_disk.empty())) {
                pf_groups[l].emplace_back();
                pf_groups[l].back().dma_seq = -1;
                gexp[l].emplace_back();
            }
            if (!lay.empty() || !lay_disk.empty()) {
                pf_groups[l].emplace_back();
                gexp[l].emplace_back();
                size_t off = 0, lbytes = 0;
                for (auto& pe : lay) {
                    CpuExpertView vw = cpu.view(l, pe.second);
                    const size_t sz = al(vw.body_bytes);
                    const int preg = pf_pin_region(pe.first, sz);
                    const bool is_pin = (preg >= 0);
                    lbytes += sz;
                    if (is_pin) pinned_dma_bytes += sz;
                    if (off + sz > cap && off > 0) {
                        pf_groups[l].back().total_bytes = off;
                        pf_groups[l].back().dma_seq = dma_seq++;
                        pf_groups[l].emplace_back();
                        gexp[l].emplace_back();
                        off = 0;
                    }
                    PfGroup& G = pf_groups[l].back();
                    if (!is_pin) G.needs_bounce = true;
                    // Never coalesce across distinct hipHostRegister chunks (ROCm/KFD rejects cross-region hipMemcpyAsync!)
                    if (!G.runs.empty() && !G.runs.back().from_disk && G.runs.back().pinned == is_pin && G.runs.back().pin_reg == preg &&
                        G.runs.back().host + G.runs.back().bytes == pe.first) G.runs.back().bytes += sz;
                    else {
                        PfRun r{}; r.host = pe.first; r.dev_off = off; r.bytes = sz; r.pinned = is_pin; r.pin_reg = preg;
                        G.runs.push_back(r);
                    }
                    G.exp_offs.push_back({pe.second, off});
                    gexp[l].back().push_back(pe.second);
                    off += sz;
                }
                for (auto& pe : lay_disk) {
                    const GgufExpertLoc& loc = g.gguf_expert_locs[(size_t)l * 512 + (size_t)pe.second];
                    const size_t body_b = (size_t)loc.gate_bytes + (size_t)loc.up_bytes + (size_t)loc.down_bytes;
                    const size_t sz = al(body_b);
                    lbytes += sz;
                    disk_dma_bytes += sz;
                    if (off + sz > cap && off > 0) {
                        pf_groups[l].back().total_bytes = off;
                        pf_groups[l].back().dma_seq = dma_seq++;
                        pf_groups[l].emplace_back();
                        gexp[l].emplace_back();
                        off = 0;
                    }
                    PfGroup& G = pf_groups[l].back();
                    G.needs_bounce = true;
                    G.has_disk = true;
                    PfRun r{};
                    r.dev_off = off; r.bytes = sz; r.from_disk = true;
                    r.g_off = loc.gate_off; r.u_off = loc.up_off; r.d_off = loc.down_off;
                    r.g_b = loc.gate_bytes; r.u_b = loc.up_bytes; r.d_b = loc.down_bytes;
                    G.runs.push_back(r);
                    gexp[l].back().push_back(pe.second);
                    off += sz;
                }
                pf_groups[l].back().total_bytes = off;
                pf_groups[l].back().dma_seq = dma_seq++;
                total_dma_bytes += lbytes;
                maxb = std::max(maxb, lbytes);
            }
            total_groups += (int)pf_groups[l].size();
        }
        pf_ndma = dma_seq;
        pf_dma_groups.assign((size_t)pf_ndma, nullptr);
        for (int l = 0; l < 41; ++l)
            for (const PfGroup& G : pf_groups[l])
                if (G.dma_seq >= 0) pf_dma_groups[(size_t)G.dma_seq] = &G;
        all.reserve((size_t)total_groups * 512);
        std::vector<ExpertDev> gpu_masks((size_t)41 * 512);
        for (int l = 0; l < 41; ++l) {
            for (int e = 0; e < 512; ++e) {
                const int idx = l * 512 + e;
                gpu_masks[(size_t)idx] = h_experts[idx];
                gpu_masks[(size_t)idx].pad = 1;
            }
            for (size_t gi = 0; gi < pf_groups[l].size(); ++gi) {
                const int k = pf_groups[l][gi].dma_seq;
                const int b = (k >= 0) ? (k % pf_nbuf) : 0;
                std::vector<ExpertDev> hp(512);
                std::vector<char> in_group(512, 0);
                std::vector<size_t> eoff(512, 0);
                size_t off = 0;
                for (int e : gexp[l][gi]) {
                    size_t body_b = 0;
                    const int idx = l * 512 + e;
                    if (g.experts[idx].tier == 3 && pf_streams_cold && g.is_gguf) {
                        const GgufExpertLoc& loc = g.gguf_expert_locs[(size_t)idx];
                        body_b = (size_t)loc.gate_bytes + (size_t)loc.up_bytes + (size_t)loc.down_bytes;
                    } else {
                        body_b = cpu.view(l, e).body_bytes;
                    }
                    in_group[e] = 1;
                    eoff[e] = off;
                    off += al(body_b);
                }
                for (int e = 0; e < 512; ++e) {
                    const int idx = l * 512 + e;
                    const ExpertRef& er = g.experts[idx];
                    if (idx < (int)vram_flag.size() && vram_flag[idx]) {
                        hp[e] = h_experts[idx];
                        const bool on_gpu0 = (idx >= (int)vowner_gpu.size()) || (vowner_gpu[idx] == 0);
                        hp[e].pad = (gi == 0 && on_gpu0) ? 0 : 1;  // static VRAM or GPU0 vcache runs once in group 0 (0 H2D wait!)
                        if (on_gpu0) gpu_masks[(size_t)idx].pad = 0;
                    } else if ((er.tier == 3 && !pf_streams_cold) || er.tier == 4 || pf_cpu_flag[idx]) {
                        hp[e].body_off = 0;
                        hp[e].dn_off = er.dn_off;
                        hp[e].gu_code = er.gu_code;
                        hp[e].dn_code = er.dn_code;
                        hp[e].pad = 1;  // cold SSD (non-streamed), peer GPU, or parallel CPU-split expert
                        hp[e].up_code = er.up_code;
                    } else if (er.tier == 2 || (er.tier == 3 && pf_streams_cold)) {
                        hp[e].dn_off = er.dn_off;
                        hp[e].gu_code = er.gu_code;
                        hp[e].dn_code = er.dn_code;
                        hp[e].up_code = er.up_code;
                        if (in_group[e]) {
                            hp[e].body_off = (uint64_t)(uintptr_t)(d_scratch[b] + eoff[e]) - (uint64_t)(uintptr_t)g.d_sec4;
                            hp[e].pad = 0;
                            gpu_masks[(size_t)idx].pad = 0;
                        } else {
                            hp[e].body_off = 0;
                            hp[e].pad = 1;
                        }
                    } else {
                        hp[e] = h_experts[idx];
                        hp[e].pad = (gi == 0) ? 0 : 1;
                        gpu_masks[(size_t)idx].pad = 0;
                    }
                }
                all.insert(all.end(), hp.begin(), hp.end());
            }
        }
        if (all.size() > d_pf_tables_cap) {
            if (d_pf_tables) HCK(hipFree(d_pf_tables));
            d_pf_tables_cap = std::max(all.size(), (size_t)41 * 12 * 512);
            d_pf_tables = dalloc<ExpertDev>(d_pf_tables_cap);
        }
        HCK(hipMemcpy(d_pf_tables, all.data(), all.size() * sizeof(ExpertDev), hipMemcpyHostToDevice));
        if (!d_pf_gpu_masks) d_pf_gpu_masks = dalloc<ExpertDev>((size_t)41 * 512);
        HCK(hipMemcpy(d_pf_gpu_masks, gpu_masks.data(), gpu_masks.size() * sizeof(ExpertDev), hipMemcpyHostToDevice));
        {
            size_t idx = 0;
            for (int l = 0; l < 41; ++l)
                for (size_t gi = 0; gi < pf_groups[l].size(); ++gi) pf_groups[l][gi].table = d_pf_tables + 512 * idx++;
        }
        pf_vcache_ver = vcache_ver;
        if (log_init) {
            const char* pmode = !pf_bounce ? "arena pinned" : (pf_pin_lo ? "partial pinned + bounce" : "pinned bounce ring");
            const double pin_pct = total_dma_bytes > 0 ? (100.0 * (double)pinned_dma_bytes / (double)total_dma_bytes) : 100.0;
            fprintf(stderr, "[hybrid] prefill streaming on (%s, %.0f%% zero-copy%s): %d buffer(s) of %.0f MiB, %d dma groups (%d total w/ vram-split) for 41 layers (%.2f GB/pass [%.2f GB NVMe], skipped %zu vcache experts, cpu_frac=%.2f, largest %.2f GB), active for T >= %d (gather < %d)\n",
                    pmode, pin_pct, pf_streams_cold ? ", +nvme-gpu" : "", pf_nbuf, cap / 1048576.0, pf_ndma, total_groups, total_dma_bytes / 1e9, disk_dma_bytes / 1e9, skipped_vcache, pf_cpu_frac, maxb / 1e9, pf_min_T, pf_gather_max_T);
        }
    }
    void pf_init() {
        auto al = [](size_t x) { return (x + 4095) & ~(size_t)4095; };
        size_t maxb = 0;
        const uint8_t *lo = nullptr, *hi = nullptr;
        for (int l = 0; l < 41; ++l) {
            size_t tot_l = 0;
            for (int e = 0; e < 512; ++e) {
                CpuExpertView vw = cpu.view(l, e);
                if (vw.body) {
                    const size_t sz = al(vw.body_bytes);
                    tot_l += sz;
                    if (!lo || vw.body < lo) lo = vw.body;
                    if (!hi || vw.body + sz > hi) hi = vw.body + sz;
                }
            }
            maxb = std::max(maxb, tot_l);
        }
        if (!maxb) return;
        bool pinned_arena = false;
        const size_t arena_span = (size_t)(hi - lo);
        const char* b_env = getenv("HY4_PF_BOUNCE");
        const bool force_bounce = b_env && atoi(b_env) != 0;
        const bool force_arena  = b_env && atoi(b_env) == 0;
        // F7 + A1 + A10 (#9503): Linux pinned-RAM rule (70% RAM / 12 GiB free, safely bounded by cgroup & AMDGPU TTM)
        // and chunked <= 2 GiB expert-boundary-snapped hipHostRegister from the VERY FIRST try!
        const double ram_bytes = ram_limit_gb() * 1073741824.0;
#ifdef _WIN32
        const size_t pin_budget = (ram_bytes > 12.0 * 1073741824.0)
            ? (size_t)std::max(0.0, std::min(0.45 * ram_bytes, ram_bytes - 10.0 * 1073741824.0)) : 0;
#else
        uint64_t ttm_budget = (uint64_t)std::max(0.0, 0.70 * ram_bytes);
#if !defined(HY4_CUDA) || !HY4_CUDA
        {
            std::ifstream tf("/sys/module/ttm/parameters/pages_limit");
            uint64_t ttm_pages = 0;
            if (tf >> ttm_pages && ttm_pages > 0) {
                const uint64_t ttm_bytes = ttm_pages * 4096ull;
                const uint64_t ttm_safe = (uint64_t)((double)ttm_bytes * 0.88);
                const uint64_t ttm_res  = (uint64_t)2ull << 30;
                ttm_budget = (ttm_safe > ttm_res) ? (ttm_safe - ttm_res) : 0;
            }
        }
        const double ram_cap_f = std::max(0.0, std::min(0.70 * ram_bytes, ram_bytes - 12.0 * 1073741824.0));
#else
        const uint64_t pin_cap = kv_host_pin_ceiling_bytes();
        const uint64_t pin_headroom = (uint64_t)4ull << 30;
        ttm_budget = (pin_cap > pin_headroom) ? (pin_cap - pin_headroom) : 0;
        const double ram_cap_f = std::max(0.0, std::min(0.80 * ram_bytes, ram_bytes - 8.0 * 1073741824.0));
#endif
        const size_t pin_budget = pf_swap_capped ? 0 : (size_t)std::min<double>((double)ttm_budget, ram_cap_f);
#endif
        pf_streams_cold = (g.is_gguf && has_cold && (!getenv("HY4_PF_SSD_STREAM") || atoi(getenv("HY4_PF_SSD_STREAM")) != 0));
        if (pf_streams_cold) pf_pool.disk_path = g.path;
        pf_pin_lo = nullptr;
        pf_pin_hi = nullptr;
        if (!force_bounce && (force_arena || pin_budget >= ((size_t)2ull << 30)) && arena_span > 0) {
            // Collect sorted resident CPU expert spans so every <= 2 GiB hipHostRegister chunk snaps cleanly to expert boundaries
            // (no expert ever straddles two distinct KFD userptr regions, and we NEVER issue one giant > 2 GiB call first - #9503!).
            std::vector<std::pair<uintptr_t, uintptr_t>> espans;
            espans.reserve(41 * 512);
            for (int l = 0; l < 41; ++l) {
                for (int e = 0; e < 512; ++e) {
                    CpuExpertView vw = cpu.view(l, e);
                    if (vw.body) {
                        const uintptr_t s0 = ((uintptr_t)vw.body) & ~(uintptr_t)4095u;
                        const uintptr_t s1 = (((uintptr_t)vw.body + al(vw.body_bytes)) + 4095u) & ~(uintptr_t)4095u;
                        espans.push_back({s0, s1});
                    }
                }
            }
            std::sort(espans.begin(), espans.end());
            constexpr size_t kRegChunk = (size_t)2ull << 30;
            const uintptr_t p0 = ((uintptr_t)lo) & ~(uintptr_t)4095u;
            const uintptr_t p1 = (((uintptr_t)hi) + 4095u) & ~(uintptr_t)4095u;
            const bool want_full = force_arena || (arena_span <= pin_budget);
            const size_t max_reg = want_full ? (size_t)(p1 - p0) : std::min<size_t>((size_t)(p1 - p0), pin_budget & ~(size_t)4095u);
            uintptr_t reg_end = p0;
            size_t total_reg = 0;
            size_t ei = 0;
            while (ei < espans.size() && total_reg < max_reg) {
                const uintptr_t c_lo = espans[ei].first;
                uintptr_t c_hi = espans[ei].second;
                if ((size_t)(c_hi - c_lo) > max_reg - total_reg) break;
                ++ei;
                while (ei < espans.size()) {
                    const uintptr_t next_hi = std::max(c_hi, espans[ei].second);
                    const size_t next_len = (size_t)(next_hi - c_lo);
                    if (next_len > kRegChunk || total_reg + next_len > max_reg) break;
                    c_hi = next_hi;
                    ++ei;
                }
                const size_t len = (size_t)(c_hi - c_lo);
                if (len == 0) continue;
                if (hipHostRegister((void*)c_lo, len, 0) == hipSuccess) {
                    pf_pinned_regs.push_back({(void*)c_lo, len});
                    reg_end = std::max(reg_end, c_hi);
                    total_reg += len;
                } else {
                    (void)hipGetLastError();
                    break;
                }
            }
            if (!pf_pinned_regs.empty()) {
                pf_pin_lo = (const uint8_t*)pf_pinned_regs.front().first;
                pf_pin_hi = (const uint8_t*)reg_end;
                if (reg_end >= p1) pinned_arena = true;
                fprintf(stderr, "[hybrid] pinned host expert arena: %.2f / %.2f GB in %zu chunk(s) (<=2 GiB/chunk, budget=%.2f GB, full=%d)\n",
                        total_reg / 1e9, arena_span / 1e9, pf_pinned_regs.size(), pin_budget / 1e9, (int)pinned_arena);
            }
        }
        pf_bounce = !pinned_arena || pf_streams_cold;
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
#ifdef _WIN32
        const size_t margin = (size_t)(tot <= (10ull << 30) ? 512 : 832) << 20, tables_est = (size_t)41 * 16 * 8192;
#else
        const size_t margin = (size_t)(tot <= (10ull << 30) ? 200 : 320) << 20, tables_est = (size_t)41 * 16 * 8192;
#endif
        const size_t def_cap_mb = (tot >= (24ull << 30)) ? 640 : (tot >= (20ull << 30) ? 384 : (tot >= (14ull << 30) ? 256 : (tot >= (9ull << 30) ? 160 : 96)));
        const size_t cap_limit = getenv("HY4_PF_BUF_MB") ? ((size_t)std::max(64, atoi(getenv("HY4_PF_BUF_MB"))) << 20) : (def_cap_mb << 20);
        const size_t want_fr = margin + tables_est + 2 * cap_limit;
        if (fr < want_fr && vcache_nslots > 1) {
            vcache_release_vram(want_fr);
            gpu_mem_avail(fr, tot);
        }
        size_t avail = fr > margin + tables_est ? fr - margin - tables_est : 0;
        size_t cap;
        if (!pf_bounce && avail >= maxb && tot >= (48ull << 30)) { pf_nbuf = 1; cap = maxb; }
        else { pf_nbuf = 2; cap = std::min(cap_limit, (avail / 2) & ~(size_t)4095); }
        if (cap < ((size_t)64 << 20)) {
            fprintf(stderr, "[hybrid] prefill streaming disabled: no room for a scratch buffer (free %.2f GB, layer %.2f GB)\n", fr / 1e9, maxb / 1e9);
            return;
        }
        pf_cap = cap;
        // L1: Only allocate pinned bounce buffers when !pinned_arena (pf_bounce == true);
        // when the host expert arena is pinned, zero-copy DMA reads directly from vw.body saving 512 MiB pinned RAM!
        if (pf_bounce) {
            bool bounce_ok = true;
            while (cap >= ((size_t)64 << 20)) {
                bounce_ok = true;
                for (int b = 0; b < pf_nbuf; ++b) {
                    if (hipHostMalloc((void**)&h_bounce[b], cap, hipHostMallocDefault) != hipSuccess) {
                        (void)hipGetLastError();
                        for (int j = 0; j < b; ++j) { hipHostFree(h_bounce[j]); h_bounce[j] = nullptr; }
                        bounce_ok = false;
                        break;
                    }
                }
                if (bounce_ok) break;
                cap = (cap / 2) & ~(size_t)4095;
            }
            if (!bounce_ok) {
                fprintf(stderr, "[hybrid] prefill streaming disabled: cannot allocate %d x %.0f MiB pinned bounce ring (WDDM/commit limit)\n", pf_nbuf, pf_cap / 1048576.0);
                return;
            }
        }
        pf_cap = cap;
        for (int b = 0; b < pf_nbuf; ++b) {
            d_scratch[b] = dalloc<uint8_t>(cap);
            d_pf_dyn_table[b] = dalloc<ExpertDev>(512);
            HCK(hipHostMalloc((void**)&h_pf_dyn_table[b], 512 * sizeof(ExpertDev), hipHostMallocDefault));
        }
        if (!st2) HCK(hipStreamCreate(&st2));
        if (!st_vprom) HCK(hipStreamCreate(&st_vprom));
        for (int b = 0; b < 2; ++b) {
            HCK(hipEventCreateWithFlags(&ev_pf_copy[b], hipEventDisableTiming));
            HCK(hipEventCreateWithFlags(&ev_pf_done[b], hipEventDisableTiming));
        }
        if (!ev_cal_a) {
            HCK(hipEventCreate(&ev_cal_a));
            HCK(hipEventCreate(&ev_cal_b));
            HCK(hipEventCreate(&ev_cal_c));
            HCK(hipEventCreate(&ev_cal_d));
        }
        if (getenv("HY4_PF_MIN_T")) pf_min_T = atoi(getenv("HY4_PF_MIN_T"));
        if (getenv("HY4_PF_GATHER_MAX_T")) pf_gather_max_T = atoi(getenv("HY4_PF_GATHER_MAX_T"));
        if (getenv("HY4_PF_CPU_FRAC")) pf_cpu_frac = std::max(0.0, std::min(0.45, atof(getenv("HY4_PF_CPU_FRAC"))));
        if (getenv("HY4_DEC_PCIE_SHARE")) dec_pcie_share = std::max(0.0, std::min(1.0, atof(getenv("HY4_DEC_PCIE_SHARE"))));
        if (getenv("HY4_DEC_PCIE_MIN_CNT")) dec_pcie_min_cnt = std::max(1, atoi(getenv("HY4_DEC_PCIE_MIN_CNT")));
        pf_stream = true;
        pf_build_groups(true);
    }
    void pf_begin_chunk() {
        if (pf_vcache_ver != vcache_ver) pf_build_groups(false);
        pf_pool.wait();
        for (int b = 0; b < 2; ++b) {
            pf_packed_seq[b] = -1;
            ev_pf_copy_set[b] = false;
        }
        pf_next_copy = 0;
        pf_next_comp = 0;
        pf_layer_d2d_done.assign(41, 0);
    }
    // queue the DMA of dma_seq entries up to `upto` (inclusive) whose scratch buffer is free
    void pf_pump(int upto) {
        while (pf_next_copy <= upto && pf_next_copy < pf_ndma) {
            const int k = pf_next_copy, b = k % pf_nbuf;
            if (k - pf_nbuf >= pf_next_comp) break;
            const PfGroup* G = pf_dma_groups[k];
            if (G->needs_bounce) {
                if (pf_packed_seq[b] != k) pf_pack_kick(k);
                pf_pool.wait();
                if (ev_pf_done_set[b]) HCK(hipStreamWaitEvent(st2, ev_pf_done[b], 0));
                if (!pf_pin_lo) {
                    if (G->total_bytes > 0) HCK(hipMemcpyAsync(d_scratch[b], h_bounce[b], G->total_bytes, hipMemcpyHostToDevice, st2));
                } else {
                    size_t ub_off = 0, ub_len = 0;
                    for (const PfRun& r : G->runs) {
                        if (r.pinned) {
                            if (ub_len > 0) {
                                HCK(hipMemcpyAsync(d_scratch[b] + ub_off, h_bounce[b] + ub_off, ub_len, hipMemcpyHostToDevice, st2));
                                ub_len = 0;
                            }
                            HCK(hipMemcpyAsync(d_scratch[b] + r.dev_off, r.host, r.bytes, hipMemcpyHostToDevice, st2));
                        } else {
                            if (ub_len == 0) { ub_off = r.dev_off; ub_len = r.bytes; }
                            else if (ub_off + ub_len == r.dev_off) { ub_len += r.bytes; }
                            else {
                                HCK(hipMemcpyAsync(d_scratch[b] + ub_off, h_bounce[b] + ub_off, ub_len, hipMemcpyHostToDevice, st2));
                                ub_off = r.dev_off; ub_len = r.bytes;
                            }
                        }
                    }
                    if (ub_len > 0) HCK(hipMemcpyAsync(d_scratch[b] + ub_off, h_bounce[b] + ub_off, ub_len, hipMemcpyHostToDevice, st2));
                }
                HCK(hipEventRecord(ev_pf_copy[b], st2));
                ev_pf_copy_set[b] = true;
            } else {
                if (ev_pf_done_set[b]) HCK(hipStreamWaitEvent(st2, ev_pf_done[b], 0));
                for (const PfRun& r : G->runs) HCK(hipMemcpyAsync(d_scratch[b] + r.dev_off, r.host, r.bytes, hipMemcpyHostToDevice, st2));
                HCK(hipEventRecord(ev_pf_copy[b], st2));
                ev_pf_copy_set[b] = true;
            }
            ++pf_next_copy;
            // lookahead pack of the next bounce-needing buffer while st2 transfers the current one
            if (pf_bounce && pf_nbuf > 1 && pf_next_copy < pf_ndma && (pf_next_copy - pf_nbuf < pf_next_comp) &&
                pf_dma_groups[pf_next_copy]->needs_bounce) pf_pack_kick(pf_next_copy);
        }
    }
    // Non-blocking prefetch helper: queues async H2D DMAs when zero-copy pinned, or kicks async background pack/NVMe read when bounce-buffered (0 main-thread stall before Attention!).
    void pf_prefetch_async(int upto) {
        if (pf_ndma <= 0) return;
        if (!pf_bounce) {
            pf_pump(upto);
        } else if (pf_next_copy <= upto && pf_next_copy < pf_ndma && (pf_next_copy - pf_nbuf < pf_next_comp)) {
            if (pf_dma_groups[pf_next_copy]->needs_bounce) pf_pack_kick(pf_next_copy);
            else pf_pump(pf_next_copy);
        }
    }

    // ---- Adaptive Per-Layer VRAM Expert Cache (online decayed LFU + 4-slot async st2 promotion ring) ----
    // Parameters tuned from real 41-layer SQ-64 traces: core_frac=0 (100% dynamic when RAM allows), decay=0.965, max_swaps=2/layer.
    struct VSlot { int layer = -1, expert = -1; };
    struct VProm {
        uint8_t* h_stg = nullptr;
        hipEvent_t ev_done = nullptr, ev_evict = nullptr;
        bool inflight = false;
        int slot = -1, layer = -1, expert = -1;
    };
    static constexpr int VPROM_RING = 32;
    int vcache_nslots = 0;
    int vcache_target_nslots = 0;     // A3: original dynamic vcache slot budget to reclaim after Vision finishes
    size_t vcache_slot_bytes = 0;
    double vcache_decay = 0.992;      // #636: slower Zipf memory (half-life ~86 tok vs 19 tok) cuts decode evictions 8x!
    int vcache_max_swaps = 2;         // #636: bounded per-layer decode swaps prevent 24B H2D thrash storm
    uint64_t vcache_steps = 0;
    std::vector<VSlot> vslots;
    std::vector<int> vslot_of;        // [41*512]: slot index in [0, gpu_vcache_nslots) or -1
    std::vector<int8_t> vowner_gpu;   // [41*512]: -1 = CPU/SSD, 0 = primary GPU 0, 1..P = peer_runs[vowner-1] (single-owner!)
    std::vector<double> vscore;       // [41*512]: decayed routing score (scaled by vcache_inv_scale)
    std::vector<uint32_t> vc_hits_cnt;// #636: decode routing hit counter per expert for 2-hit admission filter
    std::vector<uint8_t> vram_flag;   // [41*512]: 1 = evaluated on ANY GPU (static or vcache), 0 = evaluated on CPU
    std::vector<uint8_t> v_use_buf;   // [Tc*16]: per-pair CPU mask for CpuExperts::submit
    double vcache_inv_scale = 1.0;
    VProm vprom[VPROM_RING];
    bool vcache_frozen = false;       // frozen during --spec-check / --parity-m for deterministic verify comparison
    uint64_t vc_hits = 0, vc_misses = 0, vc_promotes = 0, vc_reclaims = 0;
    // Addendum #519 (ARCH-12): QFN Rising-Context Zero-Stall Hot-Expert Promotion (strata::core::async_promo + ZipfHybridPlanner)
    strata::core::async_promo::Config ap_cfg;
    strata::core::async_promo::CooldownTracker ap_cd;
    std::vector<float> ap_usage;      // [41*512] proportionally normalized prefill/decode usage heat
    std::vector<int32_t> pf_layer_cnt; // [41*512] per-chunk prefill routing counts
    std::vector<uint8_t> pf_layer_d2d_done;  // Wave 4E: 1 iff layer l already folded & D2D-promoted during prefill
    bool vcache_d2d_dirty = false;           // Wave 4E: h_experts modified by D2D swaps, upload to d_experts at chunk end
    int64_t pf_chunk_tokens = 0;
    std::vector<float> zipf_ema;      // [41*512] online ZipfHybridPlanner EMA tracker

    int total_vcache_nslots() const {
        int tot = vcache_nslots;
        for (const auto& pr : peer_runs) tot += pr.vcache_nslots;
        return tot;
    }
    int vcache_flat_slot(int g_ord, int s) const {
        int base = 0;
        if (g_ord > 0) {
            base = vcache_nslots;
            for (int p = 0; p < g_ord - 1 && p < (int)peer_runs.size(); ++p) base += peer_runs[(size_t)p].vcache_nslots;
        }
        return base + s;
    }

    void vcache_init() {
        vram_flag.assign(41 * 512, 0);
        vowner_gpu.assign(41 * 512, -1);
        for (int i = 0; i < 41 * 512; ++i) {
            if (g.experts[i].tier == 0 || g.experts[i].tier == 1) {
                vram_flag[i] = 1;
                vowner_gpu[i] = 0;
            }
        }
        for (size_t pi = 0; pi < peer_runs.size(); ++pi) {
            const auto& gp = g.peers[peer_runs[pi].peer_idx];
            for (int i = 0; i < 41 * 512; ++i) {
                if (i < (int)gp.experts.size() && gp.experts[i].tier == 0) {
                    vram_flag[i] = 1;
                    vowner_gpu[i] = (int8_t)(1 + pi);
                }
            }
        }
        vcache_nslots = g.vcache_nslots;
        vcache_target_nslots = vcache_nslots;
        vcache_slot_bytes = g.vcache_slot_bytes;
        if (vcache_slot_bytes == 0) {
            for (const auto& pr : peer_runs)
                if (pr.vcache_slot_bytes > 0) { vcache_slot_bytes = pr.vcache_slot_bytes; break; }
        }
        const int tot_dyn = total_vcache_nslots();
        if (!hyb || tot_dyn <= 0 || vcache_slot_bytes == 0) return;
        // Anti-thrashing guard on 8-12 GB cards (< 15% of 20,992 experts in total VRAM across all GPUs) (#6614).
        int total_vram_slots = (int)g.n_vram_experts + tot_dyn;
        for (const auto& gp : g.peers) total_vram_slots += (int)gp.n_experts;
        if (total_vram_slots < 3148) {
            vcache_decay = 0.994;
            vcache_max_swaps = 2;
        }
        if (getenv("HY4_VCACHE_DECAY")) vcache_decay = std::max(0.80, std::min(0.999, atof(getenv("HY4_VCACHE_DECAY"))));
        if (getenv("HY4_VCACHE_MAX_SWAPS")) vcache_max_swaps = std::max(0, std::min(VPROM_RING, atoi(getenv("HY4_VCACHE_MAX_SWAPS"))));
        vslots.assign(vcache_nslots, VSlot{});
        for (auto& pr : peer_runs) pr.vslots.assign(pr.vcache_nslots, VSlot{});
        vslot_of.assign(41 * 512, -1);
        vscore.assign(41 * 512, 0.0);
        vc_hits_cnt.assign(41 * 512, 0u);
        v_use_buf.assign((size_t)Tc * 16, 0);
        ap_cd.resize((size_t)tot_dyn);
        ap_usage.assign(41 * 512, 0.0f);
        pf_layer_cnt.assign(41 * 512, 0);
        pf_layer_d2d_done.assign(41, 0);
        vcache_d2d_dirty = false;
        zipf_ema.assign(41 * 512, 0.0f);
        float heat_peak = 0.0f;
        if (g.expert_rank_by_profile && g.expert_heat.size() == 41 * 512) {
            for (float h : g.expert_heat) heat_peak = std::max(heat_peak, h);
        }
        for (int i = 0; i < 41 * 512; ++i) {
            if (g.expert_mask.active() && g.expert_mask.is_masked(i / 512, i % 512)) {
                vscore[i] = 0.0;
                continue;
            }
            if (heat_peak > 0.0f && g.expert_heat[i] > 0.0f) {
                vscore[i] = 2.0 * (double)(g.expert_heat[i] / heat_peak);
            } else {
                const int r = i < (int)g.expert_rank.size() ? g.expert_rank[i] : 511;
                vscore[i] = 2.0 / (1.0 + 0.12 * (double)r);
            }
        }
        if (!st2) HCK(hipStreamCreate(&st2));
        if (!st_vprom) HCK(hipStreamCreate(&st_vprom));
        for (int p = 0; p < VPROM_RING; ++p) {
            HCK(hipHostMalloc((void**)&vprom[p].h_stg, vcache_slot_bytes, hipHostMallocDefault));
            HCK(hipEventCreateWithFlags(&vprom[p].ev_done, hipEventDisableTiming));
            HCK(hipEventCreateWithFlags(&vprom[p].ev_evict, hipEventDisableTiming));
        }
        for (auto& pr : peer_runs) {
            if (pr.vcache_nslots <= 0) continue;
            HCK(hipSetDevice(pr.dev));
            if (!pr.st_vprom) HCK(hipStreamCreate(&pr.st_vprom));
            for (int p = 0; p < PeerRun::PEER_VPROM_RING; ++p) {
                HCK(hipHostMalloc((void**)&pr.vprom[p].h_stg, pr.vcache_slot_bytes, hipHostMallocPortable));
                HCK(hipEventCreateWithFlags(&pr.vprom[p].ev_done, hipEventDisableTiming));
                HCK(hipEventCreateWithFlags(&pr.vprom[p].ev_evict, hipEventDisableTiming));
            }
        }
        HCK(hipSetDevice(g.primary_gpu));
        // Pre-populate dynamic VRAM slots across GPU 0 and all peers in rank-major order (round-robin across GPUs with free slots, single owner!)
        double t0 = now_s();
        std::vector<std::pair<int, int>> cands;  // (rank, l*512+e)
        cands.reserve(41 * 512);
        for (int l = 0; l < 41; ++l)
            for (int e = 0; e < 512; ++e) {
                const int idx = l * 512 + e;
                if (g.expert_mask.active() && g.expert_mask.is_masked(l, e)) continue;
                if (g.experts[idx].tier == 2 && !vram_flag[idx] && cpu.resident(l, e))
                    cands.push_back({idx < (int)g.expert_rank.size() ? g.expert_rank[idx] : e, idx});
            }
        std::stable_sort(cands.begin(), cands.end());
        const int ng_vc = 1 + (int)peer_runs.size();
        std::vector<int> filled_g(ng_vc, 0);
        int total_filled = 0, rr = 0;
        for (const auto& pr_c : cands) {
            if (total_filled >= tot_dyn) break;
            const int idx = pr_c.second, l = idx / 512, e = idx % 512;
            CpuExpertView vw = cpu.view(l, e);
            if (!vw.body || vw.body_bytes > vcache_slot_bytes) continue;
            int chosen_g = -1;
            for (int k = 0; k < ng_vc; ++k) {
                const int gi = (rr + k) % ng_vc;
                const int cap_g = (gi == 0) ? vcache_nslots : peer_runs[(size_t)(gi - 1)].vcache_nslots;
                if (filled_g[gi] < cap_g) {
                    chosen_g = gi;
                    rr = (gi + 1) % ng_vc;
                    break;
                }
            }
            if (chosen_g < 0) break;
            const int slot_s = filled_g[chosen_g]++;
            if (chosen_g == 0) {
                const uint64_t slot_off = g.vcache_slot_off(slot_s);
                const int rp = slot_s % VPROM_RING;
                if (slot_s >= VPROM_RING) HCK(hipEventSynchronize(vprom[rp].ev_done));
                std::memcpy(vprom[rp].h_stg, vw.body, vw.body_bytes);
                HCK(hipMemcpyAsync(g.vcache_slot_ptr(slot_s), vprom[rp].h_stg, vw.body_bytes, hipMemcpyHostToDevice, st2));
                HCK(hipEventRecord(vprom[rp].ev_done, st2));
                vslots[slot_s] = {l, e};
                vslot_of[idx] = slot_s;
                vowner_gpu[idx] = 0;
                vram_flag[idx] = 1;
                h_experts[idx].body_off = slot_off;
                h_experts[idx].pad = 0;
            } else {
                PeerRun& pr = peer_runs[(size_t)(chosen_g - 1)];
                const PeerGpu& gp = g.peers[pr.peer_idx];
                const uint64_t slot_off = gp.vcache_slot_off(slot_s);
                const int rp = slot_s % PeerRun::PEER_VPROM_RING;
                HCK(hipSetDevice(pr.dev));
                if (slot_s >= PeerRun::PEER_VPROM_RING) HCK(hipEventSynchronize(pr.vprom[rp].ev_done));
                std::memcpy(pr.vprom[rp].h_stg, vw.body, vw.body_bytes);
                HCK(hipMemcpyAsync(gp.vcache_slot_ptr(slot_s), pr.vprom[rp].h_stg, vw.body_bytes, hipMemcpyHostToDevice, pr.st_vprom));
                HCK(hipEventRecord(pr.vprom[rp].ev_done, pr.st_vprom));
                HCK(hipSetDevice(g.primary_gpu));
                pr.vslots[slot_s] = {l, e};
                vslot_of[idx] = slot_s;
                vowner_gpu[idx] = (int8_t)chosen_g;
                vram_flag[idx] = 1;
                pr.h_experts[idx].body_off = slot_off;
                pr.h_experts[idx].dn_off = g.experts[idx].dn_off;
                pr.h_experts[idx].gu_code = g.experts[idx].gu_code;
                pr.h_experts[idx].dn_code = g.experts[idx].dn_code;
                pr.h_experts[idx].pad = 0;
                pr.h_experts[idx].up_code = g.experts[idx].up_code;
                pr.has_layer[l] = 1;
            }
            ++total_filled;
        }
        if (filled_g[0] > 0) {
            HCK(hipStreamSynchronize(st2));
            HCK(hipMemcpy(d_experts, h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
        }
        for (size_t pi = 0; pi < peer_runs.size(); ++pi) {
            if (filled_g[1 + pi] > 0) {
                PeerRun& pr = peer_runs[pi];
                HCK(hipSetDevice(pr.dev));
                HCK(hipStreamSynchronize(pr.st_vprom));
                HCK(hipMemcpy(pr.d_experts, pr.h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
            }
        }
        HCK(hipSetDevice(g.primary_gpu));
        fprintf(stderr, "[vcache] pre-populated %d/%d adaptive VRAM slots across %d GPU(s) (%.2f GB, decay=%.3f, max_swaps=%d) in %.2f s\n",
                total_filled, tot_dyn, ng_vc, (total_filled * (double)vcache_slot_bytes) / 1e9, vcache_decay, vcache_max_swaps, now_s() - t0);
    }
    void vcache_poll_commit() {
        for (int p = 0; p < VPROM_RING; ++p) {
            if (!vprom[p].inflight) continue;
            if (hipEventQuery(vprom[p].ev_done) != hipSuccess) continue;
            const int idx = vprom[p].layer * 512 + vprom[p].expert;
            const uint64_t slot_off = g.vcache_slot_off(vprom[p].slot);
            vslots[vprom[p].slot] = {vprom[p].layer, vprom[p].expert};
            vslot_of[idx] = vprom[p].slot;
            vowner_gpu[idx] = 0;
            vram_flag[idx] = 1;
            h_experts[idx].body_off = slot_off;
            h_experts[idx].pad = 0;
            HCK(hipMemcpyAsync(d_experts + idx, &h_experts[idx], sizeof(ExpertDev), hipMemcpyHostToDevice, st));
            ap_cd.mark_promoted(vcache_flat_slot(0, vprom[p].slot));
            vprom[p].inflight = false;
            ++vc_promotes;
#if !HY4_CUDA
            hipv2::hip_v2_stats().async_promo_swaps.fetch_add(1, std::memory_order_relaxed);
#endif
            ++vcache_ver;
        }
        for (size_t pi = 0; pi < peer_runs.size(); ++pi) {
            PeerRun& pr = peer_runs[pi];
            if (pr.vcache_nslots <= 0) continue;
            bool switched = false;
            for (int p = 0; p < PeerRun::PEER_VPROM_RING; ++p) {
                if (!pr.vprom[p].inflight) continue;
                if (!switched) { HCK(hipSetDevice(pr.dev)); switched = true; }
                if (hipEventQuery(pr.vprom[p].ev_done) != hipSuccess) continue;
                const int idx = pr.vprom[p].layer * 512 + pr.vprom[p].expert;
                const uint64_t slot_off = g.peers[pr.peer_idx].vcache_slot_off(pr.vprom[p].slot);
                pr.vslots[pr.vprom[p].slot] = {pr.vprom[p].layer, pr.vprom[p].expert};
                vslot_of[idx] = pr.vprom[p].slot;
                vowner_gpu[idx] = (int8_t)(1 + pi);
                vram_flag[idx] = 1;
                pr.h_experts[idx].body_off = slot_off;
                pr.h_experts[idx].dn_off = g.experts[idx].dn_off;
                pr.h_experts[idx].gu_code = g.experts[idx].gu_code;
                pr.h_experts[idx].dn_code = g.experts[idx].dn_code;
                pr.h_experts[idx].pad = 0;
                pr.h_experts[idx].up_code = g.experts[idx].up_code;
                pr.has_layer[pr.vprom[p].layer] = 1;
                HCK(hipMemcpyAsync(pr.d_experts + idx, &pr.h_experts[idx], sizeof(ExpertDev), hipMemcpyHostToDevice, pr.st));
                ap_cd.mark_promoted(vcache_flat_slot((int)(1 + pi), pr.vprom[p].slot));
                pr.vprom[p].inflight = false;
                ++vc_promotes;
#if !HY4_CUDA
                hipv2::hip_v2_stats().async_promo_swaps.fetch_add(1, std::memory_order_relaxed);
#endif
                ++vcache_ver;
            }
            if (switched) HCK(hipSetDevice(g.primary_gpu));
        }
    }
    void vcache_flush() {
        for (int p = 0; p < VPROM_RING; ++p)
            if (vprom[p].inflight) HCK(hipEventSynchronize(vprom[p].ev_done));
        for (auto& pr : peer_runs) {
            if (pr.vcache_nslots <= 0) continue;
            bool switched = false;
            for (int p = 0; p < PeerRun::PEER_VPROM_RING; ++p) {
                if (!pr.vprom[p].inflight) continue;
                if (!switched) { HCK(hipSetDevice(pr.dev)); switched = true; }
                HCK(hipEventSynchronize(pr.vprom[p].ev_done));
            }
            if (switched) HCK(hipSetDevice(g.primary_gpu));
        }
        vcache_poll_commit();
    }
    // Wave 4E: Fold layer ml's prefill routing counts into ap_usage & vscore once, then promote hottest cold experts
    // directly D2D at 640 GB/s from d_scratch[buf_idx] into already-consumed vcache slots (vslots[s].layer <= ml)!
    void vcache_fold_layer_pf(int ml, int T_cnt) {
        if (ml < 0 || ml >= 41 || T_cnt <= 0 || pf_layer_cnt.size() != 41 * 512 || ap_usage.size() != 41 * 512) return;
        if (pf_layer_d2d_done.size() != 41) pf_layer_d2d_done.assign(41, 0);
        if (pf_layer_d2d_done[ml]) return;
        const size_t base = (size_t)ml * 512;
        float before_row[512];
        std::memcpy(before_row, ap_usage.data() + base, sizeof(before_row));
        strata::core::async_promo::seed_usage_from_prefill(
            ap_usage.data() + base, pf_layer_cnt.data() + base, 512,
            (int64_t)T_cnt, 16, ap_cfg.prompt_weight, 6.0f);
        for (int e = 0; e < 512; ++e) {
            const size_t idx = base + (size_t)e;
            if (g.expert_mask.active() && g.expert_mask.is_masked(ml, e)) {
                ap_usage[idx] = 0.0f;
                vscore[idx] = 0.0;
            } else {
                const float delta = ap_usage[idx] - before_row[e];
                if (delta > 0.0f) vscore[idx] += (double)delta * vcache_inv_scale;
            }
            pf_layer_cnt[idx] = 0;
        }
        pf_layer_d2d_done[ml] = 1;
    }
    void vcache_d2d_swap_group(int ml, const PfGroup& G, int buf_idx) {
        if (!hyb || vcache_nslots <= 1 || vcache_frozen || !peer_runs.empty() || G.exp_offs.empty() || G.has_disk) return;
        if (buf_idx < 0 || buf_idx >= pf_nbuf || !d_scratch[buf_idx]) return;
        if (getenv("HY4_PF_D2D_VCACHE") && atoi(getenv("HY4_PF_D2D_VCACHE")) == 0) return;
        const double pf_margin = (double)ap_cfg.admit_margin;
        struct D2dCand { double sc; int e; size_t dev_off; };
        std::vector<D2dCand> cands;
        cands.reserve(G.exp_offs.size());
        for (const auto& eo : G.exp_offs) {
            const int e = eo.first;
            const int idx = ml * 512 + e;
            if (g.expert_mask.active() && g.expert_mask.is_masked(ml, e)) continue;
            if (g.experts[idx].tier == 2 && !vram_flag[idx] && cpu.resident(ml, e))
                cands.push_back({vscore[idx], e, eo.second});
        }
        if (cands.empty()) return;
        // Only evict slots belonging to layers <= ml (already executed in this prefill pass -> 100% race-free!).
        struct VicSlot { double sc; int s; };
        std::vector<VicSlot> vics;
        vics.reserve((size_t)std::min(vcache_nslots, (ml + 1) * 256));
        for (int s = 0; s < vcache_nslots; ++s) {
            const int vl = vslots[s].layer;
            if (vl > ml || vl == -2) continue;
            if (ap_cd.protected_slot(vcache_flat_slot(0, s), ap_cfg.cooldown_rounds)) continue;
            const double sc = (vl >= 0) ? vscore[vl * 512 + vslots[s].expert] : -1.0;
            vics.push_back({sc, s});
        }
        if (vics.empty()) return;
        std::sort(cands.begin(), cands.end(), [](const D2dCand& a, const D2dCand& b) { return a.sc > b.sc; });
        std::sort(vics.begin(), vics.end(), [](const VicSlot& a, const VicSlot& b) { return a.sc < b.sc; });
        const int lim = std::min((int)cands.size(), (int)vics.size());
        const int empty_cap = std::max(16, (vcache_nslots + 40) / 41);  // #636: prevent early layers 0..12 from starving layers 13..40!
        int swapped = 0, empty_used = 0;
        for (int i = 0; i < lim; ++i) {
            if (cands[i].sc <= 0.0) break;
            if (vics[i].sc < 0.0 && empty_used >= empty_cap) continue;
            if (cands[i].sc <= vics[i].sc * pf_margin) break;
            const int ne = cands[i].e;
            const int nidx = ml * 512 + ne;
            CpuExpertView vw = cpu.view(ml, ne);
            if (!vw.body || vw.body_bytes > vcache_slot_bytes) continue;
            const int s = vics[i].s;
            const int ol = vslots[s].layer, oe = vslots[s].expert;
            if (ol >= 0) {
                const int oidx = ol * 512 + oe;
                vslot_of[oidx] = -1;
                vowner_gpu[oidx] = -1;
                vram_flag[oidx] = 0;
                h_experts[oidx].pad = 1;
            } else {
                ++empty_used;
            }
            HCK(hipMemcpyAsync(g.vcache_slot_ptr(s), d_scratch[buf_idx] + cands[i].dev_off, vw.body_bytes, hipMemcpyDeviceToDevice, st));
            vslots[s] = {ml, ne};
            vslot_of[nidx] = s;
            vowner_gpu[nidx] = 0;
            vram_flag[nidx] = 1;
            h_experts[nidx].body_off = g.vcache_slot_off(s);
            h_experts[nidx].pad = 0;
            // #636: Do NOT lock slot in cooldown during prefill D2D so vcache_rebalance_prefill() can globally optimize all 41 layers!
            ++swapped;
        }
        if (swapped > 0) {
            vc_promotes += (uint64_t)swapped;
            vc_d2d_promotes += (uint64_t)swapped;
#if !HY4_CUDA
            hipv2::hip_v2_stats().async_promo_swaps.fetch_add((uint64_t)swapped, std::memory_order_relaxed);
#endif
            ++vcache_ver;
            vcache_d2d_dirty = true;
        }
    }
    // Batch rebalance at end of prefill chunk: ARCH-12 proportional normalized seed_usage_from_prefill + 1.25x hysteresis + CooldownTracker
    void vcache_rebalance_prefill() {
        const int tot_dyn = total_vcache_nslots();
        if (!hyb || tot_dyn <= 1 || vcache_frozen) return;
        vcache_flush();
        // ARCH-12: Fold proportionally normalized prefill routing counts for any layer not already folded by Wave 4E D2D streaming
        if (pf_chunk_tokens > 0 && pf_layer_cnt.size() == 41 * 512 && ap_usage.size() == 41 * 512) {
            for (int l = 0; l < 41; ++l) {
                if (l < (int)pf_layer_d2d_done.size() && pf_layer_d2d_done[l]) continue;
                vcache_fold_layer_pf(l, (int)pf_chunk_tokens);
            }
            pf_chunk_tokens = 0;
        }
        pf_layer_d2d_done.assign(41, 0);
        auto flush_d2d_table = [&]() {
            if (vcache_d2d_dirty) {
                HCK(hipMemcpyAsync(d_experts, h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice, st));
                vcache_d2d_dirty = false;
            }
        };
        HCK(hipStreamSynchronize(st));
        for (auto& pr : peer_runs) {
            if (pr.vcache_nslots <= 0) continue;
            HCK(hipSetDevice(pr.dev));
            HCK(hipStreamSynchronize(pr.st));
        }
        HCK(hipSetDevice(g.primary_gpu));
        struct GSlot { double sc; int g_ord; int s; };
        std::vector<GSlot> in_slots;
        in_slots.reserve((size_t)tot_dyn);
        for (int s = 0; s < vcache_nslots; ++s) {
            if (ap_cd.protected_slot(vcache_flat_slot(0, s), ap_cfg.cooldown_rounds)) continue;
            const int l = vslots[s].layer, e = vslots[s].expert;
            in_slots.push_back({(l >= 0) ? vscore[l * 512 + e] : -1.0, 0, s});
        }
        for (size_t pi = 0; pi < peer_runs.size(); ++pi) {
            const auto& pr = peer_runs[pi];
            for (int s = 0; s < pr.vcache_nslots; ++s) {
                if (ap_cd.protected_slot(vcache_flat_slot((int)(1 + pi), s), ap_cfg.cooldown_rounds)) continue;
                const int l = pr.vslots[s].layer, e = pr.vslots[s].expert;
                in_slots.push_back({(l >= 0) ? vscore[l * 512 + e] : -1.0, (int)(1 + pi), s});
            }
        }
        if (in_slots.empty()) { flush_d2d_table(); ap_cd.advance_round(); return; }
        std::sort(in_slots.begin(), in_slots.end(), [](const GSlot& a, const GSlot& b) { return a.sc < b.sc; });
        std::vector<std::pair<double, int>> hot_cpu;
        const double min_in = in_slots[0].sc;
        const double pf_margin = (double)ap_cfg.admit_margin;  // 1.25x ARCH-12 anti-thrash margin
        for (int l = 0; l < 41; ++l)
            for (int e = 0; e < 512; ++e) {
                const int idx = l * 512 + e;
                if (g.expert_mask.active() && g.expert_mask.is_masked(l, e)) continue;
                if (g.experts[idx].tier == 2 && !vram_flag[idx] && vscore[idx] > min_in * pf_margin && cpu.resident(l, e))
                    hot_cpu.push_back({vscore[idx], idx});
            }
        if (hot_cpu.empty()) { flush_d2d_table(); ap_cd.advance_round(); return; }
        std::sort(hot_cpu.rbegin(), hot_cpu.rend());
        const int max_swaps = std::min<int>({(int)hot_cpu.size(), (int)in_slots.size(), std::max(128, (tot_dyn * 3) / 4)});
        int swapped = 0;
        std::vector<int> sw_g(1 + peer_runs.size(), 0);
        for (int i = 0; i < max_swaps; ++i) {
            if (hot_cpu[i].first <= in_slots[i].sc * pf_margin) break;
            const int g_ord = in_slots[i].g_ord;
            const int s = in_slots[i].s;
            const int nidx = hot_cpu[i].second, nl = nidx / 512, ne = nidx % 512;
            CpuExpertView vw = cpu.view(nl, ne);
            if (!vw.body || vw.body_bytes > vcache_slot_bytes) continue;
            const bool direct_dma = pf_stream && (!pf_bounce || pf_is_pinned(vw.body, vw.body_bytes));
            if (g_ord == 0) {
                const int old_l = vslots[s].layer, old_e = vslots[s].expert;
                if (old_l >= 0) {
                    const int oidx = old_l * 512 + old_e;
                    vslot_of[oidx] = -1;
                    vowner_gpu[oidx] = -1;
                    vram_flag[oidx] = 0;
                    h_experts[oidx].pad = 1;
                }
                const uint64_t slot_off = g.vcache_slot_off(s);
                const int rp = sw_g[0] % VPROM_RING;
                if (direct_dma) {
                    HCK(hipMemcpyAsync(g.vcache_slot_ptr(s), vw.body, vw.body_bytes, hipMemcpyHostToDevice, st2));
                } else {
                    if (sw_g[0] >= VPROM_RING) HCK(hipEventSynchronize(vprom[rp].ev_done));
                    std::memcpy(vprom[rp].h_stg, vw.body, vw.body_bytes);
                    HCK(hipMemcpyAsync(g.vcache_slot_ptr(s), vprom[rp].h_stg, vw.body_bytes, hipMemcpyHostToDevice, st2));
                    HCK(hipEventRecord(vprom[rp].ev_done, st2));
                }
                vslots[s] = {nl, ne};
                vslot_of[nidx] = s;
                vowner_gpu[nidx] = 0;
                vram_flag[nidx] = 1;
                h_experts[nidx].body_off = slot_off;
                h_experts[nidx].pad = 0;
                ap_cd.mark_promoted(vcache_flat_slot(0, s));
                ++sw_g[0];
            } else {
                PeerRun& pr = peer_runs[(size_t)(g_ord - 1)];
                const PeerGpu& gp = g.peers[pr.peer_idx];
                const int old_l = pr.vslots[s].layer, old_e = pr.vslots[s].expert;
                if (old_l >= 0) {
                    const int oidx = old_l * 512 + old_e;
                    vslot_of[oidx] = -1;
                    vowner_gpu[oidx] = -1;
                    vram_flag[oidx] = 0;
                    pr.h_experts[oidx].pad = 1;
                }
                const uint64_t slot_off = gp.vcache_slot_off(s);
                const int rp = sw_g[(size_t)g_ord] % PeerRun::PEER_VPROM_RING;
                HCK(hipSetDevice(pr.dev));
                if (direct_dma) {
                    HCK(hipMemcpyAsync(gp.vcache_slot_ptr(s), vw.body, vw.body_bytes, hipMemcpyHostToDevice, pr.st_vprom));
                } else {
                    if (sw_g[(size_t)g_ord] >= PeerRun::PEER_VPROM_RING) HCK(hipEventSynchronize(pr.vprom[rp].ev_done));
                    std::memcpy(pr.vprom[rp].h_stg, vw.body, vw.body_bytes);
                    HCK(hipMemcpyAsync(gp.vcache_slot_ptr(s), pr.vprom[rp].h_stg, vw.body_bytes, hipMemcpyHostToDevice, pr.st_vprom));
                    HCK(hipEventRecord(pr.vprom[rp].ev_done, pr.st_vprom));
                }
                HCK(hipSetDevice(g.primary_gpu));
                pr.vslots[s] = {nl, ne};
                vslot_of[nidx] = s;
                vowner_gpu[nidx] = (int8_t)g_ord;
                vram_flag[nidx] = 1;
                pr.h_experts[nidx].body_off = slot_off;
                pr.h_experts[nidx].dn_off = g.experts[nidx].dn_off;
                pr.h_experts[nidx].gu_code = g.experts[nidx].gu_code;
                pr.h_experts[nidx].dn_code = g.experts[nidx].dn_code;
                pr.h_experts[nidx].pad = 0;
                pr.h_experts[nidx].up_code = g.experts[nidx].up_code;
                pr.has_layer[nl] = 1;
                ap_cd.mark_promoted(vcache_flat_slot(g_ord, s));
                ++sw_g[(size_t)g_ord];
            }
            ++swapped;
        }
        if (swapped > 0) {
            if (sw_g[0] > 0 || vcache_d2d_dirty) {
                if (sw_g[0] > 0) HCK(hipStreamSynchronize(st2));
                HCK(hipMemcpy(d_experts, h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
                vcache_d2d_dirty = false;
            }
            for (size_t pi = 0; pi < peer_runs.size(); ++pi) {
                if (sw_g[1 + pi] > 0) {
                    PeerRun& pr = peer_runs[pi];
                    HCK(hipSetDevice(pr.dev));
                    HCK(hipStreamSynchronize(pr.st_vprom));
                    HCK(hipMemcpy(pr.d_experts, pr.h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
                }
            }
            HCK(hipSetDevice(g.primary_gpu));
            vc_promotes += (uint64_t)swapped;
#if !HY4_CUDA
            hipv2::hip_v2_stats().async_promo_swaps.fetch_add((uint64_t)swapped, std::memory_order_relaxed);
#endif
            ++vcache_ver;
        } else {
            flush_d2d_table();
        }
        ap_cd.advance_round();
    }
    // Online decode update: record routing hits for layer l (0..40) and promote hottest misses across GPU 0 AND peer GPUs!
    void vcache_note_decode(int l, int T, const int32_t* idx_arr, const uint8_t* gpu_scratch = nullptr, const uint32_t* gpu_e_off = nullptr, const float* w_arr = nullptr) {
        const int tot_dyn = total_vcache_nslots();
        if (tot_dyn <= 0) return;
        const size_t n = (size_t)T * 16;
        int cand_idx[VPROM_RING];
        double cand_sc[VPROM_RING];
        for (int k = 0; k < VPROM_RING; ++k) { cand_idx[k] = -1; cand_sc[k] = 0.0; }
        const bool in_warmup = (vcache_steps < 8);
        const int batch_swaps = std::min(8, vcache_max_swaps * std::max(1, (T + 1) / 2));
        const int max_c = std::min(in_warmup ? std::max(batch_swaps, 4) : batch_swaps, VPROM_RING);
        for (size_t i = 0; i < n; ++i) {
            const int e = idx_arr[i];
            if (e < 0 || e >= 512) continue;
            const int gi = l * 512 + e;
            if (vram_flag[gi]) ++vc_hits;
            else ++vc_misses;
            if (!vcache_frozen) {
                if (g.expert_mask.active() && g.expert_mask.is_masked(l, e)) continue;
                const double rw = w_arr ? (0.5 + 4.0 * std::max(0.0f, w_arr[i])) : 1.0;
                vscore[gi] += rw * vcache_inv_scale;
                if ((size_t)gi < vc_hits_cnt.size()) ++vc_hits_cnt[(size_t)gi];
                if ((size_t)gi < zipf_ema.size()) zipf_ema[(size_t)gi] = zipf_ema[(size_t)gi] * 0.995f + 1.0f;
                if (max_c > 0 && g.experts[gi].tier == 2 && !vram_flag[gi] && cpu.resident(l, e)) {
                    // Check not already inflight on GPU 0 or any peer GPU
                    bool infl = false;
                    for (int p = 0; p < VPROM_RING; ++p)
                        if (vprom[p].inflight && vprom[p].layer == l && vprom[p].expert == e) { infl = true; break; }
                    for (size_t pi = 0; !infl && pi < peer_runs.size(); ++pi)
                        for (int p = 0; p < PeerRun::PEER_VPROM_RING; ++p)
                            if (peer_runs[pi].vprom[p].inflight && peer_runs[pi].vprom[p].layer == l && peer_runs[pi].vprom[p].expert == e) { infl = true; break; }
                    if (!infl) {
                        const double sc = vscore[gi];
                        int dup = -1, min_k = 0;
                        for (int k = 0; k < max_c; ++k) {
                            if (cand_idx[k] == gi) dup = k;
                            if (cand_sc[k] < cand_sc[min_k]) min_k = k;
                        }
                        if (dup >= 0) cand_sc[dup] = sc;
                        else if (sc > cand_sc[min_k]) { cand_idx[min_k] = gi; cand_sc[min_k] = sc; }
                    }
                }
            }
        }
        if (vcache_frozen || max_c <= 0) return;
        vcache_poll_commit();
        for (int a = 0; a < max_c; ++a)
            for (int b = a + 1; b < max_c; ++b)
                if (cand_sc[b] > cand_sc[a]) { std::swap(cand_sc[a], cand_sc[b]); std::swap(cand_idx[a], cand_idx[b]); }
        int n_cands = 0;
        while (n_cands < max_c && cand_idx[n_cands] >= 0) ++n_cands;
        if (n_cands == 0) return;
        int free_rp[VPROM_RING], n_free_rp = 0;
        for (int p = 0; p < VPROM_RING && n_free_rp < n_cands; ++p)
            if (!vprom[p].inflight) free_rp[n_free_rp++] = p;
        int want_v = 0;
        const int h2d_limit = in_warmup ? 8 : 4;
        const int h2d_cap = std::min(h2d_limit, std::max(n_free_rp, (int)peer_runs.size() * 4));
        int h2d_want = 0;
        for (int ci = 0; ci < n_cands; ++ci) {
            const int ne = cand_idx[ci] % 512;
            const bool is_d2d = (vcache_nslots > 0) && gpu_scratch && gpu_e_off && gpu_e_off[ne] != UINT32_MAX;
            if (is_d2d) ++want_v;
            else if (h2d_want < h2d_cap) { ++h2d_want; ++want_v; }
        }
        if (want_v == 0) return;
        // Rotating windowed top-K coldest victim scan across ALL GPUs' dynamic vcache slots!
        int vic_slot[VPROM_RING];
        int vic_gpu[VPROM_RING];
        double vic_score[VPROM_RING];
        int n_vic = 0;
        const int scan_n = std::min(tot_dyn, 1536);
        int flat = vc_scan_cursor % tot_dyn;
        for (int k = 0; k < scan_n; ++k) {
            int rem = flat, g_ord = 0;
            if (rem >= vcache_nslots) {
                rem -= vcache_nslots;
                g_ord = 1;
                while (g_ord <= (int)peer_runs.size() && rem >= peer_runs[(size_t)(g_ord - 1)].vcache_nslots) {
                    rem -= peer_runs[(size_t)(g_ord - 1)].vcache_nslots;
                    ++g_ord;
                }
            }
            const VSlot vs = (g_ord == 0) ? vslots[rem] : peer_runs[(size_t)(g_ord - 1)].vslots[rem];
            if (vs.layer != -2 && !ap_cd.protected_slot(vcache_flat_slot(g_ord, rem), ap_cfg.cooldown_rounds)) {
                const double sc = (vs.layer >= 0) ? vscore[vs.layer * 512 + vs.expert] : -1.0;
                if (n_vic < want_v || sc < vic_score[n_vic - 1]) {
                    int pos = (n_vic < want_v) ? n_vic++ : (want_v - 1);
                    while (pos > 0 && sc < vic_score[pos - 1]) {
                        vic_score[pos] = vic_score[pos - 1];
                        vic_slot[pos] = vic_slot[pos - 1];
                        vic_gpu[pos] = vic_gpu[pos - 1];
                        --pos;
                    }
                    vic_score[pos] = sc;
                    vic_slot[pos] = rem;
                    vic_gpu[pos] = g_ord;
                }
            }
            if (++flat == tot_dyn) flat = 0;
        }
        vc_scan_cursor = flat;
        int vi = 0, rpi = 0, h2d_used = 0;
        int tot_static_vram = (int)g.n_vram_experts;
        for (const auto& gp : g.peers) tot_static_vram += (int)gp.n_experts;
        const bool small_vc = (tot_static_vram + tot_dyn) < 3148;
        hipStream_t pst = st_vprom ? st_vprom : st2;
        for (int ci = 0; ci < n_cands && vi < n_vic; ++ci) {
            const int best_miss = cand_idx[ci];
            const int nl = best_miss / 512, ne = best_miss % 512;
            const int g_ord = vic_gpu[vi];
            const bool is_d2d = (g_ord == 0) && gpu_scratch && gpu_e_off && gpu_e_off[ne] != UINT32_MAX;
            const double hyst = in_warmup ? (is_d2d ? 1.05 : 1.15)
                                          : std::max((double)ap_cfg.admit_margin, small_vc ? (is_d2d ? 1.35 : 1.65) : (double)ap_cfg.admit_margin);
            // #636: 2-hit admission filter when evicting an occupied slot so one-hit-wonders never thrash warm experts!
            if (vic_score[vi] >= 0.0 && (size_t)best_miss < vc_hits_cnt.size() && vc_hits_cnt[(size_t)best_miss] < 2u) continue;
            if (!in_warmup && small_vc && vic_score[vi] >= 0.0 && cand_sc[ci] < 2.0 * vcache_inv_scale) continue;
            if (cand_sc[ci] <= vic_score[vi] * hyst) continue;
            CpuExpertView vw = cpu.view(nl, ne);
            if (!vw.body || vw.body_bytes > vcache_slot_bytes) continue;
            if (g_ord == 0) {
                if (!is_d2d && (h2d_used >= h2d_cap || rpi >= n_free_rp)) continue;
                const int victim = vic_slot[vi++];
                const int ol = vslots[victim].layer, oe = vslots[victim].expert;
                if (ol >= 0) {
                    const int oidx = ol * 512 + oe;
                    vslot_of[oidx] = -1;
                    vowner_gpu[oidx] = -1;
                    vram_flag[oidx] = 0;
                    h_experts[oidx].pad = 1;
                    HCK(hipMemcpyAsync(d_experts + oidx, &h_experts[oidx], sizeof(ExpertDev), hipMemcpyHostToDevice, st));
                }
                if (is_d2d) {
                    HCK(hipMemcpyAsync(g.vcache_slot_ptr(victim), gpu_scratch + (size_t)gpu_e_off[ne], vw.body_bytes, hipMemcpyDeviceToDevice, st));
                    const uint64_t slot_off = g.vcache_slot_off(victim);
                    vslots[victim] = {nl, ne};
                    vslot_of[best_miss] = victim;
                    vowner_gpu[best_miss] = 0;
                    vram_flag[best_miss] = 1;
                    h_experts[best_miss].body_off = slot_off;
                    h_experts[best_miss].pad = 0;
                    HCK(hipMemcpyAsync(d_experts + best_miss, &h_experts[best_miss], sizeof(ExpertDev), hipMemcpyHostToDevice, st));
                    ap_cd.mark_promoted(vcache_flat_slot(0, victim));
                    ++vc_promotes;
#if !HY4_CUDA
                    hipv2::hip_v2_stats().async_promo_swaps.fetch_add(1, std::memory_order_relaxed);
#endif
                    ++vc_d2d_promotes;
                    ++vcache_ver;
                } else {
                    const int rp = free_rp[rpi++];
                    ++h2d_used;
                    vslots[victim] = {-2, -2};
                    HCK(hipEventRecord(vprom[rp].ev_evict, st));
                    HCK(hipStreamWaitEvent(pst, vprom[rp].ev_evict, 0));
                    const bool direct_dma = pf_stream && (!pf_bounce || pf_is_pinned(vw.body, vw.body_bytes));
                    if (direct_dma) {
                        HCK(hipMemcpyAsync(g.vcache_slot_ptr(victim), vw.body, vw.body_bytes, hipMemcpyHostToDevice, pst));
                    } else {
                        std::memcpy(vprom[rp].h_stg, vw.body, vw.body_bytes);
                        HCK(hipMemcpyAsync(g.vcache_slot_ptr(victim), vprom[rp].h_stg, vw.body_bytes, hipMemcpyHostToDevice, pst));
                    }
                    HCK(hipEventRecord(vprom[rp].ev_done, pst));
                    vprom[rp].inflight = true;
                    vprom[rp].slot = victim;
                    vprom[rp].layer = nl;
                    vprom[rp].expert = ne;
                }
            } else {
                // Promote into peer GPU's adaptive vcache slab!
                if (h2d_used >= h2d_cap) continue;
                PeerRun& pr = peer_runs[(size_t)(g_ord - 1)];
                int prp = -1;
                for (int p = 0; p < PeerRun::PEER_VPROM_RING; ++p)
                    if (!pr.vprom[p].inflight) { prp = p; break; }
                if (prp < 0) continue;
                const int victim = vic_slot[vi++];
                ++h2d_used;
                const int ol = pr.vslots[victim].layer, oe = pr.vslots[victim].expert;
                HCK(hipSetDevice(pr.dev));
                if (ol >= 0) {
                    const int oidx = ol * 512 + oe;
                    vslot_of[oidx] = -1;
                    vowner_gpu[oidx] = -1;
                    vram_flag[oidx] = 0;
                    pr.h_experts[oidx].pad = 1;
                    HCK(hipMemcpyAsync(pr.d_experts + oidx, &pr.h_experts[oidx], sizeof(ExpertDev), hipMemcpyHostToDevice, pr.st));
                }
                pr.vslots[victim] = {-2, -2};
                HCK(hipEventRecord(pr.vprom[prp].ev_evict, pr.st));
                HCK(hipStreamWaitEvent(pr.st_vprom, pr.vprom[prp].ev_evict, 0));
                const PeerGpu& gp = g.peers[pr.peer_idx];
                const bool direct_dma = pf_stream && (!pf_bounce || pf_is_pinned(vw.body, vw.body_bytes));
                if (direct_dma) {
                    HCK(hipMemcpyAsync(gp.vcache_slot_ptr(victim), vw.body, vw.body_bytes, hipMemcpyHostToDevice, pr.st_vprom));
                } else {
                    std::memcpy(pr.vprom[prp].h_stg, vw.body, vw.body_bytes);
                    HCK(hipMemcpyAsync(gp.vcache_slot_ptr(victim), pr.vprom[prp].h_stg, vw.body_bytes, hipMemcpyHostToDevice, pr.st_vprom));
                }
                HCK(hipEventRecord(pr.vprom[prp].ev_done, pr.st_vprom));
                HCK(hipSetDevice(g.primary_gpu));
                pr.vprom[prp].inflight = true;
                pr.vprom[prp].slot = victim;
                pr.vprom[prp].layer = nl;
                pr.vprom[prp].expert = ne;
            }
        }
    }
    void vcache_decay_step(int T = 1) {
        if (total_vcache_nslots() <= 0 || vcache_frozen) return;
        ++vcache_steps;
        ap_cd.advance_round();
        const double step = std::pow(vcache_decay, (double)std::max(1, std::min(T, 4)));
        vcache_inv_scale /= step;
        if (vcache_inv_scale > 1e12) {
            const double inv = 1.0 / vcache_inv_scale;
            for (double& s : vscore) s *= inv;
            vcache_inv_scale = 1.0;
        }
    }
    // Reclaim tail vcache slabs back to the GPU allocator (down to 0 slabs if needed) for KV growth, DFly2, or on-demand Vision!
    bool vcache_release_vram(size_t need_free) {
        if (g.vcache_slabs.empty() || g.vcache_slots_per_slab <= 0) return false;
        vcache_flush();
        HCK(hipDeviceSynchronize());
        int freed_slabs = 0;
        size_t freed_bytes = 0;
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        while (fr < need_free && !g.vcache_slabs.empty()) {
            const int cut = (int)(g.vcache_slabs.size() - 1) * g.vcache_slots_per_slab;
            const int take = vcache_nslots - cut;
            for (int s = cut; s < vcache_nslots; ++s) {
                const int ol = vslots[s].layer, oe = vslots[s].expert;
                if (ol >= 0) {
                    const int oidx = ol * 512 + oe;
                    vslot_of[oidx] = -1;
                    vowner_gpu[oidx] = -1;
                    vram_flag[oidx] = 0;
                    h_experts[oidx].pad = 1;
                }
            }
            HCK(hipFree(g.vcache_slabs.back()));
            g.vcache_slabs.pop_back();
            vcache_nslots = cut;
            g.vcache_nslots = cut;
            vslots.resize(cut);
            ++freed_slabs;
            freed_bytes += (size_t)take * vcache_slot_bytes;
            gpu_mem_avail(fr, tot);
        }
        if (freed_slabs > 0) {
            HCK(hipMemcpy(d_experts, h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
            ++vcache_ver;
            fprintf(stderr, "[vcache] released %d slab(s) (%.2f GB) -> %d adaptive slots (%.2f GB) remain\n",
                    freed_slabs, freed_bytes / 1e9, vcache_nslots, (vcache_nslots * (double)vcache_slot_bytes) / 1e9);
        }
        return fr >= need_free;
    }

    // A3: Reclaim Vision-evicted expert cache slabs back up to vcache_target_nslots once Vision finishes/unloads!
    int vcache_reclaim_vram() {
        if (!hyb || vcache_target_nslots <= vcache_nslots || g.vcache_slots_per_slab <= 0 || vcache_slot_bytes == 0) return 0;
        vcache_flush();
        HCK(hipDeviceSynchronize());
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        const size_t floor_b = std::max<size_t>(512ull << 20, (size_t)(wddm_vram_floor_gb(tot) * 1e9));
        const int old_slots = vcache_nslots;
        int added_slabs = 0;
        while (vcache_nslots < vcache_target_nslots) {
            const int take = std::min(g.vcache_slots_per_slab, vcache_target_nslots - vcache_nslots);
            const size_t sb = (size_t)take * vcache_slot_bytes;
            if (fr < sb + floor_b) break;
            uint8_t* ptr = nullptr;
            if (hipMalloc((void**)&ptr, sb) != hipSuccess) {
                (void)hipGetLastError();
                break;
            }
            g.vcache_slabs.push_back(ptr);
            vcache_nslots += take;
            g.vcache_nslots = vcache_nslots;
            vslots.resize((size_t)vcache_nslots, VSlot{});
            ++added_slabs;
            gpu_mem_avail(fr, tot);
        }
        const int added_slots = vcache_nslots - old_slots;
        if (added_slots <= 0) return 0;
        ap_cd.resize((size_t)total_vcache_nslots());
        // Pre-populate reclaimed slots with highest-vscore non-resident tier-2 CPU experts
        std::vector<std::pair<double, int>> cands;
        cands.reserve(41 * 512);
        for (int l = 0; l < 41; ++l) {
            for (int e = 0; e < 512; ++e) {
                const int idx = l * 512 + e;
                if (g.expert_mask.active() && g.expert_mask.is_masked(l, e)) continue;
                if (g.experts[idx].tier == 2 && !vram_flag[idx] && cpu.resident(l, e)) {
                    cands.push_back({idx < (int)vscore.size() ? vscore[idx] : 0.0, idx});
                }
            }
        }
        std::sort(cands.rbegin(), cands.rend());
        int filled = 0;
        for (const auto& kv : cands) {
            if (old_slots + filled >= vcache_nslots) break;
            const int idx = kv.second, l = idx / 512, e = idx % 512;
            CpuExpertView vw = cpu.view(l, e);
            if (!vw.body || vw.body_bytes > vcache_slot_bytes) continue;
            const int s = old_slots + filled;
            const int rp = filled % VPROM_RING;
            const bool direct_dma = pf_stream && (!pf_bounce || pf_is_pinned(vw.body, vw.body_bytes));
            if (direct_dma) {
                HCK(hipMemcpyAsync(g.vcache_slot_ptr(s), vw.body, vw.body_bytes, hipMemcpyHostToDevice, st2));
            } else {
                if (filled >= VPROM_RING) HCK(hipEventSynchronize(vprom[rp].ev_done));
                std::memcpy(vprom[rp].h_stg, vw.body, vw.body_bytes);
                HCK(hipMemcpyAsync(g.vcache_slot_ptr(s), vprom[rp].h_stg, vw.body_bytes, hipMemcpyHostToDevice, st2));
                HCK(hipEventRecord(vprom[rp].ev_done, st2));
            }
            vslots[s] = {l, e};
            vslot_of[idx] = s;
            vowner_gpu[idx] = 0;
            vram_flag[idx] = 1;
            h_experts[idx].body_off = g.vcache_slot_off(s);
            h_experts[idx].pad = 0;
            ++filled;
        }
        if (filled > 0) HCK(hipStreamSynchronize(st2));
        HCK(hipMemcpy(d_experts, h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
        ++vcache_ver;
        vc_reclaims += (uint64_t)added_slots;
#if !HY4_CUDA
        hipv2::hip_v2_stats().vc_reclaims.fetch_add((uint64_t)added_slots, std::memory_order_relaxed);
#endif
        fprintf(stderr, "[vcache] reclaimed %d slab(s) (+%d slots, %d populated, %.2f GB) -> %d/%d adaptive slots active\n",
                added_slabs, added_slots, filled, (added_slots * (double)vcache_slot_bytes) / 1e9, vcache_nslots, vcache_target_nslots);
        return added_slots;
    }

    // A13: Export accumulated runtime routing frequencies as a calibrated STRP v2 profile for future runs.
    bool save_expert_profile(const std::string& out_path) const {
        if (out_path.empty()) return false;
        strata::hy4_flash::ZipfExpertProfile zp{};
        zp.n_layers = 41;
        zp.n_expert = 512;
        zp.slots = 41 * 512;
        zp.version = 2u;
        zp.p_hit.assign(41 * 512, 0.0f);
        std::vector<std::pair<float, int>> all_ranked;
        all_ranked.reserve(41 * 512);
        for (int l = 0; l < 41; ++l) {
            double sum = 0.0;
            double row[512];
            for (int e = 0; e < 512; ++e) {
                const size_t idx = (size_t)l * 512 + (size_t)e;
                double w = 0.0;
                if (idx < zipf_ema.size()) w += (double)zipf_ema[idx];
                if (idx < ap_usage.size()) w += (double)ap_usage[idx];
                if (idx < vscore.size() && vscore[idx] > 0.0 && vcache_inv_scale > 0.0) w += vscore[idx] / vcache_inv_scale;
                if (idx < g.expert_heat.size() && g.expert_heat[idx] > 0.0f) w += 0.25 * (double)g.expert_heat[idx];
                if (!(w > 0.0)) w = 1e-6;
                row[e] = w;
                sum += w;
            }
            for (int e = 0; e < 512; ++e) {
                const float ph = (float)(row[e] / std::max(sum, 1e-12));
                zp.p_hit[(size_t)l * 512 + (size_t)e] = ph;
                all_ranked.push_back({ph, l * 512 + e});
            }
        }
        std::stable_sort(all_ranked.begin(), all_ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        zp.ranked.reserve(all_ranked.size());
        for (const auto& kv : all_ranked) zp.ranked.emplace_back(kv.second / 512, kv.second % 512);
        std::string werr;
        if (!strata::hy4_flash::write_strp_profile(out_path, zp, true, werr)) {
            fprintf(stderr, "[expert-profile] failed to save %s: %s\n", out_path.c_str(), werr.c_str());
            return false;
        }
        fprintf(stderr, "[expert-profile] saved STRP v2 profile (%zu experts) -> %s\n", zp.ranked.size(), out_path.c_str());
        return true;
    }
    double t_cpu_wait = 0;  // host time spent waiting for the CPU experts after the GPU work was queued (layer sum)

    // Multi-GPU expert-parallel peer state (secondary GPUs holding hot static + adaptive vcache experts via --gpus 0,1,...)
    struct PeerRun {
        static constexpr int PEER_VPROM_RING = 8;
        int dev = 0;
        size_t peer_idx = 0;
        bool can_p2p = false;
        uint8_t has_layer[41] = {};  // 1 iff peer holds >= 1 expert (static or vcache) for MoE layer ml
        hipStream_t st = nullptr;
        hipStream_t st_vprom = nullptr;
        hipEvent_t ev_in = nullptr, ev_out = nullptr;
        ExpertDev* d_experts = nullptr;
        ExpertDev* h_experts = nullptr;  // pinned host mirror for L4 per-peer adaptive vcache updates
        int vcache_nslots = 0;
        size_t vcache_slot_bytes = 0;
        std::vector<VSlot> vslots;
        VProm vprom[PEER_VPROM_RING];
        __half* z_h = nullptr;
        int32_t* idx = nullptr;
        float *w = nullptr, *zout = nullptr;
        void* moe_ws = nullptr;
        float* d_zpeer0 = nullptr;  // on primary GPU 0
        // Host-pinned bounce buffers (allocated only when !can_p2p so multi-GPU works without PCIe P2P BAR)
        __half* h_z = nullptr;
        int32_t* h_idx = nullptr;
        float *h_w = nullptr, *h_zout = nullptr;
    };
    std::vector<PeerRun> peer_runs;
    void destroy_peer_runs() {
#if HY4_CUDA || HY4_HIP_PEERS
        for (auto& pr : peer_runs) {
            HCK(hipSetDevice(g.primary_gpu));
            if (pr.ev_in) { (void)hipEventDestroy(pr.ev_in); pr.ev_in = nullptr; }
            if (pr.d_zpeer0) { (void)hipFree(pr.d_zpeer0); pr.d_zpeer0 = nullptr; }
            if (pr.h_z) { (void)hipHostFree(pr.h_z); pr.h_z = nullptr; }
            if (pr.h_idx) { (void)hipHostFree(pr.h_idx); pr.h_idx = nullptr; }
            if (pr.h_w) { (void)hipHostFree(pr.h_w); pr.h_w = nullptr; }
            if (pr.h_zout) { (void)hipHostFree(pr.h_zout); pr.h_zout = nullptr; }
            if (pr.h_experts) { (void)hipHostFree(pr.h_experts); pr.h_experts = nullptr; }
            HCK(hipSetDevice(pr.dev));
            for (int p = 0; p < PeerRun::PEER_VPROM_RING; ++p) {
                if (pr.vprom[p].ev_done) { (void)hipEventDestroy(pr.vprom[p].ev_done); pr.vprom[p].ev_done = nullptr; }
                if (pr.vprom[p].ev_evict) { (void)hipEventDestroy(pr.vprom[p].ev_evict); pr.vprom[p].ev_evict = nullptr; }
                if (pr.vprom[p].h_stg) { (void)hipHostFree(pr.vprom[p].h_stg); pr.vprom[p].h_stg = nullptr; }
            }
            if (pr.st_vprom) { (void)hipStreamDestroy(pr.st_vprom); pr.st_vprom = nullptr; }
            if (pr.ev_out) { (void)hipEventDestroy(pr.ev_out); pr.ev_out = nullptr; }
            if (pr.st) { (void)hipStreamDestroy(pr.st); pr.st = nullptr; }
            if (pr.d_experts) { (void)hipFree(pr.d_experts); pr.d_experts = nullptr; }
            if (pr.z_h) { (void)hipFree(pr.z_h); pr.z_h = nullptr; }
            if (pr.idx) { (void)hipFree(pr.idx); pr.idx = nullptr; }
            if (pr.w) { (void)hipFree(pr.w); pr.w = nullptr; }
            if (pr.zout) { (void)hipFree(pr.zout); pr.zout = nullptr; }
            if (pr.moe_ws) { (void)hipFree(pr.moe_ws); pr.moe_ws = nullptr; }
        }
        if (!peer_runs.empty()) HCK(hipSetDevice(g.primary_gpu));
        peer_runs.clear();
#endif
    }
#ifdef STRATA_HY4_DISTRIBUTED
    RemoteExperts* remote_experts = nullptr;
    void reduce_remote_experts(int il, int T) {
        const float* local = skd::moe_ws_split(T <= 8 ? moe_ws_dec : moe_ws, T * MOE_TOPK).y;
        hipLaunchKernelGGL(k_moe_reduce_remote, dim3(T), dim3(256), 0, st, local, remote_experts->result(), zout_f,
                           d_experts + size_t(il - 1) * MOE_E, moe_idx);
    }
#endif
    bool has_expert_peers() const {
#ifdef STRATA_HY4_DISTRIBUTED
        if (remote_experts) return true;
#endif
        return !peer_runs.empty();
    }
    void peers_launch(int il, int T) {
#if HY4_CUDA || HY4_HIP_PEERS
#ifdef STRATA_HY4_DISTRIBUTED
        if (remote_experts) {
            remote_experts->submit(il, T, z_h, moe_idx, moe_w, st);
            return;
        }
#endif
        if (peer_runs.empty()) return;
        const size_t nz = (size_t)T * 1536;
        for (size_t p = 0; p < peer_runs.size(); ++p) {
            PeerRun& pr = peer_runs[p];
            if (!pr.has_layer[il - 1]) continue;
            if (!pr.can_p2p) {
                HCK(hipMemcpyAsync(pr.h_z, z_h, nz * 2, hipMemcpyDeviceToHost, st));
                HCK(hipMemcpyAsync(pr.h_idx, moe_idx, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
                HCK(hipMemcpyAsync(pr.h_w, moe_w, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
            }
            HCK(hipEventRecord(pr.ev_in, st));
            HCK(hipSetDevice(pr.dev));
            HCK(hipStreamWaitEvent(pr.st, pr.ev_in, 0));
            if (pr.can_p2p) {
                HCK(hipMemcpyPeerAsync(pr.z_h, pr.dev, z_h, g.primary_gpu, nz * 2, pr.st));
                HCK(hipMemcpyPeerAsync(pr.idx, pr.dev, moe_idx, g.primary_gpu, (size_t)T * 16 * 4, pr.st));
                HCK(hipMemcpyPeerAsync(pr.w, pr.dev, moe_w, g.primary_gpu, (size_t)T * 16 * 4, pr.st));
            } else {
                HCK(hipMemcpyAsync(pr.z_h, pr.h_z, nz * 2, hipMemcpyHostToDevice, pr.st));
                HCK(hipMemcpyAsync(pr.idx, pr.h_idx, (size_t)T * 16 * 4, hipMemcpyHostToDevice, pr.st));
                HCK(hipMemcpyAsync(pr.w, pr.h_w, (size_t)T * 16 * 4, hipMemcpyHostToDevice, pr.st));
            }
            moe_experts(pr.st, g.peers[pr.peer_idx].d_sec4, pr.d_experts + (size_t)(il - 1) * 512, pr.z_h, pr.idx, pr.w, pr.zout, T, pr.moe_ws);
            if (pr.can_p2p) {
                HCK(hipMemcpyPeerAsync(pr.d_zpeer0, g.primary_gpu, pr.zout, pr.dev, nz * 4, pr.st));
            } else {
                HCK(hipMemcpyAsync(pr.h_zout, pr.zout, nz * 4, hipMemcpyDeviceToHost, pr.st));
            }
            HCK(hipEventRecord(pr.ev_out, pr.st));
            HCK(hipSetDevice(g.primary_gpu));
        }
#else
        (void)il; (void)T;
#endif
    }
    void peers_gather([[maybe_unused]] int il, int T) {
#if HY4_CUDA || HY4_HIP_PEERS
        const size_t nz = (size_t)T * 1536;
#ifdef STRATA_HY4_DISTRIBUTED
        if (remote_experts) {
            remote_experts->wait();
            reduce_remote_experts(il, T);
            return;
        }
#endif
        for (auto& pr : peer_runs) {
            if (!pr.has_layer[il - 1]) continue;
            HCK(hipStreamWaitEvent(st, pr.ev_out, 0));
            if (!pr.can_p2p) {
                HCK(hipMemcpyAsync(pr.d_zpeer0, pr.h_zout, nz * 4, hipMemcpyHostToDevice, st));
            }
            hipLaunchKernelGGL(k_add_inplace, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, (const float*)pr.d_zpeer0, nz);
        }
#else
        (void)T;
#endif
    }

    // CUDA Graph capture & replay for decode (M=1) and verify (M=2..8, linear or Tree-8): collapses ~2,200 tiny launches into 1-3 graph launches (all-VRAM) or 84 launches (hybrid)
    struct DevStepArgs {
        int p0;
        int idx_G;
        int is_tree;
        TreePos mla_tp;
        MlaAttnArgs::TreeDev mla_tree;
        idx::IdxTree idx_tp;
    };
    DevStepArgs *h_step = nullptr, *d_step = nullptr;
    int32_t* h_ids = nullptr;  // pinned staging for token ids [<= 16]
    bool cuda_graph_on = false;
    bool capturing = false;
    bool cg_last_captured = false;  // #636: true when last forward_chunk captured a new GPU Graph (excluded from Spec::tver EMA/backoff)
    int cap_score_grid = 0;
#if HY4_HAS_GRAPHS
    struct CgKey {
        int T, is_tree, use_list, s_causal, s_swa, score_grid, dfly_cap, route_now, nof, kv_is_host, kv_q8, slots_sparse, engram_ready, hyb, n_peers;
        int lin_gemv_max, moe_dec_max, int8_mma, dp4a, mla_ws_gen, doorbell_hyb, tail_skip;
        bool operator==(const CgKey& o) const { return std::memcmp(this, &o, sizeof(CgKey)) == 0; }
    };
#if !HY4_CUDA
    HybDoorbellShared* h_hyb_bell = nullptr;
    HybDoorbellShared* d_hyb_bell = nullptr;
    HybDoorbellDevState* d_hyb_bell_state = nullptr;
    uint8_t* d_hyb_tier_ge2 = nullptr;
    void* d_hyb_pcie_ws = nullptr;
    __half* d_hyb_pcie_zh = nullptr;
    float* d_hyb_pcie_zout = nullptr;
    double hyb_db_pcie_share = 0.25;
    std::vector<float> hyb_db_zin_wb;
    std::vector<float> hyb_db_zcpu_wb;
    uint32_t hyb_db_served_seq = 0;
    uint32_t hyb_db_want_seg = 0;
    int hyb_db_max_T = 8;
    bool hyb_doorbell_ready = false;
    bool hyb_doorbell_disabled = false;

    bool hyb_doorbell_active(int T = 1) const {
        return hyb_doorbell_ready && !hyb_doorbell_disabled && hyb && !has_cold && peer_runs.empty() && T >= 1 && T <= hyb_db_max_T;
    }
    void hyb_doorbell_destroy() {
        if (h_hyb_bell) { (void)hipHostFree(h_hyb_bell); h_hyb_bell = nullptr; d_hyb_bell = nullptr; }
        if (d_hyb_bell_state) { (void)hipFree(d_hyb_bell_state); d_hyb_bell_state = nullptr; }
        if (d_hyb_tier_ge2) { (void)hipFree(d_hyb_tier_ge2); d_hyb_tier_ge2 = nullptr; }
        if (d_hyb_pcie_ws) { (void)hipFree(d_hyb_pcie_ws); d_hyb_pcie_ws = nullptr; }
        if (d_hyb_pcie_zh) { (void)hipFree(d_hyb_pcie_zh); d_hyb_pcie_zh = nullptr; }
        if (d_hyb_pcie_zout) { (void)hipFree(d_hyb_pcie_zout); d_hyb_pcie_zout = nullptr; }
        hyb_db_zin_wb.clear(); hyb_db_zcpu_wb.clear(); hyb_doorbell_ready = false;
    }
    void hyb_doorbell_init() {
        hyb_doorbell_destroy();
        if (!hyb || has_cold || !peer_runs.empty() || !cuda_graph_on) return;
        if (const char* db_env = getenv("HY4_HIP_DOORBELL"); db_env && atoi(db_env) == 0) return;
        const char* mt_env = getenv("HY4_HIP_DOORBELL_MAX_T");
        hyb_db_max_T = mt_env ? std::max(1, std::min(8, atoi(mt_env))) : 8;
        void *hp = nullptr, *dp = nullptr;
        if (hipHostMalloc(&hp, sizeof(HybDoorbellShared), hipHostMallocMapped) != hipSuccess || !hp) { (void)hipGetLastError(); return; }
        std::memset(hp, 0, sizeof(HybDoorbellShared));
        if (hipHostGetDevicePointer(&dp, hp, 0) != hipSuccess || !dp) { (void)hipGetLastError(); (void)hipHostFree(hp); return; }
        h_hyb_bell = reinterpret_cast<HybDoorbellShared*>(hp);
        d_hyb_bell = reinterpret_cast<HybDoorbellShared*>(dp);
        if (hipMalloc((void**)&d_hyb_bell_state, sizeof(HybDoorbellDevState)) != hipSuccess || !d_hyb_bell_state) {
            (void)hipGetLastError(); hyb_doorbell_destroy(); return;
        }
        HCK(hipMemset(d_hyb_bell_state, 0, sizeof(HybDoorbellDevState)));
        std::vector<uint8_t> h_t2(41 * 512, 0);
        for (size_t i = 0; i < 41 * 512 && i < g.experts.size(); ++i) h_t2[i] = (g.experts[i].tier >= 2) ? 1 : 0;
        if (hipMalloc((void**)&d_hyb_tier_ge2, 41 * 512) != hipSuccess || !d_hyb_tier_ge2) {
            (void)hipGetLastError(); hyb_doorbell_destroy(); return;
        }
        HCK(hipMemcpy(d_hyb_tier_ge2, h_t2.data(), 41 * 512, hipMemcpyHostToDevice));
        if (hyb_db_max_T >= 2) {
            if (hipMalloc(&d_hyb_pcie_ws, moe_ws_bytes(8)) != hipSuccess ||
                hipMalloc((void**)&d_hyb_pcie_zh, (size_t)8 * 1536 * sizeof(__half)) != hipSuccess ||
                hipMalloc((void**)&d_hyb_pcie_zout, (size_t)8 * 1536 * sizeof(float)) != hipSuccess) {
                (void)hipGetLastError();
                if (d_hyb_pcie_ws) { (void)hipFree(d_hyb_pcie_ws); d_hyb_pcie_ws = nullptr; }
                if (d_hyb_pcie_zh) { (void)hipFree(d_hyb_pcie_zh); d_hyb_pcie_zh = nullptr; }
                if (d_hyb_pcie_zout) { (void)hipFree(d_hyb_pcie_zout); d_hyb_pcie_zout = nullptr; }
            }
        }
        hyb_db_pcie_share = (dec_pcie_share >= 0.0) ? std::min(1.0, dec_pcie_share) : 0.25;
        hyb_db_zin_wb.assign((size_t)hyb_db_max_T * 1536, 0.0f);
        hyb_db_zcpu_wb.assign((size_t)hyb_db_max_T * 1536, 0.0f);
        hyb_db_served_seq = 0; hyb_db_want_seg = 0; hyb_doorbell_ready = true;
        fprintf(stderr, "[hybrid] HIP zero-doorbell monolithic graph ready (max_T=%d, pcie_assist=%d)\n",
                hyb_db_max_T, d_hyb_pcie_ws != nullptr ? 1 : 0);
    }
#endif
    struct CgEntry {
        CgKey key;
        hipGraphExec_t g_l0 = nullptr;       // embed + L0 (or all 42 layers when !engram_ready && !hyb && n_peers==0)
        hipGraphExec_t g_l1_10 = nullptr;    // L1 .. emeta.layers[1]-1 (when engram_ready && !hyb && n_peers==0)
        hipGraphExec_t g_l11_41 = nullptr;   // emeta.layers[1] .. 41 (when engram_ready && !hyb && n_peers==0)
        hipGraphExec_t g_pre[41] = {};       // hybrid / multi-GPU: per-MoE-layer pre segment
        hipGraphExec_t g_gpuexp[41] = {};    // hybrid / multi-GPU: per-MoE-layer GPU-expert + shared segment
        hipGraphExec_t g_tail_last = nullptr; // hybrid / multi-GPU: layer 41 post tail
        std::vector<std::array<hipGraphExec_t, 41>> g_peers;  // multi-GPU: per-peer moe_experts graphs
        void destroy() {
            auto d = [](hipGraphExec_t& e) { if (e) { (void)hipGraphExecDestroy(e); e = nullptr; } };
            d(g_l0); d(g_l1_10); d(g_l11_41); d(g_tail_last);
            for (int i = 0; i < 41; ++i) { d(g_pre[i]); d(g_gpuexp[i]); }
            for (auto& arr : g_peers) for (int i = 0; i < 41; ++i) d(arr[i]);
            g_peers.clear();
        }
    };
    std::vector<CgEntry> cg_cache;
    void cg_clear() {
        for (auto& e : cg_cache) e.destroy();
        cg_cache.clear();
    }
    void cleanup_extra_host_() {
        sc_free();
#if !HY4_CUDA
        hyb_doorbell_destroy();
#endif
        if (d_pf_gpu_masks) { (void)hipFree(d_pf_gpu_masks); d_pf_gpu_masks = nullptr; }
        for (const auto& rg : pf_pinned_regs) {
            if (rg.first) { (void)hipHostUnregister(rg.first); (void)hipGetLastError(); }
        }
        pf_pinned_regs.clear();
        for (void* hp : kv_host_ptrs) {
            if (hp) (void)hipHostFree(hp);
        }
        kv_host_ptrs.clear();
        for (__half* dp : kcache_res) { if (dp) (void)hipFree(dp); }
        for (__half* dp : ivg_res) { if (dp) (void)hipFree(dp); }
        for (__half* dp : pooled_res) { if (dp) (void)hipFree(dp); }
        kcache_res.clear();
        ivg_res.clear();
        pooled_res.clear();
        h_kcache_full.clear(); h_ivg_full.clear(); h_pooled_full.clear();
        d_kcache_full.clear(); d_ivg_full.clear(); d_pooled_full.clear();
    }
    ~Runner() {
        cg_clear();
        destroy_peer_runs();
        cleanup_extra_host_();
        if (h_experts) { (void)hipHostFree(h_experts); h_experts = nullptr; }
        if (h_hyb_pack) { (void)hipHostFree(h_hyb_pack); h_hyb_pack = nullptr; }
        if (h_argmax) { (void)hipHostFree(h_argmax); h_argmax = nullptr; }
        if (d_topk_ids) { (void)hipFree(d_topk_ids); d_topk_ids = nullptr; }
        if (d_topk_vals) { (void)hipFree(d_topk_vals); d_topk_vals = nullptr; }
        if (d_topk_nf) { (void)hipFree(d_topk_nf); d_topk_nf = nullptr; }
        if (h_topk_ids) { (void)hipHostFree(h_topk_ids); h_topk_ids = nullptr; }
        if (h_topk_vals) { (void)hipHostFree(h_topk_vals); h_topk_vals = nullptr; }
        if (h_topk_nf) { (void)hipHostFree(h_topk_nf); h_topk_nf = nullptr; }
        if (d_pen_ids) { (void)hipFree(d_pen_ids); d_pen_ids = nullptr; }
        if (d_pen_cnt) { (void)hipFree(d_pen_cnt); d_pen_cnt = nullptr; }
        if (h_pen_ids) { (void)hipHostFree(h_pen_ids); h_pen_ids = nullptr; }
        if (h_pen_cnt) { (void)hipHostFree(h_pen_cnt); h_pen_cnt = nullptr; }
        if (d_extra_ids) { (void)hipFree(d_extra_ids); d_extra_ids = nullptr; }
        if (d_extra_n) { (void)hipFree(d_extra_n); d_extra_n = nullptr; }
        if (h_extra_ids) { (void)hipHostFree(h_extra_ids); h_extra_ids = nullptr; }
        if (h_extra_n) { (void)hipHostFree(h_extra_n); h_extra_n = nullptr; }
    }
#else
    void cleanup_extra_host_() {
        sc_free();
        if (d_pf_gpu_masks) { (void)hipFree(d_pf_gpu_masks); d_pf_gpu_masks = nullptr; }
        for (const auto& rg : pf_pinned_regs) {
            if (rg.first) { (void)hipHostUnregister(rg.first); (void)hipGetLastError(); }
        }
        pf_pinned_regs.clear();
        for (void* hp : kv_host_ptrs) {
            if (hp) (void)hipHostFree(hp);
        }
        kv_host_ptrs.clear();
        for (__half* dp : kcache_res) { if (dp) (void)hipFree(dp); }
        for (__half* dp : ivg_res) { if (dp) (void)hipFree(dp); }
        for (__half* dp : pooled_res) { if (dp) (void)hipFree(dp); }
        kcache_res.clear();
        ivg_res.clear();
        pooled_res.clear();
        h_kcache_full.clear(); h_ivg_full.clear(); h_pooled_full.clear();
        d_kcache_full.clear(); d_ivg_full.clear(); d_pooled_full.clear();
    }
    ~Runner() {
        destroy_peer_runs();
        cleanup_extra_host_();
        if (h_experts) { (void)hipHostFree(h_experts); h_experts = nullptr; }
        if (h_hyb_pack) { (void)hipHostFree(h_hyb_pack); h_hyb_pack = nullptr; }
        if (h_argmax) { (void)hipHostFree(h_argmax); h_argmax = nullptr; }
        if (d_topk_ids) { (void)hipFree(d_topk_ids); d_topk_ids = nullptr; }
        if (d_topk_vals) { (void)hipFree(d_topk_vals); d_topk_vals = nullptr; }
        if (d_topk_nf) { (void)hipFree(d_topk_nf); d_topk_nf = nullptr; }
        if (h_topk_ids) { (void)hipHostFree(h_topk_ids); h_topk_ids = nullptr; }
        if (h_topk_vals) { (void)hipHostFree(h_topk_vals); h_topk_vals = nullptr; }
        if (h_topk_nf) { (void)hipHostFree(h_topk_nf); h_topk_nf = nullptr; }
        if (d_pen_ids) { (void)hipFree(d_pen_ids); d_pen_ids = nullptr; }
        if (d_pen_cnt) { (void)hipFree(d_pen_cnt); d_pen_cnt = nullptr; }
        if (h_pen_ids) { (void)hipHostFree(h_pen_ids); h_pen_ids = nullptr; }
        if (h_pen_cnt) { (void)hipHostFree(h_pen_cnt); h_pen_cnt = nullptr; }
        if (d_extra_ids) { (void)hipFree(d_extra_ids); d_extra_ids = nullptr; }
        if (d_extra_n) { (void)hipFree(d_extra_n); d_extra_n = nullptr; }
        if (h_extra_ids) { (void)hipHostFree(h_extra_ids); h_extra_ids = nullptr; }
        if (h_extra_n) { (void)hipHostFree(h_extra_n); h_extra_n = nullptr; }
    }
#endif

    Runner(GpuModel& gm, int max_ctx_, int max_chunk) : g(gm), c(gm.man.c), max_ctx(max_ctx_), Tc(max_chunk) {}

    // big, rarely-touched state (sparse-layer KV cache, IndexPool, kv_b absorbed copies): VRAM when it fits and HY4_KV_HOST != 1, otherwise pinned host memory mapped into the
    // device address space (the kernels read it over PCIe: attention only reads the 2048 selected keys of a sparse layer, the pool scoring is served by L2 after the first block)
    size_t host_big_bytes = 0;
    // `bit` selects the class: 1 = sparse KV rows + Vt, 2 = absorbed wk_b/wv_b, 4 = IndexPool state (pooled keys, iv/ig). HY4_KV_HOST is a bit mask of the classes forced to host memory
    // (plan_memory sets it from the card size and the context); a class that is not forced still falls back to host memory when VRAM runs out.
    template <class T> T* dalloc_big(size_t n, const char* what, int bit) {
        const size_t bytes = n * sizeof(T);
        const char* e = getenv("HY4_KV_HOST");
        const int mode = e ? atoi(e) : 0;
        const bool forced = (mode & bit) != 0;
        void* p = nullptr;
        if (!forced) {
            size_t fr = 0, tot = 0;
            gpu_mem_avail(fr, tot);
            if (fr > bytes + ((size_t)300 << 20)) {
                if (hipMalloc(&p, bytes) == hipSuccess) {
                    HCK(hipMemset(p, 0, bytes));
                    return (T*)p;
                }
                (void)hipGetLastError();
            }
        }
        void *hp = nullptr, *dp = nullptr;
        HCK(hipHostMalloc(&hp, bytes, hipHostMallocMapped));
        memset(hp, 0, bytes);
        HCK(hipHostGetDevicePointer(&dp, hp, 0));
        host_big_bytes += bytes;
        fprintf(stderr, "[runner] %s: %.2f GB in pinned host memory (read by the GPU)\n", what, bytes / 1e9);
        return (T*)dp;
    }
    // A failed device allocation says how big it was and how much the card had left (#6744: "HIP error 2" alone could not say which buffer ran out).
    static void alloc_failed_note(hipError_t e, size_t bytes, const char* what) {
        if (e == hipSuccess) return;
        size_t fr = 0, tot = 0;
        (void)hipGetLastError();
        const bool have = hipMemGetInfo(&fr, &tot) == hipSuccess;
        fprintf(stderr, "[runner] device allocation of %.3f GB (%s) failed: %.3f GB free of %.1f GB. The context (--max-context) sets the size of the KV and index buffers; "
                        "HY4_KV_HOST=3 keeps them in pinned host memory and HY4_RESERVE_GB leaves room for them\n",
                bytes / 1e9, what, have ? fr / 1e9 : 0.0, have ? tot / 1e9 : 0.0);
    }
    template <class T> T* dalloc(size_t n) {
        T* p = nullptr;
        const hipError_t e_alloc = hipMalloc((void**)&p, n * sizeof(T));
        alloc_failed_note(e_alloc, n * sizeof(T), "dalloc");
        if (e_alloc == hipSuccess && n * sizeof(T) >= (300ull << 20) && getenv("HY4_ALLOC_TRACE")) fprintf(stderr, "[alloc] %.3f GB (%zu x %zu B)\n", n * sizeof(T) / 1e9, n, sizeof(T));
        HCK(e_alloc);
        if (getenv("HY4_POISON")) HCK(hipMemset(p, 0xFF, n * sizeof(T)));  // debug: NaN / -1 fill, finds reads of uninitialised device memory
        return p;
    }
    const void* tw(const std::string& name) const { return g.tensor_dev(name); }
    const TInfo& ti(const std::string& name) const { return g.man.get(name); }
    std::string L(int il) const { return "model.layers." + std::to_string(il); }
    int heads(int il) const { return c.is_swa[il] ? c.heads_swa : c.heads_sparse; }
    double theta(int il) const { return c.is_swa[il] ? c.theta_swa : c.theta_sparse; }

    // per-kernel timing (prof2): hipEvent pairs per labelled section, summed per label at report time
    bool prof2 = false;
    struct PEv { hipEvent_t a, b; std::string name; };
    std::vector<PEv> pev;
    std::vector<std::pair<hipEvent_t, hipEvent_t>> pev_pool;
    std::map<std::string, std::pair<double, int>> pacc;
    struct PS {
        Runner* r; bool on; size_t idx = 0;
        PS(Runner* r_, const std::string& nm) : r(r_), on(r_->prof2) {
            if (!on) return;
            PEv e;
            if (!r->pev_pool.empty()) { e.a = r->pev_pool.back().first; e.b = r->pev_pool.back().second; r->pev_pool.pop_back(); }
            else { HCK(hipEventCreate(&e.a)); HCK(hipEventCreate(&e.b)); }
            e.name = nm;
            HCK(hipEventRecord(e.a, r->st));
            idx = r->pev.size();
            r->pev.push_back(e);
        }
        ~PS() { if (on) HCK(hipEventRecord(r->pev[idx].b, r->st)); }
    };
    void pflush() {
        if (!prof2 || pev.empty()) return;
        HCK(hipStreamSynchronize(st));
        for (auto& e : pev) {
            float ms = 0;
            HCK(hipEventElapsedTime(&ms, e.a, e.b));
            auto& a = pacc[e.name];
            a.first += ms;
            a.second++;
            pev_pool.push_back({e.a, e.b});
        }
        pev.clear();
    }
    void pacc_report(const char* what, int steps) {
        if (!prof2) return;
        pflush();
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : pacc) v.push_back({kv.second.first, kv.first});
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, "[prof2 %s] per-step ms by section (sum of GPU event time / %d steps):\n", what, steps);
        double tot = 0;
        for (auto& p : v) {
            tot += p.first;
            fprintf(stderr, "  %-34s %8.3f ms  (%d calls/step)\n", p.second.c_str(), p.first / steps, pacc[p.second].second / steps);
        }
        fprintf(stderr, "  TOTAL %.3f ms\n", tot / steps);
        pacc.clear();
    }
    void lin(const std::string& name, const __half* X, float* Y, int M, __half* w16 = nullptr, size_t w16_bytes = 0) {
        const TInfo& t = ti(name);
        size_t dot = name.rfind('.', name.rfind('.') - 1);
        PS _p(this, std::string("lin ") + name.substr(name.find('.', 13) == std::string::npos ? 0 : name.find('.', 13) + 1));
        (void)dot;
#if !HY4_CUDA
        if (g.is_gguf && !dump && M >= 128 &&
            hipv2::wmma128::linear_f16_predeq_wmma128_gguf(st, t.fmt, tw(name), (int)t.rows(), (int)t.cols(), X, w16, w16_bytes, Y, M)) {
            return;
        }
        if (g.is_gguf && M >= 1 && M <= 8) {
            const int N = (int)t.rows(), K = (int)t.cols();
            if (N <= 128 && K >= 2048 && (K & 255) == 0 && ksplit_gemv_on()) {
                if (t.fmt == FMT_G_BF16 || t.fmt == FMT_G_F16) {
                    if (hipv2::sdot4::linear_ksplit_gguf(st, t.fmt, tw(name), N, K, nullptr, X, Y, M)) return;
                } else if (d_xq_tmp && is_sdot4_quant_fmt(t.fmt)) {
                    hipv2::sdot4::quantize_q8_1(st, X, d_xq_tmp, K, M);
                    if (hipv2::sdot4::linear_ksplit_gguf(st, t.fmt, tw(name), N, K, d_xq_tmp, X, Y, M)) return;
                }
            }
            if ((t.fmt == FMT_G_BF16 || t.fmt == FMT_G_F16) && bf16_lds_gemv_on()) {
                if (hipv2::sdot4::linear_sdot4_gguf(st, t.fmt, tw(name), N, K, nullptr, X, Y, M)) return;
            }
        }
#endif
#if HY4_MMA && !HY4_CUDA
        static const bool allow_w16 = !getenv("HY4_NO_W16") && skd::is_gfx12_device();
        // On RDNA4 (gfx12), dequant S_K -> FP16 once when the FP16 weight fits in the 64 MB Infinity Cache (<= 48 MiB)
        if (allow_w16 && w16 && M >= 256 && !is_gguf_fmt(t.fmt) && t.fmt != FMT_F32 && t.fmt != FMT_Q8ROW && skd::int8_wmma_mode() == 0 && (size_t)t.rows() * t.cols() * 2 <= (48ull << 20)) {
            linear_h_dequant_f16(st, t.fmt, tw(name), (int)t.rows(), (int)t.cols(), X, Y, M, w16);
            return;
        }
#else
        (void)w16;
#endif
        linear_h(st, t.fmt, tw(name), (int)t.rows(), (int)t.cols(), X, Y, M);
    }

#if !HY4_CUDA
    // Wave 5A: Selective Pre-Quantized Q8_G128 Activation + Pre-Dequantized Wq INT8 WMMA Dense GEMM
    // for the 9 non-sensitive dense projections (il >= 1, M >= 128). Reuses dead F1/F2 scratch (0 extra VRAM),
    // eliminates HAS_MIN + 64x redundant Q4_K unpack, unlocks 383/206/119 TOPS while keeping blk.0, hc_*, router,
    // q_a, lm_head, indexer.*, and engram.* in exact FP16/FP32!
    hipv2::wmma128::PreQ8Act prep_preq8(const __half* X, int M, int K, void* scratch, size_t scratch_bytes) {
        if (!g.is_gguf || dump || M < 128 || !scratch || !hipv2::wmma128::arch_supports_preq8_dense()) return {};
        PS _p(this, "preq8_quant");
        return hipv2::wmma128::quantize_x_preq8(st, X, M, K, scratch, scratch_bytes);
    }
    void lin_preq8(const std::string& name, const hipv2::wmma128::PreQ8Act& pq, void* w_scratch, size_t w_scratch_bytes,
                   const __half* X, float* Y, int M, __half* w16 = nullptr, size_t w16_bytes = 0) {
        const TInfo& t = ti(name);
        if (g.is_gguf && !dump && M >= 128 && pq.Xq && w_scratch && hipv2::wmma128::fmt_supports_i8_wmma128(t.fmt)) {
            PS _p(this, std::string("lin ") + name.substr(name.find('.', 13) == std::string::npos ? 0 : name.find('.', 13) + 1));
            if (hipv2::wmma128::linear_preq8_wmma128_gguf(st, t.fmt, tw(name), (int)t.rows(), (int)t.cols(), pq, w_scratch, w_scratch_bytes, Y)) return;
        }
        lin(name, X, Y, M, w16, w16_bytes);
    }
    void lin_preq8_oneshot(const std::string& name, const __half* X, float* Y, int M, void* scratch, size_t scratch_bytes, __half* w16 = nullptr, size_t w16_bytes = 0) {
        const TInfo& t = ti(name);
        if (g.is_gguf && !dump && M >= 128 && scratch && hipv2::wmma128::arch_supports_preq8_dense() && hipv2::wmma128::fmt_supports_i8_wmma128(t.fmt)) {
            const int N = (int)t.rows(), K = (int)t.cols();
            const size_t x_need = hipv2::wmma128::preq8_g128_bytes(M, K);
            const size_t w_need = hipv2::wmma128::preq8_g128_bytes(N, K);
            if (scratch_bytes >= x_need + w_need) {
                const auto pq = prep_preq8(X, M, K, scratch, scratch_bytes);
                if (pq.Xq) {
                    void* ws = reinterpret_cast<uint8_t*>(scratch) + pq.used_bytes;
                    const size_t ws_b = scratch_bytes - pq.used_bytes;
                    PS _p(this, std::string("lin ") + name.substr(name.find('.', 13) == std::string::npos ? 0 : name.find('.', 13) + 1));
                    if (hipv2::wmma128::linear_preq8_wmma128_gguf(st, t.fmt, tw(name), N, K, pq, ws, ws_b, Y)) return;
                }
            }
        }
        lin(name, X, Y, M, w16, w16_bytes);
    }
#endif

#if !HY4_CUDA
    static bool is_sdot4_quant_fmt(int fmt) {
        switch (fmt) {
            case FMT_G_IQ2_XXS: case FMT_G_IQ2_XS: case FMT_G_Q1_0: case FMT_G_IQ2_S:
            case FMT_G_Q2_K: case FMT_G_Q3_K:
            case FMT_G_Q8_0: case FMT_G_Q4_K: case FMT_G_Q5_K: case FMT_G_Q6_K:
            case FMT_G_IQ3_XXS: case FMT_G_IQ3_S: case FMT_G_IQ4_XS: case FMT_G_IQ4_NL:
                return true;
            default: return false;
        }
    }
    static bool ksplit_gemv_on() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("HY4_HIP_V2_KSPLIT"); v = e ? (atoi(e) != 0 ? 1 : 0) : 1; }
        return v != 0;
    }
    static bool bf16_lds_gemv_on() {
        static int v = -1;
        if (v < 0) { const char* e = getenv("HY4_HIP_V2_BF16_LDS"); v = e ? (atoi(e) != 0 ? 1 : 0) : 1; }
        return v != 0;
    }
    // Q8_1 trunk sdot4_dense & mixed-fmt gguf_linmulti_m1 rejected on R9700 silicon (-11.7% TG, +10.5 ms verify, parity drift);
    // exact FP16/sdot4 small-N K-split (N<=128) + deduplicated sdot4_moe (all 14 GGUF quants) are promoted default-ON.
    static bool sdot4_dense_on() { return false; }
    static bool linmulti_m1_on() { return false; }
    hipv2::sdot4::Hy4Q81 *d_xq_cur = nullptr, *d_xq_tmp = nullptr;
    hipv2::sdot4::LinMultiGgufPlan lm_gguf_eng[4];
    std::vector<hipv2::sdot4::LinMultiGgufPlan> lm_gguf_attn, lm_gguf_sh;
    hipv2::sdot4::LinMultiGgufPlan lm_gguf_mlp0;
    void lin_xq(const std::string& name, const hipv2::sdot4::Hy4Q81* Xq, const __half* Xh, float* Y, int M, __half* w16 = nullptr) {
        const TInfo& t = ti(name);
        if (g.is_gguf && M >= 1 && M <= 8 && sdot4_dense_on()) {
            const int N = (int)t.rows(), K = (int)t.cols();
            if (t.fmt == FMT_G_BF16 || t.fmt == FMT_G_F16) {
                if (hipv2::sdot4::linear_sdot4_gguf(st, t.fmt, tw(name), N, K, nullptr, Xh, Y, M)) return;
            } else if (Xq && is_sdot4_quant_fmt(t.fmt) && (K & 31) == 0 &&
                       (t.fmt == FMT_G_Q8_0 || t.fmt == FMT_G_IQ4_NL || (K & 255) == 0)) {
                if (hipv2::sdot4::linear_sdot4_gguf(st, t.fmt, tw(name), N, K, Xq, Xh, Y, M)) return;
            }
        }
        lin(name, Xh, Y, M, w16);
    }
    hipv2::sdot4::LinMultiGgufPlan build_gguf_lm(const std::string* names, float* const* Ys, int count) const {
        hipv2::sdot4::LinMultiGgufPlan p{};
        if (count <= 0 || count > hipv2::sdot4::LinMultiGgufPlan::kMaxJobs) return p;
        int K = 0, off = 0;
        for (int j = 0; j < count; ++j) {
            const TInfo& t = ti(names[j]);
            if (j == 0) K = (int)t.cols();
            if ((int)t.cols() != K || (K & 255) != 0 || !is_sdot4_quant_fmt(t.fmt)) return hipv2::sdot4::LinMultiGgufPlan{};
            const int N = (int)t.rows();
            p.jobs[j] = {static_cast<const uint8_t*>(tw(names[j])), Ys[j], N, t.fmt, off};
            off += (N + 7) / 8;
        }
        p.n_jobs = count;
        p.total_blocks = off;
        p.K = K;
        return p;
    }
#endif

    // ---- HY4-TUNE decode path (one token / T <= 4). HY4_TUNE = bitmask (default TUNE_DEFAULT), read once; every bit is an exact restructuring (same numbers bit for bit):
    //   2 TN_TOPK     router top-16 by rank (k_router_topk_r) instead of 16 sequential block-wide argmax rounds
    //  64 TN_NOF2H    no fp32 -> fp16 passes around moe_experts (the expert kernels read the fp32 latent z, the reduce also writes the fp16 result)
    // 256 TN_ROUTE    one token: the router kernel copies the 16 chosen experts' records, the one-token expert kernels (2 launches) replace route + gu + dn + reduce
    // 512 TN_ENG      engram layers, one token: the 5 projections in one launch
    enum { TN_TOPK = 2, TN_NOF2H = 64, TN_ROUTE = 256, TN_ENG = 512 };
    int tune = 0;
    bool route_now = false;
    ExpertDev* slot_rec = nullptr;  // [16] ExpertDev records of the chosen experts (one-token decode path)
    LinMulti lm_eng[4];             // per engram module: key_projs 0..3 + value_proj for one token
    std::vector<LinMulti> lm_attn;  // per layer: q_a + kv_a + linear_gate (T <= 8, same cur_h)
    std::vector<LinMulti> lm_sh;    // per MoE layer (il-1): shared_experts.gate + up (T <= 8, same cur_h)
    LinMulti lm_mlp0;               // layer 0: gate_proj + up_proj (T <= 8, same cur_h)
    bool lm_ok_m(int T) const {
        if (T > 8 || T > skd::lin_gemv_max_m()) return false;
#if HY4_CUDA && HY4_MMA
        if (skd::lin_dp4a()) return false;
#endif
        return true;
    }
    void tune_init() {
        const char* e = getenv("HY4_TUNE");
        tune = e ? atoi(e) : TUNE_DEFAULT;
        if (tune == 0) return;
        if (g.is_gguf) {
            // GGUF weights use dedicated GGUF decode/prefill kernels + HIP v2 M==1 GGUF LinMulti plans.
            tune &= ~(TN_ROUTE | TN_ENG);
#if !HY4_CUDA
            int n_lm = 0;
            if (engram_ready && emeta.layers.size() >= 4) {
                for (int mo = 0; mo < 4; ++mo) {
                    const std::string p = L(emeta.layers[mo]) + ".engram_layer";
                    const std::string nms[5] = {
                        p + ".key_projs.0.weight", p + ".key_projs.1.weight",
                        p + ".key_projs.2.weight", p + ".key_projs.3.weight",
                        p + ".value_proj.weight"
                    };
                    float* Ys[5] = {kv_f, kv_f + HID, kv_f + 2 * HID, kv_f + 3 * HID, kv_f + 4 * HID};
                    lm_gguf_eng[mo] = build_gguf_lm(nms, Ys, 5);
                    if (lm_gguf_eng[mo].n_jobs > 0) ++n_lm;
                }
            }
            lm_gguf_attn.assign(c.n_layers, hipv2::sdot4::LinMultiGgufPlan{});
            for (int il = 0; il < c.n_layers; ++il) {
                const std::string pa = L(il) + ".self_attn";
                const std::string nms[3] = {pa + ".q_a_proj.weight", pa + ".kv_a_proj_with_mqa.weight", pa + ".linear_gate.weight"};
                float* Ys[3] = {F1, F1 + 8192, F3_dec};
                lm_gguf_attn[il] = build_gguf_lm(nms, Ys, 3);
                if (lm_gguf_attn[il].n_jobs > 0) ++n_lm;
            }
            lm_gguf_sh.assign(c.n_layers > 1 ? c.n_layers - 1 : 0, hipv2::sdot4::LinMultiGgufPlan{});
            for (int il = 1; il < c.n_layers; ++il) {
                const std::string pm = L(il) + ".mlp";
                const std::string nms[2] = {pm + ".shared_experts.gate_proj.weight", pm + ".shared_experts.up_proj.weight"};
                float* Ys[2] = {F1, F3_dec};
                lm_gguf_sh[il - 1] = build_gguf_lm(nms, Ys, 2);
                if (lm_gguf_sh[il - 1].n_jobs > 0) ++n_lm;
            }
            {
                const std::string pm0 = L(0) + ".mlp";
                const std::string nms[2] = {pm0 + ".gate_proj.weight", pm0 + ".up_proj.weight"};
                float* Ys[2] = {F1, F2};
                lm_gguf_mlp0 = build_gguf_lm(nms, Ys, 2);
                if (lm_gguf_mlp0.n_jobs > 0) ++n_lm;
            }
            fprintf(stderr, "[tune] GGUF mode: HY4_TUNE=%d (arch=%s, gguf_linmulti_m1_plans=%d)\n",
                    tune, gq::hip_arch_label(gq::hip_device_arch()), n_lm);
#else
            fprintf(stderr, "[tune] GGUF mode: HY4_TUNE=%d (arch=%s)\n", tune, gq::hip_arch_label(gq::hip_device_arch()));
#endif
            return;
        }
        slot_rec = dalloc<ExpertDev>(16);
        HCK(hipMemset(moe_ws_dec, 0, moe_ws_bytes(8)));  // the one-token expert kernels keep their column tickets in the (otherwise unused) `fill` table of the workspace
        if (engram_ready && emeta.layers.size() >= 4) {
            for (int mo = 0; mo < 4; ++mo) {
                const std::string p = L(emeta.layers[mo]) + ".engram_layer";
                const void* W[5];
                float* Y[5];
                int N[5];
                bool ok = true;
                int fmt = -1, K = 0;
                for (int j = 0; j < 5; ++j) {
                    const std::string nm = j < 4 ? p + ".key_projs." + std::to_string(j) + ".weight" : p + ".value_proj.weight";
                    const TInfo& t = ti(nm);
                    if (j == 0) { fmt = t.fmt; K = (int)t.cols(); }
                    ok = ok && t.fmt == fmt && (int)t.cols() == K && t.fmt != FMT_Q8ROW;
                    W[j] = tw(nm);
                    Y[j] = kv_f + (size_t)j * HID;
                    N[j] = (int)t.rows();
                }
                if (ok) lm_eng[mo] = linear_multi_build(fmt, K, 5, W, Y, N);
            }
        }
        // Fuse same-input, same-format projections for decode/verify (T <= 8): q_a+kv_a+linear_gate, shared gate+up, L0 gate+up
        lm_attn.resize(c.n_layers);
        for (int il = 0; il < c.n_layers; ++il) {
            const std::string pa = L(il) + ".self_attn";
            const std::string nms[3] = {pa + ".q_a_proj.weight", pa + ".kv_a_proj_with_mqa.weight", pa + ".linear_gate.weight"};
            const void* W[3]; float* Y[3] = {F1, F1 + 8192, F3_dec}; int N[3];
            bool ok = true; int fmt = -1, K = 0;
            for (int j = 0; j < 3; ++j) {
                const TInfo& t = ti(nms[j]);
                if (j == 0) { fmt = t.fmt; K = (int)t.cols(); }
                ok = ok && t.fmt == fmt && (int)t.cols() == K && t.fmt != FMT_Q8ROW;
                W[j] = tw(nms[j]); N[j] = (int)t.rows();
            }
            if (ok) lm_attn[il] = linear_multi_build(fmt, K, 3, W, Y, N);
        }
        lm_sh.resize(c.n_layers > 1 ? c.n_layers - 1 : 0);
        for (int il = 1; il < c.n_layers; ++il) {
            const std::string pm = L(il) + ".mlp";
            const TInfo& t0 = ti(pm + ".shared_experts.gate_proj.weight");
            const TInfo& t1 = ti(pm + ".shared_experts.up_proj.weight");
            if (t0.fmt == t1.fmt && t0.cols() == t1.cols() && t0.fmt != FMT_Q8ROW) {
                const void* W[2] = {tw(pm + ".shared_experts.gate_proj.weight"), tw(pm + ".shared_experts.up_proj.weight")};
                float* Y[2] = {F1, F3_dec};
                int N[2] = {(int)t0.rows(), (int)t1.rows()};
                lm_sh[il - 1] = linear_multi_build(t0.fmt, (int)t0.cols(), 2, W, Y, N);
            }
        }
        {
            const std::string pm0 = L(0) + ".mlp";
            const TInfo& t0 = ti(pm0 + ".gate_proj.weight");
            const TInfo& t1 = ti(pm0 + ".up_proj.weight");
            if (t0.fmt == t1.fmt && t0.cols() == t1.cols() && t0.fmt != FMT_Q8ROW) {
                const void* W[2] = {tw(pm0 + ".gate_proj.weight"), tw(pm0 + ".up_proj.weight")};
                float* Y[2] = {F1, F2};
                int N[2] = {(int)t0.rows(), (int)t1.rows()};
                lm_mlp0 = linear_multi_build(t0.fmt, (int)t0.cols(), 2, W, Y, N);
            }
        }
        fprintf(stderr, "[tune] HY4_TUNE=%d\n", tune);
    }

    bool init(const std::string& engram_path, std::string& err, bool disable_engram = false) {
        skd::moe_gguf_mode() = g.is_gguf ? 1 : 0;
#if !HY4_CUDA
        if (g.is_gguf) {
            bool all_q = !g.experts.empty();
            bool any_xxs_exp = false;
            for (const auto& er : g.experts) {
                if (er.tier == 5) continue;
                const uint8_t uc = er.up_code ? er.up_code : er.gu_code;
                if (er.gu_code == FMT_G_IQ2_XXS || uc == FMT_G_IQ2_XXS || er.dn_code == FMT_G_IQ2_XXS) any_xxs_exp = true;
                if (!is_sdot4_quant_fmt(er.gu_code) || !is_sdot4_quant_fmt(uc) || !is_sdot4_quant_fmt(er.dn_code)) {
                    all_q = false;
                }
            }
            skd::moe_gguf_sdot4_ok() = all_q ? 1 : 0;
            hipv2::wmma128::moe_gguf_has_xxs() = any_xxs_exp ? 1 : 0;
        } else {
            skd::moe_gguf_sdot4_ok() = 0;
            hipv2::wmma128::moe_gguf_has_xxs() = 0;
        }
        if (g.is_gguf && gq::hip_device_arch(g.primary_gpu) == gq::HipArch::Rdna4) {
            skd::moe_dec_max_m() = 8;
        }
#endif
        HCK(hipStreamCreate(&st));
        int T = Tc;
#if !HY4_CUDA
        d_xq_cur = dalloc<hipv2::sdot4::Hy4Q81>((size_t)8 * (HID / 32));
        d_xq_tmp = dalloc<hipv2::sdot4::Hy4Q81>((size_t)8 * (16384 / 32));
#endif
        d_ids = dalloc<int32_t>(T);
        x = dalloc<float>((size_t)T * 4 * HID);
        pre = dalloc<float>(T * 4);
        post = dalloc<float>(T * 4);
        cur_h = dalloc<__half>((size_t)T * HID);
        cur_f = dalloc<float>((size_t)T * HID);
        sub = dalloc<float>((size_t)T * HID);
        size_t big = (size_t)T * 16384;
        ldS = (size_t)(max_ctx / 4 + 8);
        moe_ws_dec = dalloc<uint8_t>(moe_ws_bytes(8));
        F3_dec = dalloc<float>((size_t)8 * 16384);  // 512 KiB dedicated decode/verify scratch for fused lm_attn/lm_sh/CUDA Graphs (zero aliasing with work_arena/score)
        if (!dump) {
            const size_t arena_bytes = std::max({(size_t)2 * big * sizeof(float), (size_t)T * ldS * sizeof(float), moe_ws_bytes(T)});
            work_arena = dalloc<uint8_t>(arena_bytes);
            F1 = (float*)work_arena;
            F2 = F1 + big;
            F3 = F1;            // attention linear_gate and layer-0 down_proj; layers 1..41 use F1 + T*1536
            ctx_ws = F2;        // mla_attend stores __half[T][NH][512] = T*16384*4 bytes = big floats (F2 is dead before mla_attend)
            kv_f = F1;          // 5*T*3072 = T*15360 <= big (engram_layer runs when F1 is dead)
            score = (float*)work_arena;
            moe_ws = work_arena;
            H1 = dalloc<__half>(big);
            o_h = H1;           // o_h is only live in attention_layer; H1 is only live in mlp_layer
        } else {
            F1 = dalloc<float>(big);
            F2 = dalloc<float>(big);
            F3 = dalloc<float>(big);
            H1 = dalloc<__half>(big);
            o_h = dalloc<__half>((size_t)T * 16384);
            ctx_ws = dalloc<float>((size_t)T * 64 * 512);
            kv_f = dalloc<float>((size_t)5 * T * HID);
            score = dalloc<float>((size_t)T * ldS);
            moe_ws = dalloc<uint8_t>(moe_ws_bytes(T));
        }
        qr_h = dalloc<__half>((size_t)T * 1024);
        qa_h = dalloc<__half>((size_t)T * 64 * 576);
        z_f = dalloc<float>((size_t)T * 1536);
        z_h = dalloc<__half>((size_t)T * 1536);
        zout_f = dalloc<float>((size_t)T * 1536);
        moe_idx = dalloc<int32_t>((size_t)T * 16);
        moe_w = dalloc<float>((size_t)T * 16);
        ensure_logits(16);  // 7.7 MiB instead of Tc * vocab * 4 (1-2 GB); grows on demand for --all-logits
        d_argmax = dalloc<int32_t>(T);
        HCK(hipHostMalloc((void**)&h_argmax, sizeof(int32_t), hipHostMallocDefault));
        *h_argmax = 0;
        // A8: Tiny GPU Top-K (K <= 64) sampling buffers (~8 KiB device + ~8 KiB pinned host)
        d_topk_ids = dalloc<int32_t>(8 * 64);
        d_topk_vals = dalloc<float>(8 * 64);
        d_topk_nf = dalloc<int32_t>(8);
        HCK(hipHostMalloc((void**)&h_topk_ids, 8 * 64 * sizeof(int32_t), hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_topk_vals, 8 * 64 * sizeof(float), hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_topk_nf, 8 * sizeof(int32_t), hipHostMallocDefault));
        d_pen_ids = dalloc<int32_t>(256);
        d_pen_cnt = dalloc<int32_t>(256);
        HCK(hipHostMalloc((void**)&h_pen_ids, 256 * sizeof(int32_t), hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_pen_cnt, 256 * sizeof(int32_t), hipHostMallocDefault));
        d_extra_ids = dalloc<int32_t>(8 * 8);
        d_extra_n = dalloc<int32_t>(8);
        HCK(hipHostMalloc((void**)&h_extra_ids, 8 * 8 * sizeof(int32_t), hipHostMallocDefault));
        HCK(hipHostMalloc((void**)&h_extra_n, 8 * sizeof(int32_t), hipHostMallocDefault));
        mla_ws_bytes = 0;
        mla_ws = nullptr;
        // experts table (pinned host mirror for non-blocking vcache H2D updates)
        {
            HCK(hipHostMalloc((void**)&h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipHostMallocDefault));
            for (int i = 0; i < 41 * 512; ++i) {
                const ExpertRef& e = g.experts[i];
                h_experts[i].body_off = e.body_off;
                h_experts[i].dn_off = e.dn_off;
                h_experts[i].gu_code = e.gu_code;
                h_experts[i].dn_code = e.dn_code;
                h_experts[i].pad = (e.tier >= 2) ? 1 : 0;  // CPU (2), cold-SSD (3), or peer-GPU (4) skipped by GPU 0; tier 0 (VRAM) & tier 1 (pinned host) run on GPU 0
                h_experts[i].up_code = e.up_code;
            }
            d_experts = dalloc<ExpertDev>(41 * 512);
            HCK(hipMemcpy(d_experts, h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
        }
#if HY4_CUDA || HY4_HIP_PEERS
#ifdef STRATA_HY4_DISTRIBUTED
        if (remote_experts) skd::moe_has_cpu() = 1;
#endif
        if (!g.peers.empty()) {
            peer_runs.clear();
            int p2p_cnt = 0;
            for (size_t p = 0; p < g.peers.size(); ++p) {
                if (g.peers[p].n_experts == 0 && g.peers[p].vcache_nslots == 0) continue;
                peer_runs.emplace_back();
                PeerRun& pr = peer_runs.back();
                pr.dev = g.peers[p].dev;
                pr.peer_idx = p;
                pr.can_p2p = g.peers[p].can_p2p;
                pr.vcache_nslots = g.peers[p].vcache_nslots;
                pr.vcache_slot_bytes = g.peers[p].vcache_slot_bytes;
                if (pr.can_p2p) ++p2p_cnt;
                pr.d_zpeer0 = dalloc<float>((size_t)Tc * 1536);
                HCK(hipEventCreateWithFlags(&pr.ev_in, hipEventDisableTiming));
                if (!pr.can_p2p) {
                    HCK(hipHostMalloc((void**)&pr.h_z, (size_t)Tc * 1536 * 2, hipHostMallocPortable));
                    HCK(hipHostMalloc((void**)&pr.h_idx, (size_t)Tc * 16 * 4, hipHostMallocPortable));
                    HCK(hipHostMalloc((void**)&pr.h_w, (size_t)Tc * 16 * 4, hipHostMallocPortable));
                    HCK(hipHostMalloc((void**)&pr.h_zout, (size_t)Tc * 1536 * 4, hipHostMallocPortable));
                }
                HCK(hipHostMalloc((void**)&pr.h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipHostMallocPortable));
                HCK(hipSetDevice(pr.dev));
                HCK(hipStreamCreate(&pr.st));
                HCK(hipEventCreateWithFlags(&pr.ev_out, hipEventDisableTiming));
                std::memset(pr.has_layer, pr.vcache_nslots > 0 ? 1 : 0, sizeof(pr.has_layer));
                for (int i = 0; i < 41 * 512; ++i) {
                    const ExpertRef& e = g.peers[p].experts[i];
                    pr.h_experts[i].body_off = e.body_off;
                    pr.h_experts[i].dn_off = e.dn_off;
                    pr.h_experts[i].gu_code = e.gu_code;
                    pr.h_experts[i].dn_code = e.dn_code;
                    pr.h_experts[i].pad = (e.tier != 0) ? 1 : 0;
                    pr.h_experts[i].up_code = e.up_code;
                    if (e.tier == 0) pr.has_layer[i / 512] = 1;
                }
                HCK(hipMalloc((void**)&pr.d_experts, (size_t)41 * 512 * sizeof(ExpertDev)));
                HCK(hipMemcpy(pr.d_experts, pr.h_experts, (size_t)41 * 512 * sizeof(ExpertDev), hipMemcpyHostToDevice));
                HCK(hipMalloc((void**)&pr.z_h, (size_t)Tc * 1536 * 2));
                HCK(hipMalloc((void**)&pr.idx, (size_t)Tc * 16 * 4));
                HCK(hipMalloc((void**)&pr.w, (size_t)Tc * 16 * 4));
                HCK(hipMalloc((void**)&pr.zout, (size_t)Tc * 1536 * 4));
                HCK(hipMalloc(&pr.moe_ws, moe_ws_bytes(Tc)));
                HCK(hipSetDevice(g.primary_gpu));
            }
            if (!peer_runs.empty()) {
                (void)skd::moe_dec_max_m();  // PR #7351: initialize primary device tuning before peer launches
                (void)skd::lin_gemv_max_m();
                skd::moe_has_cpu() = 1;  // zero w.y on every GPU so partial sums add cleanly
                fprintf(stderr, "[runner] multi-GPU expert-parallel active across %zu GPUs (p2p=%d/%zu, bounce=%zu)\n",
                        1 + peer_runs.size(), p2p_cnt, peer_runs.size(), peer_runs.size() - (size_t)p2p_cnt);
            }
        }
#endif
        if (!g.cpu_mask.empty()) {
            const size_t nz = (size_t)Tc * 1536;
            HCK(hipHostMalloc((void**)&h_z, nz * 4, hipHostMallocDefault));
            HCK(hipHostMalloc((void**)&h_zcpu, nz * 4, hipHostMallocDefault));
            HCK(hipHostMalloc((void**)&h_w, (size_t)Tc * 16 * 4, hipHostMallocDefault));
            HCK(hipHostMalloc((void**)&h_idx, (size_t)Tc * 16 * 4, hipHostMallocDefault));
            HCK(hipHostMalloc((void**)&h_hyb_pack, (size_t)16 * 1568 * 4, hipHostMallocDefault));
            d_hyb_pack = dalloc<uint32_t>((size_t)16 * 1568);
            d_zcpu = dalloc<float>(nz);
            HCK(hipMemset(d_zcpu, 0, nz * 4));
            d_zcpu_dirty = false;
            HCK(hipEventCreateWithFlags(&ev_hyb, hipEventDisableTiming));
            int nth = getenv("HY4_CPU_THREADS") ? atoi(getenv("HY4_CPU_THREADS")) : CpuExperts::default_threads();
            if (g.is_gguf) {
                if (!cpu.init_gguf(g.path, nth, g.gguf_expert_locs, &g.cpu_mask, err)) return false;
                // Sync any experts demoted from RAM to NVMe by Linux VmSwap container-cap guard!
                size_t demoted = 0;
                for (int l = 0; l < 41; ++l) {
                    for (int e = 0; e < 512; ++e) {
                        const int idx = l * 512 + e;
                        if (g.experts[idx].tier == 2 && !cpu.resident(l, e)) {
                            if (g.cold_mask.empty()) g.cold_mask.assign(41, std::vector<bool>(512, false));
                            g.cold_mask[(size_t)l][(size_t)e] = true;
                            g.cpu_mask[(size_t)l][(size_t)e] = false;
                            g.experts[idx].tier = 3;
                            ++demoted;
                        }
                    }
                }
                if (demoted > 0) pf_swap_capped = true;
            } else {
                if (!cpu.init(g.path, nth, &g.cpu_mask, err)) return false;
            }
            if (!g.cold_mask.empty()) {
#if HY4_COLD_API
                if (!cpu.set_cold_experts(g.cold_mask, err)) return false;
#else
                err = "cold experts need hy4_cpu_experts with set_cold_experts";
                return false;
#endif
                has_cold = true;
                cold_flag.assign(41 * 512, 0);
                for (int l = 0; l < 41; ++l)
                    for (int e = 0; e < 512; ++e) cold_flag[l * 512 + e] = g.cold_mask[l][e] ? 1 : 0;
                h_use.assign((size_t)Tc * 16, 0);
            }
            if (!getenv("STRATA_CPUEXP_ACT")) cpu.set_hi_activations(true);  // two-term int8 activations: ~GPU-exact quality (KL 1e-3 vs 7e-3) for ~1% decode cost
            if (h_use.empty()) h_use.assign((size_t)Tc * 16, 1);
            skd::moe_has_cpu() = 1;
            hyb = true;
            fprintf(stderr, "[hybrid] %llu experts (%.2f GB) in host RAM computed by %d CPU threads\n", (unsigned long long)cpu.resident_count(), cpu.arena_bytes() / 1e9, cpu.n_threads());
        }
        // STRATA_HY4_TAIL_SKIP: OFF by default (0); explicit opt-in only (1..15 skips CPU/cold-tier experts whose min rank in a verify/decode window is >= tail_skip)
        if (tail_skip <= 0) {
            const char* ts_env = std::getenv("STRATA_HY4_TAIL_SKIP");
            if (ts_env && ts_env[0] != '\0') {
                int v = std::atoi(ts_env);
                tail_skip = (v >= 1 && v <= 15) ? v : 0;
            }
        }
        if (tail_skip > 0) {
            fprintf(stderr, "[runner] STRATA_HY4_TAIL_SKIP=%d is ON (opt-in): missed CPU/cold-tier experts routed only at rank >= %d in decode/verify are skipped\n", tail_skip, tail_skip);
        }
        // kv caches (dual-tier --kv-resident OR incremental L3 elastic VRAM growth + optional Q8 compressed MLA KV)
        ring = ((512 + Tc + 15) / 16) * 16;
        const int kv_host_mask = getenv("HY4_KV_HOST") ? atoi(getenv("HY4_KV_HOST")) : 0;
        kv_dev_limit = getenv("HY4_KV_DEVPOS") ? atoi(getenv("HY4_KV_DEVPOS")) : 0;
        kv_is_host = (kv_host_mask & 1) != 0;
        kv_q8 = getenv("HY4_KV_Q8") && atoi(getenv("HY4_KV_Q8")) != 0;

        // Resolve dual-tier --kv-resident <cells> request (explicit Runner::kv_resident_req or plan_memory HY4_KV_RESIDENT_CELLS)
        int want_res_cells = 0;
        if (kv_resident_req > 0) {
            const int al = (kv_resident_req + 255) & ~255;
            want_res_cells = std::min(max_ctx, std::max(kKvResidentMinExplicit, al));
            if (want_res_cells >= max_ctx) want_res_cells = 0;
        } else if (kv_resident_req < 0) {
            if (const char* rc = getenv("HY4_KV_RESIDENT_CELLS")) {
                const int v = atoi(rc);
                if (v > 0 && v < max_ctx) want_res_cells = std::max(kKvResidentMinExplicit, (v + 255) & ~255);
            }
        }
        kv_resident_on = false;
        kv_using_res = false;
        kv_resident_cells = 0;
        kv_res_slots = 0;
        kv_full_slots = ((max_ctx + 8 + 15) / 16) * 16;
        kv_vram_bytes = 0;
        kv_host_bytes = 0;
        kcache.assign(c.n_layers, nullptr);
        ivg.assign(c.n_layers, nullptr);
        pooled.assign(c.n_layers, nullptr);

        size_t kvbytes = 0;
        // Allocate SWA ring caches first (always compact VRAM rings)
        for (int il = 0; il < c.n_layers; ++il) {
            if (!c.is_swa[il]) continue;
            const size_t by = mla_cache_bytes(ring, kv_q8);
            HCK(hipMalloc((void**)&kcache[il], by));
            HCK(hipMemset(kcache[il], 0, by));
            kv_vram_bytes += by;
            kvbytes += by;
        }

        if (want_res_cells > 0) {
            const int rslots = ((want_res_cells + 8 + 15) / 16) * 16;
            const size_t full_k_by = mla_cache_bytes(kv_full_slots, kv_q8);
            const size_t res_k_by = mla_cache_bytes(rslots, kv_q8);
            const size_t full_ivg_by = (size_t)(max_ctx + 8) * 256 * 2;
            const size_t res_ivg_by = (size_t)(want_res_cells + 8) * 256 * 2;
            const size_t full_pool_by = (size_t)(max_ctx / 4 + 8) * 128 * 2;
            const size_t res_pool_by = (size_t)(want_res_cells / 4 + 8) * 128 * 2;
            h_kcache_full.assign(c.n_layers, nullptr);
            h_ivg_full.assign(c.n_layers, nullptr);
            h_pooled_full.assign(c.n_layers, nullptr);
            d_kcache_full.assign(c.n_layers, nullptr);
            d_ivg_full.assign(c.n_layers, nullptr);
            d_pooled_full.assign(c.n_layers, nullptr);
            kcache_res.assign(c.n_layers, nullptr);
            ivg_res.assign(c.n_layers, nullptr);
            pooled_res.assign(c.n_layers, nullptr);
            std::vector<void*> staged_host;
            bool ok_res = true;
            auto alloc_host_mapped = [&](size_t bytes, void*& hp, __half*& dp) -> bool {
                hp = nullptr;
                void* dv = nullptr;
                if (hipHostMalloc(&hp, bytes, hipHostMallocMapped) != hipSuccess) {
                    (void)hipGetLastError();
                    hp = nullptr;
                    return false;
                }
                if (hipHostGetDevicePointer(&dv, hp, 0) != hipSuccess) {
                    (void)hipGetLastError();
                    (void)hipHostFree(hp);
                    hp = nullptr;
                    return false;
                }
                std::memset(hp, 0, bytes);
                staged_host.push_back(hp);
                dp = (__half*)dv;
                return true;
            };
            auto alloc_vram_zero = [&](size_t bytes, __half*& dp) -> bool {
                dp = nullptr;
                if (hipMalloc((void**)&dp, bytes) != hipSuccess) {
                    (void)hipGetLastError();
                    dp = nullptr;
                    return false;
                }
                HCK(hipMemset(dp, 0, bytes));
                return true;
            };
            for (int il = 0; ok_res && il < c.n_layers; ++il) {
                if (c.is_swa[il]) continue;
                ok_res = alloc_host_mapped(full_k_by, h_kcache_full[il], d_kcache_full[il]) &&
                         alloc_host_mapped(full_ivg_by, h_ivg_full[il], d_ivg_full[il]) &&
                         alloc_host_mapped(full_pool_by, h_pooled_full[il], d_pooled_full[il]) &&
                         alloc_vram_zero(res_k_by, kcache_res[il]) &&
                         alloc_vram_zero(res_ivg_by, ivg_res[il]) &&
                         alloc_vram_zero(res_pool_by, pooled_res[il]);
                if (ok_res) {
                    kv_host_bytes += full_k_by + full_ivg_by + full_pool_by;
                    kv_vram_bytes += res_k_by + res_ivg_by + res_pool_by;
                    kvbytes += res_k_by;
                }
            }
            if (ok_res) {
                for (void* hp : staged_host) kv_host_ptrs.push_back(hp);
                host_big_bytes += kv_host_bytes;
                kv_resident_on = true;
                kv_using_res = true;
                kv_resident_cells = want_res_cells;
                kv_res_slots = rslots;
                kv_alloc_pos = max_ctx;
                kv_is_host = false;
                slots_sparse = kv_res_slots;
                for (int il = 0; il < c.n_layers; ++il) {
                    if (c.is_swa[il]) continue;
                    kcache[il] = kcache_res[il];
                    ivg[il] = ivg_res[il];
                    pooled[il] = pooled_res[il];
                }
                fprintf(stderr, "[runner] --kv-resident active: %d VRAM cells (%.1f MiB VRAM) + %d full ctx pinned host (%.2f GiB RAM)\n",
                        kv_resident_cells, kv_vram_bytes / 1048576.0, max_ctx, kv_host_bytes / 1073741824.0);
            } else {
                // Graceful non-fatal fallback if host pin ceiling or VRAM alloc failed
                for (void* hp : staged_host) (void)hipHostFree(hp);
                for (__half* dp : kcache_res) if (dp) (void)hipFree(dp);
                for (__half* dp : ivg_res) if (dp) (void)hipFree(dp);
                for (__half* dp : pooled_res) if (dp) (void)hipFree(dp);
                kcache_res.clear(); ivg_res.clear(); pooled_res.clear();
                h_kcache_full.clear(); h_ivg_full.clear(); h_pooled_full.clear();
                d_kcache_full.clear(); d_ivg_full.clear(); d_pooled_full.clear();
                kv_host_bytes = 0;
                fprintf(stderr, "[runner] --kv-resident allocation fell back to standard KV path\n");
            }
        }

        if (!kv_resident_on) {
            if (kv_is_host) {
                kv_alloc_pos = max_ctx;
            } else {
                int init_p = max_ctx;
                if (getenv("HY4_KV_INIT_SLOTS")) init_p = std::min(init_p, std::max(4096, atoi(getenv("HY4_KV_INIT_SLOTS"))));
                if (kv_dev_limit > 0 && kv_dev_limit < max_ctx) init_p = std::min(init_p, kv_dev_limit);
                kv_alloc_pos = init_p;
            }
            slots_sparse = ((kv_alloc_pos + 8 + 15) / 16) * 16;
            for (int il = 0; il < c.n_layers; ++il) {
                if (c.is_swa[il]) continue;
                const size_t by = mla_cache_bytes(slots_sparse, kv_q8);
                if (!kv_is_host) {
                    HCK(hipMalloc((void**)&kcache[il], by));
                    HCK(hipMemset(kcache[il], 0, by));
                    kv_vram_bytes += by;
                } else {
                    kcache[il] = (__half*)dalloc_big<uint8_t>(by, "sparse KV cache", 1);
                    kv_host_bytes += by;
                }
                kvbytes += by;
            }
            // indexer state (sparse layers only; grows in lockstep with sparse KV)
            for (int il = 0; il < c.n_layers; ++il)
                if (!c.is_swa[il]) {
                    if (!kv_is_host) {
                        const size_t ib = (size_t)(kv_alloc_pos + 8) * 256 * 2;
                        const size_t pb = (size_t)(kv_alloc_pos / 4 + 8) * 128 * 2;
                        ivg[il] = dalloc<__half>((size_t)(kv_alloc_pos + 8) * 256);
                        pooled[il] = dalloc<__half>((size_t)(kv_alloc_pos / 4 + 8) * 128);
                        HCK(hipMemset(ivg[il], 0, ib));
                        HCK(hipMemset(pooled[il], 0, pb));
                        kv_vram_bytes += ib + pb;
                    } else {
                        const size_t ib = (size_t)(max_ctx + 8) * 256 * 2;
                        const size_t pb = (size_t)(max_ctx / 4 + 8) * 128 * 2;
                        ivg[il] = dalloc_big<__half>((size_t)(max_ctx + 8) * 256, "IndexPool iv/ig cache", 4);
                        pooled[il] = dalloc_big<__half>((size_t)(max_ctx / 4 + 8) * 128, "IndexPool pooled keys", 4);
                        kv_host_bytes += ib + pb;
                    }
                }
        }
        ik_f = dalloc<float>((size_t)Tc * 128);
        iv_f = dalloc<float>((size_t)Tc * 128);
        ig_f = dalloc<float>((size_t)Tc * 128);
        ik_h = dalloc<__half>((size_t)Tc * 128);
        iq_f = dalloc<float>((size_t)Tc * 2048);
        iq_h = dalloc<__half>((size_t)Tc * 2048);
        hw_f = dalloc<float>((size_t)Tc * 16);
        keys = dalloc<int32_t>((size_t)Tc * (index_topk + 8));
        nkeys = dalloc<int32_t>((size_t)Tc);
        tmp_pooled = dalloc<__half>((size_t)16 * 128);
        // Single-layer reusable FP16 scratch for prefill (T > 8); decode reads quantized kv_b_proj directly (saves 1.035 GB VRAM!)
        {
            const int max_NH = std::max(c.heads_swa, c.heads_sparse);
            wk_layer = dalloc<__half>((size_t)max_NH * 192 * 512);
            wv_layer = dalloc<__half>((size_t)max_NH * 256 * 512);
        }
        // engram
        if (g.is_gguf) {
            emeta = EngramMeta{};
            const EngramCfg& ec = g.man.e;
            emeta.n_mod = ec.n_mod;
            emeta.n_gram = ec.n_gram;
            emeta.n_head = ec.n_head;
            emeta.layers = ec.layers;
            emeta.pad_id = ec.pad_id;
            emeta.token_map.resize(ec.token_map.size());
            for (size_t i = 0; i < ec.token_map.size(); ++i) emeta.token_map[i] = (int32_t)ec.token_map[i];
            if (emeta.pad_id >= 0 && (size_t)emeta.pad_id < emeta.token_map.size())
                emeta.pad_cid = emeta.token_map[(size_t)emeta.pad_id];
            if (ec.mult.size() >= 12 && ec.primes.size() >= 64 && ec.offs.size() >= 64) {
                int64_t tot_r = 0;
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b < 3; ++b) emeta.mult[a][b] = ec.mult[(size_t)a * 3 + b];
                    for (int h = 0; h < 16; ++h) {
                        emeta.primes[a][h] = ec.primes[(size_t)a * 16 + h];
                        emeta.offsets[a][h] = ec.offs[(size_t)a * 16 + h];
                        tot_r += (int64_t)emeta.primes[a][h];
                    }
                }
                emeta.total_rows = tot_r;
            }
        } else {
            if (!load_engram_meta_file(g.path, emeta, err)) return false;
        }
        const std::string eff_engram = disable_engram ? std::string() : (engram_path.empty() ? g.gguf_shard2_path : engram_path);
        if (!eff_engram.empty()) {
            // seed bound to the shard: pass the Section 2 bytes; scale default LRU cache down on tight RAM hosts
            const size_t probe_rb = engram_probe_row_bytes(eff_engram);
            const double bytes_per_lru_row = (double)(probe_rb + 16u);
            size_t lru_rows = (size_t)((double)ENGRAM_DEFAULT_LRU_ROWS * 116.0 / bytes_per_lru_row);
            if (const char* ecm = getenv("HY4_ENGRAM_CACHE_MIB")) {
                const double mib = std::max(0.0, atof(ecm));
                lru_rows = (size_t)(mib * 1048576.0 / bytes_per_lru_row);
                fprintf(stderr, "[engram] cache budget %.0f MiB (%zu B/row) -> %zu LRU rows\n", mib, probe_rb, lru_rows);
            } else {
                const double rlim = ram_limit_gb();
                if (rlim <= 20.0) lru_rows = (size_t)(128.0 * 1048576.0 / bytes_per_lru_row);
                else if (rlim <= 40.0) lru_rows = (size_t)(256.0 * 1048576.0 / bytes_per_lru_row);
                else if (rlim <= 72.0) lru_rows = (size_t)(512.0 * 1048576.0 / bytes_per_lru_row);
                fprintf(stderr, "[engram] auto cache %.0f MiB (RAM %.0f GiB, %zu B/row) -> %zu LRU rows\n",
                        lru_rows * bytes_per_lru_row / 1048576.0, rlim, probe_rb, lru_rows);
            }
            if (!eio.open(eff_engram, g.seed.data(), g.seed.size(), lru_rows, 16, 8, err)) return false;
            engram_ready = true;
        }
        const size_t eraw_rb = std::max<size_t>(ENGRAM_ROW_BYTES, eio.is_open() ? eio.row_bytes() : ENGRAM_MAX_ROW_BYTES);
        for (int mo = 0; mo < 4; ++mo) {
            int il = emeta.layers[mo];
            std::string p = L(il) + ".engram_layer";
            EngramDev& e = eng_dev[mo];
            e.lnw = dalloc<float>(16 * 96);
            e.kvb = dalloc<float>(5 * HID);
            e.egate = dalloc<float>(4 * HID);
            e.pre_gamma = dalloc<float>(HID);
            e.hcs = dalloc<float>(4 * HID);
            if (g.is_gguf) {
                HCK(hipMemcpy(e.lnw, tw(p + ".engram_lookup_norm.weight"), 16 * 96 * 4, hipMemcpyDeviceToDevice));
                HCK(hipMemcpy(e.kvb, tw(p + ".engram_kv_b.weight"), 5 * HID * 4, hipMemcpyDeviceToDevice));
                HCK(hipMemcpy(e.egate, tw(p + ".engram_gate.weight"), 4 * HID * 4, hipMemcpyDeviceToDevice));
                HCK(hipMemcpy(e.hcs, tw(p + ".engram_hc_scale.weight"), 4 * HID * 4, hipMemcpyDeviceToDevice));
                HCK(hipMemcpy(e.pre_gamma, tw(p + ".unified_pre_gamma"), HID * 4, hipMemcpyDeviceToDevice));
            } else {
                for (int ch = 0; ch < 16; ++ch)
                    HCK(hipMemcpy(e.lnw + ch * 96, tw(p + ".lookup_per_head_norms." + std::to_string(ch) + ".weight"), 96 * 4, hipMemcpyDeviceToDevice));
                for (int j = 0; j < 4; ++j) {
                    HCK(hipMemcpy(e.kvb + j * HID, tw(p + ".key_projs." + std::to_string(j) + ".bias"), HID * 4, hipMemcpyDeviceToDevice));
                    HCK(hipMemcpy(e.hcs + j * HID, tw(p + ".unified_per_hc_scales." + std::to_string(j)), HID * 4, hipMemcpyDeviceToDevice));
                    // egate = norm_key * norm_query: computed on host
                    std::vector<float> nk(HID), nq(HID), gg(HID);
                    HCK(hipMemcpy(nk.data(), tw(p + ".norm_key." + std::to_string(j) + ".weight"), HID * 4, hipMemcpyDeviceToHost));
                    HCK(hipMemcpy(nq.data(), tw(p + ".norm_query." + std::to_string(j) + ".weight"), HID * 4, hipMemcpyDeviceToHost));
                    for (int d = 0; d < HID; ++d) gg[d] = nk[d] * nq[d];
                    HCK(hipMemcpy(e.egate + j * HID, gg.data(), HID * 4, hipMemcpyHostToDevice));
                }
                HCK(hipMemcpy(e.kvb + 4 * HID, tw(p + ".value_proj.bias"), HID * 4, hipMemcpyDeviceToDevice));
                HCK(hipMemcpy(e.pre_gamma, tw(p + ".unified_pre_gamma"), HID * 4, hipMemcpyDeviceToDevice));
            }
            d_eraw[mo] = dalloc<uint8_t>((size_t)Tc * 16 * eraw_rb);
            d_evalid[mo] = dalloc<uint8_t>((size_t)Tc * 16);
        }
        er_h = dalloc<__half>((size_t)Tc * 1536);
        ep_alloc(eraw_rb);
        if (hyb) vcache_init();
        if (hyb && (!getenv("HY4_PF_STREAM") || atoi(getenv("HY4_PF_STREAM")) != 0)) pf_init();  // last: the scratch takes what the other buffers left
        tune_init();
#if HY4_CUDA
        skd::cublas_pf().ensure(st);
#endif
#if HY4_HAS_GRAPHS
        {
            const char* cg_env = getenv("HY4_GPU_GRAPH");
            if (!cg_env) cg_env = getenv("HY4_CUDA_GRAPH");
            if (!cg_env) cg_env = getenv("HY4_HIP_GRAPH");
            bool vf_block = false;
#if HY4_CUDA
            hipDeviceProp_t dp_cg{};
            int cur_dev = 0;
            (void)cudaGetDevice(&cur_dev);
            (void)hipGetDeviceProperties(&dp_cg, cur_dev);
            vf_block = !strata::core::allow_1024_thread_cuda_graphs(
                dp_cg.major, dp_cg.minor, strata::core::volta_forever_active());
#endif
            // Default-ON GPU Graphs across CUDA (except sm_70 volta-forever) AND AMD HIP (WDDM + ROCm safe with cg_cap_oom fallback).
            const bool def_graph = HY4_CUDA ? !vf_block : true;
            cuda_graph_on = cg_env ? atoi(cg_env) != 0 : def_graph;
            if (vf_block && !cuda_graph_on) {
                fprintf(stderr, "[runner] sm_70 under volta-forever: disabling 1024-thread CUDA Graph capture by default (HY4_CUDA_GRAPH=1 overrides)\n");
            }
        }
#ifdef STRATA_HY4_DISTRIBUTED
        if (remote_experts && !getenv("HY4_CUDA_GRAPH") && !getenv("HY4_GPU_GRAPH")) cuda_graph_on = false;
#endif
        HCK(hipHostMalloc((void**)&h_step, sizeof(DevStepArgs), hipHostMallocDefault));
        d_step = dalloc<DevStepArgs>(1);
        HCK(hipHostMalloc((void**)&h_ids, 64, hipHostMallocDefault));
        if (!hcpart) hcpart = dalloc<float>((size_t)Tc * 24 * 9);
        {
            const int nh_max = std::max(c.heads_swa, c.heads_sparse);
            MlaAttnArgs m_swa{}, m_sp{};
            m_swa.M = 8; m_swa.NH = nh_max; m_swa.mode = MLA_WINDOW; m_swa.window = c.window; m_swa.ring = ring; m_swa.cache_slots = ring; m_swa.kv_q8 = kv_q8;
            m_sp.M = 8; m_sp.NH = c.heads_sparse; m_sp.p0 = max_ctx; m_sp.mode = MLA_CAUSAL; m_sp.kmax = index_topk; m_sp.cache_slots = slots_sparse; m_sp.kv_q8 = kv_q8;
            MlaAttnArgs m_list = m_sp;
            m_list.mode = MLA_LIST;
            const size_t need_dec_ws = std::max({mla_workspace_bytes(8, nh_max, std::max(c.window + 16, index_topk + 16)),
                                                 mla_workspace_bytes(8, c.heads_sparse, max_ctx + 16),
                                                 mla_workspace_bytes_dispatch(m_swa),
                                                 mla_workspace_bytes_dispatch(m_sp),
                                                 mla_workspace_bytes_dispatch(m_list)});
            ensure_mla_ws(need_dec_ws);
        }
#if HY4_CUDA && HY4_MMA
        if (skd::lin_int8_mma()) skd::int8_act_buf().ensure((size_t)Tc * 16384, skd::lin_int8_mma() >= 2);
#endif
#if !HY4_CUDA
        hyb_doorbell_init();
#endif
        if (cuda_graph_on) fprintf(stderr, "[runner] %s Graph capture/replay enabled\n", HY4_CUDA ? "CUDA" : "HIP");
#endif
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        fprintf(stderr, "[runner] kv cache %.2f GB (%s, init %d / ctx %d, chunk %d), device free %.1f GiB\n", kvbytes / 1e9, kv_q8 ? "Q8" : "FP16", kv_alloc_pos, max_ctx, Tc, fr / 1073741824.0);
        return true;
    }

    // Engram rows of one chunk for all 4 modules (CPU hash + page reads), uploaded to the device
    struct EPrep {
        uint8_t *raw = nullptr, *valid = nullptr;  // pinned host memory: [4][Tc*16*100], [4][Tc*16] (real async uploads)
        int p0 = -1, T = 0;
        uint64_t tok_hash = 0;                     // F12: exact token-content + carry + vis + tree identity hash
        int tok_lead = 0;                          // F12: private token copy [p0-tok_lead, p0+T) eliminates UAF if caller mutates tok!
        std::vector<int32_t> tok_buf;
        bool ok = false, pending = false;
        std::string err;
        std::future<void> fut;
        hipEvent_t used = nullptr;  // recorded after the uploads of this slot were enqueued
        bool staged = false, ok_rest = true;  // decode: module 0 is published through pm0 / fm0 as soon as it is loaded, modules 1..3 follow (fut)
        TreeSpec tree{};                      // tree.M > 0: Tree-8 verify (engram_hash_tree)
        std::promise<void> pm0;
        std::future<void> fm0;
    };
    EPrep* ep_rest = nullptr;
    EPrep ep[2];
    int ep_next = 0;
    EngramCarry engram_carry;
    const int32_t* pf_eng_tok = nullptr;  // upfront whole-prompt Engram prefetch: kicks next chunk at Layer 11 while GPU runs Layers 11..41
    int pf_eng_total = 0;
    double t_engram_wait = 0, t_eng_issue = 0, t_eng_prep = 0;
    int n_eng_dec = 0;

    // F12: Exact 64-bit FNV-1a identity hash over (p0, T, vis, tree, 2-token Engram carry, T tokens)
    uint64_t engram_req_hash(const int32_t* tok_all, int p0, int T, const TreeSpec* tree) const {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
        mix((uint64_t)(uint32_t)p0);
        mix((uint64_t)(uint32_t)T);
        mix(vis ? 1ull : 0ull);
        const int tm = tree ? tree->M : 0;
        mix((uint64_t)(uint32_t)tm);
        mix((p0 >= 2 && tok_all) ? (uint64_t)(uint32_t)tok_all[p0 - 2] : 0xFFFFFFFFull);
        mix((p0 >= 1 && tok_all) ? (uint64_t)(uint32_t)tok_all[p0 - 1] : 0xFFFFFFFFull);
        if (tm > 0) {
            for (int i = 0; i < T; ++i) {
                mix((uint64_t)(uint32_t)tree->tok[i]);
                mix((uint64_t)(uint8_t)tree->parent[i]);
            }
        } else if (tok_all) {
            for (int i = 0; i < T; ++i) mix((uint64_t)(uint32_t)tok_all[p0 + i]);
        }
        return h;
    }

    // Cleanly cancel/drain any in-flight speculative Engram SSD prefetch and restore 2-token chunk carry on draft rewind or Stop.
    void cancel_engram_prefetch(const int32_t* tok_history = nullptr, int committed_pos = -1) {
        ep_rest = nullptr;
        for (int s = 0; s < 2; ++s) {
            if (ep[s].fut.valid()) ep[s].fut.wait();
            ep[s].pending = false;
            ep[s].p0 = -1;
            ep[s].T = 0;
            ep[s].tok_hash = 0;
        }
        if (committed_pos >= 0) engram_carry.sync_from_history(tok_history, committed_pos);
    }

    void ep_alloc(size_t row_stride = ENGRAM_MAX_ROW_BYTES) {
        const size_t rb = std::max<size_t>(ENGRAM_ROW_BYTES, row_stride);
        for (int s = 0; s < 2; ++s) {
            HCK(hipHostMalloc((void**)&ep[s].raw, (size_t)4 * Tc * 16 * rb, hipHostMallocDefault));
            HCK(hipHostMalloc((void**)&ep[s].valid, (size_t)4 * Tc * 16, hipHostMallocDefault));
            HCK(hipEventCreateWithFlags(&ep[s].used, hipEventDisableTiming));
        }
    }
    void ep_fill_tokens(EPrep* e, const int32_t* tok_all, int p0, int T, const TreeSpec* tree) {
        const int lead = std::min(2, std::max(0, p0));
        e->tok_lead = lead;
        const bool is_tree = tree && tree->M > 0;
        e->tok_buf.resize((size_t)(is_tree ? lead : (lead + T)));
        if (tok_all && lead > 0) {
            std::memcpy(e->tok_buf.data(), tok_all + (p0 - lead), (size_t)lead * sizeof(int32_t));
        }
        if (!is_tree && tok_all && T > 0) {
            std::memcpy(e->tok_buf.data() + lead, tok_all + p0, (size_t)T * sizeof(int32_t));
        }
    }
    void ep_compute(EPrep* e, int p0, int T) {
        std::string err;
        e->ok = true;
        const size_t rb = eio.row_bytes();
        const int32_t* tbuf = e->tok_buf.empty() ? nullptr : e->tok_buf.data();
        const int lead = e->tok_lead;
        auto hash_mo = [&](int mo, uint64_t* dst_ids, uint8_t* dst_val) {
            if (e->tree.M > 0) engram_hash_tree(emeta, mo, tbuf, lead, e->tree.tok, e->tree.parent, T, dst_ids, dst_val);
            else engram_hash(emeta, mo, tbuf, lead, lead + T, dst_ids, dst_val);
            if (vis && e->tree.M == 0) vis->mask_engram(dst_val, p0, T);
        };
        if (e->staged) {  // module 0 first (published through pm0 for Layer 1), then modules 1..3 overlapped with Layers 1..10
            const size_t per = (size_t)T * 16;
            if (T <= 8) {
                auto fetch_modules = [&](int m0, int m1) -> bool {
                    std::vector<uint64_t> ids((size_t)(m1 - m0) * per);
                    for (int mo = m0; mo < m1; ++mo) hash_mo(mo, ids.data() + (size_t)(mo - m0) * per, e->valid + (size_t)mo * Tc * 16);
                    std::vector<uint8_t> tmp(ids.size() * rb);
                    if (!eio.fetch_raw(ids.data(), ids.size(), tmp.data(), err)) return false;
                    for (int mo = m0; mo < m1; ++mo) std::memcpy(e->raw + (size_t)mo * Tc * 16 * rb, tmp.data() + (size_t)(mo - m0) * per * rb, per * rb);
                    return true;
                };
                if (!fetch_modules(0, 1)) { e->ok = false; e->err = err; e->ok_rest = false; e->pm0.set_value(); return; }
                e->pm0.set_value();
                if (!fetch_modules(1, 4)) { e->ok_rest = false; e->err = err; }
            } else {
                std::vector<uint64_t> ids(per);
                hash_mo(0, ids.data(), e->valid);
                if (!eio.fetch_raw(ids.data(), ids.size(), e->raw, err)) {
                    e->ok = false; e->err = err; e->ok_rest = false; e->pm0.set_value(); return;
                }
                e->pm0.set_value();
                for (int mo = 1; mo < 4; ++mo) {
                    hash_mo(mo, ids.data(), e->valid + (size_t)mo * Tc * 16);
                    if (!eio.fetch_raw(ids.data(), ids.size(), e->raw + (size_t)mo * Tc * 16 * rb, err)) {
                        e->ok_rest = false; e->err = err; return;
                    }
                }
            }
            return;
        }
        if (T <= 8) {  // sync decode / verify window without a prefetch: the rows of all 4 modules in ONE fetch
            const size_t per = (size_t)T * 16;
            std::vector<uint64_t> ids(4 * per);
            for (int mo = 0; mo < 4; ++mo) hash_mo(mo, ids.data() + mo * per, e->valid + (size_t)mo * Tc * 16);
            std::vector<uint8_t> tmp(4 * per * rb);
            if (!eio.fetch_raw(ids.data(), ids.size(), tmp.data(), err)) {
                e->ok = false;
                e->err = err;
                return;
            }
            for (int mo = 0; mo < 4; ++mo) std::memcpy(e->raw + (size_t)mo * Tc * 16 * rb, tmp.data() + mo * per * rb, per * rb);
            return;
        }
        for (int mo = 0; mo < 4; ++mo) {
            std::vector<uint64_t> ids((size_t)T * 16);
            uint8_t* valid = e->valid + (size_t)mo * Tc * 16;
            hash_mo(mo, ids.data(), valid);
            uint8_t* raw = e->raw + (size_t)mo * Tc * 16 * rb;
            if (!eio.fetch_raw(ids.data(), ids.size(), raw, err)) {
                e->ok = false;
                e->err = err;
                return;
            }
        }
    }
    // start fetching the rows of chunk [p0, p0+T) in the background (copies needed tokens into EPrep so caller mutations are safe!)
    void prefetch_engram(const int32_t* tok_all, int p0, int T, const TreeSpec* tree = nullptr) {
        if (!engram_ready) return;
        EPrep& e = ep[ep_next];
        if (e.fut.valid()) e.fut.wait();
        HCK(hipEventSynchronize(e.used));
        e.p0 = p0;
        e.T = T;
        e.tok_hash = engram_req_hash(tok_all, p0, T, tree);
        e.pending = true;
        e.staged = true;
        e.ok_rest = true;
        e.tree = tree ? *tree : TreeSpec{};
        ep_fill_tokens(&e, tok_all, p0, T, tree);
        if (e.staged) {
            e.pm0 = std::promise<void>();
            e.fm0 = e.pm0.get_future();
        }
        e.fut = std::async(std::launch::async, [this, &e, p0, T]() { ep_compute(&e, p0, T); });
        ep_next ^= 1;
    }
    bool engram_prep(const int32_t* tok_all, int p0, int T, std::string& err, const TreeSpec* tree = nullptr) {
        double t0 = now_s();
        const size_t rb = eio.row_bytes();
        const uint64_t want_hash = engram_req_hash(tok_all, p0, T, tree);
        EPrep* e = nullptr;
        for (int s = 0; s < 2; ++s)
            if (ep[s].pending && ep[s].p0 == p0 && ep[s].T == T && ep[s].tok_hash == want_hash && (ep[s].tree.M == (tree ? tree->M : 0))) e = &ep[s];
        if (e && e->staged) {
            // decode: only module 0 (needed at layer 1) is awaited here; modules 1..3 keep loading while the GPU runs layers 1..10 (engram_prep_rest, before module 1's layer)
            e->fm0.get();
            if (!e->ok) {
                err = e->err;
                return false;
            }
            HCK(hipMemcpyAsync(d_eraw[0], e->raw, (size_t)T * 16 * rb, hipMemcpyHostToDevice, st));
            HCK(hipMemcpyAsync(d_evalid[0], e->valid, (size_t)T * 16, hipMemcpyHostToDevice, st));
            HCK(hipEventRecord(e->used, st));
            ep_rest = e;
            t_engram_cpu += now_s() - t0;
            return true;
        }
        if (e) {
            e->fut.get();
            e->pending = false;
        } else {
            // no matching prefetch: drain any stale running one, then compute synchronously in a free slot
            for (int s = 0; s < 2; ++s) {
                if (ep[s].fut.valid()) ep[s].fut.wait();
                ep[s].pending = false;
            }
            e = &ep[ep_next];
            HCK(hipEventSynchronize(e->used));
            ep_next ^= 1;
            e->staged = false;  // synchronous fetch: no module-0-first publishing
            e->p0 = p0;
            e->T = T;
            e->tok_hash = want_hash;
            e->tree = tree ? *tree : TreeSpec{};
            ep_fill_tokens(e, tok_all, p0, T, tree);
            ep_compute(e, p0, T);
        }
        if (!e->ok) {
            err = e->err;
            return false;
        }
        for (int mo = 0; mo < 4; ++mo) {
            HCK(hipMemcpyAsync(d_eraw[mo], e->raw + (size_t)mo * Tc * 16 * rb, (size_t)T * 16 * rb, hipMemcpyHostToDevice, st));
            HCK(hipMemcpyAsync(d_evalid[mo], e->valid + (size_t)mo * Tc * 16, (size_t)T * 16, hipMemcpyHostToDevice, st));
        }
        HCK(hipEventRecord(e->used, st));
        t_engram_cpu += now_s() - t0;
        return true;
    }

    // second half of a staged decode fetch: wait for modules 1..3 and upload them
    bool engram_prep_rest(std::string& err) {
        if (!ep_rest) return true;
        EPrep* e = ep_rest;
        ep_rest = nullptr;
        e->fut.get();
        e->pending = false;
        if (!e->ok_rest) {
            err = e->err;
            return false;
        }
        const size_t rb = eio.row_bytes();
        for (int mo = 1; mo < 4; ++mo) {
            HCK(hipMemcpyAsync(d_eraw[mo], e->raw + (size_t)mo * Tc * 16 * rb, (size_t)e->T * 16 * rb, hipMemcpyHostToDevice, st));
            HCK(hipMemcpyAsync(d_evalid[mo], e->valid + (size_t)mo * Tc * 16, (size_t)e->T * 16, hipMemcpyHostToDevice, st));
        }
        HCK(hipEventRecord(e->used, st));
        return true;
    }

    void maybe_dump(const std::string& name, int T, int D, const float* dev, int per_tok_streams = 0) {
        if (!dump) return;
        HCK(hipStreamSynchronize(st));
        size_t n = (size_t)T * D;
        std::vector<float> h(n);
        HCK(hipMemcpy(h.data(), dev, n * 4, hipMemcpyDeviceToHost));
        if (per_tok_streams) save_npy_f32(dump_dir + "/" + name + ".npy", h.data(), {T, per_tok_streams, D / per_tok_streams});
        else save_npy_f32(dump_dir + "/" + name + ".npy", h.data(), {T, D});
    }

    void engram_layer(int mo, int il, int T) {
        const std::string p = L(il) + ".engram_layer";
        EngramDev& e = eng_dev[mo];
        gq::engram_rows_dispatch(st, (int)eio.engram_fmt(), d_eraw[mo], e.lnw, d_evalid[mo], er_h, T);
#if !HY4_CUDA
        if (g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_tmp) {
            hipv2::sdot4::quantize_q8_1(st, er_h, d_xq_tmp, 1536, T);
            if (T == 1 && linmulti_m1_on() && lm_gguf_eng[mo].n_jobs > 0) {
                hipv2::sdot4::launch_linmulti_sdot4(st, lm_gguf_eng[mo], d_xq_tmp, 1);
            } else {
                for (int j = 0; j < 5; ++j) {
                    std::string nm = j < 4 ? p + ".key_projs." + std::to_string(j) + ".weight" : p + ".value_proj.weight";
                    lin_xq(nm, d_xq_tmp, er_h, kv_f + (size_t)j * T * HID, T);
                }
            }
        } else
#endif
        if (T == 1 && (tune & TN_ENG) && lm_eng[mo].d_jobs) {  // the 5 projections of one token in ONE launch (outputs at kv_f + j * HID, as below)
            linear_h_multi(st, lm_eng[mo], er_h, 1);
        } else
        for (int j = 0; j < 5; ++j) {
            std::string nm = j < 4 ? p + ".key_projs." + std::to_string(j) + ".weight" : p + ".value_proj.weight";
            const TInfo& t = ti(nm);
#if !HY4_CUDA
            if (g.is_gguf && !dump && T >= 128 &&
                hipv2::wmma128::linear_f16_predeq_wmma128_gguf(st, t.fmt, tw(nm), (int)t.rows(), (int)t.cols(), er_h, (__half*)F2, (size_t)Tc * 16384 * sizeof(float), kv_f + (size_t)j * T * HID, T))
                continue;
#endif
            linear_h(st, t.fmt, tw(nm), (int)t.rows(), (int)t.cols(), er_h, kv_f + (size_t)j * T * HID, T);
        }
        const float kq_eps = g.is_gguf ? 0.0078125f : 1.1920929e-7f;  // Hy4.1 norm_key/norm_query bf16 eps (2^-7) vs legacy .strata
        hipLaunchKernelGGL(k_engram_apply, dim3(T, 4), dim3(256), 0, st, x, kv_f, e.kvb, e.egate, e.pre_gamma, e.hcs, d_evalid[mo], T, kq_eps);
    }

    float* hcacc = nullptr;
    bool det_mix = true;  // deterministic iHC mix (no float atomics): same answer every run; also set by the speculative decoder
    float* hcpart = nullptr;
    void hc_mix_run(const float* xin, const float* hfn, const float* hsc, const float* hbs, int nout, int T) {
        if (det_mix) {
            if (!hcpart) hcpart = dalloc<float>((size_t)Tc * 24 * 9);
            if (T >= 16) hipLaunchKernelGGL(k_hc_mix_part_d_batch, dim3((T + 31) / 32, 24), dim3(128), 0, st, xin, hfn, hcpart, nout, T);
            else hipLaunchKernelGGL(k_hc_mix_part_d, dim3(T, 24), dim3(128), 0, st, xin, hfn, hcpart, nout);
            hipLaunchKernelGGL(k_hc_mix_fin_d, dim3(T), dim3(32), 0, st, hcpart, hsc, hbs, pre, post, nout, c.rms_eps, c.hc_eps, c.hc_mag);
            return;
        }
        if (!hcacc) hcacc = dalloc<float>((size_t)Tc * 9);
        hipLaunchKernelGGL(k_zero_f, dim3((T * 9 + 255) / 256), dim3(256), 0, st, hcacc, T * 9);
        hipLaunchKernelGGL(k_hc_mix_part, dim3(T, 24), dim3(128), 0, st, xin, hfn, hcacc, nout);
        hipLaunchKernelGGL(k_hc_mix_fin, dim3(T), dim3(32), 0, st, hcacc, hsc, hbs, pre, post, nout, c.rms_eps, c.hc_eps, c.hc_mag);
    }

    // iHC pre-mix + RMSNorm(nw) of cur = sum_h pre_h x_h  ->  outh (fp16) / outf (fp32, optional); post (4 per token) is produced for nout == 8
    void hc_pre(const float* xin, const float* hfn, const float* hsc, const float* hbs, const float* nw, int nout, int T, __half* outh, float* outf) {
        if (det_mix) {
#if !HY4_CUDA
            if (T >= 128) {
                if (nout == 8) hipLaunchKernelGGL((k_hc_pre_fused_pf<8>), dim3(T), dim3(256), 0, st, xin, hfn, hsc, hbs, pre, post, c.hc_eps, c.hc_mag, nw, outh, outf, c.rms_eps);
                else hipLaunchKernelGGL((k_hc_pre_fused_pf<4>), dim3(T), dim3(256), 0, st, xin, hfn, hsc, hbs, pre, post, c.hc_eps, c.hc_mag, nw, outh, outf, c.rms_eps);
                return;
            }
#endif
            if (!hcpart) hcpart = dalloc<float>((size_t)Tc * 24 * 9);
            if (T >= 16) hipLaunchKernelGGL(k_hc_mix_part_d_batch, dim3((T + 31) / 32, 24), dim3(128), 0, st, xin, hfn, hcpart, nout, T);
            else hipLaunchKernelGGL(k_hc_mix_part_d, dim3(T, 24), dim3(128), 0, st, xin, hfn, hcpart, nout);
            hipLaunchKernelGGL(k_hc_fin_reduce_norm, dim3(T), dim3(256), 0, st, hcpart, hsc, hbs, pre, post, nout, c.hc_eps, c.hc_mag, xin, nw, outh, outf, c.rms_eps);
            return;
        }
        hc_mix_run(xin, hfn, hsc, hbs, nout, T);
        hipLaunchKernelGGL(k_hc_reduce_norm, dim3(T), dim3(256), 0, st, xin, pre, nw, outh, outf, c.rms_eps);
    }

    // IndexPool: cache iv/ig of the chunk's tokens and pool the groups completed by this chunk
    void idx_update(int il, int p0, int T, const TreeSpec* tree = nullptr) {
        const std::string p = L(il) + ".self_attn.compressed_indexer";
#if !HY4_CUDA
        if (g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur && d_xq_tmp) {
            lin_xq(p + ".token_key_projection.weight", d_xq_cur, cur_h, ik_f, T);  // [T][128]
            hipLaunchKernelGGL(k_rms_rows, dim3(T), dim3(128), 0, st, ik_f, (const float*)tw(p + ".token_key_norm.weight"), (float*)nullptr, ik_h, 128, c.rms_eps);
            hipv2::sdot4::quantize_q8_1(st, ik_h, d_xq_tmp, 128, T);
            lin_xq(p + ".key_value_projection.weight", d_xq_tmp, ik_h, iv_f, T);
            lin_xq(p + ".key_gate_projection.weight", d_xq_tmp, ik_h, ig_f, T);
        } else
#endif
        {
            lin(p + ".token_key_projection.weight", cur_h, ik_f, T);  // [T][128]
            hipLaunchKernelGGL(k_rms_rows, dim3(T), dim3(128), 0, st, ik_f, (const float*)tw(p + ".token_key_norm.weight"), (float*)nullptr, ik_h, 128, c.rms_eps);
            lin(p + ".key_value_projection.weight", ik_h, iv_f, T);
            lin(p + ".key_gate_projection.weight", ik_h, ig_f, T);
        }
        const int* p0d = capturing ? &d_step->p0 : nullptr;
        hipLaunchKernelGGL(idx::k_idx_store, dim3(T), dim3(128), 0, st, iv_f, ig_f, ivg[il], p0, p0d);
        if (kv_resident_on) kv_mirror_ivg_(il, p0, p0d, T);
        if (tree && tree->M > 0) {
            // Tree verify: compute temporary per-node pooled keys for groups >= p0/4 along each node's ancestor chain (committed later by commit_tree_path)
            const idx::IdxTree* itd = capturing ? &d_step->idx_tp : nullptr;
            hipLaunchKernelGGL(idx::k_idx_pool_tree, dim3(T, 2), dim3(128), 0, st, ivg[il], (const float*)tw(p + ".intra_group_ape"), (const float*)tw(p + ".key_norm.weight"), tmp_pooled, p0,
                               tree->to_idx_tree(), (float)theta(il), c.rms_eps, p0d, itd);
            return;
        }
        if (capturing) {
            const int ngrp = (T + 3) / 4;
            hipLaunchKernelGGL(idx::k_idx_pool, dim3(ngrp), dim3(128), 0, st, ivg[il], (const float*)tw(p + ".intra_group_ape"), (const float*)tw(p + ".key_norm.weight"), pooled[il], 0,
                               (float)theta(il), c.rms_eps, p0d, T);
            if (kv_resident_on) kv_mirror_pooled_(il, 0, ngrp, p0d, T);
        } else {
            int g_lo = p0 / 4, g_hi = (p0 + T) / 4 - 1;
            if (g_hi >= g_lo)
                hipLaunchKernelGGL(idx::k_idx_pool, dim3(g_hi - g_lo + 1), dim3(128), 0, st, ivg[il], (const float*)tw(p + ".intra_group_ape"), (const float*)tw(p + ".key_norm.weight"), pooled[il], g_lo,
                                   (float)theta(il), c.rms_eps, (const int*)nullptr, 0);
            if (vis && g_hi >= g_lo && vis->needs_fix(p0, T)) vis->pool_fix(st, pooled[il], g_lo, g_hi - g_lo + 1, (float)theta(il));  // HY4-VISION hook
            if (kv_resident_on && g_hi >= g_lo) kv_mirror_pooled_(il, g_lo, g_hi - g_lo + 1, nullptr, T);
        }
    }

    // per-token key lists for the chunk (sparse layer, sequence longer than index_topk)
    void idx_select(int il, int p0, int T, const TreeSpec* tree = nullptr) {
        const std::string p = L(il) + ".self_attn.compressed_indexer";
        const int* p0d = capturing ? &d_step->p0 : nullptr;
        const int* Gd = capturing ? &d_step->idx_G : nullptr;
        lin(p + ".query_projection.weight", qr_h, iq_f, T);  // [T][16*128]
        if (tree && tree->M > 0) {
            const idx::IdxTree it = tree->to_idx_tree();
            const idx::IdxTree* itd = capturing ? &d_step->idx_tp : nullptr;
            hipLaunchKernelGGL(idx::k_idx_q_rope_tree, dim3(T, 16), dim3(128), 0, st, iq_f, iq_h, p0, it, (float)theta(il), p0d, itd);
#if !HY4_CUDA
            if (g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur)
                lin_xq(p + ".head_weight_projection.weight", d_xq_cur, cur_h, hw_f, T);
            else
#endif
                lin(p + ".head_weight_projection.weight", cur_h, hw_f, T);
            int G = (p0 + tree->max_depth() + 1) / 4;
            if (G < 1) G = 1;
            const int sg = capturing ? cap_score_grid : ((G + 63) / 64);
#if !HY4_CUDA
            hipv2::idx::idx_score_tree_wmma(st, iq_h, hw_f, pooled[il], tmp_pooled, score, p0, it, T, G, (int)ldS, 1.0f / sqrtf((float)(128 * 16)), p0d, Gd, itd, sg);
#else
            hipLaunchKernelGGL(idx::k_idx_score_tree, dim3(sg, T), dim3(64), 0, st, iq_h, hw_f, pooled[il], tmp_pooled, score, p0, it, G, (int)ldS, 1.0f / sqrtf((float)(128 * 16)), p0d, Gd, itd);
#endif
            int n_top = index_topk / c.kpool - 1;
            hipLaunchKernelGGL(idx::k_idx_select_tree, dim3(T), dim3(256), 0, st, score, (int)ldS, p0, it, n_top, index_topk, keys, nkeys, p0d, itd);
            return;
        }
        if (!capturing && vis && vis->needs_fix(p0, T)) vis->iq_rope(st, iq_f, iq_h, T, p0, (float)theta(il));  // HY4-VISION hook: 3D positions
        else hipLaunchKernelGGL(idx::k_idx_q_rope, dim3(T, 16), dim3(128), 0, st, iq_f, iq_h, p0, (float)theta(il), p0d);
#if !HY4_CUDA
        if (g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur)
            lin_xq(p + ".head_weight_projection.weight", d_xq_cur, cur_h, hw_f, T);  // [T][16]
        else
#endif
            lin(p + ".head_weight_projection.weight", cur_h, hw_f, T);  // [T][16]
        int G = (p0 + T) / 4;
        if (G < 1) G = 1;
        const int sg = capturing ? cap_score_grid : ((G + 63) / 64);
#if !HY4_CUDA
        hipv2::idx::idx_score_wmma(st, iq_h, hw_f, pooled[il], score, p0, T, G, (int)ldS, 1.0f / sqrtf((float)(128 * 16)), p0d, Gd, sg);
#else
        hipLaunchKernelGGL(idx::k_idx_score, dim3(sg, T), dim3(64), 0, st, iq_h, hw_f, pooled[il], score, p0, G, (int)ldS, 1.0f / sqrtf((float)(128 * 16)), p0d, Gd);
#endif
        int n_top = index_topk / c.kpool - 1;
        hipLaunchKernelGGL(idx::k_idx_select, dim3(T), dim3(256), 0, st, score, (int)ldS, p0, n_top, index_topk, keys, nkeys, p0d);
    }

    void dequant_kvb_layer(int il, bool transpose_k = (HY4_CUDA != 0)) {
        const int NH = heads(il);
        if (g.is_gguf) {
            const std::string nkb = L(il) + ".self_attn.attn_k_b.weight";
            const std::string nvb = L(il) + ".self_attn.attn_v_b.weight";
            gq::dequant_gguf_kvb(st, ti(nkb).fmt, tw(nkb), ti(nvb).fmt, tw(nvb), wk_layer, wv_layer, NH, transpose_k);
            return;
        }
        const std::string nm = L(il) + ".self_attn.kv_b_proj.weight";
        const TInfo& t = ti(nm);
        const uint8_t* W = (const uint8_t*)tw(nm);
#if !HY4_CUDA
        if (!transpose_k) {
            dim3 gk(NH * 6, 16), gv(NH * 256), blk(256);
            switch (t.fmt) {
                case FMT_S2: hipLaunchKernelGGL((k_dequant_wkt<FMT_S2>), gk, blk, 0, st, W, wk_layer, NH); hipLaunchKernelGGL((k_dequant_wv<FMT_S2>), gv, blk, 0, st, W, wv_layer, NH); break;
                case FMT_S3: hipLaunchKernelGGL((k_dequant_wkt<FMT_S3>), gk, blk, 0, st, W, wk_layer, NH); hipLaunchKernelGGL((k_dequant_wv<FMT_S3>), gv, blk, 0, st, W, wv_layer, NH); break;
                case FMT_S4: hipLaunchKernelGGL((k_dequant_wkt<FMT_S4>), gk, blk, 0, st, W, wk_layer, NH); hipLaunchKernelGGL((k_dequant_wv<FMT_S4>), gv, blk, 0, st, W, wv_layer, NH); break;
                case FMT_S5: hipLaunchKernelGGL((k_dequant_wkt<FMT_S5>), gk, blk, 0, st, W, wk_layer, NH); hipLaunchKernelGGL((k_dequant_wv<FMT_S5>), gv, blk, 0, st, W, wv_layer, NH); break;
                case FMT_S6: hipLaunchKernelGGL((k_dequant_wkt<FMT_S6>), gk, blk, 0, st, W, wk_layer, NH); hipLaunchKernelGGL((k_dequant_wv<FMT_S6>), gv, blk, 0, st, W, wv_layer, NH); break;
                default:     hipLaunchKernelGGL((k_dequant_wkt<FMT_S8>), gk, blk, 0, st, W, wk_layer, NH); hipLaunchKernelGGL((k_dequant_wv<FMT_S8>), gv, blk, 0, st, W, wv_layer, NH); break;
            }
            return;
        }
#endif
        dim3 grid(NH * 448), block(128);
        switch (t.fmt) {
            case FMT_S2: hipLaunchKernelGGL((k_split_kvb<FMT_S2>), grid, block, 0, st, W, wk_layer, wv_layer, NH); break;
            case FMT_S3: hipLaunchKernelGGL((k_split_kvb<FMT_S3>), grid, block, 0, st, W, wk_layer, wv_layer, NH); break;
            case FMT_S4: hipLaunchKernelGGL((k_split_kvb<FMT_S4>), grid, block, 0, st, W, wk_layer, wv_layer, NH); break;
            case FMT_S5: hipLaunchKernelGGL((k_split_kvb<FMT_S5>), grid, block, 0, st, W, wk_layer, wv_layer, NH); break;
            case FMT_S6: hipLaunchKernelGGL((k_split_kvb<FMT_S6>), grid, block, 0, st, W, wk_layer, wv_layer, NH); break;
            default:     hipLaunchKernelGGL((k_split_kvb<FMT_S8>), grid, block, 0, st, W, wk_layer, wv_layer, NH); break;
        }
    }

    void attention_layer(int il, int p0, int T, const TreeSpec* tree = nullptr) {
        const std::string pa = L(il) + ".self_attn";
        const int NH = heads(il);
        const bool swa = c.is_swa[il];
        const int* p0d = capturing ? &d_step->p0 : nullptr;
        const bool is_tree = tree != nullptr && tree->M > 0;
        const TreePos tp = is_tree ? tree->to_mla_pos() : TreePos{};
        // iHC pre + input_layernorm
        const float* hfn = (const float*)tw(L(il) + ".hc_attn_layer.hc_pre.hc_fn");
        const float* hsc = (const float*)tw(L(il) + ".hc_attn_layer.hc_pre.hc_scale");
        const float* hbs = (const float*)tw(L(il) + ".hc_attn_layer.hc_pre.hc_base");
        { PS _q(this, "hc_mix"); hc_pre(x, hfn, hsc, hbs, (const float*)tw(L(il) + ".input_layernorm.weight"), 8, T, cur_h, (float*)nullptr); }
        // q + kv_a + linear_gate: fuse into ONE LinMulti launch on decode (S_K T <= 8, or GGUF T == 1) and reuse quantized cur_h across all cur_h consumers!
#if !HY4_CUDA
        const bool xq_cur_ready = g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur != nullptr;
        if (xq_cur_ready) hipv2::sdot4::quantize_q8_1(st, cur_h, d_xq_cur, HID, T);
        const bool fused_gguf_attn = xq_cur_ready && T == 1 && linmulti_m1_on() && il < (int)lm_gguf_attn.size() && lm_gguf_attn[il].n_jobs > 0;
#else
        const bool xq_cur_ready = false;
        const bool fused_gguf_attn = false;
#endif
        const bool fused_attn = fused_gguf_attn || (lm_ok_m(T) && il < (int)lm_attn.size() && lm_attn[il].d_jobs != nullptr);
        const float* kv_a_out = fused_attn ? (F1 + 8192) : F1;
        const size_t f_buf_b = (size_t)Tc * 16384 * sizeof(float);
        const size_t kva_scr_b = (size_t)(Tc * 16384 - T * 1024) * sizeof(float);
        if (fused_attn) {
#if !HY4_CUDA
            if (fused_gguf_attn) { PS _q(this, "lin attn_qkvg_gguf_m1"); hipv2::sdot4::launch_linmulti_sdot4(st, lm_gguf_attn[il], d_xq_cur, 1); }
            else
#endif
            { PS _q(this, "lin attn_qkvg_multi"); linear_h_multi(st, lm_attn[il], cur_h, T); }
            { PS _q(this, "q_a_rms"); hipLaunchKernelGGL(k_rms_rows, dim3(T), dim3(256), 0, st, F1, (const float*)tw(pa + ".q_a_layernorm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps); }
            lin(pa + ".q_b_proj.weight", qr_h, F2, T);  // [T][NH*256]
        } else {
#if !HY4_CUDA
            if (xq_cur_ready) lin_xq(pa + ".q_a_proj.weight", d_xq_cur, cur_h, F1, T);
            else
#endif
            lin(pa + ".q_a_proj.weight", cur_h, F1, T, !dump ? (__half*)F2 : nullptr, !dump ? f_buf_b : 0u);  // [T][1024]
            { PS _q(this, "q_a_rms"); hipLaunchKernelGGL(k_rms_rows, dim3(T), dim3(256), 0, st, F1, (const float*)tw(pa + ".q_a_layernorm.weight"), (float*)nullptr, qr_h, c.q_lora, c.rms_eps); }
#if !HY4_CUDA
            if (il >= 1 && !dump && T >= 128)
                lin_preq8_oneshot(pa + ".q_b_proj.weight", qr_h, F2, T, F1, f_buf_b, (__half*)F1, f_buf_b);
            else
#endif
            lin(pa + ".q_b_proj.weight", qr_h, F2, T, !dump ? (__half*)F1 : nullptr, !dump ? f_buf_b : 0u);  // [T][NH*256]
#if !HY4_CUDA
            if (xq_cur_ready) lin_xq(pa + ".kv_a_proj_with_mqa.weight", d_xq_cur, cur_h, F1, T);
            else if (il >= 1 && !dump && T >= 128)
                lin_preq8_oneshot(pa + ".kv_a_proj_with_mqa.weight", cur_h, F1, T, F1 + (size_t)T * 1024, kva_scr_b, (__half*)(F1 + (size_t)T * 1024), kva_scr_b);
            else
#endif
            lin(pa + ".kv_a_proj_with_mqa.weight", cur_h, F1, T, !dump ? (__half*)(F1 + (size_t)T * 1024) : nullptr, !dump ? kva_scr_b : 0u);  // [T][576]  (qr_h already extracted)
        }
        __half* cache = kcache[il];
        const int cslots = swa ? ring : slots_sparse;
        const TreePos* tpd = (capturing && is_tree) ? &d_step->mla_tp : nullptr;
        { PS _q(this, "mla_write_kv");
          if (p0d) mla_write_kv_d(st, kv_a_out, (const float*)tw(pa + ".kv_a_layernorm.weight"), cache, cslots, T, p0d, swa ? ring : 0, (float)theta(il), c.rms_eps, tpd, kv_q8);
          else mla_write_kv(st, kv_a_out, (const float*)tw(pa + ".kv_a_layernorm.weight"), cache, cslots, T, p0, swa ? ring : 0, (float)theta(il), c.rms_eps, tp, kv_q8); }
        const bool dec = T <= 8;
        const bool pred_list = !swa && index_on && ((is_tree ? (p0 + tree->max_depth() + 1) : (p0 + T)) > index_topk);
        const int pred_mode = swa ? MLA_WINDOW : (pred_list ? MLA_LIST : MLA_CAUSAL);
        const size_t qa_bytes = (size_t)Tc * 64 * 576 * sizeof(__half);
        const size_t ctx_bytes = (size_t)Tc * 16384 * sizeof(float);
        bool use_unabs = false;
#if !HY4_CUDA
        if (!dec && !is_tree && !dump && !capturing && (!vis || !vis->needs_fix(p0, T))) {
            hipv2::mla_unabs::UnabsLayout ulay{};
            use_unabs = hipv2::mla_unabs::plan_unabs_flash_mla(T, NH, p0, pred_mode, c.window, qa_bytes, ctx_bytes, ulay);
        }
#endif
        if (!dec) { PS _q(this, "dequant_kvb"); dequant_kvb_layer(il, (HY4_CUDA != 0) || use_unabs); }
        { PS _q(this, "mla_prep_q");
          if (dec) {
              if (g.is_gguf) {
                  const std::string nkb = pa + ".attn_k_b.weight";
                  gq::mla_prep_q_dec_gguf(st, ti(nkb).fmt, tw(nkb), F2, qa_h, T, NH, p0, (float)theta(il), tp.n, tp.depth, p0d, tpd ? tpd->depth : nullptr);
              } else {
                  const int kvfmt = ti(pa + ".kv_b_proj.weight").fmt;
                  if (p0d) mla_prep_q_dec_d(st, kvfmt, tw(pa + ".kv_b_proj.weight"), F2, qa_h, T, NH, p0d, (float)theta(il), tpd);
                  else mla_prep_q_dec(st, kvfmt, tw(pa + ".kv_b_proj.weight"), F2, qa_h, T, NH, p0, (float)theta(il), tp);
              }
          } else {
#if !HY4_CUDA
              if (use_unabs) hipv2::mla_unabs::mla_unabs_prep_q(st, F2, qa_h, T, NH, p0, (float)theta(il));
              else mla_prep_q_t(st, F2, wk_layer, qa_h, T, NH, p0, (float)theta(il));
#else
              mla_prep_q(st, F2, wk_layer, qa_h, T, NH, p0, (float)theta(il));
#endif
          }
        }
        if (!is_tree && !capturing && vis && vis->needs_fix(p0, T)) {  // HY4-VISION hook: rope of q and of the new keys with the picture-aware (t, h, w) positions
            vis->fix_k(st, kv_a_out, cache, T, p0, swa ? ring : 0, (float)theta(il), kv_q8);
            vis->fix_q(st, F2, qa_h, T, NH, p0, (float)theta(il));
        }
        if (!swa && kv_resident_on) kv_mirror_kcache_(il, p0, p0d, T);
        bool use_list = false;
        if (!swa && index_on) {
            { PS _q(this, "idx_update"); idx_update(il, p0, T, tree); }
            const int end_pos = is_tree ? (p0 + tree->max_depth() + 1) : (p0 + T);
            if (end_pos > index_topk) {
                { PS _q(this, "idx_select"); idx_select(il, p0, T, tree); }
                use_list = true;
            }
        }
        last_use_list = use_list;
        if (dfly_cap && !swa) dfly_capture(il, p0, T, use_list);
        if (!fused_attn) {
#if !HY4_CUDA
            if (xq_cur_ready) lin_xq(pa + ".linear_gate.weight", d_xq_cur, cur_h, F3, T);
            else if (il >= 1 && !dump && T >= 128)
                lin_preq8_oneshot(pa + ".linear_gate.weight", cur_h, F3, T, F2, f_buf_b, (__half*)F2, f_buf_b);
            else
#endif
            lin(pa + ".linear_gate.weight", cur_h, F3, T, !dump ? (__half*)F2 : nullptr, !dump ? f_buf_b : 0u);  // [T][NH*256]
        }
        const float* gate_buf = fused_attn ? F3_dec : F3;
        MlaAttnArgs a;
        a.M = T;
        a.NH = NH;
        a.p0 = p0;
        a.p0_dev = p0d;
        a.mode = swa ? MLA_WINDOW : (use_list ? MLA_LIST : MLA_CAUSAL);
        a.window = c.window;
        a.ring = swa ? ring : 0;
        a.cache_slots = cslots;
        a.kv_q8 = kv_q8;
        if (is_tree) {
            a.tree_nodes = tree->M;
            if (capturing) {
                a.tree_dev = &d_step->mla_tree;
            } else {
                for (int i = 0; i < tree->M; ++i) {
                    a.tree_depth[i] = tree->depth[i];
                    for (int d = 0; d < 8; ++d) a.tree_anc[i][d] = tree->anc[i][d];
                }
            }
        }
        if (use_list) {
            a.keys = keys;
            a.nkeys = nkeys;
            a.kmax = index_topk;
        }
        if (!capturing) ensure_mla_ws(mla_workspace_bytes_dispatch(a));
        if (dec) {
            { PS _q(this, "mla_attend"); mla_attend_dispatch(st, qa_h, cache, (const float*)tw(pa + ".learnable_sink_param"), (__half*)ctx_ws, a, mla_ws, mla_ws_bytes); }
            { PS _q(this, "mla_vup");
              if (g.is_gguf) {
                  const std::string nvb = pa + ".attn_v_b.weight";
                  gq::mla_vup_dec_gguf(st, ti(nvb).fmt, tw(nvb), (const __half*)ctx_ws, gate_buf, o_h, T, NH);
              } else {
                  const int kvfmt = ti(pa + ".kv_b_proj.weight").fmt;
                  mla_vup_dec(st, kvfmt, tw(pa + ".kv_b_proj.weight"), (const __half*)ctx_ws, gate_buf, o_h, T, NH);
              }
            }
            if (dump && il == dump_layer) {
                dump_half("in_cur_h", cur_h, (size_t)T * HID, T);
                maybe_dump("in_qb", T, NH * 256, F2);
                dump_half("in_qa", qa_h, (size_t)T * NH * 576, T);
                dump_half("in_ctx", (const __half*)ctx_ws, (size_t)T * NH * 512, T);
                dump_half("in_o", o_h, (size_t)T * NH * 256, T);
                maybe_dump("in_gate", T, NH * 256, gate_buf);
            }
        } else {
            { PS _q(this, "mla_attend_vup_prefill");
#if !HY4_CUDA
              if (use_unabs) {
                  hipv2::mla_unabs::mla_unabs_attend_vup(st, qa_h, qa_bytes, cache, (const float*)tw(pa + ".learnable_sink_param"),
                                                         wk_layer, wv_layer, gate_buf, o_h, ctx_ws, ctx_bytes, a);
              } else
#endif
              if (mla_use_hip_v2(a)) {
                  mla_attend_dispatch(st, qa_h, cache, (const float*)tw(pa + ".learnable_sink_param"), (__half*)ctx_ws, a, mla_ws, mla_ws_bytes);
                  mla_vup(st, (const __half*)ctx_ws, wv_layer, gate_buf, o_h, a.M, a.NH);
              } else {
                  mla_attention(st, qa_h, cache, (const float*)tw(pa + ".learnable_sink_param"), wv_layer, gate_buf, o_h, ctx_ws, a, mla_ws, mla_ws_bytes);
              }
            }
        }
#if !HY4_CUDA
        if (il >= 1 && !dump && T >= 128)
            lin_preq8_oneshot(pa + ".o_proj.weight", o_h, F1, T, F2, f_buf_b, (__half*)F2, f_buf_b);
        else
#endif
        lin(pa + ".o_proj.weight", o_h, F1, T, !dump ? (__half*)F2 : nullptr, !dump ? f_buf_b : 0u);  // [T][3072]
        if (dump && il == dump_layer) maybe_dump("in_oproj", T, HID, F1);
        { PS _q(this, "o_norm_post"); hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F1, (const float*)nullptr, (const float*)tw(pa + ".post_proj_norm.weight"), x, post, c.rms_eps); }
    }

    // Simultaneous PCIe H2D GPU miss-sharing + CPU pool + next-layer L3 prefetch for decode/verify (T <= 8).
    // Splits missed tier-2 experts between GPU (highest token-multiplicity experts streamed over st2 into d_scratch[b]
    // and executed with moe_experts(..., accum=1)) and CPU pool concurrently, then kicks L3 prefetch for layer ml+1.
    void run_hybrid_miss_layer(int ml, int T, const float* hz_in = nullptr, const int32_t* hidx_in = nullptr, const float* hw_in = nullptr) {
        const float* hz_p = hz_in ? hz_in : h_z;
        const int32_t* hidx_p = hidx_in ? hidx_in : h_idx;
        const float* hw_p = hw_in ? hw_in : h_w;
        const size_t nz = (size_t)T * 1536;
        const bool do_tail = (tail_skip > 0 && T <= 16);
        int ecnt[512] = {};
        int minr[512];
        if (do_tail) for (int e = 0; e < 512; ++e) minr[e] = 99;
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < 16; ++s) {
                const int e = hidx_p[(size_t)t * 16 + s];
                if (e >= 0 && e < 512) {
                    ++ecnt[e];
                    if (do_tail && s < minr[e]) minr[e] = s;
                }
            }
        }
        struct MissCand { int e; int cnt; const uint8_t* body; uint32_t bytes; int preg; };
        MissCand cands[128];
        int nc = 0, n_pinned_cands = 0, w_tot = 0;
        bool has_cold_miss = false;
        auto al4k = [](size_t x) { return (x + 4095) & ~(size_t)4095; };
        for (int e = 0; e < 512; ++e) {
            if (ecnt[e] <= 0) continue;
            const int gi = ml * 512 + e;
            if (total_vcache_nslots() > 0 && vram_flag[gi]) continue;
            if (g.experts[gi].tier < 2) continue;
            if (do_tail && minr[e] >= tail_skip) continue;
            if (g.experts[gi].tier == 2 && cpu.resident(ml, e)) {
                CpuExpertView vw = cpu.view(ml, e);
                if (vw.body && nc < 128) {
                    const int preg = pf_pinned_regs.empty() ? -1 : pf_pin_region(vw.body, al4k(vw.body_bytes));
                    if (preg >= 0) ++n_pinned_cands;
                    cands[nc++] = {e, ecnt[e], vw.body, vw.body_bytes, preg};
                    w_tot += ecnt[e];
                }
            } else if (g.experts[gi].tier == 3) {
                has_cold_miss = true;
            }
        }
        // Poll any completed non-blocking PCIe+GPU calibration timing sample from a prior layer
        if (cal_ev_inflight && ev_cal_b && ev_cal_d &&
            hipEventQuery(ev_cal_b) == hipSuccess && hipEventQuery(ev_cal_d) == hipSuccess) {
            float h2d_ms = 0.0f, kern_ms = 0.0f;
            if (hipEventElapsedTime(&h2d_ms, ev_cal_a, ev_cal_b) == hipSuccess &&
                hipEventElapsedTime(&kern_ms, ev_cal_c, ev_cal_d) == hipSuccess) {
                DecCal& dc = dec_cal[cal_ev_bucket];
                const double dma_ms = std::max(0.0, (double)h2d_ms);
                const double pack_eff = cal_ev_split
                    ? (0.5 * cal_ev_pack_ms + std::max(0.5 * cal_ev_pack_ms, dma_ms))
                    : (cal_ev_pack_ms + dma_ms);
                dc.gpu_ms_acc += pack_eff + std::max(0.0, (double)kern_ms);
                dc.gpu_exp_acc += (uint64_t)cal_ev_ngpu;
                dc.gpu_bytes_acc += cal_ev_bytes;
                if (dc.gpu_exp_acc >= 24 && dc.cpu_exp_acc >= 24 && dc.gpu_ms_acc > 1e-4 && dc.cpu_ms_acc > 1e-4) {
                    const double rate_gpu = (double)dc.gpu_exp_acc / dc.gpu_ms_acc;
                    const double rate_cpu = (double)dc.cpu_exp_acc / dc.cpu_ms_acc;
                    const double avg_exp_b = (double)dc.gpu_bytes_acc / (double)dc.gpu_exp_acc;
                    double opt = 0.0;
                    if (cal_ev_bucket == 0) {
                        // A5 + #636: On T=1, never split ~5 misses 50/50 (pays both GPU launch and CPU wakeup).
                        // Snap to 100% zero-copy GPU when GPU is >= 1.25x faster than CPU (skips cpu.submit/wait + d_zcpu H2D -> 30+ tok/s on IQ2_XXS!),
                        // otherwise 0.0 (100% CPU when CPU matches/beats PCIe!).
                        opt = (rate_gpu >= 1.25 * rate_cpu) ? 1.0 : 0.0;
                    } else {
                        opt = rate_gpu / (rate_gpu + rate_cpu);
                        if (opt < 0.15) opt = 0.0;
                        else if (rate_gpu >= 2.2 * rate_cpu) opt = std::min(0.90, opt);
                        else if (avg_exp_b > 2.4e6) opt = std::min(0.45, opt);
                        else opt = std::min(0.80, opt);
                    }
                    dc.share = opt;
                    if (dc.samples >= 20 && !dc.calibrated) {
                        dc.calibrated = true;
                        fprintf(stderr, "[hybrid] calibrated PCIe/CPU miss split (%s, %s): gpu=%.1f exp/ms vs cpu=%.1f exp/ms -> pcie_share=%.2f\n",
                                cal_ev_bucket == 0 ? "T=1" : "T>=2", !pf_pinned_regs.empty() ? "zero-copy" : "bounce", rate_gpu, rate_cpu, dc.share);
                    }
                }
            }
            cal_ev_inflight = false;
        }
        // Zero-cliff fast path when 0 host/cold misses occur on this layer (e.g. 90-99% VRAM partial spill!)
        if (nc == 0 && !has_cold_miss) {
            if (total_vcache_nslots() > 0) vcache_note_decode(ml, T, hidx_p, nullptr, nullptr, hw_p);
            if (d_zcpu_dirty) {
                HCK(hipMemsetAsync(d_zcpu, 0, nz * 4, st));
                d_zcpu_dirty = false;
            }
            return;
        }
        // A5 + #636: Honor tuned/measured dec_pcie_share cleanly (NEVER force nc <= 8 misses over PCIe!).
        // In auto mode, stream ONLY zero-copy pinned experts (preg >= 0) — works on BOTH 100% pinned AND partial-pinned Linux hosts with ZERO std::memcpy bounce!
        uint8_t gpu_shared[512] = {};
        uint32_t gpu_e_off[512];
        for (int e = 0; e < 512; ++e) gpu_e_off[e] = UINT32_MAX;
        int n_gpu = 0;
        const bool auto_zero_copy = (dec_pcie_share < 0.0) && !pf_pinned_regs.empty();
        const bool pcie_ok = !vcache_frozen && pf_stream && T <= 8 && nc > 0 && d_scratch[0] != nullptr && h_pf_dyn_table[0] != nullptr && d_pf_dyn_table[0] != nullptr &&
                             ((auto_zero_copy && n_pinned_cands > 0) || (dec_pcie_share > 0.0 && (!pf_bounce || h_bounce[0] != nullptr)));
        const int tc = std::min(T, 8);
        const int cal_bkt = (T == 1) ? 0 : 1;
        const double base_share = !pf_pinned_regs.empty() ? dec_pcie_auto_pinned[tc] : dec_pcie_auto_bounce[tc];
        double share_frac = 0.0;
        if (dec_pcie_share >= 0.0) {
            share_frac = dec_pcie_share;
        } else if (has_cold_miss) {
            share_frac = 0.0;  // SSD-spilled layers stay on CPU/SSD pool cleanly
        } else {
            share_frac = (dec_cal[cal_bkt].share >= 0.0) ? dec_cal[cal_bkt].share : base_share;
        }
        int gpu_e[128];
        int n_gpu_e = 0;
        int buf_used = -1;
        bool all_gpu_pinned = true;
        if (pcie_ok && share_frac > 0.001) {
            std::sort(cands, cands + nc, [](const MissCand& a, const MissCand& b) {
                const bool ap = a.preg >= 0, bp = b.preg >= 0;
                if (ap != bp) return ap > bp;  // always prefer zero-copy pinned experts for GPU PCIe DMA
                return a.cnt != b.cnt ? (a.cnt > b.cnt) : (a.body < b.body);
            });
            const int elig = auto_zero_copy ? n_pinned_cands : nc;
            const int n_goal = (share_frac >= 0.999) ? elig : std::max(1, (int)std::lround(share_frac * (double)elig));
            size_t b_acc = 0;
            for (int i = 0; i < nc && n_gpu_e < n_goal; ++i) {
                if (auto_zero_copy && cands[i].preg < 0) continue;
                if (share_frac < 0.999 && cands[i].cnt < dec_pcie_min_cnt) break;
                const size_t sz = al4k(cands[i].bytes);
                if (b_acc + sz > pf_cap) continue;
                gpu_shared[cands[i].e] = 1;
                gpu_e[n_gpu_e++] = i;
                if (cands[i].preg < 0) all_gpu_pinned = false;
                b_acc += sz;
            }
            n_gpu = n_gpu_e;
        }
        // Build CPU pair mask and LAUNCH CPU POOL FIRST so CPU cores wake up immediately while host queues PCIe DMAs!
        int n_cpu_pairs = 0;
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < 16; ++s) {
                const size_t i = (size_t)t * 16 + s;
                const int e = hidx_p[i];
                uint8_t u = (e >= 0 && e < 512 && !gpu_shared[e] && !(total_vcache_nslots() > 0 && vram_flag[ml * 512 + e]) && g.experts[(size_t)ml * 512 + e].tier >= 2) ? 1 : 0;
                if (u && do_tail && minr[e] >= tail_skip) {
                    u = 0;
                    ++tail_skipped_pairs;
                }
                h_use[i] = u;
                n_cpu_pairs += u;
            }
        }
        const int n_cpu_experts = (nc - n_gpu) + (has_cold_miss ? 1 : 0);
        const int n_cpu_tier2 = std::max(0, nc - n_gpu);
        dec_pcie_cpu_experts += (uint64_t)n_cpu_tier2;
        const bool want_cal = (dec_pcie_share < 0.0) && !vcache_frozen && !dec_cal[cal_bkt].calibrated && !has_cold_miss && (n_pinned_cands == nc) && n_gpu > 0 && n_cpu_tier2 > 0;
        const double t_cpu_sub = (n_cpu_pairs > 0 && want_cal) ? now_s() : 0.0;
        if (n_cpu_pairs > 0) {
            cpu.submit(ml, T, hz_p, hidx_p, hw_p, h_use.data(), h_zcpu);
        }
        if (n_gpu > 0) {
            const int b = ml % pf_nbuf;
            buf_used = b;
            if (ev_pf_done_set[b]) {
                HCK(hipEventSynchronize(ev_pf_done[b]));
                ev_pf_done_set[b] = false;
            }
            // Sort GPU-bound experts by host address for sequential DDR5 reads & coalesced PCIe DMA runs
            std::sort(gpu_e, gpu_e + n_gpu, [&](int a, int c_) { return cands[a].body < cands[c_].body; });
            ExpertDev* ht = h_pf_dyn_table[b];
            for (int e = 0; e < 512; ++e) {
                ht[e].body_off = 0;
                ht[e].dn_off = 0;
                ht[e].gu_code = 0;
                ht[e].dn_code = 0;
                ht[e].pad = 1;
                ht[e].up_code = 0;
            }
            const bool rec_cal = want_cal && !cal_ev_inflight && ev_cal_a != nullptr;
            double pack_ms = 0.0;
            bool used_split = false;
            size_t off = 0;
            if (all_gpu_pinned) {
                // Zero-copy PCIe DMA directly from pinned CPU expert arena (works on BOTH 100%-pinned AND partial-pinned hosts!)
                if (rec_cal) HCK(hipEventRecord(ev_cal_a, st2));
                const uint8_t* run_src = nullptr;
                size_t run_off = 0, run_len = 0;
                int run_reg = -1;
                for (int i = 0; i < n_gpu; ++i) {
                    const MissCand& mc = cands[gpu_e[i]];
                    const ExpertRef& er = g.experts[(size_t)ml * 512 + mc.e];
                    const size_t sz = al4k(mc.bytes);
                    const int preg = mc.preg;
                    gpu_e_off[mc.e] = (uint32_t)off;
                    ht[mc.e].body_off = (uint64_t)(uintptr_t)(d_scratch[b] + off) - (uint64_t)(uintptr_t)g.d_sec4;
                    ht[mc.e].dn_off = er.dn_off;
                    ht[mc.e].gu_code = er.gu_code;
                    ht[mc.e].dn_code = er.dn_code;
                    ht[mc.e].pad = 0;
                    ht[mc.e].up_code = er.up_code;
                    if (run_src && run_reg == preg && run_src + run_len == mc.body) {
                        run_len += sz;
                    } else {
                        if (run_src) HCK(hipMemcpyAsync(d_scratch[b] + run_off, run_src, run_len, hipMemcpyHostToDevice, st2));
                        run_src = mc.body;
                        run_off = off;
                        run_len = sz;
                        run_reg = preg;
                    }
                    off += sz;
                }
                if (run_src) HCK(hipMemcpyAsync(d_scratch[b] + run_off, run_src, run_len, hipMemcpyHostToDevice, st2));
            } else {
                // Explicit user HY4_DEC_PCIE_SHARE override on unpinned host: pack through pinned bounce ring
                const double t_pk0 = rec_cal ? now_s() : 0.0;
                const bool use_pf_pool = (n_cpu_pairs == 0 && n_gpu >= 6);
                PfGroup dec_grp;
                if (use_pf_pool) dec_grp.runs.reserve((size_t)n_gpu);
                for (int i = 0; i < n_gpu; ++i) {
                    const MissCand& mc = cands[gpu_e[i]];
                    const ExpertRef& er = g.experts[(size_t)ml * 512 + mc.e];
                    const size_t sz = al4k(mc.bytes);
                    gpu_e_off[mc.e] = (uint32_t)off;
                    ht[mc.e].body_off = (uint64_t)(uintptr_t)(d_scratch[b] + off) - (uint64_t)(uintptr_t)g.d_sec4;
                    ht[mc.e].dn_off = er.dn_off;
                    ht[mc.e].gu_code = er.gu_code;
                    ht[mc.e].dn_code = er.dn_code;
                    ht[mc.e].pad = 0;
                    ht[mc.e].up_code = er.up_code;
                    if (use_pf_pool) {
                        dec_grp.runs.push_back({mc.body, off, mc.bytes});
                    } else {
                        std::memcpy(h_bounce[b] + off, mc.body, mc.bytes);
                    }
                    off += sz;
                }
                if (use_pf_pool && !dec_grp.runs.empty()) {
                    dec_grp.total_bytes = off;
                    pf_pool.kick(b, h_bounce[b], &dec_grp, nullptr);
                    pf_pool.wait();
                }
                if (rec_cal) pack_ms = (now_s() - t_pk0) * 1000.0;
                if (rec_cal) HCK(hipEventRecord(ev_cal_a, st2));
                if (off > 0) HCK(hipMemcpyAsync(d_scratch[b], h_bounce[b], off, hipMemcpyHostToDevice, st2));
            }
            HCK(hipMemcpyAsync(d_pf_dyn_table[b], ht, 512 * sizeof(ExpertDev), hipMemcpyHostToDevice, st2));
            if (rec_cal) HCK(hipEventRecord(ev_cal_b, st2));
            HCK(hipEventRecord(ev_pf_copy[b], st2));
            dec_pcie_gpu_experts += (uint64_t)n_gpu;
            dec_pcie_bytes += (uint64_t)off;
            // Queue GPU execution of PCIe-streamed missed experts directly accumulating into zout_f (zero extra VRAM!)
            void* mws = T <= 8 ? moe_ws_dec : moe_ws;
            HCK(hipStreamWaitEvent(st, ev_pf_copy[b], 0));
            if (rec_cal) HCK(hipEventRecord(ev_cal_c, st));
            moe_experts(st, g.d_sec4, d_pf_dyn_table[b], z_h, moe_idx, moe_w, zout_f, T, mws, nullptr, nullptr, nullptr, /*accum=*/1);
            if (rec_cal) {
                HCK(hipEventRecord(ev_cal_d, st));
                cal_ev_inflight = true;
                cal_ev_bucket = cal_bkt;
                cal_ev_ngpu = n_gpu;
                cal_ev_bytes = (uint64_t)off;
                cal_ev_pack_ms = pack_ms;
                cal_ev_split = used_split;
            }
        }
        // Promote hottest misses into vcache: GPU-streamed misses copy D2D from d_scratch[buf_used] on `st` (~1.4 us, FREE!);
        // record ev_pf_done[buf_used] AFTER any D2D copies so d_scratch[buf_used] stays valid until they complete.
        if (total_vcache_nslots() > 0) vcache_note_decode(ml, T, hidx_p, buf_used >= 0 ? d_scratch[buf_used] : nullptr, buf_used >= 0 ? gpu_e_off : nullptr, hw_p);
        if (buf_used >= 0) {
            HCK(hipEventRecord(ev_pf_done[buf_used], st));
            ev_pf_done_set[buf_used] = true;
        }
        if (n_cpu_pairs > 0) {
            const double t_cw0 = want_cal ? now_s() : 0.0;
            cpu.wait();
            if (want_cal && n_cpu_tier2 > 0) {
                const double t_cw1 = now_s();
                const double wait_ms = (t_cw1 - t_cw0) * 1000.0;
                const double total_ms = (t_cw1 - t_cpu_sub) * 1000.0;
                const double cpu_ms = (wait_ms > 0.015) ? total_ms : (0.75 * total_ms);
                dec_cal[cal_bkt].cpu_ms_acc += std::max(0.01, cpu_ms);
                dec_cal[cal_bkt].cpu_exp_acc += (uint64_t)n_cpu_tier2;
                ++dec_cal[cal_bkt].samples;
            }
            // Record CPU-missed experts of layer ml and warm L3 for layer ml+1 during GPU's next MLA attention window (STRATA_L3_PF)
            int pn = 0;
            for (int i = 0; i < nc && pn < 64; ++i) {
                if (!gpu_shared[cands[i].e]) prev_cpu_miss[ml][pn++] = cands[i].e;
            }
            prev_cpu_miss_n[ml] = pn;
            if (ml + 1 < 41 && prev_cpu_miss_n[ml + 1] > 0) {
                cpu.prefetch_experts(ml + 1, prev_cpu_miss[ml + 1], prev_cpu_miss_n[ml + 1]);
            }
            HCK(hipMemcpyAsync(d_zcpu, h_zcpu, nz * 4, hipMemcpyHostToDevice, st));
            d_zcpu_dirty = true;
        } else {
            (void)n_cpu_experts;
            if (d_zcpu_dirty) {
                HCK(hipMemsetAsync(d_zcpu, 0, nz * 4, st));
                d_zcpu_dirty = false;
            }
        }
        (void)w_tot;
    }

    void launch_f2h(const float* src, __half* dst, size_t n) {
        if ((n & 3) == 0 && n >= 1024 && (((uintptr_t)src & 15) == 0) && (((uintptr_t)dst & 7) == 0))
            hipLaunchKernelGGL(k_f2h_v4, dim3(((n >> 2) + 255) / 256), dim3(256), 0, st,
                               reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n >> 2);
        else hipLaunchKernelGGL(k_f2h, dim3((n + 255) / 256), dim3(256), 0, st, src, dst, n);
    }
    void launch_swiglu_h(const float* a, const float* b, __half* out, size_t n) {
        if ((n & 3) == 0 && n >= 1024 && (((uintptr_t)a & 15) == 0) && (((uintptr_t)b & 15) == 0) && (((uintptr_t)out & 7) == 0))
            hipLaunchKernelGGL(k_swiglu_h_v4, dim3(((n >> 2) + 255) / 256), dim3(256), 0, st,
                               reinterpret_cast<const float4*>(a), reinterpret_cast<const float4*>(b), reinterpret_cast<uint2*>(out), n >> 2);
        else hipLaunchKernelGGL(k_swiglu_h, dim3((n + 255) / 256), dim3(256), 0, st, a, b, out, n);
    }
    void launch_add_inplace(float* dst, const float* src, size_t n) {
        if ((n & 3) == 0 && n >= 1024 && (((uintptr_t)dst & 15) == 0) && (((uintptr_t)src & 15) == 0))
            hipLaunchKernelGGL(k_add_inplace_v4, dim3(((n >> 2) + 255) / 256), dim3(256), 0, st,
                               reinterpret_cast<float4*>(dst), reinterpret_cast<const float4*>(src), n >> 2);
        else hipLaunchKernelGGL(k_add_inplace, dim3((n + 255) / 256), dim3(256), 0, st, dst, src, n);
    }

    // MoE after the router and the latent down projection (z_f = [T][1536] fp32, moe_idx / moe_w on the device) for a layer whose experts are split between the GPU and the CPU.
    // Order: copy z / idx / w to the host, queue everything the GPU can do without the CPU experts (VRAM experts, shared experts), then run the CPU experts while the GPU works,
    // add their partial sum into zout_f and finish (up projection, combine).
    void moe_hybrid_tail(int il, int T, const std::string& pm) {
        const size_t nz = (size_t)T * 1536;
        float* F3m = dump ? F3 : (F1 + (size_t)T * 1536);
        void* mws = T <= 8 ? moe_ws_dec : moe_ws;
        if (pf_active(T)) {
            const int ml = il - 1;
            const bool do_pf_cpu = has_pf_cpu && !pf_use_gather(T);
            const bool need_cpu_pass = (!pf_streams_cold && has_cold) || do_pf_cpu;
            const bool need_idx_host = need_cpu_pass || pf_use_gather(T) || (total_vcache_nslots() > 1 && !vcache_frozen);
            if (need_idx_host) {
                if (need_cpu_pass) {
                    HCK(hipMemcpyAsync(h_z, z_f, nz * 4, hipMemcpyDeviceToHost, st));
                    HCK(hipMemcpyAsync(h_w, moe_w, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
                }
                HCK(hipMemcpyAsync(h_idx, moe_idx, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
                HCK(hipEventRecord(ev_hyb, st));
            }
            { PS _q(this, "f2h"); launch_f2h(z_f, z_h, nz); }
            peers_launch(il, T);
            bool cpu_submitted = false;
            double t_cpu0 = 0.0;
            if (pf_use_gather(T)) {
                // Active-expert gather (pf_min_T <= T < pf_gather_max_T): only DMA host experts with cnt[e] > 0 that are NOT already in VRAM/vcache!
                // Uses pf_pool (8 threads) for DDR5 -> pinned bounce packing and pipelines batch bi+1 packing while GPU executes batch bi!
                HCK(hipEventSynchronize(ev_hyb));
                int ecnt[512] = {};
                for (size_t i = 0; i < (size_t)T * 16; ++i) {
                    const int e = h_idx[i];
                    if (e >= 0 && e < 512) {
                        ++ecnt[e];
                        if (total_vcache_nslots() > 1 && !vcache_frozen && !pf_layer_cnt.empty()) {
                            ++pf_layer_cnt[(size_t)ml * 512 + (size_t)e];
                            pf_chunk_tokens = T;
                        }
                    }
                }
                auto al = [](size_t x) { return (x + 4095) & ~(size_t)4095; };
                std::vector<std::pair<const uint8_t*, int>> need;
                need.reserve(256);
                for (int e = 0; e < 512; ++e) {
                    if (ecnt[e] > 0 && g.experts[ml * 512 + e].tier == 2 && !vram_flag[ml * 512 + e] && cpu.resident(ml, e)) {
                        CpuExpertView vw = cpu.view(ml, e);
                        if (vw.body) need.push_back({vw.body, e});
                    }
                }
                std::sort(need.begin(), need.end());  // sequential DDR5 address order + coalesced runs
                std::vector<PfGroup> gbatches;
                std::vector<std::vector<std::pair<int, size_t>>> batch_eo;
                gbatches.emplace_back();
                batch_eo.emplace_back();
                size_t cur_off = 0;
                for (const auto& pe : need) {
                    CpuExpertView vw = cpu.view(ml, pe.second);
                    const size_t sz = al(vw.body_bytes);
                    if (cur_off + sz > pf_cap && cur_off > 0) {
                        gbatches.back().total_bytes = cur_off;
                        gbatches.emplace_back();
                        batch_eo.emplace_back();
                        cur_off = 0;
                    }
                    PfGroup& G = gbatches.back();
                    const int preg = pf_pin_region(pe.first, sz);
                    if (!G.runs.empty() && G.runs.back().pin_reg == preg && G.runs.back().host + G.runs.back().bytes == pe.first) G.runs.back().bytes += sz;
                    else { PfRun rr{}; rr.host = pe.first; rr.dev_off = cur_off; rr.bytes = sz; rr.pinned = (preg >= 0); rr.pin_reg = preg; G.runs.push_back(rr); }
                    batch_eo.back().push_back({pe.second, cur_off});
                    cur_off += sz;
                }
                gbatches.back().total_bytes = cur_off;
                const int nb = (int)gbatches.size();
                if (pf_bounce) {
                    pf_pool.wait();
                    pf_packed_seq[0] = pf_packed_seq[1] = -1;
                    if (!gbatches[0].runs.empty()) {
                        pf_pool.kick(0, h_bounce[0], &gbatches[0], ev_pf_copy_set[0] ? ev_pf_copy[0] : nullptr);
                    }
                } else if (!gbatches[0].runs.empty()) {
                    // L1: Zero-copy pinned-RAM direct DMA for batch 0 (0 CPU memcpy, 0 bounce buffer!)
                    if (ev_pf_done_set[0]) HCK(hipStreamWaitEvent(st2, ev_pf_done[0], 0));
                    for (const PfRun& r : gbatches[0].runs)
                        HCK(hipMemcpyAsync(d_scratch[0] + r.dev_off, r.host, r.bytes, hipMemcpyHostToDevice, st2));
                    HCK(hipEventRecord(ev_pf_copy[0], st2));
                    ev_pf_copy_set[0] = true;
                }
                // Group 0 runs all GPU0 VRAM/vcache experts + first batch of active host experts; subsequent batches add into zout_f
                for (int bi = 0; bi < nb; ++bi) {
                    const int b = bi % pf_nbuf;
                    if (!gbatches[bi].runs.empty()) {
                        if (pf_bounce) {
                            pf_pool.wait();
                            if (ev_pf_done_set[b]) HCK(hipStreamWaitEvent(st2, ev_pf_done[b], 0));
                            HCK(hipMemcpyAsync(d_scratch[b], h_bounce[b], gbatches[bi].total_bytes, hipMemcpyHostToDevice, st2));
                            HCK(hipEventRecord(ev_pf_copy[b], st2));
                            ev_pf_copy_set[b] = true;
                        }
                        HCK(hipStreamWaitEvent(st, ev_pf_copy[b], 0));
                    }
                    // Lookahead of batch bi+1 into the alternate buffer while GPU executes batch bi
                    if (pf_nbuf > 1 && bi + 1 < nb && !gbatches[bi + 1].runs.empty()) {
                        const int bn = (bi + 1) % pf_nbuf;
                        if (pf_bounce) {
                            pf_pool.kick(bn, h_bounce[bn], &gbatches[bi + 1], ev_pf_copy_set[bn] ? ev_pf_copy[bn] : nullptr);
                        } else {
                            if (ev_pf_done_set[bn]) HCK(hipStreamWaitEvent(st2, ev_pf_done[bn], 0));
                            for (const PfRun& r : gbatches[bi + 1].runs)
                                HCK(hipMemcpyAsync(d_scratch[bn] + r.dev_off, r.host, r.bytes, hipMemcpyHostToDevice, st2));
                            HCK(hipEventRecord(ev_pf_copy[bn], st2));
                            ev_pf_copy_set[bn] = true;
                        }
                    } else if (!pf_bounce && bi + 1 < nb && !gbatches[bi + 1].runs.empty()) {
                        // Single-buffer fallback: queue next batch after current batch finishes below
                    }
                    if (ev_pf_done_set[b]) HCK(hipEventSynchronize(ev_pf_done[b]));  // safe to overwrite h_pf_dyn_table[b]
                    ExpertDev* tbl = h_pf_dyn_table[b];
                    for (int e = 0; e < 512; ++e) {
                        const int gi = ml * 512 + e;
                        tbl[e] = h_experts[gi];
                        const bool on_gpu0 = (gi >= (int)vowner_gpu.size()) || (vowner_gpu[gi] == 0);
                        if (bi > 0 || !vram_flag[gi] || !on_gpu0) tbl[e].pad = 1;
                    }
                    for (const auto& eo : batch_eo[bi]) {
                        tbl[eo.first].body_off = (uint64_t)(uintptr_t)(d_scratch[b] + eo.second) - (uint64_t)(uintptr_t)g.d_sec4;
                        tbl[eo.first].pad = 0;
                    }
                    HCK(hipMemcpyAsync(d_pf_dyn_table[b], tbl, 512 * sizeof(ExpertDev), hipMemcpyHostToDevice, st));
                    { PS _q(this, "moe_experts(pf_gather)"); moe_experts(st, g.d_sec4, d_pf_dyn_table[b], z_h, moe_idx, moe_w, nullptr, T, mws, nullptr, nullptr, nullptr, 0, (!dump && T >= 128) ? (void*)qa_h : nullptr, (size_t)Tc * 64 * 576 * sizeof(__half)); }
                    HCK(hipEventRecord(ev_pf_done[b], st));
                    ev_pf_done_set[b] = true;
                    if (!pf_bounce && pf_nbuf == 1 && bi + 1 < nb && !gbatches[bi + 1].runs.empty()) {
                        HCK(hipStreamWaitEvent(st2, ev_pf_done[0], 0));
                        for (const PfRun& r : gbatches[bi + 1].runs)
                            HCK(hipMemcpyAsync(d_scratch[0] + r.dev_off, r.host, r.bytes, hipMemcpyHostToDevice, st2));
                        HCK(hipEventRecord(ev_pf_copy[0], st2));
                        ev_pf_copy_set[0] = true;
                    }
                }
                { PS _q(this, "moe_reduce(pf_gather)"); moe_reduce_only(st, mws, T, d_pf_gpu_masks + (size_t)ml * 512, moe_idx, zout_f); }
                if (pf_bounce) pf_pool.wait();
            } else {
                // Full-layer pipelined streaming (T >= pf_gather_max_T, e.g. Tc=2048/4096/8192):
                // Group 0 runs GPU0 VRAM/vcache experts with ZERO H2D wait while st2 streams cold RAM/NVMe groups!
                // Deferred rank-order exact k_moe_reduce runs ONCE after all groups -> 0 ULP sum-order drift vs 100% VRAM!
                const std::vector<PfGroup>& gs = pf_groups[ml];
                const bool d2d_vc_ok = (total_vcache_nslots() > 1 && !vcache_frozen && peer_runs.empty() && !pf_layer_cnt.empty());
                bool idx_counted = false;
                for (size_t gi = 0; gi < gs.size(); ++gi) {
                    const PfGroup& G = gs[gi];
                    const int k = G.dma_seq;
                    const int b = (k >= 0) ? (k % pf_nbuf) : -1;
                    if (k >= 0) {
                        pf_pump(k);
                        HCK(hipStreamWaitEvent(st, ev_pf_copy[b], 0));
                    } else if (pf_ndma > 0) {
                        pf_prefetch_async(pf_layer_first_dma[ml] + pf_nbuf - 1);
                    }
                    { PS _q(this, "moe_experts(pf)"); moe_experts(st, g.d_sec4, G.table, z_h, moe_idx, moe_w, nullptr, T, mws, nullptr, nullptr, nullptr, 0, (!dump && T >= 128) ? (void*)qa_h : nullptr, (size_t)Tc * 64 * 576 * sizeof(__half)); }
                    if (k >= 0 && d2d_vc_ok && !G.exp_offs.empty() && !G.has_disk) {
                        if (!idx_counted && need_idx_host && !need_cpu_pass) {
                            HCK(hipEventSynchronize(ev_hyb));
                            for (size_t i = 0; i < (size_t)T * 16; ++i) {
                                const int e = h_idx[i];
                                if (e >= 0 && e < 512) ++pf_layer_cnt[(size_t)ml * 512 + (size_t)e];
                            }
                            pf_chunk_tokens = T;
                            idx_counted = true;
                        }
                        if (idx_counted || cpu_submitted) {
                            vcache_fold_layer_pf(ml, T);
                            vcache_d2d_swap_group(ml, G, b);
                        }
                    }
                    if (k >= 0) {
                        HCK(hipEventRecord(ev_pf_done[b], st));
                        ev_pf_done_set[b] = true;
                        ++pf_next_comp;
                        pf_prefetch_async(k + pf_nbuf);
                    }
                    // Launch parallel CPU subset (cold + pf_cpu_flag) right after group 0 is queued so CPU runs concurrently with remaining PCIe+GPU groups!
                    if (gi == 0 && need_cpu_pass) {
                        t_cpu0 = now_s();
                        HCK(hipEventSynchronize(ev_hyb));
                        for (size_t i = 0; i < (size_t)T * 16; ++i) {
                            const int e = h_idx[i];
                            uint8_t u = 0;
                            if (e >= 0 && e < 512) {
                                if (!pf_streams_cold && has_cold && cold_flag[(size_t)ml * 512 + (size_t)e]) u = 1;
                                if (do_pf_cpu && pf_cpu_flag[(size_t)ml * 512 + (size_t)e]) u = 1;
                                if (total_vcache_nslots() > 1 && !vcache_frozen && !pf_layer_cnt.empty()) {
                                    ++pf_layer_cnt[(size_t)ml * 512 + (size_t)e];
                                    pf_chunk_tokens = T;
                                }
                            }
                            h_use[i] = u;
                        }
                        idx_counted = true;
                        cpu.submit(ml, T, h_z, h_idx, h_w, h_use.data(), h_zcpu);
                        cpu_submitted = true;
                    }
                }
                { PS _q(this, "moe_reduce(pf)"); moe_reduce_only(st, mws, T, d_pf_gpu_masks + (size_t)ml * 512, moe_idx, zout_f); }
                if (need_idx_host && !need_cpu_pass && !idx_counted) {
                    HCK(hipEventSynchronize(ev_hyb));
                    for (size_t i = 0; i < (size_t)T * 16; ++i) {
                        const int e = h_idx[i];
                        if (e >= 0 && e < 512 && !pf_layer_cnt.empty()) {
                            ++pf_layer_cnt[(size_t)ml * 512 + (size_t)e];
                            pf_chunk_tokens = T;
                        }
                    }
                }
            }
            peers_gather(il, T);
            if (need_cpu_pass) {
                if (!cpu_submitted) {
                    t_cpu0 = now_s();
                    if (!pf_use_gather(T)) HCK(hipEventSynchronize(ev_hyb));
                    for (size_t i = 0; i < (size_t)T * 16; ++i) {
                        const int e = h_idx[i];
                        h_use[i] = (e >= 0 && e < 512 && has_cold) ? cold_flag[(size_t)ml * 512 + (size_t)e] : 0;
                        if (!pf_use_gather(T) && total_vcache_nslots() > 1 && !vcache_frozen && e >= 0 && e < 512 && !pf_layer_cnt.empty()) {
                            ++pf_layer_cnt[(size_t)ml * 512 + (size_t)e];
                            pf_chunk_tokens = T;
                        }
                    }
                    cpu.submit(ml, T, h_z, h_idx, h_w, h_use.data(), h_zcpu);
                }
                cpu.wait();
                t_cpu_wait += now_s() - t_cpu0;
                HCK(hipMemcpyAsync(d_zcpu, h_zcpu, nz * 4, hipMemcpyHostToDevice, st));
                hipLaunchKernelGGL(k_add_inplace, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, (const float*)d_zcpu, nz);
            }
            { PS _q(this, "f2h"); launch_f2h(zout_f, z_h, nz); }
            const size_t f_buf_b = (size_t)Tc * 16384 * sizeof(float);
            const size_t sh_scr_b = (size_t)(Tc * 16384 - T * 5120) * sizeof(float);
#if !HY4_CUDA
            if (!dump && T >= 128) {
                lin_preq8_oneshot(pm + ".routed_expert_up_proj.weight", z_h, F2, T, F1, f_buf_b, (__half*)F1, f_buf_b);
                const std::string sh_g = pm + ".shared_experts.gate_proj.weight";
                const std::string sh_u = pm + ".shared_experts.up_proj.weight";
                uint8_t* sh_scr = reinterpret_cast<uint8_t*>(F1 + (size_t)T * 5120);
                const auto pq_sh = prep_preq8(cur_h, T, HID, sh_scr, sh_scr_b);
                void* sh_ws = pq_sh.Xq ? (sh_scr + pq_sh.used_bytes) : nullptr;
                const size_t sh_ws_b = pq_sh.Xq ? (sh_scr_b - pq_sh.used_bytes) : 0u;
                lin_preq8(sh_g, pq_sh, sh_ws, sh_ws_b, cur_h, F1, T, (__half*)(F1 + (size_t)T * 5120), sh_scr_b);
                lin_preq8(sh_u, pq_sh, sh_ws, sh_ws_b, cur_h, F3m, T, (__half*)(F1 + (size_t)T * 5120), sh_scr_b);
                { PS _q(this, "swiglu"); launch_swiglu_h(F1, F3m, H1, nz); }
                lin_preq8_oneshot(pm + ".shared_experts.down_proj.weight", H1, F3m, T, F1 + (size_t)T * 5120, sh_scr_b, (__half*)(F1 + (size_t)T * 5120), sh_scr_b);
            } else
#endif
            {
                lin(pm + ".routed_expert_up_proj.weight", z_h, F2, T, !dump ? (__half*)F1 : nullptr, !dump ? f_buf_b : 0u);  // [T][3072]
                lin(pm + ".shared_experts.gate_proj.weight", cur_h, F1, T, !dump ? (__half*)(F1 + (size_t)T * 5120) : nullptr, !dump ? sh_scr_b : 0u);
                lin(pm + ".shared_experts.up_proj.weight", cur_h, F3m, T, !dump ? (__half*)(F1 + (size_t)T * 5120) : nullptr, !dump ? sh_scr_b : 0u);
                { PS _q(this, "swiglu"); launch_swiglu_h(F1, F3m, H1, nz); }
                lin(pm + ".shared_experts.down_proj.weight", H1, F3m, T, !dump ? (__half*)(F1 + (size_t)T * 5120) : nullptr, !dump ? sh_scr_b : 0u);
            }
            { PS _q(this, "combine_norm_post"); hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F2, (const float*)F3m, (const float*)tw(pm + ".combine_output_norm.weight"), x, post, c.rms_eps); }
            return;
        }
        const int ml = il - 1;
        const bool use_pack = (T <= 16 && d_hyb_pack != nullptr && h_hyb_pack != nullptr);
        if (use_pack) {
            const size_t npack = (size_t)T * 1568;
            hipLaunchKernelGGL(k_hyb_pack, dim3((npack + 255) / 256), dim3(256), 0, st, z_f, moe_idx, moe_w, d_hyb_pack, T);
            HCK(hipMemcpyAsync(h_hyb_pack, d_hyb_pack, npack * 4, hipMemcpyDeviceToHost, st));
        } else {
            HCK(hipMemcpyAsync(h_z, z_f, nz * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_idx, moe_idx, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_w, moe_w, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
        }
        HCK(hipEventRecord(ev_hyb, st));
        { PS _q(this, "f2h"); hipLaunchKernelGGL(k_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, z_f, z_h, nz); }
        peers_launch(il, T);
        { PS _q(this, "moe_experts(gpu part)"); moe_experts(st, g.d_sec4, d_experts + (size_t)ml * 512, z_h, moe_idx, moe_w, zout_f, T, mws); }
#if !HY4_CUDA
        const bool use_gguf_sh = g.is_gguf && T == 1 && sdot4_dense_on() && linmulti_m1_on() && d_xq_cur && ml < (int)lm_gguf_sh.size() && lm_gguf_sh[ml].n_jobs > 0;
#else
        const bool use_gguf_sh = false;
#endif
        const bool use_sh = use_gguf_sh || (lm_ok_m(T) && ml < (int)lm_sh.size() && lm_sh[ml].d_jobs);
        float* F3s = use_sh ? F3_dec : F3m;
        if (use_sh) {
#if !HY4_CUDA
            if (use_gguf_sh) { PS _q(this, "lin shared_gu_gguf_m1"); hipv2::sdot4::launch_linmulti_sdot4(st, lm_gguf_sh[ml], d_xq_cur, 1); }
            else
#endif
            { PS _q(this, "lin shared_gu_multi"); linear_h_multi(st, lm_sh[ml], cur_h, T); }
        } else {
#if !HY4_CUDA
            if (g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur) {
                lin_xq(pm + ".shared_experts.gate_proj.weight", d_xq_cur, cur_h, F1, T);
                lin_xq(pm + ".shared_experts.up_proj.weight", d_xq_cur, cur_h, F3s, T);
            } else
#endif
            {
                lin(pm + ".shared_experts.gate_proj.weight", cur_h, F1, T);  // [T][1536]
                lin(pm + ".shared_experts.up_proj.weight", cur_h, F3s, T);
            }
        }
        { PS _q(this, "swiglu"); hipLaunchKernelGGL(k_swiglu_h, dim3((nz + 255) / 256), dim3(256), 0, st, F1, F3s, H1, nz); }
        lin(pm + ".shared_experts.down_proj.weight", H1, F3s, T);  // [T][3072]
        double t0 = now_s();
        HCK(hipEventSynchronize(ev_hyb));
        const float* hz_p = use_pack ? reinterpret_cast<const float*>(h_hyb_pack) : h_z;
        const int32_t* hidx_p = use_pack ? reinterpret_cast<const int32_t*>(h_hyb_pack + (size_t)T * 1536) : h_idx;
        const float* hw_p = use_pack ? reinterpret_cast<const float*>(h_hyb_pack + (size_t)T * 1552) : h_w;
        run_hybrid_miss_layer(ml, T, hz_p, hidx_p, hw_p);
        t_cpu_wait += now_s() - t0;
        peers_gather(il, T);
        { PS _q(this, "add_f2h"); hipLaunchKernelGGL(k_add_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, (const float*)d_zcpu, z_h, nz); }
        lin(pm + ".routed_expert_up_proj.weight", z_h, F2, T);  // [T][3072]
        { PS _q(this, "combine_norm_post"); hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F2, (const float*)F3s, (const float*)tw(pm + ".combine_output_norm.weight"), x, post, c.rms_eps); }
    }

    void mlp_layer(int il, int T) {
        const std::string pm = L(il) + ".mlp";
        const float* hfn = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_fn");
        const float* hsc = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_scale");
        const float* hbs = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_base");
        { PS _q(this, "hc_mix"); hc_pre(x, hfn, hsc, hbs, (const float*)tw(L(il) + ".post_attention_layernorm.weight"), 8, T, cur_h, cur_f); }
#if !HY4_CUDA
        const bool xq_cur_ready = g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur != nullptr;
        if (xq_cur_ready) hipv2::sdot4::quantize_q8_1(st, cur_h, d_xq_cur, HID, T);
#else
        const bool xq_cur_ready = false;
#endif
        const size_t f_buf_b = (size_t)Tc * 16384 * sizeof(float);
        const size_t qa_buf_b = (size_t)Tc * 64 * 576 * sizeof(__half);
        if (il == 0) {
#if !HY4_CUDA
            if (xq_cur_ready && T == 1 && linmulti_m1_on() && lm_gguf_mlp0.n_jobs > 0) {
                PS _q(this, "lin mlp0_gu_gguf_m1"); hipv2::sdot4::launch_linmulti_sdot4(st, lm_gguf_mlp0, d_xq_cur, 1);
            } else
#endif
            if (lm_ok_m(T) && lm_mlp0.d_jobs) {
                PS _q(this, "lin mlp0_gu_multi"); linear_h_multi(st, lm_mlp0, cur_h, T);
            } else {
#if !HY4_CUDA
                if (xq_cur_ready) {
                    lin_xq(pm + ".gate_proj.weight", d_xq_cur, cur_h, F1, T);
                    lin_xq(pm + ".up_proj.weight", d_xq_cur, cur_h, F2, T);
                } else
#endif
                {
                    lin(pm + ".gate_proj.weight", cur_h, F1, T, !dump ? (__half*)F2 : nullptr, !dump ? f_buf_b : 0u);  // [T][13824]
                    lin(pm + ".up_proj.weight", cur_h, F2, T, !dump ? qa_h : nullptr, !dump ? qa_buf_b : 0u);
                }
            }
            size_t n = (size_t)T * 13824;
            { PS _q(this, "swiglu"); launch_swiglu_h(F1, F2, H1, n); }
            lin(pm + ".down_proj.weight", H1, F3, T, !dump ? (__half*)F2 : nullptr, !dump ? f_buf_b : 0u);  // [T][3072]
            { PS _q(this, "o_norm_post"); hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F3, (const float*)nullptr, (const float*)tw(pm + ".post_fc2_norm.weight"), x, post, c.rms_eps); }
        } else {
            // router
            {
                PS _q(this, "router_gemv");
                const float* rw = (const float*)tw(pm + ".gate.weight");
                if (T <= 1) hipLaunchKernelGGL((k_f32_gemv_t<1>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
                else if (T <= 2) hipLaunchKernelGGL((k_f32_gemv_t<2>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
                else if (T <= 4) hipLaunchKernelGGL((k_f32_gemv_t<4>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
                else if (T <= 6) hipLaunchKernelGGL((k_f32_gemv_t<6>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
                else if (T <= 8) hipLaunchKernelGGL((k_f32_gemv_t<8>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
                else if (T <= 16) hipLaunchKernelGGL(k_f32_gemv, dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
#if !HY4_CUDA
                else if (!dump && T >= 128 && hipv2::wmma128::f32_gemm_wmma2t(st, rw, (const float*)cur_f, F1, 512, HID, T)) {}
#endif
                else hipLaunchKernelGGL(k_f32_gemm, dim3(8, (T + 63) / 64), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
            }
            const bool expert_peers = has_expert_peers();
            route_now = !g.is_gguf && (tune & TN_ROUTE) && T == 1 && !hyb && !expert_peers;
            {
                PS _q(this, "router_topk");
                const uint4* ex_res = (const uint4*)(d_experts + (size_t)(il - 1) * 512);
                const uint4* exl = route_now ? ex_res : nullptr;
                uint4* rec = route_now ? (uint4*)slot_rec : nullptr;
                const float* rb = (const float*)tw(pm + ".gate.e_score_correction_bias");
                if (tune & TN_TOPK) hipLaunchKernelGGL(k_router_topk_w32, dim3(T), dim3(32), 0, st, F1, rb, moe_idx, moe_w, 16, c.routed_scale, exl, rec, route_prior, ex_res);
                else hipLaunchKernelGGL(k_router_topk, dim3(T), dim3(256), 0, st, F1, rb, moe_idx, moe_w, 512, 16, c.routed_scale, exl, rec, route_prior, ex_res);
            }
            size_t nz = (size_t)T * 1536;
#if !HY4_CUDA
            if (xq_cur_ready) lin_xq(pm + ".routed_expert_down_proj.weight", d_xq_cur, cur_h, z_f, T);
            else if (!dump && T >= 128)
                lin_preq8_oneshot(pm + ".routed_expert_down_proj.weight", cur_h, z_f, T, F2, f_buf_b, (__half*)F2, f_buf_b);
            else
#endif
            lin(pm + ".routed_expert_down_proj.weight", cur_h, z_f, T, !dump ? (__half*)F2 : nullptr, !dump ? f_buf_b : 0u);  // [T][1536]
            if (hyb) { moe_hybrid_tail(il, T, pm); } else {
            void* mws = T <= 8 ? moe_ws_dec : moe_ws;
            const int moe_dec_lim = g.is_gguf
                ? std::min(std::min(skd::moe_dec_max_m(), gq::arch_tuning(gq::hip_device_arch(g.primary_gpu)).moe_dec_max_m), HY4_MOE_DEC_MAXM)
                : std::min(skd::moe_dec_max_m(), HY4_MOE_DEC_MAXM);
            const bool nof = T <= std::min(8, moe_dec_lim) && (tune & TN_NOF2H) && !expert_peers;  // fp32 latent read directly by the expert kernels, fp16 result written by their reduce
            if (nof) { PS _q(this, "moe_experts"); moe_experts(st, g.d_sec4, d_experts + (size_t)(il - 1) * 512, nullptr, moe_idx, moe_w, zout_f, T, mws, z_f, z_h, route_now ? slot_rec : nullptr); }
            else {
            { PS _q(this, "f2h"); launch_f2h(z_f, z_h, nz); }
            peers_launch(il, T);
            float* reduced = zout_f;
#ifdef STRATA_HY4_DISTRIBUTED
            if (remote_experts) reduced = nullptr;
#endif
            { PS _q(this, "moe_experts"); moe_experts(st, g.d_sec4, d_experts + (size_t)(il - 1) * 512, z_h, moe_idx, moe_w, reduced, T, mws, nullptr, nullptr, route_now ? slot_rec : nullptr, 0, (!dump && T >= 128) ? (void*)qa_h : nullptr, (size_t)Tc * 64 * 576 * sizeof(__half)); }
            peers_gather(il, T);
            { PS _q(this, "f2h"); launch_f2h(zout_f, z_h, nz); }
            }
#if !HY4_CUDA
            if (!dump && T >= 128)
                lin_preq8_oneshot(pm + ".routed_expert_up_proj.weight", z_h, F2, T, F1, f_buf_b, (__half*)F1, f_buf_b);
            else
#endif
            lin(pm + ".routed_expert_up_proj.weight", z_h, F2, T, !dump ? (__half*)F1 : nullptr, !dump ? f_buf_b : 0u);  // [T][3072]
#if !HY4_CUDA
            const bool use_gguf_sh = xq_cur_ready && T == 1 && linmulti_m1_on() && (il - 1) < (int)lm_gguf_sh.size() && lm_gguf_sh[il - 1].n_jobs > 0;
#else
            const bool use_gguf_sh = false;
#endif
            const bool use_sh = use_gguf_sh || (lm_ok_m(T) && (il - 1) < (int)lm_sh.size() && lm_sh[il - 1].d_jobs);
            float* F3m = use_sh ? F3_dec : (dump ? F3 : (F1 + (size_t)T * 1536));
            const size_t sh_scr_b = (size_t)(Tc * 16384 - T * 5120) * sizeof(float);
            if (use_sh) {
#if !HY4_CUDA
                if (use_gguf_sh) { PS _q(this, "lin shared_gu_gguf_m1"); hipv2::sdot4::launch_linmulti_sdot4(st, lm_gguf_sh[il - 1], d_xq_cur, 1); }
                else
#endif
                { PS _q(this, "lin shared_gu_multi"); linear_h_multi(st, lm_sh[il - 1], cur_h, T); }
            } else {
#if !HY4_CUDA
                if (xq_cur_ready) {
                    lin_xq(pm + ".shared_experts.gate_proj.weight", d_xq_cur, cur_h, F1, T);
                    lin_xq(pm + ".shared_experts.up_proj.weight", d_xq_cur, cur_h, F3m, T);
                } else if (!dump && T >= 128) {
                    const std::string sh_g = pm + ".shared_experts.gate_proj.weight";
                    const std::string sh_u = pm + ".shared_experts.up_proj.weight";
                    uint8_t* sh_scr = reinterpret_cast<uint8_t*>(F1 + (size_t)T * 5120);
                    const auto pq_sh = prep_preq8(cur_h, T, HID, sh_scr, sh_scr_b);
                    void* sh_ws = pq_sh.Xq ? (sh_scr + pq_sh.used_bytes) : nullptr;
                    const size_t sh_ws_b = pq_sh.Xq ? (sh_scr_b - pq_sh.used_bytes) : 0u;
                    lin_preq8(sh_g, pq_sh, sh_ws, sh_ws_b, cur_h, F1, T, (__half*)(F1 + (size_t)T * 5120), sh_scr_b);
                    lin_preq8(sh_u, pq_sh, sh_ws, sh_ws_b, cur_h, F3m, T, (__half*)(F1 + (size_t)T * 5120), sh_scr_b);
                } else
#endif
                {
                    lin(pm + ".shared_experts.gate_proj.weight", cur_h, F1, T, !dump ? (__half*)(F1 + (size_t)T * 5120) : nullptr, !dump ? sh_scr_b : 0u);  // [T][1536]
                    lin(pm + ".shared_experts.up_proj.weight", cur_h, F3m, T, !dump ? (__half*)(F1 + (size_t)T * 5120) : nullptr, !dump ? sh_scr_b : 0u);
                }
            }
            { PS _q(this, "swiglu"); launch_swiglu_h(F1, F3m, H1, nz); }
#if !HY4_CUDA
            if (!dump && T >= 128)
                lin_preq8_oneshot(pm + ".shared_experts.down_proj.weight", H1, F3m, T, F1 + (size_t)T * 5120, sh_scr_b, (__half*)(F1 + (size_t)T * 5120), sh_scr_b);
            else
#endif
            lin(pm + ".shared_experts.down_proj.weight", H1, F3m, T, !dump ? (__half*)(F1 + (size_t)T * 5120) : nullptr, !dump ? sh_scr_b : 0u);  // [T][3072]
            { PS _q(this, "combine_norm_post"); hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F2, (const float*)F3m, (const float*)tw(pm + ".combine_output_norm.weight"), x, post, c.rms_eps); }
            }
        }
    }

    // Spill sparse KV + IndexPool to pinned mapped host memory (full max_ctx, once) when VRAM cannot grow further (e.g. 1M ctx on 32 GB)
    void kv_spill_to_host() {
        if (kv_is_host) return;
        const double t0 = now_s();
        HCK(hipDeviceSynchronize());
        const size_t os = (size_t)slots_sparse, ns = (size_t)((max_ctx + 8 + 15) / 16) * 16;
        const size_t row_b = kv_q8 ? (size_t)MLA_ROW_Q8_BYTES : ((size_t)576 * 2);  // MLA_ROW bytes (no Vt)
        auto host_alloc = [&](size_t bytes, void** hp) {
            void* dp = nullptr;
            HCK(hipHostMalloc(hp, bytes, hipHostMallocMapped));
            memset(*hp, 0, bytes);
            HCK(hipHostGetDevicePointer(&dp, *hp, 0));
            kv_host_ptrs.push_back(*hp);
            host_big_bytes += bytes;
            return dp;
        };
        for (int il = 0; il < c.n_layers; ++il) {
            if (c.is_swa[il]) continue;
            void* hp = nullptr;
            uint8_t* nd = (uint8_t*)host_alloc(ns * row_b, &hp);
            uint8_t* od = (uint8_t*)kcache[il];
            HCK(hipMemcpy(hp, od, os * row_b, hipMemcpyDeviceToHost));
            HCK(hipFree(od));
            kcache[il] = (__half*)nd;
            void* hp2 = nullptr;
            __half* niv = (__half*)host_alloc((size_t)(max_ctx + 8) * 256 * 2, &hp2);
            HCK(hipMemcpy(hp2, ivg[il], (size_t)(kv_alloc_pos + 8) * 256 * 2, hipMemcpyDeviceToHost));
            HCK(hipFree(ivg[il]));
            ivg[il] = niv;
            void* hp3 = nullptr;
            __half* npl = (__half*)host_alloc((size_t)(max_ctx / 4 + 8) * 128 * 2, &hp3);
            HCK(hipMemcpy(hp3, pooled[il], (size_t)(kv_alloc_pos / 4 + 8) * 128 * 2, hipMemcpyDeviceToHost));
            HCK(hipFree(pooled[il]));
            pooled[il] = npl;
        }
        kv_alloc_pos = max_ctx;
        slots_sparse = (int)ns;
        kv_is_host = true;
        ++kv_gen;
#if HY4_HAS_GRAPHS
        cg_clear();
#endif
        fprintf(stderr, "[runner] sparse KV + IndexPool moved to pinned host memory (%d positions, %.2f GB, %.2f s)\n", max_ctx, host_big_bytes / 1e9, now_s() - t0);
    }
    // Grow sparse KV + IndexPool in elastic VRAM increments (geometric step up to 128K for fast 16K -> 1M growth); fall back cleanly to pinned host memory if VRAM runs out
    void kv_grow_to(int need) {
        if (kv_is_host || need <= kv_alloc_pos) return;
        const int base_step = getenv("HY4_KV_STEP_SLOTS") ? std::max(4096, atoi(getenv("HY4_KV_STEP_SLOTS"))) : 16384;
        const int kv_step = std::min(131072, std::max(base_step, (kv_alloc_pos / 2 / base_step) * base_step));
        const int target = std::min(max_ctx, ((std::max(need + 16, kv_alloc_pos + kv_step) + base_step - 1) / base_step) * base_step);
        if (target <= kv_alloc_pos) return;
        if (kv_dev_limit > 0 && target > kv_dev_limit) { kv_spill_to_host(); return; }
        const double t0 = now_s();
        HCK(hipDeviceSynchronize());
        const size_t os = (size_t)slots_sparse, ns = (size_t)((target + 8 + 15) / 16) * 16;
        const size_t row_b = kv_q8 ? (size_t)MLA_ROW_Q8_BYTES : ((size_t)576 * 2);
        const size_t delta_per_layer = (ns - os) * row_b + (size_t)(target - kv_alloc_pos) * 256 * 2 + (size_t)(target / 4 - kv_alloc_pos / 4) * 128 * 2;
        const size_t peak_one = ns * row_b + (size_t)(target + 8) * 256 * 2 + (size_t)(target / 4 + 8) * 128 * 2;
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        const size_t floor_b = (size_t)(wddm_vram_floor_gb(tot) * 1e9);
        const size_t need_vram = delta_per_layer * 12 + peak_one + std::max<size_t>((128ull << 20), floor_b);
        if (fr < need_vram) {
            vcache_release_vram(need_vram);
            gpu_mem_avail(fr, tot);
        }
        if (fr < need_vram) {
            kv_spill_to_host();
            return;
        }
        for (int il = 0; il < c.n_layers; ++il) {
            if (c.is_swa[il]) continue;
            __half* nk = nullptr;
            __half* niv = nullptr;
            __half* npl = nullptr;
            if (hipMalloc((void**)&nk, ns * row_b) != hipSuccess ||
                hipMalloc((void**)&niv, (size_t)(target + 8) * 256 * 2) != hipSuccess ||
                hipMalloc((void**)&npl, (size_t)(target / 4 + 8) * 128 * 2) != hipSuccess) {
                if (nk) hipFree(nk);
                if (niv) hipFree(niv);
                if (npl) hipFree(npl);
                (void)hipGetLastError();
                kv_spill_to_host();
                return;
            }
            HCK(hipMemset(nk, 0, ns * row_b));
            HCK(hipMemcpy(nk, kcache[il], os * row_b, hipMemcpyDeviceToDevice));
            HCK(hipFree(kcache[il]));
            kcache[il] = nk;
            HCK(hipMemset(niv, 0, (size_t)(target + 8) * 256 * 2));
            HCK(hipMemcpy(niv, ivg[il], (size_t)(kv_alloc_pos + 8) * 256 * 2, hipMemcpyDeviceToDevice));
            HCK(hipFree(ivg[il]));
            ivg[il] = niv;
            HCK(hipMemset(npl, 0, (size_t)(target / 4 + 8) * 128 * 2));
            HCK(hipMemcpy(npl, pooled[il], (size_t)(kv_alloc_pos / 4 + 8) * 128 * 2, hipMemcpyDeviceToDevice));
            HCK(hipFree(pooled[il]));
            pooled[il] = npl;
        }
        const int old_p = kv_alloc_pos;
        kv_alloc_pos = target;
        slots_sparse = (int)ns;
        ++kv_gen;
#if HY4_HAS_GRAPHS
        cg_clear();
#endif
        fprintf(stderr, "[runner] sparse KV + IndexPool grew in VRAM: %d -> %d positions (%.2f GB total, %.1f ms)\n",
                old_p, target, (12.0 * (ns * row_b + (target + 8) * 512.0 + (target / 4 + 8) * 256.0)) / 1e9, (now_s() - t0) * 1000.0);
    }
    // ---- Dual-tier --kv-resident <cells> helpers (hot VRAM prefix <-> authoritative pinned host RAM) ----
    size_t sparse_kv_row_bytes() const { return kv_q8 ? (size_t)MLA_ROW_Q8_BYTES : ((size_t)576 * 2); }

    void kv_select_tier(int max_needed_pos) {
        if (!kv_resident_on) return;
        const bool want_res = (max_needed_pos <= kv_resident_cells);
        if (want_res == kv_using_res) return;
        HCK(hipStreamSynchronize(st));
        kv_using_res = want_res;
        slots_sparse = want_res ? kv_res_slots : kv_full_slots;
        for (int il = 0; il < c.n_layers; ++il) {
            if (c.is_swa[il]) continue;
            kcache[il] = want_res ? kcache_res[il] : d_kcache_full[il];
            ivg[il] = want_res ? ivg_res[il] : d_ivg_full[il];
            pooled[il] = want_res ? pooled_res[il] : d_pooled_full[il];
        }
        ++kv_gen;
#if HY4_HAS_GRAPHS
        cg_clear();
#endif
    }

    void kv_mirror_kcache_(int il, int p0, const int* p0d, int T) {
        const size_t rb = sparse_kv_row_bytes();
        if (kv_using_res) {
            // Mirror newly written VRAM rows [p0, p0 + T) -> authoritative pinned host RAM
            if (p0d || T <= 8) {
                hipLaunchKernelGGL(k_kv_mirror_rows, dim3(T), dim3(256), 0, st,
                                   (uint32_t*)d_kcache_full[il], (const uint32_t*)kcache_res[il],
                                   p0, p0d, (int)(rb >> 2), 0);
            } else {
                const size_t off = (size_t)p0 * rb;
                HCK(hipMemcpyAsync((uint8_t*)h_kcache_full[il] + off, (const uint8_t*)kcache_res[il] + off,
                                   (size_t)T * rb, hipMemcpyDeviceToHost, st));
            }
        } else if (p0d) {
            hipLaunchKernelGGL(k_kv_mirror_rows, dim3(T), dim3(256), 0, st,
                               (uint32_t*)kcache_res[il], (const uint32_t*)d_kcache_full[il],
                               p0, p0d, (int)(rb >> 2), kv_resident_cells);
        } else if (p0 < kv_resident_cells) {
            // Chunk straddles or lies inside [0, kv_resident_cells) while writing to host: keep VRAM hot window fresh!
            const int cnt = std::min(T, kv_resident_cells - p0);
            if (cnt > 0) {
                const size_t off = (size_t)p0 * rb;
                HCK(hipMemcpyAsync((uint8_t*)kcache_res[il] + off, (const uint8_t*)h_kcache_full[il] + off,
                                   (size_t)cnt * rb, hipMemcpyHostToDevice, st));
            }
        }
    }

    void kv_mirror_ivg_(int il, int p0, const int* p0d, int T) {
        constexpr size_t IVG_RB = 256 * 2;
        if (kv_using_res) {
            if (p0d || T <= 8) {
                hipLaunchKernelGGL(k_kv_mirror_rows, dim3(T), dim3(128), 0, st,
                                   (uint32_t*)d_ivg_full[il], (const uint32_t*)ivg_res[il],
                                   p0, p0d, (int)(IVG_RB >> 2), 0);
            } else {
                const size_t off = (size_t)p0 * IVG_RB;
                HCK(hipMemcpyAsync((uint8_t*)h_ivg_full[il] + off, (const uint8_t*)ivg_res[il] + off,
                                   (size_t)T * IVG_RB, hipMemcpyDeviceToHost, st));
            }
        } else if (p0d) {
            hipLaunchKernelGGL(k_kv_mirror_rows, dim3(T), dim3(128), 0, st,
                               (uint32_t*)ivg_res[il], (const uint32_t*)d_ivg_full[il],
                               p0, p0d, (int)(IVG_RB >> 2), kv_resident_cells);
        } else if (p0 < kv_resident_cells) {
            const int cnt = std::min(T, kv_resident_cells - p0);
            if (cnt > 0) {
                const size_t off = (size_t)p0 * IVG_RB;
                HCK(hipMemcpyAsync((uint8_t*)ivg_res[il] + off, (const uint8_t*)h_ivg_full[il] + off,
                                   (size_t)cnt * IVG_RB, hipMemcpyHostToDevice, st));
            }
        }
    }

    void kv_mirror_pooled_(int il, int g_lo, int ngrp, const int* p0d, int T_pool) {
        constexpr size_t POOL_RB = 128 * 2;
        if (ngrp <= 0) return;
        if (kv_using_res) {
            if (p0d || ngrp <= 8) {
                hipLaunchKernelGGL(k_kv_mirror_pooled, dim3(ngrp), dim3(64), 0, st,
                                   (uint32_t*)d_pooled_full[il], (const uint32_t*)pooled_res[il],
                                   g_lo, p0d, T_pool, 0);
            } else {
                const size_t off = (size_t)g_lo * POOL_RB;
                HCK(hipMemcpyAsync((uint8_t*)h_pooled_full[il] + off, (const uint8_t*)pooled_res[il] + off,
                                   (size_t)ngrp * POOL_RB, hipMemcpyDeviceToHost, st));
            }
        } else if (p0d) {
            hipLaunchKernelGGL(k_kv_mirror_pooled, dim3(ngrp), dim3(64), 0, st,
                               (uint32_t*)pooled_res[il], (const uint32_t*)d_pooled_full[il],
                               g_lo, p0d, T_pool, kv_resident_cells / 4);
        } else {
            const int max_res_grp = kv_resident_cells / 4;
            if (g_lo < max_res_grp) {
                const int cnt = std::min(ngrp, max_res_grp - g_lo);
                if (cnt > 0) {
                    const size_t off = (size_t)g_lo * POOL_RB;
                    HCK(hipMemcpyAsync((uint8_t*)pooled_res[il] + off, (const uint8_t*)h_pooled_full[il] + off,
                                       (size_t)cnt * POOL_RB, hipMemcpyHostToDevice, st));
                }
            }
        }
    }

    // ConvCache (L2) sparse KV/IndexPool bridge: works identically for full VRAM, L3 elastic, host-KV, and --kv-resident!
    const void* sparse_kv_src_ptr(int il) const {
        return kv_resident_on ? h_kcache_full[il] : (const void*)kcache[il];
    }
    const void* sparse_ivg_src_ptr(int il) const {
        return kv_resident_on ? h_ivg_full[il] : (const void*)ivg[il];
    }
    const void* sparse_pooled_src_ptr(int il) const {
        return kv_resident_on ? h_pooled_full[il] : (const void*)pooled[il];
    }
    void sparse_kv_read_host(int il, void* dst, size_t bytes) const {
        if (kv_resident_on) std::memcpy(dst, h_kcache_full[il], bytes);
        else HCK(hipMemcpy(dst, kcache[il], bytes, hipMemcpyDefault));
    }
    void sparse_ivg_read_host(int il, void* dst, size_t bytes) const {
        if (kv_resident_on) std::memcpy(dst, h_ivg_full[il], bytes);
        else HCK(hipMemcpy(dst, ivg[il], bytes, hipMemcpyDefault));
    }
    void sparse_pooled_read_host(int il, void* dst, size_t bytes) const {
        if (kv_resident_on) std::memcpy(dst, h_pooled_full[il], bytes);
        else HCK(hipMemcpy(dst, pooled[il], bytes, hipMemcpyDefault));
    }
    void sparse_kv_write_from_host(int il, const void* src, int n_tok) {
        const size_t rb = sparse_kv_row_bytes();
        const size_t bytes = (size_t)n_tok * rb;
        if (kv_resident_on) {
            std::memcpy(h_kcache_full[il], src, bytes);
            const int rc = std::min(n_tok, kv_resident_cells);
            if (rc > 0) HCK(hipMemcpy(kcache_res[il], src, (size_t)rc * rb, hipMemcpyHostToDevice));
        } else {
            HCK(hipMemcpy(kcache[il], src, bytes, hipMemcpyDefault));
        }
    }
    void sparse_ivg_write_from_host(int il, const void* src, int n_tok) {
        const size_t bytes = (size_t)n_tok * 256 * 2;
        if (kv_resident_on) {
            std::memcpy(h_ivg_full[il], src, bytes);
            const int rc = std::min(n_tok, kv_resident_cells);
            if (rc > 0) HCK(hipMemcpy(ivg_res[il], src, (size_t)rc * 256 * 2, hipMemcpyHostToDevice));
        } else {
            HCK(hipMemcpy(ivg[il], src, bytes, hipMemcpyDefault));
        }
    }
    void sparse_pooled_write_from_host(int il, const void* src, int n_grp) {
        const size_t bytes = (size_t)n_grp * 128 * 2;
        if (kv_resident_on) {
            std::memcpy(h_pooled_full[il], src, bytes);
            const int rg = std::min(n_grp, kv_resident_cells / 4 + 1);
            if (rg > 0) HCK(hipMemcpy(pooled_res[il], src, (size_t)rg * 128 * 2, hipMemcpyHostToDevice));
        } else {
            HCK(hipMemcpy(pooled[il], src, bytes, hipMemcpyDefault));
        }
    }
    // Sync hot VRAM resident prefix [0, min(n_tok, kv_resident_cells)) from authoritative host buffer after SSD restore.
    void sparse_res_sync_from_host(int il, int n_tok) {
        if (!kv_resident_on || n_tok <= 0) return;
        const size_t rb = sparse_kv_row_bytes();
        const int rc = std::min(n_tok, kv_resident_cells);
        const int rg = std::min(n_tok / 4 + 1, kv_resident_cells / 4 + 1);
        if (rc > 0) {
            HCK(hipMemcpy(kcache_res[il], h_kcache_full[il], (size_t)rc * rb, hipMemcpyHostToDevice));
            HCK(hipMemcpy(ivg_res[il], h_ivg_full[il], (size_t)rc * 256 * 2, hipMemcpyHostToDevice));
        }
        if (rg > 0) {
            HCK(hipMemcpy(pooled_res[il], h_pooled_full[il], (size_t)rg * 128 * 2, hipMemcpyHostToDevice));
        }
    }

    // make room for positions < need; false when need exceeds the context
    bool kv_ensure(int need) {
        if (need > max_ctx + 8) return false;
        if (kv_resident_on) {
            kv_select_tier(need);
            return need <= slots_sparse;
        }
        if (!kv_is_host && need > kv_alloc_pos) kv_grow_to(need);
        return need <= slots_sparse;
    }
    // Commit accepted tree path `path[0..n_accepted]` (path[0] == 0, length cnt = n_accepted + 1, topological order path[k] >= k):
    // compacts KV rows + IndexPool ivg when a side branch was accepted, builds completed IndexPool groups for [p0, p0+cnt),
    // and aligns the DFly2 captured key-list row for the next draft step.
    void commit_tree_path(int p0, const int* path, int n_accepted) {
        const int cnt = n_accepted + 1;
        bool need_compact = false;
        TreePos src;
        src.n = cnt;
        idx::IdxTree isrc;
        isrc.n = cnt;
        for (int k = 0; k < cnt; ++k) {
            src.depth[k] = (uint8_t)path[k];
            isrc.depth[k] = (uint8_t)path[k];
            if (path[k] != k) need_compact = true;
        }
        if (need_compact) {
            for (int il = 0; il < c.n_layers; ++il) {
                const bool swa = c.is_swa[il];
                mla_compact_kv(st, kcache[il], swa ? ring : slots_sparse, p0, swa ? ring : 0, src, kv_q8);
                if (!swa && index_on) hipLaunchKernelGGL(idx::k_idx_compact_ivg, dim3(1), dim3(256), 0, st, ivg[il], p0, isrc);
                if (!swa && kv_resident_on) {
                    kv_mirror_kcache_(il, p0, nullptr, cnt);
                    if (index_on) kv_mirror_ivg_(il, p0, nullptr, cnt);
                }
            }
        }
        if (index_on) {
            const int g_lo = p0 / 4, g_hi = (p0 + cnt) / 4 - 1;
            if (g_hi >= g_lo) {
                for (int il = 0; il < c.n_layers; ++il) {
                    if (c.is_swa[il]) continue;
                    const std::string p = L(il) + ".self_attn.compressed_indexer";
                    hipLaunchKernelGGL(idx::k_idx_pool, dim3(g_hi - g_lo + 1), dim3(128), 0, st, ivg[il], (const float*)tw(p + ".intra_group_ape"), (const float*)tw(p + ".key_norm.weight"),
                                       pooled[il], g_lo, (float)theta(il), c.rms_eps, (const int*)nullptr, 0);
                    if (kv_resident_on) kv_mirror_pooled_(il, g_lo, g_hi - g_lo + 1, nullptr, cnt);
                }
            }
        }
        if (dfly_cap) {
            const int last_node = path[n_accepted];
            if (last_node != n_accepted) {
                for (int d = 0; d < 5; ++d) {
                    if (!cap_list[d]) continue;
                    HCK(hipMemcpyAsync(dkeys[d] + (size_t)n_accepted * index_topk, dkeys[d] + (size_t)last_node * index_topk, (size_t)index_topk * 4, hipMemcpyDeviceToDevice, st));
                    HCK(hipMemcpyAsync(dnkc[d] + n_accepted, dnkc[d] + last_node, 4, hipMemcpyDeviceToDevice, st));
                }
            }
            cap_p0 = p0;
            cap_rows = cnt;
        }
    }
#if HY4_HAS_GRAPHS
    bool cg_cap_oom = false;
    template <class Fn>
    hipGraphExec_t cg_capture_one(Fn&& fn) {
        if (cg_cap_oom) return nullptr;
        hipGraph_t gr = nullptr;
        hipGraphExec_t ex = nullptr;
        hipError_t ce = hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal);
        if (ce != hipSuccess) {
            (void)hipGetLastError();
            cg_cap_oom = true;
            return nullptr;
        }
        fn();
        ce = hipStreamEndCapture(st, &gr);
        if (ce != hipSuccess || !gr) {
            (void)hipGetLastError();
            if (gr) (void)hipGraphDestroy(gr);
            cg_cap_oom = true;
            return nullptr;
        }
        ce = hipGraphInstantiate(&ex, gr, nullptr, nullptr, 0);
        (void)hipGraphDestroy(gr);
        if (ce != hipSuccess) {
            (void)hipGetLastError();
            if (ex) (void)hipGraphExecDestroy(ex);
            cg_cap_oom = true;
            return nullptr;
        }
        return ex;
    }
    void cg_emit_layer_pre_hyb(int il, int p0, int T, const TreeSpec* tree = nullptr) {
        const size_t nz = (size_t)T * 1536;
        if (il > 1) {
            const std::string pm_prev = L(il - 1) + ".mlp";
            for (const auto& pr : peer_runs)
                if (pr.has_layer[il - 2]) hipLaunchKernelGGL(k_add_inplace, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, (const float*)pr.d_zpeer0, nz);
            hipLaunchKernelGGL(k_add_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, (const float*)d_zcpu, z_h, nz);
            lin(pm_prev + ".routed_expert_up_proj.weight", z_h, F2, T);
            hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F2, (const float*)F3_dec, (const float*)tw(pm_prev + ".combine_output_norm.weight"), x, post, c.rms_eps);
        }
        int mo = -1;
        for (int j = 0; j < 4; ++j) if (emeta.layers[j] == il) mo = j;
        if (mo >= 0 && engram_ready) engram_layer(mo, il, T);
        attention_layer(il, p0, T, tree);
        const std::string pm = L(il) + ".mlp";
        const float* hfn = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_fn");
        const float* hsc = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_scale");
        const float* hbs = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_base");
        hc_pre(x, hfn, hsc, hbs, (const float*)tw(L(il) + ".post_attention_layernorm.weight"), 8, T, cur_h, cur_f);
#if !HY4_CUDA
        const bool xq_cur_ready = g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur != nullptr;
        if (xq_cur_ready) hipv2::sdot4::quantize_q8_1(st, cur_h, d_xq_cur, HID, T);
#endif
        const float* rw = (const float*)tw(pm + ".gate.weight");
        if (T <= 1) hipLaunchKernelGGL((k_f32_gemv_t<1>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 2) hipLaunchKernelGGL((k_f32_gemv_t<2>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 4) hipLaunchKernelGGL((k_f32_gemv_t<4>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 6) hipLaunchKernelGGL((k_f32_gemv_t<6>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else hipLaunchKernelGGL((k_f32_gemv_t<8>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        const float* rb = (const float*)tw(pm + ".gate.e_score_correction_bias");
        const uint4* ex_res = (const uint4*)(d_experts + (size_t)(il - 1) * 512);
        if (tune & TN_TOPK) hipLaunchKernelGGL(k_router_topk_w32, dim3(T), dim3(32), 0, st, F1, rb, moe_idx, moe_w, 16, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr, route_prior, ex_res);
        else hipLaunchKernelGGL(k_router_topk, dim3(T), dim3(256), 0, st, F1, rb, moe_idx, moe_w, 512, 16, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr, route_prior, ex_res);
#if !HY4_CUDA
        if (xq_cur_ready) lin_xq(pm + ".routed_expert_down_proj.weight", d_xq_cur, cur_h, z_f, T);
        else
#endif
        lin(pm + ".routed_expert_down_proj.weight", cur_h, z_f, T);
        if (!peer_runs.empty()) hipLaunchKernelGGL(k_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, z_f, z_h, nz);
        if (d_hyb_pack && h_hyb_pack) {
            const size_t npack = (size_t)T * 1568;
            hipLaunchKernelGGL(k_hyb_pack, dim3((npack + 255) / 256), dim3(256), 0, st, z_f, moe_idx, moe_w, d_hyb_pack, T);
            HCK(hipMemcpyAsync(h_hyb_pack, d_hyb_pack, npack * 4, hipMemcpyDeviceToHost, st));
        } else {
            HCK(hipMemcpyAsync(h_z, z_f, nz * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_idx, moe_idx, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
            HCK(hipMemcpyAsync(h_w, moe_w, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
        }
    }
    void cg_emit_layer_gpuexp_hyb(int il, int T) {
        const size_t nz = (size_t)T * 1536;
        const std::string pm = L(il) + ".mlp";
        void* mws = T <= 8 ? moe_ws_dec : moe_ws;
        if (peer_runs.empty()) hipLaunchKernelGGL(k_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, z_f, z_h, nz);
        moe_experts(st, g.d_sec4, d_experts + (size_t)(il - 1) * 512, z_h, moe_idx, moe_w, zout_f, T, mws);
#if !HY4_CUDA
        if (g.is_gguf && T == 1 && sdot4_dense_on() && linmulti_m1_on() && d_xq_cur && (il - 1) < (int)lm_gguf_sh.size() && lm_gguf_sh[il - 1].n_jobs > 0) {
            hipv2::sdot4::launch_linmulti_sdot4(st, lm_gguf_sh[il - 1], d_xq_cur, 1);
        } else
#endif
        if (lm_ok_m(T) && (il - 1) < (int)lm_sh.size() && lm_sh[il - 1].d_jobs) {
            linear_h_multi(st, lm_sh[il - 1], cur_h, T);
        } else {
#if !HY4_CUDA
            if (g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur) {
                lin_xq(pm + ".shared_experts.gate_proj.weight", d_xq_cur, cur_h, F1, T);
                lin_xq(pm + ".shared_experts.up_proj.weight", d_xq_cur, cur_h, F3_dec, T);
            } else
#endif
            {
                lin(pm + ".shared_experts.gate_proj.weight", cur_h, F1, T);
                lin(pm + ".shared_experts.up_proj.weight", cur_h, F3_dec, T);
            }
        }
        hipLaunchKernelGGL(k_swiglu_h, dim3((nz + 255) / 256), dim3(256), 0, st, F1, F3_dec, H1, nz);
        lin(pm + ".shared_experts.down_proj.weight", H1, F3_dec, T);
    }
    void cg_emit_layer_tail_mgpu(int il, int T) {
        const size_t nz = (size_t)T * 1536;
#ifdef STRATA_HY4_DISTRIBUTED
        if (remote_experts) reduce_remote_experts(il, T);
#endif
        const std::string pm = L(il) + ".mlp";
        for (const auto& pr : peer_runs)
            if (pr.has_layer[il - 1]) hipLaunchKernelGGL(k_add_inplace, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, (const float*)pr.d_zpeer0, nz);
        hipLaunchKernelGGL(k_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, z_h, nz);
        lin(pm + ".routed_expert_up_proj.weight", z_h, F2, T);
        hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F2, (const float*)F3_dec, (const float*)tw(pm + ".combine_output_norm.weight"), x, post, c.rms_eps);
    }
    void cg_emit_layer_pre_mgpu(int il, int p0, int T, const TreeSpec* tree = nullptr) {
        const size_t nz = (size_t)T * 1536;
        if (il > 1) cg_emit_layer_tail_mgpu(il - 1, T);
        int mo = -1;
        for (int j = 0; j < 4; ++j) if (emeta.layers[j] == il) mo = j;
        if (mo >= 0 && engram_ready) engram_layer(mo, il, T);
        attention_layer(il, p0, T, tree);
        const std::string pm = L(il) + ".mlp";
        const float* hfn = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_fn");
        const float* hsc = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_scale");
        const float* hbs = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_base");
        hc_pre(x, hfn, hsc, hbs, (const float*)tw(L(il) + ".post_attention_layernorm.weight"), 8, T, cur_h, cur_f);
#if !HY4_CUDA
        const bool xq_cur_ready = g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur != nullptr;
        if (xq_cur_ready) hipv2::sdot4::quantize_q8_1(st, cur_h, d_xq_cur, HID, T);
#endif
        const float* rw = (const float*)tw(pm + ".gate.weight");
        if (T <= 1) hipLaunchKernelGGL((k_f32_gemv_t<1>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 2) hipLaunchKernelGGL((k_f32_gemv_t<2>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 4) hipLaunchKernelGGL((k_f32_gemv_t<4>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 6) hipLaunchKernelGGL((k_f32_gemv_t<6>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else hipLaunchKernelGGL((k_f32_gemv_t<8>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        const float* rb = (const float*)tw(pm + ".gate.e_score_correction_bias");
        const uint4* ex_res = (const uint4*)(d_experts + (size_t)(il - 1) * 512);
        if (tune & TN_TOPK) hipLaunchKernelGGL(k_router_topk_w32, dim3(T), dim3(32), 0, st, F1, rb, moe_idx, moe_w, 16, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr, route_prior, ex_res);
        else hipLaunchKernelGGL(k_router_topk, dim3(T), dim3(256), 0, st, F1, rb, moe_idx, moe_w, 512, 16, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr, route_prior, ex_res);
#if !HY4_CUDA
        if (xq_cur_ready) lin_xq(pm + ".routed_expert_down_proj.weight", d_xq_cur, cur_h, z_f, T);
        else
#endif
        lin(pm + ".routed_expert_down_proj.weight", cur_h, z_f, T);
        hipLaunchKernelGGL(k_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, z_f, z_h, nz);
    }
    void cg_emit_layer_gpuexp_mgpu(int il, int T) {
        const size_t nz = (size_t)T * 1536;
        const std::string pm = L(il) + ".mlp";
        void* mws = T <= 8 ? moe_ws_dec : moe_ws;
        float* reduced = zout_f;
#ifdef STRATA_HY4_DISTRIBUTED
        if (remote_experts) reduced = nullptr;
#endif
        moe_experts(st, g.d_sec4, d_experts + (size_t)(il - 1) * 512, z_h, moe_idx, moe_w, reduced, T, mws);
#if !HY4_CUDA
        if (g.is_gguf && T == 1 && sdot4_dense_on() && linmulti_m1_on() && d_xq_cur && (il - 1) < (int)lm_gguf_sh.size() && lm_gguf_sh[il - 1].n_jobs > 0) {
            hipv2::sdot4::launch_linmulti_sdot4(st, lm_gguf_sh[il - 1], d_xq_cur, 1);
        } else
#endif
        if (lm_ok_m(T) && (il - 1) < (int)lm_sh.size() && lm_sh[il - 1].d_jobs) {
            linear_h_multi(st, lm_sh[il - 1], cur_h, T);
        } else {
#if !HY4_CUDA
            if (g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur) {
                lin_xq(pm + ".shared_experts.gate_proj.weight", d_xq_cur, cur_h, F1, T);
                lin_xq(pm + ".shared_experts.up_proj.weight", d_xq_cur, cur_h, F3_dec, T);
            } else
#endif
            {
                lin(pm + ".shared_experts.gate_proj.weight", cur_h, F1, T);
                lin(pm + ".shared_experts.up_proj.weight", cur_h, F3_dec, T);
            }
        }
        hipLaunchKernelGGL(k_swiglu_h, dim3((nz + 255) / 256), dim3(256), 0, st, F1, F3_dec, H1, nz);
        lin(pm + ".shared_experts.down_proj.weight", H1, F3_dec, T);
    }
    void cg_launch(hipGraphExec_t ex, hipStream_t s) {
#if !HY4_CUDA
        hipv2::hip_v2_stats().hip_graph_replays.fetch_add(1, std::memory_order_relaxed);
#endif
        HCK(hipGraphLaunch(ex, s));
    }
#if !HY4_CUDA
    void cg_emit_layer_doorbell_hyb(int il, int p0, int T, const TreeSpec* tree = nullptr) {
        const int ml = il - 1;
        const size_t nz = (size_t)T * 1536;
        int mo = -1;
        for (int j = 0; j < 4; ++j) if (emeta.layers[j] == il) mo = j;
        if (mo >= 0 && engram_ready) engram_layer(mo, il, T);
        attention_layer(il, p0, T, tree);

        const std::string pm = L(il) + ".mlp";
        const float* hfn = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_fn");
        const float* hsc = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_scale");
        const float* hbs = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_base");
        hc_pre(x, hfn, hsc, hbs, (const float*)tw(L(il) + ".post_attention_layernorm.weight"), 8, T, cur_h, cur_f);

        const bool xq_cur_ready = g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur != nullptr;
        if (xq_cur_ready) hipv2::sdot4::quantize_q8_1(st, cur_h, d_xq_cur, HID, T);

        const float* rw = (const float*)tw(pm + ".gate.weight");
        if (T <= 1) hipLaunchKernelGGL((k_f32_gemv_t<1>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 2) hipLaunchKernelGGL((k_f32_gemv_t<2>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 4) hipLaunchKernelGGL((k_f32_gemv_t<4>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else if (T <= 6) hipLaunchKernelGGL((k_f32_gemv_t<6>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);
        else hipLaunchKernelGGL((k_f32_gemv_t<8>), dim3(512), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, T);

        const float* rb = (const float*)tw(pm + ".gate.e_score_correction_bias");
        const ExpertDev* base_ex = d_experts + (size_t)ml * 512;
        const uint4* ex_res = (const uint4*)base_ex;
        if (tune & TN_TOPK) hipLaunchKernelGGL(k_router_topk_w32, dim3(T), dim3(32), 0, st, F1, rb, moe_idx, moe_w, 16, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr, route_prior, ex_res);
        else hipLaunchKernelGGL(k_router_topk, dim3(T), dim3(256), 0, st, F1, rb, moe_idx, moe_w, 512, 16, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr, route_prior, ex_res);

        if (xq_cur_ready) lin_xq(pm + ".routed_expert_down_proj.weight", d_xq_cur, cur_h, z_f, T);
        else lin(pm + ".routed_expert_down_proj.weight", cur_h, z_f, T);

        hipLaunchKernelGGL(k_hyb_doorbell_plan_and_ring, dim3(1), dim3(256), 0, st,
                           ml, T, tail_skip, base_ex, d_hyb_tier_ge2 + (size_t)ml * 512,
                           moe_idx, moe_w, z_f, d_hyb_bell, d_hyb_bell_state);

        void* mws = T <= 8 ? moe_ws_dec : moe_ws;
        hipLaunchKernelGGL(k_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, z_f, z_h, nz);
        moe_experts(st, g.d_sec4, base_ex, z_h, moe_idx, moe_w, zout_f, T, mws);

        if (g.is_gguf && T == 1 && sdot4_dense_on() && linmulti_m1_on() && d_xq_cur && ml < (int)lm_gguf_sh.size() && lm_gguf_sh[ml].n_jobs > 0) {
            hipv2::sdot4::launch_linmulti_sdot4(st, lm_gguf_sh[ml], d_xq_cur, 1);
        } else if (lm_ok_m(T) && ml < (int)lm_sh.size() && lm_sh[ml].d_jobs) {
            linear_h_multi(st, lm_sh[ml], cur_h, T);
        } else if (g.is_gguf && T >= 1 && T <= 8 && sdot4_dense_on() && d_xq_cur) {
            lin_xq(pm + ".shared_experts.gate_proj.weight", d_xq_cur, cur_h, F1, T);
            lin_xq(pm + ".shared_experts.up_proj.weight", d_xq_cur, cur_h, F3_dec, T);
        } else {
            lin(pm + ".shared_experts.gate_proj.weight", cur_h, F1, T);
            lin(pm + ".shared_experts.up_proj.weight", cur_h, F3_dec, T);
        }
        hipLaunchKernelGGL(k_swiglu_h, dim3((nz + 255) / 256), dim3(256), 0, st, F1, F3_dec, H1, nz);
        lin(pm + ".shared_experts.down_proj.weight", H1, F3_dec, T);

        hipLaunchKernelGGL(k_hyb_doorbell_wait_add_f2h, dim3(1), dim3(256), 0, st,
                           ml, T, zout_f, z_h, d_hyb_pcie_zout, d_hyb_bell, d_hyb_bell_state);
        lin(pm + ".routed_expert_up_proj.weight", z_h, F2, T);
        hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F2, (const float*)F3_dec,
                           (const float*)tw(pm + ".combine_output_norm.weight"), x, post, c.rms_eps);
    }

    // Service in-graph CPU miss doorbells until segment `want_seg` completes; returns false if WDDM spin guard tripped.
    bool hyb_doorbell_service_segment(uint32_t want_seg) {
        (void)hipStreamQuery(st);  // Immediate non-blocking WDDM command-buffer flush
        const double t_seg0 = now_s();
        auto last_flush = std::chrono::steady_clock::now();
        uint32_t spins = 0;
        for (;;) {
            const uint32_t req = h_hyb_bell->req_seq;
            if (req != hyb_db_served_seq) {
                std::atomic_thread_fence(std::memory_order_acquire);
                const int ml = (int)h_hyb_bell->cur_ml;
                const int Tm = (int)h_hyb_bell->cur_T;
                if (ml >= 0 && ml < 41 && Tm >= 1 && Tm <= 8) {
                    const size_t nz = (size_t)Tm * 1536;
                    const size_t np = (size_t)Tm * 16;
                    std::memcpy(hyb_db_zin_wb.data(), (const void*)h_hyb_bell->z_in, nz * sizeof(float));
                    uint8_t use_local[128];
                    int32_t idx_local[128];
                    float w_local[128];
                    std::memcpy(use_local, (const void*)h_hyb_bell->use_mask, np);
                    std::memcpy(idx_local, (const void*)h_hyb_bell->layer_idx[ml], np * sizeof(int32_t));
                    std::memcpy(w_local, (const void*)h_hyb_bell->layer_w[ml], np * sizeof(float));

                    int n_gpu = 0;
                    const double eff_share = (dec_pcie_share >= 0.0) ? dec_pcie_share
                                           : ((hyb_db_pcie_share > 0.01 || (req & 63u) == 0u) ? std::max(0.03, hyb_db_pcie_share) : 0.0);
                    const bool pcie_can = Tm >= 2 && eff_share > 0.01 && !vcache_frozen && pf_stream && st2 != nullptr &&
                                          d_hyb_pcie_ws != nullptr && d_scratch[0] != nullptr && h_pf_dyn_table[0] != nullptr &&
                                          d_pf_dyn_table[0] != nullptr && !pf_pinned_regs.empty();
                    struct DbCand { int e, cnt, preg; const uint8_t* body; uint32_t bytes; };
                    DbCand cands[128];
                    int gpu_pick[128];
                    auto al4k = [](size_t v) { return (v + 4095u) & ~size_t(4095u); };
                    if (pcie_can) {
                        int ecnt[512] = {}, nc = 0;
                        for (size_t i = 0; i < np; ++i) if (use_local[i] && idx_local[i] >= 0 && idx_local[i] < 512) ++ecnt[idx_local[i]];
                        for (int e = 0; e < 512; ++e) {
                            if (ecnt[e] <= 0 || !cpu.resident(ml, e)) continue;
                            CpuExpertView vw = cpu.view(ml, e);
                            const int preg = vw.body ? pf_pin_region(vw.body, al4k(vw.body_bytes)) : -1;
                            if (preg >= 0 && nc < 128) cands[nc++] = {e, ecnt[e], preg, vw.body, vw.body_bytes};
                        }
                        if (nc >= 4) {
                            std::sort(cands, cands + nc, [](const DbCand& a, const DbCand& b) {
                                return a.cnt != b.cnt ? (a.cnt > b.cnt) : (a.body < b.body);
                            });
                            const int n_goal = std::min(nc, std::max(1, (int)std::lround(eff_share * (double)nc)));
                            size_t b_acc = 0;
                            uint8_t gpu_mask[512] = {};
                            for (int i = 0; i < nc && n_gpu < n_goal; ++i) {
                                const size_t sz = al4k(cands[i].bytes);
                                if (b_acc + sz > pf_cap) continue;
                                gpu_mask[cands[i].e] = 1;
                                gpu_pick[n_gpu++] = i;
                                b_acc += sz;
                            }
                            if (n_gpu > 0) {
                                for (size_t i = 0; i < np; ++i)
                                    if (use_local[i] && idx_local[i] >= 0 && idx_local[i] < 512 && gpu_mask[idx_local[i]]) use_local[i] = 0;
                            }
                        }
                    }
                    int n_cpu_pairs = 0;
                    for (size_t i = 0; i < np; ++i) n_cpu_pairs += use_local[i];
                    if (n_cpu_pairs > 0) cpu.submit(ml, Tm, hyb_db_zin_wb.data(), idx_local, w_local, use_local, hyb_db_zcpu_wb.data());
                    else std::memset(hyb_db_zcpu_wb.data(), 0, nz * sizeof(float));

                    if (n_gpu > 0) {
                        std::sort(gpu_pick, gpu_pick + n_gpu, [&](int a, int b) { return cands[a].body < cands[b].body; });
                        ExpertDev* ht = h_pf_dyn_table[0];
                        for (int e = 0; e < 512; ++e) ht[e] = {0, 0, 0, 0, 1, 0};
                        const uint8_t* run_src = nullptr;
                        size_t off = 0, run_off = 0, run_len = 0;
                        int run_reg = -1;
                        for (int i = 0; i < n_gpu; ++i) {
                            const DbCand& mc = cands[gpu_pick[i]];
                            const ExpertRef& er = g.experts[(size_t)ml * 512 + mc.e];
                            const size_t sz = al4k(mc.bytes);
                            ht[mc.e] = {(uint64_t)(uintptr_t)(d_scratch[0] + off) - (uint64_t)(uintptr_t)g.d_sec4, er.dn_off, er.gu_code, er.dn_code, 0, er.up_code};
                            if (run_src && run_reg == mc.preg && run_src + run_len == mc.body) run_len += sz;
                            else {
                                if (run_src) HCK(hipMemcpyAsync(d_scratch[0] + run_off, run_src, run_len, hipMemcpyHostToDevice, st2));
                                run_src = mc.body; run_off = off; run_len = sz; run_reg = mc.preg;
                            }
                            off += sz;
                        }
                        if (run_src) HCK(hipMemcpyAsync(d_scratch[0] + run_off, run_src, run_len, hipMemcpyHostToDevice, st2));
                        HCK(hipMemcpyAsync(d_pf_dyn_table[0], ht, 512 * sizeof(ExpertDev), hipMemcpyHostToDevice, st2));
                        hipLaunchKernelGGL(k_f2h, dim3((nz + 255) / 256), dim3(256), 0, st2, (const float*)d_hyb_bell->z_in, d_hyb_pcie_zh, nz);
                        moe_experts(st2, g.d_sec4, d_pf_dyn_table[0], d_hyb_pcie_zh, (const int32_t*)d_hyb_bell->layer_idx[ml],
                                    (const float*)d_hyb_bell->layer_w[ml], d_hyb_pcie_zout, Tm, d_hyb_pcie_ws);
                        hipLaunchKernelGGL(k_hyb_doorbell_pcie_done, dim3(1), dim3(32), 0, st2, d_hyb_bell, req);
                        (void)hipStreamQuery(st2);
                        dec_pcie_gpu_experts += (uint64_t)n_gpu;
                        dec_pcie_bytes += (uint64_t)off;
                    }

                    if (n_cpu_pairs > 0) cpu.wait();
                    if (n_gpu > 0 && dec_pcie_share < 0.0) {
                        const bool pcie_done_now = ((int32_t)(h_hyb_bell->pcie_done_seq - req) >= 0);
                        hyb_db_pcie_share = pcie_done_now ? std::min(0.60, hyb_db_pcie_share + 0.01)
                                                          : std::max(0.0, hyb_db_pcie_share - 0.02);
                    }
                    std::memcpy((void*)h_hyb_bell->z_cpu, hyb_db_zcpu_wb.data(), nz * sizeof(float));
                    h_hyb_bell->has_pcie = (n_gpu > 0) ? 1u : 0u;

                    // Record unique CPU misses and warm 9800X3D L3 V-Cache for layer ml+1 during next layer's attention
                    int pn = 0;
                    uint8_t seen[512] = {};
                    for (size_t i = 0; i < np && pn < 64; ++i) {
                        if (!use_local[i]) continue;
                        const int e = idx_local[i];
                        if (e >= 0 && e < 512 && !seen[e]) {
                            seen[e] = 1;
                            prev_cpu_miss[ml][pn++] = e;
                        }
                    }
                    prev_cpu_miss_n[ml] = pn;
                    dec_pcie_cpu_experts += (uint64_t)pn;
                    if (ml + 1 < 41 && prev_cpu_miss_n[ml + 1] > 0) {
                        cpu.prefetch_experts(ml + 1, prev_cpu_miss[ml + 1], prev_cpu_miss_n[ml + 1]);
                    }
                    hipv2::hip_v2_stats().hyb_doorbell_rings.fetch_add(1, std::memory_order_relaxed);
                }
                hyb_db_served_seq = req;
                std::atomic_thread_fence(std::memory_order_release);
                h_hyb_bell->ack_seq = req;
                spins = 0;
                continue;
            }
            if ((int32_t)(h_hyb_bell->seg_done_seq - want_seg) >= 0) {
                std::atomic_thread_fence(std::memory_order_acquire);
                if (h_hyb_bell->req_seq != hyb_db_served_seq) continue;
                break;
            }
            if (h_hyb_bell->stall_flag != 0u) {
                const uint32_t sf = h_hyb_bell->stall_flag;
                (void)hipStreamSynchronize(st);
                if (st2) (void)hipStreamSynchronize(st2);
                h_hyb_bell->stall_flag = 0u;
                hyb_doorbell_disabled = true;
                fprintf(stderr, "[hybrid] HIP doorbell WDDM spin guard tripped at MoE layer %u; falling back cleanly to segmented hybrid graphs\n", sf);
                return false;
            }
            HY4_HOST_SPIN_PAUSE();
            if ((++spins & 1023u) == 0u) {
                const auto now = std::chrono::steady_clock::now();
                if (now - last_flush > std::chrono::milliseconds(2)) {
                    last_flush = now;
                    const hipError_t q = hipStreamQuery(st);
                    if (q == hipSuccess && (int32_t)(h_hyb_bell->seg_done_seq - want_seg) < 0 && h_hyb_bell->req_seq == hyb_db_served_seq) {
                        hyb_doorbell_disabled = true;
                        fprintf(stderr, "[hybrid] HIP doorbell stream idle before seg_done; falling back cleanly to segmented hybrid graphs\n");
                        return false;
                    }
                }
            }
        }
        t_cpu_wait += now_s() - t_seg0;
        return true;
    }
#endif
    void emit_embed_hc(int T) {
        const TInfo& te = ti("model.embed_tokens.weight");
        if (is_gguf_fmt(te.fmt)) gq::embed_hc_gguf(st, te.fmt, tw("model.embed_tokens.weight"), d_ids, x, T);
        else hipLaunchKernelGGL(k_embed_hc, dim3(T), dim3(256), 0, st, (const uint8_t*)tw("model.embed_tokens.weight"), d_ids, x, T);
    }

    bool forward_chunk_graph(const int32_t* tok_all, int p0, int T, std::string& err, const TreeSpec* tree = nullptr) {
        cg_last_captured = false;
        const bool is_tree = tree != nullptr && tree->M > 0;
        const int end_pos = is_tree ? (p0 + tree->max_depth() + 1) : (p0 + T);
        const bool use_list = index_on && (end_pos > index_topk);
        int G = end_pos / 4;
        if (G < 1) G = 1;
        const int score_grid = use_list ? ((((G + 63) / 64) + 15) & ~15) : 0;
        MlaAttnArgs ma_sp;
        ma_sp.M = T; ma_sp.NH = c.heads_sparse; ma_sp.p0 = p0;
        ma_sp.mode = use_list ? MLA_LIST : MLA_CAUSAL;
        ma_sp.kmax = use_list ? index_topk : 0;
        ma_sp.cache_slots = slots_sparse;
        ma_sp.kv_q8 = kv_q8;
        const int s_causal = use_list ? 0 : mla_choose_splits_dispatch(ma_sp);
        MlaAttnArgs ma_swa;
        ma_swa.M = T; ma_swa.NH = c.heads_swa; ma_swa.p0 = p0;
        ma_swa.mode = MLA_WINDOW; ma_swa.window = c.window; ma_swa.ring = ring; ma_swa.cache_slots = ring;
        ma_swa.kv_q8 = kv_q8;
        const int s_swa = mla_choose_splits_dispatch(ma_swa);
        const size_t need_ws = std::max({mla_workspace_bytes_dispatch(ma_swa), mla_workspace_bytes_dispatch(ma_sp),
                                         mla_workspace_bytes(T, c.heads_sparse, std::max(index_topk, p0 + T))});
        ensure_mla_ws(need_ws);
        if (!hcpart) hcpart = dalloc<float>((size_t)Tc * 24 * 9);
#if HY4_CUDA && HY4_MMA
        if (skd::lin_int8_mma()) skd::int8_act_buf().ensure((size_t)T * 16384, skd::lin_int8_mma() >= 2);
#endif
        CgKey key{};
        key.T = T;
        key.is_tree = is_tree ? 1 : 0;
        key.use_list = use_list ? 1 : 0;
        key.s_causal = s_causal;
        key.s_swa = s_swa;
        key.score_grid = score_grid;
        key.dfly_cap = dfly_cap ? 1 : 0;
        const bool split_experts = has_expert_peers();
        key.route_now = (!g.is_gguf && (tune & TN_ROUTE) && T == 1 && !hyb && !split_experts) ? 1 : 0;
        const int moe_dec_lim = g.is_gguf
            ? std::min(std::min(skd::moe_dec_max_m(), gq::arch_tuning(gq::hip_device_arch(g.primary_gpu)).moe_dec_max_m), HY4_MOE_DEC_MAXM)
            : std::min(skd::moe_dec_max_m(), HY4_MOE_DEC_MAXM);
        key.nof = (T <= std::min(8, moe_dec_lim) && (tune & TN_NOF2H) && !hyb && !split_experts) ? 1 : 0;
        key.kv_is_host = (kv_is_host || (kv_resident_on && !kv_using_res)) ? 1 : 0;
        key.kv_q8 = kv_q8 ? 1 : 0;
        key.slots_sparse = slots_sparse;
        key.engram_ready = engram_ready ? 1 : 0;
        key.hyb = hyb ? 1 : 0;
        key.n_peers = (int)peer_runs.size();
        key.lin_gemv_max = skd::lin_gemv_max_m();
        key.moe_dec_max = skd::moe_dec_max_m();
#if HY4_CUDA && HY4_MMA
        key.int8_mma = skd::lin_int8_mma();
        key.dp4a = skd::lin_dp4a();
#elif HY4_MMA
        key.int8_mma = skd::int8_wmma_mode();
#endif
        key.mla_ws_gen = mla_ws_gen;
#if !HY4_CUDA
        const bool use_doorbell_hyb = hyb_doorbell_active(T) && !split_experts;
        key.doorbell_hyb = use_doorbell_hyb ? 1 : 0;
        key.tail_skip = tail_skip;
#else
        const bool use_doorbell_hyb = false;
        key.doorbell_hyb = 0;
        key.tail_skip = tail_skip;
#endif
        CgEntry* ent = nullptr;
        for (auto& e : cg_cache) if (e.key == key) { ent = &e; break; }
        if (!ent) {
            cg_last_captured = true;
            if (cg_cache.size() >= (use_doorbell_hyb ? 12u : 32u)) {
                cg_cache.front().destroy();
                cg_cache.erase(cg_cache.begin());
            }
            cg_cache.emplace_back();
            ent = &cg_cache.back();
            ent->key = key;
            capturing = true;
            cg_cap_oom = false;
            cap_score_grid = score_grid;
            auto cg_capture_peer = [&](PeerRun& pr, int il) -> hipGraphExec_t {
#if HY4_CUDA || HY4_HIP_PEERS
                if (cg_cap_oom) return nullptr;
                HCK(hipSetDevice(pr.dev));
                hipGraph_t gr = nullptr;
                hipGraphExec_t ex = nullptr;
                hipError_t ce = hipStreamBeginCapture(pr.st, hipStreamCaptureModeThreadLocal);
                if (ce != hipSuccess) { (void)hipGetLastError(); cg_cap_oom = true; return nullptr; }
                moe_experts(pr.st, g.peers[pr.peer_idx].d_sec4, pr.d_experts + (size_t)(il - 1) * 512, pr.z_h, pr.idx, pr.w, pr.zout, T, pr.moe_ws);
                ce = hipStreamEndCapture(pr.st, &gr);
                if (ce != hipSuccess || !gr) { (void)hipGetLastError(); if (gr) (void)hipGraphDestroy(gr); cg_cap_oom = true; return nullptr; }
                ce = hipGraphInstantiate(&ex, gr, nullptr, nullptr, 0);
                (void)hipGraphDestroy(gr);
                if (ce != hipSuccess) { (void)hipGetLastError(); if (ex) (void)hipGraphExecDestroy(ex); cg_cap_oom = true; return nullptr; }
                return ex;
#else
                (void)pr; (void)il; return nullptr;
#endif
            };
            if (!hyb && !split_experts) {
                if (!engram_ready) {
                    ent->g_l0 = cg_capture_one([&] {
                        emit_embed_hc(T);
                        for (int il = 0; il < c.n_layers; ++il) {
                            attention_layer(il, p0, T, tree);
                            mlp_layer(il, T);
                        }
                    });
                } else {
                    const int l_mid = emeta.layers[1];
                    ent->g_l0 = cg_capture_one([&] {
                        emit_embed_hc(T);
                        attention_layer(0, p0, T, tree);
                        mlp_layer(0, T);
                    });
                    ent->g_l1_10 = cg_capture_one([&] {
                        for (int il = 1; il < l_mid; ++il) {
                            int mo = -1;
                            for (int j = 0; j < 4; ++j) if (emeta.layers[j] == il) mo = j;
                            if (mo >= 0) engram_layer(mo, il, T);
                            attention_layer(il, p0, T, tree);
                            mlp_layer(il, T);
                        }
                    });
                    ent->g_l11_41 = cg_capture_one([&] {
                        for (int il = l_mid; il < c.n_layers; ++il) {
                            int mo = -1;
                            for (int j = 0; j < 4; ++j) if (emeta.layers[j] == il) mo = j;
                            if (mo >= 0) engram_layer(mo, il, T);
                            attention_layer(il, p0, T, tree);
                            mlp_layer(il, T);
                        }
                    });
                }
            } else if (!hyb && split_experts) {
                // Multi-GPU / distributed segmented graphs: GPU 0 segments + per-peer moe_experts graphs (zero host sync!)
                ent->g_l0 = cg_capture_one([&] {
                    emit_embed_hc(T);
                    attention_layer(0, p0, T, tree);
                    mlp_layer(0, T);
                });
                ent->g_peers.resize(peer_runs.size());
                for (auto& arr : ent->g_peers) arr.fill(nullptr);
                for (int il = 1; il < c.n_layers; ++il) {
                    ent->g_pre[il - 1] = cg_capture_one([&] { cg_emit_layer_pre_mgpu(il, p0, T, tree); });
                    ent->g_gpuexp[il - 1] = cg_capture_one([&] { cg_emit_layer_gpuexp_mgpu(il, T); });
                    for (size_t p = 0; p < peer_runs.size(); ++p) {
                        ent->g_peers[p][il - 1] = cg_capture_peer(peer_runs[p], il);
                    }
                    if (!peer_runs.empty()) HCK(hipSetDevice(g.primary_gpu));
                }
                ent->g_tail_last = cg_capture_one([&] { cg_emit_layer_tail_mgpu(c.n_layers - 1, T); });
#if !HY4_CUDA
            } else if (use_doorbell_hyb) {
                // Zero-doorbell monolithic 42-layer HIP hybrid graphs (1 graph without Engram, 3 segments with Engram, 0 hipEventSynchronize!)
                if (!engram_ready) {
                    ent->g_l0 = cg_capture_one([&] {
                        emit_embed_hc(T);
                        attention_layer(0, p0, T, tree);
                        mlp_layer(0, T);
                        for (int il = 1; il < c.n_layers; ++il) {
                            cg_emit_layer_doorbell_hyb(il, p0, T, tree);
                        }
                        hipLaunchKernelGGL(k_hyb_doorbell_seg_done, dim3(1), dim3(32), 0, st, d_hyb_bell, d_hyb_bell_state);
                    });
                } else {
                    const int l_mid = emeta.layers[1];
                    ent->g_l0 = cg_capture_one([&] {
                        emit_embed_hc(T);
                        attention_layer(0, p0, T, tree);
                        mlp_layer(0, T);
                    });
                    ent->g_l1_10 = cg_capture_one([&] {
                        for (int il = 1; il < l_mid; ++il) {
                            cg_emit_layer_doorbell_hyb(il, p0, T, tree);
                        }
                        hipLaunchKernelGGL(k_hyb_doorbell_seg_done, dim3(1), dim3(32), 0, st, d_hyb_bell, d_hyb_bell_state);
                    });
                    ent->g_l11_41 = cg_capture_one([&] {
                        for (int il = l_mid; il < c.n_layers; ++il) {
                            cg_emit_layer_doorbell_hyb(il, p0, T, tree);
                        }
                        hipLaunchKernelGGL(k_hyb_doorbell_seg_done, dim3(1), dim3(32), 0, st, d_hyb_bell, d_hyb_bell_state);
                    });
                }
#endif
            } else {
                // Hybrid segmented graphs (works for both single-GPU hybrid AND multi-GPU hybrid!)
                ent->g_l0 = cg_capture_one([&] {
                    emit_embed_hc(T);
                    attention_layer(0, p0, T, tree);
                    mlp_layer(0, T);
                });
                ent->g_peers.resize(peer_runs.size());
                for (auto& arr : ent->g_peers) arr.fill(nullptr);
                for (int il = 1; il < c.n_layers; ++il) {
                    ent->g_pre[il - 1] = cg_capture_one([&] { cg_emit_layer_pre_hyb(il, p0, T, tree); });
                    ent->g_gpuexp[il - 1] = cg_capture_one([&] { cg_emit_layer_gpuexp_hyb(il, T); });
                    for (size_t p = 0; p < peer_runs.size(); ++p) {
                        ent->g_peers[p][il - 1] = cg_capture_peer(peer_runs[p], il);
                    }
                    if (!peer_runs.empty()) HCK(hipSetDevice(g.primary_gpu));
                }
                const size_t nz = (size_t)T * 1536;
                const std::string pm_last = L(c.n_layers - 1) + ".mlp";
                ent->g_tail_last = cg_capture_one([&] {
                    for (const auto& pr : peer_runs)
                        if (pr.has_layer[c.n_layers - 2]) hipLaunchKernelGGL(k_add_inplace, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, (const float*)pr.d_zpeer0, nz);
                    hipLaunchKernelGGL(k_add_f2h, dim3((nz + 255) / 256), dim3(256), 0, st, zout_f, (const float*)d_zcpu, z_h, nz);
                    lin(pm_last + ".routed_expert_up_proj.weight", z_h, F2, T);
                    hipLaunchKernelGGL(k_add_rms_post, dim3(T), dim3(256), 0, st, F2, (const float*)F3_dec, (const float*)tw(pm_last + ".combine_output_norm.weight"), x, post, c.rms_eps);
                });
            }
            capturing = false;
            if (cg_cap_oom) {
                fprintf(stderr, "[runner] GPU Graph capture ran low on VRAM (T=%d, peers=%zu); falling back cleanly to eager execution\n", T, peer_runs.size());
                cg_clear();
                cuda_graph_on = false;
                HCK(hipSetDevice(g.primary_gpu));
                return forward_chunk(tok_all, p0, T, err, tree);
            }
        }
        // Update per-step inputs via async H2D from pinned memory
        std::memcpy(h_ids, is_tree ? tree->tok : (tok_all + p0), (size_t)T * 4);
        h_step->p0 = p0;
        h_step->idx_G = G;
        h_step->is_tree = is_tree ? 1 : 0;
        if (is_tree) {
            h_step->mla_tp = tree->to_mla_pos();
            h_step->mla_tree.tree_nodes = tree->M;
            for (int i = 0; i < tree->M; ++i) {
                h_step->mla_tree.tree_depth[i] = tree->depth[i];
                for (int d = 0; d < 8; ++d) h_step->mla_tree.tree_anc[i][d] = tree->anc[i][d];
            }
            h_step->idx_tp = tree->to_idx_tree();
        } else {
            h_step->mla_tp.n = 0;
            h_step->mla_tree.tree_nodes = 0;
            h_step->idx_tp.n = 0;
        }
        HCK(hipMemcpyAsync(d_ids, h_ids, (size_t)T * 4, hipMemcpyHostToDevice, st));
        HCK(hipMemcpyAsync(d_step, h_step, sizeof(DevStepArgs), hipMemcpyHostToDevice, st));
        if (engram_ready) {
            const double t_pf0 = now_s();
            prefetch_engram(tok_all, p0, T, tree);
            t_eng_issue += now_s() - t_pf0;
        }
        if (!hyb && !split_experts) {
            cg_launch(ent->g_l0, st);
            if (engram_ready) {
                double tq = now_s();
                if (!engram_prep(tok_all, p0, T, err, tree)) return false;
                t_eng_prep += now_s() - tq; ++n_eng_dec;
                cg_launch(ent->g_l1_10, st);
                if (!engram_prep_rest(err)) return false;
                cg_launch(ent->g_l11_41, st);
            }
        } else if (!hyb && split_experts) {
            const size_t nz = (size_t)T * 1536;
            const int l_mid = engram_ready ? emeta.layers[1] : -1;
            cg_launch(ent->g_l0, st);
            for (int il = 1; il < c.n_layers; ++il) {
                if (engram_ready && il == 1) { double tq = now_s(); if (!engram_prep(tok_all, p0, T, err, tree)) return false; t_eng_prep += now_s() - tq; ++n_eng_dec; }
                if (engram_ready && il == l_mid && !engram_prep_rest(err)) return false;
                cg_launch(ent->g_pre[il - 1], st);
#ifdef STRATA_HY4_DISTRIBUTED
                if (remote_experts) {
                    remote_experts->submit(il, T, z_h, moe_idx, moe_w, st);
                    cg_launch(ent->g_gpuexp[il - 1], st);
                    remote_experts->wait();
                    continue;
                }
#endif
#if HY4_CUDA || HY4_HIP_PEERS
                for (size_t p = 0; p < peer_runs.size(); ++p) {
                    PeerRun& pr = peer_runs[p];
                    if (!pr.has_layer[il - 1]) continue;
                    if (!pr.can_p2p) {
                        HCK(hipMemcpyAsync(pr.h_z, z_h, nz * 2, hipMemcpyDeviceToHost, st));
                        HCK(hipMemcpyAsync(pr.h_idx, moe_idx, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
                        HCK(hipMemcpyAsync(pr.h_w, moe_w, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
                    }
                    HCK(hipEventRecord(pr.ev_in, st));
                    HCK(hipSetDevice(pr.dev));
                    HCK(hipStreamWaitEvent(pr.st, pr.ev_in, 0));
                    if (pr.can_p2p) {
                        HCK(hipMemcpyPeerAsync(pr.z_h, pr.dev, z_h, g.primary_gpu, nz * 2, pr.st));
                        HCK(hipMemcpyPeerAsync(pr.idx, pr.dev, moe_idx, g.primary_gpu, (size_t)T * 16 * 4, pr.st));
                        HCK(hipMemcpyPeerAsync(pr.w, pr.dev, moe_w, g.primary_gpu, (size_t)T * 16 * 4, pr.st));
                    } else {
                        HCK(hipMemcpyAsync(pr.z_h, pr.h_z, nz * 2, hipMemcpyHostToDevice, pr.st));
                        HCK(hipMemcpyAsync(pr.idx, pr.h_idx, (size_t)T * 16 * 4, hipMemcpyHostToDevice, pr.st));
                        HCK(hipMemcpyAsync(pr.w, pr.h_w, (size_t)T * 16 * 4, hipMemcpyHostToDevice, pr.st));
                    }
                    cg_launch(ent->g_peers[p][il - 1], pr.st);
                    if (pr.can_p2p) {
                        HCK(hipMemcpyPeerAsync(pr.d_zpeer0, g.primary_gpu, pr.zout, pr.dev, nz * 4, pr.st));
                    } else {
                        HCK(hipMemcpyAsync(pr.h_zout, pr.zout, nz * 4, hipMemcpyDeviceToHost, pr.st));
                    }
                    HCK(hipEventRecord(pr.ev_out, pr.st));
                    HCK(hipSetDevice(g.primary_gpu));
                }
#endif
                cg_launch(ent->g_gpuexp[il - 1], st);
#if HY4_CUDA || HY4_HIP_PEERS
                for (auto& pr : peer_runs) {
                    if (!pr.has_layer[il - 1]) continue;
                    HCK(hipStreamWaitEvent(st, pr.ev_out, 0));
                    if (!pr.can_p2p) HCK(hipMemcpyAsync(pr.d_zpeer0, pr.h_zout, nz * 4, hipMemcpyHostToDevice, st));
                }
#endif
            }
            cg_launch(ent->g_tail_last, st);
#if !HY4_CUDA
        } else if (use_doorbell_hyb) {
            if (!engram_ready) {
                cg_launch(ent->g_l0, st);
                if (!hyb_doorbell_service_segment(++hyb_db_want_seg)) {
                    return forward_chunk(tok_all, p0, T, err, tree);
                }
            } else {
                cg_launch(ent->g_l0, st);
                (void)hipStreamQuery(st);
                double tq = now_s();
                if (!engram_prep(tok_all, p0, T, err, tree)) return false;
                t_eng_prep += now_s() - tq; ++n_eng_dec;
                cg_launch(ent->g_l1_10, st);
                if (!hyb_doorbell_service_segment(++hyb_db_want_seg)) {
                    return forward_chunk(tok_all, p0, T, err, tree);
                }
                if (!engram_prep_rest(err)) return false;
                cg_launch(ent->g_l11_41, st);
                if (!hyb_doorbell_service_segment(++hyb_db_want_seg)) {
                    return forward_chunk(tok_all, p0, T, err, tree);
                }
            }
            hipv2::hip_v2_stats().hyb_doorbell_steps.fetch_add(1, std::memory_order_relaxed);
            if (total_vcache_nslots() > 0) {
                for (int ml = 0; ml < 41; ++ml) {
                    vcache_note_decode(ml, T,
                                       (const int32_t*)h_hyb_bell->layer_idx[ml],
                                       nullptr, nullptr,
                                       (const float*)h_hyb_bell->layer_w[ml]);
                }
            }
#endif
        } else {
            const size_t nz = (size_t)T * 1536;
            const int l_mid = engram_ready ? emeta.layers[1] : -1;
            const bool use_pack = (d_hyb_pack != nullptr && h_hyb_pack != nullptr);
            const float* hz_p = use_pack ? reinterpret_cast<const float*>(h_hyb_pack) : h_z;
            const int32_t* hidx_p = use_pack ? reinterpret_cast<const int32_t*>(h_hyb_pack + (size_t)T * 1536) : h_idx;
            const float* hw_p = use_pack ? reinterpret_cast<const float*>(h_hyb_pack + (size_t)T * 1552) : h_w;
            cg_launch(ent->g_l0, st);
            for (int il = 1; il < c.n_layers; ++il) {
                if (engram_ready && il == 1) { double tq = now_s(); if (!engram_prep(tok_all, p0, T, err, tree)) return false; t_eng_prep += now_s() - tq; ++n_eng_dec; }
                if (engram_ready && il == l_mid && !engram_prep_rest(err)) return false;
                cg_launch(ent->g_pre[il - 1], st);
                HCK(hipEventRecord(ev_hyb, st));
#if HY4_CUDA || HY4_HIP_PEERS
                for (size_t p = 0; p < peer_runs.size(); ++p) {
                    PeerRun& pr = peer_runs[p];
                    if (!pr.has_layer[il - 1]) continue;
                    if (!pr.can_p2p) {
                        HCK(hipMemcpyAsync(pr.h_z, z_h, nz * 2, hipMemcpyDeviceToHost, st));
                        HCK(hipMemcpyAsync(pr.h_idx, moe_idx, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
                        HCK(hipMemcpyAsync(pr.h_w, moe_w, (size_t)T * 16 * 4, hipMemcpyDeviceToHost, st));
                    }
                    HCK(hipEventRecord(pr.ev_in, st));
                    HCK(hipSetDevice(pr.dev));
                    HCK(hipStreamWaitEvent(pr.st, pr.ev_in, 0));
                    if (pr.can_p2p) {
                        HCK(hipMemcpyPeerAsync(pr.z_h, pr.dev, z_h, g.primary_gpu, nz * 2, pr.st));
                        HCK(hipMemcpyPeerAsync(pr.idx, pr.dev, moe_idx, g.primary_gpu, (size_t)T * 16 * 4, pr.st));
                        HCK(hipMemcpyPeerAsync(pr.w, pr.dev, moe_w, g.primary_gpu, (size_t)T * 16 * 4, pr.st));
                    } else {
                        HCK(hipMemcpyAsync(pr.z_h, pr.h_z, nz * 2, hipMemcpyHostToDevice, pr.st));
                        HCK(hipMemcpyAsync(pr.idx, pr.h_idx, (size_t)T * 16 * 4, hipMemcpyHostToDevice, pr.st));
                        HCK(hipMemcpyAsync(pr.w, pr.h_w, (size_t)T * 16 * 4, hipMemcpyHostToDevice, pr.st));
                    }
                    cg_launch(ent->g_peers[p][il - 1], pr.st);
                    if (pr.can_p2p) {
                        HCK(hipMemcpyPeerAsync(pr.d_zpeer0, g.primary_gpu, pr.zout, pr.dev, nz * 4, pr.st));
                    } else {
                        HCK(hipMemcpyAsync(pr.h_zout, pr.zout, nz * 4, hipMemcpyDeviceToHost, pr.st));
                    }
                    HCK(hipEventRecord(pr.ev_out, pr.st));
                    HCK(hipSetDevice(g.primary_gpu));
                }
#endif
                cg_launch(ent->g_gpuexp[il - 1], st);
                double t0 = now_s();
                HCK(hipEventSynchronize(ev_hyb));
                run_hybrid_miss_layer(il - 1, T, hz_p, hidx_p, hw_p);
                t_cpu_wait += now_s() - t0;
#if HY4_CUDA || HY4_HIP_PEERS
                for (auto& pr : peer_runs) {
                    if (!pr.has_layer[il - 1]) continue;
                    HCK(hipStreamWaitEvent(st, pr.ev_out, 0));
                    if (!pr.can_p2p) HCK(hipMemcpyAsync(pr.d_zpeer0, pr.h_zout, nz * 4, hipMemcpyHostToDevice, st));
                }
#endif
            }
            cg_launch(ent->g_tail_last, st);
        }
        // Update host-side capture metadata for DFly2
        last_use_list = use_list;
        if (dfly_cap) {
            const int nr = std::min(T, 16), r0 = T - nr;
            cap_p0 = p0 + r0;
            cap_rows = nr;
            for (int d = 0; d < 5; ++d) cap_list[d] = use_list;
        }
        return true;
    }
#endif
    bool forward_chunk(const int32_t* tok_all, int p0, int T, std::string& err, const TreeSpec* tree = nullptr) {
        cg_last_captured = false;
        const bool is_tree = tree != nullptr && tree->M > 0;
        if (kv_resident_on) {
            kv_select_tier(p0 + T);
        } else if (!kv_is_host && p0 + T + 16 > kv_alloc_pos) {
            kv_grow_to(p0 + T + 16);
        }
        if (T <= 8 && total_vcache_nslots() > 0) {
            vcache_decay_step(T);
            vcache_poll_commit();
        }
#if HY4_HAS_GRAPHS
        bool cg_remote_hyb = false;
#ifdef STRATA_HY4_DISTRIBUTED
        cg_remote_hyb = (remote_experts != nullptr && hyb);
#endif
        if (cuda_graph_on && !cg_remote_hyb && T <= 8 && !dump && !prof && !prof2 && !(!is_tree && vis && vis->needs_fix(p0, T)))
            return forward_chunk_graph(tok_all, p0, T, err, tree);
#endif
        HCK(hipMemcpyAsync(d_ids, is_tree ? tree->tok : (tok_all + p0), (size_t)T * 4, hipMemcpyHostToDevice, st));
        emit_embed_hc(T);
        if (!is_tree && vis) vis->embed(st, x, p0, T);  // HY4-VISION hook: image rows replace the embeddings of the image-pad tokens
        const bool defer_eng = engram_ready;
        const bool pf_pipe = pf_active(T) && !pf_use_gather(T);
        if (pf_pipe) pf_begin_chunk();
        if (defer_eng) {
            const uint64_t want_hash = engram_req_hash(tok_all, p0, T, tree);
            bool already = false;
            for (int s = 0; s < 2; ++s)
                if (ep[s].pending && ep[s].p0 == p0 && ep[s].T == T && ep[s].tok_hash == want_hash && (ep[s].tree.M == (tree ? tree->M : 0))) already = true;
            if (!already) {
                const double t_pf0 = now_s();
                prefetch_engram(tok_all, p0, T, tree);
                if (T <= 8) t_eng_issue += now_s() - t_pf0;
            }
        }
        for (int il = 0; il < c.n_layers; ++il) {
            if (defer_eng && il == emeta.layers[0]) { double tq = now_s(); if (!engram_prep(tok_all, p0, T, err, tree)) return false; if (T <= 8) { t_eng_prep += now_s() - tq; ++n_eng_dec; } }
            if (defer_eng && il == emeta.layers[1]) {
                double tq = now_s();
                if (!engram_prep_rest(err)) return false;
                if (T > 8) t_engram_cpu += now_s() - tq;
                if (pf_eng_tok && p0 + T < pf_eng_total) {
                    const int np0 = p0 + T, nT = std::min(Tc, pf_eng_total - np0);
                    prefetch_engram(pf_eng_tok, np0, nT);
                }
            }
            int mo = -1;
            for (int j = 0; j < 4; ++j)
                if (emeta.layers[j] == il) mo = j;
            double ta = 0;
            if (prof) { HCK(hipStreamSynchronize(st)); ta = now_s(); }
            if (mo >= 0 && engram_ready) {
                { PS _q(this, "engram_layer"); engram_layer(mo, il, T); }
                maybe_dump("x_L" + std::to_string(il) + "_engram", T, 4 * HID, x, 4);
            }
            if (prof) { HCK(hipStreamSynchronize(st)); double tb = now_s(); p_eng += tb - ta; ta = tb; }
            if (il >= 1 && pf_pipe && pf_ndma > 0) pf_prefetch_async(pf_layer_first_dma[il - 1] + pf_nbuf - 1);
            attention_layer(il, p0, T, tree);
            maybe_dump("x_L" + std::to_string(il) + "_attn", T, 4 * HID, x, 4);
            if (prof) { HCK(hipStreamSynchronize(st)); double tb = now_s(); (c.is_swa[il] ? p_attn_swa : p_attn_sp) += tb - ta; ta = tb; }
            mlp_layer(il, T);
            maybe_dump("x_L" + std::to_string(il) + "_mlp", T, 4 * HID, x, 4);
            if (prof) { HCK(hipStreamSynchronize(st)); double tb = now_s(); (il == 0 ? p_mlp0 : p_moe) += tb - ta; }
        }
        if (T >= 16 && total_vcache_nslots() > 0 && !vcache_frozen) vcache_rebalance_prefill();
        if (!is_tree && tok_all) engram_carry.sync_from_history(tok_all, p0 + T);
        return true;
    }

    // ---- Wave-2: 1-Pass 8K Layer-Major Superchunk + Async H2D Under Attention ----
    // On discrete hybrid AMD/CUDA cards (R9700 32G, 7900 XT 20G, 6700 XT 12G), streams each MoE layer's cold RAM/NVMe
    // experts ONCE across K ascending Tc-sized micro-batches (e.g. 2x4096 or 4x2048 -> 1x8192), cutting PCIe/NVMe H2D
    // traffic 2x-4x and hiding Layer L+1 H2D behind all K micro-batches of dense attention + shared experts!
    bool can_superchunk_lm(int T_rem) const {
        if (getenv("HY4_SUPERCHUNK_LM") && atoi(getenv("HY4_SUPERCHUNK_LM")) == 0) return false;
        if (!hyb || gpu_is_uma(g.primary_gpu) || !pf_stream || pf_ndma <= 0) return false;
        if (dump || vis || has_expert_peers()) return false;
        if (!pf_streams_cold && has_cold) return false;
        if (has_pf_cpu) return false;
        return T_rem > Tc;
    }
    int pick_superchunk_T(int T_rem) {
        if (!can_superchunk_lm(T_rem)) return std::min(Tc, T_rem);
        const int max_sc = getenv("HY4_SUPERCHUNK_MAX_T") ? std::max(Tc, atoi(getenv("HY4_SUPERCHUNK_MAX_T"))) : 8192;
        int want = std::min(T_rem, max_sc);
        if (want <= Tc) return want;
        if (want <= sc_cap) return want;
        size_t fr = 0, tot = 0;
        gpu_mem_avail(fr, tot);
        const size_t keep_margin = (tot <= ((size_t)14 << 30)) ? ((size_t)320 << 20) : ((size_t)512 << 20);
        // State per token: sc_x(49152) + sc_cur_h(6144) + sc_z_h(3072) + sc_zout_d(12288) + post/idx/w(144) = 70,800 B/tok
        constexpr size_t kBytesPerTok = 70800;
        if (fr <= keep_margin + (size_t)(Tc + 1) * kBytesPerTok) return std::min(Tc, T_rem);
        const int fit_tok = (int)((fr - keep_margin) / kBytesPerTok);
        // Round down to a multiple of Tc (or T_rem if T_rem fits cleanly!) so micro-batches stay maximal
        int chosen = (want <= fit_tok) ? want : ((fit_tok / Tc) * Tc);
        if (chosen <= Tc) return std::min(Tc, T_rem);
        return std::min(T_rem, chosen);
    }
    bool forward_superchunk_lm(const int32_t* tok_all, int p0, int T_super, int& last_T_out, std::string& err) {
        if (kv_resident_on) {
            kv_select_tier(p0 + T_super);
        } else if (!kv_is_host && p0 + T_super + 16 > kv_alloc_pos) {
            kv_grow_to(p0 + T_super + 16);
        }
        if (!sc_ensure(T_super)) {
            // OOM-safe fallback: process sequentially in Tc chunks
            int done = 0;
            while (done < T_super) {
                const int Tm = std::min(Tc, T_super - done);
                if (!forward_chunk(tok_all, p0 + done, Tm, err)) return false;
                last_T_out = Tm;
                done += Tm;
            }
            return true;
        }
        gq::hip_turbo_stats().superchunk_lm_hits.fetch_add(1, std::memory_order_relaxed);
        const int K = (T_super + Tc - 1) / Tc;
        std::vector<int> mb_off(K), mb_T(K);
        for (int mb = 0; mb < K; ++mb) {
            mb_off[mb] = mb * Tc;
            mb_T[mb] = std::min(Tc, T_super - mb_off[mb]);
        }
        last_T_out = mb_T[K - 1];

        // Async Engram prefetch for all 4 modules across [p0, p0 + T_super) overlapped with Layer 0..emeta.layers[mo]
        const size_t rb = engram_ready ? eio.row_bytes() : 0;
        std::vector<uint8_t> sc_eraw[4], sc_evalid[4];
        std::promise<void> sc_m0_prom;
        std::future<void> sc_m0_fut = sc_m0_prom.get_future();
        std::future<void> sc_eng_fut;
        bool sc_eng_ok[4] = {true, true, true, true};
        std::string sc_eng_err;
        if (engram_ready) {
            for (int mo = 0; mo < 4; ++mo) {
                sc_eraw[mo].resize((size_t)T_super * 16 * rb);
                sc_evalid[mo].resize((size_t)T_super * 16);
            }
            sc_eng_fut = std::async(std::launch::async, [&]() {
                std::vector<uint64_t> ids((size_t)T_super * 16);
                for (int mo = 0; mo < 4; ++mo) {
                    engram_hash(emeta, mo, tok_all, p0, p0 + T_super, ids.data(), sc_evalid[mo].data());
                    std::string e2;
                    if (!eio.fetch_raw(ids.data(), ids.size(), sc_eraw[mo].data(), e2)) {
                        sc_eng_ok[mo] = false;
                        if (sc_eng_err.empty()) sc_eng_err = e2;
                    }
                    if (mo == 0) sc_m0_prom.set_value();
                }
            });
        }
        bool eng_m0_done = false, eng_rest_done = false;
        auto wait_eng_cleanup = [&]() {
            if (sc_eng_fut.valid()) sc_eng_fut.wait();
        };

        // Layer 0 (dense MLP, ascending micro-batches)
        {
            double ta = 0;
            if (prof) { HCK(hipStreamSynchronize(st)); ta = now_s(); }
            const bool saved_dfly = dfly_cap;
            for (int mb = 0; mb < K; ++mb) {
                const int Tm = mb_T[mb], off = mb_off[mb];
                dfly_cap = saved_dfly && (mb == K - 1);
                HCK(hipMemcpyAsync(d_ids, tok_all + p0 + off, (size_t)Tm * 4, hipMemcpyHostToDevice, st));
                emit_embed_hc(Tm);
                attention_layer(0, p0 + off, Tm, nullptr);
                if (prof) { HCK(hipStreamSynchronize(st)); double tb = now_s(); (c.is_swa[0] ? p_attn_swa : p_attn_sp) += tb - ta; ta = tb; }
                mlp_layer(0, Tm);
                HCK(hipMemcpyAsync(sc_x + (size_t)off * 4 * HID, x, (size_t)Tm * 4 * HID * 4, hipMemcpyDeviceToDevice, st));
                if (prof) { HCK(hipStreamSynchronize(st)); double tb = now_s(); p_mlp0 += tb - ta; ta = tb; }
            }
            dfly_cap = saved_dfly;
        }

        // Layers 1..41: 1-Pass MoE streaming across all K micro-batches + async H2D under Attention!
        pf_begin_chunk();
        const size_t f_buf_b = (size_t)Tc * 16384 * sizeof(float);
        const bool track_vc = (total_vcache_nslots() > 1 && !vcache_frozen && !pf_layer_cnt.empty());
        for (int il = 1; il < c.n_layers; ++il) {
            const int ml = il - 1;
            const std::string pm = L(il) + ".mlp";
            int mo = -1;
            for (int j = 0; j < 4; ++j) if (emeta.layers[j] == il) mo = j;
            if (engram_ready && mo >= 0) {
                double tq = now_s();
                if (mo == 0 && !eng_m0_done) { sc_m0_fut.get(); eng_m0_done = true; }
                else if (mo > 0 && !eng_rest_done) { sc_eng_fut.get(); eng_rest_done = true; }
                t_engram_cpu += now_s() - tq;
                if (!sc_eng_ok[mo]) { wait_eng_cleanup(); err = sc_eng_err; return false; }
            }
            // Start Layer il cold-expert H2D (or async NVMe/DDR pack when bounce) BEFORE all K micro-batches of Attention!
            if (pf_ndma > 0) pf_prefetch_async(pf_layer_first_dma[ml] + pf_nbuf - 1);

            const float* hfn = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_fn");
            const float* hsc = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_scale");
            const float* hbs = (const float*)tw(L(il) + ".hc_mlp_layer.hc_pre.hc_base");
            const float* ln_w = (const float*)tw(L(il) + ".post_attention_layernorm.weight");
            const float* rw = (const float*)tw(pm + ".gate.weight");
            const float* rb_bias = (const float*)tw(pm + ".gate.e_score_correction_bias");
            const uint4* ex_res = (const uint4*)(d_experts + (size_t)ml * 512);
            const bool saved_dfly = dfly_cap;

            // Pass 1: ascending micro-batches (Engram -> Attention -> MLP pre-MoE)
            for (int mb = 0; mb < K; ++mb) {
                const int Tm = mb_T[mb], off = mb_off[mb];
                const size_t nz = (size_t)Tm * 1536;
                double ta = 0;
                if (prof) { HCK(hipStreamSynchronize(st)); ta = now_s(); }
                HCK(hipMemcpyAsync(x, sc_x + (size_t)off * 4 * HID, (size_t)Tm * 4 * HID * 4, hipMemcpyDeviceToDevice, st));
                if (mo >= 0 && engram_ready) {
                    HCK(hipMemcpyAsync(d_eraw[mo], sc_eraw[mo].data() + (size_t)off * 16 * rb, (size_t)Tm * 16 * rb, hipMemcpyHostToDevice, st));
                    HCK(hipMemcpyAsync(d_evalid[mo], sc_evalid[mo].data() + (size_t)off * 16, (size_t)Tm * 16, hipMemcpyHostToDevice, st));
                    { PS _q(this, "engram_layer"); engram_layer(mo, il, Tm); }
                }
                if (prof) { HCK(hipStreamSynchronize(st)); double tb = now_s(); p_eng += tb - ta; ta = tb; }
                dfly_cap = saved_dfly && (mb == K - 1);
                attention_layer(il, p0 + off, Tm, nullptr);
                if (prof) { HCK(hipStreamSynchronize(st)); double tb = now_s(); (c.is_swa[il] ? p_attn_swa : p_attn_sp) += tb - ta; ta = tb; }
                HCK(hipMemcpyAsync(sc_x + (size_t)off * 4 * HID, x, (size_t)Tm * 4 * HID * 4, hipMemcpyDeviceToDevice, st));
                { PS _q(this, "hc_mix"); hc_pre(x, hfn, hsc, hbs, ln_w, 8, Tm, cur_h, cur_f); }
                { PS _q(this, "router_gemv");
#if !HY4_CUDA
                  if (!dump && Tm >= 128 && hipv2::wmma128::f32_gemm_wmma2t(st, rw, (const float*)cur_f, F1, 512, HID, Tm)) {} else
#endif
                  hipLaunchKernelGGL(k_f32_gemm, dim3(8, (Tm + 63) / 64), dim3(256), 0, st, rw, (const float*)cur_f, F1, 512, HID, Tm); }
                { PS _q(this, "router_topk");
                  if (tune & TN_TOPK) hipLaunchKernelGGL(k_router_topk_w32, dim3(Tm), dim3(32), 0, st, F1, rb_bias, moe_idx, moe_w, 16, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr, route_prior, ex_res);
                  else hipLaunchKernelGGL(k_router_topk, dim3(Tm), dim3(256), 0, st, F1, rb_bias, moe_idx, moe_w, 512, 16, c.routed_scale, (const uint4*)nullptr, (uint4*)nullptr, route_prior, ex_res); }
#if !HY4_CUDA
                if (Tm >= 128)
                    lin_preq8_oneshot(pm + ".routed_expert_down_proj.weight", cur_h, z_f, Tm, F2, f_buf_b, (__half*)F2, f_buf_b);
                else
#endif
                lin(pm + ".routed_expert_down_proj.weight", cur_h, z_f, Tm, (__half*)F2, f_buf_b);
                { PS _q(this, "f2h"); launch_f2h(z_f, z_h, nz); }
                HCK(hipMemcpyAsync(sc_cur_h + (size_t)off * HID, cur_h, (size_t)Tm * HID * 2, hipMemcpyDeviceToDevice, st));
                HCK(hipMemcpyAsync(sc_z_h   + (size_t)off * 1536, z_h, nz * 2, hipMemcpyDeviceToDevice, st));
                HCK(hipMemcpyAsync(sc_post  + (size_t)off * 4, post, (size_t)Tm * 4 * 4, hipMemcpyDeviceToDevice, st));
                HCK(hipMemcpyAsync(sc_idx   + (size_t)off * 16, moe_idx, (size_t)Tm * 16 * 4, hipMemcpyDeviceToDevice, st));
                HCK(hipMemcpyAsync(sc_w     + (size_t)off * 16, moe_w, (size_t)Tm * 16 * 4, hipMemcpyDeviceToDevice, st));
                if (track_vc && mb == K - 1) {
                    // Track hot expert hits from the final micro-batch for post-prefill vcache promotion (0 extra sync during mb < K-1!)
                    HCK(hipMemcpyAsync(h_idx, moe_idx, (size_t)Tm * 16 * 4, hipMemcpyDeviceToHost, st));
                    HCK(hipEventRecord(ev_hyb, st));
                }
                if (prof) { HCK(hipStreamSynchronize(st)); double tb = now_s(); p_moe += tb - ta; }
            }
            dfly_cap = saved_dfly;

            // Pass 2: 1-Pass MoE streaming — each expert group DMA'd ONCE and evaluated across all K micro-batches!
            double tm0 = 0;
            if (prof) { HCK(hipStreamSynchronize(st)); tm0 = now_s(); }
            HCK(hipMemsetAsync(sc_zout_d, 0, (size_t)T_super * 1536 * sizeof(double), st));
            const std::vector<PfGroup>& gs = pf_groups[ml];
            bool sc_idx_counted = false;
            for (size_t gi = 0; gi < gs.size(); ++gi) {
                const PfGroup& G = gs[gi];
                const int k = G.dma_seq;
                const int b = (k >= 0) ? (k % pf_nbuf) : -1;
                if (k >= 0) {
                    pf_pump(k);
                    HCK(hipStreamWaitEvent(st, ev_pf_copy[b], 0));
                } else if (pf_ndma > 0) {
                    pf_prefetch_async(pf_layer_first_dma[ml] + pf_nbuf - 1);
                }
                for (int mb = 0; mb < K; ++mb) {
                    const int Tm = mb_T[mb], off = mb_off[mb];
                    const size_t nz = (size_t)Tm * 1536;
                    { PS _q(this, "moe_experts(sc)");
                      moe_experts(st, g.d_sec4, G.table,
                                  sc_z_h + (size_t)off * 1536,
                                  sc_idx + (size_t)off * 16,
                                  sc_w   + (size_t)off * 16,
                                  d_zcpu, Tm, moe_ws, nullptr, nullptr, nullptr, 0,
                                  (!dump && Tm >= 128) ? (void*)qa_h : nullptr, (size_t)Tc * 64 * 576 * sizeof(__half)); }
                    hipLaunchKernelGGL(k_add_f32_to_f64, dim3((nz + 255) / 256), dim3(256), 0, st,
                                       sc_zout_d + (size_t)off * 1536, (const float*)d_zcpu, nz);
                }
                if (k >= 0 && track_vc && peer_runs.empty() && !G.exp_offs.empty() && !G.has_disk) {
                    if (!sc_idx_counted) {
                        HCK(hipEventSynchronize(ev_hyb));
                        const int Tm = mb_T[K - 1];
                        for (size_t i = 0; i < (size_t)Tm * 16; ++i) {
                            const int e = h_idx[i];
                            if (e >= 0 && e < 512) ++pf_layer_cnt[(size_t)ml * 512 + (size_t)e];
                        }
                        pf_chunk_tokens = Tm;
                        vcache_fold_layer_pf(ml, Tm);
                        sc_idx_counted = true;
                    }
                    vcache_d2d_swap_group(ml, G, b);
                }
                if (k >= 0) {
                    HCK(hipEventRecord(ev_pf_done[b], st));
                    ev_pf_done_set[b] = true;
                    ++pf_next_comp;
                    pf_prefetch_async(k + pf_nbuf);  // overlaps Layer il+1 H2D / NVMe pack with Pass 3 + Layer il+1 Attention!
                }
            }
            if (track_vc && !sc_idx_counted) {
                HCK(hipEventSynchronize(ev_hyb));
                const int Tm = mb_T[K - 1];
                for (size_t i = 0; i < (size_t)Tm * 16; ++i) {
                    const int e = h_idx[i];
                    if (e >= 0 && e < 512) {
                        ++pf_layer_cnt[(size_t)ml * 512 + (size_t)e];
                        pf_chunk_tokens = Tm;
                    }
                }
            }

            // Pass 3: routed_up + shared_experts + combine_norm_post for all K micro-batches
            const float* cn_w = (const float*)tw(pm + ".combine_output_norm.weight");
            for (int mb = 0; mb < K; ++mb) {
                const int Tm = mb_T[mb], off = mb_off[mb];
                const size_t nz = (size_t)Tm * 1536;
                float* F3m = F1 + (size_t)Tm * 1536;
                const __half* ch_mb = sc_cur_h + (size_t)off * HID;
                const float* po_mb = sc_post + (size_t)off * 4;
                hipLaunchKernelGGL(k_f64_to_h, dim3((nz + 255) / 256), dim3(256), 0, st,
                                   sc_zout_d + (size_t)off * 1536, z_h, nz);
                const size_t sh_scr_b = (size_t)(Tc * 16384 - Tm * 5120) * sizeof(float);
#if !HY4_CUDA
                if (Tm >= 128) {
                    lin_preq8_oneshot(pm + ".routed_expert_up_proj.weight", z_h, F2, Tm, F1, f_buf_b, (__half*)F1, f_buf_b);
                    const std::string sh_g = pm + ".shared_experts.gate_proj.weight";
                    const std::string sh_u = pm + ".shared_experts.up_proj.weight";
                    uint8_t* sh_scr = reinterpret_cast<uint8_t*>(F1 + (size_t)Tm * 5120);
                    const auto pq_sh = prep_preq8(ch_mb, Tm, HID, sh_scr, sh_scr_b);
                    void* sh_ws = pq_sh.Xq ? (sh_scr + pq_sh.used_bytes) : nullptr;
                    const size_t sh_ws_b = pq_sh.Xq ? (sh_scr_b - pq_sh.used_bytes) : 0u;
                    lin_preq8(sh_g, pq_sh, sh_ws, sh_ws_b, ch_mb, F1, Tm, (__half*)(F1 + (size_t)Tm * 5120), sh_scr_b);
                    lin_preq8(sh_u, pq_sh, sh_ws, sh_ws_b, ch_mb, F3m, Tm, (__half*)(F1 + (size_t)Tm * 5120), sh_scr_b);
                    { PS _q(this, "swiglu"); launch_swiglu_h(F1, F3m, H1, nz); }
                    lin_preq8_oneshot(pm + ".shared_experts.down_proj.weight", H1, F3m, Tm, F1 + (size_t)Tm * 5120, sh_scr_b, (__half*)(F1 + (size_t)Tm * 5120), sh_scr_b);
                } else
#endif
                {
                    lin(pm + ".routed_expert_up_proj.weight", z_h, F2, Tm, (__half*)F1, f_buf_b);
                    lin(pm + ".shared_experts.gate_proj.weight", ch_mb, F1, Tm, (__half*)(F1 + (size_t)Tm * 5120), sh_scr_b);
                    lin(pm + ".shared_experts.up_proj.weight", ch_mb, F3m, Tm, (__half*)(F1 + (size_t)Tm * 5120), sh_scr_b);
                    { PS _q(this, "swiglu"); launch_swiglu_h(F1, F3m, H1, nz); }
                    lin(pm + ".shared_experts.down_proj.weight", H1, F3m, Tm, (__half*)(F1 + (size_t)Tm * 5120), sh_scr_b);
                }
                HCK(hipMemcpyAsync(x, sc_x + (size_t)off * 4 * HID, (size_t)Tm * 4 * HID * 4, hipMemcpyDeviceToDevice, st));
                { PS _q(this, "combine_norm_post"); hipLaunchKernelGGL(k_add_rms_post, dim3(Tm), dim3(256), 0, st, F2, (const float*)F3m, cn_w, x, po_mb, c.rms_eps); }
                HCK(hipMemcpyAsync(sc_x + (size_t)off * 4 * HID, x, (size_t)Tm * 4 * HID * 4, hipMemcpyDeviceToDevice, st));
            }
            if (prof) { HCK(hipStreamSynchronize(st)); p_moe += now_s() - tm0; }
        }
        wait_eng_cleanup();
        if (total_vcache_nslots() > 0 && !vcache_frozen) vcache_rebalance_prefill();
        if (tok_all) engram_carry.sync_from_history(tok_all, p0 + T_super);
        return true;
    }
    // Extract all-token logits from sc_x after forward_superchunk_lm (used when --all-logits / --save-logits is passed)
    void head_from_sc_x(int T_super, std::vector<float>& hl_out, int V) {
        hl_out.resize((size_t)T_super * V);
        int off = 0;
        while (off < T_super) {
            const int Tm = std::min(Tc, T_super - off);
            HCK(hipMemcpyAsync(x, sc_x + (size_t)off * 4 * HID, (size_t)Tm * 4 * HID * 4, hipMemcpyDeviceToDevice, st));
            head(Tm, 0);
            HCK(hipStreamSynchronize(st));
            HCK(hipMemcpy(hl_out.data() + (size_t)off * V, logits, (size_t)Tm * V * 4, hipMemcpyDeviceToHost));
            off += Tm;
        }
    }
    bool prof = false;
    double p_eng = 0, p_attn_swa = 0, p_attn_sp = 0, p_mlp0 = 0, p_moe = 0;
    void prof_report(const char* what) {
        if (!prof) return;
        fprintf(stderr, "[prof %s] engram %.3f s | attn swa(30) %.3f s sparse(12) %.3f s | mlp0 %.3f s | moe(41) %.3f s\n", what, p_eng, p_attn_swa, p_attn_sp, p_mlp0, p_moe);
        p_eng = p_attn_swa = p_attn_sp = p_mlp0 = p_moe = 0;
    }

    // logits of chunk positions [first, T) into d logits [(T-first)][V]; h_final dumped if dump
    int32_t argmax_logits(int V, const float* d_lg = nullptr) {
        const float* src = d_lg ? d_lg : logits;
        hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, st, src, V, d_argmax);
        if (h_argmax) {
            HCK(hipMemcpyAsync(h_argmax, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, st));
            HCK(hipStreamSynchronize(st));
            return *h_argmax;
        }
        HCK(hipStreamSynchronize(st));
        int32_t nx = 0;
        HCK(hipMemcpy(&nx, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost));
        return nx;
    }

    // A8: Exact GPU Top-K (K <= 64) penalty-aware logits filter -> copies 516 B/row D2H into h_topk_{ids,vals,nf}!
    bool fetch_logits_topk_gpu(int T, int K, const float* d_lg, int V, int n_pen, const int32_t* pen_ids, const int32_t* pen_cnt,
                               float rep, float freq, float pres, const int32_t* extra_ids = nullptr, const int32_t* extra_n = nullptr) {
        if (T < 1 || T > 8 || K < 1 || K > 64 || n_pen < 0 || n_pen > 256 || !d_topk_ids || !h_topk_ids) return false;
        const float* src = d_lg ? d_lg : logits;
        const int32_t* d_pids = nullptr;
        const int32_t* d_pcnt = nullptr;
        if (n_pen > 0 && pen_ids && pen_cnt) {
            std::memcpy(h_pen_ids, pen_ids, (size_t)n_pen * sizeof(int32_t));
            std::memcpy(h_pen_cnt, pen_cnt, (size_t)n_pen * sizeof(int32_t));
            HCK(hipMemcpyAsync(d_pen_ids, h_pen_ids, (size_t)n_pen * sizeof(int32_t), hipMemcpyHostToDevice, st));
            HCK(hipMemcpyAsync(d_pen_cnt, h_pen_cnt, (size_t)n_pen * sizeof(int32_t), hipMemcpyHostToDevice, st));
            d_pids = d_pen_ids;
            d_pcnt = d_pen_cnt;
        }
        const int32_t* d_eids = nullptr;
        const int32_t* d_en = nullptr;
        if (extra_ids && extra_n) {
            std::memcpy(h_extra_ids, extra_ids, (size_t)T * 8 * sizeof(int32_t));
            std::memcpy(h_extra_n, extra_n, (size_t)T * sizeof(int32_t));
            HCK(hipMemcpyAsync(d_extra_ids, h_extra_ids, (size_t)T * 8 * sizeof(int32_t), hipMemcpyHostToDevice, st));
            HCK(hipMemcpyAsync(d_extra_n, h_extra_n, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, st));
            d_eids = d_extra_ids;
            d_en = d_extra_n;
        }
        hipLaunchKernelGGL(k_sample_topk_rows, dim3(T), dim3(1024), 0, st,
                           src, V, K, n_pen, d_pids, d_pcnt, rep, freq, pres, d_eids, d_en,
                           d_topk_ids, d_topk_vals, d_topk_nf);
        HCK(hipMemcpyAsync(h_topk_ids, d_topk_ids, (size_t)T * 64 * sizeof(int32_t), hipMemcpyDeviceToHost, st));
        HCK(hipMemcpyAsync(h_topk_vals, d_topk_vals, (size_t)T * 64 * sizeof(float), hipMemcpyDeviceToHost, st));
        HCK(hipMemcpyAsync(h_topk_nf, d_topk_nf, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, st));
        HCK(hipStreamSynchronize(st));
#if !HY4_CUDA
        hipv2::hip_v2_stats().gpu_sample_topk.fetch_add((uint64_t)T, std::memory_order_relaxed);
#endif
        return true;
    }
    void head(int T, int first) {
        int n = T - first;
        ensure_logits(n);
        const float* hfn = (const float*)tw("model.hc_head.hc_head_fn");
        const float* hsc = (const float*)tw("model.hc_head.hc_head_scale");
        const float* hbs = (const float*)tw("model.hc_head.hc_head_base");
        const float* xs = x + (size_t)first * 4 * HID;
        { PS _q(this, "head_hc_mix"); hc_pre(xs, hfn, hsc, hbs, (const float*)tw("model.norm.weight"), 4, n, hfin, (float*)nullptr); }
        const TInfo& lm = ti("lm_head.weight");
#if !HY4_CUDA
        if (g.is_gguf && n >= 1 && n <= 8 && (lm.fmt == FMT_G_BF16 || lm.fmt == FMT_G_F16) && bf16_lds_gemv_on()) {
            if (hipv2::sdot4::linear_sdot4_gguf(st, lm.fmt, tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), nullptr, hfin, logits, n)) return;
        }
#endif
        linear_h(st, lm.fmt, tw("lm_head.weight"), (int)lm.rows(), (int)lm.cols(), hfin, logits, n);
    }
};

// Mandatory Rule-2 zero-env startup telemetry & kernel dispatch-hit proof (A7 + Wave-B HIP v2).
inline void emit_hy4_active_features(const Runner& r, int k_max) {
    const gq::HipArch arch = gq::hip_device_arch(r.g.primary_gpu);
    const gq::ArchTuning tun = gq::arch_tuning(arch);
    const int dec_lim = std::min(std::min(skd::moe_dec_max_m(), tun.moe_dec_max_m), HY4_MOE_DEC_MAXM);
#if !HY4_CUDA
    const int sdot4_moe = (r.g.is_gguf && skd::moe_gguf_sdot4_ok() && skd::hipv2_sdot4_moe_enabled()) ? 1 : 0;
    const int ksplit_on = (r.g.is_gguf && Runner::ksplit_gemv_on()) ? 1 : 0;
    const int bf16_lds_on = (r.g.is_gguf && Runner::bf16_lds_gemv_on()) ? 1 : 0;
    const int dev_chain_on = (k_max > 0 && (!getenv("HY4_HIP_V2_DEV_CHAIN") || atoi(getenv("HY4_HIP_V2_DEV_CHAIN")) != 0)) ? 1 : 0;
    const int mla_q8_v2_on = r.kv_q8 ? 1 : 0;
#else
    const int sdot4_moe = 0, ksplit_on = 0, bf16_lds_on = 0, dev_chain_on = 0, mla_q8_v2_on = 0;
#endif
    fprintf(stderr,
            "HY4_FLASH_ACTIVE_FEATURES backend=%s arch=%s uma=%d format=%s compact_wl=%d pf_moe_bm=%d "
            "wmma128=%d wmma_idx=%d mla_q8_v2=%d ksplit_gemv=%d bf16_lds_gemv=%d sdot4_moe=%d "
            "hip_graphs=%d suffix_sam=%d dfly_dev_chain=%d async_promo=%d engram_evpool=1 direct_io=1 "
            "uma_noncoherent=%d expert_mask=%d "
            "fast_quant_inline=%d iq_lds=%d iq_lds_bytes=%d moe_dec_max_m=%d split_dec=%d q8_kv_auto=%d "
            "q8_kv_tiled=%d kv_q8=%d k_max=%d trunk_q8=%d slot_guard=%d "
            "f32_pf_tiled=%d unabs_flash_mla=%d dense_f16_predeq=%d dense_preq8_wmma=%d moe_preq8_wmma=%d pf_vram_split=%d pf_partial_pin=%d superchunk_lm=%d pf_ssd_stream=%d "
            "pf_cpu_frac=%.2f linux_pin_chunks=%zu profile_ranked=%d gpu_sample_topk=1 dfly_prob_dev_chain=%d vc_reclaim_ready=%d hyb_doorbell=%d",
            HY4_CUDA ? "cuda" : "hip",
            gq::hip_arch_label(arch),
            gpu_is_uma(r.g.primary_gpu) ? 1 : 0,
            r.g.is_gguf ? "gguf" : "strata",
            r.g.is_gguf ? 1 : 0,
            tun.pf_moe_bm,
            (!HY4_CUDA && r.g.is_gguf) ? 1 : 0,
            (!HY4_CUDA) ? 1 : 0,
            mla_q8_v2_on,
            ksplit_on,
            bf16_lds_on,
            sdot4_moe,
            r.cuda_graph_on ? 1 : 0,
            dev_chain_on,
            dev_chain_on,
            (r.total_vcache_nslots() > 0) ? 1 : 0,
            r.g.uma_noncoherent_used ? 1 : 0,
            r.g.expert_mask.active() ? 1 : 0,
            r.g.is_gguf ? 1 : 0,
            r.g.is_gguf ? 1 : 0,
            r.g.is_gguf ? (int)sizeof(gq::IqLdsCompact2K) : 0,
            dec_lim,
            r.g.is_gguf ? 1 : 0,
            q8_kv_auto_selected() ? 1 : 0,
            1,
            r.kv_q8 ? 1 : 0,
            k_max,
            r.g.trunk_q8_active ? 1 : 0,
            r.g.gguf_slot_guard_active ? 1 : 0,
            r.g.is_gguf ? 1 : 0,
#if !HY4_CUDA
            hipv2::mla_unabs::unabs_flash_mla_env_enabled() ? 1 : 0,
            (r.g.is_gguf && hipv2::wmma128::arch_supports_dense_f16_predeq()) ? 1 : 0,
            (r.g.is_gguf && hipv2::wmma128::arch_supports_preq8_dense()) ? 1 : 0,
            (r.g.is_gguf && hipv2::wmma128::arch_supports_preq8_moe()) ? 1 : 0,
#else
            0, 0, 0, 0,
#endif
            r.pf_stream ? 1 : 0,
            (r.pf_pin_lo != nullptr) ? 1 : 0,
            (r.hyb && !gpu_is_uma(r.g.primary_gpu) && r.pf_stream && !r.has_expert_peers() && (!r.has_cold || r.pf_streams_cold) && (!getenv("HY4_SUPERCHUNK_LM") || atoi(getenv("HY4_SUPERCHUNK_LM")) != 0)) ? 1 : 0,
            r.pf_streams_cold ? 1 : 0,
            r.pf_cpu_frac,
            r.pf_pinned_regs.size(),
            r.g.expert_rank_by_profile ? 1 : 0,
            dev_chain_on,
            (r.vcache_target_nslots > 0) ? 1 : 0,
#if !HY4_CUDA && HY4_HAS_GRAPHS
            r.hyb_doorbell_active() ? 1 : 0
#else
            0
#endif
            );
    if (r.route_prior > 0.0f) fprintf(stderr, " route_prior=%.3f", r.route_prior);
    fprintf(stderr, "\n");
}

inline void emit_hy4_dispatch_stats() {
    const auto& st = gq::hip_turbo_stats();
#if !HY4_CUDA
    const auto& v2 = hipv2::hip_v2_stats();
#endif
    fprintf(stderr,
            "HY4_FLASH_DISPATCH_STATS compact_wl=%llu pf_bm64=%llu pf_bm32=%llu fast_quant_inline=%llu "
            "iq_lds=%llu moe_dec_m1_4=%llu moe_dec_m5_8=%llu split_dec=%llu mla_fast_inline=%llu"
            " f32_pf_tiled=%llu unabs_flash_mla=%llu superchunk_lm=%llu"
#if !HY4_CUDA
            " wmma128_dense=%llu wmma128_dense_predeq=%llu wmma128_dense_i8=%llu wmma128_moe=%llu wmma128_moe_i8=%llu rdna2_sdot4_pf=%llu wmma_idx=%llu mla_q8_v2=%llu"
            " ksplit_gemv=%llu bf16_lds_gemv=%llu sdot4_moe_solo=%llu sdot4_moe_multi=%llu"
            " hip_graph_replays=%llu suffix_sam=%llu dfly_dev_chain=%llu dfly_prob_dev_chain=%llu gpu_sample_topk=%llu vc_promotes=%llu vc_reclaims=%llu"
            " hyb_doorbell_steps=%llu hyb_doorbell_rings=%llu"
#endif
            "\n",
            (unsigned long long)st.compact_wl_launches.load(std::memory_order_relaxed),
            (unsigned long long)st.pf_bm64_launches.load(std::memory_order_relaxed),
            (unsigned long long)st.pf_bm32_launches.load(std::memory_order_relaxed),
            (unsigned long long)st.fast_quant_inline_hits.load(std::memory_order_relaxed),
            (unsigned long long)st.iq_lds_compact2k_hits.load(std::memory_order_relaxed),
            (unsigned long long)st.moe_dec_m1_4_hits.load(std::memory_order_relaxed),
            (unsigned long long)st.moe_dec_m5_8_hits.load(std::memory_order_relaxed),
            (unsigned long long)st.split_dec_hits.load(std::memory_order_relaxed),
            (unsigned long long)st.mla_fast_inline_hits.load(std::memory_order_relaxed),
            (unsigned long long)st.f32_pf_tiled_hits.load(std::memory_order_relaxed),
            (unsigned long long)st.unabs_flash_mla_hits.load(std::memory_order_relaxed),
            (unsigned long long)st.superchunk_lm_hits.load(std::memory_order_relaxed)
#if !HY4_CUDA
            , (unsigned long long)v2.wmma128_dense_fp16.load(std::memory_order_relaxed),
            (unsigned long long)v2.wmma128_dense_f16_predeq.load(std::memory_order_relaxed),
            (unsigned long long)v2.wmma128_dense_int8.load(std::memory_order_relaxed),
            (unsigned long long)v2.wmma128_moe_fp16.load(std::memory_order_relaxed),
            (unsigned long long)v2.wmma128_moe_int8.load(std::memory_order_relaxed),
            (unsigned long long)v2.rdna2_sdot4_prefill.load(std::memory_order_relaxed),
            (unsigned long long)v2.wmma_indexer_score.load(std::memory_order_relaxed),
            (unsigned long long)v2.mla_q8_v2_attend.load(std::memory_order_relaxed),
            (unsigned long long)v2.sdot4_ksplit_gemv.load(std::memory_order_relaxed),
            (unsigned long long)v2.sdot4_dense_gemv.load(std::memory_order_relaxed),
            (unsigned long long)v2.sdot4_moe_dedup_solo.load(std::memory_order_relaxed),
            (unsigned long long)v2.sdot4_moe_dedup_multi.load(std::memory_order_relaxed),
            (unsigned long long)v2.hip_graph_replays.load(std::memory_order_relaxed),
            (unsigned long long)v2.suffix_sam_queries.load(std::memory_order_relaxed),
            (unsigned long long)v2.dfly_dev_chain_steps.load(std::memory_order_relaxed),
            (unsigned long long)v2.dfly_prob_dev_chain.load(std::memory_order_relaxed),
            (unsigned long long)v2.gpu_sample_topk.load(std::memory_order_relaxed),
            (unsigned long long)v2.async_promo_swaps.load(std::memory_order_relaxed),
            (unsigned long long)v2.vc_reclaims.load(std::memory_order_relaxed),
            (unsigned long long)v2.hyb_doorbell_steps.load(std::memory_order_relaxed),
            (unsigned long long)v2.hyb_doorbell_rings.load(std::memory_order_relaxed)
#endif
            );
}

}  // namespace hy4
