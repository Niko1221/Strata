// ncx_main.cu - NemoChonk-Nano-95B-A7B runtime for .strata v3.1 packs on NVIDIA GPUs (nc-cuda lane).
//
// What it is: a thin engine over the kernel library of PR #10138 (nc_kernels.cu: GDP, sparse-MQA/DSA, wide residual,
// router, bf16 GEMM) with its own .strata loader (ncx_pack.*) and codec-aware routed experts (ncx_kernels.cu).
// The trunk is decoded once to BF16 on the GPU (S8_K / S6_K + inverse FWHT128); routed experts stay packed in VRAM and
// are decoded on the fly (S2_E8P / S3_K / MXFP4).
//
// Modes:
//   ncx s5check --model PACK                          decode the Section 5 golden vectors on the GPU and compare
//   ncx run     --model PACK --ids 1,2,3 [--gen N]    greedy decode from token ids
//   ncx golden  --model PACK --prompts prompts.json --out DIR [--max-prompts N]   teacher-forced top-64 + lse per position
//   ncx dumptaps --model PACK --ids ... --taps DIR    streams after every block (first 24 tokens), float32
#include "nc_kernels.cuh"
#include "nc_sampling.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "ncx_arch.hpp"
#include "ncx_prefill_clamp.hpp"
#include "ncx_cpu_expert.hpp"
#include "ncx_kernels.hpp"
#include "ncx_kvarena.hpp"
#include "ncx_pack.hpp"
#include "ncx_elastic_hip.hpp"
#include "ncx_peer.hpp"
#include "ncx_vision.hpp"
#include "nc_pdl.cuh"
#if !defined(STRATA_USE_HIP)
#include <cublasLt.h>
#endif
#include <type_traits>

#ifndef NCX_VERSION
#define NCX_VERSION "0.2.35-ncx"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>
#include <new>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <functional>
#include <numeric>
#include <sstream>
#include <string>
// sp-mega 12-19: the early shared expert / parallel down projection default ON for NVIDIA; OFF for HIP (only a syntax compile ran there, and HIP had an early-path regression before)
#if defined(STRATA_USE_HIP)
#define NCX_MEGA_DEFAULT false
#else
#define NCX_MEGA_DEFAULT true
#endif
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <vector>

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            if (e_ == cudaErrorNoKernelImageForDevice) {                                                   \
                int dev_ = 0, maj_ = 0, min_ = 0;                                                          \
                if (cudaGetDevice(&dev_) == cudaSuccess) {                                                 \
                    cudaDeviceGetAttribute(&maj_, cudaDevAttrComputeCapabilityMajor, dev_);                \
                    cudaDeviceGetAttribute(&min_, cudaDevAttrComputeCapabilityMinor, dev_);                \
                }                                                                                          \
                std::fprintf(stderr,                                                                       \
                             "[ncx] GPU%d has compute capability sm_%d%d, which is not included in this binary's CUDA images. " \
                             "Rebuild with -DCMAKE_CUDA_ARCHITECTURES=%d%d (e.g. CUDA 11.8/12.x for sm_60/sm_61).\n", \
                             dev_, maj_, min_, maj_, min_);                                                \
            }                                                                                              \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

// --vram-reserve-mib N: VRAM left free for other programs (the app's "GPU memory for other apps"); < 0 = the arch table default (0.375 GiB)
static double g_vram_reserve_mib = -1;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// available host RAM in bytes (reclaimable page cache counts as available): /proc/meminfo MemAvailable on Linux, GlobalMemoryStatusEx on Windows
// (the Windows build used to read /proc/meminfo, got 0 and had no pinned RAM tier at all: every expert outside VRAM came from the file)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX  // std::min / std::max are used all over this file
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef PASCAL
#undef PASCAL  // windows.h defines PASCAL as __stdcall, colliding with ncx::ArchClass::PASCAL
#endif
static void ncx_trim_working_set() {
    using TrimFn = BOOL (WINAPI *)(HANDLE);
    static const TrimFn fn = reinterpret_cast<TrimFn>(
        GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32EmptyWorkingSet"));
    if (fn) (void)fn(GetCurrentProcess());
}
static double ncx_host_avail_bytes() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return 0.0;
    return (double)ms.ullAvailPhys;
}
static void ncx_prefetch_mmap(const void* ptr, size_t bytes) {
    if (!ptr || !bytes) return;
    struct RangeEntry { void* addr; SIZE_T size; };
    using PrefetchFn = BOOL (WINAPI *)(HANDLE, ULONG_PTR, RangeEntry*, ULONG);
    static const PrefetchFn fn = reinterpret_cast<PrefetchFn>(
        GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
    if (fn) {
        RangeEntry r{const_cast<void*>(ptr), bytes};
        (void)fn(GetCurrentProcess(), 1, &r, 0);
    }
}
#else
#include <sys/mman.h>
static void ncx_trim_working_set() {}
static void ncx_prefetch_mmap(const void* ptr, size_t bytes) {
    if (!ptr || !bytes) return;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = p & ~(uintptr_t)4095;
    (void)madvise(reinterpret_cast<void*>(aligned), bytes + (size_t)(p - aligned), MADV_WILLNEED);
}
static double ncx_host_avail_bytes() {
    double avail = 0.0;
    {
        std::ifstream mi("/proc/meminfo");
        std::string k, unit;
        double v;
        while (mi >> k >> v >> unit)
            if (k == "MemAvailable:") { avail = v * 1024.0; break; }
    }
    // Respect Linux cgroup v2/v1 memory limits (containers / 32 GiB RAM emulation) when tighter than host MemAvailable.
    auto read_u64 = [](const char* path, uint64_t& out) -> bool {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out = (uint64_t)v;
        return true;
    };
    uint64_t lim = 0, cur = 0;
    const bool cg_v2 = read_u64("/sys/fs/cgroup/memory.max", lim) && read_u64("/sys/fs/cgroup/memory.current", cur);
    const bool cg_v1 = !cg_v2 && read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim) && read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", cur);
    if ((cg_v2 || cg_v1) && lim > 0 && lim < (1ull << 60)) {
        // Reclaimable file page cache inside the cgroup can be evicted; subtract only anonymous usage when available.
        uint64_t reclaimable = 0;
        {
            std::ifstream st(cg_v2 ? "/sys/fs/cgroup/memory.stat" : "/sys/fs/cgroup/memory/memory.stat");
            std::string k;
            uint64_t v = 0;
            while (st >> k >> v) {
                if (cg_v2) {
                    if (k == "inactive_file" || k == "file") reclaimable = std::max(reclaimable, v);
                } else {
                    if (k == "total_cache" || k == "cache" || k == "total_inactive_file" || k == "inactive_file")
                        reclaimable = std::max(reclaimable, v);
                }
            }
        }
        const uint64_t eff_used = cur > reclaimable ? cur - reclaimable : 0;
        const double cg_avail = lim > eff_used ? (double)(lim - eff_used) : 0.0;
        if (avail <= 0.0 || cg_avail < avail) avail = cg_avail;
    }
    return avail;
}
#endif

// cudaMemGetInfo, made right for unified memory (nc-spark lane). On the GB10 (DGX Spark) the GPU's "free" memory is the system's
// MemFree: the page cache of the pack just read (47 GiB) counts as used, so the planner saw 54 of 122 GiB, picked a 20 GiB expert
// POOL and then read experts from SSD. The cache is reclaimable, so on an integrated GPU free = max(cudaMemGetInfo, MemAvailable).
static void ncx_mem_info(size_t* fb, size_t* tb) {
    CK(cudaMemGetInfo(fb, tb));
    static int integrated = -1;
    if (integrated < 0) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, 0);
        integrated = v;
    }
    if (!integrated || std::getenv("NCX_NO_UMA_AVAIL")) return;
#if defined(_WIN32)
    return;  // Windows UMA (Strix): cudaMemGetInfo follows the WDDM budget, left as it was
#endif
    const double avb = ncx_host_avail_bytes();
    if (avb > 0) {
        const size_t av = (size_t)avb;
        if (av > *fb) *fb = std::min(av, *tb);
    }
}

static inline float bf2f_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t f2bf(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7F800000u) == 0x7F800000u) return (uint16_t)(b >> 16);
    b += 0x7FFFu + ((b >> 16) & 1);
    return (uint16_t)(b >> 16);
}

namespace {

constexpr int H = 3072, R = 3, VOCAB = 262144, LAT = 768, IDIM = 4096, NEXP = 512, TOPK = 10;
constexpr int HIST_SLOTS = 8;  // nc-fastmtp: verify windows of up to 8 rows
constexpr int GDP_HEADS = 24, GDP_QK = 128, GDP_V = 64, GDP_HH = 3;
constexpr int DQ = GDP_HEADS * GDP_QK, DK = GDP_HEADS * GDP_HH * GDP_QK, DV = GDP_HEADS * GDP_HH * GDP_V, DG = GDP_HEADS * GDP_V;
constexpr int DD = GDP_HEADS, DB = GDP_HEADS * GDP_HH;
constexpr int SUP_GD_N = DQ + DK + DV + DG;  // 18432: Q+K+V+gate fused projection width
static int sup_c32_width() {
    // FP32 GEMM accumulator slice width for the 4096-token super-batch. 18528 holds the
    // full fused GDP projection (and every other dense width) in one slice.
    static const int v = []() {
        const char* e = std::getenv("NCX_SUP_C32_N");
        int x = e ? std::atoi(e) : 18528;
        return x >= 128 ? x : 18528;
    }();
    return v;
}
constexpr int GDP_FUSED = DQ + DK + DV + DG + DD + DB;  // 18528
constexpr int ATT_HEADS = 16, ATT_HD = 256, IDX_HEADS = 4, IDX_HD = 128, DSA_TOPK = 2048, IDX_TILE = 32;
constexpr float EPS = 1e-5f, DSA_EPS = 1e-6f, CLAMP = 16.0f, MAX_FORGET = 0.1f, ROUTED_SCALE = 3.16f;

static bool pp_dp4a_requested(bool arch_default = false) {
#if defined(STRATA_USE_HIP)
    (void)arch_default;
    return false;
#else
    if (const char* value = std::getenv("NCX_PP_DP4A")) return std::atoi(value) != 0;
    return arch_default;
#endif
}

static bool pp_x16_requested(ncx::ArchClass cls) {
    const char* value = std::getenv("NCX_PP_X16");
    return value ? std::atoi(value) != 0 : cls != ncx::ArchClass::PASCAL;
}

// DP4A reuses the BF16 dequant buffer. Size it for the widest input.
static size_t pp_scratch_elems(int rows, bool x16) {
    return ncx::pp_dp4a_bytes(rows, 12288, x16) / sizeof(bf16);
}

// Exact device bytes allocated by load_dmtp for every GDP layer's compact ver_fused buffer (zero ssm_hist, saves ~208 MiB VRAM).
static constexpr size_t gdp_history_bytes(size_t ngdp) {
    return ngdp * (size_t)HIST_SLOTS * (size_t)GDP_FUSED * sizeof(bf16);
}
// Auto-select MTP resident experts: full all-512 on >=22 GiB cards (24 GB 3090/4090, 32 GB 5090, 96 GB PRO 6000) for +45% acceptance;
// Hot-64 on <=16 GiB tight-VRAM cards to protect the main model's expert pool. NCX_MTP_HOT_EXPERTS always overrides.
static int default_mtp_hot_experts(double budget_gib) {
    if (const char* v = std::getenv("NCX_MTP_HOT_EXPERTS")) {
        const int n = std::atoi(v);
        return (n <= 0 || n >= NEXP) ? NEXP : n;
    }
    return (budget_gib >= 22.0) ? NEXP : 64;
}

// Per-layer non-uniform slot priority weights for the 28 MoE layers: layers 0..5 receive ~1.3-1.4x priority
// during hot-pool seeding and LRU eviction (NCX_LAYER_WEIGHT=0 disables).
static constexpr float kLayerSlotWeights[28] = {
    1.40f, 1.38f, 1.35f, 1.32f, 1.30f, 1.28f,
    1.15f, 1.12f, 1.10f, 1.08f, 1.05f, 1.03f,
    1.00f, 1.00f, 1.00f, 1.00f, 0.98f, 0.98f,
    0.96f, 0.96f, 0.94f, 0.94f, 0.92f, 0.92f,
    0.90f, 0.90f, 0.88f, 0.88f
};
static constexpr float kLayerSlotInvWeights[28] = {
    1.0f / 1.40f, 1.0f / 1.38f, 1.0f / 1.35f, 1.0f / 1.32f, 1.0f / 1.30f, 1.0f / 1.28f,
    1.0f / 1.15f, 1.0f / 1.12f, 1.0f / 1.10f, 1.0f / 1.08f, 1.0f / 1.05f, 1.0f / 1.03f,
    1.0f / 1.00f, 1.0f / 1.00f, 1.0f / 1.00f, 1.0f / 1.00f, 1.0f / 0.98f, 1.0f / 0.98f,
    1.0f / 0.96f, 1.0f / 0.96f, 1.0f / 0.94f, 1.0f / 0.94f, 1.0f / 0.92f, 1.0f / 0.92f,
    1.0f / 0.90f, 1.0f / 0.90f, 1.0f / 0.88f, 1.0f / 0.88f
};
static inline float layer_slot_weight(int moe_layer) {
    static const bool on = !std::getenv("NCX_LAYER_WEIGHT") || std::atoi(std::getenv("NCX_LAYER_WEIGHT")) != 0;
    if (!on || moe_layer < 0) return 1.0f;
    return kLayerSlotWeights[moe_layer < 28 ? moe_layer : 27];
}
static inline float layer_slot_inv_weight(int moe_layer) {
    static const bool on = !std::getenv("NCX_LAYER_WEIGHT") || std::atoi(std::getenv("NCX_LAYER_WEIGHT")) != 0;
    if (!on || moe_layer < 0) return 1.0f;
    return kLayerSlotInvWeights[moe_layer < 28 ? moe_layer : 27];
}

// A trunk linear [N,K]: S8_K (int8 + per-64 float scale), native sub-byte (S4_K / S3_K / MXFP4), or plain BF16
struct QLin {
    int N = 0, K = 0;
    int code = 0;         // C_S8_K, C_S4_K, C_S3_K, C_MXFP4, or 0 (BF16)
    bool fwht = false;
    int8_t* q = nullptr;
    float* sc = nullptr;
    uint8_t* raw = nullptr;   // S4_K: q4[N,K/2]; S3_K: lo2[N,K/4]; MXFP4: nib[N,K/2]
    uint8_t* hi = nullptr;    // S3_K: hi1[N,K/8]; MXFP4: ue8m0[N,K/32]
    uint16_t* sd = nullptr;   // S4_K / S3_K: fp16 D[N,K/256]
    uint32_t* su = nullptr;   // S4_K / S3_K: u8x4[N,K/256]
    bf16* bf = nullptr;
    bool is_qsub() const { return code == ncx::C_S4_K || code == ncx::C_S3_K || code == ncx::C_MXFP4; }
    bool is_iq() const { return ncx::code_is_gguf_iq(code); }
};

constexpr int NCX_MAX_SLOTS = 8;
struct GdpState {
    bf16 *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    float* ssm = nullptr;
};
struct Gdp : GdpState {
    QLin w_in, wo;
    QLin w_in_parts[6];  // GGUF heterogeneous split GDP input projections: q, k, v, gate, decay, beta
    bool split_in = false;
    bf16 *conv_w = nullptr, *o_norm = nullptr;
    float *A_log = nullptr, *dt_bias = nullptr;
    GdpState state(int slot) const {
        return {q_conv + slot * DQ * 3, k_conv + slot * DK * 3, v_conv + slot * DV * 3,
                ssm + slot * GDP_HEADS * GDP_V * GDP_QK};
    }
    // speculative verify: compact raw verify inputs [HIST_SLOTS, GDP_FUSED] BF16 (~6 MiB total across all GDP layers, replaces ~142-217 MiB ssm_hist)
    bf16* ver_fused = nullptr;
    bf16 *q_hist = nullptr, *k_hist = nullptr, *v_hist = nullptr;
    float* ssm_hist = nullptr;
};
struct DsaCache {
    void *kc = nullptr, *vc = nullptr;
    bf16 *ikc = nullptr;
};
struct Dsa : DsaCache {
    QLin wq, wo;
    bf16 *wk = nullptr, *wv = nullptr, *idx_wk = nullptr, *idx_wq_b = nullptr, *idx_wp = nullptr;
    bf16 *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
    DsaCache extra[NCX_MAX_SLOTS - 1];
    DsaCache& cache(int slot) { return slot ? extra[slot - 1] : static_cast<DsaCache&>(*this); }
};
struct Layer {
    int lid = 0, mixer = 0 /*0 none,1 gdp,2 dsa*/, ffn = 0 /*0 none,1 dense,2 moe*/, moe_slot = -1;
    bf16* attn_norm = nullptr;
    float *a_read = nullptr, *a_write = nullptr, *a_ret = nullptr;
    Gdp gdp;
    Dsa dsa;
    std::vector<std::pair<const void*, size_t>> pf;  // sp-trunk: weight ranges that the L2 warm-up of the previous layer reads
    bf16* ffn_norm = nullptr;
    float *f_read = nullptr, *f_write = nullptr, *f_ret = nullptr;
    QLin d_w1, d_w2;
    float* sc_read = nullptr;
    bf16* sc_norm = nullptr;
    bf16* gate = nullptr;
    float* router_bias = nullptr;
    bf16 *down = nullptr, *up = nullptr, *latent_norm = nullptr;
    QLin sh_w1, sh_w2;
};

// routed-expert storage: either every slab resident in one exact copy of Section 4 (FULL), or a slot pool in VRAM
// fed from pinned host RAM / ordinary pageable host RAM / the mmap'd pack (POOL) with a non-evicting scratch region for prefill batches
struct Tier {
    bool full = true;
    uint8_t* d_pool = nullptr;
    size_t slot_bytes = 0;
    int nslots = 0, nscratch = 0, nhot = 0, nhot_active = 0;  // slots [0,nhot_active) live hot slots, [nhot,nslots) uniform scratch slots
    std::vector<size_t> slot_off;   // slot -> byte offset in d_pool
    std::vector<uint32_t> slot_cap;  // slot -> capacity in bytes
    std::vector<int> slot_g;      // slot -> global expert (-1 free)
    std::vector<int> res;         // global expert -> slot (-1 not resident)
    std::vector<uint64_t> last;   // slot -> last use clock
    uint64_t clock = 1;
    uint8_t* h_pin = nullptr;     // pinned copy of the hottest slabs
    uint8_t* d_pin_dev = nullptr; // device-mapped pointer to h_pin (zero-sync Tier-1 direct PCIe reads when direct_pin is active)
    bool direct_pin = false;      // true when 100% of experts reside in VRAM hot slots + device-mapped pinned RAM (unlocks hipGraph!)
    std::vector<int64_t> pin_off; // global expert -> offset in h_pin (-1 not pinned)
    uint64_t pin_bytes = 0;
    std::vector<uint8_t> h_pageable;   // stable ordinary-pageable slabs; never resized after setup or while CPU jobs can refer to them
    std::vector<int64_t> pageable_off; // global expert -> offset in h_pageable (-1 not pageable; empty when the tier is off or setup failed)
    uint64_t pageable_bytes = 0;
    uint64_t hits = 0, misses = 0, fetch_bytes = 0, ssd_reads = 0, scratch_fetch = 0, cpu_expert_calls = 0;
    std::vector<float> heat;        // decayed use count per expert (seeded from the pack prior): admission into the pool
    std::vector<uint8_t> miss_heat;  // consecutive CPU-served misses per expert (promotion into VRAM at cpu_admit)
    static constexpr int NSTAGE = 16;  // pinned staging ring for pageable-RAM and PACK slabs (never pass pageable homes to cudaMemcpyAsync)
    uint8_t* h_stage = nullptr;
    bool stage_unavailable = false;  // allocation/setup failed: use synchronous copies from the valid source home
    cudaEvent_t stage_ev[NSTAGE] = {};
    bool stage_used[NSTAGE] = {};
    int stage_cur = 0;
};

// NCX_PP_READAHEAD=1 (default ON for pool prefill): persistent host-only readers filling the pinned staging ring ahead of H2D copies.
class PPReadPool {
public:
    struct Job {
        const ncx::Pack* pack = nullptr;  // non-null: pread_expert; null: memcpy from src
        const ncx::Expert* exp = nullptr;
        const uint8_t* src = nullptr;
        uint8_t* dst = nullptr;
        uint64_t off = 0;
        size_t bytes = 0;
        int home = 0, slot = 0, stage = 0;
        bool done = false, ok = false;
    };
    PPReadPool() {
        workers.reserve(4);
        for (int i = 0; i < 4; ++i) workers.emplace_back([this] { run(); });
    }
    ~PPReadPool() {
        { std::lock_guard<std::mutex> lock(mu); stopping = true; }
        work_cv.notify_all();
        for (auto& t : workers) t.join();
    }
    void submit(Job* j) {
        { std::lock_guard<std::mutex> lock(mu); queue.push_back(j); }
        work_cv.notify_one();
    }
    bool wait(Job* j) {
        std::unique_lock<std::mutex> lock(mu);
        done_cv.wait(lock, [&] { return j->done; });
        return j->ok;
    }
private:
    void run() {
        for (;;) {
            Job* j = nullptr;
            {
                std::unique_lock<std::mutex> lock(mu);
                work_cv.wait(lock, [&] { return stopping || !queue.empty(); });
                if (queue.empty()) { if (stopping) return; continue; }
                j = queue.front();
                queue.pop_front();
            }
            bool ok = true;
            if (j->pack) ok = j->exp ? j->pack->pread_expert(*j->exp, j->dst) : j->pack->pread_all(j->dst, j->off, j->bytes);
            else std::memcpy(j->dst, j->src, j->bytes);
            {
                std::lock_guard<std::mutex> lock(mu);
                j->ok = ok;
                j->done = true;
            }
            done_cv.notify_one();
        }
    }
    std::mutex mu;
    std::condition_variable work_cv, done_cv;
    std::deque<Job*> queue;
    std::vector<std::thread> workers;
    bool stopping = false;
};

static bool parse_kv_type_str(const char* v, NcKvType& out) {
    if (!v || !*v) return false;
    if (std::strcmp(v, "bf16") == 0 || std::strcmp(v, "BF16") == 0) { out = NcKvType::BF16; return true; }
    if (std::strcmp(v, "q8") == 0 || std::strcmp(v, "q8_0") == 0 || std::strcmp(v, "Q8_0") == 0) { out = NcKvType::Q8_0; return true; }
    if (std::strcmp(v, "q4") == 0 || std::strcmp(v, "q4_0") == 0 || std::strcmp(v, "Q4_0") == 0) { out = NcKvType::Q4_0; return true; }
    return false;
}
static NcKvType parse_kv_type() {
    const char* v = std::getenv("NCX_KV_TYPE");
    NcKvType out = NcKvType::BF16;
    if (parse_kv_type_str(v, out)) return out;
    return NcKvType::BF16;
}
static bool want_elastic_kv_budget(double budget_gib, int ctx) {
#if defined(STRATA_USE_HIP)
    (void)budget_gib; (void)ctx;
    const char* ek = std::getenv("NCX_ELASTIC_KV");
    return ek != nullptr && std::atoi(ek) != 0;
#else
    if (const char* ek = std::getenv("NCX_ELASTIC_KV")) return std::atoi(ek) != 0;
    // Auto-enable CUDA VMM elastic KV on <=24.5 GiB cards (8-24 GB pool cards) OR whenever ctx > 131072
    // so startup never burns 2.5-10 GiB of VRAM for empty KV rows at 256K/512K/1M.
    return (budget_gib > 0.0 && budget_gib <= 24.5) || ctx > 131072;
#endif
}

struct Engine;
static Engine* g_prof_engine = nullptr;
struct Engine {
    ~Engine() {
        for (int h = 0; h < 4; ++h) {
            if (pp_pack_h[h]) { (void)cudaFreeHost(pp_pack_h[h]); pp_pack_h[h] = nullptr; }
            if (pp_pack_dma[h]) { (void)cudaEventDestroy(pp_pack_dma[h]); pp_pack_dma[h] = nullptr; }
        }
        if (cpool) cpool.reset();
        if (pp_read_pool) pp_read_pool.reset();
        if (stc) (void)cudaStreamSynchronize(stc);
        if (st2) (void)cudaStreamSynchronize(st2);
        if (st3) (void)cudaStreamSynchronize(st3);
        if (st) (void)cudaStreamSynchronize(st);
#if defined(STRATA_USE_HIP)
        ncx::hip_iq_dump_w2_zstat();
#else
        if (prefill_lt) (void)cublasLtDestroy(prefill_lt);
#endif
        if (arch_ready) (void)cudaDeviceSynchronize();
    }
    ncx::Pack pack;
    ncx::Pack* P = &pack;  // pack the up_* loaders read from (swapped to the DMTP5 pack while it loads)
    int max_ctx = 8192, Tmax = 512;
    // Admission reads a sequence in prefill_slot. During a decode tick each row
    // belongs to a different sequence, even if its neighbours have just finished.
    int batch_slots = 1, prefill_slot = 0;
    std::function<bool(int)> reclaim_idle;  // installed only during continuous serving
    bool batch_decode = false;
    int row_slot[NCX_MAX_SLOTS]{}, row_pos[NCX_MAX_SLOTS]{};
    ncx::KvArena extra_kv[NCX_MAX_SLOTS - 1];
    ncx::KvArena& slot_kv(int slot) { return slot ? extra_kv[slot - 1] : kv_arena; }
    bool tmax_explicit = false;
    size_t idx_topk_scratch_words = 0;
    ncx::KvArena kv_arena;      // elastic KV (auto on <=24.5 GiB or ctx > 131072 or NCX_ELASTIC_KV=1): mapped as the context grows, unmapped by reset()
    ncx::PoolArena pool_arena;  // VMM backing for tier.d_pool when kv_elastic is on: unmaps tail hot slots to feed long-ctx KV growth
    bool kv_elastic = false;
    bool pool_elastic = false;
    NcKvType kv_type = parse_kv_type();
    bool kv_pinned = (std::getenv("NCX_KV_TYPE") != nullptr && std::getenv("NCX_KV_TYPE")[0] != '\0');
    const char* kv_source = (std::getenv("NCX_KV_TYPE") != nullptr && std::getenv("NCX_KV_TYPE")[0] != '\0') ? "from NCX_KV_TYPE" : "default";
    size_t kv_logged = 0;
    cudaStream_t st = nullptr;
    cudaStream_t st2 = nullptr;  // nc-fastmtp: second stream of a decode window (ShortcutMoE overlap)
    cudaStream_t st3 = nullptr;  // sp-mega: third stream of a decode window: the latent down projection runs beside the router gate + top-k
    cudaEvent_t ev_da = nullptr, ev_db = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cublasHandle_t cb = nullptr;
#if !defined(STRATA_USE_HIP)
    cublasLtHandle_t prefill_lt = nullptr;
#endif
    std::vector<Layer> L;
    QLin lm_head;
    bf16 *final_norm = nullptr, *ones768 = nullptr;
    std::vector<uint8_t> emb_host;
    const ncx::Tensor* embed_t = nullptr;  // embedding rows are decoded on demand (host gather -> GPU decode)
    uint8_t *h_emb_raw = nullptr, *d_emb_raw = nullptr;
    size_t emb_row_bytes = 0, h_emb_rows = 0;
    float* readout = nullptr;
    uint8_t* d_e8p = nullptr;
    uint8_t* d_sec4 = nullptr;
    uint8_t* d_r4_extra = nullptr;  // evictable surplus-VRAM R4 cache for subset of experts in tier.full
    size_t r4_extra_bytes = 0;
    bool r4_extra_active = false;
    std::vector<ncx::ExpDesc> h_tab_raw;
    ncx::ExpDesc* d_exp = nullptr;  // [n_moe * 512]
    void evict_r4_extra() {
        if (!r4_extra_active || !d_r4_extra) return;
        CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        if (d_exp && !h_tab_raw.empty()) {
            CK(cudaMemcpy(d_exp, h_tab_raw.data(), h_tab_raw.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        }
        CK(cudaFree(d_r4_extra));
        d_r4_extra = nullptr;
        bytes_experts -= r4_extra_bytes;
        const double freed_gib = r4_extra_bytes / 1073741824.0;
        r4_extra_bytes = 0;
        r4_extra_active = false;
        std::fprintf(stderr, "[kv] evicted R4 expert cache (freed %.2f GiB VRAM for KV growth; fell back to raw IQ*)\n", freed_gib);
    }
    Tier tier;
    // NCX_KCOPY=1 (#10872): during decode a kernel on the compute stream reads missed experts from pinned RAM instead of the copy engine.
    bool kcopy_opt = [] { const char* v = std::getenv("NCX_KCOPY"); return v && std::atoi(v) != 0; }();
    bool kcopy = false;
    const uint8_t* d_pin_base = nullptr;
    const uint8_t* d_stage_base = nullptr;
    void expert_h2d(int slot, const uint8_t* src, uint32_t bytes, cudaStream_t cs);
    bool pp_readahead = [] { const char* v = std::getenv("NCX_PP_READAHEAD"); return v ? (std::atoi(v) != 0) : true; }();
    std::unique_ptr<PPReadPool> pp_read_pool;  // destroyed before tier and pack
    enum TierHome { HOME_VRAM = 0, HOME_PINNED = 1, HOME_PAGEABLE = 2, HOME_PACK = 3, HOME_COUNT = 4 };
    // The one source-of-truth for a nonresident expert. PAGEABLE remains ordinary host memory: only CPU code may dereference it directly.
    TierHome source_home(int g) const {
        if (!tier.pin_off.empty() && tier.pin_off[(size_t)g] >= 0) return HOME_PINNED;
        if (!tier.pageable_off.empty() && tier.pageable_off[(size_t)g] >= 0) return HOME_PAGEABLE;
        return HOME_PACK;
    }
    double vram_cap_gib = 0;        // 0 = whole GPU
    double ram_gib = -1;            // pinned host budget for cold experts, <0 = auto
    float* d_xh = nullptr;          // [8, 12288] activation scratch for the int8 GEMV
    bf16* d_wscratch = nullptr;     // dequant scratch for M > 8
    size_t wscratch_elems = 0;
    float* d_lm_tmp = nullptr;      // HIP: [Tmax, 32768] logits tile of the sliced head GEMM
    bf16* d_lm_scratch = nullptr;   // lm_head dequant scratch (only when more than 8 logit rows are asked)
    ncx::ExpDesc* d_tab = nullptr;  // [512] per-group table in POOL mode
    ncx::ExpDesc* h_tab_ring = nullptr;  // sp-moe: pinned staging rings of the decode-step table / pair list (see pool_group)
    int* h_pairs_ring = nullptr;
    int ring_i = 0;
    // sp-moe: per MoE layer table of the experts resident in the pool (base == nullptr: not resident). The decode kernels skip the pairs of absent experts, so the resident
    // experts of a layer are launched right after the router, BEFORE the host has the ids: the host round trip (D2H ids, classify, table / pair copies) is only on the path of the misses.
    ncx::ExpDesc* d_tab_all = nullptr;
    bool spec_on = std::getenv("NCX_SPEC_TAIL") != nullptr && std::atoi(std::getenv("NCX_SPEC_TAIL")) != 0;  // opt-in: queued-ahead routed tail (md5-identical, no measurable gain on a 5090: best runs 233.9 with and without, the step is GPU-throughput bound once the mixer and the experts overlap)
    // sp-moe: NCX_TL=1 timeline of the mixer / routed chains of a decode layer (GPU events: fork, mixer end on the 2nd stream, routed end, layer end)
    bool tl_on = std::getenv("NCX_TL") != nullptr;
    std::vector<cudaEvent_t> tl_ev;
    std::vector<char> tl_rec;
    double tl_acc[4] = {0, 0, 0, 0};
    long tl_n = 0;
    std::vector<ncx::ExpDesc> h_tab_all;
    std::vector<char> tab_dirty;
#if defined(STRATA_USE_HIP)
    // sp-hip 12-19: on the R9700 (Compact, bench 4096 + 128) the early launch costs decode 76.0 -> 27.5 tok/s (gen with short prompts 74 -> 72.7): off by default on HIP, NCX_EARLY=1 turns it on
    bool early_on = std::getenv("NCX_EARLY") != nullptr && std::atoi(std::getenv("NCX_EARLY")) != 0;
#else
    bool early_on = std::getenv("NCX_EARLY") == nullptr || std::atoi(std::getenv("NCX_EARLY")) != 0;
#endif
    bool miss_stc = std::getenv("NCX_MISS_STC") == nullptr || std::atoi(std::getenv("NCX_MISS_STC")) != 0;  // sp-moe: miss copies of the early path go to the copy stream
    void tab_build_layer(int slot) {
        for (int e = 0; e < NEXP; ++e) {
            const size_t g = (size_t)slot * NEXP + e;
            ncx::ExpDesc d = h_tab_meta[g];
            const int r = tier.res[g];
            d.base = (r >= 0 && r < tier.nhot_active) ? tier.d_pool + tier.slot_off[(size_t)r] : nullptr;
            h_tab_all[g] = d;
        }
    }
    void tab_flush(int slot) {
        if (!d_tab_all || !tab_dirty[(size_t)slot]) return;
        tab_build_layer(slot);
        CK(cudaMemcpyAsync(d_tab_all + (size_t)slot * NEXP, h_tab_all.data() + (size_t)slot * NEXP, (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice, st));
        tab_dirty[(size_t)slot] = 0;
    }
    int* d_pairs = nullptr;         // pair list scratch
    // ---- sp-pp-pool: prefill with a borrowed big chunk ----
    // A pool-mode card keeps its row scratch (activations, expert intermediates) sized for the decode-time chunk (Tmax). A prompt prefill runs in chunks of pp_max rows instead: the row scratch
    // for that chunk is carved from the tail of the hot expert slots (the coldest ones, evicted for the duration of the prefill), so every expert streamed over PCIe serves pp_max rows,
    // not Tmax. The first decode step (or pp_end) puts the evicted experts back into the very same slots, so decode sees the same pool.
#if defined(STRATA_USE_HIP)
    // measured on NVIDIA pool cards only (sp-pp-pool): the HIP builds keep the old prefill unless NCX_PP_CHUNK / NCX_PP_DEFER=1 ask for it
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 0; }();
#else
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 4096; }();  // 0 / <= Tmax: off
#endif
    bool pp_on = false;
#if defined(STRATA_USE_HIP)
    bool pp_defer = []() { const char* v = std::getenv("NCX_PP_DEFER"); return v != nullptr && std::atoi(v) != 0; }();
#else
    bool pp_defer = []() { const char* v = std::getenv("NCX_PP_DEFER"); return v == nullptr || std::atoi(v) != 0; }();
#endif  // prefill chunks of pool-mode cards: ids to the host before the mixer, copies start behind it
    int pp_T = 0, Tcap = 0;
    std::vector<void*> pp_saved;
    struct PPEvict { int slot; int g; uint64_t last; };
    std::vector<PPEvict> pp_ev;
    uint8_t* pp_arena = nullptr;
    double pp_t_begin = 0, pp_t_end = 0;
    size_t pp_arena_bytes = 0;
    int pp_evicted = 0, pp_old_nslots = 0, pp_old_nscratch = 0;
    size_t pp_fb0 = 0;
    long pp_miss0 = 0;
    // Layer-major multi-chunk pool prefill + zero-host-sync static ExpDesc staging plan (built once in pp_begin)
    struct PPStgGroup {
        int moe_slot = 0;
        int half = 0;
        std::vector<int> gs;
        std::vector<int> slots;
    };
    bool pp_lm_on = false;
    bool pp_peer_stage = false;     // prefill: cold GPU0-owned experts staged over H2D and computed on GPU1

    bool pp_super_had_prev = false;
    int pp_super_T = 0;              // super-batch token capacity (>= pp_T; S = ceil(pp_super_T / pp_T) chunks)
    size_t pp_borrow_start = 0;      // byte offset of borrowed tail in tier.d_pool
    size_t pp_arena_lo = 0, pp_arena_hi = 0;
    int pp_stg_used_hi = 0;          // max staging slot index written in [pp_old_nslots, tier.nslots)
    inline void pp_note_stg_slot(int slot) {
        if (pp_on && slot + 1 > pp_stg_used_hi) pp_stg_used_hi = slot + 1;
    }
    ncx::ExpDesc* d_pp_res_tab = nullptr;
    ncx::ExpDesc* d_pp_stg_tabs = nullptr;
    std::vector<PPStgGroup> pp_stg_groups;
    std::vector<uint8_t> pp_g0_stage;  // staged groups computed on GPU0 from mapped pinned host memory
    std::vector<int> pp_layer_g0, pp_layer_gn;
    // GPU0-local VRAM staging ring: selected cold groups copied on GPU0's own H2D link and
    // computed by GPU0's resident-expert launch alongside hot experts. Removes bytes from GPU1.
    bool pp_g0ring_on = false;
    bool pp_g0ring_arena = false;
    uint8_t* pp_g0ring_d = nullptr;
    size_t pp_g0ring_buf = 0;
    int pp_g0ring_nb = 0;
    cudaStream_t pp_g0ring_st = nullptr;
    std::vector<int> pp_g0ring_slot;       // [n_stg] slot index, or -1
    std::vector<int> pp_g0ring_prev;       // [n_stg] previous moe_slot using this slot, or -1
    std::vector<int> pp_layer_g0ring_slot; // [n_moe] selected slot, or -1
    std::vector<uint32_t> pp_layer_g0ring_mask; // [n_moe] bitmask of ring slots consumed by layer
    std::vector<cudaEvent_t> pp_g0ring_ev_copy; // [nb] copy ready
    std::vector<cudaEvent_t> pp_g0ring_ev_use;  // [n_moe] GPU0 own consumer done
    int pp_g0ring_next = 0;
    size_t pp_g0ring_groups = 0, pp_g0ring_bytes = 0;
    uint8_t* pp_pack_h[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t pp_pack_bytes[4] = {0, 0, 0, 0};
    cudaEvent_t pp_pack_dma[4] = {nullptr, nullptr, nullptr, nullptr};
    bool pp_pack_used[4] = {false, false, false, false};
    size_t pp_pack_ok_calls = 0, pp_pack_bytes_sent = 0, pp_pack_fail = 0;
    double pp_pack_cpu_s = 0.0;
    struct SuperChunk {
        int off = 0;
        int len = 0;
        bool save_ckpt = false;
        int slot = 0;
        int pos = 0;
        bool own_pos = false;
        bool want_logits = false;
        const int* ids = nullptr;
    };
    cudaEvent_t ev_super_ly[2] = {};
    cudaStream_t st_gdp_tc = nullptr;
    cudaEvent_t ev_gdp_pipe[16] = {};
    cudaEvent_t ev_gdp_pipe_x = nullptr;
    int gdp_pipe_n = 0;
    float* d_lm_streams = nullptr;
    bf16* d_lm_latent = nullptr;
    double* d_lm_zacc = nullptr;
    int32_t* d_lm_ids = nullptr;
    float* d_lm_wts = nullptr;
    uint8_t* d_sup_work = nullptr;
    uint8_t* d_sup_own_h = nullptr;   // optional separate routed-expert h buffer so GPU0 own experts overlap the mixer
    float* d_sup_xy = nullptr;
    bool pp_supxy_skip = false;
    __half* d_sup_zraw = nullptr;
    __half* d_sup_a16 = nullptr;
    float* d_sup_c32 = nullptr;
    size_t d_sup_c32_elems = 0;
    int d_sup_mcap = 0;
    // P22: O(1) bucketed LRU victim lists per (size_class, moe_layer) so pick_victim checks <=28 bucket heads instead of 11K slots.
    struct VictimLru {
        static constexpr int MAX_LAYERS = 64;
        static constexpr int FREE_BUCKET = MAX_LAYERS;  // bucket index for empty slots (slot_g < 0)
        static constexpr int STRIDE = MAX_LAYERS + 1;
        bool ready = false;
        int nhot_cap = 0;
        std::vector<uint32_t> caps;      // sorted distinct hot slot_cap values
        std::vector<int> slot_ci;        // [nhot] size class index
        std::vector<int> slot_bkt;       // [nhot] current bucket id (-1 = unlinked)
        std::vector<int> prev, next;     // [nhot] intrusive doubly-linked list links
        std::vector<int> head, tail;     // [caps.size() * STRIDE]
        void clear() { ready = false; nhot_cap = 0; caps.clear(); slot_ci.clear(); slot_bkt.clear(); prev.clear(); next.clear(); head.clear(); tail.clear(); }
        void unlink(int s) {
            const int b = slot_bkt[(size_t)s];
            if (b < 0) return;
            const int p = prev[(size_t)s], n = next[(size_t)s];
            if (p >= 0) next[(size_t)p] = n; else head[(size_t)b] = n;
            if (n >= 0) prev[(size_t)n] = p; else tail[(size_t)b] = p;
            prev[(size_t)s] = next[(size_t)s] = -1;
            slot_bkt[(size_t)s] = -1;
        }
        void push_back(int s, int b) {
            const int t = tail[(size_t)b];
            prev[(size_t)s] = t;
            next[(size_t)s] = -1;
            if (t >= 0) next[(size_t)t] = s; else head[(size_t)b] = s;
            tail[(size_t)b] = s;
            slot_bkt[(size_t)s] = b;
        }
        int bucket_for(int s, int g) const {
            const int ci = slot_ci[(size_t)s];
            const int lb = (g < 0) ? FREE_BUCKET : std::min(g / NEXP, MAX_LAYERS - 1);
            return ci * STRIDE + lb;
        }
        void touch(int s, int g) {
            if (!ready || s < 0 || s >= nhot_cap) return;
            const int b = bucket_for(s, g);
            if (slot_bkt[(size_t)s] == b && tail[(size_t)b] == s) return;
            unlink(s);
            push_back(s, b);
        }
        void rebuild(int nhot_active, const std::vector<uint32_t>& slot_cap, const std::vector<int>& slot_g, const std::vector<uint64_t>& last) {
            clear();
            if (nhot_active <= 0) return;
            nhot_cap = nhot_active;
            caps.clear();
            for (int s = 0; s < nhot_active; ++s) {
                const uint32_t c = slot_cap[(size_t)s];
                if (std::find(caps.begin(), caps.end(), c) == caps.end()) caps.push_back(c);
            }
            std::sort(caps.begin(), caps.end());
            slot_ci.resize((size_t)nhot_active, 0);
            for (int s = 0; s < nhot_active; ++s) {
                const uint32_t c = slot_cap[(size_t)s];
                slot_ci[(size_t)s] = (int)(std::lower_bound(caps.begin(), caps.end(), c) - caps.begin());
            }
            slot_bkt.assign((size_t)nhot_active, -1);
            prev.assign((size_t)nhot_active, -1);
            next.assign((size_t)nhot_active, -1);
            head.assign(caps.size() * STRIDE, -1);
            tail.assign(caps.size() * STRIDE, -1);
            std::vector<int> ord((size_t)nhot_active);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                if (last[(size_t)a] != last[(size_t)b]) return last[(size_t)a] < last[(size_t)b];
                return a < b;
            });
            for (int s : ord) push_back(s, bucket_for(s, slot_g[(size_t)s]));
            ready = true;
        }
    } vlru;
    bool is_iq2_xxs_build() const {
        if (!pack.is_gguf || pack.experts.empty()) return false;
        size_t low_b = 0;
        for (const auto& x : pack.experts) if (x.c1 >= ncx::C_IQ1_S && x.c1 <= ncx::C_IQ2_XXS) ++low_b;
        return low_b * 2 >= pack.experts.size();
    }
    template <class F> void row_ptrs(F f) {
        f(d_emb_raw); f(d_streams); f(d_ids); f(d_emb); f(d_normed); f(d_shortcut); f(d_mixer); f(d_ffn_in); f(d_ffn_out); f(d_shared_out); f(d_routed_out); f(d_shared_inter); f(d_dense_inter);
        f(d_gdp_fused); f(d_gdp_q); f(d_gdp_k); f(d_gdp_v); f(d_gdp_qc); f(d_gdp_kc); f(d_gdp_vc); f(d_gdp_gate); f(d_gdp_decay); f(d_gdp_beta); f(d_gdp_o); f(d_gdp_onorm);
        f(d_dsa_q); f(d_dsa_k); f(d_dsa_v); f(d_dsa_o); f(d_idx_qin); f(d_idx_q); f(d_idx_k); f(d_idx_kn); f(d_idx_w); f(d_idx_topk); f(d_split_o); f(d_split_ml);
        f(d_router); f(d_topk_ids); f(d_topk_wts); f(d_latent); f(d_zroute); f(d_znorm);
        f(xs.zp); f(xs.zh); f(xs.h); f(xs.a); f(xs.y); f(xs.aq); f(xs.as); f(d_final_h); f(d_pairs);
    }
    // sp-pp-pool: the borrowed prefill chunk + deferred prefill experts are measured on Ampere / Ada / Blackwell / Volta / RDNA3 pool cards; Turing / Pascal keep the old prefill unless NCX_PP_CHUNK / NCX_PP_DEFER ask
    bool pp_cls_ok(const char* env) const {
        if (std::getenv(env)) return true;
        return arch.cls == ncx::ArchClass::AMPERE || arch.cls == ncx::ArchClass::ADA || arch.cls == ncx::ArchClass::BW_SMALL || arch.cls == ncx::ArchClass::BW_BIG
               || arch.cls == ncx::ArchClass::VOLTA || arch.cls == ncx::ArchClass::RDNA4 || arch.cls == ncx::ArchClass::RDNA3 || arch.cls == ncx::ArchClass::RDNA2;
    }
    int idx_tile() const {
        if (max_ctx >= 524288) return 8;
        if (max_ctx >= 262144) return 16;
        return IDX_TILE;
    }
    void alloc_row_scratch(size_t T);
    int pp_begin(int n_tokens, int tmax, bool allow_super = false, int force_T = 0, bool multi_slot = false);  // returns the chunk size the caller should use for a prefill of n_tokens rows (Tmax when the borrow is not possible / not useful)
    void pp_end();
    void fetch_experts_batch(const int* gs, const int* slots, int count, cudaStream_t cs);
    bool fetch_experts_batch_packed(const int* gs, const int* slots, int count, int half, cudaStream_t cs);
    void fetch_prefill_readahead_gs(const int* gs, const int* slots, int count, cudaStream_t cs);
    bool prefill_super_chunks(const int* ids, const std::vector<SuperChunk>& chunks, bool want_last_logits,
                              std::vector<std::vector<uint8_t>>* ckpt_blobs = nullptr,
                              const std::function<bool(int, int)>& layer_cb = nullptr);
    void prefill_super(const int* ids, int M_tot, bool want_last_logits);
    void prefill_prompt(const int* ids, int n_tokens, int tmax, bool want_last_logits);
    int* h_cpidx_pin = nullptr;     // pinned CPU-expert pair indices (a pageable cudaMemcpyAsync is synchronous on HIP)
    int32_t* h_ids = nullptr;       // pinned [Tmax*10]
    size_t planned_bytes = 0, used_scratch = 0;
    double plan_total_gib = 0;
    double mtp_gib_plan = 0;     // DMTP-5 block weights + its caches (sp-draft): counted in the plan so the pool leaves room for --dmtp5
    double vision_gib_plan = 0;  // Vision pack VRAM counted in the plan when the encoder runs on the GPU (>= 22 GiB budget)
    bool vision_loaded_gpu = false;  // true once vision weights + cuBLAS handle are already resident on GPU before e.load()
    bool vision_loaded_cpu = false;  // true when CPU vision encoder is loaded; preserves extra host RAM headroom (#10739)
    bool pp_aliasing = false;        // true during pp_begin() arena sizing/carving (T > 8, shortcut_overlap & pp.early are always false)
    bool keep_homeless = false;      // avoid evicting VRAM-only (HOME_PACK) experts while RAM-backed victims exist (#10665)
    bool want_golden = false;
    bool want_hist = false;
    std::vector<ncx::ExpDesc> h_tab_meta;  // per global expert: codecs, flags, w2 offset (base filled per use)
    uint8_t* d_stage = nullptr;
    size_t stage_cap = 0;
    size_t bytes_trunk = 0, bytes_experts = 0, bytes_state = 0;
    int pos = 0;
    std::string taps_dir;

    // scratch
    float* d_streams = nullptr;
    int* d_ids = nullptr;
    bf16 *d_emb = nullptr, *d_normed = nullptr, *d_shortcut = nullptr, *d_mixer = nullptr, *d_ffn_in = nullptr, *d_ffn_out = nullptr,
         *d_shared_out = nullptr, *d_routed_out = nullptr, *d_shared_inter = nullptr, *d_dense_inter = nullptr;
    bf16 *d_gdp_fused = nullptr, *d_gdp_q = nullptr, *d_gdp_k = nullptr, *d_gdp_v = nullptr, *d_gdp_qc = nullptr, *d_gdp_kc = nullptr,
         *d_gdp_vc = nullptr, *d_gdp_gate = nullptr, *d_gdp_decay = nullptr, *d_gdp_beta = nullptr, *d_gdp_o = nullptr, *d_gdp_onorm = nullptr;
    void* d_gdp_wy = nullptr;
    // sp-pp-trunk: tokens per WY-prefill call. The call costs ~0.15 ms of mostly launch / latency per 32-token chunk batch, so a 64-token workspace made a
    // 2048-token chunk 32 calls per GDP layer (20% of the 4090 prefill); a bigger workspace (9.3 MB per 32 tokens) cuts the calls. NCX_WY_SUB=<tokens> overrides.
    int wy_sub() const {
        const int default_cap = (arch_ready && arch.vram_bytes <= (size_t)(8.5 * 1073741824.0)) ? 256 : 512;
        const int cap = std::getenv("NCX_WY_SUB") ? std::atoi(std::getenv("NCX_WY_SUB")) : default_cap;
        const int t = ((std::max(Tmax, 1) + 31) / 32) * 32;
        return std::max(64, std::min(t, ((cap + 31) / 32) * 32));
    }
    size_t gdp_wy_bytes = 0;
    bf16 *d_dsa_q = nullptr, *d_dsa_k = nullptr, *d_dsa_v = nullptr, *d_dsa_o = nullptr, *d_idx_qin = nullptr, *d_idx_q = nullptr,
         *d_idx_k = nullptr, *d_idx_kn = nullptr, *d_idx_w = nullptr;
    float *d_idx_scores = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    size_t idx_scores_elems = 0;
    size_t split_slots_cap = 0, pp_saved_split_slots_cap = 0;
    uint32_t* d_idx_topk_scratch = nullptr;
    int32_t* d_idx_topk = nullptr;
    float* d_router = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_wts = nullptr;
    bf16 *d_latent = nullptr, *d_zroute = nullptr, *d_znorm = nullptr;
    ncx::ExpertScratch xs;
    bf16* d_final_h = nullptr;
    float* d_logits = nullptr;
    int logit_rows = 0;

    // ---- optional per-phase GPU timing (NCX_PROF=1): intervals between event marks attributed to the tag of the later mark
    bool use_graph = std::getenv("NCX_NO_GRAPH") == nullptr;
    bool use_fused = std::getenv("NCX_NO_FUSED") == nullptr;
    bool use_pp = false;  // sp-pp-trunk: INT8 tensor-core prefill GEMM for the S8_K trunk (M >= 9 rows); NCX_PP_TRUNK=0 = the dequant + cuBLAS path
    bool use_pp_dp4a = false, pp_dp4a_x16 = true;
    bool dp4a_ready(int M, int K) const {
        return use_pp_dp4a && M >= 32 && K % 128 == 0 && d_wscratch != nullptr &&
               ncx::pp_dp4a_bytes(M, K, pp_dp4a_x16) <= wscratch_elems * sizeof(bf16);
    }
#if defined(STRATA_USE_HIP)
    bool pp_tile = false;
#else
    bool pp_tile = [] { const char* v = std::getenv("NCX_PP_TILE"); return v ? (std::atoi(v) != 0) : true; }();  // default ON on CUDA: tile oversized M through PP workspace
#endif
    uint8_t* d_row_buf = nullptr;  // single aliased device arena for decode/prefill row scratch
    // CPU compute of pool misses (decode): threads (-1 auto, 0 off), promotion threshold, host buffers
    // decode copy overlap (Ampere class and any pool run): the routed branch is split around the mixer + shared expert so the PCIe copies of the missed experts run on a second stream while the mixer computes
    bool pool_overlap = std::getenv("NCX_POOL_OVERLAP") == nullptr || std::atoi(std::getenv("NCX_POOL_OVERLAP")) != 0;
    bool pool_heat = std::getenv("NCX_POOL_HEAT") != nullptr && std::atoi(std::getenv("NCX_POOL_HEAT")) != 0;  // opt-in heat-density bypass for GPU-copied misses (LRU + async_promo measured faster on 3070 & 5080)
    bool async_promo = std::getenv("NCX_ASYNC_PROMO") == nullptr || std::atoi(std::getenv("NCX_ASYNC_PROMO")) != 0;  // Qwen-Flash-Next style: compute misses on CPU in place, promote hot misses asynchronously on stc
    int heat_rows = 0;
    int cpu_max_pinned = 0, cpu_max_pageable = 4, promo_budget = 2;
    float admit_margin = std::getenv("NCX_ADMIT_MARGIN") ? (float)std::atof(std::getenv("NCX_ADMIT_MARGIN")) : 1.00f;
    std::vector<cudaEvent_t> ev_promo;
    std::vector<char> promo_pending;
    std::vector<uint64_t> slot_promo_gen;
    uint64_t promo_gen = 1;
    bool pool_fuse = std::getenv("NCX_POOL_FUSE") == nullptr || std::atoi(std::getenv("NCX_POOL_FUSE")) != 0;
    cudaStream_t stc = nullptr;
    cudaEvent_t ev_copy = nullptr, ev_ids = nullptr;
    cudaEvent_t ev_cp[2] = {}, ev_comp[2] = {};  // prefill pipeline: copy of group i+1 overlaps the compute of group i
    struct PoolPending { std::vector<std::vector<int>> by_e; std::vector<int> touched, grp, cpair, res_list, tmp_scratch; std::vector<ncx::NcxCpuExpertJob> cjobs; int base_g = 0; bool active = false; bool early = false; bool redo = false; } pp;
    std::unique_ptr<ncx::NcxCpuExpertPool> cpool;
    // two-GPU expert parallelism (ncx_peer): peer_dev >= 0 splits the routed experts over device 0 and peer_dev
    std::unique_ptr<ncx::PeerExperts> peer;
    int peer_dev = -1;
    bool peer_staged = false, peer_pool = false;
    std::vector<uint8_t> peer_own1;
    int peer_expert_count = 0;
    double peer_share0 = -1, vram_cap1_gib = 0;
    void setup_experts_peer();
    bool ensure_kv_for(int tokens, int slot = -1);
    void clear_slot(int slot);
    void shrink_hot_pool_for_kv(size_t want_free);
    void restore_hot_pool_after_kv();
    void trim_slot(int i, int keep = 0, bool restore = true);
    int cpu_threads = -1, cpu_admit = 3;
    double link_gbs = 0;  // measured pinned H2D bandwidth at load (CPU-expert policy, nc-vast)
    double cpu_calib_ratio = std::getenv("NCX_CPU_CALIB_RATIO") ? std::atof(std::getenv("NCX_CPU_CALIB_RATIO")) : 1.0;
    bool cpu_calib = false;  // sp-itl: fast link, CPU experts kept only if the timed CPU path beats the copy path
    std::vector<uint16_t> h_lat;
    std::vector<float> h_zf, h_ycpu;
    float* d_ycpu = nullptr;
    float* h_ycpu_m = nullptr;   // sp-moe: mapped pinned CPU-expert output / pair index of decode steps (T <= 6), read by the scatter kernel in place
    float* d_ycpu_m = nullptr;
    int* h_cpidx_m = nullptr;
    int* d_cpidx_m = nullptr;
    bool cpu_mapped = std::getenv("NCX_CPU_MAPPED") == nullptr || std::atoi(std::getenv("NCX_CPU_MAPPED")) != 0;
    int* d_cpidx = nullptr;
    ncx::ArchInfo arch;
    ncx::ArchConfig acfg;
    bool arch_ready = false;
    bool img_active = false;
    std::vector<uint16_t> img_emb;  // [img_count, 3072] bf16 rows from the vision encoder
    size_t img_count = 0, img_next = 0;
    std::vector<std::pair<uint64_t, cudaGraphExec_t>> seg_graphs;
    int32_t* d_amax_id = nullptr;
    float* d_amax_val = nullptr;
    cudaEvent_t ev_emb_done = nullptr;
    bool emb_inflight = false;
    void* d_cublas_ws = nullptr;
    int argmax_row0(int row = 0) {
        nc_argmax_f32(d_logits + (size_t)row * VOCAB, VOCAB, d_amax_id, d_amax_val, st);
        int32_t r = 0;
        CK(cudaMemcpyAsync(&r, d_amax_id, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return (int)r;
    }
    bool prof = false;
    long w_pairs = 0, w_uniq = 0;  // sp-moe: pairs and distinct experts of decode windows (T = 2..8)
    double ht_sync = 0, ht_host = 0;
    long ht_n = 0;
    std::vector<cudaEvent_t> pev;
    std::vector<std::string> ptag;
    size_t pn = 0;
    std::vector<std::pair<std::string, double>> pacc;
    bool err_trace = std::getenv("NCX_ERR_TRACE") != nullptr;
    double hp_sync = 0, hp_logic = 0;  // host seconds in the per-layer pool sync (GPU work + D2H wait) and in the pool bookkeeping/copy issue (NCX_PROF)
    void pmark(const char* tag) {
        if (err_trace) {
            // NCX_ERR_TRACE=1: name the first phase after which the runtime reports an error (launch configuration errors are sticky)
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) std::fprintf(stderr, "[ncx] runtime error before mark '%s' (pos %d): %s\n", tag, pos, cudaGetErrorString(e));
        }
        if (!prof) return;
        if (pev.size() <= pn) { cudaEvent_t e; CK(cudaEventCreate(&e)); pev.push_back(e); ptag.emplace_back(); }
        CK(cudaEventRecord(pev[pn], st));
        ptag[pn] = tag;
        ++pn;
    }
    void pflush() {
        if (!prof || pn == 0) return;
        CK(cudaStreamSynchronize(st));
        for (size_t i = 1; i < pn; ++i) {
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, pev[i - 1], pev[i]));
            bool f = false;
            for (auto& a : pacc) if (a.first == ptag[i]) { a.second += ms; f = true; break; }
            if (!f) pacc.emplace_back(ptag[i], (double)ms);
        }
        pn = 0;
    }
    void pprint(int ntok) {
        if (!prof) return;
        double tot = 0;
        for (auto& a : pacc) tot += a.second;
        for (auto& a : pacc) std::fprintf(stderr, "[prof] %-14s %8.3f ms/token (%4.1f%%)\n", a.first.c_str(), a.second / ntok, 100.0 * a.second / tot);
        std::fprintf(stderr, "[prof] total GPU-timed %.3f ms/token\n", tot / ntok);
        if (w_pairs) std::fprintf(stderr, "[prof] windows: %ld pairs, %ld distinct experts (%.1f%% shared)\n", w_pairs, w_uniq, 100.0 * (1.0 - (double)w_uniq / (double)w_pairs));
        if (ht_n) std::fprintf(stderr, "[prof] pool layer step: D2H + sync wait for the router %.1f us, host work after the sync %.1f us (%ld steps)\n", 1e6 * ht_sync / ht_n, 1e6 * ht_host / ht_n, ht_n);
    }

    // sp-pp-pool: dmode 1 = count the bytes of the allocations (arena_used), 2 = carve them from the borrowed arena (d_arena), 0 = cudaMalloc
    int dmode = 0;
    uint8_t* d_arena = nullptr;
    size_t arena_used = 0, arena_cap = 0;
    template <typename T>
    T* dalloc(size_t n, size_t* acct = nullptr) {
        if (dmode) {
            const size_t b = (n * sizeof(T) + 255) & ~(size_t)255;
            void* q = nullptr;
            if (dmode == 2) {
                if (arena_used + b > arena_cap) { std::fprintf(stderr, "[pp-pool] arena overflow (%zu + %zu > %zu)\n", arena_used, b, arena_cap); std::exit(2); }
                q = d_arena + arena_used;
            }
            arena_used += b;
            return (T*)q;
        }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc %.2f MiB failed: %s\n", n * sizeof(T) / 1048576.0, cudaGetErrorString(e));
            std::exit(2);
        }
        if (acct) *acct += n * sizeof(T);
        return (T*)p;
    }

    // KV buffers: plain device memory, or (HIP, VMM available, NCX_ELASTIC_KV=1) a reserved address range whose physical memory follows the context
#if defined(STRATA_USE_HIP)
    std::vector<ncx::ElasticBuf> ekv;
    std::vector<size_t> ekv_bpt;  // bytes per token of each elastic buffer
    bool elastic_kv = false;
    size_t ekv_logged = 0;
#endif
    uint8_t* kv_alloc_bytes(size_t total_bytes, size_t per_token_bytes, size_t* acct) {
#if defined(STRATA_USE_HIP)
        if (elastic_kv) {
            ncx::ElasticBuf b;
            if (b.reserve(0, total_bytes)) {
                *acct += total_bytes;
                ekv_bpt.push_back(per_token_bytes);
                ekv.push_back(b);
                if (std::getenv("NCX_EKV_LOG")) std::fprintf(stderr, "[ekv] buffer %zu base %p reserved %zu\n", ekv.size() - 1, (void*)b.base(), b.reserved_bytes());
                return reinterpret_cast<uint8_t*>(b.base());
            }
            std::fprintf(stderr, "[ncx] elastic KV reserve failed, falling back to plain allocations\n");
            elastic_kv = false;
        }
#endif
        (void)per_token_bytes;
        uint8_t* pk = dalloc<uint8_t>(total_bytes, acct);
        if (const char* kf = std::getenv("NCX_KV_FILL")) CK(cudaMemset(pk, std::atoi(kf), total_bytes));
        return pk;
    }
    bf16* kv_alloc(size_t n, int per_token_elems, size_t* acct) {
        return reinterpret_cast<bf16*>(kv_alloc_bytes(n * sizeof(bf16), (size_t)per_token_elems * sizeof(bf16), acct));
    }
    void kv_ensure(int upto) {
#if defined(STRATA_USE_HIP)
        if (!elastic_kv) return;
        // the attention / indexer kernels read whole split-KV tiles past the last valid position (masked): map a margin of rows (4096-row rounding + 8192), never past the reserved range
        const int upto_m = std::min(max_ctx, ((upto + 4095) / 4096) * 4096 + 8192);
        for (size_t i = 0; i < ekv.size(); ++i) {
            if (!ekv[i].ensure(std::min((size_t)upto_m * ekv_bpt[i], ekv[i].reserved_bytes()))) { std::fprintf(stderr, "elastic KV: cannot map memory for %d tokens\n", upto_m); std::exit(2); }
        }
        size_t tot = 0;
        for (auto& b : ekv) tot += b.mapped_bytes();
        if (tot >= ekv_logged + (256u << 20)) {
            ekv_logged = tot;
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[kv] ctx %d: KV mapped %.3f GiB, GPU used %.2f GiB\n", upto, tot / 1073741824.0, (tb - fb) / 1073741824.0);
        }
#else
        (void)upto;
#endif
    }
    void kv_trim() {
#if defined(STRATA_USE_HIP)
        if (!elastic_kv) return;
        size_t tot = 0;
        for (auto& b : ekv) tot += b.mapped_bytes();
        for (auto& b : ekv) b.trim(0);
        if (tot) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[kv] reset: KV unmapped %.3f GiB, GPU used %.2f GiB\n", tot / 1073741824.0, (tb - fb) / 1073741824.0);
        }
        ekv_logged = 0;
#endif
    }

    const ncx::Tensor* tensor(const std::string& n) {
        if (auto* t = P->find(n)) return t;
        if (auto* t = P->find("model." + n)) return t;
        return nullptr;
    }
    const ncx::Tensor* need(const std::string& n) {
        auto* t = tensor(n);
        if (!t) {
            std::fprintf(stderr, "missing tensor %s in pack\n", n.c_str());
            std::exit(3);
        }
        return t;
    }

    // CPU-expert pair indices -> device through a pinned ring slot (a pageable cudaMemcpyAsync is synchronous on HIP)
    void copy_cpidx(const std::vector<int>& v) {
        // the host waits for the router ids of every layer, so the previous layer's copy has run by now (same argument as the table ring in pool_group)
        std::memcpy(h_cpidx_pin, v.data(), v.size() * 4);
        CK(cudaMemcpyAsync(d_cpidx, h_cpidx_pin, v.size() * 4, cudaMemcpyHostToDevice, st));
    }

    void ensure_stage(size_t n) {
        if (n <= stage_cap) return;
        if (d_stage) CK(cudaFree(d_stage));
        CK(cudaMalloc(&d_stage, n));
        stage_cap = n;
    }

    // tensor -> BF16 [N,K] on the GPU (decoding + inverse FWHT128 when the pack says so)
    bf16* up_bf16(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K) {
            std::fprintf(stderr, "tensor %s has %lld elems, expected %lld x %lld\n", name.c_str(), (long long)t->numel(), (long long)N, (long long)K);
            std::exit(3);
        }
        bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N * K));
            const float* f = (const float*)src;
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        } else {
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, src, t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_decode_bf16(t->code, d_stage, (int)N, (int)K, t->fwht, d_e8p, d, st);
            CK(cudaStreamSynchronize(st));
        }
        return d;
    }
    float* up_f32(const std::string& name, int64_t n) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != n || t->code != ncx::C_F32) {
            std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n);
            std::exit(3);
        }
        float* d = dalloc<float>((size_t)n, &bytes_trunk);
        CK(cudaMemcpy(d, P->ptr(*t), (size_t)n * 4, cudaMemcpyHostToDevice));
        return d;
    }

    // trunk linear: S8_K / S4_K / S3_K / MXFP4 / GGUF IQ* stay quantized on the GPU (no BF16 expansion), anything else -> BF16
    QLin up_q(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        if (ncx::code_is_gguf_iq(t->code) && (K % 256) == 0) {
            if (t->numel() != N * K) {
                std::fprintf(stderr, "tensor %s: bad shape for GGUF IQ trunk path\n", name.c_str());
                std::exit(3);
            }
#if defined(STRATA_USE_HIP)
            // Hardware A/B (R9700 RDNA4 + Strix Halo RDNA3.5): compressed native IQ* beats R4 on bandwidth-bound decode
            // (R9700 93.9 vs 92.0 tok/s, Strix Halo 48.9/847.6 vs 48.4/842.7); keep lossless R4 opt-in via NCX_HIP_R4=1|2.
            static const int r4_env = std::getenv("NCX_HIP_R4") ? std::atoi(std::getenv("NCX_HIP_R4")) : 0;
            const int r4c = ncx::hip_r4_code_for_iq(t->code);
            const bool want_trunk_r4 = (r4c != 0) && (r4_env >= 1);
            if (want_trunk_r4) {
                const int64_t n_sb = (N * K) >> 8;
                const size_t r4_bytes = (size_t)n_sb * 144u;
                w.code = r4c;
                w.fwht = false;
                w.raw = dalloc<uint8_t>(r4_bytes, &bytes_trunk);
                ensure_stage((size_t)t->bytes);
                CK(cudaMemcpy(d_stage, P->ptr(*t), (size_t)t->bytes, cudaMemcpyHostToDevice));
                ncx::launch_repack_iq_to_r4_hip(t->code, d_stage, w.raw, n_sb, st);
                CK(cudaStreamSynchronize(st));
                if (name.find("layers.") == 0 || name == "output.weight")
                    wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
                return w;
            }
            w.code = t->code;
            w.fwht = false;
            w.raw = dalloc<uint8_t>((size_t)t->bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, P->ptr(*t), (size_t)t->bytes, cudaMemcpyHostToDevice));
#else
            const char* r4e = std::getenv("NCX_R4_TRUNK");
            const double eff_vram_gib = (vram_cap_gib > 0.0)
                ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
                : (double)arch.vram_bytes / 1073741824.0;
            const bool auto_r4_off = !arch.integrated && eff_vram_gib <= 16.5 && is_iq2_xxs_build();
            const bool r4_trunk = r4e ? (std::atoi(r4e) != 0) : !auto_r4_off;
            const uint8_t r4c = r4_trunk ? ncx::r4_code_for(t->code) : 0;
            w.fwht = false;
            if (r4c != 0) {
                const size_t nsb = (size_t)(N * K / 256);
                w.code = r4c;
                w.raw = dalloc<uint8_t>(nsb * 144u, &bytes_trunk);
                ensure_stage(t->bytes);
                CK(cudaMemcpy(d_stage, P->ptr(*t), (size_t)t->bytes, cudaMemcpyHostToDevice));
                ncx::launch_repack_iq_to_r4(t->code, d_stage, w.raw, nsb, st);
                CK(cudaStreamSynchronize(st));
            } else {
                w.code = t->code;
                w.raw = dalloc<uint8_t>((size_t)t->bytes, &bytes_trunk);
                CK(cudaMemcpy(w.raw, P->ptr(*t), (size_t)t->bytes, cudaMemcpyHostToDevice));
            }
#endif
            if (name.find("layers.") == 0 || name == "output.weight")
                wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
            return w;
        }
        const bool ok_qsub = (t->code == ncx::C_S4_K || t->code == ncx::C_S3_K || t->code == ncx::C_MXFP4);
        if ((t->code != ncx::C_S8_K && !ok_qsub) || (K % 512) != 0) {
            w.bf = up_bf16(name, N, K);
            return w;
        }
        if (t->numel() != N * K || K % 512) {
            std::fprintf(stderr, "tensor %s: bad shape for the quantized trunk path\n", name.c_str());
            std::exit(3);
        }
        w.code = t->code;
        w.fwht = (t->code == ncx::C_MXFP4) ? false : t->fwht;
        if (t->code == ncx::C_S8_K) {
            w.q = dalloc<int8_t>((size_t)(N * K), &bytes_trunk);
            w.sc = dalloc<float>((size_t)(N * K / 64), &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s8(d_stage, (size_t)(N * K / 256), w.q, w.sc, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_S4_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 2), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s4(d_stage, nsb, w.raw, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_S3_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 4), &bytes_trunk);
            w.hi = dalloc<uint8_t>((size_t)(N * K / 8), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s3(d_stage, nsb, w.raw, w.hi, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_MXFP4) {
            const size_t wb = (size_t)(N * K / 2), sb = (size_t)(N * K / 32);
            w.raw = dalloc<uint8_t>(wb, &bytes_trunk);
            w.hi = dalloc<uint8_t>(sb, &bytes_trunk);
            const uint8_t* src = P->ptr(*t);
            CK(cudaMemcpy(w.raw, src, wb, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(w.hi, src + wb, sb, cudaMemcpyHostToDevice));
        }
        if (name.find("layers.") == 0 || name == "output.weight") wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
        return w;
    }

    // Prefill can reuse the Q8 dequant buffer for FP32 cuBLAS on pre-Volta CUDA (PR #10399).
    // Keep the original stream handle: overlap code swaps st with st2 or st3.
#if !defined(STRATA_USE_HIP)
    cudaStream_t bf16_f32_stream = nullptr;
#endif
    bf16* bf16_f32_scratch(const bf16* w, int M, int N, int K, bool need_c) const {
#if !defined(STRATA_USE_HIP)
        if (M > 8 && bf16_f32_stream && st == bf16_f32_stream && st != st2 && st != st3 && d_wscratch && w != d_wscratch) {
            const size_t floats = (size_t)N * K + (size_t)M * K + (need_c ? (size_t)M * N : 0);
            if (floats <= wscratch_elems / (sizeof(float) / sizeof(bf16))) return d_wscratch;
        }
#else
        (void)w; (void)M; (void)N; (void)K; (void)need_c;
#endif
        return nullptr;
    }
#if !defined(STRATA_USE_HIP)
    // With split K, changing the number of prompt rows can change how partial
    // dot products are rounded, even for token zero. Exclude all such reductions
    // for reproducibility runs. The layouts describe W^T X in column-major order.
    void prefill_projection(const bf16* x, const bf16* w, void* y, cudaDataType_t out, int M, int N, int K) {
        cublasLtMatrixLayoutOpaque_t weights, input, output;
        cublasLtMatmulDescOpaque_t op;
        cublasLtMatmulPreferenceOpaque_t pref;
        cublasLtMatmulHeuristicResult_t plan;
        const cublasOperation_t transpose = CUBLAS_OP_T;
        const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        const float one = 1.f, zero = 0.f;
        int count = 0;
        auto check = [&](cublasStatus_t status) {
            if (status != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "[ncx] no-split prefill failed (M=%d N=%d K=%d, cuBLASLt status %d)\n", M, N, K, (int)status);
                std::exit(2);
            }
        };
        check(cublasLtMatrixLayoutInit(&weights, CUDA_R_16BF, K, N, K));
        check(cublasLtMatrixLayoutInit(&input, CUDA_R_16BF, K, M, K));
        check(cublasLtMatrixLayoutInit(&output, out, N, M, N));
        check(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        check(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
        check(cublasLtMatmulPreferenceInit(&pref));
        check(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
        check(cublasLtMatmulAlgoGetHeuristic(prefill_lt, &op, &weights, &input, &output, &output, &pref, 1, &plan, &count));
        if (!count) check(CUBLAS_STATUS_NOT_SUPPORTED);
        check(cublasLtMatmul(prefill_lt, &op, &one, w, &weights, x, &input, &zero, y, &output, y, &output,
                             &plan.algo, nullptr, 0, st));
    }
#endif
    // sp-bf16fp16: reuse the 108 MiB prefill weight buffer as an FP16 conversion scratch
    // so raw BF16 matrices (DSA wk/wv/idx_wk and shared/dense gate-up-down) run on cuBLAS
    // FP16 tensor cores instead of the slower 64x64 WMMA loop. Opt-in for parity testing.
    bf16* bf16_f16_scratch(const bf16* w, int M, int N, int K) const {
#if !defined(STRATA_USE_HIP)
        static const bool bf16_f16_env = std::getenv("NCX_BF16_F16") && std::atoi(std::getenv("NCX_BF16_F16")) != 0;
        if (M > 8 && bf16_f16_env && f16tc && d_wscratch && w != d_wscratch && st != st2 && st != st3) {
            const size_t halves = (size_t)N * K + (size_t)M * K + (size_t)M * N;
            if (halves <= wscratch_elems) return d_wscratch;
        }
#else
        (void)w; (void)M; (void)N; (void)K;
#endif
        return nullptr;
    }
    template<class Out>
    void bf16_linear(const bf16* x, const bf16* w, Out* y, int M, int N, int K) {
#if !defined(STRATA_USE_HIP)
        if (prefill_lt && M > 8)
            return prefill_projection(x, w, y, std::is_same_v<Out, float> ? CUDA_R_32F : CUDA_R_16BF, M, N, K);
#endif
        if constexpr (std::is_same_v<Out, float>)
            nc_bf16_linear_f32(cb, x, w, y, M, N, K, st, bf16_f32_scratch(w, M, N, K, false));
        else
            nc_bf16_linear(cb, x, w, y, M, N, K, st,
                           bf16_f16_scratch(w, M, N, K) ? bf16_f16_scratch(w, M, N, K) : bf16_f32_scratch(w, M, N, K, true));
    }

    // sp-pp-old: sm_70 / sm_75 have no BF16 / TF32 tensor cores and nc_bf16_linear without its sm_75 scratch loops 4-row GEMVs over the whole weight
    // matrix. Prefill rows (M > 8) of the trunk run on FP16 tensor cores instead: weights dequantised to FP16, activations bf16 -> fp16, FP32 accumulate.
    bool f16tc = false;             // NVIDIA sm_70 / sm_75, NCX_F16_TRUNK=0 turns it off
    __half* d_a16 = nullptr;        // [Tmax, 12288] activation rows as FP16
    float* d_c32 = nullptr;         // GEMM tile of the output (FP32), sliced over N when M * N does not fit
    size_t c32_elems = 0;
    bool trunk_f16(const QLin& w, const bf16* x, int M, bf16* yb, float* yf, void* wscr) {
#if defined(STRATA_USE_HIP)
        (void)w; (void)x; (void)M; (void)yb; (void)yf; (void)wscr;
        return false;
#else
        const bool sup = d_sup_mcap > 0;
        __half* a16 = sup ? d_sup_a16 : (xs.a ? reinterpret_cast<__half*>(xs.a) : d_a16);
        float* c32 = sup ? d_sup_c32 : (xs.h ? xs.h : d_c32);
        const size_t c32_cap = sup ? d_sup_c32_elems : (xs.h ? (size_t)Tcap * TOPK * IDIM : c32_elems);
        const int mcap = sup ? d_sup_mcap : Tcap;
        if (!f16tc || !a16 || !c32 || !wscr || M > mcap || w.K > 12288 || (w.K & 7)) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        static const bool trunk_dbg = std::getenv("NCX_TRUNK_DBG") != nullptr;
        if (trunk_dbg) std::fprintf(stderr, "[trunk-dbg] M=%d N=%d K=%d yb=%d\n", M, w.N, w.K, yb ? 1 : 0);
        if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st);
        else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, w16, st);
        else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st);
        static const bool qprof = std::getenv("NCX_QLIN_PROF") != nullptr;
        static int qpc = 0;
        const bool qp = qprof && qpc < 14;
        cudaEvent_t qe[5] = {};
        if (qp) { for (auto& e : qe) cudaEventCreate(&e); cudaEventRecord(qe[0], st); }
        ncx::launch_bf16_to_h(x, a16, (size_t)M * w.K, st);
        if (qp) cudaEventRecord(qe[1], st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        const int nsl = (int)std::min<size_t>((size_t)w.N, (c32_cap / (size_t)M) & ~(size_t)7);
        int nslc = 0;
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, M, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, a16, CUDA_R_16F, w.K, &zero,
                                                  c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
            if (qp && nslc == 0) { cudaEventRecord(qe[2], st); ++nslc; }
            if (yb) ncx::launch_slice_out_bf16(c32, M, nn, w.N, n0, yb, st);
            else ncx::launch_slice_out_f32(c32, M, nn, w.N, n0, yf, st);
        }
        if (qp) {
            cudaEventRecord(qe[3], st); cudaEventSynchronize(qe[3]);
            float t[3]; cudaEventElapsedTime(&t[0], qe[0], qe[1]); cudaEventElapsedTime(&t[1], qe[1], qe[2]); cudaEventElapsedTime(&t[2], qe[2], qe[3]);
            std::fprintf(stderr, "[qlin-prof] #%d M=%d N=%d K=%d nsl=%d gemm_slices=%d a16 %.3f first_gemm+slice %.3f rest %.3f ms\n", qpc, M, w.N, w.K, nsl, (w.N+nsl-1)/nsl, t[0], t[1], t[2]);
            for (auto& e : qe) cudaEventDestroy(e); ++qpc;
        }
        return true;
#endif
    }
    // NCX_PP_TILE=1 (default ON on CUDA): reuse the PP workspace for oversized M via row tiling; same-stream launches serialize each tile.
    bool qlin_pp_tile(const QLin& w, const bf16* x, int M, bf16* y, bool act) {
        if (!pp_tile || w.bf || !use_pp || M < 9) return false;
        const int rows = ncx::pp_trunk_tile_rows(M, w.K);
        if (!rows) return false;
        for (int row0 = 0; row0 < M;) {
            const int m = std::min(rows, M - row0);
            if (w.is_qsub())
                ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x + (size_t)row0 * w.K, m, w.N, w.K, w.fwht, act, CLAMP, y + (size_t)row0 * w.N, st);
            else
                ncx::launch_pp_gemm_bf16(w.q, w.sc, x + (size_t)row0 * w.K, m, w.N, w.K, w.fwht, act, CLAMP, y + (size_t)row0 * w.N, st);
            row0 += m;
        }
        return true;
    }
    // y[M,N] (bf16) = W x[M,K]
    void qlin(const QLin& w, const bf16* x, int M, bf16* y) {
        if (w.bf) { bf16_linear(x, w.bf, y, M, w.N, w.K); return; }
        if (w.is_iq()) {
            if (M <= 8) { ncx::launch_gemv_iq_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st); return; }
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) return;
            ncx::launch_decode_bf16(w.code, w.raw, w.N, w.K, false, nullptr, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
            return;
        }
        if (w.is_qsub()) {
            if (M <= 8) { ncx::launch_gemv_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
            if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
            if (qlin_pp_tile(w, x, M, y, false)) return;
#if defined(STRATA_USE_HIP)
            if (w.code == ncx::C_S4_K && ncx::launch_gemm_q4_wmma_bf16(w.raw, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st)) return;
#endif
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) return;
            ncx::launch_dequant_qsub(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
            return;
        }
        if (w.q && dp4a_ready(M, w.K)) {
            ncx::launch_pp_dp4a_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, pp_dp4a_x16, d_wscratch, st);
            return;
        }
        if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (qlin_pp_tile(w, x, M, y, false)) return;
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M <= 8) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
        } else if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) {
        } else {
#if defined(STRATA_USE_HIP)
            if (ncx::launch_gemm_q8_wmma_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st)) return;  // f16 WMMA straight from the int8 weights (no bf16 copy of the matrix)
#endif
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
        }
    }
    // y = W relu2(x): the activation of the shared / dense expert middle layer fused into the GEMV when possible
    void qlin_act(const QLin& w, bf16* x, int M, bf16* y) {
        if (w.is_iq()) {
            if (M <= 8) { ncx::launch_gemv_iq_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st); return; }
            nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
            qlin(w, x, M, y);
            return;
        }
        if (w.is_qsub()) {
            if (M <= 8) { ncx::launch_gemv_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
            if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
            if (qlin_pp_tile(w, x, M, y, true)) return;
#if defined(STRATA_USE_HIP)
            if (w.code == ncx::C_S4_K && ncx::launch_gemm_q4_wmma_bf16(w.raw, w.sd, w.su, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st)) return;
#endif
            nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
            qlin(w, x, M, y);
            return;
        }
        if (w.q && dp4a_ready(M, w.K)) {
            ncx::launch_pp_dp4a_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, pp_dp4a_x16, d_wscratch, st);
            return;
        }
        if (!w.bf && use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (qlin_pp_tile(w, x, M, y, true)) return;
        if (!w.bf && M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M >= 1 && M <= 8) {  // nc-fastmtp: window rows take the single-row GEMV's arithmetic (relu^2 in float, no bf16 round trip)
            ncx::launch_xprep_act(x, M, w.K, w.fwht, CLAMP, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
#if defined(STRATA_USE_HIP)
        if (!w.bf && M > 8 && ncx::launch_gemm_q8_wmma_act_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, CLAMP, y, st)) return;
#endif
        nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
        qlin(w, x, M, y);
    }
    // sp-trunk: y = W [relu2] x, then the residual write of the wide streams (nc_wide_write). For one row the write is fused into the GEMV epilogue
    // (same per-element arithmetic, so the tokens are bit-identical); otherwise y goes to ybuf and nc_wide_write runs as before.
    // extra: optional second update row (the routed branch output), added to y in float.
    cudaStream_t stp = nullptr;  // sp-trunk: side stream of the L2 warm-up (next layer's weights are read while this layer's chain runs)
    cudaEvent_t ev_pf = nullptr, ev_pfj = nullptr;
    unsigned* d_pf_sink = nullptr;
    bool use_pf = false;
    int pf_blocks = 188;
    size_t pf_min = 0;
    int pf_mode = 0;
    bool pf_env_mode = false, pf_env_blocks = false;
    bool pf_pending = false;
    cudaEvent_t ev_rd = nullptr;  // the routed branch has read the wide streams (the mixer branch may update them)
    bool use_fuse2 = std::getenv("NCX_FUSE2") != nullptr && std::atoi(std::getenv("NCX_FUSE2")) != 0;  // fused route/up/epilogue kernels: off by default (tokens differ from the unfused path, gain < 1%)
    bool fuse_decode_ok(int T) const { return T == 1 && use_fuse2 && !sub_cb && !peer && !acfg.trunk_dp; }
    void qlin_write(const QLin& w, bf16* x, int T, bool act, const float* wp, const float* rp, bf16* ybuf, const bf16* extra) {
        if (!pack.is_gguf && !w.bf && !w.is_qsub() && !w.is_iq() && fuse_decode_ok(T) && use_fused && ncx::gemv_fused_supported(w.K) && w.N == H) {
            ncx::WrArgs wr;
            wr.streams = d_streams; wr.wp = wp; wr.rp = rp; wr.extra = extra; wr.mf = MAX_FORGET;
            ncx::launch_gemv_q8f_write(w.q, w.sc, x, w.N, w.K, w.fwht, act, CLAMP, wr, st);
            return;
        }
        if (act) qlin_act(w, x, T, ybuf); else qlin(w, x, T, ybuf);
        if (extra) nc_wide_write(d_streams, extra, ybuf, wp, rp, MAX_FORGET, T, H, R, st, pack.is_gguf);
        else nc_wide_write(d_streams, ybuf, nullptr, wp, rp, MAX_FORGET, T, H, R, st, pack.is_gguf);
    }
    // y[M,N] (float) = W x[M,K]
    void qlin_f32(const QLin& w, const bf16* x, int M, float* y) {
        if (w.bf) { bf16_linear(x, w.bf, y, M, w.N, w.K); return; }
        if (w.is_iq()) {
            if (M <= 8) { ncx::launch_gemv_iq_f32(w.code, w.raw, x, M, w.N, w.K, y, st); return; }
            constexpr int NCH = 32768;
            if (!d_lm_scratch) {
                if (cudaMalloc(&d_lm_scratch, (size_t)NCH * w.K * 2) != cudaSuccess ||
                    cudaMalloc(&d_lm_tmp, (size_t)std::max(M, logit_rows) * NCH * 4) != cudaSuccess) {
                    if (d_lm_scratch) { cudaFree(d_lm_scratch); d_lm_scratch = nullptr; }
                    if (d_lm_tmp) { cudaFree(d_lm_tmp); d_lm_tmp = nullptr; }
                    (void)cudaGetLastError();
                }
            }
            if (d_lm_scratch && d_lm_tmp) {
                const size_t rb = (size_t)ncx::matrix_bytes(w.code, 1, (uint64_t)w.K);
                for (int n0 = 0; n0 < w.N; n0 += NCH) {
                    const int nn = std::min(NCH, w.N - n0);
                    ncx::launch_decode_bf16(w.code, w.raw + (size_t)n0 * rb, nn, w.K, false, nullptr, d_lm_scratch, st);
                    bf16_linear(x, d_lm_scratch, d_lm_tmp, M, nn, w.K);
                    CK(cudaMemcpy2DAsync(y + n0, (size_t)w.N * 4, d_lm_tmp, (size_t)nn * 4, (size_t)nn * 4, (size_t)M, cudaMemcpyDeviceToDevice, st));
                }
            } else {
                for (int r0 = 0; r0 < M; r0 += 8) {
                    const int mm = std::min(8, M - r0);
                    ncx::launch_gemv_iq_f32(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, y + (size_t)r0 * w.N, st);
                }
            }
            return;
        }
        if (w.is_qsub()) {
            if (M <= 8) { ncx::launch_gemv_qsub_f32(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, y, st); return; }
            if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_qsub_f32(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, y, st); return; }
#if defined(STRATA_USE_HIP)
            if (w.code == ncx::C_S4_K && ncx::launch_gemm_q4_wmma_f32(w.raw, w.sd, w.su, x, M, w.N, w.K, w.fwht, y, st)) return;
            const bool sliced = true;
#else
            const bool sliced = !tier.full;
#endif
            if (sliced) {
                constexpr int NCH = 32768;
                if (!d_lm_scratch) {
                    if (cudaMalloc(&d_lm_scratch, (size_t)NCH * w.K * 2) != cudaSuccess ||
                        cudaMalloc(&d_lm_tmp, (size_t)std::max(M, logit_rows) * NCH * 4) != cudaSuccess) {
                        if (d_lm_scratch) { cudaFree(d_lm_scratch); d_lm_scratch = nullptr; }
                        if (d_lm_tmp) { cudaFree(d_lm_tmp); d_lm_tmp = nullptr; }
                        (void)cudaGetLastError();
                    }
                }
                if (d_lm_scratch && d_lm_tmp) {
                    for (int n0 = 0; n0 < w.N; n0 += NCH) {
                        const int nn = std::min(NCH, w.N - n0);
                        const uint8_t* rp = w.raw + (w.code == ncx::C_S3_K ? (size_t)n0 * (w.K / 4) : (size_t)n0 * (w.K / 2));
                        const uint8_t* hp = w.hi ? (w.hi + (w.code == ncx::C_S3_K ? (size_t)n0 * (w.K / 8) : (size_t)n0 * (w.K / 32))) : nullptr;
                        const uint16_t* sdp = w.sd ? (w.sd + (size_t)n0 * (w.K / 256)) : nullptr;
                        const uint32_t* sup = w.su ? (w.su + (size_t)n0 * (w.K / 256)) : nullptr;
                        ncx::launch_dequant_qsub(w.code, rp, hp, sdp, sup, nn, w.K, w.fwht, d_lm_scratch, st);
                        bf16_linear(x, d_lm_scratch, d_lm_tmp, M, nn, w.K);
                        CK(cudaMemcpy2DAsync(y + n0, (size_t)w.N * 4, d_lm_tmp, (size_t)nn * 4, (size_t)nn * 4, (size_t)M, cudaMemcpyDeviceToDevice, st));
                    }
                } else {
                    for (int r0 = 0; r0 < M; r0 += 8) {
                        const int mm = std::min(8, M - r0);
                        qlin_f32(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
                    }
                }
            } else {
                if (!d_lm_scratch) CK(cudaMalloc(&d_lm_scratch, (size_t)w.N * w.K * 2));
                ncx::launch_dequant_qsub(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, d_lm_scratch, st);
                bf16_linear(x, d_lm_scratch, y, M, w.N, w.K);
            }
            return;
        }
        if (w.q && dp4a_ready(M, w.K)) {
            ncx::launch_pp_dp4a_gemm_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, pp_dp4a_x16, d_wscratch, st);
            return;
        }
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st); return; }
        static const bool head_split = std::getenv("NCX_HEAD_SPLIT") != nullptr && std::atoi(std::getenv("NCX_HEAD_SPLIT")) != 0;
        if (M == 1 && w.N >= 65536 && head_split) {  // sp-trunk: the LM head prepares x once (the fused kernel repeats the prologue in each of its 32768 blocks)
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_f32(w.q, w.sc, x, w.N, w.K, w.fwht, y, st); return; }
        if (M <= 8) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
        } else {
#if defined(STRATA_USE_HIP)
            if (ncx::launch_gemm_q8_wmma_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st)) return;
            const bool sliced = true;
#else
            const bool sliced = !tier.full;  // pool cards (8-24 GB): avoid 1.5 GiB full LM head dequant scratch (golden OOM)
#endif
            if (sliced) {
                // 32768-row slices (192 MiB scratch + [M, 32768] float tile) or 8-row GEMV loop if VRAM is very tight (8 GB golden).
                constexpr int NCH = 32768;
                if (!d_lm_scratch) {
                    if (cudaMalloc(&d_lm_scratch, (size_t)NCH * w.K * 2) != cudaSuccess ||
                        cudaMalloc(&d_lm_tmp, (size_t)std::max(M, logit_rows) * NCH * 4) != cudaSuccess) {
                        if (d_lm_scratch) { cudaFree(d_lm_scratch); d_lm_scratch = nullptr; }
                        if (d_lm_tmp) { cudaFree(d_lm_tmp); d_lm_tmp = nullptr; }
                        (void)cudaGetLastError();
                    }
                }
                if (d_lm_scratch && d_lm_tmp) {
                    for (int n0 = 0; n0 < w.N; n0 += NCH) {
                        const int nn = std::min(NCH, w.N - n0);
                        ncx::launch_dequant_q8(w.q + (size_t)n0 * w.K, w.sc + (size_t)n0 * (w.K / 64), nn, w.K, w.fwht, d_lm_scratch, st);
                        bf16_linear(x, d_lm_scratch, d_lm_tmp, M, nn, w.K);
                        CK(cudaMemcpy2DAsync(y + n0, (size_t)w.N * 4, d_lm_tmp, (size_t)nn * 4, (size_t)nn * 4, (size_t)M, cudaMemcpyDeviceToDevice, st));
                    }
                } else {
                    for (int r0 = 0; r0 < M; r0 += 8) {
                        const int mm = std::min(8, M - r0);
                        qlin_f32(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
                    }
                }
            } else {
                if (!d_lm_scratch) CK(cudaMalloc(&d_lm_scratch, (size_t)w.N * w.K * 2));
                if (trunk_f16(w, x, M, nullptr, y, d_lm_scratch)) return;
                ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_lm_scratch, st);
                bf16_linear(x, d_lm_scratch, y, M, w.N, w.K);
            }
        }
    }

    void embed_rows(const int* ids, int T, int host_row_off = 0, bool wait_prev = true) {
        if (wait_prev && emb_inflight && ev_emb_done) { CK(cudaEventSynchronize(ev_emb_done)); emb_inflight = false; }
        uint8_t* const hraw = h_emb_raw + (size_t)host_row_off * emb_row_bytes;
        for (int t = 0; t < T; ++t) std::memcpy(hraw + (size_t)t * emb_row_bytes, emb_host.data() + (size_t)ids[t] * emb_row_bytes, emb_row_bytes);
        if (embed_t->code == ncx::C_BF16) {
            CK(cudaMemcpyAsync(d_emb, hraw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
            if (ev_emb_done) { CK(cudaEventRecord(ev_emb_done, st)); emb_inflight = true; }
        } else {
            CK(cudaMemcpyAsync(d_emb_raw, hraw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
            if (ev_emb_done) { CK(cudaEventRecord(ev_emb_done, st)); emb_inflight = true; }
            ncx::launch_decode_bf16(embed_t->code, d_emb_raw, T, H, embed_t->fwht, d_e8p, d_emb, st);
        }
        if (img_active)  // [IMG] (id 10) positions take the next row of the vision encoder output
            for (int t = 0; t < T; ++t)
                if (ids[t] == 10 && img_next < img_count) { CK(cudaMemcpyAsync(d_emb + (size_t)t * H, img_emb.data() + img_next * H, (size_t)H * 2, cudaMemcpyHostToDevice, st)); ++img_next; }
    }

    // Metadata-only plan of the start VRAM (no GPU needed): trunk + state + scratch + expert tier + CUDA context.
    // Calibrated against the measured READY footprint on the PRO 6000 (see logs-nc-cuda/plan_vs_ready.txt).
    struct Plan { double ctx_gib = 0, trunk = 0, state = 0, kv_max = 0, scratch = 0, experts = 0, total = 0; bool full = true, elastic_kv = false; int nslots = 0; double budget = 0; };
    static constexpr int MIN_POOL_SLOTS = 8;
    Plan plan(double total_gib, double cap_gib) const {
        Plan p;
        constexpr double GIB = 1073741824.0;
        const double budget = (cap_gib > 0 ? std::min(total_gib, cap_gib) : total_gib);
        const double ctx_overhead = 0.78 * GIB;  // CUDA context + cuBLAS + loaded kernel modules (calibrated)
        double trunk = 2048;
        for (const auto& t : pack.tensors) {
            if (t.name.rfind("sq.", 0) == 0 || t.name == "tok_embeddings.weight") continue;
            const double n = (double)t.numel();
            if (t.code == ncx::C_S8_K) trunk += n * 17.0 / 16.0;  // int8 + float per-64 scale
            else if (t.code == ncx::C_S4_K && (t.cols() % 512) == 0) trunk += n * 134.0 / 256.0;
            else if (t.code == ncx::C_S3_K && (t.cols() % 512) == 0) trunk += n * 102.0 / 256.0;
            else if (t.code == ncx::C_MXFP4 && (t.cols() % 512) == 0) trunk += n * 136.0 / 256.0;
            else if (ncx::code_is_gguf_iq(t.code) && (t.cols() % 256) == 0) trunk += (double)t.bytes;
            else if (t.code == ncx::C_F32 && (t.name.find("read_logit") != std::string::npos || t.name.find("write_logit") != std::string::npos ||
                                               t.name.find("retention_logit") != std::string::npos || t.name.find("A_log") != std::string::npos ||
                                               t.name.find("dt_bias") != std::string::npos || t.name.find("router_biases") != std::string::npos))
                trunk += n * 4;
            else trunk += n * 2;
        }
        trunk += 768 * 2;  // ones768
        const ncx::Tensor* et = pack.find("tok_embeddings.weight");
        const double emb_rb = et ? (double)ncx::matrix_bytes(et->code, 1, H) : 0.0;
        double wsc_elems = 1;
        for (const auto& t : pack.tensors)
            if ((t.code == ncx::C_S8_K || t.code == ncx::C_S4_K || t.code == ncx::C_S3_K || t.code == ncx::C_MXFP4 || ncx::code_is_gguf_iq(t.code)) &&
                t.name != "output.weight" && t.name != "tok_embeddings.weight")
                wsc_elems = std::max(wsc_elems, (double)t.numel());
        double state = 0;
        int ngdp = 0, ndsa = 0;
        for (int lid : pack.layer_ids) {
            const std::string pre = "layers." + std::to_string(lid) + ".";
            if (pack.find(pre + "attention.w_gdp_in.weight") || pack.find(pre + "attention.wgate.weight")) ++ngdp;
            else if (pack.find(pre + "attention.wq.weight")) ++ndsa;
        }
        if (want_hist) state += (double)gdp_history_bytes((size_t)ngdp);  // zero-history compact ver_fused for single-launch gdp_commit_kernel
        state += batch_slots * ngdp * ((double)(DQ + DK + DV) * 3 * 2 + (double)GDP_HEADS * GDP_V * GDP_QK * 4);
        const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
        const double kv_full_bytes = batch_slots * ndsa * (double)max_ctx * (double)(2 * kv_rb + (size_t)IDX_HD * 2);
#if defined(STRATA_USE_HIP)
        const bool elastic_plan = elastic_kv;
#else
        const bool elastic_plan = batch_slots > 1 || kv_elastic || want_elastic_kv_budget(budget, max_ctx);
#endif
        p.elastic_kv = elastic_plan;
        p.kv_max = kv_full_bytes / GIB;
        if (!elastic_plan) state += kv_full_bytes;  // elastic KV is mapped as the context grows (and trades tail hot pool slots if needed)
        const double T = Tmax;
        double sc = 0;
        sc += T * R * H * 4 + T * 4;
        sc += T * H * 2 * 8;                         // emb, normed, shortcut, mixer, ffn_in, ffn_out, shared_out, routed_out
        sc += T * 12288.0 * 2;                       // max(shared_inter, dense_inter) aliased
        const double gdp_sc = T * (GDP_FUSED + DQ + DK + DV + DQ + DK + DV + DG + DD + DB + DG + DG) * 2;
        const double split = std::max<double>(T, 256);
        const double dsa_sc = T * (ATT_HEADS * ATT_HD + ATT_HD + ATT_HD + ATT_HEADS * ATT_HD) * 2 +
                              T * (H + IDX_HEADS * IDX_HD + IDX_HD + IDX_HD + IDX_HEADS) * 2 + T * DSA_TOPK * 4 +
                              split * ATT_HEADS * ATT_HD * 4 + split * ATT_HEADS * 2 * 4;
        sc += std::max(gdp_sc, dsa_sc);              // GDP and DSA scratch aliased
        if (acfg.gdp_wy) sc += (double)nc_gdp_wy_workspace_bytes(wy_sub(), GDP_HEADS);
        sc += (double)std::min(Tmax, idx_tile()) * max_ctx * 4 + (2052.0 + max_ctx) * 4;
        sc += T * NEXP * 4 + T * TOPK * 8 + T * LAT * 2 * 3 + T * LAT * 4 * 2 + T * TOPK * IDIM * 4 + T * TOPK * LAT * 4 + T * TOPK * (8192 + 32 * 4);
        sc += T * H * 2;                              // final_h
        sc += (double)(want_golden ? std::min(Tmax, 128) : 8) * VOCAB * 4;
        sc += 8.0 * 12288 * 4 + (double)NEXP * 24 + (double)Tmax * TOPK * 4;
#if !defined(STRATA_USE_HIP)
        const bool will_dp4a = Tmax >= 32 && pp_dp4a_requested(arch_ready && acfg.pp_dp4a);
        if (will_dp4a) wsc_elems = std::max(wsc_elems, (double)pp_scratch_elems(Tmax, pp_x16_requested(arch.cls)));
        const char* ppe = std::getenv("NCX_PP_TRUNK");
        const bool will_pp = !pack.is_gguf && !will_dp4a && Tmax >= 32 && !(ppe && std::atoi(ppe) == 0) && (!arch_ready || arch.sm >= 75);
        if (will_pp) sc += 2.0 * T * 12288 + (double)T * 12288 / 128 * 4;
        else sc += wsc_elems * (Tmax > 8 ? 2 : 0);
#else
        if (!acfg.wmma_gemm) sc += wsc_elems * (Tmax > 8 ? 2 : 0);
#endif
        sc += (double)Tmax * emb_rb;                  // device copy of the raw embedding rows
        sc += 48.0 * 1048576.0;                       // allocator slack / per-context buffers
        const double e_total = (double)pack.sec_len[4];
        p.ctx_gib = ctx_overhead / GIB;
        p.trunk = trunk / GIB;
        p.state = state / GIB;
        p.scratch = sc / GIB;
        p.budget = budget;
        const double fixed = p.ctx_gib + p.trunk + p.state + p.scratch + vision_gib_plan + mtp_gib_plan;
        const double avail = budget - fixed - acfg.reserve_gib;
        if (e_total / GIB + 0.0625 <= avail) { p.full = true; p.experts = e_total / GIB; }
        else {
            p.full = false;
            uint32_t mx = 0;
            for (auto& x : pack.experts) mx = std::max(mx, x.bytes);
            p.nslots = (int)std::min<double>((double)pack.experts.size(), std::max(0.0, avail) * GIB / (double)mx);
            p.experts = std::max(0.0, avail);  // exact-size slots: the whole budget is pool (see setup_experts)
        }
        p.total = fixed + p.experts;
        return p;
    }

    // ---- DMTP-5 speculative drafting (ncx_dmtp.inc) ----
    bool record_hist = false;
    std::function<void(int, int)> tap_cb;  // debug (ncx ident): called after each layer of an eager forward with (layer index, rows)
    bool overlap_in_graphs = false;  // the mixer on a 2nd stream inside the captured graphs of FULL mode: follows acfg.shortcut_overlap (sp-trunk: md5-identical to the 1-stream graphs); NCX_OVERLAP_GRAPH=0/1 overrides
    bool cpu_experts_on = true;  // false = pool misses are fetched and computed on the GPU only
    bool spec_allow_cpu_experts() const {
        if (const char* v = std::getenv("NCX_SPEC_CPU")) return std::atoi(v) != 0;
        // Enable CPU miss compute during spec2/serve when PCIe H2D is slow OR the user explicitly requested CPU experts (#10586)
        // (on fast-PCIe cards with auto policy, GPU-only verify is +30% faster and 100% bit-exact).
        if (!cpool || (cpu_max_pinned <= 0 && cpu_max_pageable <= 0)) return false;
        const char* cpu_env = std::getenv("NCX_CPU_EXPERTS");
        if (cpu_threads > 0 || (cpu_env && std::atoi(cpu_env) > 0)) return true;
        const double link_cut = acfg.cpu_off_link_gbs > 0.f ? (double)acfg.cpu_off_link_gbs : 18.0;
        return link_gbs > 0.0 && link_gbs < link_cut;
    }
    std::function<void(const char*, const void*, size_t)> sub_cb;  // debug (ncx ident): named intermediates of a layer, device pointer + bytes for all rows
    struct Mtp {
        bool loaded = false;
        ncx::Pack pack;
        Layer l;  // the MTP block: dsa (no indexer), attn_norm, sc_norm, ffn_norm, gate, router_bias, down, up, shared experts
        bf16 *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr;
        QLin lin_e, lin_h;  // Split mtp_linear [H, 2H] -> W_e [H, H] + W_h [H, H]
        uint8_t* d_sec4 = nullptr;
        ncx::ExpDesc* d_exp = nullptr;
        uint8_t* d_res_mask = nullptr;  // [NEXP] 1 = resident hot expert, 0 = omitted cold expert (null = all 512 resident)
        int hot_experts = 64;           // NCX_MTP_HOT_EXPERTS (default 64 MXFP4-only; 512 = all experts)
        int topk = 6;                   // NCX_MTP_TOPK (default 6 for fast MTP)
        int router_mode = 0;            // NCX_MTP_ROUTER_MODE: 0 = resident-masked top-k, 1 = true top-k drop-cold
        int W_mtp = 8192;               // NCX_MTP_WINDOW (power-of-2 bounded INT8 NoPE KV ring)
        int scratch_rows = 128;         // MTP chunk cap for scratch buffers
        int8_t *kc_i8 = nullptr, *vc_i8 = nullptr;
        float *ks_f32 = nullptr, *vs_f32 = nullptr;
        ncx::MtpRingMeta* d_ring_meta = nullptr;
        ncx::MtpRingMeta* h_ring_meta = nullptr;
        // 2-Bit Unshrunk Proxy Draft Head (32,768 base + 512 dynamic context = 33,280 rows, ~30.5 MiB L2-resident)
        static constexpr int PROXY_BASE = 32768;
        static constexpr int PROXY_CTX = 512;
        static constexpr int PROXY_PROMPT = 384;
        static constexpr int PROXY_ROWS = PROXY_BASE + PROXY_CTX;  // 33280
        static constexpr int PROXY_TILES = PROXY_ROWS / 32;        // 1040
        int32_t* d_dvocab = nullptr;          // [PROXY_ROWS] global Tekken token IDs (-1 = masked)
        uint4* d_proxy_codes = nullptr;       // [PROXY_TILES * 48 * 32] packed 2-bit codes (12.375 MiB)
        __half2* d_proxy_scales = nullptr;    // [PROXY_TILES * 48 * 32] unshrunk FP16 scales (3.094 MiB)
        float* d_proxy_xrot = nullptr;        // [H] FWHT-rotated float activation for exact S8_K rescore
        ncx::MtpActBlk32* d_proxy_act = nullptr;  // [96] quantized activation blocks
        float *d_proxy_tm = nullptr, *d_proxy_tz = nullptr, *d_proxy_cval = nullptr;
        int32_t *d_proxy_crow = nullptr, *d_ctx_rows = nullptr, *d_ctx_toks = nullptr;
        int32_t *h_ctx_rows = nullptr, *h_ctx_toks = nullptr;
        ncx::MtpProxyResult *d_proxy_out = nullptr, *h_proxy_out = nullptr;
        std::vector<uint8_t> in_sub;          // [VOCAB]: 0 = absent, 1 = base 16K, 2 = dynamic context arena
        std::vector<int32_t> ctx_ids;         // [PROXY_CTX] active token IDs in dynamic context slots
        int ctx_prompt_used = 0, ctx_reply_cursor = 0;
        std::vector<int32_t> pend_rows, pend_toks;
        std::vector<int32_t> ids32k;
        int mpos = 0;
        int mpos_lo = 0;
        int ring_max_written = 0;
        bool anchor_ready = false;            // true when u0_anchor + x_attn_anchor hold precomputed anchor row a
        bf16 *pe = nullptr, *ph = nullptr, *u0_e = nullptr, *u0 = nullptr, *u1 = nullptr, *out = nullptr;
        bf16 *h_prev = nullptr, *out_b = nullptr, *u0_anchor = nullptr, *x_attn_anchor = nullptr;
        cudaGraphExec_t g_step0 = nullptr, g_reuse = nullptr, g_chain_ab = nullptr, g_chain_ba = nullptr;
        bool mtp_graphs_on = true;
        bool mtp_dual_stream = true;
        float dcut = 0.35f;
        uint64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0;
        double t_draft = 0, t_verify = 0, t_post = 0;
        NcRollbackDesc* d_rb = nullptr;
        int n_rb = 0;
        size_t rb_max = 0;
        ncx::GdpCommitDesc* d_gdp_commit = nullptr;
        int n_gdp_commit = 0;
        void reset_ring(int p0 = 0) { mpos = p0; mpos_lo = p0; ring_max_written = p0; anchor_ready = false; }
    } mtp;
    bool load_dmtp(const std::string& path);
    void mtp_begin_request(const int* prompt, int n);
    void mtp_note_tokens(const int* toks, int n);
    void mtp_flush_ctx();
    ncx::MtpProxyResult mtp_score_head(const bf16* h_row);
    void mtp_step_graph_body(const bf16* h_in, bf16* h_out, bool reuse_row);
    ncx::MtpProxyResult mtp_draft_step(const int* tok_or_null, int cell_pos, int step_kind);
    void mtp_forward(const int* tok, const bf16* hidden, int N, const bf16* slot_off, bool commit);
    void argmax_rows(int n, int* out);
    int spec_generate(const std::vector<int>& prompt, int max_new, std::vector<int>& out, bool use_spec);

    bool load(const std::string& path, int ctx, int tmax);
    void setup_experts();
    void run_moe_pool(Layer& l, int T, int phase = 0);  // phase 0: all at once; 1: request the router ids, 3: classify + start the copies, 2: finish (decode copy overlap)
    bool ensure_stage();
    void fetch_expert(int g, int slot, cudaStream_t s = nullptr);
    void fetch_prefill_readahead(const int* experts, int count, int base_g, int slot0);
    void pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T);
    int pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need);
    int pick_victim_heat(const std::vector<char>& protect, uint32_t need);
    void enqueue_async_promos(Layer& l, const std::vector<int>& candidates, std::vector<char>& protect);
    void attend(Dsa& d, DsaCache& cache, int p0, int T, int row);
    void forward(const int* ids, int T);
    bool gdp_in_batched(Gdp& g, int M, const bf16* x, bf16* dst, bf16* tmp, int dst_stride);
    bool gdp_in_pipe(Gdp& g, int M, int S, const int* offs, const int* lens, const bf16* x, bf16* dst, bf16* tmp, int dst_stride);
    bool gdp_fused_pipe(QLin& w, int S, const int* offs, const int* lens, const bf16* x, bf16* dst, int dst_stride);
    void run_gdp(Layer& l, int T, bool skip_wo = false, const bf16* fused_in = nullptr, bf16* onorm_out = nullptr);  // skip_wo: stop before the output projection (the caller fuses it with the residual write)
    void run_dsa(Dsa& d, int p0, int T, bool skip_wo = false);
    void logits(int row0, int n);
    void reset();
};

bool Engine::load(const std::string& path, int ctx, int tmax) {
    max_ctx = ctx;
    Tmax = tmax;
    double t0 = now_s();
    std::string err;
    CK(cudaSetDevice(0));
#if !defined(STRATA_USE_HIP)
    {
        size_t fb_init = 0, tb_init = 0;
        ncx_mem_info(&fb_init, &tb_init);
        const double eff_budget_gib = vram_cap_gib > 0 ? std::min(vram_cap_gib, tb_init / 1073741824.0) : tb_init / 1073741824.0;
        if (batch_slots > 1 || want_elastic_kv_budget(eff_budget_gib, ctx)) {
            kv_elastic = kv_arena.init(0, (size_t)ctx);
            for (int i = 1; i < batch_slots; ++i) {
                if (!kv_elastic || !slot_kv(i).init(0, (size_t)ctx)) {
                    std::fprintf(stderr, "ncx: parallel requests require CUDA virtual memory support\n");
                    return false;
                }
            }
            std::fprintf(stderr, "[ncx] elastic KV %s (granule %.1f MiB, ctx=%d, kv=%s%s%s)\n",
                         kv_elastic ? "ON" : "unavailable: CUDA VMM not supported here, using a fixed allocation",
                         kv_arena.granule() / 1048576.0, ctx, nc_kv_type_name(kv_type),
                         kv_pinned ? " " : "", kv_pinned ? kv_source : "");
        } else if (kv_type != NcKvType::BF16 || kv_pinned) {
            std::fprintf(stderr, "[ncx] KV cache type: %s (%s)\n", nc_kv_type_name(kv_type), kv_source);
        }
    }
#else
    if (kv_type != NcKvType::BF16 || kv_pinned) {
        std::fprintf(stderr, "[ncx] KV cache type: %s (%s)\n", nc_kv_type_name(kv_type), kv_source);
    }
#endif
    if (!pack.open(path, err)) {
        std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    if (!pack.have_e8p && !pack.is_gguf) {
        std::fprintf(stderr, "pack has no sq.e8p_tables\n");
        return false;
    }
    {
        const double ts = now_s();
        if (!pack.read_sec1(err)) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
        std::fprintf(stderr, "[ncx] Section 1 (%.2f GiB) read sequentially in %.1fs\n", pack.sec_len[1] / 1073741824.0, now_s() - ts);
    }
#if defined(STRATA_USE_HIP)
    // The pool path synchronizes the stream once per MoE layer (router ids to the host): spin-wait instead of the default blocking wait
    // (the wake-up latency of a blocking wait is paid 28 times per decoded token). NCX_SPIN=0 keeps the default.
    {
        const char* sp = std::getenv("NCX_SPIN");
        if (sp == nullptr || sp[0] != '0') (void)hipSetDeviceFlags(hipDeviceScheduleSpin);
    }
#endif
    CK(cudaSetDevice(0));
    {
        size_t fb0 = 0, tb0 = 0;
        ncx_mem_info(&fb0, &tb0);
        if (!arch_ready) { ncx::detect_arch(0, arch); acfg = ncx::arch_table(arch.cls); ncx::arch_vram_rules(acfg, arch, vram_cap_gib); ncx::arch_apply_env(acfg); if (g_vram_reserve_mib >= 0 && vram_cap_gib <= 0) acfg.reserve_gib = g_vram_reserve_mib / 1024.0;  /* with --vram-gib the host has already taken the person's reserve out of the cap (card less reserve): counting it again cut the pool 61% on a 5070 (0 slots with vision + 128K) */ ncx::set_expert_shapes(acfg.w1_rows_per_warp, acfg.w2_passes, acfg.expert_int8 ? 1 : 0); ncx::g_expert_i8 = acfg.expert_i8; ncx::g_trunk_dp = acfg.trunk_dp ? 1 : 0;
#if defined(STRATA_USE_HIP)
            ncx::set_gemm_wmma(acfg.wmma_gemm);
            ncx::set_hip_lds_tb(acfg.hip_lds_tb ? 1 : 0);
            const bool hip_pp_ok = (arch.cls == ncx::ArchClass::RDNA4 || arch.cls == ncx::ArchClass::RDNA3 || arch.cls == ncx::ArchClass::RDNA2)
                                   && (double)arch.vram_bytes >= 7.5 * 1073741824.0;
            if (!std::getenv("NCX_PP_CHUNK") && hip_pp_ok) pp_max = 4096;
            if (!std::getenv("NCX_PP_DEFER") && hip_pp_ok) pp_defer = true;
#endif
            ncx::set_grouped_dp4a(arch.sm >= 61 ? acfg.grouped_dp4a : 0);
            ncx::set_grouped_prefill(acfg.grouped_prefill); ncx::set_bw_experts(acfg.bw_experts); ncx::set_grouped_f16(acfg.grouped_f16); ncx::set_grouped_i8(acfg.grouped_i8); ncx::arch_print(arch, acfg); arch_ready = true;
            overlap_in_graphs = std::getenv("NCX_OVERLAP_GRAPH") ? std::atoi(std::getenv("NCX_OVERLAP_GRAPH")) != 0 : acfg.shortcut_overlap;
            ncpdl::g_on = (arch.sm >= 90 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0)) ? 1 : 0; }
#if defined(STRATA_USE_HIP)
        {
            const char* ek = std::getenv("NCX_ELASTIC_KV");
            const int ek_val = ek ? std::atoi(ek) : 0;
            // Never probe HIP VMM on integrated UMA (e.g., Strix Halo) or Windows WDDM unless explicitly forced with NCX_ELASTIC_KV=2.
#if defined(_WIN32)
            const bool allow_vmm_probe = (ek_val >= 2);
#else
            const bool allow_vmm_probe = (ek_val >= 2) || (ek_val == 1 && !arch.integrated);
#endif
            elastic_kv = allow_vmm_probe && ncx::ElasticBuf::supported(0);
            std::fprintf(stderr, "[ncx] KV cache: %s\n", elastic_kv ? "elastic (hipMemAddressReserve + 2 MiB chunks mapped as the context grows)" : "plain allocation");
        }
#endif
        const double plan_base_gib = std::min((double)tb0, (double)fb0 + 0.78 * 1073741824.0) / 1073741824.0;
        Plan p = plan(plan_base_gib, vram_cap_gib);
#if defined(STRATA_USE_HIP)
        if (arch.cls == ncx::ArchClass::RDNA4 && !tmax_explicit && !std::getenv("NCX_TMAX") && Tmax < 4096 && p.full) {
            const int saved_tmax = Tmax;
            Tmax = 4096;
            Plan p4 = plan(plan_base_gib, vram_cap_gib);
            if (p4.full && p4.total + 0.5 <= p4.budget) {
                p = p4;
                std::fprintf(stderr, "[ncx] RDNA4 full-VRAM fit: raised prefill chunk Tmax %d -> %d (%.2f / %.2f GiB)\n", saved_tmax, Tmax, p.total, p.budget);
            } else {
                Tmax = saved_tmax;
            }
        }
#endif
        // Safe bounded long-context adaptation (128K/256K/512K/1M on 12-32 GB cards): if plain KV + scratch would starve the expert pool,
        // automatically step down KV precision (BF16 -> Q8_0 -> Q4_0 unless --kv or NCX_KV_TYPE is pinned) and/or clamp Tmax before allocating.
        auto plan_tight = [&](const Plan& q) {
            return !q.full && (q.nslots < MIN_POOL_SLOTS || q.experts < 0.35);
        };
        if (plan_tight(p)) {
            if (!kv_pinned && kv_type == NcKvType::BF16) {
                kv_type = NcKvType::Q8_0;
                std::fprintf(stderr, "[ncx] context %dK: auto-selected Q8_0 KV cache to preserve expert pool headroom\n", max_ctx / 1024);
                p = plan(plan_base_gib, vram_cap_gib);
            }
            if (plan_tight(p) && Tmax > 512) {
                std::fprintf(stderr, "[ncx] context %dK: clamping prefill chunk Tmax %d -> 512 to preserve expert pool headroom\n", max_ctx / 1024, Tmax);
                Tmax = 512;
                p = plan(plan_base_gib, vram_cap_gib);
            }
            if (plan_tight(p) && !kv_pinned && kv_type == NcKvType::Q8_0) {
                kv_type = NcKvType::Q4_0;
                std::fprintf(stderr, "[ncx] context %dK: auto-selected Q4_0 KV cache to preserve expert pool headroom\n", max_ctx / 1024);
                p = plan(plan_base_gib, vram_cap_gib);
            }
            if (plan_tight(p) && Tmax > 256) {
                std::fprintf(stderr, "[ncx] context %dK: clamping prefill chunk Tmax %d -> 256 to preserve expert pool headroom\n", max_ctx / 1024, Tmax);
                Tmax = 256;
                p = plan(plan_base_gib, vram_cap_gib);
            }
        }
        plan_total_gib = p.total;
        std::fprintf(stderr, "[ncx] PLAN: context %.2f + trunk %.2f + state %.2f (kv_max %.2f%s) + scratch %.2f + experts %.2f (%s%s) = %.2f GiB of budget %.2f GiB\n", p.ctx_gib, p.trunk,
                     p.state, p.kv_max, p.elastic_kv ? " elastic" : "", p.scratch, p.experts, p.full ? "full" : "pool ", p.full ? "" : std::to_string(p.nslots).c_str(), p.total, p.budget);
    }
    CK(cudaStreamCreate(&st));
    CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st3, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_da, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_db, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_rd, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&stp, cudaStreamNonBlocking));
    ncx::dm_init_slots(st2);
    ncx::dm_set_global(acfg.dm_global);
    CK(cudaEventCreateWithFlags(&ev_pf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_pfj, cudaEventDisableTiming));
    CK(cudaMalloc(&d_pf_sink, 64));
    use_pf = std::getenv("NCX_PF") ? std::atoi(std::getenv("NCX_PF")) != 0 : (arch.cls == ncx::ArchClass::BW_BIG);
    if (use_pf && !std::getenv("NCX_PF_MODE")) pf_mode = 3;  // 1 = this layer's shared experts, 2 = the next GDP layer's w_in (PRO 6000, 400-token decode: PF off 198.2, mode 2 214.2, mode 3 217.6-221.9)
    if (use_pf && !std::getenv("NCX_PF_BLOCKS")) pf_blocks = std::max(8, arch.sm_count * 11 / 50);  // 0.22 blocks per SM: 188 SMs -> 41 (PRO 6000 sweep: b16 143, b24 175, b32 210, b40 221.9, b44 221.8, b48 217.6, b56 212.3, b64 204.5)
    if (const char* v = std::getenv("NCX_PF_BLOCKS")) { pf_blocks = std::max(1, std::atoi(v)); pf_env_blocks = true; }
    if (const char* v = std::getenv("NCX_PF_MIN_MB")) pf_min = (size_t)std::atoi(v) << 20;
    if (const char* v = std::getenv("NCX_PF_MODE")) { pf_mode = std::atoi(v); pf_env_mode = true; }
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_emb_done, cudaEventDisableTiming));
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate failed\n"); return false; }
    if (const char* no_split = std::getenv("NCX_PREFILL_NO_SPLIT_K"); no_split && std::atoi(no_split)) {
#if !defined(STRATA_USE_HIP)
        if (arch.sm < 80 || cublasLtCreate(&prefill_lt) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "[ncx] NCX_PREFILL_NO_SPLIT_K needs cuBLASLt on sm_80 or newer\n");
            return false;
        }
        std::fprintf(stderr, "[ncx] BF16 prefill projections use cuBLASLt without split K\n");
#else
        std::fprintf(stderr, "[ncx] NCX_PREFILL_NO_SPLIT_K requires CUDA\n");
        return false;
#endif
    }
    cublasSetStream(cb, st);
    CK(cudaMalloc(&d_cublas_ws, 32u << 20));
    cublasSetWorkspace(cb, d_cublas_ws, 32u << 20);
    d_amax_id = dalloc<int32_t>(64);
    d_amax_val = dalloc<float>(64);
    d_e8p = dalloc<uint8_t>(ncx::e8p_aug_bytes());
    {
        std::vector<uint8_t> aug(ncx::e8p_aug_bytes());
        ncx::e8p_build_aug(aug.data(), pack.e8p);
        CK(cudaMemcpy(d_e8p, aug.data(), aug.size(), cudaMemcpyHostToDevice));
    }

    // ---------------- trunk ----------------
    ncx::set_gguf_iq_experts(pack.is_gguf);
    if (pack.is_gguf && !std::getenv("NCX_W2P")) {
        // Measured across BW_BIG (5090), BW_SMALL (5060 Ti), ADA (4090), AMPERE (3090/3060), TURING (2080 Ti), VOLTA (V100):
        // W2P=2 wins for raw IQ experts (more CTAs/SM for LUT latency hiding); FULL 100% R4 overrides to W2P=4 in setup_experts().
        ncx::set_expert_shapes(acfg.w1_rows_per_warp, 2, acfg.expert_int8 ? 1 : 0);
    }
    embed_t = need("tok_embeddings.weight");
    emb_row_bytes = (size_t)ncx::matrix_bytes(embed_t->code, 1, H);
    emb_host.assign(pack.ptr(*embed_t), pack.ptr(*embed_t) + embed_t->bytes);  // the embedding table stays in RAM (rows are gathered per token)
    h_emb_rows = (size_t)std::max(Tmax, pp_max);
    CK(cudaMallocHost(&h_emb_raw, h_emb_rows * emb_row_bytes));
    lm_head = up_q("output.weight", VOCAB, H);
    final_norm = up_bf16("norm.weight", 1, H);
    readout = up_f32("wide_residual_readout.read_logit", 3);
    {
        std::vector<uint16_t> ones(LAT, f2bf(1.0f));
        ones768 = dalloc<bf16>(LAT);
        CK(cudaMemcpy(ones768, ones.data(), LAT * 2, cudaMemcpyHostToDevice));
    }
    int moe_slot = 0;
    for (int lid : pack.layer_ids) {
        Layer l;
        l.lid = lid;
        const std::string p = "layers." + std::to_string(lid) + ".";
        if (tensor(p + "attention_norm.weight")) {
            l.attn_norm = up_bf16(p + "attention_norm.weight", 1, H);
            l.a_read = up_f32(p + "attention_connection.reader.read_logit", 3);
            l.a_write = up_f32(p + "attention_connection.writer.write_logit", 3);
            l.a_ret = up_f32(p + "attention_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "attention.w_gdp_in.weight") || tensor(p + "attention.wgate.weight")) {
                l.mixer = 1;
                Gdp& g = l.gdp;
                if (tensor(p + "attention.w_gdp_in.weight")) {
                    g.split_in = false;
                    g.w_in = up_q(p + "attention.w_gdp_in.weight", GDP_FUSED, H);
                } else {
                    g.split_in = true;
                    g.w_in_parts[0] = up_q(p + "attention.wq.weight", DQ, H);
                    g.w_in_parts[1] = up_q(p + "attention.wk.weight", DK, H);
                    g.w_in_parts[2] = up_q(p + "attention.wv.weight", DV, H);
                    g.w_in_parts[3] = up_q(p + "attention.wgate.weight", DG, H);
                    g.w_in_parts[4] = up_q(p + "attention.wdecay.weight", DD, H);
                    g.w_in_parts[5] = up_q(p + "attention.wbeta.weight", DB, H);
                }
                g.wo = up_q(p + "attention.wo.weight", H, DG);
                g.conv_w = up_bf16(p + "attention.w_conv1d.weight", DQ + DK + DV, 4);
                g.A_log = up_f32(p + "attention.decay.A_log", GDP_HEADS);
                g.dt_bias = up_f32(p + "attention.decay.dt_bias", GDP_HEADS);
                g.o_norm = up_bf16(p + "attention.o_norm.weight", 1, DG);
                g.q_conv = dalloc<bf16>((size_t)DQ * 3 * batch_slots, &bytes_state);
                g.k_conv = dalloc<bf16>((size_t)DK * 3 * batch_slots, &bytes_state);
                g.v_conv = dalloc<bf16>((size_t)DV * 3 * batch_slots, &bytes_state);
                g.ssm = dalloc<float>((size_t)GDP_HEADS * GDP_V * GDP_QK * batch_slots, &bytes_state);
            } else {
                l.mixer = 2;
                Dsa& d = l.dsa;
                d.wq = up_q(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H);
                d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
                d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
                d.wo = up_q(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD);
                d.qn_w = up_bf16(p + "attention.indexer.q_input_norm.weight", 1, H);
                d.qn_b = up_bf16(p + "attention.indexer.q_input_norm.bias", 1, H);
                d.idx_wq_b = up_bf16(p + "attention.indexer.wq_b.weight", IDX_HEADS * IDX_HD, H);
                d.idx_wk = up_bf16(p + "attention.indexer.wk.weight", IDX_HD, H);
                d.kn_w = up_bf16(p + "attention.indexer.k_norm.weight", 1, IDX_HD);
                d.kn_b = up_bf16(p + "attention.indexer.k_norm.bias", 1, IDX_HD);
                d.idx_wp = up_bf16(p + "attention.indexer.weights_proj.weight", IDX_HEADS, H);
                const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
                if (kv_elastic) {
                    for (int i = 0; i < batch_slots; ++i) {
                        auto& cache = d.cache(i);
                        cache.kc = slot_kv(i).add(kv_rb);
                        cache.vc = slot_kv(i).add(kv_rb);
                        cache.ikc = (bf16*)slot_kv(i).add((size_t)IDX_HD * 2);
                        if (!cache.kc || !cache.vc || !cache.ikc) { std::fprintf(stderr, "elastic KV: address reservation failed\n"); return false; }
                    }
                } else {
                    d.kc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                    d.vc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                    d.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                }
            }
        }
        if (tensor(p + "ffn_norm.weight")) {
            l.ffn_norm = up_bf16(p + "ffn_norm.weight", 1, H);
            l.f_read = up_f32(p + "ffn_connection.reader.read_logit", 3);
            l.f_write = up_f32(p + "ffn_connection.writer.write_logit", 3);
            l.f_ret = up_f32(p + "ffn_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "ffn.ffn.w1.weight")) {
                l.ffn = 1;
                l.d_w1 = up_q(p + "ffn.ffn.w1.weight", 12288, H);
                l.d_w2 = up_q(p + "ffn.ffn.w2.weight", H, 12288);
            } else {
                l.ffn = 2;
                l.moe_slot = moe_slot++;
                l.sc_read = up_f32(p + "shortcut_moe_reader.read_logit", 3);
                l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
                l.gate = up_bf16(p + "gate.weight", NEXP, H);
                l.router_bias = up_f32(p + "router_biases", NEXP);
                l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
                l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
                l.latent_norm = tensor(p + "routed_expert_norm.weight") ? up_bf16(p + "routed_expert_norm.weight", 1, LAT) : ones768;
                l.sh_w1 = up_q(p + "shared_experts.w1.weight", IDIM, H);
                l.sh_w2 = up_q(p + "shared_experts.w2.weight", H, IDIM);
            }
        }
        {   // L2 warm-up ranges (sp-trunk)
            auto addq = [&](const QLin& w) {
                if (w.q) { l.pf.emplace_back(w.q, (size_t)w.N * w.K); l.pf.emplace_back(w.sc, (size_t)w.N * w.K / 64 * 4); }
                else if (w.is_iq()) { l.pf.emplace_back(w.raw, (size_t)ncx::matrix_bytes(w.code, (uint64_t)w.N, (uint64_t)w.K)); }
                else if (w.code == ncx::C_S4_K) { l.pf.emplace_back(w.raw, (size_t)w.N * w.K / 2); l.pf.emplace_back(w.sd, (size_t)w.N * w.K / 256 * 2); l.pf.emplace_back(w.su, (size_t)w.N * w.K / 256 * 4); }
                else if (w.code == ncx::C_S3_K) { l.pf.emplace_back(w.raw, (size_t)w.N * w.K / 4); l.pf.emplace_back(w.hi, (size_t)w.N * w.K / 8); l.pf.emplace_back(w.sd, (size_t)w.N * w.K / 256 * 2); l.pf.emplace_back(w.su, (size_t)w.N * w.K / 256 * 4); }
                else if (w.code == ncx::C_MXFP4) { l.pf.emplace_back(w.raw, (size_t)w.N * w.K / 2); l.pf.emplace_back(w.hi, (size_t)w.N * w.K / 32); }
                else if (w.bf) l.pf.emplace_back(w.bf, (size_t)w.N * w.K * 2);
            };
            if (l.mixer == 1) {
                if (l.gdp.split_in) { for (int k = 0; k < 6; ++k) addq(l.gdp.w_in_parts[k]); }
                else addq(l.gdp.w_in);
                addq(l.gdp.wo);
            }
            if (l.mixer == 2) { addq(l.dsa.wq); addq(l.dsa.wo); }
            if (l.ffn == 1) { addq(l.d_w1); addq(l.d_w2); }
            if (l.ffn == 2) {
                addq(l.sh_w1); addq(l.sh_w2);
                l.pf.emplace_back(l.gate, (size_t)NEXP * H * 2);
                l.pf.emplace_back(l.down, (size_t)LAT * H * 2);
                l.pf.emplace_back(l.up, (size_t)H * LAT * 2);
            }
        }
        L.push_back(l);
    }
    if (moe_slot != (int)pack.moe_ids.size()) {
        std::fprintf(stderr, "moe layer count mismatch: found %d, manifest says %d\n", moe_slot, (int)pack.moe_ids.size());
        return false;
    }
    pack.release_sec1();
    double t1 = now_s();
    std::fprintf(stderr, "[ncx] trunk uploaded: %.2f GiB in %.1fs\n", bytes_trunk / 1073741824.0, t1 - t0);

    // ---------------- scratch ----------------
#if !defined(STRATA_USE_HIP)
    f16tc = Tmax > 8 && arch.sm >= 70 && arch.sm < 80 && !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
#endif
    {
        // Single aliased row-scratch allocation: eliminates ~50 separate cudaMalloc allocations + aliases GDP/DSA & shared/dense buffers.
        dmode = 1; arena_used = 0;
        alloc_row_scratch((size_t)Tmax);
        dmode = 0;
        const size_t row_bytes = arena_used + 256;
        d_row_buf = dalloc<uint8_t>(row_bytes);
        d_arena = d_row_buf;
        arena_cap = row_bytes;
        arena_used = 0;
        dmode = 2;
        alloc_row_scratch((size_t)Tmax);
        dmode = 0;
        d_arena = nullptr;
    }
    Tcap = Tmax;
    if (acfg.gdp_wy) {
        gdp_wy_bytes = nc_gdp_wy_workspace_bytes(wy_sub(), GDP_HEADS);
        CK(cudaMalloc(&d_gdp_wy, gdp_wy_bytes));
    } else {
        gdp_wy_bytes = 0;
        d_gdp_wy = nullptr;
    }
    if (!ncx::reserve_gdp_halo(std::max(Tmax, pp_max))) {
        std::fprintf(stderr, "ncx: gdp halo alloc failed\n");
        std::abort();
    }
    idx_scores_elems = (size_t)std::min(Tmax, idx_tile()) * (size_t)max_ctx;
    d_idx_scores = dalloc<float>(idx_scores_elems);
    idx_topk_scratch_words = std::max<size_t>((size_t)2052 + (size_t)max_ctx, (size_t)8 * (2048 + 8 + 2 * 256));
    d_idx_topk_scratch = dalloc<uint32_t>(idx_topk_scratch_words);
    logit_rows = want_golden ? std::min(Tmax, 128) : 8;
    d_logits = dalloc<float>((size_t)logit_rows * VOCAB);
    d_xh = dalloc<float>((size_t)8 * 12288);
    wscratch_elems = std::max<size_t>(wscratch_elems, 1);
    if (f16tc) wscratch_elems = std::max<size_t>(wscratch_elems, (size_t)SUP_GD_N * H);
#if !defined(STRATA_USE_HIP)
    use_pp_dp4a = Tmax >= 32 && arch.sm >= 61 && pp_dp4a_requested(acfg.pp_dp4a);
    pp_dp4a_x16 = pp_x16_requested(arch.cls);
    if (use_pp_dp4a) wscratch_elems = std::max(wscratch_elems, pp_scratch_elems(Tmax, pp_dp4a_x16));
    bf16_f32_stream = (arch.sm < 70 && acfg.bf16_f32) ? st : nullptr;
    if (f16tc) {
        // no VRAM of its own (a pool slot is worth more on a 11-16 GB card; decode must not change): the expert activation buffers are idle while a trunk GEMM
        // runs (all on stream `st` for prefill rows; the second stream only exists for T <= 8), so the FP16 activation rows and the FP32 output tile live in them
        d_a16 = reinterpret_cast<__half*>(xs.a);  // [Tmax * TOPK * IDIM] floats >= [Tmax, 12288] halves
        c32_elems = (size_t)Tmax * TOPK * IDIM;
        d_c32 = xs.h;
    }
    {
        const char* ppe = std::getenv("NCX_PP_TRUNK");
        const char* ppx = std::getenv("NCX_PP_X16");
        if (!pack.is_gguf && !use_pp_dp4a && Tmax >= 16 && !(ppe && std::atoi(ppe) == 0)) use_pp = ncx::pp_trunk_init(Tmax, 12288, ppx ? std::atoi(ppx) : acfg.pp_x16);
    }
    // On sm_75+ with use_pp && pp_tile active, every S8_K prefill GEMM (M >= 9) runs directly from int8 weights without dequant scratch (saves ~109 MiB VRAM).
    if (Tmax > 8 && (use_pp_dp4a || bf16_f32_stream != nullptr || !use_pp || !pp_tile || f16tc)) d_wscratch = dalloc<bf16>(wscratch_elems);
#else
    // On HIP with native WMMA/fdot2 trunk GEMM active, prefill GEMMs never use d_wscratch (saves ~108 MiB VRAM; lazy fallback in qlin() remains).
    if (Tmax > 8 && !acfg.wmma_gemm) d_wscratch = dalloc<bf16>(wscratch_elems);
    ncx::hip_iq_init_act_buf();
#endif
    d_tab = dalloc<ncx::ExpDesc>(NEXP);
    CK(cudaMallocHost(&h_cpidx_pin, (size_t)std::max(Tmax, pp_max) * TOPK * 4));
    CK(cudaMallocHost(&h_ids, (size_t)std::max(Tmax, pp_max) * TOPK * 4));
    CK(cudaMallocHost(&h_tab_ring, (size_t)16 * NEXP * sizeof(ncx::ExpDesc)));
    CK(cudaMallocHost(&h_pairs_ring, (size_t)16 * 128 * sizeof(int)));
    used_scratch = 0;
    {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        used_scratch = tb - fb;
    }
    if (d_stage) { CK(cudaFree(d_stage)); d_stage = nullptr; stage_cap = 0; }  // upload staging is not part of the steady footprint
    setup_experts();
    if (std::getenv("NCX_PEER_PACK") && std::atoi(std::getenv("NCX_PEER_PACK")) != 0) {
        const int pf_half0 = std::max(1, tier.nscratch / 2);
        const size_t bytes = (size_t)pf_half0 * tier.slot_bytes;
        const double ta = now_s();
        for (int h = 0; h < 4; ++h) {
            uint8_t* buf = nullptr;
            if (cudaMallocHost(&buf, bytes) == cudaSuccess && buf) {
                pp_pack_h[h] = buf; pp_pack_bytes[h] = bytes;
                if (cudaEventCreateWithFlags(&pp_pack_dma[h], cudaEventDisableTiming) != cudaSuccess) pp_pack_dma[h] = nullptr;
            } else { (void)cudaGetLastError(); }
        }
        std::fprintf(stderr, "[dma-pack] preallocated %d host pack buffers x %.1f MiB in %.0f ms\n",
                     (pp_pack_h[0] ? 1 : 0) + (pp_pack_h[1] ? 1 : 0) + (pp_pack_h[2] ? 1 : 0) + (pp_pack_h[3] ? 1 : 0),
                     bytes / 1048576.0, 1e3 * (now_s() - ta));
    }
    reset();
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
#if defined(STRATA_USE_HIP)
    {
        // HIP leaves a sticky "invalid argument" from an unchecked probe during setup; the per-block cudaGetLastError() checks would report it as a
        // kernel failure. Report it once (NCX_STALE_ERR_TRACE=1) and clear it so the checks only see real launch errors.
        const cudaError_t stale = cudaGetLastError();
        if (stale != cudaSuccess && std::getenv("NCX_STALE_ERR_TRACE") != nullptr)
            std::fprintf(stderr, "[ncx] stale runtime error after load: %s\n", cudaGetErrorString(stale));
    }
#endif
    std::fprintf(stderr,
                 "[ncx] READY: trunk %.2f GiB + experts %.2f GiB (%s) + state %.2f GiB; GPU used %.2f GiB of %.2f GiB (plan %.2f GiB, delta %.0f MiB); load %.1fs\n",
                 bytes_trunk / 1073741824.0, bytes_experts / 1073741824.0, tier.full ? "full" : "pool", bytes_state / 1073741824.0,
                 (tb - fb) / 1073741824.0, tb / 1073741824.0, plan_total_gib, ((double)(tb - fb) / 1073741824.0 - plan_total_gib) * 1024.0,
                 now_s() - t0);
    return true;
}

void Engine::alloc_row_scratch(size_t T) {
    d_emb_raw = dalloc<uint8_t>(T * emb_row_bytes);
    d_streams = dalloc<float>(T * R * H);
    d_ids = dalloc<int>(T);
    d_emb = dalloc<bf16>(T * H);
    d_normed = dalloc<bf16>(T * H);
    d_shortcut = dalloc<bf16>(T * H);
    d_mixer = dalloc<bf16>(T * H);
    d_ffn_in = dalloc<bf16>(T * H);
    d_ffn_out = dalloc<bf16>(T * H);
    d_shared_out = dalloc<bf16>(T * H);
    d_routed_out = dalloc<bf16>(T * H);
    const size_t split_slots = std::max<size_t>(T, 256);  // nc-fastmtp: a decode window of up to 8 rows runs 32 splits each
    static const bool gdp_fast_env = (!std::getenv("NCX_GDP_FAST") || std::atoi(std::getenv("NCX_GDP_FAST")) != 0) && !std::getenv("NCX_NO_WY");
    static const bool mqa_wr_env = !std::getenv("NCX_MQA_WR") || std::atoi(std::getenv("NCX_MQA_WR")) != 0;
    static const bool no_grp_env = std::getenv("NCX_NO_GROUPED") != nullptr && std::atoi(std::getenv("NCX_NO_GROUPED")) != 0;
    const bool skip_gdp_split = false;  // build64: keep GDP split scratch so slow prefill and fast decode can coexist under pp_aliasing
    const bool compact_split = pp_aliasing && mqa_wr_env && (T > 8) && (kv_type == NcKvType::BF16) && (ATT_HEADS == 16);
    const size_t mqa_split_slots = compact_split ? size_t{256} : split_slots;  // keep 8x32 split scratch for prefill_super tail chunks (Tc <= 8)
    const bool bw_active = (acfg.bw_experts && !(std::getenv("NCX_BW") && std::atoi(std::getenv("NCX_BW")) == 0)) ||
                           (std::getenv("NCX_BW") && std::atoi(std::getenv("NCX_BW")) != 0);
    const bool i8_active = (acfg.grouped_i8 > 0) || (std::getenv("NCX_GROUPED_I8") && std::atoi(std::getenv("NCX_GROUPED_I8")) > 0);
#if !defined(STRATA_USE_HIP)
    static const bool iq_q8_env = !std::getenv("NCX_IQ_FP32") || std::atoi(std::getenv("NCX_IQ_FP32")) == 0;
    const bool skip_xs_ha = pp_aliasing && !f16tc && (
        (pack.is_gguf && iq_q8_env) ||
        (!pack.is_gguf && !no_grp_env && !acfg.grouped_dp4a && acfg.grouped_prefill && (i8_active || bw_active)));
#else
    const bool skip_xs_ha = false;
#endif
    const bool aq_two_plane = pack.is_gguf || (acfg.expert_i8 >= 2 || acfg.grouped_i8 >= 2 || acfg.grouped_dp4a >= 2 || acfg.bw_experts || std::getenv("NCX_BW") != nullptr);
    const size_t aq_stride = aq_two_plane ? 8192u : 4096u;
    const bool alias_mix_exp = dmode != 0 && !f16tc && (pp_aliasing || !acfg.shortcut_overlap);
    size_t mix_ffn_base = 0, mix_ffn_end = 0;
    if (dmode) {
        mix_ffn_base = arena_used;
        // MoE shared_inter and dense_inter are mutually exclusive per layer.
        const size_t base_ffn = arena_used;
        d_shared_inter = dalloc<bf16>(T * IDIM);
        const size_t shared_end = arena_used;
        arena_used = base_ffn;
        d_dense_inter = dalloc<bf16>(T * 12288);
        arena_used = std::max(shared_end, arena_used);
        // GDP and DSA mixers are mutually exclusive per layer.
        const size_t base_mix = arena_used;
        d_gdp_fused = dalloc<bf16>(T * GDP_FUSED);
        d_gdp_q = skip_gdp_split ? nullptr : dalloc<bf16>(T * DQ);
        d_gdp_k = skip_gdp_split ? nullptr : dalloc<bf16>(T * DK);
        d_gdp_v = skip_gdp_split ? nullptr : dalloc<bf16>(T * DV);
        const size_t gdp_conv_rows = skip_gdp_split ? size_t{1} : T;  // keep 1-row fallback if prefill_super tail has Tc == 1 without gdp_fuse
        d_gdp_qc = dalloc<bf16>(gdp_conv_rows * DQ);
        d_gdp_kc = dalloc<bf16>(gdp_conv_rows * DK);
        d_gdp_vc = dalloc<bf16>(gdp_conv_rows * DV);
        d_gdp_gate = skip_gdp_split ? nullptr : dalloc<bf16>(T * DG);
        d_gdp_decay = skip_gdp_split ? nullptr : dalloc<bf16>(T * DD);
        d_gdp_beta = skip_gdp_split ? nullptr : dalloc<bf16>(T * DB);
        d_gdp_o = dalloc<bf16>(T * DG);
        d_gdp_onorm = dalloc<bf16>(T * DG);
        const size_t gdp_end = arena_used;
        arena_used = base_mix;
        d_dsa_q = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
        d_dsa_k = dalloc<bf16>(T * ATT_HD);
        d_dsa_v = dalloc<bf16>(T * ATT_HD);
        d_dsa_o = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
        d_idx_qin = dalloc<bf16>(T * H);
        d_idx_q = dalloc<bf16>(T * IDX_HEADS * IDX_HD);
        d_idx_k = dalloc<bf16>(T * IDX_HD);
        d_idx_kn = dalloc<bf16>(T * IDX_HD);
        d_idx_w = dalloc<bf16>(T * IDX_HEADS);
        d_idx_topk = dalloc<int32_t>(T * DSA_TOPK);
        d_split_o = dalloc<float>(mqa_split_slots * ATT_HEADS * ATT_HD);
        d_split_ml = dalloc<float>(mqa_split_slots * ATT_HEADS * 2);
        if (dmode != 1) split_slots_cap = mqa_split_slots;
        arena_used = std::max(gdp_end, arena_used);
        mix_ffn_end = arena_used;
    } else {
        d_shared_inter = dalloc<bf16>(T * IDIM);
        d_dense_inter = dalloc<bf16>(T * 12288);
        d_gdp_fused = dalloc<bf16>(T * GDP_FUSED);
        d_gdp_q = dalloc<bf16>(T * DQ);
        d_gdp_k = dalloc<bf16>(T * DK);
        d_gdp_v = dalloc<bf16>(T * DV);
        d_gdp_qc = dalloc<bf16>(T * DQ);
        d_gdp_kc = dalloc<bf16>(T * DK);
        d_gdp_vc = dalloc<bf16>(T * DV);
        d_gdp_gate = dalloc<bf16>(T * DG);
        d_gdp_decay = dalloc<bf16>(T * DD);
        d_gdp_beta = dalloc<bf16>(T * DB);
        d_gdp_o = dalloc<bf16>(T * DG);
        d_gdp_onorm = dalloc<bf16>(T * DG);
        d_dsa_q = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
        d_dsa_k = dalloc<bf16>(T * ATT_HD);
        d_dsa_v = dalloc<bf16>(T * ATT_HD);
        d_dsa_o = dalloc<bf16>(T * ATT_HEADS * ATT_HD);
        d_idx_qin = dalloc<bf16>(T * H);
        d_idx_q = dalloc<bf16>(T * IDX_HEADS * IDX_HD);
        d_idx_k = dalloc<bf16>(T * IDX_HD);
        d_idx_kn = dalloc<bf16>(T * IDX_HD);
        d_idx_w = dalloc<bf16>(T * IDX_HEADS);
        d_idx_topk = dalloc<int32_t>(T * DSA_TOPK);
        d_split_o = dalloc<float>(split_slots * ATT_HEADS * ATT_HD);
        d_split_ml = dalloc<float>(split_slots * ATT_HEADS * 2);
        split_slots_cap = split_slots;
    }
    d_router = dalloc<float>(T * NEXP);
    d_topk_ids = dalloc<int32_t>(T * TOPK);
    d_topk_wts = dalloc<float>(T * TOPK);
    d_latent = dalloc<bf16>(T * LAT);
    d_zroute = dalloc<bf16>(T * LAT);
    d_znorm = dalloc<bf16>(T * LAT);
    xs.zp = dalloc<float>(T * LAT);
    xs.zh = dalloc<float>(T * LAT);
    if (alias_mix_exp) {
        // When shortcut_overlap is off (or in pp_begin where T > 8), mixer + shared/dense intermediates and routed-expert
        // intermediates never execute concurrently on `st`. Note xs.y stays outside the alias on steady decode scratch so
        // pp.early can hold resident outputs across the mixer; inside pp_begin (pp.early == false) xs.y aliases too.
        if (!pp_aliasing) xs.y = dalloc<float>(T * TOPK * LAT);
        const size_t after_perm = arena_used;
        arena_used = mix_ffn_base;
        xs.h = skip_xs_ha ? nullptr : dalloc<float>(T * TOPK * IDIM);
        xs.a = xs.h;
        xs.aq = dalloc<int8_t>((size_t)T * TOPK * aq_stride);
        xs.as = dalloc<float>((size_t)T * TOPK * 32);
        if (pp_aliasing) xs.y = dalloc<float>(T * TOPK * LAT);
        const size_t exp_end = arena_used;
        if (exp_end > mix_ffn_end) {
            // Re-place the small permanent buffers above max(mix_ffn_end, exp_end) so they never overlap xs.*.
            arena_used = std::max(mix_ffn_end, exp_end);
            d_router = dalloc<float>(T * NEXP);
            d_topk_ids = dalloc<int32_t>(T * TOPK);
            d_topk_wts = dalloc<float>(T * TOPK);
            d_latent = dalloc<bf16>(T * LAT);
            d_zroute = dalloc<bf16>(T * LAT);
            d_znorm = dalloc<bf16>(T * LAT);
            xs.zp = dalloc<float>(T * LAT);
            xs.zh = dalloc<float>(T * LAT);
            if (!pp_aliasing) xs.y = dalloc<float>(T * TOPK * LAT);
        } else {
            arena_used = after_perm;
        }
    } else {
        xs.h = skip_xs_ha ? nullptr : dalloc<float>(T * TOPK * IDIM);
        xs.a = skip_xs_ha ? nullptr : (f16tc ? dalloc<float>(T * TOPK * IDIM) : xs.h);
        xs.y = dalloc<float>(T * TOPK * LAT);
        xs.aq = dalloc<int8_t>((size_t)T * TOPK * aq_stride);
        xs.as = dalloc<float>((size_t)T * TOPK * 32);
    }
    d_final_h = dalloc<bf16>(T * H);
    d_pairs = dalloc<int>(T * TOPK);
}

// ---------------------------------------------------------------------------------------------
// Routed-expert storage: FULL (exact copy of Section 4 in VRAM) when the budget allows, else a POOL of uniform slots.
// ---------------------------------------------------------------------------------------------
void Engine::setup_experts() {
    if (peer_dev >= 0) {
        setup_experts_peer();
        if (!peer_pool) return;
    }
    const double t0 = now_s();
    const size_t total_experts = pack.experts.size();
    const uint64_t n4 = pack.sec_len[4];
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
    size_t history_reserve = 0;
    if (want_hist) {
        size_t ngdp = 0;
        for (const auto& l : L) if (l.mixer == 1) ++ngdp;
        history_reserve = gdp_history_bytes(ngdp);
    }
    double base_reserve_gib = acfg.reserve_gib;
    if (g_vram_reserve_mib >= 0 && vram_cap_gib > 0) {
        base_reserve_gib = std::min(base_reserve_gib, g_vram_reserve_mib / 1024.0);
    }
#if defined(_WIN32)
    // Issues #10420 & #10739: Windows WDDM reserves ~0.85-1.2 GiB for desktop compositor / non-paging process budget.
    // On Windows HIP, hip_compat / core/device.cu already deducts DXGI (total - local.Budget) from fb unless STRATA_WDDM_BUDGET=0;
    // applying wddm_floor on top of DXGI-budgeted fb double-squeezed 8 GB cards to 0 pool slots (#10739).
    if (g_vram_reserve_mib < 0 && !arch.integrated) {
        if (const char* wr = std::getenv("NCX_WDDM_RESERVE_MIB")) {
            base_reserve_gib = std::max(base_reserve_gib, std::atof(wr) / 1024.0);
        } else {
            const double tb_gib = (double)tb / 1073741824.0;
#if defined(STRATA_USE_HIP)
            const char* wb = std::getenv("STRATA_WDDM_BUDGET");
            const bool dxgi_budgeted = (!wb || wb[0] != '0');
            if (dxgi_budgeted) {
                if (tb_gib <= 9.0) base_reserve_gib = std::min(base_reserve_gib, 0.20);
            } else {
                const double wddm_floor = tb_gib >= 11.0 ? 1.15 : 0.75;
                base_reserve_gib = std::max(base_reserve_gib, wddm_floor);
            }
#else
            const double wddm_floor = tb_gib >= 11.0 ? 1.15 : 0.75;
            base_reserve_gib = std::max(base_reserve_gib, wddm_floor);
#endif
        }
    }
#endif
    const double vision_res = vision_loaded_gpu ? 0.0 : vision_gib_plan;
    const size_t post_alloc_reserve = (size_t)((vision_res + mtp_gib_plan) * 1073741824.0) + history_reserve;
    size_t reserve = (size_t)(base_reserve_gib * 1073741824.0) + post_alloc_reserve;
    size_t ekv_hold = 0;
#if defined(STRATA_USE_HIP)
    // When HIP elastic KV is active, reserve room for KV growth so the expert pool never steals 100% of VRAM and OOMs kv_ensure().
    if (elastic_kv && !ekv.empty()) {
        size_t ekv_res = 0;
        for (const auto& b : ekv) ekv_res += b.reserved_bytes();
        const size_t free_est = std::min(budget_total > used_now ? budget_total - used_now : 0, fb);
        const size_t max_ekv_hold = free_est > reserve + (512ull << 20) ? (free_est - reserve - (512ull << 20)) : 0;
        ekv_hold = std::min(ekv_res, max_ekv_hold);
        reserve += ekv_hold;
    }
#endif
    // Issues #10420, #10435, #10660: when --vram-gib was explicitly supplied, budget_total already reflects the user's
    // --vram-reserve-mib (do not subtract base_reserve_gib a second time from budget_total); live fb still enforces reserve.
    const size_t budget_reserve = (vram_cap_gib > 0) ? (post_alloc_reserve + ekv_hold) : reserve;
    const size_t avail_budget = budget_total > used_now + budget_reserve ? budget_total - used_now - budget_reserve : 0;
    const size_t avail_free = fb > reserve ? fb - reserve : 0;
    const size_t avail = std::min(avail_budget, avail_free);
    uint32_t max_slab = 0;
    for (auto& x : pack.experts) max_slab = std::max(max_slab, x.bytes);
    tier.slot_bytes = max_slab;
    tier.full = !peer && (n4 + (64ull << 20) <= avail);
    // the table of every slab
    std::vector<ncx::ExpDesc> tab(total_experts);
    auto fix_flags = [&](const ncx::Expert& x) {
        // The real pack sets flags=3 on EVERY slab, MXFP4 included, but the MXFP4 slabs are the untouched native
        // checkpoint experts (stage3_qat_summary.mxfp4_slabs_bit_exact_untouched) and the pack's Python reference
        // never applies FWHT to them: only the S*_K / S2_E8P sides are rotated.
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    for (size_t i = 0; i < total_experts; ++i) {
        const ncx::Expert& x = pack.experts[i];
        tab[i].base = nullptr;
        tab[i].w2off = x.w2off;
        tab[i].c1 = x.c1;
        tab[i].c2 = x.c2;
        tab[i].flags = fix_flags(x);
    }
    h_tab_meta = tab;
    if (tier.full) {
#if defined(STRATA_USE_HIP)
        if (pack.is_gguf) {
            planned_bytes = used_now + n4;
            // Hardware A/B (Strix Halo 107.9 GiB Win UMA): compressed native IQ* (27.86 GiB) is faster on 256 GB/s UMA
            // AND avoids WDDM's single-allocation ceiling (~36-40 GiB); keep expert R4 opt-in via NCX_HIP_R4=2 with safe fallback.
            static const int r4_env = std::getenv("NCX_HIP_R4") ? std::atoi(std::getenv("NCX_HIP_R4")) : 0;
            const bool want_exp_r4 = (r4_env >= 2);
            const size_t r4_guard = (3ull << 30);
            const size_t r4_headroom = (want_exp_r4 && avail > n4 + r4_guard) ? (avail - n4 - r4_guard) : 0;
            const int n_moe = (int)pack.moe_ids.size();
            std::vector<uint8_t> r4_w1(n_moe, 0), r4_w2(n_moe, 0);
            size_t r4_extra_bytes = 0;
            int r4_sides_cnt = 0;
            if (r4_headroom > 0) {
                auto prio = [](int c) -> int {
                    switch (c) {
                        case ncx::C_IQ1_S:   return 650;
                        case ncx::C_IQ1_M:   return 600;
                        case ncx::C_IQ2_XXS: return 500;
                        case ncx::C_IQ2_XS:  return 450;
                        case ncx::C_IQ2_S:   return 400;
                        case ncx::C_IQ3_XXS: return 350;
                        case ncx::C_IQ3_S:   return 300;
                        default: return 0;
                    }
                };
                struct Cand { int ms; int side; int p; size_t delta; uint8_t r4c; };
                std::vector<Cand> cands;
                constexpr uint32_t R4_SLAB_BYTES = (uint32_t)((4096ull * 768ull / 256ull) * 144ull);  // 1,769,472 B (64B aligned)
                for (int ms = 0; ms < n_moe; ++ms) {
                    const auto& x0 = pack.experts[(size_t)ms * NEXP];
                    const int r1 = ncx::hip_r4_code_for_iq(x0.c1);
                    const int r2 = ncx::hip_r4_code_for_iq(x0.c2);
                    if (r1 && R4_SLAB_BYTES > x0.w1_raw_bytes)
                        cands.push_back({ms, 0, prio(x0.c1), (size_t)(R4_SLAB_BYTES - x0.w1_raw_bytes) * NEXP, (uint8_t)r1});
                    if (r2 && R4_SLAB_BYTES > x0.w2_raw_bytes)
                        cands.push_back({ms, 1, prio(x0.c2), (size_t)(R4_SLAB_BYTES - x0.w2_raw_bytes) * NEXP, (uint8_t)r2});
                }
                std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
                for (const auto& cd : cands) {
                    if (r4_extra_bytes + cd.delta <= r4_headroom) {
                        if (cd.side == 0) r4_w1[cd.ms] = cd.r4c;
                        else r4_w2[cd.ms] = cd.r4c;
                        r4_extra_bytes += cd.delta;
                        ++r4_sides_cnt;
                    }
                }
            }
            constexpr uint32_t R4_MAT_BYTES = (uint32_t)((4096ull * 768ull / 256ull) * 144ull);
            std::vector<uint64_t> dst_off(total_experts, 0);
            uint64_t total_alloc = 0;
            for (size_t i = 0; i < total_experts; ++i) {
                const int ms = (int)(i / NEXP);
                const auto& x = pack.experts[i];
                const uint32_t w1b = r4_w1[ms] ? R4_MAT_BYTES : ((x.w1_raw_bytes + 63u) & ~63u);
                const uint32_t w2b = r4_w2[ms] ? R4_MAT_BYTES : ((x.w2_raw_bytes + 63u) & ~63u);
                dst_off[i] = total_alloc;
                tab[i].w2off = w1b;
                tab[i].c1 = r4_w1[ms] ? r4_w1[ms] : x.c1;
                tab[i].c2 = r4_w2[ms] ? r4_w2[ms] : x.c2;
                total_alloc += (uint64_t)w1b + (uint64_t)w2b;
            }
            h_tab_meta = tab;
            planned_bytes = used_now + total_alloc;
            if (r4_sides_cnt > 0) {
                uint8_t* p_try = nullptr;
                if (cudaMalloc(&p_try, (size_t)total_alloc) == cudaSuccess) {
                    d_sec4 = p_try;
                    bytes_experts += (size_t)total_alloc;
                } else {
                    (void)cudaGetLastError();
                    std::fprintf(stderr, "[ncx] hip-r4: %.2f GiB single allocation rejected by driver; falling back to native IQ* (%.2f GiB)\n",
                                 total_alloc / 1073741824.0, n4 / 1073741824.0);
                    std::fill(r4_w1.begin(), r4_w1.end(), 0);
                    std::fill(r4_w2.begin(), r4_w2.end(), 0);
                    r4_sides_cnt = 0;
                    total_alloc = 0;
                    for (size_t i = 0; i < total_experts; ++i) {
                        const auto& x = pack.experts[i];
                        const uint32_t w1b = (x.w1_raw_bytes + 63u) & ~63u;
                        const uint32_t w2b = (x.w2_raw_bytes + 63u) & ~63u;
                        dst_off[i] = total_alloc;
                        tab[i].w2off = w1b;
                        tab[i].c1 = x.c1;
                        tab[i].c2 = x.c2;
                        total_alloc += (uint64_t)w1b + (uint64_t)w2b;
                    }
                    h_tab_meta = tab;
                    planned_bytes = used_now + total_alloc;
                    d_sec4 = dalloc<uint8_t>((size_t)total_alloc, &bytes_experts);
                }
            } else {
                d_sec4 = dalloc<uint8_t>((size_t)total_alloc, &bytes_experts);
            }
            const int NT = 4;
            std::vector<std::thread> th;
            std::atomic<size_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    uint8_t* d_tmp = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, (size_t)max_slab));
                    if (r4_sides_cnt > 0) CK(cudaMalloc(&d_tmp, (size_t)max_slab));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const size_t i = next.fetch_add(1);
                        if (i >= total_experts) break;
                        const int ms = (int)(i / NEXP);
                        const auto& x = pack.experts[i];
                        if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "gguf expert read failed\n"); std::exit(8); }
                        uint8_t* dst = d_sec4 + dst_off[i];
                        if (r4_w1[ms]) {
                            CK(cudaMemcpyAsync(d_tmp, hb, x.w1_raw_bytes, cudaMemcpyHostToDevice, s2));
                            ncx::launch_repack_iq_to_r4_hip(x.c1, d_tmp, dst, (4096LL * 768LL) >> 8, s2);
                        } else {
                            CK(cudaMemcpyAsync(dst, hb, x.w1_raw_bytes, cudaMemcpyHostToDevice, s2));
                        }
                        if (r4_w2[ms]) {
                            CK(cudaMemcpyAsync(d_tmp + x.w2off, hb + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, s2));
                            ncx::launch_repack_iq_to_r4_hip(x.c2, d_tmp + x.w2off, dst + tab[i].w2off, (768LL * 4096LL) >> 8, s2);
                        } else {
                            CK(cudaMemcpyAsync(dst + tab[i].w2off, hb + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, s2));
                        }
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    if (d_tmp) CK(cudaFree(d_tmp));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
            for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + dst_off[i];
            d_exp = dalloc<ncx::ExpDesc>(tab.size());
            CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            if (r4_sides_cnt > 0)
                std::fprintf(stderr, "[ncx] experts: FULL + HIP lossless R4 repack (%d/%d MoE sides, +%.2f GiB) = %.2f GiB in VRAM, %.1fs\n",
                             r4_sides_cnt, n_moe * 2, r4_extra_bytes / 1073741824.0, bytes_experts / 1073741824.0, now_s() - t0);
            else
                std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
            return;
        }
#else
        if (pack.is_gguf) {
            static const bool r4_exp_env = !std::getenv("NCX_R4_EXPERTS") || std::atoi(std::getenv("NCX_R4_EXPERTS")) != 0;
            constexpr uint64_t R4_MAT_BYTES = (uint64_t)(IDIM * LAT / 256) * 144ull;  // 12288 * 144 = 1,769,472 B
            uint64_t r4_total = 0;
            bool any_r4 = false;
            std::vector<uint64_t> r4_off(total_experts, 0);
            std::vector<uint32_t> r4_w2off(total_experts, 0);
            for (size_t i = 0; i < total_experts; ++i) {
                const auto& x = pack.experts[i];
                const uint8_t rc1 = ncx::r4_code_for(x.c1), rc2 = ncx::r4_code_for(x.c2);
                if (rc1 || rc2) any_r4 = true;
                const uint32_t b1 = rc1 ? (uint32_t)R4_MAT_BYTES : x.w2off;
                const uint32_t b2 = rc2 ? (uint32_t)R4_MAT_BYTES : (x.bytes - x.w2off);
                r4_off[i] = r4_total;
                r4_w2off[i] = b1;
                r4_total += (uint64_t)b1 + (uint64_t)b2;
            }
            const bool full_r4 = r4_exp_env && any_r4 && (r4_total + (2ull << 30) <= avail);
            if (full_r4) {
                planned_bytes = used_now + r4_total;
                d_sec4 = dalloc<uint8_t>((size_t)r4_total, &bytes_experts);
                const int NT = 4;
                std::vector<std::thread> th;
                std::atomic<size_t> next{0};
                for (int t = 0; t < NT; ++t)
                    th.emplace_back([&]() {
                        CK(cudaSetDevice(0));
                        uint8_t* hb = nullptr;
                        uint8_t* d_tmp = nullptr;
                        cudaStream_t s2;
                        CK(cudaMallocHost(&hb, (size_t)max_slab));
                        CK(cudaMalloc(&d_tmp, (size_t)max_slab));
                        CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                        while (true) {
                            const size_t i = next.fetch_add(1);
                            if (i >= total_experts) break;
                            const auto& x = pack.experts[i];
                            if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "gguf expert read failed\n"); std::exit(8); }
                            CK(cudaMemcpyAsync(d_tmp, hb, x.bytes, cudaMemcpyHostToDevice, s2));
                            uint8_t* dst = d_sec4 + r4_off[i];
                            const uint8_t rc1 = ncx::r4_code_for(x.c1), rc2 = ncx::r4_code_for(x.c2);
                            if (rc1) ncx::launch_repack_iq_to_r4(x.c1, d_tmp, dst, (size_t)(IDIM * LAT / 256), s2);
                            else CK(cudaMemcpyAsync(dst, d_tmp, x.w2off, cudaMemcpyDeviceToDevice, s2));
                            if (rc2) ncx::launch_repack_iq_to_r4(x.c2, d_tmp + x.w2off, dst + r4_w2off[i], (size_t)(IDIM * LAT / 256), s2);
                            else CK(cudaMemcpyAsync(dst + r4_w2off[i], d_tmp + x.w2off, x.bytes - x.w2off, cudaMemcpyDeviceToDevice, s2));
                            CK(cudaStreamSynchronize(s2));
                        }
                        CK(cudaStreamDestroy(s2));
                        CK(cudaFree(d_tmp));
                        CK(cudaFreeHost(hb));
                    });
                for (auto& x : th) x.join();
                for (size_t i = 0; i < total_experts; ++i) {
                    const auto& x = pack.experts[i];
                    tab[i].base = d_sec4 + r4_off[i];
                    tab[i].w2off = r4_w2off[i];
                    if (const uint8_t rc1 = ncx::r4_code_for(x.c1)) tab[i].c1 = rc1;
                    if (const uint8_t rc2 = ncx::r4_code_for(x.c2)) tab[i].c2 = rc2;
                }
                d_exp = dalloc<ncx::ExpDesc>(tab.size());
                CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
                if (!std::getenv("NCX_W2P")) ncx::set_expert_shapes(acfg.w1_rows_per_warp, 4, acfg.expert_int8 ? 1 : 0);
                std::fprintf(stderr, "[ncx] experts: FULL (100%% R4), %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
                return;
            }
            planned_bytes = used_now + n4;
            d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
            // Pack all GGUF experts sequentially into d_sec4 using 4 parallel threads + pinned staging
            std::vector<uint64_t> dst_off(total_experts, 0);
            uint64_t cur = 0;
            for (size_t i = 0; i < total_experts; ++i) {
                dst_off[i] = cur;
                cur += pack.experts[i].bytes;
            }
            const int NT = 4;
            std::vector<std::thread> th;
            std::atomic<size_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, (size_t)max_slab));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const size_t i = next.fetch_add(1);
                        if (i >= total_experts) break;
                        const auto& x = pack.experts[i];
                        if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "gguf expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_sec4 + dst_off[i], hb, x.bytes, cudaMemcpyHostToDevice, s2));
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
            for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + dst_off[i];
            h_tab_raw = tab;
            // Surplus-VRAM partial evictable R4 cache (e.g. 48 GB cards): repack hottest IQ1-IQ3 experts
            size_t r4_repacked_n = 0;
            if (r4_exp_env && any_r4 && avail > n4 + (2ull << 30)) {
                const size_t extra_cap = avail - n4 - (2ull << 30);
                std::vector<size_t> prio;
                prio.reserve(total_experts);
                for (size_t i = 0; i < total_experts; ++i) {
                    if (ncx::r4_code_for(pack.experts[i].c1) && ncx::r4_code_for(pack.experts[i].c2)) prio.push_back(i);
                }
                std::stable_sort(prio.begin(), prio.end(), [&](size_t a, size_t b) {
                    return pack.experts[a].p_hit > pack.experts[b].p_hit;
                });
                const size_t slab_r4 = (size_t)(2ull * R4_MAT_BYTES);
                const size_t n_fit = std::min(prio.size(), extra_cap / slab_r4);
                if (n_fit >= 64) {
                    const size_t eb = n_fit * slab_r4;
                    if (cudaMalloc(&d_r4_extra, eb) == cudaSuccess) {
                        r4_extra_bytes = eb;
                        bytes_experts += eb;
                        r4_extra_active = true;
                        for (size_t k = 0; k < n_fit; ++k) {
                            const size_t i = prio[k];
                            const auto& x = pack.experts[i];
                            uint8_t* dst = d_r4_extra + k * slab_r4;
                            ncx::launch_repack_iq_to_r4(x.c1, tab[i].base, dst, (size_t)(IDIM * LAT / 256), st);
                            ncx::launch_repack_iq_to_r4(x.c2, tab[i].base + x.w2off, dst + R4_MAT_BYTES, (size_t)(IDIM * LAT / 256), st);
                            tab[i].base = dst;
                            tab[i].w2off = (uint32_t)R4_MAT_BYTES;
                            tab[i].c1 = ncx::r4_code_for(x.c1);
                            tab[i].c2 = ncx::r4_code_for(x.c2);
                        }
                        CK(cudaStreamSynchronize(st));
                        r4_repacked_n = n_fit;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
            }
            d_exp = dalloc<ncx::ExpDesc>(tab.size());
            CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            ncx::set_iq_dedup(false);
            if (r4_repacked_n > 0)
                std::fprintf(stderr, "[ncx] experts: FULL + %zu/%zu R4 cache (evictable %.2f GiB), %.2f GiB total in VRAM, %.1fs\n",
                             r4_repacked_n, total_experts, r4_extra_bytes / 1073741824.0, bytes_experts / 1073741824.0, now_s() - t0);
            else
                std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
            return;
        }
#endif
        planned_bytes = used_now + n4;
        d_sec4 = dalloc<uint8_t>((size_t)n4, &bytes_experts);
        if (false) {
        } else {
            // sequential large pread() into pinned buffers by 4 threads, each with its own stream (disk read overlaps the copy)
            const size_t CH = 128ull << 20;
            const int NT = 4;
            std::vector<std::thread> th;
            std::atomic<uint64_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, CH));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const uint64_t o = next.fetch_add(CH);
                        if (o >= n4) break;
                        const size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
                        if (!pack.pread_all(hb, pack.sec_off[4] + o, n)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_sec4 + o, hb, n, cudaMemcpyHostToDevice, s2));
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
            for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + (pack.experts[i].off - pack.sec_off[4]);
        }
        d_exp = dalloc<ncx::ExpDesc>(tab.size());
        CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        std::fprintf(stderr, "[ncx] experts: FULL, %.2f GiB in VRAM, %.1fs\n", bytes_experts / 1073741824.0, now_s() - t0);
        return;
    }
    // ---- POOL ----
    // Exact-size packing: the hot slots are as large as the slab of the expert seeded into them (the pack mixes slab sizes from
    // 1680 to 3264 KiB), the scratch slots used by prefill batches stay uniform at the largest size.
    size_t pool_bytes = avail & ~(size_t)16383;
    std::vector<int> order(total_experts);
    std::iota(order.begin(), order.end(), 0);
    // Traffic-density + layer-priority sorting (p_hit * layer_slot_weight / slab_bytes): packs more expected hits per byte of VRAM, pinned RAM, and pageable RAM.
    // Fallback when all experts carry a uniform (or missing) routing prior: interleave round-robin across layers (rank_in_layer first, then layer weight) so no large-slab layer is starved.
    static const bool sort_density = !std::getenv("NCX_SORT_DENSITY") || std::atoi(std::getenv("NCX_SORT_DENSITY")) != 0;
    float p_min = total_experts ? pack.experts[0].p_hit : 0.f;
    float p_max = p_min;
    for (size_t i = 1; i < total_experts; ++i) {
        const float ph = pack.experts[i].p_hit;
        if (ph < p_min) p_min = ph;
        if (ph > p_max) p_max = ph;
    }
    const bool uniform_prior = (p_max <= 0.f) || ((p_max - p_min) <= 1e-7f * std::max(1.0f, p_max));
    const bool peer_balance = peer && std::getenv("NCX_PEER_BALANCE") && std::atoi(std::getenv("NCX_PEER_BALANCE")) != 0;
    if (peer_balance && total_experts % NEXP == 0) {
        // Balance GPU1 work and PCIe traffic by giving every MoE layer the same staged byte
        // budget: GPU0 hot slots absorb the per-layer byte differences (late layers have
        // larger expert slabs) instead of forcing every late layer to stream 2x the bytes.
        const size_t n_moe = total_experts / NEXP;
        std::vector<std::vector<int>> lane(n_moe);
        std::vector<size_t> rem_bytes(n_moe, 0);
        size_t total_rem = 0;
        for (size_t g = 0; g < total_experts; ++g) {
            if (g < peer_own1.size() && peer_own1[g]) continue;
            lane[g / NEXP].push_back((int)g);
            rem_bytes[g / NEXP] += pack.experts[g].bytes;
            total_rem += pack.experts[g].bytes;
        }
        auto cmp = [&](int a, int b) {
            const auto& xa = pack.experts[(size_t)a];
            const auto& xb = pack.experts[(size_t)b];
            const double wa = (double)xa.p_hit * (double)layer_slot_weight(a / NEXP);
            const double wb = (double)xb.p_hit * (double)layer_slot_weight(b / NEXP);
            if (sort_density) {
                const double da = wa / (double)std::max<uint32_t>(1u, xa.bytes);
                const double db = wb / (double)std::max<uint32_t>(1u, xb.bytes);
                if (da != db) return da > db;
            }
            if (wa != wb) return wa > wb;
            return a < b;
        };
        const bool count_bal = std::getenv("NCX_PEER_COUNT") && std::atoi(std::getenv("NCX_PEER_COUNT")) != 0;
        if (count_bal) {
            // Equal active-expert count across layers: pure p_hit order within each layer.
            for (auto& v : lane) std::stable_sort(v.begin(), v.end(), [&](int a, int b) {
                const float pa = pack.experts[(size_t)a].p_hit, pb = pack.experts[(size_t)b].p_hit;
                if (pa != pb) return pa > pb;
                return a < b;
            });
        } else {
            for (auto& v : lane) std::sort(v.begin(), v.end(), cmp);
        }
        static const bool hot_lowheat = std::getenv("NCX_HOT_LOWHEAT") && std::atoi(std::getenv("NCX_HOT_LOWHEAT")) != 0;
        if (hot_lowheat) for (auto& v : lane) std::reverse(v.begin(), v.end());
        const int neq_est = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);
        int nscratch_est = std::min(std::max(acfg.scratch_min, neq_est / std::max(1, acfg.scratch_div)), acfg.scratch_max);
        nscratch_est = std::max(2, std::min(nscratch_est, std::max(2, neq_est / 2)));
        const size_t hot_budget = pool_bytes - (size_t)nscratch_est * tier.slot_bytes;
        const size_t cold_target = total_rem > hot_budget ? (total_rem - hot_budget) / n_moe : 0;
        static const bool hot_uniform = std::getenv("NCX_HOT_UNIFORM") && std::atoi(std::getenv("NCX_HOT_UNIFORM")) != 0;
        const size_t hot_quota_uniform = hot_budget / n_moe;
        std::vector<std::vector<int>> hot_lane(n_moe), cold_lane(n_moe);
        if (count_bal) {
            // Give every layer the same number of resident hot slots (top p_hit non-peer
            // experts), constrained by the total hot byte budget. Complemented with the
            // count-balanced peer plan, GPU1 processes the same number of experts per layer.
            auto prefix = [&](size_t m, size_t n, size_t* sum) {
                size_t acc = 0, cnt = 0;
                for (int g : lane[m]) {
                    if (cnt >= n) break;
                    acc += pack.experts[(size_t)g].bytes;
                    ++cnt;
                }
                *sum = acc;
                return cnt;
            };
            size_t lo = 0, hi = (size_t)NEXP;
            while (lo < hi) {
                const size_t mid = (lo + hi + 1) / 2;
                size_t need = 0;
                for (size_t m = 0; m < n_moe; ++m) {
                    size_t s = 0; prefix(m, mid, &s);
                    need += s;
                    if (need > hot_budget) break;
                }
                if (need <= hot_budget) lo = mid; else hi = mid - 1;
            }
            const size_t nh = lo;
            size_t used_total = 0;
            for (size_t m = 0; m < n_moe; ++m) {
                size_t idx = 0;
                for (int g : lane[m]) {
                    if (idx < nh) { hot_lane[m].push_back(g); used_total += pack.experts[(size_t)g].bytes; }
                    else cold_lane[m].push_back(g);
                    ++idx;
                }
            }
            size_t left = hot_budget > used_total ? hot_budget - used_total : 0;
            bool progress = true;
            while (progress && left > 0) {
                progress = false;
                for (size_t m = 0; m < n_moe; ++m) {
                    if (cold_lane[m].empty()) continue;
                    const int g = cold_lane[m].front();
                    const size_t b = pack.experts[(size_t)g].bytes;
                    if (b > left) continue;
                    hot_lane[m].push_back(g);
                    cold_lane[m].erase(cold_lane[m].begin());
                    left -= b; progress = true;
                }
            }
            if (std::getenv("NCX_HOT_DBG") && std::atoi(std::getenv("NCX_HOT_DBG")) != 0) {
                std::fprintf(stderr, "[count-bal] nh=%zu hot_left=%zu\n", nh, left);
            }
        } else {
        static const bool hot_count = std::getenv("NCX_HOT_COUNT") && std::atoi(std::getenv("NCX_HOT_COUNT")) != 0;
        if (hot_count) {
            // Equal hot-expert count per layer, pure p_hit priority, leaving GPU1's
            // resident plan untouched. Fits the same hot byte budget.
            for (auto& v : lane) std::stable_sort(v.begin(), v.end(), [&](int a, int b) {
                const float pa = pack.experts[(size_t)a].p_hit, pb = pack.experts[(size_t)b].p_hit;
                if (pa != pb) return pa > pb;
                return a < b;
            });
            auto prefix_bytes = [&](size_t m, size_t n) {
                size_t acc = 0, cnt = 0;
                for (int g : lane[m]) {
                    if (cnt >= n) break;
                    acc += pack.experts[(size_t)g].bytes;
                    ++cnt;
                }
                return acc;
            };
            size_t lo = 0, hi = (size_t)NEXP;
            while (lo < hi) {
                const size_t mid = (lo + hi + 1) / 2;
                size_t need = 0;
                bool fits = true;
                for (size_t m = 0; m < n_moe; ++m) {
                    need += prefix_bytes(m, mid);
                    if (need > hot_budget) { fits = false; break; }
                }
                if (fits) lo = mid; else hi = mid - 1;
            }
            const size_t nh = lo;
            size_t used_total = 0;
            for (size_t m = 0; m < n_moe; ++m) {
                size_t idx = 0;
                for (int g : lane[m]) {
                    if (idx < nh) { hot_lane[m].push_back(g); used_total += pack.experts[(size_t)g].bytes; }
                    else cold_lane[m].push_back(g);
                    ++idx;
                }
            }
            size_t left = hot_budget > used_total ? hot_budget - used_total : 0;
            bool progress = true;
            while (progress && left > 0) {
                progress = false;
                for (size_t m = 0; m < n_moe; ++m) {
                    if (cold_lane[m].empty()) continue;
                    const int g = cold_lane[m].front();
                    const size_t b = pack.experts[(size_t)g].bytes;
                    if (b > left) continue;
                    hot_lane[m].push_back(g);
                    cold_lane[m].erase(cold_lane[m].begin());
                    left -= b; progress = true;
                }
            }
            if (std::getenv("NCX_HOT_DBG") && std::atoi(std::getenv("NCX_HOT_DBG")) != 0) {
                std::fprintf(stderr, "[hot-count] nh=%zu hot_left=%zu\n", nh, left);
            }
        } else {
        for (size_t m = 0; m < n_moe; ++m) {
            const size_t quota = hot_uniform ? std::min(rem_bytes[m], hot_quota_uniform)
                                             : (rem_bytes[m] > cold_target ? rem_bytes[m] - cold_target : 0);
            size_t used = 0;
            for (int g : lane[m]) {
                const size_t b = pack.experts[(size_t)g].bytes;
                if (used + b <= quota) { hot_lane[m].push_back(g); used += b; }
                else cold_lane[m].push_back(g);
            }
        }
        const char* floor_env = std::getenv("NCX_HOT_FLOOR");
        if (floor_env && std::atoi(floor_env) > 0) {
            const size_t floor_n = (size_t)std::atoi(floor_env);
            size_t extra = 0;
            for (size_t m = 0; m < n_moe; ++m) {
                while (hot_lane[m].size() < floor_n && !cold_lane[m].empty()) {
                    const int g = cold_lane[m].front();
                    cold_lane[m].erase(cold_lane[m].begin());
                    hot_lane[m].push_back(g);
                    extra += pack.experts[(size_t)g].bytes;
                }
            }
            // Pay for the floor by trimming the coldest suffix across donor lanes above the floor.
            while (extra > 0) {
                int best = -1;
                float bestp = 1e30f;
                for (size_t m = 0; m < n_moe; ++m) {
                    if (hot_lane[m].size() <= floor_n) continue;
                    const float p = pack.experts[(size_t)hot_lane[m].back()].p_hit;
                    if (best < 0 || p < bestp) { best = (int)m; bestp = p; }
                }
                if (best < 0) break;
                auto& hl = hot_lane[(size_t)best];
                const int g = hl.back(); hl.pop_back();
                const size_t b = pack.experts[(size_t)g].bytes;
                extra = b >= extra ? 0 : extra - b;
                cold_lane[(size_t)best].insert(cold_lane[(size_t)best].begin(), g);
            }
            if (std::getenv("NCX_HOT_DBG") && std::atoi(std::getenv("NCX_HOT_DBG")) != 0)
                std::fprintf(stderr, "[hot-floor] floor=%zu leftover_extra=%zu\n", floor_n, extra);
        }
        if (const char* adj = std::getenv("NCX_HOT_ADJUST")) {
            // Manual per-layer hot-count deltas: layer:+n grows from the cold head (next p_hit),
            // layer:-n trims the cold tail. Positive totals are paid by the listed negative donors.
            std::vector<int> delta(n_moe, 0);
            const char* q = adj;
            while (*q) {
                while (*q == ',' || *q == ' ') ++q;
                if (!*q) break;
                char* end = nullptr;
                const long m = std::strtol(q, &end, 10);
                if (end == q || *end != ':' || m < 0 || (size_t)m >= n_moe) break;
                q = end + 1;
                const long d = std::strtol(q, &end, 10);
                if (end == q) break;
                delta[(size_t)m] += (int)d;
                q = end;
            }
            size_t added = 0;
            static const bool adj_cold = std::getenv("NCX_HOT_ADJUST_COLD") && std::atoi(std::getenv("NCX_HOT_ADJUST_COLD")) != 0;
            for (size_t m = 0; m < n_moe; ++m) {
                for (int k = 0; k < delta[m] && !cold_lane[m].empty(); ++k) {
                    int g;
                    if (adj_cold) {
                        g = cold_lane[m].back();
                        cold_lane[m].pop_back();
                    } else {
                        g = cold_lane[m].front();
                        cold_lane[m].erase(cold_lane[m].begin());
                    }
                    hot_lane[m].push_back(g);
                    added += pack.experts[(size_t)g].bytes;
                }
            }
            size_t removed = 0;
            for (size_t m = 0; m < n_moe; ++m) {
                for (int k = 0; k < -delta[m] && !hot_lane[m].empty(); ++k) {
                    const int g = hot_lane[m].back();
                    hot_lane[m].pop_back();
                    cold_lane[m].insert(cold_lane[m].begin(), g);
                    removed += pack.experts[(size_t)g].bytes;
                }
            }
            while (removed < added) {
                int best = -1; float bestp = 1e30f;
                for (size_t m = 0; m < n_moe; ++m) {
                    if (hot_lane[m].empty()) continue;
                    const float p = pack.experts[(size_t)hot_lane[m].back()].p_hit;
                    if (best < 0 || p < bestp) { best = (int)m; bestp = p; }
                }
                if (best < 0) break;
                auto& hl = hot_lane[(size_t)best];
                const int g = hl.back(); hl.pop_back();
                removed += pack.experts[(size_t)g].bytes;
                cold_lane[(size_t)best].insert(cold_lane[(size_t)best].begin(), g);
            }
            if (std::getenv("NCX_HOT_DBG") && std::atoi(std::getenv("NCX_HOT_DBG")) != 0)
                std::fprintf(stderr, "[hot-adjust] added=%zu removed=%zu\n", added, removed);
        }
        if (hot_uniform) {
            // Spend any per-layer granularity remainder on the coldest remaining experts lane by lane.
            size_t used_total = 0;
            for (size_t m = 0; m < n_moe; ++m) for (int g : hot_lane[m]) used_total += pack.experts[(size_t)g].bytes;
            size_t left = hot_budget > used_total ? hot_budget - used_total : 0;
            for (size_t m = 0; m < n_moe && left > 0; ++m) {
                while (!cold_lane[m].empty()) {
                    const int g = cold_lane[m].front();
                    const size_t b = pack.experts[(size_t)g].bytes;
                    if (b > left) break;
                    hot_lane[m].push_back(g);
                    cold_lane[m].erase(cold_lane[m].begin());
                    left -= b;
                }
            }
        }
        }
        }
        // The elastic pool places its first 16 slots at max slab size, so lead with max-size
        // slabs; interleave the rest by within-layer rank so the prefill borrow evicts a
        // proportional, low-priority tail from every layer instead of gutting late layers.
        order.clear();
        order.reserve(total_experts);
        for (size_t m = 0; m < n_moe && order.size() < 16; ++m) {
            for (auto it = hot_lane[m].begin(); it != hot_lane[m].end() && order.size() < 16;) {
                if (pack.experts[(size_t)*it].bytes >= tier.slot_bytes) { order.push_back(*it); it = hot_lane[m].erase(it); }
                else ++it;
            }
        }
        // Byte-balanced eviction tail: the prefill borrow consumes the last ~50 MiB of hot
        // slabs in every layer.  Keep a safe prefix of the hottest experts per layer and merge
        // each layer's coldest suffix byte-fairly so any suffix of the order evicts nearly the
        // same byte count from every layer (equalizes post-borrow staged bytes and PCIe time).
        std::vector<std::vector<int>> ev_lane(n_moe);
        std::vector<size_t> pref_end(n_moe, 0), hot_bytes_lane(n_moe, 0);
        size_t tail_bytes = ~(size_t)0;
        for (size_t m = 0; m < n_moe; ++m) {
            size_t hb = 0;
            for (int g : hot_lane[m]) hb += pack.experts[(size_t)g].bytes;
            hot_bytes_lane[m] = hb;
            if (hb && hb < tail_bytes) tail_bytes = hb;
        }
        if (tail_bytes == ~(size_t)0) tail_bytes = 0;
        for (size_t m = 0; m < n_moe; ++m) {
            // Equal byte suffix per layer: the merge below then guarantees every suffix of the
            // order evicts the same byte count from every layer, whatever the borrow size.
            size_t acc = 0, cut = hot_lane[m].size();
            while (cut > 0 && acc < tail_bytes) {
                --cut;
                acc += pack.experts[(size_t)hot_lane[m][cut]].bytes;
            }
            pref_end[m] = cut;
            ev_lane[m].assign(hot_lane[m].begin() + (std::ptrdiff_t)cut, hot_lane[m].end());
        }
        // Safe prefixes interleaved by rank (still keeps every layer represented if borrow grows).
        for (size_t r = 0;; ++r) {
            bool any = false;
            for (size_t m = 0; m < n_moe; ++m)
                if (r < pref_end[m]) { order.push_back(hot_lane[m][r]); any = true; }
            if (!any) break;
        }
        // Coldest suffix merged by bytes consumed; order end is the coldest slabs of every layer.
        std::vector<size_t> eptr(n_moe, 0), eused(n_moe, 0);
        for (;;) {
            int best = -1;
            size_t best_used = ~(size_t)0;
            for (size_t m = 0; m < n_moe; ++m) {
                if (eptr[m] >= ev_lane[m].size()) continue;
                if (best < 0 || eused[m] < best_used) { best = (int)m; best_used = eused[m]; }
            }
            if (best < 0) break;
            const int g = ev_lane[(size_t)best][eptr[(size_t)best]++];
            order.push_back(g);
            eused[(size_t)best] += pack.experts[(size_t)g].bytes;
        }
        for (size_t r = 0;; ++r) {
            bool any = false;
            for (size_t m = 0; m < n_moe; ++m)
                if (r < cold_lane[m].size()) { order.push_back(cold_lane[m][r]); any = true; }
            if (!any) break;
        }
        if (std::getenv("NCX_HOT_DBG") && std::atoi(std::getenv("NCX_HOT_DBG")) != 0) {
            for (size_t m = 0; m < n_moe; ++m) {
                size_t hn = hot_lane[m].size(), hb = 0, cn = cold_lane[m].size(), cb = 0, rn = 0, rb = 0;
                double hp = 0, cp = 0, rp = 0;
                for (int g : hot_lane[m]) { hb += pack.experts[(size_t)g].bytes; hp += pack.experts[(size_t)g].p_hit; }
                for (int g : cold_lane[m]) { cb += pack.experts[(size_t)g].bytes; cp += pack.experts[(size_t)g].p_hit; }
                for (size_t g = 0; g < NEXP; ++g) {
                    const size_t gi = m * NEXP + g;
                    if (gi < peer_own1.size() && peer_own1[gi]) { rb += pack.experts[gi].bytes; rp += pack.experts[gi].p_hit; ++rn; }
                }
                std::fprintf(stderr, "[hot-dbg] m=%zu hotn=%zu hotb=%zu hotp=%.3f coldn=%zu coldb=%zu coldp=%.3f peer1n=%zu peer1b=%zu peer1p=%.3f\n",
                             m, hn, hb, hp, cn, cb, cp, rn, rb, rp);
            }
        }
    } else if (uniform_prior) {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const int ea = a % NEXP, eb = b % NEXP;
            if (ea != eb) return ea < eb;
            const float lwa = layer_slot_weight(a / NEXP);
            const float lwb = layer_slot_weight(b / NEXP);
            if (lwa != lwb) return lwa > lwb;
            return (a / NEXP) < (b / NEXP);
        });
    } else {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const auto& xa = pack.experts[(size_t)a];
            const auto& xb = pack.experts[(size_t)b];
            const double wa = (double)xa.p_hit * (double)layer_slot_weight(a / NEXP);
            const double wb = (double)xb.p_hit * (double)layer_slot_weight(b / NEXP);
            if (sort_density) {
                const double da = wa / (double)std::max<uint32_t>(1u, xa.bytes);
                const double db = wb / (double)std::max<uint32_t>(1u, xb.bytes);
                if (da != db) return da > db;
            }
            return wa > wb;
        });
    }
    // One filtered order drives slot sizing, RAM pinning, calibration and seeding in --peer-pool mode.
    if (peer) order.erase(std::remove_if(order.begin(), order.end(), [&](int g) { return peer_own1[(size_t)g] != 0; }), order.end());
    // Graceful OOM backoff (Issue #10435): if desktop compositor / driver fragmentation rejects the full pool allocation, step down cleanly instead of exiting.
    // When elastic KV is active, back the pool with CUDA VMM (PoolArena) so tail hot slots can be unmapped dynamically to feed 128K-512K-1M KV growth without OOM.
    for (int attempt = 0; attempt < 8; ++attempt) {
        const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);
        if (neq < MIN_POOL_SLOTS) { std::fprintf(stderr, "[ncx] VRAM budget too small for the expert pool (%d slots; minimum %d)\n", neq, MIN_POOL_SLOTS); std::exit(6); }
        if (kv_elastic && pool_arena.init(0, pool_bytes)) {
            pool_elastic = true;
            tier.d_pool = pool_arena.base();
            pool_bytes = pool_arena.mapped_bytes();
            bytes_experts += pool_bytes;
            break;
        }
        uint8_t* p = nullptr;
        if (cudaMalloc(&p, pool_bytes) == cudaSuccess) {
            tier.d_pool = p;
            bytes_experts += pool_bytes;
            break;
        }
        (void)cudaGetLastError();
        const size_t step = 256ull << 20;
        if (pool_bytes <= step + (size_t)MIN_POOL_SLOTS * tier.slot_bytes) {
            std::fprintf(stderr, "[ncx] VRAM allocation failed for expert pool (%.2f GiB)\n", pool_bytes / 1073741824.0);
            std::exit(2);
        }
        pool_bytes = (pool_bytes - step) & ~(size_t)16383;
        std::fprintf(stderr, "[ncx] expert pool cudaMalloc retry at %.2f GiB\n", pool_bytes / 1073741824.0);
    }
    const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);
    tier.nscratch = std::min(std::max(acfg.scratch_min, neq / std::max(1, acfg.scratch_div)), acfg.scratch_max);
    tier.nscratch = std::max(2, std::min(tier.nscratch, std::max(2, neq / 2)));
    const size_t scratch_bytes = (size_t)tier.nscratch * tier.slot_bytes;
    const size_t hot_bytes = pool_bytes - scratch_bytes;
    {
        const int min_full = std::min<int>(std::max(0, neq - tier.nscratch), 16);
        size_t off = pool_elastic ? scratch_bytes : 0;
        const size_t hot_limit = off + hot_bytes;
        int nh = 0, nfull = 0;
        if (pool_elastic) {
            // Elastic VMM pool: place scratch at [0, scratch_bytes) and max-slab hot slots FIRST so tail shrinking
            // for long-context KV growth never unmaps scratch or leaves pick_victim without a max-slab slot.
            for (int i = 0; i < min_full && off + tier.slot_bytes <= hot_limit && nh < (int)order.size(); ++i) {
                tier.slot_off.push_back(off);
                tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
                off += tier.slot_bytes;
                ++nh;
                ++nfull;
            }
            for (size_t oi = (size_t)nh; oi < order.size(); ++oi) {
                const uint32_t b = pack.experts[(size_t)order[oi]].bytes;
                if (off + b > hot_limit) break;
                tier.slot_off.push_back(off);
                tier.slot_cap.push_back(b);
                off += b;
                ++nh;
                if (b >= tier.slot_bytes) ++nfull;
            }
        } else {
            for (int g : order) {
                // A peer can take every large hot slab. Keep one slot able to admit any decode miss.
                const uint32_t b = (peer && nh == 0) ? max_slab : pack.experts[(size_t)g].bytes;
                if (off + b > hot_limit) break;
                tier.slot_off.push_back(off);
                tier.slot_cap.push_back(b);
                off += b;
                ++nh;
                if (b >= tier.slot_bytes) ++nfull;
            }
            // Guarantee at least min_full max-slab hot slots so pick_victim never deadlocks on largest slabs.
            if (nfull < min_full && nh > 0) {
                while (nh > 0 && hot_limit - off < (size_t)(min_full - nfull) * tier.slot_bytes) {
                    const uint32_t cap = tier.slot_cap.back();
                    if (cap >= tier.slot_bytes) --nfull;
                    off -= cap;
                    tier.slot_off.pop_back();
                    tier.slot_cap.pop_back();
                    --nh;
                }
                while (nfull < min_full && off + tier.slot_bytes <= hot_limit && nh < (int)total_experts) {
                    tier.slot_off.push_back(off);
                    tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
                    off += tier.slot_bytes;
                    ++nh;
                    ++nfull;
                }
            }
        }
        tier.nhot = nh;
        tier.nhot_active = nh;
        size_t sc_off = pool_elastic ? 0 : off;
        for (int i = 0; i < tier.nscratch; ++i) {
            tier.slot_off.push_back(sc_off);
            tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
            sc_off += tier.slot_bytes;
        }
        tier.nslots = nh + tier.nscratch;
    }
    planned_bytes = used_now + pool_bytes;
    tier.slot_g.assign((size_t)tier.nslots, -1);
    tier.last.assign((size_t)tier.nslots, 0);
    tier.res.assign(total_experts, -1);
    tier.pin_off.assign(total_experts, -1);
    tier.miss_heat.assign(total_experts, 0);
    tier.heat.assign(total_experts, 0.f);
    for (size_t i = 0; i < total_experts; ++i) tier.heat[i] = std::min(2.0f, std::max(0.05f, pack.experts[i].p_hit * 25.0f));  // gentle prior [0.05..2.0] so active prompt locality adapts within 2-3 hits
    CK(cudaStreamCreateWithFlags(&stc, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_copy, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_ids, cudaEventDisableTiming));
    for (int i = 0; i < 2; ++i) { CK(cudaEventCreateWithFlags(&ev_cp[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_comp[i], cudaEventDisableTiming)); }
    {
        int thr = cpu_threads;
        if (thr < 0) {
            const unsigned hc = std::thread::hardware_concurrency();
            thr = (hc >= 8) ? (int)std::min<unsigned>(16, std::max(4u, hc / 2)) : 0;
        }
        if (cpu_threads < 0 && thr == 0 && acfg.cpu_on_pool_frac > 0 && (double)tier.nslots < acfg.cpu_on_pool_frac * (double)total_experts) thr = (int)std::min<unsigned>(8, std::max(1u, std::thread::hardware_concurrency()));  // sp-fleet: Turing with a small pool
        const char* cpu_env = std::getenv("NCX_CPU_EXPERTS");
        const bool cpu_explicit = (cpu_threads >= 0) || (cpu_env != nullptr);
        const int probe_thr = cpu_env ? std::atoi(cpu_env) : thr;
#if defined(STRATA_USE_HIP)
        // AMD / HIP: probe pinned H2D bandwidth with ASPM wake-up retries (PR #10436) so Gen1 idle sleep never misclassifies fast links.
        if (probe_thr > 0) {
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t pb = 32u << 20;
            if (cudaMallocHost(&hp, pb) == cudaSuccess && cudaMalloc(&dp, pb) == cudaSuccess) {
                double gbs = 0.0;
                for (int rep = 0; rep < 4; ++rep) {
                    cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                    cudaStreamSynchronize(st);
                    const double t0 = now_s();
                    for (int r = 0; r < 3; ++r) cudaMemcpyAsync(dp, hp, pb, cudaMemcpyHostToDevice, st);
                    cudaStreamSynchronize(st);
                    const double cur = 3.0 * pb / std::max(1e-6, now_s() - t0) / 1e9;
                    if (cur > gbs) gbs = cur;
                    if (rep >= 1 && gbs >= 10.0) break;
                    if (cur < 10.0 && rep < 3) std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                link_gbs = gbs;
                if (!cpu_explicit) {
                    const double cut = acfg.cpu_off_link_gbs > 0.f ? (double)acfg.cpu_off_link_gbs : 18.0;
                    const bool fast_link = gbs >= cut;
                    // #10876: calibrate CPU expert compute vs PCIe slab copy on fast AMD links unless the arch explicitly disables CPU experts on fast links (RDNA4: +22-26% plain decode & bit-exact parity).
                    if (fast_link && (acfg.cpu_off_on_fast_link || (std::getenv("NCX_CPU_CALIB") && std::atoi(std::getenv("NCX_CPU_CALIB")) == 0))) {
                        thr = 0;
                        cpu_max_pinned = 0;
                        cpu_max_pageable = 0;
                    } else if (fast_link) {
                        cpu_calib = true;
                    } else {
                        cpu_admit = 2;
                    }
                    std::fprintf(stderr, "[ncx] pinned H2D probe: %.1f GB/s%s\n", gbs,
                                 cpu_calib ? " -> CPU experts to be timed against the copy path"
                                           : (fast_link ? " -> CPU expert pool off (copy the slab instead)" : ""));
                } else {
                    std::fprintf(stderr, "[ncx] pinned H2D probe: %.1f GB/s (CPU experts explicit: %d threads)\n", gbs, probe_thr);
                }
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
            (void)cudaGetLastError();
        }
#endif
        // Ampere class: when the pool already holds a large share of the experts the PCIe copy path is faster than computing the misses on the CPU (3090: 90.7 vs 83.7-85.5 tok/s)
        if (!cpu_explicit && acfg.cpu_off_pool_frac > 0 && (double)tier.nslots >= acfg.cpu_off_pool_frac * (double)total_experts) thr = 0;
        if (probe_thr > 0 && link_gbs <= 0.0) {
            // Probe pinned H2D bandwidth with ASPM / Gen1 idle wake-up retry (PR #10436) using a light 32 MiB buffer so 8 GB cards never OOM during probe.
            void* hp = nullptr;
            void* dp = nullptr;
            const size_t nb = (size_t)32 << 20;
            if (acfg.cpu_off_link_gbs > 0 && cudaMallocHost(&hp, nb) == cudaSuccess && cudaMalloc(&dp, nb) == cudaSuccess) {
                double best_gbs = 0.0;
                for (int rep = 0; rep < 4; ++rep) {
                    cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                    const double tb = now_s();
                    cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                    cudaMemcpy(dp, hp, nb, cudaMemcpyHostToDevice);
                    const double cur = (2.0 * (double)nb) / std::max(1e-6, now_s() - tb) / 1e9;
                    if (cur > best_gbs) best_gbs = cur;
                    if (rep >= 1 && best_gbs >= 10.0) break;
                    if (cur < 10.0 && rep < 3) std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                link_gbs = best_gbs;
                if (!cpu_explicit) {
                    const bool fast_link = link_gbs >= acfg.cpu_off_link_gbs;
                    // sp-itl: a fast link times CPU experts against copies, unless the arch explicitly disables CPU experts on fast links (RDNA4: +22-26% plain decode & bit-exact parity).
                    if (fast_link && (acfg.cpu_off_on_fast_link || (std::getenv("NCX_CPU_CALIB") && std::atoi(std::getenv("NCX_CPU_CALIB")) == 0))) {
                        thr = 0;
                        cpu_max_pinned = 0;
                        cpu_max_pageable = 0;
                    } else if (fast_link) {
                        cpu_calib = true;
                    } else {
                        cpu_admit = 2;  // slow link: promote an expert into VRAM after the 2nd CPU-served miss (3 -> 2: +4% 5060 Ti, +5% 4070 Ti)
                    }
                    std::fprintf(stderr, "[ncx] host link %.1f GB/s (pinned H2D): CPU experts %s (off at >= %.0f GB/s)\n", link_gbs, cpu_calib ? "to be timed against the copy path" : thr > 0 ? "on" : "off", acfg.cpu_off_link_gbs);
                } else {
                    std::fprintf(stderr, "[ncx] host link %.1f GB/s (pinned H2D): CPU experts explicit (%d threads)\n", link_gbs, probe_thr);
                }
            }
            if (dp) cudaFree(dp);
            if (hp) cudaFreeHost(hp);
            (void)cudaGetLastError();
        }
        if (cpu_env) thr = std::atoi(cpu_env);
        if (const char* v = std::getenv("NCX_CPU_ADMIT")) cpu_admit = std::max(1, std::atoi(v));
        if (thr > 0) {
            const size_t cpu_t = (size_t)std::max(1, std::min(Tmax, 8));  // CPU experts only run on decode_like (T <= 8): saves ~60 MiB VRAM vs sizing to Tmax=2048
            cpool.reset(new ncx::NcxCpuExpertPool(thr, pack.e8p));
            h_lat.assign(cpu_t * LAT, 0);
            h_zf.assign(cpu_t * LAT, 0.f);
            h_ycpu.assign(cpu_t * TOPK * LAT, 0.f);
            // P13 (#11142): pin h_lat and h_ycpu on BOTH CUDA and HIP so async D2H/H2D never stalls the host thread.
            (void)cudaHostRegister(h_lat.data(), h_lat.size() * 2, cudaHostRegisterPortable);
            (void)cudaHostRegister(h_ycpu.data(), h_ycpu.size() * 4, cudaHostRegisterPortable);
            d_ycpu = dalloc<float>(cpu_t * TOPK * LAT);
            d_cpidx = dalloc<int>(cpu_t * TOPK);
            if (cpu_mapped) {
                const size_t nm = (size_t)8 * TOPK;
                if (cudaHostAlloc((void**)&h_ycpu_m, nm * LAT * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&d_ycpu_m, h_ycpu_m, 0) != cudaSuccess ||
                    cudaHostAlloc((void**)&h_cpidx_m, nm * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer((void**)&d_cpidx_m, h_cpidx_m, 0) != cudaSuccess) {
                    (void)cudaGetLastError();
                    cpu_mapped = false;
                }
            }
            std::fprintf(stderr, "[ncx] CPU experts: %d threads (%s), misses of decode steps are computed in place from RAM; promotion after %d misses\n", thr, cpool->isa(), cpu_admit);
        }
#if !defined(STRATA_USE_HIP)
        {
            // P10/P20: disable IQ verify dedup by default on BW_BIG/ADA/AMPERE/GB10, fast-link BW_SMALL (>=18 GB/s), and IQ2_XXS;
            // keep dedup enabled only on slow-link (<18 GB/s) BW_SMALL IQ3_S/IQ2_S builds (NCX_IQ_DEDUP=0|1 always overrides).
            const bool fast_link = (link_gbs <= 0.0) || (link_gbs >= acfg.cpu_off_link_gbs);
            const bool want_dedup = (arch.cls == ncx::ArchClass::BW_SMALL) && !fast_link && !is_iq2_xxs_build();
            ncx::set_iq_dedup(want_dedup);
        }
#endif
    }
    // Priority order for host RAM tiers: place non-resident experts first (hottest misses that actually stream over PCIe),
    // then coldest VRAM-resident experts (evicted first by pp_begin / LRU), so pinned RAM ceilings never waste capacity on always-hot VRAM experts.
    std::vector<int> ram_order;
    ram_order.reserve(total_experts);
    size_t ram_n_nonres = 0;
    {
        const size_t hot_n = std::min<size_t>((size_t)tier.nhot, order.size());
        ram_n_nonres = order.size() > hot_n ? order.size() - hot_n : 0;
        // Non-resident experts are the prefill-staging set.  Lay them out contiguously in
        // global (layer, expert) order so each staging group can be uploaded as one large H2D copy.
        for (size_t i = hot_n; i < order.size(); ++i) ram_order.push_back(order[i]);
        std::sort(ram_order.begin(), ram_order.end());
        for (size_t i = hot_n; i-- > 0;) ram_order.push_back(order[i]);
    }
    // pinned host copy of the hottest non-resident slabs (RAM tier); overflow fills ordinary pageable RAM before falling back to PACK/SSD
    // When CPU vision is loaded, reserve extra host RAM headroom (~3 GiB) for image decode/encoding buffers (#10739).
    const double keep_gib = std::getenv("NCX_RAM_KEEP_GIB") ? std::atof(std::getenv("NCX_RAM_KEEP_GIB")) : (vision_loaded_cpu ? 5.0 : 2.0);
    {
        double ram_budget_gib = ram_gib;
        if (ram_budget_gib < 0) {
            ncx_trim_working_set();
            const double avail_gib = ncx_host_avail_bytes() / 1073741824.0;
            // owner policy 12-19: "Full performance" keeps 2 GiB of RAM free (the host passes --ram-gib itself for "Leave room for my work", 20% of RAM free)
            ram_budget_gib = std::max(0.0, avail_gib - keep_gib);
#if defined(_WIN32)
            // Windows APU (Strix Halo, 890M): the GPU memory IS system RAM, a pinned tier next to the GPU's own share would starve the machine (it hung once).
            // Auto = no pinned tier there (the old behaviour); an explicit --ram-gib still wins.
            if (arch.integrated && !std::getenv("NCX_UMA_RAM_TIER")) ram_budget_gib = 0;
            // Discrete Windows hosts: try up to 22 GiB on 64 GB+ hosts (the 4-step backoff below handles any WDDM pin ceiling safely),
            // else cap at 14 GiB and let auto pageable overflow hold the rest.
            else {
                const double win_pin_cap = avail_gib >= 36.0 ? 22.0 : 14.0;
                if (ram_budget_gib > win_pin_cap) ram_budget_gib = win_pin_cap;
            }
#elif defined(STRATA_USE_HIP)
            // Linux AMDGPU/TTM limits total pinned GTT pages via /sys/module/ttm/parameters/pages_limit (4 KiB pages).
            // Cap auto pinned RAM to 85% of that limit so hipHostMalloc never stalls on Linux AMD hosts (overflow uses pageable RAM).
            {
                std::ifstream tf("/sys/module/ttm/parameters/pages_limit");
                uint64_t pages = 0;
                if (tf >> pages && pages > 0 && pages < (1ull << 48)) {
                    const double ttm_cap_gib = 0.85 * (double)pages * 4096.0 / 1073741824.0;
                    if (ram_budget_gib > ttm_cap_gib) {
                        std::fprintf(stderr, "[ncx] Linux HIP TTM pages_limit: capping auto pinned RAM %.2f -> %.2f GiB\n", ram_budget_gib, ttm_cap_gib);
                        ram_budget_gib = ttm_cap_gib;
                    }
                }
            }
#endif
        }
        uint64_t budget = (uint64_t)(ram_budget_gib * 1073741824.0);
        if (budget > 0) {
            // Back off cleanly if cudaHostAlloc / cudaMallocHost fails at the initial budget (e.g. OS pin ceiling / RLIMIT_MEMLOCK).
            uint8_t* pin = nullptr;
            bool pin_mapped = false;
            std::vector<int> pinned;
            std::vector<int64_t> offsets;
            uint64_t off = 0;
            for (int attempt = 0; attempt < 4 && budget >= (1ull << 30); ++attempt) {
                offsets.assign(total_experts, -1);
                pinned.clear();
                off = 0;
                std::vector<int> sel_nonres, sel_hot;
                const size_t n_nonres = ram_n_nonres;
                size_t sel_i = 0;
                for (int g : ram_order) {
                    const uint64_t ab = ((uint64_t)pack.experts[(size_t)g].bytes + 255ull) & ~255ull;
                    if (off + ab > budget) break;
                    off += ab;
                    if (sel_i < n_nonres) sel_nonres.push_back(g); else sel_hot.push_back(g);
                    ++sel_i;
                }
                // Keep non-resident slabs packed in global order (already contiguous), but lay out the
                // selected hot slabs grouped by layer in ascending expert id. Evicted hot slabs then
                // match the ascending order of each staging group, so a whole layer run is one H2D copy
                // instead of one copy per hot slab.
                std::sort(sel_hot.begin(), sel_hot.end());
                pinned.reserve(sel_nonres.size() + sel_hot.size());
                pinned.insert(pinned.end(), sel_nonres.begin(), sel_nonres.end());
                pinned.insert(pinned.end(), sel_hot.begin(), sel_hot.end());
                off = 0;
                for (int g : pinned) {
                    const uint64_t ab = ((uint64_t)pack.experts[(size_t)g].bytes + 255ull) & ~255ull;
                    offsets[(size_t)g] = (int64_t)off;
                    off += ab;
                }
                if (off == 0) break;
                cudaError_t alloc_rc = cudaHostAlloc((void**)&pin, (size_t)off, cudaHostAllocMapped);
                if (alloc_rc == cudaSuccess) { pin_mapped = true; break; }
                (void)cudaGetLastError();
                pin = nullptr;
                alloc_rc = cudaMallocHost(&pin, (size_t)off);
                if (alloc_rc == cudaSuccess) { pin_mapped = false; break; }
                if (pin) { (void)cudaFreeHost(pin); pin = nullptr; }
                (void)cudaGetLastError();
                std::fprintf(stderr, "[ncx] pinned RAM tier: %.2f GiB allocation failed (%s); backing off\n",
                             off / 1073741824.0, cudaGetErrorString(alloc_rc));
                budget = (off * 3) / 4;
            }
            if (!pin) {
                std::fprintf(stderr, "[ncx] pinned RAM tier: unavailable; experts remain on pageable/PACK\n");
            } else {
                std::atomic<bool> read_ok{true};
                const int nth = 16;
                std::vector<std::thread> th;
                th.reserve(nth);
                for (int t = 0; t < nth; ++t)
                    th.emplace_back([&, t]() {
                        for (size_t i = (size_t)t; i < pinned.size(); i += nth) {
                            if (!read_ok.load(std::memory_order_relaxed)) break;
                            const int g = pinned[i];
                            const ncx::Expert& x = pack.experts[(size_t)g];
                            if (!pack.pread_expert(x, pin + offsets[(size_t)g])) {
                                read_ok.store(false, std::memory_order_relaxed);
                                break;
                            }
                        }
                    });
                for (auto& x : th) x.join();
                if (!read_ok.load()) {
                    (void)cudaFreeHost(pin);
                    std::fprintf(stderr, "[ncx] pinned RAM tier: pack read failed; its experts remain on PACK/pageable\n");
                } else {
                    tier.h_pin = pin;
                    tier.pin_off.swap(offsets);
                    tier.pin_bytes = off;
                    tier.d_pin_dev = nullptr;
                    if (pin_mapped) {
                        void* dptr = nullptr;
                        if (cudaHostGetDevicePointer(&dptr, pin, 0) == cudaSuccess && dptr != nullptr) {
                            tier.d_pin_dev = reinterpret_cast<uint8_t*>(dptr);
                        } else {
                            (void)cudaGetLastError();
                        }
                    }
                }
            }
        }
    }
    // Auto-sized ordinary-pageable overflow tier: fills remaining free host RAM whenever pinned RAM stops short of local experts,
    // eliminating Windows ~15 GiB pin ceilings and 32 GB RAM SSD cliffs. NCX_PAGEABLE_RAM_GIB=0 disables; explicit value overrides.
    const uint64_t n4_local = peer ? (n4 > peer->shard_bytes(1) ? n4 - peer->shard_bytes(1) : 0) : n4;
    {
        double pageable_gib = 0.0;
        if (const char* v = std::getenv("NCX_PAGEABLE_RAM_GIB")) {
            pageable_gib = std::atof(v);
        } else if (tier.pin_bytes < n4_local && ram_gib != 0.0) {
#if defined(_WIN32)
            const bool skip_uma = arch.integrated && ram_gib < 0 && !std::getenv("NCX_UMA_RAM_TIER");
#else
            const bool skip_uma = false;
#endif
            if (!skip_uma) {
                ncx_trim_working_set();
                const double avail_now_gib = ncx_host_avail_bytes() / 1073741824.0;
                const double pg_keep = std::getenv("NCX_RAM_KEEP_GIB") ? keep_gib : std::max(keep_gib, vision_loaded_cpu ? 6.0 : 4.0);
                pageable_gib = std::max(0.0, avail_now_gib - pg_keep);
                if (const char* tot = std::getenv("NCX_RAM_TOTAL_GIB")) {
                    const double cap_tot = std::atof(tot);
                    if (cap_tot >= 0.0 && std::isfinite(cap_tot))
                        pageable_gib = std::min(pageable_gib, std::max(0.0, cap_tot - tier.pin_bytes / 1073741824.0));
                }
            }
        }
        if (pageable_gib > 0.05 && std::isfinite(pageable_gib) && tier.pin_bytes < n4_local) {
            double req_gib = pageable_gib;
            for (int attempt = 0; attempt < 2 && req_gib > 0.05; ++attempt) {
                try {
                    const double requested = req_gib * 1073741824.0;
                    const uint64_t budget = requested >= (double)(n4_local - tier.pin_bytes) ? (n4_local - tier.pin_bytes) : (uint64_t)requested;
                    std::vector<int64_t> offsets(total_experts, -1);
                    std::vector<int> pageable;
                    uint64_t off = 0;
                    for (int g : ram_order) {
                        if (tier.pin_off[(size_t)g] >= 0) continue;  // no duplicate pinned/pageable homes
                        const uint32_t bytes = pack.experts[(size_t)g].bytes;
                        if (off + bytes > budget) break;
                        offsets[(size_t)g] = (int64_t)off;
                        off += bytes;
                        pageable.push_back(g);
                    }
                    if (off > 0) {
                        std::vector<uint8_t> data;
                        data.resize((size_t)off);
                        std::atomic<bool> read_ok{true};
                        const int nth = (int)std::min<size_t>(16, pageable.size());
                        std::vector<std::thread> th;
                        th.reserve((size_t)nth);
                        for (int t = 0; t < nth; ++t)
                            th.emplace_back([&, t]() {
                                for (size_t i = (size_t)t; i < pageable.size(); i += (size_t)nth) {
                                    if (!read_ok.load(std::memory_order_relaxed)) break;
                                    const int g = pageable[i];
                                    const ncx::Expert& x = pack.experts[(size_t)g];
                                    if (!pack.pread_expert(x, data.data() + offsets[(size_t)g])) {
                                        read_ok.store(false, std::memory_order_relaxed);
                                        break;
                                    }
                                }
                            });
                        for (auto& t : th) t.join();
                        if (!read_ok.load()) {
                            std::fprintf(stderr, "[ncx] pageable RAM tier: pack read failed; all of its experts remain on PACK\n");
                        } else {
                            tier.pageable_off.swap(offsets);
                            tier.h_pageable.swap(data);
                            tier.pageable_bytes = off;
                        }
                    }
                    break;
                } catch (const std::bad_alloc&) {
                    std::fprintf(stderr, "[ncx] pageable RAM tier: %.2f GiB allocation failed; retrying smaller\n", req_gib);
                    req_gib *= 0.5;
                }
            }
        }
    }
    // Split concurrent CPU miss compute + async background VRAM promotion calibration:
    // keep cpool alive on fast links so pageable/PACK misses (and optionally 1-2 cold pinned misses) compute in place
    // overlapped with GPU resident experts + mixer instead of stalling on staging copies or PCIe.
    if (cpool) {
        const bool slow_link = (link_gbs > 0.0 && link_gbs < acfg.cpu_off_link_gbs) || !cpu_calib;
        if (cpu_calib) {
            const int NJ = 3;
            std::vector<int> pick;
            for (size_t i = order.size(); i-- > 0 && (int)pick.size() < 4 * NJ;)
                if (tier.pin_off[(size_t)order[i]] >= 0 && pack.experts[(size_t)order[i]].bytes > 0) pick.push_back(order[i]);
            if ((int)pick.size() >= NJ) {
                std::vector<float> zt((size_t)NJ * LAT), yt((size_t)NJ * LAT);
                for (size_t i = 0; i < zt.size(); ++i) zt[i] = 0.01f * (float)((int)(i % 37) - 18);
                std::vector<double> ts3, ts1;
                double bytes = 0;
                for (int rep = 0; rep < 24; ++rep) {
                    std::vector<ncx::NcxCpuExpertJob> js;
                    bytes = 0;
                    for (int k = 0; k < NJ; ++k) {
                        const int g = pick[(size_t)((rep * NJ + k) % (int)pick.size())];
                        ncx::NcxCpuExpertJob j;
                        j.slab = tier.h_pin + tier.pin_off[(size_t)g];
                        j.w2off = h_tab_meta[(size_t)g].w2off;
                        j.c1 = h_tab_meta[(size_t)g].c1;
                        j.c2 = h_tab_meta[(size_t)g].c2;
                        j.flags = h_tab_meta[(size_t)g].flags;
                        j.z = zt.data() + (size_t)k * LAT;
                        j.zh = nullptr;
                        j.y = yt.data() + (size_t)k * LAT;
                        js.push_back(j);
                        bytes += pack.experts[(size_t)g].bytes;
                    }
                    const double t0c = now_s();
                    cpool->run(js.data(), NJ);
                    const double dt3 = now_s() - t0c;
                    const double t01 = now_s();
                    cpool->run(js.data(), 1);
                    const double dt1 = now_s() - t01;
                    if (rep >= 8) { ts3.push_back(dt3); ts1.push_back(dt1); }
                }
                std::sort(ts3.begin(), ts3.end());
                std::sort(ts1.begin(), ts1.end());
                const double t_cpu3 = ts3[ts3.size() / 2];
                const double t_cpu1 = ts1[ts1.size() / 2];
                const double t_copy3 = bytes / (link_gbs * 1e9);
                const bool fast_cpu = t_cpu3 <= cpu_calib_ratio * t_copy3;
                cpu_max_pageable = 4;
                cpu_max_pinned = fast_cpu ? 4 : 0;
                promo_budget = 2;
                std::fprintf(stderr, "[ncx] CPU expert timing: 1 job %.0f us, %d jobs %.0f us vs %d slab copies %.0f us (%.1f MiB at %.1f GB/s): split cpu_max_pinned=%d cpu_max_pageable=%d\n",
                             1e6 * t_cpu1, NJ, 1e6 * t_cpu3, NJ, 1e6 * t_copy3, bytes / 1048576.0, link_gbs, cpu_max_pinned, cpu_max_pageable);
            } else {
                cpu_max_pinned = 0;
                cpu_max_pageable = 4;
                promo_budget = 2;
            }
        } else if (slow_link) {
            const double vram_cov = (double)tier.nhot / (double)std::max<size_t>(1, total_experts);
            const int low_vram_cap = (vram_cov < 0.30) ? std::min(24, std::max(8, cpool->threads() * 2)) : 8;
            cpu_max_pinned = low_vram_cap;
            cpu_max_pageable = low_vram_cap;
            promo_budget = 3;
        }
        if (const char* v = std::getenv("NCX_CPU_MAX_PINNED")) cpu_max_pinned = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("NCX_CPU_MAX_PAGEABLE")) cpu_max_pageable = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("NCX_PROMO_BUDGET")) promo_budget = std::max(0, std::atoi(v));
        if (cpu_max_pinned == 0 && (cpu_max_pageable == 0 || (tier.pageable_bytes == 0 && tier.pin_bytes >= n4_local))) {
            cpool.reset();
        } else {
            std::fprintf(stderr, "[ncx] split miss policy: cpu_max_pinned=%d cpu_max_pageable=%d async_promo=%s promo_budget=%d admit_margin=%.2f\n",
                         cpu_max_pinned, cpu_max_pageable, async_promo ? "on" : "off", promo_budget, admit_margin);
        }
    }
    // seed the hot slots (everything but the scratch region) in descending prior order
    {
        const char* kh = std::getenv("NCX_KEEP_HOMELESS");
        keep_homeless = kh ? (std::atoi(kh) != 0)
                           : (!peer && (tier.pin_bytes + tier.pageable_bytes < n4_local) && tier.nhot > 64);
    }
    const int hot_slots = tier.nhot;
    const int n_seed = std::min(hot_slots, (int)order.size());
    for (int s = 0; s < n_seed; ++s) {
        fetch_expert(order[(size_t)s], s);
        tier.res[(size_t)order[(size_t)s]] = s;
        tier.slot_g[(size_t)s] = order[(size_t)s];
        // P13: rank-ordered seed age so coldest seeded slots are evicted first instead of tying with slot 0 (hottest).
        tier.last[(size_t)s] = (uint64_t)(n_seed - s);
#if defined(STRATA_USE_HIP)
        // Windows WDDM / RDNA2 (#10343): flush the seeding queue every 64 slabs so thousands of queued H2D copies never trip WDDM TDR / ULF.
        if ((s & 63) == 63) CK(cudaStreamSynchronize(st));
#endif
    }
    if (tier.clock <= (uint64_t)n_seed + 1) tier.clock = (uint64_t)n_seed + 2;
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    CK(cudaStreamSynchronize(st));
    tier.ssd_reads = 0;
    tier.fetch_bytes = 0;
    const size_t n_moe_layers = total_experts / NEXP;
    tab_dirty.assign(n_moe_layers, 0);
    ev_promo.resize(n_moe_layers, nullptr);
    promo_pending.assign(n_moe_layers, 0);
    for (size_t sl = 0; sl < n_moe_layers; ++sl) CK(cudaEventCreateWithFlags(&ev_promo[sl], cudaEventDisableTiming));
    slot_promo_gen.assign((size_t)tier.nslots, 0);
    if (early_on && !peer) {
        d_tab_all = dalloc<ncx::ExpDesc>(total_experts);
        h_tab_all.assign(total_experts, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        for (size_t sl = 0; sl < n_moe_layers; ++sl) tab_build_layer((int)sl);
        CK(cudaMemcpy(d_tab_all, h_tab_all.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    }
    // Zero-sync Tier-1 direct-mapped pinned RAM: when 100% of experts fit in VRAM hot slots + device-mapped pinned RAM,
    // populate a static d_exp table so decode/verify (T<=8) runs with ZERO host ev_ids syncs and unlocks hipGraph capture!
    tier.direct_pin = false;
    if (acfg.direct_pin && !peer && cpu_threads <= 0 && tier.d_pin_dev != nullptr && !tier.pin_off.empty()) {
        size_t n_vram = 0, n_pin = 0, n_miss = 0;
        std::vector<ncx::ExpDesc> dp_tab = tab;
        for (size_t g = 0; g < total_experts; ++g) {
            const int r = tier.res[g];
            if (r >= 0 && r < tier.nhot) {
                dp_tab[g].base = tier.d_pool + tier.slot_off[(size_t)r];
                ++n_vram;
            } else if (tier.pin_off[g] >= 0) {
                dp_tab[g].base = tier.d_pin_dev + tier.pin_off[g];
                ++n_pin;
            } else {
                ++n_miss;
            }
        }
        if (n_miss == 0) {
            d_exp = dalloc<ncx::ExpDesc>(total_experts, &bytes_experts);
            CK(cudaMemcpy(d_exp, dp_tab.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            tier.direct_pin = true;
            cpool.reset();
            std::fprintf(stderr, "[ncx] direct-mapped pinned RAM ON: %zu VRAM hot + %zu direct-PCIe pinned experts (0 host syncs, graphs unlocked for T<=%d)\n",
                         n_vram, n_pin, acfg.graph_max_t);
        } else {
            std::fprintf(stderr, "[ncx] direct-mapped pinned RAM skipped: %zu experts not in VRAM+pinned (vram=%zu, pin=%zu)\n", n_miss, n_vram, n_pin);
        }
    }
    {
        const double pw0 = now_s();
        CK(cudaSetDevice(0));
        ncx::prewarm_expert_pairs_grouped_h();
        if (peer && peer_dev != 0) {
            CK(cudaSetDevice(peer_dev));
            ncx::prewarm_expert_pairs_grouped_h();
            CK(cudaSetDevice(0));
        }
        if (f16tc && d_wscratch) {
            // Warm the exact FP16 tensor-core GEMM shapes used by the first super-batched prefill
            // (M=4096, K=3072, N=Q/K/V/G gate slices) so lazy cuBLAS kernel loading stays in startup.
            __half* pa = nullptr;
            float* pc = nullptr;
            const int M = 4096, K = H;
            const size_t a_bytes = (size_t)M * K * sizeof(__half);
            const size_t c_bytes = (size_t)M * DK * sizeof(float);
            if (cudaMalloc(&pa, a_bytes) == cudaSuccess && cudaMalloc(&pc, c_bytes) == cudaSuccess) {
                (void)cudaMemsetAsync(pa, 0, a_bytes, st);
                cublasSetStream(cb, st);
                const float one = 1.0f, zero = 0.0f;
                __half* w16 = reinterpret_cast<__half*>(d_wscratch);
                const int ns[4] = {DQ, DK, DV, DG};
                for (int ni = 0; ni < 4; ++ni) {
                    const int N = ns[ni];
                    (void)cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, w16, CUDA_R_16F, K,
                                       pa, CUDA_R_16F, K, &zero, pc, CUDA_R_32F, N,
                                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                }
                (void)cudaStreamSynchronize(st);
                (void)cudaFree(pa); (void)cudaFree(pc);
                (void)cudaGetLastError();
            } else {
                if (pa) (void)cudaFree(pa);
                if (pc) (void)cudaFree(pc);
                (void)cudaGetLastError();
                std::fprintf(stderr, "[ncx] prewarm: cuBLAS GEMM warmup skipped (temp alloc failed)\n");
            }
        }
        std::fprintf(stderr, "[ncx] prewarm: grouped-expert attrs on GPUs + cuBLAS shapes %.0f ms\n", 1e3 * (now_s() - pw0));
    }
    if (peer) {
        std::fprintf(stderr, "[ncx] experts: PEER-POOL (%s), GPU%d %.2f GiB (%d experts) + GPU0 POOL %.2f GiB (%d hot + %d scratch%s) + pinned RAM %.2f GiB + pageable RAM %.2f GiB\n",
                     peer->p2p() ? "P2P" : "host-staged", peer_dev, peer->shard_bytes(1) / 1073741824.0, peer_expert_count,
                     pool_bytes / 1073741824.0, tier.nhot, tier.nscratch, pool_elastic ? ", elastic VMM" : "", tier.pin_bytes / 1073741824.0, tier.pageable_bytes / 1073741824.0);
        return;
    }
    std::fprintf(stderr, "[ncx] experts: POOL %d exact-size hot slots + %d scratch x %.2f MiB (%.2f GiB VRAM%s), pinned RAM %.2f GiB, pageable RAM %.2f GiB, seeded %d hot experts in %.1fs\n", tier.nhot, tier.nscratch,
                 tier.slot_bytes / 1048576.0, pool_bytes / 1073741824.0, pool_elastic ? ", elastic VMM" : "", tier.pin_bytes / 1073741824.0, tier.pageable_bytes / 1073741824.0, std::min(hot_slots, (int)order.size()),
                 now_s() - t0);
}

void Engine::shrink_hot_pool_for_kv(size_t want_free) {
    if (!pool_elastic || tier.nhot_active <= 0) return;
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    const int old_nhot = tier.nhot_active;
    const size_t old_mapped = pool_arena.mapped_bytes();
    const size_t scratch_end = (size_t)tier.nscratch * tier.slot_bytes;
    const int min_keep = std::min(tier.nhot_active, 2);
    int nh = tier.nhot_active;
    while (nh > min_keep) {
        const size_t cur_end = tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1];
        if (old_mapped > cur_end && old_mapped - cur_end >= want_free) break;
        --nh;
        const int g = tier.slot_g[(size_t)nh];
        if (g >= 0) {
            tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)nh] = -1;
            tier.last[(size_t)nh] = 0;
            tab_dirty[(size_t)(g / NEXP)] = 1;
        }
    }
    size_t new_end = nh > 0 ? (tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1]) : scratch_end;
    if (old_mapped <= new_end || old_mapped - new_end < want_free) {
        while (nh > 0) {
            --nh;
            const int g = tier.slot_g[(size_t)nh];
            if (g >= 0) {
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)nh] = -1;
                tier.last[(size_t)nh] = 0;
                tab_dirty[(size_t)(g / NEXP)] = 1;
            }
        }
        new_end = scratch_end;
    }
    tier.nhot_active = nh;
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    const size_t freed = pool_arena.trim_to(new_end);
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    if (nh < old_nhot) {
        std::fprintf(stderr, "[kv] elastic pool shrink: hot slots %d -> %d (freed %.3f GiB VRAM for KV growth)\n",
                     old_nhot, nh, freed / 1073741824.0);
    }
}

static constexpr size_t KV_HEADROOM = 128ull << 20;

void Engine::restore_hot_pool_after_kv() {
    if (!pool_elastic || tier.nhot_active >= tier.nhot) return;
    size_t target = pool_arena.reserved_bytes();
    if (batch_slots > 1) {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (fb <= KV_HEADROOM) return;
        const size_t gran = pool_arena.granule();
        target = std::min(target, pool_arena.mapped_bytes() + (fb - KV_HEADROOM) / gran * gran);
    }
    const size_t mapped = pool_arena.grow_to(target);
    int nh = tier.nhot_active;
    while (nh < tier.nhot && tier.slot_off[(size_t)nh] + tier.slot_cap[(size_t)nh] <= mapped) ++nh;
    if (nh > tier.nhot_active) {
        std::fprintf(stderr, "[kv] elastic pool restore: hot slots %d -> %d (pool mapped %.2f GiB)\n",
                     tier.nhot_active, nh, mapped / 1073741824.0);
        tier.nhot_active = nh;
        vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    }
}

bool Engine::ensure_kv_for(int tokens, int slot) {
    const int owner = slot < 0 ? prefill_slot : slot;
    auto& arena = slot_kv(owner);
    if (!kv_elastic) return true;
    const size_t need_kv = arena.bytes_needed((size_t)tokens);
    if (need_kv > 0) {
        const size_t margin = KV_HEADROOM;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (fb < need_kv + margin && r4_extra_active) {
            evict_r4_extra();
            ncx_mem_info(&fb, &tb);
        }
        while (fb < need_kv + margin && reclaim_idle && reclaim_idle(owner)) ncx_mem_info(&fb, &tb);
        if (fb < need_kv + margin && pool_elastic && !pp_on) {
            shrink_hot_pool_for_kv(need_kv + margin - fb);
        }
        if (!arena.ensure((size_t)tokens)) {
            while (reclaim_idle && reclaim_idle(owner)) {
                if (arena.ensure((size_t)tokens)) goto kv_ok_done;
            }
            if (r4_extra_active) {
                evict_r4_extra();
                if (arena.ensure((size_t)tokens)) goto kv_ok_done;
            }
            if (pool_elastic && !pp_on) {
                shrink_hot_pool_for_kv(need_kv + (256ull << 20));
                if (!arena.ensure((size_t)tokens)) return false;
            } else {
                return false;
            }
        }
    kv_ok_done:;
    }
    const size_t m = arena.mapped_bytes();
    if (batch_slots > 1 && need_kv && std::getenv("NCX_EKV_LOG"))
        std::fprintf(stderr, "[kv] slot %d: %d tokens, %zu bytes mapped, hot slots %d\n",
                     slot < 0 ? prefill_slot : slot, tokens, m, tier.nhot_active);
    if (m >= kv_logged + (128ull << 20) || (kv_logged == 0 && m > 0)) {
        kv_logged = m;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        std::fprintf(stderr, "[kv] pos %d: mapped %.3f GiB of %.2f GiB reserved; device used %.2f GiB\n", tokens, m / 1073741824.0,
                     arena.reserved_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
    }
    return true;
}

// sp-pp-pool + Milestone 1 + P07/P15: borrow the row scratch + layer-major super-batch buffers + static ExpDesc staging plan
// from the coldest hot expert slots. Returns the per-chunk size C (Tmax when borrow is not possible / not useful).
static __half* g_pp_zraw_cache = nullptr;
static size_t g_pp_zraw_cache_bytes = 0;

int Engine::pp_begin(int n_tokens, int tmax, bool allow_super, int force_T, bool multi_slot) {
    if (pp_on) return pp_T;
    tmax = ncx::clamp_prefill_tmax(tmax, Tmax);
    if (!multi_slot && kv_elastic && pos + n_tokens <= max_ctx) {
        if (!ensure_kv_for(pos + n_tokens)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + n_tokens); std::exit(5); }
    }
    if (std::getenv("NCX_PP_CHUNK") && pp_max <= 0) return tmax;
    const double eff_vram_gib = (vram_cap_gib > 0.0)
        ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
        : (double)arch.vram_bytes / 1073741824.0;
    if (!std::getenv("NCX_PP_CHUNK") && eff_vram_gib < 7.5) return tmax;
    const char* pp_peer_env = std::getenv("NCX_PP_PEER");
    const bool pp_peer_on = pp_peer_env && std::atoi(pp_peer_env) != 0;
    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || (peer && !pp_peer_on) || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
    if (!multi_slot && n_tokens <= tmax && pp_max <= tmax) return tmax;
    if (n_tokens < 2048 && n_tokens <= tmax) return tmax;
    const bool small_vram = eff_vram_gib < 10.5;
    const bool mid_vram = !small_vram && eff_vram_gib < 17.0;
    const double frac = std::getenv("NCX_PP_FRAC") ? std::atof(std::getenv("NCX_PP_FRAC")) : (small_vram ? 0.78 : 0.8);
    const size_t hot_base = tier.slot_off[0];
    const size_t hot_end = tier.slot_off[(size_t)tier.nhot_active - 1] + tier.slot_cap[(size_t)tier.nhot_active - 1];
    const size_t hot_span = hot_end > hot_base ? hot_end - hot_base : 0;
    const int default_stage = small_vram ? std::min(16, std::max(8, tier.nhot_active / 24)) : 64;
    const int stage_n = std::getenv("NCX_PP_STAGE") ? std::atoi(std::getenv("NCX_PP_STAGE")) : default_stage;
    const size_t extra = (size_t)std::max(0, stage_n) * tier.slot_bytes;
    int T = force_T > 0 ? std::min(force_T, tmax) : std::min(std::max(pp_max, tmax), n_tokens);
    if (T > n_tokens) T = n_tokens;
    // Align chunk size T to multiple of 64 when > tmax
    if (force_T <= 0 && T > tmax && T < n_tokens) T = std::max(tmax, T & ~63);
    const bool reuse_row = std::getenv("NCX_PP_REUSE_ROW") && std::atoi(std::getenv("NCX_PP_REUSE_ROW")) != 0 && (size_t)T <= (size_t)Tmax;
    size_t row_need = 0;
    pp_saved.clear();
    row_ptrs([&](auto& q) { pp_saved.push_back((void*)q); });
    if (!reuse_row) {
        pp_aliasing = true;
        for (;;) {
            dmode = 1; arena_used = 0;
            alloc_row_scratch((size_t)T);
            dmode = 0;
            row_need = arena_used + 512;
            if ((double)(row_need + extra) <= frac * (double)hot_span || T <= tmax) break;
            T = std::max(tmax, (T * 3 / 4) & ~63);
        }
        pp_aliasing = false;
        { size_t i = 0; row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; }); }
    }
    if ((double)(row_need + extra) > frac * (double)hot_span) return tmax;

    // Layer-major multi-chunk super-batch sizing (S = 1..max_S chunks of T tokens)
    // P07: only reserve/evict super_T buffers when allow_super is true (prefill_prompt / P15 serve super-batch).
    // P15: raise borrow share on 8 GB cards to 0.78 (MAX=32768) so S=7..8 unlocks +31..59% 64K prefill instead of regressing at 0.35 (S=1).
    const bool lm_env = !std::getenv("NCX_PP_LM") || std::atoi(std::getenv("NCX_PP_LM")) != 0;
    const size_t n_moe = pack.moe_ids.size();
    const int nscr_total = tier.nscratch + std::max(0, stage_n);
    const int pf_half_est = std::max(1, nscr_total / 2);
    int stg_chunk = pf_half_est;
    {
        const char* ps_e = std::getenv("NCX_PP_PEER_STAGE");
        const bool ps_plan = ps_e && std::atoi(ps_e) != 0;
        if (const char* v = std::getenv("NCX_PP_STG_CHUNK")) {
            const int c = std::atoi(v);
            // Peer staging never writes the group's GPU0 staging slots, so it can pack
            // larger groups than the decode scratch half regardless of scratch slots.
            if (c > 0) stg_chunk = ps_plan ? c : std::min(stg_chunk, c);
        }
    }
    const size_t max_stg_groups = n_moe * (size_t)((NEXP + stg_chunk - 1) / stg_chunk);
    const size_t tab_need = (n_moe + max_stg_groups) * (size_t)NEXP * sizeof(ncx::ExpDesc) + 4096;
    const size_t per_tok_lm = (size_t)R * H * 4 + (size_t)LAT * 2 + (size_t)LAT * 8 + (size_t)TOPK * 4 + (size_t)TOPK * 4;
    const size_t zacc_s1_need = (size_t)T * LAT * 8 + 256;
    auto align256 = [](size_t x) { return (x + 255) & ~(size_t)255; };
    auto sup_own_h_extra = [&](int t) -> size_t {
        const bool own_sep = std::getenv("NCX_PP_OWN_SEP") && std::atoi(std::getenv("NCX_PP_OWN_SEP")) != 0;
        return own_sep ? align256((size_t)t * TOPK * IDIM * 2) : 0;
    };
    auto sup_work_base_bytes = [&](int t) -> size_t {
        const size_t ts = (size_t)t;
        size_t off = align256(ts * sup_c32_width() * 4) + align256(ts * 12288 * 2);  // c32 slice + a16
        // zroute + znorm + routed_out/shortcut + last_h all live only outside dense GEMMs and
        // are overlaid on the c32 accumulator region (see prefill_super_chunks).
        off += align256(ts * H * 2);    // ffn_in
        off += align256(ts * H * 2);    // shared_out (also dense ffn_out)
        off += align256(ts * std::max<size_t>(IDIM, 12288) * 2);  // inter
        // Keep [shared_out, end) large enough for the fused 18528-wide GDP input projection.
        const size_t shared_inter = align256(ts * H * 2) + align256(ts * std::max<size_t>(IDIM, 12288) * 2);
        const size_t gdp_span = align256(ts * 18528 * 2);
        if (gdp_span > shared_inter) off += gdp_span - shared_inter;
        return std::max(off, ts * TOPK * IDIM * 2);  // half scratch: W2 input is transformed in place
    };
    auto sup_work_bytes = [&](int t) -> size_t {
        return sup_work_base_bytes(t);
    };
    auto sup_xy_bytes = [&](int t) -> size_t { return (size_t)t * TOPK * LAT * 4; };
    // Optional: when peer staging is enabled, routed-expert output lands in the peer's GPU0 landing buffer,
    // so the GPU0 d_sup_xy buffer is never touched. Skip reserving it to reduce hot-slot borrow/restore.
    const bool skip_supxy_env = std::getenv("NCX_PP_SKIP_SUPXY") && std::atoi(std::getenv("NCX_PP_SKIP_SUPXY")) != 0;
    const char* ps_plan_env = std::getenv("NCX_PP_PEER_STAGE");
    const bool ps_plan_on = ps_plan_env && std::atoi(ps_plan_env) != 0;
    const bool pp_supxy_skip_plan = skip_supxy_env && allow_super && lm_env && ps_plan_on && peer && peer->p2p();
    auto sup_xy_need = [&](int t) -> size_t { return pp_supxy_skip_plan ? 0 : sup_xy_bytes(t); };

    static const bool borrow_trim = std::getenv("NCX_PP_BORROW_TRIM") && std::atoi(std::getenv("NCX_PP_BORROW_TRIM")) != 0;
    static const bool scratch_sup_plan = std::getenv("NCX_PP_SCRATCH_SUP") && std::atoi(std::getenv("NCX_PP_SCRATCH_SUP")) != 0;
    const size_t scratch_cap_plan = (size_t)tier.nscratch * tier.slot_bytes;
    auto sup_scratch_ok = [&](int t) -> bool {
        return borrow_trim && scratch_sup_plan && sup_work_bytes(t) <= scratch_cap_plan;
    };
    int super_T = T;
    if (allow_super && lm_env && n_tokens > T) {
        const double hot_gib = (double)hot_span / 1073741824.0;
        int default_cap = (hot_gib >= 18.0) ? 65536 : 32768;
        if (const char* v = std::getenv("NCX_PP_LM_MAX")) default_cap = std::max(T, std::atoi(v));
        const double default_lm_frac = small_vram ? 0.78 : (mid_vram ? 0.55 : 0.35);
        const double lm_frac = std::getenv("NCX_PP_LM_FRAC") ? std::atof(std::getenv("NCX_PP_LM_FRAC")) : default_lm_frac;
        const size_t max_borrow = (size_t)(std::min(frac, lm_frac) * (double)hot_span);
        int peer_super_cap = 4096;
        if (const char* v = std::getenv("NCX_PP_PEER_SUPER_MAX")) peer_super_cap = std::max(T, std::atoi(v));
        int cand = std::min(n_tokens, default_cap);
        if (peer) cand = std::min(cand, peer_super_cap);
        while (cand > T) {
            size_t sup_extra = sup_work_bytes(cand) + sup_xy_need(cand);
            if (sup_scratch_ok(cand)) sup_extra -= sup_work_bytes(cand);
            const size_t lm_bytes = (size_t)cand * per_tok_lm + 4096 + sup_extra;
            if (row_need + extra + tab_need + lm_bytes <= max_borrow) { super_T = cand; break; }
            cand = std::max(T, ((cand / T) - 1) * T);
            if (peer) cand = std::min(cand, peer_super_cap);
        }
    }
    const bool use_multi = (super_T > T);
    const bool sup_bufs = allow_super && lm_env;
    size_t sup_extra_need = sup_bufs ? (sup_work_bytes(super_T) + sup_xy_need(super_T)) : 0;
    if (sup_bufs && sup_scratch_ok(super_T)) sup_extra_need -= sup_work_bytes(super_T);
    const size_t lm_need = use_multi ? ((size_t)super_T * per_tok_lm + 4096 + sup_extra_need)
                                     : (sup_bufs ? (zacc_s1_need + sup_extra_need) : 0);
    const int ring_plan_every = std::getenv("NCX_G0_RING_EVERY") ? std::atoi(std::getenv("NCX_G0_RING_EVERY")) : 0;
    const size_t ring_plan_bytes = ring_plan_every > 0
        ? ((std::getenv("NCX_G0_RING_MB") ? (size_t)std::atoll(std::getenv("NCX_G0_RING_MB")) : (size_t)192) << 20) : 0;
    const size_t need = row_need + extra + (allow_super && lm_env ? tab_need : 0) + lm_need + ring_plan_bytes;

    int k = tier.nhot_active - 1;
    while (k > 0 && hot_end - ((tier.slot_off[(size_t)k] + 255) & ~(size_t)255) < need) --k;
    const size_t start = (tier.slot_off[(size_t)k] + 255) & ~(size_t)255;
    if (hot_end - start < need) return tmax;

    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
    const double ppb_sync = now_s() - t0;
    double ppb_groups = 0.0, ppb_stage = 0.0;
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    pp_ev.clear();
    for (int s = k; s < tier.nhot_active; ++s) {
        const int g = tier.slot_g[(size_t)s];
        if (g >= 0) { pp_ev.push_back({s, g, tier.last[(size_t)s]}); tier.res[(size_t)g] = -1; tier.slot_g[(size_t)s] = -1; }
    }
    pp_evicted = tier.nhot_active - k;
    pp_old_nslots = tier.nslots;
    pp_old_nscratch = tier.nscratch;
    pp_borrow_start = start;
    pp_stg_used_hi = pp_old_nslots;
    for (int i = 0; i < std::max(0, stage_n); ++i) {
        tier.slot_off.push_back(start + (size_t)i * tier.slot_bytes);
        tier.slot_cap.push_back((uint32_t)tier.slot_bytes);
        tier.slot_g.push_back(-1);
        tier.last.push_back(0);
        slot_promo_gen.push_back(0);
    }
    tier.nslots += std::max(0, stage_n);
    tier.nscratch += std::max(0, stage_n);
    pp_saved_split_slots_cap = split_slots_cap;
    d_arena = tier.d_pool + start + extra;
    arena_cap = hot_end - start - extra;
    arena_used = 0;
    dmode = 2;
    if (!reuse_row) {
        pp_aliasing = true;
        alloc_row_scratch((size_t)T);
        pp_aliasing = false;
    }
    const int pf_half = std::max(1, tier.nscratch / 2);
    const int pf_sbase = tier.nslots - tier.nscratch;
    {
        static const bool pack_on = (std::getenv("NCX_DMA_PACK") && std::atoi(std::getenv("NCX_DMA_PACK")) != 0) ||
                                    (std::getenv("NCX_PEER_PACK") && std::atoi(std::getenv("NCX_PEER_PACK")) != 0);
        pp_pack_ok_calls = 0; pp_pack_bytes_sent = 0; pp_pack_fail = 0; pp_pack_cpu_s = 0.0;
        for (int h = 0; h < 4; ++h) {
            pp_pack_used[h] = false;
            if (pp_pack_h[h]) continue;
            pp_pack_bytes[h] = 0;
            if (pack_on) {
                const size_t bytes = (size_t)std::max(1, pf_half) * tier.slot_bytes;
                uint8_t* buf = nullptr;
                if (cudaMallocHost(&buf, bytes) == cudaSuccess && buf) {
                    pp_pack_h[h] = buf; pp_pack_bytes[h] = bytes;
                    if (cudaEventCreateWithFlags(&pp_pack_dma[h], cudaEventDisableTiming) != cudaSuccess) {
                        pp_pack_dma[h] = nullptr;
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
        }
    }
    size_t n_stg = 0;
    pp_stg_groups.clear();
    pp_g0_stage.clear();
    pp_layer_g0.assign(n_moe, 0);
    pp_layer_gn.assign(n_moe, 0);
    d_pp_res_tab = nullptr;
    d_pp_stg_tabs = nullptr;
    d_lm_streams = nullptr;
    d_lm_latent = nullptr;
    d_lm_zacc = nullptr;
    d_lm_ids = nullptr;
    d_lm_wts = nullptr;
    d_sup_work = nullptr; d_sup_own_h = nullptr; d_sup_xy = nullptr; pp_supxy_skip = false;
    d_sup_zraw = nullptr;
    d_sup_a16 = nullptr; d_sup_c32 = nullptr;
    d_sup_c32_elems = 0; d_sup_mcap = 0;
    if (allow_super && lm_env) {
        // Allocate static ExpDesc tables + layer-major buffers inside the same borrowed arena
        d_pp_res_tab = dalloc<ncx::ExpDesc>(n_moe * NEXP);
        // Build static resident & off-card staging plan for ALL MoE layers ONCE (zero host sync during prefill!)
        std::vector<ncx::ExpDesc> h_res(n_moe * NEXP);
        for (size_t m = 0; m < n_moe; ++m) {
            std::vector<int> off_e;
            off_e.reserve(NEXP);
            for (int e = 0; e < NEXP; ++e) {
                const size_t g = m * NEXP + (size_t)e;
                ncx::ExpDesc d = h_tab_meta[g];
                if (peer && g < peer_own1.size() && peer_own1[g]) {
                    d.base = nullptr;
                    h_res[g] = d;
                    continue;
                }
                const int r = tier.res[g];
                if (r >= 0 && r < tier.nhot_active) {
                    d.base = tier.d_pool + tier.slot_off[(size_t)r];
                } else {
                    d.base = nullptr;
                    off_e.push_back(e);
                }
                h_res[g] = d;
            }
            pp_layer_g0[m] = (int)pp_stg_groups.size();
            for (size_t idx = 0; idx < off_e.size(); idx += (size_t)stg_chunk) {
                const int gi = (int)pp_stg_groups.size();
                const int half = gi & 1;
                PPStgGroup grp;
                grp.moe_slot = (int)m;
                grp.half = half;
                const size_t cnt = std::min((size_t)stg_chunk, off_e.size() - idx);
                grp.gs.reserve(cnt);
                grp.slots.reserve(cnt);
                for (size_t j = 0; j < cnt; ++j) {
                    const int e = off_e[idx + j];
                    grp.gs.push_back((int)(m * NEXP) + e);
                    grp.slots.push_back(pf_sbase + half * pf_half + (int)j);
                }
                pp_stg_groups.push_back(std::move(grp));
            }
            pp_layer_gn[m] = (int)pp_stg_groups.size() - pp_layer_g0[m];
        }
        n_stg = pp_stg_groups.size();
        pp_g0_stage.assign(n_stg, 0);
        {
            const int g0_every = std::getenv("NCX_PEER_G0_EVERY") ? std::atoi(std::getenv("NCX_PEER_G0_EVERY")) : 0;
            const int g0_off = std::getenv("NCX_PEER_G0_OFF") ? std::atoi(std::getenv("NCX_PEER_G0_OFF")) : 0;
            const bool zc_all = std::getenv("NCX_PEER_ZC") && std::atoi(std::getenv("NCX_PEER_ZC")) != 0;
            if (g0_every > 0 && tier.d_pin_dev) {
                size_t g0_ng = 0, g0_ne = 0, g0_gb = 0;
                const int offm = ((g0_off % g0_every) + g0_every) % g0_every;
                for (size_t gi = 0; gi < n_stg; ++gi) {
                    if ((int)(gi % (size_t)g0_every) != offm) continue;
                    const PPStgGroup& grp = pp_stg_groups[gi];
                    bool ok = true;
                    size_t grp_bytes = 0;
                    for (int g : grp.gs) {
                        if (tier.pin_off[(size_t)g] < 0) { ok = false; break; }
                        grp_bytes += ((size_t)pack.experts[(size_t)g].bytes + 255) & ~(size_t)255;
                    }
                    if (!ok) continue;
                    pp_g0_stage[gi] = 1;
                    ++g0_ng; g0_ne += grp.gs.size(); g0_gb += grp_bytes;
                }
                if (g0_ng) {
                    std::fprintf(stderr, "[peer-stage] GPU0 zero-copy select: %zu/%zu groups, %zu experts, %.2f GiB (every %d off %d)\n",
                                 g0_ng, n_stg, g0_ne, (double)g0_gb / 1073741824.0, g0_every, offm);
                    if (zc_all) std::fprintf(stderr, "[peer-stage] warning: NCX_PEER_ZC also active\n");
                }
            } else if (g0_every > 0) {
                std::fprintf(stderr, "[peer-stage] GPU0 zero-copy disabled: mapped pinned host pointer unavailable\n");
            }
            // Selected experts are computed by GPU0's resident-expert grouped launch; give their
            // resident ExpDesc a device-mapped host base pointer (their stage table entry stays null).
            for (size_t gi = 0; gi < n_stg; ++gi) if (pp_g0_stage[gi]) {
                for (int g : pp_stg_groups[gi].gs)
                    h_res[(size_t)g].base = tier.d_pin_dev + tier.pin_off[(size_t)g];
            }
        }
        if (std::getenv("NCX_PP_DUMP")) {
            std::vector<int> own_c(n_moe, 0), stg_c(n_moe, 0);
            std::vector<double> stg_mb(n_moe, 0.0);
            for (size_t m = 0; m < n_moe; ++m)
                for (int e = 0; e < NEXP; ++e)
                    if (peer && m * NEXP + (size_t)e < peer_own1.size() && peer_own1[m * NEXP + (size_t)e]) ++own_c[m];
            for (const auto& grp : pp_stg_groups) {
                stg_c[(size_t)grp.moe_slot] += (int)grp.gs.size();
                for (int g : grp.gs) stg_mb[(size_t)grp.moe_slot] += (double)pack.experts[(size_t)g].bytes / 1048576.0;
            }
            for (size_t m = 0; m < n_moe; ++m)
                std::fprintf(stderr, "[pp-dump] layer %2zu own=%d hot=%d staged=%d groups=%d staged_MiB=%.1f\n", m, own_c[m],
                             NEXP - own_c[m] - stg_c[m], stg_c[m], pp_layer_gn[m], stg_mb[m]);
        }
        ppb_groups = now_s() - t0;
        d_pp_stg_tabs = n_stg ? dalloc<ncx::ExpDesc>(n_stg * NEXP) : nullptr;
        pp_peer_stage = false;
        {
            const char* ps_env = std::getenv("NCX_PP_PEER_STAGE");
            const bool want_ps = ps_env && std::atoi(ps_env) != 0;
            const bool zc_ps = std::getenv("NCX_PEER_ZC") && std::atoi(std::getenv("NCX_PEER_ZC")) != 0;
            bool ps_ok = want_ps && peer && peer->p2p() && n_stg > 0 && (!zc_ps || tier.d_pin_dev != nullptr);
            size_t max_gb = 0, total_gb = 0;
            size_t n_ps_exp = 0, n_unpinned = 0;
            std::vector<size_t> stg_bytes;
            if (ps_ok) {
                stg_bytes.reserve(pp_stg_groups.size());
                for (const PPStgGroup& grp : pp_stg_groups) {
                    size_t gb = 0;
                    for (int g : grp.gs) {
                        if (tier.pin_off[(size_t)g] < 0) ++n_unpinned;
                        gb += ((size_t)pack.experts[(size_t)g].bytes + 255) & ~(size_t)255;
                    }
                    stg_bytes.push_back(gb);
                    if (gb > max_gb) max_gb = gb;
                    total_gb += gb;
                    n_ps_exp += grp.gs.size();
                }
                if (n_unpinned) ps_ok = false;
            }
            if (ps_ok) {
                const double pst0 = now_s();
                double pst_alloc = 0, pst_hstg = 0, pst_up1 = 0, pst_up2 = 0;
                std::string ps_err;
                if (!peer->alloc_prefill_stage(stg_bytes, ps_err)) {
                    std::fprintf(stderr, "[peer-stage] disabled (%s); using GPU0 staging\n", ps_err.c_str());
                    ps_ok = false;
                } else {
                    const int nbuf = peer->prefill_stage_buffers();
                    // GPU0-local VRAM ring selection (one largest cold group per selected MoE layer).
                    pp_g0ring_on = false;
                    pp_g0ring_arena = false;
                    pp_g0ring_d = nullptr;
                    pp_g0ring_buf = 0;
                    pp_g0ring_nb = 0;
                    pp_g0ring_next = 0;
                    pp_g0ring_groups = 0;
                    pp_g0ring_bytes = 0;
                    pp_g0ring_slot.assign(n_stg, -1);
                    pp_g0ring_prev.assign(n_stg, -1);
                    pp_layer_g0ring_slot.assign(n_moe, -1);
                    pp_layer_g0ring_mask.assign(n_moe, 0);
                    const int ring_every = std::getenv("NCX_G0_RING_EVERY") ? std::atoi(std::getenv("NCX_G0_RING_EVERY")) : 0;
                    const int ring_off = std::getenv("NCX_G0_RING_OFF") ? std::atoi(std::getenv("NCX_G0_RING_OFF")) : 0;
                    if (ring_every > 0) {
                        const int ring_per = std::getenv("NCX_G0_RING_PER") ? std::atoi(std::getenv("NCX_G0_RING_PER")) : 1;
                        const bool ring_cold = std::getenv("NCX_G0_RING_COLD") && std::atoi(std::getenv("NCX_G0_RING_COLD")) != 0;
                        std::vector<std::vector<int>> layer_best(n_moe);
                        const int offm = ((ring_off % ring_every) + ring_every) % ring_every;
                        for (size_t gi = 0; gi < n_stg; ++gi) {
                            const int m = pp_stg_groups[gi].moe_slot;
                            if (m % ring_every != offm) continue;
                            layer_best[(size_t)m].push_back((int)gi);
                        }
                        for (size_t m = 0; m < n_moe; ++m) {
                            auto& v = layer_best[m];
                            if (ring_cold) {
                                std::sort(v.begin(), v.end(), [&](int a, int b) {
                                    double sa = 0, sb = 0;
                                    for (int g : pp_stg_groups[(size_t)a].gs) sa += (double)tier.heat[(size_t)g];
                                    for (int g : pp_stg_groups[(size_t)b].gs) sb += (double)tier.heat[(size_t)g];
                                    return sa / std::max<size_t>(1, stg_bytes[(size_t)a]) < sb / std::max<size_t>(1, stg_bytes[(size_t)b]);
                                });
                            } else {
                                std::sort(v.begin(), v.end(), [&](int a, int b) {
                                    return stg_bytes[(size_t)a] > stg_bytes[(size_t)b];
                                });
                            }
                            if ((int)v.size() > ring_per) v.resize((size_t)std::max(1, ring_per));
                        }
                        std::vector<int> chosen;
                        size_t max_buf = 0, ch_bytes = 0, ch_experts = 0;
                        for (size_t m = 0; m < n_moe; ++m) {
                            for (int gi : layer_best[m]) {
                                if (gi < 0) continue;
                                chosen.push_back(gi);
                                ch_bytes += stg_bytes[(size_t)gi];
                                ch_experts += pp_stg_groups[(size_t)gi].gs.size();
                                max_buf = std::max(max_buf, stg_bytes[(size_t)gi]);
                            }
                        }
                        const size_t want_mb = std::getenv("NCX_G0_RING_MB") ? (size_t)std::atoll(std::getenv("NCX_G0_RING_MB")) : 192;
                        const size_t cap = want_mb << 20;
                        int nb = max_buf ? (int)(cap / max_buf) : 0;
                        if (nb > 8) nb = 8;
                        if (ring_per > nb && nb > 0) {
                            std::vector<int> trimmed;
                            std::vector<int> per_m(n_moe, 0);
                            for (int gi : chosen) {
                                const int m = pp_stg_groups[(size_t)gi].moe_slot;
                                if (per_m[(size_t)m] >= nb) continue;
                                ++per_m[(size_t)m];
                                trimmed.push_back(gi);
                            }
                            chosen.swap(trimmed);
                        }
                        if (nb > 0 && !chosen.empty() && max_buf > 0) {
                            const size_t alloc_bytes = max_buf * (size_t)nb;
                            uint8_t* rd = dalloc<uint8_t>(alloc_bytes);
                            cudaStream_t rs = nullptr;
                            if (cudaStreamCreateWithFlags(&rs, cudaStreamNonBlocking) == cudaSuccess && rs) {
                                bool ok = true;
                                pp_g0ring_ev_copy.resize((size_t)nb);
                                for (int s = 0; s < nb; ++s) {
                                    pp_g0ring_ev_copy[(size_t)s] = nullptr;
                                    if (cudaEventCreateWithFlags(&pp_g0ring_ev_copy[(size_t)s], cudaEventDisableTiming) != cudaSuccess) { ok = false; break; }
                                }
                                pp_g0ring_ev_use.resize((size_t)n_moe);
                                for (int m = 0; ok && m < n_moe; ++m) {
                                    pp_g0ring_ev_use[(size_t)m] = nullptr;
                                    if (cudaEventCreateWithFlags(&pp_g0ring_ev_use[(size_t)m], cudaEventDisableTiming) != cudaSuccess) { ok = false; break; }
                                }
                                if (!ok) {
                                    (void)cudaGetLastError();
                                    for (auto& ev : pp_g0ring_ev_copy) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
                                    for (auto& ev : pp_g0ring_ev_use) if (ev) { cudaEventDestroy(ev); ev = nullptr; }
                                    pp_g0ring_ev_copy.clear();
                                    pp_g0ring_ev_use.clear();
                                    cudaStreamDestroy(rs);
                                    rs = nullptr;
                                } else {
                                    pp_g0ring_d = rd;
                                    pp_g0ring_arena = true;
                                    pp_g0ring_buf = max_buf;
                                    pp_g0ring_nb = nb;
                                    pp_g0ring_st = rs;
                                    pp_g0ring_on = true;
                                    pp_g0ring_groups = chosen.size();
                                    pp_g0ring_bytes = ch_bytes;
                                    std::vector<int> prev_slot((size_t)nb, -1);
                                    size_t idx = 0;
                                    for (int gi : chosen) {
                                        const int m = pp_stg_groups[(size_t)gi].moe_slot;
                                        const int slot = (int)(idx % (size_t)nb);
                                        ++idx;
                                        pp_g0ring_slot[(size_t)gi] = slot;
                                        pp_g0ring_prev[(size_t)gi] = prev_slot[(size_t)slot];
                                        prev_slot[(size_t)slot] = m;
                                        pp_layer_g0ring_slot[(size_t)m] = slot;
                                        pp_layer_g0ring_mask[(size_t)m] |= (1u << slot);
                                        uint8_t* dst = rd + (size_t)slot * max_buf;
                                        size_t off = 0;
                                        for (int g : pp_stg_groups[(size_t)gi].gs) {
                                            h_res[(size_t)g].base = dst + off;
                                            off += ((size_t)pack.experts[(size_t)g].bytes + 255) & ~(size_t)255;
                                        }
                                    }
                                    std::fprintf(stderr, "[g0-ring] ON: %zu groups (%d experts), %.2f GiB, %d x %.1f MiB buffers, arena %.1f MiB (cap %.0f MiB, every %d off %d)\n",
                                                 pp_g0ring_groups, (int)ch_experts, pp_g0ring_bytes / 1073741824.0, nb, max_buf / 1048576.0,
                                                 alloc_bytes / 1048576.0, (double)want_mb, (int)ring_every, (int)offm);
                                }
                            } else {
                                (void)cudaGetLastError();
                                if (rs) cudaStreamDestroy(rs);
                            }
                        }
                        if (!pp_g0ring_on) {
                            std::fprintf(stderr, "[g0-ring] disabled: cap %.0f MiB, max group %.1f MiB, nb %d\n",
                                         (double)want_mb, (double)max_buf / 1048576.0, nb);
                        }
                    }
                    pst_alloc = now_s() - pst0;
                    static thread_local std::vector<ncx::ExpDesc> h_stg1;
                    static thread_local std::vector<uint8_t> stage_mask;
                    h_stg1.assign((size_t)n_stg * NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
                    stage_mask.assign(pack.experts.size(), 0);
                    for (size_t gi = 0; gi < n_stg; ++gi) {
                        const PPStgGroup& grp = pp_stg_groups[gi];
                        uint8_t* pbuf = peer->prefill_stage_group_buf((int)gi);
                        size_t off = 0;
                        if (gi < pp_g0_stage.size() && pp_g0_stage[gi]) continue;
                        if (pp_g0ring_slot[gi] >= 0) continue;
                        for (int g : grp.gs) {
                            const int e = g % NEXP;
                            ncx::ExpDesc d = h_tab_meta[(size_t)g];
                            d.base = zc_ps ? (tier.d_pin_dev + tier.pin_off[(size_t)g]) : (pbuf + off);
                            h_stg1[gi * NEXP + (size_t)e] = d;
                            stage_mask[(size_t)g] = 1;
                            off += ((size_t)pack.experts[(size_t)g].bytes + 255) & ~(size_t)255;
                        }
                    }
                    pst_hstg = now_s() - pst0;
                    if (!peer->upload_prefill_stage_table(h_stg1, stage_mask, ps_err)) {
                        std::fprintf(stderr, "[peer-stage] upload failed (%s); using GPU0 staging\n", ps_err.c_str());
                        peer->disable_prefill_stage();
                        ps_ok = false;
                    } else {
                        pst_up1 = now_s() - pst0;
                        static const bool layer_fuse_env = std::getenv("NCX_PEER_LAYER_FUSE") && std::atoi(std::getenv("NCX_PEER_LAYER_FUSE")) != 0;
                        if (layer_fuse_env) {
                            static thread_local std::vector<int> grp_slot;
                            grp_slot.resize((size_t)n_stg);
                            for (size_t gi = 0; gi < (size_t)n_stg; ++gi) grp_slot[gi] = pp_stg_groups[gi].moe_slot;
                            std::string lf_err;
                            if (!peer->upload_prefill_layer_table(h_stg1, grp_slot, lf_err)) {
                                std::fprintf(stderr, "[peer-stage] layer-fuse upload failed (%s); using group launches\n", lf_err.c_str());
                            }
                        }
                        pst_up2 = now_s() - pst0;
                        if (std::getenv("NCX_PROF_PP")) std::fprintf(stderr, "[pp-prof] ppstage alloc=%.3fms hstg=%.3fms upload_stage=%.3fms upload_layer=%.3fms\n", 1e3*pst_alloc, 1e3*pst_hstg, 1e3*(pst_up1-pst_hstg), 1e3*(pst_up2-pst_up1));
                        pp_peer_stage = true;
                        std::fprintf(stderr, "[peer-stage] ON: %zu experts in %zu groups, %.2f GiB total, %.1f MiB max group, %d buffer(s)\n",
                                     n_ps_exp, n_stg, total_gb / 1073741824.0, max_gb / 1048576.0, nbuf);
                    }
                }
            } else if (want_ps) {
                std::fprintf(stderr, "[peer-stage] disabled (%s); using GPU0 staging\n",
                             !peer ? "no peer" : !peer->p2p() ? "no P2P" : n_stg == 0 ? "no stage groups" : "unpinned stage experts");
            }
        }
        ppb_stage = now_s() - t0;
        // Super-batches embed all chunks from disjoint host rows before their DMA completes.
        // Grow the pinned embedding staging buffer past pp_max when super_T is larger.
        if ((size_t)super_T > h_emb_rows) {
            CK(cudaStreamSynchronize(st));
            if (emb_inflight && ev_emb_done) { CK(cudaEventSynchronize(ev_emb_done)); emb_inflight = false; }
            if (h_emb_raw) { (void)cudaFreeHost(h_emb_raw); h_emb_raw = nullptr; h_emb_rows = 0; }
            CK(cudaMallocHost(&h_emb_raw, (size_t)super_T * emb_row_bytes));
            h_emb_rows = (size_t)super_T;
        }
        if (use_multi) {
            d_lm_streams = dalloc<float>((size_t)super_T * R * H);
            d_lm_latent = dalloc<bf16>((size_t)super_T * LAT);
            d_lm_zacc = dalloc<double>((size_t)super_T * LAT);
            d_lm_ids = dalloc<int32_t>((size_t)super_T * TOPK);
            d_lm_wts = dalloc<float>((size_t)super_T * TOPK);
        } else {
            d_lm_streams = d_streams;
            d_lm_latent = d_latent;
            d_lm_zacc = dalloc<double>((size_t)T * LAT);
            d_lm_ids = d_topk_ids;
            d_lm_wts = d_topk_wts;
        }
        {
            const size_t wb = sup_work_bytes(super_T);
            const bool scratch_sup = std::getenv("NCX_PP_SCRATCH_SUP") && std::atoi(std::getenv("NCX_PP_SCRATCH_SUP")) != 0;
            const size_t sc_bytes = (size_t)pp_old_nscratch * tier.slot_bytes;
            const size_t sc_base = (tier.nhot >= 0 && (size_t)tier.nhot < tier.slot_off.size())
                ? tier.slot_off[(size_t)tier.nhot] : tier.slot_off[(size_t)tier.nhot_active];
            if (scratch_sup && wb <= sc_bytes) {
                d_sup_work = tier.d_pool + sc_base;
                std::fprintf(stderr, "[scratch-sup] sup work %.2f GiB -> GPU0 scratch region off %.2f GiB (avail %.2f GiB, %d slots)\n",
                             wb / 1073741824.0, sc_base / 1073741824.0, sc_bytes / 1073741824.0, pp_old_nscratch);
            } else {
                d_sup_work = dalloc<uint8_t>(wb);
                if (scratch_sup) std::fprintf(stderr, "[scratch-sup] disabled: need %.2f GiB, scratch avail %.2f GiB (%d slots)\n",
                                               wb / 1073741824.0, sc_bytes / 1073741824.0, pp_old_nscratch);
            }
            if (reuse_row) std::fprintf(stderr, "[reuse-row] row scratch kept in place (T=%d <= Tmax=%d)\n", T, Tmax);
            const bool own_sep = std::getenv("NCX_PP_OWN_SEP") && std::atoi(std::getenv("NCX_PP_OWN_SEP")) != 0;
            d_sup_own_h = nullptr;
            if (own_sep) {
                const size_t ohb = sup_own_h_extra(super_T);
                const size_t sc_bytes = (size_t)pp_old_nscratch * tier.slot_bytes;
                const size_t sc_base = (tier.nhot >= 0 && (size_t)tier.nhot < tier.slot_off.size())
                    ? tier.slot_off[(size_t)tier.nhot] : tier.slot_off[(size_t)tier.nhot_active];
                if (ohb > 0 && ohb <= sc_bytes) {
                    d_sup_own_h = tier.d_pool + sc_base;
                    std::fprintf(stderr, "[own-sep] own h %.2f GiB -> GPU0 scratch region off %.2f GiB (avail %.2f GiB, %d slots)\n",
                                 ohb / 1073741824.0, sc_base / 1073741824.0, sc_bytes / 1073741824.0, pp_old_nscratch);
                } else {
                    std::fprintf(stderr, "[own-sep] disabled: need %.2f GiB, scratch avail %.2f GiB (%d slots)\n",
                                 ohb / 1073741824.0, sc_bytes / 1073741824.0, pp_old_nscratch);
                }
            }
            pp_supxy_skip = pp_supxy_skip_plan;
            d_sup_xy = pp_supxy_skip ? nullptr : dalloc<float>((size_t)super_T * TOPK * LAT);
            const size_t zraw_bytes = (size_t)super_T * LAT * 2;
            if (!g_pp_zraw_cache || g_pp_zraw_cache_bytes < zraw_bytes) {
                if (g_pp_zraw_cache) { (void)cudaFree(g_pp_zraw_cache); g_pp_zraw_cache = nullptr; g_pp_zraw_cache_bytes = 0; }
                CK(cudaMalloc(&g_pp_zraw_cache, zraw_bytes));
                g_pp_zraw_cache_bytes = zraw_bytes;
            }
            d_sup_zraw = g_pp_zraw_cache;
            d_sup_c32 = reinterpret_cast<float*>(d_sup_work);
            d_sup_c32_elems = (size_t)super_T * sup_c32_width();
            d_sup_a16 = reinterpret_cast<__half*>(d_sup_work + align256((size_t)super_T * sup_c32_width() * 4));
            d_sup_mcap = 0;  // armed only while prefill_super_chunks runs
        }
        if (!pp_peer_stage && !pp_g0_stage.empty()) {
            for (size_t gi = 0; gi < pp_g0_stage.size(); ++gi) if (pp_g0_stage[gi])
                for (int g : pp_stg_groups[gi].gs) h_res[(size_t)g].base = nullptr;
            pp_g0_stage.clear();
        }
        // Upload static resident + staging ExpDesc tables ONCE (sync memcpy from local stack vectors)
        CK(cudaMemcpy(d_pp_res_tab, h_res.data(), h_res.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        if (n_stg > 0 && !pp_peer_stage) {
            std::vector<ncx::ExpDesc> h_stg(n_stg * NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
            for (size_t gi = 0; gi < n_stg; ++gi) {
                const PPStgGroup& grp = pp_stg_groups[gi];
                for (size_t j = 0; j < grp.gs.size(); ++j) {
                    const int g = grp.gs[j];
                    const int e = g % NEXP;
                    ncx::ExpDesc d = h_tab_meta[(size_t)g];
                    d.base = tier.d_pool + tier.slot_off[(size_t)grp.slots[j]];
                    h_stg[gi * NEXP + (size_t)e] = d;
                }
            }
            CK(cudaMemcpy(d_pp_stg_tabs, h_stg.data(), h_stg.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        }
    }
    const double ppb_end = now_s() - t0;
    if (std::getenv("NCX_PROF_PP")) std::fprintf(stderr, "[pp-prof] begin sync=%.3fms groups=%.3fms stage=%.3fms end=%.3fms\n", 1e3*ppb_sync, 1e3*ppb_groups, 1e3*ppb_stage, 1e3*ppb_end);
    dmode = 0;
    pp_arena_lo = start + extra;
    pp_arena_hi = start + extra + arena_used;
    pp_arena_bytes = arena_used;
    pp_on = true;
    pp_lm_on = allow_super && lm_env && (tier.nscratch >= 2);
    pp_super_had_prev = false;
    pp_T = T;
    pp_super_T = super_T;
    Tcap = T;
    pp_t_begin = now_s();
    pp_fb0 = tier.fetch_bytes;
    pp_miss0 = (long)tier.misses;
    std::fprintf(stderr, "[pp-pool] prefill chunk %d (super %d, S=%d, decode %d): %.2f GiB borrowed from %d hot slots (%d evicted, %.0f%%), %zu stg groups, %.0f ms\n",
                 T, super_T, (super_T + T - 1) / T, tmax, pp_arena_bytes / 1073741824.0, pp_evicted, (int)pp_ev.size(),
                 100.0 * (double)(hot_end - start) / (double)std::max<size_t>(1, hot_span), n_stg, 1e3 * (now_s() - t0));
    std::fprintf(stderr, "[pp-pool] + %d staging slots (%.2f GiB), scratch region now %d slots (%d/half)\n",
                 std::max(0, stage_n), (double)extra / 1073741824.0, tier.nscratch, pf_half);
    return T;
}

// give the slots back: untouched lent slots are reused directly (zero PCIe copy!); clobbered ones are batch-restored
void Engine::pp_end() {
    if (!pp_on) return;
    const bool prof_pp = std::getenv("NCX_PROF_PP") && std::atoi(std::getenv("NCX_PROF_PP")) != 0;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    const double t_sync_st = now_s();
    const double pf_s = now_s() - pp_t_begin;
    const double pf_gib = (double)(tier.fetch_bytes - pp_fb0) / 1073741824.0;
    size_t i = 0;
    row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; });
    split_slots_cap = pp_saved_split_slots_cap;
    d_arena = nullptr;
    d_pp_res_tab = nullptr;
    d_pp_stg_tabs = nullptr;
    d_lm_streams = nullptr;
    d_lm_latent = nullptr;
    d_lm_zacc = nullptr;
    d_lm_ids = nullptr;
    d_lm_wts = nullptr;
    d_sup_work = nullptr; d_sup_own_h = nullptr; d_sup_xy = nullptr; pp_supxy_skip = false;
    d_sup_zraw = nullptr;
    d_sup_a16 = nullptr; d_sup_c32 = nullptr;
    d_sup_c32_elems = 0; d_sup_mcap = 0;
    pp_stg_groups.clear();
    pp_g0_stage.clear();
    if (pp_g0ring_st) {
        (void)cudaSetDevice(0);
        (void)cudaStreamSynchronize(pp_g0ring_st);
    }
    for (auto& ev : pp_g0ring_ev_copy) if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; }
    for (auto& ev : pp_g0ring_ev_use) if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; }
    pp_g0ring_ev_copy.clear();
    pp_g0ring_ev_use.clear();
    if (pp_g0ring_st) { (void)cudaStreamDestroy(pp_g0ring_st); pp_g0ring_st = nullptr; }
    if (pp_g0ring_d && !pp_g0ring_arena) (void)cudaFree(pp_g0ring_d);
    pp_g0ring_d = nullptr;
    pp_g0ring_arena = false;
    pp_g0ring_on = false;
    pp_g0ring_buf = 0;
    pp_g0ring_nb = 0;
    pp_g0ring_next = 0;
    pp_g0ring_groups = 0;
    pp_g0ring_bytes = 0;
    pp_g0ring_slot.clear();
    pp_g0ring_prev.clear();
    pp_layer_g0ring_slot.clear();
    pp_layer_g0ring_mask.clear();
    const double t_pre_disable = now_s();
    if (peer) peer->disable_prefill_stage();
    const double t_disable = now_s();
    pp_peer_stage = false;
    pp_on = false;
    pp_lm_on = false;
    pp_super_T = 0;
    Tcap = Tmax;
    CK(cudaStreamSynchronize(stc));
    const double t_stc = now_s();
    const bool keep_pack = std::getenv("NCX_PEER_PACK") && std::atoi(std::getenv("NCX_PEER_PACK")) != 0;
    for (int h = 0; h < 4; ++h) {
        if (!keep_pack) {
            if (pp_pack_h[h]) { (void)cudaFreeHost(pp_pack_h[h]); pp_pack_h[h] = nullptr; }
            pp_pack_bytes[h] = 0;
            if (pp_pack_dma[h]) { (void)cudaEventDestroy(pp_pack_dma[h]); pp_pack_dma[h] = nullptr; }
        }
        pp_pack_used[h] = false;
    }
    const size_t stg_written_lo = pp_borrow_start;
    const size_t stg_written_hi = (pp_stg_used_hi > pp_old_nslots)
        ? (pp_borrow_start + (size_t)(pp_stg_used_hi - pp_old_nslots) * tier.slot_bytes)
        : pp_borrow_start;
    tier.slot_off.resize((size_t)pp_old_nslots);
    tier.slot_cap.resize((size_t)pp_old_nslots);
    tier.slot_g.resize((size_t)pp_old_nslots);
    tier.last.resize((size_t)pp_old_nslots);
    slot_promo_gen.resize((size_t)pp_old_nslots, 0);
    tier.nslots = pp_old_nslots;
    tier.nscratch = pp_old_nscratch;
    const size_t fb = tier.fetch_bytes;
    std::vector<int> r_gs, r_slots;
    r_gs.reserve(pp_ev.size());
    r_slots.reserve(pp_ev.size());
    size_t reused_untouched = 0;
    for (const PPEvict& v : pp_ev) {
        const size_t slo = tier.slot_off[(size_t)v.slot];
        const size_t shi = slo + tier.slot_cap[(size_t)v.slot];
        const bool hit_stg = (stg_written_hi > stg_written_lo) && (slo < stg_written_hi && shi > stg_written_lo);
        const bool hit_arena = (slo < pp_arena_hi && shi > pp_arena_lo);
        if (hit_stg || hit_arena) {
            r_gs.push_back(v.g);
            r_slots.push_back(v.slot);
        } else {
            ++reused_untouched;
        }
        tier.res[(size_t)v.g] = v.slot;
        tier.slot_g[(size_t)v.slot] = v.g;
        tier.last[(size_t)v.slot] = v.last;
    }
    std::fill(tab_dirty.begin(), tab_dirty.end(), 1);
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    if (!r_gs.empty()) fetch_experts_batch(r_gs.data(), r_slots.data(), (int)r_gs.size(), stc);
    tier.fetch_bytes = fb;
    CK(cudaEventRecord(ev_copy, stc));
    CK(cudaStreamWaitEvent(st, ev_copy, 0));  // everything queued on the compute stream from here on sees the restored slots
    pp_t_end = now_s();
    if (prof_pp) std::fprintf(stderr, "[pp-prof] end total=%.3fms wait_st=%.3fms pre_disable=%.3fms disable=%.3fms stc=%.3fms tail_issue=%.3fms restore_n=%zu\n",
        1e3*(pp_t_end-t0), 1e3*(t_sync_st-t0), 1e3*(t_pre_disable-t_sync_st), 1e3*(t_disable-t_pre_disable),
        1e3*(t_stc-t_disable), 1e3*(pp_t_end-t_stc), r_gs.size());
    std::fprintf(stderr, "[pp-pool] restored %zu experts (%zu reused untouched, zero copy), %.0f ms issue (prefill %.2fs since begin)\n",
                 r_gs.size(), reused_untouched, 1e3 * (now_s() - t0), pp_t_end - pp_t_begin);
    std::fprintf(stderr, "[pp-pool] PCIe during the prefill: %.2f GiB of expert slabs uploaded in %.2fs = %.2f GiB/s (%.2f GB/s) average, %ld expert copies\n",
                 pf_gib, pf_s, pf_s > 0 ? pf_gib / pf_s : 0.0, pf_s > 0 ? pf_gib * 1.073741824 / pf_s : 0.0, (long)tier.misses - pp_miss0);
    std::fprintf(stderr, "[dma-pack] ok_calls=%zu fail=%zu bytes=%.2fGiB cpu=%.0fms bufs=%d,%d\n",
                 pp_pack_ok_calls, pp_pack_fail, (double)pp_pack_bytes_sent / 1073741824.0, 1e3 * pp_pack_cpu_s,
                 pp_pack_h[0] && pp_pack_h[1] ? 1 : 0, pp_pack_h[2] && pp_pack_h[3] ? 1 : 0);
    pp_ev.clear();
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
}

bool Engine::ensure_stage() {
    if (tier.h_stage) return true;
    if (tier.stage_unavailable) return false;
    uint8_t* stage = nullptr;
    const size_t bytes = (size_t)Tier::NSTAGE * tier.slot_bytes;
    cudaError_t rc = cudaMallocHost(&stage, bytes);
    if (rc != cudaSuccess) {
        if (stage) (void)cudaFreeHost(stage);
        (void)cudaGetLastError();
        tier.stage_unavailable = true;
        std::fprintf(stderr, "[ncx] pinned staging: %llu-byte allocation failed (%s); using synchronous source-home copies\n",
                     (unsigned long long)bytes, cudaGetErrorString(rc));
        return false;
    }
    // Publish neither the pointer nor partially initialized events unless the whole ring is ready.
    cudaEvent_t events[Tier::NSTAGE] = {};
    int made = 0;
    for (; made < Tier::NSTAGE; ++made) {
        rc = cudaEventCreateWithFlags(&events[made], cudaEventDisableTiming);
        if (rc != cudaSuccess) break;
    }
    if (made != Tier::NSTAGE) {
        for (int i = 0; i < made; ++i) (void)cudaEventDestroy(events[i]);
        (void)cudaFreeHost(stage);
        (void)cudaGetLastError();
        tier.stage_unavailable = true;
        std::fprintf(stderr, "[ncx] pinned staging: event setup failed (%s); using synchronous source-home copies\n", cudaGetErrorString(rc));
        return false;
    }
    tier.h_stage = stage;
    for (int i = 0; i < Tier::NSTAGE; ++i) tier.stage_ev[i] = events[i];
    return true;
}

void Engine::fetch_prefill_readahead_gs(const int* gs, const int* slots, int count, cudaStream_t cs) {
    if (count <= 0) return;
    if (!cs) cs = stc;
    PPReadPool::Job jobs[Tier::NSTAGE];
    int head = 0, tail = 0, outstanding = 0;
    bool read_ok = true;
    auto finish = [&](bool enqueue) {
        PPReadPool::Job& j = jobs[head];
        const bool ok = pp_read_pool->wait(&j);
        head = (head + 1) % Tier::NSTAGE;
        --outstanding;
        if (!ok) return false;
        if (!enqueue) return true;
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)j.slot], j.dst, j.bytes, cudaMemcpyHostToDevice, cs));
        CK(cudaEventRecord(tier.stage_ev[j.stage], cs));
        tier.stage_used[j.stage] = true;
        tier.fetch_bytes += j.bytes;
        return true;
    };
    for (int i = 0; i < count && read_ok; ++i) {
        const int g = gs[i], slot = slots[i];
        pp_note_stg_slot(slot);
        const ncx::Expert& x = pack.experts[(size_t)g];
        const TierHome home = source_home(g);
        if (home == HOME_PINNED) { fetch_expert(g, slot, cs); continue; }
        if (outstanding == Tier::NSTAGE && !finish(true)) { read_ok = false; break; }
        if (!ensure_stage()) { fetch_expert(g, slot, cs); continue; }
        const int si = tier.stage_cur;
        tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
        if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));
        PPReadPool::Job& j = jobs[tail];
        tail = (tail + 1) % Tier::NSTAGE;
        j = PPReadPool::Job{};
        j.home = home;
        j.slot = slot;
        j.stage = si;
        j.dst = tier.h_stage + (size_t)si * tier.slot_bytes;
        j.bytes = x.bytes;
        if (home == HOME_PACK) { j.pack = &pack; j.exp = &x; j.off = x.off; ++tier.ssd_reads; }
        else j.src = tier.h_pageable.data() + tier.pageable_off[(size_t)g];
        if (!pp_read_pool) pp_read_pool.reset(new PPReadPool);
        pp_read_pool->submit(&j);
        ++outstanding;
    }
    while (outstanding) if (!finish(read_ok)) read_ok = false;
    if (!read_ok) {
        pp_read_pool.reset();
        std::fprintf(stderr, "expert read failed\n");
        std::exit(8);
    }
}

bool Engine::fetch_experts_batch_packed(const int* gs, const int* slots, int count, int half, cudaStream_t cs) {
    auto pfail = [&](const char* why) {
        static int shown = 0;
        ++pp_pack_fail;
        if (shown < 4) { ++shown; std::fprintf(stderr, "[dma-pack] fallback: %s count=%d half=%d hbuf=%p ev=%p cap=%zu need=%zu\n",
                        why, count, half, (void*)(half >= 0 && half < 2 ? pp_pack_h[half] : nullptr),
                        (void*)(half >= 0 && half < 2 ? pp_pack_dma[half] : nullptr),
                        (size_t)(half >= 0 && half < 2 ? pp_pack_bytes[half] : 0),
                        (size_t)count * tier.slot_bytes); }
        return false;
    };
    if (count <= 0 || half < 0 || half > 1 || !pp_pack_h[half] || !pp_pack_dma[half]) return pfail("no-buffer");
    if ((size_t)count * tier.slot_bytes > pp_pack_bytes[half]) return pfail("too-big");
    const size_t base_off = tier.slot_off[(size_t)slots[0]];
    for (int i = 0; i < count; ++i) {
        const int g = gs[i], slot = slots[i];
        if (tier.pin_off[(size_t)g] < 0) return pfail("unpinned");
        const ncx::Expert& x = pack.experts[(size_t)g];
        if (x.bytes > tier.slot_bytes) return pfail("big-expert");
        if (tier.slot_off[(size_t)slot] != base_off + (size_t)i * tier.slot_bytes) return pfail("slots-not-contig");
    }
    if (!cs) cs = st;
    if (pp_pack_used[half]) CK(cudaEventSynchronize(pp_pack_dma[half]));
    const double tc0 = now_s();
    uint8_t* buf = pp_pack_h[half];
    for (int i = 0; i < count; ++i) {
        const int g = gs[i], slot = slots[i];
        const ncx::Expert& x = pack.experts[(size_t)g];
        pp_note_stg_slot(slot);
        std::memcpy(buf + (size_t)i * tier.slot_bytes, tier.h_pin + tier.pin_off[(size_t)g], x.bytes);
        tier.fetch_bytes += x.bytes;
    }
    pp_pack_cpu_s += now_s() - tc0;
    CK(cudaMemcpyAsync(tier.d_pool + base_off, buf, (size_t)count * tier.slot_bytes, cudaMemcpyHostToDevice, cs));
    CK(cudaEventRecord(pp_pack_dma[half], cs));
    pp_pack_used[half] = true;
    ++pp_pack_ok_calls;
    pp_pack_bytes_sent += (size_t)count * tier.slot_bytes;
    return true;
}

void Engine::fetch_experts_batch(const int* gs, const int* slots, int count, cudaStream_t cs) {
    if (count <= 0) return;
    if (!cs) cs = st;
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> sizes;
    std::vector<int> unpin_gs, unpin_slots;
    dsts.reserve((size_t)count);
    srcs.reserve((size_t)count);
    sizes.reserve((size_t)count);
    for (int i = 0; i < count; ++i) {
        const int g = gs[i], slot = slots[i];
        pp_note_stg_slot(slot);
        const ncx::Expert& x = pack.experts[(size_t)g];
        if (tier.pin_off[(size_t)g] >= 0) {
            dsts.push_back(tier.d_pool + tier.slot_off[(size_t)slot]);
            srcs.push_back(tier.h_pin + tier.pin_off[(size_t)g]);
            sizes.push_back(x.bytes);
            tier.fetch_bytes += x.bytes;
        } else {
            unpin_gs.push_back(g);
            unpin_slots.push_back(slot);
        }
    }
    if (!dsts.empty()) {
        bool batched = false;
#if !defined(STRATA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
        static const bool use_batch = !std::getenv("NCX_DMA_BATCH") || std::atoi(std::getenv("NCX_DMA_BATCH")) != 0;
        if (use_batch && dsts.size() > 1) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            attr.srcLocHint.type = cudaMemLocationTypeHost;
            attr.dstLocHint.type = cudaMemLocationTypeDevice;
            attr.dstLocHint.id = 0;
            size_t attrIdx = 0;
            cudaError_t be = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), dsts.size(), &attr, &attrIdx, 1, cs);
            if (be == cudaSuccess) batched = true;
            else (void)cudaGetLastError();
        }
#endif
        if (!batched) {
            for (size_t i = 0; i < dsts.size(); ++i) {
                CK(cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyHostToDevice, cs));
            }
        }
    }
    if (!unpin_gs.empty()) {
        // P15: use 4-worker parallel host read-ahead for unpinned (pageable/PACK) experts in super-batches & pp_end refill.
        if (pp_readahead && unpin_gs.size() > 1) {
            fetch_prefill_readahead_gs(unpin_gs.data(), unpin_slots.data(), (int)unpin_gs.size(), cs);
        } else {
            for (size_t i = 0; i < unpin_gs.size(); ++i) fetch_expert(unpin_gs[i], unpin_slots[i], cs);
        }
    }
}

bool Engine::prefill_super_chunks(const int* ids, const std::vector<SuperChunk>& chunks, bool want_last_logits,
                                  std::vector<std::vector<uint8_t>>* ckpt_blobs,
                                  const std::function<bool(int, int)>& layer_cb) {
    if (chunks.empty()) return true;
    const int S = (int)chunks.size();
    int M_tot = 0;
    bool any_own = false, any_want_logits = false;
    for (const auto& ch : chunks) {
        M_tot += ch.len;
        any_own = any_own || ch.own_pos;
        any_want_logits = any_want_logits || ch.want_logits;
    }
    if (!any_own) {
        if (pos + M_tot > max_ctx) { std::fprintf(stderr, "prefill_super: pos=%d + M=%d exceeds max_ctx=%d\n", pos, M_tot, max_ctx); std::exit(4); }
        if (kv_elastic) {
            if (!ensure_kv_for(pos + M_tot)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + M_tot); std::exit(5); }
        }
        kv_ensure(pos + M_tot);
    } else if (M_tot > pp_super_T) {
        std::fprintf(stderr, "prefill_super: multi-slot M=%d exceeds super_T=%d\n", M_tot, pp_super_T);
        return false;
    }
    if (!d_sup_work || (!d_sup_xy && !pp_supxy_skip) || pp_super_T <= 0) {
        std::fprintf(stderr, "prefill_super: super work buffers are not allocated\n");
        return false;
    }
    // The transformed half latent reuses d_lm_latent in place; the raw half copy lives in d_sup_zraw.
    const __half* sup_zhl = (d_sup_zraw && d_lm_latent) ? reinterpret_cast<const __half*>(d_lm_latent) : nullptr;
    const __half* sup_zraw = d_sup_zraw;

    // Map chunk index -> ckpt_blobs index for borders that request GDP checkpoint capture inside the layer loop.
    std::vector<int> ckpt_slot((size_t)S, -1);
    const size_t gdp_lb = (size_t)(DQ + DK + DV) * 3 * 2 + (size_t)GDP_HEADS * GDP_V * GDP_QK * 4;
    if (ckpt_blobs) {
        int n_ck = 0;
        for (int c = 0; c < S; ++c) if (chunks[(size_t)c].save_ckpt) ckpt_slot[(size_t)c] = n_ck++;
        int n_gdp = 0;
        for (const auto& l : L) if (l.mixer == 1) ++n_gdp;
        ckpt_blobs->resize((size_t)n_ck);
        for (int ci = 0; ci < n_ck; ++ci) (*ckpt_blobs)[(size_t)ci].resize((size_t)n_gdp * gdp_lb);
    }

    // Step 0: embed all chunks into d_lm_streams. Each chunk uses its own slice of the
    // pinned host staging buffer, so no host synchronize is needed between chunks: all
    // copies/embeds are stream-ordered on st.
    for (int c = 0; c < S; ++c) {
        const auto& ch = chunks[(size_t)c];
        const int* cids = ch.ids ? ch.ids : (ids ? ids + ch.off : nullptr);
        if (!cids) { std::fprintf(stderr, "prefill_super: chunk %d has no token ids\n", c); return false; }
        embed_rows(cids, ch.len, ch.off, c == 0);
        nc_embed_to_wide_streams(d_emb, d_lm_streams + (size_t)ch.off * R * H, ch.len, H, R, st);
    }

    // Carve the persistent super-batch work buffers.  c32 is only live inside qlin/qlin_act,
    // so the latent/router scratch, routed_out/shortcut and final-logit rows are overlaid on
    // its first 60 MiB; they are written before or after every dense GEMM.
    auto a256 = [](size_t x) { return (x + 255) & ~(size_t)255; };
    const size_t Tsup = (size_t)pp_super_T;
    const size_t c32_bytes = a256(Tsup * sup_c32_width() * 4);
    const size_t zbytes = a256(Tsup * LAT * 2);
    const size_t hbytes = a256(Tsup * H * 2);
    bf16* sup_zroute = reinterpret_cast<bf16*>(d_sup_work);
    bf16* sup_znorm = reinterpret_cast<bf16*>(d_sup_work + zbytes);
    bf16* sup_routed = reinterpret_cast<bf16*>(d_sup_work + 2 * zbytes);
    // sup_routed holds the normalized mixer input during run_mixer_block and is dead before MoE B1
    // needs sup_shortcut, so the two H-wide scratch buffers share storage (saves T*H*2 bytes).
    bf16* sup_shortcut = sup_routed;
    bf16* sup_last = reinterpret_cast<bf16*>(d_sup_work + 2 * zbytes + hbytes);
    if (2 * zbytes + 2 * hbytes > c32_bytes) {
        std::fprintf(stderr, "prefill_super: c32 region too small for aliased super buffers\n");
        return false;
    }
    // Router logits are consumed by top-k before sup_zroute/sup_znorm are written at combine/rmsnorm.
    // The two latent buffers together hold T*(2*LAT)*2 = T*LAT*4 bytes, >= T*NEXP*4 while LAT >= NEXP/2.
    float* sup_router = reinterpret_cast<float*>(sup_zroute);
    if ((size_t)LAT * 4 < (size_t)NEXP * 4) {
        std::fprintf(stderr, "prefill_super: latent buffers too small to alias router (%d vs %d)\n", LAT, NEXP);
        return false;
    }
    size_t woff = c32_bytes + a256(Tsup * 12288 * 2);
    uint8_t* wp = d_sup_work + woff;
    auto take = [&](size_t bytes) -> uint8_t* { uint8_t* r = wp; wp += a256(bytes); return r; };
    bf16* sup_ffn_in = reinterpret_cast<bf16*>(take(Tsup * H * 2));
    bf16* sup_shared_out = reinterpret_cast<bf16*>(take(Tsup * H * 2));
    bf16* sup_inter = reinterpret_cast<bf16*>(take(Tsup * std::max<size_t>(IDIM, 12288) * 2));
    // Padding keeps [shared_out, end) >= Tsup*18528*2 for the fused GDP input projection.
    const size_t gdp_span = a256(Tsup * 18528 * 2);
    if (gdp_span > wp - reinterpret_cast<uint8_t*>(sup_shared_out) + 256)
        (void)take(gdp_span - (wp - reinterpret_cast<uint8_t*>(sup_shared_out)));
    bf16* sup_ffn_out = sup_shared_out;  // dense FFN and MoE shared-out never coexist

    // Step 1: inter-layer double-buffered staging runner across ALL MoE layers
    static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;
    const int n_stg = (int)pp_stg_groups.size();
    const bool peer_stage = pp_peer_stage && peer != nullptr && n_stg > 0;
    if (pp_supxy_skip && !peer_stage) {
        std::fprintf(stderr, "prefill_super: NCX_PP_SKIP_SUPXY requires active peer staging (peer stage fell back)\n");
        return false;
    }
    struct PackJob { int gi; std::vector<const uint8_t*> srcs; std::vector<uint32_t> szs; };
    std::mutex pack_mu;
    std::condition_variable pack_cv;
    std::deque<PackJob> pack_q;
    bool pack_stop = false;
    const bool peer_pack = std::getenv("NCX_PEER_PACK") && std::atoi(std::getenv("NCX_PEER_PACK")) != 0;
    std::thread pack_th;
    auto pack_one = [&](const PackJob& job) {
        const int cnt = (int)job.srcs.size();
        std::vector<size_t> offs((size_t)cnt);
        size_t need = 0;
        for (int j = 0; j < cnt; ++j) {
            offs[(size_t)j] = need;
            need += ((size_t)job.szs[(size_t)j] + 255) & ~(size_t)255;
        }
        const int hb = job.gi & 3;
        const double tps = now_s();
        if (pp_pack_used[hb]) peer->stage_pack_sync(hb);
        const double tp0 = now_s();
        uint8_t* hbptr = pp_pack_h[hb];
        static const int pack_nthr = std::max(1, std::min(16, std::getenv("NCX_PACK_THREADS") ? std::atoi(std::getenv("NCX_PACK_THREADS")) : 8));
        const int nthr = std::min(pack_nthr, cnt);
        if (nthr <= 1) {
            for (int j = 0; j < cnt; ++j)
                std::memcpy(hbptr + offs[(size_t)j], job.srcs[(size_t)j], job.szs[(size_t)j]);
        } else {
            std::vector<std::thread> th;
            th.reserve((size_t)nthr);
            for (int t = 0; t < nthr; ++t)
                th.emplace_back([&, t]() {
                    for (int j = t; j < cnt; j += nthr)
                        std::memcpy(hbptr + offs[(size_t)j], job.srcs[(size_t)j], job.szs[(size_t)j]);
                });
            for (auto& x : th) x.join();
        }
        const double tp1 = now_s();
        pp_pack_cpu_s += tp1 - tp0;
        pp_pack_used[hb] = true;
        ++pp_pack_ok_calls;
        pp_pack_bytes_sent += need;
        peer->prefill_stage_copy_packed(job.gi, (const void*)hbptr, (uint32_t)need, hb);
        static const bool pack_log = std::getenv("NCX_PACK_LOG") && std::atoi(std::getenv("NCX_PACK_LOG")) != 0;
        if (pack_log) {
            static double pack_t0 = 0.0;
            if (pack_t0 == 0.0) pack_t0 = tps;
            std::fprintf(stderr, "[pack-log] gi=%d hb=%d need=%.1fMiB sync_wait=%.1fms cpu=%.1fms enqueue_done=%.1fms\n",
                         job.gi, hb, need / 1048576.0, 1e3 * (tp0 - tps), 1e3 * (tp1 - tp0), 1e3 * (now_s() - pack_t0));
        }
    };
    auto stop_packer = [&]() {
        if (pack_th.joinable()) {
            { std::lock_guard<std::mutex> lk(pack_mu); pack_stop = true; }
            pack_cv.notify_all();
            pack_th.join();
        }
    };
    if (peer_stage && peer_pack && pp_pack_h[0] && pp_pack_h[1]) {
        pack_th = std::thread([&]() {
            for (;;) {
                PackJob job;
                {
                    std::unique_lock<std::mutex> lk(pack_mu);
                    pack_cv.wait(lk, [&]() { return pack_stop || !pack_q.empty(); });
                    if (pack_q.empty()) {
                        if (pack_stop) return;
                        continue;
                    }
                    job = std::move(pack_q.front());
                    pack_q.pop_front();
                }
                pack_one(job);
            }
        });
    }
    int next_stg = 0;
    auto issue_stg = [&]() {
        if (next_stg >= n_stg) return;
        const int gi = next_stg++;
        const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
        const int h = grp.half;
        if (gi >= 2 || pp_super_had_prev) CK(cudaStreamWaitEvent(stc, ev_comp[h], 0));
        if (!nocopy) {
            if (!fetch_experts_batch_packed(grp.gs.data(), grp.slots.data(), (int)grp.gs.size(), h, stc))
                fetch_experts_batch(grp.gs.data(), grp.slots.data(), (int)grp.gs.size(), stc);
        }
        for (int s : grp.slots) if (s + 1 > pp_stg_used_hi) pp_stg_used_hi = s + 1;
        tier.misses += grp.gs.size();
        tier.scratch_fetch += grp.gs.size();
        CK(cudaEventRecord(ev_cp[h], stc));
    };
    auto issue_pstg = [&]() {
        if (!peer_stage || next_stg >= n_stg) return;
        const int gi = next_stg++;
        if (gi < (int)pp_g0_stage.size() && pp_g0_stage[gi]) { peer->prefill_stage_skip(gi); return; }
        if (nocopy) { peer->prefill_stage_skip(gi); return; }  // timing probe: skip peer H2D, keep pipeline events
        const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
        const int cnt = (int)grp.gs.size();
        std::vector<const uint8_t*> srcs((size_t)cnt);
        std::vector<uint32_t> szs((size_t)cnt);
        for (int j = 0; j < cnt; ++j) {
            const int g = grp.gs[(size_t)j];
            const ncx::Expert& x = pack.experts[(size_t)g];
            const int64_t po = tier.pin_off[(size_t)g];
            if (po < 0) { CK(cudaErrorInvalidValue); }
            srcs[(size_t)j] = tier.h_pin + po;
            szs[(size_t)j] = x.bytes;
            tier.fetch_bytes += x.bytes;
        }
        tier.misses += grp.gs.size();
        tier.scratch_fetch += grp.gs.size();
        if (peer_pack && pack_th.joinable() && pp_pack_h[0] && pp_pack_h[1] && cnt > 0) {
            size_t need = 0;
            for (int j = 0; j < cnt; ++j)
                need += ((size_t)szs[(size_t)j] + 255) & ~(size_t)255;
            const int hb = gi & 3;
            if (need <= pp_pack_bytes[hb] && need <= 0xffffffffu) {
                PackJob job;
                job.gi = gi;
                job.srcs = std::move(srcs);
                job.szs = std::move(szs);
                { std::lock_guard<std::mutex> lk(pack_mu); pack_q.push_back(std::move(job)); }
                pack_cv.notify_one();
                return;
            }
        }
        peer->prefill_stage_copy(gi, cnt, srcs.data(), szs.data());
    };
    int stg_computed = -1;
    auto pump_pstg = [&]() {
        if (!peer_stage) return;
        while (next_stg < n_stg) {
            const int dep = peer->prefill_stage_dep(next_stg);
            if (dep >= 0 && dep > stg_computed) break;
            issue_pstg();
        }
    };
    auto issue_g0ring = [&](int gi) {
        const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
        const int slot = pp_g0ring_slot[(size_t)gi];
        if (slot < 0) return;
        CK(cudaSetDevice(0));
        const int prev = pp_g0ring_prev[(size_t)gi];
        if (prev >= 0) CK(cudaStreamWaitEvent(pp_g0ring_st, pp_g0ring_ev_use[(size_t)prev], 0));
        uint8_t* dst = pp_g0ring_d + (size_t)slot * pp_g0ring_buf;
        const int cnt = (int)grp.gs.size();
        size_t off = 0;
        for (int j = 0; j < cnt;) {
            const int g = grp.gs[(size_t)j];
            const int64_t po = tier.pin_off[(size_t)g];
            if (po < 0) CK(cudaErrorInvalidValue);
            const uint8_t* src0 = tier.h_pin + po;
            const size_t ab0 = ((size_t)pack.experts[(size_t)g].bytes + 255) & ~(size_t)255;
            if (off + ab0 > pp_g0ring_buf) CK(cudaErrorInvalidValue);
            size_t span = ab0;
            int j1 = j + 1;
            while (j1 < cnt) {
                const int g1 = grp.gs[(size_t)j1];
                const int64_t po1 = tier.pin_off[(size_t)g1];
                const size_t ab = ((size_t)pack.experts[(size_t)g1].bytes + 255) & ~(size_t)255;
                if (po1 < 0 || tier.h_pin + po1 != src0 + span || off + span + ab > pp_g0ring_buf) break;
                span += ab;
                ++j1;
            }
            CK(cudaMemcpyAsync(dst + off, src0, span, cudaMemcpyHostToDevice, pp_g0ring_st));
            off += span;
            j = j1;
        }
        CK(cudaEventRecord(pp_g0ring_ev_copy[(size_t)slot], pp_g0ring_st));
    };
    auto pump_g0ring = [&](int done_moe) {
        if (!pp_g0ring_on) return;
        CK(cudaSetDevice(0));
        while (pp_g0ring_next < (int)pp_stg_groups.size()) {
            const int gi = pp_g0ring_next;
            if (pp_g0ring_slot[(size_t)gi] < 0) {
                ++pp_g0ring_next;
                continue;
            }
            const int prev = pp_g0ring_prev[(size_t)gi];
            if (prev >= 0 && prev > done_moe) break;
            issue_g0ring(gi);
            ++pp_g0ring_next;
        }
    };
    if (pp_g0ring_on && pp_g0ring_next > 0) {
        CK(cudaSetDevice(0));
        CK(cudaStreamSynchronize(st));
        CK(cudaStreamSynchronize(pp_g0ring_st));
    }
    if (pp_g0ring_on) pp_g0ring_next = 0;
    pump_g0ring(-1);
#if !defined(STRATA_USE_HIP)
    if (peer_stage) pump_pstg();
    else { issue_stg(); issue_stg(); }
#endif
    if (layer_cb && !ev_super_ly[0]) {
        CK(cudaEventCreateWithFlags(&ev_super_ly[0], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_super_ly[1], cudaEventDisableTiming));
    }
    float* const saved_streams = d_streams;
    const int saved_pslot = prefill_slot;
    d_sup_mcap = pp_super_T;  // arm trunk_f16 overrides
    const int nl = (int)L.size();
    int gdp_idx = 0;
    auto capture_gdp_ckpt = [&](const Layer& l, int c) {
        if (!ckpt_blobs || l.mixer != 1) return;
        const int ci = ckpt_slot[(size_t)c];
        if (ci < 0) return;
        uint8_t* b = (*ckpt_blobs)[(size_t)ci].data() + (size_t)gdp_idx * gdp_lb;
        CK(cudaMemcpyAsync(b, l.gdp.q_conv, (size_t)DQ * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)DQ * 6, l.gdp.k_conv, (size_t)DK * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK) * 6, l.gdp.v_conv, (size_t)DV * 6, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b + (size_t)(DQ + DK + DV) * 6, l.gdp.ssm, (size_t)GDP_HEADS * GDP_V * GDP_QK * 4, cudaMemcpyDeviceToHost, st));
    };
    auto finish_layer_event = [&](int li) { if (layer_cb) CK(cudaEventRecord(ev_super_ly[li & 1], st)); };
    static const bool layer_dbg = std::getenv("NCX_LAYER_DBG") != nullptr;
    auto dbg_layer = [&](int li, const Layer& l) {
        if (!layer_dbg || S < 2) return;
        CK(cudaStreamSynchronize(st));
        const size_t row = (size_t)R * H;
        const size_t b0 = (size_t)(chunks[0].off + chunks[0].len - 1) * row;
        const size_t b1 = (size_t)(chunks[1].off + chunks[1].len - 1) * row;
        std::vector<float> a(row), b(row);
        CK(cudaMemcpyAsync(a.data(), d_lm_streams + b0, row * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b.data(), d_lm_streams + b1, row * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        double md = 0, ma = 0, mb = 0;
        for (size_t i = 0; i < row; ++i) { md = std::max(md, (double)std::fabs(a[i] - b[i])); ma += std::fabs((double)a[i]); mb += std::fabs((double)b[i]); }
        std::fprintf(stderr, "[layer-dbg] li=%d mixer=%d ffn=%d maxdiff=%.6g sum0=%.6g sum1=%.6g\n", li, l.mixer, l.ffn, md, ma, mb);
    };
    const size_t sup_tail_bytes = (size_t)(wp - reinterpret_cast<uint8_t*>(sup_shared_out));
    static const bool own_sep_env = std::getenv("NCX_PP_OWN_SEP") && std::atoi(std::getenv("NCX_PP_OWN_SEP")) != 0;
    const bool own_sep = own_sep_env && peer_stage && d_sup_own_h != nullptr;
    static cudaStream_t st_own = nullptr;
    static cudaEvent_t ev_lat_own = nullptr;
    if (own_sep) {
        if (!st_own) CK(cudaStreamCreateWithFlags(&st_own, cudaStreamNonBlocking));
        if (!ev_lat_own) CK(cudaEventCreateWithFlags(&ev_lat_own, cudaEventDisableTiming));
    }
    ncx::ExpertScratch sup_xs;
    auto prep_sup_xs = [&]() {
        sup_xs = xs;
        sup_xs.h = reinterpret_cast<float*>(own_sep ? d_sup_own_h : d_sup_work);
        sup_xs.hh = reinterpret_cast<__half*>(sup_xs.h);
        sup_xs.ah = sup_xs.hh;  // in-place activation transform: no second half buffer needed
        sup_xs.zhl = sup_zhl;
        sup_xs.zhraw = sup_zraw;
        sup_xs.a = nullptr;
        static const bool peer_direct_y1 = std::getenv("NCX_PEER_DIRECT_Y1") && std::atoi(std::getenv("NCX_PEER_DIRECT_Y1")) != 0;
        sup_xs.y = peer_stage ? (peer_direct_y1 ? peer->prefill_y1() : peer->gpu0_y()) : d_sup_xy;
        sup_xs.z = d_lm_latent;
    };
    bool own_launched = false;
    auto launch_gpu0_own = [&](Layer& l, cudaStream_t os) {
        const ncx::ExpDesc* d_tab_res = d_pp_res_tab + (size_t)l.moe_slot * NEXP;
        const uint32_t rmask = (pp_g0ring_on && (size_t)l.moe_slot < pp_layer_g0ring_mask.size()) ? pp_layer_g0ring_mask[(size_t)l.moe_slot] : 0u;
        ncx::launch_expert_prep(d_lm_latent, M_tot, sup_xs, os);
        ncx::set_expert_rows(M_tot);
        for (int rs = 0; rs < (int)pp_g0ring_ev_copy.size(); ++rs)
            if (rmask & (1u << rs)) CK(cudaStreamWaitEvent(os, pp_g0ring_ev_copy[(size_t)rs], 0));
        ncx::launch_expert_pairs(d_tab_res, d_lm_ids, nullptr, M_tot * TOPK, TOPK, CLAMP, d_e8p, sup_xs, os);
        if (peer_stage) {
            static const bool peer_partial = std::getenv("NCX_PEER_PARTIAL") && std::atoi(std::getenv("NCX_PEER_PARTIAL")) != 0;
            if (peer_partial) peer->prefill_partial_gpu0(M_tot, d_lm_ids, d_lm_wts, sup_xs.y, os);
            peer->prefill_stage_gpu0_ready(os);
            peer->prefill_stage_y0copy(M_tot, sup_xs.y);
        }
        if (pp_g0ring_on && (size_t)l.moe_slot < pp_g0ring_ev_use.size()) {
            CK(cudaEventRecord(pp_g0ring_ev_use[(size_t)l.moe_slot], os));
            pump_g0ring(l.moe_slot);
        }
        own_launched = true;
    };
    auto run_mixer_block = [&](Layer& l, int li) {
        const size_t gdp_need = (size_t)M_tot * 18528 * 2;
        const bool gb_fit = (l.mixer == 1) && gdp_need <= sup_tail_bytes && (size_t)M_tot <= Tsup;
        bf16* sup_gdp_fused = sup_shared_out;
        bool gb = gb_fit;
        bool gdp_piped = false;
        static const bool gdp_pipe_env = std::getenv("NCX_GDP_PIPE") && std::atoi(std::getenv("NCX_GDP_PIPE")) != 0;
        static const bool sup_dbg = std::getenv("NCX_SUP_DEBUG") != nullptr;
        if (sup_dbg && li == 0) {
            std::fprintf(stderr, "[sup-gdp-dbg] M=%d Tsup=%zu tail=%zu need=%zu fit=%d split=%d f16tc=%d wscr=%p a16=%p c32=%p ce=%zu mcap=%d wsel=%zu\n",
                         M_tot, Tsup, sup_tail_bytes, gdp_need, (int)gb_fit, (int)l.gdp.split_in, (int)f16tc,
                         (void*)d_wscratch, (void*)d_sup_a16, (void*)d_sup_c32, d_sup_c32_elems, d_sup_mcap, wscratch_elems);
            {
                const QLin& wi = l.gdp.w_in;
                std::fprintf(stderr, "[sup-gdp-dbg] w_in N=%d K=%d bf=%d iq=%d qsub=%d q=%d code=%d fwht=%d N*K=%zu\n",
                             wi.N, wi.K, wi.bf ? 1 : 0, (int)wi.is_iq(), (int)wi.is_qsub(), wi.q ? 1 : 0, wi.code, (int)wi.fwht, (size_t)wi.N * wi.K);
            }
            for (int pi = 0; pi < 6; ++pi) {
                const QLin& w = l.gdp.w_in_parts[pi];
                std::fprintf(stderr, "[sup-gdp-dbg] part%d N=%d K=%d bf=%d iq=%d qsub=%d N*K=%zu\n",
                             pi, w.N, w.K, w.bf ? 1 : 0, (int)w.is_iq(), (int)w.is_qsub(), (size_t)w.N * w.K);
            }
        }
        auto dbg_bf16 = [&](const char* nm, const bf16* base, int stride) {
            if (!layer_dbg || li != 0 || S < 2) return;
            CK(cudaStreamSynchronize(st));
            const int r0 = chunks[0].off + chunks[0].len - 1, r1 = chunks[1].off + chunks[1].len - 1;
            std::vector<bf16> a(stride), b(stride);
            CK(cudaMemcpyAsync(a.data(), base + (size_t)r0 * stride, (size_t)stride * 2, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(b.data(), base + (size_t)r1 * stride, (size_t)stride * 2, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            double md = 0, sa = 0, sb = 0;
            for (int i = 0; i < stride; ++i) {
                const float fa = __bfloat162float(a[i]), fb = __bfloat162float(b[i]);
                md = std::max(md, (double)std::fabs(fa - fb)); sa += std::fabs((double)fa); sb += std::fabs((double)fb);
            }
            std::fprintf(stderr, "[mix-dbg] li=0 %s maxdiff=%.6g sum0=%.6g sum1=%.6g\n", nm, md, sa, sb);
        };
        if (gb) {
            d_streams = d_lm_streams;
            nc_wide_read_rmsnorm(d_lm_streams, l.a_read, l.attn_norm, sup_routed, M_tot, H, R, EPS, st, pack.is_gguf, nullptr);
            pmark("g_bnorm");
            dbg_bf16("normed", sup_routed, H);
            if (l.gdp.split_in) {
                if (gdp_pipe_env && S >= 2 && S <= 16) {
                    int poff[16], plen[16];
                    for (int c = 0; c < S; ++c) { poff[c] = chunks[(size_t)c].off; plen[c] = chunks[(size_t)c].len; }
                    gb = gdp_in_pipe(l.gdp, M_tot, S, poff, plen, sup_routed, sup_gdp_fused, sup_ffn_in, 18528);
                    gdp_piped = gb;
                } else {
                    gb = gdp_in_batched(l.gdp, M_tot, sup_routed, sup_gdp_fused, sup_ffn_in, 18528);
                }
            } else if (gdp_pipe_env && S >= 2 && S <= 16) {
                int poff[16], plen[16];
                for (int c = 0; c < S; ++c) { poff[c] = chunks[(size_t)c].off; plen[c] = chunks[(size_t)c].len; }
                gb = gdp_fused_pipe(l.gdp.w_in, S, poff, plen, sup_routed, sup_gdp_fused, 18528);
                gdp_piped = gb;
                if (!gb) { qlin(l.gdp.w_in, sup_routed, M_tot, sup_gdp_fused); gb = true; }
            } else {
                qlin(l.gdp.w_in, sup_routed, M_tot, sup_gdp_fused);
                gb = true;
            }
            pmark("g_bin");
            dbg_bf16("fused", sup_gdp_fused, 18528);
            if (sup_dbg && li == 0) std::fprintf(stderr, "[sup-gdp-dbg] gdp_in_batched=%d\n", (int)gb);
        }
        if (gb) {
            const bf16* fused_base = sup_gdp_fused;
            bf16* onorm_base = sup_gdp_fused;
            for (int c = 0; c < S; ++c) {
                const auto& ch = chunks[(size_t)c];
                const int off = ch.off;
                const int Tc = ch.len;
                d_streams = d_lm_streams + (size_t)off * R * H;
                prefill_slot = ch.slot;
                if (gdp_piped && c < gdp_pipe_n) CK(cudaStreamWaitEvent(st, ev_gdp_pipe[(size_t)c], 0));
                run_gdp(l, Tc, true, fused_base + (size_t)off * 18528, onorm_base + (size_t)off * DG);
                capture_gdp_ckpt(l, c);
            }
            pmark("g_bscan");
            dbg_bf16("onorm", onorm_base, DG);
            d_streams = d_lm_streams;
            qlin(l.gdp.wo, onorm_base, M_tot, sup_ffn_in);
            dbg_bf16("wo", sup_ffn_in, H);
            nc_wide_write(d_lm_streams, sup_ffn_in, nullptr, l.a_write, l.a_ret, MAX_FORGET, M_tot, H, R, st, pack.is_gguf);
            pmark("g_bwo");
        } else {
            static const bool dsa_batch_env = std::getenv("NCX_DSA_BATCH") && std::atoi(std::getenv("NCX_DSA_BATCH")) != 0;
            bool dsa_gb = dsa_batch_env && l.mixer != 1 && (size_t)M_tot <= Tsup;
            if (dsa_gb) {
                for (int c = 0; c < S; ++c) {
                    const auto& ch = chunks[(size_t)c];
                    const int p0c = ch.own_pos ? ch.pos : pos + ch.off;
                    if (p0c + ch.len > DSA_TOPK) { dsa_gb = false; break; }
                }
            }
            const size_t qb = (size_t)M_tot * ATT_HEADS * ATT_HD * 2;
            const size_t kvb = (size_t)M_tot * ATT_HD * 2;
            const size_t ib = (size_t)M_tot * IDX_HD * 2;
            const size_t dsa_need = 2 * qb + 2 * kvb + 2 * ib;
            if (dsa_gb && dsa_need > sup_tail_bytes) dsa_gb = false;
            if (dsa_gb) {
                uint8_t* dp = reinterpret_cast<uint8_t*>(sup_shared_out);
                auto dtake = [&](size_t bytes) -> bf16* { bf16* r = reinterpret_cast<bf16*>(dp); dp += (bytes + 255) & ~(size_t)255; return r; };
                bf16* qbuf = dtake(qb);
                bf16* kbuf = dtake(kvb);
                bf16* vbuf = dtake(kvb);
                bf16* ikbuf = dtake(ib);
                bf16* iknbuf = dtake(ib);
                bf16* obuf = dtake(qb);
                d_streams = d_lm_streams;
                nc_wide_read_rmsnorm(d_lm_streams, l.a_read, l.attn_norm, sup_routed, M_tot, H, R, EPS, st, pack.is_gguf, nullptr);
                bf16_linear(sup_routed, l.dsa.wk, kbuf, M_tot, ATT_HD, H);
                bf16_linear(sup_routed, l.dsa.wv, vbuf, M_tot, ATT_HD, H);
                bf16_linear(sup_routed, l.dsa.idx_wk, ikbuf, M_tot, IDX_HD, H);
                nc_layernorm_bf16(ikbuf, l.dsa.kn_w, l.dsa.kn_b, iknbuf, M_tot, IDX_HD, DSA_EPS, st);
                qlin(l.dsa.wq, sup_routed, M_tot, qbuf);
                bf16* sq = d_dsa_q; bf16* sk = d_dsa_k; bf16* sv = d_dsa_v; bf16* so = d_dsa_o; bf16* sikn = d_idx_kn;
                for (int c = 0; c < S; ++c) {
                    const auto& ch = chunks[(size_t)c];
                    const int off = ch.off;
                    const int Tc = ch.len;
                    d_streams = d_lm_streams + (size_t)off * R * H;
                    prefill_slot = ch.slot;
                    d_dsa_q = qbuf + (size_t)off * ATT_HEADS * ATT_HD;
                    d_dsa_k = kbuf + (size_t)off * ATT_HD;
                    d_dsa_v = vbuf + (size_t)off * ATT_HD;
                    d_idx_kn = iknbuf + (size_t)off * IDX_HD;
                    d_dsa_o = obuf + (size_t)off * ATT_HEADS * ATT_HD;
                    attend(l.dsa, l.dsa.cache(prefill_slot), ch.own_pos ? ch.pos : pos + off, Tc, 0);
                }
                d_dsa_q = sq; d_dsa_k = sk; d_dsa_v = sv; d_dsa_o = so; d_idx_kn = sikn;
                d_streams = d_lm_streams;
                qlin(l.dsa.wo, obuf, M_tot, sup_ffn_in);
                nc_wide_write(d_lm_streams, sup_ffn_in, nullptr, l.a_write, l.a_ret, MAX_FORGET, M_tot, H, R, st, pack.is_gguf);
            } else {
            for (int c = 0; c < S; ++c) {
                const auto& ch = chunks[(size_t)c];
                const int off = ch.off;
                const int Tc = ch.len;
                d_streams = d_lm_streams + (size_t)off * R * H;
                prefill_slot = ch.slot;
                nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                if (l.mixer == 1) {
                    run_gdp(l, Tc, true);
                    capture_gdp_ckpt(l, c);
                } else {
                    run_dsa(l.dsa, ch.own_pos ? ch.pos : pos + off, Tc, true);
                }
                qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), Tc, false, l.a_write, l.a_ret, d_mixer, nullptr);
            }
            }
        }
        prefill_slot = saved_pslot;
        if (l.mixer == 1) ++gdp_idx;
    };

    for (int li = 0; li < nl; ++li) {
        if (layer_cb && li >= 2) {
            CK(cudaEventSynchronize(ev_super_ly[(li - 2) & 1]));
            if (!layer_cb(li - 1, nl)) {
                CK(cudaStreamSynchronize(st));
                CK(cudaStreamSynchronize(stc));
                d_streams = saved_streams;
                prefill_slot = saved_pslot;
                d_sup_mcap = 0;
                if (n_stg > 0) pp_super_had_prev = true;
                return false;
            }
        }
        Layer& l = L[(size_t)li];
        own_launched = false;
        if (l.ffn != 2) {
            if (l.mixer) run_mixer_block(l, li);
            if (l.ffn == 1) {
                d_streams = d_lm_streams;
                nc_wide_read_rmsnorm(d_lm_streams, l.f_read, l.ffn_norm, sup_ffn_in, M_tot, H, R, EPS, st, pack.is_gguf, nullptr);
                qlin(l.d_w1, sup_ffn_in, M_tot, sup_inter);
                nc_clamped_relu2_inplace(sup_inter, (int64_t)M_tot * 12288, CLAMP, st);
                qlin_write(l.d_w2, sup_inter, M_tot, false, l.f_write, l.f_ret, sup_ffn_out, nullptr);
            }
            dbg_layer(li, l);
            finish_layer_event(li);
            continue;
        }

        // MoE layer B1: batched router + down + peer dispatch across all S chunks.
        d_streams = d_lm_streams;
        nc_wide_read_rmsnorm(d_lm_streams, l.sc_read, l.sc_norm, sup_shortcut, M_tot, H, R, EPS, st, pack.is_gguf, nullptr);
        bf16_linear(sup_shortcut, l.gate, sup_router, M_tot, NEXP, H);
        nc_moe_router_topk(sup_router, l.router_bias, d_lm_ids, d_lm_wts, M_tot, NEXP, TOPK, ROUTED_SCALE, true, st);
        bf16_linear(sup_shortcut, l.down, d_lm_latent, M_tot, LAT, H);
        if (sup_zhl && sup_zraw) {
            ncx::launch_prep_latent_h(d_lm_latent, M_tot, const_cast<__half*>(sup_zraw), false, st);
            ncx::launch_prep_latent_h(d_lm_latent, M_tot, reinterpret_cast<__half*>(d_lm_latent), true, st);
        }
        static const bool mix_first = std::getenv("NCX_MIX_FIRST") && std::atoi(std::getenv("NCX_MIX_FIRST")) != 0;
        if (peer) {
            if (peer_stage) {
                peer->dispatch_prepare(M_tot, d_lm_ids, d_lm_latent, CLAMP, st, sup_zhl, sup_zraw);
                if (mix_first && l.mixer) run_mixer_block(l, li);
                const int l_g0 = pp_layer_g0[(size_t)l.moe_slot];
                const int l_gn = pp_layer_gn[(size_t)l.moe_slot];
                static const bool own_first = std::getenv("NCX_PEER_OWN_FIRST") && std::atoi(std::getenv("NCX_PEER_OWN_FIRST")) != 0;
                if (own_first) peer->dispatch_launch_peer(l.moe_slot, M_tot, CLAMP);
                static const int layer_fuse_mode = std::getenv("NCX_PEER_LAYER_FUSE") ? std::atoi(std::getenv("NCX_PEER_LAYER_FUSE")) : 0;
                const bool layer_fuse_env = layer_fuse_mode != 0;
                bool combined_peer_done = false;
                if (layer_fuse_env && l_gn > 0) {
                    pump_pstg();
                    stg_computed = l_g0 + l_gn - 1;
                    pump_pstg();
                    peer->prefill_stage_compute_layer(l.moe_slot, l_g0, l_gn, M_tot, CLAMP);
                    if (layer_fuse_mode == 3) combined_peer_done = true;
                    pump_pstg();
                } else for (int sgi = l_g0; sgi < l_g0 + l_gn; ++sgi) {
                    pump_pstg();
                    peer->prefill_stage_compute(sgi, M_tot, CLAMP);
                    stg_computed = sgi;
                    pump_pstg();
                }
                if (!own_first && !combined_peer_done) peer->dispatch_launch_peer(l.moe_slot, M_tot, CLAMP);
            } else {
                peer->dispatch(l.moe_slot, M_tot, d_lm_ids, d_lm_latent, CLAMP, st, sup_zhl, sup_zraw);
            }
        }
        pmark("sup_b1");
        if (own_sep) CK(cudaEventRecord(ev_lat_own, st));
        if (!mix_first && l.mixer) run_mixer_block(l, li);
        pmark("super_mix");
        if (own_sep) {
            CK(cudaStreamWaitEvent(st_own, ev_lat_own, 0));
            prep_sup_xs();
            launch_gpu0_own(l, st_own);
        }

        // MoE layer B2: all pairs of all S chunks in one call per table group; oldtc transforms h in place.
        if (!own_sep || !own_launched) {
            prep_sup_xs();
#if defined(STRATA_USE_HIP)
            if (pack.is_gguf) {
                const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
            }
#endif
            launch_gpu0_own(l, st);
        }
        const ncx::ExpDesc* d_tab_res = d_pp_res_tab + (size_t)l.moe_slot * NEXP;
        if (!peer) ncx::launch_expert_combine_accum_f64(d_tab_res, d_lm_ids, sup_xs.y, d_lm_wts, M_tot, TOPK, d_lm_zacc, true, st);
        pmark("super_res");
#if defined(STRATA_USE_HIP)
        if (next_stg == 0) { issue_stg(); issue_stg(); }
#endif
        const int g0 = pp_layer_g0[(size_t)l.moe_slot];
        const int gn = pp_layer_gn[(size_t)l.moe_slot];
        size_t off_cnt = 0;
        for (int gi = g0; gi < g0 + gn; ++gi) {
            off_cnt += pp_stg_groups[(size_t)gi].gs.size();
            if (peer_stage) {
                (void)0;
            } else {
                while (next_stg <= gi) issue_stg();
                const int h = pp_stg_groups[(size_t)gi].half;
                CK(cudaStreamWaitEvent(st, ev_cp[h], 0));
                const ncx::ExpDesc* d_tab_g = d_pp_stg_tabs + (size_t)gi * NEXP;
                ncx::launch_expert_pairs(d_tab_g, d_lm_ids, nullptr, M_tot * TOPK, TOPK, CLAMP, d_e8p, sup_xs, st);
                if (!peer) ncx::launch_expert_combine_accum_f64(d_tab_g, d_lm_ids, sup_xs.y, d_lm_wts, M_tot, TOPK, d_lm_zacc, false, st);
                CK(cudaEventRecord(ev_comp[h], st));
                issue_stg();
            }
        }
        if ((size_t)NEXP > off_cnt) tier.hits += (size_t)NEXP - off_cnt;
        pmark("super_stg");
        // Shared FFN branch depends only on the residual stream, not on the routed-expert
        // combine. Run it on GPU0 after enqueueing the resident experts and before waiting for
        // GPU1, filling the peer-stage stall with useful compute.
        d_streams = d_lm_streams;
        nc_wide_read_rmsnorm(d_lm_streams, l.f_read, l.ffn_norm, sup_ffn_in, M_tot, H, R, EPS, st, pack.is_gguf, nullptr);
        pmark("so_ffn");
        qlin(l.sh_w1, sup_ffn_in, M_tot, sup_inter);
        pmark("so_w1");
        qlin_act(l.sh_w2, sup_inter, M_tot, sup_shared_out);
        pmark("so_w2");
        if (peer) {
            if (peer_stage) peer->finish_staged(l.moe_slot, M_tot, d_lm_ids, d_lm_wts, sup_xs, sup_zroute, st);
            else peer->finish(l.moe_slot, M_tot, d_lm_ids, d_lm_wts, sup_xs, sup_zroute, st);
        } else {
            ncx::launch_f64_to_bf16(d_lm_zacc, sup_zroute, (size_t)M_tot * LAT, st);
        }
        pmark("so_finish");

        // MoE layer B3: routed latent norm / up, then combine with the shared residual.
        d_streams = d_lm_streams;
        nc_rmsnorm_bf16(sup_zroute, l.latent_norm, sup_znorm, M_tot, LAT, EPS, st);
        pmark("so_lnorm");
        bf16_linear(sup_znorm, l.up, sup_routed, M_tot, H, LAT);
        pmark("so_up");
        nc_wide_write(d_lm_streams, sup_routed, sup_shared_out, l.f_write, l.f_ret, MAX_FORGET, M_tot, H, R, st, pack.is_gguf);
        pmark("so_write");
        dbg_layer(li, l);
        finish_layer_event(li);
    }

    stop_packer();
    d_streams = saved_streams;
    prefill_slot = saved_pslot;
    if (any_want_logits) {
        int nw = 0;
        for (int c = 0; c < S; ++c) {
            const auto& ch = chunks[(size_t)c];
            if (!ch.want_logits) continue;
            if (nw >= logit_rows) { std::fprintf(stderr, "prefill_super: too many logit rows (%d > %d)\n", nw + 1, logit_rows); d_sup_mcap = 0; return false; }
            nc_wide_read_rmsnorm(d_lm_streams + (size_t)ch.off * R * H, readout, final_norm, d_final_h, ch.len, H, R, EPS, st, pack.is_gguf, nullptr);
            CK(cudaMemcpyAsync(sup_last + (size_t)nw * H, d_final_h + (size_t)(ch.len - 1) * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, st));
            ++nw;
        }
        if (nw > 0) qlin_f32(lm_head, sup_last, nw, d_logits);
    }
    if (want_last_logits) {
        const SuperChunk& last_c = chunks.back();
        nc_wide_read_rmsnorm(d_lm_streams + (size_t)last_c.off * R * H, readout, final_norm, d_final_h, last_c.len, H, R, EPS, st, pack.is_gguf, nullptr);
        logits(last_c.len - 1, 1);
    }
    d_sup_mcap = 0;
    if (!any_own) pos += M_tot;
    if (n_stg > 0) pp_super_had_prev = true;
    if (prof) {
        pflush();
        double totms = 0;
        for (auto& a : pacc) totms += a.second;
        std::fprintf(stderr, "[prof-super] M=%d S=%d totalGPU=%.1f ms\n", M_tot, S, totms);
        for (auto& a : pacc)
            std::fprintf(stderr, "[prof-super] %-14s %8.1f ms (%4.1f%%)\n", a.first.c_str(), a.second, 100.0 * a.second / std::max(1.e-9, totms));
        pacc.clear();
    }
    CK(cudaGetLastError());
    return true;
}

void Engine::prefill_super(const int* ids, int M_tot, bool want_last_logits) {
    const int C = pp_T;
    std::vector<SuperChunk> chunks;
    for (int off = 0; off < M_tot; off += C) {
        chunks.push_back(SuperChunk{off, std::min(C, M_tot - off), false});
    }
    (void)prefill_super_chunks(ids, chunks, want_last_logits, nullptr, nullptr);
}

void Engine::prefill_prompt(const int* ids, int n_tokens, int tmax, bool want_last_logits) {
    tmax = ncx::clamp_prefill_tmax(tmax, Tmax);
    const int ppc = pp_begin(n_tokens, tmax, /*allow_super=*/true);
    if (pp_on && pp_lm_on) {
        const int step_cap = std::max(pp_T, pp_super_T);
        for (int o = 0; o < n_tokens; o += step_cap) {
            const int step = std::min(step_cap, n_tokens - o);
            prefill_super(ids + o, step, want_last_logits && (o + step == n_tokens));
        }
        return;
    }
    for (int o = 0; o < n_tokens; o += ppc) {
        const int T = std::min(ppc, n_tokens - o);
        forward(ids + o, T);
        if (want_last_logits && o + T == n_tokens) logits(T - 1, 1);
    }
}

__global__ void k_expert_h2d(uint4* dst, const uint4* src, uint32_t n) {
    const uint32_t base = (uint32_t)blockIdx.x * 1024u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = base + (uint32_t)threadIdx.x + 256u * (uint32_t)i;
        if (idx < n) dst[idx] = src[idx];
    }
}

void Engine::expert_h2d(int slot, const uint8_t* src, uint32_t bytes, cudaStream_t cs) {
    uint8_t* dst = tier.d_pool + tier.slot_off[(size_t)slot];
    if (kcopy && (bytes & 15u) == 0u) {
        const uint8_t* hbase = nullptr;
        const uint8_t** dbase = nullptr;
        if (tier.h_pin && src >= tier.h_pin && src < tier.h_pin + tier.pin_bytes) {
            hbase = tier.h_pin;
            dbase = &d_pin_base;
        } else if (tier.h_stage && src >= tier.h_stage && src < tier.h_stage + Tier::NSTAGE * tier.slot_bytes) {
            hbase = tier.h_stage;
            dbase = &d_stage_base;
        }
        if (hbase) {
            if (!*dbase) {
                void* p = nullptr;
                if (cudaHostGetDevicePointer(&p, (void*)hbase, 0) == cudaSuccess) *dbase = (const uint8_t*)p;
                else (void)cudaGetLastError();
            }
            if (*dbase) {
                const uint32_t n = bytes >> 4;
                const uint32_t blocks = (n + 1023u) / 1024u;
                k_expert_h2d<<<blocks, 256, 0, cs>>>((uint4*)dst, (const uint4*)(*dbase + (size_t)(src - hbase)), n);
                CK(cudaGetLastError());
                return;
            }
        }
    }
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, cs));
}

void Engine::fetch_expert(int g, int slot, cudaStream_t cs) {
    if (!cs) cs = st;
    pp_note_stg_slot(slot);
    const ncx::Expert& x = pack.experts[(size_t)g];
    const TierHome home = source_home(g);
    if (home == HOME_PINNED) {
        // Pinned homes keep the original direct asynchronous H2D path.
        const uint8_t* src = tier.h_pin + tier.pin_off[(size_t)g];
        expert_h2d(slot, src, x.bytes, cs);
        tier.fetch_bytes += x.bytes;
        return;
    }
    // PAGEABLE and PACK both use pinned staging. A pageable source is copied by the CPU first; only the pinned ring slot goes to CUDA.
    if (home == HOME_PACK) ++tier.ssd_reads;
    if (!ensure_stage()) {
        if (home == HOME_PACK && pack.is_gguf) {
            std::vector<uint8_t> tmp(x.bytes);
            if (!pack.pread_expert(x, tmp.data())) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
            CK(cudaMemcpy(tier.d_pool + tier.slot_off[(size_t)slot], tmp.data(), x.bytes, cudaMemcpyHostToDevice));
        } else {
            // cudaMemcpy accepts ordinary pageable and mapped PACK sources and performs its own driver staging.
            const uint8_t* src = home == HOME_PAGEABLE ? tier.h_pageable.data() + tier.pageable_off[(size_t)g]
                                                       : pack.map + x.off;
            CK(cudaMemcpy(tier.d_pool + tier.slot_off[(size_t)slot], src, x.bytes, cudaMemcpyHostToDevice));
        }
        tier.fetch_bytes += x.bytes;
        return;
    }
    const int si = tier.stage_cur;
    tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
    if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));  // the previous H2D must finish before this pinned slot is overwritten
    uint8_t* hb = tier.h_stage + (size_t)si * tier.slot_bytes;
    if (home == HOME_PAGEABLE) std::memcpy(hb, tier.h_pageable.data() + tier.pageable_off[(size_t)g], x.bytes);
    else if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
    expert_h2d(slot, hb, x.bytes, cs);
    CK(cudaEventRecord(tier.stage_ev[si], cs));
    tier.stage_used[si] = true;
    tier.fetch_bytes += x.bytes;
}

// Prefill copy group with host-side readahead: direct pinned copies stay direct, while pageable/PACK sources fill pinned
// staging slots in parallel ahead of their in-order H2D enqueue on stc.
void Engine::fetch_prefill_readahead(const int* experts, int count, int base_g, int slot0) {
    PPReadPool::Job jobs[Tier::NSTAGE];
    int head = 0, tail = 0, outstanding = 0;
    bool read_ok = true;
    auto finish = [&](bool enqueue) {
        PPReadPool::Job& j = jobs[head];
        const bool ok = pp_read_pool->wait(&j);
        head = (head + 1) % Tier::NSTAGE;
        --outstanding;
        if (!ok) return false;
        if (!enqueue) return true;
        CK(cudaMemcpyAsync(tier.d_pool + tier.slot_off[(size_t)j.slot], j.dst, j.bytes, cudaMemcpyHostToDevice, stc));
        CK(cudaEventRecord(tier.stage_ev[j.stage], stc));
        tier.stage_used[j.stage] = true;
        tier.fetch_bytes += j.bytes;
        return true;
    };
    for (int i = 0; i < count && read_ok; ++i) {
        pp_note_stg_slot(slot0 + i);
        const int g = base_g + experts[i];
        const ncx::Expert& x = pack.experts[(size_t)g];
        const TierHome home = source_home(g);
        if (home == HOME_PINNED) { fetch_expert(g, slot0 + i, stc); continue; }
        if (outstanding == Tier::NSTAGE && !finish(true)) { read_ok = false; break; }
        if (!ensure_stage()) { fetch_expert(g, slot0 + i, stc); continue; }
        const int si = tier.stage_cur;
        tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
        if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));
        PPReadPool::Job& j = jobs[tail];
        tail = (tail + 1) % Tier::NSTAGE;
        j = PPReadPool::Job{};
        j.home = home;
        j.slot = slot0 + i;
        j.stage = si;
        j.dst = tier.h_stage + (size_t)si * tier.slot_bytes;
        j.bytes = x.bytes;
        if (home == HOME_PACK) { j.pack = &pack; j.exp = &x; j.off = x.off; ++tier.ssd_reads; }
        else j.src = tier.h_pageable.data() + tier.pageable_off[(size_t)g];
        if (!pp_read_pool) pp_read_pool.reset(new PPReadPool);
        pp_read_pool->submit(&j);
        ++outstanding;
    }
    while (outstanding) if (!finish(read_ok)) read_ok = false;
    if (!read_ok) {
        pp_read_pool.reset();
        std::fprintf(stderr, "expert read failed\n");
        std::exit(8);
    }
}

// least recently used slot that is not protected, weighted by kLayerSlotWeights[28] (hot region only unless allow_scratch)
int Engine::pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need) {
    const int lo = hot_region ? 0 : tier.nhot;
    const int hi = hot_region ? tier.nhot_active : tier.nslots;
    static const bool fast_lru = !std::getenv("NCX_FAST_LRU") || std::atoi(std::getenv("NCX_FAST_LRU")) != 0;
    if (fast_lru && hot_region && vlru.ready && vlru.nhot_cap == tier.nhot_active) {
        // P22: O(1) bucketed LRU scan across <=28 layer bucket heads per matching size class (exact same victim as linear scan).
        auto scan_fast = [&](bool skip_homeless) -> int {
            int best = -1, best_any = -1;
            double ba = -1.0, ba_any = -1.0;
            for (size_t ci = 0; ci < vlru.caps.size(); ++ci) {
                const uint32_t cap = vlru.caps[ci];
                if (cap < need) continue;
                const bool exact = (cap == need);
                if (!exact && best >= 0) break;  // exact size class already found a victim
                // Check free bucket first (age = 1e30, always wins)
                for (int s = vlru.head[ci * VictimLru::STRIDE + VictimLru::FREE_BUCKET]; s >= 0; s = vlru.next[(size_t)s]) {
                    if (protect[(size_t)s]) continue;
                    if ((size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
                    if (exact) return s;
                    if (1e30 > ba_any) { ba_any = 1e30; best_any = s; }
                    break;
                }
                for (int lb = 0; lb < VictimLru::MAX_LAYERS; ++lb) {
                    const int b = (int)ci * VictimLru::STRIDE + lb;
                    int s = vlru.head[(size_t)b];
                    while (s >= 0) {
                        if (!protect[(size_t)s] &&
                            !((size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen)) {
                            const int g = tier.slot_g[(size_t)s];
                            if (!(skip_homeless && g >= 0 && source_home(g) == HOME_PACK)) break;
                        }
                        s = vlru.next[(size_t)s];
                    }
                    if (s < 0) continue;
                    const uint64_t lu = tier.last[(size_t)s];
                    const double raw_age = (tier.clock > lu) ? (double)(tier.clock - lu) : 0.0;
                    const double age = raw_age * (double)layer_slot_inv_weight(lb);
                    if (exact) { if (age > ba || (age == ba && (best < 0 || s < best))) { ba = age; best = s; } }
                    else { if (age > ba_any || (age == ba_any && (best_any < 0 || s < best_any))) { ba_any = age; best_any = s; } }
                }
            }
            return best >= 0 ? best : best_any;
        };
        if (keep_homeless) {
            const int v = scan_fast(true);
            if (v >= 0) return v;
        }
        return scan_fast(false);
    }
    // slots are exact-size: take the highest weighted-age slot of the same size class first, else any slot that is large enough.
    // When keep_homeless is active (#10665), prefer evicting RAM-backed slots before VRAM-only (HOME_PACK) slots, falling back if none exist.
    auto scan = [&](bool skip_homeless) -> int {
        int best = -1, best_any = -1;
        double ba = -1.0, ba_any = -1.0;
        for (int s = lo; s < hi; ++s) {
            if (protect[(size_t)s]) continue;
            if (hot_region && (size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
            const uint32_t cap = tier.slot_cap[(size_t)s];
            if (cap < need) continue;
            const int g = tier.slot_g[(size_t)s];
            if (skip_homeless && g >= 0 && source_home(g) == HOME_PACK) continue;
            double age = 1e30;  // free slot always wins
            if (g >= 0) {
                const uint64_t lu = tier.last[(size_t)s];
                const double raw_age = (tier.clock > lu) ? (double)(tier.clock - lu) : 0.0;
                const double inv_w = hot_region ? (double)layer_slot_inv_weight(g / NEXP) : 1.0;
                age = raw_age * inv_w;
            }
            if (cap == need) { if (age > ba) { ba = age; best = s; } }
            else if (age > ba_any) { ba_any = age; best_any = s; }
        }
        return best >= 0 ? best : best_any;
    };
    if (keep_homeless && hot_region) {
        const int v = scan(true);
        if (v >= 0) return v;
    }
    return scan(false);
}

// Heat-density victim selection (lowest heat / slab_bytes among unprotected hot slots, tie-broken by LRU).
int Engine::pick_victim_heat(const std::vector<char>& protect, uint32_t need) {
    auto scan = [&](bool skip_homeless) -> int {
        int best = -1, best_any = -1;
        double bs = 1e30, bs_any = 1e30;
        uint64_t bl = ~0ull, bl_any = ~0ull;
        for (int s = 0; s < tier.nhot_active; ++s) {
            if (protect[(size_t)s]) continue;
            if ((size_t)s < slot_promo_gen.size() && slot_promo_gen[(size_t)s] == promo_gen) continue;
            const uint32_t cap = tier.slot_cap[(size_t)s];
            if (cap < need) continue;
            const int gv = tier.slot_g[(size_t)s];
            if (skip_homeless && gv >= 0 && source_home(gv) == HOME_PACK) continue;
            const double sc = gv < 0 ? -1.0 : (double)tier.heat[(size_t)gv] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gv].bytes);
            const uint64_t lu = tier.last[(size_t)s];
            if (cap == need) {
                if (sc < bs || (sc == bs && lu < bl)) { bs = sc; bl = lu; best = s; }
            } else {
                if (sc < bs_any || (sc == bs_any && lu < bl_any)) { bs_any = sc; bl_any = lu; best_any = s; }
            }
        }
        return best >= 0 ? best : best_any;
    };
    if (keep_homeless) {
        const int v = scan(true);
        if (v >= 0) return v;
    }
    return scan(false);
}

// Async background VRAM promotion on stc (zero current-token stall): promotes CPU-computed misses whose
// decayed heat-density beats the coldest unprotected VRAM hot slot by admit_margin.
void Engine::enqueue_async_promos(Layer& l, const std::vector<int>& candidates, std::vector<char>& protect) {
    if (!async_promo || promo_budget <= 0 || candidates.empty() || tier.nhot_active <= 0 || !stc) return;
    const int base_g = l.moe_slot * NEXP;
    std::vector<int> ranked = candidates;
    std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
        const int ga = base_g + a, gb = base_g + b;
        const double da = (double)tier.heat[(size_t)ga] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)ga].bytes);
        const double db = (double)tier.heat[(size_t)gb] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gb].bytes);
        return da > db;
    });
    int admitted = 0;
    bool did_promo = false;
    for (int e : ranked) {
        if (admitted >= promo_budget) break;
        const int g = base_g + e;
        if (tier.res[(size_t)g] >= 0) continue;
        if (tier.heat[(size_t)g] < 1.5f && tier.miss_heat[(size_t)g] < 2) continue;
        const uint32_t bytes_g = pack.experts[(size_t)g].bytes;
        const int s = pick_victim_heat(protect, bytes_g);
        if (s < 0) continue;
        const int gv = tier.slot_g[(size_t)s];
        if (gv >= 0) {
            const double dg = (double)tier.heat[(size_t)g] / (double)std::max<uint32_t>(1u, bytes_g);
            const double dv = (double)tier.heat[(size_t)gv] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gv].bytes);
            if (dg <= dv * (double)admit_margin) continue;
        }
        protect[(size_t)s] = 1;
        if ((size_t)s < slot_promo_gen.size()) slot_promo_gen[(size_t)s] = promo_gen;
        if (gv >= 0) {
            tier.res[(size_t)gv] = -1;
            tab_dirty[(size_t)(gv / NEXP)] = 1;
        }
        fetch_expert(g, s, stc);
        tier.res[(size_t)g] = s;
        tier.slot_g[(size_t)s] = g;
        tier.last[(size_t)s] = tier.clock++;
        vlru.touch(s, g);
        tier.miss_heat[(size_t)g] = 0;
        tab_dirty[(size_t)l.moe_slot] = 1;
        ++admitted;
        did_promo = true;
    }
    if (did_promo) {
        CK(cudaEventRecord(ev_promo[(size_t)l.moe_slot], stc));
        promo_pending[(size_t)l.moe_slot] = 1;
    }
}

// MoE routed branch in POOL mode: needs the router ids on the host
void Engine::pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T) {
    // sp-moe: a decode step (T <= 8) stages the table and the pair list in PINNED ring buffers: cudaMemcpyAsync from pageable memory is staged by the driver and
    // blocks the host for ~10-20 us each (2 per layer, 28 layers), while the GPU idles behind it. The ring is safe because the host waits for the router ids of every layer
    // (all earlier copies have run by then) and a layer makes at most 3 calls. Prefill groups keep the pageable path (several groups per layer, no wait between them).
    // A filtered pool may have just one slot large enough for a miss. Multi-row
    // decode can then issue more groups than the 16 entries of the pinned ring.
    const bool ring = (T <= 8) && h_tab_ring != nullptr && (!peer || T == 1 || tier.nhot_active >= 16);
    std::vector<ncx::ExpDesc> tab_v;
    std::vector<int> pairs_v;
    ncx::ExpDesc* tab = nullptr;
    int* pairs = nullptr;
    int npairs = 0;
    if (ring) {
        ring_i = (ring_i + 1) & 15;
        tab = h_tab_ring + (size_t)ring_i * NEXP;
        pairs = h_pairs_ring + (size_t)ring_i * 128;
    } else {
        tab_v.assign((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        pairs_v.reserve((size_t)T * TOPK);
        tab = tab_v.data();
    }
    if (ring) for (int e = 0; e < NEXP; ++e) tab[e] = ncx::ExpDesc{nullptr, 0, 0, 0, 0};
    for (int e : experts) {
        const int g = base_g + e;
        ncx::ExpDesc d = h_tab_meta[(size_t)g];
        d.base = tier.d_pool + tier.slot_off[(size_t)tier.res[(size_t)g]];
        tab[(size_t)e] = d;
        for (int p : by_e[(size_t)e]) { if (ring) pairs[npairs++] = p; else pairs_v.push_back(p); }
    }
    if (!ring) { pairs = pairs_v.data(); npairs = (int)pairs_v.size(); }
    CK(cudaMemcpyAsync(d_tab, tab, (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_pairs, pairs, (size_t)npairs * 4, cudaMemcpyHostToDevice, st));
#if defined(STRATA_USE_HIP)
    if (pack.is_gguf) {
        const auto& dm = h_tab_meta[(size_t)base_g];
        ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
    }
#endif
    ncx::set_expert_rows(T);
    ncx::launch_expert_pairs(d_tab, d_topk_ids, d_pairs, npairs, TOPK, CLAMP, d_e8p, xs, st);
}

void Engine::run_moe_pool(Layer& l, int T, int phase) {
    if (phase == 2) {  // finish of a decode step whose copies were issued by phase 3: wait for them, run the experts, collect the CPU experts, combine
        if (!pp.grp.empty() && !(kcopy_opt && !cpool)) CK(cudaStreamWaitEvent(st, ev_copy, 0));
        if (!pp.res_list.empty() || !pp.grp.empty()) {
            std::vector<int> all(pp.res_list);
            all.insert(all.end(), pp.grp.begin(), pp.grp.end());
            pool_group(all, pp.by_e, pp.base_g, T);
            pp.res_list.clear();
        }
        for (int ss : pp.tmp_scratch) {  // scratch-served misses are not kept
            const int g = tier.slot_g[(size_t)ss];
            if (g >= 0) tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)ss] = -1;
        }
        pp.tmp_scratch.clear();
        if (!pp.cjobs.empty()) {
            cpool->wait();
            if (cpu_mapped && T <= 8) {  // sp-moe: the CPU experts wrote into mapped pinned memory; the scatter kernel reads it in place (no H2D behind a promotion on the copy engine)
                std::memcpy(h_cpidx_m, pp.cpair.data(), pp.cpair.size() * 4);
                ncx::launch_scatter_rows(d_ycpu_m, d_cpidx_m, (int)pp.cjobs.size(), xs.y, st);
            } else {
                CK(cudaMemcpyAsync(d_ycpu, h_ycpu.data(), pp.cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
                copy_cpidx(pp.cpair);
                ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)pp.cjobs.size(), xs.y, st);
            }
        }
        ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
        pp.active = false;
        return;
    }
    const int P = T * TOPK;
    const bool decode_like = (T <= 8);
    const bool use_cpu = cpool && decode_like && cpu_experts_on && (cpu_max_pinned > 0 || cpu_max_pageable > 0);  // nc-fastmtp: off while drafting
    const double ht_a = prof ? now_s() : 0;
    if (phase != 3 && phase != 5) {
        if ((size_t)l.moe_slot < promo_pending.size() && promo_pending[(size_t)l.moe_slot]) {
            CK(cudaStreamWaitEvent(st, ev_promo[(size_t)l.moe_slot], 0));
            promo_pending[(size_t)l.moe_slot] = 0;
        }
        if (decode_like) {
            tab_flush(l.moe_slot);
        }
        pp.early = early_on && d_tab_all && decode_like && !peer && taps_dir.empty() && !sub_cb;
        CK(cudaMemcpyAsync(h_ids, d_topk_ids, (size_t)P * 4, cudaMemcpyDeviceToHost, st));
        if (use_cpu) CK(cudaMemcpyAsync(h_lat.data(), d_latent, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost, st));
        ncx::launch_expert_prep(d_latent, T, xs, st);
        CK(cudaEventRecord(ev_ids, st));  // the host waits for the ids on this event, not for the whole stream: the early expert launch below is queued behind it
#if defined(STRATA_USE_HIP)
        static const int hip_kick_env = std::getenv("NCX_HIP_KICK") ? std::atoi(std::getenv("NCX_HIP_KICK")) : -1;
        const bool hip_kick = (hip_kick_env >= 0) ? (hip_kick_env != 0) : (arch.cls == ncx::ArchClass::RDNA4);
        if (hip_kick && phase == 1) (void)cudaStreamQuery(st);
#endif
        if (pp.early) {  // the experts that are in the pool right now run straight away, from the device-side table; the pairs of absent experts are skipped by the kernels
#if defined(STRATA_USE_HIP)
            if (pack.is_gguf) {
                const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
            }
#endif
            ncx::set_expert_rows(T);
            ncx::launch_expert_pairs(d_tab_all + (size_t)l.moe_slot * NEXP, d_topk_ids, nullptr, P, TOPK, CLAMP, d_e8p, xs, st);
        }
        if (phase == 1) return;  // request only: the host waits for the ids in phase 3, after the mixer and the shared expert are queued
        if (phase == 4) {  // speculative first half (ov path): the combine is queued as if no expert missed; the host checks the ids in phase 5 and only a layer with a miss repeats it
            ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
            return;
        }
        CK(cudaEventSynchronize(ev_ids));
    } else {
        CK(cudaEventSynchronize(ev_ids));
    }
    const double ht_b = prof ? now_s() : 0;
    const int base_g = l.moe_slot * NEXP;
    // pairs per expert
    std::vector<std::vector<int>>& by_e = pp.by_e;  // persistent: only the experts touched by the previous layer are cleared
    if (by_e.empty()) by_e.resize(NEXP);
    for (int e : pp.touched) by_e[(size_t)e].clear();
    pp.touched.clear();
    for (int p = 0; p < P; ++p) {
        const int e = h_ids[p];
        if (peer && peer_own1[(size_t)(base_g + e)]) continue;
        auto& v = by_e[(size_t)e];
        if (v.empty()) pp.touched.push_back(e);
        v.push_back(p);
    }
    if (T > 1 && T <= 8) { w_pairs += P; w_uniq += (long)pp.touched.size(); }
    if (decode_like && (pool_heat || async_promo)) {
        if (l.moe_slot == 0) {
            heat_rows += T;
            if (heat_rows >= 64) { for (float& h : tier.heat) h *= 0.75f; heat_rows = 0; }
        }
        for (int e : pp.touched) tier.heat[(size_t)(base_g + e)] += 1.0f;
    }
    std::vector<int> resident, missing, cpu_list;
    if (use_cpu && async_promo) {
        std::vector<int> non_pinned, pinned_miss;
        for (int e = 0; e < NEXP; ++e) {
            if (by_e[(size_t)e].empty()) continue;
            const int g = base_g + e;
            if (tier.res[(size_t)g] >= 0) { resident.push_back(e); continue; }
            if (source_home(g) == HOME_PINNED) pinned_miss.push_back(e);
            else non_pinned.push_back(e);
        }
        // Coldest misses compute in place on CPU (zero PCIe stall); overflow hottest misses (if any) go to GPU copy+compute.
        std::sort(pinned_miss.begin(), pinned_miss.end(), [&](int a, int b) {
            return tier.heat[(size_t)(base_g + a)] < tier.heat[(size_t)(base_g + b)];
        });
        for (int e : non_pinned) {
            if ((int)cpu_list.size() < cpu_max_pageable) { cpu_list.push_back(e); ++tier.miss_heat[(size_t)(base_g + e)]; }
            else missing.push_back(e);
        }
        int pin_cpu = 0;
        for (int e : pinned_miss) {
            if (pin_cpu < cpu_max_pinned) { cpu_list.push_back(e); ++tier.miss_heat[(size_t)(base_g + e)]; ++pin_cpu; }
            else missing.push_back(e);
        }
    } else {
        for (int e = 0; e < NEXP; ++e) {
            if (by_e[(size_t)e].empty()) continue;
            if (tier.res[(size_t)(base_g + e)] >= 0) { resident.push_back(e); continue; }
            // a miss: computed in place on the CPU from the RAM slab; an expert that keeps missing is promoted into VRAM
            if (use_cpu && ++tier.miss_heat[(size_t)(base_g + e)] < cpu_admit) cpu_list.push_back(e);
            else { missing.push_back(e); if (use_cpu) tier.miss_heat[(size_t)(base_g + e)] = 0; }
        }
    }
    auto run_group = [&](const std::vector<int>& experts) { pool_group(experts, by_e, base_g, T); };
    // sp-pp-pool: a prefill chunk issues the copies of its first two groups of missing experts BEFORE anything else is launched (they run on the copy engine while the mixer / the resident experts compute)
    const bool pf_pipe = !decode_like && pool_overlap && tier.nscratch >= 2 && !missing.empty();
    const int pf_half = pf_pipe ? tier.nscratch / 2 : 0, pf_sbase = tier.nslots - tier.nscratch;
    size_t pf_next = 0;
    int pf_gi = 0;
    std::vector<int> pf_grp[2];
    auto pf_issue = [&]() {  // copy group pf_gi (half pf_gi & 1 of the scratch region) on the copy stream
        const int h = pf_gi & 1;
        if (pf_next >= missing.size()) { pf_grp[h].clear(); ++pf_gi; return; }
        if (pf_gi >= 2) CK(cudaStreamWaitEvent(stc, ev_comp[h], 0));  // the compute of group pf_gi-2 has finished reading this half
        pf_grp[h].clear();
        static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;  // timing probe only (wrong tokens): the prefill expert uploads are skipped = the compute-only bound
        if (pp_readahead && !nocopy) {
            const int count = (int)std::min<size_t>((size_t)pf_half, missing.size() - pf_next);
            const int slot0 = pf_sbase + h * pf_half;
            fetch_prefill_readahead(missing.data() + pf_next, count, base_g, slot0);
            for (int n = 0; n < count; ++n) {
                const int e = missing[pf_next++];
                const int g = base_g + e;
                const int s = slot0 + n;
                pp_note_stg_slot(s);
                tier.res[(size_t)g] = s;
                tier.slot_g[(size_t)s] = g;
                ++tier.misses;
                ++tier.scratch_fetch;
                pf_grp[h].push_back(e);
            }
        } else
        for (int n = 0; pf_next < missing.size() && n < pf_half; ++n) {
            const int e = missing[pf_next++];
            const int g = base_g + e;
            const int s = pf_sbase + h * pf_half + n;
            if (!nocopy) fetch_expert(g, s, stc);
            if (pp_on && s + 1 > pp_stg_used_hi) pp_stg_used_hi = s + 1;
            tier.res[(size_t)g] = s;
            tier.slot_g[(size_t)s] = g;
            ++tier.misses;
            ++tier.scratch_fetch;
            pf_grp[h].push_back(e);
        }
        CK(cudaEventRecord(ev_cp[h], stc));
        ++pf_gi;
    };
#if !defined(STRATA_USE_HIP)
    if (pf_pipe) { pf_issue(); pf_issue(); }
#endif
    // resident experts first: no copies
    if (!resident.empty()) {
        for (int e : resident) {
            const int g = base_g + e;
            const int rs = tier.res[(size_t)g];
            tier.last[(size_t)rs] = tier.clock++;
            vlru.touch(rs, g);
            ++tier.hits;
        }
        if (pp.early) {}  // already running (early launch)
        else if (phase == 3 && pool_fuse && decode_like) pp.res_list = resident;  // launched together with the promoted misses in phase 2 (one launch pair, no idle wait for the copies)
        else run_group(resident);
    }
#if defined(STRATA_USE_HIP)
    if (pf_pipe) { pf_issue(); pf_issue(); }  // sp-hip: AMD launches the resident group first, then queues the first two copy groups (the E12 order, copies before the resident launch, cost the 7900 XT 21% of its 4K prefill)
#endif
    // CPU experts: start them now so they run while the GPU works on the resident group and the promoted misses
    std::vector<ncx::NcxCpuExpertJob>& cjobs = pp.cjobs;
    std::vector<int>& cpair = pp.cpair;
    cjobs.clear();
    cpair.clear();
    if (!cpu_list.empty()) {
        for (int i = 0; i < T * LAT; ++i) h_zf[(size_t)i] = bf2f_host(h_lat[(size_t)i]);
        for (int e : cpu_list) {
            const int g = base_g + e;
            const ncx::Expert& x = pack.experts[(size_t)g];
            const TierHome home = source_home(g);
            const uint8_t* slab = home == HOME_PINNED ? tier.h_pin + tier.pin_off[(size_t)g]
                                  : home == HOME_PAGEABLE ? tier.h_pageable.data() + tier.pageable_off[(size_t)g]
                                                          : pack.map + x.off;
            if (home == HOME_PACK) {
                ++tier.ssd_reads;
                if (pack.is_gguf) {
                    // P13: GGUF stores w1 and w2 in separate tensors; prefetch both exact file ranges.
                    ncx_prefetch_mmap(pack.map + x.off, x.w1_raw_bytes);
                    ncx_prefetch_mmap(pack.map + x.w2_file_off, x.w2_raw_bytes);
                } else {
                    ncx_prefetch_mmap(slab, x.bytes);
                }
            }
            for (int p : by_e[(size_t)e]) {
                ncx::NcxCpuExpertJob j;
                j.slab = slab;
                j.w2_ptr = (home == HOME_PACK && pack.is_gguf) ? (pack.map + x.w2_file_off) : nullptr;
                j.w2off = h_tab_meta[(size_t)g].w2off;
                j.c1 = h_tab_meta[(size_t)g].c1;
                j.c2 = h_tab_meta[(size_t)g].c2;
                j.flags = h_tab_meta[(size_t)g].flags;
                j.z = h_zf.data() + (size_t)(p / TOPK) * LAT;
                j.zh = nullptr;
                j.y = ((cpu_mapped && T <= 8) ? h_ycpu_m : h_ycpu.data()) + cjobs.size() * LAT;
                cjobs.push_back(j);
                cpair.push_back(p);
            }
            ++tier.cpu_expert_calls;
            ++tier.misses;
        }
        cpool->submit(cjobs.data(), (int)cjobs.size());
    }
    if (phase == 3 && decode_like) {
        kcopy = kcopy_opt && !cpool;
        const cudaStream_t sf = kcopy ? st : stc;
        // decode with copy overlap: missed experts on GPU are admitted into the hot region (or scratch if cold) and copied on stc (or st with NCX_KCOPY=1)
        // while CPU-computed misses run in parallel and hot CPU misses promote asynchronously in the background on stc.
        std::vector<char> protect((size_t)tier.nslots, 0);
        for (int e : resident) protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
        pp.grp.clear();
        pp.tmp_scratch.clear();
        for (size_t mi = 0; mi < missing.size(); ) {
            const int e = missing[mi];
            const int g = base_g + e;
            const uint32_t bytes_g = pack.experts[(size_t)g].bytes;
            const int s = pool_heat ? pick_victim_heat(protect, bytes_g) : pick_victim(protect, true, bytes_g);
            if (s < 0) {
                const int ss = tier.nhot + (int)pp.tmp_scratch.size();
                if (ss < tier.nslots) {
                    fetch_expert(g, ss, sf);
                    tier.res[(size_t)g] = ss;
                    tier.slot_g[(size_t)ss] = g;
                    pp.tmp_scratch.push_back(ss);
                    ++tier.misses;
                    pp.grp.push_back(e);
                    ++mi;
                    continue;
                }
                if (!pp.grp.empty()) {
                    // Flush current overlap batch into compute stream and recycle tmp_scratch instead of deadlocking (#11440)
                    if (!kcopy) {
                        CK(cudaEventRecord(ev_copy, sf));
                        CK(cudaStreamWaitEvent(st, ev_copy, 0));
                    }
                    run_group(pp.grp);
                    CK(cudaStreamSynchronize(st));
                    for (int ts : pp.tmp_scratch) {
                        const int tg = tier.slot_g[(size_t)ts];
                        if (tg >= 0) tier.res[(size_t)tg] = -1;
                        tier.slot_g[(size_t)ts] = -1;
                    }
                    pp.tmp_scratch.clear();
                    pp.grp.clear();
                    continue;  // retry missing[mi] with fresh scratch slots
                }
                std::fprintf(stderr, "expert pool deadlock (overlap)\n");
                std::exit(7);
            }
            if (pool_heat) {
                const int gv = tier.slot_g[(size_t)s];
                const int ss = tier.nhot + (int)pp.tmp_scratch.size();
                if (gv >= 0 && ss < tier.nslots) {
                    const double dg = (double)tier.heat[(size_t)g] / (double)std::max<uint32_t>(1u, bytes_g);
                    const double dv = (double)tier.heat[(size_t)gv] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gv].bytes);
                    if (dg <= dv * (double)admit_margin) {
                        fetch_expert(g, ss, sf);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        pp.tmp_scratch.push_back(ss);
                        ++tier.misses;
                        pp.grp.push_back(e);
                        ++mi;
                        continue;
                    }
                }
            }
            protect[(size_t)s] = 1;
            const int gv = tier.slot_g[(size_t)s];
            if (gv >= 0) {
                tier.res[(size_t)gv] = -1;
                tab_dirty[(size_t)(gv / NEXP)] = 1;
            }
            fetch_expert(g, s, sf);
            tier.res[(size_t)g] = s;
            tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            vlru.touch(s, g);
            ++tier.misses;
            pp.grp.push_back(e);
            ++mi;
        }
        if (!pp.grp.empty() && !kcopy) CK(cudaEventRecord(ev_copy, sf));
        kcopy = false;
        // Enqueue async background promotions for hot CPU-computed misses AFTER ev_copy so they never stall phase 2!
        if (async_promo && !cpu_list.empty()) enqueue_async_promos(l, cpu_list, protect);
        pp.base_g = base_g;
        pp.active = true;
        if (prof) { ht_sync += ht_b - ht_a; ht_host += now_s() - ht_b; ++ht_n; }
        return;
    }
    if (pf_pipe) {
        // prefill batch: the scratch region is two halves; the copy of group i+2 (copy stream) overlaps the expert compute of groups i / i+1
        int gdone = 0;
        while (gdone < pf_gi) {
            const int h = gdone & 1;
            if (!pf_grp[h].empty()) {
                CK(cudaStreamWaitEvent(st, ev_cp[h], 0));
                run_group(pf_grp[h]);
                CK(cudaEventRecord(ev_comp[h], st));
                if (pp_on) pp_super_had_prev = true;  // P15: ensure any subsequent prefill_super waits for ev_comp[h] before reusing staging slots
                for (int e : pf_grp[h]) {  // scratch slots are not kept (the kernel already holds its table)
                    const int g = base_g + e;
                    const int s = tier.res[(size_t)g];
                    tier.res[(size_t)g] = -1;
                    tier.slot_g[(size_t)s] = -1;
                    tier.last[(size_t)s] = 0;
                }
            }
            ++gdone;
            if (pf_next < missing.size()) pf_issue();  // refills the half that group gdone-1 just released (the copy waits for its compute event)
        }
        missing.clear();
    }
    // missing experts: decode steps admit hot misses into VRAM (or scratch if cold), prefill batches use the scratch region
    std::vector<char> bg_protect((size_t)tier.nslots, 0);
    if (decode_like) for (int e : resident) bg_protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
    size_t i = 0;
    while (i < missing.size()) {
        std::vector<int> grp;
        std::vector<int> tmp_sc;
        std::vector<char> protect((size_t)tier.nslots, 0);
        const bool hot = decode_like && tier.nhot_active > 0;
        // sp-moe: with the early launch the resident experts already run on `st`; the miss copies go to the copy stream NOW (the copy engine at full rate beside the resident kernels and the
        // mixer) and the miss kernels wait for them by event. The slots of this layer's resident experts are protected (their kernels read them concurrently).
        const bool cc = hot && pp.early && miss_stc;
        if (cc) for (int e : resident) protect[(size_t)tier.res[(size_t)(base_g + e)]] = 1;
        const int cap = hot ? tier.nhot_active : tier.nscratch;
        while (i < missing.size() && (int)grp.size() < cap) {
            const int e = missing[i++];
            const int g = base_g + e;
            const uint32_t bytes_g = pack.experts[(size_t)g].bytes;
            int s = (hot && pool_heat) ? pick_victim_heat(protect, bytes_g) : pick_victim(protect, hot, bytes_g);
            if (s < 0) {
                if (hot) {
                    const int ss = tier.nhot + (int)tmp_sc.size();
                    if (ss < tier.nslots) {
                        fetch_expert(g, ss, cc ? stc : st);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        tmp_sc.push_back(ss);
                        ++tier.misses;
                        grp.push_back(e);
                        continue;
                    }
                }
                --i;
                break;
            }
            if (hot && pool_heat) {
                const int gv = tier.slot_g[(size_t)s];
                const int ss = tier.nhot + (int)tmp_sc.size();
                if (gv >= 0 && ss < tier.nslots) {
                    const double dg = (double)tier.heat[(size_t)g] / (double)std::max<uint32_t>(1u, bytes_g);
                    const double dv = (double)tier.heat[(size_t)gv] / (double)std::max<uint32_t>(1u, pack.experts[(size_t)gv].bytes);
                    if (dg <= dv * (double)admit_margin) {
                        fetch_expert(g, ss, cc ? stc : st);
                        tier.res[(size_t)g] = ss;
                        tier.slot_g[(size_t)ss] = g;
                        tmp_sc.push_back(ss);
                        ++tier.misses;
                        grp.push_back(e);
                        continue;
                    }
                }
            }
            protect[(size_t)s] = 1;
            bg_protect[(size_t)s] = 1;
            const int gv = tier.slot_g[(size_t)s];
            if (gv >= 0) {
                tier.res[(size_t)gv] = -1;
                if (hot) tab_dirty[(size_t)(gv / NEXP)] = 1;
            }
            fetch_expert(g, s, cc ? stc : st);
            if (pp_on && !hot && s + 1 > pp_stg_used_hi) pp_stg_used_hi = s + 1;
            tier.res[(size_t)g] = s;
            if (hot) tab_dirty[(size_t)l.moe_slot] = 1;
            tier.slot_g[(size_t)s] = g;
            tier.last[(size_t)s] = tier.clock++;
            if (hot) vlru.touch(s, g);
            ++tier.misses;
            if (!hot) ++tier.scratch_fetch;
            grp.push_back(e);
        }
        if (grp.empty()) { std::fprintf(stderr, "expert pool deadlock\n"); std::exit(7); }
        if (cc) {
            CK(cudaEventRecord(ev_copy, stc));
            CK(cudaStreamWaitEvent(st, ev_copy, 0));
        }
        run_group(grp);
        for (int ss : tmp_sc) {
            const int g = tier.slot_g[(size_t)ss];
            if (g >= 0) tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)ss] = -1;
        }
        if (!hot) {  // scratch slots are not kept: forget them so the next batch may reuse them
            for (int e : grp) {
                const int g = base_g + e;
                const int s = tier.res[(size_t)g];
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)s] = -1;
                tier.last[(size_t)s] = 0;
            }
        }
    }
    if (decode_like && async_promo && !cpu_list.empty()) enqueue_async_promos(l, cpu_list, bg_protect);
    if (!cjobs.empty()) {
        cpool->wait();
        if (cpu_mapped && T <= 8) {
            std::memcpy(h_cpidx_m, cpair.data(), cpair.size() * 4);
            ncx::launch_scatter_rows(d_ycpu_m, d_cpidx_m, (int)cjobs.size(), xs.y, st);
        } else {
            CK(cudaMemcpyAsync(d_ycpu, h_ycpu.data(), cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
            copy_cpidx(cpair);
            ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)cjobs.size(), xs.y, st);
        }
    }
    if (phase == 5) {
        pp.redo = !cjobs.empty() || !missing.empty();
        if (!pp.redo) return;  // nothing missed: the combine queued in phase 4 is the result
    }
    // Peer mode uses phase 0 only. forward() joins both sets of rows after the shared expert.
    if (!peer) ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
}

struct GdpZeroDesc {
    int n;
    void* q[64];
    void* k[64];
    void* v[64];
    void* ssm[64];
};

__device__ __forceinline__ void zero16(void* base, size_t off, size_t bytes) {
    uint4* p = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(base) + off);
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const int n = (int)(bytes / 16);
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[i] = z;
}

// Zero one request slot of every GDP layer's convolution/recurrent state in a single launch.
// The previous per-buffer cudaMemsetAsync loop issued 160 tiny GPU memsets per slot (~1280 for the
// 8-slot prefill admission), costing ~48 ms of serialized memset-engine dispatch.
__global__ void k_zero_gdp_slot(GdpZeroDesc d, int slot) {
    const int i = blockIdx.x;
    if (i >= d.n) return;
    const size_t qb = (size_t)DQ * 3 * 2, kb = (size_t)DK * 3 * 2, vb = (size_t)DV * 3 * 2;
    const size_t sb = (size_t)GDP_HEADS * GDP_V * GDP_QK * 4;
    zero16(d.q[i], (size_t)slot * qb, qb);
    zero16(d.k[i], (size_t)slot * kb, kb);
    zero16(d.v[i], (size_t)slot * vb, vb);
    zero16(d.ssm[i], (size_t)slot * sb, sb);
}

void Engine::clear_slot(int slot) {
    GdpZeroDesc zd{};
    for (auto& l : L) {
        if (l.mixer == 1) {
            if (zd.n >= 64) { std::fprintf(stderr, "ncx: clear_slot descriptor overflow\n"); std::exit(7); }
            zd.q[zd.n] = l.gdp.q_conv;
            zd.k[zd.n] = l.gdp.k_conv;
            zd.v[zd.n] = l.gdp.v_conv;
            zd.ssm[zd.n] = l.gdp.ssm;
            ++zd.n;
        }
    }
    if (zd.n) k_zero_gdp_slot<<<zd.n, 256, 0, st>>>(zd, slot);
}

void Engine::reset() {
    if (pp_on) pp_end();
    pos = 0;
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    if (!tier.heat.empty()) {
        for (size_t i = 0; i < tier.heat.size(); ++i)
            tier.heat[i] = std::min(2.0f, std::max(0.05f, pack.experts[i].p_hit * 25.0f));
        heat_rows = 0;
    }
    clear_slot(0);
    CK(cudaStreamSynchronize(st));
    kv_trim();
    trim_slot(0);
}

void Engine::trim_slot(int i, int keep, bool restore) {
    if (!kv_elastic) return;
    auto& arena = slot_kv(i);
    const size_t before = arena.mapped_bytes();
    if (!before) return;
    // A cancelled prefill can still have queued writes to this slot.
    CK(cudaStreamSynchronize(st));
    arena.shrink(keep);
    const size_t after = arena.mapped_bytes();
    if (after == before) return;
    kv_logged = 0;
    if (restore) restore_hot_pool_after_kv();
    std::fprintf(stderr, "[kv] slot %d: unmapped %.3f GiB (mapped now %.3f GiB), hot slots %d\n",
                 i, (before - after) / 1073741824.0, after / 1073741824.0, tier.nhot_active);
}

bool Engine::gdp_in_batched(Gdp& g, int M, const bf16* x, bf16* dst, bf16* tmp, int dst_stride) {
#if defined(STRATA_USE_HIP)
    (void)g; (void)M; (void)x; (void)dst; (void)tmp; (void)dst_stride;
    return false;
#else
    auto fail = [&](const char* why) {
        static bool once = false;
        if (!once) { once = true; std::fprintf(stderr, "[gdp-batch] disabled: %s (split=%d f16tc=%d wscr=%p a16=%p c32=%p M=%d mcap=%d M>K=%d K&7=%d NK>wsel=%d)\n",
                    why, (int)g.split_in, (int)f16tc, (void*)d_wscratch, (void*)d_sup_a16, (void*)d_sup_c32, M, d_sup_mcap,
                    M > d_sup_mcap, g.w_in_parts[0].K & 7, (size_t)g.w_in_parts[1].N * g.w_in_parts[1].K > wscratch_elems); }
        return false;
    };
    if (!g.split_in || !f16tc || !d_wscratch || !d_sup_a16 || !d_sup_c32 || M <= 0) return fail("basic");
    if (M > d_sup_mcap || d_sup_c32_elems / (size_t)M < 128) return fail("capacity");
    static const bool gdp_dbg = std::getenv("NCX_LIN_DBG") != nullptr;
    if (gdp_dbg) std::fprintf(stderr, "[gdp-dbg] M=%d c32_elems=%zu c32_per_row=%zu Ns=%d,%d,%d,%d\n", M, d_sup_c32_elems, d_sup_c32_elems / (size_t)std::max(1,M), g.w_in_parts[0].N, g.w_in_parts[1].N, g.w_in_parts[2].N, g.w_in_parts[3].N);
    const int cols[6] = {0, DQ, DQ + DK, DQ + DK + DV, DQ + DK + DV + DG, DQ + DK + DV + DG + DD};
    const QLin* parts = g.w_in_parts;
    for (int i = 0; i < 6; ++i) {
        const QLin& w = parts[i];
        if (!w.bf) {
            if (w.K > 12288 || (w.K & 7) || (size_t)w.N * w.K > wscratch_elems) return fail("part-shape");
        }
    }
    ncx::launch_bf16_to_h(x, d_sup_a16, (size_t)M * H, st);
    cublasSetStream(cb, st);
    const float one = 1.0f, zero = 0.0f;
    __half* w16 = reinterpret_cast<__half*>(d_wscratch);
    // Pack Q/K/V/gate into one wide GEMM when the scratch can hold it: a single
    // [18432 x 3072] x [3072 x M] tensor-core GEMM is much better utilised than
    // four narrow ones (especially the 3072/1536-column parts).
    size_t packed_elems = 0, packed_cols = 0;
    bool packed_w_ok = true;
    for (int i = 0; i < 4; ++i) {
        packed_cols += (size_t)parts[i].N;
        packed_elems += (size_t)parts[i].N * parts[i].K;
        if (parts[i].K != parts[0].K) packed_w_ok = false;
    }
    if (packed_cols != (size_t)SUP_GD_N || packed_elems > wscratch_elems) packed_w_ok = false;
    bool packed_ok = packed_w_ok && d_sup_c32_elems / (size_t)M >= (size_t)SUP_GD_N;
    if (gdp_dbg) std::fprintf(stderr, "[gdp-dbg] packed_w=%d packed_ok=%d bits=0x%x\n", packed_w_ok ? 1 : 0, packed_ok ? 1 : 0, (unsigned)packed_elems & 0xffu);
    static const bool gdp_mtile = std::getenv("NCX_GDP_MTILE") && std::atoi(std::getenv("NCX_GDP_MTILE")) != 0;
    const int mtile = (int)((d_sup_c32_elems / (size_t)SUP_GD_N) & ~(size_t)15);
    if (packed_ok) {
        size_t woff = 0;
        for (int i = 0; i < 4; ++i) {
            const QLin& w = parts[i];
            __half* wi = w16 + woff;
            if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, wi, st);
            else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, wi, st);
            else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, wi, st);
            woff += (size_t)w.N * w.K;
        }
        const int K = parts[0].K;
        const cublasStatus_t r = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, SUP_GD_N, M, K, &one,
                                              w16, CUDA_R_16F, K, d_sup_a16, CUDA_R_16F, K,
                                              &zero, d_sup_c32, CUDA_R_32F, SUP_GD_N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (r != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] gdp packed GEMM failed (%d)\n", (int)r); return false; }
        ncx::launch_slice_out_bf16_strided(d_sup_c32, M, SUP_GD_N, SUP_GD_N, 0, dst, dst_stride, cols[0], st);
    } else if (packed_w_ok && gdp_mtile && mtile >= 16) {
        size_t woff = 0;
        for (int i = 0; i < 4; ++i) {
            const QLin& w = parts[i];
            __half* wi = w16 + woff;
            if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, wi, st);
            else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, wi, st);
            else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, wi, st);
            woff += (size_t)w.N * w.K;
        }
        const int K = parts[0].K;
        for (int row0 = 0; row0 < M; row0 += mtile) {
            const int mt = std::min(mtile, M - row0);
            const cublasStatus_t r = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, SUP_GD_N, mt, K, &one,
                                                  w16, CUDA_R_16F, K, d_sup_a16 + (size_t)row0 * K, CUDA_R_16F, K,
                                                  &zero, d_sup_c32, CUDA_R_32F, SUP_GD_N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (r != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] gdp mtile GEMM failed (%d)\n", (int)r); return false; }
            ncx::launch_slice_out_bf16_strided(d_sup_c32, mt, SUP_GD_N, SUP_GD_N, 0, dst + (size_t)row0 * dst_stride, dst_stride, 0, st);
        }
    } else
    for (int i = 0; i < 4; ++i) {
        const QLin& w = parts[i];
        if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st);
        else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, w16, st);
        else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st);
        const int nsl = (int)std::min<size_t>((size_t)w.N, (d_sup_c32_elems / (size_t)M) & ~(size_t)7);
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t r = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, M, w.K, &one,
                                                  w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, d_sup_a16, CUDA_R_16F, w.K,
                                                  &zero, d_sup_c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (r != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] gdp batched GEMM failed (%d)\n", (int)r); return false; }
            ncx::launch_slice_out_bf16_strided(d_sup_c32, M, nn, w.N, n0, dst, dst_stride, cols[i], st);
        }
    }
    for (int i = 4; i < 6; ++i) {
        const QLin& w = parts[i];
        if (!w.bf || (size_t)M * w.N > (size_t)d_sup_mcap * H) return fail("bf-part");
        bf16_linear(x, w.bf, tmp, M, w.N, H);
        ncx::launch_copy_bf16_strided(tmp, M, w.N, dst, dst_stride, cols[i], st);
    }
    return true;
#endif
}

// NCX_GDP_PIPE fused-w_in variant: overlap the big fused GDP input GEMM per row chunk on a
// second stream with the CUDA-core WY recurrence of the previous chunk on `st`.
bool Engine::gdp_fused_pipe(QLin& w, int S, const int* offs, const int* lens, const bf16* x, bf16* dst, int dst_stride) {
#if defined(STRATA_USE_HIP)
    (void)w; (void)S; (void)offs; (void)lens; (void)x; (void)dst; (void)dst_stride;
    return false;
#else
    auto fail = [&](const char* why) {
        static bool once = false;
        if (!once) { once = true; std::fprintf(stderr, "[gdp-fpipe] disabled: %s (bf=%d f16tc=%d wscr=%p a16=%p c32=%p S=%d)\n",
                    why, w.bf ? 1 : 0, (int)f16tc, (void*)d_wscratch, (void*)d_sup_a16, (void*)d_sup_c32, S); }
        return false;
    };
    if (w.bf || !f16tc || !d_wscratch || !d_sup_a16 || !d_sup_c32) return fail("basic");
    if (S < 2 || S > 16) return fail("chunks");
    if (w.K != H || (w.K & 7) || w.N <= 0) return fail("shape");
    if ((size_t)w.N * w.K > wscratch_elems) return fail("wscratch");
    for (int c = 0; c < S; ++c) {
        if (offs[c] < 0 || lens[c] <= 0 || offs[c] + lens[c] > d_sup_mcap) return fail("range");
        if ((d_sup_c32_elems / (size_t)lens[c]) < 128) return fail("c32");
    }
    if (!st_gdp_tc) CK(cudaStreamCreateWithFlags(&st_gdp_tc, cudaStreamNonBlocking));
    if (!ev_gdp_pipe_x) CK(cudaEventCreateWithFlags(&ev_gdp_pipe_x, cudaEventDisableTiming));
    for (int c = 0; c < S; ++c)
        if (!ev_gdp_pipe[c]) CK(cudaEventCreateWithFlags(&ev_gdp_pipe[(size_t)c], cudaEventDisableTiming));

    int Mx = 0;
    for (int c = 0; c < S; ++c) Mx = std::max(Mx, offs[c] + lens[c]);
    ncx::launch_bf16_to_h(x, d_sup_a16, (size_t)Mx * H, st);
    CK(cudaEventRecord(ev_gdp_pipe_x, st));
    CK(cudaStreamWaitEvent(st_gdp_tc, ev_gdp_pipe_x, 0));

    __half* w16 = reinterpret_cast<__half*>(d_wscratch);
    if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st_gdp_tc);
    else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, w16, st_gdp_tc);
    else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st_gdp_tc);

    cublasSetStream(cb, st_gdp_tc);
    const float one = 1.0f, zero = 0.0f;
    for (int c = 0; c < S; ++c) {
        const int off = offs[c], Mc = lens[c];
        const int nsl = (int)std::min<size_t>((size_t)w.N, (d_sup_c32_elems / (size_t)Mc) & ~(size_t)7);
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t r = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, Mc, w.K, &one,
                                                  w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K,
                                                  d_sup_a16 + (size_t)off * w.K, CUDA_R_16F, w.K,
                                                  &zero, d_sup_c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (r != CUBLAS_STATUS_SUCCESS) {
                cublasSetStream(cb, st);
                std::fprintf(stderr, "[ncx] gdp fused pipe GEMM failed (%d) chunk=%d\n", (int)r, c);
                return false;
            }
            ncx::launch_slice_out_bf16(d_sup_c32, Mc, nn, w.N, n0,
                                       dst + (size_t)off * dst_stride, st_gdp_tc);
        }
        CK(cudaEventRecord(ev_gdp_pipe[(size_t)c], st_gdp_tc));
    }
    cublasSetStream(cb, st);
    gdp_pipe_n = S;
    static bool once_log = false;
    if (!once_log) {
        once_log = true;
        std::fprintf(stderr, "[gdp-fpipe] enabled S=%d M=%d first_len=%d N=%d K=%d\n", S, Mx, lens[0], w.N, w.K);
    }
    return true;
#endif
}

// NCX_GDP_PIPE: split the GDP input projection by super-chunk on a second stream so the
// tensor-core GEMMs for chunk c+1 overlap the CUDA-core WY recurrence for chunk c.
bool Engine::gdp_in_pipe(Gdp& g, int M, int S, const int* offs, const int* lens, const bf16* x, bf16* dst, bf16* tmp, int dst_stride) {
#if defined(STRATA_USE_HIP)
    (void)g; (void)M; (void)S; (void)offs; (void)lens; (void)x; (void)dst; (void)tmp; (void)dst_stride;
    return false;
#else
    auto fail = [&](const char* why) {
        static bool once = false;
        if (!once) {
            once = true;
            std::fprintf(stderr, "[gdp-pipe] disabled: %s (split=%d f16tc=%d M=%d S=%d wscr=%p a16=%p c32=%p)\n",
                         why, (int)g.split_in, (int)f16tc, M, S, (void*)d_wscratch, (void*)d_sup_a16, (void*)d_sup_c32);
        }
        return false;
    };
    if (!g.split_in || !f16tc || !d_wscratch || !d_sup_a16 || !d_sup_c32 || M <= 0) return fail("basic");
    if (S < 2 || S > 16) return fail("chunks");
    if (M > d_sup_mcap || d_sup_c32_elems / (size_t)M < 128) return fail("capacity");
    const int cols[6] = {0, DQ, DQ + DK, DQ + DK + DV, DQ + DK + DV + DG, DQ + DK + DV + DG + DD};
    const QLin* parts = g.w_in_parts;
    size_t part_off[4] = {0, 0, 0, 0};
    size_t packed_elems = 0;
    for (int i = 0; i < 6; ++i) {
        const QLin& w = parts[i];
        if (!w.bf) {
            if (w.K != H || w.K > 12288 || (w.K & 7) || w.N <= 0) return fail("part-shape");
        }
        if (i < 4) {
            part_off[i] = packed_elems;
            packed_elems += (size_t)w.N * w.K;
        } else if (!w.bf || (size_t)M * w.N > (size_t)d_sup_mcap * H) {
            return fail("bf-part");
        }
    }
    if (packed_elems > wscratch_elems) return fail("wscratch");
    for (int c = 0; c < S; ++c) {
        if (offs[c] < 0 || lens[c] <= 0 || offs[c] + lens[c] > M) return fail("range");
        if ((d_sup_c32_elems / (size_t)lens[c]) < 8) return fail("c32");
    }
    if (!st_gdp_tc) CK(cudaStreamCreateWithFlags(&st_gdp_tc, cudaStreamNonBlocking));
    if (!ev_gdp_pipe_x) CK(cudaEventCreateWithFlags(&ev_gdp_pipe_x, cudaEventDisableTiming));
    for (int c = 0; c < S; ++c)
        if (!ev_gdp_pipe[c]) CK(cudaEventCreateWithFlags(&ev_gdp_pipe[(size_t)c], cudaEventDisableTiming));

    ncx::launch_bf16_to_h(x, d_sup_a16, (size_t)M * H, st);
    for (int i = 4; i < 6; ++i) {
        const QLin& w = parts[i];
        bf16_linear(x, w.bf, tmp, M, w.N, H);
        ncx::launch_copy_bf16_strided(tmp, M, w.N, dst, dst_stride, cols[i], st);
    }
    CK(cudaEventRecord(ev_gdp_pipe_x, st));
    CK(cudaStreamWaitEvent(st_gdp_tc, ev_gdp_pipe_x, 0));

    __half* w16 = reinterpret_cast<__half*>(d_wscratch);
    for (int i = 0; i < 4; ++i) {
        const QLin& w = parts[i];
        __half* wi = w16 + part_off[i];
        if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, wi, st_gdp_tc);
        else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, wi, st_gdp_tc);
        else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, wi, st_gdp_tc);
    }
    cublasSetStream(cb, st_gdp_tc);
    const float one = 1.0f, zero = 0.0f;
    for (int c = 0; c < S; ++c) {
        const int off = offs[c], Mc = lens[c];
        for (int i = 0; i < 4; ++i) {
            const QLin& w = parts[i];
            const __half* wi = w16 + part_off[i];
            const int nsl = (int)std::min<size_t>((size_t)w.N, (d_sup_c32_elems / (size_t)Mc) & ~(size_t)7);
            for (int n0 = 0; n0 < w.N; n0 += nsl) {
                const int nn = std::min(nsl, w.N - n0);
                const cublasStatus_t r = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, Mc, w.K, &one,
                                                      wi + (size_t)n0 * w.K, CUDA_R_16F, w.K,
                                                      d_sup_a16 + (size_t)off * w.K, CUDA_R_16F, w.K,
                                                      &zero, d_sup_c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (r != CUBLAS_STATUS_SUCCESS) {
                    cublasSetStream(cb, st);
                    std::fprintf(stderr, "[ncx] gdp pipe GEMM failed (%d) chunk=%d\n", (int)r, c);
                    return false;
                }
                ncx::launch_slice_out_bf16_strided(d_sup_c32, Mc, nn, w.N, n0,
                                                   dst + (size_t)off * dst_stride, dst_stride, cols[i], st_gdp_tc);
            }
        }
        CK(cudaEventRecord(ev_gdp_pipe[(size_t)c], st_gdp_tc));
    }
    cublasSetStream(cb, st);
    gdp_pipe_n = S;
    static bool once_log = false;
    if (!once_log) {
        once_log = true;
        std::fprintf(stderr, "[gdp-pipe] enabled S=%d M=%d first_len=%d wscratch=%.1fMiB\n",
                     S, M, lens[0], (double)packed_elems * 2 / 1048576.0);
    }
    return true;
#endif
}

void Engine::run_gdp(Layer& l, int T, bool skip_wo, const bf16* fused_in, bf16* onorm_out) {
    Gdp& g = l.gdp;
    bf16* fdst = fused_in ? const_cast<bf16*>(fused_in) : d_gdp_fused;
    bf16* odst = onorm_out ? onorm_out : d_gdp_onorm;
    const auto state = g.state(prefill_slot);
    static const bool gdp_dbg = std::getenv("NCX_GDP_DBG") != nullptr;
    const bool gdbg = gdp_dbg && T == 512 && l.lid == 0;
    auto dbg_sum = [&](const char* nm, const bf16* ptr, size_t n) {
        if (!gdbg) return;
        CK(cudaStreamSynchronize(st));
        std::vector<bf16> h(n);
        CK(cudaMemcpy(h.data(), ptr, n * 2, cudaMemcpyDeviceToHost));
        double sm = 0; for (size_t i = 0; i < n; ++i) sm += __bfloat162float(h[i]);
        std::fprintf(stderr, "[gdp-dbg] slot=%d %s sum=%.6g n=%zu\n", prefill_slot, nm, sm, n);
    };
    auto dbg_state = [&]() {
        if (!gdbg) return;
        CK(cudaStreamSynchronize(st));
        std::vector<bf16> q((size_t)DQ * 3);
        std::vector<float> ss((size_t)GDP_HEADS * GDP_V * GDP_QK);
        CK(cudaMemcpy(q.data(), state.q_conv, q.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ss.data(), state.ssm, ss.size() * 4, cudaMemcpyDeviceToHost));
        double qs = 0, ss_s = 0;
        for (auto& v : q) qs += __bfloat162float(v);
        for (float v : ss) ss_s += v;
        std::fprintf(stderr, "[gdp-dbg] slot=%d state q_conv_sum=%.6g ssm_sum=%.6g ptr=%p ssmp=%p\n", prefill_slot, qs, ss_s, (void*)state.q_conv, (void*)state.ssm);
    };
    dbg_state();
    pmark("g_pre");
    auto run_in = [&](bf16* dst) {
        if (g.split_in) {
            static const bool gdp6_on = !std::getenv("NCX_HIP_GDP6") || std::atoi(std::getenv("NCX_HIP_GDP6")) != 0;
            if (gdp6_on && T <= 8 && g.w_in_parts[0].is_iq() && g.w_in_parts[1].is_iq() && g.w_in_parts[2].is_iq() &&
                g.w_in_parts[3].is_iq() && g.w_in_parts[4].bf && g.w_in_parts[5].bf) {
                const int codes[4] = {g.w_in_parts[0].code, g.w_in_parts[1].code, g.w_in_parts[2].code, g.w_in_parts[3].code};
                const uint8_t* raws[4] = {g.w_in_parts[0].raw, g.w_in_parts[1].raw, g.w_in_parts[2].raw, g.w_in_parts[3].raw};
                const int ns[4] = {DQ, DK, DV, DG};
                ncx::launch_gdp_in_iq6(codes, raws, ns, g.w_in_parts[4].bf, DD, g.w_in_parts[5].bf, DB, d_normed, T, H, dst, st);
            } else
            if (T == 1) {
                qlin(g.w_in_parts[0], d_normed, 1, dst);
                qlin(g.w_in_parts[1], d_normed, 1, dst + DQ);
                qlin(g.w_in_parts[2], d_normed, 1, dst + DQ + DK);
                qlin(g.w_in_parts[3], d_normed, 1, dst + DQ + DK + DV);
                qlin(g.w_in_parts[4], d_normed, 1, dst + DQ + DK + DV + DG);
                qlin(g.w_in_parts[5], d_normed, 1, dst + DQ + DK + DV + DG + DD);
            } else {
                qlin(g.w_in_parts[0], d_normed, T, d_gdp_q);
                qlin(g.w_in_parts[1], d_normed, T, d_gdp_k);
                qlin(g.w_in_parts[2], d_normed, T, d_gdp_v);
                qlin(g.w_in_parts[3], d_normed, T, d_gdp_gate);
                qlin(g.w_in_parts[4], d_normed, T, d_gdp_decay);
                qlin(g.w_in_parts[5], d_normed, T, d_gdp_beta);
                ncx::launch_pack_6_bf16(d_gdp_q, DQ, d_gdp_k, DK, d_gdp_v, DV, d_gdp_gate, DG, d_gdp_decay, DD, d_gdp_beta, DB, dst, T, st);
            }
        } else {
            qlin(g.w_in, d_normed, T, dst);
        }
    };
    const bool rec_commit = !fused_in && record_hist && T <= HIST_SLOTS && g.ver_fused != nullptr && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3;
    if (rec_commit) {
        run_in(g.ver_fused);
        pmark("g_in");
        ncx::GdpCommitDesc desc{g.ver_fused, state.q_conv, state.k_conv, state.v_conv, g.conv_w, g.A_log, g.dt_bias, state.ssm};
        ncx::launch_gdp_verify_ro(desc, g.o_norm, d_gdp_o, d_gdp_onorm, T, GDP_HEADS, -1e30f, EPS, st);
        pmark("g_ver_ro");
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
    if (!fused_in) run_in(d_gdp_fused);
    pmark("g_in");
#if !defined(STRATA_USE_HIP)
    if (!fused_in && batch_decode) {
        if (T < 1 || T > NCX_MAX_SLOTS) std::abort();
        NcGdpRows rows{T, GDP_FUSED};
        static_assert(NCX_MAX_SLOTS <= sizeof(rows.slot) / sizeof(rows.slot[0]));
        std::copy_n(row_slot, T, rows.slot);
        const bf16* q = d_gdp_fused;
        const bf16* k = q + DQ;
        const bf16* v = k + DK;
        const bf16* gate = v + DV;
        const bf16* decay = gate + DG;
        nc_gdp_t1_fused(q, g.q_conv, g.conv_w, k, g.k_conv, g.conv_w + DQ * 4,
                        v, g.v_conv, g.conv_w + (DQ + DK) * 4, decay, decay + DD, g.A_log,
                        g.dt_bias, g.ssm, gate, g.o_norm, d_gdp_onorm, GDP_HEADS, -1e30f, EPS, st, rows);
        if (!skip_wo) qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
#endif
    const bool rec = !fused_in && record_hist && T <= HIST_SLOTS && g.ssm_hist != nullptr;
    // sp-mega: conv + recurrence + o-norm of a decode token/window in one launch (bit-identical; NCX_GDP_FUSE=0 = unfused launches)
    static const bool gdp_fuse = !std::getenv("NCX_GDP_FUSE") || std::atoi(std::getenv("NCX_GDP_FUSE")) != 0;
#if defined(STRATA_USE_HIP)
    if (gdp_fuse && T >= 1 && T <= 8 && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)state.ssm & 15u) == 0u) &&
        (((uintptr_t)d_gdp_fused | (uintptr_t)d_gdp_onorm) & 3u) == 0u) {
        ncx::launch_gdp_fused(d_gdp_fused, T, state.q_conv, g.conv_w, state.k_conv, g.conv_w + (size_t)DQ * 4, state.v_conv, g.conv_w + (size_t)(DQ + DK) * 4,
                              g.A_log, g.dt_bias, state.ssm, g.o_norm, d_gdp_onorm, GDP_HEADS, -1e30f, EPS,
                              rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr, rec ? g.v_hist : nullptr, rec ? g.ssm_hist : nullptr, st);
        pmark("g_fused");
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
#endif
    static const bool no_wy = std::getenv("NCX_NO_WY") != nullptr;  // nc-fastmtp: deterministic prefill for the identity tests
    static const bool gdp_fast = !std::getenv("NCX_GDP_FAST") || std::atoi(std::getenv("NCX_GDP_FAST")) != 0;
    static const bool gdp_fast_pp = std::getenv("NCX_GDP_FAST_PP") && std::atoi(std::getenv("NCX_GDP_FAST_PP")) != 0;
    if (gdp_fast && !pp_on && T > 1 && !rec && !sub_cb && !no_wy && !fused_in && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3) {
        ncx::launch_gdp_prefill_fused(fdst, state.q_conv, state.k_conv, state.v_conv, g.conv_w, g.A_log, g.dt_bias,
                                      state.ssm, g.o_norm, d_gdp_o, odst, d_gdp_wy, gdp_wy_bytes,
                                      T, GDP_HEADS, -1e30f, EPS, st);
        pmark("g_fast_pp");
        if (skip_wo) return;
        qlin(g.wo, odst, T, d_mixer);
        return;
    }
    if (gdp_fast_pp && gdp_fast && pp_on && T > 1 && !rec && !sub_cb && !no_wy && fused_in && onorm_out && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3) {
        // Super-batched GDP: fused_in is consumed in place; land onorm in the private T-wide scratch and
        // copy it to the caller's compact accumulation slot so it cannot race the fused row reads.
        ncx::launch_gdp_prefill_fused(fdst, state.q_conv, state.k_conv, state.v_conv, g.conv_w, g.A_log, g.dt_bias,
                                      state.ssm, g.o_norm, d_gdp_o, d_gdp_onorm, d_gdp_wy, gdp_wy_bytes,
                                      T, GDP_HEADS, -1e30f, EPS, st);
        if (d_gdp_onorm != odst) CK(cudaMemcpyAsync(odst, d_gdp_onorm, (size_t)T * DG * sizeof(bf16), cudaMemcpyDeviceToDevice, st));
        pmark("g_fast_pp");
        if (skip_wo) return;
        qlin(g.wo, odst, T, d_mixer);
        return;
    }
    const bool use_wy = (T >= 32) && !rec && !no_wy && acfg.gdp_wy && d_gdp_wy != nullptr;
    static const bool gdp_fused_in_env = std::getenv("NCX_GDP_FUSED_IN") && std::atoi(std::getenv("NCX_GDP_FUSED_IN")) != 0;
    const bool gdp_use_fused_in = gdp_fused_in_env && T > 1 && !rec && use_wy && (DQ == 3072 && DK == 9216 && DV == 4608 && DG == 1536 && DD == 24 && DB == 72);
    const bf16 *pq = d_gdp_q, *pk = d_gdp_k, *pv = d_gdp_v, *pg = d_gdp_gate, *pd = d_gdp_decay, *pb = d_gdp_beta;
    if (T == 1) {
        pq = fdst;
        pk = pq + DQ;
        pv = pk + DK;
        pg = pv + DV;
        pd = pg + DG;
        pb = pd + DD;
    } else {
        if (!gdp_use_fused_in) {
            if (!d_gdp_q || !d_gdp_k || !d_gdp_v || !d_gdp_gate || !d_gdp_decay || !d_gdp_beta) {
                std::fprintf(stderr, "[ncx] FATAL: GDP split scratch unavailable for T=%d (pp_on=%d)\n", T, pp_on ? 1 : 0);
                std::exit(2);
            }
            nc_split_6_bf16(fdst, d_gdp_q, DQ, d_gdp_k, DK, d_gdp_v, DV, d_gdp_gate, DG, d_gdp_decay, DD, d_gdp_beta, DB, T, st);
        }
    }
#if !defined(STRATA_USE_HIP)
    if (gdp_fuse && T == 1 && !rec && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)state.ssm & 15u) == 0u) &&
        (((uintptr_t)pq | (uintptr_t)pk | (uintptr_t)pv | (uintptr_t)pg | (uintptr_t)odst) & 3u) == 0u) {
        nc_gdp_t1_fused(pq, state.q_conv, g.conv_w, pk, state.k_conv, g.conv_w + (size_t)DQ * 4, pv, state.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, pd, pb, g.A_log,
                        g.dt_bias, state.ssm, pg, g.o_norm, odst, GDP_HEADS, -1e30f, EPS, st);
        pmark("g_fused");
        if (skip_wo) return;
        qlin(g.wo, odst, T, d_mixer);
        return;
    }
#endif
    if (!d_gdp_qc || !d_gdp_kc || !d_gdp_vc) {
        std::fprintf(stderr, "[ncx] FATAL: GDP conv scratch unavailable for T=%d (pp_on=%d)\n", T, pp_on ? 1 : 0);
        std::exit(2);
    }
    if (gdp_use_fused_in) {
        nc_gdp_conv1d_silu_qkv_fusedin(fdst, d_gdp_qc, state.q_conv, g.conv_w, DQ,
                                       d_gdp_kc, state.k_conv, g.conv_w + (size_t)DQ * 4, DK,
                                       d_gdp_vc, state.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, DV, T, st);
    } else {
        nc_gdp_conv1d_silu_qkv(pq, d_gdp_qc, state.q_conv, g.conv_w, DQ, pk, d_gdp_kc, state.k_conv, g.conv_w + (size_t)DQ * 4, DK, pv, d_gdp_vc,
                               state.v_conv, g.conv_w + (size_t)(DQ + DK) * 4, DV, T, st, rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr,
                               rec ? g.v_hist : nullptr);
    }
    pmark("g_conv");
    dbg_sum("q_conv_out_last", d_gdp_qc + (size_t)(T - 1) * DQ, DQ);
    dbg_sum("k_conv_out_last", d_gdp_kc + (size_t)(T - 1) * DK, DK);
    dbg_sum("v_conv_out_last", d_gdp_vc + (size_t)(T - 1) * DV, DV);
    if (!use_wy || !nc_gdp_wy_prefill(cb, d_gdp_wy, gdp_wy_bytes, d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, state.ssm,
                                      d_gdp_o, T, GDP_HEADS, -1e30f, st, false, false,
                                      gdp_use_fused_in ? fdst : nullptr, gdp_use_fused_in ? 18528 : 0)) {
        nc_gdp_recurrence(d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, state.ssm, d_gdp_o, T, GDP_HEADS, GDP_QK, GDP_V, GDP_HH,
                          -1e30f, st, rec ? g.ssm_hist : nullptr, false, false);
    }
    pmark("g_rec");
    dbg_sum("gdp_o_last", d_gdp_o + (size_t)(T - 1) * DG, DG);
    dbg_state();
    if (gdp_use_fused_in) {
        nc_gdp_o_norm_gated_fusedin(d_gdp_o, fdst, g.o_norm, odst, T, GDP_HEADS, EPS, st);
    } else {
        nc_gdp_o_norm_gated(d_gdp_o, pg, g.o_norm, odst, T, GDP_HEADS, GDP_V, EPS, st);
    }
    pmark("g_onorm");
    if (skip_wo) return;
    qlin(g.wo, odst, T, d_mixer);
}

void Engine::run_dsa(Dsa& d, int p0, int T, bool skip_wo) {
    qlin(d.wq, d_normed, T, d_dsa_q);
    bf16_linear(d_normed, d.wk, d_dsa_k, T, ATT_HD, H);
    bf16_linear(d_normed, d.wv, d_dsa_v, T, ATT_HD, H);
    bf16_linear(d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H);
    nc_layernorm_bf16(d_idx_k, d.kn_w, d.kn_b, d_idx_kn, T, IDX_HD, DSA_EPS, st);
    // The indexer projections depend only on the input row. Project the compact
    // batch once if any sequence needs sparse attention, ignoring dense rows below.
    const bool sparse = batch_decode
        ? std::any_of(row_pos, row_pos + T, [](int pos) { return pos >= DSA_TOPK; })
        : p0 + T > DSA_TOPK;
    if (sparse) {
        bf16_linear(d_normed, d.idx_wp, d_idx_w, T, IDX_HEADS, H);
        nc_layernorm_bf16(d_normed, d.qn_w, d.qn_b, d_idx_qin, T, H, DSA_EPS, st);
        bf16_linear(d_idx_qin, d.idx_wq_b, d_idx_q, T, IDX_HEADS * IDX_HD, H);
    }
    if (batch_decode) {
        for (int r = 0; r < T; ++r) attend(d, d.cache(row_slot[r]), row_pos[r], 1, r);
    } else {
        attend(d, d.cache(prefill_slot), p0, T, 0);
    }
    if (!skip_wo) qlin(d.wo, d_dsa_o, T, d_mixer);
}

// The cache, position and sparse selection belong to one sequence. Scratch is reused in stream order.
void Engine::attend(Dsa& d, DsaCache& cache, int p0, int T, int row) {
    const bf16* idx_q = d_idx_q + (size_t)row * IDX_HEADS * IDX_HD;
    const bf16* idx_w = d_idx_w + (size_t)row * IDX_HEADS;
    bf16* query = d_dsa_q + row * ATT_HEADS * ATT_HD;
    bf16* output = d_dsa_o + row * ATT_HEADS * ATT_HD;
    nc_kv_cache_append(d_dsa_k + row * ATT_HD, d_dsa_v + row * ATT_HD, cache.kc, cache.vc, p0, T, ATT_HD, st, kv_type);
    nc_idx_k_cache_append(d_idx_kn + row * IDX_HD, cache.ikc, p0, T, IDX_HD, st);
    const int32_t* sparse = nullptr;
    if (p0 + T > DSA_TOPK) {
        static const bool topk_fast = !std::getenv("NCX_TOPK_FAST") || std::atoi(std::getenv("NCX_TOPK_FAST")) != 0;
        const bool det_topk = topk_fast || (p0 + T <= 8192);
        const int base_tile = idx_tile();
        int dyn_tile = base_tile;
        if (idx_scores_elems > 0 && p0 + T > 0) {
            const size_t fit = idx_scores_elems / (size_t)(p0 + T);
            dyn_tile = std::max(base_tile, (int)std::min<size_t>((size_t)T, fit));
            if (dyn_tile > base_tile && dyn_tile >= 32) dyn_tile = std::max(base_tile, dyn_tile & ~31);
        }
        static const bool idx_fast = !std::getenv("NCX_IDX_FAST") || std::atoi(std::getenv("NCX_IDX_FAST")) != 0;
        const int smv = nc_device_sm_version(0);
        for (int t0 = 0; t0 < T; t0 += dyn_tile) {
            const int tc = std::min(dyn_tile, T - t0);
            const bool did_fast_idx = det_topk && idx_fast &&
                ncx::launch_dsa_indexer_scores_fast(idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, idx_w + (size_t)t0 * IDX_HEADS,
                                                    cache.ikc, d_idx_scores, p0 + t0, tc, IDX_HEADS, IDX_HD, smv, st);
            if (!did_fast_idx) {
                nc_dsa_indexer_topk(idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, idx_w + (size_t)t0 * IDX_HEADS, cache.ikc, d_idx_scores,
                                    d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                    smv >= 80, det_topk);
            }
            if (det_topk) {
                if (topk_fast && T <= 32 && ncx::launch_topk_par(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK,
                                                                 d_idx_topk_scratch, idx_topk_scratch_words, st)) {}
                else if (topk_fast) ncx::launch_topk_det_fast(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
                else ncx::launch_topk_det(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
            }
        }
        if (!det_topk) ncx::launch_sort_topk_rows(d_idx_topk, T, DSA_TOPK, st);
        sparse = d_idx_topk;
    }
    pmark("dsa_idx");
    if (sub_cb) { sub_cb("dsa_q", query, (size_t)T * ATT_HEADS * ATT_HD * 2); sub_cb("idx_scoresW", idx_w, (size_t)T * IDX_HEADS * 2); if (sparse) { sub_cb("idx_topk", d_idx_topk, (size_t)T * DSA_TOPK * 4); } }
    static const bool mqa_wr = !std::getenv("NCX_MQA_WR") || std::atoi(std::getenv("NCX_MQA_WR")) != 0;
    if (!(mqa_wr && kv_type == NcKvType::BF16 && T > 8 && ncx::launch_mqa_prefill_whole_row(query, (const bf16*)cache.kc, (const bf16*)cache.vc, sparse, DSA_TOPK, output, p0, T, ATT_HEADS, nc_device_sm_version(0), st))) {
        const size_t need_split_slots = (T <= 8) ? (size_t)T * 32 : ((T <= 16 && p0 + T >= 512) ? (size_t)T * 4 : (size_t)T);
        if (!d_split_o || !d_split_ml || need_split_slots > split_slots_cap) {
            std::fprintf(stderr, "[ncx] FATAL: MQA fallback split scratch insufficient (T=%d, p0=%d, pp_on=%d, need=%zu, cap=%zu, ptrs=%p/%p)\n",
                         T, p0, pp_on ? 1 : 0, need_split_slots, split_slots_cap, (void*)d_split_o, (void*)d_split_ml);
            std::exit(2);
        }
        nc_mqa_attention(query, cache.kc, cache.vc, sparse, DSA_TOPK, output, d_split_o, d_split_ml, p0, T, ATT_HEADS, ATT_HD, st, nullptr,
                         kv_type, nc_device_sm_version(0) >= 80);
    }
    pmark("dsa_mqa");
    if (sub_cb) sub_cb("dsa_o", output, (size_t)T * ATT_HEADS * ATT_HD * 2);
}

void Engine::forward(const int* ids, int T) {
    if (pp_on && T <= 8) pp_end();  // decode steps / verify windows run on the captured graphs of the small scratch
    ++promo_gen;
    if (T > (pp_on ? Tcap : Tmax) || pos + T > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits (pp_on=%d Tcap=%d Tmax=%d max_ctx=%d)\n", T, pos, pp_on ? 1 : 0, Tcap, Tmax, max_ctx); std::fflush(stderr); std::exit(4); }
    const double th_fwd0 = now_s();
    static const bool fwd_time = std::getenv("NCX_FWD_TIME") != nullptr;
    static cudaEvent_t ea = nullptr, eb = nullptr;
    if (fwd_time && T == 1) { if (!ea) { cudaEventCreate(&ea); cudaEventCreate(&eb); } cudaEventRecord(ea, st); }
    if (kv_elastic && !batch_decode) {
        if (!ensure_kv_for(pos + T)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + T); std::exit(5); }
    }
    pmark("start");
    kv_ensure(pos + T);
    if (peer) peer->begin_token(T, CLAMP);  // direct mode: the peer card runs the whole step as one graph, handshakes by mailbox
    embed_rows(ids, T);
    nc_embed_to_wide_streams(d_emb, d_streams, T, H, R, st);
    int bi = 0;
    static const int dbgp = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes: 4 = no GDP layers, 8 = no shared experts, 16 = no router/down/up of the routed branch
    static const int wstep_env = std::getenv("NCX_WIDE_STEP") ? std::atoi(std::getenv("NCX_WIDE_STEP")) : -1;
    const bool wstep_on = (wstep_env >= 0) ? (wstep_env != 0) : !pack.is_gguf;
    const bool use_wstep = wstep_on && T <= 8 && R == 3 && (H & 3) == 0 && taps_dir.empty() && !tap_cb && !sub_cb && !fuse_decode_ok(T) && dbgp == 0 && !spec_on;
    struct PendingWrite {
        const bf16* u0 = nullptr;
        const bf16* u1 = nullptr;
        const float* wp = nullptr;
        const float* rp = nullptr;
    } pw;
    auto pending_after = [&](const Layer& l) -> PendingWrite {
        if (l.ffn == 2) return {d_routed_out, d_shared_out, l.f_write, l.f_ret};
        if (l.ffn == 1) return {d_ffn_out, nullptr, l.f_write, l.f_ret};
        if (l.mixer != 0) return {d_mixer, nullptr, l.a_write, l.a_ret};
        return {};
    };
    auto flush_wstep = [&](const float* rp0, const bf16* nw0, bf16* out0,
                           const float* rp1, const bf16* nw1, bf16* out1) {
        ncx::launch_wide_step(d_streams, pw.u0, pw.u1, pw.wp, pw.rp, MAX_FORGET,
                              rp0, nw0, out0, rp1, nw1, out1, T, H, EPS, st, pack.is_gguf);
        pw = {};
    };
    bool rd_wait = false;
    bool normed_ready = false;
    bool ffn_in_ready = false;
    auto mixer_body = [&](Layer& l, bool fuse_ffn_read) {
        if ((dbgp & 4) && l.mixer == 1) return;
        if (!normed_ready) nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr);
        if (l.mixer == 1) run_gdp(l, T, true);
        else run_dsa(l.dsa, pos, T, true);
        if (rd_wait) CK(cudaStreamWaitEvent(st, ev_rd, 0));  // the routed branch has finished reading the streams
        const QLin& wo = (l.mixer == 1) ? l.gdp.wo : l.dsa.wo;
        bf16* m_in = (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o);
        if (use_wstep && fuse_ffn_read) {
            qlin(wo, m_in, T, d_mixer);
            ncx::launch_wide_step(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET,
                                  l.f_read, l.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr, T, H, EPS, st, pack.is_gguf);
            ffn_in_ready = true;
        } else if (use_wstep && l.ffn == 0) {
            qlin(wo, m_in, T, d_mixer);
            pw = {d_mixer, nullptr, l.a_write, l.a_ret};
        } else {
            qlin_write(wo, m_in, T, false, l.a_write, l.a_ret, d_mixer, nullptr);
        }
        pmark(l.mixer == 1 ? "mixer_gdp" : "mixer_dsa");
        if (sub_cb) { sub_cb("normed", d_normed, (size_t)T * H * 2); sub_cb("mixer", d_mixer, (size_t)T * H * 2); }
    };
    // sp-mega: the shared expert depends on the mixer only (it reads the POST-mixer stream); the routed output joins it in the final write.
    // With the mixer on the second stream, the shared expert chain runs there right behind it and beside the routed branch; the write
    // (routed + shared, the same nc_wide_write call the unfused qlin_write makes) follows the join. NCX_SH_EARLY=0 turns it off.
    static const bool sh_early_on = std::getenv("NCX_SH_EARLY") ? std::atoi(std::getenv("NCX_SH_EARLY")) != 0 : NCX_MEGA_DEFAULT;
    bool sh_early_done = false;
    static const bool down_par_on = std::getenv("NCX_DOWN_PAR") ? std::atoi(std::getenv("NCX_DOWN_PAR")) != 0 : NCX_MEGA_DEFAULT;
    auto shared_early = [&](Layer& l) {
        if (!sh_early_on || fuse_decode_ok(T) || (dbgp & 8)) return;
        if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
        qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
        qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out);
        sh_early_done = true;
    };
    static const bool ht_on = std::getenv("NCX_HT") != nullptr;
    static double ht_acc[8] = {};
    static long ht_cnt = 0;
    double ht_t[8] = {};
    auto hts = [&](int i) { if (ht_on && T == 1) ht_t[i] = now_s(); };
    auto tl = [&](const Layer& l, int i) {
        if (!tl_on || T != 1) return;
        const size_t li = (size_t)(&l - L.data());
        if (tl_ev.empty()) { tl_ev.resize(L.size() * 4); for (auto& e : tl_ev) CK(cudaEventCreate(&e)); tl_rec.assign(L.size(), 0); }
        CK(cudaEventRecord(tl_ev[li * 4 + (size_t)i], st));
        tl_rec[li] = 1;
    };
    auto moe_tail = [&](Layer& l, bool fr_) {
        if (fr_) nc_rmsnorm_up_fused(d_zroute, l.latent_norm, l.up, d_routed_out, H, EPS, st);
        else if (!(dbgp & 16)) {
            nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
            bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
        }
    };
    const bool direct_pin_ok = tier.direct_pin && T <= 8 && !pp_on && !peer && taps_dir.empty() && !sub_cb;
    auto run_layer = [&](Layer& l) {
        hts(0);
        sh_early_done = false;
        normed_ready = false;
        ffn_in_ready = false;
        // nc-fastmtp: the routed experts read the PRE-mixer residual (ShortcutMoE), so a decode window runs the mixer on a second stream
        // beside the router / host id round trip / experts / up projection (BW-big entry of the arch table; NCX_OVERLAP=0 turns it off)
        const bool ov = l.ffn == 2 && l.mixer && acfg.shortcut_overlap && st2 && T <= 8 && !prof && !sub_cb && !peer && ((!tier.full && !direct_pin_ok) || overlap_in_graphs);
        const bool defer_pool = l.ffn == 2 && !tier.full && !direct_pin_ok && pool_overlap && !ov && (T <= 8 || (pp_defer && pp_cls_ok("NCX_PP_DEFER") && (std::getenv("NCX_PP_DEFER") || (double)arch.vram_bytes >= 7.5 * 1073741824.0))) && taps_dir.empty() && !sub_cb && !peer;
        const bool spec_tail = spec_on && ov && !tier.full && !direct_pin_ok && early_on && d_tab_all && taps_dir.empty();
        const bool fuse_mix_ffn = use_wstep && l.mixer != 0 && ((ov && sh_early_on) || (!ov && (l.ffn == 1 || l.ffn == 2)));
        // sp-trunk: L2 warm-up of the next layer's weights on a side stream (decode only), joined at the end of this layer
        const bool pfw = use_pf && T == 1 && !prof && !sub_cb && !peer;
        if (pfw) {
            CK(cudaEventRecord(ev_pf, st));
            CK(cudaStreamWaitEvent(stp, ev_pf, 0));
            const size_t li = (size_t)(&l - L.data());
            const int pfm = pf_mode;  // mode 3 / 0.22 blocks per SM in both memory modes (pool proxy, PRO 6000 at a 30 GiB cap: b32 195.2, b37 204.0, b41 203.7, b48 198.0, mode 2 b48 198.2, PF off 182.5)
            const int pfb = pf_blocks;
            // pf_mode bits: 1 = this layer's shared expert (needed after the mixer + routed chains, ~100 us from now, while the DRAM is idle),
            // 2 = the next GDP layer's input matrix + scales, 4 = the first 96 MiB of the LM head from the last layer, 16 = every range of the next layer
            // sp-mega: with the shared expert running right behind the mixer (NCX_SH_EARLY) the layer-start warm-up of its weights (bit 1) hurts: the DRAM is busy with the w_in GEMV and the routed experts (PRO 6000: all steps on 201.5 tok/s with mode 3, 233.5 with mode 2)
            const bool sh_will_early = sh_early_on && ov && !fuse_decode_ok(T);
            auto pf_qlin = [&](const QLin& w, bool with_sc, size_t cap_bytes = 0) {
                auto go = [&](const void* p, size_t b) {
                    if (!p || !b) return;
                    if (cap_bytes && b > cap_bytes) b = cap_bytes;
                    ncx::launch_l2_prefetch(p, b, d_pf_sink, pfb, stp);
                };
                if (w.q) {
                    go(w.q, (size_t)w.N * w.K);
                    if (with_sc) go(w.sc, (size_t)w.N * w.K / 64 * 4);
                } else if (w.code == ncx::C_S4_K) {
                    go(w.raw, (size_t)w.N * w.K / 2);
                    if (with_sc) { go(w.sd, (size_t)w.N * w.K / 256 * 2); go(w.su, (size_t)w.N * w.K / 256 * 4); }
                } else if (w.code == ncx::C_S3_K) {
                    go(w.raw, (size_t)w.N * w.K / 4);
                    go(w.hi, (size_t)w.N * w.K / 8);
                    if (with_sc) { go(w.sd, (size_t)w.N * w.K / 256 * 2); go(w.su, (size_t)w.N * w.K / 256 * 4); }
                } else if (w.code == ncx::C_MXFP4) {
                    go(w.raw, (size_t)w.N * w.K / 2);
                    if (with_sc) go(w.hi, (size_t)w.N * w.K / 32);
                } else if (w.is_iq()) {
                    go(w.raw, (size_t)ncx::matrix_bytes(w.code, (uint64_t)w.N, (uint64_t)w.K));
                }
            };
            if ((pfm & 1) && l.ffn == 2 && !sh_will_early) {
                pf_qlin(l.sh_w1, false);
                pf_qlin(l.sh_w2, false);
            }
            if ((pfm & 2) && li + 1 < L.size() && L[li + 1].mixer == 1) {
                if (L[li + 1].gdp.split_in) {
                    for (int pi = 0; pi < 4; ++pi) pf_qlin(L[li + 1].gdp.w_in_parts[pi], false);
                } else {
                    pf_qlin(L[li + 1].gdp.w_in, true);
                }
            }
            if ((pfm & 4) && li + 1 == L.size()) pf_qlin(lm_head, false, (size_t)96 << 20);
            if ((pfm & 8) && li + 1 < L.size())  // the small matrices of the next layer (wo, router gate, down, up: < 8 MiB each)
                for (auto& r : L[li + 1].pf) if (r.second < ((size_t)8 << 20)) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            if ((pfm & 16) && li + 1 < L.size())
                for (auto& r : L[li + 1].pf) if (r.second >= pf_min) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            CK(cudaEventRecord(ev_pfj, stp));
        }
        // shortcut-MoE routed branch reads the PRE-mixer residual
        bool fr = false, dpar = false;
        if (l.ffn == 2) {
            pmark("pre");
            fr = fuse_decode_ok(T) && !(dbgp & 16);
            if (fr) {  // wide read + norm + router GEMV + down GEMV in one launch (T == 1)
                if (ov) { CK(cudaEventRecord(ev_fork, st)); tl(l, 0); }
                nc_route_down_fused(d_streams, l.sc_read, l.sc_norm, l.gate, l.down, d_router, d_latent, NEXP, LAT, EPS, st);
                if (ov) {
                    CK(cudaEventRecord(ev_rd, st));
                    if (!spec_tail) {  // spec_tail: the mixer is queued after the routed chain (below), so the GPU starts the routed chain without waiting for the host to launch the mixer
                        std::swap(st, st2);
                        CK(cudaStreamWaitEvent(st, ev_fork, 0));
                        rd_wait = true;
                        mixer_body(l, false); shared_early(l);
                        rd_wait = false;
                        CK(cudaEventRecord(ev_join, st));
                        tl(l, 1);
                        std::swap(st, st2);
                    }
                }
                nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            } else {
            if (use_wstep) {
                if (l.mixer != 0) {
                    flush_wstep(l.sc_read, l.sc_norm, d_shortcut, l.a_read, l.attn_norm, d_normed);
                    normed_ready = true;
                } else {
                    flush_wstep(l.sc_read, l.sc_norm, d_shortcut, nullptr, nullptr, nullptr);
                }
            } else {
                nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, pack.is_gguf, nullptr);
            }
            if (ov && down_par_on && !(dbgp & 16)) {  // sp-mega: the latent down projection only needs the shortcut: run it beside the router gate + top-k
                dpar = true;
                CK(cudaEventRecord(ev_da, st));
                std::swap(st, st3);
                CK(cudaStreamWaitEvent(st, ev_da, 0));
                bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
                CK(cudaEventRecord(ev_db, st));
                std::swap(st, st3);
            }
            if (ov) {
                CK(cudaEventRecord(ev_fork, st));
                tl(l, 0);
                if (!spec_tail) {
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    mixer_body(l, fuse_mix_ffn); shared_early(l);
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
            }
            if (!(dbgp & 16)) {
            bf16_linear(d_shortcut, l.gate, d_router, T, NEXP, H);
            nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            }
            }
            pmark("moe_router");
            if (sub_cb) { sub_cb("shortcut", d_shortcut, (size_t)T * H * 2); sub_cb("router_f32", d_router, (size_t)T * NEXP * 4); sub_cb("topk_ids", d_topk_ids, (size_t)T * TOPK * 4); sub_cb("topk_wts", d_topk_wts, (size_t)T * TOPK * 4); }
            if (dpar) CK(cudaStreamWaitEvent(st, ev_db, 0));
            else if (!fr && !(dbgp & 16)) bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
            if (peer) {
                peer->dispatch(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, st);  // GPU1 starts now, finish() below joins it
                if (!tier.full) run_moe_pool(l, T);
                else peer->run_local(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, d_e8p, xs, st);
            } else if (tier.full || direct_pin_ok) {
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes only (wrong tokens): 1 = no routed experts, 2 = no LM head
                if (!(dbg_skip & 1)) {
#if defined(STRATA_USE_HIP)
                if (pack.is_gguf) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
                }
#endif
                ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                           d_zroute, st);
                }
            } else if (defer_pool) {
                run_moe_pool(l, T, 1);
                hts(1);
            } else if (spec_tail) {
                // sp-moe: the routed tail (combine, norm, up projection) is queued right behind the early expert launch, BEFORE the host has looked at the ids; a layer whose ids
                // show a miss repeats combine + tail after the miss work. The mixer runs on the 2nd stream meanwhile, so the routed chain is no longer the critical path.
                run_moe_pool(l, T, 4);
                moe_tail(l, fr);
                {  // the mixer, on the 2nd stream, queued only now
                    std::swap(st, st2);
                    CK(cudaStreamWaitEvent(st, ev_fork, 0));
                    if (fr) rd_wait = true;
                    mixer_body(l, false); shared_early(l);
                    rd_wait = false;
                    CK(cudaEventRecord(ev_join, st));
                    tl(l, 1);
                    std::swap(st, st2);
                }
                run_moe_pool(l, T, 5);
                if (pp.redo) moe_tail(l, fr);
            } else {
                run_moe_pool(l, T);
            }
            if (!defer_pool) {
                pmark("moe_experts");
                if (sub_cb && !peer_pool) { sub_cb("latent", d_latent, (size_t)T * LAT * 2); sub_cb("zroute", d_zroute, (size_t)T * LAT * 2); }
                if (!peer && !spec_tail) moe_tail(l, fr);  // peer mode joins GPU1 after the mixer and the shared expert (below) so the two overlap
                pmark("moe_norm_up");
                if (sub_cb && !peer_pool) sub_cb("routed_out", d_routed_out, (size_t)T * H * 2);
            }
        } else if (use_wstep) {
            if (l.mixer != 0) {
                flush_wstep(l.a_read, l.attn_norm, d_normed, nullptr, nullptr, nullptr);
                normed_ready = true;
            } else if (l.ffn == 1) {
                flush_wstep(l.f_read, l.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr);
                ffn_in_ready = true;
            }
        }
        if (ov) tl(l, 2);
        if (ov) CK(cudaStreamWaitEvent(st, ev_join, 0));
        else if (l.mixer) mixer_body(l, fuse_mix_ffn);
        hts(2);
        if (l.ffn == 1) {
            if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter);
            const bool fuse_dact = (T <= 8 && !l.d_w2.bf && !sub_cb);
            if (!fuse_dact) nc_clamped_relu2_inplace(d_dense_inter, (int64_t)T * 12288, CLAMP, st);
            if (use_wstep) {
                if (fuse_dact) qlin_act(l.d_w2, d_dense_inter, T, d_ffn_out);
                else qlin(l.d_w2, d_dense_inter, T, d_ffn_out);
                pw = {d_ffn_out, nullptr, l.f_write, l.f_ret};
            } else {
                qlin_write(l.d_w2, d_dense_inter, T, fuse_dact, l.f_write, l.f_ret, d_ffn_out, nullptr);
            }
        } else if (l.ffn == 2 && sh_early_done) {
            if (use_wstep) pw = {d_routed_out, d_shared_out, l.f_write, l.f_ret};
            else nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
            hts(3);
        } else if (l.ffn == 2) {
            if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
            if (!(dbgp & 8)) qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
            if (sub_cb) { sub_cb("ffn_in", d_ffn_in, (size_t)T * H * 2); sub_cb("shared_inter", d_shared_inter, (size_t)T * IDIM * 2); }
            const bool late_write = defer_pool || peer || use_wstep;  // the routed output is produced after the shared expert (or deferred via wide_step)
            if (late_write) { if (!(dbgp & 8)) qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out); }
            else qlin_write(l.sh_w2, d_shared_inter, T, true, l.f_write, l.f_ret, d_shared_out, d_routed_out);
            hts(3);
            if (defer_pool) {  // routed tail: the copies issued before the mixer have had the mixer + shared expert to finish
                run_moe_pool(l, T, 3);  // wait for the router ids (the mixer + shared expert are queued), classify, start the copies / CPU experts
                hts(4);
                if (T <= 8) run_moe_pool(l, T, 2);  // one launch of the resident + promoted experts after the copies, CPU experts, combine (a prefill chunk did all of it in phase 3)
                hts(5);
                pmark("moe_experts");
                nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
                pmark("moe_norm_up");
            }
            if (peer) {
                peer->finish(l.moe_slot, T, d_topk_ids, d_topk_wts, xs, d_zroute, st);
                nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
                if (sub_cb && peer_pool) {
                    sub_cb("latent", d_latent, (size_t)T * LAT * 2);
                    sub_cb("zroute", d_zroute, (size_t)T * LAT * 2);
                    sub_cb("routed_out", d_routed_out, (size_t)T * H * 2);
                }
            }
            if (use_wstep) pw = {d_routed_out, d_shared_out, l.f_write, l.f_ret};
            else if (late_write) nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
        }
        pmark(l.ffn == 1 ? "ffn_dense" : (l.ffn == 2 ? "ffn_moe_rest" : "other"));
        hts(6);
        if (ht_on && T == 1 && l.ffn == 2 && defer_pool) {
            ht_acc[0] += ht_t[1] - ht_t[0]; ht_acc[1] += ht_t[2] - ht_t[1]; ht_acc[2] += ht_t[3] - ht_t[2]; ht_acc[3] += ht_t[4] - ht_t[3];
            ht_acc[4] += ht_t[5] - ht_t[4]; ht_acc[5] += ht_t[6] - ht_t[5]; ++ht_cnt;
            if (ht_cnt % 1792 == 0) std::fprintf(stderr, "[ht] per MoE layer (us, host clock): start->pool1 %.0f, mixer enqueue %.0f, shared enqueue %.0f, wait+classify %.0f, phase2 launch %.0f, tail %.0f\n", 1e6 * ht_acc[0] / ht_cnt, 1e6 * ht_acc[1] / ht_cnt, 1e6 * ht_acc[2] / ht_cnt, 1e6 * ht_acc[3] / ht_cnt, 1e6 * ht_acc[4] / ht_cnt, 1e6 * ht_acc[5] / ht_cnt);
        }
        if (sub_cb && l.ffn == 2) sub_cb("shared_out", d_shared_out, (size_t)T * H * 2);
        if (ov) tl(l, 3);
        if (pfw) pf_pending = true;
    };
    // T <= graph_max_t decode in FULL or direct-mapped pinned RAM mode: position-independent runs of layers (everything
    // except DSA layers, whose kernels take KV position) are captured once as graphs and replayed with one launch per run.
    const bool graphs = use_graph && acfg.graphs && T <= acfg.graph_max_t && (tier.full || direct_pin_ok) && (!peer || peer->use_direct(T)) && taps_dir.empty() && !prof;
    const int nl = (int)L.size();
    for (int i = 0; i < nl;) {
        if (graphs && L[(size_t)i].mixer != 2) {
            int j = i;
            while (j < nl && L[(size_t)j].mixer != 2) ++j;
            const uint64_t key = ((uint64_t)i * 1000 + (uint64_t)j) * 64 + (uint64_t)T * 2 + (record_hist ? 1u : 0u);
            cudaGraphExec_t ge = nullptr;
            for (auto& g : seg_graphs) if (g.first == key) ge = g.second;
            if (!ge) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int k = i; k < j; ++k) run_layer(L[(size_t)k]);
                if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(key, ge);
            }
            CK(cudaGraphLaunch(ge, st));
            if (use_wstep) pw = pending_after(L[(size_t)(j - 1)]);
            bi += j - i;
            i = j;
            continue;
        }
#if defined(STRATA_USE_HIP)
        static const bool dsa_moe_graph_on = std::getenv("NCX_DSA_MOE_GRAPH") && std::atoi(std::getenv("NCX_DSA_MOE_GRAPH")) != 0;
        if (graphs && dsa_moe_graph_on && !peer && !acfg.shortcut_overlap && !use_pf && !fuse_decode_ok(T) && dbgp == 0 && !tap_cb && !sub_cb &&
            L[(size_t)i].mixer == 2 && L[(size_t)i].ffn == 2) {
            Layer& dl = L[(size_t)i];
            const uint64_t kpre = (1ull << 62) | ((uint64_t)i * 64 + (uint64_t)T * 2 + (record_hist ? 1u : 0u));
            const uint64_t kpost = (2ull << 62) | ((uint64_t)i * 64 + (uint64_t)T * 2 + (record_hist ? 1u : 0u));
            cudaGraphExec_t ge_pre = nullptr, ge_post = nullptr;
            for (auto& g : seg_graphs) {
                if (g.first == kpre) ge_pre = g.second;
                else if (g.first == kpost) ge_post = g.second;
            }
            if (!ge_pre) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                if (use_wstep) {
                    flush_wstep(dl.sc_read, dl.sc_norm, d_shortcut, dl.a_read, dl.attn_norm, d_normed);
                } else {
                    nc_wide_read_rmsnorm(d_streams, dl.sc_read, dl.sc_norm, d_shortcut, T, H, R, EPS, st, pack.is_gguf, nullptr);
                    nc_wide_read_rmsnorm(d_streams, dl.a_read, dl.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr);
                }
                bf16_linear(d_shortcut, dl.gate, d_router, T, NEXP, H);
                nc_moe_router_topk(d_router, dl.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
                bf16_linear(d_shortcut, dl.down, d_latent, T, LAT, H);
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;
                if (!(dbg_skip & 1)) {
                    if (pack.is_gguf) {
                        const auto& dm = h_tab_meta[(size_t)dl.moe_slot * NEXP];
                        ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
                    }
                    ncx::launch_routed_experts(d_exp + (size_t)dl.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                               d_zroute, st);
                }
                moe_tail(dl, false);
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge_pre, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(kpre, ge_pre);
            }
            CK(cudaGraphLaunch(ge_pre, st));
            pw = {};
            run_dsa(dl.dsa, pos, T, true);
            if (!ge_post) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                if (use_wstep) {
                    qlin(dl.dsa.wo, d_dsa_o, T, d_mixer);
                    ncx::launch_wide_step(d_streams, d_mixer, nullptr, dl.a_write, dl.a_ret, MAX_FORGET,
                                          dl.f_read, dl.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr, T, H, EPS, st, pack.is_gguf);
                } else {
                    qlin_write(dl.dsa.wo, d_dsa_o, T, false, dl.a_write, dl.a_ret, d_mixer, nullptr);
                    nc_wide_read_rmsnorm(d_streams, dl.f_read, dl.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
                }
                qlin(dl.sh_w1, d_ffn_in, T, d_shared_inter);
                if (use_wstep) {
                    qlin_act(dl.sh_w2, d_shared_inter, T, d_shared_out);
                } else {
                    qlin_write(dl.sh_w2, d_shared_inter, T, true, dl.f_write, dl.f_ret, d_shared_out, d_routed_out);
                }
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge_post, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(kpost, ge_post);
            }
            CK(cudaGraphLaunch(ge_post, st));
            if (use_wstep) pw = {d_routed_out, d_shared_out, dl.f_write, dl.f_ret};
            ++bi;
            ++i;
            continue;
        }
#endif
        run_layer(L[(size_t)i]);
        if (!taps_dir.empty() && pos == 0) {
            const int nt = std::min(T, 24);
            std::vector<float> h((size_t)nt * R * H);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), d_streams, h.size() * 4, cudaMemcpyDeviceToHost));
            char fn[512];
            std::snprintf(fn, sizeof fn, "%s/block_%02d.bin", taps_dir.c_str(), bi);
            FILE* f = std::fopen(fn, "wb");
            if (f) { std::fwrite(h.data(), 4, h.size(), f); std::fclose(f); }
            if (L[(size_t)i].mixer == 2) {  // KV rows of the DSA layers (debug: elastic vs plain KV)
                const Dsa& dd = L[(size_t)i].dsa;
                const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
                const struct { const void* p; size_t rb; const char* n; } kvs[] = {{dd.kc, kv_rb, "k"}, {dd.vc, kv_rb, "v"}, {dd.ikc, (size_t)IDX_HD * 2, "ik"}};
                for (const auto& kv : kvs) {
                    std::vector<uint8_t> hk((size_t)nt * kv.rb);
                    CK(cudaMemcpy(hk.data(), kv.p, hk.size(), cudaMemcpyDeviceToHost));
                    std::snprintf(fn, sizeof fn, "%s/kv_%02d_%s.bin", taps_dir.c_str(), bi, kv.n);
                    FILE* g = std::fopen(fn, "wb");
                    if (g) { std::fwrite(hk.data(), 1, hk.size(), g); std::fclose(g); }
                }
            }
        }
        if (tap_cb) tap_cb(bi, T);
        ++bi;
        cudaError_t e = cudaGetLastError();
#if defined(STRATA_USE_HIP)
        // hipBLASLt probes solutions it does not ship for the card ("Cannot find the function Cijk_...") and leaves hipErrorInvalidValue sticky in the
        // runtime; results are unaffected (checked by the golden run), so it is not a kernel failure. NCX_ERR_TRACE=1 names where it appears.
        if (e == cudaErrorInvalidValue) e = cudaSuccess;
#endif
        if (e != cudaSuccess) { std::fprintf(stderr, "CUDA error after block %d (lid %d): %s\n", bi - 1, L[(size_t)i].lid, cudaGetErrorString(e)); std::exit(5); }
        ++i;
    }
    if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
    if (use_wstep) flush_wstep(readout, final_norm, d_final_h, nullptr, nullptr, nullptr);
    else nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, pack.is_gguf, nullptr);
    pmark("lastnorm");
    pflush();
    pos += T;
    if (tl_on && T == 1 && !tl_ev.empty()) {
        CK(cudaStreamSynchronize(st));
        CK(cudaStreamSynchronize(st2));
        double mix = 0, rt = 0, tot = 0, mx = 0;
        int nlay = 0;
        for (size_t li = 0; li < L.size(); ++li) {
            if (!tl_rec[li]) continue;
            tl_rec[li] = 0;
            float a = 0, b = 0, c = 0;
            CK(cudaEventElapsedTime(&a, tl_ev[li * 4 + 0], tl_ev[li * 4 + 1]));
            CK(cudaEventElapsedTime(&b, tl_ev[li * 4 + 0], tl_ev[li * 4 + 2]));
            CK(cudaEventElapsedTime(&c, tl_ev[li * 4 + 0], tl_ev[li * 4 + 3]));
            mix += a; rt += b; tot += c; mx += std::max(a, b); ++nlay;
        }
        tl_acc[0] += mix; tl_acc[1] += rt; tl_acc[2] += tot; tl_acc[3] += mx; ++tl_n;
        if (tl_n % 64 == 0) std::fprintf(stderr, "[tl] per token over %d overlapped layers (ms): mixer chain %.3f, routed chain %.3f, max of the two %.3f, fork->layer end %.3f; the routed chain is exposed by %.3f ms (max - mixer)\n", nlay, tl_acc[0] / tl_n, tl_acc[1] / tl_n, tl_acc[3] / tl_n, tl_acc[2] / tl_n, (tl_acc[3] - tl_acc[0]) / tl_n);
    }
    if (fwd_time && T == 1) {
        static double acc = 0, gacc = 0;
        static int n = 0;
        cudaEventRecord(eb, st);
        const double th1 = now_s();
        cudaEventSynchronize(eb);
        float ms = 0;
        cudaEventElapsedTime(&ms, ea, eb);
        acc += th1 - th_fwd0;
        gacc += ms;
        if (++n % 64 == 0) std::fprintf(stderr, "[fwd-time] host enqueue %.3f ms, GPU0 forward span %.3f ms per T=1 step (%d steps)\n", 1e3 * acc / n, gacc / n, n);
    }
}

// logits of final-hidden rows [row0, row0+n) -> d_logits [n, VOCAB]
void Engine::logits(int row0, int n) {
    static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;
    if ((dbg_skip & 2) && n == 1) return;
    qlin_f32(lm_head, d_final_h + (size_t)row0 * H, n, d_logits);
}

#include "ncx_dmtp.inc"
#include "ncx_fastmtp.inc"
#include "ncx_fastmtp_prof.inc"
#include "ncx_fastmtp_ident2.inc"
#include "ncx_spec2.inc"
#include "ncx_spec2_cmd.inc"
#include "ncx_serve.inc"
#include "ncx_tkbench.inc"
#include "ncx_peer_engine.inc"

// ---------------------------------------------------------------------------------------------
void top64(const float* row, int* ids, float* vals, float* lse) {
    static thread_local std::vector<int> idx;
    idx.resize(VOCAB);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    std::sort(idx.begin(), idx.begin() + 64, [&](int a, int b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    for (int i = 0; i < 64; ++i) { ids[i] = idx[i]; vals[i] = row[idx[i]]; }
    double m = vals[0], s = 0;
    for (int i = 0; i < VOCAB; ++i) s += std::exp((double)row[i] - m);
    *lse = (float)(m + std::log(s));
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::atoi(tok.c_str()));
    return v;
}

// --info FILE [--kv]: what the pack is (section sizes, experts); --kv adds the manifest JSON (Section 0)
int cmd_info(const std::string& model, bool kv) {
    ncx::Pack p;
    std::string err;
    if (model.empty() || !p.open(model, err)) { std::fprintf(stderr, "info: %s\n", err.empty() ? "no pack given (--info FILE)" : err.c_str()); return 1; }
    std::printf("file:        %s\nformat:      NemoChonk .strata v3.1 (profile %u)\nsize:        %.2f GiB\n", model.c_str(), (unsigned)p.profile, p.size / 1073741824.0);
    for (int s = 0; s < 6; ++s) std::printf("section %d:   %.3f GiB\n", s, p.sec_len[s] / 1073741824.0);
    std::printf("tensors:     %zu\nmoe layers:  %zu\nexperts:     %d per layer (%zu slabs)\n", p.tensors.size(), p.moe_ids.size(), p.n_experts, p.experts.size());
    if (kv) std::printf("%s\n", p.manifest_text.c_str());
    return 0;
}

int cmd_s5check(const std::string& model) {
    ncx::Pack pk;
    std::string err;
    if (!pk.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    CK(cudaSetDevice(0));
    uint8_t* d_e8p = nullptr;
    CK(cudaMalloc(&d_e8p, 2048));
    if (pk.have_e8p) CK(cudaMemcpy(d_e8p, pk.e8p, 2048, cudaMemcpyHostToDevice));
    if (pk.s5.empty()) { std::printf("no Section 5 records\n"); return 1; }
    const float* x = (const float*)(pk.s5_blob + pk.s5_x_off);
    int bad = 0;
    for (auto& r : pk.s5) {
        const int n = r.n_elems;
        uint8_t* d_enc = nullptr;
        float* d_out = nullptr;
        CK(cudaMalloc(&d_enc, r.enc_bytes));
        CK(cudaMalloc(&d_out, (size_t)n * 4));
        CK(cudaMemcpy(d_enc, pk.s5_blob + r.enc_off, r.enc_bytes, cudaMemcpyHostToDevice));
        ncx::launch_decode_f32(r.code_id, d_enc, 1, n, false, d_e8p, d_out, 0);
        std::vector<float> dec((size_t)n);
        CK(cudaMemcpy(dec.data(), d_out, (size_t)n * 4, cudaMemcpyDeviceToHost));
        const uint16_t* ref16 = (const uint16_t*)(pk.s5_blob + r.dec_off);
        double maxd = 0, maxref = 0;
        for (int i = 0; i < n; ++i) {
            // fp16 -> float
            uint16_t h = ref16[i];
            uint32_t sgn = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023, bits;
            if (e == 0) { float f = std::ldexp((float)m, -24); std::memcpy(&bits, &f, 4); bits |= sgn; }
            else bits = sgn | ((e + 112) << 23) | (m << 13);
            float rf;
            std::memcpy(&rf, &bits, 4);
            maxd = std::max(maxd, (double)std::fabs(rf - dec[(size_t)i]));
            maxref = std::max(maxref, (double)std::fabs(rf));
        }
        double dot = 0, doth = 0;
        std::vector<float> xh(x, x + n);
        for (int cb2 = 0; cb2 < n; cb2 += 128) {
            for (int len = 1; len < 128; len <<= 1)
                for (int i = 0; i < 128; i += 2 * len)
                    for (int j = 0; j < len; ++j) {
                        float u = xh[cb2 + i + j], v = xh[cb2 + i + j + len];
                        xh[cb2 + i + j] = u + v;
                        xh[cb2 + i + j + len] = u - v;
                    }
            for (int i = 0; i < 128; ++i) xh[cb2 + i] *= 0.08838834764831845f;
        }
        for (int i = 0; i < n; ++i) { dot += (double)dec[(size_t)i] * x[i]; doth += (double)dec[(size_t)i] * xh[(size_t)i]; }
        const bool ok = maxd <= 2e-3 * std::max(1.0, maxref) && std::fabs(dot - r.dot_f32) < 5e-3 && std::fabs(doth - r.dot_fwht) < 5e-3;
        std::printf("%-7s code=%d n=%d max|dec-ref16|=%.3e (max|ref|=%.3f) dot=%.5f (want %.5f) dot_fwht=%.5f (want %.5f) %s\n", r.code.c_str(),
                    r.code_id, n, maxd, maxref, dot, r.dot_f32, doth, r.dot_fwht, ok ? "OK" : "MISMATCH");
        if (!ok) ++bad;
        cudaFree(d_enc);
        cudaFree(d_out);
    }
    std::printf("s5check: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

}  // namespace

#if defined(STRATA_USE_HIP)
__global__ void k_vmm_fill(uint32_t* p, size_t n, uint32_t tag) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = tag ^ (uint32_t)(i * 2654435761u);
}
static int ncx_vmmtest() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t bytes = 2u << 20;
    constexpr int NB = 6;
    ncx::ElasticBuf eb[NB];
    for (int i = 0; i < NB; ++i) {
        if (!eb[i].reserve(0, bytes) || !eb[i].ensure(bytes)) { std::printf("buffer %d: reserve/ensure failed\n", i); return 1; }
        std::printf("buffer %d base %p\n", i, (void*)eb[i].base());
    }
    std::printf("mapped; launching fill kernels\n");
    for (int i = 0; i < NB; ++i) k_vmm_fill<<<256, 256>>>((uint32_t*)eb[i].base(), bytes / 4, 0x1000u * (i + 1));
    CK(cudaDeviceSynchronize());
    std::printf("kernels done\n");
    int bad = 0;
    for (int i = 0; i < NB; ++i) {
        std::vector<uint32_t> h(bytes / 4);
        CK(cudaMemcpy(h.data(), eb[i].base(), bytes, cudaMemcpyDeviceToHost));
        size_t nbad = 0;
        for (size_t k = 0; k < h.size(); ++k) if (h[k] != ((0x1000u * (i + 1)) ^ (uint32_t)(k * 2654435761u))) ++nbad;
        std::printf("buffer %d: %zu of %zu words wrong after kernel fill + D2H copy\n", i, nbad, h.size());
        bad += nbad != 0;
    }
    uint32_t* pa = nullptr;
    CK(cudaMalloc(&pa, bytes));
    k_vmm_fill<<<256, 256>>>(pa, bytes / 4, 0x77u);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h(bytes / 4);
    CK(cudaMemcpy(h.data(), pa, bytes, cudaMemcpyDeviceToHost));
    size_t nbad = 0;
    for (size_t k = 0; k < h.size(); ++k) if (h[k] != (0x77u ^ (uint32_t)(k * 2654435761u))) ++nbad;
    std::printf("plain cudaMalloc: %zu wrong\n", nbad);
    std::printf(bad ? "VMMTEST FAIL\n" : "VMMTEST OK\n");
    return bad;
}
#endif

#include "ncx_pptest.inc"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx s5check|run|golden|dumptaps --model PACK ...\n"); return 1; }
    {   // host wake-up policy of the per-layer router sync (NCX_SCHED=auto|spin|yield|block; spin measured no faster on the 3090 box)
        const char* sv = std::getenv("NCX_SCHED");
        const std::string sm = sv ? sv : "auto";
        unsigned fl = cudaDeviceScheduleAuto;
        if (sm == "spin") fl = cudaDeviceScheduleSpin; else if (sm == "yield") fl = cudaDeviceScheduleYield; else if (sm == "block") fl = cudaDeviceScheduleBlockingSync;
        cudaSetDeviceFlags(fl);
    }
    int cpu_experts_arg = -1, prefix_cache_arg = 1, max_ckpts_arg = 12;
    int conv_cache_mib_arg = -1, conv_cache_slots_arg = 12, conv_cache_min_tokens_arg = 1024;  // P09: -1 = auto (40% of free RAM up to 8 GiB, smaller on UMA); --conversation-cache-mib 0 disables
    std::string predict_arg;
    int spec_arg = -1;
    bool no_mtp_arg = false, no_look_arg = false, no_pred_arg = false;
    // strata-nemochonk compatible entry points: --version, --info FILE [--kv], --serve (flags in any order)
    if (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v") {
#if defined(STRATA_USE_HIP)
        std::printf("strata-nemochonk %s (ncx runtime, NemoChonk .strata v3.1, HIP)\n", NCX_VERSION);
#else
        std::printf("strata-nemochonk %s (ncx runtime, NemoChonk .strata v3.1, CUDA)\n", NCX_VERSION);
#endif
        return 0;
    }
    int arg_start = 2;
    std::string cmd = argv[1];
    if (cmd.rfind("--", 0) == 0) {
        arg_start = 1;
        cmd = "";
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--serve") cmd = "serve";
            else if (std::string(argv[i]) == "--info" && cmd.empty()) cmd = "info";
        }
        if (cmd.empty()) { std::fprintf(stderr, "ncx: no command (use serve / --serve, --info FILE, --version)\n"); return 1; }
    }
    if (cmd == "pptest") return cmd_pptest();  // sp-pp-trunk: INT8 MMA trunk prefill GEMM unit test (no model)
    if (cmd == "gbench") return ncx::gemv_bench_main();  // trunk GEMV microbench (no model)
#if defined(STRATA_USE_HIP)
    if (cmd == "vmmtest") return ncx_vmmtest();  // elastic KV buffers: independence + kernel write / read-back
#endif
    std::string model, ids_s, prompts, out, taps, teacher_dir, dmtp_path, vision_pack, vision_mode = "auto", image_path, ids_file, gpu_ids_arg;
    bool info_kv = false;
    bool vision_gpu = false;
    bool kv_arg_set = false;
    NcKvType kv_arg = NcKvType::BF16;
    int gpus_arg = -1, slots = 1;
    int gen = 0, max_prompts = 1 << 30, ctx = 8192, tmax = -1, first = 0;
    bool tmax_arg_set = false;
    double vram_cap = 0, ram_gib_arg = -1, plan_total = 0, vram_cap1 = 0, peer_share0_arg = -1;
    int peer_dev_arg = -1;
    bool peer_staged_arg = false;
#if !defined(STRATA_USE_HIP)
    const char* pool_env = std::getenv("NCX_PEER_POOL");
    bool peer_pool_arg = pool_env && std::strcmp(pool_env, "1") == 0;
#endif
    for (int i = arg_start; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--model" || a == "--info") model = nx();
        else if (a == "--kv") {
            NcKvType parsed = NcKvType::BF16;
            if (i + 1 < argc && parse_kv_type_str(argv[i + 1], parsed)) {
                kv_arg = parsed;
                kv_arg_set = true;
                ++i;
            } else {
                info_kv = true;
            }
        }
        else if (a == "--parallel" || a == "--batch") {
            const auto n = nx();
            if (n.size() != 1 || n[0] < '1' || n[0] > '0' + NCX_MAX_SLOTS) {
                std::fprintf(stderr, "ncx: --parallel expects 1 to %d requests\n", NCX_MAX_SLOTS);
                return 2;
            }
            slots = n[0] - '0';
        }
        else if (a == "--gpus") gpus_arg = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") gpu_ids_arg = nx();
        else if (a == "--ids") ids_s = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--prompts") prompts = nx();
        else if (a == "--out") out = nx();
        else if (a == "--teacher-dir") teacher_dir = nx();
        else if (a == "--dmtp5") dmtp_path = nx();
        else if (a == "--cpu-experts") cpu_experts_arg = std::atoi(nx().c_str());
        else if (a == "--prefix-cache") prefix_cache_arg = std::atoi(nx().c_str());
        else if (a == "--max-ckpts") max_ckpts_arg = std::atoi(nx().c_str());
        else if (a == "--conversation-cache-mib") conv_cache_mib_arg = std::atoi(nx().c_str());
        else if (a == "--conversation-cache-slots") conv_cache_slots_arg = std::atoi(nx().c_str());
        else if (a == "--conversation-cache-min-tokens") conv_cache_min_tokens_arg = std::atoi(nx().c_str());
        else if (a == "--vision") vision_pack = nx();
        else if (a == "--vision-mode") vision_mode = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--ids-file") ids_file = nx();
        else if (a == "--taps") taps = nx();
        else if (a == "--max-prompts") max_prompts = std::atoi(nx().c_str());
        else if (a == "--first-prompt") first = std::atoi(nx().c_str());
        else if (a == "--ctx") ctx = std::atoi(nx().c_str());
        else if (a == "--tmax") { tmax = std::atoi(nx().c_str()); tmax_arg_set = true; }
        else if (a == "--vram-gib") vram_cap = std::atof(nx().c_str());
        else if (a == "--gpu-total-gib") plan_total = std::atof(nx().c_str());
        else if (a == "--ram-gib") ram_gib_arg = std::atof(nx().c_str());
        else if (a == "--vram-reserve-mib") g_vram_reserve_mib = std::atof(nx().c_str());
        else if (a == "--vram-reserve") g_vram_reserve_mib = std::atof(nx().c_str()) * 1024.0;
        else if (a == "--predict") predict_arg = nx();
        else if (a == "--spec") spec_arg = std::atoi(nx().c_str());
        else if (a == "--no-mtp") no_mtp_arg = true;
        else if (a == "--no-look") no_look_arg = true;
        else if (a == "--no-pred") no_pred_arg = true;
        else if (a == "--peer-device") peer_dev_arg = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_dev_arg = -2;
#if !defined(STRATA_USE_HIP)
        else if (a == "--peer-pool") peer_pool_arg = true;
#endif
        else if (a == "--peer-staged") peer_staged_arg = true;
        else if (a == "--peer-share0") peer_share0_arg = std::atof(nx().c_str());
        else if (a == "--vram-gib1") vram_cap1 = std::atof(nx().c_str());
    }
    if (!gpu_ids_arg.empty() || gpus_arg > 0) {
        std::vector<int> req_ids = gpu_ids_arg.empty() ? std::vector<int>{} : parse_ids(gpu_ids_arg);
        const int req_n = std::max(gpus_arg, (int)req_ids.size());
        if (req_n > 2) {
            std::fprintf(stderr,
                         "[ncx] error: --gpus %d / --gpu-ids '%s' requests %d GPUs, but the ncx runtime supports 1-2 GPUs "
                         "(--peer-auto / --peer-device / --peer-pool). Select 1-2 GPUs via CUDA_VISIBLE_DEVICES and --peer-auto.\n",
                         gpus_arg, gpu_ids_arg.c_str(), req_n);
            return 2;
        }
        if (req_n == 2 && peer_dev_arg == -1) {
            if (req_ids.size() == 2 && req_ids[0] == 0) peer_dev_arg = req_ids[1];
            else {
                peer_dev_arg = -2;
                if (!req_ids.empty() && req_ids[0] != 0)
                    std::fprintf(stderr, "[ncx] note: --gpu-ids '%s' mapped to --peer-auto (set CUDA_VISIBLE_DEVICES=%s to pin lead GPU order)\n",
                                 gpu_ids_arg.c_str(), gpu_ids_arg.c_str());
            }
        }
    }
    if (peer_dev_arg == -2) {  // --peer-auto: the next visible CUDA device (the primary is the first one CUDA lists = the fastest)
        int nd = 0;
        cudaGetDeviceCount(&nd);
        peer_dev_arg = nd >= 2 ? 1 : -1;
    }
    if (tmax <= 0) {
        ncx::ArchInfo ai0;
        tmax = 512;
        if (cudaSetDevice(0) == cudaSuccess && ncx::detect_arch(0, ai0)) { ncx::ArchConfig ac0 = ncx::arch_table(ai0.cls); ncx::arch_vram_rules(ac0, ai0, vram_cap); ncx::arch_apply_env(ac0); tmax = ac0.default_tmax; const double eff_v = vram_cap > 0 ? std::min((double)ai0.vram_bytes / 1073741824.0, vram_cap) : (double)ai0.vram_bytes / 1073741824.0; if (!std::getenv("NCX_TMAX") && eff_v < 10.0) tmax = std::min(tmax, 512); }  // a big prefill chunk costs scratch VRAM: cards under 10 GiB keep 512 at most (nc-vast: 5080 15.5 GiB prefill 402 -> 430 tok/s at 1024, decode unchanged)
    }
    // Text batches can borrow larger scratch. Exclusive image GEN cannot,
    // so keep its original chunk boundaries for vision-enabled launches.
    if (slots > 1 && vision_pack.empty() && !tmax_arg_set && !std::getenv("NCX_TMAX"))
        tmax = std::min(tmax, ncx::BATCH_PREFILL_ROWS);
    if (slots > 1) {
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "ncx: parallel requests require the CUDA engine\n");
        return 2;
#endif
#if !defined(STRATA_USE_HIP)
        const bool peer_pool_ok = peer_dev_arg >= 0 && peer_pool_arg;
#else
        const bool peer_pool_ok = false;
#endif
        if ((cmd != "serve" && cmd != "plan") || (peer_dev_arg != -1 && !peer_pool_ok) || ctx < slots || tmax < slots) {
            std::fprintf(stderr, "ncx: --parallel needs single-GPU serve or plan, or --peer-pool with a peer expert shard, with ctx and tmax >= slots\n");
            return 2;
        }
        std::fprintf(stderr, "[ncx] %d request slots, drafting and conversation parking off\n", slots);
        dmtp_path.clear();
        spec_arg = 0;
        conv_cache_mib_arg = 0;
    }
    if (cmd == "s5check") return cmd_s5check(model);
    if (cmd == "info") return cmd_info(model, info_kv);
    if (cmd == "plan") {
        Engine pe;
        std::string err;
        if (!pe.pack.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        pe.max_ctx = ctx;
        pe.batch_slots = slots;
        if (kv_arg_set) pe.kv_type = kv_arg;
        pe.Tmax = tmax;
        pe.want_golden = (taps == "golden");
        pe.want_hist = spec_arg > 0 || !dmtp_path.empty();  // DMTP loads history even with --spec 0; a plain dry-run stays unchanged
        if (!dmtp_path.empty()) {
            const double p_bud = vram_cap > 0 ? std::min(plan_total > 0 ? plan_total : 94.97, vram_cap) : (plan_total > 0 ? plan_total : 94.97);
            const int hot_req = default_mtp_hot_experts(p_bud);
            pe.mtp_gib_plan = (hot_req > 0 && hot_req < NEXP) ? 0.36 : 1.07;  // excludes GDP rollback history (counted in want_hist)
        }
        Engine::Plan p = pe.plan(plan_total > 0 ? plan_total : 94.97, vram_cap);
        std::printf("{\"context_gib\":%.3f,\"trunk_gib\":%.3f,\"state_gib\":%.3f,\"kv_max_gib\":%.3f,\"kv_elastic\":%s,\"scratch_gib\":%.3f,\"experts_gib\":%.3f,\"expert_mode\":\"%s\",\"pool_slots\":%d,\"planned_start_vram_gib\":%.3f,\"budget_gib\":%.2f}\n",
                    p.ctx_gib, p.trunk, p.state, p.kv_max, p.elastic_kv ? "true" : "false", p.scratch, p.experts, p.full ? "full" : "pool", p.nslots, p.total, p.budget);
        return 0;
    }
    Engine e;
    e.batch_slots = slots;
    // A replay captured for one slot would retain its recurrence pointers.
    if (slots > 1) e.use_graph = false;
    if (kv_arg_set) {
        e.kv_type = kv_arg;
        e.kv_pinned = true;
        e.kv_source = "from --kv";
    }
    e.taps_dir = taps;
    e.cpu_threads = cpu_experts_arg;
    e.prof = std::getenv("NCX_PROF") != nullptr;
    g_prof_engine = &e;
    if (e.prof) ncx::g_probe = [](const char* t) { g_prof_engine->pmark(t); };
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // Windows APU (Strix Halo / 890M): the GPU memory is system memory. A VRAM cap below what the pack needs sent the engine into POOL mode there and the first pool copy
    // failed ("unspecified launch failure", --vram-gib 30 on a 36 GiB pack); the engine takes the whole UMA budget instead (NCX_UMA_CAP=1 keeps the cap).
    if (vram_cap > 0 && !std::getenv("NCX_UMA_CAP")) {
        ncx::ArchInfo uai;
        if (ncx::detect_arch(0, uai) && uai.integrated) { std::fprintf(stderr, "[ncx] integrated GPU (unified memory): --vram-gib %.1f ignored (NCX_UMA_CAP=1 keeps it)\n", vram_cap); vram_cap = 0; }
    }
#endif
    e.vram_cap_gib = vram_cap;
    e.peer_dev = (cmd == "plan" ? -1 : peer_dev_arg);
    e.peer_staged = peer_staged_arg;
#if !defined(STRATA_USE_HIP)
    e.peer_pool = e.peer_dev >= 0 && peer_pool_arg;
#endif
    e.peer_share0 = peer_share0_arg;
    e.vram_cap1_gib = vram_cap1;
    e.ram_gib = ram_gib_arg;
    e.want_golden = (cmd == "golden");
    if (cmd == "image" && (vision_pack.empty() || image_path.empty() || ids_file.empty())) {
        std::fprintf(stderr, "image needs --vision, --image, --ids-file\n");
        return 1;
    }
    e.want_hist = (cmd == "serve" && spec_arg != 0) || cmd == "spec2" || !dmtp_path.empty();  // load_dmtp allocates history even with --spec 0
    NcxVision vision_enc;
    double vision_load_s = 0;
    {
        // owner rule: the vision encoder runs on the CPU below 24 GB of VRAM (22 GiB cut: a 24 GB card reports ~23.5 GiB), on the GPU above
        size_t fb = 0, tb = 0;
        CK(cudaSetDevice(0));
        cudaMemGetInfo(&fb, &tb);
        const double budget = (vram_cap > 0 ? std::min(vram_cap, tb / 1073741824.0) : tb / 1073741824.0);
        vision_gpu = vision_mode == "gpu" || (vision_mode == "auto" && budget >= 22.0);
        if (!vision_pack.empty() && (cmd == "serve" || cmd == "image")) {
            // PR #10403: load vision before e.load() so setup_experts() sizes the pool against its real GPU footprint.
            std::string verr;
            size_t vf0 = 0, vt0 = 0, vf1 = 0, vt1 = 0;
            ncx_mem_info(&vf0, &vt0);
            const double tl = now_s();
            if (!vision_enc.load(vision_pack, vision_gpu, verr)) { std::fprintf(stderr, "vision load: %s\n", verr.c_str()); return 1; }
            vision_load_s = now_s() - tl;
            ncx_mem_info(&vf1, &vt1);
            if (vision_enc.on_gpu()) {
                e.vision_loaded_gpu = true;
                const size_t vused = std::max(vf0 > vf1 ? vf0 - vf1 : (size_t)0, vision_enc.vram_bytes());
                e.vision_gib_plan = (double)vused / 1073741824.0;
            } else {
                e.vision_loaded_cpu = true;
            }
            if (cmd == "serve")
                std::fprintf(stderr, "[ncx] vision encoder on %s: VRAM %.2f GiB, RAM %.2f GiB (%.1fs)\n", vision_enc.on_gpu() ? "GPU" : "CPU", vision_enc.vram_bytes() / 1073741824.0, vision_enc.ram_bytes() / 1073741824.0, vision_load_s);
        } else if (!vision_pack.empty() && vision_gpu) {
            e.vision_gib_plan = 1.9;
        }
    }
    if (!dmtp_path.empty()) {
        size_t fb_m = 0, tb_m = 0;
        ncx_mem_info(&fb_m, &tb_m);
        const double m_bud = (vram_cap > 0 ? std::min(vram_cap, tb_m / 1073741824.0) : tb_m / 1073741824.0);
        const int hot_req = default_mtp_hot_experts(m_bud);
        // Adaptive MTP: all-512 (~1.07 GiB) on >=22 GiB cards; Hot-64 (~0.36 GiB) on <=16 GiB cards.
        // GDP verify-window history (~9 MiB ver_fused) is reserved separately via want_hist / history_reserve.
        e.mtp_gib_plan = (hot_req > 0 && hot_req < NEXP) ? 0.36 : 1.07;
    }
    if (cmd == "longctx") {
        // Reserve decode headroom when a requested checkpoint size equals --ctx (e.g. --ids 524288,1048576 --ctx 1048576 --gen 32).
        const int gen_need = gen > 0 ? gen : 32;
        int ctx_need = ctx;
        for (int sz : parse_ids(ids_s.empty() ? "131072" : ids_s))
            if (sz <= ctx && sz + gen_need > ctx_need) ctx_need = sz + gen_need;
        ctx = ctx_need;
    }
    e.tmax_explicit = tmax_arg_set;
    if (!e.load(model, ctx, tmax)) return 1;
    if (e.Tmax < slots) { std::fprintf(stderr, "ncx: insufficient scratch for --parallel\n"); return 2; }
    tmax = e.Tmax;  // propagate any tight-VRAM long-context Tmax clamp (e.g., 512 -> 256 at 128K, #11238)
    if (!dmtp_path.empty() && !e.load_dmtp(dmtp_path)) {
        std::fprintf(stderr, "[ncx] WARNING: drafter failed to load (%s); continuing without speculative drafting\n", dmtp_path.c_str());
        e.mtp.loaded = false;
        e.mtp.pack.close();
    }
    if (cmd == "serve") {
        // greedy requests are decoded speculatively (draft from the request's predicted output and the history) when expected hit mass in VRAM reaches 40% (below that the CPU experts matter more and are kept); --spec 0|1 overrides.
        // In --peer-pool mode GPU0's local hot pool determines synchronous verify misses, so gate auto spec on local expected-hit coverage (#10765).
        const double covered = e.tier.full ? 1.0 : (double)(e.tier.nslots - e.tier.nscratch + e.peer_expert_count) / (double)std::max<size_t>(1, e.pack.experts.size());
        const size_t local_total = e.pack.experts.size() > (size_t)e.peer_expert_count ? (e.pack.experts.size() - (size_t)e.peer_expert_count) : 1;
        const double local_covered = e.tier.full ? 1.0 : (double)e.tier.nhot / (double)local_total;
        double covered_hit = covered;
        double local_covered_hit = local_covered;
        if (!e.tier.full) {
            double tot_p = 0.0, res_p = 0.0, loc_tot_p = 0.0, loc_res_p = 0.0;
            for (size_t g = 0; g < e.pack.experts.size(); ++g) {
                const double p = e.pack.experts[g].p_hit > 0.f ? (double)e.pack.experts[g].p_hit : 0.0;
                tot_p += p;
                const bool on_peer = e.peer_pool && g < e.peer_own1.size() && e.peer_own1[g] != 0;
                const bool in_vram = (g < e.tier.res.size() && e.tier.res[g] >= 0 && e.tier.res[g] < e.tier.nhot);
                if (on_peer || in_vram) res_p += p;
                if (!on_peer) {
                    loc_tot_p += p;
                    if (in_vram) loc_res_p += p;
                }
            }
            if (tot_p > 0.0) covered_hit = res_p / tot_p;
            if (loc_tot_p > 0.0) local_covered_hit = loc_res_p / loc_tot_p;
        }
        g_serve_spec = spec_arg >= 0 ? spec_arg : (e.peer_pool ? (local_covered_hit >= 0.40 ? 1 : 0) : ((covered_hit >= 0.40 || (!e.cpool && e.acfg.spec_mtp)) ? 1 : 0));
        if (g_serve_spec) gdp_hist_setup(e);
        if (conv_cache_mib_arg < 0) {
            // P09: auto RAM conversation cache (matching core/conversation_memory.hpp:140-148: 40% of free RAM up to 8 GiB, smaller on UMA, off below 1 GiB).
            ncx_trim_working_set();
            const double avail_b = ncx_host_avail_bytes();
            const int64_t avail_mib = (int64_t)(avail_b / 1048576.0);
            const int64_t floor_mib = (e.arch.integrated ? 4096 : 2048) + (e.vision_loaded_cpu ? 2048 : 0);
            const int64_t usable = avail_mib - floor_mib;
            int64_t mib = 0;
            if (usable > 0) {
                mib = e.arch.integrated ? std::min<int64_t>(usable / 5, 4096) : std::min<int64_t>(usable * 2 / 5, 8192);
                mib -= mib % 256;
                if (mib < 1024) mib = 0;
            }
            conv_cache_mib_arg = (int)mib;
            if (conv_cache_mib_arg > 0)
                std::fprintf(stderr, "[ncx] serve: auto conversation cache = %d MiB (free RAM %.1f GiB%s)\n",
                             conv_cache_mib_arg, avail_b / 1073741824.0, e.arch.integrated ? ", UMA" : "");
        }
        std::fprintf(stderr, "[ncx] serve: speculative decode %s (experts in VRAM %.0f%%, expected hit mass %.0f%%)\n", g_serve_spec ? "on" : "off", 100.0 * covered, 100.0 * covered_hit);
        return run_serve_ncx(e, tmax, prefix_cache_arg != 0, max_ckpts_arg, vision_pack.empty() ? nullptr : &vision_enc,
                             conv_cache_mib_arg, conv_cache_slots_arg, conv_cache_min_tokens_arg);
    }
    if (cmd == "image") {
        // image --vision VPACK [--vision-mode auto|gpu|cpu] --image PATH --ids-file F (prompt ids with the [IMG]=10 placeholders) --gen N
        std::ifstream f(ids_file);
        std::stringstream ss;
        ss << f.rdbuf();
        std::vector<int> ids = parse_ids(ss.str());
        std::string err;
        std::vector<float> chw;
        int ih = 0, iw = 0;
        if (!ncx_load_image_rgb(image_path, 0, 0, chw, &ih, &iw)) { std::fprintf(stderr, "cannot read image %s\n", image_path.c_str()); return 1; }
        int gh = 0, gw = 0;
        double te = now_s();
        if (!vision_enc.encode(chw.data(), ih, iw, e.img_emb, gh, gw, err)) { std::fprintf(stderr, "vision encode: %s\n", err.c_str()); return 1; }
        size_t n10 = 0;
        for (int t : ids) n10 += (t == 10);
        std::fprintf(stderr, "[ncx] vision %s: image %dx%d -> %dx%d merged grid = %d tokens in %.3fs (load %.1fs); vision VRAM %.2f GiB RAM %.2f GiB; prompt has %zu [IMG] tokens\n",
                     vision_enc.on_gpu() ? "GPU" : "CPU", ih, iw, gh, gw, gh * gw, now_s() - te, vision_load_s, vision_enc.vram_bytes() / 1073741824.0, vision_enc.ram_bytes() / 1073741824.0, n10);
        if (n10 != (size_t)gh * gw) { std::fprintf(stderr, "prompt [IMG] count %zu != %d image tokens\n", n10, gh * gw); return 1; }
        e.img_count = (size_t)gh * gw;
        e.img_next = 0;
        e.img_active = true;
        e.reset();
        const int img_chunk = std::max(1, e.Tmax);
        double t0 = now_s();
        for (size_t o = 0; o < ids.size(); o += (size_t)img_chunk) {
            int T = (int)std::min<size_t>((size_t)img_chunk, ids.size() - o);
            e.forward(ids.data() + o, T);
            if (o + T == ids.size()) e.logits(T - 1, 1);
        }
        e.img_active = false;
        int last = e.argmax_row0();
        std::printf("prefill %zu tokens %.3fs\nIMGGEN:", ids.size(), now_s() - t0);
        for (int g = 0; g < gen; ++g) {
            std::printf(" %d", last);
            if (last == 2) break;
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        std::printf("\n");
        std::fflush(stdout);
        std::fflush(stderr);
        return 0;
    }
    if (cmd == "tkbench") return cmd_tkbench(e);
    if (cmd == "ident") return cmd_ident(e, prompts, first, gen > 0 ? gen : 4);
    if (cmd == "tprof") return cmd_tprof(e, prompts, gen > 0 ? gen : 1);
    if (cmd == "ident2") return cmd_ident2(e, prompts, first, gen > 0 ? gen : 60);
    if (cmd == "spec2") return cmd_spec2(e, prompts, first, max_prompts, gen > 0 ? gen : 128, predict_arg, no_mtp_arg, no_look_arg, no_pred_arg);
    if (cmd == "kbench") {
        // kbench: time launch_expert_pairs for T tokens x 10 experts of one codec pair class (all layers' slabs are resident in FULL mode)
        if (!e.tier.full) {
            // POOL mode (cards under the pack size): upload the 512 slabs of MoE slot 3 into a private buffer and point d_exp at them
            std::vector<ncx::ExpDesc> t3((size_t)NEXP);
            size_t tot = 0;
            std::vector<size_t> offs((size_t)NEXP);
            for (int ex = 0; ex < NEXP; ++ex) { offs[(size_t)ex] = tot; tot += (e.pack.expert(3, ex).bytes + 255) & ~(size_t)255; }
            uint8_t* dbuf = nullptr;
            CK(cudaMalloc(&dbuf, tot));
            std::vector<uint8_t> hb;
            for (int ex = 0; ex < NEXP; ++ex) {
                const ncx::Expert& x = e.pack.expert(3, ex);
                hb.resize(x.bytes);
                if (!e.pack.pread_expert(x, hb.data())) { std::fprintf(stderr, "kbench: read failed\n"); return 1; }
                CK(cudaMemcpy(dbuf + offs[(size_t)ex], hb.data(), x.bytes, cudaMemcpyHostToDevice));
                t3[(size_t)ex] = e.h_tab_meta[(size_t)(3 * NEXP + ex)];
                t3[(size_t)ex].base = dbuf + offs[(size_t)ex];
            }
            ncx::ExpDesc* dt = nullptr;
            CK(cudaMalloc(&dt, t3.size() * sizeof(ncx::ExpDesc)));
            CK(cudaMemcpy(dt, t3.data(), t3.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            e.d_exp = dt - 3 * NEXP;  // kbench indexes slot 3 only
            std::fprintf(stderr, "[kbench] pool mode: layer-3 slabs (%.2f GiB) uploaded privately\n", tot / 1073741824.0);
        }
        const int Tk = std::max(1, gen ? gen : 1);
        struct Cls { int c1, c2; const char* name; };
        const Cls classes[] = {{7, 7, "E8P/E8P"}, {7, 3, "E8P/S3"}, {3, 3, "S3/S3"}, {3, 9, "S3/MX"}, {9, 9, "MX/MX"}, {-1, -1, "mixed"}};
        for (const Cls& c : classes) {
            std::vector<int> pick;
            for (int ex = 0; ex < NEXP && (int)pick.size() < 10 * Tk; ++ex) {
                const ncx::Expert& x = e.pack.expert(3, ex);
                if (c.c1 < 0 || (x.c1 == c.c1 && x.c2 == c.c2)) pick.push_back(ex);
            }
            if ((int)pick.size() < 10 * Tk) {
                for (int ex = 0; (int)pick.size() < 10 * Tk; ++ex) pick.push_back(pick.empty() ? ex : pick[(size_t)ex % pick.size()]);
            }
            std::vector<int32_t> ids(pick.begin(), pick.begin() + 10 * Tk);
            CK(cudaMemcpy(e.d_topk_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
            std::vector<bf16> z((size_t)Tk * LAT);
            for (size_t i = 0; i < z.size(); ++i) { uint16_t b = f2bf(0.5f * std::sin(0.37f * (float)i)); std::memcpy(&z[i], &b, 2); }
            CK(cudaMemcpy(e.d_latent, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
            {   // int8 expert path vs the float path: relative L2 of the per-pair outputs
                const int saved = ncx::g_expert_i8;
                std::vector<float> ya((size_t)ids.size() * 768), yb((size_t)ids.size() * 768);
                ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
                ncx::g_expert_i8 = 0;
                ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(ya.data(), e.xs.y, ya.size() * 4, cudaMemcpyDeviceToHost));
                ncx::g_expert_i8 = saved > 0 ? saved : 1;
                ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(yb.data(), e.xs.y, yb.size() * 4, cudaMemcpyDeviceToHost));
                ncx::g_expert_i8 = saved;
                double worst = 0, mean = 0;
                for (size_t pi = 0; pi < ids.size(); ++pi) {
                    double nd = 0, nr = 0;
                    for (int j = 0; j < 768; ++j) { const double a = ya[pi * 768 + j], b = yb[pi * 768 + j]; nd += (a - b) * (a - b); nr += a * a; }
                    const double r = std::sqrt(nd / std::max(1e-30, nr));
                    worst = std::max(worst, r);
                    mean += r / (double)ids.size();
                }
                std::printf("      int8 path vs float path: per-pair relL2 mean %.4f worst %.4f\n", mean, worst);
            }
            if (Tk >= 32) {   // sp-pp: grouped prefill experts: TF32 mma (ncx_expert_grouped.inc) and INT8 mma (ncx_expert_grouped_i8.inc) vs the per-pair float kernels, plus timing
                const size_t ny = ids.size() * 768;
                std::vector<float> yref(ny), yv(ny);
                const int saved_i8 = ncx::g_expert_i8;
                ncx::set_expert_rows(Tk);
                ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
                auto run_mode = [&](int tf32_on, int i8mode, std::vector<float>& out, double* us) {
                    ncx::set_grouped_prefill(tf32_on != 0);
                    ncx::set_grouped_i8(i8mode);
                    ncx::g_expert_i8 = tf32_on ? saved_i8 : 0;
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaStreamSynchronize(e.st));
                    CK(cudaMemcpy(out.data(), e.xs.y, ny * 4, cudaMemcpyDeviceToHost));
                    cudaEvent_t g0, g1;
                    CK(cudaEventCreate(&g0)); CK(cudaEventCreate(&g1));
                    CK(cudaEventRecord(g0, e.st));
                    for (int w = 0; w < 20; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(g1, e.st));
                    CK(cudaEventSynchronize(g1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, g0, g1));
                    *us = 1000.0 * ms / 20;
                    CK(cudaEventDestroy(g0)); CK(cudaEventDestroy(g1));
                };
                double us_ref = 0;
                run_mode(0, 0, yref, &us_ref);
                std::printf("      grouped prefill T=%d per-pair float kernels: %.1f us/layer-call\n", Tk, us_ref);
                const char* nm[3] = {"TF32 grouped   ", "INT8 grouped x1 ", "INT8 grouped x16"};
                for (int m = 0; m < 3; ++m) {
                    double us = 0;
                    run_mode(1, m, yv, &us);
                    double nd = 0, nr = 0, worst = 0;
                    for (size_t pi = 0; pi < ids.size(); ++pi) {
                        double d1 = 0, r1 = 0;
                        for (int j = 0; j < 768; ++j) { const double a1 = yref[pi * 768 + j], b1 = yv[pi * 768 + j]; d1 += (a1 - b1) * (a1 - b1); r1 += a1 * a1; }
                        nd += d1; nr += r1;
                        worst = std::max(worst, std::sqrt(d1 / std::max(1e-30, r1)));
                    }
                    std::printf("      %s vs float: relL2 %.5f worst-pair %.5f, %.1f us/layer-call (%.2fx vs per-pair float)\n", nm[m], std::sqrt(nd / std::max(1e-30, nr)), worst, us, us_ref / us);
                }
                ncx::set_grouped_i8(0);
                ncx::set_grouped_prefill(true);
                ncx::g_expert_i8 = saved_i8;
            }
            if (std::getenv("NCX_KBENCH_BW") && Tk >= 32) {   // sp-pp-bw: grouped TF32 path vs the sm_120 block-scaled MXFP4 path (same pairs), relL2 and time per layer call
                ncx::set_grouped_prefill(true);
                ncx::set_expert_rows(Tk);
                std::vector<float> ya((size_t)ids.size() * 768), yb((size_t)ids.size() * 768);
                ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
                float tms[2] = {0, 0};
                for (int mode = 0; mode < 2; ++mode) {
                    ncx::set_bw_experts(mode == 1);
                    CK(cudaMemset(e.xs.y, 0, yb.size() * 4));
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaStreamSynchronize(e.st));
                    CK(cudaMemcpy(mode ? yb.data() : ya.data(), e.xs.y, ya.size() * 4, cudaMemcpyDeviceToHost));
                    cudaEvent_t t0, t1;
                    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
                    for (int w = 0; w < 3; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(t0, e.st));
                    for (int w = 0; w < 50; ++w) ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, (int)ids.size(), TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(t1, e.st));
                    CK(cudaEventSynchronize(t1));
                    CK(cudaEventElapsedTime(&tms[mode], t0, t1));
                }
                double worst = 0, mean = 0;
                size_t nz = 0;
                for (size_t pi = 0; pi < ids.size(); ++pi) {
                    double nd = 0, nr = 0;
                    for (int j = 0; j < 768; ++j) { const double a = ya[pi * 768 + j], b = yb[pi * 768 + j]; nd += (a - b) * (a - b); nr += a * a; }
                    const double r = std::sqrt(nd / std::max(1e-30, nr));
                    worst = std::max(worst, r);
                    mean += r / (double)ids.size();
                    if (nr > 0) ++nz;
                }
                std::printf("      BW (mxf8f6f4) vs grouped TF32: per-pair relL2 mean %.4f worst %.4f (%zu/%zu pairs non-zero); time/layer-call TF32 %.1f us, BW %.1f us\n", mean, worst, nz, ids.size(), 1000.0 * tms[0] / 50, 1000.0 * tms[1] / 50);
                ncx::set_bw_experts(false);
                ncx::set_grouped_prefill(false);
            }
            uint64_t bytes = 0;
            for (int v : ids) bytes += e.pack.expert(3, v).bytes;
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            for (int w = 0; w < 5; ++w) ncx::launch_routed_experts(e.d_exp + 3 * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, Tk, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, e.st);
            CK(cudaEventRecord(a, e.st));
            const int it = 100;
            for (int w = 0; w < it; ++w) ncx::launch_routed_experts(e.d_exp + 3 * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, Tk, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, e.st);
            CK(cudaEventRecord(b, e.st));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            std::printf("kbench T=%d %-8s %zu pairs, %.2f MB of slabs: %.1f us/layer-call = %.0f GB/s\n", Tk, c.name, ids.size(), bytes / 1e6, 1000.0 * ms / it,
                        (double)bytes / (1e-3 * ms / it) / 1e9);
            {   // streaming upper bound: the same slabs read with plain 16-byte loads
                std::vector<uint32_t> nb(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) nb[i] = e.pack.expert(3, ids[i]).bytes;
                uint32_t* d_nb = nullptr;
                unsigned long long* d_sink = nullptr;
                CK(cudaMalloc(&d_nb, nb.size() * 4));
                CK(cudaMalloc(&d_sink, 8));
                CK(cudaMemcpy(d_nb, nb.data(), nb.size() * 4, cudaMemcpyHostToDevice));
                for (int bx : {8, 16, 32}) {
                    cudaEvent_t s0, s1;
                    CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1));
                    for (int w = 0; w < 5; ++w) ncx::launch_stream_slabs(e.d_exp + 3 * NEXP, e.d_topk_ids, (int)ids.size(), d_nb, d_sink, bx, e.st);
                    CK(cudaEventRecord(s0, e.st));
                    for (int w = 0; w < 100; ++w) ncx::launch_stream_slabs(e.d_exp + 3 * NEXP, e.d_topk_ids, (int)ids.size(), d_nb, d_sink, bx, e.st);
                    CK(cudaEventRecord(s1, e.st));
                    CK(cudaEventSynchronize(s1));
                    float sm = 0;
                    CK(cudaEventElapsedTime(&sm, s0, s1));
                    std::printf("      stream-only (16 B loads, %d blocks per slab): %.1f us = %.0f GB/s\n", bx, 10.0 * sm, (double)bytes / (1e-5 * sm) / 1e9);
                }
                CK(cudaFree(d_nb)); CK(cudaFree(d_sink));
            }
            cudaEvent_t e0, e1, e2, e3;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2)); CK(cudaEventCreate(&e3));
            float t_w1 = 0, t_w2 = 0, t_c = 0;
            const int it2 = 100;
            ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
            for (int mode = 1; mode <= 2; ++mode) {
                ncx::g_expert_mode = mode;
                float tm = 0;
                for (int w = 0; w < it2; ++w) {
                    CK(cudaEventRecord(e0, e.st));
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, Tk * TOPK, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(e1, e.st));
                    CK(cudaEventSynchronize(e1));
                    float a1 = 0;
                    CK(cudaEventElapsedTime(&a1, e0, e1));
                    tm += a1;
                }
                (mode == 1 ? t_w1 : t_w2) = tm;
            }
            ncx::g_expert_mode = 0;
            {
                for (int w = 0; w < it2; ++w) {
                    CK(cudaEventRecord(e0, e.st));
                    ncx::launch_expert_combine(e.xs.y, e.d_topk_wts, Tk, TOPK, e.d_zroute, e.st);
                    CK(cudaEventRecord(e1, e.st));
                    CK(cudaEventSynchronize(e1));
                    float a1 = 0;
                    CK(cudaEventElapsedTime(&a1, e0, e1));
                    t_c += a1;
                }
            }
            std::printf("      w1 alone %.1f us, w2 alone %.1f us, combine alone %.1f us (event-timed one launch at a time)\n", 1000.0 * t_w1 / it2, 1000.0 * t_w2 / it2, 1000.0 * t_c / it2);
            (void)e2; (void)e3;
        }
        return 0;
    }
    if (cmd == "spec") {
        // spec --dmtp5 PACK --prompts prompts.json --first-prompt A --max-prompts N --gen G: plain vs DMTP-5 greedy on the same prompts
        if (!e.mtp.loaded) { std::fprintf(stderr, "spec needs --dmtp5\n"); return 1; }
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        int done = 0;
        double tp = 0, ts = 0;
        uint64_t ntp = 0, nts = 0, same = 0, cmp = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            std::vector<int> ids;
            for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
            std::vector<int> o1, o2;
            CK(cudaDeviceSynchronize());
            double t0 = now_s();
            e.spec_generate(ids, gen, o1, false);
            double t1 = now_s();
            e.mtp.cycles = e.mtp.drafted = e.mtp.accepted = e.mtp.emitted = 0;
            e.mtp.t_draft = e.mtp.t_verify = e.mtp.t_post = 0;
            e.pacc.clear();
            e.ht_sync = e.ht_host = 0; e.ht_n = 0;
            e.spec_generate(ids, gen, o2, true);
            if (e.prof) { std::fprintf(stderr, "[prof] DMTP5 run of %s: per cycle (%llu cycles)\n", id.c_str(), (unsigned long long)e.mtp.cycles); e.pprint((int)std::max<uint64_t>(1, e.mtp.cycles)); }
            double t2 = now_s();
            size_t k = 0;
            while (k < o1.size() && k < o2.size() && o1[k] == o2[k]) ++k;
            tp += t1 - t0; ts += t2 - t1; ntp += o1.size(); nts += o2.size(); same += k; cmp += std::min(o1.size(), o2.size());
            std::printf("SPEC %-18s plain %3zu tok %.3fs (%.1f t/s) | dmtp5 %3zu tok %.3fs (%.1f t/s) | same prefix %zu/%zu | cycles %llu drafted %llu accepted %llu tau %.2f\n", id.c_str(),
                        o1.size(), t1 - t0, o1.size() / (t1 - t0), o2.size(), t2 - t1, o2.size() / (t2 - t1), k, std::min(o1.size(), o2.size()),
                        (unsigned long long)e.mtp.cycles, (unsigned long long)e.mtp.drafted, (unsigned long long)e.mtp.accepted,
                        e.mtp.cycles ? (double)e.mtp.emitted / (double)e.mtp.cycles : 0.0);
            std::fflush(stdout);
        }
        std::printf("SPEC phases of the last prompt: draft %.1f ms, verify %.1f ms, post %.1f ms per cycle (%llu cycles)\n", 1e3 * e.mtp.t_draft / std::max<uint64_t>(1, e.mtp.cycles), 1e3 * e.mtp.t_verify / std::max<uint64_t>(1, e.mtp.cycles), 1e3 * e.mtp.t_post / std::max<uint64_t>(1, e.mtp.cycles), (unsigned long long)e.mtp.cycles);
        std::printf("SPEC TOTAL plain %.1f tok/s, dmtp5 %.1f tok/s (x%.2f), prefix agreement %.1f%%\n", ntp / tp, nts / ts, (nts / ts) / (ntp / tp), 100.0 * same / std::max<uint64_t>(1, cmp));
        return 0;
    }
    if (cmd == "longctx") {
        // longctx --prompts prompts.json --ids 131072,262144,524288,1048576 --gen 32 --ctx N [--out file.json] (nc-spark lane)
        // ONE prefill pass over a long context with checkpoints: at each size the prefill rate of the segment just done, the decode
        // rate at that depth, the elastic KV mapped (NCX_ELASTIC_KV=1) and the device's used memory; at the end reset() gives the KV back.
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<int> corpus;
        for (auto& pj : j.arr) for (auto& v : pj.get("ids")->arr) corpus.push_back((int)v.i64());
        std::vector<int> sizes = parse_ids(ids_s.empty() ? "131072" : ids_s);
        auto kv_line = [&](const char* what, int at) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[long] %s at pos %d: KV mapped %.3f GiB (elastic %s), device used %.2f GiB of %.2f GiB\n", what, at,
                         e.kv_arena.mapped_bytes() / 1073741824.0, e.kv_elastic ? "on" : "off", (tb - fb) / 1073741824.0, tb / 1073741824.0);
        };
        std::string res = "[";
        e.reset();
        kv_line("start", 0);
        for (int sz : sizes) {
            if (sz > e.max_ctx) { std::fprintf(stderr, "[long] size %d exceeds --ctx %d, stopped\n", sz, e.max_ctx); break; }
            const int seg0 = e.pos;
            e.pacc.clear();
            CK(cudaDeviceSynchronize());
            const double t0 = now_s();
            double tp = t0;
            int pp = e.pos, last_t = 0;
            std::vector<int> ids((size_t)tmax);
            while (e.pos < sz) {
                const int T = std::min(tmax, sz - e.pos);
                for (int i = 0; i < T; ++i) ids[(size_t)i] = corpus[(size_t)(e.pos + i) % corpus.size()];
                e.forward(ids.data(), T);
                last_t = T;
                if (e.pos / 32768 != pp / 32768 && e.pos < sz) {
                    CK(cudaDeviceSynchronize());
                    const double tn = now_s();
                    std::fprintf(stderr, "[long] pos %d: last %d tokens at %.1f tok/s\n", e.pos, e.pos - pp, (e.pos - pp) / (tn - tp));
                    tp = tn;
                    pp = e.pos;
                }
            }
            e.logits(last_t - 1, 1);
            CK(cudaDeviceSynchronize());
            const double dt = now_s() - t0;
            const int seg_tokens = e.pos - seg0;
            std::fprintf(stderr, "[long] prefill to %d: %d tokens in %.1fs = %.1f tok/s\n", e.pos, seg_tokens, dt, seg_tokens / dt);
            if (e.prof) e.pprint(seg_tokens);
            kv_line("after prefill", e.pos);
            int last = e.argmax_row0();
            const int gen_n = gen > 0 ? gen : 32;
            const double d0 = now_s();
            for (int g = 0; g < gen_n; ++g) {
                e.forward(&last, 1);
                e.logits(0, 1);
                last = e.argmax_row0();
            }
            CK(cudaDeviceSynchronize());
            const double ddt = now_s() - d0;
            std::fprintf(stderr, "[long] decode %d tokens at depth %d: %.2f tok/s\n", gen_n, e.pos, gen_n / ddt);
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            char buf[512];
            std::snprintf(buf, sizeof buf, "%s{\"ctx\":%d,\"prefill_segment_tokens\":%d,\"prefill_s\":%.1f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.2f,\"kv_mapped_gib\":%.3f,\"device_used_gib\":%.2f}",
                          res.size() > 1 ? "," : "", sz, seg_tokens, dt, seg_tokens / dt, gen_n / ddt, e.kv_arena.mapped_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
            res += buf;
            if (!out.empty()) { std::ofstream o(out); o << res << "]\n"; }
        }
        res += "]";
        if (!out.empty()) { std::ofstream o(out); o << res << "\n"; }
        std::printf("%s\n", res.c_str());
        e.reset();
        kv_line("after reset", 0);
        return 0;
    }
    if (cmd == "bench") {
        // bench --prompts prompts.json --prefill 4096,32768 --gen 128 [--json out.json] : prefill tok/s at each size, decode tok/s
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<int> corpus;
        for (auto& pj : j.arr) for (auto& v : pj.get("ids")->arr) corpus.push_back((int)v.i64());
        std::vector<int> sizes = parse_ids(ids_s.empty() ? "4096" : ids_s);
        const bool deep_decode = std::getenv("NCX_BENCH_DEEP") && std::atoi(std::getenv("NCX_BENCH_DEEP")) != 0;
        std::vector<float> row(VOCAB);
        std::string res = "{";
        char buf[512];
        auto stats_now = [&](double& hit) {
            const uint64_t tot = e.tier.hits + e.tier.misses;
            hit = e.tier.full ? 1.0 : (tot ? (double)e.tier.hits / (double)tot : 0.0);
        };
        std::vector<std::pair<int, double>> pf;
        for (int sz : sizes) {
            std::vector<int> ids((size_t)sz);
            for (int i = 0; i < sz; ++i) ids[(size_t)i] = corpus[(size_t)i % corpus.size()];
            e.reset();
            CK(cudaDeviceSynchronize());
            e.pacc.clear();
            double t0 = now_s();
            e.prefill_prompt(ids.data(), sz, tmax, true);
            e.pp_end();  // the restore of the borrowed slots is part of the prefill time
            CK(cudaDeviceSynchronize());
            double dt = now_s() - t0;
            pf.emplace_back(sz, sz / dt);
            std::fprintf(stderr, "[bench] prefill %d tokens: %.2fs = %.1f tok/s\n", sz, dt, sz / dt);
            if (e.prof) { e.pflush(); std::fprintf(stderr, "[prof] prefill %d tokens (per token):\n", sz); e.pprint(sz); e.pacc.clear(); }  // sp-pp-trunk: NCX_PROF=1 also reports the prefill phases
            if (deep_decode && sz == sizes.back()) {  // NCX_BENCH_DEEP=1: keep the cache of the last prefill and decode from its end
                CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            }
        }
        // decode: continue greedily from the first prompt (or, with NCX_BENCH_DEEP=1, from the end of the last prefill = decode at depth)
        if (!deep_decode) e.reset();
        if (!deep_decode) {
            std::vector<int> ids;
            for (auto& v : j.arr[0].get("ids")->arr) ids.push_back((int)v.i64());
            e.prefill_prompt(ids.data(), (int)ids.size(), e.Tmax, true);
            e.pp_end();
            CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        }
        int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
        e.tier.hits = e.tier.misses = e.tier.fetch_bytes = e.tier.ssd_reads = 0;
        e.pacc.clear();
        e.hp_sync = e.hp_logic = 0;
        double t0 = now_s();
        for (int g = 0; g < gen; ++g) {
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        double dt = now_s() - t0, hit = 0;
        e.pprint(gen);
        stats_now(hit);
        std::fprintf(stderr, "[bench] decode %d tokens: %.2fs = %.2f tok/s (expert hit rate %.3f, fetched %.2f GiB, SSD reads %llu)\n", gen, dt, gen / dt, hit,
                     e.tier.fetch_bytes / 1073741824.0, (unsigned long long)e.tier.ssd_reads);
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        double ram_used = 0;
        {
            std::ifstream st("/proc/self/status");
            std::string k;
            while (std::getline(st, k)) if (k.rfind("VmRSS:", 0) == 0) ram_used = std::atof(k.c_str() + 6) / 1048576.0;
        }
        res += "\"prefill_tok_s\":{";
        for (size_t i = 0; i < pf.size(); ++i) { std::snprintf(buf, sizeof buf, "%s\"%d\":%.1f", i ? "," : "", pf[i].first, pf[i].second); res += buf; }
        std::snprintf(buf, sizeof buf, "},\"decode_tok_s\":%.2f,\"decode_tokens\":%d,\"vram_used_gib\":%.2f,\"ram_used_gib\":%.2f,\"ssd_reads\":%s,\"ssd_read_count\":%llu,\"expert_hit_rate\":%.4f,\"expert_mode\":\"%s\",\"expert_bytes_fetched_decode_gib\":%.3f,\"max_ctx\":%d,\"tmax\":%d}",
                      gen / dt, gen, (tb - fb) / 1073741824.0, ram_used, e.tier.ssd_reads ? "true" : "false", (unsigned long long)e.tier.ssd_reads, hit,
                      e.tier.full ? "full" : "pool", e.tier.fetch_bytes / 1073741824.0, ctx, tmax);
        res += buf;
        std::printf("%s\n", res.c_str());
        if (!out.empty()) { std::ofstream fo(out); fo << res << "\n"; }
        return 0;
    }
    if (cmd == "gen") {
        // gen --prompts prompts.json --first-prompt A --max-prompts N --gen G : greedy continuation of the rendered prompts
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<float> row(VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            std::vector<int> ids;
            for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
            e.reset();
            double t0 = now_s();
            e.prefill_prompt(ids.data(), (int)ids.size(), tmax, true);
            CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
    double t1 = now_s();
            int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
            std::vector<int> outv;
            for (int g = 0; g < gen; ++g) {
                outv.push_back(last);
                if (last == 2) break;  // </s>
                e.forward(&last, 1);
                e.logits(0, 1);
            last = e.argmax_row0();
            }
            double t2 = now_s();
            std::printf("GEN %s prefill %zu tok %.3fs | decode %zu tok %.3fs (%.1f tok/s) :", id.c_str(), ids.size(), t1 - t0, outv.size(), t2 - t1,
                        outv.size() / std::max(1e-9, t2 - t1));
            for (int t : outv) std::printf(" %d", t);
            std::printf("\n");
            std::fflush(stdout);
        }
        return 0;
    }
    if (cmd == "run" || cmd == "dumptaps") {
        std::vector<int> ids = parse_ids(ids_s);
        double t0 = now_s();
        std::vector<float> row(VOCAB);
        int last = 0;
        e.prefill_prompt(ids.data(), (int)ids.size(), tmax, true);
        CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
    double t1 = now_s();
        std::printf("prefill %zu tokens: %.3fs (%.1f tok/s)\n", ids.size(), t1 - t0, ids.size() / (t1 - t0));
        std::printf("gen:");
        double tg = now_s();
        for (int g = 0; g < gen; ++g) {
            std::printf(" %d", last);
            std::fflush(stdout);
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        if (gen) std::printf("\ndecode %d tokens: %.3fs (%.2f tok/s)\n", gen, now_s() - tg, gen / (now_s() - tg));
        else std::printf(" %d\n", last);
        return 0;
    }
    if (cmd == "golden") {
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        { std::error_code ec; std::filesystem::create_directories(out, ec); if (ec) { std::fprintf(stderr, "cannot create output dir: %s\n", ec.message().c_str()); return 1; } }
        std::vector<float> host((size_t)e.logit_rows * VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            const ncx::Json& pj = j.arr[pi];
            std::vector<int> ids;
            for (auto& v : pj.get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = pj.get("id") ? pj.get("id")->str : std::to_string(pi);
            std::vector<int> teach;  // teacher top-64 ids per position (teacher-forced KL)
            if (!teacher_dir.empty()) {
                FILE* ft = std::fopen((teacher_dir + "/" + id + ".tids.bin").c_str(), "rb");
                if (!ft) { std::fprintf(stderr, "no teacher file for %s, skipped\n", id.c_str()); continue; }
                int tn = 0;
                if (std::fread(&tn, 4, 1, ft) != 1) return 1;
                ids.assign((size_t)tn, 0);
                teach.assign((size_t)tn * 64, 0);
                if (std::fread(ids.data(), 4, (size_t)tn, ft) != (size_t)tn || std::fread(teach.data(), 4, (size_t)tn * 64, ft) != (size_t)tn * 64) return 1;
                std::fclose(ft);
            }
            double t0 = now_s();
            e.reset();
            const int n = (int)ids.size();
            std::vector<int> tids((size_t)n * 64);
            std::vector<float> tvals((size_t)n * 64), tlse((size_t)n), tat((size_t)n * 64, 0.f);
            const int ppc = e.pp_begin(n, tmax);
            for (int o = 0; o < n; o += ppc) {
                const int T = std::min(ppc, n - o);
                e.forward(ids.data() + o, T);
                for (int r0 = 0; r0 < T; r0 += e.logit_rows) {
                    const int m = std::min(e.logit_rows, T - r0);
                    e.logits(r0, m);
                    CK(cudaMemcpy(host.data(), e.d_logits, (size_t)m * VOCAB * 4, cudaMemcpyDeviceToHost));
                    std::vector<std::thread> th;
                    const int nth = 16;
                    for (int t = 0; t < nth; ++t)
                        th.emplace_back([&, t]() {
                            for (int r = t; r < m; r += nth) {
                                const int gi = o + r0 + r;
                                top64(host.data() + (size_t)r * VOCAB, &tids[(size_t)gi * 64], &tvals[(size_t)gi * 64], &tlse[(size_t)gi]);
                                if (!teach.empty())
                                    for (int k = 0; k < 64; ++k) tat[(size_t)gi * 64 + k] = host[(size_t)r * VOCAB + teach[(size_t)gi * 64 + k]];
                            }
                        });
                    for (auto& x : th) x.join();
                }
            }
            std::string fn = out + "/" + id + ".bin";
            FILE* fo = std::fopen(fn.c_str(), "wb");
            std::fwrite(&n, 4, 1, fo);
            for (int p = 0; p < n; ++p) {
                std::fwrite(&tlse[(size_t)p], 4, 1, fo);
                std::fwrite(&tids[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tvals[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tat[(size_t)p * 64], 4, 64, fo);
            }
            std::fclose(fo);
            std::fprintf(stderr, "[golden] %s: %d positions in %.1fs -> %s\n", id.c_str(), n, now_s() - t0, fn.c_str());
        }
        return 0;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
