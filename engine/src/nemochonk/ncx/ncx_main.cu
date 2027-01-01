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
#if !defined(STRATA_USE_HIP)
#include "nc_gguf.hpp"
#include "strata/cuda/head_lora.cuh"
#endif
#include "nc_sampling.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "ncx_arch.hpp"
#include "ncx_prefill_clamp.hpp"
#include "ncx_batch_plan.hpp"
#include "ncx_plan_json.hpp"
#include "ncx_ram_policy.hpp"
#include "ncx_cpu_expert.hpp"
#include "ncx_kernels.hpp"
#include "ncx_kvarena.hpp"
#include "ncx_kv_stream.hpp"
#include "ncx_pack.hpp"
#include "ncx_park_arena.hpp"
#include "ncx_elastic_hip.hpp"
#include "ncx_peer.hpp"
#include "ncx_tp2.cuh"
#include "ncx_sm120.hpp"
#include "ncx_vision.hpp"
#include "nc_pdl.cuh"
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
#include "strata/platform/vram_guard.hpp"
#include "strata/platform/vram_guard_driver.hpp"
#endif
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
#include <memory>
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
#include <future>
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

// Also report on the serve pipe: stderr can be disabled before READY.
static void refuse_head_lora(const char* reason) {
    std::fprintf(stderr, "ncx: %s\n", reason);
    std::printf("ERR head_lora %s\n", reason);
}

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
// With `pack`, only the pages of its mapped view leave the working set. Use this once the expert tiers are filled: EmptyWorkingSet would
// drop them too, and each of their pages then faults again when a CPU expert first reads it.
static void ncx_trim_working_set(const ncx::Pack* pack = nullptr) {
    if (pack) {
        if (pack->map && pack->size) (void)VirtualUnlock((LPVOID)pack->map, (SIZE_T)pack->size);  // FALSE + ERROR_NOT_LOCKED = the unlocked pages were trimmed
        return;
    }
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
static double ncx_host_total_phys_bytes() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return 0.0;
    return (double)ms.ullTotalPhys;
}
// Windows system commit headroom usable after keeping a safety margin free (#12023, mirroring DSv4.1 70d8bb85a3).
// Returns < 0 when commit guard is disabled via NCX_NO_COMMIT_CAP=1.
static double ncx_host_commit_usable_gib(bool vision_cpu, double* out_avail_gib = nullptr, double* out_total_gib = nullptr) {
    const char* nc = std::getenv("NCX_NO_COMMIT_CAP");
    if (nc && nc[0] != '\0' && std::strcmp(nc, "0") != 0 && std::strcmp(nc, "false") != 0) return -1.0;
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return -1.0;
    const double av = (double)ms.ullAvailPageFile / 1073741824.0;
    const double tot = (double)ms.ullTotalPageFile / 1073741824.0;
    if (out_avail_gib) *out_avail_gib = av;
    if (out_total_gib) *out_total_gib = tot;
    return ncx::win_commit_usable_gib(av, tot, vision_cpu);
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
static void ncx_trim_working_set(const ncx::Pack* = nullptr) {}
static void ncx_prefetch_mmap(const void* ptr, size_t bytes) {
    if (!ptr || !bytes) return;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = p & ~(uintptr_t)4095;
    (void)madvise(reinterpret_cast<void*>(aligned), bytes + (size_t)(p - aligned), MADV_WILLNEED);
}
static double ncx_host_total_phys_bytes() { return 0.0; }
static double ncx_host_commit_usable_gib(bool, double* out_avail_gib = nullptr, double* out_total_gib = nullptr) {
    if (out_avail_gib) *out_avail_gib = -1.0;
    if (out_total_gib) *out_total_gib = -1.0;
    return -1.0;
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
constexpr int HIST_SLOTS = 32;  // E9: lossless speculative verify windows of up to 32 rows
constexpr int GDP_HEADS = 24, GDP_QK = 128, GDP_V = 64, GDP_HH = 3;
constexpr int DQ = GDP_HEADS * GDP_QK, DK = GDP_HEADS * GDP_HH * GDP_QK, DV = GDP_HEADS * GDP_HH * GDP_V, DG = GDP_HEADS * GDP_V;
constexpr int DD = GDP_HEADS, DB = GDP_HEADS * GDP_HH;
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
// An mtp-*.gguf file has no routing prior to pick the hot ones by, so all of its experts are resident unless the variable says otherwise.
static int default_mtp_hot_experts(double budget_gib, bool gguf) {
    if (const char* v = std::getenv("NCX_MTP_HOT_EXPERTS")) {
        const int n = std::atoi(v);
        return (n <= 0 || n >= NEXP) ? NEXP : n;
    }
    return (gguf || budget_gib >= 22.0) ? NEXP : 64;
}
static bool file_is_gguf(const std::string& path) {
    char magic[4] = {};
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        if (std::fread(magic, 1, 4, f) != 4) magic[0] = 0;
        std::fclose(f);
    }
    return std::memcmp(magic, "GGUF", 4) == 0;
}
// VRAM of the draft layer: exact mixed-codec expert footprint (<=64 MXFP4 + remaining S2_E8P for DMTP5 pack;
// all-MXFP4 for mtp-*.gguf) plus configurable proxy context and INT8 KV ring window deltas.
static double mtp_plan_gib(double budget_gib, const std::string& path) {
    const bool gguf = file_is_gguf(path);
    const int hot = default_mtp_hot_experts(budget_gib, gguf);
    int req_ctx = 512;
    if (const char* penv = std::getenv("NCX_MTP_PROXY_CTX")) req_ctx = std::atoi(penv);
    req_ctx = std::max(512, std::min(32768, ((req_ctx + 31) / 32) * 32));
    const double proxy_delta_mib = ((double)(req_ctx - 512) / 32.0) * (48.0 * 32.0 * 20.0 + 40.0) / 1048576.0;
    int w_req = std::getenv("NCX_MTP_WINDOW") ? std::atoi(std::getenv("NCX_MTP_WINDOW")) : 8192;
    w_req = std::max(1024, std::min(32768, w_req));
    int wp2 = 1024;
    while ((wp2 << 1) <= w_req) wp2 <<= 1;
    const double win_delta_mib = ((double)wp2 - 8192.0) * (double)(ATT_HD * 2 + 8) / 1048576.0;
    if (gguf) return (1843.20 + proxy_delta_mib + win_delta_mib) / 1024.0;
    if (hot <= 0 || hot >= NEXP) return (1095.68 + proxy_delta_mib + win_delta_mib) / 1024.0;
    const int n_mx = std::min(hot, 64);
    const int n_s2 = std::max(0, std::min(hot, NEXP) - 64);
    const double exp_mib = (double)n_mx * 3.19 + (double)n_s2 * 1.641;
    return (164.48 + exp_mib + proxy_delta_mib + win_delta_mib) / 1024.0;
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

constexpr int NCX_MAX_SLOTS = ncx::max_request_slots;
constexpr auto& ncx_family = strata::models::nemochonk::kDescriptor;
static_assert(ncx_family.moe.hidden_dim == H && ncx_family.moe.latent_dim == LAT && ncx_family.moe.intermediate_dim == IDIM &&
              ncx_family.moe.num_experts == NEXP && ncx_family.moe.top_k == TOPK && ncx_family.num_residual_streams == R &&
              ncx_family.vocab_size == VOCAB, "NCX dimensions must match the NemoChonk family descriptor");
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
    void *ks = nullptr, *vs = nullptr;     // Task 18/18c: planar Q8_0 (fp16) or FP8 (f32) scales
    bf16 *ikc = nullptr;
    void *ikc_f16 = nullptr;               // Task 18: fp16 indexer key cache for sm120 exact FP16 top-k indexer
#if defined(STRATA_USE_HIP)
    void *kc_init = nullptr, *vc_init = nullptr;
    bf16 *ikc_init = nullptr;              // #11860: initial 8K dynamic hipMalloc KV buffers (restored on kv_trim)
#endif
};
struct Dsa : DsaCache {
    QLin wq, wo;
    bf16 *wk = nullptr, *wv = nullptr, *idx_wk = nullptr, *idx_wq_b = nullptr, *idx_wp = nullptr;
    bf16 *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
    ncx::KvStreamLayer kv_stream;  // populated when --kv-resident streamed host-pinned DSA KV is active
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
    QLin down_q, up_q;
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
    struct PinSlice {
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        uint64_t bytes = 0;
    };
    std::vector<PinSlice> pin_slices;   // sliced pinned host allocations (avoids Windows WDDM single-alloc ceiling & HIP compaction spikes)
    std::vector<uint8_t*> pin_ptr;      // global expert -> host pointer in pin_slices (nullptr if not pinned)
    std::vector<uint8_t*> pin_dev;      // global expert -> device-mapped pointer in pin_slices (nullptr if unmapped/not pinned)
    bool direct_pin = false;            // true when 100% of experts reside in VRAM hot slots + device-mapped pinned RAM (unlocks hipGraph!)
    uint64_t pin_bytes = 0;
    inline bool is_pinned(int g) const {
        return !pin_ptr.empty() && pin_ptr[(size_t)g] != nullptr;
    }
    inline const uint8_t* pin_host_ptr(int g) const {
        return !pin_ptr.empty() ? pin_ptr[(size_t)g] : nullptr;
    }
    inline const uint8_t* pin_dev_ptr(int g) const {
        return !pin_dev.empty() ? pin_dev[(size_t)g] : nullptr;
    }
    void free_pin() {
        for (auto& s : pin_slices) {
            if (s.h) (void)cudaFreeHost(s.h);
        }
        pin_slices.clear();
        std::fill(pin_ptr.begin(), pin_ptr.end(), nullptr);
        std::fill(pin_dev.begin(), pin_dev.end(), nullptr);
        pin_bytes = 0;
        direct_pin = false;
    }
    std::unique_ptr<uint8_t[]> h_pageable;   // stable uninitialized ordinary-pageable slabs; never resized after setup or while CPU jobs can refer to them
    std::vector<int64_t> pageable_off; // global expert -> offset in h_pageable (-1 not pageable; empty when the tier is off or setup failed)
    uint64_t pageable_bytes = 0;
    uint64_t hits = 0, misses = 0, fetch_bytes = 0, ssd_reads = 0, scratch_fetch = 0, cpu_expert_calls = 0;
    uint64_t cpu_short_layers = 0, cpu_short_experts = 0, cpu_short_pairs = 0;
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
    explicit PPReadPool(int n = 4) {
        workers.reserve((size_t)n);
        for (int i = 0; i < n; ++i) workers.emplace_back([this] { run(); });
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
    if (std::strcmp(v, "q8") == 0 || std::strcmp(v, "q8_0") == 0 || std::strcmp(v, "Q8_0") == 0 ||
        std::strcmp(v, "int8") == 0 || std::strcmp(v, "INT8") == 0) { out = NcKvType::Q8_0; return true; }
    if (std::strcmp(v, "q4") == 0 || std::strcmp(v, "q4_0") == 0 || std::strcmp(v, "Q4_0") == 0 ||
        std::strcmp(v, "int4") == 0 || std::strcmp(v, "INT4") == 0) { out = NcKvType::Q4_0; return true; }
    if (std::strcmp(v, "fp8") == 0 || std::strcmp(v, "FP8") == 0 || std::strcmp(v, "e4m3") == 0) { out = NcKvType::FP8; return true; }
    return false;
}
static NcKvType parse_kv_type() {
    const char* v = std::getenv("NCX_KV_TYPE");
    NcKvType out = NcKvType::BF16;
    if (parse_kv_type_str(v, out)) return out;
    return NcKvType::BF16;
}
static bool want_elastic_kv_budget(double budget_gib, int ctx, bool integrated = false) {
#if defined(STRATA_USE_HIP)
    (void)budget_gib; (void)ctx; (void)integrated;
    // On HIP (Windows TheRock aliases VMM BOs; Linux ROCm AMDKFD fails to reclaim VRAM on hipMemUnmap/hipMemRelease,
    // leaks ~48 MiB per reset(), hits hipMemCreate OOM at 64K/128K even after trimming 3.69 GiB from PoolArena,
    // and faults with hipErrorIllegalAddress on reset/remap in ident2), keep OOTB on plain upfront hipMalloc KV
    // (+ auto --kv-resident streamed host KV at large contexts: 8 GB @ 128K+, 12 GB @ 256K+, 16-24 GB @ 512K+).
    // Explicit opt-in remains available via --kv-grow or NCX_ELASTIC_KV=2.
    if (const char* ek = std::getenv("NCX_ELASTIC_KV")) return std::atoi(ek) >= 2;
    return false;
#else
    (void)integrated;
    if (const char* ek = std::getenv("NCX_ELASTIC_KV")) return std::atoi(ek) != 0;
    // Auto-enable CUDA VMM elastic KV on <=24.5 GiB cards (8-24 GB pool cards) OR whenever ctx > 131072
    // so startup never burns 2.5-10 GiB of VRAM for empty KV rows at 256K/512K/1M.
    return (budget_gib > 0.0 && budget_gib <= 24.5) || ctx > 131072;
#endif
}

// Layer split: the thread that owns the next stage's engine (its GPU is current there, its thread_local kernel scratch is its own). Jobs run in order.
struct SplitWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<void()>> jobs;
    bool stop = false;
    std::thread th;
    explicit SplitWorker(int dev) {
        th = std::thread([this, dev] {
            cudaSetDevice(dev);
            for (;;) {
                std::packaged_task<void()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<void> submit(std::function<void()> f) {
        std::packaged_task<void()> t(std::move(f));
        std::future<void> done = t.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(t));
        }
        cv.notify_one();
        return done;
    }
    void run(std::function<void()> f) { submit(std::move(f)).get(); }
    ~SplitWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

struct Engine;
static Engine* g_prof_engine = nullptr;
struct Engine {
    ~Engine() {
        if (cpool) cpool.reset();
        if (pp_read_pool) pp_read_pool.reset();
        if (stc) (void)cudaStreamSynchronize(stc);
        if (st2) (void)cudaStreamSynchronize(st2);
        if (st3) (void)cudaStreamSynchronize(st3);
        if (st) (void)cudaStreamSynchronize(st);
        if (sm120_ready && (sm120_kv_planar || sm120_planar_kv_store_hits > 0 || sm120_planar_kv_attn_hits > 0)) {
            std::fprintf(stderr, "[ncx-sm120] DISPATCH_SUMMARY planar_kv_store=%llu planar_kv_attn=%llu\n",
                         (unsigned long long)sm120_planar_kv_store_hits,
                         (unsigned long long)sm120_planar_kv_attn_hits);
        }
        if (sm120_v3_ready) ncx::sm120::v3_print_dispatch_summary();
#if !defined(STRATA_USE_HIP)
        if (tp_rank == 0 && tp_comm) tp_comm->print_summary();
#endif
        if (sm120_overlap_on) {
            ncx::sm120::overlap_destroy();
            sm120_overlap_on = false;
        }
        if (kv_stream_on) {
            release_tmp_kv_mirror();
            uint64_t tot_h = 0, tot_m = 0;
            uint64_t ssd_w = 0, ssd_r = 0, ssd_calls = 0, ssd_full = 0;
            size_t ssd_rb = 0;
            for (const auto& l : L) {
                if (l.mixer != 2) continue;
                if (l.dsa.kv_stream.hot_cache_ready) {
                    uint64_t h = 0, m = 0;
                    l.dsa.kv_stream.read_hot_stats(h, m);
                    tot_h += h;
                    tot_m += m;
                }
                if (l.dsa.kv_stream.ssd_spill) {
                    ssd_w += l.dsa.kv_stream.ssd_write_rows_cnt;
                    ssd_r += l.dsa.kv_stream.ssd_read_rows_cnt;
                    ssd_calls += l.dsa.kv_stream.ssd_read_calls_cnt;
                    ssd_full += l.dsa.kv_stream.ssd_full_scan_rows_equiv;
                    ssd_rb = l.dsa.kv_stream.kv_rb;
                }
            }
            if (tot_h + tot_m > 0) {
                std::fprintf(stderr, "[kv] hot-page VRAM cache stats: %llu hits, %llu misses (%.2f%% VRAM hit rate)\n",
                             (unsigned long long)tot_h, (unsigned long long)tot_m,
                             100.0 * (double)tot_h / (double)(tot_h + tot_m));
            }
            if (kv_ssd_spill_on && (ssd_w > 0 || ssd_r > 0 || ssd_full > 0)) {
                const double bytes_per_row = (double)(2u * ssd_rb);
                const double w_mib = (double)ssd_w * bytes_per_row / 1048576.0;
                const double r_mib = (double)ssd_r * bytes_per_row / 1048576.0;
                const double f_mib = (double)ssd_full * bytes_per_row / 1048576.0;
                const double red = (ssd_r > 0) ? ((double)ssd_full / (double)ssd_r) : (double)ssd_full;
                std::fprintf(stderr,
                             "[kv] E12_SSD_SPILL_STATS writes=%llu rows (%.1f MiB) selective_reads=%llu rows (%.1f MiB, %llu pread_runs) vs full_scan=%.1f MiB (%.1fx I/O reduction)\n",
                             (unsigned long long)ssd_w, w_mib, (unsigned long long)ssd_r, r_mib,
                             (unsigned long long)ssd_calls, f_mib, red);
            }
            kv_ssd_stage.release();
        }
#if defined(STRATA_USE_HIP)
        ncx::hip_iq_dump_w2_zstat();
        for (uint8_t* p : d_hip_colw2_layers) { if (p) (void)cudaFree(p); }
        d_hip_colw2_layers.clear();
        if (d_hip_colw2_ptrs) { (void)cudaFree(d_hip_colw2_ptrs); d_hip_colw2_ptrs = nullptr; }
#else
        if (prefill_lt) (void)cublasLtDestroy(prefill_lt);
#endif
        if (arch_kernels_configured) (void)cudaDeviceSynchronize();
        // Issue #11745 / #12882: explicitly unregister pinned host vectors and release pinned host allocations before destruction.
        if (h_lat_pin) { (void)cudaFreeHost(h_lat_pin); h_lat_pin = nullptr; h_lat_n = 0; }
        if (h_ycpu_pin) { (void)cudaFreeHost(h_ycpu_pin); h_ycpu_pin = nullptr; h_ycpu_n = 0; }
        if (h_lat_registered && !h_lat.empty()) {
            (void)cudaHostUnregister(h_lat.data());
            h_lat_registered = false;
        }
        if (h_ycpu_registered && !h_ycpu.empty()) {
            (void)cudaHostUnregister(h_ycpu.data());
            h_ycpu_registered = false;
        }
        if (h_ycpu_m) { (void)cudaFreeHost(h_ycpu_m); h_ycpu_m = nullptr; d_ycpu_m = nullptr; }
        if (h_cpidx_m) { (void)cudaFreeHost(h_cpidx_m); h_cpidx_m = nullptr; d_cpidx_m = nullptr; }
        if (h_emb_raw) { (void)cudaFreeHost(h_emb_raw); h_emb_raw = nullptr; }
        if (d_gdp_prep) { (void)cudaFree(d_gdp_prep); d_gdp_prep = nullptr; }
        tier.free_pin();
        if (tier.h_stage) { (void)cudaFreeHost(tier.h_stage); tier.h_stage = nullptr; }
    }
    ncx::Pack pack;
    ncx::Pack* P = &pack;  // pack the up_* loaders read from (swapped to the DMTP5 pack while it loads)
    int max_ctx = 8192, Tmax = 512;
    // Admission reads a sequence in prefill_slot. During a decode tick each row
    // belongs to a different sequence, even if its neighbours have just finished.
    int batch_slots = 1, prefill_slot = 0;
    bool use_engine_builder = false;
    bool arch_kernels_configured = false;
    ncx::LoadFailureKind load_failure = ncx::LoadFailureKind::none;
    ncx::Rejection last_builder_rejection{};
    strata::execution::BuiltExecutionPlan planned_build{};
    int planned_decode_rows = 1;
    ncx::KvStorageMode planned_kv_storage = ncx::KvStorageMode::fixed_vram;
    uint64_t planned_kv_growth_bytes = 0;
    std::function<bool(int)> reclaim_idle;  // installed only during continuous serving
    bool batch_decode = false;
    int row_slot[NCX_MAX_SLOTS]{}, row_pos[NCX_MAX_SLOTS]{};
    ncx::KvArena extra_kv[NCX_MAX_SLOTS - 1];
    ncx::KvArena& slot_kv(int slot) { return slot ? extra_kv[slot - 1] : kv_arena; }
    bool tmax_explicit = false;
    size_t idx_topk_scratch_words = 0;
    ncx::KvArena kv_arena;      // elastic KV (--kv-grow; auto on <=24.5 GiB or ctx > 131072 or NCX_ELASTIC_KV=1): mapped as the context grows, unmapped by reset()
    ncx::PoolArena pool_arena;  // VMM backing for tier.d_pool when kv_elastic is on: unmaps tail hot slots to feed long-ctx KV growth
    bool kv_elastic = false;
    bool kv_grow_checked = false;
    bool pool_elastic = false;
    bool force_pool_for_elastic_kv = false;  // FULL + elastic KV would overflow budget at full max_ctx -> use shrinkable VMM POOL
    size_t kv_headroom = 128ull << 20;  // VRAM ensure_kv_for() keeps free when the KV grows (Windows: the load-time reserve, see setup_experts)
    int kv_resident_arg = -1;   // --kv-resident <cells>: -1=auto, 0=off, >0=VRAM resident cells
    int kv_grow_arg = -1;       // --kv-grow / --no-kv-grow: -1=auto, 0=off, 1=force on
    bool kv_stream_on = false;  // true when --kv-resident streamed host-pinned DSA KV is active
    bool kv_ssd_spill_on = false; // E12: true when cold KV rows [kv_ram_cells, max_ctx) spill to SSD with selective DSA top-K reads
    int kv_resident_cells = 0;  // compact VRAM resident cell count when kv_stream_on is true
    int kv_ram_cells = 0;       // pinned Host RAM cell count when kv_stream_on is true (== max_ctx unless kv_ssd_spill_on)
    bool kv_host_dma = false;   // bulk stream-ordered prompt DMA unstage (CUDA default ON, HIP opt-in via NCX_KV_HOST_DMA=1)
    size_t kv_stream_host_bytes = 0;
    ncx::KvStreamStage kv_stage;
    ncx::KvSsdStage kv_ssd_stage;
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
#if !defined(STRATA_USE_HIP)
    strata::cuda::HeadLoRA head_loras;
    strata::cuda::HeadLoRA::Selection head_choice;
    std::vector<std::string> head_lora_paths;
#endif
    QLin lm_head_lo;  // zero-copy view of rows [0, VOCAB/2) for #12512 NCX_PEER_HEAD_SPLIT
    int peer_head_check_rem = 0;
    bf16 *final_norm = nullptr, *ones768 = nullptr;
    std::vector<uint8_t> emb_host;
    const ncx::Tensor* embed_t = nullptr;  // embedding rows are decoded on demand (host gather -> GPU decode)
    uint8_t *h_emb_raw = nullptr, *d_emb_raw = nullptr;
    size_t emb_row_bytes = 0;
    float* readout = nullptr;
    uint8_t* d_e8p = nullptr;
    uint8_t* d_sec4 = nullptr;
    uint8_t* d_r4_extra = nullptr;  // evictable surplus-VRAM R4 cache for subset of experts in tier.full
    size_t r4_extra_bytes = 0;
    bool r4_extra_active = false;
    std::vector<ncx::ExpDesc> h_tab_raw;
    ncx::ExpDesc* d_exp = nullptr;  // [n_moe * 512]
    bool sm120_ready = false;       // Blackwell sm_120a Wave-2 TU initialized
    bool sm120_iq_on = false;       // Blackwell sm_120a Wave-2 IQ routed experts (NCX_SM120_IQ=0|1)
    bool sm120_zs_on = false;       // P24 / Task 19 surplus-VRAM column-ordered lossless W2 zero-skip (NCX_W2_COLSKIP=0|1)
    bool sm120_overlap_on = false;  // Task 15 (P16): OverlappedMoe async PCIe H2D overlap for Blackwell POOL+pinned-RAM
    bool sm120_overlap_dirty = false;
    bool sm120_kv_planar = false;   // Task 18/18c: Blackwell planar Q8_0 + opt-in FP8 sparse-idx DSA attention
    bool sm120_idx_on = false;      // Task 18: Blackwell exact FP16 top-k indexer (indexer_sm120.cuh)
    bool sm120_iq_single_on = false;// Task 13e: Blackwell single-matrix IQ trunk GEMV/GEMM (iq_single_sm120.cuh)
    bool sm120_prefill_on = false;  // Task 14b: Blackwell INT8 tensor-core quantized prefill GEMM (prefill_sm120.cuh)
    bool sm120_v3_ready = false;    // Wave-3 isolated sm_120a decode TU (strictly desktop sm_120a; excludes GB10 & prompt_nemochonk)
    bool sm120_v3_routed_on = false;// Wave-3 xl_sm120.cuh routed experts (ActQ16, IQ1_S..IQ4_XS, 0 extra VRAM)
    bool sm120_v3_trunk_on = false; // Wave-3 iqd/iqm_sm120.cuh single-matrix IQ trunk + LM head (ActQ16)
    uint64_t sm120_planar_kv_store_hits = 0;
    uint64_t sm120_planar_kv_attn_hits = 0;
    std::vector<uint8_t> sm120_layer_ok;
    std::vector<uint8_t> sm120_v3_layer_ok;
    std::vector<uint8_t> sm120_zs_layer;
    const uint8_t** d_sm120_w1_ptrs = nullptr;
    const uint8_t** d_sm120_w2_ptrs = nullptr;
    std::vector<uint8_t*> d_sm120_zs_layers;
    bool ensure_kv_host_for(int tokens, bool fatal = true) {
        if (!kv_stream_on) return true;
        const int need = std::min(max_ctx, tokens);
        bool need_grow = false;
        for (const auto& l : L) {
            if (l.mixer == 2 && l.dsa.kv_stream.lazy_host &&
                (need > l.dsa.kv_stream.pinned_cells || l.dsa.kv_stream.flush_pending_)) {
                need_grow = true;
                break;
            }
        }
        if (!need_grow) return true;
        // Drain all GPU streams before calling mprotect() + cudaHostRegister() on the active KV VA range:
        // registering new chunks while in-flight GPU kernels/DMA touch earlier chunks of the same VMA can
        // deadlock inside the driver MMU/VA lock (futex_wait_queue_me at 0% GPU on Linux NVIDIA drivers).
        if (st) CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        if (st3) CK(cudaStreamSynchronize(st3));
        if (stc) CK(cudaStreamSynchronize(stc));
        bool grew = false;
        bool need_flush = false;
        size_t total_pinned = 0;
        for (auto& l : L) {
            if (l.mixer != 2 || !l.dsa.kv_stream.lazy_host) continue;
            const int before = l.dsa.kv_stream.pinned_cells;
            if (need > before || l.dsa.kv_stream.flush_pending_) {
                if (!l.dsa.kv_stream.ensure_host_pinned(need, /*verify_uva=*/false, &need_flush)) {
                    std::fprintf(stderr, "[kv] lazy host KV pin failed at %d tokens\n", need);
                    if (fatal) std::exit(5);
                    return false;
                }
                if (l.dsa.kv_stream.pinned_cells > before) grew = true;
            }
            total_pinned += l.dsa.kv_stream.pinned_host_bytes();
        }
        if (need_flush) {
            if (!ncx::kv_hip_flush_tlb()) {
                std::fprintf(stderr, "[kv] lazy host KV GPU TLB flush failed at %d tokens\n", need);
                if (fatal) std::exit(5);
                return false;
            }
            for (auto& l : L) {
                if (l.mixer == 2 && l.dsa.kv_stream.lazy_host) l.dsa.kv_stream.mark_flushed();
            }
        }
        if (grew) {
            kv_stream_host_bytes = total_pinned;
            std::fprintf(stderr, "[kv] lazy host KV grew to %d cells (pinned host RAM %.2f GiB)\n",
                         need, total_pinned / 1073741824.0);
        }
        return true;
    }
    void refresh_sm120_overlap_tables() {
        if (!sm120_overlap_on) return;
        const size_t total_experts = pack.experts.size();
        std::vector<const uint8_t*> res_ptrs(total_experts, nullptr);
        std::vector<const uint8_t*> host_ptrs(total_experts, nullptr);
        for (size_t g = 0; g < total_experts; ++g) {
            const int r = tier.res[g];
            if (r >= 0 && r < tier.nhot_active) res_ptrs[g] = tier.d_pool + tier.slot_off[(size_t)r];
            if (const uint8_t* hp = tier.pin_host_ptr((int)g)) host_ptrs[g] = hp;
        }
        (void)ncx::sm120::overlap_update_tables(res_ptrs.data(), host_ptrs.data(), st);
        sm120_overlap_dirty = false;
    }
#if defined(STRATA_USE_HIP)
    bool hip_colw2_on = false;      // P24 surplus-VRAM column-ordered lossless W2 zero-skip (NCX_W2_COLSKIP=0|1)
    std::vector<uint8_t> hip_colw2_layer_on;
    std::vector<uint8_t*> d_hip_colw2_layers;  // split per-layer hipMalloc (~804-828 MiB each, never >1 GiB)
    const uint8_t** d_hip_colw2_ptrs = nullptr;
    size_t hip_colw2_bytes = 0;
    const uint8_t* const* hip_colw2_layer_ptrs(int ms) const {
        if (!hip_colw2_on || !d_hip_colw2_ptrs || ms < 0 ||
            (size_t)ms >= hip_colw2_layer_on.size() || !hip_colw2_layer_on[(size_t)ms])
            return nullptr;
        return d_hip_colw2_ptrs + (size_t)ms * NEXP;
    }
    void evict_hip_colw2() {
        if (!hip_colw2_on) return;
        CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        for (uint8_t*& p : d_hip_colw2_layers) { if (p) { (void)cudaFree(p); p = nullptr; } }
        d_hip_colw2_layers.clear();
        if (d_hip_colw2_ptrs) { (void)cudaFree(d_hip_colw2_ptrs); d_hip_colw2_ptrs = nullptr; }
        std::fill(hip_colw2_layer_on.begin(), hip_colw2_layer_on.end(), 0);
        bytes_experts = (bytes_experts >= hip_colw2_bytes) ? (bytes_experts - hip_colw2_bytes) : 0;
        const double freed_gib = hip_colw2_bytes / 1073741824.0;
        hip_colw2_bytes = 0;
        hip_colw2_on = false;
        std::fprintf(stderr, "[kv] evicted HIP P24 col-W2 cache (freed %.2f GiB VRAM; fell back to row-major W2)\n", freed_gib);
    }
#endif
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
    const uint8_t* d_stage_base = nullptr;
    void expert_h2d(int slot, const uint8_t* src, uint32_t bytes, cudaStream_t cs, const uint8_t* d_src = nullptr);
    bool pp_readahead = [] { const char* v = std::getenv("NCX_PP_READAHEAD"); return v ? (std::atoi(v) != 0) : true; }();
    std::unique_ptr<PPReadPool> pp_read_pool;  // destroyed before tier and pack
    enum TierHome { HOME_VRAM = 0, HOME_PINNED = 1, HOME_PAGEABLE = 2, HOME_PACK = 3, HOME_COUNT = 4 };
    // The one source-of-truth for a nonresident expert. PAGEABLE remains ordinary host memory: only CPU code may dereference it directly.
    TierHome source_home(int g) const {
        if (tier.is_pinned(g)) return HOME_PINNED;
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
    bool spec_on = std::getenv("NCX_SPEC_TAIL") != nullptr && std::atoi(std::getenv("NCX_SPEC_TAIL")) != 0;  // P16: auto-engaged on near-resident pools (>=85%) unless NCX_SPEC_TAIL=0
    bool spec_env_set = std::getenv("NCX_SPEC_TAIL") != nullptr;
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
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 8192; }();  // 0 / <= Tmax: off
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
    uint8_t* d_pp_r4_stg = nullptr;         // P19: reusable R4 staging buffer inside borrowed arena (unpack once per super-batch round)
    ncx::ExpDesc* d_pp_r4_tabs = nullptr;   // P19: prebuilt R4 ExpDesc tables for staged groups [n_stg * NEXP]
    size_t pp_r4_cap_slots = 0;
    // Single-layer VRAM mirror for --kv-resident streamed-KV prefill (borrowed inside pp_begin arena, 0 permanent VRAM).
    // Eliminates ~80 GB/layer of uncached zero-copy PCIe reads during long-context prefill when kv_stream_on is active.
    void* d_pp_kv_k = nullptr;
    void* d_pp_kv_v = nullptr;
    bf16* d_pp_kv_ik = nullptr;
    int pp_kv_mirror_cells = 0;
    int pp_kv_ik_cells = 0;
    void* dsa_mir_kc = nullptr;
    void* dsa_mir_vc = nullptr;
    bf16* dsa_mir_ikc = nullptr;
    // Transient on-demand 1-layer VRAM mirror for FULL-mode or non-super-batch prefill under --kv-resident
    // (freed immediately on T <= 8 decode, reset(), or destructor; avoids zero-copy PCIe / cp.async.cg on sysmem).
    void* d_tmp_kv_k = nullptr;
    void* d_tmp_kv_v = nullptr;
    bf16* d_tmp_kv_ik = nullptr;
    int tmp_kv_cells = 0;
    int tmp_kv_ik_cells = 0;
    void release_tmp_kv_mirror() {
        if (d_tmp_kv_k) { (void)cudaFree(d_tmp_kv_k); d_tmp_kv_k = nullptr; }
        if (d_tmp_kv_v) { (void)cudaFree(d_tmp_kv_v); d_tmp_kv_v = nullptr; }
        if (d_tmp_kv_ik) { (void)cudaFree(d_tmp_kv_ik); d_tmp_kv_ik = nullptr; }
        tmp_kv_cells = 0;
        tmp_kv_ik_cells = 0;
    }
    void ensure_tmp_kv_mirror(int need_cells, size_t kv_rb, bool want_kv, bool want_ik) {
        if (need_cells <= 0) return;
        const int target = std::min(max_ctx, std::max(need_cells, (need_cells + 32767) & ~32767));
        const bool need_grow_kv = want_kv && (!d_tmp_kv_k || !d_tmp_kv_v || need_cells > tmp_kv_cells);
        const bool need_grow_ik = want_ik && (!d_tmp_kv_ik || need_cells > tmp_kv_ik_cells);
        if (!need_grow_kv && !need_grow_ik) return;
        CK(cudaStreamSynchronize(st));
        if (need_grow_kv) {
            if (d_tmp_kv_k) { (void)cudaFree(d_tmp_kv_k); d_tmp_kv_k = nullptr; }
            if (d_tmp_kv_v) { (void)cudaFree(d_tmp_kv_v); d_tmp_kv_v = nullptr; }
            tmp_kv_cells = 0;
        }
        if (need_grow_ik) {
            if (d_tmp_kv_ik) { (void)cudaFree(d_tmp_kv_ik); d_tmp_kv_ik = nullptr; }
            tmp_kv_ik_cells = 0;
        }
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        const size_t guard = 256ull << 20;
        const size_t ik_b = (size_t)target * (size_t)IDX_HD * 2u;
        const size_t kv_b = (size_t)target * kv_rb;
        if (need_grow_ik && fb > guard + ik_b) {
            if (cudaMalloc(&d_tmp_kv_ik, ik_b) == cudaSuccess) {
                tmp_kv_ik_cells = target;
                fb = (fb > ik_b) ? (fb - ik_b) : 0;
            } else {
                (void)cudaGetLastError();
                d_tmp_kv_ik = nullptr;
            }
        }
        if (need_grow_kv && fb > guard + 2u * kv_b) {
            if (cudaMalloc(&d_tmp_kv_k, kv_b) == cudaSuccess && cudaMalloc(&d_tmp_kv_v, kv_b) == cudaSuccess) {
                tmp_kv_cells = target;
            } else {
                (void)cudaGetLastError();
                if (d_tmp_kv_k) { (void)cudaFree(d_tmp_kv_k); d_tmp_kv_k = nullptr; }
                if (d_tmp_kv_v) { (void)cudaFree(d_tmp_kv_v); d_tmp_kv_v = nullptr; }
            }
        }
    }
    std::vector<PPStgGroup> pp_stg_groups;
    std::vector<int> pp_layer_g0, pp_layer_gn;
    struct SuperChunk {
        int off = 0;
        int len = 0;
        bool save_ckpt = false;
    };
    cudaEvent_t ev_super_ly[2] = {};
    float* d_lm_streams = nullptr;
    bf16* d_lm_latent = nullptr;
    double* d_lm_zacc = nullptr;
    int32_t* d_lm_ids = nullptr;
    float* d_lm_wts = nullptr;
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
        return arch.cls == ncx::ArchClass::AMPERE || arch.cls == ncx::ArchClass::ADA || arch.cls == ncx::ArchClass::BW_SMALL || arch.cls == ncx::ArchClass::BW_BIG || arch.cls == ncx::ArchClass::TURING
               || arch.cls == ncx::ArchClass::VOLTA || arch.cls == ncx::ArchClass::RDNA4 || arch.cls == ncx::ArchClass::RDNA3 || arch.cls == ncx::ArchClass::RDNA2;
    }
    int idx_tile() const {
        // NCX_IDX_TILE=N: override the score-row tile (defaults: 8 @ >=512k ctx, 16 @ >=256k, else IDX_TILE).
        static const int ov = []() {
            const char* e = std::getenv("NCX_IDX_TILE");
            return e ? std::atoi(e) : 0;
        }();
        if (ov > 0) return ov;
        if (max_ctx >= 524288) return 8;
        if (max_ctx >= 262144) return 16;
        return IDX_TILE;
    }
    void alloc_row_scratch(size_t T);
    int pp_begin(int n_tokens, int tmax, bool allow_super = false);  // returns the chunk size the caller should use for a prefill of n_tokens rows (Tmax when the borrow is not possible / not useful)
    void pp_end();
    void fetch_experts_batch(const int* gs, const int* slots, int count, cudaStream_t cs);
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
    double vision_gib_plan = 0;  // Vision pack VRAM counted in the plan (0 for Universal Dynamic Elastic GPU vision)
    bool vision_loaded_gpu = false;  // true when GPU vision is warm-kept in surplus VRAM
    bool vision_ondemand_gpu = false;  // true when Dynamic Elastic GPU vision loads on demand and immediately unloads after encoding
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
    float* d_gdp_prep = nullptr;  // sm_75 GDP recurrence v2 scratch (Tmax * GDP_HEADS * 520 floats; allocated only on CUDA sm_75)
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
    float* pp_saved_idx_scores = nullptr;
    size_t pp_saved_idx_scores_elems = 0;
    uint64_t dsa_flt_hits = 0;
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
    bool iq_pp_int8 = false;  // P18: direct INT8 prompt GEMM for GGUF IQ* shared trunk projections (NCX_IQ_PP_INT8=0|1)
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
    // Two-GPU Tensor Parallelism (E13, --tp 2 / auto on matched 2-GPU CUDA):
    // Both GPUs run all layers concurrently with 50/50 sharded GDP (12+12h), DSA (8+8h), Dense FFN (6144+6144),
    // Shared Expert (2048+2048), Disjoint EP-2 Routed Experts, and 50/50 Sharded LM Head (131072+131072).
    int tp_size = 1;
    int tp_rank = 0;
    bool tp_staged = false;
    bool defer_setup_experts = false;
    bool keep_full_lm_head = true;
    bool tp_on() const { return tp_size == 2; }
    int gdp_heads() const { return GDP_HEADS / tp_size; }
    int gdp_dq() const { return DQ / tp_size; }
    int gdp_dk() const { return DK / tp_size; }
    int gdp_dv() const { return DV / tp_size; }
    int gdp_dg() const { return DG / tp_size; }
    int gdp_dd() const { return DD / tp_size; }
    int gdp_db() const { return DB / tp_size; }
    int gdp_fused() const { return GDP_FUSED / tp_size; }
    int att_heads() const { return ATT_HEADS / tp_size; }
    int dense_inter() const { return 12288 / tp_size; }
    int shared_inter() const { return IDIM / tp_size; }
    const uint8_t* shared_emb_host = nullptr;  // Rank 1 shares Rank 0's host embedding table
#if !defined(STRATA_USE_HIP)
    std::shared_ptr<ncx::Tp2Comm> tp_comm;
#endif
    Engine* tp_peer = nullptr;           // Rank 0 -> Rank 1 engine
    std::unique_ptr<SplitWorker> tp_w;   // Rank 0 -> dedicated worker thread pinned to dev1
    std::future<void> tp_job;
    std::vector<int> tp_ids_buf;
    std::vector<uint8_t> tp_own;         // [total_experts] -> 0 or 1 disjoint EP-2 owner
    uint8_t* d_tp_own = nullptr;
    float* d_tp_part_mix = nullptr;      // [T, H] FP32 partial mixer output before AllReduce #1
    float* d_tp_part_z = nullptr;        // [T, LAT] FP32 partial routed output before fused AllReduce #1
    float* d_tp_part_ffn = nullptr;      // [T, H] FP32 partial FFN/shared output before AllReduce #2
    cudaEvent_t ev_tp_head = nullptr;
    int32_t* h_tp_amax_id = nullptr;
    float* h_tp_amax_val = nullptr;
    float* h_tp_logits = nullptr;
    size_t h_tp_logits_cap = 0;
    void tp_drain() { if (tp_job.valid()) tp_job.get(); }
    void tp_commit(int rows, int new_pos);
    void forward_tp2_worker(const int* ids, int T, bool hist);
    bool setup_experts_tp2_full(const std::vector<uint8_t>& own);
    void setup_experts_tp2_pool(const std::vector<uint8_t>& own);
    // Layer split (--layer-split K): the front engine embeds, runs blocks [0, K) and applies the final norm and the LM head; `nxt`, on its own GPU and
    // thread, runs blocks [K, end). L keeps an empty entry for every block of the other stage, so loops over L see only this engine's blocks.
    int dev = 0;
    int stage_lb = 0, stage_le = -1;  // this engine's blocks [stage_lb, stage_end()); -1 = to the last block
    Engine* nxt = nullptr;            // front only; lives until the process ends, like the front engine
    std::unique_ptr<SplitWorker> nxt_w;
    float* h_hand[2] = {};            // pinned: the wide streams of one chunk on their way between the stages, used in turn
    int hand_b = 0;
    bool pipe_next = false;           // prefill: more of the prompt follows, so go on with it while the next stage reads this chunk
    std::future<void> nxt_job;        // the last job given to the next stage without waiting for it
    void split_drain() { if (nxt_job.valid()) nxt_job.get(); }
    // DMTP-5: the drafter reads the final hidden rows of the prompt. In a pipelined prefill they come from the next stage, one chunk later.
    uint16_t* h_fin[2] = {};          // pinned, used in turn like h_hand
    bf16* d_fin = nullptr;            // the previous chunk's rows, uploaded by split_handoff
    int fin_under_way = 0, fin_rows = 0;  // rows the next stage is computing / rows in d_fin
    size_t vram_experts() const {     // experts of this engine's blocks that sit in its VRAM
        if (!tier.full) return (size_t)std::max(0, tier.nslots - tier.nscratch);
        return (size_t)NEXP * (size_t)std::count_if(L.begin(), L.end(), [](const Layer& l) { return l.ffn == 2; });
    }
    void split_commit(int rows, int new_pos);
    size_t used_base = 0;             // device memory in use before this stage loaded: --vram-gib / --split-vram-gib cap a stage's own share
    bool split_on() const { return stage_lb > 0 || stage_le >= 0; }
    bool owns(int i) const { return i >= stage_lb && (stage_le < 0 || i < stage_le); }
    int stage_end() const { return stage_le < 0 ? (int)L.size() : stage_le; }
    bool split_handoff(int T);
    void split_run_stage(int T, float* h, bool back, uint16_t* fin);
    bool peer_staged = false, peer_pool = false;
    std::vector<uint8_t> peer_own1;
    int peer_expert_count = 0;
    double peer_share0 = -1, vram_cap1_gib = 0;
    void setup_experts_peer();
    bool ensure_kv_for(int tokens, int slot = -1);
    size_t trim_kv_for(int keep_tokens);
    void clear_slot(int slot);
    void shrink_hot_pool_for_kv(size_t want_free, const char* reason = "KV growth", int min_hot = 0);
    void restore_hot_pool_after_kv(size_t target_bytes = 0);
    void trim_slot(int i, int keep = 0, bool restore = true);
    struct VisEvict { int slot; int g; uint64_t last; };
    std::vector<VisEvict> vis_ev;
    int vis_old_nhot = 0;
    size_t budget_free_vram(size_t* raw_fb = nullptr, size_t* raw_tb = nullptr) const {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (raw_fb) *raw_fb = fb;
        if (raw_tb) *raw_tb = tb;
        if (arch.integrated) return fb;
        if (vram_cap_gib > 0.0) {
            const size_t cap = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
            const size_t used = (tb > fb) ? (tb - fb) : 0;
            return (cap > used) ? std::min(fb, cap - used) : 0;
        }
        const size_t res = acfg.reserve_gib > 0.0 ? (size_t)(acfg.reserve_gib * 1073741824.0) : 0;
        return (fb > res) ? (fb - res) : 0;
    }
    bool vision_borrow_vram(size_t want_bytes, void** out_ptr = nullptr, size_t* out_bytes = nullptr, bool force = false);
    void vision_restore_vram();
    struct VisionElasticScope {
        Engine& e;
        NcxVision& vis;
        size_t prev_mapped = 0;
        size_t peak_vram_bytes = 0;
        bool borrowed_inplace = false;
        bool borrowed_vmm = false;
        bool entered = false;
        VisionElasticScope(Engine& eng, NcxVision& v) : e(eng), vis(v) {}
        ~VisionElasticScope() { release(); }
        void release() {
            if (!entered) return;
            entered = false;
            const size_t cur_v = vis.vram_bytes();
            if (cur_v > peak_vram_bytes) peak_vram_bytes = cur_v;
            if (borrowed_inplace || (vis.is_ondemand_gpu() && !vis.is_warm_keep())) {
                vis.unload_gpu();
            } else {
                vis.release_scratch();
            }
            if (borrowed_inplace) {
                e.vision_restore_vram();
                borrowed_inplace = false;
            }
            if (borrowed_vmm) {
                e.restore_hot_pool_after_kv(prev_mapped);
                borrowed_vmm = false;
            }
        }
    };
    bool encode_image_elastic(NcxVision& vis, const float* chw, int h, int w, std::vector<uint16_t>& out, int& gh, int& gw,
                              std::string& err, const std::function<bool()>& cancel_fn = {}, VisionElasticScope* batch_scope = nullptr);
    int cpu_threads = -1, cpu_admit = 3;
    static constexpr int CPU_SHORT_MAX_T = 128;
    static constexpr size_t CPU_SHORT_MAX_JOBS = 512;
    int cpu_short_max_t = [] { const char* v = std::getenv("NCX_CPU_SHORT_T"); return v ? std::max(0, std::min(256, std::atoi(v))) : CPU_SHORT_MAX_T; }();
    size_t cpu_jobs_cap = 8 * TOPK;
    double cpu_short_job_s = 0.0;      // measured amortized CPU wall seconds per 1-token expert in batch mode
    double cpu_short_ref_bytes = 0.0;  // mean slab bytes of the short-prefill calibration batch
    double link_gbs = 0;  // measured pinned H2D bandwidth at load (CPU-expert policy, nc-vast)
    double cpu_calib_ratio = std::getenv("NCX_CPU_CALIB_RATIO") ? std::atof(std::getenv("NCX_CPU_CALIB_RATIO")) : 1.0;
    bool cpu_calib = false;  // sp-itl: fast link, CPU experts kept only if the timed CPU path beats the copy path
    std::vector<uint16_t> h_lat;
    std::vector<float> h_zf, h_ycpu;
    uint16_t* h_lat_pin = nullptr;   // #12882: page-aligned cudaMallocHost on Windows HIP (avoids hipHostRegister on MSVC heap)
    float* h_ycpu_pin = nullptr;
    size_t h_lat_n = 0, h_ycpu_n = 0;
    uint16_t* h_lat_ptr() { return h_lat_pin ? h_lat_pin : h_lat.data(); }
    size_t h_lat_len() const { return h_lat_pin ? h_lat_n : h_lat.size(); }
    float* h_ycpu_ptr() { return h_ycpu_pin ? h_ycpu_pin : h_ycpu.data(); }
    bool h_lat_registered = false;
    bool h_ycpu_registered = false;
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
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
    // Windows WDDM (discrete): DXGI local budget / this process's local usage, so elastic KV growth can keep away from the
    // adapter's dedicated-memory ceiling. Filling it makes WDDM page engine memory to system RAM and every kernel crawls (#11895).
    strata::platform::VramGuard wddm_probe;
    bool wddm_probe_ready = false;
    bool wddm_snapshot(strata::platform::VramSnapshot* out) {
        if (!wddm_probe_ready) return false;
        strata::platform::VramSnapshot s = wddm_probe.sample();
        if (!(s.source & strata::platform::VramSnapshot::Dxgi) || s.dxgi_usage == 0) return false;
        if (out) *out = s;
        return true;
    }
#endif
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
    bool hip_dyn_kv = false;      // #11860: dynamic 8K->max_ctx hipMalloc KV with elastic pool-tail borrow (0 static idle reserve)
    int kv_cap_ctx = 0;
    bool hip_dyn_kv_borrowed = false;
    int kv_old_nhot = 0;
    size_t kv_pool_end = 0;
    size_t kv_pool_lo = 0;
    std::vector<VisEvict> kv_ev;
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
    void kv_ensure(int upto);
    void kv_trim();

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

    size_t dense_staged = 0, dense_fallback = 0, dense_peak = 0;
    void upload_dense(void* dst, const ncx::Tensor& t) {
#if defined(__linux__) && !defined(STRATA_USE_HIP) && defined(NCX_GGUF_DENSE_STAGE) && NCX_GGUF_DENSE_STAGE
        if (P == &pack && pack.is_gguf && !pack.sec1buf && t.synth_idx < 0 && t.bytes >= (1u << 20)) {
            if (!pack.map || t.off > pack.size || t.bytes > pack.size - t.off) {
                std::fprintf(stderr, "[ncx] invalid GGUF dense tensor span\n");
                std::exit(3);
            }
            const size_t cap = std::min<size_t>(t.bytes, 8u << 20);
            std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[cap]);
            if (buf) dense_peak = std::max(dense_peak, cap);
            size_t pos = 0;
            while (pos < t.bytes) {
                const size_t n = std::min<size_t>(cap, t.bytes - pos);
                auto* out = static_cast<uint8_t*>(dst) + pos;
                if (!buf || !pack.pread_all(buf.get(), t.off + pos, n)) {
                    // Discard any partial read. The original mapping owns the entire remaining suffix.
                    CK(cudaMemcpy(out, pack.map + t.off + pos, t.bytes - pos, cudaMemcpyHostToDevice));
                    dense_fallback += t.bytes - pos;
                    return;
                }
                // Synchronous API with a pageable source. No queued copy retains the caller's buffer.
                CK(cudaMemcpy(out, buf.get(), n, cudaMemcpyHostToDevice));
                dense_staged += n;
                pos += n;
            }
            return;
        }
#endif
        CK(cudaMemcpy(dst, P->ptr(t), t.bytes, cudaMemcpyHostToDevice));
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
            upload_dense(d_stage, *t);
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
            const bool keep_raw_sm120 = (sm120_v3_trunk_on && ncx::sm120::v3_supports_iq_code(t->code)) ||
                                        (sm120_iq_single_on && ncx::sm120::supports_iq_code(t->code)) ||
                                        (sm120_prefill_on && ncx::sm120::supports_prefill_code(t->code));
            const bool auto_r4_off = (!arch.integrated && eff_vram_gib <= 16.5 && is_iq2_xxs_build()) || keep_raw_sm120;
            const bool r4_trunk = r4e ? (std::atoi(r4e) != 0) : !auto_r4_off;
            const uint8_t r4c = r4_trunk ? ncx::r4_code_for(t->code) : 0;
            w.fwht = false;
            if (r4c != 0) {
                const size_t nsb = (size_t)(N * K / 256);
                w.code = r4c;
                w.raw = dalloc<uint8_t>(nsb * 144u, &bytes_trunk);
                ensure_stage(t->bytes);
                upload_dense(d_stage, *t);
                ncx::launch_repack_iq_to_r4(t->code, d_stage, w.raw, nsb, st);
                CK(cudaStreamSynchronize(st));
            } else {
                w.code = t->code;
                w.raw = dalloc<uint8_t>((size_t)t->bytes + 16u, &bytes_trunk);
                CK(cudaMemset(w.raw + (size_t)t->bytes, 0, 16u));
                upload_dense(w.raw, *t);
            }
#endif
            if (name.find("layers.") == 0 || name == "output.weight")
                wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
            return w;
        }
        const bool ok_qsub = (t->code == ncx::C_S4_K || t->code == ncx::C_S3_K || t->code == ncx::C_MXFP4);
        if ((t->code != ncx::C_S8_K && !ok_qsub) || (K % 256) != 0) {
            w.bf = up_bf16(name, N, K);
            return w;
        }
        if (t->numel() != N * K || K % 256) {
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

    // TP=2 cleanroom tensor slicing helpers (row-slice, multi-range row-slice, and 256-aligned column-slice across ALL codecs)
    QLin up_q_from_host(const std::string& name, int code, bool fwht,
                        const uint8_t* raw_src, size_t raw_bytes,
                        const uint8_t* mx_hi_src, size_t mx_hi_bytes,
                        int64_t N, int64_t K) {
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        if (ncx::code_is_gguf_iq(code) && (K % 256) == 0) {
#if defined(STRATA_USE_HIP)
            w.code = code;
            w.fwht = false;
            w.raw = dalloc<uint8_t>(raw_bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
#else
            const char* r4e = std::getenv("NCX_R4_TRUNK");
            const double eff_vram_gib = (vram_cap_gib > 0.0)
                ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
                : (double)arch.vram_bytes / 1073741824.0;
            const bool keep_raw_sm120 = (sm120_v3_trunk_on && ncx::sm120::v3_supports_iq_code(code)) ||
                                        (sm120_iq_single_on && ncx::sm120::supports_iq_code(code)) ||
                                        (sm120_prefill_on && ncx::sm120::supports_prefill_code(code));
            const bool auto_r4_off = (!arch.integrated && eff_vram_gib <= 16.5 && is_iq2_xxs_build()) || keep_raw_sm120;
            const bool r4_trunk = r4e ? (std::atoi(r4e) != 0) : !auto_r4_off;
            const uint8_t r4c = r4_trunk ? ncx::r4_code_for(code) : 0;
            w.fwht = false;
            if (r4c != 0) {
                const size_t nsb = (size_t)(N * K / 256);
                w.code = r4c;
                w.raw = dalloc<uint8_t>(nsb * 144u, &bytes_trunk);
                ensure_stage(raw_bytes);
                CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
                ncx::launch_repack_iq_to_r4(code, d_stage, w.raw, nsb, st);
                CK(cudaStreamSynchronize(st));
            } else {
                w.code = code;
                w.raw = dalloc<uint8_t>(raw_bytes + 16u, &bytes_trunk);
                CK(cudaMemset(w.raw + raw_bytes, 0, 16u));
                CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            }
#endif
            if (name.find("layers.") == 0) wscratch_elems = std::max(wscratch_elems, (size_t)(N * K));
            return w;
        }
        const bool ok_qsub = (code == ncx::C_S4_K || code == ncx::C_S3_K || code == ncx::C_MXFP4);
        if ((code != ncx::C_S8_K && !ok_qsub) || (K % 256) != 0) {
            bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
            if (code == ncx::C_BF16) {
                CK(cudaMemcpy(d, raw_src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
            } else if (code == ncx::C_F32) {
                std::vector<uint16_t> tmp((size_t)(N * K));
                const float* f = reinterpret_cast<const float*>(raw_src);
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
                CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
            } else {
                ensure_stage(raw_bytes);
                CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
                ncx::launch_decode_bf16(code, d_stage, (int)N, (int)K, fwht, d_e8p, d, st);
                CK(cudaStreamSynchronize(st));
            }
            w.bf = d;
            return w;
        }
        w.code = code;
        w.fwht = (code == ncx::C_MXFP4) ? false : fwht;
        if (code == ncx::C_S8_K) {
            w.q = dalloc<int8_t>((size_t)(N * K), &bytes_trunk);
            w.sc = dalloc<float>((size_t)(N * K / 64), &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s8(d_stage, (size_t)(N * K / 256), w.q, w.sc, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_S4_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 2), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s4(d_stage, nsb, w.raw, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_S3_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 4), &bytes_trunk);
            w.hi = dalloc<uint8_t>((size_t)(N * K / 8), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s3(d_stage, nsb, w.raw, w.hi, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_MXFP4) {
            w.raw = dalloc<uint8_t>(raw_bytes, &bytes_trunk);
            w.hi = dalloc<uint8_t>(mx_hi_bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(w.hi, mx_hi_src, mx_hi_bytes, cudaMemcpyHostToDevice));
        }
        if (name.find("layers.") == 0) wscratch_elems = std::max(wscratch_elems, (size_t)(N * K));
        return w;
    }

    QLin up_q_row_slice(const std::string& name, int64_t N_full, int64_t K, int64_t row0, int64_t N_sub) {
        if (row0 == 0 && N_sub == N_full) return up_q(name, N_full, K);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) {
            std::fprintf(stderr, "tensor %s: bad shape for row slice (%lld != %lld x %lld)\n",
                         name.c_str(), (long long)t->numel(), (long long)N_full, (long long)K);
            std::exit(3);
        }
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N_full * (size_t)K / 2u;
            const size_t wb = (size_t)N_sub * (size_t)K / 2u;
            const size_t sb = (size_t)N_sub * (size_t)K / 32u;
            return up_q_from_host(name, t->code, false,
                                  src + (size_t)row0 * (size_t)K / 2u, wb,
                                  src + full_wb + (size_t)row0 * (size_t)K / 32u, sb, N_sub, K);
        }
        const size_t rb = (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K);
        return up_q_from_host(name, t->code, t->fwht,
                              src + (size_t)row0 * rb, (size_t)N_sub * rb, nullptr, 0, N_sub, K);
    }

    QLin up_q_row_slices(const std::string& name, int64_t N_full, int64_t K,
                         const std::vector<std::pair<int64_t, int64_t>>& ranges) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) {
            std::fprintf(stderr, "tensor %s: bad shape for multi-range row slice\n", name.c_str());
            std::exit(3);
        }
        int64_t N_tot = 0;
        for (const auto& rg : ranges) N_tot += rg.second;
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N_full * (size_t)K / 2u;
            std::vector<uint8_t> raw_buf((size_t)N_tot * (size_t)K / 2u);
            std::vector<uint8_t> hi_buf((size_t)N_tot * (size_t)K / 32u);
            size_t ro = 0, ho = 0;
            for (const auto& rg : ranges) {
                const size_t wb = (size_t)rg.second * (size_t)K / 2u;
                const size_t sb = (size_t)rg.second * (size_t)K / 32u;
                std::memcpy(raw_buf.data() + ro, src + (size_t)rg.first * (size_t)K / 2u, wb);
                std::memcpy(hi_buf.data() + ho, src + full_wb + (size_t)rg.first * (size_t)K / 32u, sb);
                ro += wb;
                ho += sb;
            }
            return up_q_from_host(name, t->code, false, raw_buf.data(), raw_buf.size(), hi_buf.data(), hi_buf.size(), N_tot, K);
        }
        const size_t rb = (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K);
        std::vector<uint8_t> buf((size_t)N_tot * rb);
        size_t off = 0;
        for (const auto& rg : ranges) {
            const size_t nb = (size_t)rg.second * rb;
            std::memcpy(buf.data() + off, src + (size_t)rg.first * rb, nb);
            off += nb;
        }
        return up_q_from_host(name, t->code, t->fwht, buf.data(), buf.size(), nullptr, 0, N_tot, K);
    }

    QLin up_q_col_slice(const std::string& name, int64_t N, int64_t K_full, int64_t col0, int64_t K_sub) {
        if (col0 == 0 && K_sub == K_full) return up_q(name, N, K_full);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K_full || (col0 % 256) != 0 || (K_sub % 256) != 0) {
            std::fprintf(stderr, "tensor %s: bad shape for col slice (col0=%lld K_sub=%lld K_full=%lld)\n",
                         name.c_str(), (long long)col0, (long long)K_sub, (long long)K_full);
            std::exit(3);
        }
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N * (size_t)K_full / 2u;
            const size_t rwf = (size_t)K_full / 2u, rws = (size_t)K_sub / 2u, cwo = (size_t)col0 / 2u;
            const size_t rhf = (size_t)K_full / 32u, rhs = (size_t)K_sub / 32u, cho = (size_t)col0 / 32u;
            std::vector<uint8_t> raw_buf((size_t)N * rws);
            std::vector<uint8_t> hi_buf((size_t)N * rhs);
            for (int64_t r = 0; r < N; ++r) {
                std::memcpy(raw_buf.data() + (size_t)r * rws, src + (size_t)r * rwf + cwo, rws);
                std::memcpy(hi_buf.data() + (size_t)r * rhs, src + full_wb + (size_t)r * rhf + cho, rhs);
            }
            return up_q_from_host(name, t->code, false, raw_buf.data(), raw_buf.size(), hi_buf.data(), hi_buf.size(), N, K_sub);
        }
        const size_t sb_bytes = (size_t)ncx::matrix_bytes(t->code, 1, 256);
        const size_t sb_full = (size_t)(K_full / 256);
        const size_t sb0 = (size_t)(col0 / 256);
        const size_t sb_sub = (size_t)(K_sub / 256);
        if (sb_bytes == 0 || sb_full * sb_bytes != (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K_full)) {
            // Non-block-256 fallback (e.g. BF16/F32): decode full to BF16 and slice columns on GPU
            const size_t esz = (t->code == ncx::C_F32) ? 4u : 2u;
            if (t->code == ncx::C_BF16 || t->code == ncx::C_F32) {
                std::vector<uint8_t> buf((size_t)N * (size_t)K_sub * esz);
                for (int64_t r = 0; r < N; ++r)
                    std::memcpy(buf.data() + (size_t)r * (size_t)K_sub * esz,
                                src + ((size_t)r * (size_t)K_full + (size_t)col0) * esz, (size_t)K_sub * esz);
                return up_q_from_host(name, t->code, false, buf.data(), buf.size(), nullptr, 0, N, K_sub);
            }
            std::fprintf(stderr, "tensor %s: unsupported codec %d for column slice\n", name.c_str(), t->code);
            std::exit(3);
        }
        const size_t row_sub_b = sb_sub * sb_bytes;
        const size_t row_full_b = sb_full * sb_bytes;
        const size_t col_off_b = sb0 * sb_bytes;
        std::vector<uint8_t> buf((size_t)N * row_sub_b);
        for (int64_t r = 0; r < N; ++r) {
            std::memcpy(buf.data() + (size_t)r * row_sub_b, src + (size_t)r * row_full_b + col_off_b, row_sub_b);
        }
        return up_q_from_host(name, t->code, t->fwht, buf.data(), buf.size(), nullptr, 0, N, K_sub);
    }

    bf16* up_bf16_slice(const std::string& name, int64_t N_full, int64_t K, int64_t row0, int64_t N_sub) {
        if (row0 == 0 && N_sub == N_full) return up_bf16(name, N_full, K);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) { std::fprintf(stderr, "tensor %s: bad shape for bf16 slice\n", name.c_str()); std::exit(3); }
        bf16* d = dalloc<bf16>((size_t)(N_sub * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src + (size_t)(row0 * K) * 2u, (size_t)(N_sub * K) * 2u, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N_sub * K));
            const float* f = reinterpret_cast<const float*>(src) + (size_t)(row0 * K);
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2u, cudaMemcpyHostToDevice));
        } else {
            bf16* full_d = dalloc<bf16>((size_t)(N_full * K));
            ensure_stage(t->bytes);
            upload_dense(d_stage, *t);
            ncx::launch_decode_bf16(t->code, d_stage, (int)N_full, (int)K, t->fwht, d_e8p, full_d, st);
            CK(cudaMemcpyAsync(d, full_d + (size_t)(row0 * K), (size_t)(N_sub * K) * 2u, cudaMemcpyDeviceToDevice, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaFree(full_d));
        }
        return d;
    }

    bf16* up_bf16_row_slices(const std::string& name, int64_t N_full, int64_t K,
                             const std::vector<std::pair<int64_t, int64_t>>& ranges) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) { std::fprintf(stderr, "tensor %s: bad shape for bf16 row slices\n", name.c_str()); std::exit(3); }
        int64_t N_tot = 0;
        for (const auto& rg : ranges) N_tot += rg.second;
        bf16* d = dalloc<bf16>((size_t)(N_tot * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            std::vector<uint16_t> buf((size_t)(N_tot * K));
            size_t off = 0;
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                std::memcpy(buf.data() + off, src + (size_t)(rg.first * K) * 2u, ne * 2u);
                off += ne;
            }
            CK(cudaMemcpy(d, buf.data(), buf.size() * 2u, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> buf((size_t)(N_tot * K));
            size_t off = 0;
            const float* f = reinterpret_cast<const float*>(src);
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                for (size_t i = 0; i < ne; ++i) buf[off + i] = f2bf(f[(size_t)(rg.first * K) + i]);
                off += ne;
            }
            CK(cudaMemcpy(d, buf.data(), buf.size() * 2u, cudaMemcpyHostToDevice));
        } else {
            bf16* full_d = dalloc<bf16>((size_t)(N_full * K));
            ensure_stage(t->bytes);
            upload_dense(d_stage, *t);
            ncx::launch_decode_bf16(t->code, d_stage, (int)N_full, (int)K, t->fwht, d_e8p, full_d, st);
            size_t off = 0;
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                CK(cudaMemcpyAsync(d + off, full_d + (size_t)(rg.first * K), ne * 2u, cudaMemcpyDeviceToDevice, st));
                off += ne;
            }
            CK(cudaStreamSynchronize(st));
            CK(cudaFree(full_d));
        }
        return d;
    }

    float* up_f32_slice(const std::string& name, int64_t n_full, int64_t off, int64_t n_sub) {
        if (off == 0 && n_sub == n_full) return up_f32(name, n_full);
        const ncx::Tensor* t = need(name);
        if (t->numel() != n_full || t->code != ncx::C_F32) { std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n_full); std::exit(3); }
        float* d = dalloc<float>((size_t)n_sub, &bytes_trunk);
        CK(cudaMemcpy(d, P->ptr(*t) + (size_t)off * 4u, (size_t)n_sub * 4u, cudaMemcpyHostToDevice));
        return d;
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
    // NCX_TRUNK_F32 (opt-in): on pre-Volta CUDA (sm < 70, arch bf16_f32) a dequantised trunk weight sits in
    // d_wscratch, so bf16_f32_scratch() refuses it (w == d_wscratch) and nc_bf16_linear() falls into its 4-row
    // GEMV loop, which re-reads the whole weight matrix once per 4 rows (M/4 weight passes per GEMM). A dedicated
    // FP32 scratch keeps the cuBLAS SGEMM path open for those calls. Same guard set as bf16_f32_scratch()
    // (M > 8, main stream only); on allocation failure the GEMV fallback stays. On sm_60 the FP16 trunk path
    // discussed in #12109 is the faster route; this one targets sm_61/62, where FP16 runs at a fraction of FP32.
    float* d_trunk_f32 = nullptr;
    size_t trunk_f32_floats = 0;
    bf16* trunk_f32_scratch(int N, int K, int M) {
#if !defined(STRATA_USE_HIP)
        static const bool trunk_f32_on = std::getenv("NCX_TRUNK_F32") && std::atoi(std::getenv("NCX_TRUNK_F32")) != 0;
        if (!trunk_f32_on || M <= 8 || bf16_f32_stream == nullptr || st != bf16_f32_stream) return nullptr;
        const size_t need = (size_t)N * K + (size_t)M * ((size_t)K + N);  // w_f32 + a_f32 + c_f32, as in nc_bf16_linear
        if (need > trunk_f32_floats) {
            float* p = nullptr;
            if (cudaMalloc((void**)&p, need * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
            cudaFree(d_trunk_f32);
            d_trunk_f32 = p;
            trunk_f32_floats = need;
        }
        return reinterpret_cast<bf16*>(d_trunk_f32);
#else
        (void)N; (void)K; (void)M;
        return nullptr;
#endif
    }
#if defined(STRATA_USE_HIP)
    // Race-free scratch placement inside [xs.h, xs.h + h_cap*4): carves aligned a16[Mt*K] and c16[Mt*nsl]
    // strictly disjoint from both full input [x, x + M*K*2) and full output [y, y + M*y_ld*y_elem_bytes) so
    // aliased buffers (d_dense_inter, d_shared_inter, d_gdp_fused, d_dsa_*) never race with a16/c16 (#12600).
    // Picking the largest free segment keeps a16 invariant across gdp_in_f16() projections (a16_ready=true).
    struct HipF16Plan {
        __half* a16 = nullptr;
        __half* c16 = nullptr;
        int nsl = 0;
    };
    HipF16Plan hip_f16_place(const void* x, const void* y, int M, int N, int y_ld, int K, size_t y_elem_bytes, int M_tile) const {
        HipF16Plan plan{};
        if (!xs.h || M <= 0 || N <= 0 || y_ld <= 0 || K <= 0) return plan;
        const int Mt = (M_tile > 0 && M_tile < M) ? M_tile : M;
        const size_t h_cap = (size_t)Tcap * TOPK * IDIM;
        const uintptr_t h_lo = reinterpret_cast<uintptr_t>(xs.h);
        const uintptr_t h_hi = h_lo + h_cap * sizeof(float);
        const size_t a16_bytes = (((size_t)Mt * (size_t)K * sizeof(__half)) + 255u) & ~(size_t)255u;
        auto align_up = [](uintptr_t p) -> uintptr_t { return (p + 255u) & ~(uintptr_t)255u; };
        auto align_dn = [](uintptr_t p) -> uintptr_t { return p & ~(uintptr_t)255u; };

        struct Seg { uintptr_t lo, hi; };
        Seg segs[4] = {{h_lo, h_hi}};
        int nseg = 1;
        auto subtract = [&](const void* ptr, size_t bytes) {
            if (!ptr || bytes == 0) return;
            const uintptr_t flo = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t fhi = flo + bytes;
            Seg nxt[4];
            int nn = 0;
            for (int i = 0; i < nseg; ++i) {
                if (fhi <= segs[i].lo || flo >= segs[i].hi) {
                    if (nn < 4) nxt[nn++] = segs[i];
                } else {
                    if (flo > segs[i].lo && nn < 4) nxt[nn++] = {segs[i].lo, flo};
                    if (fhi < segs[i].hi && nn < 4) nxt[nn++] = {fhi, segs[i].hi};
                }
            }
            nseg = nn;
            for (int i = 0; i < nn; ++i) segs[i] = nxt[i];
        };
        const uintptr_t mix_lo = reinterpret_cast<uintptr_t>(d_gdp_fused);
        const uintptr_t gdp_hi = d_gdp_onorm ? (reinterpret_cast<uintptr_t>(d_gdp_onorm) + (size_t)Tcap * DG * sizeof(bf16)) : mix_lo;
        const uintptr_t dsa_hi = d_split_ml ? (reinterpret_cast<uintptr_t>(d_split_ml) + split_slots_cap * ATT_HEADS * 2u * sizeof(float)) : mix_lo;
        const uintptr_t mix_hi = std::min(h_hi, std::max(gdp_hi, dsa_hi));
        const uintptr_t x_lo = reinterpret_cast<uintptr_t>(x);
        const uintptr_t y_lo = reinterpret_cast<uintptr_t>(y);
        if (d_gdp_fused && mix_lo >= h_lo && mix_lo < mix_hi &&
            ((x_lo >= mix_lo && x_lo < mix_hi) || (y_lo >= mix_lo && y_lo < mix_hi))) {
            // Mixer GEMM (GDP or DSA): preserve all live aliased mixer intermediates (d_dsa_*, d_idx_*, d_gdp_*).
            subtract(reinterpret_cast<const void*>(mix_lo), (size_t)(mix_hi - mix_lo));
        }
        subtract(y, (size_t)M * (size_t)y_ld * y_elem_bytes);
        subtract(x, (size_t)M * (size_t)K * sizeof(bf16));

        uintptr_t best_lo = 0;
        size_t best_len = 0;
        for (int i = 0; i < nseg; ++i) {
            const uintptr_t s0 = align_up(segs[i].lo), s1 = align_dn(segs[i].hi);
            if (s1 > s0 && (size_t)(s1 - s0) >= a16_bytes) {
                const size_t c_len = (size_t)(s1 - s0) - a16_bytes;
                if (c_len > best_len) { best_lo = s0; best_len = c_len; }
            }
        }
        const int nsl = (int)std::min<size_t>((size_t)N, ((best_len / sizeof(__half)) / (size_t)Mt) & ~(size_t)7u);
        if (nsl > 0) {
            plan.a16 = reinterpret_cast<__half*>(best_lo);
            plan.c16 = reinterpret_cast<__half*>(best_lo + a16_bytes);
            plan.nsl = nsl;
        }
        return plan;
    }
    // RDNA2 rocBLAS/Tensile hits a performance cliff on FP16 GEMM when K > 4096 and M > 2048
    // (e.g. dense_ffn W2: N=3072, M=4096, K=12288). Tiling M <= 2048 stays on the fast fdot2 path,
    // halves a16 + c16 scratch, and preserves exact single-pass FP32 K-accumulation (beta = 0).
    static int hip_f16_m_step(int M, int K) { return (K > 4096 && M > 2048) ? 2048 : M; }
#endif
    // ld_y / y_off write the N outputs into columns [y_off, y_off + N) of a row-major [M, ld_y] matrix; a16_ready: a16 already holds x as FP16 (RDNA2 fast path only)
    void bf16_linear(const bf16* x, const bf16* w, bf16* y, int M, int N, int K, int ld_y = 0, int y_off = 0, bool a16_ready = false) {
        // E9: keep wide verify windows (T = 9..32) 0-ULP bit-identical to T = 1 row-invariant GEMV.
        if (record_hist && M > 8) {
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                bf16_linear(x + (size_t)r0 * K, w, y + (size_t)r0 * N, mm, N, K);
            }
            return;
        }
#if defined(STRATA_USE_HIP)
        static const bool hip_f16_bf = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (hip_f16_bf && w != d_wscratch && arch.cls == ncx::ArchClass::RDNA2 && M > 8 && M <= Tcap && xs.h && (K & 7) == 0 && (size_t)N * (size_t)K <= wscratch_elems) {
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)N * (size_t)K));
            const int out_ld = ld_y > 0 ? ld_y : N;
            const int m_step = hip_f16_m_step(M, K);
            const HipF16Plan pl = hip_f16_place(x, y, M, N, out_ld, K, sizeof(bf16), m_step);
            if (pl.nsl > 0) {
                __half* w16 = reinterpret_cast<__half*>(d_wscratch);
                ncx::launch_bf16_to_h(w, w16, (size_t)N * (size_t)K, st);
                cublasSetStream(cb, st);
                const float one = 1.0f, zero = 0.0f;
                for (int m0 = 0; m0 < M; m0 += m_step) {
                    const int mm = std::min(m_step, M - m0);
                    if (!a16_ready || m_step < M) ncx::launch_bf16_to_h(x + (size_t)m0 * (size_t)K, pl.a16, (size_t)mm * (size_t)K, st);
                    for (int n0 = 0; n0 < N; n0 += pl.nsl) {
                        const int nn = std::min(pl.nsl, N - n0);
                        const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, mm, K, &one, w16 + (size_t)n0 * K, CUDA_R_16F, K, pl.a16, CUDA_R_16F, K, &zero,
                                                              pl.c16, CUDA_R_16F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 bf16_linear GEMM failed (%d)\n", (int)s); std::exit(2); }
                        ncx::launch_slice_out_h_bf16(pl.c16, mm, nn, out_ld, y_off + n0, y + (size_t)m0 * (size_t)out_ld, st);
                    }
                }
                return;
            }
        }
#else
        (void)ld_y; (void)y_off; (void)a16_ready;
        if (prefill_lt && M > 8) return prefill_projection(x, w, y, CUDA_R_16BF, M, N, K);
#endif
        bf16* sc = bf16_f32_scratch(w, M, N, K, true);
        nc_bf16_linear(cb, x, w, y, M, N, K, st, sc ? sc : trunk_f32_scratch(N, K, M));
    }
    void bf16_linear(const bf16* x, const bf16* w, float* y, int M, int N, int K) {
        if (record_hist && M > 8) {
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                bf16_linear(x + (size_t)r0 * K, w, y + (size_t)r0 * N, mm, N, K);
            }
            return;
        }
#if !defined(STRATA_USE_HIP)
        if (prefill_lt && M > 8) return prefill_projection(x, w, y, CUDA_R_32F, M, N, K);
#endif
        nc_bf16_linear_f32(cb, x, w, y, M, N, K, st, bf16_f32_scratch(w, M, N, K, false));
    }

    // sp-pp-old: sm_70 / sm_75 have no BF16 / TF32 tensor cores and nc_bf16_linear without its sm_75 scratch loops 4-row GEMVs over the whole weight
    // matrix. Prefill rows (M > 8) of the trunk run on FP16 tensor cores instead: weights dequantised to FP16, activations bf16 -> fp16, FP32 accumulate.
    bool f16tc = false;             // NVIDIA sm_70 / sm_75, NCX_F16_TRUNK=0 turns it off
    __half* d_a16 = nullptr;        // [Tmax, 12288] activation rows as FP16
    float* d_c32 = nullptr;         // GEMM tile of the output (FP32), sliced over N when M * N does not fit
    size_t c32_elems = 0;
    bool trunk_f16(const QLin& w, const bf16* x, int M, bf16* yb, float* yf, void* wscr, int ld_y = 0, int y_off = 0, bool a16_ready = false) {
#if defined(STRATA_USE_HIP)
        static const bool hip_f16_on = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (!hip_f16_on || arch.cls != ncx::ArchClass::RDNA2 || !w.is_iq() || !xs.h || !wscr || M <= 8 || M > Tcap || (w.K & 7)) return false;
        const int out_ld = ld_y > 0 ? ld_y : w.N;
        const void* y_ptr = yb ? static_cast<const void*>(yb) : static_cast<const void*>(yf);
        const size_t y_eb = yb ? sizeof(bf16) : sizeof(float);
        const int m_step = hip_f16_m_step(M, w.K);
        const HipF16Plan pl = hip_f16_place(x, y_ptr, M, w.N, out_ld, w.K, y_eb, m_step);
        if (pl.nsl <= 0) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        for (int m0 = 0; m0 < M; m0 += m_step) {
            const int mm = std::min(m_step, M - m0);
            if (!a16_ready || m_step < M) ncx::launch_bf16_to_h(x + (size_t)m0 * (size_t)w.K, pl.a16, (size_t)mm * (size_t)w.K, st);
            for (int n0 = 0; n0 < w.N; n0 += pl.nsl) {
                const int nn = std::min(pl.nsl, w.N - n0);
                const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, mm, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, pl.a16, CUDA_R_16F, w.K, &zero,
                                                      pl.c16, CUDA_R_16F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
                if (yb) ncx::launch_slice_out_h_bf16(pl.c16, mm, nn, out_ld, y_off + n0, yb + (size_t)m0 * (size_t)out_ld, st);
                else ncx::launch_slice_out_h_f32(pl.c16, mm, nn, out_ld, y_off + n0, yf + (size_t)m0 * (size_t)out_ld, st);
            }
        }
        return true;
#else
        (void)ld_y; (void)y_off; (void)a16_ready;
        __half* a16 = xs.a ? reinterpret_cast<__half*>(xs.a) : d_a16;
        float* c32 = xs.h ? xs.h : d_c32;
        const size_t c32_cap = (xs.h ? (size_t)Tcap * TOPK * IDIM : c32_elems);
        if (!f16tc || !a16 || !c32 || !wscr || M > Tcap || w.K > 12288 || (w.K & 7)) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st);
        else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, w16, st);
        else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st);
        ncx::launch_bf16_to_h(x, a16, (size_t)M * w.K, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        const int nsl = (int)std::min<size_t>((size_t)w.N, (c32_cap / (size_t)M) & ~(size_t)7);
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, M, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, a16, CUDA_R_16F, w.K, &zero,
                                                  c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
            if (yb) ncx::launch_slice_out_bf16(c32, M, nn, w.N, n0, yb, st);
            else ncx::launch_slice_out_f32(c32, M, nn, w.N, n0, yf, st);
        }
        return true;
#endif
    }
    // RDNA2 prefill of a split GDP input projection (q, k, v, gate IQ + decay, beta BF16): x goes to FP16 once and each projection is written straight
    // into its columns of the [T, GDP_FUSED] row, so the six separate outputs and the pack launch are not needed.
    bool gdp_in_f16(const Gdp& g, bf16* dst, int T) {
#if defined(STRATA_USE_HIP)
        static const bool f16_on = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (!f16_on || record_hist || arch.cls != ncx::ArchClass::RDNA2 || T <= 8 || T > Tcap || !xs.h || (H & 7)) return false;
        const QLin* p = g.w_in_parts;
        for (int i = 0; i < 4; ++i) if (!p[i].is_iq()) return false;
        if (!p[4].bf || !p[5].bf || (size_t)DB * H > wscratch_elems) return false;
        size_t need = 0;
        for (int i = 0; i < 4; ++i) need = std::max(need, (size_t)p[i].N * (size_t)p[i].K);
        if (need > wscratch_elems) return false;
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, need));
        const int col[4] = {0, DQ, DQ + DK, DQ + DK + DV};
        if (!trunk_f16(p[0], d_normed, T, dst, nullptr, d_wscratch, GDP_FUSED, col[0], false)) return false;
        for (int i = 1; i < 4; ++i)
            if (!trunk_f16(p[i], d_normed, T, dst, nullptr, d_wscratch, GDP_FUSED, col[i], true)) return false;
        bf16_linear(d_normed, p[4].bf, dst, T, DD, H, GDP_FUSED, DQ + DK + DV + DG, true);
        bf16_linear(d_normed, p[5].bf, dst, T, DB, H, GDP_FUSED, DQ + DK + DV + DG + DD, true);
        return true;
#else
        (void)g; (void)dst; (void)T;
        return false;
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
    // P18: direct INT8 prompt GEMM for GGUF IQ* shared trunk projections (eliminates BF16 dequant + cuBLAS/hipBLAS detour).
    // Uses existing d_wscratch (1.0625 * N * K bytes <= 2 * N * K bytes of BF16 scratch -> 0 extra VRAM).
    bool qlin_iq_int8(const QLin& w, const bf16* x, int M, bool act, bf16* y) {
        if (!iq_pp_int8 || M < 64 || (w.K % 256) != 0 || (w.N % 128) != 0) return false;
#if defined(STRATA_USE_HIP)
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
        int8_t* wq = reinterpret_cast<int8_t*>(d_wscratch);
        const size_t sc_off = (((size_t)w.N * (size_t)w.K) + 255u) & ~size_t{255};
        float* wsc = reinterpret_cast<float*>(wq + sc_off);
        ncx::launch_decode_iq_to_q8_64(w.code, w.raw, w.N, w.K, wq, wsc, st);
        if (act) return ncx::launch_gemm_q8_wmma_act_bf16(wq, wsc, x, M, w.N, w.K, false, CLAMP, y, st);
        return ncx::launch_gemm_q8_wmma_bf16(wq, wsc, x, M, w.N, w.K, false, y, st);
#else
        if (!use_pp) return false;
        const int step = ncx::pp_trunk_ready(M, w.K) ? M : ncx::pp_trunk_tile_rows(M, w.K);
        if (step <= 0) return false;
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
        int8_t* wq = reinterpret_cast<int8_t*>(d_wscratch);
        const size_t sc_off = (((size_t)w.N * (size_t)w.K) + 255u) & ~size_t{255};
        float* wsc = reinterpret_cast<float*>(wq + sc_off);
        ncx::launch_decode_iq_to_q8_64(w.code, w.raw, w.N, w.K, wq, wsc, st);
        for (int row0 = 0; row0 < M; row0 += step) {
            const int mc = std::min(step, M - row0);
            ncx::launch_pp_gemm_bf16(wq, wsc, x + (size_t)row0 * w.K, mc, w.N, w.K, false, act, CLAMP, y + (size_t)row0 * w.N, st);
        }
        return true;
#endif
    }
    // y[M,N] (bf16) = W x[M,K]
    void qlin(const QLin& w, const bf16* x, int M, bf16* y, bool x_prequant = false) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            // E9: CUDA IQ trunk GEMV supports MT=16 single-pass weight reads (0-ULP bit-exact with M=1).
            if (w.is_iq() && !w.bf) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_bf16(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, false, CLAMP, y + (size_t)r0 * w.N, st);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (w.bf) { bf16_linear(x, w.bf, y, M, w.N, w.K); return; }
        if (w.is_iq()) {
            if (M <= 8) {
                if (sm120_v3_trunk_on &&
                    ncx::sm120::v3_launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
                if (sm120_iq_single_on && (M == 1 || M == 4 || M == 8) &&
                    ncx::sm120::launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
                ncx::launch_gemv_iq_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st, x_prequant);
                return;
            }
            if (sm120_prefill_on && M >= 16 &&
                ncx::sm120::launch_prefill_dense_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
            if (qlin_iq_int8(w, x, M, false, y)) return;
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
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            if (w.is_iq()) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_bf16(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, true, CLAMP, y + (size_t)r0 * w.N, st);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin_act(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (w.is_iq()) {
            if (M <= 8) {
                if (sm120_v3_trunk_on &&
                    ncx::sm120::v3_launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
                if (sm120_iq_single_on && (M == 1 || M == 4 || M == 8) &&
                    ncx::sm120::launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
                ncx::launch_gemv_iq_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st);
                return;
            }
            if (sm120_prefill_on && M >= 16 &&
                ncx::sm120::launch_prefill_dense_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
            if (qlin_iq_int8(w, x, M, true, y)) return;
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
    void qlin_write(const QLin& w, bf16* x, int T, bool act, const float* wp, const float* rp, bf16* ybuf, const bf16* extra, bool x_prequant = false) {
        if (!pack.is_gguf && !w.bf && !w.is_qsub() && !w.is_iq() && fuse_decode_ok(T) && use_fused && ncx::gemv_fused_supported(w.K) && w.N == H) {
            ncx::WrArgs wr;
            wr.streams = d_streams; wr.wp = wp; wr.rp = rp; wr.extra = extra; wr.mf = MAX_FORGET;
            ncx::launch_gemv_q8f_write(w.q, w.sc, x, w.N, w.K, w.fwht, act, CLAMP, wr, st);
            return;
        }
        if (act) qlin_act(w, x, T, ybuf); else qlin(w, x, T, ybuf, x_prequant);
        if (extra) nc_wide_write(d_streams, extra, ybuf, wp, rp, MAX_FORGET, T, H, R, st, pack.is_gguf);
        else nc_wide_write(d_streams, ybuf, nullptr, wp, rp, MAX_FORGET, T, H, R, st, pack.is_gguf);
    }
    // y[M,N] (float) = W x[M,K]
    void qlin_f32(const QLin& w, const bf16* x, int M, float* y) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            if (w.is_iq() && !w.bf) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_f32(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, y + (size_t)r0 * w.N, st);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin_f32(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (w.bf) { bf16_linear(x, w.bf, y, M, w.N, w.K); return; }
        if (w.is_iq()) {
            if (M <= 8) {
                if (sm120_v3_trunk_on &&
                    ncx::sm120::v3_launch_iq_single_f32(w.code, w.raw, x, M, w.N, w.K, y, st)) return;
                ncx::launch_gemv_iq_f32(w.code, w.raw, x, M, w.N, w.K, y, st);
                return;
            }
            if (w.N <= 16384) {
                if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
                if (trunk_f16(w, x, M, nullptr, y, d_wscratch)) return;
                ncx::launch_decode_bf16(w.code, w.raw, w.N, w.K, false, nullptr, d_wscratch, st);
                bf16_linear(x, d_wscratch, y, M, w.N, w.K);
                return;
            }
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
            if (w.N <= 16384) {
                if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
                if (trunk_f16(w, x, M, nullptr, y, d_wscratch)) return;
                ncx::launch_dequant_qsub(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, d_wscratch, st);
                bf16_linear(x, d_wscratch, y, M, w.N, w.K);
                return;
            }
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
            if (w.N <= 16384) {
                if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
                if (trunk_f16(w, x, M, nullptr, y, d_wscratch)) return;
                ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_wscratch, st);
                bf16_linear(x, d_wscratch, y, M, w.N, w.K);
                return;
            }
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

    // y[M,N] (float) = W relu2(x[M,K]): FP32 partial output for TP=2 column-sharded d_w2 / sh_w2
    void qlin_act_f32(const QLin& w, bf16* x, int M, float* y) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            if (w.is_iq() && !w.bf) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_f32(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, y + (size_t)r0 * w.N, st, true, CLAMP);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin_act_f32(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (M <= 8) {
            if (w.bf) {
                nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
                bf16_linear(x, w.bf, y, M, w.N, w.K);
                return;
            }
            if (w.is_iq()) {
                ncx::launch_gemv_iq_f32(w.code, w.raw, x, M, w.N, w.K, y, st, true, CLAMP);
                return;
            }
            if (w.is_qsub()) {
                ncx::launch_gemv_qsub_f32(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, y, st, true, CLAMP);
                return;
            }
            if (ncx::gemv_dm_supported(w.K)) {
                ncx::launch_gemv_dm_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st, true, CLAMP);
                return;
            }
            if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) {
                ncx::launch_gemv_q8f_f32(w.q, w.sc, x, w.N, w.K, w.fwht, y, st, true, CLAMP);
                return;
            }
            ncx::launch_xprep_act(x, M, w.K, w.fwht, CLAMP, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
        nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
        qlin_f32(w, x, M, y);
    }

    void embed_rows(const int* ids, int T) {
        if (emb_inflight && ev_emb_done) { CK(cudaEventSynchronize(ev_emb_done)); emb_inflight = false; }
        const uint8_t* ebase = shared_emb_host ? shared_emb_host : emb_host.data();
        for (int t = 0; t < T; ++t) std::memcpy(h_emb_raw + (size_t)t * emb_row_bytes, ebase + (size_t)ids[t] * emb_row_bytes, emb_row_bytes);
        if (embed_t->code == ncx::C_BF16) {
            CK(cudaMemcpyAsync(d_emb, h_emb_raw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
            if (ev_emb_done) { CK(cudaEventRecord(ev_emb_done, st)); emb_inflight = true; }
        } else {
            CK(cudaMemcpyAsync(d_emb_raw, h_emb_raw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
            if (ev_emb_done) { CK(cudaEventRecord(ev_emb_done, st)); emb_inflight = true; }
            ncx::launch_decode_bf16(embed_t->code, d_emb_raw, T, H, embed_t->fwht, d_e8p, d_emb, st);
        }
        if (img_active)  // [IMG] (id 10) positions take the next row of the vision encoder output
            for (int t = 0; t < T; ++t)
                if (ids[t] == 10 && img_next < img_count) { CK(cudaMemcpyAsync(d_emb + (size_t)t * H, img_emb.data() + img_next * H, (size_t)H * 2, cudaMemcpyHostToDevice, st)); ++img_next; }
    }

    static constexpr ncx::KvFormatId to_plan_kv(NcKvType t) noexcept {
        switch (t) {
            case NcKvType::Q8_0: return ncx::KvFormatId::q8_0;
            case NcKvType::Q4_0: return ncx::KvFormatId::q4_0;
            case NcKvType::FP8:  return ncx::KvFormatId::fp8;
            case NcKvType::BF16:
            default:             return ncx::KvFormatId::bf16;
        }
    }

    // Metadata-only plan of the start VRAM (no GPU needed): trunk + state + scratch + expert tier + CUDA context.
    // Calibrated against the measured READY footprint on the PRO 6000 (see logs-nc-cuda/plan_vs_ready.txt).
    struct Plan {
        double ctx_gib = 0, trunk = 0, state = 0, kv_max = 0, scratch = 0, experts = 0, total = 0;
        bool full = true, elastic_kv = false;
        int nslots = 0, slots_at_context = 0, scratch_slots = 0, logit_rows_plan = 8;
        double budget = 0, reserve_gib = 0, state_per_slot_gib = 0;
        double kv_vmm_rounding_gib = 0, sm120_idx_gib = 0, kv_headroom_gib = 0, peak_kv_growth_gib = 0;
        uint32_t max_slab_bytes = 0;
    };
    static constexpr int MIN_POOL_SLOTS = ncx::min_expert_pool_slots;
    bool apply_text_plan(const Plan& p,
                         ncx::KvStorageMode actual_storage,
                         ncx::Rejection* rej_out = nullptr,
                         bool log_success = true) {
        if (!use_engine_builder) return true;
        constexpr double gib = 1073741824.0;
        if (!(p.budget > 0 && p.budget < static_cast<double>(SIZE_MAX) / gib && p.total >= 0 && p.total < static_cast<double>(SIZE_MAX) / gib)) {
            const ncx::Rejection rej{"out_of_vram_budget", "invalid engine memory estimate", "memory"};
            load_failure = ncx::LoadFailureKind::builder_rejected;
            last_builder_rejection = rej;
            if (rej_out) *rej_out = rej;
            std::fprintf(stderr, "ncx: invalid engine memory estimate\n");
            return false;
        }
        const bool expected_stream = (actual_storage == ncx::KvStorageMode::host_stream);
        const bool expected_elastic = (actual_storage == ncx::KvStorageMode::elastic_vmm);
        if ((kv_resident_arg > 0 && !expected_stream) || kv_stream_on != expected_stream || p.elastic_kv != expected_elastic) {
            const ncx::Rejection rej{"kv_growth_required", "cannot allocate the requested KV storage mode", "kv"};
            load_failure = ncx::LoadFailureKind::builder_rejected;
            last_builder_rejection = rej;
            if (rej_out) *rej_out = rej;
            std::fprintf(stderr, "ncx: cannot allocate the requested KV storage mode\n");
            return false;
        }
        const strata::execution::ExecutionBudget budget{Tmax, size_t(p.budget * gib), size_t(p.total * gib)};
        const auto experts = static_cast<std::int64_t>(pack.experts.size());
        const ncx::ExpertPlacement ep{experts, p.full, p.full ? 0 : p.slots_at_context, p.full ? 0 : p.scratch_slots};
        const auto outcome = ncx::build_plan(batch_slots, budget, ep, to_plan_kv(kv_type), actual_storage);
        if (!outcome) {
            load_failure = ncx::LoadFailureKind::builder_rejected;
            last_builder_rejection = outcome.rejection;
            if (rej_out) *rej_out = outcome.rejection;
            std::fprintf(stderr, "ncx: EngineBuilder rejected the plan (%s: %s)\n",
                         outcome.rejection.code ? outcome.rejection.code : "rejected",
                         outcome.rejection.message ? outcome.rejection.message : outcome.build.reason);
            return false;
        }
        // Bind resident sequence count, decode width, KV growth budget, and placement before weight upload.
        load_failure = ncx::LoadFailureKind::none;
        last_builder_rejection = {};
        planned_build = outcome.build.plan;
        batch_slots = outcome.build.plan.execution.sequences;
        planned_decode_rows = outcome.decode_rows;
        planned_kv_storage = actual_storage;
        planned_kv_growth_bytes = expected_elastic ? static_cast<uint64_t>(p.peak_kv_growth_gib * gib) : 0ull;
        force_pool_for_elastic_kv = !outcome.build.plan.all_resident;
        if (log_success) {
            std::fprintf(stderr, "[ncx] EngineBuilder: %s, decode width %d, %s %s KV, %s experts\n",
                         outcome.build.plan.verification.kernel == strata::execution::Kernel::gen ? "GEN" : "indexed",
                         planned_decode_rows, ncx::kv_storage_name(actual_storage), nc_kv_type_name(kv_type),
                         outcome.build.plan.all_resident ? "resident" : "pooled");
        }
        return true;
    }

    // Single authoritative pre-load feasibility gate shared by both `plan` and `serve`
    // under --engine-builder. Uses pack metadata + declared/discovered hardware limits
    // strictly BEFORE Section 1 reads or model/KV/VMM allocations.
    struct BuilderPreloadResult {
        bool ok = false;
        ncx::LoadFailureKind failure = ncx::LoadFailureKind::none;
        std::string io_err;
        Plan plan{};
        ncx::KvStorageMode storage = ncx::KvStorageMode::fixed_vram;
        ncx::Rejection rejection{};
    };

    BuilderPreloadResult evaluate_builder_preload(const std::string& path,
                                                  int ctx,
                                                  int tmax_val,
                                                  int req_slots,
                                                  double input_total_gib,
                                                  double cap_gib,
                                                  bool have_arch_props,
                                                  const ncx::ArchInfo& probed_arch,
                                                  bool use_live_arch_rules,
                                                  int kv_grow_resolved,
                                                  int kv_resident_resolved,
                                                  bool kv_arg_set,
                                                  NcKvType kv_arg_val,
                                                  bool golden,
                                                  bool hist,
                                                  double mtp_gib,
                                                  bool log_success) {
        BuilderPreloadResult out{};
        const bool already_open = (!pack.path.empty() && pack.path == path && !pack.tensors.empty());
        if (!already_open) {
            std::string err;
            if (!pack.open(path, err)) {
                out.failure = ncx::LoadFailureKind::io_or_pack_error;
                out.io_err = err.empty() ? ("open " + path + ": failed") : ("open " + path + ": " + err);
                load_failure = out.failure;
                return out;
            }
            if (pack.is_gguf && pack.gguf_kind != ncx::Pack::GGUF_MODEL) {
                out.failure = ncx::LoadFailureKind::io_or_pack_error;
                out.io_err = path + " is a companion file (" +
                             (pack.gguf_kind == ncx::Pack::GGUF_MTP ? "MTP draft layer" : "vision projector") +
                             "), not a model: give it with " +
                             (pack.gguf_kind == ncx::Pack::GGUF_MTP ? "--dmtp5" : "--vision");
                load_failure = out.failure;
                return out;
            }
            if (!pack.have_e8p && !pack.is_gguf) {
                out.failure = ncx::LoadFailureKind::io_or_pack_error;
                out.io_err = "pack has no sq.e8p_tables";
                load_failure = out.failure;
                return out;
            }
        }
        max_ctx = ctx;
        Tmax = tmax_val;
        batch_slots = req_slots;
        vram_cap_gib = cap_gib;
        want_golden = golden;
        want_hist = hist;
        mtp_gib_plan = mtp_gib;
        kv_grow_arg = kv_grow_resolved;
        kv_grow_checked = false;
        kv_resident_arg = kv_resident_resolved;
        if (kv_arg_set) {
            kv_type = kv_arg_val;
            kv_pinned = true;
            kv_source = "from --kv";
        }
        if (use_engine_builder) {
            if (use_live_arch_rules && have_arch_props) {
                arch = probed_arch;
                arch_ready = true;
                acfg = ncx::arch_table(probed_arch.cls);
                ncx::arch_vram_rules(acfg, probed_arch, cap_gib);
            } else {
                acfg = ncx::ArchConfig{};
                arch_ready = false;
            }
            ncx::arch_apply_env(acfg);
            acfg.reserve_gib = ncx::reserve_gib(acfg.reserve_gib, g_vram_reserve_mib, cap_gib);
            const char* idx120 = std::getenv("NCX_SM120_IDX");
            const char* kv120 = std::getenv("NCX_SM120_KV");
            kv_stream_on = (kv_resident_resolved > 0);
            kv_resident_cells = kv_stream_on
                ? std::min(ctx, std::max(ncx::kKvResidentMinCells, (kv_resident_resolved + 255) & ~255))
                : 0;
            sm120_idx_on = !kv_stream_on && (idx120 && std::atoi(idx120) != 0);
            sm120_kv_planar = !kv_stream_on &&
                (kv_type == NcKvType::FP8 || (kv_type == NcKvType::Q8_0 && kv120 && std::atoi(kv120) != 0));
        }
        out.plan = plan(input_total_gib, cap_gib);
        out.storage = kv_stream_on
            ? ncx::KvStorageMode::host_stream
            : (out.plan.elastic_kv ? ncx::KvStorageMode::elastic_vmm : ncx::KvStorageMode::fixed_vram);
        out.ok = apply_text_plan(out.plan, out.storage, &out.rejection, log_success);
        out.failure = out.ok ? ncx::LoadFailureKind::none : ncx::LoadFailureKind::builder_rejected;
        return out;
    }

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
        const double gdp_per_slot = ngdp * ((double)(DQ + DK + DV) * 3 * 2 + (double)GDP_HEADS * GDP_V * GDP_QK * 4);
        state += batch_slots * gdp_per_slot;
        p.state_per_slot_gib = gdp_per_slot / GIB;
        const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
        const size_t kv_scale_extra = (kv_type == NcKvType::FP8) ? (2u * sizeof(float)) : 0u;
        const size_t idx_f16_extra = sm120_idx_on ? ((size_t)IDX_HD * 2u) : 0u;
        const double kv_full_bytes = batch_slots * ndsa * (double)max_ctx * (double)(2 * kv_rb + kv_scale_extra + (size_t)IDX_HD * 2 + idx_f16_extra);
        const bool elastic_plan = !kv_stream_on && (batch_slots > 1 || kv_elastic || (!kv_grow_checked && kv_grow_arg > 0) ||
                                  (kv_grow_arg != 0 && want_elastic_kv_budget(budget, max_ctx, arch_ready && arch.integrated)));
        p.elastic_kv = elastic_plan;
        p.kv_max = kv_full_bytes / GIB;
        const ncx::KvStorageMode plan_storage = kv_stream_on
            ? ncx::KvStorageMode::host_stream
            : (elastic_plan ? ncx::KvStorageMode::elastic_vmm : ncx::KvStorageMode::fixed_vram);
        const ncx::KvLayoutId plan_layout = (sm120_kv_planar || kv_type == NcKvType::FP8)
            ? ncx::KvLayoutId::sm120_planar : ncx::KvLayoutId::interleaved;
        const ncx::KvMemoryEstimate kv_est = ncx::estimate_kv_memory(
            batch_slots, max_ctx, to_plan_kv(kv_type), plan_layout, plan_storage, sm120_idx_on,
            kv_resident_cells, ncx::KvStreamLayer::idx_vram_on(), ncx::kv_vmm_granule_cuda, ndsa);
        p.kv_vmm_rounding_gib = (double)kv_est.vmm_rounding_bytes / GIB;
        p.sm120_idx_gib = (double)kv_est.sm120_idx_bytes / GIB;
        p.kv_headroom_gib = (double)kv_est.headroom_bytes / GIB;
        p.peak_kv_growth_gib = (double)kv_est.peak_growth_bytes / GIB;
        if (kv_stream_on) {
            // Only the compact VRAM resident cells + tiny one-layer staging pool (if kv_host_dma) live in VRAM!
            const double res_kv_bytes = (double)ndsa * ((double)kv_resident_cells * 2.0 * (double)kv_rb +
                                                         (double)(ncx::KvStreamLayer::idx_vram_on() ? max_ctx : kv_resident_cells) * (double)IDX_HD * 2.0);
            const double stg_bytes = kv_host_dma ? ((double)std::max(Tmax, pp_max) * (2.0 * (double)kv_rb + (double)IDX_HD * 2.0)) : 0.0;
            state += res_kv_bytes + stg_bytes;
        } else if (!elastic_plan) {
            state += kv_full_bytes;  // elastic KV is mapped as the context grows (and trades tail hot pool slots if needed)
        }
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
        const double eff_vram = ncx::effective_vram_gib(arch_ready ? (double)arch.vram_bytes / GIB : total_gib, cap_gib);
        const bool large_card = eff_vram >= 20.0;
        p.logit_rows_plan = ncx::logits_rows(Tmax, want_golden, use_engine_builder && large_card);
        sc += (double)p.logit_rows_plan * VOCAB * 4;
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
        p.reserve_gib = acfg.reserve_gib;
        uint32_t mx = 0;
        for (auto& x : pack.experts) mx = std::max(mx, x.bytes);
        p.max_slab_bytes = mx;
        const double fixed = p.ctx_gib + p.trunk + p.state + p.scratch + vision_gib_plan + mtp_gib_plan;
        // Fixed KV is already in state. A FULL load cannot lend memory to growing contexts.
        // Under --engine-builder, elastic KV growth includes exact VMM granule rounding + KV_HEADROOM.
        const double growth = use_engine_builder && elastic_plan ? p.peak_kv_growth_gib : 0.0;
        const ncx::PreloadPlacement pl = ncx::compute_preload_placement(
            budget, fixed, acfg.reserve_gib, e_total / GIB, mx, static_cast<int>(pack.experts.size()),
            growth, use_engine_builder, acfg.scratch_div, acfg.scratch_min, acfg.scratch_max);
        p.full = pl.full;
        p.nslots = pl.startup_slots;
        p.scratch_slots = pl.scratch_slots;
        p.slots_at_context = pl.slots_at_context;
        p.experts = pl.experts_gib;
        p.total = pl.total_gib;
        return p;
    }

    // ---- DMTP-5 speculative drafting (ncx_dmtp.inc) ----
    bool record_hist = false;
    std::function<void(int, int)> tap_cb;  // debug (ncx ident): called after each layer of an eager forward with (layer index, rows)
    bool overlap_in_graphs = false;  // the mixer on a 2nd stream inside the captured graphs of FULL mode: follows acfg.shortcut_overlap (sp-trunk: md5-identical to the 1-stream graphs); NCX_OVERLAP_GRAPH=0/1 overrides
    bool cpu_experts_on = true;  // false = pool misses are fetched and computed on the GPU only
    bool spec_allow_cpu_experts() const {
        if (const char* v = std::getenv("NCX_SPEC_CPU")) return std::atoi(v) != 0;
        if (acfg.spec_cpu_experts && cpool && cpu_calib && cpu_max_pinned > 0) return true;
        // Enable CPU miss compute during spec2/serve when PCIe H2D is slow OR the user explicitly requested CPU experts (#10586)
        // (on fast-PCIe cards with auto policy, GPU-only verify is +30% faster and 100% bit-exact).
        if (!cpool || (cpu_max_pinned <= 0 && cpu_max_pageable <= 0)) return false;
        const char* cpu_env = std::getenv("NCX_CPU_EXPERTS");
        if (cpu_threads > 0 || (cpu_env && std::atoi(cpu_env) > 0)) return true;
        if (cpu_max_pinned > 0 && cpu_max_pageable > 0 && tier.pageable_bytes > 0) return true;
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
        // 2-Bit Unshrunk Proxy Draft Head (32,768 base + configurable dynamic context, default 512 = 384 prompt + 128 reply)
        static constexpr int PROXY_BASE = 32768;
        int proxy_ctx = 512;
        int proxy_prompt = 384;
        int proxy_rows = PROXY_BASE + 512;
        int proxy_tiles = (PROXY_BASE + 512) / 32;
        int32_t* d_dvocab = nullptr;          // [proxy_rows] global Tekken token IDs (-1 = masked)
        uint4* d_proxy_codes = nullptr;       // [proxy_tiles * 48 * 32] packed 2-bit codes
        __half2* d_proxy_scales = nullptr;    // [proxy_tiles * 48 * 32] unshrunk FP16 scales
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
    void logits_argmax(int row0, int n, int* out);
    int spec_generate(const std::vector<int>& prompt, int max_new, std::vector<int>& out, bool use_spec);

    bool load(const std::string& path, int ctx, int tmax);
    void setup_experts();
    void run_moe_pool(Layer& l, int T, int phase = 0);  // phase 0: all at once; 1: request the router ids, 3: classify + start the copies, 2: finish (decode copy overlap)
    bool ensure_stage();
    void fetch_expert(int g, int slot, cudaStream_t s = nullptr);
    void fetch_prefill_readahead(const int* experts, int count, int base_g, int slot0);
    void pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T);
#if defined(STRATA_USE_HIP)
    double time_miss_copy_path(int layer, int n);
#endif
    int pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need);
    int pick_victim_heat(const std::vector<char>& protect, uint32_t need);
    void enqueue_async_promos(Layer& l, const std::vector<int>& candidates, std::vector<char>& protect);
    void attend(Dsa& d, DsaCache& cache, int p0, int T, int row);
    void forward(const int* ids, int T);
    void run_gdp(Layer& l, int T, bool skip_wo = false, bool x_prequant = false, bool* wo_preq_out = nullptr);  // skip_wo: stop before the output projection (the caller fuses it with the residual write)
    void run_dsa(Dsa& d, int p0, int T, bool skip_wo = false, bool x_prequant = false);
    void logits(int row0, int n);
    void reset();
};

bool Engine::load(const std::string& path, int ctx, int tmax) {
    max_ctx = ctx;
    Tmax = tmax;
    load_failure = ncx::LoadFailureKind::io_or_pack_error;
    last_builder_rejection = {};
    // Reset preload-only host-stream, grow-checked, and sm120 feature flags so live runtime probes own allocation cleanly.
    kv_grow_checked = false;
    kv_stream_on = false;
    kv_ssd_spill_on = false;
    kv_resident_cells = 0;
    kv_ram_cells = 0;
    sm120_idx_on = false;
    sm120_kv_planar = false;
    double t0 = now_s();
    std::string err;
    CK(cudaSetDevice(dev));
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
    {
        strata::platform::VramGuardConfig vc = strata::platform::make_cuda_config(dev);
        vc.read_env = false;
        vc.use_adapter_counters = false;
        wddm_probe_ready = wddm_probe.init(vc);
    }
#endif
#if !defined(STRATA_USE_HIP)
    sm120_ready = ncx::sm120::init(dev);
    sm120_v3_ready = ncx::sm120::v3_init(dev);
    if (sm120_v3_ready) {
        const char* v3r = std::getenv("NCX_SM120_V3_ROUTED");
        const char* v3t = std::getenv("NCX_SM120_V3_TRUNK");
        sm120_v3_routed_on = !v3r || std::atoi(v3r) != 0;
        // Measured on RTX 5090 (GSQ-RCO-IQ2_S): R4 trunk + fused gdp6_on beats iqd/iqm trunk by +23.5% (221 vs 179 tok/s)
        // and preserves M=1 vs M=2..8 bit-exact speculative parity (3/3 vs 0/3); keep v3_trunk opt-in only.
        sm120_v3_trunk_on = v3t && std::atoi(v3t) != 0;
        std::fprintf(stderr, "[ncx-sm120-v3] ACTIVE_FEATURES routed=%s trunk=%s\n",
                     sm120_v3_routed_on ? "ON" : "off", sm120_v3_trunk_on ? "ON" : "off");
    }
#endif
    {
        size_t fb_init = 0, tb_init = 0;
        ncx_mem_info(&fb_init, &tb_init);
        const double eff_budget_gib = vram_cap_gib > 0 ? std::min(vram_cap_gib, tb_init / 1073741824.0) : tb_init / 1073741824.0;
        int is_uma = 0;
        (void)cudaDeviceGetAttribute(&is_uma, cudaDevAttrIntegrated, dev);
        if (kv_resident_arg < 0) {
            if (const char* kr = std::getenv("NCX_KV_RESIDENT")) kv_resident_arg = std::atoi(kr);
        }
        if (kv_grow_arg < 0) {
            if (const char* kg = std::getenv("NCX_KV_GROW")) kv_grow_arg = std::atoi(kg) != 0 ? 1 : 0;
        }
        if (kv_type == NcKvType::FP8 && !sm120_ready) {
            if (use_engine_builder) {
                load_failure = ncx::LoadFailureKind::builder_rejected;
                std::fprintf(stderr, "ncx: --kv fp8 requires Blackwell sm_120a (silent Q8_0 fallback forbidden under --engine-builder)\n");
                return false;
            }
            std::fprintf(stderr, "[ncx] --kv fp8 requires Blackwell sm_120a; falling back to Q8_0 KV\n");
            kv_type = NcKvType::Q8_0;
        }
        const uint64_t os_host_pin_cap = ncx::kv_host_pin_ceiling_bytes();
        const uint64_t cap_ovr = ncx::kv_ssd_spill_cap_override_bytes();
        const uint64_t host_pin_cap = (cap_ovr > 0 && (os_host_pin_cap == 0 || cap_ovr < os_host_pin_cap)) ? cap_ovr : os_host_pin_cap;
        const size_t kv_rb_init = nc_kv_row_bytes(ATT_HD, kv_type);
        const ncx::KvStreamDecision ksd = ncx::kv_stream_plan(eff_budget_gib, ctx, kv_rb_init, 8, is_uma != 0, host_pin_cap,
                                                              kv_resident_arg, kv_grow_arg);
        if (ksd.enabled) {
            if (kv_type == NcKvType::FP8) {
                if (use_engine_builder) {
                    load_failure = ncx::LoadFailureKind::builder_rejected;
                    std::fprintf(stderr, "ncx: --kv fp8 cannot combine with --kv-resident host streaming under --engine-builder\n");
                    return false;
                }
                std::fprintf(stderr, "[ncx] --kv fp8 is not combined with --kv-resident host streaming; falling back to Q8_0 KV\n");
                kv_type = NcKvType::Q8_0;
            }
            kv_stream_on = true;
            kv_ssd_spill_on = ksd.ssd_spill;
            kv_resident_cells = ksd.resident_cells;
            kv_ram_cells = ksd.ram_cells;
#if defined(STRATA_USE_HIP)
            kv_host_dma = ncx::kv_host_dma_on(std::getenv("NCX_KV_HOST_DMA"), /*backend_default=*/false);
#else
            kv_host_dma = ncx::kv_host_dma_on(std::getenv("NCX_KV_HOST_DMA"), /*backend_default=*/true);
#endif
            if (kv_ssd_spill_on) {
                std::fprintf(stderr,
                             "[ncx] E12 DSA cold-KV SSD spill ON (%s): VRAM hot-ring=%d cells (%.1f MiB), Host RAM=%d cells (%.1f MiB, pin cap %.2f GiB), "
                             "SSD cold tier=%d cells (%.2f GiB max, selective top-K reads), kv=%s\n",
                             ksd.reason, kv_resident_cells, ksd.vram_res_bytes / 1048576.0,
                             kv_ram_cells, ksd.ram_host_bytes / 1048576.0, host_pin_cap / 1073741824.0,
                             ctx - kv_ram_cells, ksd.ssd_max_bytes / 1073741824.0, nc_kv_type_name(kv_type));
            } else {
                std::fprintf(stderr,
                             "[ncx] streamed DSA KV ON (%s): full %d cells in pinned host RAM (%.2f GiB max, lazy=%s, pin cap %.2f GiB) + "
                             "%d VRAM hot-page cells (%.1f MiB), bulk prompt DMA %s, kv=%s\n",
                             ksd.reason, ctx, ksd.full_host_bytes / 1073741824.0,
                             ncx::kv_host_lazy_on() ? "ON" : "off", host_pin_cap / 1073741824.0,
                             kv_resident_cells, ksd.vram_res_bytes / 1048576.0, kv_host_dma ? "ON" : "off",
                             nc_kv_type_name(kv_type));
            }
            if (ncx::KvStreamLayer::idx_vram_on())
                std::fprintf(stderr, "[ncx] streamed DSA KV: indexer keys of all %d cells in VRAM (%.1f MiB)\n", ctx, 8.0 * ctx * 256.0 / 1048576.0);
        } else if (!split_on() && !tp_on() && (kv_grow_arg > 0 || (kv_grow_arg != 0 && want_elastic_kv_budget(eff_budget_gib, ctx, is_uma != 0)))) {
            kv_elastic = kv_arena.init(dev, (size_t)ctx);
            kv_grow_checked = true;
            for (int i = 1; i < batch_slots; ++i) {
                if (!kv_elastic || !slot_kv(i).init(dev, (size_t)ctx)) {
                    if (use_engine_builder) load_failure = ncx::LoadFailureKind::builder_rejected;
                    std::fprintf(stderr, "ncx: parallel requests require CUDA virtual memory support\n");
                    return false;
                }
            }
#if defined(STRATA_USE_HIP)
            const bool hip_dyn_fallback = !kv_elastic && ctx > 8192 &&
                                          (!std::getenv("NCX_HIP_DYN_KV") || std::atoi(std::getenv("NCX_HIP_DYN_KV")) != 0);
            std::fprintf(stderr, "[ncx] elastic KV (--kv-grow) %s (granule %.1f MiB, ctx=%d, kv=%s%s%s)\n",
                         kv_elastic ? "ON"
                                    : (hip_dyn_fallback ? "using #11860 elastic dynamic hipMalloc (VMM off on this GPU)"
                                                        : "unavailable: VMM not supported here, using a fixed allocation"),
                         kv_arena.granule() / 1048576.0, ctx, nc_kv_type_name(kv_type),
                         kv_pinned ? " " : "", kv_pinned ? kv_source : "");
#else
            std::fprintf(stderr, "[ncx] elastic KV (--kv-grow) %s (granule %.1f MiB, ctx=%d, kv=%s%s%s)\n",
                         kv_elastic ? "ON" : "unavailable: VMM not supported here, using a fixed allocation",
                         kv_arena.granule() / 1048576.0, ctx, nc_kv_type_name(kv_type),
                         kv_pinned ? " " : "", kv_pinned ? kv_source : "");
#endif
        } else if (kv_type != NcKvType::BF16 || kv_pinned) {
            std::fprintf(stderr, "[ncx] KV cache type: %s (%s)\n", nc_kv_type_name(kv_type), kv_source);
        }
        if (sm120_ready) {
            const char* kv120 = std::getenv("NCX_SM120_KV");
            const char* idx120 = std::getenv("NCX_SM120_IDX");
            const char* sg120 = std::getenv("NCX_SM120_IQ_SINGLE");
            const char* pf120 = std::getenv("NCX_SM120_PREFILL");
            // Q8_0 planar KV is opt-in (NCX_SM120_KV=1): RTX 5060 Ti silicon showed T==1 launch_gqa vs T>1 scalar prefill
            // broke DMTP-5 parity (0/2) and regressed -6.5%..-13.2% vs unified exact Q8_0 KV; FP8 KV still uses planar.
            sm120_kv_planar = !tp_on() && !kv_stream_on && (kv_type == NcKvType::FP8 || (kv_type == NcKvType::Q8_0 && kv120 && std::atoi(kv120) != 0));
            sm120_idx_on = !kv_stream_on && (idx120 && std::atoi(idx120) != 0);
            sm120_iq_single_on = (sg120 && std::atoi(sg120) != 0);
            sm120_prefill_on = (pf120 && std::atoi(pf120) != 0);
        } else if (use_engine_builder) {
            const char* kv120 = std::getenv("NCX_SM120_KV");
            const char* idx120 = std::getenv("NCX_SM120_IDX");
            if (idx120 && std::atoi(idx120) != 0) {
                load_failure = ncx::LoadFailureKind::builder_rejected;
                std::fprintf(stderr, "ncx: NCX_SM120_IDX requires Blackwell sm_120a (silent fallback forbidden under --engine-builder)\n");
                return false;
            }
            if (kv_type == NcKvType::Q8_0 && kv120 && std::atoi(kv120) != 0) {
                load_failure = ncx::LoadFailureKind::builder_rejected;
                std::fprintf(stderr, "ncx: NCX_SM120_KV=1 requires Blackwell sm_120a (silent fallback forbidden under --engine-builder)\n");
                return false;
            }
        }
    }
    const bool pack_already_open = (!pack.path.empty() && pack.path == path && !pack.tensors.empty());
    if (!pack_already_open) {
        if (!pack.open(path, err)) {
            std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
            return false;
        }
        if (pack.is_gguf && pack.gguf_kind != ncx::Pack::GGUF_MODEL) {
            std::fprintf(stderr, "%s is a companion file (%s), not a model: give it with %s\n", path.c_str(),
                         pack.gguf_kind == ncx::Pack::GGUF_MTP ? "MTP draft layer" : "vision projector", pack.gguf_kind == ncx::Pack::GGUF_MTP ? "--dmtp5" : "--vision");
            return false;
        }
        if (!pack.have_e8p && !pack.is_gguf) {
            std::fprintf(stderr, "pack has no sq.e8p_tables\n");
            return false;
        }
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
    CK(cudaSetDevice(dev));
    {
        size_t fb0 = 0, tb0 = 0;
        ncx_mem_info(&fb0, &tb0);
        if (split_on()) used_base = tb0 - fb0;
        if (!arch_kernels_configured) {
            if (!arch_ready) { ncx::detect_arch(dev, arch); acfg = ncx::arch_table(arch.cls); ncx::arch_vram_rules(acfg, arch, vram_cap_gib); ncx::arch_apply_env(acfg); acfg.reserve_gib = ncx::reserve_gib(acfg.reserve_gib, g_vram_reserve_mib, vram_cap_gib); arch_ready = true; }  /* with --vram-gib the host has already taken the person's reserve out of the cap (card less reserve): counting it again cut the pool 61% on a 5070 (0 slots with vision + 128K) */
            ncx::set_expert_shapes(acfg.w1_rows_per_warp, acfg.w2_passes, acfg.expert_int8 ? 1 : 0); ncx::g_expert_i8 = acfg.expert_i8; ncx::g_trunk_dp = acfg.trunk_dp ? 1 : 0;
#if defined(STRATA_USE_HIP)
            ncx::set_gemm_wmma(acfg.wmma_gemm);
            ncx::set_hip_lds_tb(acfg.hip_lds_tb ? 1 : 0);
            const bool hip_pp_ok = (arch.cls == ncx::ArchClass::RDNA4 || arch.cls == ncx::ArchClass::RDNA3 || arch.cls == ncx::ArchClass::RDNA2)
                                   && (double)arch.vram_bytes >= 7.5 * 1073741824.0;
            if (!std::getenv("NCX_PP_CHUNK") && hip_pp_ok) pp_max = 4096;
            if (!std::getenv("NCX_PP_DEFER") && hip_pp_ok) pp_defer = true;
#endif
            ncx::set_grouped_dp4a(arch.sm >= 61 ? acfg.grouped_dp4a : 0);
            ncx::set_grouped_prefill(acfg.grouped_prefill); ncx::set_bw_experts(acfg.bw_experts);
#if !defined(STRATA_USE_HIP)
            ncx::set_expert_f16(acfg.expert_f16 && arch.cls == ncx::ArchClass::PASCAL_SM60);
#endif
            ncx::set_grouped_f16(acfg.grouped_f16); ncx::set_grouped_i8(acfg.grouped_i8); ncx::arch_print(arch, acfg);
            overlap_in_graphs = std::getenv("NCX_OVERLAP_GRAPH") ? std::atoi(std::getenv("NCX_OVERLAP_GRAPH")) != 0 : acfg.shortcut_overlap;
            ncpdl::g_on = (arch.sm >= 90 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0)) ? 1 : 0;
            arch_kernels_configured = true;
        }
#if defined(STRATA_USE_HIP)
        // Unified HIP VMM now routes through kv_arena / pool_arena (--kv-grow); legacy ekv stays off.
        elastic_kv = false;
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
        if (!use_engine_builder && plan_tight(p) && !split_on() && !tp_on()) {  // the plan counts the whole model, not one stage/rank's share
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
        // Guard FULL mode + elastic long-context KV: non-shrinkable FULL expert allocation cannot shed VRAM to KvArena,
        // so when FULL + DMTP + full max_ctx KV exceeds budget (e.g., IQ2_XXS @ 512K on 32 GB RTX 5090), auto-engage
        // streamed --kv-resident (preserving FULL VRAM experts & short-chat speed) or fall back to shrinkable VMM POOL.
        if (!use_engine_builder && p.full && kv_elastic && !kv_stream_on && !arch.integrated && peer_dev < 0 &&
            (p.total + p.kv_max + acfg.reserve_gib > p.budget)) {
            bool switched_to_stream = false;
            if (kv_resident_arg < 0 && kv_grow_arg <= 0) {
                const uint64_t os_pin = ncx::kv_host_pin_ceiling_bytes();
                const uint64_t ovr_pin = ncx::kv_ssd_spill_cap_override_bytes();
                const uint64_t eff_pin = (ovr_pin > 0 && (os_pin == 0 || ovr_pin < os_pin)) ? ovr_pin : os_pin;
                const size_t kv_rb_cur = nc_kv_row_bytes(ATT_HD, kv_type == NcKvType::FP8 ? NcKvType::Q8_0 : kv_type);
                const int want_res_cells = (p.budget <= 12.5) ? 8192 : 16384;
                const ncx::KvStreamDecision ksd_full = ncx::kv_stream_plan(p.budget, max_ctx, kv_rb_cur, 8, false, eff_pin,
                                                                           want_res_cells, 0);
                if (ksd_full.enabled) {
                    if (kv_type == NcKvType::FP8) kv_type = NcKvType::Q8_0;
                    kv_arena.release_all();
                    kv_elastic = false;
                    kv_stream_on = true;
                    kv_ssd_spill_on = ksd_full.ssd_spill;
                    kv_resident_cells = ksd_full.resident_cells;
                    kv_ram_cells = ksd_full.ram_cells;
#if defined(STRATA_USE_HIP)
                    kv_host_dma = ncx::kv_host_dma_on(std::getenv("NCX_KV_HOST_DMA"), /*backend_default=*/false);
#else
                    kv_host_dma = ncx::kv_host_dma_on(std::getenv("NCX_KV_HOST_DMA"), /*backend_default=*/true);
#endif
                    p = plan(plan_base_gib, vram_cap_gib);
                    switched_to_stream = true;
                    std::fprintf(stderr,
                                 "[ncx] FULL+long-ctx: auto-engaged --kv-resident %d (used+kv %.2f > budget %.2f GiB; full %d cells in pinned RAM%s, kv=%s)\n",
                                 kv_resident_cells, p.total + p.kv_max, p.budget, max_ctx,
                                 kv_ssd_spill_on ? "+SSD" : "", nc_kv_type_name(kv_type));
                }
            }
            if (!switched_to_stream) {
                force_pool_for_elastic_kv = true;
                std::fprintf(stderr,
                             "[ncx] FULL+long-ctx: switching experts to shrinkable elastic VMM POOL (used+kv %.2f > budget %.2f GiB)\n",
                             p.total + p.kv_max, p.budget);
            }
        }
        if (sm120_ready) {
            // Recompute sm120_kv_planar AFTER tight-VRAM auto-stepdown / FULL+long-ctx kv_stream adjustments.
            // Q8_0 planar KV remains opt-in (NCX_SM120_KV=1) for 100% lossless DMTP-5 parity and faster RTX 5060 Ti decode.
            const char* kv120 = std::getenv("NCX_SM120_KV");
            sm120_kv_planar = !tp_on() && !kv_stream_on && (kv_type == NcKvType::FP8 || (kv_type == NcKvType::Q8_0 && kv120 && std::atoi(kv120) != 0));
            std::fprintf(stderr, "[ncx-sm120] ACTIVE_FEATURES arch=sm_120 planar_kv=%s(%s) idx_fp16=%s iq_single=%s prefill=%s\n",
                         sm120_kv_planar ? "ON" : "off", nc_kv_type_name(kv_type),
                         sm120_idx_on ? "ON" : "off",
                         sm120_iq_single_on ? "ON" : "off",
                         sm120_prefill_on ? "ON" : "off");
            if (sm120_kv_planar || sm120_idx_on || sm120_iq_single_on || sm120_prefill_on) {
                std::fprintf(stderr, "[ncx-sm120] Wave-2 ops: planar_kv=%s(%s) idx_fp16=%s iq_single=%s prefill=%s\n",
                             sm120_kv_planar ? "ON" : "off", nc_kv_type_name(kv_type),
                             sm120_idx_on ? "ON" : "off",
                             sm120_iq_single_on ? "ON" : "off",
                             sm120_prefill_on ? "ON" : "off");
            }
        }
        const ncx::KvStorageMode actual_kv_mode = kv_stream_on
            ? ncx::KvStorageMode::host_stream
            : (kv_elastic ? ncx::KvStorageMode::elastic_vmm : ncx::KvStorageMode::fixed_vram);
        if (!apply_text_plan(p, actual_kv_mode)) return false;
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
            if (use_engine_builder && arch.sm < 80) load_failure = ncx::LoadFailureKind::builder_rejected;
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
    d_e8p = dalloc<uint8_t>(2048);
    CK(cudaMemcpy(d_e8p, pack.e8p, 2048, cudaMemcpyHostToDevice));

    // ---------------- trunk ----------------
    size_t used0 = 0;
    {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        used0 = tb - fb;  // CUDA context + cuBLAS handle
    }
    ncx::set_gguf_iq_experts(pack.iq_experts());
    if (pack.iq_experts() && !std::getenv("NCX_W2P")) {
        // Measured across BW_BIG (5090), BW_SMALL (5060 Ti), ADA (4090), AMPERE (3090/3060), TURING (2080 Ti), VOLTA (V100):
        // W2P=2 wins for raw IQ experts (more CTAs/SM for LUT latency hiding); FULL 100% R4 overrides to W2P=4 in setup_experts().
        ncx::set_expert_shapes(acfg.w1_rows_per_warp, 2, acfg.expert_int8 ? 1 : 0);
    }
    if (split_on()) {
        if (pack.is_gguf) { std::fprintf(stderr, "--layer-split does not support GGUF files; use a .strata pack\n"); return false; }
        const int nb = (int)pack.layer_ids.size();
        if (stage_lb >= nb || stage_le >= nb) { std::fprintf(stderr, "--layer-split must be 1..%d for this model\n", nb - 1); return false; }
        std::fprintf(stderr, "[ncx] layer split: GPU %d runs blocks %d..%d of %d\n", dev, stage_lb, (stage_le < 0 ? nb : stage_le) - 1, nb);
    }
    embed_t = need("tok_embeddings.weight");
    emb_row_bytes = (size_t)ncx::matrix_bytes(embed_t->code, 1, H);
    final_norm = up_bf16("norm.weight", 1, H);
    readout = up_f32("wide_residual_readout.read_logit", 3);
    if (tp_on()) {
        if (!shared_emb_host) {
            emb_host.assign(pack.ptr(*embed_t), pack.ptr(*embed_t) + embed_t->bytes);
        }
        CK(cudaMallocHost(&h_emb_raw, (size_t)std::max(Tmax, pp_max) * emb_row_bytes));
        const int n0 = VOCAB / 2;
        const int n1 = VOCAB - n0;
        if (tp_rank == 0) {
            if (keep_full_lm_head) {
                lm_head = up_q("output.weight", VOCAB, H);
                lm_head_lo = lm_head;
                lm_head_lo.N = n0;
            } else {
                lm_head = up_q_row_slice("output.weight", VOCAB, H, 0, n0);
                lm_head_lo = lm_head;
            }
        } else {
            lm_head = up_q_row_slice("output.weight", VOCAB, H, n0, n1);
            CK(cudaEventCreateWithFlags(&ev_tp_head, cudaEventDisableTiming));
            CK(cudaHostAlloc((void**)&h_tp_amax_id, 64 * sizeof(int32_t), cudaHostAllocPortable));
            CK(cudaHostAlloc((void**)&h_tp_amax_val, 64 * sizeof(float), cudaHostAllocPortable));
        }
    } else if (stage_lb == 0) {  // a later stage neither embeds nor predicts
        emb_host.assign(pack.ptr(*embed_t), pack.ptr(*embed_t) + embed_t->bytes);  // the embedding table stays in RAM (rows are gathered per token)
        CK(cudaMallocHost(&h_emb_raw, (size_t)std::max(Tmax, pp_max) * emb_row_bytes));
        lm_head = up_q("output.weight", VOCAB, H);
    }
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
        if (!owns((int)L.size())) {  // the other stage's block: only its expert slot number is counted
            if (tensor(p + "ffn_norm.weight") && !tensor(p + "ffn.ffn.w1.weight")) ++moe_slot;
            L.push_back(l);
            continue;
        }
        if (tensor(p + "attention_norm.weight")) {
            l.attn_norm = up_bf16(p + "attention_norm.weight", 1, H);
            l.a_read = up_f32(p + "attention_connection.reader.read_logit", 3);
            l.a_write = up_f32(p + "attention_connection.writer.write_logit", 3);
            l.a_ret = up_f32(p + "attention_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "attention.w_gdp_in.weight") || tensor(p + "attention.wgate.weight")) {
                l.mixer = 1;
                Gdp& g = l.gdp;
                const int dq_l = gdp_dq(), dk_l = gdp_dk(), dv_l = gdp_dv(), dg_l = gdp_dg();
                const int dd_l = gdp_dd(), db_l = gdp_db(), gh_l = gdp_heads();
                if (tensor(p + "attention.w_gdp_in.weight")) {
                    g.split_in = false;
                    if (tp_on()) {
                        std::vector<std::pair<int64_t, int64_t>> rgs = {
                            {(int64_t)tp_rank * dq_l, dq_l},
                            {(int64_t)DQ + (int64_t)tp_rank * dk_l, dk_l},
                            {(int64_t)(DQ + DK) + (int64_t)tp_rank * dv_l, dv_l},
                            {(int64_t)(DQ + DK + DV) + (int64_t)tp_rank * dg_l, dg_l},
                            {(int64_t)(DQ + DK + DV + DG) + (int64_t)tp_rank * dd_l, dd_l},
                            {(int64_t)(DQ + DK + DV + DG + DD) + (int64_t)tp_rank * db_l, db_l},
                        };
                        g.w_in = up_q_row_slices(p + "attention.w_gdp_in.weight", GDP_FUSED, H, rgs);
                    } else {
                        g.w_in = up_q(p + "attention.w_gdp_in.weight", GDP_FUSED, H);
                    }
                } else {
                    g.split_in = true;
                    g.w_in_parts[0] = up_q_row_slice(p + "attention.wq.weight", DQ, H, (int64_t)tp_rank * dq_l, dq_l);
                    g.w_in_parts[1] = up_q_row_slice(p + "attention.wk.weight", DK, H, (int64_t)tp_rank * dk_l, dk_l);
                    g.w_in_parts[2] = up_q_row_slice(p + "attention.wv.weight", DV, H, (int64_t)tp_rank * dv_l, dv_l);
                    g.w_in_parts[3] = up_q_row_slice(p + "attention.wgate.weight", DG, H, (int64_t)tp_rank * dg_l, dg_l);
                    g.w_in_parts[4] = up_q_row_slice(p + "attention.wdecay.weight", DD, H, (int64_t)tp_rank * dd_l, dd_l);
                    g.w_in_parts[5] = up_q_row_slice(p + "attention.wbeta.weight", DB, H, (int64_t)tp_rank * db_l, db_l);
                }
                g.wo = up_q_col_slice(p + "attention.wo.weight", H, DG, (int64_t)tp_rank * dg_l, dg_l);
                if (tp_on()) {
                    std::vector<std::pair<int64_t, int64_t>> crgs = {
                        {(int64_t)tp_rank * dq_l, dq_l},
                        {(int64_t)DQ + (int64_t)tp_rank * dk_l, dk_l},
                        {(int64_t)(DQ + DK) + (int64_t)tp_rank * dv_l, dv_l},
                    };
                    g.conv_w = up_bf16_row_slices(p + "attention.w_conv1d.weight", DQ + DK + DV, 4, crgs);
                } else {
                    g.conv_w = up_bf16(p + "attention.w_conv1d.weight", DQ + DK + DV, 4);
                }
                g.A_log = up_f32_slice(p + "attention.decay.A_log", GDP_HEADS, (int64_t)tp_rank * gh_l, gh_l);
                g.dt_bias = up_f32_slice(p + "attention.decay.dt_bias", GDP_HEADS, (int64_t)tp_rank * gh_l, gh_l);
                g.o_norm = up_bf16_slice(p + "attention.o_norm.weight", DG, 1, (int64_t)tp_rank * dg_l, dg_l);
                g.q_conv = dalloc<bf16>((size_t)dq_l * 3 * batch_slots, &bytes_state);
                g.k_conv = dalloc<bf16>((size_t)dk_l * 3 * batch_slots, &bytes_state);
                g.v_conv = dalloc<bf16>((size_t)dv_l * 3 * batch_slots, &bytes_state);
                g.ssm = dalloc<float>((size_t)gh_l * GDP_V * GDP_QK * batch_slots, &bytes_state);
            } else {
                l.mixer = 2;
                Dsa& d = l.dsa;
                const int ah_l = att_heads();
                d.wq = up_q_row_slice(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H, (int64_t)tp_rank * ah_l * ATT_HD, (int64_t)ah_l * ATT_HD);
                d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
                d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
                d.wo = up_q_col_slice(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD, (int64_t)tp_rank * ah_l * ATT_HD, (int64_t)ah_l * ATT_HD);
                d.qn_w = up_bf16(p + "attention.indexer.q_input_norm.weight", 1, H);
                d.qn_b = up_bf16(p + "attention.indexer.q_input_norm.bias", 1, H);
                d.idx_wq_b = up_bf16(p + "attention.indexer.wq_b.weight", IDX_HEADS * IDX_HD, H);
                d.idx_wk = up_bf16(p + "attention.indexer.wk.weight", IDX_HD, H);
                d.kn_w = up_bf16(p + "attention.indexer.k_norm.weight", 1, IDX_HD);
                d.kn_b = up_bf16(p + "attention.indexer.k_norm.bias", 1, IDX_HD);
                d.idx_wp = up_bf16(p + "attention.indexer.weights_proj.weight", IDX_HEADS, H);
                const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
                const bool use_planar = sm120_kv_planar && (kv_type == NcKvType::Q8_0 || kv_type == NcKvType::FP8);
                const size_t planar_code_bpt = ATT_HD;  // 256 bytes/tok (int8 or fp8)
                const size_t planar_scale_bpt = (kv_type == NcKvType::FP8) ? sizeof(float) : (size_t)(ATT_HD / 32) * 2u;  // 4 or 16 B/tok
                if (kv_stream_on) {
                    if (!d.kv_stream.init(max_ctx, kv_resident_cells, kv_rb, &bytes_state, &kv_stream_host_bytes,
                                          kv_ssd_spill_on ? kv_ram_cells : -1)) {
                        if (use_engine_builder) {
                            load_failure = ncx::LoadFailureKind::builder_rejected;
                            std::fprintf(stderr, "ncx: streamed host KV allocation failed (silent VRAM fallback forbidden under --engine-builder)\n");
                            for (auto& prev_l : L) if (prev_l.mixer == 2) prev_l.dsa.kv_stream.release();
                            return false;
                        }
                        // Graceful non-fatal fallback if host pinning or SSD spill init fails mid-load
                        std::fprintf(stderr, "[ncx] streamed DSA KV: host/SSD allocation failed; falling back to VRAM KV\n");
                        for (auto& prev_l : L) if (prev_l.mixer == 2) prev_l.dsa.kv_stream.release();
                        kv_stream_on = false;
                        kv_ssd_spill_on = false;
                        kv_resident_cells = 0;
                        kv_ram_cells = 0;
                        kv_stream_host_bytes = 0;
                        kv_stage.release();
                        kv_ssd_stage.release();
                        for (auto& prev_l : L) {
                            if (prev_l.mixer == 2) {
                                prev_l.dsa.kc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                                prev_l.dsa.vc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                                prev_l.dsa.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                            }
                        }
                        d.kc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                        d.vc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                        d.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                    } else {
                        d.kc = d.kv_stream.d_kc_host;
                        d.vc = d.kv_stream.d_vc_host;
                        d.ikc = (bf16*)d.kv_stream.d_ikc_host;
                    }
                } else if (kv_elastic) {
                    for (int i = 0; i < batch_slots; ++i) {
                        auto& cache = d.cache(i);
                        auto& arena = slot_kv(i);
                        if (use_planar) {
                            cache.kc = arena.add(planar_code_bpt);
                            cache.vc = arena.add(planar_code_bpt);
                            cache.ks = arena.add(planar_scale_bpt);
                            cache.vs = arena.add(planar_scale_bpt);
                        } else {
                            cache.kc = arena.add(kv_rb);
                            cache.vc = arena.add(kv_rb);
                        }
                        cache.ikc = (bf16*)arena.add((size_t)IDX_HD * 2);
                        if (sm120_idx_on) cache.ikc_f16 = arena.add((size_t)IDX_HD * 2);
                        if (!cache.kc || !cache.vc || !cache.ikc || (use_planar && (!cache.ks || !cache.vs)) || (sm120_idx_on && !cache.ikc_f16)) {
                            std::fprintf(stderr, "elastic KV: address reservation failed\n");
                            return false;
                        }
                    }
                } else {
#if defined(STRATA_USE_HIP)
                    static const bool dyn_kv_env = !std::getenv("NCX_HIP_DYN_KV") || std::atoi(std::getenv("NCX_HIP_DYN_KV")) != 0;
                    if (dyn_kv_env && !use_planar && !elastic_kv && !kv_elastic && !kv_stream_on && max_ctx > 8192) {
                        if (!hip_dyn_kv) {
                            hip_dyn_kv = true;
                            kv_cap_ctx = 8192;
                            std::fprintf(stderr, "[ncx] KV cache: elastic dynamic hipMalloc (init %d -> max %d tokens, 0 static reserve)\n", kv_cap_ctx, max_ctx);
                        }
                        CK(cudaMalloc(&d.kc, (size_t)kv_cap_ctx * kv_rb));
                        CK(cudaMalloc(&d.vc, (size_t)kv_cap_ctx * kv_rb));
                        CK(cudaMalloc(&d.ikc, (size_t)kv_cap_ctx * IDX_HD * sizeof(bf16)));
                        d.kc_init = d.kc;
                        d.vc_init = d.vc;
                        d.ikc_init = d.ikc;
                        bytes_state += (size_t)kv_cap_ctx * (2 * kv_rb + (size_t)IDX_HD * sizeof(bf16));
                    } else
#endif
                    {
                        if (use_planar) {
                            d.kc = kv_alloc_bytes((size_t)max_ctx * planar_code_bpt, planar_code_bpt, &bytes_state);
                            d.vc = kv_alloc_bytes((size_t)max_ctx * planar_code_bpt, planar_code_bpt, &bytes_state);
                            d.ks = kv_alloc_bytes((size_t)max_ctx * planar_scale_bpt, planar_scale_bpt, &bytes_state);
                            d.vs = kv_alloc_bytes((size_t)max_ctx * planar_scale_bpt, planar_scale_bpt, &bytes_state);
                        } else {
                            d.kc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                            d.vc = kv_alloc_bytes((size_t)max_ctx * kv_rb, kv_rb, &bytes_state);
                        }
                        d.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                        if (sm120_idx_on) d.ikc_f16 = kv_alloc_bytes((size_t)max_ctx * IDX_HD * 2, (size_t)IDX_HD * 2, &bytes_state);
                    }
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
                const int di_l = dense_inter();
                l.d_w1 = up_q_row_slice(p + "ffn.ffn.w1.weight", 12288, H, (int64_t)tp_rank * di_l, di_l);
                l.d_w2 = up_q_col_slice(p + "ffn.ffn.w2.weight", H, 12288, (int64_t)tp_rank * di_l, di_l);
            } else {
                l.ffn = 2;
                l.moe_slot = moe_slot++;
                l.sc_read = up_f32(p + "shortcut_moe_reader.read_logit", 3);
                l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
                l.gate = up_bf16(p + "gate.weight", NEXP, H);
                l.router_bias = up_f32(p + "router_biases", NEXP);
#if defined(STRATA_USE_HIP)
                static const bool latent_q8 = !std::getenv("NCX_LATENT_Q8") || std::atoi(std::getenv("NCX_LATENT_Q8")) != 0;
                if (pack.is_gguf && latent_q8) {
                    l.down_q = up_q(p + "routed_expert_down_proj.weight", LAT, H);
                    l.up_q = up_q(p + "routed_expert_up_proj.weight", H, LAT);
                    if (!l.down_q.is_iq()) l.down = l.down_q.bf;
                    if (!l.up_q.is_iq()) l.up = l.up_q.bf;
                } else
#endif
                {
                    l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
                    l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
                }
                l.latent_norm = tensor(p + "routed_expert_norm.weight") ? up_bf16(p + "routed_expert_norm.weight", 1, LAT) : ones768;
                const int si_l = shared_inter();
                l.sh_w1 = up_q_row_slice(p + "shared_experts.w1.weight", IDIM, H, (int64_t)tp_rank * si_l, si_l);
                l.sh_w2 = up_q_col_slice(p + "shared_experts.w2.weight", H, IDIM, (int64_t)tp_rank * si_l, si_l);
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
                if (l.down_q.is_iq()) addq(l.down_q);
                else l.pf.emplace_back(l.down, (size_t)LAT * H * 2);
                if (l.up_q.is_iq()) addq(l.up_q);
                else l.pf.emplace_back(l.up, (size_t)H * LAT * 2);
            }
        }
        L.push_back(l);
    }
    if (moe_slot != (int)pack.moe_ids.size()) {
        std::fprintf(stderr, "moe layer count mismatch: found %d, manifest says %d\n", moe_slot, (int)pack.moe_ids.size());
        return false;
    }
    if (dense_staged || dense_fallback)
        std::fprintf(stderr, "[ncx] dense upload: staged=%zu fallback=%zu peak_scratch=%zu bytes\n",
                     dense_staged, dense_fallback, dense_peak);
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
    if (kv_stream_on && (kv_host_dma || kv_ssd_spill_on)) {
        const int stg_rows = std::max(Tmax, pp_max > 0 ? pp_max : Tmax);
        if (!kv_stage.init(stg_rows, nc_kv_row_bytes(ATT_HD, kv_type), &bytes_state)) {
            std::fprintf(stderr, "[ncx] streamed DSA KV: VRAM staging pool alloc failed; falling back to direct mapped stores\n");
            kv_host_dma = false;
        }
    }
    if (kv_stream_on && kv_ssd_spill_on) {
        if (!kv_ssd_stage.init(2048, nc_kv_row_bytes(ATT_HD, kv_type), &bytes_state, &kv_stream_host_bytes)) {
            std::fprintf(stderr, "[ncx] FATAL: E12 SSD staging pool allocation failed\n");
            return false;
        }
    }
    ncx::prealloc_verify_scratch();
    idx_scores_elems = (size_t)std::min(Tmax, idx_tile()) * (size_t)max_ctx;
    d_idx_scores = dalloc<float>(idx_scores_elems);
    idx_topk_scratch_words = std::max<size_t>((size_t)2052 + (size_t)max_ctx, (size_t)8 * (2048 + 8 + 2 * 256));
    d_idx_topk_scratch = dalloc<uint32_t>(idx_topk_scratch_words);
    const double eff_vram_load = use_engine_builder
        ? ncx::effective_vram_gib((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
        : (double)arch.vram_bytes / 1073741824.0;
    logit_rows = ncx::logits_rows(Tmax, want_golden, eff_vram_load >= 20.0);
    d_logits = dalloc<float>((size_t)logit_rows * VOCAB);
#if !defined(STRATA_USE_HIP)
    if (!head_loras.load<NcGgufDir>(head_lora_paths, "nemochonk", H, VOCAB, logit_rows, true)) {
        refuse_head_lora("unable to load output LoRA (check format, dimensions and free VRAM)");
        return false;
    }
#endif
    d_xh = dalloc<float>((size_t)8 * 12288);
    wscratch_elems = std::max<size_t>(wscratch_elems, 1);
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
        const char* iqppe = std::getenv("NCX_IQ_PP_INT8");
        if (pack.is_gguf) {
            iq_pp_int8 = iqppe ? (std::atoi(iqppe) != 0) : (arch.sm >= 80);
            if (iq_pp_int8 && !use_pp_dp4a && Tmax >= 16 && !(ppe && std::atoi(ppe) == 0))
                use_pp = ncx::pp_trunk_init(Tmax, 12288, ppx ? std::atoi(ppx) : acfg.pp_x16);
        } else if (!use_pp_dp4a && Tmax >= 16 && !(ppe && std::atoi(ppe) == 0)) {
            use_pp = ncx::pp_trunk_init(Tmax, 12288, ppx ? std::atoi(ppx) : acfg.pp_x16);
        }
    }
    // On sm_75+ with use_pp && pp_tile active, every S8_K prefill GEMM (M >= 9) runs directly from int8 weights without dequant scratch (saves ~109 MiB VRAM).
    if (Tmax > 8 && (use_pp_dp4a || bf16_f32_stream != nullptr || !use_pp || !pp_tile || f16tc || pack.is_gguf)) d_wscratch = dalloc<bf16>(wscratch_elems);
#else
    {
        const char* iqppe = std::getenv("NCX_IQ_PP_INT8");
        if (pack.is_gguf) {
            // Live RX 7900 XT (gfx1100) A/B: native rocBLAS/WMMA BF16 prefill beats Q8_0 WMMA by +0.8% and avoids 108 MiB d_wscratch;
            // keep P18 INT8 prompt GEMM default ON on CUDA (sm >= 80, +3.2% measured on Blackwell) and opt-in via NCX_IQ_PP_INT8=1 on HIP.
            iq_pp_int8 = iqppe ? (std::atoi(iqppe) != 0) : false;
        }
    }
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
    (void)used0;
    if (d_stage) { CK(cudaFree(d_stage)); d_stage = nullptr; stage_cap = 0; }  // upload staging is not part of the steady footprint
#if !defined(STRATA_USE_HIP)
    if (arch.sm == 75 && Tmax > 8 && d_gdp_prep == nullptr) {
        if (cudaMalloc(&d_gdp_prep, (size_t)Tmax * GDP_HEADS * 520 * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            d_gdp_prep = nullptr;
        }
    }
#endif
    if (defer_setup_experts) {
        load_failure = ncx::LoadFailureKind::none;
        reset();
        return true;
    }
    setup_experts();
    const bool planned_full = !force_pool_for_elastic_kv;
    if (use_engine_builder) {
        size_t fb_post = 0, tb_post = 0;
        ncx_mem_info(&fb_post, &tb_post);
        uint64_t kv_peak_actual = 0;
        if (kv_elastic) {
            for (int i = 0; i < batch_slots; ++i) kv_peak_actual += slot_kv(i).reserved_bytes();
            kv_peak_actual += ncx::kv_headroom_bytes_cuda;
        }
        ncx::PostAllocFacts facts{};
        facts.planned_full = planned_full;
        facts.actual_full = tier.full;
        facts.kv_storage = planned_kv_storage;
        facts.pool_elastic = pool_elastic;
        facts.actual_pool_bytes = pool_elastic ? pool_arena.mapped_bytes() : bytes_experts;
        facts.actual_nslots = tier.nslots;
        facts.actual_nscratch = tier.nscratch;
        facts.slot_bytes = static_cast<uint32_t>(tier.slot_bytes);
        facts.free_bytes_after_experts = fb_post;
        facts.kv_peak_growth_bytes = kv_peak_actual;
        const auto post_chk = ncx::verify_post_alloc(
            planned_build, facts, batch_slots, batch_slots, to_plan_kv(kv_type), kv_elastic);
        if (!post_chk.ok) {
            load_failure = ncx::LoadFailureKind::builder_rejected;
            last_builder_rejection = post_chk.rejection;
            std::fprintf(stderr, "ncx: post-allocation verification rejected builder plan (%s: %s)\n",
                         post_chk.rejection.code ? post_chk.rejection.code : "schedule_mismatch",
                         post_chk.rejection.message ? post_chk.rejection.message : "post-allocation mismatch");
            return false;
        }
    }
    load_failure = ncx::LoadFailureKind::none;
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
    const bool skip_gdp_split = !pack.is_gguf && pp_aliasing && gdp_fast_env && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3;
    const bool compact_split = pp_aliasing && mqa_wr_env && (T > 8) && (ATT_HEADS == 16) &&
                               (kv_type == NcKvType::BF16 || (!kv_stream_on && arch.sm >= 75 && (kv_type == NcKvType::Q8_0 || kv_type == NcKvType::Q4_0)));
    const size_t mqa_split_slots = compact_split ? size_t{256} : split_slots;  // keep 8x32 split scratch for prefill_super tail chunks (Tc <= 8)
    const bool bw_active = (acfg.bw_experts && !(std::getenv("NCX_BW") && std::atoi(std::getenv("NCX_BW")) == 0)) ||
                           (std::getenv("NCX_BW") && std::atoi(std::getenv("NCX_BW")) != 0);
    const bool i8_active = (acfg.grouped_i8 > 0) || (std::getenv("NCX_GROUPED_I8") && std::atoi(std::getenv("NCX_GROUPED_I8")) > 0);
#if !defined(STRATA_USE_HIP)
    static const bool iq_q8_env = !std::getenv("NCX_IQ_FP32") || std::atoi(std::getenv("NCX_IQ_FP32")) == 0;
    const bool skip_xs_ha = pp_aliasing && !f16tc && (
        (pack.iq_experts() && iq_q8_env) ||
        (!pack.iq_experts() && !no_grp_env && !acfg.grouped_dp4a && acfg.grouped_prefill && (i8_active || bw_active)));
#else
    const bool skip_xs_ha = false;
#endif
    const bool aq_two_plane = pack.iq_experts() || (acfg.expert_i8 >= 2 || acfg.grouped_i8 >= 2 || acfg.grouped_dp4a >= 2 || acfg.bw_experts || std::getenv("NCX_BW") != nullptr);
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
        const bool alias_xs_y = pp_aliasing && !peer;
        if (!alias_xs_y) xs.y = dalloc<float>(T * TOPK * LAT);
        const size_t after_perm = arena_used;
        arena_used = mix_ffn_base;
        xs.h = skip_xs_ha ? nullptr : dalloc<float>(T * TOPK * IDIM);
        xs.a = xs.h;
        xs.aq = dalloc<int8_t>((size_t)T * TOPK * aq_stride);
        xs.as = dalloc<float>((size_t)T * TOPK * 32);
        if (alias_xs_y) xs.y = dalloc<float>(T * TOPK * LAT);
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
            if (!alias_xs_y) xs.y = dalloc<float>(T * TOPK * LAT);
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
    if (tp_on()) {
        d_tp_part_mix = dalloc<float>(T * H);
        d_tp_part_z = dalloc<float>(T * LAT);
        d_tp_part_ffn = dalloc<float>(T * H);
    }
}

bool Engine::setup_experts_tp2_full(const std::vector<uint8_t>& own) {
    CK(cudaSetDevice(dev));
    CK(ncx::reserve_expert_verify() ? cudaSuccess : cudaErrorMemoryAllocation);
    const double t0 = now_s();
    const size_t total_experts = pack.experts.size();
    tp_own = own;
    auto fix_flags = [&](const ncx::Expert& x) {
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    std::vector<int64_t> loff(total_experts, -1);
    uint64_t local_bytes = 0;
    size_t local_cnt = 0;
    for (size_t g = 0; g < total_experts; ++g) {
        if (own[g] != (uint8_t)tp_rank) continue;
        loff[g] = (int64_t)local_bytes;
        local_bytes += (pack.experts[g].bytes + 255ull) & ~255ull;
        ++local_cnt;
    }
    d_sec4 = dalloc<uint8_t>((size_t)std::max<uint64_t>(local_bytes, 256ull), &bytes_experts);
    // 4-thread parallel read + async H2D upload in ~64 MiB chunks (works for BOTH .strata and .gguf!)
    struct Blk { size_t first, last; uint64_t lo, hi; };
    std::vector<Blk> blks;
    size_t first = 0;
    bool open = false;
    uint64_t lo = 0;
    for (size_t g = 0; g < total_experts; ++g) {
        if (own[g] != (uint8_t)tp_rank) continue;
        if (!open) { first = g; lo = (uint64_t)loff[g]; open = true; }
        const uint64_t end = (uint64_t)loff[g] + pack.experts[g].bytes;
        if (end - lo >= (64ull << 20)) { blks.push_back({first, g, lo, end}); open = false; }
    }
    if (open) {
        size_t lastg = first;
        for (size_t g = first; g < total_experts; ++g) if (own[g] == (uint8_t)tp_rank) lastg = g;
        blks.push_back({first, lastg, lo, (uint64_t)loff[lastg] + pack.experts[lastg].bytes});
    }
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> th;
    const int NT = 4;
    for (int t = 0; t < NT; ++t) {
        th.emplace_back([&]() {
            CK(cudaSetDevice(dev));
            uint8_t* hb = nullptr;
            cudaStream_t s2 = nullptr;
            const size_t HB = 128ull << 20;
            if (cudaMallocHost(&hb, HB) != cudaSuccess) { failed = true; return; }
            cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
            while (!failed) {
                const size_t bi = next.fetch_add(1);
                if (bi >= blks.size()) break;
                const Blk& b = blks[bi];
                if (b.hi - b.lo > HB) { failed = true; break; }
                for (size_t g = b.first; g <= b.last; ++g) {
                    if (own[g] != (uint8_t)tp_rank) continue;
                    if (!pack.pread_expert(pack.experts[g], hb + ((uint64_t)loff[g] - b.lo))) { failed = true; break; }
                }
                if (failed) break;
                cudaMemcpyAsync(d_sec4 + b.lo, hb, b.hi - b.lo, cudaMemcpyHostToDevice, s2);
                cudaStreamSynchronize(s2);
            }
            cudaStreamDestroy(s2);
            cudaFreeHost(hb);
        });
    }
    for (auto& x : th) x.join();
    if (failed) return false;
    std::vector<ncx::ExpDesc> tab(total_experts, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
    for (size_t g = 0; g < total_experts; ++g) {
        if (own[g] != (uint8_t)tp_rank) continue;
        const ncx::Expert& x = pack.experts[g];
        tab[g] = {d_sec4 + loff[g], x.w2off, x.c1, x.c2, fix_flags(x)};
    }
    d_exp = dalloc<ncx::ExpDesc>(tab.size());
    CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    d_tp_own = dalloc<uint8_t>(total_experts);
    CK(cudaMemcpy(d_tp_own, own.data(), total_experts, cudaMemcpyHostToDevice));
    tier.full = true;
    tier.slot_bytes = 0;
    std::fprintf(stderr, "[ncx-tp2] rank %d (GPU %d): FULL disjoint EP-2 experts, %zu/%zu slabs (%.2f GiB in VRAM, %.1fs)\n",
                 tp_rank, dev, local_cnt, total_experts, local_bytes / 1073741824.0, now_s() - t0);
    return true;
}

void Engine::setup_experts_tp2_pool(const std::vector<uint8_t>& own) {
    CK(cudaSetDevice(dev));
    tp_own = own;
    d_tp_own = dalloc<uint8_t>(own.size());
    CK(cudaMemcpy(d_tp_own, own.data(), own.size(), cudaMemcpyHostToDevice));
    setup_experts();
}

// ---------------------------------------------------------------------------------------------
// Routed-expert storage: FULL (exact copy of Section 4 in VRAM) when the budget allows, else a POOL of uniform slots.
// ---------------------------------------------------------------------------------------------
void Engine::setup_experts() {
    CK(ncx::reserve_expert_verify() ? cudaSuccess : cudaErrorMemoryAllocation);
    const size_t total_experts = pack.experts.size();
    // Populate h_tab_meta BEFORE setup_experts_peer() so full EP-2 (which returns early when !peer_pool)
    // still has valid per-layer IQ codec metadata for HIP peer dispatch (#12785/#12685).
    auto fix_flags = [&](const ncx::Expert& x) {
        // The real pack sets flags=3 on EVERY slab, MXFP4 included, but the MXFP4 slabs are the untouched native
        // checkpoint experts (stage3_qat_summary.mxfp4_slabs_bit_exact_untouched) and the pack's Python reference
        // never applies FWHT to them: only the S*_K / S2_E8P sides are rotated.
        uint16_t fl = x.flags;
        if (x.c1 == ncx::C_MXFP4) fl &= (uint16_t)~1u;
        if (x.c2 == ncx::C_MXFP4) fl &= (uint16_t)~2u;
        return fl;
    };
    if (h_tab_meta.size() != total_experts) {
        h_tab_meta.resize(total_experts);
        for (size_t i = 0; i < total_experts; ++i) {
            const ncx::Expert& x = pack.experts[i];
            h_tab_meta[i].base = nullptr;
            h_tab_meta[i].w2off = x.w2off;
            h_tab_meta[i].c1 = x.c1;
            h_tab_meta[i].c2 = x.c2;
            h_tab_meta[i].flags = fix_flags(x);
        }
    }
    if (peer_dev >= 0) {
        setup_experts_peer();
        if (!peer_pool) return;
    }
    const double t0 = now_s();
    // Layer split: this stage holds only its own blocks' experts. They are one contiguous range of Section 4 (the directory is ordered by MoE layer).
    std::vector<char> own(total_experts, split_on() ? 0 : 1);
    uint64_t own_off = 0, n4 = pack.sec_len[4];
    if (split_on()) {
        uint64_t lo = n4, hi = 0;
        for (const auto& l : L) {
            if (l.ffn != 2) continue;
            for (size_t g = (size_t)l.moe_slot * NEXP; g < std::min(total_experts, (size_t)(l.moe_slot + 1) * NEXP); ++g) {
                const uint64_t o = pack.experts[g].off - pack.sec_off[4];
                own[g] = 1;
                lo = std::min<uint64_t>(lo, o);
                hi = std::max<uint64_t>(hi, o + pack.experts[g].bytes);
            }
        }
        own_off = std::min(lo, hi);
        n4 = hi - own_off;
    }
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
    const size_t used_now = tb - fb;
    size_t budget_total = tb;
    if (vram_cap_gib > 0) budget_total = std::min<size_t>(tb, used_base + (size_t)(vram_cap_gib * 1073741824.0));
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
                else if (arch.cls == ncx::ArchClass::RDNA2 && tb_gib >= 14.5) base_reserve_gib = std::max(base_reserve_gib, 2.75);
                else if (arch.cls == ncx::ArchClass::RDNA2 && tb_gib >= 11.0) base_reserve_gib = std::max(base_reserve_gib, 1.50);
                else if (arch.cls == ncx::ArchClass::RDNA3 && tb_gib >= 14.5) base_reserve_gib = std::max(base_reserve_gib, 1.75);
                else if (arch.cls == ncx::ArchClass::RDNA3 && tb_gib >= 11.0) base_reserve_gib = std::max(base_reserve_gib, 1.25);
                else if (tb_gib >= 11.0 && tb_gib <= 16.5) base_reserve_gib = std::max(base_reserve_gib, 0.85);
            } else {
                const double wddm_floor = (arch.cls == ncx::ArchClass::RDNA2 && tb_gib >= 14.5) ? 3.25
                                        : (arch.cls == ncx::ArchClass::RDNA2 && tb_gib >= 11.0) ? 2.00
                                        : (arch.cls == ncx::ArchClass::RDNA3 && tb_gib >= 14.5) ? 2.25
                                        : (arch.cls == ncx::ArchClass::RDNA3 && tb_gib >= 11.0) ? 1.75
                                        : (tb_gib >= 11.0 ? 1.15 : 0.75);
                base_reserve_gib = std::max(base_reserve_gib, wddm_floor);
            }
#else
            const double wddm_floor = tb_gib >= 11.0 ? 1.15 : 0.75;
            base_reserve_gib = std::max(base_reserve_gib, wddm_floor);
#endif
        }
    }
#endif
    // Keep the load-time VRAM reserve / --vram-gib cap when KV grows or the hot pool restores (#11895, #12868).
    // On Windows, prevents WDDM shared-RAM paging; on Linux/Docker, enforces --vram-reserve-mib / --vram-gib so
    // long-context KV borrows from the hot expert pool instead of eating into the user's VRAM reserve.
    if (!arch.integrated) {
        size_t reserve_floor = (size_t)(base_reserve_gib * 1073741824.0);
        if (vram_cap_gib > 0.0) {
            const size_t cap_b = (size_t)(vram_cap_gib * 1073741824.0);
            if (tb > cap_b) reserve_floor = std::max(reserve_floor, tb - cap_b);
        }
        kv_headroom = std::max(kv_headroom, reserve_floor);
    }
    const double vision_res = vision_loaded_gpu ? 0.0 : vision_gib_plan;
    const size_t post_alloc_reserve = (size_t)((vision_res + mtp_gib_plan) * 1073741824.0) + history_reserve;
    size_t reserve = (size_t)(base_reserve_gib * 1073741824.0) + post_alloc_reserve;
    // Issues #10420, #10435, #10660, #11641: when --vram-gib was explicitly supplied, budget_total already reflects the user's
    // --vram-reserve-mib; unified VMM PoolArena <-> KvArena handles KV growth dynamically without static ekv_hold subtraction.
    const size_t budget_reserve = (vram_cap_gib > 0) ? post_alloc_reserve : reserve;
    const size_t avail_budget = budget_total > used_now + budget_reserve ? budget_total - used_now - budget_reserve : 0;
    const size_t avail_free = fb > reserve ? fb - reserve : 0;
    const size_t avail = std::min(avail_budget, avail_free);
    uint32_t max_slab = 0;
    for (auto& x : pack.experts) max_slab = std::max(max_slab, x.bytes);
    tier.slot_bytes = max_slab;
    const uint64_t full_growth_need = (use_engine_builder && kv_elastic) ? planned_kv_growth_bytes : 0ull;
    tier.full = !peer && !tp_on() && !force_pool_for_elastic_kv &&
                (n4 + (64ull << 20) <= avail) && (n4 + full_growth_need <= avail);
    // the table of every slab (copied from pre-populated h_tab_meta)
    std::vector<ncx::ExpDesc> tab = h_tab_meta;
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
            // P24 (HIP): Surplus-VRAM per-layer split column-ordered W2 zero-skip (RDNA4 / RDNA3.5 / RDNA3).
            // Never allocates a monolithic slab (>1 GiB) and never evicts a single expert; respects WDDM / AMDGPU ttm.pages_limit.
            const char* col_env_s = std::getenv("NCX_W2_COLSKIP");
            const bool col_default_arch = (arch.cls == ncx::ArchClass::RDNA4 ||
                                           arch.cls == ncx::ArchClass::RDNA35 ||
                                           arch.cls == ncx::ArchClass::RDNA3);
            const bool want_colw2 = col_env_s ? (std::atoi(col_env_s) != 0) : col_default_arch;
            int col_layers_ok = 0;
            std::vector<size_t> col_exp_bytes((size_t)n_moe, 0);
            hip_colw2_layer_on.assign((size_t)n_moe, 0);
            d_hip_colw2_layers.assign((size_t)n_moe, nullptr);
            if (want_colw2 && r4_sides_cnt == 0) {
                size_t fb_now = 0, tb_now = 0;
                ncx_mem_info(&fb_now, &tb_now);
                const size_t col_guard = arch.integrated ? (3ull << 30) : (1536ull << 20);
                const size_t avail_left = (avail > total_alloc + col_guard) ? (avail - total_alloc - col_guard) : 0;
                const size_t fb_left = (fb_now > col_guard + post_alloc_reserve) ? (fb_now - col_guard - post_alloc_reserve) : 0;
                size_t col_budget = std::min(avail_left, fb_left);
                int max_col_layers = n_moe;
                if (const char* lim = std::getenv("NCX_W2_COLSKIP_LAYERS")) {
                    const int v = std::atoi(lim);
                    if (v >= 0) max_col_layers = std::min(max_col_layers, v);
                }
                std::vector<int> layer_ord((size_t)n_moe);
                std::iota(layer_ord.begin(), layer_ord.end(), 0);
                std::stable_sort(layer_ord.begin(), layer_ord.end(), [&](int a, int b) {
                    const float wa = layer_slot_weight(a), wb = layer_slot_weight(b);
                    return (wa != wb) ? (wa > wb) : (a < b);
                });
                size_t col_used = 0;
                for (int ms : layer_ord) {
                    if (col_layers_ok >= max_col_layers) break;
                    const int c2 = pack.experts[(size_t)ms * NEXP].c2;
                    const size_t eb = ncx::hip_colw2_expert_bytes(c2);
                    if (eb == 0) continue;
                    bool same = true;
                    for (int e = 1; e < NEXP; ++e) {
                        if (pack.experts[(size_t)ms * NEXP + (size_t)e].c2 != c2) { same = false; break; }
                    }
                    if (!same) continue;
                    const size_t lb = eb * (size_t)NEXP;
                    if (col_used + lb > col_budget) continue;
                    uint8_t* pl = nullptr;
                    if (cudaMalloc(&pl, lb) != cudaSuccess) {
                        (void)cudaGetLastError();
                        break;
                    }
                    d_hip_colw2_layers[(size_t)ms] = pl;
                    hip_colw2_layer_on[(size_t)ms] = 1;
                    col_exp_bytes[(size_t)ms] = eb;
                    col_used += lb;
                    ++col_layers_ok;
                }
                if (col_layers_ok > 0) {
                    hip_colw2_bytes = col_used;
                    bytes_experts += col_used;
                    planned_bytes += col_used;
                }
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
                        const int ex = (int)(i % NEXP);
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
                            if (hip_colw2_layer_on[(size_t)ms] && d_hip_colw2_layers[(size_t)ms]) {
                                ncx::launch_repack_iq_to_colw2_hip(
                                    x.c2, dst + tab[i].w2off,
                                    d_hip_colw2_layers[(size_t)ms] + (size_t)ex * col_exp_bytes[(size_t)ms], s2);
                            }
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
            if (col_layers_ok > 0) {
                std::vector<const uint8_t*> h_col_ptrs(total_experts, nullptr);
                for (int ms = 0; ms < n_moe; ++ms) {
                    if (!hip_colw2_layer_on[(size_t)ms]) continue;
                    for (int ex = 0; ex < NEXP; ++ex)
                        h_col_ptrs[(size_t)ms * NEXP + (size_t)ex] =
                            d_hip_colw2_layers[(size_t)ms] + (size_t)ex * col_exp_bytes[(size_t)ms];
                }
                d_hip_colw2_ptrs = dalloc<const uint8_t*>(total_experts);
                CK(cudaMemcpy(d_hip_colw2_ptrs, h_col_ptrs.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                hip_colw2_on = true;
                std::fprintf(stderr, "[ncx] hip-colw2: %d/%d MoE layers (split per-layer, +%.2f GiB VRAM) enabled (P24 zero-skip)\n",
                             col_layers_ok, n_moe, hip_colw2_bytes / 1073741824.0);
            }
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
            // Blackwell sm_120a Wave-2 IQ routed experts + Task 19 (P24) surplus-VRAM column-ordered W2 zero-skip.
            // Live RTX PRO 6000 Blackwell A/B proved sm120a + Task 19 W2 zero-skip beats 100% R4 (+3.0%),
            // whereas sm120a WITHOUT zero-skip loses to BF16-native nc_kernels (-5.8% IQ3_S, -11.8% IQ2_XXS);
            // therefore OOTB engages sm120a strictly when surplus VRAM fits Task 19 W2 zero-skip (override: NCX_SM120_IQ=1|0).
            const char* sm120_env_s = std::getenv("NCX_SM120_IQ");
            const bool sm120_forced = sm120_env_s && std::atoi(sm120_env_s) != 0;
            const bool sm120_disabled = sm120_env_s && std::atoi(sm120_env_s) == 0;
            static const int zs_env = std::getenv("NCX_W2_COLSKIP") ? std::atoi(std::getenv("NCX_W2_COLSKIP")) : 1;
            const size_t n_moe_l_chk = pack.moe_ids.size();
            std::vector<uint8_t> v3_l_ok(n_moe_l_chk, 0);
            int v3_n_ok = 0;
            bool v3_ready = false;
            if (!sm120_disabled && sm120_v3_routed_on && n_moe_l_chk > 0) {
                for (size_t ms = 0; ms < n_moe_l_chk; ++ms) {
                    const int c1 = pack.experts[ms * NEXP].c1;
                    const int c2 = pack.experts[ms * NEXP].c2;
                    if (!ncx::sm120::v3_supports_iq_code(c1) || !ncx::sm120::v3_supports_iq_code(c2)) continue;
                    bool same = true;
                    for (int e = 1; e < NEXP; ++e) {
                        if (pack.experts[ms * NEXP + (size_t)e].c1 != c1 ||
                            pack.experts[ms * NEXP + (size_t)e].c2 != c2) { same = false; break; }
                    }
                    if (same) {
                        v3_l_ok[ms] = 1;
                        ++v3_n_ok;
                    }
                }
                v3_ready = (v3_n_ok > 0);
            }
            std::vector<uint8_t> sm120_l_ok(n_moe_l_chk, 0);
            int sm120_n_ok = 0;
            uint64_t zs_est_bytes = 0;
            int zs_est_layers = 0;
            bool sm120_ready = false;
            if (!v3_ready && !sm120_disabled && arch.sm >= 120 && n_moe_l_chk > 0 && ncx::sm120::init(0)) {
                for (size_t ms = 0; ms < n_moe_l_chk; ++ms) {
                    const int c1 = pack.experts[ms * NEXP].c1;
                    const int c2 = pack.experts[ms * NEXP].c2;
                    if (!ncx::sm120::supports_iq_code(c1) || !ncx::sm120::supports_iq_code(c2)) continue;
                    bool same = true;
                    for (int e = 1; e < NEXP; ++e) {
                        if (pack.experts[ms * NEXP + (size_t)e].c1 != c1 ||
                            pack.experts[ms * NEXP + (size_t)e].c2 != c2) { same = false; break; }
                    }
                    if (same) {
                        sm120_l_ok[ms] = 1;
                        ++sm120_n_ok;
                        if (zs_env != 0) {
                            const size_t sb = ncx::sm120::zeroskip_w2_bytes(c2);
                            if (sb > 0) { zs_est_bytes += (uint64_t)sb * (uint64_t)NEXP; ++zs_est_layers; }
                        }
                    }
                }
                const bool zs_fits = (zs_env != 0 && zs_est_layers > 0 && n4 + zs_est_bytes + (4ull << 30) <= avail);
                sm120_ready = (sm120_n_ok > 0) && (sm120_forced || zs_fits);
            }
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
            // Prefer sm120a Wave-3 xl ActQ16 (0 extra VRAM) or Wave-2 + Task 19 zero-skip when all layers are capable.
            const bool v3_all_layers = v3_ready && ((size_t)v3_n_ok == n_moe_l_chk);
            const bool sm120_all_layers = sm120_ready && ((size_t)sm120_n_ok == n_moe_l_chk);
            const bool full_r4 = !v3_all_layers && !sm120_all_layers && r4_exp_env && any_r4 && (r4_total + (2ull << 30) <= avail);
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
            // Pack all GGUF experts sequentially into d_sec4 (16-byte aligned + 16-byte tail slack for Wave-3 direct loads)
            // using parallel threads + pinned staging.
            std::vector<uint64_t> dst_off(total_experts, 0);
            uint64_t cur = 0;
            for (size_t i = 0; i < total_experts; ++i) {
                cur = (cur + 15ull) & ~15ull;
                dst_off[i] = cur;
                cur += pack.experts[i].bytes;
            }
            const uint64_t sec4_bytes = cur + 16ull;
            planned_bytes = used_now + sec4_bytes;
            d_sec4 = dalloc<uint8_t>((size_t)sec4_bytes, &bytes_experts);
            CK(cudaMemset(d_sec4 + cur, 0, 16u));
            bool use_zs = false;
            const size_t n_moe_l = pack.moe_ids.size();
            std::vector<size_t> zs_stride(n_moe_l, 0);
            std::vector<uint8_t> zs_l_ok(n_moe_l, 0);
            uint64_t zs_total_bytes = 0;
            int zs_layers_cnt = 0;
            if (sm120_ready && zs_env != 0 && n_moe_l > 0) {
                for (size_t ms = 0; ms < n_moe_l; ++ms) {
                    if (!sm120_l_ok[ms]) continue;
                    const int c2 = pack.experts[ms * NEXP].c2;
                    const size_t sb = ncx::sm120::zeroskip_w2_bytes(c2);
                    if (sb == 0) continue;
                    zs_stride[ms] = sb;
                    zs_l_ok[ms] = 1;
                    zs_total_bytes += (uint64_t)sb * (uint64_t)NEXP;
                    ++zs_layers_cnt;
                }
                if (zs_layers_cnt > 0 && n4 + zs_total_bytes + (4ull << 30) <= avail) {
                    d_sm120_zs_layers.assign(n_moe_l, nullptr);
                    bool alloc_ok = true;
                    for (size_t ms = 0; ms < n_moe_l; ++ms) {
                        if (!zs_l_ok[ms]) continue;
                        if (cudaMalloc(&d_sm120_zs_layers[ms], zs_stride[ms] * (size_t)NEXP) != cudaSuccess) {
                            (void)cudaGetLastError();
                            alloc_ok = false;
                            break;
                        }
                    }
                    if (alloc_ok) {
                        use_zs = true;
                        bytes_experts += (size_t)zs_total_bytes;
                    } else {
                        for (auto*& p : d_sm120_zs_layers) { if (p) { cudaFree(p); p = nullptr; } }
                        d_sm120_zs_layers.clear();
                        std::fill(zs_l_ok.begin(), zs_l_ok.end(), 0);
                    }
                } else {
                    std::fill(zs_l_ok.begin(), zs_l_ok.end(), 0);
                }
            }
            const int NT = use_zs ? 8 : 4;
            size_t max_zs_sb = 0;
            for (size_t sb : zs_stride) if (sb > max_zs_sb) max_zs_sb = sb;
            std::vector<std::thread> th;
            std::atomic<size_t> next{0};
            for (int t = 0; t < NT; ++t)
                th.emplace_back([&]() {
                    CK(cudaSetDevice(0));
                    uint8_t* hb = nullptr;
                    uint8_t* zs_hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, (size_t)max_slab));
                    if (use_zs && max_zs_sb > 0) CK(cudaMallocHost(&zs_hb, max_zs_sb));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const size_t i = next.fetch_add(1);
                        if (i >= total_experts) break;
                        const auto& x = pack.experts[i];
                        if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "gguf expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_sec4 + dst_off[i], hb, x.bytes, cudaMemcpyHostToDevice, s2));
                        if (use_zs) {
                            const size_t ms = i / (size_t)NEXP;
                            const size_t e  = i % (size_t)NEXP;
                            if (zs_l_ok[ms]) {
                                if (!ncx::sm120::zeroskip_repack_w2(x.c2, hb + x.w2off, zs_hb)) {
                                    std::fprintf(stderr, "zeroskip_repack_w2 failed\n");
                                    std::exit(8);
                                }
                                CK(cudaMemcpyAsync(d_sm120_zs_layers[ms] + e * zs_stride[ms], zs_hb, zs_stride[ms], cudaMemcpyHostToDevice, s2));
                            }
                        }
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    if (zs_hb) CK(cudaFreeHost(zs_hb));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
            for (size_t i = 0; i < total_experts; ++i) tab[i].base = d_sec4 + dst_off[i];
            h_tab_raw = tab;
            if (v3_ready) {
                std::vector<const uint8_t*> h_w1(total_experts), h_w2(total_experts);
                for (size_t i = 0; i < total_experts; ++i) {
                    h_w1[i] = d_sec4 + dst_off[i];
                    h_w2[i] = d_sec4 + dst_off[i] + pack.experts[i].w2off;
                }
                d_sm120_w1_ptrs = dalloc<const uint8_t*>(total_experts);
                d_sm120_w2_ptrs = dalloc<const uint8_t*>(total_experts);
                CK(cudaMemcpy(d_sm120_w1_ptrs, h_w1.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_sm120_w2_ptrs, h_w2.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                sm120_v3_layer_ok = std::move(v3_l_ok);
                d_exp = dalloc<ncx::ExpDesc>(tab.size());
                CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
                ncx::set_iq_dedup(false);
                std::fprintf(stderr, "[ncx] experts: FULL + sm120a Wave-3 xl (%d/%zu layers, 0 extra VRAM), %.2f GiB in VRAM, %.1fs\n",
                             v3_n_ok, n_moe_l, bytes_experts / 1073741824.0, now_s() - t0);
                return;
            }
            if (sm120_ready) {
                std::vector<const uint8_t*> h_w1(total_experts), h_w2(total_experts);
                for (size_t i = 0; i < total_experts; ++i) {
                    const size_t ms = i / (size_t)NEXP;
                    const size_t e  = i % (size_t)NEXP;
                    h_w1[i] = d_sec4 + dst_off[i];
                    h_w2[i] = (use_zs && zs_l_ok[ms]) ? (d_sm120_zs_layers[ms] + e * zs_stride[ms]) : (d_sec4 + dst_off[i] + pack.experts[i].w2off);
                }
                d_sm120_w1_ptrs = dalloc<const uint8_t*>(total_experts);
                d_sm120_w2_ptrs = dalloc<const uint8_t*>(total_experts);
                CK(cudaMemcpy(d_sm120_w1_ptrs, h_w1.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_sm120_w2_ptrs, h_w2.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
                sm120_iq_on = true;
                sm120_zs_on = use_zs;
                sm120_layer_ok = std::move(sm120_l_ok);
                sm120_zs_layer = std::move(zs_l_ok);
                d_exp = dalloc<ncx::ExpDesc>(tab.size());
                CK(cudaMemcpy(d_exp, tab.data(), tab.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
                ncx::set_iq_dedup(false);
                std::fprintf(stderr, "[ncx] experts: FULL + sm120a Wave-2 PDL (%d/%zu layers)%s, %.2f GiB in VRAM, %.1fs\n",
                             sm120_n_ok, n_moe_l,
                             use_zs ? " + Task19 W2 zero-skip (split allocs)" : "",
                             bytes_experts / 1073741824.0, now_s() - t0);
                return;
            }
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
                    CK(cudaSetDevice(dev));
                    uint8_t* hb = nullptr;
                    cudaStream_t s2;
                    CK(cudaMallocHost(&hb, CH));
                    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
                    while (true) {
                        const uint64_t o = next.fetch_add(CH);
                        if (o >= n4) break;
                        const size_t n = (size_t)std::min<uint64_t>(CH, n4 - o);
                        if (!pack.pread_all(hb, pack.sec_off[4] + own_off + o, n)) { std::fprintf(stderr, "expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_sec4 + o, hb, n, cudaMemcpyHostToDevice, s2));
                        CK(cudaStreamSynchronize(s2));
                    }
                    CK(cudaStreamDestroy(s2));
                    CK(cudaFreeHost(hb));
                });
            for (auto& x : th) x.join();
            for (size_t i = 0; i < total_experts; ++i) tab[i].base = own[i] ? d_sec4 + (pack.experts[i].off - pack.sec_off[4] - own_off) : nullptr;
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
#if defined(STRATA_USE_HIP)
    // Explicit override (NCX_W2_COLSKIP=1) in POOL mode: strictly OPT-IN (OOTB never evicts hot experts!).
    // Allocates per-layer split col-W2 buffers for A/B & parity verification on cards where the model runs in POOL mode.
    std::vector<size_t> pool_col_exp_bytes;
    int pool_col_layers_ok = 0;
    if (pack.is_gguf && !peer) {
        const char* col_env_s = std::getenv("NCX_W2_COLSKIP");
        if (col_env_s && std::atoi(col_env_s) > 0) {
            const int n_moe = (int)pack.moe_ids.size();
            const int req_layers = std::getenv("NCX_W2_COLSKIP_LAYERS")
                ? std::max(0, std::atoi(std::getenv("NCX_W2_COLSKIP_LAYERS")))
                : 4;
            const size_t max_col_budget = pool_bytes / 2;  // keep >= 50% of VRAM for the hot expert pool
            hip_colw2_layer_on.assign((size_t)n_moe, 0);
            d_hip_colw2_layers.assign((size_t)n_moe, nullptr);
            pool_col_exp_bytes.assign((size_t)n_moe, 0);
            size_t col_used = 0;
            for (int ms = 0; ms < n_moe && pool_col_layers_ok < req_layers; ++ms) {
                const int c2 = pack.experts[(size_t)ms * NEXP].c2;
                const size_t eb = ncx::hip_colw2_expert_bytes(c2);
                if (eb == 0) continue;
                bool same = true;
                for (int e = 1; e < NEXP; ++e) {
                    if (pack.experts[(size_t)ms * NEXP + (size_t)e].c2 != c2) { same = false; break; }
                }
                if (!same) continue;
                const size_t lb = eb * (size_t)NEXP;
                if (col_used + lb > max_col_budget) break;
                uint8_t* pl = nullptr;
                if (cudaMalloc(&pl, lb) != cudaSuccess) { (void)cudaGetLastError(); break; }
                d_hip_colw2_layers[(size_t)ms] = pl;
                hip_colw2_layer_on[(size_t)ms] = 1;
                pool_col_exp_bytes[(size_t)ms] = eb;
                col_used += lb;
                ++pool_col_layers_ok;
            }
            if (pool_col_layers_ok > 0) {
                hip_colw2_bytes = col_used;
                bytes_experts += col_used;
                pool_bytes = (pool_bytes > col_used ? (pool_bytes - col_used) : 0) & ~(size_t)16383;
            }
        }
    }
#endif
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
    if (uniform_prior) {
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
    // One filtered order drives slot sizing, RAM pinning, calibration and seeding in --peer-pool / --layer-split / --tp 2 pool modes.
    if (peer) order.erase(std::remove_if(order.begin(), order.end(), [&](int g) { return peer_own1[(size_t)g] != 0; }), order.end());
    if (split_on()) order.erase(std::remove_if(order.begin(), order.end(), [&](int g) { return !own[(size_t)g]; }), order.end());
    if (tp_on() && !tp_own.empty()) order.erase(std::remove_if(order.begin(), order.end(), [&](int g) { return tp_own[(size_t)g] != (uint8_t)tp_rank; }), order.end());
    // Graceful OOM backoff (Issue #10435): if desktop compositor / driver fragmentation rejects the full pool allocation, step down cleanly instead of exiting.
    // When elastic KV is active, back the pool with VMM (PoolArena) with a fine 2 MiB upper tail so tail hot slots can transfer
    // physical handles directly into KvArena via take_chunk() / give_chunk() (--kv-grow) with zero driver churn.
#if defined(STRATA_USE_HIP)
    const size_t pool_chunk_hint = 64ull << 20;
    const bool want_pool_vmm = kv_elastic;
#else
    const size_t pool_chunk_hint = 16ull << 20;
    const bool want_pool_vmm = kv_elastic || vision_ondemand_gpu;
#endif
    const size_t vis_fine_tail = vision_ondemand_gpu ? (size_t)(3072ull << 20) : 0;
    // A static fallback cannot lend VRAM to any slot. Cover all the independent arenas.
    size_t kv_reserved = 0;
    if (kv_elastic) {
        for (int i = 0; i < batch_slots; ++i) kv_reserved += slot_kv(i).reserved_bytes();
    }
    const size_t kv_fine_tail = std::min<size_t>(pool_bytes, std::max(kv_elastic ? (kv_reserved + ((size_t)128 << 20)) : (size_t)0, vis_fine_tail));
    for (int attempt = 0; attempt < 8; ++attempt) {
        const int neq = (int)std::min<size_t>(total_experts, pool_bytes / tier.slot_bytes);
        if (neq < MIN_POOL_SLOTS) { std::fprintf(stderr, "[ncx] VRAM budget too small for the expert pool (%d slots; minimum %d)\n", neq, MIN_POOL_SLOTS); std::exit(6); }
        if (want_pool_vmm && pool_arena.init(dev, pool_bytes, pool_chunk_hint, std::min(pool_bytes, kv_fine_tail))) {
            pool_elastic = true;
            tier.d_pool = pool_arena.base();
            pool_bytes = pool_arena.mapped_bytes();
            bytes_experts += pool_bytes;
            break;
        }
        // If PoolArena VMM failed while kv_elastic is ON, the static cudaMalloc/hipMalloc fallback cannot shrink or
        // lend chunks at runtime — hold the full elastic KV growth budget + headroom so ensure_kv_for() never OOMs!
        size_t static_bytes = pool_bytes;
        if (kv_elastic) {
            const size_t kv_hold = kv_reserved + (256ull << 20);
            const size_t min_bytes = (size_t)MIN_POOL_SLOTS * tier.slot_bytes;
            if (static_bytes > kv_hold + min_bytes) {
                static_bytes = (static_bytes - kv_hold) & ~(size_t)16383;
            } else if (!use_engine_builder && static_bytes > min_bytes) {
                static_bytes = min_bytes & ~(size_t)16383;
            } else if (use_engine_builder) {
                std::fprintf(stderr, "ncx: static pool fallback cannot reserve full-context elastic KV headroom under --engine-builder\n");
                tier.nslots = 0;
                tier.nscratch = 0;
                return;
            }
        }
        uint8_t* p = nullptr;
        if (cudaMalloc(&p, static_bytes) == cudaSuccess) {
            tier.d_pool = p;
            pool_bytes = static_bytes;
            bytes_experts += pool_bytes;
            if (kv_elastic) {
                std::fprintf(stderr, "[ncx] elastic pool VMM unavailable; using static pool %.2f GiB (reserved %.2f GiB headroom for elastic KV)\n",
                             pool_bytes / 1073741824.0, (kv_reserved + (256ull << 20)) / 1073741824.0);
            }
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
    tier.pin_ptr.assign(total_experts, nullptr);
    tier.pin_dev.assign(total_experts, nullptr);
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
            const size_t cpu_t = (size_t)std::max(1, std::min(Tmax, 8));
            const size_t cpu_t_alloc = (cpu_short_max_t > 8 && !arch.integrated)
                ? (size_t)std::max<int>((int)cpu_t, std::min(Tmax, cpu_short_max_t))
                : cpu_t;
            cpu_jobs_cap = (cpu_t_alloc > 8)
                ? std::max<size_t>(cpu_t * TOPK, (size_t)std::min<int>((int)cpu_t_alloc * TOPK, (cpu_short_max_t > 128) ? 1024 : (int)CPU_SHORT_MAX_JOBS))
                : (cpu_t * TOPK);
            cpool.reset(new ncx::NcxCpuExpertPool(thr, pack.e8p));
            h_zf.assign(cpu_t_alloc * LAT, 0.f);
#if defined(_WIN32) && defined(STRATA_USE_HIP)
            // #12882: on Windows AMD HIP (PAL/WDDM), hipHostRegister on unaligned MSVC std::vector heap buffers
            // (192 KiB h_lat / 1.5 MiB h_ycpu in SHORT_PREFILL_HYBRID) triggers async launch failures (719).
            // Allocate genuine page-aligned pinned host buffers via cudaMallocHost instead.
            if (cudaMallocHost(&h_lat_pin, cpu_t_alloc * LAT * sizeof(uint16_t)) == cudaSuccess && h_lat_pin) {
                std::memset(h_lat_pin, 0, cpu_t_alloc * LAT * sizeof(uint16_t));
                h_lat_n = cpu_t_alloc * LAT;
            } else {
                (void)cudaGetLastError();
                h_lat_pin = nullptr;
                h_lat_n = 0;
                h_lat.assign(cpu_t_alloc * LAT, 0);
            }
            if (cudaMallocHost(&h_ycpu_pin, cpu_jobs_cap * LAT * sizeof(float)) == cudaSuccess && h_ycpu_pin) {
                std::memset(h_ycpu_pin, 0, cpu_jobs_cap * LAT * sizeof(float));
                h_ycpu_n = cpu_jobs_cap * LAT;
            } else {
                (void)cudaGetLastError();
                h_ycpu_pin = nullptr;
                h_ycpu_n = 0;
                h_ycpu.assign(cpu_jobs_cap * LAT, 0.f);
            }
#else
            h_lat.assign(cpu_t_alloc * LAT, 0);
            h_ycpu.assign(cpu_jobs_cap * LAT, 0.f);
            // P13 (#11142): pin h_lat and h_ycpu on BOTH CUDA and HIP so async D2H/H2D never stalls the host thread.
            h_lat_registered = (cudaHostRegister(h_lat.data(), h_lat.size() * 2, cudaHostRegisterPortable) == cudaSuccess);
            h_ycpu_registered = (cudaHostRegister(h_ycpu.data(), h_ycpu.size() * 4, cudaHostRegisterPortable) == cudaSuccess);
            if (!h_lat_registered || !h_ycpu_registered) (void)cudaGetLastError();
#endif
            d_ycpu = dalloc<float>(cpu_jobs_cap * LAT);
            d_cpidx = dalloc<int>(cpu_jobs_cap);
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
    {
        const size_t hot_n = std::min<size_t>((size_t)tier.nhot, order.size());
        for (size_t i = hot_n; i < order.size(); ++i) ram_order.push_back(order[i]);
        for (size_t i = hot_n; i-- > 0;) ram_order.push_back(order[i]);
    }
    // #12479: pre-allocate the small (~43 MB) pinned staging ring BEFORE the large pinned expert tier so that on
    // Windows CUDA 13.3+ WDDM, hitting the driver's pinning ceiling on the expert tier can never poison h_stage with
    // CUDA_ERROR_ALREADY_MAPPED (208) and force synchronous copies.
    if (!tier.full) (void)ensure_stage();

    // pinned host copy of the hottest non-resident slabs (RAM tier); overflow fills ordinary pageable RAM before falling back to PACK/SSD
    // When CPU vision is loaded, reserve extra host RAM headroom (~3 GiB) for image decode/encoding buffers (#10739).
    const double keep_gib = std::getenv("NCX_RAM_KEEP_GIB") ? std::atof(std::getenv("NCX_RAM_KEEP_GIB")) : (vision_loaded_cpu ? 5.0 : 2.0);
    {
        if (ram_gib < 0) ncx_trim_working_set();
        const double avail_gib = ncx_host_avail_bytes() / 1073741824.0;
        const double total_phys_gib = ncx_host_total_phys_bytes() / 1073741824.0;
        const double kv_headroom_gib = kv_stream_on
            ? (8.0 * (double)max_ctx * (2.0 * (double)nc_kv_row_bytes(ATT_HD, kv_type) + 256.0) / 1073741824.0)
            : 0.0;
        double commit_avail_gib = -1.0, commit_total_gib = -1.0;
        const double commit_usable = ncx_host_commit_usable_gib(vision_loaded_cpu, &commit_avail_gib, &commit_total_gib);
        const double pre_commit_req = ram_gib;
        bool commit_clamped = false;
#if defined(_WIN32)
        constexpr bool kIsWin = true;
#else
        constexpr bool kIsWin = false;
#endif
#if defined(STRATA_USE_HIP)
        constexpr bool kIsHip = true;
#else
        constexpr bool kIsHip = false;
#endif
        const bool uma_ram_tier_env = std::getenv("NCX_UMA_RAM_TIER") != nullptr;
        double ram_budget_gib = ncx::compute_pinned_budget_gib(
            ram_gib, avail_gib, keep_gib, total_phys_gib, kv_headroom_gib,
            kIsWin, kIsHip, arch.integrated, uma_ram_tier_env, vision_loaded_cpu,
            commit_usable, &commit_clamped);
        if (commit_clamped) {
            std::fprintf(stderr, "[ncx] Windows commit headroom: capping pinned RAM %.2f -> %.2f GiB (avail commit %.2f / %.2f GiB)\n",
                         pre_commit_req > 0.0 ? pre_commit_req : std::max(0.0, avail_gib - keep_gib),
                         ram_budget_gib, commit_avail_gib, commit_total_gib);
        }
#if defined(STRATA_USE_HIP) && defined(__linux__)
        // Linux AMDGPU/TTM limits total pinned GTT/userptr pages via /sys/module/ttm/parameters/pages_limit (4 KiB pages).
        // Enforce 85% ceiling (reserving full streamed-KV host headroom when kv_stream_on) for both auto and explicit
        // --ram-gib so pinned experts + lazy host KV never oversubscribe TTM (#12264, #11606); overflow stays in pageable RAM.
        const char* no_ttm_env = std::getenv("NCX_NO_TTM_CAP");
        const bool no_ttm_cap = no_ttm_env != nullptr && no_ttm_env[0] != '\0' &&
            std::strcmp(no_ttm_env, "0") != 0 &&
            std::strcmp(no_ttm_env, "false") != 0 &&
            std::strcmp(no_ttm_env, "FALSE") != 0 &&
            std::strcmp(no_ttm_env, "False") != 0;
        if (ram_budget_gib > 0.0 && !no_ttm_cap) {
            std::ifstream tf("/sys/module/ttm/parameters/pages_limit");
            uint64_t pages = 0;
            if (tf >> pages && pages > 0 && pages < (1ull << 48)) {
                const double kv_headroom_gib = kv_stream_on
                    ? (8.0 * (double)max_ctx * (2.0 * (double)nc_kv_row_bytes(ATT_HD, kv_type) + 256.0) / 1073741824.0)
                    : 0.0;
                const double ttm_cap_gib = std::max(0.0, 0.85 * (double)pages * 4096.0 / 1073741824.0 - kv_headroom_gib);
                if (ram_budget_gib > ttm_cap_gib) {
                    std::fprintf(stderr, "[ncx] Linux HIP TTM pages_limit: capping pinned RAM %.2f -> %.2f GiB (kv headroom %.2f GiB; overflow -> pageable RAM)\n",
                                 ram_budget_gib, ttm_cap_gib, kv_headroom_gib);
                    ram_budget_gib = ttm_cap_gib;
                }
            }
        }
#endif
        uint64_t budget = (uint64_t)(ram_budget_gib * 1073741824.0);
        if (budget > 0) {
#if defined(STRATA_USE_HIP)
            const int pin_chunk_mb = std::getenv("NCX_PIN_CHUNK_MB") ? std::atoi(std::getenv("NCX_PIN_CHUNK_MB")) : (acfg.direct_pin ? 0 : 256);
            if (pin_chunk_mb > 0 && !acfg.direct_pin) {
                // Pipelined 256 MiB pinned-arena alloc + file-offset-sorted O_DIRECT read:
                // avoids monolithic ~20 GiB page-compaction spikes and overlaps hipHostMalloc with NVMe I/O.
                std::vector<int> pinned;
                pinned.reserve(total_experts);
                uint64_t sel_bytes = 0;
                for (int g : ram_order) {
                    const uint32_t b = pack.experts[(size_t)g].bytes;
                    if (sel_bytes + b > budget) break;
                    pinned.push_back(g);
                    sel_bytes += b;
                }
                std::sort(pinned.begin(), pinned.end(), [&](int a, int b) {
                    return pack.experts[(size_t)a].off < pack.experts[(size_t)b].off;
                });
                struct PinChunk {
                    std::vector<int> ids;
                    std::vector<int64_t> offs;
                    uint64_t bytes = 0;
                    uint8_t* ptr = nullptr;
                    uint8_t* dptr = nullptr;
                    bool alloc_ok = false;
                };
                const uint64_t chunk_cap = (uint64_t)pin_chunk_mb << 20;
                std::vector<PinChunk> chunks;
                for (int g : pinned) {
                    const uint32_t b = pack.experts[(size_t)g].bytes;
                    if (chunks.empty() || chunks.back().bytes + b > chunk_cap) chunks.emplace_back();
                    auto& ch = chunks.back();
                    ch.ids.push_back(g);
                    ch.offs.push_back((int64_t)ch.bytes);
                    ch.bytes += b;
                }
                const size_t nch = chunks.size();
                std::mutex qmu;
                std::condition_variable qcv;
                size_t alloc_done = 0;
                size_t read_done = 0;
                bool alloc_stop = false;
                std::thread alloc_th([&]() {
                    for (size_t ci = 0; ci < nch; ++ci) {
                        {
                            std::unique_lock<std::mutex> lk(qmu);
                            qcv.wait(lk, [&]() { return alloc_stop || (ci - read_done) < 3; });
                            if (alloc_stop) break;
                        }
                        uint8_t* p = nullptr;
                        uint8_t* dp = nullptr;
                        cudaError_t rc = cudaHostAlloc((void**)&p, (size_t)chunks[ci].bytes, cudaHostAllocMapped);
                        if (rc == cudaSuccess && p != nullptr) {
                            void* dtmp = nullptr;
                            if (cudaHostGetDevicePointer(&dtmp, p, 0) == cudaSuccess && dtmp != nullptr) {
                                dp = reinterpret_cast<uint8_t*>(dtmp);
                            } else {
                                (void)cudaGetLastError();
                            }
                        } else {
                            (void)cudaGetLastError();
                            p = nullptr;
                            rc = cudaMallocHost(&p, (size_t)chunks[ci].bytes);
                        }
                        if (rc != cudaSuccess || !p) {
                            if (p) { (void)cudaFreeHost(p); p = nullptr; }
                            (void)cudaGetLastError();
                            std::lock_guard<std::mutex> lk(qmu);
                            chunks[ci].alloc_ok = false;
                            alloc_done = ci + 1;
                            alloc_stop = true;
                            qcv.notify_all();
                            break;
                        }
                        {
                            std::lock_guard<std::mutex> lk(qmu);
                            chunks[ci].ptr = p;
                            chunks[ci].dptr = dp;
                            chunks[ci].alloc_ok = true;
                            alloc_done = ci + 1;
                        }
                        qcv.notify_all();
                    }
                    std::lock_guard<std::mutex> lk(qmu);
                    alloc_done = nch;
                    qcv.notify_all();
                });
                std::vector<int64_t> local_off(total_experts, -1);
                tier.pin_ptr.assign(total_experts, nullptr);
                tier.pin_dev.assign(total_experts, nullptr);
                tier.pin_slices.reserve(nch);
                uint64_t total_ok_bytes = 0;
                bool all_read_ok = true;
                for (size_t ci = 0; ci < nch; ++ci) {
                    {
                        std::unique_lock<std::mutex> lk(qmu);
                        qcv.wait(lk, [&]() { return alloc_done > ci; });
                    }
                    if (!chunks[ci].alloc_ok || !chunks[ci].ptr) break;
                    auto& ch = chunks[ci];
                    for (size_t j = 0; j < ch.ids.size(); ++j) local_off[(size_t)ch.ids[j]] = ch.offs[j];
                    const bool rok = pack.pread_experts_batch(ch.ids, ch.ptr, local_off);
                    for (int g : ch.ids) local_off[(size_t)g] = -1;
                    if (!rok) {
                        all_read_ok = false;
                        (void)cudaFreeHost(ch.ptr);
                        ch.ptr = nullptr;
                        std::lock_guard<std::mutex> lk(qmu);
                        alloc_stop = true;
                        qcv.notify_all();
                        break;
                    }
                    tier.pin_slices.push_back(Tier::PinSlice{ch.ptr, ch.dptr, ch.bytes});
                    for (size_t j = 0; j < ch.ids.size(); ++j) {
                        const int g = ch.ids[j];
                        tier.pin_ptr[(size_t)g] = ch.ptr + ch.offs[j];
                        tier.pin_dev[(size_t)g] = ch.dptr ? (ch.dptr + ch.offs[j]) : nullptr;
                    }
                    total_ok_bytes += ch.bytes;
                    {
                        std::lock_guard<std::mutex> lk(qmu);
                        read_done = ci + 1;
                    }
                    qcv.notify_all();
                }
                {
                    std::lock_guard<std::mutex> lk(qmu);
                    alloc_stop = true;
                }
                qcv.notify_all();
                alloc_th.join();
                tier.pin_bytes = total_ok_bytes;
                const double t_done = now_s();
                std::fprintf(stderr, "[ncx] pinned RAM tier: %.2f GiB pipelined (%zu x %d MiB arenas) in %.1fs (%.2f GB/s)%s\n",
                             total_ok_bytes / 1073741824.0, tier.pin_slices.size(), pin_chunk_mb, t_done - t0,
                             (t_done > t0) ? (double)total_ok_bytes / ((t_done - t0) * 1e9) : 0.0,
                             all_read_ok ? "" : " [partial]");
            } else
#endif
            {
            // Sliced pinned allocation (#12078): pack experts into slices (default 512 MiB, NCX_PIN_SLICE_MIB) so Windows WDDM's
            // single-allocation cudaHostAlloc ceiling doesn't cap the pinned tier when ample host RAM is available.
            uint64_t slice_bytes = 512ull << 20;
            if (const char* sv = std::getenv("NCX_PIN_SLICE_MIB")) {
                const int mib = std::atoi(sv);
                if (mib > 0) slice_bytes = (uint64_t)mib << 20;
            }
            struct PinJob {
                int g = -1;
                uint8_t* h = nullptr;
                uint8_t* d = nullptr;
            };
            auto try_alloc_slice = [](uint64_t bytes, uint8_t*& out_h, uint8_t*& out_d, cudaError_t& out_rc) -> bool {
                out_h = nullptr;
                out_d = nullptr;
                out_rc = cudaHostAlloc((void**)&out_h, (size_t)bytes, cudaHostAllocMapped);
                if (out_rc == cudaSuccess && out_h != nullptr) {
                    void* dptr = nullptr;
                    if (cudaHostGetDevicePointer(&dptr, out_h, 0) == cudaSuccess && dptr != nullptr) {
                        out_d = reinterpret_cast<uint8_t*>(dptr);
                    } else {
                        (void)cudaGetLastError();
                    }
                    return true;
                }
                (void)cudaGetLastError();
                out_h = nullptr;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
                // #12479: on Windows CUDA 13.3+ WDDM, retrying cudaMallocHost after an OOM/208 failure on cudaHostAlloc
                // poisons the CUDA context with CUDA_ERROR_ALREADY_MAPPED (208). Stop immediately and keep prior slices.
                if (ncx::is_wddm_pin_stop_error((int)out_rc)) return false;
#endif
                out_rc = cudaMallocHost(&out_h, (size_t)bytes);
                if (out_rc == cudaSuccess && out_h != nullptr) return true;
                if (out_h) { (void)cudaFreeHost(out_h); out_h = nullptr; }
                (void)cudaGetLastError();
                return false;
            };

            std::vector<Tier::PinSlice> slices;
            std::vector<PinJob> jobs;
            uint64_t total_pinned = 0;
            size_t mapped_slices = 0;
            size_t ri = 0;
            while (ri < ram_order.size() && total_pinned < budget) {
                while (ri < ram_order.size() && pack.experts[(size_t)ram_order[ri]].bytes == 0) ++ri;
                if (ri >= ram_order.size()) break;
                const uint64_t first_eb_al = ((uint64_t)pack.experts[(size_t)ram_order[ri]].bytes + 15ull) & ~15ull;
                if (total_pinned + first_eb_al > budget) break;

                uint64_t sbytes = 0;
                std::vector<std::pair<int, uint64_t>> batch;
                const uint64_t max_slice = std::min<uint64_t>(std::max<uint64_t>(slice_bytes, first_eb_al), budget - total_pinned);
                while (ri < ram_order.size()) {
                    const int g = ram_order[ri];
                    const uint64_t eb = pack.experts[(size_t)g].bytes;
                    if (eb == 0) { ++ri; continue; }
                    const uint64_t eb_al = (eb + 15ull) & ~15ull;
                    if (total_pinned + sbytes + eb_al > budget) break;
                    if (!batch.empty() && sbytes + eb_al > max_slice) break;
                    batch.emplace_back(g, sbytes);
                    sbytes += eb_al;
                    ++ri;
                }
                if (batch.empty() || sbytes == 0) break;

                uint8_t* sh = nullptr;
                uint8_t* sd = nullptr;
                cudaError_t alloc_rc = cudaSuccess;
                bool ok = try_alloc_slice(sbytes, sh, sd, alloc_rc);
                bool hit_ceiling = false;
                if (!ok) {
                    std::fprintf(stderr, "[ncx] pinned RAM tier: slice %zu (%.0f MiB) failed after %.2f GiB (%s)\n",
                                 slices.size(), sbytes / 1048576.0, total_pinned / 1073741824.0, cudaGetErrorString(alloc_rc));
                    bool try_half = true;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
                    // #12479: do not retry a half-slice after WDDM OOM/ALREADY_MAPPED (208); keep prior slices intact.
                    if (ncx::is_wddm_pin_stop_error((int)alloc_rc)) {
                        std::fprintf(stderr, "[ncx] pinned RAM tier: WDDM pin ceiling reached at %.2f GiB (%zu slices kept); remaining experts -> pageable/PACK\n",
                                     total_pinned / 1073741824.0, slices.size());
                        try_half = false;
                    }
#endif
                    // Try one half-size slice to reclaim partial headroom below the OS ceiling, then stop cleanly.
                    if (try_half) {
                    const uint64_t half_cap = sbytes / 2;
                    std::vector<std::pair<int, uint64_t>> half_batch;
                    uint64_t half_bytes = 0;
                    for (const auto& entry : batch) {
                        const uint64_t eb_al = ((uint64_t)pack.experts[(size_t)entry.first].bytes + 15ull) & ~15ull;
                        if (half_bytes + eb_al > half_cap) break;
                        half_batch.emplace_back(entry.first, half_bytes);
                        half_bytes += eb_al;
                    }
                    if (!half_batch.empty() && half_bytes > 0 && half_bytes < sbytes) {
                        ok = try_alloc_slice(half_bytes, sh, sd, alloc_rc);
                        if (ok) {
                            batch.swap(half_batch);
                            sbytes = half_bytes;
                        } else {
                            std::fprintf(stderr, "[ncx] pinned RAM tier: half-size slice (%.0f MiB) also failed (%s); stopping cleanly\n",
                                         half_bytes / 1048576.0, cudaGetErrorString(alloc_rc));
                        }
                    }
                    }
                    hit_ceiling = true;
                }
                if (!ok) break;

                slices.push_back(Tier::PinSlice{sh, sd, sbytes});
                if (sd != nullptr) ++mapped_slices;
                for (const auto& entry : batch) {
                    jobs.push_back(PinJob{entry.first, sh + entry.second, sd ? (sd + entry.second) : nullptr});
                }
                total_pinned += sbytes;
                if (hit_ceiling) break;
            }

            if (slices.empty()) {
                std::fprintf(stderr, "[ncx] pinned RAM tier: unavailable; experts remain on pageable/PACK\n");
            } else {
                // P27: sort disk reads by ascending file offset so NVMe/SSD read-ahead streams sequentially
                std::sort(jobs.begin(), jobs.end(), [&](const PinJob& a, const PinJob& b) {
                    return pack.experts[(size_t)a.g].off < pack.experts[(size_t)b.g].off;
                });
                std::atomic<bool> read_ok{true};
                std::atomic<size_t> next_idx{0};
                const int nth = (int)std::min<size_t>(16, jobs.size());
                std::vector<std::thread> th;
                th.reserve((size_t)nth);
                for (int t = 0; t < nth; ++t)
                    th.emplace_back([&]() {
                        while (read_ok.load(std::memory_order_relaxed)) {
                            const size_t i0 = next_idx.fetch_add(8, std::memory_order_relaxed);
                            if (i0 >= jobs.size()) break;
                            const size_t i1 = std::min(i0 + 8, jobs.size());
                            for (size_t i = i0; i < i1; ++i) {
                                const PinJob& j = jobs[i];
                                const ncx::Expert& x = pack.experts[(size_t)j.g];
                                if (!pack.pread_expert(x, j.h)) {
                                    read_ok.store(false, std::memory_order_relaxed);
                                    return;
                                }
                            }
                        }
                    });
                for (auto& x : th) x.join();
                if (!read_ok.load()) {
                    for (auto& s : slices) {
                        if (s.h) (void)cudaFreeHost(s.h);
                    }
                    std::fprintf(stderr, "[ncx] pinned RAM tier: pack read failed; its experts remain on PACK/pageable\n");
                } else {
                    tier.pin_slices.swap(slices);
                    tier.pin_ptr.assign(total_experts, nullptr);
                    tier.pin_dev.assign(total_experts, nullptr);
                    for (const PinJob& j : jobs) {
                        tier.pin_ptr[(size_t)j.g] = j.h;
                        tier.pin_dev[(size_t)j.g] = j.d;
                    }
                    tier.pin_bytes = total_pinned;
                    std::fprintf(stderr, "[ncx] pinned RAM tier: %.2f GiB in %zu slice(s) (%.0f MiB target, %zu mapped)\n",
                                 tier.pin_bytes / 1073741824.0, tier.pin_slices.size(),
                                 slice_bytes / 1048576.0, mapped_slices);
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
                ncx_trim_working_set(&pack);
                const double avail_now_gib = ncx_host_avail_bytes() / 1073741824.0;
                const double pg_keep = std::getenv("NCX_RAM_KEEP_GIB") ? keep_gib : std::max(keep_gib, vision_loaded_cpu ? 6.0 : 4.0);
                double pg_commit_avail = -1.0, pg_commit_total = -1.0;
                const double pg_commit_usable = ncx_host_commit_usable_gib(vision_loaded_cpu, &pg_commit_avail, &pg_commit_total);
                const char* tot_env = std::getenv("NCX_RAM_TOTAL_GIB");
                const double ram_total_env_gib = tot_env ? std::atof(tot_env) : -1.0;
                bool pg_commit_clamped = false;
                pageable_gib = ncx::compute_pageable_budget_gib(
                    ram_gib, tier.pin_bytes / 1073741824.0, avail_now_gib, pg_keep,
                    pg_commit_usable, ram_total_env_gib, &pg_commit_clamped);
                if (pg_commit_clamped) {
                    std::fprintf(stderr, "[ncx] Windows commit headroom: capping pageable RAM to %.2f GiB (avail commit %.2f / %.2f GiB)\n",
                                 pageable_gib, pg_commit_avail, pg_commit_total);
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
                        if (tier.is_pinned(g)) continue;  // no duplicate pinned/pageable homes
                        const uint32_t bytes = pack.experts[(size_t)g].bytes;
                        if (off + bytes > budget) break;
                        offsets[(size_t)g] = (int64_t)off;
                        off += bytes;
                        pageable.push_back(g);
                    }
                    if (off > 0) {
                        std::unique_ptr<uint8_t[]> data(new uint8_t[(size_t)off]);  // uninitialized: pread_expert overwrites every slab without zero-faulting 2+ GiB
                        // P27: sort disk reads by ascending file offset for sequential NVMe/SSD streaming
                        std::sort(pageable.begin(), pageable.end(), [&](int a, int b) {
                            return pack.experts[(size_t)a].off < pack.experts[(size_t)b].off;
                        });
                        std::atomic<bool> read_ok{true};
                        std::atomic<size_t> next_idx{0};
                        const int nth = (int)std::min<size_t>(16, pageable.size());
                        std::vector<std::thread> th;
                        th.reserve((size_t)nth);
                        for (int t = 0; t < nth; ++t)
                            th.emplace_back([&]() {
                                while (read_ok.load(std::memory_order_relaxed)) {
                                    const size_t i0 = next_idx.fetch_add(8, std::memory_order_relaxed);
                                    if (i0 >= pageable.size()) break;
                                    const size_t i1 = std::min(i0 + 8, pageable.size());
                                    for (size_t i = i0; i < i1; ++i) {
                                        const int g = pageable[i];
                                        const ncx::Expert& x = pack.experts[(size_t)g];
                                        if (!pack.pread_expert(x, data.get() + offsets[(size_t)g])) {
                                            read_ok.store(false, std::memory_order_relaxed);
                                            return;
                                        }
                                    }
                                }
                            });
                        for (auto& t : th) t.join();
                        if (!read_ok.load()) {
                            std::fprintf(stderr, "[ncx] pageable RAM tier: pack read failed; all of its experts remain on PACK\n");
                        } else {
                            tier.pageable_off.swap(offsets);
                            tier.h_pageable = std::move(data);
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
                if (tier.is_pinned(order[i]) && pack.experts[(size_t)order[i]].bytes > 0) pick.push_back(order[i]);
            if ((int)pick.size() >= NJ) {
                std::vector<float> zt((size_t)NJ * LAT), yt((size_t)NJ * LAT);
                for (size_t i = 0; i < zt.size(); ++i) zt[i] = 0.01f * (float)((int)(i % 37) - 18);
                std::vector<double> ts3, ts1;
                double bytes = 0;
                // Issue #11546: 12 warmup reps + 20 timed reps using 25th-percentile (robust to Windows scheduler spikes).
                for (int rep = 0; rep < 32; ++rep) {
                    std::vector<ncx::NcxCpuExpertJob> js;
                    bytes = 0;
                    for (int k = 0; k < NJ; ++k) {
                        const int g = pick[(size_t)((rep * NJ + k) % (int)pick.size())];
                        ncx::NcxCpuExpertJob j;
                        j.slab = tier.pin_host_ptr(g);
                        j.w2off = h_tab_meta[(size_t)g].w2off;
                        j.c1 = h_tab_meta[(size_t)g].c1;
                        j.c2 = h_tab_meta[(size_t)g].c2;
                        j.flags = h_tab_meta[(size_t)g].flags | ncx::NCX_CPUX_FLAG_IMMUTABLE_W1;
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
                    if (rep >= 12) { ts3.push_back(dt3); ts1.push_back(dt1); }
                }
                std::sort(ts3.begin(), ts3.end());
                std::sort(ts1.begin(), ts1.end());
                const double t_cpu3 = ts3[ts3.size() / 4];
                const double t_cpu1 = ts1[ts1.size() / 4];
                double t_copy3 = bytes / (link_gbs * 1e9);
                bool copy_timed = false;
#if defined(STRATA_USE_HIP)
                // The copied experts also have to run on the GPU, and small copies do not reach link_gbs: time the real path (#11644).
                if (const double t = time_miss_copy_path(pick[0] / NEXP, NJ); t > 0) {
                    t_copy3 = t;
                    copy_timed = true;
                }
#endif
                const bool fast_cpu = t_cpu3 <= cpu_calib_ratio * t_copy3;
                cpu_max_pageable = 4;
                cpu_max_pinned = fast_cpu ? 4 : 0;
                promo_budget = 2;
                std::fprintf(stderr, "[ncx] CPU expert timing: 1 job %.0f us, %d jobs %.0f us vs %d slab copies %.0f us (%s, %.1f MiB, link %.1f GB/s): split cpu_max_pinned=%d cpu_max_pageable=%d\n",
                             1e6 * t_cpu1, NJ, 1e6 * t_cpu3, NJ, 1e6 * t_copy3, copy_timed ? "timed with their GPU compute" : "estimated", bytes / 1048576.0, link_gbs, cpu_max_pinned, cpu_max_pageable);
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
            // #12645: Calibrate amortized batch CPU throughput (whole-unit mode) so short prefills (T = 9..cpu_short_max_t)
            // self-balance missing RAM-backed experts across CPU cores and PCIe+GPU in parallel with zero env vars.
            if (!arch.integrated && link_gbs > 0.0 && cpu_short_max_t > 8 && h_lat_len() >= (size_t)9 * LAT) {
                const int nb_target = std::min(24, std::max(8, cpool->threads() * 2));
                std::vector<int> spick;
                spick.reserve((size_t)nb_target);
                for (int g : ram_order) {
                    if ((int)spick.size() >= nb_target) break;
                    const TierHome hm = source_home(g);
                    if ((hm == HOME_PINNED || hm == HOME_PAGEABLE) && pack.experts[(size_t)g].bytes > 0) spick.push_back(g);
                }
                const int nb = (int)spick.size();
                if (nb >= 4) {
                    std::vector<float> zs((size_t)nb * LAT), ys((size_t)nb * LAT);
                    for (size_t i = 0; i < zs.size(); ++i) zs[i] = 0.01f * (float)((int)(i % 37) - 18);
                    std::vector<ncx::NcxCpuExpertJob> js;
                    js.reserve((size_t)nb);
                    double sum_b = 0.0;
                    for (int k = 0; k < nb; ++k) {
                        const int g = spick[(size_t)k];
                        const TierHome hm = source_home(g);
                        ncx::NcxCpuExpertJob j;
                        j.slab = (hm == HOME_PINNED) ? tier.pin_host_ptr(g) : (tier.h_pageable.get() + tier.pageable_off[(size_t)g]);
                        j.w2off = h_tab_meta[(size_t)g].w2off;
                        j.c1 = h_tab_meta[(size_t)g].c1;
                        j.c2 = h_tab_meta[(size_t)g].c2;
                        j.flags = h_tab_meta[(size_t)g].flags;
                        j.z = zs.data() + (size_t)k * LAT;
                        j.zh = nullptr;
                        j.y = ys.data() + (size_t)k * LAT;
                        js.push_back(j);
                        sum_b += (double)pack.experts[(size_t)g].bytes;
                    }
                    cpool->run(js.data(), nb);  // 2 warmup reps
                    cpool->run(js.data(), nb);
                    double dts[5] = {};
                    for (int r = 0; r < 5; ++r) {
                        const double t0s = now_s();
                        cpool->run(js.data(), nb);
                        dts[r] = now_s() - t0s;
                    }
                    std::sort(dts, dts + 5);
                    cpu_short_job_s = std::max(1e-6, dts[1] / (double)nb);  // 25th-percentile (robust to OS scheduler spikes)
                    cpu_short_ref_bytes = sum_b / (double)nb;
                    std::fprintf(stderr, "[ncx] short-prefill hybrid CPU+GPU ON (T=9..%d, max_jobs=%zu): %.0f us/expert on %d CPU threads (%s) vs %.0f us/slab PCIe (%.1f GB/s)\n",
                                 cpu_short_max_t, cpu_jobs_cap, 1e6 * cpu_short_job_s, cpool->threads(), cpool->isa(),
                                 1e6 * cpu_short_ref_bytes / (link_gbs * 1e9), link_gbs);
                }
            }
        }
    }
    // seed the hot slots (everything but the scratch region) in descending prior order
    {
        const char* kh = std::getenv("NCX_KEEP_HOMELESS");
        keep_homeless = kh ? (std::atoi(kh) != 0)
                           : ((tier.pin_bytes + tier.pageable_bytes < n4_local) && tier.nhot > 64);
    }
    const int hot_slots = tier.nhot;
    const int n_seed = std::min(hot_slots, (int)order.size());
#if !defined(STRATA_USE_HIP)
    // read the experts of the VRAM pool ahead of their copies, not one at a time
    const bool seed_parallel = pp_readahead && n_seed > 1;
    if (seed_parallel) {
        std::vector<int> seed_slots((size_t)n_seed);
        for (int s = 0; s < n_seed; ++s) seed_slots[(size_t)s] = s;
        pp_read_pool.reset(new PPReadPool(Tier::NSTAGE));
        fetch_prefill_readahead_gs(order.data(), seed_slots.data(), n_seed, st);
        pp_read_pool.reset();  // prefill creates its own, smaller pool
    }
#else
    const bool seed_parallel = false;
#endif
    for (int s = 0; s < n_seed; ++s) {
        if (!seed_parallel) fetch_expert(order[(size_t)s], s);
        tier.res[(size_t)order[(size_t)s]] = s;
        tier.slot_g[(size_t)s] = order[(size_t)s];
        // P13: rank-ordered seed age so coldest seeded slots are evicted first instead of tying with slot 0 (hottest).
        tier.last[(size_t)s] = (uint64_t)(n_seed - s);
#if defined(STRATA_USE_HIP)
        // Windows WDDM / RDNA2 (#10343, #12671): flush the seeding queue periodically so thousands of queued
        // H2D copies never trip WDDM TDR / ULF (tighter 32-slab cadence on Windows RDNA2).
#if defined(_WIN32)
        // #12671 / #12882: tighter 32-slab flush cadence across all Windows HIP discrete GPUs (RDNA2/RDNA3/RDNA4).
        const int seed_flush_mask = arch.integrated ? 63 : 31;
#else
        const int seed_flush_mask = 63;
#endif
        if ((s & seed_flush_mask) == seed_flush_mask) CK(cudaStreamSynchronize(st));
#endif
    }
    if (tier.clock <= (uint64_t)n_seed + 1) tier.clock = (uint64_t)n_seed + 2;
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    CK(cudaStreamSynchronize(st));
#if defined(STRATA_USE_HIP)
    if (pool_col_layers_ok > 0) {
        const int n_moe = (int)pack.moe_ids.size();
        uint8_t* hb = nullptr;
        uint8_t* d_tmp = nullptr;
        CK(cudaMallocHost(&hb, (size_t)max_slab));
        CK(cudaMalloc(&d_tmp, (size_t)max_slab));
        std::vector<const uint8_t*> h_col_ptrs(total_experts, nullptr);
        for (int ms = 0; ms < n_moe; ++ms) {
            if (!hip_colw2_layer_on[(size_t)ms]) continue;
            const size_t eb = pool_col_exp_bytes[(size_t)ms];
            for (int ex = 0; ex < NEXP; ++ex) {
                const int g = ms * NEXP + ex;
                const auto& x = pack.experts[(size_t)g];
                const uint8_t* w2_dev = nullptr;
                if (tier.res[(size_t)g] >= 0) {
                    w2_dev = tier.d_pool + tier.slot_off[(size_t)tier.res[(size_t)g]] + x.w2off;
                } else {
                    if (const uint8_t* hp = tier.pin_host_ptr(g)) {
                        CK(cudaMemcpyAsync(d_tmp, hp + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, st));
                    } else if (!tier.pageable_off.empty() && tier.pageable_off[(size_t)g] >= 0) {
                        std::memcpy(hb, tier.h_pageable.get() + tier.pageable_off[(size_t)g] + x.w2off, x.w2_raw_bytes);
                        CK(cudaMemcpyAsync(d_tmp, hb, x.w2_raw_bytes, cudaMemcpyHostToDevice, st));
                    } else {
                        if (!pack.pread_expert(x, hb)) { std::fprintf(stderr, "colw2 pool expert read failed\n"); std::exit(8); }
                        CK(cudaMemcpyAsync(d_tmp, hb + x.w2off, x.w2_raw_bytes, cudaMemcpyHostToDevice, st));
                    }
                    w2_dev = d_tmp;
                }
                uint8_t* dst_col = d_hip_colw2_layers[(size_t)ms] + (size_t)ex * eb;
                ncx::launch_repack_iq_to_colw2_hip(x.c2, w2_dev, dst_col, st);
                if (w2_dev == d_tmp || (ex & 31) == 31) CK(cudaStreamSynchronize(st));
                h_col_ptrs[(size_t)g] = dst_col;
            }
        }
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(d_tmp));
        CK(cudaFreeHost(hb));
        d_hip_colw2_ptrs = dalloc<const uint8_t*>(total_experts);
        CK(cudaMemcpy(d_hip_colw2_ptrs, h_col_ptrs.data(), total_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        hip_colw2_on = true;
        planned_bytes += hip_colw2_bytes;
        std::fprintf(stderr, "[ncx] hip-colw2 (pool opt-in): %d/%d MoE layers (split per-layer, +%.2f GiB VRAM) enabled\n",
                     pool_col_layers_ok, n_moe, hip_colw2_bytes / 1073741824.0);
    }
#endif
    tier.ssd_reads = 0;
    tier.fetch_bytes = 0;
    const size_t n_moe_layers = total_experts / NEXP;
    tab_dirty.assign(n_moe_layers, 0);
    ev_promo.resize(n_moe_layers, nullptr);
    promo_pending.assign(n_moe_layers, 0);
    for (size_t sl = 0; sl < n_moe_layers; ++sl) CK(cudaEventCreateWithFlags(&ev_promo[sl], cudaEventDisableTiming));
    slot_promo_gen.assign((size_t)tier.nslots, 0);
#if !defined(STRATA_USE_HIP)
    static const int peer_early_env = std::getenv("NCX_PEER_EARLY") ? std::atoi(std::getenv("NCX_PEER_EARLY")) : -1;
    const bool peer_early_alloc = (peer_early_env >= 0) ? (peer_early_env != 0) : (arch.sm == 75);
#else
    const bool peer_early_alloc = false;
#endif
    if (early_on && (!peer || (peer_early_alloc && !tier.full))) {
        d_tab_all = dalloc<ncx::ExpDesc>(total_experts);
        h_tab_all.assign(total_experts, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
        for (size_t sl = 0; sl < n_moe_layers; ++sl) tab_build_layer((int)sl);
        CK(cudaMemcpy(d_tab_all, h_tab_all.data(), total_experts * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
    }
    // Zero-sync Tier-1 direct-mapped pinned RAM: when 100% of experts fit in VRAM hot slots + device-mapped pinned RAM,
    // populate a static d_exp table so decode/verify (T<=8) runs with ZERO host ev_ids syncs and unlocks hipGraph capture!
    tier.direct_pin = false;
    if (acfg.direct_pin && !peer && cpu_threads <= 0 && !tier.pin_slices.empty() && !tier.pin_dev.empty()) {
        size_t n_vram = 0, n_pin = 0, n_miss = 0;
        std::vector<ncx::ExpDesc> dp_tab = tab;
        for (size_t g = 0; g < total_experts; ++g) {
            const int r = tier.res[g];
            if (r >= 0 && r < tier.nhot) {
                dp_tab[g].base = tier.d_pool + tier.slot_off[(size_t)r];
                ++n_vram;
            } else if (tier.pin_dev[g] != nullptr) {
                dp_tab[g].base = tier.pin_dev[g];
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
    if (peer) {
        std::fprintf(stderr, "[ncx] experts: PEER-POOL (%s), GPU%d %.2f GiB (%d experts) + GPU0 POOL %.2f GiB (%d hot + %d scratch%s) + pinned RAM %.2f GiB + pageable RAM %.2f GiB\n",
                     peer->p2p() ? "P2P" : "host-staged", peer_dev, peer->shard_bytes(1) / 1073741824.0, peer_expert_count,
                     pool_bytes / 1073741824.0, tier.nhot, tier.nscratch, pool_elastic ? ", elastic VMM" : "", tier.pin_bytes / 1073741824.0, tier.pageable_bytes / 1073741824.0);
        return;
    }
#if !defined(STRATA_USE_HIP)
    // Task 15 (P16): Blackwell sm_120a OverlappedMoe async PCIe H2D overlap for POOL + mapped pinned-RAM builds.
    // Requires 100% of non-resident experts to live in mapped pinned RAM and uniform per-layer IQ2/IQ3 formats.
    {
        const char* ov_env = std::getenv("NCX_SM120_OVERLAP");
        const bool ov_req = ov_env ? (std::atoi(ov_env) != 0) : false;  // gated until A/B live proof on bwsmall
        if (ov_req && sm120_ready && pack.is_gguf && !tier.direct_pin && tier.pin_slices.size() == 1 &&
            tier.pin_slices[0].h != nullptr && tier.pin_slices[0].d != nullptr) {
            const int n_moe = (int)pack.moe_ids.size();
            std::vector<int> lc1((size_t)n_moe, -1), lc2((size_t)n_moe, -1);
            std::vector<uint32_t> lw2((size_t)n_moe, 0);
            std::vector<const float*> lbias((size_t)n_moe, nullptr);
            for (const auto& ly : L) {
                if (ly.ffn == 2 && ly.moe_slot >= 0 && ly.moe_slot < n_moe) lbias[(size_t)ly.moe_slot] = ly.router_bias;
            }
            int n_ov_layers = 0;
            for (int ms = 0; ms < n_moe; ++ms) {
                const auto& x0 = pack.experts[(size_t)ms * NEXP];
                if (!ncx::sm120::supports_iq_code(x0.c1) || !ncx::sm120::supports_iq_code(x0.c2)) continue;
                bool uniform = true;
                for (int e = 1; e < NEXP; ++e) {
                    const auto& xe = pack.experts[(size_t)ms * NEXP + (size_t)e];
                    if (xe.c1 != x0.c1 || xe.c2 != x0.c2 || xe.w2off != x0.w2off) { uniform = false; break; }
                }
                if (!uniform) continue;
                lc1[(size_t)ms] = x0.c1;
                lc2[(size_t)ms] = x0.c2;
                lw2[(size_t)ms] = x0.w2off;
                ++n_ov_layers;
            }
            size_t n_unpinned_miss = 0, n_vram = 0, n_ov_tot = 0;
            std::vector<const uint8_t*> res_ptrs(total_experts, nullptr);
            std::vector<const uint8_t*> host_ptrs(total_experts, nullptr);
            for (size_t g = 0; g < total_experts && n_ov_layers > 0; ++g) {
                const int ms = (int)(g / NEXP);
                if (lc1[(size_t)ms] < 0) continue;
                ++n_ov_tot;
                const int r = tier.res[g];
                if (r >= 0 && r < tier.nhot_active) {
                    res_ptrs[g] = tier.d_pool + tier.slot_off[(size_t)r];
                    ++n_vram;
                }
                if (const uint8_t* hp = tier.pin_host_ptr((int)g)) {
                    host_ptrs[g] = hp;
                } else if (res_ptrs[g] == nullptr) {
                    ++n_unpinned_miss;
                }
            }
            if (n_ov_layers > 0 && n_unpinned_miss == 0) {
                const double miss_frac = 1.0 - (double)n_vram / (double)std::max<size_t>(1, n_ov_tot);
                const double exp_misses = std::max(0.25, miss_frac * (double)TOPK);
                if (ncx::sm120::overlap_init(n_moe, lc1.data(), lc2.data(), lw2.data(),
                                             res_ptrs.data(), host_ptrs.data(), lbias.data(),
                                             tier.pin_slices[0].h, (size_t)tier.pin_slices[0].bytes, exp_misses, st)) {
                    sm120_overlap_on = true;
                    sm120_overlap_dirty = false;
                }
            } else if (ov_env && std::atoi(ov_env) != 0) {
                std::fprintf(stderr, "[ncx-sm120] Task 15 OverlappedMoe skipped (ov_layers=%d/%d, unpinned_misses=%zu)\n",
                             n_ov_layers, n_moe, n_unpinned_miss);
            }
        }
    }
#endif
    std::fprintf(stderr, "[ncx] experts: POOL %d exact-size hot slots + %d scratch x %.2f MiB (%.2f GiB VRAM%s), pinned RAM %.2f GiB, pageable RAM %.2f GiB, seeded %d hot experts in %.1fs\n", tier.nhot, tier.nscratch,
                 tier.slot_bytes / 1048576.0, pool_bytes / 1073741824.0, pool_elastic ? ", elastic VMM" : "", tier.pin_bytes / 1073741824.0, tier.pageable_bytes / 1073741824.0, std::min(hot_slots, (int)order.size()),
                 now_s() - t0);
}

void Engine::shrink_hot_pool_for_kv(size_t want_free, const char* reason, int min_hot) {
    if (!pool_elastic || tier.nhot_active <= 0) return;
    const int floor_nh = min_hot > 0 ? std::min(tier.nhot_active, min_hot) : 0;
    if (min_hot > 0 && tier.nhot_active <= floor_nh) return;
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (nxt) nxt_w->run([this] { nxt->reset(); });
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    const int old_nhot = tier.nhot_active;
    const size_t scratch_end = (size_t)tier.nscratch * tier.slot_bytes;
    // PoolArena trims in whole mapped chunks (up to 64 MiB on HIP / 16 MiB coarse on CUDA): evict past
    // enough chunk boundaries so trim_to() always frees >= want_free instead of 0.000 GiB (#12601),
    // while honoring min_hot soft floor for batching (#11742).
    const size_t max_keep_end = pool_arena.keep_limit_for_free(want_free);
    int nh = tier.nhot_active;
    while (nh > floor_nh) {
        const size_t cur_end = tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1];
        if (cur_end <= max_keep_end) break;
        --nh;
        const int g = tier.slot_g[(size_t)nh];
        if (g >= 0) {
            tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)nh] = -1;
            tier.last[(size_t)nh] = 0;
            tab_dirty[(size_t)(g / NEXP)] = 1;
        }
    }
    const size_t new_end = nh > 0 ? (tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1]) : scratch_end;
    size_t freed = pool_arena.trim_to(new_end);
    if (min_hot <= 0 && freed < want_free) {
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
        freed += pool_arena.trim_to(scratch_end);
    }
    tier.nhot_active = nh;
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    if (nh < old_nhot) {
        if (sm120_overlap_on) sm120_overlap_dirty = true;
        std::fprintf(stderr, "[kv] elastic pool shrink: hot slots %d -> %d (freed %.3f GiB VRAM for %s)\n",
                     old_nhot, nh, freed / 1073741824.0, reason ? reason : "KV growth");
    }
}

static constexpr size_t KV_HEADROOM = 128ull << 20;

void Engine::restore_hot_pool_after_kv(size_t target_bytes) {
    if (!pool_elastic || tier.nhot_active >= tier.nhot) return;
    size_t total_kv_mapped = 0;
    if (kv_elastic) {
        for (int s = 0; s < batch_slots; ++s) total_kv_mapped += slot_kv(s).mapped_bytes();
    }
    const size_t gran = pool_arena.granule();
    const size_t eff_fb = budget_free_vram();
    // Respect --vram-gib / --vram-reserve-mib (budget_free_vram) and subtract live mapped KV for BOTH
    // batch_slots == 1 and > 1 so partial trims never overshoot the reserve (#12868).
    size_t eff_free = eff_fb;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
    if (!arch.integrated) {
        strata::platform::VramSnapshot ws;
        if (wddm_snapshot(&ws) && ws.dxgi_budget > (256ull << 20)) {
            const size_t dxgi_cap = (size_t)ws.dxgi_budget - (256ull << 20);
            const size_t dxgi_rem = (dxgi_cap > (size_t)ws.dxgi_usage) ? (dxgi_cap - (size_t)ws.dxgi_usage) : 0;
            eff_free = std::min(eff_free, dxgi_rem);
        }
    }
#endif
    const size_t headroom = (batch_slots > 1 || vram_cap_gib > 0.0) ? (64ull << 20) : 0ull;
    const size_t target = ncx::compute_elastic_pool_restore_target(
        target_bytes, pool_arena.reserved_bytes(), pool_arena.mapped_bytes(),
        total_kv_mapped, eff_free, headroom, gran);
    const size_t mapped = (target > pool_arena.mapped_bytes()) ? pool_arena.grow_to(target) : pool_arena.mapped_bytes();
    int nh = tier.nhot_active;
    while (nh < tier.nhot && tier.slot_off[(size_t)nh] + tier.slot_cap[(size_t)nh] <= mapped) ++nh;
    if (nh > tier.nhot_active) {
        std::fprintf(stderr, "[kv] elastic pool restore: hot slots %d -> %d (pool mapped %.2f GiB)\n",
                     tier.nhot_active, nh, mapped / 1073741824.0);
        tier.nhot_active = nh;
        vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
        if (sm120_overlap_on) sm120_overlap_dirty = true;
    }
}

void Engine::kv_ensure(int upto) {
#if defined(STRATA_USE_HIP)
    // #12882: add +256 split-KV / indexer tile alignment margin (matching ensure_kv_for) so kernels reading
    // masked tiles past pos + T near a power-of-two boundary (e.g. 8192) never overrun hipMalloc KV buffers.
    const int eff_upto = std::min(max_ctx, upto + 256);
    if (hip_dyn_kv && eff_upto > kv_cap_ctx) {
        int new_cap = kv_cap_ctx > 0 ? kv_cap_ctx : 8192;
        while (new_cap < eff_upto && new_cap < max_ctx) new_cap = std::min(max_ctx, new_cap * 2);
        if (new_cap < eff_upto) new_cap = std::min(max_ctx, eff_upto);
        const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
        const size_t ik_rb = (size_t)IDX_HD * sizeof(bf16);
        const size_t kc_b = ((size_t)new_cap * kv_rb + 255u) & ~size_t{255};
        const size_t ik_b = ((size_t)new_cap * ik_rb + 255u) & ~size_t{255};
        const size_t layer_b = 2u * kc_b + ik_b;
        size_t n_dsa = 0;
        for (const auto& l : L) if (l.mixer == 2) ++n_dsa;
        const size_t total_need = n_dsa * layer_b + 512u;

        CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        if (st3) CK(cudaStreamSynchronize(st3));
        if (stc) CK(cudaStreamSynchronize(stc));
        std::fill(promo_pending.begin(), promo_pending.end(), 0);
        for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
        seg_graphs.clear();

        size_t fb = 0, tb = 0;
        const size_t eff_fb = budget_free_vram(&fb, &tb);

        // Path 1: direct hipMalloc when budget-free VRAM headroom is ample (e.g. tier.full or large cards) and not already pool-borrowed.
        if (!hip_dyn_kv_borrowed && eff_fb >= total_need + (256ull << 20)) {
            std::vector<void*> nkc_v(n_dsa, nullptr), nvc_v(n_dsa, nullptr);
            std::vector<bf16*> nikc_v(n_dsa, nullptr);
            bool ok = true;
            for (size_t di = 0; di < n_dsa; ++di) {
                if (cudaMalloc(&nkc_v[di], kc_b) != cudaSuccess ||
                    cudaMalloc(&nvc_v[di], kc_b) != cudaSuccess ||
                    cudaMalloc(&nikc_v[di], ik_b) != cudaSuccess) {
                    (void)cudaGetLastError();
                    ok = false;
                    break;
                }
            }
            if (ok) {
                size_t di = 0;
                for (auto& l : L) {
                    if (l.mixer != 2) continue;
                    Dsa& d = l.dsa;
                    if (pos > 0 && d.kc && d.vc && d.ikc) {
                        CK(cudaMemcpyAsync(nkc_v[di], d.kc, (size_t)pos * kv_rb, cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(nvc_v[di], d.vc, (size_t)pos * kv_rb, cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(nikc_v[di], d.ikc, (size_t)pos * ik_rb, cudaMemcpyDeviceToDevice, st));
                        CK(cudaStreamSynchronize(st));
                    }
                    if (d.kc && d.kc != d.kc_init) CK(cudaFree(d.kc));
                    if (d.vc && d.vc != d.vc_init) CK(cudaFree(d.vc));
                    if (d.ikc && d.ikc != d.ikc_init) CK(cudaFree(d.ikc));
                    d.kc = nkc_v[di];
                    d.vc = nvc_v[di];
                    d.ikc = nikc_v[di];
                    ++di;
                }
                kv_cap_ctx = new_cap;
                std::fprintf(stderr, "[kv] dynamic HIP KV grown to %d tokens (%.2f MiB hipMalloc)\n",
                             kv_cap_ctx, (double)(n_dsa * layer_b) / 1048576.0);
                return;
            }
            for (size_t di = 0; di < n_dsa; ++di) {
                if (nkc_v[di]) (void)cudaFree(nkc_v[di]);
                if (nvc_v[di]) (void)cudaFree(nvc_v[di]);
                if (nikc_v[di]) (void)cudaFree(nikc_v[di]);
            }
        }

        // Path 2: elastic in-place borrow from expert-pool tail (0 static idle VRAM, 0 VMM churn, 0 extra VRAM peak).
        if (!tier.full && !tier.direct_pin && tier.d_pool && !pp_on && (tier.nhot_active > 0 || hip_dyn_kv_borrowed)) {
            std::vector<uint8_t> h_k, h_v, h_ik;
            if (pos > 0) {
                h_k.resize(n_dsa * (size_t)pos * kv_rb);
                h_v.resize(n_dsa * (size_t)pos * kv_rb);
                h_ik.resize(n_dsa * (size_t)pos * ik_rb);
                size_t di = 0;
                for (const auto& l : L) {
                    if (l.mixer != 2) continue;
                    const Dsa& d = l.dsa;
                    CK(cudaMemcpy(h_k.data() + di * (size_t)pos * kv_rb, d.kc, (size_t)pos * kv_rb, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(h_v.data() + di * (size_t)pos * kv_rb, d.vc, (size_t)pos * kv_rb, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(h_ik.data() + di * (size_t)pos * ik_rb, d.ikc, (size_t)pos * ik_rb, cudaMemcpyDeviceToHost));
                    ++di;
                }
            }
            const int before_nhot = tier.nhot_active;
            if (!hip_dyn_kv_borrowed) {
                for (auto& l : L) {
                    if (l.mixer != 2) continue;
                    Dsa& d = l.dsa;
                    if (d.kc && d.kc != d.kc_init) CK(cudaFree(d.kc));
                    if (d.vc && d.vc != d.vc_init) CK(cudaFree(d.vc));
                    if (d.ikc && d.ikc != d.ikc_init) CK(cudaFree(d.ikc));
                }
                kv_old_nhot = tier.nhot_active;
                kv_pool_end = tier.slot_off[(size_t)kv_old_nhot - 1] + tier.slot_cap[(size_t)kv_old_nhot - 1];
                kv_pool_lo = kv_pool_end;
                kv_ev.clear();
            }
            int nh = tier.nhot_active;
            while (nh > 0) {
                const size_t al = (kv_pool_lo + 255u) & ~size_t{255};
                if (kv_pool_end > al && kv_pool_end - al >= total_need) break;
                --nh;
                const int g = tier.slot_g[(size_t)nh];
                if (g >= 0) {
                    kv_ev.push_back(VisEvict{nh, g, tier.last[(size_t)nh]});
                    tier.res[(size_t)g] = -1;
                    tier.slot_g[(size_t)nh] = -1;
                    tier.last[(size_t)nh] = 0;
                    tab_dirty[(size_t)(g / NEXP)] = 1;
                }
                kv_pool_lo = tier.slot_off[(size_t)nh];
            }
            const size_t aligned_lo = (kv_pool_lo + 255u) & ~size_t{255};
            if (kv_pool_end > aligned_lo && kv_pool_end - aligned_lo >= total_need) {
                tier.nhot_active = nh;
                vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
                if (d_tab_all) {
                    for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
                        if (tab_dirty[sl]) tab_flush((int)sl);
                    CK(cudaStreamSynchronize(st));
                }
                uint8_t* ptr = tier.d_pool + aligned_lo;
                size_t di = 0;
                for (auto& l : L) {
                    if (l.mixer != 2) continue;
                    Dsa& d = l.dsa;
                    d.kc = ptr; ptr += kc_b;
                    d.vc = ptr; ptr += kc_b;
                    d.ikc = reinterpret_cast<bf16*>(ptr); ptr += ik_b;
                    if (pos > 0) {
                        CK(cudaMemcpy(d.kc, h_k.data() + di * (size_t)pos * kv_rb, (size_t)pos * kv_rb, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(d.vc, h_v.data() + di * (size_t)pos * kv_rb, (size_t)pos * kv_rb, cudaMemcpyHostToDevice));
                        CK(cudaMemcpy(d.ikc, h_ik.data() + di * (size_t)pos * ik_rb, (size_t)pos * ik_rb, cudaMemcpyHostToDevice));
                    }
                    ++di;
                }
                hip_dyn_kv_borrowed = true;
                kv_cap_ctx = new_cap;
                std::fprintf(stderr, "[kv] elastic HIP KV grown to %d tokens (%.2f MiB borrowed in-place, hot slots %d -> %d, 0 VMM churn)\n",
                             kv_cap_ctx, (double)(n_dsa * layer_b) / 1048576.0, before_nhot, tier.nhot_active);
                return;
            }
            std::fprintf(stderr, "[kv] FATAL: elastic HIP KV growth to %d tokens (%.2f MiB) exceeded expert pool capacity\n",
                         new_cap, (double)total_need / 1048576.0);
            std::exit(2);
        }

        // Fallback: plain hipMalloc (e.g. tier.full or forced growth).
        // #12882: never pass sub-pointers of tier.d_pool to cudaFree when hip_dyn_kv_borrowed is true!
        const bool was_borrowed = hip_dyn_kv_borrowed;
        for (auto& l : L) {
            if (l.mixer != 2) continue;
            Dsa& d = l.dsa;
            void *nkc = nullptr, *nvc = nullptr;
            bf16* nikc = nullptr;
            CK(cudaMalloc(&nkc, kc_b));
            CK(cudaMalloc(&nvc, kc_b));
            CK(cudaMalloc(&nikc, ik_b));
            if (pos > 0 && d.kc && d.vc && d.ikc) {
                CK(cudaMemcpyAsync(nkc, d.kc, (size_t)pos * kv_rb, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(nvc, d.vc, (size_t)pos * kv_rb, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(nikc, d.ikc, (size_t)pos * ik_rb, cudaMemcpyDeviceToDevice, st));
                CK(cudaStreamSynchronize(st));
            }
            if (!was_borrowed) {
                if (d.kc && d.kc != d.kc_init) CK(cudaFree(d.kc));
                if (d.vc && d.vc != d.vc_init) CK(cudaFree(d.vc));
                if (d.ikc && d.ikc != d.ikc_init) CK(cudaFree(d.ikc));
            }
            d.kc = nkc; d.vc = nvc; d.ikc = nikc;
        }
        if (was_borrowed) {
            // Re-enable borrowed pool tail only on kv_trim; pointers now live in standalone hipMalloc buffers.
            hip_dyn_kv_borrowed = false;
            kv_ev.clear();
            kv_old_nhot = 0;
            kv_pool_end = 0;
            kv_pool_lo = 0;
        }
        kv_cap_ctx = new_cap;
        std::fprintf(stderr, "[kv] dynamic HIP KV grown to %d tokens (%.2f MiB hipMalloc fallback)\n",
                     kv_cap_ctx, (double)(n_dsa * layer_b) / 1048576.0);
        return;
    }
    if (!elastic_kv) return;
    // the attention / indexer kernels read whole split-KV tiles past the last valid position (masked): map a margin of rows (4096-row rounding + 8192), never past the reserved range
    const int upto_m = std::min(max_ctx, ((upto + 4095) / 4096) * 4096 + 8192);
    bool need_flush = false;
    for (size_t i = 0; i < ekv.size(); ++i) {
        if (!ekv[i].ensure(std::min((size_t)upto_m * ekv_bpt[i], ekv[i].reserved_bytes()), &need_flush)) { std::fprintf(stderr, "elastic KV: cannot map memory for %d tokens\n", upto_m); std::exit(2); }
    }
    if (need_flush) {
        if (!ncx::ElasticBuf::flush_tlb()) {
            std::fprintf(stderr, "elastic KV: cannot flush GPU TLB after remap for %d tokens\n", upto_m);
            std::exit(2);
        }
        for (auto& b : ekv) b.mark_flushed();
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

void Engine::kv_trim() {
#if defined(STRATA_USE_HIP)
    if (hip_dyn_kv && (kv_cap_ctx > 8192 || hip_dyn_kv_borrowed)) {
        const double t0 = now_s();
        CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        if (st3) CK(cudaStreamSynchronize(st3));
        if (stc) CK(cudaStreamSynchronize(stc));
        for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
        seg_graphs.clear();
        for (auto& l : L) {
            if (l.mixer != 2) continue;
            Dsa& d = l.dsa;
            if (!hip_dyn_kv_borrowed) {
                if (d.kc && d.kc != d.kc_init) CK(cudaFree(d.kc));
                if (d.vc && d.vc != d.vc_init) CK(cudaFree(d.vc));
                if (d.ikc && d.ikc != d.ikc_init) CK(cudaFree(d.ikc));
            }
            d.kc = d.kc_init;
            d.vc = d.vc_init;
            d.ikc = d.ikc_init;
        }
        kv_cap_ctx = std::min(max_ctx, 8192);
        if (hip_dyn_kv_borrowed) {
            const int before = tier.nhot_active;
            if (kv_old_nhot > tier.nhot_active) tier.nhot_active = std::min(kv_old_nhot, tier.nhot);
            std::vector<int> r_gs, r_slots;
            r_gs.reserve(kv_ev.size());
            r_slots.reserve(kv_ev.size());
            for (const VisEvict& v : kv_ev) {
                if (v.slot >= 0 && v.slot < tier.nhot_active && v.g >= 0) {
                    tier.res[(size_t)v.g] = v.slot;
                    tier.slot_g[(size_t)v.slot] = v.g;
                    tier.last[(size_t)v.slot] = v.last;
                    tab_dirty[(size_t)(v.g / NEXP)] = 1;
                    r_gs.push_back(v.g);
                    r_slots.push_back(v.slot);
                }
            }
            const size_t fb = tier.fetch_bytes;
            if (!r_gs.empty()) {
                fetch_experts_batch(r_gs.data(), r_slots.data(), (int)r_gs.size(), stc);
                CK(cudaEventRecord(ev_copy, stc));
                CK(cudaStreamWaitEvent(st, ev_copy, 0));
                CK(cudaStreamSynchronize(stc));
            }
            tier.fetch_bytes = fb;
            if (d_tab_all) {
                for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
                    if (tab_dirty[sl]) tab_flush((int)sl);
                CK(cudaStreamSynchronize(st));
            }
            vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
            const size_t n_restored = r_gs.size();
            kv_ev.clear();
            kv_old_nhot = 0;
            kv_pool_end = 0;
            kv_pool_lo = 0;
            hip_dyn_kv_borrowed = false;
            std::fprintf(stderr, "[kv] elastic HIP KV reset: hot slots %d -> %d (re-seeded %zu experts in %.1f ms)\n",
                         before, tier.nhot_active, n_restored, (now_s() - t0) * 1000.0);
        }
        return;
    }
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

bool Engine::vision_borrow_vram(size_t want_bytes, void** out_ptr, size_t* out_bytes, bool force) {
    if (out_ptr) *out_ptr = nullptr;
    if (out_bytes) *out_bytes = 0;
    if (arch.integrated || want_bytes == 0) return false;
    if (!force && budget_free_vram() >= want_bytes + (192ull << 20)) return false;
    if (tier.full || !tier.d_pool || tier.nhot_active <= 0) return false;
    if (pp_on) pp_end();
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (nxt) nxt_w->run([this] { nxt->reset(); });
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    vis_ev.clear();
    const int old_nhot = tier.nhot_active;
    const size_t tail_end = tier.slot_off[(size_t)old_nhot - 1] + tier.slot_cap[(size_t)old_nhot - 1];
    const int min_keep = std::min(old_nhot, 2);
    int nh = old_nhot;
    size_t borrow_lo = tail_end;
    while (nh > min_keep) {
        --nh;
        const int g = tier.slot_g[(size_t)nh];
        if (g >= 0) {
            vis_ev.push_back(VisEvict{nh, g, tier.last[(size_t)nh]});
            tier.res[(size_t)g] = -1;
            tier.slot_g[(size_t)nh] = -1;
            tier.last[(size_t)nh] = 0;
            tab_dirty[(size_t)(g / NEXP)] = 1;
        }
        borrow_lo = tier.slot_off[(size_t)nh];
        if (tail_end > borrow_lo && tail_end - borrow_lo >= want_bytes + 256u) break;
    }
    if (tail_end <= borrow_lo || tail_end - borrow_lo < want_bytes + 256u) {
        while (nh > 0 && (tail_end <= borrow_lo || tail_end - borrow_lo < want_bytes + 256u)) {
            --nh;
            const int g = tier.slot_g[(size_t)nh];
            if (g >= 0) {
                vis_ev.push_back(VisEvict{nh, g, tier.last[(size_t)nh]});
                tier.res[(size_t)g] = -1;
                tier.slot_g[(size_t)nh] = -1;
                tier.last[(size_t)nh] = 0;
                tab_dirty[(size_t)(g / NEXP)] = 1;
            }
            borrow_lo = tier.slot_off[(size_t)nh];
        }
    }
    if (nh >= old_nhot || tail_end <= borrow_lo) {
        vis_ev.clear();
        return false;
    }
    vis_old_nhot = old_nhot;
    tier.nhot_active = nh;
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    if (sm120_overlap_on) sm120_overlap_dirty = true;
    const uintptr_t raw_p = reinterpret_cast<uintptr_t>(tier.d_pool + borrow_lo);
    const uintptr_t aligned_p = (raw_p + 255u) & ~static_cast<uintptr_t>(255u);
    const uintptr_t end_p = reinterpret_cast<uintptr_t>(tier.d_pool + tail_end);
    const size_t avail = (end_p > aligned_p) ? static_cast<size_t>(end_p - aligned_p) : 0;
    if (out_ptr) *out_ptr = reinterpret_cast<void*>(aligned_p);
    if (out_bytes) *out_bytes = avail;
    std::fprintf(stderr, "[ncx] elastic vision in-place borrow: hot slots %d -> %d (lent %.0f MiB of expert pool, 0 VMM churn)\n",
                 old_nhot, nh, avail / 1048576.0);
    return true;
}

void Engine::vision_restore_vram() {
    if (vis_old_nhot <= tier.nhot_active && vis_ev.empty()) return;
    const double t0 = now_s();
    const int before = tier.nhot_active;
    if (vis_old_nhot > tier.nhot_active) tier.nhot_active = std::min(vis_old_nhot, tier.nhot);
    std::vector<int> r_gs, r_slots;
    r_gs.reserve(vis_ev.size());
    r_slots.reserve(vis_ev.size());
    for (const VisEvict& v : vis_ev) {
        if (v.slot >= 0 && v.slot < tier.nhot_active && v.g >= 0) {
            tier.res[(size_t)v.g] = v.slot;
            tier.slot_g[(size_t)v.slot] = v.g;
            tier.last[(size_t)v.slot] = v.last;
            tab_dirty[(size_t)(v.g / NEXP)] = 1;
            r_gs.push_back(v.g);
            r_slots.push_back(v.slot);
        }
    }
    const size_t fb = tier.fetch_bytes;
    if (!r_gs.empty()) {
        fetch_experts_batch(r_gs.data(), r_slots.data(), (int)r_gs.size(), stc);
        CK(cudaEventRecord(ev_copy, stc));
        CK(cudaStreamWaitEvent(st, ev_copy, 0));
        CK(cudaStreamSynchronize(stc));
    }
    tier.fetch_bytes = fb;
    if (d_tab_all) {
        for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
            if (tab_dirty[sl]) tab_flush((int)sl);
        CK(cudaStreamSynchronize(st));
    }
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (sm120_overlap_on) sm120_overlap_dirty = true;
    const size_t n_restored = r_gs.size();
    vis_ev.clear();
    vis_old_nhot = 0;
    std::fprintf(stderr, "[ncx] elastic vision restore: hot slots %d -> %d (re-seeded %zu experts from Host RAM in %.1f ms)\n",
                 before, tier.nhot_active, n_restored, (now_s() - t0) * 1000.0);
}

bool Engine::encode_image_elastic(NcxVision& vis, const float* chw, int h, int w, std::vector<uint16_t>& out, int& gh, int& gw,
                                  std::string& err, const std::function<bool()>& cancel_fn, VisionElasticScope* batch_scope) {
    if (!vis.on_gpu()) {
        return vis.encode(chw, h, w, out, gh, gw, err, cancel_fn);
    }
    VisionElasticScope local_scope(*this, vis);
    VisionElasticScope& sc = batch_scope ? *batch_scope : local_scope;
    const bool ondemand = vis.is_ondemand_gpu() && !vis.is_warm_keep();
    if (!sc.entered) {
        sc.entered = true;
        sc.prev_mapped = pool_elastic ? pool_arena.mapped_bytes() : 0;
        sc.borrowed_inplace = false;
        sc.borrowed_vmm = false;
    }

    const size_t need_act = vis.scratch_bytes_for(h, w);
    if (sc.borrowed_inplace && vis.vram_bytes() > 0 && need_act > vis.arena_act_capacity()) {
        // Multi-image batch stepped up to a larger image: re-borrow a larger arena instead of spilling to cudaMalloc (#12592).
        vis.unload_gpu();
        vision_restore_vram();
        sc.borrowed_inplace = false;
    }

    const size_t est_w = (ondemand && vis.vram_bytes() == 0) ? vis.estimated_weight_bytes() : 0;
    const size_t held_act = vis.scratch_bytes_held();
    const size_t margin = ondemand ? (256ull << 20) : (128ull << 20);
    const size_t need_extra = est_w + (need_act > held_act ? (need_act - held_act) : 0);
    const size_t want_arena = vis.estimated_weight_bytes() + (need_act > 0 ? (need_act + (32ull << 20)) : (512ull << 20));
    bool skip_budget_oom = false;

    if (need_extra > 0) {
        if (held_act > 0 && need_act > held_act) vis.release_scratch();
        size_t fb = 0, tb = 0;
        const size_t eff_fb = budget_free_vram(&fb, &tb);
        if (eff_fb < need_extra + margin) {
            // Prefer zero-VMM-churn in-place expert-pool tail borrow when weights aren't loaded yet
            // (works on BOTH CUDA and non-VMM AMD HIP, respects --vram-gib / display reserve, and re-seeds on restore; #12592).
            if (ondemand && vis.vram_bytes() == 0 && !sc.borrowed_inplace && !sc.borrowed_vmm && !tier.full && tier.d_pool && tier.nhot_active > 0) {
                void* vis_arena_ptr = nullptr;
                size_t vis_arena_bytes = 0;
                if (vision_borrow_vram(want_arena, &vis_arena_ptr, &vis_arena_bytes) && vis_arena_ptr && vis_arena_bytes > 0) {
                    const bool strict = (vis_arena_bytes >= want_arena) || (eff_fb < (192ull << 20)) || (vram_cap_gib > 0.0);
                    if (strict && vis_arena_bytes < vis.estimated_weight_bytes()) {
                        // Even shedding the entire expert pool cannot fit ViT weights inside VRAM budget; avoid raiding display VRAM.
                        vision_restore_vram();
                    } else {
                        vis.set_borrow_arena(vis_arena_ptr, vis_arena_bytes, strict);
                        sc.borrowed_inplace = true;
                    }
                }
            }
            if (!sc.borrowed_inplace && pool_elastic && !pp_on) {
                shrink_hot_pool_for_kv(need_extra + margin - eff_fb, ondemand ? "Dynamic Elastic GPU vision" : "GPU vision");
                if (pool_arena.mapped_bytes() < sc.prev_mapped) sc.borrowed_vmm = true;
            }
            if (!sc.borrowed_inplace && !sc.borrowed_vmm && ondemand && vis.vram_bytes() == 0 && vram_cap_gib > 0.0 && eff_fb < need_extra) {
                // Respect --vram-gib strictly: never attempt doomed cudaMalloc into Linux desktop / display framebuffer headroom (#12592).
                skip_budget_oom = true;
                err = "out of memory (vision exceeds --vram-gib budget with no borrowable expert pool)";
            }
        }
    }

    if (ondemand && vis.vram_bytes() == 0) {
        if (skip_budget_oom || !vis.ensure_gpu_loaded(err)) {
            const bool oom = err.find("out of memory") != std::string::npos;
            if (sc.borrowed_inplace) {
                vis.unload_gpu();
                vision_restore_vram();
                sc.borrowed_inplace = false;
            } else if (oom && !skip_budget_oom && !tier.full && tier.d_pool && tier.nhot_active > 0) {
                vis.unload_gpu();
                void* vis_arena_ptr = nullptr;
                size_t vis_arena_bytes = 0;
                if (vision_borrow_vram(want_arena, &vis_arena_ptr, &vis_arena_bytes, /*force=*/true) &&
                    vis_arena_ptr && vis_arena_bytes >= vis.estimated_weight_bytes()) {
                    vis.set_borrow_arena(vis_arena_ptr, vis_arena_bytes, /*strict=*/true);
                    sc.borrowed_inplace = true;
                    err.clear();
                    if (!vis.ensure_gpu_loaded(err)) {
                        vis.unload_gpu();
                        vision_restore_vram();
                        sc.borrowed_inplace = false;
                    }
                } else if (vis_arena_ptr) {
                    vision_restore_vram();
                }
            }
            if (vis.vram_bytes() == 0 && oom && pool_elastic && !pp_on) {
                size_t fb = 0, tb = 0;
                const size_t eff_fb = budget_free_vram(&fb, &tb);
                const size_t want_w = vis.estimated_weight_bytes() + (512ull << 20);
                const size_t before = pool_arena.mapped_bytes();
                shrink_hot_pool_for_kv(eff_fb < want_w ? (want_w - eff_fb) : (512ull << 20), "Dynamic Elastic GPU vision weights retry");
                if (pool_arena.mapped_bytes() < sc.prev_mapped) sc.borrowed_vmm = true;
                if (pool_arena.mapped_bytes() < before) {
                    err.clear();
                    (void)vis.ensure_gpu_loaded(err);
                }
            }
            if (vis.vram_bytes() == 0) {
                const bool no_cpu_fb = std::getenv("NCX_VISION_NO_CPU_FALLBACK") && std::atoi(std::getenv("NCX_VISION_NO_CPU_FALLBACK")) != 0;
                vis.unload_gpu();
                if (sc.borrowed_vmm) {
                    restore_hot_pool_after_kv(sc.prev_mapped);
                    sc.borrowed_vmm = false;
                }
                if (!no_cpu_fb) {
                    std::fprintf(stderr, "[ncx] Dynamic Elastic GPU vision could not fit (%s); using CPU fallback (70%% cap) for %dx%d\n",
                                 err.c_str(), w, h);
                    std::string cerr;
                    const bool ok = vis.encode_cpu_fallback(chw, h, w, out, gh, gw, cerr, cancel_fn);
                    if (!ok) err = cerr;
                    else err.clear();
                    return ok;
                }
                return false;
            }
        }
    }

    if (vis.encode(chw, h, w, out, gh, gw, err, cancel_fn)) {
        const size_t cur_v = vis.vram_bytes();
        if (cur_v > sc.peak_vram_bytes) sc.peak_vram_bytes = cur_v;
        return true;
    }

    if (err != "cancelled" && err.find("out of memory") != std::string::npos && !sc.borrowed_inplace) {
        if (ondemand && !tier.full && tier.d_pool && tier.nhot_active > 0) {
            vis.unload_gpu();
            void* vis_arena_ptr = nullptr;
            size_t vis_arena_bytes = 0;
            if (vision_borrow_vram(want_arena, &vis_arena_ptr, &vis_arena_bytes, /*force=*/true) &&
                vis_arena_ptr && vis_arena_bytes >= vis.estimated_weight_bytes()) {
                vis.set_borrow_arena(vis_arena_ptr, vis_arena_bytes, /*strict=*/true);
                sc.borrowed_inplace = true;
                err.clear();
                if (vis.ensure_gpu_loaded(err) && vis.encode(chw, h, w, out, gh, gw, err, cancel_fn)) {
                    const size_t cur_v = vis.vram_bytes();
                    if (cur_v > sc.peak_vram_bytes) sc.peak_vram_bytes = cur_v;
                    return true;
                }
                vis.unload_gpu();
                vision_restore_vram();
                sc.borrowed_inplace = false;
            } else if (vis_arena_ptr) {
                vision_restore_vram();
            }
        }
        if (pool_elastic && !pp_on) {
            vis.release_scratch();
            size_t fb = 0, tb = 0;
            const size_t eff_fb = budget_free_vram(&fb, &tb);
            const size_t extra = (need_act > 0 ? need_act : (512ull << 20)) + (256ull << 20);
            const size_t want = eff_fb < extra ? (extra - eff_fb) : (256ull << 20);
            const size_t before_retry = pool_arena.mapped_bytes();
            shrink_hot_pool_for_kv(want, "Dynamic Elastic GPU vision retry");
            if (pool_arena.mapped_bytes() < sc.prev_mapped) sc.borrowed_vmm = true;
            if (pool_arena.mapped_bytes() < before_retry) {
                err.clear();
                if (vis.encode(chw, h, w, out, gh, gw, err, cancel_fn)) {
                    const size_t cur_v = vis.vram_bytes();
                    if (cur_v > sc.peak_vram_bytes) sc.peak_vram_bytes = cur_v;
                    return true;
                }
            }
        }
    }
    return false;
}
size_t Engine::trim_kv_for(int keep_tokens) {
    if (!kv_elastic || pp_on || kv_arena.granule() == 0) return 0;
    const size_t raw_keep = (size_t)std::max(pos, std::max(0, keep_tokens));
    // Preserve the same +256 split-KV / indexer tile alignment margin as ensure_kv_for() when keeping live tokens.
    const size_t safe_keep = raw_keep > 0 ? std::min<size_t>((size_t)max_ctx, raw_keep + 256u) : 0u;
    const size_t before = kv_arena.mapped_bytes();
    if (before == 0 || kv_arena.bytes_reclaimable(safe_keep) == 0) return 0;

    // A checkpoint rewind can leave physical KV pages mapped beyond the restored position.
    // Synchronize every stream before unmapping them, and return borrowed granules to the
    // expert pool when the pool can accept them directly.
    CK(cudaStreamSynchronize(st));
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (stc) CK(cudaStreamSynchronize(stc));
    std::fill(promo_pending.begin(), promo_pending.end(), 0);
    const size_t ret_before = kv_arena.returned_chunks();
    if (pool_elastic && tier.nhot_active < tier.nhot &&
        pool_arena.chunk_size() == pool_arena.granule()) {
        kv_arena.shrink_with(safe_keep, [&](auto h) { return pool_arena.give_chunk(h); });
    } else {
        kv_arena.shrink(safe_keep);
    }
    const size_t after = kv_arena.mapped_bytes();
#if defined(STRATA_USE_HIP)
    if (before > 0 && after == 0 && kv_arena.rotate_vas()) {
        const bool use_planar = sm120_kv_planar && (kv_type == NcKvType::Q8_0 || kv_type == NcKvType::FP8);
        size_t ridx = 0;
        for (auto& ly : L) {
            if (ly.mixer != 2) continue;
            Dsa& d = ly.dsa;
            d.kc = kv_arena.region_va(ridx++);
            d.vc = kv_arena.region_va(ridx++);
            if (use_planar) {
                d.ks = kv_arena.region_va(ridx++);
                d.vs = kv_arena.region_va(ridx++);
            }
            d.ikc = (bf16*)kv_arena.region_va(ridx++);
            if (sm120_idx_on) d.ikc_f16 = kv_arena.region_va(ridx++);
        }
        for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
        seg_graphs.clear();
    }
#endif
    const size_t freed = before - after;
    if (freed > 0) {
        const size_t returned = kv_arena.returned_chunks() - ret_before;
        kv_logged = after;
        std::fprintf(stderr, "[kv] elastic trim: pos %d (keep %zu) freed %.3f GiB (mapped %.3f -> %.3f GiB, returned %zu chunks)\n",
                     pos, safe_keep, freed / 1073741824.0, before / 1073741824.0, after / 1073741824.0, returned);
        restore_hot_pool_after_kv();
        if (sm120_overlap_on) refresh_sm120_overlap_tables();
    }
    return freed;
}

bool Engine::ensure_kv_for(int tokens, int slot) {
    const int owner = slot < 0 ? prefill_slot : slot;
    auto& arena = slot_kv(owner);
    if (!kv_elastic) return true;
    // Small margin covers split-KV / indexer tile alignment past the last valid position without overshooting max_ctx.
    const size_t eff_tokens = (size_t)std::min(max_ctx, tokens + 256);
    const size_t need_kv = arena.bytes_needed(eff_tokens);
    if (need_kv > 0) {
#if defined(STRATA_USE_HIP)
        const size_t margin = 256ull << 20;  // AMDKFD VMM page-table + BO headroom
#else
        const size_t margin = KV_HEADROOM;
#endif
        const bool force_borrow = std::getenv("NCX_KV_GROW_FORCE_BORROW") != nullptr &&
                                  std::atoi(std::getenv("NCX_KV_GROW_FORCE_BORROW")) != 0;
        bool reclaimed = false;
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (fb < need_kv + margin && r4_extra_active) {
            evict_r4_extra();
            ncx_mem_info(&fb, &tb);
        }
#if defined(STRATA_USE_HIP)
        if (fb < need_kv + margin && hip_colw2_on) {
            evict_hip_colw2();
            ncx_mem_info(&fb, &tb);
        }
#endif
        if (fb < need_kv + margin && reclaim_idle && pool_elastic && !pp_on) {
            const int soft_floor = (tier.nhot * 3) / 4;
            while (fb < need_kv + margin && tier.nhot_active > soft_floor) {
                const int before = tier.nhot_active;
                shrink_hot_pool_for_kv(need_kv + margin - fb, "KV growth", soft_floor);
                if (tier.nhot_active >= before) break;
                ncx_mem_info(&fb, &tb);
            }
        }
        while (fb < need_kv + margin && reclaim_idle && reclaim_idle(owner)) {
            reclaimed = true;
            ncx_mem_info(&fb, &tb);
        }
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
        // A 128 MiB cudaMemGetInfo margin lets the process reach within ~1.9 GiB of the adapter's dedicated total once the KV is
        // several GiB; WDDM then pages engine memory to system RAM (the #11895 slow state: k_iq_tc_w1 13-30x slower). Keep
        // kv_headroom + 1.25 GiB of the dedicated total unused by this process and >= 256 MiB of the current DXGI budget free
        // when the KV grows; the 1.25 GiB also absorbs a ~400 MiB mid-prefill budget drop.
        size_t usage_take = 0, usage_cap = 0, usage_now = 0;
        if (pool_elastic && !pp_on && tier.nhot > 0 && !arch.integrated) {
            strata::platform::VramSnapshot ws;
            if (wddm_snapshot(&ws)) {
                const size_t total = (size_t)(ws.driver_total ? ws.driver_total : ws.adapter_total);
                if (total > 0) {
                    const size_t reserve = ncx::win_wddm_kv_reserve_bytes(total, kv_headroom);
                    size_t cap = total > reserve ? total - reserve : 0;
                    const size_t bmargin = 256ull << 20;
                    if ((size_t)ws.dxgi_budget > bmargin && cap > 0) cap = std::min(cap, (size_t)ws.dxgi_budget - bmargin);
                    if (cap > 0) {
                        usage_cap = cap;
                        usage_now = (size_t)ws.dxgi_usage;
                        const size_t projected = usage_now + need_kv;
                        if (projected > cap) {
                            usage_take = projected - cap;
                            // Never take more than down to a quarter of the hot slots just for this ceiling.
                            const size_t floor_slots = std::max<size_t>(64, (size_t)tier.nhot / 4);
                            if (floor_slots < (size_t)tier.nhot) {
                                const size_t floor_end = tier.slot_off[floor_slots - 1] + tier.slot_cap[floor_slots - 1];
                                const size_t max_extra = pool_arena.trimmable(floor_end);
                                if (usage_take > max_extra) usage_take = max_extra;
                            } else {
                                usage_take = 0;
                            }
                        }
                    }
                }
            }
        }
#endif
        size_t take = 0;
        if (fb < need_kv + kv_headroom && pool_elastic && !pp_on && tier.nhot > 0) {
            // The KV and the margin must fit; the rest of the headroom is only taken while at least half of the hot slots stay.
            const size_t must = need_kv + margin > fb ? need_kv + margin - fb : 0;
            const size_t want = need_kv + kv_headroom - fb;
            const size_t last = (size_t)((tier.nhot + 1) / 2 - 1);  // last protected slot
            const size_t spare = pool_arena.trimmable(tier.slot_off[last] + tier.slot_cap[last]);
            take = std::max(must, std::min(want, spare));
        }
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
        if (usage_take > take) take = usage_take;
#endif
        if (take > 0 && pool_elastic && !pp_on && tier.nhot > 0) {
            shrink_hot_pool_for_kv(take);
            ncx_mem_info(&fb, &tb);
        }
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
        // Fresh (driver) chunk allocations for this growth may use the space above kv_headroom, but must also stay below the
        // usage ceiling: at most the shrink just made plus whatever is still free under the cap.
        size_t fresh_left = ~(size_t)0;
        if (usage_cap > 0) fresh_left = (usage_cap > usage_now ? usage_cap - usage_now : 0) + take;
#endif
        const int old_nhot = tier.nhot_active;
        const size_t gran = pool_elastic ? pool_arena.granule() : 0;
        const size_t scratch_end = (size_t)tier.nscratch * tier.slot_bytes;
        const size_t before_borrowed = arena.borrowed_chunks();
        // When PoolArena uses uniform coarse chunks (e.g. HIP 64 MiB BOs) and cannot hand off 2 MiB handles directly,
        // proactively trim tail chunks before arena.ensure_with() so hipMemCreate/cuMemCreate never hits mid-loop OOM.
        if (pool_elastic && !pp_on && !pool_arena.can_take_chunk(scratch_end) && fb < need_kv + margin) {
            const size_t deficit = (need_kv + margin) - fb;
            shrink_hot_pool_for_kv(deficit);
            ncx_mem_info(&fb, &tb);
        }
        bool streams_synced = false;
        size_t fb_rem = fb;
        const size_t fresh_keep = std::max(margin, kv_headroom);  // free VRAM a fresh KV chunk must leave behind
        auto take_from_pool = [&]() -> ncx::KvArena::Handle {
            if (!pool_elastic || pp_on || gran == 0) return ncx::KvArena::Handle{};
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
            const bool fresh_ok = !force_borrow && fb_rem >= gran + fresh_keep && fresh_left >= gran;
#else
            const bool fresh_ok = !force_borrow && fb_rem >= gran + fresh_keep;
#endif
            if (fresh_ok) {
                fb_rem -= gran;
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
                if (fresh_left != ~(size_t)0) fresh_left -= gran;
#endif
                return ncx::KvArena::Handle{};
            }
            if (!pool_arena.can_take_chunk(scratch_end)) return ncx::KvArena::Handle{};
            const size_t cur_mapped = pool_arena.mapped_bytes();
            if (cur_mapped < scratch_end + gran) return ncx::KvArena::Handle{};
            if (!streams_synced) {
                CK(cudaStreamSynchronize(st));
                if (st2) CK(cudaStreamSynchronize(st2));
                if (st3) CK(cudaStreamSynchronize(st3));
                if (stc) CK(cudaStreamSynchronize(stc));
                std::fill(promo_pending.begin(), promo_pending.end(), 0);
                streams_synced = true;
            }
            const size_t new_mapped = cur_mapped - gran;
            // Evict any tail hot slots whose byte span extends into the chunk about to transfer.
            int nh = tier.nhot_active;
            while (nh > 0 && tier.slot_off[(size_t)nh - 1] + tier.slot_cap[(size_t)nh - 1] > new_mapped) {
                --nh;
                const int g = tier.slot_g[(size_t)nh];
                if (g >= 0) {
                    tier.res[(size_t)g] = -1;
                    tier.slot_g[(size_t)nh] = -1;
                    tier.last[(size_t)nh] = 0;
                    tab_dirty[(size_t)(g / NEXP)] = 1;
                }
            }
            tier.nhot_active = nh;
            return pool_arena.take_chunk(scratch_end);
        };

        bool ok = arena.ensure_with(eff_tokens, take_from_pool);
        while (!ok && reclaim_idle && reclaim_idle(owner)) {
            reclaimed = true;
            ncx_mem_info(&fb_rem, &tb);
            ok = arena.ensure_with(eff_tokens, take_from_pool);
        }
        if (!ok && r4_extra_active) {
            evict_r4_extra();
            ok = arena.ensure_with(eff_tokens, take_from_pool);
        }
        if (!ok && pool_elastic && !pp_on) {
            // If fine tail chunks were exhausted or free VRAM dropped mid-ensure, force-borrow remaining chunks or trim coarse tail.
            fb_rem = 0;
            if (pool_arena.can_take_chunk(scratch_end)) {
                ok = arena.ensure_with(eff_tokens, take_from_pool);
            }
            if (!ok) {
                const size_t rem_need = arena.bytes_needed(eff_tokens);
                shrink_hot_pool_for_kv(rem_need + (256ull << 20));
                ok = arena.ensure(eff_tokens);
            }
            if (!ok) {
                const size_t rem_need = arena.bytes_needed(eff_tokens);
                shrink_hot_pool_for_kv(rem_need + (512ull << 20));
                ok = arena.ensure(eff_tokens);
            }
        }
        const size_t borrowed_now = arena.borrowed_chunks() - before_borrowed;
        if (borrowed_now > 0 || tier.nhot_active != old_nhot) {
            vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
            if (d_tab_all) {
                for (size_t sl = 0; sl < tab_dirty.size(); ++sl)
                    if (tab_dirty[sl]) tab_flush((int)sl);
                CK(cudaStreamSynchronize(st));
            }
            if (sm120_overlap_on) refresh_sm120_overlap_tables();
            if (borrowed_now > 0) {
                std::fprintf(stderr, "[kv] elastic pool borrow: %zu chunks (%.1f MiB), hot slots %d -> %d (zero driver churn)\n",
                             borrowed_now, (double)(borrowed_now * gran) / 1048576.0, old_nhot, tier.nhot_active);
            }
        }
        if (!ok) return false;
        if (reclaimed && pool_elastic && !pp_on) restore_hot_pool_after_kv();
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
int Engine::pp_begin(int n_tokens, int tmax, bool allow_super) {
    if (pp_on) return pp_T;
    tmax = ncx::clamp_prefill_tmax(tmax, Tmax);
    if (kv_elastic && pos + n_tokens <= max_ctx) {
        if (!ensure_kv_for(pos + n_tokens)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + n_tokens); std::exit(5); }
    }
#if defined(STRATA_USE_HIP)
    if (hip_dyn_kv && pos + n_tokens <= max_ctx) kv_ensure(pos + n_tokens);
#endif
    if (std::getenv("NCX_PP_CHUNK") && pp_max <= 0) return tmax;
    const double eff_vram_gib = (vram_cap_gib > 0.0)
        ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
        : (double)arch.vram_bytes / 1073741824.0;
    if (!std::getenv("NCX_PP_CHUNK") && eff_vram_gib < 7.5) return tmax;
    const size_t total_exp = pack.experts.size();
    const double peer_cov = (peer && total_exp > 0)
        ? (double)((size_t)tier.nhot_active + peer_expert_count) / (double)total_exp
        : 0.0;
    const bool peer_all_resident = peer && ((size_t)tier.nhot_active + peer_expert_count >= total_exp) && (pos + n_tokens <= 65536);
    // #12860: in --peer-pool with high combined VRAM residency (>= 70% of all experts resident across GPU0+GPU1,
    // e.g. 2x RTX 3090 holding 84.6% of Ultra / ~95% hit mass), pp_begin evicts 800-1150 hot GPU0 slots and
    // prefill_super_chunks unconditionally streams all off-card experts over PCIe while competing with peer
    // transfers, halving prefill (6.6k -> 3.5k tok/s). Skip pp_begin borrow unless NCX_PP_CHUNK explicitly asks
    // (or streamed host KV needs the 1-layer VRAM mirror).
    const bool need_kv_mirror = kv_stream_on && (std::min(max_ctx, pos + n_tokens) > kv_resident_cells);
    const bool peer_high_res_skip = peer && !std::getenv("NCX_PP_CHUNK") && !need_kv_mirror && (peer_cov >= 0.70);
    if (tmax <= 8 || !pp_cls_ok("NCX_PP_CHUNK") || tier.full || peer_all_resident || peer_high_res_skip || split_on() || tp_on() || !taps_dir.empty() || sub_cb || tier.nhot_active < 8) return tmax;
    if (n_tokens <= tmax && pp_max <= tmax) return tmax;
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
    int T = std::min(std::max(pp_max, tmax), n_tokens);
    // Align chunk size T to multiple of 64 when > tmax
    if (T > tmax && T < n_tokens) T = std::max(tmax, T & ~63);
    size_t row_need = 0;
    pp_saved.clear();
    row_ptrs([&](auto& q) { pp_saved.push_back((void*)q); });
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
    if ((double)(row_need + extra) > frac * (double)hot_span) return tmax;

    // Layer-major multi-chunk super-batch sizing (S = 1..max_S chunks of T tokens)
    // P07: only reserve/evict super_T buffers when allow_super is true (prefill_prompt / P15 serve super-batch).
    // P15: raise borrow share on 8 GB cards to 0.78 (MAX=32768) so S=7..8 unlocks +31..59% 64K prefill instead of regressing at 0.35 (S=1).
    const bool lm_env = !std::getenv("NCX_PP_LM") || std::atoi(std::getenv("NCX_PP_LM")) != 0;
    const size_t n_moe = pack.moe_ids.size();
    const int nscr_total = tier.nscratch + std::max(0, stage_n);
    const int pf_half_est = std::max(1, nscr_total / 2);
    const size_t max_stg_groups = n_moe * (size_t)((NEXP + pf_half_est - 1) / pf_half_est);
    const size_t tab_need = (n_moe + max_stg_groups) * (size_t)NEXP * sizeof(ncx::ExpDesc) + 4096;
    const size_t per_tok_lm = (size_t)R * H * 4 + (size_t)LAT * 2 + (size_t)LAT * 8 + (size_t)TOPK * 4 + (size_t)TOPK * 4;
    const size_t zacc_s1_need = (size_t)T * LAT * 8 + 256;

    // When --kv-resident streamed host KV is active and prefill exceeds res_cells, reserve a reusable 1-layer VRAM
    // mirror (K + V + idx_k, or idx_k alone if very tight) inside the prefill arena BEFORE sizing super_T so BOTH
    // super-batch prefill AND single-chunk HIP/CUDA serve prefill run DSA indexer + MQA 100% from VRAM!
    size_t kv_mir_need = 0;
    int kv_mir_plan_cells = 0;
    int kv_ik_plan_cells = 0;
    if (kv_stream_on) {
        const int target_cells = std::min(max_ctx, pos + n_tokens);
        if (target_cells > kv_resident_cells) {
            const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
            const size_t k_b = ((size_t)target_cells * kv_rb + 255u) & ~size_t{255};
            const size_t ik_b = ((size_t)target_cells * (size_t)IDX_HD * 2u + 255u) & ~size_t{255};
            const size_t full_1l = 2u * k_b + ik_b + 768u;
            const size_t min_base = row_need + extra + ((allow_super && lm_env) ? (tab_need + zacc_s1_need) : 0u);
            const size_t max_tot = (size_t)(frac * (double)hot_span);
            const size_t mir_cap = (size_t)(0.25 * (double)hot_span);
            if (full_1l <= mir_cap && min_base + full_1l <= max_tot) {
                kv_mir_need = full_1l;
                kv_mir_plan_cells = target_cells;
                kv_ik_plan_cells = target_cells;
            } else if (ik_b + 256u <= mir_cap && min_base + ik_b + 256u <= max_tot) {
                kv_mir_need = ik_b + 256u;
                kv_ik_plan_cells = target_cells;
            }
        }
    }

    int super_T = T;
    if (allow_super && lm_env && n_tokens > T) {
        const double hot_gib = (double)hot_span / 1073741824.0;
        int default_cap = (hot_gib >= 18.0) ? 65536 : 32768;
        if (const char* v = std::getenv("NCX_PP_LM_MAX")) default_cap = std::max(T, std::atoi(v));
        const double default_lm_frac = small_vram ? 0.78 : (mid_vram ? 0.55 : 0.35);
        const double lm_frac = std::getenv("NCX_PP_LM_FRAC") ? std::atof(std::getenv("NCX_PP_LM_FRAC")) : default_lm_frac;
        const size_t max_borrow = (size_t)(std::min(frac, lm_frac) * (double)hot_span);
        int cand = std::min(n_tokens, default_cap);
        while (cand > T) {
            const size_t lm_bytes = (size_t)cand * per_tok_lm + 4096;
            if (row_need + extra + tab_need + kv_mir_need + lm_bytes <= max_borrow) { super_T = cand; break; }
            cand = std::max(T, ((cand / T) - 1) * T);
        }
    }
    const bool use_multi = (super_T > T);
    const size_t lm_need = use_multi ? ((size_t)super_T * per_tok_lm + 4096) : (allow_super && lm_env ? zacc_s1_need : 0);
    // Borrow a larger d_idx_scores from the prefill arena so k_dsa_indexer_scores_fast (64x64 mma.sync) stays active past 131K/262K
    // instead of falling back to scores_tc (32x32) or non-TC scores_vec, and concurrent grid.y tiles share d.ikc in L2.
    // Zero permanent VRAM cost; restored in pp_end().
    static const int pp_idx_req = std::getenv("NCX_PP_IDX_TILE") ? std::atoi(std::getenv("NCX_PP_IDX_TILE")) : 256;
    const size_t max_end = (size_t)std::min(max_ctx, pos + n_tokens);
    const size_t base_need = row_need + extra + (allow_super && lm_env ? tab_need : 0) + lm_need + kv_mir_need;
    int pp_idx_tile = 0;
    size_t pp_idx_elems = 0, idx_need = 0;
    if (pp_idx_req >= 32 && max_end > (size_t)DSA_TOPK) {
        const size_t cur_fit = max_end ? (idx_scores_elems / max_end) : 0;
        const int cap_tile = std::min(T, pp_idx_req);
        for (int cand_tile : { cap_tile, 128, 64, 32 }) {
            if (cand_tile < 32 || cand_tile > cap_tile || (size_t)cand_tile <= cur_fit) continue;
            const size_t elems = (size_t)cand_tile * max_end;
            const size_t bytes = elems * sizeof(float) + 256;
            if ((double)(base_need + bytes) <= frac * (double)hot_span) {
                pp_idx_tile = cand_tile;
                pp_idx_elems = elems;
                idx_need = bytes;
                break;
            }
        }
        // Past 512K->1M on tighter arenas where dense 32*max_end exceeds budget, still borrow compact
        // scratch for the stride-8 filtered 64x64 mma.sync indexer (8x smaller: max(max_end/8, 64K) floats/row).
        if (pp_idx_tile == 0 && max_end >= 131072u) {
            const size_t per_row_flt = std::max<size_t>((max_end + 7u) / 8u, 65536u);
            const size_t cur_flt_fit = idx_scores_elems / per_row_flt;
            const int flt_cap = std::min(T, std::max(pp_idx_req, 512));
            for (int cand_tile : { flt_cap, 256, 128, 64 }) {
                if (cand_tile < 64 || cand_tile > flt_cap || (size_t)cand_tile <= cur_flt_fit) continue;
                const size_t elems = (size_t)cand_tile * per_row_flt;
                const size_t bytes = elems * sizeof(float) + 256;
                if ((double)(base_need + bytes) <= frac * (double)hot_span) {
                    pp_idx_tile = cand_tile;
                    pp_idx_elems = elems;
                    idx_need = bytes;
                    break;
                }
            }
        }
    }
    const size_t need = base_need + idx_need;

    int k = tier.nhot_active - 1;
    while (k > 0 && hot_end - ((tier.slot_off[(size_t)k] + 255) & ~(size_t)255) < need) --k;
    const size_t start = (tier.slot_off[(size_t)k] + 255) & ~(size_t)255;
    if (hot_end - start < need) return tmax;

    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    CK(cudaStreamSynchronize(stc));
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
    pp_aliasing = true;
    alloc_row_scratch((size_t)T);
    pp_aliasing = false;
    const int pf_half = std::max(1, tier.nscratch / 2);
    const int pf_sbase = tier.nslots - tier.nscratch;
    size_t n_stg = 0;
    pp_stg_groups.clear();
    pp_layer_g0.assign(n_moe, 0);
    pp_layer_gn.assign(n_moe, 0);
    d_pp_res_tab = nullptr;
    d_pp_stg_tabs = nullptr;
    d_pp_r4_stg = nullptr;
    d_pp_r4_tabs = nullptr;
    pp_r4_cap_slots = 0;
    d_pp_kv_k = nullptr;
    d_pp_kv_v = nullptr;
    d_pp_kv_ik = nullptr;
    pp_kv_mirror_cells = 0;
    pp_kv_ik_cells = 0;
    dsa_mir_kc = nullptr;
    dsa_mir_vc = nullptr;
    dsa_mir_ikc = nullptr;
    d_lm_streams = nullptr;
    d_lm_latent = nullptr;
    d_lm_zacc = nullptr;
    d_lm_ids = nullptr;
    d_lm_wts = nullptr;
    if (kv_mir_plan_cells > 0) {
        const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
        d_pp_kv_k = dalloc<uint8_t>((size_t)kv_mir_plan_cells * kv_rb);
        d_pp_kv_v = dalloc<uint8_t>((size_t)kv_mir_plan_cells * kv_rb);
        d_pp_kv_ik = dalloc<bf16>((size_t)kv_ik_plan_cells * IDX_HD);
        pp_kv_mirror_cells = kv_mir_plan_cells;
        pp_kv_ik_cells = kv_ik_plan_cells;
    } else if (kv_ik_plan_cells > 0) {
        d_pp_kv_ik = dalloc<bf16>((size_t)kv_ik_plan_cells * IDX_HD);
        pp_kv_ik_cells = kv_ik_plan_cells;
    }
    pp_saved_idx_scores = d_idx_scores;
    pp_saved_idx_scores_elems = idx_scores_elems;
    if (pp_idx_elems > 0) {
        d_idx_scores = dalloc<float>(pp_idx_elems);
        idx_scores_elems = pp_idx_elems;
    }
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
                const int r = tier.res[g];
                if (peer && peer_own1[g]) {
                    d.base = nullptr;
                } else if (r >= 0 && r < tier.nhot_active) {
                    d.base = tier.d_pool + tier.slot_off[(size_t)r];
                } else {
                    d.base = nullptr;
                    off_e.push_back(e);
                }
                h_res[g] = d;
            }
            pp_layer_g0[m] = (int)pp_stg_groups.size();
            for (size_t idx = 0; idx < off_e.size(); idx += (size_t)pf_half) {
                const int gi = (int)pp_stg_groups.size();
                const int half = gi & 1;
                PPStgGroup grp;
                grp.moe_slot = (int)m;
                grp.half = half;
                const size_t cnt = std::min((size_t)pf_half, off_e.size() - idx);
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
        d_pp_stg_tabs = n_stg ? dalloc<ncx::ExpDesc>(n_stg * NEXP) : nullptr;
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
        // Upload static resident + staging ExpDesc tables ONCE (sync memcpy from local stack vectors)
        CK(cudaMemcpy(d_pp_res_tab, h_res.data(), h_res.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        if (n_stg > 0) {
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
#if !defined(STRATA_USE_HIP)
            // P19: unpack each staged raw IQ expert ONCE to R4 per super-batch round when S >= 2 and spare arena slack fits!
            static const int r4_pp_env = std::getenv("NCX_PP_UNPACK_R4") ? std::atoi(std::getenv("NCX_PP_UNPACK_R4")) : 1;
            if (r4_pp_env != 0 && pack.is_gguf && use_multi && n_stg > 0) {
                constexpr size_t R4_MAT_B = (size_t)(IDIM * LAT / 256) * 144u;
                constexpr size_t R4_SLAB_B = 2u * R4_MAT_B;
                size_t max_grp = 0;
                bool any_raw_iq = false;
                for (const auto& grp : pp_stg_groups) {
                    if (grp.gs.size() > max_grp) max_grp = grp.gs.size();
                    if (!any_raw_iq) {
                        for (int g : grp.gs) {
                            const auto& dm = h_tab_meta[(size_t)g];
                            if (ncx::r4_code_for(dm.c1) || ncx::r4_code_for(dm.c2)) { any_raw_iq = true; break; }
                        }
                    }
                }
                const size_t r4_stg_bytes = max_grp * R4_SLAB_B;
                const size_t r4_tab_bytes = n_stg * NEXP * sizeof(ncx::ExpDesc);
                const size_t spare = (arena_cap > arena_used + 512u) ? (arena_cap - arena_used - 512u) : 0u;
                if (any_raw_iq && max_grp > 0 && r4_stg_bytes + r4_tab_bytes <= spare) {
                    d_pp_r4_stg = dalloc<uint8_t>(r4_stg_bytes);
                    d_pp_r4_tabs = dalloc<ncx::ExpDesc>(n_stg * NEXP);
                    pp_r4_cap_slots = max_grp;
                    std::vector<ncx::ExpDesc> h_r4(n_stg * NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
                    for (size_t gi = 0; gi < n_stg; ++gi) {
                        const PPStgGroup& grp = pp_stg_groups[gi];
                        for (size_t j = 0; j < grp.gs.size(); ++j) {
                            const int g = grp.gs[j];
                            const int e = g % NEXP;
                            ncx::ExpDesc d = h_tab_meta[(size_t)g];
                            const uint8_t rc1 = ncx::r4_code_for(d.c1);
                            const uint8_t rc2 = ncx::r4_code_for(d.c2);
                            if (rc1 || rc2) {
                                d.base = d_pp_r4_stg + j * R4_SLAB_B;
                                d.w2off = (uint32_t)R4_MAT_B;
                                if (rc1) d.c1 = rc1;
                                if (rc2) d.c2 = rc2;
                            } else {
                                d.base = tier.d_pool + tier.slot_off[(size_t)grp.slots[j]];
                            }
                            h_r4[gi * NEXP + (size_t)e] = d;
                        }
                    }
                    CK(cudaMemcpy(d_pp_r4_tabs, h_r4.data(), h_r4.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
                }
            }
#endif
        }
    }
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
    if (pp_kv_mirror_cells > 0 || pp_kv_ik_cells > 0) {
        std::fprintf(stderr, "[pp-pool] + 1-layer streamed-KV VRAM mirror (%s, %d cells, %.1f MiB)\n",
                     pp_kv_mirror_cells > 0 ? "K+V+idx" : "idx-only",
                     pp_kv_mirror_cells > 0 ? pp_kv_mirror_cells : pp_kv_ik_cells,
                     kv_mir_need / 1048576.0);
    }
    if (pp_idx_tile > 0) {
        std::fprintf(stderr, "[pp-pool] indexer tile %d (%.1f MiB borrowed from arena for pos+n=%zu)\n",
                     pp_idx_tile, (double)idx_need / 1048576.0, max_end);
    }
    return T;
}

// give the slots back: untouched lent slots are reused directly (zero PCIe copy!); clobbered ones are batch-restored
void Engine::pp_end() {
    if (!pp_on) return;
    const double t0 = now_s();
    CK(cudaStreamSynchronize(st));
    const double pf_s = now_s() - pp_t_begin;
    const double pf_gib = (double)(tier.fetch_bytes - pp_fb0) / 1073741824.0;
    size_t i = 0;
    row_ptrs([&](auto& q) { q = (std::remove_reference_t<decltype(q)>)pp_saved[i++]; });
    split_slots_cap = pp_saved_split_slots_cap;
    d_arena = nullptr;
    d_pp_res_tab = nullptr;
    d_pp_stg_tabs = nullptr;
    d_pp_r4_stg = nullptr;
    d_pp_r4_tabs = nullptr;
    pp_r4_cap_slots = 0;
    d_pp_kv_k = nullptr;
    d_pp_kv_v = nullptr;
    d_pp_kv_ik = nullptr;
    pp_kv_mirror_cells = 0;
    pp_kv_ik_cells = 0;
    dsa_mir_kc = nullptr;
    dsa_mir_vc = nullptr;
    dsa_mir_ikc = nullptr;
    d_lm_streams = nullptr;
    d_lm_latent = nullptr;
    d_lm_zacc = nullptr;
    d_lm_ids = nullptr;
    d_lm_wts = nullptr;
    if (pp_saved_idx_scores != nullptr) {
        d_idx_scores = pp_saved_idx_scores;
        idx_scores_elems = pp_saved_idx_scores_elems;
        pp_saved_idx_scores = nullptr;
        pp_saved_idx_scores_elems = 0;
    }
    pp_stg_groups.clear();
    pp_on = false;
    pp_lm_on = false;
    pp_super_T = 0;
    Tcap = Tmax;
    CK(cudaStreamSynchronize(stc));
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
    std::fprintf(stderr, "[pp-pool] restored %zu experts (%zu reused untouched, zero copy), %.0f ms issue (prefill %.2fs since begin)\n",
                 r_gs.size(), reused_untouched, 1e3 * (now_s() - t0), pp_t_end - pp_t_begin);
    std::fprintf(stderr, "[pp-pool] PCIe during the prefill: %.2f GiB of expert slabs uploaded in %.2fs = %.2f GiB/s (%.2f GB/s) average, %ld expert copies\n",
                 pf_gib, pf_s, pf_s > 0 ? pf_gib / pf_s : 0.0, pf_s > 0 ? pf_gib * 1.073741824 / pf_s : 0.0, (long)tier.misses - pp_miss0);
    if (dsa_flt_hits > 0) {
        std::fprintf(stderr, "[pp-pool] filtered 64x64 DSA indexer+topk hits=%llu\n", (unsigned long long)dsa_flt_hits);
    }
    pp_ev.clear();
    vlru.rebuild(tier.nhot_active, tier.slot_cap, tier.slot_g, tier.last);
    if (sm120_overlap_on) sm120_overlap_dirty = true;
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
        else j.src = tier.h_pageable.get() + tier.pageable_off[(size_t)g];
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
        if (const uint8_t* hp = tier.pin_host_ptr(g)) {
            dsts.push_back(tier.d_pool + tier.slot_off[(size_t)slot]);
            srcs.push_back(hp);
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
            attr.dstLocHint.id = dev;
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
    for (const auto& ch : chunks) M_tot += ch.len;
    if (pos + M_tot > max_ctx) { std::fprintf(stderr, "prefill_super: pos=%d + M=%d exceeds max_ctx=%d\n", pos, M_tot, max_ctx); std::exit(4); }
    if (kv_elastic) {
        if (!ensure_kv_for(pos + M_tot)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + M_tot); std::exit(5); }
    }
    if (kv_stream_on) ensure_kv_host_for(pos + M_tot);
    kv_ensure(pos + M_tot);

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

    // Step 0: embed all S chunks into d_lm_streams (synchronize before reusing pinned h_emb_raw on c > 0)
    for (int c = 0; c < S; ++c) {
        const int off = chunks[(size_t)c].off;
        const int Tc = chunks[(size_t)c].len;
        if (c > 0) CK(cudaStreamSynchronize(st));
        embed_rows(ids + off, Tc);
        nc_embed_to_wide_streams(d_emb, d_lm_streams + (size_t)off * R * H, Tc, H, R, st);
    }
    // Step 1: inter-layer double-buffered staging runner across ALL MoE layers
    static const bool nocopy = std::getenv("NCX_PP_NOCOPY") != nullptr;
    const int n_stg = (int)pp_stg_groups.size();
    int next_stg = 0;
    auto issue_stg = [&]() {
        if (next_stg >= n_stg) return;
        const int gi = next_stg++;
        const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
        const int h = grp.half;
        if (gi >= 2 || pp_super_had_prev) CK(cudaStreamWaitEvent(stc, ev_comp[h], 0));
        if (!nocopy) fetch_experts_batch(grp.gs.data(), grp.slots.data(), (int)grp.gs.size(), stc);
        for (int s : grp.slots) if (s + 1 > pp_stg_used_hi) pp_stg_used_hi = s + 1;
        tier.misses += grp.gs.size();
        tier.scratch_fetch += grp.gs.size();
        CK(cudaEventRecord(ev_cp[h], stc));
    };
#if !defined(STRATA_USE_HIP)
    issue_stg();
    issue_stg();
#endif
    if (layer_cb && !ev_super_ly[0]) {
        CK(cudaEventCreateWithFlags(&ev_super_ly[0], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_super_ly[1], cudaEventDisableTiming));
    }
    float* const saved_streams = d_streams;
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
    auto begin_dsa_mirror = [&](Layer& ly) -> bool {
        dsa_mir_kc = nullptr;
        dsa_mir_vc = nullptr;
        dsa_mir_ikc = nullptr;
        if (ly.mixer != 2 || !kv_stream_on || !ly.dsa.kv_stream.h_kc) return false;
        const int end_cells = pos + M_tot;
        if (!ly.dsa.kv_stream.hot_cache_engaged && end_cells <= ly.dsa.kv_stream.res_cells) return false;
        const bool use_kv = (d_pp_kv_k != nullptr && d_pp_kv_v != nullptr && end_cells <= pp_kv_mirror_cells);
        const bool use_ik = (d_pp_kv_ik != nullptr && end_cells <= pp_kv_ik_cells);
        if (!use_kv && !use_ik) return false;
        if (pos > 0) {
            ly.dsa.kv_stream.copy_host_to_dev(0, pos, use_kv ? d_pp_kv_k : nullptr, use_kv ? d_pp_kv_v : nullptr,
                                              use_ik ? d_pp_kv_ik : nullptr, st,
                                              kv_ssd_spill_on ? &kv_ssd_stage : nullptr);
        }
        dsa_mir_kc = use_kv ? d_pp_kv_k : nullptr;
        dsa_mir_vc = use_kv ? d_pp_kv_v : nullptr;
        dsa_mir_ikc = use_ik ? d_pp_kv_ik : nullptr;
        return true;
    };
    auto end_dsa_mirror = [&](Layer& ly) {
        if (!dsa_mir_kc && !dsa_mir_ikc) return;
        const size_t kv_rb = ly.dsa.kv_stream.kv_rb;
        const uint8_t* src_k = dsa_mir_kc ? (static_cast<const uint8_t*>(dsa_mir_kc) + (size_t)pos * kv_rb) : nullptr;
        const uint8_t* src_v = dsa_mir_vc ? (static_cast<const uint8_t*>(dsa_mir_vc) + (size_t)pos * kv_rb) : nullptr;
        const uint8_t* src_ik = dsa_mir_ikc ? (reinterpret_cast<const uint8_t*>(dsa_mir_ikc) + (size_t)pos * 256u) : nullptr;
        ly.dsa.kv_stream.copy_dev_to_host(pos, M_tot, src_k, src_v, src_ik, st,
                                          kv_ssd_spill_on ? &kv_ssd_stage : nullptr);
        if (!ly.dsa.kv_stream.hot_cache_engaged && pos < ly.dsa.kv_stream.res_cells) {
            const int rT = std::min(M_tot, ly.dsa.kv_stream.res_cells - pos);
            const size_t off_k = (size_t)pos * kv_rb;
            if (src_k) CK(cudaMemcpyAsync(static_cast<uint8_t*>(ly.dsa.kv_stream.d_res_kc) + off_k, src_k, (size_t)rT * kv_rb, cudaMemcpyDeviceToDevice, st));
            if (src_v) CK(cudaMemcpyAsync(static_cast<uint8_t*>(ly.dsa.kv_stream.d_res_vc) + off_k, src_v, (size_t)rT * kv_rb, cudaMemcpyDeviceToDevice, st));
            ly.dsa.kv_stream.prefix_written = std::min(ly.dsa.kv_stream.res_cells, std::max(ly.dsa.kv_stream.prefix_written, pos + M_tot));
        }
        if (const int iT = ly.dsa.kv_stream.idx_rows_to_vram(pos, M_tot); src_ik && iT > 0)
            CK(cudaMemcpyAsync(static_cast<uint8_t*>(ly.dsa.kv_stream.d_res_ikc) + (size_t)pos * 256u, src_ik, (size_t)iT * 256u, cudaMemcpyDeviceToDevice, st));
        dsa_mir_kc = nullptr;
        dsa_mir_vc = nullptr;
        dsa_mir_ikc = nullptr;
    };
    for (int li = 0; li < nl; ++li) {
        if (layer_cb && li >= 2) {
            CK(cudaEventSynchronize(ev_super_ly[(li - 2) & 1]));
            if (!layer_cb(li - 1, nl)) {
                CK(cudaStreamSynchronize(st));
                CK(cudaStreamSynchronize(stc));
                d_streams = saved_streams;
                dsa_mir_kc = dsa_mir_vc = nullptr;
                dsa_mir_ikc = nullptr;
                if (n_stg > 0) pp_super_had_prev = true;
                return false;
            }
        }
        Layer& l = L[(size_t)li];
        if (l.ffn != 2) {
            const bool did_mir = begin_dsa_mirror(l);
            for (int c = 0; c < S; ++c) {
                const int off = chunks[(size_t)c].off;
                const int Tc = chunks[(size_t)c].len;
                d_streams = d_lm_streams + (size_t)off * R * H;
                if (l.mixer) {
                    nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                    if (l.mixer == 1) {
                        run_gdp(l, Tc, true);
                        capture_gdp_ckpt(l, c);
                    } else {
                        run_dsa(l.dsa, pos + off, Tc, true);
                    }
                    qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), Tc, false, l.a_write, l.a_ret, d_mixer, nullptr);
                }
                if (l.ffn == 1) {
                    nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                    qlin(l.d_w1, d_ffn_in, Tc, d_dense_inter);
                    nc_clamped_relu2_inplace(d_dense_inter, (int64_t)Tc * 12288, CLAMP, st);
                    qlin_write(l.d_w2, d_dense_inter, Tc, false, l.f_write, l.f_ret, d_ffn_out, nullptr);
                }
            }
            if (did_mir) end_dsa_mirror(l);
            if (l.mixer == 1) ++gdp_idx;
            if (layer_cb) CK(cudaEventRecord(ev_super_ly[li & 1], st));
            continue;
        }
        // MoE layer: B1 = router + down + mixer for all S chunks in exact sequential order
        const bool did_mir = begin_dsa_mirror(l);
        int peer_sent = 0, peer_done = 0, peer_head = 0, peer_tail = 0, peer_inflight = 0, zacc_ready = 0;
        int peer_tc[2] = {0, 0};
        const int peer_step = peer ? peer->tmax() : 0;
        auto peer_fill = [&](int avail_tokens) {
            if (!peer) return;
            while (peer_inflight < 2 && peer_sent < avail_tokens) {
                const int tc = std::min(peer_step, avail_tokens - peer_sent);
                peer->start_slice(l.moe_slot, tc, d_lm_ids + (size_t)peer_sent * TOPK, d_lm_latent + (size_t)peer_sent * LAT, CLAMP, st, peer_tail);
                peer_tc[peer_tail] = tc;
                peer_sent += tc;
                peer_tail = 1 - peer_tail;
                ++peer_inflight;
            }
        };
        auto peer_drain_one = [&]() {
            if (!peer || peer_inflight == 0) return;
            const int tc = peer_tc[peer_head];
            if (peer_done + tc > zacc_ready) return;
            peer->finish_slice_f64(l.moe_slot, tc, d_lm_ids + (size_t)peer_done * TOPK, d_lm_wts + (size_t)peer_done * TOPK,
                                   d_lm_zacc + (size_t)peer_done * LAT, st, peer_head);
            peer_done += tc;
            peer_head = 1 - peer_head;
            --peer_inflight;
            peer_fill(M_tot);
        };
#if defined(STRATA_USE_HIP)
        // Set this layer's IQ codec BEFORE B1 dispatches peer_fill() onto GPU1 (#12785/#12685).
        if (pack.iq_experts()) {
            const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
            ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, nullptr);
        }
#endif
        for (int c = 0; c < S; ++c) {
            const int off = chunks[(size_t)c].off;
            const int Tc = chunks[(size_t)c].len;
            d_streams = d_lm_streams + (size_t)off * R * H;
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
            bf16_linear(d_shortcut, l.gate, d_router, Tc, NEXP, H);
            nc_moe_router_topk(d_router, l.router_bias, d_lm_ids + (size_t)off * TOPK, d_lm_wts + (size_t)off * TOPK, Tc, NEXP, TOPK, ROUTED_SCALE, true, st);
            if (l.down_q.is_iq()) qlin(l.down_q, d_shortcut, Tc, d_lm_latent + (size_t)off * LAT);
            else bf16_linear(d_shortcut, l.down, d_lm_latent + (size_t)off * LAT, Tc, LAT, H);
            // Early B1 dispatch: start GPU1 double-buffered slices while GPU0 runs B1 mixers!
            peer_fill(off + Tc);
            if (l.mixer) {
                nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
                if (l.mixer == 1) {
                    run_gdp(l, Tc, true);
                    capture_gdp_ckpt(l, c);
                } else {
                    run_dsa(l.dsa, pos + off, Tc, true);
                }
                qlin_write(l.mixer == 1 ? l.gdp.wo : l.dsa.wo, (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o), Tc, false, l.a_write, l.a_ret, d_mixer, nullptr);
            }
        }
        if (did_mir) end_dsa_mirror(l);
        if (l.mixer == 1) ++gdp_idx;
        pmark("super_mix");
        // B2 = routed experts: resident first, then each off-card staging group ONCE across all S chunks!
#if defined(STRATA_USE_HIP)
        if (pack.iq_experts()) {
            const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
            ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2);
        }
#endif
        const ncx::ExpDesc* d_tab_res = d_pp_res_tab + (size_t)l.moe_slot * NEXP;
        peer_fill(M_tot);
        {
            const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
            ncx::set_iq_host_codes(dm.c1, dm.c2);
        }
        for (int c = 0; c < S; ++c) {
            const int off = chunks[(size_t)c].off;
            const int Tc = chunks[(size_t)c].len;
            ncx::launch_expert_prep(d_lm_latent + (size_t)off * LAT, Tc, xs, st);
            ncx::set_expert_rows(Tc);
            ncx::launch_expert_pairs(d_tab_res, d_lm_ids + (size_t)off * TOPK, nullptr, Tc * TOPK, TOPK, CLAMP, d_e8p, xs, st);
            ncx::launch_expert_combine_accum_f64(d_tab_res, d_lm_ids + (size_t)off * TOPK, xs.y, d_lm_wts + (size_t)off * TOPK,
                                                 Tc, TOPK, d_lm_zacc + (size_t)off * LAT, true, st);
            zacc_ready = off + Tc;
            peer_drain_one();
            peer_drain_one();
        }
        pmark("super_res");
#if defined(STRATA_USE_HIP)
        if (next_stg == 0) { issue_stg(); issue_stg(); }
#endif
        const int g0 = pp_layer_g0[(size_t)l.moe_slot];
        const int gn = pp_layer_gn[(size_t)l.moe_slot];
        size_t off_cnt = 0;
        for (int gi = g0; gi < g0 + gn; ++gi) {
            const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
            off_cnt += grp.gs.size();
            while (next_stg <= gi) issue_stg();
            const int h = grp.half;
            CK(cudaStreamWaitEvent(st, ev_cp[h], 0));
            const ncx::ExpDesc* d_tab_g = d_pp_stg_tabs + (size_t)gi * NEXP;
            bool stg_repacked_r4 = false;
#if !defined(STRATA_USE_HIP)
            if (d_pp_r4_stg && d_pp_r4_tabs && S >= 2 && grp.gs.size() <= pp_r4_cap_slots) {
                stg_repacked_r4 = true;
                constexpr size_t R4_MAT_B = (size_t)(IDIM * LAT / 256) * 144u;
                constexpr size_t R4_SLAB_B = 2u * R4_MAT_B;
                for (size_t j = 0; j < grp.gs.size(); ++j) {
                    const int g = grp.gs[j];
                    const ncx::ExpDesc& dm = h_tab_meta[(size_t)g];
                    const uint8_t rc1 = ncx::r4_code_for(dm.c1);
                    const uint8_t rc2 = ncx::r4_code_for(dm.c2);
                    if (!rc1 && !rc2) continue;
                    const uint8_t* src = tier.d_pool + tier.slot_off[(size_t)grp.slots[j]];
                    uint8_t* dst = d_pp_r4_stg + j * R4_SLAB_B;
                    if (rc1) ncx::launch_repack_iq_to_r4(dm.c1, src, dst, (int64_t)(IDIM * LAT / 256), st);
                    else CK(cudaMemcpyAsync(dst, src, dm.w2off, cudaMemcpyDeviceToDevice, st));
                    if (rc2) ncx::launch_repack_iq_to_r4(dm.c2, src + dm.w2off, dst + R4_MAT_B, (int64_t)(IDIM * LAT / 256), st);
                    else CK(cudaMemcpyAsync(dst + R4_MAT_B, src + dm.w2off, pack.experts[(size_t)g].bytes - dm.w2off, cudaMemcpyDeviceToDevice, st));
                }
                d_tab_g = d_pp_r4_tabs + (size_t)gi * NEXP;
            }
#endif
            if (stg_repacked_r4) {
                ncx::set_iq_host_codes(0, 0);
            } else {
                const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                ncx::set_iq_host_codes(dm.c1, dm.c2);
            }
            for (int c = 0; c < S; ++c) {
                const int off = chunks[(size_t)c].off;
                const int Tc = chunks[(size_t)c].len;
                ncx::launch_expert_prep(d_lm_latent + (size_t)off * LAT, Tc, xs, st);
                ncx::set_expert_rows(Tc);
                ncx::launch_expert_pairs(d_tab_g, d_lm_ids + (size_t)off * TOPK, nullptr, Tc * TOPK, TOPK, CLAMP, d_e8p, xs, st);
                ncx::launch_expert_combine_accum_f64(d_tab_g, d_lm_ids + (size_t)off * TOPK, xs.y, d_lm_wts + (size_t)off * TOPK,
                                                     Tc, TOPK, d_lm_zacc + (size_t)off * LAT, false, st);
                peer_drain_one();
                peer_drain_one();
            }
            CK(cudaEventRecord(ev_comp[h], st));
            issue_stg();  // inter-layer prefetch: immediately queues gi+2 (next group of this layer or layer l+1)
        }
        while (peer_inflight > 0) peer_drain_one();
        if ((size_t)NEXP > off_cnt) tier.hits += (size_t)NEXP - off_cnt;
        pmark("super_stg");
        // B3 = up projection + shared expert + wide write for all S chunks
        for (int c = 0; c < S; ++c) {
            const int off = chunks[(size_t)c].off;
            const int Tc = chunks[(size_t)c].len;
            d_streams = d_lm_streams + (size_t)off * R * H;
            ncx::launch_f64_to_bf16(d_lm_zacc + (size_t)off * LAT, d_zroute, (size_t)Tc * LAT, st);
            nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, Tc, LAT, EPS, st);
            if (l.up_q.is_iq()) qlin(l.up_q, d_znorm, Tc, d_routed_out);
            else bf16_linear(d_znorm, l.up, d_routed_out, Tc, H, LAT);
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, Tc, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.sh_w1, d_ffn_in, Tc, d_shared_inter);
            qlin_act(l.sh_w2, d_shared_inter, Tc, d_shared_out);
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, Tc, H, R, st, pack.is_gguf);
        }
        pmark("super_out");
        if (layer_cb) CK(cudaEventRecord(ev_super_ly[li & 1], st));
    }
    d_streams = saved_streams;
    if (want_last_logits) {
        const SuperChunk& last_c = chunks.back();
        nc_wide_read_rmsnorm(d_lm_streams + (size_t)last_c.off * R * H, readout, final_norm, d_final_h, last_c.len, H, R, EPS, st, pack.is_gguf, nullptr);
        logits(last_c.len - 1, 1);
    }
    pos += M_tot;
    if (n_stg > 0) pp_super_had_prev = true;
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
    if (kv_stream_on) ensure_kv_host_for(pos + n_tokens);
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

void Engine::expert_h2d(int slot, const uint8_t* src, uint32_t bytes, cudaStream_t cs, const uint8_t* d_src) {
    uint8_t* dst = tier.d_pool + tier.slot_off[(size_t)slot];
    if (kcopy && (bytes & 15u) == 0u) {
        const uint8_t* dev_ptr = d_src;
        if (!dev_ptr && tier.h_stage && src >= tier.h_stage && src < tier.h_stage + Tier::NSTAGE * tier.slot_bytes) {
            if (!d_stage_base) {
                void* p = nullptr;
                if (cudaHostGetDevicePointer(&p, (void*)tier.h_stage, 0) == cudaSuccess) d_stage_base = (const uint8_t*)p;
                else (void)cudaGetLastError();
            }
            if (d_stage_base) dev_ptr = d_stage_base + (size_t)(src - tier.h_stage);
        }
        if (dev_ptr && (reinterpret_cast<uintptr_t>(dev_ptr) & 15u) == 0u) {
            const uint32_t n = bytes >> 4;
            const uint32_t blocks = (n + 1023u) / 1024u;
            k_expert_h2d<<<blocks, 256, 0, cs>>>((uint4*)dst, (const uint4*)dev_ptr, n);
            CK(cudaGetLastError());
            return;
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
        const uint8_t* src = tier.pin_host_ptr(g);
        const uint8_t* d_src = tier.pin_dev_ptr(g);
        expert_h2d(slot, src, x.bytes, cs, d_src);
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
            const uint8_t* src = home == HOME_PAGEABLE ? tier.h_pageable.get() + tier.pageable_off[(size_t)g]
                                                       : pack.at(x.off);
            CK(cudaMemcpy(tier.d_pool + tier.slot_off[(size_t)slot], src, x.bytes, cudaMemcpyHostToDevice));
        }
        tier.fetch_bytes += x.bytes;
        return;
    }
    const int si = tier.stage_cur;
    tier.stage_cur = (tier.stage_cur + 1) % Tier::NSTAGE;
    if (tier.stage_used[si]) CK(cudaEventSynchronize(tier.stage_ev[si]));  // the previous H2D must finish before this pinned slot is overwritten
    uint8_t* hb = tier.h_stage + (size_t)si * tier.slot_bytes;
    if (home == HOME_PAGEABLE) std::memcpy(hb, tier.h_pageable.get() + tier.pageable_off[(size_t)g], x.bytes);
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
        else j.src = tier.h_pageable.get() + tier.pageable_off[(size_t)g];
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
    if (pack.iq_experts()) {
        const auto& dm = h_tab_meta[(size_t)base_g];
        ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, hip_colw2_layer_ptrs(base_g / NEXP));
    }
#endif
    ncx::set_expert_rows(T);
    ncx::set_iq_host_codes(h_tab_meta[(size_t)base_g].c1, h_tab_meta[(size_t)base_g].c2);
    ncx::launch_expert_pairs(d_tab, d_topk_ids, d_pairs, npairs, TOPK, CLAMP, d_e8p, xs, st);
}

#if defined(STRATA_USE_HIP)
// Load-time timing for the CPU-expert policy: median seconds to copy n pinned experts of one MoE layer into scratch slots and run
// them on the GPU for one decode row, as a miss does. Returns 0 if the layer has fewer than n pinned experts.
double Engine::time_miss_copy_path(int layer, int n) {
    const int base_g = layer * NEXP;
    std::vector<int> es;
    for (int e = 0; e < NEXP && (int)es.size() < n; ++e)
        if (tier.pin_host_ptr(base_g + e) != nullptr && pack.experts[(size_t)(base_g + e)].bytes > 0) es.push_back(e);
    if ((int)es.size() < n || n > tier.nscratch || n > TOPK) return 0;
    std::vector<std::vector<int>> by_e((size_t)NEXP);
    std::vector<int32_t> ids((size_t)TOPK, 0);
    std::vector<uint16_t> z((size_t)LAT);
    for (int i = 0; i < LAT; ++i) z[(size_t)i] = f2bf(0.01f * (float)(i % 37 - 18));
    for (int k = 0; k < n; ++k) {
        ids[(size_t)k] = es[(size_t)k];
        by_e[(size_t)es[(size_t)k]].push_back(k);
        tier.res[(size_t)(base_g + es[(size_t)k])] = tier.nhot + k;
    }
    CK(cudaMemcpy(d_topk_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_latent, z.data(), z.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    ncx::launch_expert_prep(d_latent, 1, xs, st);
    std::vector<double> ts;
    for (int rep = 0; rep < 24; ++rep) {
        CK(cudaStreamSynchronize(st));
        const double t0 = now_s();
        for (int k = 0; k < n; ++k) fetch_expert(base_g + es[(size_t)k], tier.nhot + k, stc);
        CK(cudaEventRecord(ev_copy, stc));
        CK(cudaStreamWaitEvent(st, ev_copy, 0));
        pool_group(es, by_e, base_g, 1);
        CK(cudaStreamSynchronize(st));
        if (rep >= 8) ts.push_back(now_s() - t0);
    }
    for (int e : es) tier.res[(size_t)(base_g + e)] = -1;
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}
#endif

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
                CK(cudaMemcpyAsync(d_ycpu, h_ycpu_ptr(), pp.cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
                copy_cpidx(pp.cpair);
                ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)pp.cjobs.size(), xs.y, st);
            }
        }
        if (!peer) ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
        pp.active = false;
        return;
    }
    const int P = T * TOPK;
    const bool decode_like = (T <= 8);
    const bool use_cpu = cpool && decode_like && cpu_experts_on && (cpu_max_pinned > 0 || cpu_max_pageable > 0);  // nc-fastmtp: off while drafting
    const bool use_cpu_short = cpool && !decode_like && T > 8 && T <= cpu_short_max_t &&
                               (size_t)T * LAT <= h_lat_len() && cpu_short_job_s > 0.0 &&
                               cpu_experts_on && (cpu_max_pinned > 0 || cpu_max_pageable > 0) &&
                               !peer && !record_hist && !arch.integrated && link_gbs > 0.0 &&
                               taps_dir.empty() && !sub_cb;
    const double ht_a = prof ? now_s() : 0;
    if (phase != 3 && phase != 5) {
        if ((size_t)l.moe_slot < promo_pending.size() && promo_pending[(size_t)l.moe_slot]) {
            CK(cudaStreamWaitEvent(st, ev_promo[(size_t)l.moe_slot], 0));
            promo_pending[(size_t)l.moe_slot] = 0;
        }
        if (decode_like) {
            tab_flush(l.moe_slot);
        }
#if !defined(STRATA_USE_HIP)
        static const int peer_early_env = std::getenv("NCX_PEER_EARLY") ? std::atoi(std::getenv("NCX_PEER_EARLY")) : -1;
        const bool peer_early_sw = (peer_early_env >= 0) ? (peer_early_env != 0) : (arch.sm == 75);
#else
        const bool peer_early_sw = false;
#endif
        pp.early = early_on && d_tab_all && decode_like && (!peer || peer_early_sw) && taps_dir.empty() && !sub_cb;
        CK(cudaMemcpyAsync(h_ids, d_topk_ids, (size_t)P * 4, cudaMemcpyDeviceToHost, st));
        if (use_cpu || use_cpu_short) CK(cudaMemcpyAsync(h_lat_ptr(), d_latent, (size_t)T * LAT * 2, cudaMemcpyDeviceToHost, st));
        ncx::launch_expert_prep(d_latent, T, xs, st);
        CK(cudaEventRecord(ev_ids, st));  // the host waits for the ids on this event, not for the whole stream: the early expert launch below is queued behind it
#if defined(STRATA_USE_HIP)
        static const int hip_kick_env = std::getenv("NCX_HIP_KICK") ? std::atoi(std::getenv("NCX_HIP_KICK")) : -1;
        const bool hip_kick = (hip_kick_env >= 0) ? (hip_kick_env != 0) : (arch.cls == ncx::ArchClass::RDNA4);
        if (hip_kick && phase == 1) (void)cudaStreamQuery(st);
#endif
        if (pp.early) {  // the experts that are in the pool right now run straight away, from the device-side table; the pairs of absent experts are skipped by the kernels
            ncx::set_iq_host_codes(h_tab_meta[(size_t)(l.moe_slot * NEXP)].c1, h_tab_meta[(size_t)(l.moe_slot * NEXP)].c2);
#if defined(STRATA_USE_HIP)
            if (pack.iq_experts()) {
                const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, hip_colw2_layer_ptrs(l.moe_slot));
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
    // P16 fast path: on phase 5 (spec_tail), if every routed expert is already resident in VRAM and pp.early already ran them,
    // return immediately without scanning/rebuilding by_e or touching missing/cpu_list!
    if (phase == 5 && pp.early && !peer) {
        bool any_miss = false;
        for (int p = 0; p < P; ++p) {
            if (tier.res[(size_t)(base_g + h_ids[p])] < 0) { any_miss = true; break; }
        }
        if (!any_miss) {
            if (decode_like && (pool_heat || async_promo)) {
                if (l.moe_slot == 0) {
                    heat_rows += T;
                    if (heat_rows >= 64) { for (float& h : tier.heat) h *= 0.75f; heat_rows = 0; }
                }
                for (int p = 0; p < P; ++p) {
                    const int g = base_g + h_ids[p];
                    tier.heat[(size_t)g] += 1.0f;
                    const int rs = tier.res[(size_t)g];
                    tier.last[(size_t)rs] = tier.clock++;
                    vlru.touch(rs, g);
                    ++tier.hits;
                }
            } else {
                tier.hits += (size_t)P;
            }
            pp.redo = false;
            return;
        }
    }
    // pairs per expert
    std::vector<std::vector<int>>& by_e = pp.by_e;  // persistent: only the experts touched by the previous layer are cleared
    if (by_e.empty()) by_e.resize(NEXP);
    for (int e : pp.touched) by_e[(size_t)e].clear();
    pp.touched.clear();
    for (int p = 0; p < P; ++p) {
        const int e = h_ids[p];
        if (peer && peer_own1[(size_t)(base_g + e)]) continue;
        if (tp_on() && !tp_own.empty() && tp_own[(size_t)(base_g + e)] != (uint8_t)tp_rank) continue;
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
    // MXFP4 blocks of a .gguf are converted when they are read: an expert that is only in the file goes to the card, not to the CPU
    auto cpu_can_read = [&](int g) { return !(pack.mx_blocks && source_home(g) == HOME_PACK); };
    if (use_cpu && async_promo) {
        std::vector<int> non_pinned, pinned_miss;
        for (int e = 0; e < NEXP; ++e) {
            if (by_e[(size_t)e].empty()) continue;
            const int g = base_g + e;
            if (tier.res[(size_t)g] >= 0) { resident.push_back(e); continue; }
            if (source_home(g) == HOME_PINNED) pinned_miss.push_back(e);
            else if (!cpu_can_read(g)) missing.push_back(e);
            else non_pinned.push_back(e);
        }
        // Coldest 1-token misses compute in place on CPU (zero PCIe stall); multi-token shared misses go to GPU dedup.
        std::sort(pinned_miss.begin(), pinned_miss.end(), [&](int a, int b) {
            if (T > 1) {
                const size_t ca = by_e[(size_t)a].size(), cb = by_e[(size_t)b].size();
                if (ca != cb) return ca < cb;
            }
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
    } else if (use_cpu_short) {
        // #12645: Short-prefill (T = 9..128) self-balancing parallel CPU+GPU hybrid dispatch.
        // Assign lowest-fanout RAM-backed missing experts to CPU while reducing max(est_cpu, est_gpu),
        // keeping high-fanout experts on GPU where 1 PCIe slab upload serves multiple tokens.
        std::vector<int> ram_miss;
        ram_miss.reserve(pp.touched.size());
        double est_gpu = 0.0;
        const double inv_link_bps = 1.0 / (link_gbs * 1e9);
        for (int e : pp.touched) {
            const int g = base_g + e;
            if (tier.res[(size_t)g] >= 0) { resident.push_back(e); continue; }
            const TierHome home = source_home(g);
            const double b = (double)pack.experts[(size_t)g].bytes;
            const double t_pcie = b * inv_link_bps * (home == HOME_PAGEABLE ? 1.15 : 1.0);
            if ((home == HOME_PINNED || home == HOME_PAGEABLE) && cpu_can_read(g)) {
                ram_miss.push_back(e);
                est_gpu += t_pcie;
            } else {
                missing.push_back(e);
                est_gpu += t_pcie * 1.5;
            }
        }
        std::sort(ram_miss.begin(), ram_miss.end(), [&](int a, int b) {
            const size_t ka = by_e[(size_t)a].size(), kb = by_e[(size_t)b].size();
            if (ka != kb) return ka < kb;
            const int ha = (source_home(base_g + a) == HOME_PAGEABLE) ? 0 : 1;
            const int hb = (source_home(base_g + b) == HOME_PAGEABLE) ? 0 : 1;
            if (ha != hb) return ha < hb;
            return pack.experts[(size_t)(base_g + a)].bytes > pack.experts[(size_t)(base_g + b)].bytes;
        });
        const double pair_slope = cpool->int8() ? 1.0 : 0.40;
        const double inv_ref_b = 1.0 / std::max(1.0, cpu_short_ref_bytes);
        double est_cpu = 150e-6;  // wakeup + h_zf + h_ycpu H2D fixed overhead
        size_t cpu_pairs = 0;
        for (int e : ram_miss) {
            const int g = base_g + e;
            const size_t k = by_e[(size_t)e].size();
            const TierHome home = source_home(g);
            const double b = (double)pack.experts[(size_t)g].bytes;
            const double t_pcie = b * inv_link_bps * (home == HOME_PAGEABLE ? 1.15 : 1.0);
            const double t_cpu = cpu_short_job_s * (b * inv_ref_b) * (1.0 + pair_slope * (double)(k - 1));
            const double cost_before = cpu_list.empty() ? est_gpu : std::max(est_cpu, est_gpu);
            const double cost_after = std::max(est_cpu + t_cpu, std::max(0.0, est_gpu - t_pcie));
            if (cpu_pairs + k <= cpu_jobs_cap && cost_after < cost_before) {
                cpu_list.push_back(e);
                est_cpu += t_cpu;
                est_gpu = std::max(0.0, est_gpu - t_pcie);
                cpu_pairs += k;
            } else {
                missing.push_back(e);
            }
        }
        if (!cpu_list.empty()) {
            ++tier.cpu_short_layers;
            tier.cpu_short_experts += cpu_list.size();
            tier.cpu_short_pairs += cpu_pairs;
        }
    } else {
        for (int e = 0; e < NEXP; ++e) {
            if (by_e[(size_t)e].empty()) continue;
            if (tier.res[(size_t)(base_g + e)] >= 0) { resident.push_back(e); continue; }
            // a miss: computed in place on the CPU from the RAM slab; an expert that keeps missing is promoted into VRAM
            if (use_cpu && cpu_can_read(base_g + e) && ++tier.miss_heat[(size_t)(base_g + e)] < cpu_admit) cpu_list.push_back(e);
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
        const uint16_t* lat_p = h_lat_ptr();
        for (int i = 0; i < T * LAT; ++i) h_zf[(size_t)i] = bf2f_host(lat_p[(size_t)i]);
        for (int e : cpu_list) {
            const int g = base_g + e;
            const ncx::Expert& x = pack.experts[(size_t)g];
            const TierHome home = source_home(g);
            const uint8_t* slab = home == HOME_PINNED ? tier.pin_host_ptr(g)
                                  : home == HOME_PAGEABLE ? tier.h_pageable.get() + tier.pageable_off[(size_t)g]
                                                          : pack.at(x.off);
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
                j.w2_ptr = (home == HOME_PACK && pack.is_gguf) ? pack.at(x.w2_file_off) : nullptr;
                j.w2off = h_tab_meta[(size_t)g].w2off;
                j.c1 = h_tab_meta[(size_t)g].c1;
                j.c2 = h_tab_meta[(size_t)g].c2;
                j.flags = h_tab_meta[(size_t)g].flags | ncx::NCX_CPUX_FLAG_IMMUTABLE_W1;
                j.z = h_zf.data() + (size_t)(p / TOPK) * LAT;
                j.zh = nullptr;
                j.y = ((cpu_mapped && T <= 8) ? h_ycpu_m : h_ycpu_ptr()) + cjobs.size() * LAT;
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
        if (sm120_overlap_on) {
            for (int ps = 0; ps < tier.nhot_active; ++ps) {
                const int pg = tier.slot_g[(size_t)ps];
                if (pg >= 0 && ncx::sm120::overlap_supports_layer(pg / NEXP)) protect[(size_t)ps] = 1;
            }
        }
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
        if (hot && sm120_overlap_on) {
            for (int ps = 0; ps < tier.nhot_active; ++ps) {
                const int pg = tier.slot_g[(size_t)ps];
                if (pg >= 0 && ncx::sm120::overlap_supports_layer(pg / NEXP)) protect[(size_t)ps] = 1;
            }
        }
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
        if (cc && i < missing.size()) {
            // #12560: serialize next missing-expert group's stc uploads after st finishes reading this group's slots.
            CK(cudaEventRecord(ev_comp[0], st));
            CK(cudaStreamWaitEvent(stc, ev_comp[0], 0));
        }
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
            CK(cudaMemcpyAsync(d_ycpu, h_ycpu_ptr(), cjobs.size() * LAT * 4, cudaMemcpyHostToDevice, st));
            copy_cpidx(cpair);
            ncx::launch_scatter_rows(d_ycpu, d_cpidx, (int)cjobs.size(), xs.y, st);
        }
    }
    if (phase == 5) {
        pp.redo = !cjobs.empty() || !missing.empty();
        if (!pp.redo) return;  // nothing missed: the combine queued in phase 4 is the result
    }
    // Peer and TP=2 modes use phase 0 only and combine partial sums across GPUs in forward().
    if (!peer && !tp_on()) ncx::launch_expert_combine(xs.y, d_topk_wts, T, TOPK, d_zroute, st);
}

void Engine::clear_slot(int slot) {
    const size_t dq6 = (size_t)gdp_dq() * 6;
    const size_t dk6 = (size_t)gdp_dk() * 6;
    const size_t dv6 = (size_t)gdp_dv() * 6;
    const size_t ssm_b = (size_t)gdp_heads() * GDP_V * GDP_QK * 4;
    for (auto& l : L) {
        if (l.mixer == 1) {
            const auto state = l.gdp.state(slot);
            CK(cudaMemsetAsync(state.q_conv, 0, dq6, st));
            CK(cudaMemsetAsync(state.k_conv, 0, dk6, st));
            CK(cudaMemsetAsync(state.v_conv, 0, dv6, st));
            CK(cudaMemsetAsync(state.ssm, 0, ssm_b, st));
        } else if (l.mixer == 2 && kv_stream_on && l.dsa.kv_stream.h_kc) {
            l.dsa.kv_stream.reset_hot_cache(st);
        }
    }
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
    if (st2) CK(cudaStreamSynchronize(st2));
    if (st3) CK(cudaStreamSynchronize(st3));
    if (nxt) nxt_w->run([this] { nxt->reset(); });
    if (tp_peer) { tp_drain(); tp_w->run([this] { tp_peer->reset(); }); }
    if (kv_stream_on) {
        release_tmp_kv_mirror();
        size_t freed_host = 0, pinned_now = 0;
        bool rotated_any = false;
        for (auto& l : L) {
            if (l.mixer != 2 || !l.dsa.kv_stream.h_kc) continue;
            bool rotated = false;
            freed_host += l.dsa.kv_stream.reset_host_tail(&rotated);
            if (rotated) {
                l.dsa.kc = l.dsa.kv_stream.d_kc_host;
                l.dsa.vc = l.dsa.kv_stream.d_vc_host;
                l.dsa.ikc = (bf16*)l.dsa.kv_stream.d_ikc_host;
                rotated_any = true;
            }
            pinned_now += l.dsa.kv_stream.pinned_host_bytes();
        }
        if (rotated_any) {
            for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
            seg_graphs.clear();
            (void)ncx::kv_hip_flush_tlb();
            for (auto& l : L) {
                if (l.mixer == 2 && l.dsa.kv_stream.lazy_host) l.dsa.kv_stream.mark_flushed();
            }
        }
        kv_stream_host_bytes = pinned_now;
        if (freed_host > 0) {
            std::fprintf(stderr, "[kv] reset: unpinned %.2f MiB lazy host KV tail%s (pinned now %.2f MiB)\n",
                         freed_host / 1048576.0, rotated_any ? " (rotated host VAs)" : "", pinned_now / 1048576.0);
        }
    }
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
    if (pool_elastic && tier.nhot_active < tier.nhot && pool_arena.chunk_size() == pool_arena.granule()) {
        arena.shrink_with(keep, [&](auto h) { return pool_arena.give_chunk(h); });
    } else {
        arena.shrink(keep);
    }
#if defined(STRATA_USE_HIP)
    if (keep == 0 && arena.rotate_vas()) {
        const bool use_planar = sm120_kv_planar && (kv_type == NcKvType::Q8_0 || kv_type == NcKvType::FP8);
        size_t ridx = 0;
        for (auto& ly : L) {
            if (ly.mixer != 2) continue;
            Dsa& d = ly.dsa;
            d.kc = arena.region_va(ridx++);
            d.vc = arena.region_va(ridx++);
            if (use_planar) {
                d.ks = arena.region_va(ridx++);
                d.vs = arena.region_va(ridx++);
            }
            d.ikc = (bf16*)arena.region_va(ridx++);
            if (sm120_idx_on) d.ikc_f16 = arena.region_va(ridx++);
        }
        // Invalidate any captured hipGraphs that may have baked old KV pointers.
        for (auto& g : seg_graphs) (void)cudaGraphExecDestroy(g.second);
        seg_graphs.clear();
    }
#endif
    const size_t after = arena.mapped_bytes();
    if (after == before) return;
    kv_logged = 0;
    if (restore) restore_hot_pool_after_kv();
    if (sm120_overlap_on) refresh_sm120_overlap_tables();
    std::fprintf(stderr, "[kv] slot %d: unmapped %.3f GiB (mapped now %.3f GiB), hot slots %d\n",
                 i, (before - after) / 1073741824.0, after / 1073741824.0, tier.nhot_active);
}

void Engine::run_gdp(Layer& l, int T, bool skip_wo, bool x_prequant, bool* wo_preq_out) {
    Gdp& g = l.gdp;
    const auto state = g.state(prefill_slot);
    const int dq_l = gdp_dq(), dk_l = gdp_dk(), dv_l = gdp_dv(), dg_l = gdp_dg();
    const int dd_l = gdp_dd(), db_l = gdp_db(), gf_l = gdp_fused(), gh_l = gdp_heads();
    pmark("g_pre");
    auto run_in = [&](bf16* dst) {
        if (g.split_in) {
            static const bool gdp6_on = (!std::getenv("NCX_HIP_GDP6") || std::atoi(std::getenv("NCX_HIP_GDP6")) != 0) &&
                                        (!std::getenv("NCX_HIP_IQ") || std::atoi(std::getenv("NCX_HIP_IQ")) != 0);
            if (gdp6_on && !(sm120_v3_trunk_on && T <= 8) && !(sm120_iq_single_on && (T == 1 || T == 4 || T == 8)) &&
                (T <= 8 || (record_hist && T <= HIST_SLOTS)) &&
                g.w_in_parts[0].is_iq() && g.w_in_parts[1].is_iq() && g.w_in_parts[2].is_iq() &&
                g.w_in_parts[3].is_iq() && g.w_in_parts[4].bf && g.w_in_parts[5].bf) {
                const int codes[4] = {g.w_in_parts[0].code, g.w_in_parts[1].code, g.w_in_parts[2].code, g.w_in_parts[3].code};
                const uint8_t* raws[4] = {g.w_in_parts[0].raw, g.w_in_parts[1].raw, g.w_in_parts[2].raw, g.w_in_parts[3].raw};
                const int ns[4] = {dq_l, dk_l, dv_l, dg_l};
#if defined(STRATA_USE_HIP)
                const int step_g6 = 8;
#else
                const int step_g6 = 16;
#endif
                for (int r0 = 0; r0 < T; r0 += step_g6) {
                    const int mm = std::min(step_g6, T - r0);
                    ncx::launch_gdp_in_iq6(codes, raws, ns, g.w_in_parts[4].bf, dd_l, g.w_in_parts[5].bf, db_l,
                                           d_normed + (size_t)r0 * H, mm, H, dst + (size_t)r0 * gf_l, st,
                                           x_prequant && r0 == 0 && mm == T);
                }
            } else
            if (T == 1) {
                qlin(g.w_in_parts[0], d_normed, 1, dst);
                qlin(g.w_in_parts[1], d_normed, 1, dst + dq_l);
                qlin(g.w_in_parts[2], d_normed, 1, dst + dq_l + dk_l);
                qlin(g.w_in_parts[3], d_normed, 1, dst + dq_l + dk_l + dv_l);
                qlin(g.w_in_parts[4], d_normed, 1, dst + dq_l + dk_l + dv_l + dg_l);
                qlin(g.w_in_parts[5], d_normed, 1, dst + dq_l + dk_l + dv_l + dg_l + dd_l);
            } else if (!tp_on() && gdp_in_f16(g, dst, T)) {
            } else {
                qlin(g.w_in_parts[0], d_normed, T, d_gdp_q);
                qlin(g.w_in_parts[1], d_normed, T, d_gdp_k);
                qlin(g.w_in_parts[2], d_normed, T, d_gdp_v);
                qlin(g.w_in_parts[3], d_normed, T, d_gdp_gate);
                qlin(g.w_in_parts[4], d_normed, T, d_gdp_decay);
                qlin(g.w_in_parts[5], d_normed, T, d_gdp_beta);
                ncx::launch_pack_6_bf16(d_gdp_q, dq_l, d_gdp_k, dk_l, d_gdp_v, dv_l, d_gdp_gate, dg_l, d_gdp_decay, dd_l, d_gdp_beta, db_l, dst, T, st);
            }
        } else {
            qlin(g.w_in, d_normed, T, dst, x_prequant);
        }
    };
    const bool rec_commit = record_hist && T <= HIST_SLOTS && g.ver_fused != nullptr && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3;
    if (rec_commit) {
        run_in(g.ver_fused);
        pmark("g_in");
        int8_t* gxq = nullptr; float* gxsc = nullptr;
        bool gpq = false;
#if defined(STRATA_USE_HIP)
        if (wo_preq_out != nullptr && T <= 8 && g.wo.is_iq() && g.wo.K <= 3072) { ncx::hip_act_buf_ptrs(&gxq, &gxsc); gpq = (gxq && gxsc); }
#endif
        ncx::GdpCommitDesc desc{g.ver_fused, state.q_conv, state.k_conv, state.v_conv, g.conv_w, g.A_log, g.dt_bias, state.ssm};
        ncx::launch_gdp_verify_ro(desc, g.o_norm, d_gdp_o, d_gdp_onorm, T, gh_l, -1e30f, EPS, st, gxq, gxsc);
        pmark("g_ver_ro");
        if (wo_preq_out) *wo_preq_out = gpq;
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer, gpq);
        return;
    }
    run_in(d_gdp_fused);
    pmark("g_in");
#if !defined(STRATA_USE_HIP)
    if (batch_decode) {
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
    const bool rec = record_hist && T <= HIST_SLOTS && g.ssm_hist != nullptr;
    // sp-mega: conv + recurrence + o-norm of a decode token/window in one launch (bit-identical; NCX_GDP_FUSE=0 = unfused launches)
    static const bool gdp_fuse = !std::getenv("NCX_GDP_FUSE") || std::atoi(std::getenv("NCX_GDP_FUSE")) != 0;
#if defined(STRATA_USE_HIP)
    if (gdp_fuse && T >= 1 && T <= 8 && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)state.ssm & 15u) == 0u) &&
        (((uintptr_t)d_gdp_fused | (uintptr_t)d_gdp_onorm) & 3u) == 0u) {
        int8_t* gxq = nullptr; float* gxsc = nullptr;
        bool gpq = false;
        if (wo_preq_out != nullptr && g.wo.is_iq() && g.wo.K <= 3072) { ncx::hip_act_buf_ptrs(&gxq, &gxsc); gpq = (gxq && gxsc); }
        ncx::launch_gdp_fused(d_gdp_fused, T, state.q_conv, g.conv_w, state.k_conv, g.conv_w + (size_t)dq_l * 4, state.v_conv, g.conv_w + (size_t)(dq_l + dk_l) * 4,
                              g.A_log, g.dt_bias, state.ssm, g.o_norm, d_gdp_onorm, gh_l, -1e30f, EPS,
                              rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr, rec ? g.v_hist : nullptr, rec ? g.ssm_hist : nullptr, st, gxq, gxsc);
        pmark("g_fused");
        if (wo_preq_out) *wo_preq_out = gpq;
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer, gpq);
        return;
    }
#endif
    static const bool no_wy = std::getenv("NCX_NO_WY") != nullptr;  // nc-fastmtp: deterministic prefill for the identity tests
    static const bool gdp_fast = !std::getenv("NCX_GDP_FAST") || std::atoi(std::getenv("NCX_GDP_FAST")) != 0;
    if (gdp_fast && T > 1 && !rec && !sub_cb && !no_wy && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3) {
        ncx::launch_gdp_prefill_fused(d_gdp_fused, state.q_conv, state.k_conv, state.v_conv, g.conv_w, g.A_log, g.dt_bias,
                                      state.ssm, g.o_norm, d_gdp_o, d_gdp_onorm, d_gdp_wy, gdp_wy_bytes,
                                      T, gh_l, -1e30f, EPS, st);
        pmark("g_fast_pp");
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
    const bf16 *pq = d_gdp_q, *pk = d_gdp_k, *pv = d_gdp_v, *pg = d_gdp_gate, *pd = d_gdp_decay, *pb = d_gdp_beta;
    if (T == 1) {
        pq = d_gdp_fused;
        pk = pq + dq_l;
        pv = pk + dk_l;
        pg = pv + dv_l;
        pd = pg + dg_l;
        pb = pd + dd_l;
    } else {
        if (!d_gdp_q || !d_gdp_k || !d_gdp_v || !d_gdp_gate || !d_gdp_decay || !d_gdp_beta) {
            std::fprintf(stderr, "[ncx] FATAL: GDP split scratch unavailable for T=%d (pp_on=%d)\n", T, pp_on ? 1 : 0);
            std::exit(2);
        }
        nc_split_6_bf16(d_gdp_fused, d_gdp_q, dq_l, d_gdp_k, dk_l, d_gdp_v, dv_l, d_gdp_gate, dg_l, d_gdp_decay, dd_l, d_gdp_beta, db_l, T, st);
    }
#if !defined(STRATA_USE_HIP)
    if (gdp_fuse && T == 1 && !rec && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3 && (((uintptr_t)state.ssm & 15u) == 0u) &&
        (((uintptr_t)pq | (uintptr_t)pk | (uintptr_t)pv | (uintptr_t)pg | (uintptr_t)d_gdp_onorm) & 3u) == 0u) {
        nc_gdp_t1_fused(pq, state.q_conv, g.conv_w, pk, state.k_conv, g.conv_w + (size_t)dq_l * 4, pv, state.v_conv, g.conv_w + (size_t)(dq_l + dk_l) * 4, pd, pb, g.A_log,
                        g.dt_bias, state.ssm, pg, g.o_norm, d_gdp_onorm, gh_l, -1e30f, EPS, st);
        pmark("g_fused");
        if (skip_wo) return;
        qlin(g.wo, d_gdp_onorm, T, d_mixer);
        return;
    }
#endif
    if (!d_gdp_qc || !d_gdp_kc || !d_gdp_vc) {
        std::fprintf(stderr, "[ncx] FATAL: GDP conv scratch unavailable for T=%d (pp_on=%d)\n", T, pp_on ? 1 : 0);
        std::exit(2);
    }
    nc_gdp_conv1d_silu_qkv(pq, d_gdp_qc, state.q_conv, g.conv_w, dq_l, pk, d_gdp_kc, state.k_conv, g.conv_w + (size_t)dq_l * 4, dk_l, pv, d_gdp_vc,
                           state.v_conv, g.conv_w + (size_t)(dq_l + dk_l) * 4, dv_l, T, st, rec ? g.q_hist : nullptr, rec ? g.k_hist : nullptr,
                           rec ? g.v_hist : nullptr);
    pmark("g_conv");
    const bool use_wy = (T >= 32) && !rec && !no_wy && acfg.gdp_wy && d_gdp_wy != nullptr;
    if (!use_wy || !nc_gdp_wy_prefill(cb, d_gdp_wy, gdp_wy_bytes, d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, state.ssm,
                                      d_gdp_o, T, gh_l, -1e30f, st, false, false)) {
#if !defined(STRATA_USE_HIP)
        static const int rec2_env = std::getenv("NCX_GDP_REC2") ? std::atoi(std::getenv("NCX_GDP_REC2")) : -1;
        const bool rec2_on = (rec2_env >= 0) ? (rec2_env != 0) : (arch.sm == 75);
        if (rec2_on && d_gdp_prep != nullptr && T > 8 && T <= Tmax && !rec && !sub_cb && GDP_QK == 128 && GDP_V == 64 && GDP_HH == 3) {
            ncx::launch_gdp_rec2_prep(d_gdp_qc, d_gdp_kc, pd, pb, g.A_log, g.dt_bias, d_gdp_prep, T, gh_l, -1e30f, false, st);
            ncx::launch_gdp_rec2_scan(d_gdp_vc, d_gdp_prep, state.ssm, d_gdp_o, T, gh_l, GDP_V, st);
        } else
#endif
        {
            nc_gdp_recurrence(d_gdp_qc, d_gdp_kc, d_gdp_vc, pd, pb, g.A_log, g.dt_bias, state.ssm, d_gdp_o, T, gh_l, GDP_QK, GDP_V, GDP_HH,
                              -1e30f, st, rec ? g.ssm_hist : nullptr, false, false);
        }
    }
    pmark("g_rec");
    nc_gdp_o_norm_gated(d_gdp_o, pg, g.o_norm, d_gdp_onorm, T, gh_l, GDP_V, EPS, st);
    pmark("g_onorm");
    if (skip_wo) return;
    qlin(g.wo, d_gdp_onorm, T, d_mixer);
}

void Engine::run_dsa(Dsa& d, int p0, int T, bool skip_wo, bool x_prequant) {
    qlin(d.wq, d_normed, T, d_dsa_q, x_prequant);
#if defined(STRATA_USE_HIP)
    static const bool fuse_bf16_multi = !std::getenv("NCX_FUSE_BF16_MULTI") || std::atoi(std::getenv("NCX_FUSE_BF16_MULTI")) != 0;
    if (fuse_bf16_multi && T <= 8 && (H & 7) == 0 && (ATT_HD & 3) == 0 && (IDX_HD & 3) == 0) {
        nc_bf16_linear_tri_bf16(d_normed, d.wk, d_dsa_k, ATT_HD, d.wv, d_dsa_v, ATT_HD, d.idx_wk, d_idx_k, IDX_HD, T, H, st);
    } else
#endif
    {
        bf16_linear(d_normed, d.wk, d_dsa_k, T, ATT_HD, H);
        bf16_linear(d_normed, d.wv, d_dsa_v, T, ATT_HD, H);
        bf16_linear(d_normed, d.idx_wk, d_idx_k, T, IDX_HD, H);
    }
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
    const int ah_l = att_heads();
    const bf16* idx_q = d_idx_q + (size_t)row * IDX_HEADS * IDX_HD;
    const bf16* idx_w = d_idx_w + (size_t)row * IDX_HEADS;
    bf16* query = d_dsa_q + row * ah_l * ATT_HD;
    bf16* output = d_dsa_o + row * ah_l * ATT_HD;
    bf16* key = d_dsa_k + row * ATT_HD;
    bf16* value = d_dsa_v + row * ATT_HD;
    bf16* index_key = d_idx_kn + row * IDX_HD;
    void* eff_kc = cache.kc;
    void* eff_vc = cache.vc;
    bf16* eff_ikc = cache.ikc;
    const bool use_planar = sm120_kv_planar && cache.ks != nullptr && cache.vs != nullptr;
    if (use_planar) {
        if (kv_type == NcKvType::FP8) {
            ncx::sm120::kv_store_fp8_planar(key, value, (uint8_t*)cache.kc, (float*)cache.ks,
                                            (uint8_t*)cache.vc, (float*)cache.vs, p0, T, st);
        } else {
            ncx::sm120::kv_store_q8_planar(key, value, (int8_t*)cache.kc, cache.ks,
                                           (int8_t*)cache.vc, cache.vs, p0, T, st);
        }
        ++sm120_planar_kv_store_hits;
        nc_idx_k_cache_append(index_key, cache.ikc, p0, T, IDX_HD, st);
        if (sm120_idx_on && cache.ikc_f16) ncx::sm120::idx_append_fp16(index_key, cache.ikc_f16, p0, T, st);
    } else if (kv_stream_on && d.kv_stream.h_kc) {
        if (d.kv_stream.hot_cache_engaged && d.kv_stream.hot_cache_ready)
            ncx::launch_kv_hot_forget(d.kv_stream.d_tok_to_slot, d.kv_stream.d_slot_tok, p0, T, st);
        // When T > 8 exceeds res_cells outside prefill_super_chunks (e.g., FULL mode or HIP/CUDA single-chunk prefill),
        // stage this DSA layer into a 1-layer VRAM mirror (reusing pp_begin's borrowed d_pp_kv_* when available, else
        // transient d_tmp_kv_*) so indexer + MQA run 100% in VRAM with zero zero-copy PCIe / cp.async.cg over host memory.
        void* local_mir_kc = nullptr;
        void* local_mir_vc = nullptr;
        bf16* local_mir_ikc = nullptr;
        if (T > 8 && (!dsa_mir_kc || !dsa_mir_ikc) && (d.kv_stream.hot_cache_engaged || p0 + T > d.kv_stream.res_cells)) {
            const int end_cells = p0 + T;
            const bool pp_kv_ok = (!dsa_mir_kc && d_pp_kv_k != nullptr && d_pp_kv_v != nullptr && end_cells <= pp_kv_mirror_cells);
            const bool pp_ik_ok = (!dsa_mir_ikc && d_pp_kv_ik != nullptr && end_cells <= pp_kv_ik_cells);
            if (!pp_kv_ok || !pp_ik_ok) {
                ensure_tmp_kv_mirror(end_cells, d.kv_stream.kv_rb, !dsa_mir_kc && !pp_kv_ok, !dsa_mir_ikc && !pp_ik_ok);
            }
            void* mk = pp_kv_ok ? d_pp_kv_k : ((!dsa_mir_kc && d_tmp_kv_k != nullptr && d_tmp_kv_v != nullptr && end_cells <= tmp_kv_cells) ? d_tmp_kv_k : nullptr);
            void* mv = pp_kv_ok ? d_pp_kv_v : (mk ? d_tmp_kv_v : nullptr);
            bf16* mik = pp_ik_ok ? d_pp_kv_ik : ((!dsa_mir_ikc && d_tmp_kv_ik != nullptr && end_cells <= tmp_kv_ik_cells) ? d_tmp_kv_ik : nullptr);
            if ((mk || mik) && p0 > 0) {
                d.kv_stream.copy_host_to_dev(0, p0, mk, mv, mik, st, kv_ssd_spill_on ? &kv_ssd_stage : nullptr);
            }
            if (mk && mv) { local_mir_kc = mk; local_mir_vc = mv; }
            if (mik) { local_mir_ikc = mik; }
        }
        if (dsa_mir_kc && dsa_mir_vc) {
            // Fast 1-layer VRAM mirror active in prefill_super_chunks: append directly to VRAM (flushed in one bulk D2H at layer end).
            nc_kv_cache_append(key, value, dsa_mir_kc, dsa_mir_vc, p0, T, ATT_HD, st, kv_type);
            eff_kc = dsa_mir_kc;
            eff_vc = dsa_mir_vc;
        } else if (local_mir_kc && local_mir_vc) {
            nc_kv_cache_append(key, value, local_mir_kc, local_mir_vc, p0, T, ATT_HD, st, kv_type);
            const size_t off_k = (size_t)p0 * d.kv_stream.kv_rb;
            const uint8_t* sk = static_cast<const uint8_t*>(local_mir_kc) + off_k;
            const uint8_t* sv = static_cast<const uint8_t*>(local_mir_vc) + off_k;
            d.kv_stream.copy_dev_to_host(p0, T, sk, sv, nullptr, st, kv_ssd_spill_on ? &kv_ssd_stage : nullptr);
            if (!d.kv_stream.hot_cache_engaged && p0 < d.kv_stream.res_cells) {
                const int rT = std::min(T, d.kv_stream.res_cells - p0);
                const size_t rkb = (size_t)rT * d.kv_stream.kv_rb;
                cudaMemcpyAsync(static_cast<uint8_t*>(d.kv_stream.d_res_kc) + off_k, sk, rkb, cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(static_cast<uint8_t*>(d.kv_stream.d_res_vc) + off_k, sv, rkb, cudaMemcpyDeviceToDevice, st);
            }
            eff_kc = local_mir_kc;
            eff_vc = local_mir_vc;
        } else if ((kv_host_dma || d.kv_stream.ssd_spill) && kv_stage.valid() &&
                   (T > 1 || (d.kv_stream.ssd_spill && p0 + T > d.kv_stream.ram_cells)) && T <= kv_stage.cap_rows) {
            // Fast VRAM staging append + stream-ordered bulk DMA unstage to pinned host RAM (and E12 SSD cold tier).
            nc_kv_cache_append(key, value, kv_stage.d_kc, kv_stage.d_vc, 0, T, ATT_HD, st, kv_type);
            d.kv_stream.copy_dev_to_host(p0, T, kv_stage.d_kc, kv_stage.d_vc, nullptr, st,
                                         kv_ssd_spill_on ? &kv_ssd_stage : nullptr);
            if (!d.kv_stream.hot_cache_engaged && p0 < d.kv_stream.res_cells) {
                const int rT = std::min(T, d.kv_stream.res_cells - p0);
                const size_t off_k = (size_t)p0 * kv_stage.kv_rb;
                const size_t rkb = (size_t)rT * kv_stage.kv_rb;
                cudaMemcpyAsync(static_cast<uint8_t*>(d.kv_stream.d_res_kc) + off_k, kv_stage.d_kc, rkb, cudaMemcpyDeviceToDevice, st);
                cudaMemcpyAsync(static_cast<uint8_t*>(d.kv_stream.d_res_vc) + off_k, kv_stage.d_vc, rkb, cudaMemcpyDeviceToDevice, st);
            }
        } else if (T > 1 && !d.kv_stream.hot_cache_engaged && p0 + T <= d.kv_stream.res_cells) {
            // Prefix-mode multi-token append: write once to VRAM resident cache and bulk-DMA to pinned host RAM / SSD
            // instead of issuing redundant uncached zero-copy PCIe kernel stores (#12264).
            nc_kv_cache_append(key, value, d.kv_stream.d_res_kc, d.kv_stream.d_res_vc, p0, T, ATT_HD, st, kv_type);
            const size_t off_k = (size_t)p0 * d.kv_stream.kv_rb;
            const uint8_t* sk = static_cast<const uint8_t*>(d.kv_stream.d_res_kc) + off_k;
            const uint8_t* sv = static_cast<const uint8_t*>(d.kv_stream.d_res_vc) + off_k;
            d.kv_stream.copy_dev_to_host(p0, T, sk, sv, nullptr, st, kv_ssd_spill_on ? &kv_ssd_stage : nullptr);
        } else {
            nc_kv_cache_append(key, value, cache.kc, cache.vc, p0, T, ATT_HD, st, kv_type);
            if (!d.kv_stream.hot_cache_engaged && p0 < d.kv_stream.res_cells) {
                const int rT = std::min(T, d.kv_stream.res_cells - p0);
                nc_kv_cache_append(key, value, d.kv_stream.d_res_kc, d.kv_stream.d_res_vc, p0, rT, ATT_HD, st, kv_type);
            }
        }
        if (dsa_mir_ikc) {
            nc_idx_k_cache_append(index_key, dsa_mir_ikc, p0, T, IDX_HD, st);
            eff_ikc = dsa_mir_ikc;
        } else if (local_mir_ikc) {
            nc_idx_k_cache_append(index_key, local_mir_ikc, p0, T, IDX_HD, st);
            const size_t off_ik = (size_t)p0 * 256u;
            const uint8_t* sik = reinterpret_cast<const uint8_t*>(local_mir_ikc) + off_ik;
            d.kv_stream.copy_dev_to_host(p0, T, nullptr, nullptr, sik, st);
            if (const int rT = d.kv_stream.idx_rows_to_vram(p0, T); rT > 0) {
                cudaMemcpyAsync(static_cast<uint8_t*>(d.kv_stream.d_res_ikc) + off_ik, sik, (size_t)rT * 256u, cudaMemcpyDeviceToDevice, st);
            }
            eff_ikc = local_mir_ikc;
        } else if (kv_host_dma && kv_stage.valid() && T > 1 && T <= kv_stage.cap_rows) {
            nc_idx_k_cache_append(index_key, (bf16*)kv_stage.d_ikc, 0, T, IDX_HD, st);
            d.kv_stream.copy_dev_to_host(p0, T, nullptr, nullptr, kv_stage.d_ikc, st);
            if (const int rT = d.kv_stream.idx_rows_to_vram(p0, T); rT > 0) {
                const size_t off_ik = (size_t)p0 * 256u;
                cudaMemcpyAsync(static_cast<uint8_t*>(d.kv_stream.d_res_ikc) + off_ik, kv_stage.d_ikc, (size_t)rT * 256u, cudaMemcpyDeviceToDevice, st);
            }
        } else if (T > 1 && d.kv_stream.idx_rows_to_vram(p0, T) == T) {
            nc_idx_k_cache_append(index_key, (bf16*)d.kv_stream.d_res_ikc, p0, T, IDX_HD, st);
            const size_t off_ik = (size_t)p0 * 256u;
            const uint8_t* sik = static_cast<const uint8_t*>(d.kv_stream.d_res_ikc) + off_ik;
            d.kv_stream.copy_dev_to_host(p0, T, nullptr, nullptr, sik, st);
        } else {
            nc_idx_k_cache_append(index_key, cache.ikc, p0, T, IDX_HD, st);
            if (const int rT = d.kv_stream.idx_rows_to_vram(p0, T); rT > 0) {
                nc_idx_k_cache_append(index_key, (bf16*)d.kv_stream.d_res_ikc, p0, rT, IDX_HD, st);
            }
        }
        if (!dsa_mir_kc && !d.kv_stream.hot_cache_engaged && p0 < d.kv_stream.res_cells) {
            d.kv_stream.prefix_written = std::min(d.kv_stream.res_cells, std::max(d.kv_stream.prefix_written, p0 + T));
        }
        // Serve short chats (<= kv_resident_cells) 100% out of VRAM resident cache with zero PCIe traffic!
        if (!dsa_mir_kc && !local_mir_kc && !d.kv_stream.hot_cache_engaged && p0 + T <= d.kv_stream.res_cells) {
            eff_kc = d.kv_stream.d_res_kc;
            eff_vc = d.kv_stream.d_res_vc;
        }
        if (!dsa_mir_ikc && !local_mir_ikc && d.kv_stream.idx_rows_to_vram(0, p0 + T) == p0 + T) {
            eff_ikc = (bf16*)d.kv_stream.d_res_ikc;
        }
    } else {
        nc_kv_cache_append(key, value, cache.kc, cache.vc, p0, T, ATT_HD, st, kv_type);
        nc_idx_k_cache_append(index_key, cache.ikc, p0, T, IDX_HD, st);
        if (sm120_idx_on && cache.ikc_f16) ncx::sm120::idx_append_fp16(index_key, cache.ikc_f16, p0, T, st);
    }
    const int32_t* sparse = nullptr;
    if (p0 + T > DSA_TOPK) {
        const bool did_sm120_idx = sm120_idx_on && cache.ikc_f16 != nullptr && (T == 1 || T == 4 || T == 8) &&
                                   ncx::sm120::index_topk_fp16(idx_q, idx_w, cache.ikc_f16, p0, T, DSA_TOPK, max_ctx, d_idx_topk, st);
        if (!did_sm120_idx) {
            static const bool topk_fast = !std::getenv("NCX_TOPK_FAST") || std::atoi(std::getenv("NCX_TOPK_FAST")) != 0;
            const bool det_topk = topk_fast || (p0 + T <= 8192);
            const int base_tile = idx_tile();
            int dyn_tile = base_tile;
            if (idx_scores_elems > 0 && p0 + T > 0) {
                const size_t fit = idx_scores_elems / (size_t)(p0 + T);
                dyn_tile = std::max(base_tile, (int)std::min<size_t>((size_t)T, fit));
                if (dyn_tile > base_tile && dyn_tile >= 32) dyn_tile = std::max(base_tile, dyn_tile & ~31);
            }
            // E9: wide verify windows (T = 9..32) use <= 8-row indexer/topk slices so sparse selection is 0-ULP identical to T = 1.
            if (record_hist && T > 8) dyn_tile = std::min(dyn_tile, 8);
            static const bool idx_fast = !std::getenv("NCX_IDX_FAST") || std::atoi(std::getenv("NCX_IDX_FAST")) != 0;
            const int smv = nc_device_sm_version(0);
            const bool eff_ikc_is_host = kv_stream_on && (eff_ikc == cache.ikc);
            auto run_dense_idx_range = [&](int r0, int rn) {
                for (int dt = 0; dt < rn; dt += dyn_tile) {
                    const int t0 = r0 + dt;
                    const int tc = std::min(dyn_tile, rn - dt);
                    if (record_hist && T > 8 && sm120_idx_on && cache.ikc_f16 != nullptr && (tc == 1 || tc == 4 || tc == 8) &&
                        ncx::sm120::index_topk_fp16(idx_q + (size_t)t0 * IDX_HEADS * IDX_HD,
                                                    idx_w + (size_t)t0 * IDX_HEADS,
                                                    cache.ikc_f16, p0 + t0, tc, DSA_TOPK, max_ctx,
                                                    d_idx_topk + (size_t)t0 * DSA_TOPK, st)) {
                        continue;
                    }
                    // Never issue cp.async.cg.shared.global (k_dsa_indexer_scores_fast, tc >= 32) against host-mapped sysmem;
                    // T <= 8 uses k_dsa_indexer_scores_window with plain coalesced loads (safe on host memory).
                    const bool did_fast_idx = det_topk && idx_fast && !(eff_ikc_is_host && tc > 8) &&
                        ncx::launch_dsa_indexer_scores_fast(idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, idx_w + (size_t)t0 * IDX_HEADS,
                                                            eff_ikc, d_idx_scores, p0 + t0, tc, IDX_HEADS, IDX_HD, smv, st);
                    if (!did_fast_idx) {
                        nc_dsa_indexer_topk(idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, idx_w + (size_t)t0 * IDX_HEADS, eff_ikc, d_idx_scores,
                                            d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, st, d_idx_topk_scratch,
                                            !eff_ikc_is_host && smv >= 80, det_topk);
                    }
                    if (det_topk) {
                        if (topk_fast && (T <= 8 || record_hist) && ncx::launch_topk_par(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK,
                                                                        d_idx_topk_scratch, idx_topk_scratch_words, st)) {}
                        else if (topk_fast) {
                            static const bool topk_mb = std::getenv("NCX_TOPK_MB") && std::atoi(std::getenv("NCX_TOPK_MB")) != 0;
                            const bool mb_ok = topk_mb && tc <= 4 && (p0 + t0) >= DSA_TOPK &&
                                ncx::launch_topk_det_fast_mb(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
                            if (!mb_ok) ncx::launch_topk_det_fast(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
                        } else {
                            ncx::launch_topk_det(d_idx_scores, p0 + t0 + tc, d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, DSA_TOPK, st);
                        }
                        pmark("dsa_topk");
                    }
                }
            };
            // Stride-8 exact filtered indexer + top-k (#12075): sizes tile by compact coarse/candidate footprint
            // (8x smaller than dense d_idx_scores, 2x cand_cap headroom -> 0% overflow) so 64x64 mma.sync stays active past 512K -> 1M!
            int flt_tile = 0;
            if (det_topk && idx_fast && !record_hist && !eff_ikc_is_host && p0 + T >= 131072 && idx_scores_elems > 0) {
                const size_t n_coarse = ((size_t)(p0 + T) + 7u) / 8u;
                const size_t per_row_flt = std::max<size_t>(n_coarse, 65536u);
                const size_t flt_fit = idx_scores_elems / per_row_flt;
                if (flt_fit >= 32u) {
                    const int capped = (int)std::min<size_t>((size_t)T, std::min<size_t>(512u, flt_fit));
                    flt_tile = (capped >= 64) ? (capped & ~63) : (capped & ~31);
                }
            }
            if (flt_tile >= 32) {
                for (int t0 = 0; t0 < T; t0 += flt_tile) {
                    const int tc = std::min(flt_tile, T - t0);
                    if (tc >= 32 && p0 + t0 + tc >= 131072 &&
                        ncx::launch_dsa_indexer_topk_filtered(idx_q + (size_t)t0 * IDX_HEADS * IDX_HD, idx_w + (size_t)t0 * IDX_HEADS,
                                                              eff_ikc, d_idx_scores, idx_scores_elems,
                                                              d_idx_topk + (size_t)t0 * DSA_TOPK, p0 + t0, tc, IDX_HEADS, IDX_HD, DSA_TOPK, smv, st)) {
                        ++dsa_flt_hits;
                        pmark("dsa_topk");
                        continue;
                    }
                    run_dense_idx_range(t0, tc);
                }
            } else {
                run_dense_idx_range(0, T);
            }
            if (!det_topk) ncx::launch_sort_topk_rows(d_idx_topk, T, DSA_TOPK, st);
        }
        sparse = d_idx_topk;
    }
    pmark("dsa_idx");
    if (sub_cb) { sub_cb("dsa_q", query, (size_t)T * ATT_HEADS * ATT_HD * 2); sub_cb("idx_scoresW", idx_w, (size_t)T * IDX_HEADS * 2); if (sparse) { sub_cb("idx_topk", d_idx_topk, (size_t)T * DSA_TOPK * 4); } }

    // Hot-selected-page VRAM cache/ring for --kv-resident when context exceeds res_cells (and no 1-layer VRAM mirror is active):
    // keeps active DSA top-2048 pages cached in VRAM d_res_kc/d_res_vc with zero host syncs (RAM) or selective coalesced top-K reads (E12 SSD).
    static const bool kv_hot_on = !std::getenv("NCX_KV_HOT_CACHE") || std::atoi(std::getenv("NCX_KV_HOT_CACHE")) != 0;
    auto run_hot_fetch = [&](const int32_t* topk_ptr, int tb, int p0_cur) {
        if (!d.kv_stream.ssd_spill) {
            ncx::launch_kv_hot_fetch(topk_ptr, d.kv_stream.d_remapped_topk, tb * DSA_TOPK,
                                     cache.kc, cache.vc, d.kv_stream.d_res_kc, d.kv_stream.d_res_vc, d.kv_stream.kv_rb,
                                     d.kv_stream.d_tok_to_slot, d.kv_stream.d_slot_tok, d.kv_stream.d_slot_epoch,
                                     d.kv_stream.d_miss_tok, d.kv_stream.d_miss_slot, d.kv_stream.d_hot_meta,
                                     d.kv_stream.res_cells, ncx::kKvHotSinkSlots, st);
            return;
        }
        // E12 selective top-K SSD miss fetch: plan misses on GPU, pull ONLY missed cold rows from SSD (coalesced), scatter into VRAM ring.
        ncx::launch_kv_hot_plan_only(topk_ptr, d.kv_stream.d_remapped_topk, tb * DSA_TOPK,
                                     d.kv_stream.d_tok_to_slot, d.kv_stream.d_slot_tok, d.kv_stream.d_slot_epoch,
                                     d.kv_stream.d_miss_tok, d.kv_stream.d_miss_slot, d.kv_stream.d_hot_meta,
                                     d.kv_stream.res_cells, ncx::kKvHotSinkSlots, st);
        d.kv_stream.ssd_full_scan_rows_equiv += (uint64_t)tb * (uint64_t)(p0_cur + tb);
        CK(cudaMemcpyAsync(kv_ssd_stage.h_n_misses, &d.kv_stream.d_hot_meta->n_misses, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const int n_misses = *kv_ssd_stage.h_n_misses;
        if (n_misses <= 0) return;
        CK(cudaMemcpyAsync(kv_ssd_stage.h_miss_tok, d.kv_stream.d_miss_tok, (size_t)n_misses * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const size_t kv_rb = d.kv_stream.kv_rb;
        for (int m0 = 0; m0 < n_misses; m0 += kv_ssd_stage.cap_rows) {
            const int mc = std::min(kv_ssd_stage.cap_rows, n_misses - m0);
            if (!d.kv_stream.gather_misses_into_stage(kv_ssd_stage.h_miss_tok + m0, mc, kv_ssd_stage)) {
                std::fprintf(stderr, "[kv] FATAL: E12 selective SSD gather failed (n_misses=%d m0=%d mc=%d)\n", n_misses, m0, mc);
                std::exit(5);
            }
            CK(cudaMemcpyAsync(kv_ssd_stage.d_k, kv_ssd_stage.h_k, (size_t)mc * kv_rb, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(kv_ssd_stage.d_v, kv_ssd_stage.h_v, (size_t)mc * kv_rb, cudaMemcpyHostToDevice, st));
            ncx::launch_kv_hot_scatter_staged(kv_ssd_stage.d_k, kv_ssd_stage.d_v,
                                              d.kv_stream.d_res_kc, d.kv_stream.d_res_vc,
                                              d.kv_stream.d_miss_slot + m0, mc, kv_rb, st);
            if (m0 + mc < n_misses) CK(cudaStreamSynchronize(st));
        }
    };
    const int32_t* eff_sparse = sparse;
    const bool eff_kv_is_host_pre = kv_stream_on && (eff_kc == cache.kc || eff_vc == cache.vc);
    const bool need_host_mqa_hot = !use_planar && kv_stream_on && (kv_hot_on || d.kv_stream.ssd_spill) && eff_kv_is_host_pre && d.kv_stream.hot_cache_ready &&
                                   sparse != nullptr && (d.kv_stream.hot_cache_engaged || p0 + T > d.kv_stream.res_cells);
    const int hot_eff_sink = ncx::kKvHotSinkSlots < d.kv_stream.res_cells ? ncx::kKvHotSinkSlots : 0;
    const int hot_ring_avail = need_host_mqa_hot ? std::max(DSA_TOPK, d.kv_stream.res_cells - hot_eff_sink) : 0;
    const int hot_max_t = need_host_mqa_hot ? std::min(8, std::max(1, hot_ring_avail / DSA_TOPK)) : 0;
    const bool hot_fits_one = need_host_mqa_hot && T <= hot_max_t;
    if (hot_fits_one) {
        if (!d.kv_stream.hot_cache_engaged) {
            if (d.kv_stream.prefix_written > 0) {
                ncx::launch_kv_hot_init_prefix(d.kv_stream.d_tok_to_slot, d.kv_stream.d_slot_tok,
                                               d.kv_stream.prefix_written, st);
            }
            d.kv_stream.hot_cache_engaged = true;
        }
        run_hot_fetch(sparse, T, p0);
        eff_kc = d.kv_stream.d_res_kc;
        eff_vc = d.kv_stream.d_res_vc;
        eff_sparse = d.kv_stream.d_remapped_topk;
    }

    const bool eff_kv_is_host = kv_stream_on && (eff_kc == cache.kc || eff_vc == cache.vc);
    static const bool mqa_wr = !std::getenv("NCX_MQA_WR") || std::atoi(std::getenv("NCX_MQA_WR")) != 0;
    // #12018: RDNA2 (gfx103x) one-wave dot2 Q8_0 MQA prefill (default ON; NCX_MQA_R2=0 disables).
    static const bool mqa_r2 = !std::getenv("NCX_MQA_R2") || std::atoi(std::getenv("NCX_MQA_R2")) != 0;
    const bool mqa_r2_ok = mqa_r2 && !use_planar && !eff_kv_is_host && eff_sparse == sparse && kv_type == NcKvType::Q8_0 && T > 8;
    if (use_planar) {
        const int step_p = (record_hist && T > 8) ? 8 : T;
        for (int t0 = 0; t0 < T; t0 += step_p) {
            const int tb = std::min(step_p, T - t0);
            const bool ok_p = (kv_type == NcKvType::FP8)
                ? ncx::sm120::kv_attention_fp8_planar(query + (size_t)t0 * ah_l * ATT_HD,
                                                      (const uint8_t*)cache.kc, (const uint8_t*)cache.vc,
                                                      (const float*)cache.ks, (const float*)cache.vs,
                                                      max_ctx, eff_sparse ? eff_sparse + (size_t)t0 * DSA_TOPK : nullptr,
                                                      DSA_TOPK, p0 + t0, tb,
                                                      output + (size_t)t0 * ah_l * ATT_HD, st)
                : ncx::sm120::kv_attention_q8_planar(query + (size_t)t0 * ah_l * ATT_HD,
                                                     (const int8_t*)cache.kc, (const int8_t*)cache.vc,
                                                     cache.ks, cache.vs,
                                                     max_ctx, eff_sparse ? eff_sparse + (size_t)t0 * DSA_TOPK : nullptr,
                                                     DSA_TOPK, p0 + t0, tb,
                                                     output + (size_t)t0 * ah_l * ATT_HD, st);
            if (!ok_p) {
                std::fprintf(stderr, "[ncx-sm120] FATAL: planar %s DSA attention failed (p0=%d T=%d)\n",
                             nc_kv_type_name(kv_type), p0 + t0, tb);
                std::exit(2);
            }
            ++sm120_planar_kv_attn_hits;
        }
    } else if (need_host_mqa_hot && !hot_fits_one) {
        // Sub-batch through VRAM hot-page cache whenever T exceeds ring capacity (verify windows at small --kv-resident or T>8 prefill fallback)
        if (!d.kv_stream.hot_cache_engaged) {
            if (d.kv_stream.prefix_written > 0) {
                ncx::launch_kv_hot_init_prefix(d.kv_stream.d_tok_to_slot, d.kv_stream.d_slot_tok,
                                               d.kv_stream.prefix_written, st);
            }
            d.kv_stream.hot_cache_engaged = true;
        }
        const int sub_T = hot_max_t;
        const bool sm80 = nc_device_sm_version(dev) >= 80;
        for (int t0 = 0; t0 < T; t0 += sub_T) {
            const int tb = std::min(sub_T, T - t0);
            run_hot_fetch(sparse + (size_t)t0 * DSA_TOPK, tb, p0 + t0);
            nc_mqa_attention(query + (size_t)t0 * ah_l * ATT_HD,
                             d.kv_stream.d_res_kc, d.kv_stream.d_res_vc,
                             d.kv_stream.d_remapped_topk, DSA_TOPK,
                             output + (size_t)t0 * ah_l * ATT_HD,
                             d_split_o, d_split_ml, p0 + t0, tb, ah_l, ATT_HD, st, nullptr, kv_type, sm80);
        }
    } else if (record_hist && T > 8) {
        // E9: wide verify windows tile MQA in <= 8-token chunks so split-K reduction stays 0-ULP identical to T = 1.
        const bool use_tc_mqa = !eff_kv_is_host && nc_device_sm_version(dev) >= 80;
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int tb = std::min(8, T - t0);
            const size_t need_split_slots = (size_t)tb * 32;
            if (!d_split_o || !d_split_ml || need_split_slots > split_slots_cap) {
                std::fprintf(stderr, "[ncx] FATAL: MQA wide-verify split scratch insufficient (tb=%d, cap=%zu)\n", tb, split_slots_cap);
                std::exit(2);
            }
            nc_mqa_attention(query + (size_t)t0 * ah_l * ATT_HD,
                             eff_kc, eff_vc,
                             eff_sparse ? eff_sparse + (size_t)t0 * DSA_TOPK : nullptr,
                             DSA_TOPK,
                             output + (size_t)t0 * ah_l * ATT_HD,
                             d_split_o, d_split_ml, p0 + t0, tb, ah_l, ATT_HD, st, nullptr,
                             kv_type, use_tc_mqa);
        }
    } else if (mqa_r2_ok && ncx::launch_mqa_prefill_r2_q8(query, eff_kc, eff_vc, eff_sparse, DSA_TOPK, output, p0, T, ah_l, st)) {
    } else if (!([&]() {
        static const bool mqa_wr_q8 = !std::getenv("NCX_MQA_WR_Q8") || std::atoi(std::getenv("NCX_MQA_WR_Q8")) != 0;
        if (!mqa_wr || eff_kv_is_host || T <= 8) return false;
#if defined(STRATA_USE_HIP)
        if (kv_type == NcKvType::BF16)
            return ncx::launch_mqa_prefill_whole_row(query, eff_kc, eff_vc, eff_sparse, DSA_TOPK, output, p0, T, ah_l, nc_device_sm_version(dev), 0, st);
        if (kv_type == NcKvType::Q8_0 && mqa_wr_q8)
            return ncx::launch_mqa_prefill_whole_row_q8(query, (const uint8_t*)eff_kc, (const uint8_t*)eff_vc, eff_sparse, DSA_TOPK, output, p0, T, ah_l, st);
        return false;
#else
        const int smv = nc_device_sm_version(dev);
        if (kv_type == NcKvType::Q8_0 && !mqa_wr_q8) return false;
        const int kv_fmt = (kv_type == NcKvType::BF16) ? 0 : (kv_type == NcKvType::Q8_0 ? 1 : (kv_type == NcKvType::Q4_0 ? 2 : -1));
        if (kv_fmt < 0) return false;
        static const int dense_env = std::getenv("NCX_MQA_DENSE") ? std::atoi(std::getenv("NCX_MQA_DENSE")) : -1;
        const bool dense_on = (dense_env >= 0) ? (dense_env != 0) : (smv == 75);
        if (dense_on && kv_fmt == 0 && T > 8 && ah_l == 16 && ATT_HD == 256) {
            const int mqa_done = ncx::launch_mqa_prefill_dense((void*)cb, query, (const __nv_bfloat16*)eff_kc, (const __nv_bfloat16*)eff_vc,
                                                               eff_sparse, DSA_TOPK, output, p0, T, ah_l, st);
            if (mqa_done >= T) return true;
            if (mqa_done > 0) {
                const int rem = T - mqa_done;
                if (rem <= 8) return false;
                return ncx::launch_mqa_prefill_whole_row(query + (size_t)mqa_done * ah_l * ATT_HD, eff_kc, eff_vc,
                                                         eff_sparse ? eff_sparse + (size_t)mqa_done * DSA_TOPK : nullptr,
                                                         DSA_TOPK, output + (size_t)mqa_done * ah_l * ATT_HD, p0 + mqa_done, rem, ah_l, smv, kv_fmt, st);
            }
        }
        return ncx::launch_mqa_prefill_whole_row(query, eff_kc, eff_vc, eff_sparse, DSA_TOPK, output, p0, T, ah_l, smv, kv_fmt, st);
#endif
    }())) {
        const size_t need_split_slots = (T <= 8) ? (size_t)T * 32 : ((T <= 16 && p0 + T >= 512) ? (size_t)T * 4 : (size_t)T);
        if (!d_split_o || !d_split_ml || need_split_slots > split_slots_cap) {
            std::fprintf(stderr, "[ncx] FATAL: MQA fallback split scratch insufficient (T=%d, p0=%d, pp_on=%d, need=%zu, cap=%zu, ptrs=%p/%p)\n",
                         T, p0, pp_on ? 1 : 0, need_split_slots, split_slots_cap, (void*)d_split_o, (void*)d_split_ml);
            std::exit(2);
        }
        nc_mqa_attention(query, eff_kc, eff_vc, eff_sparse, DSA_TOPK, output, d_split_o, d_split_ml, p0, T, ah_l, ATT_HD, st, nullptr,
                         kv_type, !eff_kv_is_host && nc_device_sm_version(dev) >= 80);
    }
    pmark("dsa_mqa");
    if (sub_cb) sub_cb("dsa_o", output, (size_t)T * ah_l * ATT_HD * 2);
}

void Engine::forward(const int* ids, int T) {
    if (pp_on && (T <= 8 || record_hist)) pp_end();  // decode steps / verify windows run on the captured graphs of the small scratch
    if ((T <= 8 || record_hist) && (d_tmp_kv_k || d_tmp_kv_ik)) {
        CK(cudaStreamSynchronize(st));
        release_tmp_kv_mirror();
    }
    ++promo_gen;
    if (T > (pp_on ? Tcap : Tmax) || pos + T > max_ctx) { std::fprintf(stderr, "forward: T=%d pos=%d exceeds limits (pp_on=%d Tcap=%d Tmax=%d max_ctx=%d)\n", T, pos, pp_on ? 1 : 0, Tcap, Tmax, max_ctx); std::fflush(stderr); std::exit(4); }
    const double th_fwd0 = now_s();
    static const bool fwd_time = std::getenv("NCX_FWD_TIME") != nullptr;
    static cudaEvent_t ea = nullptr, eb = nullptr;
    if (fwd_time && T == 1) { if (!ea) { cudaEventCreate(&ea); cudaEventCreate(&eb); } cudaEventRecord(ea, st); }
    if (kv_elastic && !batch_decode) {
        if (!ensure_kv_for(pos + T)) { std::fprintf(stderr, "elastic KV: out of memory growing to %d tokens\n", pos + T); std::exit(5); }
    }
    if (kv_stream_on) ensure_kv_host_for(pos + T);
    pmark("start");
    kv_ensure(pos + T);
#if !defined(STRATA_USE_HIP)
    if (tp_on() && tp_rank == 0 && tp_peer) {
        tp_drain();
        tp_ids_buf.assign(ids, ids + T);
        const bool hist = record_hist;
        tp_job = tp_w->submit([this, T, hist] {
            tp_peer->forward_tp2_worker(tp_ids_buf.data(), T, hist);
        });
    }
#endif
    if (peer) peer->begin_token(T, CLAMP);  // direct mode: the peer card runs the whole step as one graph, handshakes by mailbox
    if (stage_lb == 0) {  // a later stage: split_run_stage has filled d_streams
        embed_rows(ids, T);
        nc_embed_to_wide_streams(d_emb, d_streams, T, H, R, st);
    }
    int bi = stage_lb;
    static const int dbgp = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes: 4 = no GDP layers, 8 = no shared experts, 16 = no router/down/up of the routed branch
    static const int wstep_env = std::getenv("NCX_WIDE_STEP") ? std::atoi(std::getenv("NCX_WIDE_STEP")) : -1;
    const bool wstep_on = (wstep_env >= 0) ? (wstep_env != 0) : !pack.is_gguf;
    const bool use_wstep = !tp_on() && wstep_on && T <= 8 && R == 3 && (H & 3) == 0 && taps_dir.empty() && !tap_cb && !sub_cb && !fuse_decode_ok(T) && dbgp == 0 && !spec_on;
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
    int8_t* hip_xq = nullptr;
    float* hip_xsc = nullptr;
#if defined(STRATA_USE_HIP)
    static const bool hip_fuse_preq_env = !std::getenv("NCX_HIP_FUSE_PREQ") || std::atoi(std::getenv("NCX_HIP_FUSE_PREQ")) != 0;
    if (hip_fuse_preq_env && T <= 8 && H <= 3072 && pack.is_gguf && !sub_cb && !use_wstep && !acfg.shortcut_overlap) {
        ncx::hip_act_buf_ptrs(&hip_xq, &hip_xsc);
    }
#endif
    auto mixer_body = [&](Layer& l, bool fuse_ffn_read) {
        if ((dbgp & 4) && l.mixer == 1) return;
        const bool fpq = (!normed_ready && hip_xq != nullptr && hip_xsc != nullptr);
        if (!normed_ready) nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr, fpq ? hip_xq : nullptr, fpq ? hip_xsc : nullptr);
        bool wo_pq = false;
        if (l.mixer == 1) run_gdp(l, T, true, fpq, hip_xq ? &wo_pq : nullptr);
        else run_dsa(l.dsa, pos, T, true, fpq);
        if (rd_wait) CK(cudaStreamWaitEvent(st, ev_rd, 0));  // the routed branch has finished reading the streams
        const QLin& wo = (l.mixer == 1) ? l.gdp.wo : l.dsa.wo;
        bf16* m_in = (bf16*)(l.mixer == 1 ? d_gdp_onorm : d_dsa_o);
        if (use_wstep && fuse_ffn_read) {
            qlin(wo, m_in, T, d_mixer, wo_pq);
            ncx::launch_wide_step(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET,
                                  l.f_read, l.ffn_norm, d_ffn_in, nullptr, nullptr, nullptr, T, H, EPS, st, pack.is_gguf);
            ffn_in_ready = true;
        } else if (use_wstep && l.ffn == 0) {
            qlin(wo, m_in, T, d_mixer, wo_pq);
            pw = {d_mixer, nullptr, l.a_write, l.a_ret};
        } else {
            qlin_write(wo, m_in, T, false, l.a_write, l.a_ret, d_mixer, nullptr, wo_pq);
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
        if (fr_ && l.up) nc_rmsnorm_up_fused(d_zroute, l.latent_norm, l.up, d_routed_out, H, EPS, st);
        else if (!(dbgp & 16)) {
#if defined(STRATA_USE_HIP)
            static const bool fuse_norm_up = !std::getenv("NCX_FUSE_NORM_UP") || std::atoi(std::getenv("NCX_FUSE_NORM_UP")) != 0;
            if (fuse_norm_up && !l.up_q.is_iq() && l.up != nullptr && T <= 8 && LAT == 768) {
                nc_rmsnorm_up_fused_m(d_zroute, l.latent_norm, l.up, d_routed_out, T, H, EPS, st);
            } else
#endif
            {
                nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                if (l.up_q.is_iq()) qlin(l.up_q, d_znorm, T, d_routed_out);
                else bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
            }
        }
    };
    const bool direct_pin_ok = tier.direct_pin && T <= 8 && !pp_on && !peer && taps_dir.empty() && !sub_cb;
    const bool sm120_overlap_ok = sm120_overlap_on && T == 1 && !tier.full && !direct_pin_ok && !pp_on && !peer &&
                                  taps_dir.empty() && !sub_cb && ncx::sm120::overlap_healthy();
    if (sm120_overlap_ok) {
        bool need_refresh = sm120_overlap_dirty;
        for (char d : tab_dirty) if (d) { need_refresh = true; break; }
        if (need_refresh) refresh_sm120_overlap_tables();
    }
    auto run_layer = [&](Layer& l) {
        hts(0);
        sh_early_done = false;
        normed_ready = false;
        ffn_in_ready = false;
        // nc-fastmtp: the routed experts read the PRE-mixer residual (ShortcutMoE), so a decode window runs the mixer on a second stream
        // beside the router / host id round trip / experts / up projection (BW-big entry of the arch table; NCX_OVERLAP=0 turns it off)
        const bool ov = l.ffn == 2 && l.mixer && acfg.shortcut_overlap && st2 && T <= 8 && !prof && !sub_cb && !peer && ((!tier.full && !direct_pin_ok && !sm120_overlap_ok) || overlap_in_graphs);
        const bool defer_pool = l.ffn == 2 && !tier.full && !direct_pin_ok && !sm120_overlap_ok && pool_overlap && !ov && (T <= 8 || (!record_hist && pp_defer && pp_cls_ok("NCX_PP_DEFER") && (std::getenv("NCX_PP_DEFER") || (double)arch.vram_bytes >= 7.5 * 1073741824.0))) && taps_dir.empty() && !sub_cb && !peer;
        const bool near_res_p16 = !tier.full && !direct_pin_ok && !sm120_overlap_ok && tier.nhot_active > 0 && !pack.experts.empty() &&
                                  ((double)tier.nhot_active / (double)pack.experts.size() >= 0.98);
        const bool spec_active = spec_env_set ? spec_on : near_res_p16;
        const bool spec_tail = spec_active && ov && !tier.full && !direct_pin_ok && !sm120_overlap_ok && early_on && d_tab_all && taps_dir.empty();
#if !defined(STRATA_USE_HIP)
        static const int peer_early_env = std::getenv("NCX_PEER_EARLY") ? std::atoi(std::getenv("NCX_PEER_EARLY")) : -1;
        const bool peer_early_sw = (peer_early_env >= 0) ? (peer_early_env != 0) : (arch.sm == 75);
        static const int peer_split_env = std::getenv("NCX_PEER_EARLY_SPLIT") ? std::atoi(std::getenv("NCX_PEER_EARLY_SPLIT")) : -1;
        const bool peer_early_split = peer_early_sw && ((peer_split_env >= 0) ? (peer_split_env != 0) : (arch.sm == 75));
        const bool peer_pf_split = (arch.sm == 75);
#else
        const bool peer_early_split = false;
        const bool peer_pf_split = false;
#endif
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
            if ((pfm & 4) && li + 1 == L.size() && lm_head.q) pf_qlin(lm_head, false, (size_t)96 << 20);
            if ((pfm & 8) && li + 1 < L.size())  // the small matrices of the next layer (wo, router gate, down, up: < 8 MiB each)
                for (auto& r : L[li + 1].pf) if (r.second < ((size_t)8 << 20)) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            if ((pfm & 16) && li + 1 < L.size())
                for (auto& r : L[li + 1].pf) if (r.second >= pf_min) ncx::launch_l2_prefetch(r.first, r.second, d_pf_sink, pfb, stp);
            CK(cudaEventRecord(ev_pfj, stp));
        }
        // shortcut-MoE routed branch reads the PRE-mixer residual
        bool fr = false, dpar = false;
        if (l.ffn == 2) {
            const bool layer_ov = sm120_overlap_ok && ncx::sm120::overlap_supports_layer(l.moe_slot);
            pmark("pre");
            fr = fuse_decode_ok(T) && !(dbgp & 16);
            bool dual_done = false;
            if (fr && l.down) {  // wide read + norm + router GEMV + down GEMV in one launch (T == 1)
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
                if (!layer_ov) nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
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
                if (l.down_q.is_iq()) qlin(l.down_q, d_shortcut, T, d_latent);
                else bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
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
#if defined(STRATA_USE_HIP)
            static const bool fuse_bf16_multi = !std::getenv("NCX_FUSE_BF16_MULTI") || std::atoi(std::getenv("NCX_FUSE_BF16_MULTI")) != 0;
            if (fuse_bf16_multi && !dpar && !fr && !l.down_q.is_iq() && l.down != nullptr && T <= 8 && (H & 7) == 0 && (NEXP & 3) == 0 && (LAT & 3) == 0) {
                nc_bf16_linear_dual_f32_bf16(d_shortcut, l.gate, d_router, NEXP, l.down, d_latent, LAT, T, H, st);
                dual_done = true;
            } else
#endif
            {
                bf16_linear(d_shortcut, l.gate, d_router, T, NEXP, H);
            }
            if (!layer_ov) nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            }
            }
            pmark("moe_router");
            if (sub_cb) { sub_cb("shortcut", d_shortcut, (size_t)T * H * 2); sub_cb("router_f32", d_router, (size_t)T * NEXP * 4); sub_cb("topk_ids", d_topk_ids, (size_t)T * TOPK * 4); sub_cb("topk_wts", d_topk_wts, (size_t)T * TOPK * 4); }
            if (dpar) CK(cudaStreamWaitEvent(st, ev_db, 0));
            else if (!fr && !dual_done && !(dbgp & 16)) {
                if (l.down_q.is_iq()) qlin(l.down_q, d_shortcut, T, d_latent);
                else bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
            }
            if (peer) {
#if defined(STRATA_USE_HIP)
                if (pack.iq_experts()) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, nullptr);
                }
#endif
                peer->dispatch(l.moe_slot, T, d_topk_ids, d_topk_wts, d_latent, CLAMP, st);  // GPU1 starts now, finish() below joins it
                if (!tier.full) {
                    if ((T > 8 && peer_pf_split) || (T <= 8 && peer_early_split)) run_moe_pool(l, T, 1);
                    else run_moe_pool(l, T);
                }
                else {
#if defined(STRATA_USE_HIP)
                    if (pack.iq_experts()) {
                        const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                        ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, hip_colw2_layer_ptrs(l.moe_slot));
                    }
#endif
                    peer->run_local(l.moe_slot, T, d_topk_ids, d_latent, CLAMP, d_e8p, xs, st);
                }
            } else if (layer_ov) {
                if (!ncx::sm120::overlap_launch_layer(l.moe_slot, d_router, d_latent, d_zroute, st)) {
                    std::fprintf(stderr, "[ncx-sm120] OverlappedMoe launch failed on layer %d; falling back to pool path\n", l.moe_slot);
                    nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
                    run_moe_pool(l, T);
                }
            } else if (tier.full || direct_pin_ok) {
                static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;  // timing probes only (wrong tokens): 1 = no routed experts, 2 = no LM head
                if (!(dbg_skip & 1)) {
#if defined(STRATA_USE_HIP)
                if (pack.iq_experts()) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    ncx::set_gguf_iq_layer_codes(dm.c1, dm.c2, hip_colw2_layer_ptrs(l.moe_slot));
                }
#endif
                bool ran_sm120 = false;
                if (tier.full && sm120_v3_routed_on && (T <= 8 || (record_hist && T <= HIST_SLOTS)) && d_sm120_w1_ptrs && d_sm120_w2_ptrs &&
                    (size_t)l.moe_slot < sm120_v3_layer_ok.size() && sm120_v3_layer_ok[(size_t)l.moe_slot]) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    ran_sm120 = ncx::sm120::v3_launch_routed_experts(
                        dm.c1, dm.c2,
                        d_sm120_w1_ptrs + (size_t)l.moe_slot * NEXP,
                        d_sm120_w2_ptrs + (size_t)l.moe_slot * NEXP,
                        d_topk_ids, d_topk_wts, d_latent, T, CLAMP, d_zroute, st);
                }
                if (!ran_sm120 && tier.full && sm120_iq_on && T <= 8 && d_sm120_w1_ptrs && d_sm120_w2_ptrs &&
                    (size_t)l.moe_slot < sm120_layer_ok.size() && sm120_layer_ok[(size_t)l.moe_slot]) {
                    const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                    const bool layer_zs = sm120_zs_on && (size_t)l.moe_slot < sm120_zs_layer.size() && sm120_zs_layer[(size_t)l.moe_slot];
                    ran_sm120 = ncx::sm120::launch_routed_experts(
                        dm.c1, dm.c2,
                        d_sm120_w1_ptrs + (size_t)l.moe_slot * NEXP,
                        d_sm120_w2_ptrs + (size_t)l.moe_slot * NEXP,
                        layer_zs, d_topk_ids, d_topk_wts, d_latent, T, d_zroute, st);
                }
                if (!ran_sm120) {
                    if (!r4_extra_active && pack.iq_experts()) {
                        const auto& dm = h_tab_meta[(size_t)l.moe_slot * NEXP];
                        ncx::set_iq_host_codes(dm.c1, dm.c2);
                    } else {
                        ncx::set_iq_host_codes(0, 0);
                    }
                    if (record_hist && T > 8) {
                        // E9: wide verify chunks non-v3 routed experts in <= 8-token slices for 0-ULP parity with T = 1.
                        for (int t0 = 0; t0 < T; t0 += 8) {
                            const int tb = std::min(8, T - t0);
                            ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP,
                                                       d_topk_ids + (size_t)t0 * TOPK,
                                                       d_topk_wts + (size_t)t0 * TOPK,
                                                       d_latent + (size_t)t0 * LAT,
                                                       tb, TOPK, CLAMP, d_e8p, xs,
                                                       d_zroute + (size_t)t0 * LAT, st);
                        }
                    } else {
                        ncx::launch_routed_experts(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, d_topk_wts, d_latent, T, TOPK, CLAMP, d_e8p, xs,
                                                   d_zroute, st);
                    }
                }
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
            const bool fpq = (!ffn_in_ready && hip_xq != nullptr && hip_xsc != nullptr);
            if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr, fpq ? hip_xq : nullptr, fpq ? hip_xsc : nullptr);
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter, fpq);
            const bool fuse_dact = ((T <= 8 || record_hist) && !l.d_w2.bf && !sub_cb);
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
            const bool fpq = (!ffn_in_ready && hip_xq != nullptr && hip_xsc != nullptr);
            if (!ffn_in_ready) nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr, fpq ? hip_xq : nullptr, fpq ? hip_xsc : nullptr);
            if (!(dbgp & 8)) qlin(l.sh_w1, d_ffn_in, T, d_shared_inter, fpq);
            if (sub_cb) { sub_cb("ffn_in", d_ffn_in, (size_t)T * H * 2); sub_cb("shared_inter", d_shared_inter, (size_t)T * IDIM * 2); }
            const bool late_write = defer_pool || peer || use_wstep;  // the routed output is produced after the shared expert (or deferred via wide_step)
            if (late_write) { if (!(dbgp & 8)) qlin_act(l.sh_w2, d_shared_inter, T, d_shared_out); }
            else qlin_write(l.sh_w2, d_shared_inter, T, true, l.f_write, l.f_ret, d_shared_out, d_routed_out);
            hts(3);
            if (peer && !tier.full && T > 8 && peer_pf_split && !defer_pool) {
                run_moe_pool(l, T, 3);
                pmark("moe_experts");
            }
            if (peer && !tier.full && T <= 8 && peer_early_split && !defer_pool) {
                run_moe_pool(l, T, 3);
                run_moe_pool(l, T, 2);
                pmark("moe_experts");
            }
            if (defer_pool) {  // routed tail: the copies issued before the mixer have had the mixer + shared expert to finish
                run_moe_pool(l, T, 3);  // wait for the router ids (the mixer + shared expert are queued), classify, start the copies / CPU experts
                hts(4);
                if (T <= 8) run_moe_pool(l, T, 2);  // one launch of the resident + promoted experts after the copies, CPU experts, combine (a prefill chunk did all of it in phase 3)
                hts(5);
                pmark("moe_experts");
#if defined(STRATA_USE_HIP)
                static const bool fuse_norm_up = !std::getenv("NCX_FUSE_NORM_UP") || std::atoi(std::getenv("NCX_FUSE_NORM_UP")) != 0;
                if (fuse_norm_up && !l.up_q.is_iq() && l.up != nullptr && T <= 8 && LAT == 768) {
                    nc_rmsnorm_up_fused_m(d_zroute, l.latent_norm, l.up, d_routed_out, T, H, EPS, st);
                } else
#endif
                {
                    nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                    if (l.up_q.is_iq()) qlin(l.up_q, d_znorm, T, d_routed_out);
                    else bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
                }
                pmark("moe_norm_up");
            }
            if (peer) {
                peer->finish(l.moe_slot, T, d_topk_ids, d_topk_wts, xs, d_zroute, st);
                nc_rmsnorm_bf16(d_zroute, l.latent_norm, d_znorm, T, LAT, EPS, st);
                if (l.up_q.is_iq()) qlin(l.up_q, d_znorm, T, d_routed_out);
                else bf16_linear(d_znorm, l.up, d_routed_out, T, H, LAT);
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
    auto run_layer_tp2 = [&](Layer& l) {
#if !defined(STRATA_USE_HIP)
        if (l.ffn == 2) {
            // 1. ShortcutMoE routed branch (PRE-mixer d_streams, disjoint EP-2 ~5 experts/GPU)
            nc_wide_read_rmsnorm(d_streams, l.sc_read, l.sc_norm, d_shortcut, T, H, R, EPS, st, pack.is_gguf, nullptr);
            bf16_linear(d_shortcut, l.gate, d_router, T, NEXP, H);
            nc_moe_router_topk(d_router, l.router_bias, d_topk_ids, d_topk_wts, T, NEXP, TOPK, ROUTED_SCALE, true, st);
            if (l.down_q.is_iq()) qlin(l.down_q, d_shortcut, T, d_latent);
            else bf16_linear(d_shortcut, l.down, d_latent, T, LAT, H);
            if (tier.full) {
                { const ncx::Expert& tc = pack.experts[(size_t)l.moe_slot * NEXP]; ncx::set_iq_host_codes(tc.c1, tc.c2); }
                if (record_hist && T > 8) {
                    for (int t0 = 0; t0 < T; t0 += 8) {
                        const int tb = std::min(8, T - t0);
                        ncx::launch_expert_prep(d_latent + (size_t)t0 * LAT, tb, xs, st);
                        ncx::set_expert_rows(tb);
                        ncx::launch_expert_pairs(d_exp + (size_t)l.moe_slot * NEXP,
                                                 d_topk_ids + (size_t)t0 * TOPK, nullptr, tb * TOPK, TOPK, CLAMP, d_e8p, xs, st);
                        ncx::Tp2Comm::launch_expert_partial_sum(d_exp + (size_t)l.moe_slot * NEXP,
                                                                d_topk_ids + (size_t)t0 * TOPK,
                                                                d_topk_wts + (size_t)t0 * TOPK,
                                                                xs.y, d_tp_part_z + (size_t)t0 * LAT, tb, TOPK, st);
                    }
                } else {
                    ncx::launch_expert_prep(d_latent, T, xs, st);
                    ncx::set_expert_rows(T);
                    ncx::launch_expert_pairs(d_exp + (size_t)l.moe_slot * NEXP, d_topk_ids, nullptr, T * TOPK, TOPK, CLAMP, d_e8p, xs, st);
                    ncx::Tp2Comm::launch_expert_partial_sum(d_exp + (size_t)l.moe_slot * NEXP,
                                                            d_topk_ids, d_topk_wts, xs.y, d_tp_part_z, T, TOPK, st);
                }
            } else {
                run_moe_pool(l, T, 0);
                ncx::Tp2Comm::launch_expert_partial_sum_own(d_tp_own + (size_t)l.moe_slot * NEXP, (uint8_t)tp_rank,
                                                            d_topk_ids, d_topk_wts, xs.y, d_tp_part_z, T, TOPK, st);
            }
            // 2. Mixer branch (PRE-mixer d_streams, sharded 12 GDP heads or 8 DSA heads -> FP32 partial)
            if (l.mixer != 0) {
                nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr);
                if (l.mixer == 1) {
                    run_gdp(l, T, /*skip_wo=*/true);
                    qlin_f32(l.gdp.wo, d_gdp_onorm, T, d_tp_part_mix);
                } else {
                    run_dsa(l.dsa, pos, T, /*skip_wo=*/true);
                    qlin_f32(l.dsa.wo, d_dsa_o, T, d_tp_part_mix);
                }
                // 3. FUSED AllReduce #1: mixer [T, 3072] + routed experts [T, 768] in ONE handshake!
                tp_comm->allreduce_f32_dual_to_bf16(tp_rank, d_tp_part_mix, d_mixer, H, d_tp_part_z, d_zroute, LAT, T, st);
                nc_wide_write(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
            } else {
                tp_comm->allreduce_f32_to_bf16(tp_rank, d_tp_part_z, d_zroute, T, LAT, st);
            }
            // 4. Shared expert (sharded 2048 -> FP32 partial) + Routed Up (replicated on both GPUs)
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.sh_w1, d_ffn_in, T, d_shared_inter);
            qlin_act_f32(l.sh_w2, d_shared_inter, T, d_tp_part_ffn);
            moe_tail(l, false);
            // 5. AllReduce #2: shared expert [T, 3072] -> BF16, then combined wide write
            tp_comm->allreduce_f32_to_bf16(tp_rank, d_tp_part_ffn, d_shared_out, T, H, st);
            nc_wide_write(d_streams, d_routed_out, d_shared_out, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
            return;
        }
        // Dense FFN (l.ffn == 1) or mixer-only layer (l.ffn == 0)
        if (l.mixer != 0) {
            nc_wide_read_rmsnorm(d_streams, l.a_read, l.attn_norm, d_normed, T, H, R, EPS, st, pack.is_gguf, nullptr);
            if (l.mixer == 1) {
                run_gdp(l, T, /*skip_wo=*/true);
                qlin_f32(l.gdp.wo, d_gdp_onorm, T, d_tp_part_mix);
            } else {
                run_dsa(l.dsa, pos, T, /*skip_wo=*/true);
                qlin_f32(l.dsa.wo, d_dsa_o, T, d_tp_part_mix);
            }
            tp_comm->allreduce_f32_to_bf16(tp_rank, d_tp_part_mix, d_mixer, T, H, st);
            nc_wide_write(d_streams, d_mixer, nullptr, l.a_write, l.a_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
        }
        if (l.ffn == 1) {
            nc_wide_read_rmsnorm(d_streams, l.f_read, l.ffn_norm, d_ffn_in, T, H, R, EPS, st, pack.is_gguf, nullptr);
            qlin(l.d_w1, d_ffn_in, T, d_dense_inter);
            qlin_act_f32(l.d_w2, d_dense_inter, T, d_tp_part_ffn);
            tp_comm->allreduce_f32_to_bf16(tp_rank, d_tp_part_ffn, d_ffn_out, T, H, st);
            nc_wide_write(d_streams, d_ffn_out, nullptr, l.f_write, l.f_ret, MAX_FORGET, T, H, R, st, pack.is_gguf);
        }
#else
        (void)l;
#endif
    };
    // T <= graph_max_t decode (and E9 wide verify checkpoints T = 16, 24, 32) in FULL, direct-mapped pinned RAM, or Task 15 OverlappedMoe mode:
    // position-independent runs of layers (everything except DSA layers, whose kernels take KV position) are captured once as graphs and replayed.
    const bool graphs = use_graph && acfg.graphs && (T <= acfg.graph_max_t || (record_hist && (T == 16 || T == 24 || T == 32))) && (tier.full || direct_pin_ok || sm120_overlap_ok) && (!peer || peer->use_direct(T)) && (!tp_on() || (tier.full && T <= 32)) && taps_dir.empty() && !prof;
    auto layer_graph_ok = [&](const Layer& ly) -> bool {
        if (ly.mixer == 2) return false;
        if (tier.full || direct_pin_ok) return true;
        return sm120_overlap_ok && (ly.ffn != 2 || ncx::sm120::overlap_supports_layer(ly.moe_slot));
    };
    const int nl = stage_end();
    for (int i = stage_lb; i < nl;) {
        if (graphs && layer_graph_ok(L[(size_t)i])) {
            int j = i;
            while (j < nl && layer_graph_ok(L[(size_t)j])) ++j;
            const uint64_t key = (((uint64_t)i * 1000 + (uint64_t)j) * 128 + (uint64_t)T * 2 + (record_hist ? 1u : 0u)) | (sm120_overlap_ok ? (1ull << 61) : 0ull);
            cudaGraphExec_t ge = nullptr;
            for (auto& g : seg_graphs) if (g.first == key) ge = g.second;
            if (!ge) {
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                for (int k = i; k < j; ++k) {
                    if (tp_on()) run_layer_tp2(L[(size_t)k]);
                    else run_layer(L[(size_t)k]);
                }
                if (pf_pending) { CK(cudaStreamWaitEvent(st, ev_pfj, 0)); pf_pending = false; }
                cudaGraph_t gr = nullptr;
                CK(cudaStreamEndCapture(st, &gr));
                CK(cudaGraphInstantiate(&ge, gr, 0));
                CK(cudaGraphDestroy(gr));
                seg_graphs.emplace_back(key, ge);
            }
            if (sm120_overlap_ok) ncx::sm120::overlap_wake_all();
            CK(cudaGraphLaunch(ge, st));
            if (tp_on()) (void)cudaStreamQuery(st);  // Windows WDDM flush so both GPUs meet concurrently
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
                if (dl.down_q.is_iq()) qlin(dl.down_q, d_shortcut, T, d_latent);
                else bf16_linear(d_shortcut, dl.down, d_latent, T, LAT, H);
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
        if (tp_on()) {
            run_layer_tp2(L[(size_t)i]);
            (void)cudaStreamQuery(st);
        } else {
            run_layer(L[(size_t)i]);
        }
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
    if (split_on()) {
        if (use_wstep) flush_wstep(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);  // the streams must be complete before they leave this GPU
        if (!nxt) { pos += T; return; }
        if (split_handoff(T)) return;
        nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, pack.is_gguf, nullptr);
    } else if (use_wstep) flush_wstep(readout, final_norm, d_final_h, nullptr, nullptr, nullptr);
    else nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, pack.is_gguf, nullptr);
    pmark("lastnorm");
    pflush();
    pos += T;
#if !defined(STRATA_USE_HIP)
    if (tp_on()) {
        (void)cudaStreamQuery(st);
        if (tp_rank == 0 && tp_peer) {
            tp_drain();
            if (tp_comm && !tp_comm->healthy()) {
                std::fprintf(stderr, "[ncx-tp2] FATAL: AllReduce watchdog timeout detected\n");
                std::exit(5);
            }
        }
    }
#endif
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

// Layer split, front stage, after its blocks: the streams go to the next stage through pinned host memory and come back for the final norm. In a pipelined
// prefill (pipe_next) nothing comes back: the next stage reads this chunk while this stage reads the following one. Returns true in that case.
bool Engine::split_handoff(int T) {
    const size_t nb = (size_t)T * R * H * 4;
    const bool back = !pipe_next, hist = record_hist;
    float* h = h_hand[hand_b];
    uint16_t* fin = pipe_next ? h_fin[hand_b] : nullptr;
    hand_b ^= 1;
    CK(cudaMemcpyAsync(h, d_streams, nb, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    split_drain();  // at most one chunk is under way: the next stage has finished the previous one, so the other buffer is free again
    fin_rows = fin_under_way;
    if (fin_rows) CK(cudaMemcpyAsync(d_fin, h_fin[hand_b], (size_t)fin_rows * H * 2, cudaMemcpyHostToDevice, st));
    fin_under_way = fin ? T : 0;
    nxt_job = nxt_w->submit([this, T, h, back, fin, hist] {
        nxt->record_hist = hist;  // a verify window: every stage keeps what gdp_commit needs
        nxt->split_run_stage(T, h, back, fin);
        nxt->record_hist = false;
    });
    if (!back) { pos += T; return true; }
    split_drain();
    CK(cudaMemcpyAsync(d_streams, h, nb, cudaMemcpyHostToDevice, st));
    return false;
}

// Layer split, next stage, on its thread: the streams in, this stage's blocks, the streams out.
void Engine::split_run_stage(int T, float* h, bool back, uint16_t* fin) {
    const size_t nb = (size_t)T * R * H * 4;
    CK(cudaMemcpyAsync(d_streams, h, nb, cudaMemcpyHostToDevice, st));
    forward(nullptr, T);
    if (back) CK(cudaMemcpyAsync(h, d_streams, nb, cudaMemcpyDeviceToHost, st));
    if (fin) {
        nc_wide_read_rmsnorm(d_streams, readout, final_norm, d_final_h, T, H, R, EPS, st, false, nullptr);
        CK(cudaMemcpyAsync(fin, d_final_h, (size_t)T * H * 2, cudaMemcpyDeviceToHost, st));
    }
    CK(cudaStreamSynchronize(st));
}

// Layer split, after a verify window: the next stage keeps the first `rows` rows too (its next job sees the committed state).
void Engine::split_commit(int rows, int new_pos) {
    Engine* n = nxt;
    nxt_job = nxt_w->submit([n, rows, new_pos] {
        ncx::launch_gdp_commit(n->mtp.d_gdp_commit, n->mtp.n_gdp_commit, rows, GDP_HEADS, -1e30f, n->st);
        n->pos = new_pos;
    });
}

// TP=2 Rank 1 worker forward: runs on dev1 via tp_w thread concurrently with Rank 0
void Engine::forward_tp2_worker(const int* ids, int T, bool hist) {
    record_hist = hist;
    forward(ids, T);
    record_hist = false;
    (void)cudaStreamQuery(st);
}

// TP=2 speculative verify commit: Rank 1 commits its 12 GDP heads in lockstep with Rank 0
void Engine::tp_commit(int rows, int new_pos) {
    if (!tp_peer) return;
    tp_drain();
    Engine* p = tp_peer;
    tp_job = tp_w->submit([p, rows, new_pos] {
        ncx::launch_gdp_commit(p->mtp.d_gdp_commit, p->mtp.n_gdp_commit, rows, p->gdp_heads(), -1e30f, p->st);
        p->pos = new_pos;
        (void)cudaStreamQuery(p->st);
    });
}

// logits of final-hidden rows [row0, row0+n) -> d_logits [n, VOCAB]
void Engine::logits(int row0, int n) {
    static const int dbg_skip = std::getenv("NCX_DBG_SKIP") ? std::atoi(std::getenv("NCX_DBG_SKIP")) : 0;
    if ((dbg_skip & 2) && n == 1) return;
#if !defined(STRATA_USE_HIP)
    if (tp_on() && tp_rank == 0 && tp_peer && tp_comm) {
        const int n0 = VOCAB / 2;
        const int n1 = VOCAB - n0;
        const bool use_p2p = tp_comm->is_p2p();
        const int chunk_cap = std::max(1, std::min(logit_rows, 16));
        for (int o = 0; o < n; o += chunk_cap) {
            const int m = std::min(chunk_cap, n - o);
            const int rbase = row0 + o;
            float* dst_full = d_logits + (size_t)o * VOCAB;
            tp_drain();
            Engine* p = tp_peer;
            tp_job = tp_w->submit([p, rbase, m, n1, use_p2p] {
                p->qlin_f32(p->lm_head, p->d_final_h + (size_t)rbase * H, m, p->d_logits);
                if (!use_p2p) {
                    const size_t need = (size_t)m * (size_t)n1;
                    if (need > p->h_tp_logits_cap) {
                        if (p->h_tp_logits) cudaFreeHost(p->h_tp_logits);
                        p->h_tp_logits_cap = (size_t)16 * (size_t)n1;
                        CK(cudaHostAlloc((void**)&p->h_tp_logits, p->h_tp_logits_cap * sizeof(float), cudaHostAllocPortable));
                    }
                    CK(cudaMemcpyAsync(p->h_tp_logits, p->d_logits, need * sizeof(float), cudaMemcpyDeviceToHost, p->st));
                }
                CK(cudaEventRecord(p->ev_tp_head, p->st));
                (void)cudaStreamQuery(p->st);
            });
            qlin_f32(lm_head_lo, d_final_h + (size_t)rbase * H, m, dst_full);
            for (int r = m - 1; r >= 1; --r) {
                CK(cudaMemcpyAsync(dst_full + (size_t)r * VOCAB, dst_full + (size_t)r * n0,
                                   (size_t)n0 * sizeof(float), cudaMemcpyDeviceToDevice, st));
            }
            tp_drain();
            CK(cudaStreamWaitEvent(st, p->ev_tp_head, 0));
            const size_t hi_rb = (size_t)n1 * sizeof(float);
            if (use_p2p) {
                for (int r = 0; r < m; ++r) {
                    CK(cudaMemcpyPeerAsync(dst_full + (size_t)r * VOCAB + n0, dev,
                                           p->d_logits + (size_t)r * n1, p->dev, hi_rb, st));
                }
            } else {
                for (int r = 0; r < m; ++r) {
                    CK(cudaMemcpyAsync(dst_full + (size_t)r * VOCAB + n0,
                                       p->h_tp_logits + (size_t)r * n1, hi_rb, cudaMemcpyHostToDevice, st));
                }
            }
            tp_comm->note_head_split_call();
        }
        return;
    }
    if (peer && peer->head_split_on() && n >= 1 && n <= ncx::PeerExperts::kHeadMaxM) {
        const bf16* x = d_final_h + (size_t)row0 * H;
        peer->head_launch(x, n, /*do_argmax=*/false, st);
        qlin_f32(lm_head_lo, x, n, d_logits);
        peer->head_finish_logits(n, d_logits, VOCAB, st);
        if (peer_head_check_rem > 0) {
            --peer_head_check_rem;
            std::vector<float> h_split((size_t)n * VOCAB), h_ref((size_t)n * VOCAB);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h_split.data(), d_logits, h_split.size() * 4, cudaMemcpyDeviceToHost));
            qlin_f32(lm_head, x, n, d_logits);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h_ref.data(), d_logits, h_ref.size() * 4, cudaMemcpyDeviceToHost));
            float max_diff = 0.f;
            bool am_ok = true;
            for (int r = 0; r < n; ++r) {
                int a0 = 0, a1 = 0;
                for (int j = 0; j < VOCAB; ++j) {
                    const float vs = h_split[(size_t)r * VOCAB + j];
                    const float vr = h_ref[(size_t)r * VOCAB + j];
                    const float d = std::fabs(vs - vr);
                    if (d > max_diff) max_diff = d;
                    if (vs > h_split[(size_t)r * VOCAB + a0]) a0 = j;
                    if (vr > h_ref[(size_t)r * VOCAB + a1]) a1 = j;
                }
                if (a0 != a1) am_ok = false;
            }
            CK(cudaMemcpy(d_logits, h_split.data(), h_split.size() * 4, cudaMemcpyHostToDevice));
            std::fprintf(stderr, "[ncx] peer-head-split check (logits n=%d): max_abs_diff=%.6g argmax_match=%s\n",
                         n, max_diff, am_ok ? "OK" : "MISMATCH");
        }
        return;
    }
#endif
    qlin_f32(lm_head, d_final_h + (size_t)row0 * H, n, d_logits);
#if !defined(STRATA_USE_HIP)
    if (head_choice.active) {
        float* input = head_loras.input_buffer(n);
        if (input) nc_bf16_to_f32(d_final_h + (size_t)row0 * H, input, n * H, st);
        if (!head_loras.apply(head_choice, input, n, d_logits, cb)) {
            std::fprintf(stderr, "ncx: output LoRA projection failed\n");
            std::exit(2);
        }
    }
#endif
}
void Engine::logits_argmax(int row0, int n, int* out) {
    if (!d_amax_id) { d_amax_id = dalloc<int32_t>(64); d_amax_val = dalloc<float>(64); }
#if !defined(STRATA_USE_HIP)
    if (tp_on() && tp_rank == 0 && tp_peer && tp_comm) {
        const int n0 = VOCAB / 2;
        const int n1 = VOCAB - n0;
        const int chunk_cap = std::max(1, std::min(logit_rows, 16));
        for (int o = 0; o < n; o += chunk_cap) {
            const int m = std::min(chunk_cap, n - o);
            const int rbase = row0 + o;
            tp_drain();
            Engine* p = tp_peer;
            tp_job = tp_w->submit([p, rbase, m, n1] {
                if (p->lm_head.is_iq() && !p->lm_head.bf && m > 8) {
                    ncx::launch_gemv_iq_f32(p->lm_head.code, p->lm_head.raw, p->d_final_h + (size_t)rbase * H, m, p->lm_head.N, p->lm_head.K, p->d_logits, p->st);
                } else {
                    p->qlin_f32(p->lm_head, p->d_final_h + (size_t)rbase * H, m, p->d_logits);
                }
                for (int i = 0; i < m; ++i) {
                    nc_argmax_f32(p->d_logits + (size_t)i * n1, n1, p->d_amax_id + i, p->d_amax_val + i, p->st);
                }
                CK(cudaMemcpyAsync(p->h_tp_amax_id, p->d_amax_id, (size_t)m * 4, cudaMemcpyDeviceToHost, p->st));
                CK(cudaMemcpyAsync(p->h_tp_amax_val, p->d_amax_val, (size_t)m * 4, cudaMemcpyDeviceToHost, p->st));
                CK(cudaStreamSynchronize(p->st));
            });
            const bf16* x = d_final_h + (size_t)rbase * H;
            if (lm_head_lo.is_iq() && !lm_head_lo.bf && m > 8) {
                ncx::launch_gemv_iq_f32(lm_head_lo.code, lm_head_lo.raw, x, m, lm_head_lo.N, lm_head_lo.K, d_logits, st);
            } else {
                qlin_f32(lm_head_lo, x, m, d_logits);
            }
            for (int i = 0; i < m; ++i) {
                nc_argmax_f32(d_logits + (size_t)i * n0, n0, d_amax_id + i, d_amax_val + i, st);
            }
            int32_t id0[16] = {};
            float val0[16] = {};
            CK(cudaMemcpyAsync(id0, d_amax_id, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(val0, d_amax_val, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            tp_drain();
            for (int i = 0; i < m; ++i) {
                const int id1 = (int)p->h_tp_amax_id[i] + n0;
                const float v1 = p->h_tp_amax_val[i];
                out[o + i] = (v1 > val0[i]) ? id1 : (int)id0[i];
            }
            tp_comm->note_head_split_call();
        }
        return;
    }
    if (peer && peer->head_split_on()) {
        const int chunk_cap = std::max(1, std::min(std::min(logit_rows, 16), ncx::PeerExperts::kHeadMaxM));
        const int n0 = peer->head_n_start();
        for (int o = 0; o < n; o += chunk_cap) {
            const int m = std::min(chunk_cap, n - o);
            const bf16* x = d_final_h + (size_t)(row0 + o) * H;
            peer->head_launch(x, m, /*do_argmax=*/true, st);
            if (lm_head_lo.is_iq() && !lm_head_lo.bf && m > 8) {
                ncx::launch_gemv_iq_f32(lm_head_lo.code, lm_head_lo.raw, x, m, lm_head_lo.N, lm_head_lo.K, d_logits, st);
            } else {
                qlin_f32(lm_head_lo, x, m, d_logits);
            }
            for (int i = 0; i < m; ++i) {
                nc_argmax_f32(d_logits + (size_t)i * n0, n0, d_amax_id + i, d_amax_val + i, st);
            }
            int32_t id0[16] = {}, id1[16] = {};
            float val0[16] = {}, val1[16] = {};
            CK(cudaMemcpyAsync(id0, d_amax_id, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(val0, d_amax_val, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            peer->head_finish_argmax(m, id1, val1);
            for (int i = 0; i < m; ++i) {
                out[o + i] = (val1[i] > val0[i]) ? (int)id1[i] : (int)id0[i];
            }
            if (peer_head_check_rem > 0) {
                --peer_head_check_rem;
                qlin_f32(lm_head, x, m, d_logits);
                int ref_out[16] = {};
                argmax_rows(m, ref_out);
                bool ok = true;
                for (int i = 0; i < m; ++i) if (ref_out[i] != out[o + i]) ok = false;
                std::fprintf(stderr, "[ncx] peer-head-split check (argmax m=%d): %s\n", m, ok ? "OK (0 diff)" : "MISMATCH");
            }
        }
        return;
    }
    const int chunk_cap = (lm_head.is_iq() && !lm_head.bf) ? std::max(1, std::min(logit_rows, 16)) : std::max(1, std::min(logit_rows, 8));
#else
    const int chunk_cap = std::max(1, std::min(logit_rows, 8));
#endif
    for (int o = 0; o < n; o += chunk_cap) {
        const int m = std::min(chunk_cap, n - o);
#if defined(STRATA_USE_HIP)
        if (lm_head.is_iq() && m >= 1 && m <= 8 &&
            ncx::launch_gemv_iq_argmax_hip(lm_head.code, lm_head.raw, d_final_h + (size_t)(row0 + o) * H, m, lm_head.N, lm_head.K, d_logits, d_amax_id, d_amax_val, st)) {
            int32_t r[8] = {};
            CK(cudaMemcpyAsync(r, d_amax_id, (size_t)m * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            for (int i = 0; i < m; ++i) out[o + i] = (int)r[i];
            continue;
        }
#elif !defined(STRATA_USE_HIP)
        if (!head_choice.active && lm_head.is_iq() && !lm_head.bf && m > 8) {
            ncx::launch_gemv_iq_f32(lm_head.code, lm_head.raw, d_final_h + (size_t)(row0 + o) * H, m, lm_head.N, lm_head.K, d_logits, st);
            argmax_rows(m, out + o);
            continue;
        }
#endif
        logits(row0 + o, m);
        argmax_rows(m, out + o);
    }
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

static int ncx_main_impl(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx s5check|run|golden|dumptaps --model PACK ...\n       ncx serve|plan --model PACK [--parallel 1..4 --kv bf16 --engine-builder] [--kv-grow|--no-kv-grow (serial only)]\n"); return 1; }
    {   // host wake-up policy of the per-layer router sync (NCX_SCHED=auto|spin|yield|block; spin measured no faster on the 3090 box)
        const char* sv = std::getenv("NCX_SCHED");
        const std::string sm = sv ? sv : "auto";
        unsigned fl = cudaDeviceScheduleAuto;
        if (sm == "spin") fl = cudaDeviceScheduleSpin; else if (sm == "yield") fl = cudaDeviceScheduleYield; else if (sm == "block") fl = cudaDeviceScheduleBlockingSync;
        cudaSetDeviceFlags(fl);
    }
    int cpu_experts_arg = -1, prefix_cache_arg = 1, max_ckpts_arg = 12;
    bool conv_cache_reserve_arg = false;
    int conv_cache_mib_arg = -1, conv_cache_slots_arg = 12, conv_cache_min_tokens_arg = 1024;  // P09: -1 = auto (40% of free RAM up to 8 GiB, smaller on UMA); --conversation-cache-mib 0 disables
    std::string predict_arg;
#if !defined(STRATA_USE_HIP)
    strata::cuda::HeadLoRA::Files head_files;
#endif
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
    bool kv_arg_set = false, kv_arg_bad = false, use_engine_builder = false, plan_json_cli = false;
    bool parallel_bad = false, vram_cap_bad = false, plan_total_bad = false, reserve_mib_bad = false;
    int parallel_raw = 1;
    NcKvType kv_arg = NcKvType::BF16;
    int gpus_arg = -1, slots = 1;
    int gen = 0, max_prompts = 1 << 30, ctx = 8192, tmax = -1, first = 0;
    int kv_resident_cli = -1, kv_grow_cli = -1;
    bool tmax_arg_set = false;
    double vram_cap = 0, ram_gib_arg = -1, plan_total = 0, vram_cap1 = 0, peer_share0_arg = -1;
    int peer_dev_arg = -1;
    bool peer_staged_arg = false;
    const char* pool_env = std::getenv("NCX_PEER_POOL");
    bool peer_pool_arg = pool_env && std::strcmp(pool_env, "1") == 0;
    int split_k = 0, split_dev = 1;
    bool split_dev_explicit = false;
    double split_vram_gib = 0;
    int tp_arg = -1;  // -1 = auto (enabled on matched 2-GPU CUDA), 1 = force 1-GPU / disable TP, 2 = force TP=2
    int tp_dev = 1;
    bool tp_dev_explicit = false;
    bool tp_staged_arg = false;
    bool tp_explicit = false;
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
            } else if (i + 1 < argc && argv[i + 1][0] != '-') {
                kv_arg_bad = true;
                ++i;
            } else {
                info_kv = true;
            }
        }
        else if (a == "--engine-builder") use_engine_builder = true;
        else if (a == "--json") plan_json_cli = true;
        else if (a == "--parallel" || a == "--batch") {
            const auto n = nx();
            bool digits = !n.empty();
            for (char c : n) if (c < '0' || c > '9') digits = false;
            parallel_raw = digits ? std::atoi(n.c_str()) : 0;
            if (!digits || parallel_raw < 1 || parallel_raw > NCX_MAX_SLOTS) {
                parallel_bad = true;
            } else {
                slots = parallel_raw;
            }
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
        else if (a == "--conversation-cache-reserve") conv_cache_reserve_arg = true;  // take the parked K/V's RAM once at start, pinned
        else if (a == "--conversation-cache-slots") conv_cache_slots_arg = std::atoi(nx().c_str());
        else if (a == "--conversation-cache-min-tokens") conv_cache_min_tokens_arg = std::atoi(nx().c_str());
        else if (a == "--vision") vision_pack = nx();
        else if (a == "--vision-mode") vision_mode = nx();
        else if (a == "--head-lora" || a == "--head-loras") {
#if defined(STRATA_USE_HIP)
            refuse_head_lora("--head-lora requires CUDA");
            return 2;
#else
            if (cmd != "serve" || !head_files.append(nx(), a == "--head-loras")) {
                refuse_head_lora("with --serve use --head-lora FILE repeatedly or one --head-loras A,B (max 8), not both");
                return 2;
            }
#endif
        }
        else if (a == "--image") image_path = nx();
        else if (a == "--ids-file") ids_file = nx();
        else if (a == "--taps") taps = nx();
        else if (a == "--max-prompts") max_prompts = std::atoi(nx().c_str());
        else if (a == "--first-prompt") first = std::atoi(nx().c_str());
        else if (a == "--ctx") ctx = std::atoi(nx().c_str());
        else if (a == "--kv-resident") kv_resident_cli = std::atoi(nx().c_str());
        else if (a == "--kv-grow") kv_grow_cli = 1;
        else if (a == "--no-kv-grow") kv_grow_cli = 0;
        else if (a == "--tmax") { tmax = std::atoi(nx().c_str()); tmax_arg_set = true; }
        else if (a == "--vram-gib") {
            const std::string vs = nx();
            char* end = nullptr;
            const double v = std::strtod(vs.c_str(), &end);
            if (vs.empty() || end == vs.c_str() || *end != '\0' || !std::isfinite(v) || v <= 0.0) {
                vram_cap_bad = true;
                vram_cap = std::atof(vs.c_str());
            } else {
                vram_cap = v;
            }
        }
        else if (a == "--gpu-total-gib") {
            const std::string ps = nx();
            char* end = nullptr;
            const double v = std::strtod(ps.c_str(), &end);
            if (ps.empty() || end == ps.c_str() || *end != '\0' || !std::isfinite(v) || v <= 0.0) {
                plan_total_bad = true;
                plan_total = std::atof(ps.c_str());
            } else {
                plan_total = v;
            }
        }
        else if (a == "--ram-gib") ram_gib_arg = std::atof(nx().c_str());
        else if (a == "--vram-reserve-mib") {
            const std::string rs = nx();
            char* end = nullptr;
            const double v = std::strtod(rs.c_str(), &end);
            if (rs.empty() || end == rs.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0) {
                reserve_mib_bad = true;
                g_vram_reserve_mib = std::atof(rs.c_str());
            } else {
                g_vram_reserve_mib = v;
            }
        }
        else if (a == "--vram-reserve") {
            const std::string rs = nx();
            char* end = nullptr;
            const double v = std::strtod(rs.c_str(), &end);
            if (rs.empty() || end == rs.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0) {
                reserve_mib_bad = true;
                g_vram_reserve_mib = std::atof(rs.c_str()) * 1024.0;
            } else {
                g_vram_reserve_mib = v * 1024.0;
            }
        }
        else if (a == "--predict") predict_arg = nx();
        else if (a == "--spec") spec_arg = std::atoi(nx().c_str());
        else if (a == "--no-mtp") no_mtp_arg = true;
        else if (a == "--no-look") no_look_arg = true;
        else if (a == "--no-pred") no_pred_arg = true;
        else if (a == "--peer-device") peer_dev_arg = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_dev_arg = -2;
        else if (a == "--peer-pool") peer_pool_arg = true;
        else if (a == "--peer-staged") peer_staged_arg = true;
        else if (a == "--peer-share0") peer_share0_arg = std::atof(nx().c_str());
        else if (a == "--vram-gib1") vram_cap1 = std::atof(nx().c_str());
        else if (a == "--layer-split") { split_k = std::atoi(nx().c_str()); if (split_k < 1) { std::fprintf(stderr, "--layer-split takes the number of blocks on the first GPU\n"); return 2; } }
        else if (a == "--split-device") { split_dev = std::atoi(nx().c_str()); split_dev_explicit = true; }
        else if (a == "--split-vram-gib") split_vram_gib = std::atof(nx().c_str());
        else if (a == "--tp") {
            std::string tv = nx();
            tp_explicit = true;
            if (tv == "auto") tp_arg = -1;
            else if (tv == "1" || tv == "off" || tv == "0") tp_arg = 1;
            else if (tv == "2") tp_arg = 2;
            else { std::fprintf(stderr, "--tp expects auto|1|2 (got '%s')\n", tv.c_str()); return 2; }
        }
        else if (a == "--tp-device") { tp_dev = std::atoi(nx().c_str()); tp_dev_explicit = true; }
        else if (a == "--tp-staged") tp_staged_arg = true;
    }
    const int kv_grow_raw = kv_grow_cli;
    const bool emit_probe_json = (cmd == "plan" && use_engine_builder && plan_json_cli);
    auto make_base_probe = [&]() -> ncx::EngineProbeV1Input {
        ncx::EngineProbeV1Input pr{};
#if defined(STRATA_USE_HIP)
        pr.backend = "hip";
#else
        pr.backend = "cuda";
#endif
        pr.engine_version = NCX_VERSION;
        pr.model_pack = model;
        pr.context_tokens = std::max(1, ctx);
        pr.requested_sequences = std::max(1, parallel_bad ? parallel_raw : slots);
        pr.kv_format = Engine::to_plan_kv(kv_arg_set ? kv_arg : parse_kv_type());
        if (kv_grow_raw >= 0) { pr.has_kv_grow = true; pr.kv_grow = (kv_grow_raw > 0); }
        if (tmax > 0) { pr.has_prefill_chunk = true; pr.prefill_chunk = tmax; }
        pr.vision_mode = ncx::normalize_vision_mode(vision_mode, !vision_pack.empty());
        if (!dmtp_path.empty()) { pr.drafter = "dmtp5"; pr.drafter_selected = "mtp"; }
        else if (!predict_arg.empty()) { pr.drafter = "predict"; pr.drafter_selected = "none"; }
        else if (spec_arg > 0) { pr.drafter = "spec"; pr.drafter_selected = "none"; }
        else { pr.drafter = "none"; pr.drafter_selected = "none"; }
        if (!vram_cap_bad && std::isfinite(vram_cap) && vram_cap > 0.0) { pr.has_vram_budget_gib = true; pr.vram_budget_gib = vram_cap; }
        if (!plan_total_bad && std::isfinite(plan_total) && plan_total > 0.0) { pr.has_gpu_total_gib = true; pr.gpu_total_gib = plan_total; }
        if (!reserve_mib_bad && std::isfinite(g_vram_reserve_mib) && g_vram_reserve_mib >= 0.0 && g_vram_reserve_mib <= 1e9) {
            pr.has_vram_reserve_mib = true;
            pr.vram_reserve_mib = (int)std::llround(g_vram_reserve_mib);
        }
        pr.vision_resolved_mode = vision_pack.empty() ? "off" : "rejected";
        pr.vision_supported_in_builder = false;
        pr.quality_mode = (pr.kv_format == ncx::KvFormatId::q4_0 || pr.kv_format == ncx::KvFormatId::fp8) ? "approx" : "bounded";
        return pr;
    };
    auto reject_probe_json = [&](const ncx::Rejection& rej) -> int {
        auto pr = make_base_probe();
        pr.feasible = false;
        pr.rejection = rej;
        pr.kv_placement_known = false;
        pr.limiting_factor = ncx::infer_limiting_factor(false, rej, false, false);
        if (!vision_pack.empty() && std::strcmp(ncx::normalize_rejection_code(rej.code), "vision_unsupported_in_engine_builder") == 0)
            pr.vision_rejection_reason = rej.message ? rej.message : "";
        if (std::strcmp(ncx::normalize_rejection_code(rej.code), "drafter_unsupported_in_engine_builder") == 0)
            pr.drafter_rejection_reason = rej.message ? rej.message : "";
        std::printf("%s\n", ncx::format_engine_probe_v1_json(pr).c_str());
        return 2;
    };
    if (parallel_bad) {
        if (emit_probe_json) {
            return reject_probe_json({"parallel_exceeds_max_sequences", "NCX --parallel expects 1 to 4 requests", "schedule"});
        }
        std::fprintf(stderr, "ncx: --parallel expects 1 to %d requests\n", NCX_MAX_SLOTS);
        return 2;
    }
    if (split_k > 0) {
        const char* no = (cmd != "serve" && cmd != "bench" && cmd != "spec2" && cmd != "run") ? "another command than serve/bench/spec2/run" : peer_dev_arg != -1 ? "--peer-device" : !vision_pack.empty() ? "--vision"
                       : conv_cache_mib_arg > 0 ? "--conversation-cache-mib" : nullptr;
#if defined(STRATA_USE_HIP)
        no = "the HIP build";
#endif
        if (no) {
            if (emit_probe_json) {
                return reject_probe_json({"backend_unsupported", "NCX --engine-builder requires a single GPU without multi-GPU routing", "topology"});
            }
            std::fprintf(stderr, "--layer-split does not support %s\n", no);
            return 2;
        }
    }
    int req_gpu_count = 0;
    if (!gpu_ids_arg.empty() || gpus_arg > 0) {
        std::vector<int> req_ids = gpu_ids_arg.empty() ? std::vector<int>{} : parse_ids(gpu_ids_arg);
        req_gpu_count = std::max(gpus_arg, (int)req_ids.size());
        if (req_gpu_count > 2) {
            if (emit_probe_json) {
                return reject_probe_json({"backend_unsupported", "NCX --engine-builder requires a single GPU without multi-GPU routing", "backend"});
            }
            std::fprintf(stderr,
                         "[ncx] error: --gpus %d / --gpu-ids '%s' requests %d GPUs, but the ncx runtime supports 1-2 GPUs "
                         "(--peer-auto / --peer-device / --peer-pool). Select 1-2 GPUs via CUDA_VISIBLE_DEVICES and --peer-auto.\n",
                         gpus_arg, gpu_ids_arg.c_str(), req_gpu_count);
            return 2;
        }
        if (req_gpu_count == 1 && !tp_explicit) tp_arg = 1;  // --gpus 1 pins single-GPU execution
        if (req_gpu_count == 2 && peer_dev_arg == -1 && split_k == 0) {  // --layer-split picks the second card itself
            if (req_ids.size() == 2 && req_ids[0] == 0) tp_dev = req_ids[1];
            if (tp_arg == 1 || !vision_pack.empty()) {
                if (req_ids.size() == 2 && req_ids[0] == 0) peer_dev_arg = req_ids[1];
                else peer_dev_arg = -2;
            }
        }
    }
    const ncx::MultiGpuRequestFlags mgpu_flags{
        req_gpu_count, gpus_arg, peer_dev_arg, peer_pool_arg, peer_staged_arg,
        peer_share0_arg, vram_cap1, split_k, split_dev_explicit, split_vram_gib,
        tp_arg, tp_dev_explicit, tp_staged_arg};
    // Reject a requested peer/split/tp/multi-GPU before auto discovery can collapse it to a single device.
    if ((slots > 1 || use_engine_builder) &&
        (peer_dev_arg != -1 || peer_pool_arg || split_k > 0 || tp_arg == 2 || req_gpu_count > 1)) {
        if (emit_probe_json) {
            return reject_probe_json({"backend_unsupported", "NCX parallel and EngineBuilder modes require a single GPU without multi-GPU routing", "backend"});
        }
        std::fprintf(stderr, "ncx: parallel and EngineBuilder modes require a single GPU without multi-GPU routing\n");
        return 2;
    }
    // E13 TP=2 auto-selection on matched 2-GPU CUDA (0 user env vars), with automatic fallback to peer on asymmetric GPUs
    bool use_tp2 = false;
#if !defined(STRATA_USE_HIP)
    {
        const bool cmd_tp_ok = (cmd == "serve" || cmd == "bench" || cmd == "spec2" || cmd == "spec" || cmd == "run" || cmd == "gen" || cmd == "golden" || cmd == "longctx" || cmd == "ident2");
        const bool env_tp_off = std::getenv("NCX_TP_AUTO") && std::atoi(std::getenv("NCX_TP_AUTO")) == 0;
        const bool user_wants_multi = (tp_arg == 2) || (tp_explicit && tp_arg == -1) || (gpus_arg == 2);
        const bool peer_or_split_explicit = (peer_dev_arg >= 0) || peer_pool_arg || (split_k > 0);
        if (cmd_tp_ok && slots <= 1 && !use_engine_builder && !peer_or_split_explicit && vision_pack.empty() && tp_arg != 1 && (!env_tp_off || user_wants_multi)) {
            int nd = 0;
            if (cudaGetDeviceCount(&nd) == cudaSuccess && nd >= 2 && tp_dev >= 0 && tp_dev < nd && tp_dev != 0) {
                ncx::ArchInfo a0, a1;
                if (ncx::detect_arch(0, a0) && ncx::detect_arch(tp_dev, a1)) {
                    const double v0 = (vram_cap > 0) ? std::min(vram_cap * 1073741824.0, (double)a0.vram_bytes) : (double)a0.vram_bytes;
                    const double v1 = (vram_cap1 > 0) ? std::min(vram_cap1 * 1073741824.0, (double)a1.vram_bytes) : (double)a1.vram_bytes;
                    const double vratio = (std::max(v0, v1) > 0) ? (std::min(v0, v1) / std::max(v0, v1)) : 0.0;
                    const bool matched = (a0.cls == a1.cls) && (vratio >= 0.85) && !a0.integrated && !a1.integrated;
                    if (matched) {
                        use_tp2 = true;
                        peer_dev_arg = -1;  // TP=2 supersedes --peer-auto on matched GPUs
                        std::fprintf(stderr, "[ncx-tp2] %s TP=2 on matched dual-GPU CUDA (dev0 %s %.1f GiB + dev%d %s %.1f GiB)\n",
                                     tp_arg == 2 ? "enabled" : "auto-enabled",
                                     a0.name.c_str(), v0 / 1073741824.0, tp_dev, a1.name.c_str(), v1 / 1073741824.0);
                    } else if (user_wants_multi || peer_dev_arg == -2) {
                        std::fprintf(stderr, "[ncx-tp2] asymmetric dual-GPU detected (dev0 %s %.1f GiB vs dev%d %s %.1f GiB, ratio=%.2f); falling back automatically to --peer-device %d\n",
                                     a0.name.c_str(), v0 / 1073741824.0, tp_dev, a1.name.c_str(), v1 / 1073741824.0, vratio, tp_dev);
                        peer_dev_arg = tp_dev;
                    }
                }
            } else if (tp_arg == 2) {
                std::fprintf(stderr, "[ncx-tp2] --tp 2 requested but %d CUDA device(s) visible; running single-GPU\n", nd);
            }
        }
        // #12887 / #12880: when --vision is enabled (default in Strata) on 2+ CUDA GPUs (>= 36 GiB combined,
        // e.g. 2x Quadro P6000 48 GB or 2x/3x RTX 3090) and single-GPU was not pinned (--gpus 1 / --tp 1),
        // TP=2 is skipped for vision, so auto-enable --peer-device (which auto-switches EP-2 -> PEER-POOL
        // if full experts do not fit) instead of leaving helper GPUs completely empty.
        if (cmd_tp_ok && slots <= 1 && !use_engine_builder && !peer_or_split_explicit && !vision_pack.empty() && tp_arg != 1 && gpus_arg != 1 && !use_tp2 && peer_dev_arg == -1) {
            int nd = 0;
            if (cudaGetDeviceCount(&nd) == cudaSuccess && nd >= 2 && tp_dev >= 0 && tp_dev < nd && tp_dev != 0) {
                ncx::ArchInfo a0, a1;
                if (ncx::detect_arch(0, a0) && ncx::detect_arch(tp_dev, a1) && !a0.integrated && !a1.integrated) {
                    const double v0 = (vram_cap > 0) ? std::min(vram_cap * 1073741824.0, (double)a0.vram_bytes) : (double)a0.vram_bytes;
                    const double v1 = (vram_cap1 > 0) ? std::min(vram_cap1 * 1073741824.0, (double)a1.vram_bytes) : (double)a1.vram_bytes;
                    const double sum_gib = (v0 + v1) / 1073741824.0;
                    if (user_wants_multi || sum_gib >= 36.0) {
                        peer_dev_arg = tp_dev;
                        std::fprintf(stderr, "[ncx] auto-enabled --peer-device %d with --vision (dev0 %s %.1f GiB + dev%d %s %.1f GiB = %.1f GiB)\n",
                                     tp_dev, a0.name.c_str(), v0 / 1073741824.0, tp_dev, a1.name.c_str(), v1 / 1073741824.0, sum_gib);
                    }
                }
            }
        }
    }
#endif
    if (peer_dev_arg == -2) {  // --peer-auto: the next visible CUDA device (the primary is the first one CUDA lists = the fastest)
        int nd = 0;
        cudaGetDeviceCount(&nd);
        peer_dev_arg = nd >= 2 ? 1 : -1;
    }
    if (tmax <= 0) {
        ncx::ArchInfo ai0;
        tmax = 512;
        const bool offline_declared_plan = (use_engine_builder && cmd == "plan" && plan_total > 0.0);
        const bool ok_arch0 = offline_declared_plan ? false
            : (use_engine_builder ? ncx::detect_arch(0, ai0)
                                  : (cudaSetDevice(0) == cudaSuccess && ncx::detect_arch(0, ai0)));
        if (ok_arch0) { ncx::ArchConfig ac0 = ncx::arch_table(ai0.cls); ncx::arch_vram_rules(ac0, ai0, vram_cap); ncx::arch_apply_env(ac0); tmax = ac0.default_tmax; const double eff_v = vram_cap > 0 ? std::min((double)ai0.vram_bytes / 1073741824.0, vram_cap) : (double)ai0.vram_bytes / 1073741824.0; if (!std::getenv("NCX_TMAX") && eff_v < 10.0) tmax = std::min(tmax, 512); }  // a big prefill chunk costs scratch VRAM: cards under 10 GiB keep 512 at most (nc-vast: 5080 15.5 GiB prefill 402 -> 430 tok/s at 1024, decode unchanged)
    }
    if (kv_resident_cli < 0) {
        if (const char* kr = std::getenv("NCX_KV_RESIDENT")) kv_resident_cli = std::atoi(kr);
    }
    if (kv_grow_cli < 0) {
        if (const char* kg = std::getenv("NCX_KV_GROW")) kv_grow_cli = std::atoi(kg) != 0 ? 1 : 0;
        else if (const char* ek = std::getenv("NCX_ELASTIC_KV")) kv_grow_cli = std::atoi(ek) != 0 ? 1 : 0;
    }
    const int kv_grow_cli_raw = kv_grow_cli;
    const int kv_resident_cli_raw = kv_resident_cli;
    ncx::ArchInfo ai_probe{};
    bool have_device_props = false;
    bool have_live_gpu = false;
    size_t live_fb_probe = 0, live_tb_probe = 0;
    ncx::PreloadHardwareLimits hw_lim{};
    hw_lim.declared_gpu_total_gib = plan_total;
    hw_lim.requested_vram_cap_gib = vram_cap;
#if !defined(STRATA_USE_HIP)
    if (use_engine_builder && (cmd == "serve" || plan_total <= 0.0)) {
        // Stage 1 device discovery uses cudaGetDeviceProperties only (zero primary CUDA context).
        if (ncx::detect_arch(0, ai_probe) && ai_probe.vram_bytes > 0) {
            have_device_props = true;
            hw_lim.has_device_props = true;
            hw_lim.device_total_gib = (double)ai_probe.vram_bytes / 1073741824.0;
        }
    }
#endif
    auto probe_live_free_vram = [&]() {
#if !defined(STRATA_USE_HIP)
        if (have_live_gpu) return;
        if (cudaSetDevice(0) == cudaSuccess && (have_device_props || ncx::detect_arch(0, ai_probe))) {
            if (!have_device_props && ai_probe.vram_bytes > 0) {
                have_device_props = true;
                hw_lim.has_device_props = true;
                hw_lim.device_total_gib = (double)ai_probe.vram_bytes / 1073741824.0;
            }
            ncx_mem_info(&live_fb_probe, &live_tb_probe);
            if (live_tb_probe > 0) {
                have_live_gpu = true;
                const double tot_g = (double)live_tb_probe / 1073741824.0;
                const double free_plus_ctx = (double)live_fb_probe / 1073741824.0 + 0.78;
                hw_lim.has_live_free_probe = true;
                hw_lim.live_free_plus_ctx_gib = std::min(tot_g, free_plus_ctx);
            }
        }
#endif
    };
    auto validate_builder_cli = [&](bool use_live_free, int& grow_out, int& res_out) -> ncx::CliValidationResult {
        ncx::CliPlanRequest cli_req{};
#if defined(STRATA_USE_HIP)
        cli_req.backend = strata::execution::Backend::hip;
#else
        cli_req.backend = strata::execution::Backend::cuda;
#endif
        cli_req.is_plan_cmd = (cmd == "plan");
        cli_req.is_serve_cmd = (cmd == "serve");
        cli_req.slots = slots;
        cli_req.ctx = ctx;
        cli_req.tmax = tmax;
        cli_req.plan_total_gib = plan_total;
        cli_req.budget_gib = ncx::resolve_effective_budget_gib(hw_lim, use_live_free);
        cli_req.vram_cap_invalid = vram_cap_bad;
        cli_req.plan_total_invalid = plan_total_bad;
        cli_req.reserve_mib_invalid = reserve_mib_bad;
        cli_req.integrated = have_device_props && ai_probe.integrated;
        cli_req.kv_arg_set = kv_arg_set;
        cli_req.kv_arg_invalid = kv_arg_bad || info_kv;
        cli_req.kv_format = Engine::to_plan_kv(kv_arg_set ? kv_arg : parse_kv_type());
        const char* kv120 = std::getenv("NCX_SM120_KV");
        const char* idx120 = std::getenv("NCX_SM120_IDX");
        const char* nosk = std::getenv("NCX_PREFILL_NO_SPLIT_K");
        cli_req.kv_layout = (cli_req.kv_format == ncx::KvFormatId::fp8 ||
                             (cli_req.kv_format == ncx::KvFormatId::q8_0 && kv120 && std::atoi(kv120) != 0))
            ? ncx::KvLayoutId::sm120_planar : ncx::KvLayoutId::interleaved;
        cli_req.sm120_idx_on = (idx120 && std::atoi(idx120) != 0);
        cli_req.no_split_k = (nosk && std::atoi(nosk) != 0);
        if (have_device_props) {
            cli_req.sm_version = ai_probe.sm;
            cli_req.sm120_ready = ncx::is_sm120a_capable(ai_probe.sm);
        }
        cli_req.kv_grow_cli = kv_grow_cli_raw;
        cli_req.kv_resident_cli = kv_resident_cli_raw;
        cli_req.has_vision = !vision_pack.empty();
        cli_req.has_dmtp5 = !dmtp_path.empty();
        cli_req.has_predict = !predict_arg.empty();
        cli_req.spec_arg = spec_arg;
        cli_req.has_peer = ncx::has_multi_gpu_request(mgpu_flags);
#if !defined(STRATA_USE_HIP)
        cli_req.has_head_lora = !head_files.paths.empty();
#endif
        const auto res = ncx::validate_cli_request(cli_req);
        grow_out = kv_grow_cli_raw;
        res_out = kv_resident_cli_raw;
        if (res.ok) {
            if (res.storage == ncx::KvStorageMode::elastic_vmm) {
                grow_out = 1;
                res_out = 0;
            } else if (res.storage == ncx::KvStorageMode::fixed_vram) {
                grow_out = 0;
                res_out = 0;
            } else if (res.storage == ncx::KvStorageMode::host_stream) {
                grow_out = 0;
            }
        }
        return res;
    };
    if (use_engine_builder) {
        const auto cli_res = validate_builder_cli(/*use_live_free=*/false, kv_grow_cli, kv_resident_cli);
        if (!cli_res.ok) {
            if (emit_probe_json) return reject_probe_json(cli_res.rejection);
            std::fprintf(stderr, "ncx: --engine-builder rejected request (%s: %s)\n",
                         cli_res.rejection.code, cli_res.rejection.message);
            return 2;
        }
        spec_arg = 0;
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
        if ((cmd != "serve" && cmd != "plan") || ctx < slots || tmax < slots) {
            std::fprintf(stderr, "ncx: --parallel needs single-GPU serve or plan, with ctx and tmax >= slots\n");
            return 2;
        }
        // Host streaming has a single page table. Each parallel sequence needs its own VMM arena.
        if (kv_resident_cli > 0 || kv_grow_cli == 0) {
            std::fprintf(stderr, "ncx: --parallel requires --kv-grow and cannot use --kv-resident > 0\n");
            return 2;
        }
        kv_grow_cli = 1;
        std::fprintf(stderr, "[ncx] %d request slots, drafting off%s\n", slots,
                     conv_cache_mib_arg > 0 ? "" : ", conversation parking off");
        dmtp_path.clear();
        spec_arg = 0;
        if (conv_cache_mib_arg < 0) conv_cache_mib_arg = 0;
    }
    if (cmd == "s5check") return cmd_s5check(model);
    if (cmd == "info") return cmd_info(model, info_kv);

    // Unified two-stage pre-load feasibility gate shared by BOTH `plan` and `serve`.
    // Stage 1: metadata + declared/discovered device total (zero CUDA context, zero Section 1 read).
    // Stage 2: ONLY if Stage 1 passes and live free VRAM must be verified, probe live free VRAM
    //          and re-evaluate before any sm120/VMM/Section 1/weight allocation.
    auto run_builder_preload_gate = [&](Engine& target, bool log_final_success) -> Engine::BuilderPreloadResult {
        target.use_engine_builder = use_engine_builder;
        const bool is_serve = (cmd == "serve");
        const bool use_live_arch = (have_device_props && plan_total <= 0.0);
        const bool golden = (cmd == "golden" || taps == "golden");
        const bool hist = (cmd == "serve" && spec_arg != 0) || (cmd == "plan" && (spec_arg > 0 || !dmtp_path.empty()));
        const double stage1_total = use_engine_builder
            ? ncx::resolve_preload_total_gib(hw_lim, /*use_live_free=*/false)
            : (plan_total > 0.0 ? plan_total : 94.97);
        double mtp_gib = 0.0;
        if (!dmtp_path.empty()) {
            const double p_bud = vram_cap > 0.0 ? std::min(stage1_total, vram_cap) : stage1_total;
            mtp_gib = mtp_plan_gib(p_bud, dmtp_path);
        }
        const bool will_probe_live = use_engine_builder && ncx::needs_live_free_probe(is_serve, hw_lim);
        auto res = target.evaluate_builder_preload(
            model, ctx, tmax, slots, stage1_total, vram_cap,
            have_device_props, ai_probe, use_live_arch,
            kv_grow_cli, kv_resident_cli, kv_arg_set, kv_arg,
            golden, hist, mtp_gib,
            /*log_success=*/log_final_success && !will_probe_live);
        if (!res.ok || !will_probe_live) return res;

        // Stage 1 succeeded against total VRAM upper bound; now verify live free VRAM before model load.
        probe_live_free_vram();
        int live_grow = kv_grow_cli, live_res = kv_resident_cli;
        const auto live_cli = validate_builder_cli(/*use_live_free=*/true, live_grow, live_res);
        if (!live_cli.ok) {
            Engine::BuilderPreloadResult rej_out{};
            rej_out.ok = false;
            rej_out.failure = ncx::LoadFailureKind::builder_rejected;
            rej_out.rejection = live_cli.rejection;
            target.load_failure = rej_out.failure;
            target.last_builder_rejection = live_cli.rejection;
            std::fprintf(stderr, "ncx: --engine-builder rejected request (%s: %s)\n",
                         live_cli.rejection.code, live_cli.rejection.message);
            return rej_out;
        }
        kv_grow_cli = live_grow;
        kv_resident_cli = live_res;
        const double stage2_total = ncx::resolve_preload_total_gib(hw_lim, /*use_live_free=*/true);
        return target.evaluate_builder_preload(
            model, ctx, tmax, slots, stage2_total, vram_cap,
            have_device_props, ai_probe, /*use_live_arch_rules=*/(have_device_props && plan_total <= 0.0),
            kv_grow_cli, kv_resident_cli, kv_arg_set, kv_arg,
            golden, hist, mtp_gib,
            /*log_success=*/log_final_success);
    };

    if (cmd == "plan") {
        Engine pe;
        const auto pre = run_builder_preload_gate(pe, /*log_final_success=*/true);
        if (pre.failure == ncx::LoadFailureKind::io_or_pack_error) {
            if (emit_probe_json) {
                return reject_probe_json({"pack_open_failed", pre.io_err.empty() ? "failed to open model pack" : pre.io_err.c_str(), "pack"});
            }
            std::fprintf(stderr, "%s\n", pre.io_err.c_str());
            return 1;
        }
        const Engine::Plan& p = pre.plan;
        const ncx::KvStorageMode plan_mode = pre.storage;
        const ncx::Rejection& plan_rej = pre.rejection;
        const bool ok_plan = pre.ok;
        if (emit_probe_json) {
            if (!ok_plan && p.budget <= 0.0) return reject_probe_json(plan_rej);
            constexpr double MIB_PER_GIB = 1024.0;
            constexpr double GIB = 1073741824.0;
            auto pr = make_base_probe();
            pr.feasible = ok_plan;
            if (!ok_plan) pr.rejection = plan_rej;
            pr.kv_storage = plan_mode;
            pr.kv_placement_known = true;
            pr.ssd_spill = pe.kv_ssd_spill_on;
            pr.has_kv_mib = true;
            const double kv_total_mib = (plan_mode == ncx::KvStorageMode::elastic_vmm ? p.peak_kv_growth_gib : p.kv_max) * MIB_PER_GIB;
            pr.total_mib_at_ctx = kv_total_mib;
            pr.per_slot_mib_at_ctx = kv_total_mib / (double)std::max(1, slots);
            pr.kv_growth_safe = ok_plan;
            pr.resident_conversations = ok_plan ? pe.batch_slots : 0;
            pr.max_resident_safe = ok_plan ? pe.batch_slots : 0;
            pr.effective_decode_width = ok_plan ? pe.planned_decode_rows : 0;
            pr.min_decode_rows = ok_plan ? 1 : 0;
            pr.verification_rows = ok_plan ? pe.planned_decode_rows : 0;
            pr.split_windows = false;
            pr.private_state_isolated = (slots > 1) || ok_plan;
            pr.cancel_supported = true;
            pr.has_expert_metrics = true;
            pr.full_vram = p.full;
            pr.total_experts = static_cast<int>(pe.pack.experts.size());
            pr.vram_slots_at_idle = p.full ? pr.total_experts : p.nslots;
            pr.vram_slots_at_full_ctx = p.full ? pr.total_experts : p.slots_at_context;
            pr.unshrinkable_scratch_slots = p.full ? 0 : p.scratch_slots;
            pr.floor_slots_required = p.full ? 0 : (p.scratch_slots + ncx::min_expert_pool_slots);
            pr.vram_resident_pct = pr.total_experts > 0
                ? (100.0 * (double)pr.vram_slots_at_full_ctx / (double)pr.total_experts) : 0.0;
            pr.experts_vram_mib = p.experts * MIB_PER_GIB;
            const double total_exp_mib = ((double)pe.pack.sec_len[4] / GIB) * MIB_PER_GIB;
            pr.experts_ram_mib = std::max(0.0, total_exp_mib - pr.experts_vram_mib);
            pr.experts_ssd_mib = 0.0;
            pr.has_prefill_metrics = true;
            pr.chunk_tokens = tmax;
            pr.effective_window_tokens = tmax;
            pr.scratch_vram_mib = p.scratch * MIB_PER_GIB;
            pr.logits_rows = p.logit_rows_plan;
            if (slots > 1 && !tmax_arg_set && tmax == ncx::BATCH_PREFILL_ROWS)
                pr.chunk_cap_reason = "batch_prefill_rows_cap";
            pr.has_vram_metrics = true;
            pr.usable_budget_mib = p.budget * MIB_PER_GIB;
            if (plan_total <= 0.0 && have_live_gpu && live_tb_probe > 0) {
                pr.has_free_vram_probe = true;
                pr.free_vram_at_probe_mib = (double)live_fb_probe / 1048576.0;
                pr.external_vram_used_mib = (double)(live_tb_probe > live_fb_probe ? (live_tb_probe - live_fb_probe) : 0) / 1048576.0;
            }
            pr.safety_reserve_mib = p.reserve_gib * MIB_PER_GIB;
            pr.context_overhead_mib = p.ctx_gib * MIB_PER_GIB;
            pr.trunk_mib = p.trunk * MIB_PER_GIB;
            pr.state_mib = p.state * MIB_PER_GIB;
            pr.state_per_slot_mib = p.state_per_slot_gib * MIB_PER_GIB;
            pr.sm120_idx_cache_mib = p.sm120_idx_gib * MIB_PER_GIB;
            pr.vmm_granule_rounding_mib = p.kv_vmm_rounding_gib * MIB_PER_GIB;
            pr.has_cuda_graph_pool = (slots > 1);
            pr.cuda_graph_pool_mib = 0.0;
            pr.init_peak_mib = p.total * MIB_PER_GIB;
            pr.steady_idle_mib = p.total * MIB_PER_GIB;
            const ncx::KvLayoutId pr_layout = (pe.sm120_kv_planar || pe.kv_type == NcKvType::FP8)
                ? ncx::KvLayoutId::sm120_planar : ncx::KvLayoutId::interleaved;
            const ncx::KvMemoryEstimate pr_kv_est = ncx::estimate_kv_memory(
                slots, ctx, Engine::to_plan_kv(pe.kv_type), pr_layout, plan_mode, pe.sm120_idx_on,
                pe.kv_resident_cells, ncx::KvStreamLayer::idx_vram_on());
            pr.kv_at_0pct_mib = p.elastic_kv ? 0.0 : ((double)pr_kv_est.static_vram_bytes / 1048576.0);
            pr.kv_at_50pct_mib = p.elastic_kv ? (0.5 * kv_total_mib) : pr.kv_at_0pct_mib;
            pr.kv_at_100pct_mib = p.elastic_kv ? kv_total_mib : pr.kv_at_0pct_mib;
            if (plan_mode == ncx::KvStorageMode::host_stream) {
                pr.has_host_ram_pinned = true;
                pr.host_ram_pinned_mib = (double)pr_kv_est.host_pinned_bytes / 1048576.0;
            }
            pr.prefill_scratch_peak_mib = p.scratch * MIB_PER_GIB;
            pr.vision_encode_peak_mib = 0.0;
            const double exp_at_peak_mib = p.full
                ? pr.experts_vram_mib
                : ((double)pr.vram_slots_at_full_ctx * (double)p.max_slab_bytes / 1048576.0);
            const double fixed_mib = (p.ctx_gib + p.trunk + p.state + p.scratch) * MIB_PER_GIB;
            pr.worst_case_total_peak_mib = fixed_mib + (p.elastic_kv ? kv_total_mib : 0.0) + exp_at_peak_mib;
            pr.headroom_at_peak_mib = pr.usable_budget_mib - pr.safety_reserve_mib - pr.worst_case_total_peak_mib;
            pr.has_max_safe_tokens = true;
            pr.max_safe_tokens = ok_plan ? ctx : 0;
            pr.limiting_factor = ncx::infer_limiting_factor(ok_plan, plan_rej, true, p.full);
            pr.legacy.present = true;
            pr.legacy.context_gib = p.ctx_gib;
            pr.legacy.trunk_gib = p.trunk;
            pr.legacy.state_gib = p.state;
            pr.legacy.kv_max_gib = p.kv_max;
            pr.legacy.kv_elastic = p.elastic_kv;
            pr.legacy.scratch_gib = p.scratch;
            pr.legacy.experts_gib = p.experts;
            pr.legacy.full = p.full;
            pr.legacy.pool_slots = p.nslots;
            pr.legacy.slots_at_context = p.slots_at_context;
            pr.legacy.scratch_slots = p.scratch_slots;
            pr.legacy.planned_start_vram_gib = p.total;
            pr.legacy.budget_gib = p.budget;
            std::printf("%s\n", ncx::format_engine_probe_v1_json(pr).c_str());
            return ok_plan ? 0 : 2;
        }
        if (!ok_plan) return 2;
        std::printf("{\"context_gib\":%.3f,\"trunk_gib\":%.3f,\"state_gib\":%.3f,\"kv_max_gib\":%.3f,\"kv_elastic\":%s,\"scratch_gib\":%.3f,\"experts_gib\":%.3f,\"expert_mode\":\"%s\",\"pool_slots\":%d,\"planned_start_vram_gib\":%.3f,\"budget_gib\":%.2f}\n",
                    p.ctx_gib, p.trunk, p.state, p.kv_max, p.elastic_kv ? "true" : "false", p.scratch, p.experts, p.full ? "full" : "pool", p.nslots, p.total, p.budget);
        return 0;
    }
    Engine e;
    if (cmd == "serve" && use_engine_builder) {
        const auto pre = run_builder_preload_gate(e, /*log_final_success=*/false);
        if (!pre.ok) {
            if (pre.failure == ncx::LoadFailureKind::io_or_pack_error) {
                std::fprintf(stderr, "%s\n", pre.io_err.c_str());
            }
            return ncx::load_failure_exit_code(pre.failure);
        }
    }
    e.kv_resident_arg = kv_resident_cli;
#if !defined(STRATA_USE_HIP)
    e.head_lora_paths = std::move(head_files.paths);
#endif
    e.kv_grow_arg = kv_grow_cli;
    e.batch_slots = slots;
    e.use_engine_builder = use_engine_builder;
    // A replay captured for one slot would retain its recurrence pointers.
    if (slots > 1) e.use_graph = false;
    if (kv_arg_set) {
        e.kv_type = kv_arg;
        e.kv_pinned = true;
        e.kv_source = "from --kv";
    }
    e.taps_dir = taps;
    e.cpu_threads = cpu_experts_arg;
    e.prof = std::getenv("NCX_PROF") != nullptr && split_k == 0 && !use_tp2;  // the profiler follows one engine on one thread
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
    e.peer_pool = e.peer_dev >= 0 && peer_pool_arg;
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
        // Universal ALL-GPU Dynamic Elastic Vision (v0.2.47+):
        // Trunk + Drafter + Hot Experts get 100% of VRAM first (0.00 GiB reserved for Vision -> fixes #12150).
        // When --vision-mode is auto/gpu, prepare the pack with 0 idle VRAM and decide Warm-Keep vs on-demand
        // elastic GPU after e.load() + load_dmtp() finish. --vision-mode cpu loads CPU vision capped at 70% threads.
        CK(cudaSetDevice(0));
        std::string vwhy;
        vision_gpu = ncx_vision_pick_gpu(vision_mode, 0, &vwhy);
        if (!vision_pack.empty() && (cmd == "serve" || cmd == "image")) {
            std::string verr;
            if (vision_gpu) {
                if (!vision_enc.prepare_ondemand(vision_pack, true, verr)) {
                    std::fprintf(stderr, "vision prepare: %s\n", verr.c_str());
                    return 1;
                }
                e.vision_ondemand_gpu = true;
                e.vision_loaded_gpu = false;
                e.vision_gib_plan = 0.0;
                if (cmd == "serve")
                    std::fprintf(stderr, "[ncx] vision encoder: %s (0.00 GiB idle VRAM, lazy elastic load)\n", vwhy.c_str());
            } else {
                const double tl = now_s();
                if (!vision_enc.load(vision_pack, false, verr)) {
                    std::fprintf(stderr, "vision load: %s\n", verr.c_str());
                    return 1;
                }
                vision_load_s = now_s() - tl;
                e.vision_loaded_cpu = true;
                e.vision_gib_plan = 0.0;
                if (cmd == "serve")
                    std::fprintf(stderr, "[ncx] vision encoder on CPU (70%% cap): VRAM 0.00 GiB, RAM %.2f GiB (%.1fs)\n",
                                 vision_enc.ram_bytes() / 1073741824.0, vision_load_s);
            }
        }
    }
    if (!dmtp_path.empty()) {
        size_t fb_m = 0, tb_m = 0;
        ncx_mem_info(&fb_m, &tb_m);
        const double m_bud = (vram_cap > 0 ? std::min(vram_cap, tb_m / 1073741824.0) : tb_m / 1073741824.0);
        // Adaptive MTP: all-512 (~1.07 GiB) on >=22 GiB cards; Hot-64 (~0.36 GiB) on <=16 GiB cards.
        // GDP verify-window history (~9 MiB ver_fused) is reserved separately via want_hist / history_reserve.
        e.mtp_gib_plan = mtp_plan_gib(m_bud, dmtp_path);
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
    if (split_k > 0) e.stage_le = split_k;
#if !defined(STRATA_USE_HIP)
    if (use_tp2) {
        e.tp_size = 2;
        e.tp_rank = 0;
        e.tp_staged = tp_staged_arg;
        e.defer_setup_experts = true;
        e.keep_full_lm_head = !dmtp_path.empty() || (cmd == "tkbench");
    }
#endif
    if (!e.load(model, ctx, tmax)) return ncx::load_failure_exit_code(e.load_failure);
    if (e.Tmax < slots) { std::fprintf(stderr, "ncx: insufficient scratch for --parallel\n"); return 2; }
    tmax = e.Tmax;  // propagate any tight-VRAM long-context Tmax clamp (e.g., 512 -> 256 at 128K, #11238)
#if !defined(STRATA_USE_HIP)
    if (use_tp2) {
        auto comm = std::make_shared<ncx::Tp2Comm>();
        std::string terr;
        if (!comm->init(0, tp_dev, tmax, tp_staged_arg, terr)) {
            std::fprintf(stderr, "[ncx-tp2] FATAL: comm init failed (%s)\n", terr.c_str());
            return 1;
        }
        e.tp_comm = comm;
        // Pin drafter FIRST on GPU 0 (Standing Rule: Trunk + Drafter before filling remaining VRAM with experts!)
        if (!dmtp_path.empty() && !e.load_dmtp(dmtp_path)) {
            std::fprintf(stderr, "[ncx] WARNING: drafter failed to load (%s); continuing without speculative drafting\n", dmtp_path.c_str());
            e.mtp.loaded = false;
            e.mtp.pack.close();
        }
        // Load Rank 1 on dev1 (shares Rank 0's host embedding table to save ~786 MiB RAM)
        Engine* p1 = new Engine();
        p1->dev = tp_dev;
        p1->tp_size = 2;
        p1->tp_rank = 1;
        p1->tp_staged = tp_staged_arg;
        p1->tp_comm = comm;
        p1->defer_setup_experts = true;
        p1->shared_emb_host = e.emb_host.data();
        p1->vram_cap_gib = vram_cap1;
        p1->ram_gib = ram_gib_arg;
        p1->cpu_threads = cpu_experts_arg;
        p1->want_hist = e.want_hist;
        p1->kv_type = e.kv_type;
        p1->kv_pinned = e.kv_pinned;
        p1->kv_source = e.kv_source;
        p1->kv_resident_arg = kv_resident_cli;
        p1->kv_grow_arg = kv_grow_cli;
        p1->tmax_explicit = tmax_arg_set;
        e.tp_w = std::make_unique<SplitWorker>(tp_dev);
        bool ok1 = false;
        e.tp_w->run([&] { ok1 = p1->load(model, ctx, tmax); });
        if (!ok1) return 1;
        e.tp_peer = p1;

        // Compute exact remaining VRAM on BOTH GPUs after trunk + KV + drafter, and plan 50/50 disjoint EP-2 experts!
        size_t fb0 = 0, tb0 = 0, fb1 = 0, tb1 = 0;
        CK(cudaSetDevice(0));
        ncx_mem_info(&fb0, &tb0);
        e.tp_w->run([&] { ncx_mem_info(&fb1, &tb1); });
        CK(cudaSetDevice(0));
        size_t ngdp = 0;
        for (const auto& l : e.L) if (l.mixer == 1) ++ngdp;
        const size_t hist_res = e.want_hist ? gdp_history_bytes(ngdp) / 2u : 0u;
        const size_t res0 = (size_t)(e.acfg.reserve_gib * 1073741824.0) + hist_res + (96ull << 20);
        const size_t res1 = (size_t)(p1->acfg.reserve_gib * 1073741824.0) + hist_res + (96ull << 20);
        const size_t bud0 = (vram_cap > 0) ? std::min(tb0, (size_t)(vram_cap * 1073741824.0)) : tb0;
        const size_t bud1 = (vram_cap1 > 0) ? std::min(tb1, (size_t)(vram_cap1 * 1073741824.0)) : tb1;
        const size_t used0 = tb0 - fb0, used1 = tb1 - fb1;
        uint64_t cap[2];
        cap[0] = std::min(bud0 > used0 + res0 ? bud0 - used0 - res0 : 0, fb0 > res0 ? fb0 - res0 : 0);
        cap[1] = std::min(bud1 > used1 + res1 ? bud1 - used1 - res1 : 0, fb1 > res1 ? fb1 - res1 : 0);
        ncx::PeerPlan pp;
        std::string perr;
        if (ncx::peer_plan_owner(e.pack, cap, 0.50, pp, perr)) {
            bool ok_e0 = false, ok_e1 = false;
            auto f1 = e.tp_w->submit([&] { ok_e1 = p1->setup_experts_tp2_full(pp.owner); });
            ok_e0 = e.setup_experts_tp2_full(pp.owner);
            f1.get();
            if (!ok_e0 || !ok_e1) { std::fprintf(stderr, "[ncx-tp2] FATAL: FULL disjoint EP-2 expert upload failed\n"); return 8; }
            std::fprintf(stderr, "[ncx-tp2] READY FULL EP-2 (%s): GPU0 %.2f GiB + GPU%d %.2f GiB experts (heat share %.3f/%.3f)\n",
                         comm->transport_name(), pp.bytes[0] / 1073741824.0, tp_dev, pp.bytes[1] / 1073741824.0, pp.heat[0], pp.heat[1]);
        } else {
            // Elastic Whole-PC Priority Law: combined VRAM < all experts -> partition 50/50 by prior heat and fill 100% remaining VRAM on BOTH GPUs -> Host RAM -> SSD!
            uint64_t vcap[2] = {1ull << 50, 1ull << 50};
            if (!ncx::peer_plan_owner(e.pack, vcap, 0.50, pp, perr)) {
                std::fprintf(stderr, "[ncx-tp2] FATAL: 50/50 expert partition failed (%s)\n", perr.c_str());
                return 6;
            }
            std::fprintf(stderr, "[ncx-tp2] experts (%.2f GiB) > combined free VRAM (%.2f + %.2f GiB); engaging dual-card POOL -> RAM -> SSD\n",
                         e.pack.sec_len[4] / 1073741824.0, cap[0] / 1073741824.0, cap[1] / 1073741824.0);
            auto f1 = e.tp_w->submit([&] { p1->setup_experts_tp2_pool(pp.owner); });
            e.setup_experts_tp2_pool(pp.owner);
            f1.get();
        }
        e.reset();
        if (e.mtp.loaded) e.tp_w->run([&] { gdp_hist_setup(*e.tp_peer); });
    }
#endif
    if (split_k > 0) {
        int nd = 0;
        cudaGetDeviceCount(&nd);
        if (split_dev < 0 || split_dev >= nd) { std::fprintf(stderr, "--split-device %d: only %d CUDA device(s)\n", split_dev, nd); return 2; }
        Engine* n = new Engine();
        n->dev = split_dev;
        n->stage_lb = split_k;
        n->vram_cap_gib = split_vram_gib;
        n->ram_gib = ram_gib_arg;
        n->cpu_threads = cpu_experts_arg;
        n->want_hist = e.want_hist;
        n->kv_type = e.kv_type;
        n->kv_pinned = e.kv_pinned;
        n->kv_source = e.kv_source;
        e.nxt_w = std::make_unique<SplitWorker>(split_dev);
        bool ok = false;
        e.nxt_w->run([&] { ok = n->load(model, ctx, tmax); });
        if (!ok) return 1;
        if (n->arch.cls != e.arch.cls) { std::fprintf(stderr, "--layer-split needs two GPUs of the same architecture (the kernel choice is per process)\n"); return 2; }
        for (float*& h : e.h_hand) CK(cudaHostAlloc((void**)&h, (size_t)tmax * R * H * 4, cudaHostAllocPortable));
        if (!dmtp_path.empty()) {
            for (uint16_t*& h : e.h_fin) CK(cudaHostAlloc((void**)&h, (size_t)tmax * H * 2, cudaHostAllocPortable));
            e.d_fin = e.dalloc<bf16>((size_t)tmax * H);
        }
        e.nxt = n;
        if (conv_cache_mib_arg < 0) conv_cache_mib_arg = 0;  // --layer-split does not support conversation cache
    }
    if (!use_tp2 && !dmtp_path.empty() && !e.load_dmtp(dmtp_path)) {
        std::fprintf(stderr, "[ncx] WARNING: drafter failed to load (%s); continuing without speculative drafting\n", dmtp_path.c_str());
        e.mtp.loaded = false;
        e.mtp.pack.close();
    }
    if (!vision_pack.empty() && vision_enc.is_ondemand_gpu() && (cmd == "serve" || cmd == "image")) {
        size_t fb_v = 0, tb_v = 0;
        const size_t eff_fb_v = e.budget_free_vram(&fb_v, &tb_v);
        uint64_t unmapped_kv_bytes = 0;
        if (e.kv_elastic) {
            for (int i = 0; i < e.batch_slots; ++i) {
                const size_t res = e.slot_kv(i).reserved_bytes();
                const size_t map = e.slot_kv(i).mapped_bytes();
                if (res > map) unmapped_kv_bytes += (res - map);
            }
            unmapped_kv_bytes += ncx::kv_headroom_bytes_cuda;
        }
        // Auto Warm-Keep ONLY when 100% of experts already fit in VRAM AND >= ViT + 1 GiB + unmapped growing KV remains free inside budget.
        if (ncx::warm_keep_vision_safe(e.tier.full, eff_fb_v, vision_enc.estimated_weight_bytes(), unmapped_kv_bytes)) {
            std::string verr;
            const double tl = now_s();
            if (vision_enc.ensure_gpu_loaded(verr)) {
                vision_load_s = now_s() - tl;
                vision_enc.set_warm_keep(true);
                e.vision_loaded_gpu = true;
                std::fprintf(stderr, "[ncx] vision encoder: GPU Warm-Keep (100%% experts resident, %.2f GiB budget-free / %.2f GiB raw-free; VRAM %.2f GiB, %.1fs)\n",
                             eff_fb_v / 1073741824.0, fb_v / 1073741824.0, vision_enc.vram_bytes() / 1073741824.0, vision_load_s);
            } else {
                std::fprintf(stderr, "[ncx] vision encoder: Dynamic Elastic GPU on-demand (Warm-Keep skipped: %s; 0.00 GiB idle VRAM)\n", verr.c_str());
            }
        } else {
            std::fprintf(stderr, "[ncx] vision encoder: Dynamic Elastic GPU on-demand (0.00 GiB idle VRAM, %.2f GiB budget-free / %.2f GiB raw-free, pool_elastic=%d; CPU fallback cap 70%%)\n",
                         eff_fb_v / 1073741824.0, fb_v / 1073741824.0, e.pool_elastic ? 1 : 0);
        }
    }
    if (cmd == "serve") {
        // greedy requests are decoded speculatively (draft from the request's predicted output and the history) when expected hit mass in VRAM reaches 40% (below that the CPU experts matter more and are kept); --spec 0|1 overrides.
        // In --peer-pool mode GPU0's local hot pool determines synchronous verify misses, so gate auto spec on local expected-hit coverage (#10765).
        const double covered = e.nxt ? (double)(e.vram_experts() + e.nxt->vram_experts()) / (double)std::max<size_t>(1, e.pack.experts.size())
                             : e.tp_peer ? (e.tier.full && e.tp_peer->tier.full ? 1.0 : (double)(e.vram_experts() + e.tp_peer->vram_experts()) / (double)std::max<size_t>(1, e.pack.experts.size()))
                             : e.tier.full ? 1.0 : (double)(e.tier.nslots - e.tier.nscratch + e.peer_expert_count) / (double)std::max<size_t>(1, e.pack.experts.size());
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
        if (g_serve_spec && e.nxt) e.nxt_w->run([&] { gdp_hist_setup(*e.nxt); });
        if (g_serve_spec && e.tp_peer) e.tp_w->run([&] { gdp_hist_setup(*e.tp_peer); });
        if (conv_cache_mib_arg < 0) {
            // P09: auto RAM conversation cache (matching core/conversation_memory.hpp:140-148: 40% of free RAM up to 8 GiB, smaller on UMA, off below 1 GiB).
            ncx_trim_working_set(&e.pack);
            double avail_b = ncx_host_avail_bytes();
            const double commit_usable_gib = ncx_host_commit_usable_gib(e.vision_loaded_cpu);
            if (commit_usable_gib >= 0.0) avail_b = std::min(avail_b, commit_usable_gib * 1073741824.0);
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
                             conv_cache_mib_arg, conv_cache_slots_arg, conv_cache_min_tokens_arg, conv_cache_reserve_arg);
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
        size_t vis_vram_peak = 0;
        {
            Engine::VisionElasticScope vscope(e, vision_enc);
            if (!e.encode_image_elastic(vision_enc, chw.data(), ih, iw, e.img_emb, gh, gw, err, {}, &vscope)) {
                std::fprintf(stderr, "vision encode: %s\n", err.c_str());
                return 1;
            }
            vis_vram_peak = std::max(vscope.peak_vram_bytes, vision_enc.vram_bytes());
            vscope.release();
        }
        size_t n10 = 0;
        for (int t : ids) n10 += (t == 10);
        std::fprintf(stderr, "[ncx] vision %s: image %dx%d -> %dx%d merged grid = %d tokens in %.3fs (load %.1fs); vision VRAM %.2f GiB (peak %.2f GiB) RAM %.2f GiB; prompt has %zu [IMG] tokens\n",
                     vision_enc.on_gpu() ? "GPU" : "CPU", ih, iw, gh, gw, gh * gw, now_s() - te, vision_load_s, vision_enc.vram_bytes() / 1073741824.0, vis_vram_peak / 1073741824.0, vision_enc.ram_bytes() / 1073741824.0, n10);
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
#if defined(STRATA_USE_HIP)
    if (cmd == "colw2bench") {
        // Real-weight HIP P24 column-ordered W2 zero-skip kernel A/B & bit-exact parity benchmark.
        // Tests every unique (c1, c2) GGUF MoE layer on T=1, 2, 4, 8 with realistic ~87.5% sparse W1 activations.
        if (!e.pack.is_gguf) { std::fprintf(stderr, "colw2bench requires a GGUF model\n"); return 1; }
        std::vector<int> uniq_layers;
        std::vector<std::pair<int, int>> seen;
        const int n_moe = (int)e.pack.moe_ids.size();
        for (int ms = 0; ms < n_moe; ++ms) {
            const auto& x0 = e.pack.expert(ms, 0);
            if (ncx::hip_colw2_expert_bytes(x0.c2) == 0) continue;
            std::pair<int, int> key{x0.c1, x0.c2};
            if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
                seen.push_back(key);
                uniq_layers.push_back(ms);
            }
        }
        std::printf("COLW2BENCH model=%s arch=%s unique_layer_types=%zu\n", e.pack.path.c_str(), e.arch.name.c_str(), uniq_layers.size());
        for (int ms : uniq_layers) {
            const auto& x0 = e.pack.expert(ms, 0);
            const size_t col_eb = ncx::hip_colw2_expert_bytes(x0.c2);
            const int NUSE = 256;  // 256 distinct experts (~320-410 MB > L3 cache!) for cold-VRAM timing
            size_t raw_tot = 0;
            std::vector<size_t> offs(NUSE);
            for (int ex = 0; ex < NUSE; ++ex) {
                offs[ex] = raw_tot;
                raw_tot += (e.pack.expert(ms, ex).bytes + 255u) & ~size_t{255};
            }
            uint8_t* d_raw = nullptr;
            uint8_t* d_col = nullptr;
            ncx::ExpDesc* d_tab = nullptr;
            const uint8_t** d_cptrs = nullptr;
            CK(cudaMalloc(&d_raw, raw_tot));
            CK(cudaMalloc(&d_col, (size_t)NUSE * col_eb));
            CK(cudaMalloc(&d_tab, (size_t)NEXP * sizeof(ncx::ExpDesc)));
            CK(cudaMalloc(&d_cptrs, (size_t)NEXP * sizeof(const uint8_t*)));
            std::vector<ncx::ExpDesc> h_tab((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
            std::vector<const uint8_t*> h_cptrs((size_t)NEXP, nullptr);
            std::vector<uint8_t> hb;
            for (int ex = 0; ex < NUSE; ++ex) {
                const auto& x = e.pack.expert(ms, ex);
                hb.resize(x.bytes);
                if (!e.pack.pread_expert(x, hb.data())) { std::fprintf(stderr, "colw2bench read failed\n"); return 1; }
                CK(cudaMemcpy(d_raw + offs[ex], hb.data(), x.bytes, cudaMemcpyHostToDevice));
                h_tab[ex] = e.h_tab_meta[(size_t)ms * NEXP + (size_t)ex];
                h_tab[ex].base = d_raw + offs[ex];
                h_cptrs[ex] = d_col + (size_t)ex * col_eb;
                ncx::launch_repack_iq_to_colw2_hip(x.c2, d_raw + offs[ex] + x.w2off, d_col + (size_t)ex * col_eb, e.st);
            }
            CK(cudaMemcpy(d_tab, h_tab.data(), (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_cptrs, h_cptrs.data(), (size_t)NEXP * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(e.st));

            // Prepare realistic 87.5% sparse NemoChonk W1 outputs (matching measured 87.5%-88.0% ReLU^2 zeros)
            // and rotate expert IDs across 256 experts so timing measures true VRAM bandwidth (not L2/L3 cache!).
            std::vector<float> y_t1_col(10 * 768, 0.0f);
            for (int Tk : {1, 2, 4, 8}) {
                const int np = Tk * TOPK;
                const int NROT = 32;  // 32 rotating ID sets cycling through all 256 experts
                int32_t* d_rot_ids = nullptr;
                CK(cudaMalloc(&d_rot_ids, (size_t)NROT * (size_t)np * 4));
                std::vector<int32_t> h_rot((size_t)NROT * (size_t)np);
                for (int r = 0; r < NROT; ++r)
                    for (int i = 0; i < np; ++i) h_rot[(size_t)r * np + i] = (r * 37 + i * 3) % NUSE;
                CK(cudaMemcpy(d_rot_ids, h_rot.data(), h_rot.size() * 4, cudaMemcpyHostToDevice));

                std::vector<bf16> z((size_t)Tk * LAT);
                for (int t = 0; t < Tk; ++t)
                    for (int k = 0; k < LAT; ++k) {
                        uint16_t b = f2bf(0.25f * std::sin(0.37f * (float)k + 0.13f * (float)t));
                        std::memcpy(&z[(size_t)t * LAT + k], &b, 2);
                    }
                CK(cudaMemcpy(e.d_latent, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
                ncx::set_expert_rows(Tk);
                ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);

                // Run real W1 (fills xs.h with quantized ReLU^2 activations), then mask to exact 87.5% independent Bernoulli sparsity!
                ncx::g_expert_mode = 1;
                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, nullptr);
                ncx::launch_expert_pairs(d_tab, d_rot_ids, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));

                std::vector<float> h_hbuf((size_t)np * 4096);
                CK(cudaMemcpy(h_hbuf.data(), e.xs.h, h_hbuf.size() * 4, cudaMemcpyDeviceToHost));
                size_t zcnt = 0, tot = (size_t)np * 4096;
                for (int p = 0; p < np; ++p) {
                    int8_t* aq = reinterpret_cast<int8_t*>(h_hbuf.data() + (size_t)p * 4096);
                    uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(p * 2654435761u + ms * 17u);
                    for (int k = 0; k < 4096; ++k) {
                        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                        if ((rng & 7u) != 0u) aq[k] = 0;  // exact 87.5% independent zero mask (1.00x clustering ratio!)
                        else if (aq[k] == 0) aq[k] = static_cast<int8_t>(1 + (rng >> 25));
                        if (aq[k] == 0) ++zcnt;
                    }
                }
                CK(cudaMemcpy(e.xs.h, h_hbuf.data(), h_hbuf.size() * 4, cudaMemcpyHostToDevice));
                const double zpct = 100.0 * (double)zcnt / (double)tot;

                // Parity check: dense W2 vs colw2 W2 on exact same xs.h
                ncx::g_expert_mode = 2;
                std::vector<float> y_dense((size_t)np * 768), y_col((size_t)np * 768);
                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, nullptr);
                ncx::launch_expert_pairs(d_tab, d_rot_ids, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(y_dense.data(), e.xs.y, y_dense.size() * 4, cudaMemcpyDeviceToHost));

                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, d_cptrs);
                ncx::launch_expert_pairs(d_tab, d_rot_ids, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(y_col.data(), e.xs.y, y_col.size() * 4, cudaMemcpyDeviceToHost));

                double max_abs = 0.0, nd = 0.0, nr = 0.0;
                for (size_t i = 0; i < y_dense.size(); ++i) {
                    const double d = std::fabs((double)y_dense[i] - (double)y_col[i]);
                    if (d > max_abs) max_abs = d;
                    nd += d * d;
                    nr += (double)y_dense[i] * (double)y_dense[i];
                }
                const double rel_l2 = std::sqrt(nd / std::max(1e-30, nr));
                double t1_t4_diff = 0.0;
                if (Tk == 1) y_t1_col.assign(y_col.begin(), y_col.begin() + 10 * 768);
                else if (Tk == 4) {
                    for (size_t i = 0; i < 10 * 768; ++i)
                        t1_t4_diff = std::max(t1_t4_diff, std::fabs((double)y_t1_col[i] - (double)y_col[i]));
                }

                // Cold-VRAM rotating benchmark (64 iterations cycling across 256 experts > 320 MB!)
                cudaEvent_t a, b;
                CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
                const int it = 64;
                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, nullptr);
                for (int w = 0; w < 8; ++w) ncx::launch_expert_pairs(d_tab, d_rot_ids + (size_t)(w % NROT) * np, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaEventRecord(a, e.st));
                for (int w = 0; w < it; ++w) ncx::launch_expert_pairs(d_tab, d_rot_ids + (size_t)(w % NROT) * np, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaEventRecord(b, e.st));
                CK(cudaEventSynchronize(b));
                float ms_dense = 0; CK(cudaEventElapsedTime(&ms_dense, a, b));

                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, d_cptrs);
                for (int w = 0; w < 8; ++w) ncx::launch_expert_pairs(d_tab, d_rot_ids + (size_t)(w % NROT) * np, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaEventRecord(a, e.st));
                for (int w = 0; w < it; ++w) ncx::launch_expert_pairs(d_tab, d_rot_ids + (size_t)(w % NROT) * np, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaEventRecord(b, e.st));
                CK(cudaEventSynchronize(b));
                float ms_col = 0; CK(cudaEventElapsedTime(&ms_col, a, b));
                CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
                CK(cudaFree(d_rot_ids));
                ncx::g_expert_mode = 0;

                const double us_d = 1000.0 * ms_dense / it;
                const double us_c = 1000.0 * ms_col / it;
                std::printf("  layer=%2d c1=%2d c2=%2d T=%d zeros=%.1f%% | dense=%.1f us colw2=%.1f us (%.2fx, save %.2f ms/28L) | vs_dense max=%.2e relL2=%.2e%s\n",
                            ms, (int)x0.c1, (int)x0.c2, Tk, zpct, us_d, us_c, us_d / std::max(1e-3, us_c),
                            (us_d - us_c) * 28.0 / 1000.0, max_abs, rel_l2,
                            Tk == 4 ? (t1_t4_diff == 0.0 ? " | T1==T4 EXACT(0)" : " | T1!=T4 DRIFT!") : "");
            }
            CK(cudaFree(d_raw)); CK(cudaFree(d_col)); CK(cudaFree(d_tab)); CK(cudaFree(d_cptrs));
        }
        return 0;
    }
#endif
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
        e.cpu_experts_on = e.spec_allow_cpu_experts();  // match cmd_spec2 / serve (NCX_SPEC_CPU=0 for GPU-only bit-identity)
        if (e.cpu_experts_on && e.cpool) {
            std::fprintf(stderr, "[ncx] spec: concurrent CPU miss compute ON (set NCX_SPEC_CPU=0 for GPU-only bit-identity)\n");
        }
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
        int n = 0;
        while (n < gen) {
            std::printf(" %d", last);
            std::fflush(stdout);
            ++n;
            if (last == 2) break;  // </s>
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        const double td = std::max(1e-9, now_s() - tg);
        if (gen) std::printf("\ndecode %d tokens: %.3fs (%.2f tok/s)\n", n, td, n / td);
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

int main(int argc, char** argv) {
    try {
        return ncx_main_impl(argc, argv);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[ncx] FATAL uncaught exception: %s\n", ex.what());
        std::fflush(stderr);
        return 1;
    } catch (...) {
        std::fprintf(stderr, "[ncx] FATAL uncaught unknown exception\n");
        std::fflush(stderr);
        return 1;
    }
}
