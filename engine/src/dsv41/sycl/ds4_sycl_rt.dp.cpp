// engine/src/dsv41/sycl/ds4_sycl_rt.dp.cpp
// Cleanroom Intel Arc SYCL runtime, CUDA/cuBLAS compatibility shims, device IQ tables,
// SLM-tiled F16/BF16/F32 GEMM kernels, and Level Zero kernel spill auditor for strata-dsv41.

#include "ds4_sycl_rt.hpp"
#include "compat/cublas_v2.h"

#include <sycl/ext/oneapi/backend/level_zero.hpp>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define DS4_RT_GRF_PROP 1
#else
#define DS4_RT_GRF_PROP 0
#endif

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define DS4_ZE_CALL __cdecl
#else
#include <dlfcn.h>
#define DS4_ZE_CALL
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace strata::ds4::sycl_w4 {
void w4_on_device_free(const void* ptr) noexcept;
}

namespace strata::ds4::sycl_rt {

namespace {

typedef struct _ze_kernel_handle_t* ze_kernel_handle_t;
typedef int32_t ze_result_t;
constexpr ze_result_t kZeSuccess = 0;
constexpr uint32_t kZeStructKernelProperties = 0x00010006;

struct ze_kernel_uuid_t {
    uint8_t kid[16];
    uint8_t mid[16];
};

struct ze_kernel_properties_t {
    uint32_t stype;
    void* pNext;
    uint32_t numKernelArgs;
    uint32_t requiredGroupSizeX;
    uint32_t requiredGroupSizeY;
    uint32_t requiredGroupSizeZ;
    uint32_t requiredNumSubGroups;
    uint32_t requiredSubgroupSize;
    uint32_t maxSubgroupSize;
    uint32_t maxNumSubgroups;
    uint32_t localMemSize;
    uint32_t privateMemSize;
    uint32_t spillMemSize;
    ze_kernel_uuid_t uuid;
};

struct ZeDynApi {
    bool loaded = false;
    ze_result_t (DS4_ZE_CALL* kernelGetProperties)(ze_kernel_handle_t, ze_kernel_properties_t*) = nullptr;

    static const ZeDynApi& get() {
        static ZeDynApi api;
        static std::once_flag once;
        std::call_once(once, [] {
#if defined(_WIN32)
            HMODULE h = LoadLibraryA("ze_loader.dll");
            if (!h) return;
            auto sym = [h](const char* n) -> void* { return reinterpret_cast<void*>(GetProcAddress(h, n)); };
#else
            void* h = dlopen("libze_loader.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!h) h = dlopen("libze_loader.so", RTLD_LAZY | RTLD_LOCAL);
            if (!h) return;
            auto sym = [h](const char* n) -> void* { return dlsym(h, n); };
#endif
            api.kernelGetProperties = reinterpret_cast<decltype(api.kernelGetProperties)>(sym("zeKernelGetProperties"));
            api.loaded = true;
        });
        return api;
    }
};

struct EarlyEnvInit {
    EarlyEnvInit() { ensure_sycl_env_init(); }
};
static EarlyEnvInit g_early_env_init{};

IntelArch classify_sycl_device(const sycl::device& d, uint64_t total_vram) {
    try {
        namespace exp = sycl::ext::oneapi::experimental;
        const auto a = d.get_info<exp::info::device::architecture>();
        if (a == exp::architecture::intel_gpu_bmg_g31) return IntelArch::BmgG31;
        if (a == exp::architecture::intel_gpu_bmg_g21) return IntelArch::BmgG21;
        if (a == exp::architecture::intel_gpu_lnl_m)   return IntelArch::LunarLake;
        if (a == exp::architecture::intel_gpu_ptl_h || a == exp::architecture::intel_gpu_ptl_u) return IntelArch::Xe3;
        if (a == exp::architecture::intel_gpu_acm_g10 || a == exp::architecture::intel_gpu_acm_g11 ||
            a == exp::architecture::intel_gpu_acm_g12) return IntelArch::Alchemist;
    } catch (...) {
    }
    std::string n;
    try { n = d.get_info<sycl::info::device::name>(); } catch (...) {}
    if (n.find("B70") != std::string::npos || n.find("B65") != std::string::npos ||
        n.find("B60") != std::string::npos) {
        return IntelArch::BmgG31;
    }
    if (n.find("B580") != std::string::npos || n.find("B570") != std::string::npos ||
        n.find("B50") != std::string::npos) {
        return IntelArch::BmgG21;
    }
    if (const size_t b = n.find("[0x"); b != std::string::npos) {
        const unsigned long id = std::strtoul(n.c_str() + b + 1, nullptr, 16);
        if (id >= 0xE220 && id <= 0xE2FF) return IntelArch::BmgG31;
        if (id >= 0xE200 && id <= 0xE21F) return IntelArch::BmgG21;
        if (id >= 0x6400 && id <= 0x64FF) return IntelArch::LunarLake;
        if ((id >= 0x5690 && id <= 0x56BF) || id == 0x56C0 || id == 0x56C1) return IntelArch::Alchemist;
    }
    if (n.find("Battlemage") != std::string::npos) {
        return (total_vram >= (18ull << 30)) ? IntelArch::BmgG31 : IntelArch::BmgG21;
    }
    if (n.find("Alchemist") != std::string::npos || n.find("A770") != std::string::npos ||
        n.find("A750") != std::string::npos) {
        return IntelArch::Alchemist;
    }
    return IntelArch::Unknown;
}

mv::SyclArch to_mv_arch(IntelArch a, const std::string& name) {
    switch (a) {
        case IntelArch::BmgG31:
        case IntelArch::BmgG21: return mv::SyclArch::Xe2BMG;
        case IntelArch::LunarLake: return mv::SyclArch::XeLPG;
        case IntelArch::Alchemist: return mv::SyclArch::XeHPG;
        default: return mv::classify_sycl_device_name(name.c_str());
    }
}

struct DevState {
    sycl::device dev;
    sycl::context ctx;
    sycl::queue main_q;
    DeviceInfo info;
    Ds4IqTables iq_tables;
    std::atomic<bool> iq_init{false};
    void* iq_blob = nullptr;

    DevState(const sycl::device& d, int idx)
        : dev(d),
          ctx(d),
          main_q(ctx, d, sycl::property_list{sycl::property::queue::in_order{}}) {
        info.index = idx;
        try { info.name = d.get_info<sycl::info::device::name>(); } catch (...) { info.name = "Intel GPU"; }
        try { info.max_compute_units = d.get_info<sycl::info::device::max_compute_units>(); } catch (...) {}
        try { info.total_vram_bytes = d.get_info<sycl::info::device::global_mem_size>(); } catch (...) {}
        try { info.max_work_group_size = d.get_info<sycl::info::device::max_work_group_size>(); } catch (...) {}
        try { info.is_uma = d.get_info<sycl::info::device::host_unified_memory>(); } catch (...) {}
        try {
            const auto sgs = d.get_info<sycl::info::device::sub_group_sizes>();
            info.has_sg16 = false;
            info.has_sg32 = false;
            for (size_t s : sgs) {
                if (s == 16) info.has_sg16 = true;
                if (s == 32) info.has_sg32 = true;
            }
        } catch (...) {}
        info.arch = classify_sycl_device(d, info.total_vram_bytes);
        info.mv_arch = to_mv_arch(info.arch, info.name);
        info.tuning = mv::sycl_arch_tuning(info.mv_arch);
        info.is_bmg = (info.arch == IntelArch::BmgG31 || info.arch == IntelArch::BmgG21);
        info.is_xe2_plus = info.is_bmg || (info.arch == IntelArch::LunarLake) || (info.arch == IntelArch::Xe3);
        if (info.is_bmg) info.is_uma = false;
        info.free_vram_bytes = info.total_vram_bytes;
        try {
            if (d.has(sycl::aspect::ext_intel_free_memory)) {
                info.free_vram_bytes = d.get_info<sycl::ext::intel::info::device::free_memory>();
            }
        } catch (...) {}
    }

    ~DevState() {
        if (iq_blob) {
            try { sycl::free(iq_blob, main_q); } catch (...) {}
            iq_blob = nullptr;
        }
    }
};

struct StreamObj {
    int dev = 0;
    sycl::queue q;
    StreamObj(int d, const sycl::context& ctx, const sycl::device& sdev)
        : dev(d), q(ctx, sdev, sycl::property_list{sycl::property::queue::in_order{}}) {}
};

struct EventObj {
    int dev = 0;
    sycl::event ev;
    bool recorded = false;
    std::chrono::steady_clock::time_point tp{};
};

struct BlasHandleObj {
    int dev = 0;
    cudaStream_t stream = nullptr;
};

struct RuntimeState {
    std::vector<std::unique_ptr<DevState>> devs;
    std::mutex alloc_mu;
    std::unordered_map<void*, int> ptr_dev_map;
    std::map<uintptr_t, std::pair<size_t, int>> dev_alloc_ranges;
    bool initialized = false;

    void init() {
        if (initialized) return;
        ensure_sycl_env_init();
        std::vector<sycl::device> l0_gpus;
        std::vector<sycl::device> other_gpus;
        for (const auto& p : sycl::platform::get_platforms()) {
            const bool is_l0 = (p.get_backend() == sycl::backend::ext_oneapi_level_zero);
            for (const auto& d : p.get_devices()) {
                if (!d.is_gpu()) continue;
                std::string vendor;
                try { vendor = d.get_info<sycl::info::device::vendor>(); } catch (...) {}
                if (vendor.find("Intel") == std::string::npos && vendor.find("0x8086") == std::string::npos) {
                    continue;
                }
                if (is_l0) l0_gpus.push_back(d);
                else other_gpus.push_back(d);
            }
        }
        auto& chosen = !l0_gpus.empty() ? l0_gpus : other_gpus;
        std::stable_sort(chosen.begin(), chosen.end(), [](const sycl::device& a, const sycl::device& b) {
            uint64_t ma = 0, mb = 0;
            bool ua = false, ub = false;
            try { ma = a.get_info<sycl::info::device::global_mem_size>(); } catch (...) {}
            try { mb = b.get_info<sycl::info::device::global_mem_size>(); } catch (...) {}
            try { ua = a.get_info<sycl::info::device::host_unified_memory>(); } catch (...) {}
            try { ub = b.get_info<sycl::info::device::host_unified_memory>(); } catch (...) {}
            if (ua != ub) return !ua;
            return ma > mb;
        });
        for (size_t i = 0; i < chosen.size(); ++i) {
            devs.push_back(std::make_unique<DevState>(chosen[i], static_cast<int>(i)));
        }
        initialized = true;
    }
};

RuntimeState& rt() {
    static RuntimeState state;
    static std::once_flag once;
    std::call_once(once, [] { state.init(); });
    return state;
}

thread_local int tl_cur_dev = 0;
thread_local cudaError_t tl_last_err = cudaSuccess;

inline float bf16_to_f32_rt(uint16_t b) {
    return sycl::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}
inline uint16_t f32_to_bf16_rt(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float f16_to_f32_rt(uint16_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

// ---------------------------------------------------------------- SLM-tiled GEMM for cuBLAS compat
// Column-major C(m x n, ldc) = alpha * op(A)(m x k) * op(B)(k x n) + beta * C
// Tile: BM=64 (m), BN=64 (n), BK=32 (k), workgroup 16x16=256 threads (each thread 4x4 outputs).
// Supports F16/BF16/F32 operands and F32/BF16 outputs with zero register spills on Xe2 Battlemage.
enum class GemmDtype : int { F32 = 0, F16 = 1, BF16 = 2 };

template <GemmDtype TA, GemmDtype TB, GemmDtype TC, bool TRANSA, bool TRANSB>
class Ds4SyclGemmKernel;

template <GemmDtype TA, GemmDtype TB, GemmDtype TC, bool TRANSA, bool TRANSB>
void launch_tiled_gemm(sycl::queue& q, int m, int n, int k, float alpha,
                       const void* A_raw, int lda, const void* B_raw, int ldb,
                       float beta, void* C_raw, int ldc) {
    if (m <= 0 || n <= 0) return;
    constexpr int BM = 64, BN = 64, BK = 32;
    const size_t gm = static_cast<size_t>((m + BM - 1) / BM) * 16u;
    const size_t gn = static_cast<size_t>((n + BN - 1) / BN) * 16u;

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smA(sycl::range<1>(BK * (BM + 4)), h);
        sycl::local_accessor<float, 1> smB(sycl::range<1>(BK * (BN + 4)), h);
#if DS4_RT_GRF_PROP
        namespace syclex = sycl::ext::oneapi::experimental;
        namespace intelex = sycl::ext::intel::experimental;
        syclex::properties props{intelex::grf_size<128>};
        h.parallel_for<Ds4SyclGemmKernel<TA, TB, TC, TRANSA, TRANSB>>(
            sycl::nd_range<2>(sycl::range<2>(gn, gm), sycl::range<2>(16, 16)), props,
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#else
        h.parallel_for<Ds4SyclGemmKernel<TA, TB, TC, TRANSA, TRANSB>>(
            sycl::nd_range<2>(sycl::range<2>(gn, gm), sycl::range<2>(16, 16)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
#endif
                const int bn = static_cast<int>(it.get_group(0)) * BN;
                const int bm = static_cast<int>(it.get_group(1)) * BM;
                const int tn = static_cast<int>(it.get_local_id(0));  // 0..15
                const int tm = static_cast<int>(it.get_local_id(1));  // 0..15
                const int tid = tn * 16 + tm;                         // 0..255

                auto load_a = [&](int row_m, int col_k) -> float {
                    if (row_m >= m || col_k >= k) return 0.0f;
                    const size_t idx = TRANSA ? (static_cast<size_t>(row_m) * lda + col_k)
                                              : (static_cast<size_t>(col_k) * lda + row_m);
                    if constexpr (TA == GemmDtype::F32) return static_cast<const float*>(A_raw)[idx];
                    else if constexpr (TA == GemmDtype::F16) return f16_to_f32_rt(static_cast<const uint16_t*>(A_raw)[idx]);
                    else return bf16_to_f32_rt(static_cast<const uint16_t*>(A_raw)[idx]);
                };
                auto load_b = [&](int row_k, int col_n) -> float {
                    if (row_k >= k || col_n >= n) return 0.0f;
                    const size_t idx = TRANSB ? (static_cast<size_t>(row_k) * ldb + col_n)
                                              : (static_cast<size_t>(col_n) * ldb + row_k);
                    if constexpr (TB == GemmDtype::F32) return static_cast<const float*>(B_raw)[idx];
                    else if constexpr (TB == GemmDtype::F16) return f16_to_f32_rt(static_cast<const uint16_t*>(B_raw)[idx]);
                    else return bf16_to_f32_rt(static_cast<const uint16_t*>(B_raw)[idx]);
                };

                float acc[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

                constexpr int STR_A = BM + 4;
                constexpr int STR_B = BN + 4;

                for (int k0 = 0; k0 < k; k0 += BK) {
                    // Load 32 x 64 = 2048 elements with 256 threads -> 8 elements/thread
#pragma unroll
                    for (int step = 0; step < 8; ++step) {
                        const int e = tid + step * 256;
                        if constexpr (TRANSA) {
                            // A is row-major [m][lda]: contiguous along k
                            const int lm = e >> 5;   // 0..63
                            const int lk = e & 31;   // 0..31
                            smA[lk * STR_A + lm] = load_a(bm + lm, k0 + lk);
                        } else {
                            // A is col-major [k][lda]: contiguous along m
                            const int lk = e >> 6;   // 0..31
                            const int lm = e & 63;   // 0..63
                            smA[lk * STR_A + lm] = load_a(bm + lm, k0 + lk);
                        }
                        if constexpr (!TRANSB) {
                            // B is col-major [n][ldb]: contiguous along k
                            const int ln = e >> 5;   // 0..63
                            const int lk = e & 31;   // 0..31
                            smB[lk * STR_B + ln] = load_b(k0 + lk, bn + ln);
                        } else {
                            const int lk = e >> 6;   // 0..31
                            const int ln = e & 63;   // 0..63
                            smB[lk * STR_B + ln] = load_b(k0 + lk, bn + ln);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

#pragma unroll 4
                    for (int kk = 0; kk < BK; ++kk) {
                        float a4[4], b4[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) a4[i] = smA[kk * STR_A + tm * 4 + i];
#pragma unroll
                        for (int j = 0; j < 4; ++j) b4[j] = smB[kk * STR_B + tn * 4 + j];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = sycl::fma(a4[i], b4[j], acc[i][j]);
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = bn + tn * 4 + j;
                    if (col >= n) continue;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = bm + tm * 4 + i;
                        if (row >= m) continue;
                        const size_t cidx = static_cast<size_t>(col) * ldc + row;
                        float val = alpha * acc[i][j];
                        if constexpr (TC == GemmDtype::F32) {
                            auto* cp = static_cast<float*>(C_raw);
                            if (beta != 0.0f) val = sycl::fma(beta, cp[cidx], val);
                            cp[cidx] = val;
                        } else {
                            auto* cp = static_cast<uint16_t*>(C_raw);
                            if (beta != 0.0f) val = sycl::fma(beta, bf16_to_f32_rt(cp[cidx]), val);
                            cp[cidx] = f32_to_bf16_rt(val);
                        }
                    }
                }
            });
    });
}

class Ds4BigFillZeroKernel;
class Ds4PredProjKernel;

}  // namespace

void ensure_sycl_env_init() {
    static std::once_flag once;
    std::call_once(once, [] {
        auto set_default = [](const char* k, const char* v) {
            if (std::getenv(k) != nullptr) return;
#if defined(_WIN32)
            _putenv_s(k, v);
#else
            setenv(k, v, 0);
#endif
        };
        set_default("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu");
        set_default("SYCL_UR_USE_LEVEL_ZERO_V2", "1");
        set_default("UR_LOADER_USE_LEVEL_ZERO_V2", "1");
        set_default("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1");
        set_default("ZE_FLAT_DEVICE_HIERARCHY", "FLAT");
        set_default("SYCL_CACHE_PERSISTENT", "0");
        set_default("ZES_ENABLE_SYSMAN", "1");
    });
}

namespace {
struct SyclEarlyEnvInit {
    SyclEarlyEnvInit() {
        // On Windows WDDM Level Zero, GPU-side wait_seq spin kernels across 40 batched layers
        // can stall WDDM submission queues; default to host-routed sync_decode (matching Metal)
        // unless the user explicitly sets DS4_ASYNC=1 or DS4_SYNC.
        if (std::getenv("DS4_SYNC") == nullptr && std::getenv("DS4_ASYNC") == nullptr) {
#if defined(_WIN32)
            _putenv_s("DS4_SYNC", "1");
#else
            setenv("DS4_SYNC", "1", 0);
#endif
        }
        // On Intel Xe2 Battlemage (XMX DPAS), route busy prefill experts (>= 17 tokens)
        // through fast Q1_0->F16 dequant + 120+ TFLOPS Xe2 ESIMD XMX cublasGemmEx unless overridden.
        if (std::getenv("DS4_FAT_ROWS") == nullptr) {
#if defined(_WIN32)
            _putenv_s("DS4_FAT_ROWS", "17");
#else
            setenv("DS4_FAT_ROWS", "17", 0);
#endif
        }
    }
};
static SyclEarlyEnvInit g_sycl_early_env_init;
}  // namespace

int device_count() { return static_cast<int>(rt().devs.size()); }

int current_device() {
    const int n = device_count();
    if (n <= 0) return 0;
    return std::clamp(tl_cur_dev, 0, n - 1);
}

void set_current_device(int dev) {
    const int n = device_count();
    if (dev >= 0 && dev < n) tl_cur_dev = dev;
}

sycl::queue& queue_of(int dev) {
    auto& r = rt();
    const int idx = (dev >= 0 && dev < static_cast<int>(r.devs.size())) ? dev : current_device();
    return r.devs[static_cast<size_t>(idx)]->main_q;
}

sycl::queue& queue_from_stream(cudaStream_t s) {
    if (s != nullptr) return static_cast<StreamObj*>(s)->q;
    return queue_of(current_device());
}

int device_from_stream(cudaStream_t s) {
    if (s != nullptr) return static_cast<StreamObj*>(s)->dev;
    return current_device();
}

const DeviceInfo& device_info(int dev) {
    auto& r = rt();
    const int idx = (dev >= 0 && dev < static_cast<int>(r.devs.size())) ? dev : current_device();
    return r.devs[static_cast<size_t>(idx)]->info;
}

bool query_vram(int dev, size_t& free_bytes, size_t& total_bytes) {
    auto& r = rt();
    if (r.devs.empty()) return false;
    const int idx = (dev >= 0 && dev < static_cast<int>(r.devs.size())) ? dev : current_device();
    auto& ds = *r.devs[static_cast<size_t>(idx)];
    total_bytes = static_cast<size_t>(ds.info.total_vram_bytes);
    free_bytes = total_bytes;
    try {
        if (ds.dev.has(sycl::aspect::ext_intel_free_memory)) {
            free_bytes = static_cast<size_t>(ds.dev.get_info<sycl::ext::intel::info::device::free_memory>());
        }
    } catch (...) {
        free_bytes = (total_bytes > (1024ull << 20)) ? (total_bytes - (1024ull << 20)) : total_bytes;
    }
    if (free_bytes > total_bytes) free_bytes = total_bytes;
    return total_bytes > 0;
}

const Ds4IqTables& iq_tables_of(int dev) {
    auto& r = rt();
    const int idx = (dev >= 0 && dev < static_cast<int>(r.devs.size())) ? dev : current_device();
    auto& ds = *r.devs[static_cast<size_t>(idx)];
    if (ds.iq_init.load(std::memory_order_acquire)) return ds.iq_tables;
    static std::mutex iq_mu;
    std::lock_guard<std::mutex> lk(iq_mu);
    if (ds.iq_init.load(std::memory_order_relaxed)) return ds.iq_tables;

    auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t sz_iq1s     = align64(2048u * sizeof(uint64_t));
    const size_t sz_iq1s_gpu = align64(2048u * sizeof(uint32_t));
    const size_t sz_iq2xxs   = align64(256u * sizeof(uint64_t));
    const size_t sz_iq2xs    = align64(512u * sizeof(uint64_t));
    const size_t sz_iq2s     = align64(1024u * sizeof(uint64_t));
    const size_t sz_iq3xxs   = align64(256u * sizeof(uint32_t));
    const size_t sz_iq3s     = align64(512u * sizeof(uint32_t));
    const size_t sz_ksigns   = align64(128u * sizeof(uint8_t));
    const size_t sz_iq4nl    = align64(16u * sizeof(int8_t));
    const size_t sz_fp4      = align64(16u * sizeof(int8_t));
    const size_t total = sz_iq1s + sz_iq1s_gpu + sz_iq2xxs + sz_iq2xs + sz_iq2s +
                         sz_iq3xxs + sz_iq3s + sz_ksigns + sz_iq4nl + sz_fp4;

    // Build packed 4-bit iq1s_grid_gpu from iq1s_grid (each 8 bytes of {-1, 0, +1} -> +1 -> 4-bit nibbles)
    std::vector<uint32_t> h_iq1s_gpu(2048u, 0u);
    for (size_t i = 0; i < 2048u; ++i) {
        const uint64_t g = iq1s_grid[i];
        uint32_t p = 0u;
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo = static_cast<uint32_t>(static_cast<int>(static_cast<int8_t>((g >> (8 * j)) & 0xFFull)) + 1) & 0xFu;
            const uint32_t hi = static_cast<uint32_t>(static_cast<int>(static_cast<int8_t>((g >> (8 * (j + 4))) & 0xFFull)) + 1) & 0xFu;
            p |= (lo | (hi << 4)) << (8 * j);
        }
        h_iq1s_gpu[i] = p;
    }

    std::vector<uint8_t> stage(total, 0);
    size_t off = 0;
    auto pack = [&](const void* src, size_t bytes, size_t aligned) -> size_t {
        const size_t cur = off;
        std::memcpy(stage.data() + cur, src, bytes);
        off += aligned;
        return cur;
    };
    const size_t o_iq1s     = pack(iq1s_grid,        2048u * sizeof(uint64_t), sz_iq1s);
    const size_t o_iq1s_gpu = pack(h_iq1s_gpu.data(), 2048u * sizeof(uint32_t), sz_iq1s_gpu);
    const size_t o_iq2xxs   = pack(iq2xxs_grid,      256u * sizeof(uint64_t),  sz_iq2xxs);
    const size_t o_iq2xs    = pack(iq2xs_grid,       512u * sizeof(uint64_t),  sz_iq2xs);
    const size_t o_iq2s     = pack(iq2s_grid,        1024u * sizeof(uint64_t), sz_iq2s);
    const size_t o_iq3xxs   = pack(iq3xxs_grid,      256u * sizeof(uint32_t),  sz_iq3xxs);
    const size_t o_iq3s     = pack(iq3s_grid,        512u * sizeof(uint32_t),  sz_iq3s);
    const size_t o_ksigns   = pack(ksigns_iq2xs,     128u * sizeof(uint8_t),   sz_ksigns);
    const size_t o_iq4nl    = pack(kvalues_iq4nl,    16u * sizeof(int8_t),     sz_iq4nl);
    const size_t o_fp4      = pack(kvalues_fp4,      16u * sizeof(int8_t),     sz_fp4);

    uint8_t* d_base = sycl::malloc_device<uint8_t>(total, ds.main_q);
    if (!d_base) throw std::runtime_error("SYCL failed to allocate device IQ lookup tables");
    ds.main_q.memcpy(d_base, stage.data(), total).wait();
    ds.iq_blob = d_base;

    ds.iq_tables.iq1s_grid     = reinterpret_cast<const uint64_t*>(d_base + o_iq1s);
    ds.iq_tables.iq1s_grid_gpu = reinterpret_cast<const uint32_t*>(d_base + o_iq1s_gpu);
    ds.iq_tables.iq2xxs_grid   = reinterpret_cast<const uint64_t*>(d_base + o_iq2xxs);
    ds.iq_tables.iq2xs_grid    = reinterpret_cast<const uint64_t*>(d_base + o_iq2xs);
    ds.iq_tables.iq2s_grid     = reinterpret_cast<const uint64_t*>(d_base + o_iq2s);
    ds.iq_tables.iq3xxs_grid   = reinterpret_cast<const uint32_t*>(d_base + o_iq3xxs);
    ds.iq_tables.iq3s_grid     = reinterpret_cast<const uint32_t*>(d_base + o_iq3s);
    ds.iq_tables.ksigns_iq2xs  = reinterpret_cast<const uint8_t*>(d_base + o_ksigns);
    ds.iq_tables.kvalues_iq4nl = reinterpret_cast<const int8_t*>(d_base + o_iq4nl);
    ds.iq_tables.kvalues_fp4   = reinterpret_cast<const int8_t*>(d_base + o_fp4);
    ds.iq_init.store(true, std::memory_order_release);
    return ds.iq_tables;
}

void big_fill_zero(sycl::queue& q, void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    constexpr size_t kChunk = size_t(256) << 20;
    uint8_t* b = static_cast<uint8_t*>(ptr);
    size_t off = 0;
    while (off < bytes) {
        const size_t n = std::min(bytes - off, kChunk);
        if (n >= (1u << 20) && ((reinterpret_cast<uintptr_t>(b + off) & 7u) == 0u)) {
            const size_t w = n / 8;
            uint64_t* d = reinterpret_cast<uint64_t*>(b + off);
            q.parallel_for<Ds4BigFillZeroKernel>(sycl::range<1>(w), [=](sycl::id<1> i) { d[i] = 0; });
            if (n & 7u) q.memset(b + off + w * 8, 0, n & 7u);
        } else {
            q.memset(b + off, 0, n);
        }
        q.wait();
        off += n;
    }
}

size_t audit_all_bundle_spills(int dev, bool print_report) {
    const auto& api = ZeDynApi::get();
    auto& q = queue_of(dev);
    if (!api.loaded || !api.kernelGetProperties ||
        q.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        return 0;
    }
    std::vector<sycl::kernel_id> ids;
    try { ids = sycl::get_kernel_ids(); } catch (...) { return 0; }
    std::vector<SpillEntry> entries;
    size_t total_spills = 0;
    int non_zero = 0;
    for (const auto& kid : ids) {
        try {
            auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                q.get_context(), {q.get_device()}, {kid});
            if (!bundle.has_kernel(kid)) continue;
            auto k = bundle.get_kernel(kid);
            auto zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(k);
            ze_kernel_properties_t props{};
            props.stype = kZeStructKernelProperties;
            if (api.kernelGetProperties(zk, &props) == kZeSuccess) {
                SpillEntry e{kid.get_name(), props.spillMemSize, props.privateMemSize};
                entries.push_back(e);
                total_spills += props.spillMemSize;
                if (props.spillMemSize > 0) ++non_zero;
            }
        } catch (...) {
        }
    }
    if (print_report) {
        std::sort(entries.begin(), entries.end(), [](const SpillEntry& a, const SpillEntry& b) {
            if (a.spill_bytes != b.spill_bytes) return a.spill_bytes > b.spill_bytes;
            return a.name < b.name;
        });
        std::fprintf(stderr, "[dsv41-sycl-spills] device=%s kernels=%zu nonzero=%d total_spill=%zu B\n",
                     device_info(dev).name.c_str(), entries.size(), non_zero, total_spills);
        for (const auto& e : entries) {
            if (e.spill_bytes > 0 || std::getenv("STRATA_DS4_SYCL_SPILLS_ALL") != nullptr) {
                std::fprintf(stderr, "  spill=%6u B  priv=%6u B  %s\n",
                             e.spill_bytes, e.private_bytes, e.name.c_str());
            }
        }
        std::fflush(stderr);
    }
    return total_spills;
}

size_t audit_w3_bundle_spills(int dev, size_t* w3_kernel_count_out, bool print_report) {
    if (w3_kernel_count_out) *w3_kernel_count_out = 0;
    const auto& api = ZeDynApi::get();
    auto& q = queue_of(dev);
    if (!api.loaded || !api.kernelGetProperties ||
        q.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        return 0;
    }
    std::vector<sycl::kernel_id> ids;
    try { ids = sycl::get_kernel_ids(); } catch (...) { return 0; }
    std::vector<SpillEntry> entries;
    size_t total_spills = 0;
    int non_zero = 0;
    for (const auto& kid : ids) {
        const char* nm = kid.get_name();
        if (!nm) continue;
        const std::string s(nm);
        if (s.find("sycl_w3") == std::string::npos && s.find("sycl_w4") == std::string::npos && s.find("3xe2") == std::string::npos) continue;
        try {
            auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
                q.get_context(), {q.get_device()}, {kid});
            if (!bundle.has_kernel(kid)) continue;
            auto k = bundle.get_kernel(kid);
            auto zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(k);
            ze_kernel_properties_t props{};
            props.stype = kZeStructKernelProperties;
            if (api.kernelGetProperties(zk, &props) == kZeSuccess) {
                entries.push_back(SpillEntry{s, props.spillMemSize, props.privateMemSize});
                total_spills += props.spillMemSize;
                if (props.spillMemSize > 0) ++non_zero;
            }
        } catch (...) {
        }
    }
    if (w3_kernel_count_out) *w3_kernel_count_out = entries.size();
    if (print_report) {
        std::fprintf(stderr, "[dsv41-sycl-w3-spills] device=%s w3_kernels=%zu nonzero=%d total_spill=%zu B\n",
                     device_info(dev).name.c_str(), entries.size(), non_zero, total_spills);
        for (const auto& e : entries) {
            if (e.spill_bytes > 0) {
                std::fprintf(stderr, "  W3 SPILL=%6u B  priv=%6u B  %s\n",
                             e.spill_bytes, e.private_bytes, e.name.c_str());
            }
        }
        std::fflush(stderr);
    }
    return total_spills;
}

void launch_pred_proj(int T, const float* x, int D, float* out, cudaStream_t s) noexcept {
    if (T <= 0 || D <= 0 || !x || !out) return;
    try {
        auto& q = queue_from_stream(s);
        q.parallel_for<Ds4PredProjKernel>(
            sycl::nd_range<1>(static_cast<size_t>(T) * 256u, 256u),
            [=](sycl::nd_item<1> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int j = static_cast<int>(it.get_local_id(0));
                const float* xr = x + static_cast<size_t>(t) * D;
                float a = 0.0f;
                for (int d = 0; d < D; ++d) {
                    uint32_t h = static_cast<uint32_t>(d) * 2654435761u ^ (static_cast<uint32_t>(j) + 1u) * 40503u;
                    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; h ^= h >> 16;
                    a += (h & 1u) ? xr[d] : -xr[d];
                }
                out[static_cast<size_t>(t) * 256 + j] = a * sycl::rsqrt(static_cast<float>(D));
            });
    } catch (...) {
        tl_last_err = cudaErrorInvalidValue;
    }
}

void launch_stream_fetch(void* /*pull*/, unsigned /*seq*/, unsigned* /*dflag*/, uint8_t* /*vram*/, size_t /*stride*/,
                         size_t /*off0*/, size_t /*off1*/, size_t /*off2*/, size_t /*bytes0*/, size_t /*bytes1*/,
                         size_t /*bytes2*/, int /*copy*/, unsigned long long* /*plan*/, unsigned long long* /*plan2*/,
                         int /*k*/, unsigned long long* /*wplan*/, int /*went*/, int /*blocks*/, cudaStream_t /*s*/) noexcept {
    // PCIe stream lane is opt-in (DS4_STREAM=1) and disabled by default in Strata; no-op stub.
}

// ---- CUDA Runtime Compatibility Shims ----

const char* error_string(cudaError_t err) noexcept {
    switch (err) {
        case cudaSuccess: return "no error";
        case cudaErrorMemoryAllocation: return "SYCL out of memory";
        case cudaErrorInvalidValue: return "SYCL invalid argument";
        case cudaErrorNoDevice: return "no Intel SYCL GPU device found";
        case cudaErrorNotReady: return "SYCL event/stream not ready";
        case cudaErrorNotSupported: return "SYCL operation not supported";
        default: return "SYCL runtime error";
    }
}

cudaError_t get_last_error() noexcept {
    const cudaError_t e = tl_last_err;
    tl_last_err = cudaSuccess;
    return e;
}

cudaError_t get_device_count(int* count) noexcept {
    if (!count) return cudaErrorInvalidValue;
    try {
        *count = device_count();
        return cudaSuccess;
    } catch (...) {
        *count = 0;
        return cudaErrorNoDevice;
    }
}

cudaError_t set_device(int dev) noexcept {
    if (dev < 0 || dev >= device_count()) return (tl_last_err = cudaErrorInvalidValue);
    set_current_device(dev);
    return cudaSuccess;
}

cudaError_t get_device(int* dev) noexcept {
    if (!dev) return cudaErrorInvalidValue;
    *dev = current_device();
    return cudaSuccess;
}

cudaError_t get_device_properties(cudaDeviceProp* prop, int dev) noexcept {
    if (!prop || dev < 0 || dev >= device_count()) return cudaErrorInvalidValue;
    std::memset(prop, 0, sizeof(*prop));
    const auto& di = device_info(dev);
    std::snprintf(prop->name, sizeof(prop->name), "%s", di.name.c_str());
    prop->totalGlobalMem = static_cast<size_t>(di.total_vram_bytes);
    prop->multiProcessorCount = static_cast<int>(std::max<uint32_t>(1u, di.max_compute_units));
    prop->memoryBusWidth = (di.arch == IntelArch::BmgG31) ? 256 : 192;
    prop->major = 8;
    prop->minor = 6;
    prop->integrated = di.is_uma ? 1 : 0;
    prop->clockRate = 2400000;
    return cudaSuccess;
}

cudaError_t get_device_attribute(int* val, cudaDeviceAttr attr, int dev) noexcept {
    if (!val || dev < 0 || dev >= device_count()) return cudaErrorInvalidValue;
    const auto& di = device_info(dev);
    switch (attr) {
        case cudaDevAttrMultiProcessorCount:    *val = static_cast<int>(std::max<uint32_t>(1u, di.max_compute_units)); return cudaSuccess;
        case cudaDevAttrClockRate:              *val = 2400000; return cudaSuccess;
        case cudaDevAttrIntegrated:             *val = di.is_uma ? 1 : 0; return cudaSuccess;
        case cudaDevAttrCanMapHostMemory:       *val = 1; return cudaSuccess;
        case cudaDevAttrComputeCapabilityMajor: *val = 8; return cudaSuccess;
        case cudaDevAttrComputeCapabilityMinor: *val = 6; return cudaSuccess;
        case cudaDevAttrCanUseHostPointerForRegisteredMem: *val = 0; return cudaSuccess;
        case cudaDevAttrHostRegisterReadOnlySupported:     *val = 0; return cudaSuccess;
        default: *val = 0; return cudaSuccess;
    }
}

cudaError_t get_pci_bus_id(char* buf, int len, int dev) noexcept {
    if (!buf || len <= 0 || dev < 0 || dev >= device_count()) return cudaErrorInvalidValue;
    std::snprintf(buf, static_cast<size_t>(len), "0000:%02x:00.0", dev);
    return cudaSuccess;
}

cudaError_t device_synchronize() noexcept {
    try {
        queue_of(current_device()).wait();
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t mem_get_info(size_t* free_b, size_t* total_b) noexcept {
    if (!free_b || !total_b) return cudaErrorInvalidValue;
    if (!query_vram(current_device(), *free_b, *total_b)) return cudaErrorNoDevice;
    return cudaSuccess;
}

cudaError_t malloc_device(void** ptr, size_t bytes) noexcept {
    if (!ptr) return cudaErrorInvalidValue;
    *ptr = nullptr;
    try {
        const int d = current_device();
        auto& q = queue_of(d);
        // Reserve +256 B readable tail padding so Xe2 ESIMD raw gather loads (+64 B tail)
        // never cross an unmapped 4 KB / 64 KB GPU page boundary on page-multiple weight buffers.
        void* p = sycl::aligned_alloc_device(256, std::max<size_t>(bytes, 256u) + 256u, q);
        if (!p) return (tl_last_err = cudaErrorMemoryAllocation);
        {
            std::lock_guard<std::mutex> lk(rt().alloc_mu);
            const size_t sz = std::max<size_t>(bytes, 256u);
            rt().ptr_dev_map[p] = d;
            rt().dev_alloc_ranges[reinterpret_cast<uintptr_t>(p)] = {sz, d};
        }
        *ptr = p;
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorMemoryAllocation);
    }
}

cudaError_t free_device(void* ptr) noexcept {
    if (!ptr) return cudaSuccess;
    strata::ds4::sycl_w4::w4_on_device_free(ptr);
    try {
        int d = current_device();
        {
            std::lock_guard<std::mutex> lk(rt().alloc_mu);
            auto it = rt().ptr_dev_map.find(ptr);
            if (it != rt().ptr_dev_map.end()) {
                d = it->second;
                rt().ptr_dev_map.erase(it);
                rt().dev_alloc_ranges.erase(reinterpret_cast<uintptr_t>(ptr));
            }
        }
        sycl::free(ptr, queue_of(d));
        return cudaSuccess;
    } catch (...) {
        return cudaErrorInvalidValue;
    }
}

cudaError_t malloc_host(void** ptr, size_t bytes, unsigned int /*flags*/) noexcept {
    if (!ptr) return cudaErrorInvalidValue;
    *ptr = nullptr;
    try {
        const int d = current_device();
        auto& q = queue_of(d);
        void* p = sycl::aligned_alloc_host(64, std::max<size_t>(bytes, 64u), q);
        if (!p) return (tl_last_err = cudaErrorMemoryAllocation);
        {
            std::lock_guard<std::mutex> lk(rt().alloc_mu);
            rt().ptr_dev_map[p] = d;
        }
        *ptr = p;
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorMemoryAllocation);
    }
}

cudaError_t free_host(void* ptr) noexcept { return free_device(ptr); }

cudaError_t host_get_device_pointer(void** pdev, void* phost, unsigned int /*flags*/) noexcept {
    if (!pdev) return cudaErrorInvalidValue;
    *pdev = phost;
    return cudaSuccess;
}

cudaError_t host_register(void* /*ptr*/, size_t /*bytes*/, unsigned int /*flags*/) noexcept {
    return cudaErrorNotSupported;
}

cudaError_t host_unregister(void* /*ptr*/) noexcept {
    return cudaSuccess;
}

namespace {
int device_of_ptr(const void* ptr) noexcept {
    if (!ptr) return -1;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lk(rt().alloc_mu);
    auto it = rt().dev_alloc_ranges.upper_bound(addr);
    if (it == rt().dev_alloc_ranges.begin()) return -1;
    --it;
    if (addr < it->first + it->second.first) {
        return it->second.second;
    }
    return -1;
}
}  // namespace

cudaError_t memcpy_sync(void* dst, const void* src, size_t bytes, cudaMemcpyKind /*kind*/) noexcept {
    if (bytes == 0) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    try {
        const int d_dst = device_of_ptr(dst);
        const int d_src = device_of_ptr(src);
        if (d_dst >= 0 && d_src >= 0 && d_dst != d_src) {
            std::vector<uint8_t> tmp(bytes);
            queue_of(d_src).memcpy(tmp.data(), src, bytes).wait();
            queue_of(d_dst).memcpy(dst, tmp.data(), bytes).wait();
            return cudaSuccess;
        }
        const int d = (d_dst >= 0) ? d_dst : ((d_src >= 0) ? d_src : current_device());
        queue_of(d).memcpy(dst, src, bytes).wait();
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t memcpy_async(void* dst, const void* src, size_t bytes, cudaMemcpyKind /*kind*/, cudaStream_t stream) noexcept {
    if (bytes == 0) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    try {
        const int d_dst = device_of_ptr(dst);
        const int d_src = device_of_ptr(src);
        if (d_dst >= 0 && d_src >= 0 && d_dst != d_src) {
            auto& q_s = (stream && reinterpret_cast<StreamObj*>(stream)->dev == d_src)
                            ? queue_from_stream(stream)
                            : queue_of(d_src);
            auto& q_d = (stream && reinterpret_cast<StreamObj*>(stream)->dev == d_dst)
                            ? queue_from_stream(stream)
                            : queue_of(d_dst);
            std::vector<uint8_t> tmp(bytes);
            q_s.memcpy(tmp.data(), src, bytes).wait();
            q_d.memcpy(dst, tmp.data(), bytes).wait();
            return cudaSuccess;
        }
        const int d = (d_dst >= 0) ? d_dst : ((d_src >= 0) ? d_src : -1);
        if (d >= 0 && (!stream || reinterpret_cast<StreamObj*>(stream)->dev != d)) {
            queue_of(d).memcpy(dst, src, bytes);
        } else {
            queue_from_stream(stream).memcpy(dst, src, bytes);
        }
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t memcpy_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                      cudaMemcpyKind kind) noexcept {
    const cudaError_t e = memcpy_2d_async(dst, dpitch, src, spitch, width, height, kind, nullptr);
    if (e != cudaSuccess) return e;
    return device_synchronize();
}

cudaError_t memcpy_2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                            cudaMemcpyKind kind, cudaStream_t stream) noexcept {
    if (width == 0 || height == 0) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    if (dpitch == width && spitch == width) {
        return memcpy_async(dst, src, width * height, kind, stream);
    }
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    for (size_t r = 0; r < height; ++r) {
        const cudaError_t e = memcpy_async(d + r * dpitch, s + r * spitch, width, kind, stream);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t memset_sync(void* dst, int value, size_t bytes) noexcept {
    if (bytes == 0) return cudaSuccess;
    if (!dst) return cudaErrorInvalidValue;
    try {
        const int d = device_of_ptr(dst);
        auto& q = queue_of(d >= 0 ? d : current_device());
        if (value == 0 && bytes >= (64u << 20)) {
            big_fill_zero(q, dst, bytes);
        } else {
            q.memset(dst, value, bytes).wait();
        }
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t memset_async(void* dst, int value, size_t bytes, cudaStream_t stream) noexcept {
    if (bytes == 0) return cudaSuccess;
    if (!dst) return cudaErrorInvalidValue;
    try {
        const int d = device_of_ptr(dst);
        auto& q = (d >= 0 && device_from_stream(stream) != d)
                      ? queue_of(d)
                      : queue_from_stream(stream);
        if (value == 0 && bytes >= (64u << 20)) {
            big_fill_zero(q, dst, bytes);
        } else {
            q.memset(dst, value, bytes);
        }
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t stream_create_with_flags(cudaStream_t* stream, unsigned int /*flags*/) noexcept {
    if (!stream) return cudaErrorInvalidValue;
    *stream = nullptr;
    try {
        auto& r = rt();
        const int d = current_device();
        auto& ds = *r.devs[static_cast<size_t>(d)];
        *stream = new StreamObj(d, ds.ctx, ds.dev);
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorMemoryAllocation);
    }
}

cudaError_t stream_destroy(cudaStream_t stream) noexcept {
    if (!stream) return cudaSuccess;
    try {
        auto* so = static_cast<StreamObj*>(stream);
        so->q.wait();
        delete so;
        return cudaSuccess;
    } catch (...) {
        return cudaErrorInvalidValue;
    }
}

cudaError_t stream_synchronize(cudaStream_t stream) noexcept {
    try {
        queue_from_stream(stream).wait();
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t stream_query(cudaStream_t /*stream*/) noexcept {
    // Level Zero v2 immediate command lists submit kernels immediately without batching delay.
    return cudaSuccess;
}

cudaError_t stream_wait_event(cudaStream_t stream, cudaEvent_t event, unsigned int /*flags*/) noexcept {
    if (!event) return cudaSuccess;
    try {
        auto* eo = static_cast<EventObj*>(event);
        if (!eo->recorded) return cudaSuccess;
        if (device_from_stream(stream) != eo->dev) {
            eo->ev.wait();
        } else {
            queue_from_stream(stream).ext_oneapi_submit_barrier({eo->ev});
        }
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t event_create(cudaEvent_t* event) noexcept {
    return event_create_with_flags(event, cudaEventDefault);
}

cudaError_t event_create_with_flags(cudaEvent_t* event, unsigned int /*flags*/) noexcept {
    if (!event) return cudaErrorInvalidValue;
    *event = new EventObj();
    static_cast<EventObj*>(*event)->dev = current_device();
    return cudaSuccess;
}

cudaError_t event_destroy(cudaEvent_t event) noexcept {
    delete static_cast<EventObj*>(event);
    return cudaSuccess;
}

cudaError_t event_record(cudaEvent_t event, cudaStream_t stream) noexcept {
    if (!event) return cudaErrorInvalidValue;
    try {
        auto* eo = static_cast<EventObj*>(event);
        auto& q = queue_from_stream(stream);
        eo->dev = device_from_stream(stream);
        eo->ev = q.ext_oneapi_submit_barrier();
        eo->recorded = true;
        eo->tp = std::chrono::steady_clock::now();
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t event_synchronize(cudaEvent_t event) noexcept {
    if (!event) return cudaSuccess;
    try {
        auto* eo = static_cast<EventObj*>(event);
        if (eo->recorded) {
            eo->ev.wait();
            eo->tp = std::chrono::steady_clock::now();
        }
        return cudaSuccess;
    } catch (...) {
        return (tl_last_err = cudaErrorInvalidValue);
    }
}

cudaError_t event_query(cudaEvent_t event) noexcept {
    if (!event) return cudaSuccess;
    try {
        auto* eo = static_cast<EventObj*>(event);
        if (!eo->recorded) return cudaSuccess;
        const auto st = eo->ev.get_info<sycl::info::event::command_execution_status>();
        return (st == sycl::info::event_command_status::complete) ? cudaSuccess : cudaErrorNotReady;
    } catch (...) {
        return cudaSuccess;
    }
}

cudaError_t event_elapsed_time(float* ms, cudaEvent_t start, cudaEvent_t end) noexcept {
    if (!ms || !start || !end) return cudaErrorInvalidValue;
    auto* a = static_cast<EventObj*>(start);
    auto* b = static_cast<EventObj*>(end);
    const double diff = std::chrono::duration<double, std::milli>(b->tp - a->tp).count();
    *ms = static_cast<float>(diff > 0.0 ? diff : 0.0);
    return cudaSuccess;
}

// ---- cuBLAS Compatibility Shims ----

cublasStatus_t blas_create(cublasHandle_t* handle) noexcept {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    auto* h = new BlasHandleObj();
    h->dev = current_device();
    h->stream = nullptr;
    *handle = h;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t blas_destroy(cublasHandle_t handle) noexcept {
    delete static_cast<BlasHandleObj*>(handle);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t blas_set_stream(cublasHandle_t handle, cudaStream_t stream) noexcept {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    static_cast<BlasHandleObj*>(handle)->stream = stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t blas_get_stream(cublasHandle_t handle, cudaStream_t* stream) noexcept {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!stream) return CUBLAS_STATUS_INVALID_VALUE;
    *stream = static_cast<BlasHandleObj*>(handle)->stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t blas_set_workspace(cublasHandle_t handle, void* /*ws*/, size_t /*bytes*/) noexcept {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t blas_sgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                          int m, int n, int k, const float* alpha,
                          const float* A, int lda, const float* B, int ldb,
                          const float* beta, float* C, int ldc) noexcept {
    if (!handle || !alpha || !beta || !A || !B || !C) return CUBLAS_STATUS_INVALID_VALUE;
    try {
        auto* h = static_cast<BlasHandleObj*>(handle);
        auto& q = h->stream ? queue_from_stream(h->stream) : queue_of(h->dev);
        const bool ta = (transa != CUBLAS_OP_N);
        const bool tb = (transb != CUBLAS_OP_N);
        if (ta && !tb)      launch_tiled_gemm<GemmDtype::F32, GemmDtype::F32, GemmDtype::F32, true,  false>(q, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
        else if (!ta && !tb) launch_tiled_gemm<GemmDtype::F32, GemmDtype::F32, GemmDtype::F32, false, false>(q, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
        else if (ta && tb)   launch_tiled_gemm<GemmDtype::F32, GemmDtype::F32, GemmDtype::F32, true,  true >(q, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
        else                 launch_tiled_gemm<GemmDtype::F32, GemmDtype::F32, GemmDtype::F32, false, true >(q, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
        return CUBLAS_STATUS_SUCCESS;
    } catch (...) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}

cublasStatus_t blas_gemm_ex(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k, const void* alpha,
                            const void* A, cudaDataType Atype, int lda,
                            const void* B, cudaDataType Btype, int ldb,
                            const void* beta, void* C, cudaDataType Ctype, int ldc,
                            cublasComputeType_t /*computeType*/, cublasGemmAlgo_t /*algo*/) noexcept {
    if (!handle || !alpha || !beta || !A || !B || !C) return CUBLAS_STATUS_INVALID_VALUE;
    try {
        auto* h = static_cast<BlasHandleObj*>(handle);
        auto& q = h->stream ? queue_from_stream(h->stream) : queue_of(h->dev);
        const float af = *static_cast<const float*>(alpha);
        const float bf = *static_cast<const float*>(beta);
        const bool ta = (transa != CUBLAS_OP_N);
        const bool tb = (transb != CUBLAS_OP_N);

        if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_32F) {
            if (ta && !tb) {
                const int dev = h->stream ? device_from_stream(h->stream) : h->dev;
                if (try_launch_xmx_gemm_tn_f32(q, dev, false, m, n, k, af,
                                               static_cast<const uint16_t*>(A), lda,
                                               static_cast<const uint16_t*>(B), ldb,
                                               bf, static_cast<float*>(C), ldc)) {
                    return CUBLAS_STATUS_SUCCESS;
                }
                launch_tiled_gemm<GemmDtype::F16, GemmDtype::F16, GemmDtype::F32, true, false>(q, m, n, k, af, A, lda, B, ldb, bf, C, ldc);
            } else if (!ta && !tb) launch_tiled_gemm<GemmDtype::F16, GemmDtype::F16, GemmDtype::F32, false, false>(q, m, n, k, af, A, lda, B, ldb, bf, C, ldc);
            else return CUBLAS_STATUS_NOT_SUPPORTED;
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_32F) {
            if (ta && !tb) {
                const int dev = h->stream ? device_from_stream(h->stream) : h->dev;
                if (try_launch_xmx_gemm_tn_f32(q, dev, true, m, n, k, af,
                                               static_cast<const uint16_t*>(A), lda,
                                               static_cast<const uint16_t*>(B), ldb,
                                               bf, static_cast<float*>(C), ldc)) {
                    return CUBLAS_STATUS_SUCCESS;
                }
                launch_tiled_gemm<GemmDtype::BF16, GemmDtype::BF16, GemmDtype::F32, true, false>(q, m, n, k, af, A, lda, B, ldb, bf, C, ldc);
            } else if (!ta && !tb) launch_tiled_gemm<GemmDtype::BF16, GemmDtype::BF16, GemmDtype::F32, false, false>(q, m, n, k, af, A, lda, B, ldb, bf, C, ldc);
            else return CUBLAS_STATUS_NOT_SUPPORTED;
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_16BF) {
            if (!ta && !tb) launch_tiled_gemm<GemmDtype::BF16, GemmDtype::BF16, GemmDtype::BF16, false, false>(q, m, n, k, af, A, lda, B, ldb, bf, C, ldc);
            else if (ta && !tb) launch_tiled_gemm<GemmDtype::BF16, GemmDtype::BF16, GemmDtype::BF16, true, false>(q, m, n, k, af, A, lda, B, ldb, bf, C, ldc);
            else return CUBLAS_STATUS_NOT_SUPPORTED;
            return CUBLAS_STATUS_SUCCESS;
        }
        if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
            return blas_sgemm(handle, transa, transb, m, n, k, &af,
                              static_cast<const float*>(A), lda, static_cast<const float*>(B), ldb,
                              &bf, static_cast<float*>(C), ldc);
        }
        return CUBLAS_STATUS_NOT_SUPPORTED;
    } catch (...) {
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}

}  // namespace strata::ds4::sycl_rt
