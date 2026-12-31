// engine/src/glimmer/sycl/glimmer_sycl_rt.dp.cpp
// Cleanroom Intel Arc SYCL runtime, dynamic Level Zero ABI (Windows + Linux),
// VMM elastic KV helper, device IQ tables, and zeKernelGetProperties() spill auditor.

#include "sycl_rt.hpp"
#include "cuda_runtime.h"
#include "nc_iq_tables.hpp"

#include <sycl/ext/oneapi/backend/level_zero.hpp>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define GLIMMER_ZE_CALL __cdecl
#else
#include <dlfcn.h>
#define GLIMMER_ZE_CALL
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::glimmer::sycl_rt {

namespace {

// Minimal Level Zero C ABI definitions (no external Level Zero SDK dependency).
typedef struct _ze_context_handle_t* ze_context_handle_t;
typedef struct _ze_device_handle_t* ze_device_handle_t;
typedef struct _ze_physical_mem_handle_t* ze_physical_mem_handle_t;
typedef struct _ze_kernel_handle_t* ze_kernel_handle_t;
typedef struct _ze_module_handle_t* ze_module_handle_t;
typedef int32_t ze_result_t;
constexpr ze_result_t kZeSuccess = 0;

typedef uint32_t ze_structure_type_t;
constexpr ze_structure_type_t kZeStructPhysicalMemDesc = 0x00000017;
constexpr ze_structure_type_t kZeStructKernelProperties = 0x00010006;

struct ze_physical_mem_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t flags;
    size_t size;
};

struct ze_kernel_uuid_t {
    uint8_t kid[16];
    uint8_t mid[16];
};

struct ze_kernel_properties_t {
    ze_structure_type_t stype;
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
    ze_result_t (GLIMMER_ZE_CALL *virtualMemQueryPageSize)(
        ze_context_handle_t, ze_device_handle_t, size_t, size_t*) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *virtualMemReserve)(
        ze_context_handle_t, const void*, size_t, void**) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *virtualMemFree)(
        ze_context_handle_t, const void*, size_t) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *physicalMemCreate)(
        ze_context_handle_t, ze_device_handle_t, ze_physical_mem_desc_t*, ze_physical_mem_handle_t*) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *physicalMemDestroy)(
        ze_context_handle_t, ze_physical_mem_handle_t) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *virtualMemMap)(
        ze_context_handle_t, const void*, size_t, ze_physical_mem_handle_t, size_t, int32_t) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *virtualMemUnmap)(
        ze_context_handle_t, const void*, size_t) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *kernelGetProperties)(
        ze_kernel_handle_t, ze_kernel_properties_t*) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *kernelGetName)(
        ze_kernel_handle_t, size_t*, char*) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *moduleGetKernelNames)(
        ze_module_handle_t, uint32_t*, const char**) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *kernelCreate)(
        ze_module_handle_t, const void*, ze_kernel_handle_t*) = nullptr;
    ze_result_t (GLIMMER_ZE_CALL *kernelDestroy)(
        ze_kernel_handle_t) = nullptr;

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
            api.virtualMemQueryPageSize = reinterpret_cast<decltype(api.virtualMemQueryPageSize)>(sym("zeVirtualMemQueryPageSize"));
            api.virtualMemReserve       = reinterpret_cast<decltype(api.virtualMemReserve)>(sym("zeVirtualMemReserve"));
            api.virtualMemFree          = reinterpret_cast<decltype(api.virtualMemFree)>(sym("zeVirtualMemFree"));
            api.physicalMemCreate       = reinterpret_cast<decltype(api.physicalMemCreate)>(sym("zePhysicalMemCreate"));
            api.physicalMemDestroy      = reinterpret_cast<decltype(api.physicalMemDestroy)>(sym("zePhysicalMemDestroy"));
            api.virtualMemMap           = reinterpret_cast<decltype(api.virtualMemMap)>(sym("zeVirtualMemMap"));
            api.virtualMemUnmap         = reinterpret_cast<decltype(api.virtualMemUnmap)>(sym("zeVirtualMemUnmap"));
            api.kernelGetProperties     = reinterpret_cast<decltype(api.kernelGetProperties)>(sym("zeKernelGetProperties"));
            api.kernelGetName           = reinterpret_cast<decltype(api.kernelGetName)>(sym("zeKernelGetName"));
            api.moduleGetKernelNames    = reinterpret_cast<decltype(api.moduleGetKernelNames)>(sym("zeModuleGetKernelNames"));
            api.kernelCreate            = reinterpret_cast<decltype(api.kernelCreate)>(sym("zeKernelCreate"));
            api.kernelDestroy           = reinterpret_cast<decltype(api.kernelDestroy)>(sym("zeKernelDestroy"));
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

struct DevState {
    sycl::device dev;
    sycl::context ctx;
    sycl::queue main_q;
    sycl::queue copy_q;
    DeviceInfo info;
    SyclIqTables iq_tables;
    bool iq_init = false;
    void* iq_blob = nullptr;

    DevState(const sycl::device& d, int idx)
        : dev(d),
          ctx(d),
          main_q(ctx, d, sycl::property_list{sycl::property::queue::in_order{}}),
          copy_q(ctx, d, sycl::property_list{sycl::property::queue::in_order{}}) {
        info.index = idx;
        try { info.name = d.get_info<sycl::info::device::name>(); } catch (...) { info.name = "Intel GPU"; }
        try { info.max_compute_units = d.get_info<sycl::info::device::max_compute_units>(); } catch (...) {}
        try { info.total_vram_bytes = d.get_info<sycl::info::device::global_mem_size>(); } catch (...) {}
        try { info.max_work_group_size = d.get_info<sycl::info::device::max_work_group_size>(); } catch (...) {}
        try { info.is_uma = d.get_info<sycl::info::device::host_unified_memory>(); } catch (...) {}
        try {
            const auto sgs = d.get_info<sycl::info::device::sub_group_sizes>();
            for (size_t s : sgs) {
                if (s == 16) info.has_sg16 = true;
                if (s == 32) info.has_sg32 = true;
            }
        } catch (...) {}
        info.arch = classify_sycl_device(d, info.total_vram_bytes);
        info.is_bmg = (info.arch == IntelArch::BmgG31 || info.arch == IntelArch::BmgG21);
        info.is_xe2_plus = info.is_bmg || (info.arch == IntelArch::LunarLake) || (info.arch == IntelArch::Xe3);
        // Discrete Battlemage cards report host_unified_memory=false; guard anyway.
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

struct RuntimeState {
    std::vector<std::unique_ptr<DevState>> devs;
    std::mutex alloc_mu;
    std::unordered_map<void*, int> ptr_dev_map;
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
        // Prefer discrete GPUs with larger VRAM first (so B70 32 GB is dev 0 even if an iGPU is present).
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

} // namespace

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

int device_count() {
    return static_cast<int>(rt().devs.size());
}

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

sycl::queue& copy_queue_of(int dev) {
    auto& r = rt();
    const int idx = (dev >= 0 && dev < static_cast<int>(r.devs.size())) ? dev : current_device();
    return r.devs[static_cast<size_t>(idx)]->copy_q;
}

const DeviceInfo& device_info(int dev) {
    auto& r = rt();
    const int idx = (dev >= 0 && dev < static_cast<int>(r.devs.size())) ? dev : current_device();
    return r.devs[static_cast<size_t>(idx)]->info;
}

const char* arch_class_name(int dev) {
    const auto& di = device_info(dev);
    switch (di.arch) {
        case IntelArch::BmgG31:    return "arc_b70";
        case IntelArch::BmgG21:    return "arc_b580";
        case IntelArch::LunarLake: return "arc_lnl";
        case IntelArch::Xe3:       return "arc_xe3";
        case IntelArch::Alchemist: return "arc_alchemist";
        default:                   return "intel_sycl";
    }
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
        // Fallback: subtract conservative reserve if sysman free_memory unavailable.
        free_bytes = (total_bytes > (1024ull << 20)) ? (total_bytes - (1024ull << 20)) : total_bytes;
    }
    if (free_bytes > total_bytes) free_bytes = total_bytes;
    return total_bytes > 0;
}

const SyclIqTables& iq_tables_of(int dev) {
    auto& r = rt();
    const int idx = (dev >= 0 && dev < static_cast<int>(r.devs.size())) ? dev : current_device();
    auto& ds = *r.devs[static_cast<size_t>(idx)];
    static std::mutex iq_mu;
    std::lock_guard<std::mutex> lk(iq_mu);
    if (ds.iq_init) return ds.iq_tables;

    using namespace strata::nemochonk::iq;
    auto align64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t sz_iq1s   = align64(2048u * sizeof(uint64_t));
    const size_t sz_iq2xxs = align64(256u * sizeof(uint64_t));
    const size_t sz_iq2xs  = align64(512u * sizeof(uint64_t));
    const size_t sz_iq2s   = align64(1024u * sizeof(uint64_t));
    const size_t sz_iq3xxs = align64(256u * sizeof(uint32_t));
    const size_t sz_iq3s   = align64(512u * sizeof(uint32_t));
    const size_t sz_iq4nl  = align64(16u * sizeof(int8_t));
    const size_t sz_fp4    = align64(16u * sizeof(int8_t));
    const size_t sz_ksigns = align64(128u * sizeof(uint8_t));
    const size_t sz_kmask  = align64(8u * sizeof(uint8_t));
    const size_t total = sz_iq1s + sz_iq2xxs + sz_iq2xs + sz_iq2s +
                         sz_iq3xxs + sz_iq3s + sz_iq4nl + sz_fp4 + sz_ksigns + sz_kmask;

    std::vector<uint8_t> stage(total, 0);
    size_t off = 0;
    auto pack = [&](const void* src, size_t bytes, size_t aligned) -> size_t {
        const size_t cur = off;
        std::memcpy(stage.data() + cur, src, bytes);
        off += aligned;
        return cur;
    };
    const size_t o_iq1s   = pack(iq1s_grid,       2048u * sizeof(uint64_t), sz_iq1s);
    const size_t o_iq2xxs = pack(iq2xxs_grid,     256u * sizeof(uint64_t),  sz_iq2xxs);
    const size_t o_iq2xs  = pack(iq2xs_grid,      512u * sizeof(uint64_t),  sz_iq2xs);
    const size_t o_iq2s   = pack(iq2s_grid,       1024u * sizeof(uint64_t), sz_iq2s);
    const size_t o_iq3xxs = pack(iq3xxs_grid,     256u * sizeof(uint32_t),  sz_iq3xxs);
    const size_t o_iq3s   = pack(iq3s_grid,       512u * sizeof(uint32_t),  sz_iq3s);
    const size_t o_iq4nl  = pack(kvalues_iq4nl,   16u * sizeof(int8_t),     sz_iq4nl);
    const size_t o_fp4    = pack(kvalues_mxfp4x2, 16u * sizeof(int8_t),     sz_fp4);
    const size_t o_ksigns = pack(ksigns_iq2xs,    128u * sizeof(uint8_t),   sz_ksigns);
    const size_t o_kmask  = pack(kmask_iq2xs,     8u * sizeof(uint8_t),     sz_kmask);

    uint8_t* d_base = sycl::malloc_device<uint8_t>(total, ds.main_q);
    if (!d_base) throw std::runtime_error("SYCL failed to allocate device IQ lookup tables");
    ds.main_q.memcpy(d_base, stage.data(), total).wait();
    ds.iq_blob = d_base;

    ds.iq_tables.iq1s_grid     = reinterpret_cast<const uint64_t*>(d_base + o_iq1s);
    ds.iq_tables.iq2xxs_grid   = reinterpret_cast<const uint64_t*>(d_base + o_iq2xxs);
    ds.iq_tables.iq2xs_grid    = reinterpret_cast<const uint64_t*>(d_base + o_iq2xs);
    ds.iq_tables.iq2s_grid     = reinterpret_cast<const uint64_t*>(d_base + o_iq2s);
    ds.iq_tables.iq3xxs_grid   = reinterpret_cast<const uint32_t*>(d_base + o_iq3xxs);
    ds.iq_tables.iq3s_grid     = reinterpret_cast<const uint32_t*>(d_base + o_iq3s);
    ds.iq_tables.kvalues_iq4nl = reinterpret_cast<const int8_t*>(d_base + o_iq4nl);
    ds.iq_tables.kvalues_fp4   = reinterpret_cast<const int8_t*>(d_base + o_fp4);
    ds.iq_tables.ksigns_iq2xs  = reinterpret_cast<const uint8_t*>(d_base + o_ksigns);
    ds.iq_tables.kmask_iq2xs   = reinterpret_cast<const uint8_t*>(d_base + o_kmask);
    ds.iq_init = true;
    return ds.iq_tables;
}

class BigFillZeroKernel;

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
            q.parallel_for<BigFillZeroKernel>(sycl::range<1>(w), [=](sycl::id<1> i) { d[i] = 0; });
            if (n & 7u) q.memset(b + off + w * 8, 0, n & 7u);
        } else {
            q.memset(b + off, 0, n);
        }
        q.wait();
        off += n;
    }
}

bool SyclVmmBuffer::init(int device, size_t max_bytes, size_t initial_bytes) {
    release();
    dev = device;
    const auto& api = ZeDynApi::get();
    auto& q = queue_of(dev);
    if (!api.loaded || !api.virtualMemQueryPageSize || !api.virtualMemReserve ||
        !api.physicalMemCreate || !api.virtualMemMap ||
        q.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        return false;
    }
    auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    size_t pg = 0;
    if (api.virtualMemQueryPageSize(ctx, zdev, std::max<size_t>(initial_bytes, 2ull << 20), &pg) != kZeSuccess || pg == 0) {
        return false;
    }
    gran = pg;
    reserved_bytes = ((max_bytes + gran - 1) / gran) * gran;
    void* va = nullptr;
    if (api.virtualMemReserve(ctx, nullptr, reserved_bytes, &va) != kZeSuccess || !va) {
        reserved_bytes = 0;
        return false;
    }
    base = va;
    return ensure_mapped(initial_bytes);
}

bool SyclVmmBuffer::ensure_mapped(size_t needed_bytes) {
    if (!base) return false;
    const auto& api = ZeDynApi::get();
    if (!api.loaded) return false;
    const size_t target = ((needed_bytes + gran - 1) / gran) * gran;
    if (target > reserved_bytes) return false;
    if (target <= mapped_bytes) return true;
    auto& q = queue_of(dev);
    auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    auto zdev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device());
    const size_t add = target - mapped_bytes;
    ze_physical_mem_desc_t pdesc{kZeStructPhysicalMemDesc, nullptr, 0, add};
    ze_physical_mem_handle_t ph = nullptr;
    if (api.physicalMemCreate(ctx, zdev, &pdesc, &ph) != kZeSuccess || !ph) return false;
    constexpr int32_t kAccessRW = 1;
    if (api.virtualMemMap(ctx, static_cast<uint8_t*>(base) + mapped_bytes, add, ph, 0, kAccessRW) != kZeSuccess) {
        if (api.physicalMemDestroy) api.physicalMemDestroy(ctx, ph);
        return false;
    }
    phys_handles.push_back(ph);
    mapped_bytes = target;
    return true;
}

void SyclVmmBuffer::release() {
    if (!base) return;
    const auto& api = ZeDynApi::get();
    auto& q = queue_of(dev);
    if (api.loaded && q.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
        if (mapped_bytes > 0 && api.virtualMemUnmap) api.virtualMemUnmap(ctx, base, mapped_bytes);
        for (void* h : phys_handles) {
            if (api.physicalMemDestroy) api.physicalMemDestroy(ctx, reinterpret_cast<ze_physical_mem_handle_t>(h));
        }
        if (api.virtualMemFree) api.virtualMemFree(ctx, base, reserved_bytes);
    }
    phys_handles.clear();
    base = nullptr;
    reserved_bytes = 0;
    mapped_bytes = 0;
}

size_t audit_kernel_spills(int dev, const std::vector<sycl::kernel_id>& ids,
                           std::vector<SpillEntry>& out_entries, bool print_report) {
    out_entries.clear();
    const auto& api = ZeDynApi::get();
    auto& q = queue_of(dev);
    if (!api.loaded || !api.kernelGetProperties ||
        q.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        return 0;
    }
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
                SpillEntry e;
                e.name = kid.get_name();
                e.spill_bytes = props.spillMemSize;
                e.private_bytes = props.privateMemSize;
                out_entries.push_back(e);
                total_spills += props.spillMemSize;
                if (props.spillMemSize > 0) ++non_zero;
            }
        } catch (...) {
        }
    }
    if (print_report) {
        std::sort(out_entries.begin(), out_entries.end(), [](const SpillEntry& a, const SpillEntry& b) {
            if (a.spill_bytes != b.spill_bytes) return a.spill_bytes > b.spill_bytes;
            return a.name < b.name;
        });
        std::fprintf(stderr, "[glimmer-sycl-spills] device=%s kernels=%zu nonzero=%d total_spill=%zu B\n",
                     device_info(dev).name.c_str(), out_entries.size(), non_zero, total_spills);
        for (const auto& e : out_entries) {
            if (e.spill_bytes > 0 || std::getenv("STRATA_GLIMMER_SYCL_SPILLS_ALL") != nullptr) {
                std::fprintf(stderr, "  spill=%6u B  priv=%6u B  %s\n",
                             e.spill_bytes, e.private_bytes, e.name.c_str());
            }
        }
        std::fflush(stderr);
    }
    return total_spills;
}

size_t audit_all_bundle_spills(int dev, bool print_report) {
    std::vector<sycl::kernel_id> ids;
    try {
        ids = sycl::get_kernel_ids();
    } catch (...) {
        return 0;
    }
    std::vector<SpillEntry> entries;
    return audit_kernel_spills(dev, ids, entries, print_report);
}

// ---- CUDA runtime compatibility shim implementations (used by shared glimmer_model.hpp) ----

const char* error_string(cudaError_t err) noexcept {
    switch (err) {
        case cudaSuccess: return "no error";
        case cudaErrorMemoryAllocation: return "SYCL out of memory";
        case cudaErrorInvalidValue: return "SYCL invalid argument";
        case cudaErrorNoDevice: return "no Intel SYCL GPU device found";
        default: return "SYCL runtime error";
    }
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
    if (dev < 0 || dev >= device_count()) return cudaErrorInvalidValue;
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
    prop->multiProcessorCount = static_cast<int>(di.max_compute_units);
    prop->memoryBusWidth = (di.arch == IntelArch::BmgG31) ? 256 : 192;
    prop->major = 8; // Non-FP8-TC / Bitplane-eligible baseline for shared glimmer_planner
    prop->minor = 6;
    prop->integrated = di.is_uma ? 1 : 0;
    prop->clockRate = 2400000;
    return cudaSuccess;
}

cudaError_t get_device_attribute(int* val, cudaDeviceAttr attr, int dev) noexcept {
    if (!val || dev < 0 || dev >= device_count()) return cudaErrorInvalidValue;
    const auto& di = device_info(dev);
    switch (attr) {
        case cudaDevAttrMultiProcessorCount:    *val = static_cast<int>(di.max_compute_units); return cudaSuccess;
        case cudaDevAttrClockRate:              *val = 2400000; return cudaSuccess;
        case cudaDevAttrCanMapHostMemory:       *val = 0; return cudaSuccess;
        case cudaDevAttrComputeCapabilityMajor: *val = 8; return cudaSuccess;
        case cudaDevAttrComputeCapabilityMinor: *val = 6; return cudaSuccess;
        default: *val = 0; return cudaSuccess;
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
        // Pad +64 trailing bytes (rounded to 256 B) so Wave-3 raw GGUF gather loads never read past allocation end.
        const size_t padded_bytes = ((std::max<size_t>(bytes, 1u) + 64u) + 255u) & ~size_t{255u};
        void* p = sycl::aligned_alloc_device(256, padded_bytes, q);
        if (!p) return cudaErrorMemoryAllocation;
        {
            std::lock_guard<std::mutex> lk(rt().alloc_mu);
            rt().ptr_dev_map[p] = d;
        }
        *ptr = p;
        return cudaSuccess;
    } catch (...) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t free_device(void* ptr) noexcept {
    if (!ptr) return cudaSuccess;
    try {
        int d = current_device();
        {
            std::lock_guard<std::mutex> lk(rt().alloc_mu);
            auto it = rt().ptr_dev_map.find(ptr);
            if (it != rt().ptr_dev_map.end()) {
                d = it->second;
                rt().ptr_dev_map.erase(it);
            }
        }
        sycl::free(ptr, queue_of(d));
        return cudaSuccess;
    } catch (...) {
        return cudaErrorInvalidValue;
    }
}

cudaError_t malloc_host(void** ptr, size_t bytes) noexcept {
    if (!ptr) return cudaErrorInvalidValue;
    *ptr = nullptr;
    try {
        const int d = current_device();
        auto& q = queue_of(d);
        void* p = sycl::aligned_alloc_host(64, std::max<size_t>(bytes, 64u), q);
        if (!p) return cudaErrorMemoryAllocation;
        {
            std::lock_guard<std::mutex> lk(rt().alloc_mu);
            rt().ptr_dev_map[p] = d;
        }
        *ptr = p;
        return cudaSuccess;
    } catch (...) {
        return cudaErrorMemoryAllocation;
    }
}

cudaError_t free_host(void* ptr) noexcept {
    return free_device(ptr);
}

cudaError_t memcpy_sync(void* dst, const void* src, size_t bytes, cudaMemcpyKind /*kind*/) noexcept {
    if (bytes == 0) return cudaSuccess;
    if (!dst || !src) return cudaErrorInvalidValue;
    try {
        queue_of(current_device()).memcpy(dst, src, bytes).wait();
        return cudaSuccess;
    } catch (...) {
        return cudaErrorInvalidValue;
    }
}

cudaError_t memset_sync(void* dst, int value, size_t bytes) noexcept {
    if (bytes == 0) return cudaSuccess;
    if (!dst) return cudaErrorInvalidValue;
    try {
        auto& q = queue_of(current_device());
        if (value == 0 && bytes >= (64u << 20)) {
            big_fill_zero(q, dst, bytes);
        } else {
            q.memset(dst, value, bytes).wait();
        }
        return cudaSuccess;
    } catch (...) {
        return cudaErrorInvalidValue;
    }
}

} // namespace strata::glimmer::sycl_rt
