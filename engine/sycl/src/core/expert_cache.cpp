#define DPCT_COMPAT_RT_VERSION 12080
// src/core/expert_cache.cpp - R4's slot storage and residency table.  Read the
// header first.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "strata/sycl_queue.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/uma.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/kernels/cpu/expert_layout.hpp"   // (the Q4S pack rule of fill_slot*)
#endif

// #533's segmented cache uses CUDA's virtual memory management (cuMem*): not on HIP, neither the RDNA backend nor
// the gfx906 compat build (PR #638), which compiles this file as HIP without STRATA_USE_HIP
#define STRATA_EC_NO_VMM 1   // The CUDA elastic cache is separate from the fixed SYCL arena below.

#if !defined(STRATA_EC_NO_VMM)
   // #533: the virtual memory management types (the functions come through the
   // runtime's entry points)
#endif

#include <algorithm>
#include <atomic>
#include <set>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <utility>
#include <cstring>
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4_LITE) && defined(__linux__)
#include <dlfcn.h>
#endif
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(_WIN32) && __has_include(<sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>)
#define STRATA_SYCL_FIXED_EXPERT_ARENA 1
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>
#endif

namespace strata::core {

#if defined(STRATA_SYCL_FIXED_EXPERT_ARENA)
namespace vm = sycl::ext::oneapi::experimental;

namespace {
Microsoft::WRL::ComPtr<IDXGIAdapter3> find_uma_adapter() {
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    static const auto module = LoadLibraryW(L"dxgi.dll");
    const auto create = module
        ? reinterpret_cast<CreateFactory>(GetProcAddress(module, "CreateDXGIFactory1")) : nullptr;
    Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
    if (!create || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(factory.GetAddressOf()))))
        return {};
    const auto device = dpct::get_current_device().get_device_info();
    Microsoft::WRL::ComPtr<IDXGIAdapter3> found;
    for (UINT i = 0; ; ++i) {
        Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(factory->EnumAdapters1(i, adapter.GetAddressOf()))) break;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc)) || desc.VendorId != 0x8086 ||
            desc.DeviceId != static_cast<UINT>(device.get_device_id())) continue;
        if (found || FAILED(adapter.As(&found))) return {};
    }
    return found;
}

IDXGIAdapter3* uma_adapter() {
    static const auto adapter = find_uma_adapter();
    return adapter.Get();
}
}  // namespace

class SyclFixedExpertArena {
public:
    explicit SyclFixedExpertArena(sycl::queue& queue) : context_(queue.get_context()) {}
    ~SyclFixedExpertArena() {
        if (!address_) return;
        try {
            std::size_t offset = 0;
            for (const auto& allocation : allocations_) {
                if (offset == mapped_) break;
                vm::unmap(reinterpret_cast<void*>(address_ + offset), allocation.size(), context_);
                offset += allocation.size();
            }
            allocations_.clear();
            vm::free_virtual_mem(address_, reserved_, context_);
        } catch (const sycl::exception& error) {
            std::fprintf(stderr, "SYCL expert arena cleanup: %s\n", error.what());
        }
    }

    uint8_t* open(sycl::queue& queue, uint64_t bytes) {
        const auto page = vm::get_mem_granularity(queue.get_device(), context_);
        if (page == 0) return nullptr;
        // Arc on WDDM reports 64 KiB for virtual addresses, but physical allocations
        // need 2 MiB alignment. The final chunk is usually shorter than 1 GiB.
        const auto alignment = std::max<std::size_t>(page, 2ull << 20);
        const auto segment = (1ull << 30) / alignment * alignment;
        if (!segment) return nullptr;
        reserved_ = (bytes + alignment - 1) / alignment * alignment;
        allocations_.reserve((reserved_ + segment - 1) / segment);
        address_ = vm::reserve_virtual_mem(reserved_, context_);
        if (!address_) return nullptr;
        while (mapped_ < reserved_) {
            const auto size = std::min<uint64_t>(segment, reserved_ - mapped_);
            allocations_.emplace_back(queue, size);
            if (allocations_.back().map(address_ + mapped_, size, vm::address_access_mode::read_write) !=
                reinterpret_cast<void*>(address_ + mapped_)) return nullptr;
            mapped_ += size;
        }
        return reinterpret_cast<uint8_t*>(address_);
    }

private:
    sycl::context context_;
    std::vector<vm::physical_mem> allocations_;
    uintptr_t address_ = 0;
    std::size_t reserved_ = 0;
    std::size_t mapped_ = 0;
};
#endif

bool sycl_fixed_expert_cache_enabled() {
#if defined(STRATA_SYCL_FIXED_EXPERT_ARENA)
    const char* option = std::getenv("STRATA_SYCL_EXPERT_VMM");
    return option && std::strcmp(option, "1") == 0 && device_unified_memory() &&
           dpct::device_count() == 1 &&
           dpct::get_in_order_queue().get_device().has(sycl::aspect::ext_oneapi_virtual_mem) &&
           uma_adapter() != nullptr;
#else
    return false;
#endif
}

size_t expert_cache_available_bytes() {
#if defined(STRATA_SYCL_FIXED_EXPERT_ARENA)
    if (sycl_fixed_expert_cache_enabled()) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (SUCCEEDED(uma_adapter()->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) &&
            info.Budget > 0) {
            const uint64_t budget_room = info.Budget > info.CurrentUsage ? info.Budget - info.CurrentUsage : 0;
            return std::min<uint64_t>(uma_free_bytes(0), budget_room);
        }
    }
#endif
    return device_free_bytes();
}


// Local (card) memory this process holds, from the DRM clients' fdinfo (i915: drm-total-local0, xe: drm-total-vram0).
// Level Zero's free-memory query reads the constant total on an Arc A750 (i915): the engine then sized its caches
// from the whole card and over-allocated (UR_RESULT_ERROR_OUT_OF_HOST_MEMORY at the first launch). Other processes'
// memory is not in this number, so it only ever LOWERS the figure the driver gave.  0 = not available.
static unsigned long long own_drm_local_bytes() {
#if defined(__linux__)
    unsigned long long total = 0;
    std::error_code ec;
    std::set<unsigned long long> seen;   // one DRM client may appear under several fds
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/fdinfo", ec)) {
        std::FILE* f = std::fopen(e.path().string().c_str(), "r");
        if (f == nullptr) continue;
        char line[256];
        bool drm = false;
        unsigned long long client = 0, bytes = 0;
        while (std::fgets(line, sizeof line, f)) {
            unsigned long long v = 0;
            char unit[8] = {0};
            if (std::strncmp(line, "drm-driver:", 11) == 0) drm = true;
            else if (std::sscanf(line, "drm-client-id: %llu", &client) == 1) {}
            else if ((std::sscanf(line, "drm-total-local0: %llu %7s", &v, unit) >= 1 ||
                      std::sscanf(line, "drm-total-vram0: %llu %7s", &v, unit) >= 1) && v > 0) {
                const unsigned long long mul = unit[0] == 'K' ? 1024ull : unit[0] == 'M' ? 1048576ull
                                             : unit[0] == 'G' ? 1073741824ull : 1ull;
                bytes += v * mul;
            }
        }
        std::fclose(f);
        if (drm && bytes > 0 && seen.insert(client).second) total += bytes;
    }
    return total;
#else
    return 0;
#endif
}

// #6448 / #4712: is the current device an integrated GPU (one pool of memory with the system)?  dpct's integrated flag (#3729),
// per device: a box can mix an integrated GPU with a discrete one, and the answer is the CURRENT device's.  STRATA_UMA=1
// / =0 overrides it for every device.
bool device_unified_memory() {
#if !defined(STRATA_HIP_GFX906)   // (the gfx906 compat layer has no cudaDevAttrIntegrated; that GPU is discrete)
    static const int forced = uma_override(std::getenv("STRATA_UMA"));   // -1: from the device, 0: a card, 1: integrated
    if (forced >= 0) return forced == 1;
    static std::atomic<int> uma_cache[64];   // 0 unknown, 1 integrated (unified memory), 2 discrete
    int dev = 0, v = 0;
    if (DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) == 0 && dev >= 0 && dev < 64) {
        int c = uma_cache[dev].load(std::memory_order_acquire);
        if (c == 0) {
            c = DPCT_CHECK_ERROR(v = dpct::get_device(dev).get_integrated()) == 0 && v ? 1 : 2;
            uma_cache[dev].store(c, std::memory_order_release);
        }
        return c == 1;
    }
#endif
    return false;
}

// STRATA_UMA_HEADROOM_GIB: a whole number of GiB, 0..1024; anything else keeps the default 6 (said once)
uint64_t uma_headroom_bytes() {
    static const long gib = [] {
        const char* h = std::getenv("STRATA_UMA_HEADROOM_GIB");
        if (h == nullptr) return 6L;
        char* end = nullptr;
        const long v = std::strtol(h, &end, 10);
        if (end != h && *end == '\0' && v >= 0 && v <= 1024) return v;
        std::fprintf(stderr, "strata: STRATA_UMA_HEADROOM_GIB=%s is not a whole number of GiB (0-1024): using 6\n", h);
        return 6L;
    }();
    return (uint64_t) gib << 30;
}

// The RAM an integrated GPU's next allocations can come from.  `available` is MemAvailable; `pooled` is what the GPU
// driver keeps of the pages an earlier engine freed (GPUReclaim in /proc/meminfo, the TTM page pool of #2412): the
// driver hands those to the next GPU allocation before it asks the kernel for new ones, and MemAvailable does not count
// them, so a second start after an unload would otherwise plan with tens of GiB less than the first.  A kernel without
// the line, or one that reports 0 there (7.0 in #2412), adds nothing.  False when /proc/meminfo cannot be read.
bool uma_memory(uint64_t& available, uint64_t& pooled) {
    available = 0;
    pooled = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return false;
    available = (uint64_t) ms.ullAvailPhys;
    return available > 0;
#else
    std::FILE* m = std::fopen("/proc/meminfo", "r");
    if (m == nullptr) return false;
    char line[256];
    bool got = false;
    while (std::fgets(line, sizeof line, m))
        if (uma_meminfo_line(line, available, pooled)) got = true;
    std::fclose(m);
    return got;
#endif
}

// #6448 / #4712: what the model may take on an integrated GPU: the RAM the system can give (uma_memory) less the headroom kept
// for everything else, and never more than the driver lets one context address (`total_b`, 0 = no cap).  STRATA_SYCL_FREE_MIB
// overrides the computed figure when explicitly set (#2114).
size_t uma_free_bytes(size_t total_b) {
    if (const char* free_mib = std::getenv("STRATA_SYCL_FREE_MIB"); free_mib != nullptr && free_mib[0] != '\0') {
        const uint64_t forced = (uint64_t) std::strtoull(free_mib, nullptr, 10) << 20;
        return (size_t) (total_b > 0 && forced > total_b ? total_b : forced);
    }
    uint64_t avail = 0, pooled = 0;
    if (!uma_memory(avail, pooled)) return 0;
    const uint64_t head = uma_headroom_bytes();
    const uint64_t room = uma_room(avail, pooled, head, total_b);
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        char held[96] = "";
        if (pooled > 0)
            std::snprintf(held, sizeof held, " + %.2f GiB the GPU driver holds from an earlier load", (double) pooled / 1073741824.0);
        std::fprintf(stderr, "strata: integrated GPU, one pool of memory with the system: %.2f GiB of RAM available%s, "
                             "%.0f GiB kept free for the system (STRATA_UMA_HEADROOM_GIB) -> %.2f GiB for the model\n",
                     (double) avail / 1073741824.0, held, (double) head / 1073741824.0, (double) room / 1073741824.0);
    }
    return (size_t) room;
}

// See the header.  NVIDIA's DGX Spark Porting Guide (section 5.5, "Memory reporting on UMA systems") recommends the same:
// not to rely on cudaMemGetInfo alone but to count the memory the OS can reclaim.  Swap is not counted here (unlike
// NVIDIA's reference snippet): an expert cache that pushes the system into swap would be far slower than a smaller one.
// On an integrated GPU (#6448) the figure is uma_free_bytes(), capped at the device's global memory.
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4_LITE) && defined(__linux__)
// Level Zero Sysman local VRAM budget (#11911). On Arc / xe the UR adapter does not expose
// ext_intel_free_memory, so get_memory_info reports 0 free (or the whole card on i915) and
// the DRM fdinfo fallback only sees this process - other processes and the desktop are invisible.
// zesMemoryGetState reports the card's real total/free across all consumers. Loaded via dlopen
// so no static libze_loader link is required; libze_loader stays resident for the process lifetime.
namespace sysman_vram {
using ZeResult = uint32_t;
using ZesHandle = void*;
constexpr uint32_t kStypeMemProperties = 0xb;
constexpr uint32_t kStypeMemState = 0x1e;
constexpr uint32_t kMemLocationDevice = 1;
struct ZesMemProperties {
    uint32_t stype; void* pNext; uint32_t type; uint8_t onSubdevice; uint32_t subdeviceId;
    uint32_t location; uint64_t physicalSize; int32_t busWidth; int32_t numChannels;
};
struct ZesMemState {
    uint32_t stype; void* pNext; uint32_t health; uint64_t free; uint64_t size;
};
using FnInit = ZeResult (*)(uint32_t);
using FnDriverGet = ZeResult (*)(uint32_t*, ZesHandle*);
using FnDeviceGet = ZeResult (*)(ZesHandle, uint32_t*, ZesHandle*);
using FnMemEnum = ZeResult (*)(ZesHandle, uint32_t*, ZesHandle*);
using FnMemProps = ZeResult (*)(ZesHandle, ZesMemProperties*);
using FnMemState = ZeResult (*)(ZesHandle, ZesMemState*);
struct State { bool ready = false; bool hidden = false; uint64_t total = 0, free = 0; };

inline int selector_ordinal() noexcept {
    const char* e = std::getenv("ONEAPI_DEVICE_SELECTOR");
    if (e == nullptr) return -1;
    const char* key = "level_zero:";
    for (const char* p = e; *p; ++p) {
        size_t i = 0;
        while (key[i] && p[i] == key[i]) ++i;
        if (key[i] == '\0') {
            const char* q = p + i;
            if (*q == 'g' && q[1] == 'p' && q[2] == 'u' && q[3] == ':') q += 4;
            char* end = nullptr;
            long v = std::strtol(q, &end, 10);
            if (end != q && v >= 0 && v < 64) return (int) v;
        }
    }
    return -1;
}

struct Symbols {
    void* mod = nullptr;
    FnInit init = nullptr;
    FnDriverGet driverGet = nullptr;
    FnDeviceGet deviceGet = nullptr;
    FnMemEnum memEnum = nullptr;
    FnMemProps memProps = nullptr;
    FnMemState memState = nullptr;
    bool ready = false;
};

// zesInit(0) must run before SYCL UR calls zeInitDrivers(), otherwise libze_loader leaves
// Sysman uninitialized. Called at the top of main() and again lazily if needed.
inline const Symbols& symbols() noexcept {
    static const Symbols s = []() -> Symbols {
        Symbols out;
        out.mod = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (out.mod == nullptr) out.mod = dlopen("libze_loader.so", RTLD_NOW | RTLD_LOCAL);
        if (out.mod == nullptr) return out;
        out.init = reinterpret_cast<FnInit>(dlsym(out.mod, "zesInit"));
        out.driverGet = reinterpret_cast<FnDriverGet>(dlsym(out.mod, "zesDriverGet"));
        out.deviceGet = reinterpret_cast<FnDeviceGet>(dlsym(out.mod, "zesDeviceGet"));
        out.memEnum = reinterpret_cast<FnMemEnum>(dlsym(out.mod, "zesDeviceEnumMemoryModules"));
        out.memProps = reinterpret_cast<FnMemProps>(dlsym(out.mod, "zesMemoryGetProperties"));
        out.memState = reinterpret_cast<FnMemState>(dlsym(out.mod, "zesMemoryGetState"));
        if (!out.init || !out.driverGet || !out.deviceGet || !out.memEnum || !out.memProps || !out.memState)
            return out;
        if (out.init(0) != 0) return out;
        out.ready = true;
        return out;
    }();
    return s;
}

inline void ensure_init() noexcept { (void) symbols(); }

// Queries live free VRAM on every call (not cached: allocations during model load change it).
inline State query() noexcept {
    State out;
    if (const char* off = std::getenv("STRATA_SYSMAN_VRAM"); off && off[0] == '0') return out;
    const auto& sy = symbols();
    if (!sy.ready) return out;
    {
        uint32_t nDrivers = 0;
        if (sy.driverGet(&nDrivers, nullptr) != 0 || nDrivers == 0) return out;
        std::vector<ZesHandle> drivers(nDrivers);
        if (sy.driverGet(&nDrivers, drivers.data()) != 0) return out;
        struct Dev { uint64_t total = 0, free = 0; bool any = false; };
        std::vector<Dev> devs;
        for (const auto drv : drivers) {
            uint32_t nDev = 0;
            if (sy.deviceGet(drv, &nDev, nullptr) != 0) continue;
            std::vector<ZesHandle> handles(nDev);
            if (sy.deviceGet(drv, &nDev, handles.data()) != 0) continue;
            for (const auto dev : handles) {
                Dev d;
                uint32_t nMod = 0;
                if (sy.memEnum(dev, &nMod, nullptr) == 0 && nMod > 0) {
                    std::vector<ZesHandle> mods(nMod);
                    if (sy.memEnum(dev, &nMod, mods.data()) == 0) {
                        for (const auto m : mods) {
                            ZesMemProperties p{}; p.stype = kStypeMemProperties;
                            if (sy.memProps(m, &p) != 0 || p.location != kMemLocationDevice) continue;
                            ZesMemState st{}; st.stype = kStypeMemState;
                            if (sy.memState(m, &st) != 0 || st.size == 0) continue;
                            d.total += (p.physicalSize > 0 ? p.physicalSize : st.size);
                            d.free += (st.free <= st.size ? st.free : st.size);
                            d.any = true;
                        }
                    }
                }
                devs.push_back(d);
            }
        }
        int sel = selector_ordinal();
        if (sel < 0 || sel >= (int) devs.size() || !devs[(size_t) sel].any) {
            sel = -1;
            for (size_t i = 0; i < devs.size(); ++i)
                if (devs[i].any && (sel < 0 || devs[i].total > devs[(size_t) sel].total)) sel = (int) i;
        }
        if (sel < 0) return out;
        const Dev& d = devs[(size_t) sel];
        // On Linux i915 without CAP_PERFMON/CAP_SYS_ADMIN, zesMemoryGetState hides unallocated_size
        // and reports free == size; fail closed instead of claiming 100% free VRAM.
        if (d.free >= d.total || d.total == 0) { out.hidden = true; return out; }
        out.ready = true; out.total = d.total; out.free = d.free;
    }
    return out;
}
}  // namespace sysman_vram

#if defined(SYCL_LANGUAGE_VERSION)
void ensure_sysman_vram_init() noexcept { sysman_vram::ensure_init(); }
#endif
#endif

#endif
size_t device_free_bytes() try {
    size_t free_b = 0, total_b = 0;
    if (device_unified_memory())
        return uma_free_bytes((size_t) dpct::get_current_device().get_device_info().get_global_mem_size());
    /*
    DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for
    device information which may not be supported by all compilers or runtimes.
    You may need to adjust the code.
    */
    dpct::get_current_device().get_memory_info(free_b, total_b);
#ifdef STRATA_Q4_LITE
#if defined(STRATA_Q4_LITE) && defined(__linux__)
    if (total_b > 0 && (free_b == 0 || free_b + (16ull << 20) >= total_b)) {
        const auto sm = sysman_vram::query();
        if (sm.ready && sm.free <= sm.total) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "strata: Level Zero Sysman local VRAM free %.2f / %.2f GiB "
                                     "(UR get_memory_info reports no reliable free memory)\n",
                             (double) sm.free / 1073741824.0, (double) sm.total / 1073741824.0);
            return (size_t) sm.free;
        }
    }
#endif
#endif
    // An Arc on the xe driver whose Level Zero has no ext_intel_free_memory reports 0 free (Arc A770 16 GB, xe, #1545):
    // --expert-cache auto then sized its caches from 0 bytes.  0 with a known total means "the driver does not know", so on
    // Linux (xe is Linux-only) the card's total less what this process holds (the DRM fdinfo, as for the A750/i915 below)
    // is used instead.  Like that figure it does not see other processes' memory.  Elsewhere the 0 stands.
#if defined(__linux__)
    if (free_b == 0 && total_b > 0)
        if (const unsigned long long own = own_drm_local_bytes(); own < total_b) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "strata: the driver reports no free card memory (xe without ext_intel_free_memory); sizing from the DRM fdinfo (this process holds %.2f GiB)\n", (double) own / 1073741824.0);
            free_b = (size_t) (total_b - own);
        }
#endif
    // #1440: own_drm_local_bytes() sums every DRM fd of the process, i.e. both cards on a layer split, and would charge the
    // first card's cache to the second. With more than one GPU it runs only where the driver reports the whole card as
    // free (Arc A750/i915); a one-GPU run keeps the figure it always had.
    if (const unsigned long long own = (free_b + (16ull << 20) >= total_b || dpct::device_count() <= 1)
                                           ? own_drm_local_bytes() : 0ull;
        own > 0 && total_b > own && total_b - own < free_b) {
        static std::atomic<bool> said{false};
        if (free_b + (16ull << 20) >= total_b && !said.exchange(true))
            std::fprintf(stderr, "strata: the driver reports the whole card as free although this process holds %.2f GiB of it (Arc A750/i915 does this); sizing from the DRM fdinfo instead\n", (double) own / 1073741824.0);
        free_b = (size_t) (total_b - own);
    }
    return free_b;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool read_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                         std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "read_expert_profile: cannot open " + path;
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    uint32_t hdr[5] = {0, 0, 0, 0, 0};
    if (std::fread(magic, 1, 4, f) != 4 || std::fread(hdr, 4, 5, f) != 5) {
        std::fclose(f);
        err = "read_expert_profile: " + path + " is too short to hold a header";
        return false;
    }
    if (std::memcmp(magic, "STRP", 4) != 0) {
        std::fclose(f);
        err = "read_expert_profile: " + path + " does not start with STRP";
        return false;
    }
    const uint32_t version = hdr[0], nl = hdr[1], ne = hdr[2], want = hdr[3], n_ranked = hdr[4];
    if ((int64_t) nl != n_layers || (int64_t) ne != n_expert) {
        std::fclose(f);
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "read_expert_profile: %s is %ux%u but this model is %lldx%lld - it is a profile for a "
                      "different artifact", path.c_str(), nl, ne, (long long) n_layers, (long long) n_expert);
        err = buf;
        return false;
    }
    if (n_ranked > want) {
        std::fclose(f);
        err = "read_expert_profile: the header claims more ranked pairs than slots";
        return false;
    }
    ranked.assign(n_ranked, {0, 0});
    std::vector<uint16_t> raw((size_t) n_ranked * 2);
    if (n_ranked > 0 && std::fread(raw.data(), 2, (size_t) n_ranked * 2, f) != (size_t) n_ranked * 2) {
        std::fclose(f);
        err = "read_expert_profile: the ranked list is truncated";
        return false;
    }
    std::fclose(f);
    for (uint32_t i = 0; i < n_ranked; ++i) {
        const int32_t l = (int32_t) raw[(size_t) i * 2], e = (int32_t) raw[(size_t) i * 2 + 1];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "read_expert_profile: pair %u is (layer %d, expert %d), out of range",
                          i, l, e);
            err = buf;
            return false;
        }
        ranked[(size_t) i] = {l, e};
    }
    slots = (int64_t) want;
    (void) version;   // a future format bumps it; the layout check above is what protects this reader today
    return true;
}

std::vector<std::pair<int32_t, int32_t>> rank_learned_profile(int64_t n_layers, int64_t n_expert,
                                                              const std::vector<uint8_t>& resident,
                                                              const std::vector<double>& heat,
                                                              const std::vector<std::pair<int32_t, int32_t>>& prior) {
    const size_t n = (size_t) (n_layers * n_expert);
    std::vector<int64_t> prior_rank(n, INT64_MAX);
    for (size_t r = 0; r < prior.size(); ++r) {
        const auto [l, e] = prior[r];
        if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) {
            int64_t& pr = prior_rank[(size_t) (l * n_expert + e)];
            if (pr == INT64_MAX) pr = (int64_t) r;
        }
    }
    std::vector<int64_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = (int64_t) i;
    auto res = [&](int64_t i) { return (size_t) i < resident.size() && resident[(size_t) i] != 0; };
    auto ht = [&](int64_t i) { return (size_t) i < heat.size() ? heat[(size_t) i] : 0.0; };
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
        if (res(a) != res(b)) return res(a);
        if (ht(a) != ht(b)) return ht(a) > ht(b);
        if (prior_rank[(size_t) a] != prior_rank[(size_t) b]) return prior_rank[(size_t) a] < prior_rank[(size_t) b];
        return a < b;
    });
    std::vector<std::pair<int32_t, int32_t>> ranked(n);
    for (size_t r = 0; r < n; ++r)
        ranked[r] = {(int32_t) (order[r] / n_expert), (int32_t) (order[r] % n_expert)};
    return ranked;
}

bool write_expert_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                          const std::vector<std::pair<int32_t, int32_t>>& ranked, std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 || n_layers > 65535 || n_expert > 65535) {
        err = "write_expert_profile: the model's layout does not fit the format";
        return false;
    }
    std::vector<int32_t> table((size_t) (n_layers * n_expert), -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) {
            err = "write_expert_profile: a ranked pair is out of range";
            return false;
        }
        table[(size_t) (l * n_expert + e)] = (int32_t) r;
        pairs.push_back((uint16_t) l);
        pairs.push_back((uint16_t) e);
    }
    const uint32_t hdr[5] = {1u, (uint32_t) n_layers, (uint32_t) n_expert, (uint32_t) ranked.size(),
                             (uint32_t) ranked.size()};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        err = "write_expert_profile: cannot create " + tmp;
        return false;
    }
    // the format is little-endian (make_profile.py's "<"): so is every machine this engine runs on
    bool ok = std::fwrite("STRP", 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), f) == table.size();
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);   // replaces an existing file (MoveFileEx / rename(2))
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        err = "write_expert_profile: cannot write " + path;
        return false;
    }
    return true;
}

ExpertCache::~ExpertCache() { close(); }

// ---- #533: the segmented arena (--vram-elastic).  The driver API's virtual memory functions, looked up through the
// runtime (no link against the driver library): one address range for the whole arena, backed by physical segments,
// and the tail's segments unmapped / mapped again later.  Nothing here runs unless a segment size was set.
#if !defined(STRATA_EC_NO_VMM)
namespace {
struct Vmm {
    int(CUDAAPI *device_get)(int *, int) = nullptr;
    int(CUDAAPI *attribute)(int *, CUdevice_attribute, int) = nullptr;
    int(CUDAAPI *granularity)(
        size_t *, const dpct::experimental::mem_prop *,
        sycl::ext::oneapi::experimental::granularity_mode) = nullptr;
    int(CUDAAPI *reserve)(dpct::device_ptr *, size_t, size_t, dpct::device_ptr,
                          unsigned long long) = nullptr;
    int(CUDAAPI *address_free)(dpct::device_ptr, size_t) = nullptr;
    int(CUDAAPI *create)(dpct::experimental::physical_mem_ptr *, size_t,
                         const dpct::experimental::mem_prop *,
                         unsigned long long) = nullptr;
    int(CUDAAPI *release)(dpct::experimental::physical_mem_ptr) = nullptr;
    int(CUDAAPI *map)(dpct::device_ptr, size_t, size_t,
                      dpct::experimental::physical_mem_ptr,
                      unsigned long long) = nullptr;
    int(CUDAAPI *unmap)(dpct::device_ptr, size_t) = nullptr;
    int(CUDAAPI *set_access)(dpct::device_ptr, size_t,
                             const dpct::experimental::mem_access_desc *,
                             size_t) = nullptr;
    bool ok = false;
};

template <class F> bool entry(const char *name, F &f) try {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if DPCT_COMPAT_RT_VERSION >= 12050
    /*
    DPCT1007: Migration of cudaGetDriverEntryPointByVersion is not
    supported.
    */
    const dpct::err0 e = cudaGetDriverEntryPointByVersion(
        name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != 0 || q != cudaDriverEntryPointSuccess || p == nullptr) {
        /*
        DPCT1010: SYCL uses exceptions to report errors and does not use the
        error codes. The cudaGetLastError function call was replaced with 0. You
        need to rewrite this code.
        */
        (void)0;
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

const Vmm& vmm() {
    static const Vmm v = [] {
        Vmm x;
        x.ok = entry("cuDeviceGet", x.device_get) && entry("cuDeviceGetAttribute", x.attribute) &&
               entry("cuMemGetAllocationGranularity", x.granularity) && entry("cuMemAddressReserve", x.reserve) &&
               entry("cuMemAddressFree", x.address_free) && entry("cuMemCreate", x.create) &&
               entry("cuMemRelease", x.release) && entry("cuMemMap", x.map) && entry("cuMemUnmap", x.unmap) &&
               entry("cuMemSetAccess", x.set_access);
        return x;
    }();
    return v;
}

dpct::experimental::mem_prop device_prop(int dev) {
    dpct::experimental::mem_prop prop{};
    prop.type = 0;
    prop.location.type = 1;
    prop.location.id = dev;
    return prop;
}

// one segment: a physical allocation mapped at `va`, readable and writable by this device
bool map_segment(const Vmm &v, int dev, dpct::device_ptr va, size_t bytes,
                 unsigned long long &handle) {
    const dpct::experimental::mem_prop prop = device_prop(dev);
    dpct::experimental::physical_mem_ptr h = 0;
    if (v.create(&h, bytes, &prop, 0) != 0) return false;
    if (v.map(va, bytes, 0, h, 0) != 0) {
        v.release(h);
        return false;
    }
    dpct::experimental::mem_access_desc access{};
    access.location.type = 1;
    access.location.id = dev;
    access.flags =
        sycl::ext::oneapi::experimental::address_access_mode::read_write;
    if (v.set_access(va, bytes, &access, 1) != 0) {
        v.unmap(va, bytes);
        v.release(h);
        return false;
    }
    handle = (unsigned long long) h;
    return true;
}
}  // namespace
#endif

bool ExpertCache::open_segmented(uint64_t want, std::string &err) try {
#if defined(STRATA_EC_NO_VMM)
    (void) want;
    err = "ExpertCache: --vram-elastic (a segmented expert cache) is CUDA-only for now";
    return false;
#else
    const Vmm& v = vmm();
    int dev = 0, supported = 0;
    int cu = 0;
    if (!v.ok || DPCT_CHECK_ERROR(dev = dpct::get_current_device_id()) != 0 ||
        v.device_get(&cu, dev) != 0 ||
        v.attribute(&supported,
                    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                    cu) != 0 ||
        !supported) {
        err = "ExpertCache: --vram-elastic needs the driver's virtual memory management, which this GPU or driver "
              "does not offer";
        return false;
    }
    const dpct::experimental::mem_prop prop = device_prop(dev);
    size_t gran = 0;
    if (v.granularity(
            &gran, &prop,
            sycl::ext::oneapi::experimental::granularity_mode::recommended) !=
            0 ||
        gran == 0) {
        err = "ExpertCache: cannot read the driver's allocation granularity";
        return false;
    }
    const uint64_t g = (uint64_t) gran;
    const uint64_t total = (want + g - 1) / g * g;
    seg_ = (int64_t) (((uint64_t) seg_req_ + g - 1) / g * g);
    dpct::device_ptr va = 0;
    if (v.reserve(&va, (size_t)total, 0, 0, 0) != 0) {
        err = "ExpertCache: cannot reserve the address range of the segmented expert cache";
        return false;
    }
    base_ = reinterpret_cast<uint8_t*>(va);
    reserved_ = total;
    for (uint64_t at = 0; at < total; at += (uint64_t) seg_) {
        segs_.push_back(0);
        seg_size_.push_back((int64_t) std::min<uint64_t>((uint64_t) seg_, total - at));
    }
    for (size_t i = 0; i < segs_.size(); ++i) {
        if (!map_segment(v, dev,
                         va + (dpct::device_ptr)((uint64_t)i * (uint64_t)seg_),
                         (size_t)seg_size_[i], segs_[i])) {
            char buf[200];
            std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc failed: segment %zu of %zu (%.2f GiB) of the "
                          "segmented cache could not be allocated", i + 1, segs_.size(),
                          (double) seg_size_[i] / 1073741824.0);
            err = buf;   // "cudaMalloc failed": the auto cache's smaller-retry path reads it as an allocation failure
            release_segmented();
            return false;
        }
        mapped_segs_ = (int64_t) i + 1;
    }
    // the reserved VA, so device_offset_end can place a borrowed prompt buffer or a resident expert inside it (the GEMM
    // stages an operand that lies more than 4 GiB in; oneMKL misreads such an operand's last partial tile)
    strata::device_alloc_register(base_, (size_t) reserved_);
    return true;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void ExpertCache::release_segmented() {
#if !defined(STRATA_EC_NO_VMM)
    const Vmm& v = vmm();
    if (base_ != nullptr) dpct::get_current_device().queues_wait_and_throw();
    const dpct::device_ptr va = reinterpret_cast<dpct::device_ptr>(base_);
    for (size_t i = 0; i < segs_.size(); ++i)
        if (segs_[i] != 0) {
            v.unmap(va + (dpct::device_ptr)((uint64_t)i * (uint64_t)seg_),
                    (size_t)seg_size_[i]);
            v.release((dpct::experimental::physical_mem_ptr)segs_[i]);
        }
    if (base_ != nullptr && reserved_ > 0) v.address_free(va, (size_t) reserved_);
#endif
    segs_.clear();
    seg_size_.clear();
    mapped_segs_ = 0;
    reserved_ = 0;
    strata::device_alloc_unregister(base_);
    base_ = nullptr;
}

int64_t ExpertCache::mapped_bytes() const {
#if defined(STRATA_Q4_LITE)
    if (arena_mode_ == ArenaMode::VmmUnified && vmm_) return (int64_t) vmm_->mapped_bytes();
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        int64_t b = 0;
        for (int64_t i = 0; i < live_slabs_; ++i) b += slab_bytes_[(size_t) i];
        return b;
    }
#endif
    if (segs_.empty()) return base_ != nullptr ? full_bytes() : 0;
    int64_t b = 0;
    for (int64_t i = 0; i < mapped_segs_; ++i) b += seg_size_[(size_t) i];
    return b;
}

int64_t ExpertCache::slots_within(int64_t bytes) const {
    if (bytes >= full_bytes()) return slots_;
    if (bytes <= 0) return 0;
    if (off_.empty()) return blob_ > 0 ? bytes / blob_ : 0;
    // off_[i + 1] is slot i's end: count the slots whose end is at most `bytes`
    return (int64_t) (std::upper_bound(off_.begin() + 1, off_.end(), (uint64_t) bytes) - (off_.begin() + 1));
}

#if defined(STRATA_Q4_LITE)
int64_t ExpertCache::slots_after_shrink(int64_t keep_bytes) const {
    if (arena_mode_ == ArenaMode::VmmUnified && vmm_) {
        const uint64_t G = vmm_granularity();
        if (G == 0) return live_slots_;
        const int64_t keep_c = std::min<int64_t>(vmm_->chunks(), (int64_t) (((uint64_t) std::max<int64_t>(0, keep_bytes) + G - 1) / G));
        const int64_t cand = slots_within(keep_c * (int64_t) G);
        return cand < live_slots_ ? cand : live_slots_;
    }
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        if (slabs_.empty()) return live_slots_;
        int64_t keep = 0, at = 0;
        while (keep < (int64_t) slabs_.size() && (keep == 0 || at < keep_bytes)) at += slab_bytes_[(size_t) keep++];
        if (keep >= live_slabs_) return live_slots_;
        return slab_end_slot_[(size_t) (keep - 1)];
    }
    if (segs_.empty()) return live_slots_;
    int64_t keep = 0, at = 0;
    while (keep < (int64_t) segs_.size() && at < keep_bytes) at += seg_size_[(size_t) keep++];
    if (keep >= mapped_segs_) return live_slots_;
    return slots_within(at);
}

bool ExpertCache::should_use_banked_slabs() const {
    return !vmm_available();
}

bool ExpertCache::open_vmm_unified(uint64_t want, std::string& err) {
    auto r = std::make_unique<VmmRange>();
    if (!r->reserve(want) || !r->map_range(0, r->chunks(), [] { return (VmmChunk) 0; })) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc failed: mapping %.2f GiB of Level Zero VMM VRAM failed: out of memory",
                      (double) want / 1073741824.0);
        err = buf;
        return false;
    }
    const uint64_t G = vmm_granularity();
    base_ = r->base();
    vmm_ = std::move(r);
    vmm_shrunk_.assign((size_t) vmm_->chunks(), 0);
    seg_ = (int64_t) (((uint64_t) std::max<int64_t>(seg_req_, (int64_t) G) + G - 1) / G * G);
    arena_mode_ = ArenaMode::VmmUnified;
    strata::device_alloc_register(base_, (size_t) ((uint64_t) vmm_->chunks() * G));
    return true;
}

void ExpertCache::refresh_banked_dev_offsets(int64_t slab_idx) {
    if (slab_idx < 0 || slab_idx >= (int64_t) slabs_.size() || slabs_[(size_t) slab_idx] == nullptr || base_ == nullptr) return;
    const uintptr_t base_addr = (uintptr_t) base_;
    const uintptr_t slab_addr = (uintptr_t) slabs_[(size_t) slab_idx];
    const int64_t s0 = slab_start_slot_[(size_t) slab_idx];
    const int64_t s1 = slab_end_slot_[(size_t) slab_idx];
    for (int64_t s = s0; s < s1; ++s) {
        dev_off_[(size_t) s] = (uint64_t) ((slab_addr + (uintptr_t) slot_in_slab_[(size_t) s]) - base_addr);
    }
}

void ExpertCache::release_banked() {
    if (!slabs_.empty()) dpct::get_current_device().queues_wait_and_throw();
    auto& q = dpct::get_in_order_queue();
    for (uint8_t* p : slabs_) {
        if (p != nullptr) {
            strata::device_alloc_unregister(p);
            sycl::free(p, q);
        }
    }
    slabs_.clear();
    slab_bytes_.clear();
    slab_start_slot_.clear();
    slab_end_slot_.clear();
    slot_slab_.clear();
    slot_in_slab_.clear();
    dev_off_.clear();
    live_slabs_ = 0;
    base_ = nullptr;
    arena_mode_ = ArenaMode::Contiguous;
}

bool ExpertCache::open_banked(const std::vector<int64_t>& slot_strides, int64_t uniform_count, int64_t uniform_blob,
                              int64_t n_layers, int64_t n_expert, std::string& err) {
    const int64_t n_slots = slot_strides.empty() ? uniform_count : (int64_t) slot_strides.size();
    if (n_slots <= 0 || n_layers <= 0 || n_expert <= 0) {
        err = "ExpertCache: invalid banked cache dimensions";
        return false;
    }
    std::vector<uint64_t> off((size_t) n_slots + 1, 0);
    int64_t max_blob = uniform_blob;
    for (int64_t s = 0; s < n_slots; ++s) {
        const int64_t stride = slot_strides.empty() ? uniform_blob : slot_strides[(size_t) s];
        off[(size_t) s + 1] = off[(size_t) s] + (uint64_t) stride;
        if (stride > max_blob) max_blob = stride;
    }
    const uint64_t want = off.back();
    size_t free_b = 0, total_b = 0;
    if (DPCT_CHECK_ERROR(dpct::get_current_device().get_memory_info(free_b, total_b)) == 0) {
        free_b = expert_cache_available_bytes();
        if ((uint64_t) free_b < want) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "ExpertCache: %lld slots (%.2f GiB), but only %.2f GiB of VRAM is free "
                          "(%.2f GiB of %.2f GiB total). Lower --expert-cache.",
                          (long long) n_slots, (double) want / 1073741824.0,
                          (double) free_b / 1073741824.0, (double) (total_b - free_b) / 1073741824.0,
#ifdef STRATA_Q4_LITE
                          (double) total_b / 1073741824.0);
            err = buf;
            return false;
        }
    }
    int64_t eff_seg = seg_req_;
    if (total_b > 0 && total_b <= ((12ull << 30) + (512ull << 20))) {
        eff_seg = std::min<int64_t>(eff_seg, 256ll << 20);
    }
    const int64_t slab_cap = std::max<int64_t>(std::max<int64_t>(eff_seg, 64ll << 20), max_blob);
#else
                          (double) total_b / 1073741824.0);
            err = buf;
            return false;
        }
    }
#ifdef STRATA_Q4_LITE
    int64_t eff_seg = seg_req_;
    if (total_b > 0 && total_b <= ((12ull << 30) + (512ull << 20))) {
        eff_seg = std::min<int64_t>(eff_seg, 256ll << 20);
    }
    const int64_t slab_cap = std::max<int64_t>(std::max<int64_t>(eff_seg, 64ll << 20), max_blob);
#else
    const int64_t slab_cap = std::max<int64_t>(std::max<int64_t>(seg_req_, 64ll << 20), max_blob);
#endif
#endif
    slot_slab_.assign((size_t) n_slots, 0);
    slot_in_slab_.assign((size_t) n_slots, 0);
    slab_bytes_.clear();
    slab_start_slot_.clear();
    slab_end_slot_.clear();
    int64_t cur_bytes = 0, cur_start = 0;
    for (int64_t s = 0; s < n_slots; ++s) {
        const int64_t stride = (int64_t) (off[(size_t) s + 1] - off[(size_t) s]);
        if (cur_bytes > 0 && cur_bytes + stride > slab_cap) {
            slab_bytes_.push_back(cur_bytes);
            slab_start_slot_.push_back(cur_start);
            slab_end_slot_.push_back(s);
            cur_bytes = 0;
            cur_start = s;
        }
        slot_slab_[(size_t) s] = (int32_t) slab_bytes_.size();
        slot_in_slab_[(size_t) s] = (uint64_t) cur_bytes;
        cur_bytes += stride;
    }
    if (cur_bytes > 0) {
        slab_bytes_.push_back(cur_bytes);
        slab_start_slot_.push_back(cur_start);
        slab_end_slot_.push_back(n_slots);
    }
    slabs_.assign(slab_bytes_.size(), nullptr);
    auto& q = dpct::get_in_order_queue();
    for (size_t k = 0; k < slabs_.size(); ++k) {
        uint8_t* p = static_cast<uint8_t*>(strata::malloc_device_guarded((size_t) slab_bytes_[k], q, "expert cache slab"));
        if (p == nullptr) {
            char buf[220];
            std::snprintf(buf, sizeof buf, "ExpertCache: cudaMalloc failed: banked slab %zu of %zu (%.1f MiB)",
                          k + 1, slabs_.size(), (double) slab_bytes_[k] / 1048576.0);
            err = buf;
            release_banked();
            return false;
        }
        slabs_[k] = p;
        strata::device_alloc_register(p, (size_t) slab_bytes_[k]);
        strata::big_fill_zero(q, p, (size_t) slab_bytes_[k]);
    }
    base_ = slabs_[0];
    live_slabs_ = (int64_t) slabs_.size();
    seg_ = slab_cap;
    arena_mode_ = ArenaMode::BankedSlabs;
    dev_off_.assign((size_t) n_slots, 0);
    for (int64_t k = 0; k < live_slabs_; ++k) refresh_banked_dev_offsets(k);
    ++layout_epoch_;
    residency_.assign((size_t) (n_layers * n_expert), kNotResident);
    slots_ = n_slots;
    live_slots_ = n_slots;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    blob_ = max_blob;
    off_ = std::move(off);
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    layer_next_.assign((size_t) n_layers, 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    return true;
}

bool ExpertCache::zero_all() {
    auto& q = dpct::get_in_order_queue();
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        for (int64_t k = 0; k < live_slabs_; ++k) {
            if (slabs_[(size_t) k] != nullptr) strata::big_fill_zero(q, slabs_[(size_t) k], (size_t) slab_bytes_[(size_t) k]);
        }
        return true;
    }
    if (vmm_) {
        const uint64_t G = vmm_granularity();
        for (int64_t c = 0; c < vmm_->chunks(); ++c) {
            if (vmm_->mapped(c)) strata::big_fill_zero(q, base_ + (uint64_t) c * G, (size_t) G);
        }
        return true;
    }
    if (base_ == nullptr || bytes() <= 0) return true;
    strata::big_fill_zero(q, base_, (size_t) bytes());
    return true;
}

uint64_t ExpertCache::contiguous_tail_bytes(int64_t first_slot) const {
    if (first_slot < 0 || first_slot >= live_slots_) return 0;
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        const int32_t k0 = slot_slab_[(size_t) first_slot];
        const int32_t k1 = slot_slab_[(size_t) (live_slots_ - 1)];
        if (k0 != k1 || k0 < 0 || k0 >= live_slabs_) return 0;
        return (uint64_t) slab_bytes_[(size_t) k0] - slot_in_slab_[(size_t) first_slot];
    }
    return (uint64_t) bytes() - slot_offset(first_slot);
}
#endif

bool ExpertCache::shrink(int64_t keep_bytes, std::string &err) try {
#if defined(STRATA_Q4_LITE)
    if (arena_mode_ == ArenaMode::VmmUnified && vmm_) {
        const uint64_t G = vmm_granularity();
        if (G == 0) { err = "VmmUnified: granularity unavailable"; return false; }
        const int64_t keep_c = std::min<int64_t>(vmm_->chunks(), (int64_t) (((uint64_t) std::max<int64_t>(0, keep_bytes) + G - 1) / G));
        dpct::get_current_device().queues_wait_and_throw();
        for (int64_t c = vmm_->chunks() - 1; c >= keep_c; --c) {
            if (vmm_->mapped(c)) {
                const VmmChunk h = vmm_->unmap(c);
                if (h != 0) vmm_chunk_free(h);
                vmm_shrunk_[(size_t) c] = 1;
            }
        }
        int64_t top_c = 0;
        while (top_c < vmm_->chunks() && vmm_shrunk_[(size_t) top_c] == 0) ++top_c;
        live_slots_ = slots_within(top_c * (int64_t) G);
        return true;
    }
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        int64_t keep = 0, at = 0;
        while (keep < (int64_t) slabs_.size() && (keep == 0 || at < keep_bytes)) at += slab_bytes_[(size_t) keep++];
        if (keep >= live_slabs_) return true;
        dpct::get_current_device().queues_wait_and_throw();
        auto& q = dpct::get_in_order_queue();
        for (int64_t k = live_slabs_ - 1; k >= keep; --k) {
            if (slabs_[(size_t) k] != nullptr) {
                strata::device_alloc_unregister(slabs_[(size_t) k]);
                sycl::free(slabs_[(size_t) k], q);
                slabs_[(size_t) k] = nullptr;
            }
        }
        live_slabs_ = keep;
        live_slots_ = slab_end_slot_[(size_t) (live_slabs_ - 1)];
        ++layout_epoch_;
        return true;
    }
#endif
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
#if defined(STRATA_EC_NO_VMM)
    (void) keep_bytes;
    return false;
#else
    const Vmm& v = vmm();
    int64_t keep = 0, at = 0;   // the segments [0, keep) hold the first keep_bytes
    while (keep < (int64_t) segs_.size() && at < keep_bytes) at += seg_size_[(size_t) keep++];
    if (keep >= mapped_segs_) return true;
    if (DPCT_CHECK_ERROR(dpct::get_current_device().queues_wait_and_throw()) !=
        0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1010: SYCL uses exceptions to report errors and does not use the
        error codes. The cudaGetLastError function call was replaced with 0. You
        need to rewrite this code.
        */
        err = std::string("the device failed before the cache shrank: ") +
              dpct::get_error_string_dummy(0);
        return false;
    }
    const dpct::device_ptr va = reinterpret_cast<dpct::device_ptr>(base_);
    for (int64_t i = mapped_segs_ - 1; i >= keep; --i) {
        const dpct::device_ptr p =
            va + (dpct::device_ptr)((uint64_t)i * (uint64_t)seg_);
        if (v.unmap(p, (size_t)seg_size_[(size_t)i]) != 0 ||
            v.release((dpct::experimental::physical_mem_ptr)segs_[(size_t)i]) !=
                0) {
            err = "the driver refused to release an expert-cache segment";
            live_slots_ = slots_within(mapped_bytes());
            return false;
        }
        segs_[(size_t) i] = 0;
        mapped_segs_ = i;
    }
    live_slots_ = slots_within(mapped_bytes());
    return true;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool ExpertCache::grow(int64_t want_bytes, std::string& err) {
#if defined(STRATA_Q4_LITE)
    if (arena_mode_ == ArenaMode::VmmUnified && vmm_) {
        const uint64_t G = vmm_granularity();
        if (G == 0) { err = "VmmUnified: granularity unavailable"; return false; }
        int64_t cur_mapped = (int64_t) vmm_->mapped_bytes();
        bool ok = true;
        for (int64_t c = 0; c < vmm_->chunks(); ++c) {
            if (vmm_shrunk_[(size_t) c] == 0) continue;
            if (cur_mapped + (int64_t) G > want_bytes && (uint64_t) want_bytes < (uint64_t) full_bytes()) break;
            if (!vmm_->map_range(c, c + 1, [] { return (VmmChunk) 0; })) {
                err = "the driver has no VRAM for another expert-cache chunk";
                ok = false;
                break;
            }
            vmm_shrunk_[(size_t) c] = 0;
            cur_mapped += (int64_t) G;
        }
        int64_t top_c = 0;
        while (top_c < vmm_->chunks() && vmm_shrunk_[(size_t) top_c] == 0) ++top_c;
        live_slots_ = slots_within(top_c * (int64_t) G);
        return ok;
    }
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        auto& q = dpct::get_in_order_queue();
        int64_t at = mapped_bytes();
        bool ok = true;
        while (live_slabs_ < (int64_t) slabs_.size() &&
               (at + slab_bytes_[(size_t) live_slabs_] <= want_bytes || want_bytes >= full_bytes())) {
            const int64_t k = live_slabs_;
            uint8_t* p = static_cast<uint8_t*>(strata::malloc_device_guarded((size_t) slab_bytes_[(size_t) k], q, "expert cache slab"));
            if (p == nullptr) {
                err = "the driver has no VRAM for another expert-cache slab";
                ok = false;
                break;
            }
            slabs_[(size_t) k] = p;
            strata::device_alloc_register(p, (size_t) slab_bytes_[(size_t) k]);
            strata::big_fill_zero(q, p, (size_t) slab_bytes_[(size_t) k]);
            refresh_banked_dev_offsets(k);
            at += slab_bytes_[(size_t) k];
            ++live_slabs_;
            ++layout_epoch_;
        }
        live_slots_ = live_slabs_ > 0 ? slab_end_slot_[(size_t) (live_slabs_ - 1)] : 0;
        return ok;
    }
#endif
    if (segs_.empty()) {
        err = "the expert cache is not segmented (the engine needs --vram-elastic)";
        return false;
    }
#if defined(STRATA_EC_NO_VMM)
    (void) want_bytes;
    return false;
#else
    const Vmm& v = vmm();
    int dev = 0;
    dev = dpct::get_current_device_id();
    const dpct::device_ptr va = reinterpret_cast<dpct::device_ptr>(base_);
    int64_t at = mapped_bytes();
    while (mapped_segs_ < (int64_t) segs_.size() && at + seg_size_[(size_t) mapped_segs_] <= want_bytes) {
        const size_t i = (size_t) mapped_segs_;
        if (!map_segment(v, dev,
                         va + (dpct::device_ptr)((uint64_t)i * (uint64_t)seg_),
                         (size_t)seg_size_[i], segs_[i])) {
            /*
            DPCT1010: SYCL uses exceptions to report errors and does not use
            the error codes. The cudaGetLastError function call was replaced
            with 0. You need to rewrite this code.
            */
            (void)0;
            err = "the driver has no VRAM for another expert-cache segment";
            live_slots_ = slots_within(mapped_bytes());
            return false;
        }
        at += seg_size_[i];
        ++mapped_segs_;
    }
    live_slots_ = slots_within(mapped_bytes());
    return true;
#endif
}

#if defined(STRATA_USE_HIP)
bool ExpertCache::ensure_blocking_staging(std::size_t bytes, std::string& err) {
    if (bytes <= blocking_staging_bytes_) return true;
    void* next = nullptr;
    const cudaError_t status = cudaHostAlloc(&next, bytes, cudaHostAllocDefault);
    if (status != cudaSuccess) {
        err = std::string("ExpertCache: HIP blocking staging allocation: ") + cudaGetErrorString(status);
        return false;
    }
    if (blocking_staging_) (void) cudaFreeHost(blocking_staging_);
    blocking_staging_ = static_cast<uint8_t*>(next);
    blocking_staging_bytes_ = bytes;
    return true;
}
#endif

namespace {
bool g_cache_vmm = false;   // set_vmm
}  // namespace

void ExpertCache::set_vmm(bool enabled) { g_cache_vmm = enabled; }

bool ExpertCache::open(int64_t n_slots, int64_t n_layers, int64_t n_expert, int64_t blob_bytes,
                       std::string& err) {
    close();
    if (n_slots <= 0) {
        err = "ExpertCache: n_slots must be positive";
        return false;
    }
    if (n_layers <= 0 || n_expert <= 0 || blob_bytes <= 0) {
        err = "ExpertCache: n_layers, n_expert and blob_bytes must all be positive";
        return false;
    }

    const uint64_t want = (uint64_t) n_slots * (uint64_t) blob_bytes;

    // ---- **THE ALLOCATION IS CHECKED AGAINST THE CARD, NOT AGAINST THE REQUEST.**
    //
    // `cudaMalloc` failing is the easy case. The one that matters is a machine where the weights already own
    // most of VRAM: the cache then takes what is left and `slots()` would report the number ASKED FOR while
    // `device_slot()` walks off the end. So the free-VRAM figure is read and compared BEFORE the allocation,
    // and the two numbers are named in the refusal.
    size_t free_b = 0, total_b = 0;
    /*
    DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for
    device information which may not be supported by all compilers or runtimes.
    You may need to adjust the code.
    */
    if (DPCT_CHECK_ERROR(
            dpct::get_current_device().get_memory_info(free_b, total_b)) == 0) {
        free_b = expert_cache_available_bytes();
        if ((uint64_t) free_b < want) {
            char buf[320];
            std::snprintf(buf, sizeof buf,
                          "ExpertCache: %lld slots x %lld B = %.2f GiB, but only %.2f GiB of VRAM is free "
                          "(%.2f GiB of %.2f GiB total). Lower --expert-cache.",
                          (long long) n_slots, (long long) blob_bytes, (double) want / 1073741824.0,
                          (double) free_b / 1073741824.0, (double) (total_b - free_b) / 1073741824.0,
                          (double) total_b / 1073741824.0);
            err = buf;
            return false;
        }
    }

#if defined(STRATA_Q4_LITE)
    if (seg_req_ > 0 && should_use_banked_slabs()) {
        return open_banked({}, n_slots, blob_bytes, n_layers, n_expert, err);
    }
    if (seg_req_ > 0) {
        if (!open_vmm_unified(want, err)) return false;
    } else if (g_cache_vmm && vmm_available()) {
#else
    if (seg_req_ > 0) {   // #533: --vram-elastic: physical segments behind one address range (zeroed below)
        if (!open_segmented(want, err)) return false;
    } else if (g_cache_vmm && vmm_available()) {
#endif
        // the elastic K/V: every chunk mapped now; the K/V may later take some of them (and give them back)
        auto r = std::make_unique<VmmRange>();
        if (!r->reserve(want) || !r->map_range(0, r->chunks(), [] { return (VmmChunk) 0; })) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "ExpertCache: mapping %.2f GiB of VRAM failed: out of memory",
                          (double) want / 1073741824.0);
            err = buf;
            return false;
        }
        base_ = r->base();
        vmm_ = std::move(r);
#if defined(STRATA_SYCL_FIXED_EXPERT_ARENA)
    } else if (sycl_fixed_expert_cache_enabled()) {
        auto& queue = dpct::get_in_order_queue();
        auto arena = std::make_shared<SyclFixedExpertArena>(queue);
        try {
            auto* mapped = arena->open(queue, want);
            if (!mapped) {
                err = "ExpertCache: Level Zero did not map the fixed expert arena";
                return false;
            }
            if (strata::arena_alias_guard_enabled() && strata::arena_alias_check(queue, mapped, want) != 0) {
                err = "ExpertCache: Level Zero virtual expert cache pages alias";
                return false;
            }
            base_ = mapped;
        } catch (const sycl::exception& error) {
            err = std::string("ExpertCache: Level Zero virtual mapping failed: ") + error.what();
            return false;
        }
        strata::device_alloc_register(base_, static_cast<size_t>(want));
        sycl_fixed_arena_ = std::move(arena);
#endif
    } else if (DPCT_CHECK_ERROR(
                   base_ = (uint8_t *)strata::malloc_device_guarded(
                       (size_t)want, dpct::get_in_order_queue(), "expert cache arena")) != 0 ||
               base_ == nullptr) {   // Level Zero answers a too-large allocation with null, not an exception
        // (an Arc A750 caps one allocation at 4 GiB unless UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1)
        base_ = nullptr;
        char buf[256];
        std::snprintf(
            buf, sizeof buf, "ExpertCache: cudaMalloc(%.2f GiB) failed: %s",
            /*
            DPCT1009: SYCL reports errors using exceptions and does not use
            error codes. Please replace the "get_error_string_dummy(...)" with a
            real error-handling function.
            */
            /*
            DPCT1010: SYCL uses exceptions to report errors and does not
            use the error codes. The cudaGetLastError function call was replaced
            with 0. You need to rewrite this code.
            */
            (double)want / 1073741824.0, dpct::get_error_string_dummy(0));
        err = buf;
        return false;
    }
    // Zeroed so a slot read before it is filled is a DETERMINISTIC wrong answer rather than whatever the
    // allocator handed back.  A stale block of a previous process's memory would still sum to finite floats.
    if (DPCT_CHECK_ERROR(
            (strata::big_fill_zero(dpct::get_in_order_queue(), base_, (size_t)want), 0)) !=
        0) {
        err = "ExpertCache: cudaMemset of the slot arena failed";
        close();
        return false;
    }

    residency_.assign((size_t) (n_layers * n_expert), kNotResident);
    slots_ = n_slots;
    live_slots_ = n_slots;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    blob_ = blob_bytes;
#if defined(STRATA_USE_HIP)
    if (!ensure_blocking_staging((std::size_t) blob_, err)) {
        close();
        return false;
    }
#endif
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    // R4.2g: each layer starts at the bottom of its own range.  Built here rather than lazily so `admit`
    // stays allocation-free on the token path.
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    return true;
}

bool ExpertCache::open_sized(const std::vector<int64_t>& slot_bytes, int64_t n_layers, int64_t n_expert,
                             std::string& err) {
    if (slot_bytes.empty()) { err = "ExpertCache: no slots"; return false; }
#if defined(STRATA_Q4_LITE)
    if (seg_req_ > 0 && should_use_banked_slabs()) {
        close();
        std::vector<int64_t> strides(slot_bytes.size(), 0);
        int64_t mx = 0;
        for (size_t i = 0; i < slot_bytes.size(); ++i) {
            strides[i] = ((slot_bytes[i] + 255) / 256) * 256;
            if (slot_bytes[i] > mx) mx = slot_bytes[i];
        }
        if (!open_banked(strides, 0, mx, n_layers, n_expert, err)) return false;
        blob_ = mx;
        return true;
    }
#endif
    int64_t mx = 0;
    std::vector<uint64_t> off(slot_bytes.size() + 1, 0);
    for (size_t i = 0; i < slot_bytes.size(); ++i) {
        // 256-byte aligned slots, so every blob starts where the kernels' vector loads expect it
        off[i + 1] = off[i] + ((uint64_t) slot_bytes[i] + 255) / 256 * 256;
        mx = slot_bytes[i] > mx ? slot_bytes[i] : mx;
    }
    // one allocation of the summed size, through the uniform path's checks: n "slots" of 1 byte
    if (!open((int64_t) off.back(), n_layers, n_expert, 1, err)) return false;
    slots_ = (int64_t) slot_bytes.size();
    live_slots_ = slots_;
    blob_ = mx;
    off_ = std::move(off);
#if defined(STRATA_USE_HIP)
    if (!ensure_blocking_staging((std::size_t) blob_, err)) {
        close();
        return false;
    }
#endif
    // #369: each layer's cursor at the bottom of its own range, as open() seeds it - open() above ran on byte-sized
    // "slots", so its seeds are not slot indices
    layer_next_.assign((size_t) (n_layers > 0 ? n_layers : 0), 0);
    for (int64_t l = 0; l < n_layers; ++l) {
        int64_t lo = 0, hi = 0;
        layer_slot_range(l, lo, hi);
        layer_next_[(size_t) l] = (int32_t) lo;
    }
    return true;
}

void ExpertCache::close() {
#if defined(STRATA_USE_HIP)
    if (blocking_staging_) (void) cudaFreeHost(blocking_staging_);
    blocking_staging_ = nullptr;
    blocking_staging_bytes_ = 0;
#endif
    off_.clear();
#if defined(STRATA_Q4_LITE)
    vmm_shrunk_.clear();
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        release_banked();
    } else
#endif
    if (!segs_.empty()) {
        release_segmented();
    } else if (vmm_) {
        vmm_.reset();   // unmaps and frees every chunk it still holds
        strata::device_alloc_unregister(base_);
        base_ = nullptr;
#if defined(STRATA_SYCL_FIXED_EXPERT_ARENA)
    } else if (sycl_fixed_arena_) {
        dpct::get_current_device().queues_wait_and_throw();
        strata::device_alloc_unregister(base_);
        sycl_fixed_arena_.reset();
        base_ = nullptr;
#endif
    } else if (base_ != nullptr) {
        strata::device_alloc_unregister(base_);
        sycl::free(base_, dpct::get_in_order_queue());
        base_ = nullptr;
    }
#if defined(STRATA_Q4_LITE)
    arena_mode_ = ArenaMode::Contiguous;
#endif
    residency_.clear();
    slots_ = 0;
    live_slots_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    blob_ = 0;
    next_free_ = 0;
    fills_ = 0;
    admitted_ = 0;
    layer_next_.clear();
}

/// R4.2g.  Layer `l` owns `[l*q, (l+1)*q)` with `q = slots_ / n_layers_`; the LAST layer takes whatever is
/// left over, so the ranges always cover `0..slots_` exactly and no slot is orphaned by the division.
void ExpertCache::layer_slot_range(int64_t layer, int64_t& lo, int64_t& hi) const {
    lo = 0;
    hi = 0;
    if (n_layers_ <= 0 || slots_ <= 0 || layer < 0 || layer >= n_layers_) return;
    const int64_t q = slots_ / n_layers_;
    lo = layer * q;
    hi = (layer == n_layers_ - 1) ? slots_ : (layer + 1) * q;
}

int32_t ExpertCache::slot_of(int64_t layer, int64_t expert) const {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    return residency_[(size_t) (layer * n_expert_ + expert)];
}

int32_t ExpertCache::admit(int64_t layer, int64_t expert) {
    if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_) return kNotResident;
    const size_t at = (size_t) (layer * n_expert_ + expert);
    if (residency_[at] != kNotResident) return residency_[at];
    // R4.2g: THE PER-LAYER PATH.  Same "no eviction" rule, but the ceiling is this layer's own range rather
    // than one counter shared by all 48 - which is what confined the measured hit rate to 2.97%.
    if (per_layer_) {
        if (layer_next_.empty()) return kNotResident;
        int64_t lo = 0, hi = 0;
        layer_slot_range(layer, lo, hi);
        if ((int64_t) layer_next_[(size_t) layer] >= hi) return kNotResident;   // this layer's quota is full
        residency_[at] = layer_next_[(size_t) layer]++;
        ++admitted_;
        return residency_[at];
    }
    if (next_free_ >= slots_) return kNotResident;   // full: no eviction, deliberately - see the header
    residency_[at] = (int32_t) next_free_;
    return (int32_t) next_free_++;
}

uint8_t* ExpertCache::device_slot(int32_t slot) {
    if (slot < 0 || slot >= slots_) return nullptr;
#if defined(STRATA_Q4_LITE)
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        const int32_t k = slot_slab_[(size_t) slot];
        if (k < 0 || k >= live_slabs_ || slabs_[(size_t) k] == nullptr) return nullptr;
        return slabs_[(size_t) k] + slot_in_slab_[(size_t) slot];
    }
#endif
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

const uint8_t* ExpertCache::device_slot(int32_t slot) const {
    if (slot < 0 || slot >= slots_) return nullptr;
#if defined(STRATA_Q4_LITE)
    if (arena_mode_ == ArenaMode::BankedSlabs) {
        const int32_t k = slot_slab_[(size_t) slot];
        if (k < 0 || k >= live_slabs_ || slabs_[(size_t) k] == nullptr) return nullptr;
        return slabs_[(size_t) k] + slot_in_slab_[(size_t) slot];
    }
#endif
    if (!off_.empty()) return base_ + off_[(size_t) slot];
    return base_ + (size_t) slot * (size_t) blob_;
}

// Every build: the prompt-loan refill in generate.cpp (refill_issue) calls it outside the STRATA_HAVE_Q4S guard.
size_t ExpertCache::slot_capacity(int32_t slot) const {
    if (slot < 0 || slot >= slots_) return 0;
    return (size_t) slot_room(slot);
}

#if defined(STRATA_HAVE_Q4S)
bool ExpertCache::scrub_loan_boundary(int32_t first_lent_slot, std::string& err, void* stream) try {
    if (first_lent_slot < 0 || first_lent_slot >= slots_) return true;
    uint8_t* dst = device_slot(first_lent_slot);
    const size_t cap = slot_capacity(first_lent_slot);
    if (dst == nullptr || cap == 0) return true;
    const size_t pad = std::min<size_t>(512, cap);
    const dpct::err0 e = DPCT_CHECK_ERROR(strata::q_of(stream)->memset(dst, 0, pad));
    if (e != 0) {
        err = std::string("ExpertCache::scrub_loan_boundary: ") + dpct::get_error_string_dummy(e);
        return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
    err = std::string("ExpertCache::scrub_loan_boundary: ") + exc.what();
    return false;
}

bool ExpertCache::fill_slot(int32_t slot, const uint8_t *host_blob,
                            void *stream, std::string &err, int64_t bytes) try {
    const size_t cap = slot_capacity(slot);
#else
bool ExpertCache::fill_slot(int32_t slot, const uint8_t *host_blob,
                            void *stream, std::string &err, int64_t bytes) try {
    const size_t n = (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
#endif
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) {
        err = "ExpertCache::fill_slot: slot " + std::to_string(slot) + " is outside 0.." +
              std::to_string(slots_ - 1);
        return false;
    }
#if defined(STRATA_HAVE_Q4S)
    const bool q4s_rule = strata::kernels::cpu::expert_layout().sk;   // Q4S: variable-size blobs, checked against the slot; any other pack: the rule without Q4S
    if (q4s_rule && bytes > 0 && (size_t) bytes > cap) {
        err = "ExpertCache::fill_slot: blob (" + std::to_string(bytes) + " B) exceeds slot " +
              std::to_string(slot) + " capacity (" + std::to_string(cap) + " B)";
        return false;
    }
    const size_t n = q4s_rule ? (size_t) (bytes > 0 ? (size_t) bytes : cap) : (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
#endif
    if (host_blob == nullptr) {
        err = "ExpertCache::fill_slot: the host blob is null";
        return false;
    }
    /*
    DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While
    the origin API might be synchronous, it depends on the type of operand
    memory, so you may need to call wait() on event return by memcpy API to
    ensure synchronization behavior.
    */
    const dpct::err0 e =
        DPCT_CHECK_ERROR(strata::q_of(stream)->memcpy(dst, host_blob, n));
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (e != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("ExpertCache::fill_slot: ") +
              dpct::get_error_string_dummy(e);
        return false;
    }
    ++fills_;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool ExpertCache::fill_slot_blocking(int32_t slot, const uint8_t *host_blob,
                                     std::string &err, int64_t bytes) try {
#if defined(STRATA_HAVE_Q4S)
    const size_t cap = slot_capacity(slot);
#else
    const size_t n = (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
#endif
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr) {
        err = "ExpertCache::fill_slot_blocking: slot outside the arena";
        return false;
    }
#if defined(STRATA_HAVE_Q4S)
    const bool q4s_rule = strata::kernels::cpu::expert_layout().sk;   // Q4S: variable-size blobs, checked against the slot; any other pack: the rule without Q4S
    if (q4s_rule && bytes > 0 && (size_t) bytes > cap) {
        err = "ExpertCache::fill_slot_blocking: blob (" + std::to_string(bytes) + " B) exceeds slot " +
              std::to_string(slot) + " capacity (" + std::to_string(cap) + " B)";
        return false;
    }
    const size_t n = q4s_rule ? (size_t) (bytes > 0 ? (size_t) bytes : cap) : (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
#endif
    if (host_blob == nullptr) {
        err = "ExpertCache::fill_slot_blocking: the host blob is null";
        return false;
    }
#if defined(STRATA_USE_HIP)
    // Bound HIP's pageable-source staging to one expert instead of repeatedly
    // registering regions of the mmap. The blocking copy completes before reuse.
    if (!blocking_staging_ || n > blocking_staging_bytes_) {
        err = "ExpertCache::fill_slot_blocking: HIP staging buffer is too small";
        return false;
    }
    std::memcpy(blocking_staging_, host_blob, n);
    const cudaError_t e = cudaMemcpy(dst, blocking_staging_, n, cudaMemcpyHostToDevice);
#else
    /*
    DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming
    in the original code the source host memory is pageable memory. If the
    memory is not pageable, call wait() on event return by memcpy API to ensure
    synchronization behavior.
    */
    const dpct::err0 e =
        DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(dst, host_blob, n).wait());
#endif
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (e != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("ExpertCache::fill_slot_blocking: ") +
              dpct::get_error_string_dummy(e);
        return false;
    }
    ++fills_;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool ExpertCache::fill_slot_queued(int32_t slot, const uint8_t *host_blob,
                                   std::string &err, int64_t bytes) try {
#if defined(STRATA_HAVE_Q4S)
    const size_t cap = slot_capacity(slot);
#else
    const size_t n = (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
#endif
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr || host_blob == nullptr) {
        err = dst == nullptr ? "ExpertCache::fill_slot_queued: slot outside the arena"
                             : "ExpertCache::fill_slot_queued: the host blob is null";
        return false;
    }
#if defined(STRATA_HAVE_Q4S)
    const bool q4s_rule = strata::kernels::cpu::expert_layout().sk;   // Q4S: variable-size blobs, checked against the slot; any other pack: the rule without Q4S
    if (q4s_rule && bytes > 0 && (size_t) bytes > cap) {
        err = "ExpertCache::fill_slot_queued: blob (" + std::to_string(bytes) + " B) exceeds slot " +
              std::to_string(slot) + " capacity (" + std::to_string(cap) + " B)";
        return false;
    }
    const size_t n = q4s_rule ? (size_t) (bytes > 0 ? (size_t) bytes : cap) : (size_t) (bytes > 0 && bytes <= blob_ ? bytes : blob_);
#endif
    /*
    DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While
    the origin API might be synchronous, it depends on the type of operand
    memory, so you may need to call wait() on event return by memcpy API to
    ensure synchronization behavior.
    */
    const dpct::err0 e =
        DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(dst, host_blob, n).wait());
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (e != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("ExpertCache::fill_slot_queued: ") +
              dpct::get_error_string_dummy(e);
        return false;
    }
    ++fills_;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
#if defined(STRATA_HAVE_Q4S)
}

bool ExpertCache::fill_slot_queued_parts(int32_t slot, const BlobPart* parts, int n, std::string& err) try {
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr || parts == nullptr || n <= 0) {
        err = dst == nullptr ? "ExpertCache::fill_slot_queued_parts: slot outside the arena"
                             : "ExpertCache::fill_slot_queued_parts: invalid parts";
        return false;
    }
    const size_t cap = slot_capacity(slot);
    for (int i = 0; i < n; ++i) {
        if (parts[i].p == nullptr || parts[i].at > cap || parts[i].n > cap - parts[i].at) {
            err = "ExpertCache::fill_slot_queued_parts: part " + std::to_string(i) + " out of slot bounds";
            return false;
        }
    }
    sycl::queue& q = dpct::get_in_order_queue();
    for (int i = 0; i < n; ++i) {
        if (parts[i].n == 0) continue;
        const dpct::err0 e = DPCT_CHECK_ERROR(q.memcpy(dst + parts[i].at, parts[i].p, (size_t) parts[i].n));
        if (e != 0) {
            err = std::string("ExpertCache::fill_slot_queued_parts: ") + dpct::get_error_string_dummy(e);
            return false;
        }
    }
    ++fills_;
    return true;
}
catch (sycl::exception const &exc) {
    err = std::string("ExpertCache::fill_slot_queued_parts: ") + exc.what();
    return false;
}

bool ExpertCache::fill_slot_parts(int32_t slot, const BlobPart* parts, int n, void* stream, std::string& err) try {
    uint8_t* dst = device_slot(slot);
    if (dst == nullptr || parts == nullptr || n <= 0) {
        err = dst == nullptr ? "ExpertCache::fill_slot_parts: slot outside the arena"
                             : "ExpertCache::fill_slot_parts: invalid parts";
        return false;
    }
    const size_t cap = slot_capacity(slot);
    for (int i = 0; i < n; ++i) {
        if (parts[i].p == nullptr || parts[i].at > cap || parts[i].n > cap - parts[i].at) {
            err = "ExpertCache::fill_slot_parts: part " + std::to_string(i) + " out of slot bounds";
            return false;
        }
    }
    sycl::queue* q = strata::q_of(stream);
    for (int i = 0; i < n; ++i) {
        if (parts[i].n == 0) continue;
        const dpct::err0 e = DPCT_CHECK_ERROR(q->memcpy(dst + parts[i].at, parts[i].p, (size_t) parts[i].n));
        if (e != 0) {
            err = std::string("ExpertCache::fill_slot_parts: ") + dpct::get_error_string_dummy(e);
            return false;
        }
    }
    ++fills_;
    return true;
}
catch (sycl::exception const &exc) {
    err = std::string("ExpertCache::fill_slot_parts: ") + exc.what();
    return false;
#endif
}

bool ExpertCache::sync_queued(std::string &err) try {
    const dpct::err0 e = DPCT_CHECK_ERROR(dpct::get_in_order_queue().wait());
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (e != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("ExpertCache::sync_queued: ") +
              dpct::get_error_string_dummy(e);
        return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool ExpertCache::verify_slot(int32_t slot, const uint8_t *host_blob,
                              std::string &err, int64_t bytes) try {
    const int64_t nb = bytes > 0 && bytes <= blob_ ? bytes : blob_;
    const uint8_t* src = device_slot(slot);
    if (src == nullptr) {
        err = "ExpertCache::verify_slot: slot outside the arena";
        return false;
    }
    // `cudaMemcpy` and not `cudaMemcpyAsync`: this is a startup check, and a check that can be read before it
    // has happened is not a check.  It also synchronises the fills queued before it, which is what makes the
    // comparison meaningful.
    std::vector<uint8_t> got((size_t) nb);
    const dpct::err0 e = DPCT_CHECK_ERROR(
        dpct::get_in_order_queue().memcpy(got.data(), src, (size_t)nb).wait());
    /*
    DPCT1000: Error handling if-stmt was detected but could not be
    rewritten.
    */
    if (e != 0) {
        /*
        DPCT1009: SYCL reports errors using exceptions and does not use
        error codes. Please replace the "get_error_string_dummy(...)" with a
        real error-handling function.
        */
        /*
        DPCT1001: The statement could not be removed.
        */
        err = std::string("ExpertCache::verify_slot: ") +
              dpct::get_error_string_dummy(e);
        return false;
    }
    if (std::memcmp(got.data(), host_blob, (size_t) nb) != 0) {
        size_t first = 0;
        while (first < (size_t) nb && got[first] == host_blob[first]) ++first;
        char buf[384];
        std::snprintf(buf, sizeof buf,
                      "ExpertCache::verify_slot: slot %d differs from the arena at byte %llu (of %lld): device %02x%02x%02x%02x, arena %02x%02x%02x%02x",
                      (int) slot, (unsigned long long) first, (long long) blob_, first < (size_t) nb ? got[first] : 0,
                      first + 1 < (size_t) nb ? got[first + 1] : 0, first + 2 < (size_t) nb ? got[first + 2] : 0,
                      first + 3 < (size_t) nb ? got[first + 3] : 0, first < (size_t) nb ? host_blob[first] : 0,
                      first + 1 < (size_t) nb ? host_blob[first + 1] : 0, first + 2 < (size_t) nb ? host_blob[first + 2] : 0,
                      first + 3 < (size_t) nb ? host_blob[first + 3] : 0);
        err = buf;
        return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace strata::core
