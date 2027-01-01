#include "strata/core/vmm.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <mutex>

namespace strata::core {
namespace {

struct DevVmm {
    bool probed = false;
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    CUdevice cu_dev = 0;
};

struct Api {
    static constexpr int kMaxDevs = 32;
    bool fns_ok = false;
    decltype(&cuDeviceGet) device_get = nullptr;
    decltype(&cuDeviceGetAttribute) attr = nullptr;
    decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
    std::mutex mu;
    DevVmm devs[kMaxDevs]{};
};

template <class F> bool resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else   // the versioned query arrived in CUDA 12.5
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = (F) p;
    return true;
}

// never destroyed: the K/V pools and the cache release their chunks from static destructors at exit
Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        if (!resolve("cuDeviceGet", a.device_get) ||
            !resolve("cuDeviceGetAttribute", a.attr) || !resolve("cuMemGetAllocationGranularity", a.granularity) ||
            !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
            !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) || !resolve("cuMemMap", a.map) ||
            !resolve("cuMemUnmap", a.unmap) || !resolve("cuMemSetAccess", a.access))
            return;
        a.fns_ok = true;
    });
    return a;
}

int cur_cuda_device() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return dev;
}

DevVmm probe_dev(int dev) {
    Api& a = api();
    DevVmm empty{};
    if (!a.fns_ok || dev < 0 || dev >= Api::kMaxDevs) return empty;
    std::lock_guard<std::mutex> lk(a.mu);
    DevVmm& d = a.devs[dev];
    if (d.probed) return d;
    d.probed = true;
    d.dev = dev;
    CUdevice cu_dev = 0;
    if (a.device_get(&cu_dev, dev) != CUDA_SUCCESS) return d;
    int vmm = 0;
    if (a.attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS || !vmm)
        return d;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t g = 0;
    if (a.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return d;
    d.cu_dev = cu_dev;
    d.gran = g;
    d.ok = true;
    return d;
}

}  // namespace

bool vmm_available() { return probe_dev(cur_cuda_device()).ok; }
uint64_t vmm_granularity() {
    const DevVmm d = probe_dev(cur_cuda_device());
    return d.ok ? d.gran : 0;
}

VmmChunk vmm_chunk_new() {
    const int dev = cur_cuda_device();
    const DevVmm d = probe_dev(dev);
    const Api& a = api();
    if (!d.ok) return 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = d.dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) d.gran, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().fns_ok) api().release((CUmemGenericAllocationHandle) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const int dev = cur_cuda_device();
    const DevVmm d = probe_dev(dev);
    const Api& a = api();
    if (!d.ok || bytes == 0) return false;
    const uint64_t n = (bytes + d.gran - 1) / d.gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * d.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    dev_ = d.dev;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const DevVmm d = probe_dev(dev_ >= 0 ? dev_ : cur_cuda_device());
    const Api& a = api();
    if (d.ok) {
        for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
        a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * d.gran));
    }
    base_ = 0;
    dev_ = -1;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const DevVmm d = probe_dev(dev_ >= 0 ? dev_ : cur_cuda_device());
    const Api& a = api();
    if (!d.ok) return false;
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * d.gran), (size_t) d.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const DevVmm d = probe_dev(dev_ >= 0 ? dev_ : cur_cuda_device());
    const Api& a = api();
    if (!d.ok) return false;
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = d.dev;
    desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * d.gran), (size_t) ((uint64_t) (hi - lo) * d.gran), &desc, 1) ==
           CUDA_SUCCESS;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const DevVmm d = probe_dev(dev_ >= 0 ? dev_ : cur_cuda_device());
    const Api& a = api();
    if (!d.ok) return 0;
    const VmmChunk h = h_[(size_t) i];
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * d.gran), (size_t) d.gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    return h;
}

}  // namespace strata::core

#else  // not CUDA
// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#if defined(__linux__)
#include <sys/resource.h>
#endif
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
};
// #9409: On Linux kernels < 7.3.8 with Resizable BAR, amdgpu/AMDKFD does not flush GPU UTCL2 TLB entries after
// hipMemUnmap, so a subsequent remap at the same VA can fault on stale translations.  Track unmaps process-wide
// (KV unmaps and expert-cache remaps live on distinct VmmRange instances) and issue a 4 MiB hipMalloc + hipFree
// TLB flush on the next successful hipMemSetAccess (STRATA_HIP_VMM_FLUSH=0 disables).
std::atomic<bool> g_hip_vmm_tlb_dirty{false};
bool hip_vmm_flush_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_HIP_VMM_FLUSH");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
#if defined(__linux__)
        return true;
#else
        return false;
#endif
    }();
    return on;
}
// Each hipMemCreate opens a dma-buf and keeps that descriptor until hipMemRelease.  An 8 GiB expert arena is about
// 4100 chunks of 2 MiB, and a full K/V context adds about as many again.  A soft RLIMIT_NOFILE of 1024 dies near
// chunk 1017.  ROCm then returns hipErrorOutOfMemory while the card still has free memory.  The descriptor has to
// stay open: the handle is fd-backed, and closing it breaks hipMemRelease and hipMemUnmap.
void raise_nofile_for_vmm() {
#if defined(__linux__)
    struct rlimit rl {};
    if (getrlimit(RLIMIT_NOFILE, &rl) != 0) return;
    constexpr rlim_t kWant = 65536;
    if (rl.rlim_cur >= kWant) return;
    const rlim_t cap = rl.rlim_max == RLIM_INFINITY ? kWant : rl.rlim_max;
    const rlim_t target = cap < kWant ? cap : kWant;
    if (target > rl.rlim_cur) {
        struct rlimit up = rl;
        up.rlim_cur = target;
        if (setrlimit(RLIMIT_NOFILE, &up) == 0) rl.rlim_cur = target;
    }
    if (rl.rlim_cur >= kWant) return;
    const unsigned long long hard = rl.rlim_max == RLIM_INFINITY ? ~0ull : (unsigned long long) rl.rlim_max;
    std::fprintf(stderr,
                 "strata: HIP virtual memory: open-file limit is %llu (hard %llu). Each 2 MiB chunk keeps one "
                 "descriptor, and a limit near 1024 makes hipMemCreate report out of memory while the card still "
                 "has free memory. Raise the hard limit (LimitNOFILE or ulimit -n) to at least %llu.\n",
                 (unsigned long long) rl.rlim_cur, hard, (unsigned long long) kWant);
#else
    return;
#endif
}
void fail(const char* what, hipError_t e) {
    static int n = 0;
    if (n++ < 8) {
        std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
#if defined(__linux__)
        struct rlimit rl {};
        if (e == hipErrorOutOfMemory && std::strcmp(what, "hipMemCreate") == 0 && getrlimit(RLIMIT_NOFILE, &rl) == 0 &&
            rl.rlim_cur < 65536)
            std::fprintf(stderr,
                         "strata: HIP virtual memory: hipMemCreate keeps one descriptor per chunk; the open-file "
                         "limit is %llu, which ROCm reports as out of memory.\n",
                         (unsigned long long) rl.rlim_cur);
#endif
    }
    (void) hipGetLastError();
}
hipMemAllocationProp alloc_prop(int dev) {
    hipMemAllocationProp p{};
    p.type = hipMemAllocationTypePinned;
    p.requestedHandleType = hipMemHandleTypeNone;
    p.location.type = hipMemLocationTypeDevice;
    p.location.id = dev;
    return p;
}
const Api& api() {
    static Api& a = *new Api;   // never destroyed: the K/V pools and the cache release their chunks from static destructors
    static std::once_flag once;
    std::call_once(once, [] {
        const char* env = std::getenv("STRATA_HIP_VMM");
#if defined(_WIN32)
        // Windows HIP (WDDM) reports hipDeviceAttributeVirtualMemoryManagementSupported=1
        // on gfx1201, but hipMemMap/hipMemSetAccess ranges silently corrupt GPU memory
        // (divergent tokens on elastic K/V and non-finite logits on the elastic expert pool).
        // Keep HIP VMM off by default on Windows unless explicitly opted in via STRATA_HIP_VMM=1.
        if (env == nullptr || env[0] != '1') return;
#else
        if (env != nullptr && env[0] == '0') return;
#endif
        if (hipGetDevice(&a.dev) != hipSuccess) { (void) hipGetLastError(); return; }
        hipDeviceProp_t dev_prop{};
        const char* arch = nullptr;
        if (hipGetDeviceProperties(&dev_prop, a.dev) == hipSuccess) arch = dev_prop.gcnArchName;
        else (void) hipGetLastError();
#if defined(__linux__)
        constexpr bool kLinuxHost = true;
#else
        constexpr bool kLinuxHost = false;
#endif
#if defined(_WIN32)
        constexpr bool kWinHost = true;
#else
        constexpr bool kWinHost = false;
#endif
        if (!hip_vmm_enabled(arch, kLinuxHost, kWinHost, env)) {
            if (kWinHost) {
                std::fprintf(stderr, "strata: HIP virtual memory: off by default on Windows HIP "
                                     "(set STRATA_HIP_VMM=1 to opt in)\n");
            } else {
                std::fprintf(stderr, "strata: HIP virtual memory: off by default on Linux %s "
                                     "(ROCm hipMemUnmap->hipMemMap UTCL2 fault, #7884; set STRATA_HIP_VMM=1 to opt in)\n",
                             arch != nullptr ? arch : "gfx103x");
            }
            return;
        }
        int vmm = 0;
        if (hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, a.dev) != hipSuccess || !vmm) {
            (void) hipGetLastError();
            return;
        }
        const hipMemAllocationProp prop = alloc_prop(a.dev);
        size_t g = 0;
        if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || g == 0) {
            (void) hipGetLastError();
            return;
        }
        // gfx1201 reports a 4 KiB minimum granularity; the elastic range works in 2 MiB chunks like CUDA's (any multiple of the minimum)
        const uint64_t want = 2ull << 20;
        a.gran = g >= want ? g : (want + g - 1) / g * g;
        raise_nofile_for_vmm();
        a.ok = true;
    });
    return a;
}
}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    const hipMemAllocationProp prop = alloc_prop(a.dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) a.gran, &prop, 0); e != hipSuccess) { fail("hipMemCreate", e); return 0; }
    return (VmmChunk) (uintptr_t) h;
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    void* p = nullptr;
    if (const hipError_t e = hipMemAddressReserve(&p, (size_t) (n * a.gran), (size_t) a.gran, nullptr, 0); e != hipSuccess) { fail("hipMemAddressReserve", e); return false; }
    base_ = (unsigned long long) (uintptr_t) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    (void) hipMemAddressFree((void*) (uintptr_t) base_, (size_t) ((uint64_t) h_.size() * a.gran));
    base_ = 0;
    h_.clear();
}

int64_t VmmRange::mapped_count() const {
    int64_t n = 0;
    for (const VmmChunk h : h_) n += h != 0;
    return n;
}

bool VmmRange::map_one(int64_t i, VmmChunk h) {
    const Api& a = api();
    if (const hipError_t e = hipMemMap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0,
                                      (hipMemGenericAllocationHandle_t) (uintptr_t) h, 0);
        e != hipSuccess) {
        fail("hipMemMap", e);
        return false;
    }
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    hipMemAccessDesc d{};
    d.location.type = hipMemLocationTypeDevice;
    d.location.id = a.dev;
    d.flags = hipMemAccessFlagsProtReadWrite;
    // #10938: map_one() maps each 2 MiB granule individually via hipMemMap; set RW access
    // per granule on ROCm/HIP so every newly mapped chunk updates its GPU page-table permissions
    // instead of spanning multiple separate mappings in one hipMemSetAccess call.
    for (int64_t i = lo; i < hi; ++i) {
        const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran),
                                             (size_t) a.gran, &d, 1);
        if (e != hipSuccess) { fail("hipMemSetAccess", e); return false; }
    }
    if (hip_vmm_flush_enabled() && g_hip_vmm_tlb_dirty.exchange(false, std::memory_order_acq_rel)) {
        void* flush_ptr = nullptr;
        constexpr size_t kTlbFlushBytes = 4u << 20;
        const hipError_t fe = hipMalloc(&flush_ptr, kTlbFlushBytes);
        if (fe == hipSuccess && flush_ptr != nullptr) {
            (void) hipFree(flush_ptr);
        } else {
            (void) hipGetLastError();
            g_hip_vmm_tlb_dirty.store(true, std::memory_order_release);
        }
    }
    return true;
}

bool VmmRange::commit_run(int64_t lo, int64_t hi) {
    if (set_access(lo, hi)) return true;
    for (int64_t c = lo; c < hi; ++c) vmm_chunk_free(unmap(c));
    return false;
}

VmmChunk VmmRange::unmap(int64_t i) {
    if (!mapped(i)) return 0;
    const Api& a = api();
    const VmmChunk h = h_[(size_t) i];
    if (hipMemUnmap((void*) (uintptr_t) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != hipSuccess) { (void) hipGetLastError(); return 0; }
    h_[(size_t) i] = 0;
    g_hip_vmm_tlb_dirty.store(true, std::memory_order_release);
    return h;
}
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
}  // namespace strata::core

#endif
#endif
