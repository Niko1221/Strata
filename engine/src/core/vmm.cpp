#include "strata/core/vmm.hpp"

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda.h>
#include <cuda_runtime.h>

#include <mutex>

namespace strata::core {
namespace {

struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) free_va = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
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
const Api& api() {
    static Api& a = *new Api;
    static std::once_flag once;
    std::call_once(once, [] {
        decltype(&cuDeviceGetAttribute) attr = nullptr;
        decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
        if (cudaGetDevice(&a.dev) != cudaSuccess) return;
        if (!resolve("cuDeviceGetAttribute", attr) || !resolve("cuMemGetAllocationGranularity", granularity) ||
            !resolve("cuMemAddressReserve", a.reserve) || !resolve("cuMemAddressFree", a.free_va) ||
            !resolve("cuMemCreate", a.create) || !resolve("cuMemRelease", a.release) || !resolve("cuMemMap", a.map) ||
            !resolve("cuMemUnmap", a.unmap) || !resolve("cuMemSetAccess", a.access))
            return;
        int vmm = 0;
        if (attr(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, (CUdevice) a.dev) != CUDA_SUCCESS || !vmm)
            return;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = a.dev;
        size_t g = 0;
        if (granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || g == 0) return;
        a.gran = g;
        a.ok = true;
    });
    return a;
}

}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new_bytes(uint64_t bytes) {
    const Api& a = api();
    if (!a.ok || bytes == 0) return 0;
    const uint64_t sz = (bytes + a.gran - 1) / a.gran * a.gran;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    CUmemGenericAllocationHandle h = 0;
    if (a.create(&h, (size_t) sz, &prop, 0) != CUDA_SUCCESS) return 0;
    return (VmmChunk) h;
}

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    return vmm_chunk_new_bytes(a.gran);
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) api().release((CUmemGenericAllocationHandle) h);
}

bool VmmBlock::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t sz = (bytes + a.gran - 1) / a.gran * a.gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) sz, 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    bytes_ = sz;
    handle_ = 0;
    return true;
}

void VmmBlock::release() {
    if (base_ == 0) return;
    const Api& a = api();
    vmm_chunk_free(unmap());
    a.free_va((CUdeviceptr) base_, (size_t) bytes_);
    base_ = 0;
    bytes_ = 0;
}

bool VmmBlock::map(VmmChunk h) {
    if (base_ == 0 || bytes_ == 0) return false;
    if (handle_ != 0) return true;
    const Api& a = api();
    const bool owned = (h == 0);
    if (owned) {
        h = vmm_chunk_new_bytes(bytes_);
        if (h == 0) return false;
    }
    if (a.map((CUdeviceptr) base_, (size_t) bytes_, 0, (CUmemGenericAllocationHandle) h, 0) != CUDA_SUCCESS) {
        if (owned) vmm_chunk_free(h);
        return false;
    }
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (a.access((CUdeviceptr) base_, (size_t) bytes_, &d, 1) != CUDA_SUCCESS) {
        a.unmap((CUdeviceptr) base_, (size_t) bytes_);
        if (owned) vmm_chunk_free(h);
        return false;
    }
    handle_ = h;
    return true;
}

VmmChunk VmmBlock::unmap() {
    if (handle_ == 0 || base_ == 0) return 0;
    const Api& a = api();
    const VmmChunk h = handle_;
    if (a.unmap((CUdeviceptr) base_, (size_t) bytes_) != CUDA_SUCCESS) return 0;
    handle_ = 0;
    return h;
}

bool VmmRange::reserve(uint64_t bytes) {
    release();
    const Api& a = api();
    if (!a.ok || bytes == 0) return false;
    const uint64_t n = (bytes + a.gran - 1) / a.gran;
    CUdeviceptr p = 0;
    if (a.reserve(&p, (size_t) (n * a.gran), 0, 0, 0) != CUDA_SUCCESS) return false;
    base_ = (unsigned long long) p;
    h_.assign((size_t) n, 0);
    return true;
}

void VmmRange::release() {
    if (base_ == 0) return;
    const Api& a = api();
    for (int64_t i = 0; i < chunks(); ++i) vmm_chunk_free(unmap(i));
    a.free_va((CUdeviceptr) base_, (size_t) ((uint64_t) h_.size() * a.gran));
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
    if (a.map((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran, 0, (CUmemGenericAllocationHandle) h, 0) !=
        CUDA_SUCCESS)
        return false;
    h_[(size_t) i] = h;
    return true;
}

bool VmmRange::set_access(int64_t lo, int64_t hi) {
    if (hi <= lo) return true;
    const Api& a = api();
    CUmemAccessDesc d{};
    d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    d.location.id = a.dev;
    d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return a.access((CUdeviceptr) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran), &d, 1) ==
           CUDA_SUCCESS;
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
    if (a.unmap((CUdeviceptr) (base_ + (uint64_t) i * a.gran), (size_t) a.gran) != CUDA_SUCCESS) return 0;
    h_[(size_t) i] = 0;
    return h;
}

bool VmmRange::map_existing_run(int64_t lo, int64_t hi, const VmmChunk* handles) {
    if (hi <= lo) return true;
    if (lo < 0 || hi > chunks()) return false;
    for (int64_t i = lo; i < hi; ++i) {
        const VmmChunk h = handles[i - lo];
        if (h == 0 || mapped(i) || !map_one(i, h)) {
            for (int64_t c = lo; c < i; ++c) unmap(c);
            return false;
        }
    }
    if (!set_access(lo, hi)) {
        for (int64_t c = lo; c < hi; ++c) unmap(c);
        return false;
    }
    return true;
}

}  // namespace strata::core

#else  // not CUDA
// HIP (ROCm 6+): the same elastic range through hipMemAddressReserve / hipMemCreate / hipMemMap / hipMemSetAccess.  Available
// only where the device reports virtual memory management support (STRATA_HIP_VMM=0 turns it off): --kv-grow stays off
// otherwise, as before.  Everything else (Metal, gfx906, ROCm older than 6): no virtual memory, the elastic K/V stays off.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
namespace strata::core {
namespace {
struct Api {
    bool ok = false;
    uint64_t gran = 0;
    int dev = -1;
};
void fail(const char* what, hipError_t e) {
    static int n = 0;
    if (n++ < 8) std::fprintf(stderr, "strata: HIP virtual memory: %s failed: %s\n", what, hipGetErrorString(e));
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
        a.ok = true;
    });
    return a;
}
}  // namespace

bool vmm_available() { return api().ok; }
uint64_t vmm_granularity() { return api().ok ? api().gran : 0; }

VmmChunk vmm_chunk_new_bytes(uint64_t bytes) {
    const Api& a = api();
    if (!a.ok || bytes == 0) return 0;
    const uint64_t sz = (bytes + a.gran - 1) / a.gran * a.gran;
    const hipMemAllocationProp prop = alloc_prop(a.dev);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t e = hipMemCreate(&h, (size_t) sz, &prop, 0); e != hipSuccess) { fail("hipMemCreate", e); return 0; }
    return (VmmChunk) (uintptr_t) h;
}

VmmChunk vmm_chunk_new() {
    const Api& a = api();
    if (!a.ok) return 0;
    return vmm_chunk_new_bytes(a.gran);
}

void vmm_chunk_free(VmmChunk h) {
    if (h != 0 && api().ok) (void) hipMemRelease((hipMemGenericAllocationHandle_t) (uintptr_t) h);
}

bool VmmBlock::reserve(uint64_t) { return false; }
void VmmBlock::release() {}
bool VmmBlock::map(VmmChunk) { return false; }
VmmChunk VmmBlock::unmap() { return 0; }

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
    const hipError_t e = hipMemSetAccess((void*) (uintptr_t) (base_ + (uint64_t) lo * a.gran), (size_t) ((uint64_t) (hi - lo) * a.gran),
                                         &d, 1);
    const bool ok = e == hipSuccess;
    if (!ok) fail("hipMemSetAccess", e);
    return ok;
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
    return h;
}
bool VmmRange::map_existing_run(int64_t, int64_t, const VmmChunk*) { return false; }
}  // namespace strata::core
#else


namespace strata::core {
bool vmm_available() { return false; }
uint64_t vmm_granularity() { return 0; }
VmmChunk vmm_chunk_new() { return 0; }
VmmChunk vmm_chunk_new_bytes(uint64_t) { return 0; }
void vmm_chunk_free(VmmChunk) {}
bool VmmBlock::reserve(uint64_t) { return false; }
void VmmBlock::release() {}
bool VmmBlock::map(VmmChunk) { return false; }
VmmChunk VmmBlock::unmap() { return 0; }
bool VmmRange::reserve(uint64_t) { return false; }
void VmmRange::release() {}
int64_t VmmRange::mapped_count() const { return 0; }
bool VmmRange::map_one(int64_t, VmmChunk) { return false; }
bool VmmRange::set_access(int64_t, int64_t) { return false; }
bool VmmRange::commit_run(int64_t, int64_t) { return false; }
VmmChunk VmmRange::unmap(int64_t) { return 0; }
bool VmmRange::map_existing_run(int64_t, int64_t, const VmmChunk*) { return false; }
}  // namespace strata::core

#endif
#endif
