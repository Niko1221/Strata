// src/q4lite/sycl/sycl_compat/cuda_runtime.h - CUDA runtime shim for strata-q4-lite on SYCL / Level Zero,
// unified with dpct::dev_mgr::instance() so q4lite host/kernel code and engine/sycl QSA kernels share the
// exact same sycl::device, sycl::context, and USM address space.
#pragma once

#include <sycl/sycl.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::sy::early {
inline bool ensure_env() {
    // Enable >4 GiB single USM device allocations on Level Zero before dpct::dev_mgr initializes the adapter,
    // so Compact (8.6 GiB S4), Balanced (18.3 GiB S4), and Ultra (23.4 GiB S4) allocateresident in VRAM cleanly.
    const char* r = std::getenv("STRATA_SY_RELAXED_LIMITS");
    if (!r || r[0] != '0') {
#ifdef _WIN32
        const char* v2 = std::getenv("STRATA_SY_L0_V2");
        if ((!v2 || v2[0] != '0') && !std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2"))
            _putenv_s("SYCL_UR_USE_LEVEL_ZERO_V2", "1");
        if ((!v2 || v2[0] != '0') && !std::getenv("UR_LOADER_USE_LEVEL_ZERO_V2"))
            _putenv_s("UR_LOADER_USE_LEVEL_ZERO_V2", "1");
        if (!std::getenv("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"))
            _putenv_s("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1");
        if (!std::getenv("SYCL_UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"))
            _putenv_s("SYCL_UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1");
        if (!std::getenv("ZE_FLAT_DEVICE_HIERARCHY"))
            _putenv_s("ZE_FLAT_DEVICE_HIERARCHY", "FLAT");
        if (!std::getenv("ZES_ENABLE_SYSMAN"))
            _putenv_s("ZES_ENABLE_SYSMAN", "1");
        if (!std::getenv("SYCL_CACHE_PERSISTENT"))
            _putenv_s("SYCL_CACHE_PERSISTENT", "0");
        if (!std::getenv("STRATA_L32_TRUNK_XMX_MIN"))
            _putenv_s("STRATA_L32_TRUNK_XMX_MIN", "16");
        if (!std::getenv("STRATA_L32_TRUNK_XMX_TILES"))
            _putenv_s("STRATA_L32_TRUNK_XMX_TILES", "16");
        if (!std::getenv("STRATA_L32_MOE_XMX_MIN"))
            _putenv_s("STRATA_L32_MOE_XMX_MIN", "4");
#else
        const char* v2 = std::getenv("STRATA_SY_L0_V2");
        if (!v2 || v2[0] != '0') {
            setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "1", 0);
            setenv("UR_LOADER_USE_LEVEL_ZERO_V2", "1", 0);
        }
        setenv("UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1", 0);
        setenv("SYCL_UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS", "1", 0);
        setenv("ZE_FLAT_DEVICE_HIERARCHY", "FLAT", 0);
        setenv("ZES_ENABLE_SYSMAN", "1", 0);
        setenv("SYCL_CACHE_PERSISTENT", "0", 0);
        setenv("STRATA_L32_TRUNK_XMX_MIN", "16", 0);
        setenv("STRATA_L32_TRUNK_XMX_TILES", "16", 0);
        setenv("STRATA_L32_MOE_XMX_MIN", "4", 0);
#endif
    }
    return true;
}
inline const bool g_env_ready = ensure_env();
}  // namespace strata::sy::early

#include <dpct/dpct.hpp>

#ifdef STRATA_SY_PROFILE
#define STRATA_SY_QUEUE_PROPS sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}
#else
#define STRATA_SY_QUEUE_PROPS sycl::property_list{sycl::property::queue::in_order()}
#endif

#ifndef STRATA_USE_SYCL
#define STRATA_USE_SYCL 1
#endif

namespace strata::sy {

// IMPORTANT: `q` MUST stay the first member (offset 0) so that `(sycl::queue*) stream` in strata::q_of(void*)
// points directly at `s->q` if ever cast directly, though our launchers always pass `&queue_of(stream)`.
struct Stream {
    sycl::queue q;
    int dev = 0;
};
struct Event {
    sycl::event ev;
    bool recorded = false;
    double host_t = 0;
};

inline double host_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct DevState {
    sycl::device dev;
    sycl::context ctx;
    unsigned int dpct_id = 0;
    Stream* def = nullptr;
    std::atomic<uint64_t> allocated{0};
    std::mutex amu;
    std::unordered_map<void*, size_t> asz;
    DevState(const sycl::device& d, const sycl::context& c, unsigned int id) : dev(d), ctx(c), dpct_id(id) {}
};

struct Runtime {
    std::vector<DevState*> devs;
    std::mutex mu;
    std::vector<Stream*> streams;
    int err_last = 0;
    Runtime() {
        (void)early::g_env_ready;
        auto& mgr = dpct::dev_mgr::instance();
        const unsigned int n = mgr.device_count();
        for (int pass = 0; pass < 2 && devs.empty(); ++pass) {
            for (unsigned int i = 0; i < n; ++i) {
                auto& dx = mgr.get_device(i);
                if (!dx.is_gpu()) continue;
                if (pass == 0 && dx.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
                auto* ds = new DevState(dx, dx.get_context(), i);
                auto* s = new Stream{dx.in_order_queue(), static_cast<int>(devs.size())};
                ds->def = s;
                devs.push_back(ds);
                streams.push_back(s);
            }
        }
        if (!devs.empty()) mgr.select_device(devs[0]->dpct_id);
    }
};

inline Runtime& rt() {
    static Runtime r;
    return r;
}
inline int& cur_dev() {
    static thread_local int d = 0;
    return d;
}
inline DevState& dev_state(int i = -1) {
    auto& r = rt();
    if (i < 0) i = cur_dev();
    if (r.devs.empty()) {
        std::fprintf(stderr, "strata-q4-lite sycl: no GPU device found (check ONEAPI_DEVICE_SELECTOR)\n");
        std::abort();
    }
    return *r.devs[static_cast<size_t>(i) < r.devs.size() ? i : 0];
}
inline sycl::queue& queue_of(Stream* s) { return s ? s->q : dev_state().def->q; }

}  // namespace strata::sy

typedef strata::sy::Stream* cudaStream_t;
typedef strata::sy::Event* cudaEvent_t;
typedef int cudaError_t;
struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3() = default;
    dim3(unsigned a, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};

enum : int {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorNotReady = 600,
    cudaErrorNotSupported = 801,
    cudaErrorInvalidValue = 1,
    cudaErrorUnknown = 999,
};
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
enum : unsigned {
    cudaHostAllocDefault = 0, cudaHostAllocPortable = 1, cudaHostAllocMapped = 2, cudaHostAllocWriteCombined = 4,
    cudaHostRegisterDefault = 0, cudaHostRegisterPortable = 1, cudaHostRegisterMapped = 2,
    cudaStreamDefault = 0, cudaStreamNonBlocking = 1,
    cudaEventDefault = 0, cudaEventDisableTiming = 2,
};
enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76, cudaDevAttrMultiProcessorCount = 16, cudaDevAttrMaxSharedMemoryPerBlockOptin = 97 };

struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int major, minor;
    int multiProcessorCount;
    int maxThreadsPerBlock;
    int warpSize;
    int integrated;
    int unifiedAddressing;
    int pageableMemoryAccess;
    int concurrentManagedAccess;
    int canMapHostMemory;
};

inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorNotReady: return "not ready";
        case cudaErrorNotSupported: return "not supported on SYCL / Level Zero";
        case cudaErrorInvalidValue: return "invalid value";
        default: return "SYCL runtime error";
    }
}
inline cudaError_t cudaGetLastError() { auto& r = strata::sy::rt(); int e = r.err_last; r.err_last = 0; return e; }
inline cudaError_t cudaPeekAtLastError() { return strata::sy::rt().err_last; }
namespace strata::sy {
inline cudaError_t fail(cudaError_t e) { rt().err_last = e; return e; }
template <class F>
inline cudaError_t guard(F&& f, cudaError_t on_exc = cudaErrorUnknown) {
    try { f(); return cudaSuccess; }
    catch (const sycl::exception& ex) {
        if (std::getenv("STRATA_SY_VERBOSE")) std::fprintf(stderr, "strata-q4-lite sycl: %s\n", ex.what());
        return fail(on_exc);
    }
}
}  // namespace strata::sy

inline cudaError_t cudaGetDeviceCount(int* n) { *n = static_cast<int>(strata::sy::rt().devs.size()); return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = strata::sy::cur_dev(); return cudaSuccess; }
inline cudaError_t cudaSetDevice(int d) {
    auto& r = strata::sy::rt();
    if (d < 0 || static_cast<size_t>(d) >= r.devs.size()) return strata::sy::fail(cudaErrorInvalidValue);
    strata::sy::cur_dev() = d;
    dpct::dev_mgr::instance().select_device(r.devs[d]->dpct_id);
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    return strata::sy::guard([&] {
        auto& ds = strata::sy::dev_state(d);
        std::memset(p, 0, sizeof *p);
        const std::string n = ds.dev.get_info<sycl::info::device::name>();
        std::strncpy(p->name, n.c_str(), sizeof p->name - 1);
        p->totalGlobalMem = ds.dev.get_info<sycl::info::device::global_mem_size>();
        p->sharedMemPerBlock = ds.dev.get_info<sycl::info::device::local_mem_size>();
        p->multiProcessorCount = static_cast<int>(ds.dev.get_info<sycl::info::device::max_compute_units>());
        p->maxThreadsPerBlock = static_cast<int>(ds.dev.get_info<sycl::info::device::max_work_group_size>());
        p->warpSize = 32;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        p->integrated = ds.dev.get_info<sycl::info::device::host_unified_memory>() ? 1 : 0;
#pragma clang diagnostic pop
        p->unifiedAddressing = 1;
        p->pageableMemoryAccess = 0;
        p->canMapHostMemory = 1;
        p->major = 0;
        p->minor = 0;
    });
}
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int d) {
    cudaDeviceProp p;
    cudaError_t e = cudaGetDeviceProperties(&p, d);
    if (e != cudaSuccess) return e;
    switch (a) {
        case cudaDevAttrComputeCapabilityMajor: *v = 0; break;
        case cudaDevAttrComputeCapabilityMinor: *v = 0; break;
        case cudaDevAttrMultiProcessorCount: *v = p.multiProcessorCount; break;
        case cudaDevAttrMaxSharedMemoryPerBlockOptin: *v = static_cast<int>(p.sharedMemPerBlock); break;
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    return strata::sy::guard([&] {
        auto& ds = strata::sy::dev_state();
        const size_t total = ds.dev.get_info<sycl::info::device::global_mem_size>();
        const size_t used = ds.allocated.load();
        const size_t ledger_free = total > used ? total - used : 0;
        size_t fr = ledger_free;
        if (ds.dev.has(sycl::aspect::ext_intel_free_memory)) {
            try {
                const size_t drv_fr = ds.dev.get_info<sycl::ext::intel::info::device::free_memory>();
                if (drv_fr > 0) fr = std::min(drv_fr, ledger_free);
            } catch (...) {}
        }
        if (free_b) *free_b = fr;
        if (total_b) *total_b = total;
    });
}
inline cudaError_t cudaDeviceSynchronize() {
    return strata::sy::guard([&] {
        auto& r = strata::sy::rt();
        std::vector<strata::sy::Stream*> ss;
        { std::lock_guard<std::mutex> g(r.mu); ss = r.streams; }
        for (auto* s : ss) s->q.wait_and_throw();
        dpct::get_current_device().queues_wait_and_throw();
    });
}

inline cudaError_t cudaMalloc(void** p, size_t n) {
    *p = nullptr;
    auto& ds = strata::sy::dev_state();
    cudaError_t e = strata::sy::guard([&] { *p = sycl::malloc_device(n ? n : 1, ds.dev, ds.ctx); }, cudaErrorMemoryAllocation);
    if (e == cudaSuccess && !*p) return strata::sy::fail(cudaErrorMemoryAllocation);
    if (e == cudaSuccess) { ds.allocated += n; std::lock_guard<std::mutex> g(ds.amu); ds.asz[*p] = n; }
    return e;
}
template <class T>
inline cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc(reinterpret_cast<void**>(p), n); }
inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;
    auto& ds = strata::sy::dev_state();
    {
        std::lock_guard<std::mutex> g(ds.amu);
        auto it = ds.asz.find(p);
        if (it != ds.asz.end()) { ds.allocated -= it->second; ds.asz.erase(it); }
    }
    return strata::sy::guard([&] { sycl::free(p, ds.ctx); });
}
inline cudaError_t cudaHostAlloc(void** p, size_t n, unsigned = 0) {
    *p = nullptr;
    auto& ds = strata::sy::dev_state();
    cudaError_t e = strata::sy::guard([&] { *p = sycl::aligned_alloc_host(65536, n ? n : 1, ds.ctx); }, cudaErrorMemoryAllocation);
    if (e == cudaSuccess && !*p) return strata::sy::fail(cudaErrorMemoryAllocation);
    return e;
}
inline cudaError_t cudaMallocHost(void** p, size_t n) { return cudaHostAlloc(p, n, 0); }
template <class T>
inline cudaError_t cudaMallocHost(T** p, size_t n) { return cudaHostAlloc(reinterpret_cast<void**>(p), n, 0); }
inline cudaError_t cudaFreeHost(void* p) {
    if (!p) return cudaSuccess;
    auto& ds = strata::sy::dev_state();
    return strata::sy::guard([&] { sycl::free(p, ds.ctx); });
}
inline cudaError_t cudaHostRegister(void*, size_t, unsigned) { return strata::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaHostUnregister(void*) { return cudaSuccess; }
inline cudaError_t cudaHostGetDevicePointer(void** dp, void* hp, unsigned) {
    auto& ds = strata::sy::dev_state();
    if (sycl::get_pointer_type(hp, ds.ctx) != sycl::usm::alloc::host) return strata::sy::fail(cudaErrorInvalidValue);
    *dp = hp;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind = cudaMemcpyDefault) {
    if (!n) return cudaSuccess;
    return strata::sy::guard([&] { strata::sy::queue_of(nullptr).memcpy(dst, src, n).wait_and_throw(); });
}

namespace strata::sy {
constexpr size_t kStageBlock = 256 * 1024;
struct StagePool {
    struct Slot { void* p = nullptr; sycl::event ev; bool busy = false; };
    std::mutex mu;
    std::vector<Slot> slots;
    bool reclaim(Slot& s) {
        if (!s.busy) return true;
        try { if (s.ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete) { s.busy = false; return true; } } catch (...) { s.busy = false; return true; }
        return false;
    }
    Slot* acquire() {
        for (auto& s : slots) if (s.p && reclaim(s)) return &s;
        if (slots.size() < 64) {
            auto& ds = dev_state();
            slots.emplace_back();
            slots.back().p = sycl::aligned_alloc_host(4096, kStageBlock, ds.ctx);
            if (!slots.back().p) { slots.pop_back(); return nullptr; }
            return &slots.back();
        }
        slots.front().ev.wait();
        slots.front().busy = false;
        return &slots.front();
    }
};
inline StagePool& stage_pool() { static StagePool* p = new StagePool; return *p; }
inline bool is_usm(const void* p) { return sycl::get_pointer_type(p, dev_state().ctx) != sycl::usm::alloc::unknown; }
}  // namespace strata::sy

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind = cudaMemcpyDefault, cudaStream_t s = nullptr) {
    if (!n) return cudaSuccess;
    return strata::sy::guard([&] {
        sycl::queue& q = strata::sy::queue_of(s);
        const bool src_page = !strata::sy::is_usm(src), dst_page = !strata::sy::is_usm(dst);
        if (src_page && !dst_page && n <= strata::sy::kStageBlock) {
            auto& sp = strata::sy::stage_pool();
            std::lock_guard<std::mutex> g(sp.mu);
            auto* slot = sp.acquire();
            if (slot) {
                std::memcpy(slot->p, src, n);
                slot->ev = q.memcpy(dst, slot->p, n);
                slot->busy = true;
                return;
            }
        }
        sycl::event ev = q.memcpy(dst, src, n);
        if (src_page || dst_page) ev.wait_and_throw();
    });
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) {
    if (!n) return cudaSuccess;
    return strata::sy::guard([&] { strata::sy::queue_of(nullptr).memset(p, v, n).wait_and_throw(); });
}
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t s = nullptr) {
    if (!n) return cudaSuccess;
    return strata::sy::guard([&] { strata::sy::queue_of(s).memset(p, v, n); });
}

inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    return strata::sy::guard([&] {
        auto& ds = strata::sy::dev_state();
        auto* q = dpct::dev_mgr::instance().get_device(ds.dpct_id).create_in_order_queue(false);
        auto* st = new strata::sy::Stream{*q, strata::sy::cur_dev()};
        { std::lock_guard<std::mutex> g(strata::sy::rt().mu); strata::sy::rt().streams.push_back(st); }
        *s = st;
    });
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { return cudaStreamCreate(s); }
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    if (!s) return cudaSuccess;
    return strata::sy::guard([&] {
        s->q.wait_and_throw();
        auto& r = strata::sy::rt();
        std::lock_guard<std::mutex> g(r.mu);
        for (size_t i = 0; i < r.streams.size(); ++i) if (r.streams[i] == s) { r.streams.erase(r.streams.begin() + i); break; }
        delete s;
    });
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) { return strata::sy::guard([&] { strata::sy::queue_of(s).wait_and_throw(); }); }

inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = new strata::sy::Event; return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { return cudaEventCreate(e); }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr) {
    return strata::sy::guard([&] {
        e->ev = strata::sy::queue_of(s).ext_oneapi_submit_barrier();
        e->recorded = true;
        e->host_t = strata::sy::host_now();
    });
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned = 0) {
    if (!e->recorded) return cudaSuccess;
    return strata::sy::guard([&] { strata::sy::queue_of(s).ext_oneapi_submit_barrier(std::vector<sycl::event>{e->ev}); });
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) {
    if (!e->recorded) return cudaSuccess;
    return strata::sy::guard([&] { e->ev.wait_and_throw(); e->host_t = strata::sy::host_now(); });
}
inline cudaError_t cudaEventQuery(cudaEvent_t e) {
    if (!e->recorded) return cudaSuccess;
    try {
        return e->ev.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete ? cudaSuccess : cudaErrorNotReady;
    } catch (...) { return strata::sy::fail(cudaErrorUnknown); }
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
    *ms = static_cast<float>((b->host_t - a->host_t) * 1e3);
    return cudaSuccess;
}

#ifndef CUDART_CB
#define CUDART_CB
#endif
inline cudaError_t cudaLaunchHostFunc(cudaStream_t s, void (*fn)(void*), void* ud) {
    return strata::sy::guard([&] { strata::sy::queue_of(s).submit([=](sycl::handler& h) { h.host_task([=] { fn(ud); }); }); });
}

enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
template <class F> inline cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }
template <class F> inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, F, int, size_t) { *n = 1; return cudaSuccess; }

typedef void* cudaGraph_t;
typedef void* cudaGraphExec_t;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1, cudaStreamCaptureModeRelaxed = 2 };
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode = cudaStreamCaptureModeGlobal) { return strata::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t*) { return strata::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t*, cudaGraph_t, unsigned long long = 0) { return strata::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t, cudaStream_t) { return strata::sy::fail(cudaErrorNotSupported); }
inline cudaError_t cudaGraphDestroy(cudaGraph_t) { return cudaSuccess; }
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t) { return cudaSuccess; }
